// SPDX-License-Identifier: LicenseRef-Proprietary
// Compile with NVRTC --gpu-architecture=compute_75 --std=c++14, including cuda_fp16.h.
// Store the generated PTX alongside this file. Matrix rows follow Bt709LimitedParameters.
#include <cuda_fp16.h>
struct Params {
    float4 rows[3], encode_rows[3], decode, encode, limits;
    uint4 storage;
};
__device__ float normalized(unsigned short word,float lo,float hi,float offset,float scale,const Params& p) {
    float code=float((word>>p.storage.x)&p.storage.y);
    return __fmul_rn(__fsub_rn(fminf(hi,fmaxf(lo,code)),offset),scale);
}
__device__ unsigned short half_code(float value) {
    return __half_as_ushort(__float2half_rn(fminf(1.f, fmaxf(0.f, value))));
}
__device__ ushort4 rgba(unsigned short word, float cb, float cr, const Params& p) {
    // BT.709 has unit luma and zero Cb for red / zero Cr for blue.
    float y = normalized(word, p.limits.x, p.limits.y, p.decode.x, p.decode.y,p);
    return make_ushort4(half_code(__fmaf_rn(p.rows[0].z,cr,y)),
        half_code(__fmaf_rn(p.rows[1].z,cr,__fmaf_rn(p.rows[1].y,cb,y))),
        half_code(__fmaf_rn(p.rows[2].y,cb,y)),0x3c00);
}
template<bool Surface>
__device__ void decode(const unsigned short* luma,const unsigned short* chroma,
    unsigned long long output,unsigned int stride,unsigned int width,unsigned int height,Params p) {
    // Each 4:2:0 chroma pair describes four luma values. Width and height are even.
    unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int y = 2 * (blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= width) return;
    // Bound the concurrent surface writer to a strip of CTAs so NNFlow can
    // occupy the remaining slots. Each warp still reads and writes adjacent pixels.
    for (; y < height; y += 2 * gridDim.y * blockDim.y) {
        const unsigned short* uv = chroma + (y / 2) * stride + (x & ~1u);
        float cb = normalized(uv[0],p.limits.z,p.limits.w,p.decode.z,p.decode.w,p);
        float cr = normalized(uv[1],p.limits.z,p.limits.w,p.decode.z,p.decode.w,p);
        #pragma unroll
        for (unsigned int row = 0; row < 2; ++row) {
            const unsigned short* yy = luma + (y + row) * stride + x;
            ushort4 pixel = rgba(*yy,cb,cr,p);
            if (Surface) surf2Dwrite(pixel,output,x*sizeof(pixel),y+row);
            else reinterpret_cast<ushort4*>(output)[(y+row)*width+x]=pixel;
        }
    }
}
extern "C" __global__ void p010_decode(const unsigned short* luma, const unsigned short* chroma,
    unsigned long long output, unsigned int stride, unsigned int width, unsigned int height, Params p) {
    decode<false>(luma, chroma, output, stride, width, height, p);
}
__device__ ushort2 load_pair(const unsigned short* row, unsigned int pair_x) {
    const unsigned short* pair = row + 2 * pair_x;
    if ((reinterpret_cast<unsigned long long>(pair) & 3u) == 0)
        return *reinterpret_cast<const ushort2*>(pair);
    return make_ushort2(pair[0], pair[1]);
}
extern "C" __global__ void p010_decode_surface(const unsigned short* luma, const unsigned short* chroma,
    unsigned long long output, unsigned int stride, unsigned int width, unsigned int height, Params p) {
    // One lane owns one chroma sample and its four luma samples.
    unsigned int pair_x = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int pair_y = blockIdx.y * blockDim.y + threadIdx.y;
    if (pair_x >= width / 2 || pair_y >= height / 2) return;
    const ushort2 uv = load_pair(chroma + pair_y * stride, pair_x);
    float cb = normalized(uv.x, p.limits.z, p.limits.w, p.decode.z, p.decode.w, p);
    float cr = normalized(uv.y, p.limits.z, p.limits.w, p.decode.z, p.decode.w, p);
    #pragma unroll
    for (unsigned int row = 0; row < 2; ++row) {
        unsigned int y = 2 * pair_y + row;
        const ushort2 lum = load_pair(luma + y * stride, pair_x);
        ushort4 left = rgba(lum.x, cb, cr, p);
        ushort4 right = rgba(lum.y, cb, cr, p);
        uint4 pixels = make_uint4(left.x | (unsigned(left.y) << 16),
                                  left.z | (unsigned(left.w) << 16),
                                  right.x | (unsigned(right.y) << 16),
                                  right.z | (unsigned(right.w) << 16));
        surf2Dwrite(pixels, output, pair_x * sizeof(pixels), y);
    }
}

__device__ float apply_row(float3 rgb, float4 row) {
    return __fmaf_rn(row.z,rgb.z,__fmaf_rn(row.y,rgb.y,__fmul_rn(row.x,rgb.x)));
}
__device__ float component(unsigned short value) {
    return fminf(1.f,fmaxf(0.f,__half2float(__ushort_as_half(value))));
}
__device__ unsigned int pack_code(float value,float offset,float scale,float lo,float hi,unsigned int shift) {
    float v = fminf(hi,fmaxf(lo,__fmaf_rn(value,scale,offset)));
    return __float2uint_rd(__fadd_rn(v,0.5f)) << shift;
}
// Quantize directly into the NVENC allocation. The rounding points and chroma
// pair reduction match the GLES conversion, including NaN and limited range.
extern "C" __global__ void p010_encode_surface(unsigned long long surface,unsigned int* dst,
        unsigned int pitch,unsigned int width,unsigned int height,Params p) {
    unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (2*x >= width || 2*y >= height) return;
    float cb[4], cr[4];
    #pragma unroll
    for (int dy=0; dy<2; ++dy) {
        uint4 pixels = surf2Dread<uint4>(surface, x*16, 2*y+dy);
        unsigned int red_green[] = {pixels.x,pixels.z}, blue_alpha[] = {pixels.y,pixels.w};
        unsigned int pair = 0;
        #pragma unroll
        for (int dx=0; dx<2; ++dx) {
            float3 rgb = make_float3(component(red_green[dx]),component(red_green[dx]>>16),component(blue_alpha[dx]));
            pair |= pack_code(apply_row(rgb,p.encode_rows[0]),p.encode.x,p.encode.y,p.limits.x,p.limits.y,p.storage.x) << (16*dx);
            cb[2*dy+dx]=apply_row(rgb,p.encode_rows[1]);
            cr[2*dy+dx]=apply_row(rgb,p.encode_rows[2]);
        }
        dst[(2*y+dy)*pitch+x]=pair;
    }
    float u=__fadd_rn(__fadd_rn(cb[0],cb[1]),__fadd_rn(cb[2],cb[3]))*.25f;
    float v=__fadd_rn(__fadd_rn(cr[0],cr[1]),__fadd_rn(cr[2],cr[3]))*.25f;
    dst[(height+y)*pitch+x]=pack_code(u,p.encode.z,p.encode.w,p.limits.z,p.limits.w,p.storage.x)
        | (pack_code(v,p.encode.z,p.encode.w,p.limits.z,p.limits.w,p.storage.x)<<16);
}
