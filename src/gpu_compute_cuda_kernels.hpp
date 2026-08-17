#ifndef PANOSTITCHKIT_SRC_GPU_COMPUTE_CUDA_KERNELS_HPP
#define PANOSTITCHKIT_SRC_GPU_COMPUTE_CUDA_KERNELS_HPP

// 由 NVRTC 在运行期编译的 CUDA C 源码。三个 kernel 与 src/metal_gpu.cpp 的
// MSL 以及 src/gpu_compute_gles.cpp 的 GLSL 逐语句对应。
//
// 与图形后端的两点结构性差异：
//   1. CUDA 没有光栅化器。PanoRect/Cylinder 的顶点属性插值改为逐像素求值：
//      buildDjiPanoRectCpuGrid 生成的是 NDC 上的规则网格，因此像素所属的格子
//      可以 O(1) 直接算出，再在格子被对角线切成的两个三角形内做重心插值。
//      这与光栅化器对 w=1 顶点做的线性插值是同一运算。
//   2. CUDA 的纹理单元只用 8 位定点权重做双线性插值，精度低于 Metal/GL。
//      因此这里不使用 texture object，全部用普通显存 + kernel 内 float 双线性，
//      并自带 binary16 编解码，保证与 CPU 参考同一套舍入语义。

namespace panostitchkit {
namespace internal {

constexpr const char* kPanoStitchKitCudaSource = R"CUDA(
typedef unsigned short u16;
typedef unsigned int u32;

__device__ __forceinline__ float halfToFloat(u16 bits) {
    const u32 sign = (u32)(bits & 0x8000u) << 16;
    u32 exponent = (bits >> 10) & 0x1fu;
    u32 mantissa = bits & 0x3ffu;
    u32 out;
    if (exponent == 0u) {
        if (mantissa == 0u) {
            out = sign;
        } else {
            // 次正规：规格化到 binary32。
            exponent = 1u;
            while ((mantissa & 0x400u) == 0u) {
                mantissa <<= 1;
                --exponent;
            }
            mantissa &= 0x3ffu;
            out = sign | ((exponent + 127u - 15u) << 23) | (mantissa << 13);
        }
    } else if (exponent == 0x1fu) {
        out = sign | 0x7f800000u | (mantissa << 13);
    } else {
        out = sign | ((exponent + 127u - 15u) << 23) | (mantissa << 13);
    }
    return __int_as_float((int)out);
}

// 与 include/panostitchkit/image16.hpp 的 encodeIeee754Binary16 同一套
// round-to-nearest-even 语义，包含次正规与 NaN 归一。
__device__ __forceinline__ u16 floatToHalf(float value) {
    const u32 bits = (u32)__float_as_int(value);
    const u32 sign = (bits >> 16) & 0x8000u;
    const u32 exponent = (bits >> 23) & 0xffu;
    const u32 mantissa = bits & 0x7fffffu;
    if (exponent == 0xffu) {
        return (u16)(sign | (mantissa == 0u ? 0x7c00u : 0x7e00u));
    }
    int half_exponent = (int)exponent - 127 + 15;
    if (half_exponent >= 31) {
        return (u16)(sign | 0x7c00u);
    }
    if (half_exponent <= 0) {
        if (half_exponent < -10) {
            return (u16)sign;
        }
        const u32 significand = mantissa | 0x800000u;
        const unsigned shift = (unsigned)(14 - half_exponent);
        u32 rounded = significand >> shift;
        const u32 remainder = significand & ((1u << shift) - 1u);
        const u32 halfway = 1u << (shift - 1u);
        if (remainder > halfway || (remainder == halfway && (rounded & 1u))) {
            ++rounded;
        }
        return (u16)(sign | rounded);
    }
    u32 rounded_mantissa = mantissa >> 13;
    const u32 remainder = mantissa & 0x1fffu;
    if (remainder > 0x1000u ||
        (remainder == 0x1000u && (rounded_mantissa & 1u))) {
        ++rounded_mantissa;
        if (rounded_mantissa == 0x400u) {
            rounded_mantissa = 0u;
            ++half_exponent;
            if (half_exponent >= 31) {
                return (u16)(sign | 0x7c00u);
            }
        }
    }
    return (u16)(sign | ((u32)half_exponent << 10) | rounded_mantissa);
}

__device__ __forceinline__ float clampf(float v, float lo, float hi) {
    return fminf(fmaxf(v, lo), hi);
}

__device__ __forceinline__ bool finite1(float v) {
    return !isinf(v) && !isnan(v);
}

// clamp_to_edge 双线性，采样位置为 uv*size-0.5，与 Metal/GL 的
// linear sampler 一致。
__device__ void sampleHalfRgba(const u16* data, int width, int height,
                               float u, float v, float* out) {
    const float x = u * (float)width - 0.5f;
    const float y = v * (float)height - 0.5f;
    const float fx = floorf(x);
    const float fy = floorf(y);
    const float wx = x - fx;
    const float wy = y - fy;
    int x0 = (int)fx;
    int y0 = (int)fy;
    int x1 = x0 + 1;
    int y1 = y0 + 1;
    x0 = min(max(x0, 0), width - 1);
    x1 = min(max(x1, 0), width - 1);
    y0 = min(max(y0, 0), height - 1);
    y1 = min(max(y1, 0), height - 1);
    for (int c = 0; c < 4; ++c) {
        const float v00 = halfToFloat(data[(y0 * width + x0) * 4 + c]);
        const float v01 = halfToFloat(data[(y0 * width + x1) * 4 + c]);
        const float v10 = halfToFloat(data[(y1 * width + x0) * 4 + c]);
        const float v11 = halfToFloat(data[(y1 * width + x1) * 4 + c]);
        const float top = v00 + (v01 - v00) * wx;
        const float bottom = v10 + (v11 - v10) * wx;
        out[c] = top + (bottom - top) * wy;
    }
}

// BGRA8 seam：host 侧已换成 RGBA 顺序，这里按 unorm 归一后双线性。
__device__ void sampleUnorm8Rgba(const unsigned char* data, int width,
                                 int height, float u, float v, float* out) {
    const float x = u * (float)width - 0.5f;
    const float y = v * (float)height - 0.5f;
    const float fx = floorf(x);
    const float fy = floorf(y);
    const float wx = x - fx;
    const float wy = y - fy;
    int x0 = min(max((int)fx, 0), width - 1);
    int x1 = min(max((int)fx + 1, 0), width - 1);
    int y0 = min(max((int)fy, 0), height - 1);
    int y1 = min(max((int)fy + 1, 0), height - 1);
    for (int c = 0; c < 4; ++c) {
        const float v00 = (float)data[(y0 * width + x0) * 4 + c] / 255.0f;
        const float v01 = (float)data[(y0 * width + x1) * 4 + c] / 255.0f;
        const float v10 = (float)data[(y1 * width + x0) * 4 + c] / 255.0f;
        const float v11 = (float)data[(y1 * width + x1) * 4 + c] / 255.0f;
        const float top = v00 + (v01 - v00) * wx;
        const float bottom = v10 + (v11 - v10) * wx;
        out[c] = top + (bottom - top) * wy;
    }
}

__device__ __forceinline__ float srgbToLinear(float c) {
    return c <= 0.04045f ? c / 12.92f
                         : __powf((c + 0.055f) / 1.055f, 2.4f);
}

// mask 只用红通道，但必须先按 sRGB EOTF 线性化再插值，复刻 Metal 的
// BGRA8Unorm_sRGB 与 GL 的 SRGB8_ALPHA8 采样行为。
__device__ float sampleSrgbMaskRed(const unsigned char* data, int width,
                                   int height, float u, float v) {
    const float x = u * (float)width - 0.5f;
    const float y = v * (float)height - 0.5f;
    const float fx = floorf(x);
    const float fy = floorf(y);
    const float wx = x - fx;
    const float wy = y - fy;
    int x0 = min(max((int)fx, 0), width - 1);
    int x1 = min(max((int)fx + 1, 0), width - 1);
    int y0 = min(max((int)fy, 0), height - 1);
    int y1 = min(max((int)fy + 1, 0), height - 1);
    const float v00 = srgbToLinear((float)data[y0 * width + x0] / 255.0f);
    const float v01 = srgbToLinear((float)data[y0 * width + x1] / 255.0f);
    const float v10 = srgbToLinear((float)data[y1 * width + x0] / 255.0f);
    const float v11 = srgbToLinear((float)data[y1 * width + x1] / 255.0f);
    const float top = v00 + (v01 - v00) * wx;
    const float bottom = v10 + (v11 - v10) * wx;
    return top + (bottom - top) * wy;
}

// width x 1 的 CPST 查表，与 GLSL 的 sampleRow1D 相同。
__device__ void sampleRow1D(const float* data, int width, float u,
                            float* out) {
    const float coord = u * (float)width - 0.5f;
    const float base = floorf(coord);
    const float weight = coord - base;
    const int i0 = min(max((int)base, 0), width - 1);
    const int i1 = min(max((int)base + 1, 0), width - 1);
    for (int c = 0; c < 4; ++c) {
        const float a = data[i0 * 4 + c];
        const float b = data[i1 * 4 + c];
        out[c] = a + (b - a) * weight;
    }
}

// 规则网格的逐像素属性插值。grid_row/grid_col 为浮点网格坐标，格子沿
// bottom-left <-> top-right 对角切分，与 triangle-strip 的出片顺序一致。
__device__ void interpolateMeshAttribute(const float* attribute,
                                         int mesh_width, int mesh_height,
                                         float grid_row, float grid_col,
                                         float* out_u, float* out_v) {
    int j0 = (int)floorf(grid_col);
    int i0 = (int)floorf(grid_row);
    j0 = min(max(j0, 0), mesh_width - 2);
    i0 = min(max(i0, 0), mesh_height - 2);
    const float u = grid_col - (float)j0;
    const float v = grid_row - (float)i0;
    const int a00 = (i0 * mesh_width + j0) * 2;
    const int a01 = (i0 * mesh_width + j0 + 1) * 2;
    const int a10 = ((i0 + 1) * mesh_width + j0) * 2;
    const int a11 = ((i0 + 1) * mesh_width + j0 + 1) * 2;
    if (u + v <= 1.0f) {
        const float w00 = 1.0f - u - v;
        *out_u = w00 * attribute[a00] + v * attribute[a10] +
                 u * attribute[a01];
        *out_v = w00 * attribute[a00 + 1] + v * attribute[a10 + 1] +
                 u * attribute[a01 + 1];
    } else {
        const float wa = 1.0f - u;
        const float wb = 1.0f - v;
        const float wc = u + v - 1.0f;
        *out_u = wa * attribute[a10] + wb * attribute[a01] +
                 wc * attribute[a11];
        *out_v = wa * attribute[a10 + 1] + wb * attribute[a01 + 1] +
                 wc * attribute[a11 + 1];
    }
}

__device__ __forceinline__ bool validUv(float u, float v) {
    return finite1(u) && finite1(v) && u >= 0.0f && u <= 1.0f &&
           v >= 0.0f && v <= 1.0f;
}

extern "C" __global__ void panostitchkit_global_rotation(
    const u16* __restrict__ src, int src_width, int src_height,
    u16* __restrict__ dst, int dst_width, int dst_height,
    float r00, float r01, float r02,
    float r10, float r11, float r12,
    float r20, float r21, float r22) {
    const int gx = blockIdx.x * blockDim.x + threadIdx.x;
    const int gy = blockIdx.y * blockDim.y + threadIdx.y;
    if (gx >= dst_width || gy >= dst_height) return;

    const float pi = 3.14159265358979323846f;
    const float two_pi = 2.0f * pi;
    const float u = ((float)gx + 0.5f) / (float)dst_width;
    const float longitude = two_pi - u * two_pi;
    const float raster_v = 1.0f - ((float)gy + 0.5f) / (float)dst_height;
    const float half_width = (float)dst_width * 0.5f;
    const float adjusted_v =
        (((half_width - (float)dst_height) * 0.5f) +
         (float)dst_height * raster_v) / half_width;
    const float theta = adjusted_v * pi;
    const float sin_theta = sinf(theta);
    const float dx = cosf(longitude) * sin_theta;
    const float dy = sinf(longitude) * sin_theta;
    const float dz = cosf(theta);

    float rx = r00 * dx + r01 * dy + r02 * dz;
    float ry = r10 * dx + r11 * dy + r12 * dz;
    float rz = r20 * dx + r21 * dy + r22 * dz;
    const float length_squared = rx * rx + ry * ry + rz * rz;
    const int index = (gy * dst_width + gx) * 4;
    if (!(length_squared > 0.0f) || !finite1(rx) || !finite1(ry) ||
        !finite1(rz)) {
        dst[index] = 0u;
        dst[index + 1] = 0u;
        dst[index + 2] = 0u;
        dst[index + 3] = floatToHalf(1.0f);
        return;
    }
    const float inverse = rsqrtf(length_squared);
    rx *= inverse;
    ry *= inverse;
    rz *= inverse;

    const float angle = atan2f(ry, rx);
    const float shifted = angle + pi;
    float wrapped = shifted;
    if (shifted < 0.0f) {
        wrapped = angle + 3.0f * pi;
    } else if (shifted > two_pi) {
        wrapped = angle - pi;
    }
    const float su = wrapped / two_pi;
    const float sv = acosf(clampf(rz, -1.0f, 1.0f)) / pi;
    if (!validUv(su, sv)) {
        dst[index] = 0u;
        dst[index + 1] = 0u;
        dst[index + 2] = 0u;
        dst[index + 3] = floatToHalf(1.0f);
        return;
    }
    float color[4];
    sampleHalfRgba(src, src_width, src_height, su, sv, color);
    for (int c = 0; c < 4; ++c) {
        dst[index + c] = floatToHalf(color[c]);
    }
}

extern "C" __global__ void panostitchkit_pano_rect(
    const u16* __restrict__ master, int master_width, int master_height,
    const u16* __restrict__ slave, int slave_width, int slave_height,
    const unsigned char* __restrict__ master_mask, int master_mask_width,
    int master_mask_height,
    const unsigned char* __restrict__ slave_mask, int slave_mask_width,
    int slave_mask_height,
    const float* __restrict__ master_uv,
    const float* __restrict__ slave_uv,
    int mesh_width, int mesh_height,
    unsigned char* __restrict__ upper, unsigned char* __restrict__ lower,
    int output_width, int output_height, int first_row, int row_count) {
    const int gx = blockIdx.x * blockDim.x + threadIdx.x;
    const int gy = blockIdx.y * blockDim.y + threadIdx.y;
    if (gx >= output_width || gy >= row_count) return;

    const float grid_col = ((float)gx + 0.5f) / (float)output_width *
                           (float)(mesh_width - 1);
    const float grid_row = ((float)(first_row + gy) + 0.5f) /
                           (float)output_height * (float)(mesh_height - 1);
    float mu, mv, su, sv;
    interpolateMeshAttribute(master_uv, mesh_width, mesh_height, grid_row,
                             grid_col, &mu, &mv);
    interpolateMeshAttribute(slave_uv, mesh_width, mesh_height, grid_row,
                             grid_col, &su, &sv);

    const int index = (gy * output_width + gx) * 4;
    for (int c = 0; c < 4; ++c) {
        upper[index + c] = 0u;
        lower[index + c] = 0u;
    }
    if (validUv(su, sv)) {
        float raw[4];
        sampleHalfRgba(slave, slave_width, slave_height, su, sv, raw);
        const float alpha = sampleSrgbMaskRed(slave_mask, slave_mask_width,
                                              slave_mask_height, su, sv);
        // 物理 BGRA 字节序，与 PixelFormat::bgra8 一致。
        upper[index + 0] = (unsigned char)(clampf(raw[2], 0.0f, 1.0f) *
                                           255.0f + 0.5f);
        upper[index + 1] = (unsigned char)(clampf(raw[1], 0.0f, 1.0f) *
                                           255.0f + 0.5f);
        upper[index + 2] = (unsigned char)(clampf(raw[0], 0.0f, 1.0f) *
                                           255.0f + 0.5f);
        upper[index + 3] = (unsigned char)(clampf(alpha, 0.0f, 1.0f) *
                                           255.0f + 0.5f);
    }
    if (validUv(mu, mv)) {
        float raw[4];
        sampleHalfRgba(master, master_width, master_height, mu, mv, raw);
        const float alpha = sampleSrgbMaskRed(master_mask, master_mask_width,
                                              master_mask_height, mu, mv);
        lower[index + 0] = (unsigned char)(clampf(raw[2], 0.0f, 1.0f) *
                                           255.0f + 0.5f);
        lower[index + 1] = (unsigned char)(clampf(raw[1], 0.0f, 1.0f) *
                                           255.0f + 0.5f);
        lower[index + 2] = (unsigned char)(clampf(raw[0], 0.0f, 1.0f) *
                                           255.0f + 0.5f);
        lower[index + 3] = (unsigned char)(clampf(alpha, 0.0f, 1.0f) *
                                           255.0f + 0.5f);
    }
}

__device__ void applyCpst(float* color, float posx, float alpha_position,
                          const float* factor_texture, int factor_width,
                          const float* alpha_texture, int alpha_width,
                          int alpha_channel, bool apply_edge,
                          float edge_alpha_position,
                          const float* edge_factor_texture,
                          int edge_factor_width,
                          const float* edge_alpha_texture,
                          int edge_alpha_width, int edge_alpha_channel) {
    const float luma_r = 0.29899999499320984f;
    const float luma_g = 0.5870000123977661f;
    const float luma_b = 0.11400000005960464f;
    const float cr100_scale = 71.30000305175781f;
    const float cb100_scale = 56.400001525878906f;
    const float cr_scale = 0.71299999952316284f;
    const float cb_scale = 0.56400001049041748f;
    const float hundred_inverse = 0.009999999776482582f;
    const float red_from_cr = 1.4025245904922485f;
    const float blue_from_cb = 1.7730495929718018f;
    const float green_inverse = 1.7035775184631348f;

    const float o0 = color[0];
    const float o1 = color[1];
    const float o2 = color[2];
    const float luminance = o0 * luma_r + o1 * luma_g + o2 * luma_b;
    const float y100 = luminance * 100.0f;
    const float cr100 = (o0 - luminance) * cr100_scale + 50.0f;
    const float cb100 = (o2 - luminance) * cb100_scale + 50.0f;
    float factor[4];
    sampleRow1D(factor_texture, factor_width, posx, factor);
    const float corrected_y = fminf(y100 * factor[0], 100.0f) *
                              hundred_inverse;
    const float corrected_cr = fminf(cr100 * factor[1], 100.0f);
    const float corrected_cb = fminf(cb100 * factor[2], 100.0f);
    const float corrected_red = corrected_y - 0.70126229524612427f +
                                corrected_cr * 0.014025245793163776f;
    const float corrected_blue = corrected_y - 0.88652479648590088f +
                                 corrected_cb * 0.017730494961142540f;
    const float corrected_green =
        (corrected_y - corrected_red * luma_r -
         corrected_blue * luma_b) * green_inverse;
    float alpha_texel[4];
    sampleRow1D(alpha_texture, alpha_width, alpha_position, alpha_texel);
    const float alpha = alpha_texel[alpha_channel];
    color[0] = alpha * (corrected_red - o0) + o0;
    color[1] = alpha * (corrected_green - o1) + o1;
    color[2] = alpha * (corrected_blue - o2) + o2;
    if (!apply_edge) return;

    float edge_alpha_texel[4];
    sampleRow1D(edge_alpha_texture, edge_alpha_width, edge_alpha_position,
                edge_alpha_texel);
    const float edge_alpha = edge_alpha_texel[edge_alpha_channel];
    const float edge_luminance =
        color[0] * luma_r + color[1] * luma_g + color[2] * luma_b;
    const float edge_cr = (color[0] - edge_luminance) * cr_scale + 0.5f;
    const float edge_cb = (color[2] - edge_luminance) * cb_scale + 0.5f;
    float edge_factor[4];
    sampleRow1D(edge_factor_texture, edge_factor_width, posx, edge_factor);
    const float adjusted_y =
        clampf(edge_luminance + edge_factor[0] * edge_alpha, 0.0f, 1.0f);
    const float adjusted_cr =
        clampf(edge_cr + edge_factor[1] * edge_alpha, 0.0f, 1.0f);
    const float adjusted_cb =
        clampf(edge_cb + edge_factor[2] * edge_alpha, 0.0f, 1.0f);
    const float red = adjusted_y + (adjusted_cr - 0.5f) * red_from_cr;
    const float blue = adjusted_y + (adjusted_cb - 0.5f) * blue_from_cb;
    const float green =
        (adjusted_y - red * luma_r - blue * luma_b) * green_inverse;
    color[0] = clampf(red, 0.0f, 1.0f);
    color[1] = clampf(green, 0.0f, 1.0f);
    color[2] = clampf(blue, 0.0f, 1.0f);
}

extern "C" __global__ void panostitchkit_cpst_cylinder(
    const u16* __restrict__ slave, int slave_width, int slave_height,
    const u16* __restrict__ master, int master_width, int master_height,
    const unsigned char* __restrict__ seam, int seam_width, int seam_height,
    const float* __restrict__ factor00, const float* __restrict__ factor01,
    const float* __restrict__ alpha,
    const float* __restrict__ edge_factor00,
    const float* __restrict__ edge_factor01,
    const float* __restrict__ edge_alpha,
    int factor_width, int alpha_width, int edge_factor_width,
    int edge_alpha_width,
    const float* __restrict__ master_uv, const float* __restrict__ slave_uv,
    int mesh_width, int mesh_height,
    u16* __restrict__ dst, int output_width, int output_height,
    float stitch_width, float texture_scale, float ext_alpha_ratio,
    float edge_ext_alpha_ratio) {
    const int gx = blockIdx.x * blockDim.x + threadIdx.x;
    const int gy = blockIdx.y * blockDim.y + threadIdx.y;
    if (gx >= output_width || gy >= output_height) return;

    const float grid_col = ((float)gx + 0.5f) / (float)output_width *
                           (float)(mesh_width - 1);
    const float grid_row = ((float)gy + 0.5f) / (float)output_height *
                           (float)(mesh_height - 1);
    float mu, mv, su, sv;
    interpolateMeshAttribute(master_uv, mesh_width, mesh_height, grid_row,
                             grid_col, &mu, &mv);
    interpolateMeshAttribute(slave_uv, mesh_width, mesh_height, grid_row,
                             grid_col, &su, &sv);
    // model texcoord 就是网格的归一化坐标本身。
    const float model_u = grid_col / (float)(mesh_width - 1);
    const float model_v = grid_row / (float)(mesh_height - 1);

    const float lower_bound = 0.5f - stitch_width * 0.5f;
    const float upper_bound = 0.5f + stitch_width * 0.5f;
    float color[4];
    if (model_v < lower_bound) {
        const float uu = (su - 0.5f) / texture_scale + 0.5f;
        const float vv = (sv - 0.5f) / texture_scale + 0.5f;
        if (validUv(uu, vv)) {
            sampleHalfRgba(slave, slave_width, slave_height, uu, vv, color);
        } else {
            color[0] = 0.0f; color[1] = 0.0f; color[2] = 0.0f;
            color[3] = 1.0f;
        }
    } else if (model_v > upper_bound) {
        const float uu = (mu - 0.5f) / texture_scale + 0.5f;
        const float vv = (mv - 0.5f) / texture_scale + 0.5f;
        if (validUv(uu, vv)) {
            sampleHalfRgba(master, master_width, master_height, uu, vv,
                           color);
        } else {
            color[0] = 0.0f; color[1] = 0.0f; color[2] = 0.0f;
            color[3] = 1.0f;
        }
    } else {
        const float seam_v = (model_v - 0.5f) / stitch_width + 0.5f;
        if (validUv(model_u, seam_v)) {
            sampleUnorm8Rgba(seam, seam_width, seam_height, model_u, seam_v,
                             color);
        } else {
            color[0] = 0.0f; color[1] = 0.0f; color[2] = 0.0f;
            color[3] = 1.0f;
        }
    }

    if (ext_alpha_ratio > 0.0f && model_v > upper_bound &&
        model_v < upper_bound + ext_alpha_ratio) {
        const float alpha_position =
            1.0f - (model_v - upper_bound) / ext_alpha_ratio;
        const bool apply_edge = edge_ext_alpha_ratio > 0.0f &&
            model_v < upper_bound + edge_ext_alpha_ratio;
        const float edge_position = apply_edge
            ? 1.0f - (model_v - upper_bound) / edge_ext_alpha_ratio
            : 0.0f;
        applyCpst(color, model_u, alpha_position, factor01, factor_width,
                  alpha, alpha_width, 0, apply_edge, edge_position,
                  edge_factor01, edge_factor_width, edge_alpha,
                  edge_alpha_width, 0);
    } else if (ext_alpha_ratio > 0.0f &&
               model_v > lower_bound - ext_alpha_ratio &&
               model_v < lower_bound) {
        const float alpha_position =
            1.0f - (model_v - (lower_bound - ext_alpha_ratio)) /
                       ext_alpha_ratio;
        const bool apply_edge = edge_ext_alpha_ratio > 0.0f &&
            model_v > lower_bound - edge_ext_alpha_ratio;
        const float edge_position = apply_edge
            ? 1.0f - (model_v - (lower_bound - edge_ext_alpha_ratio)) /
                         edge_ext_alpha_ratio
            : 0.0f;
        applyCpst(color, model_u, alpha_position, factor00, factor_width,
                  alpha, alpha_width, 1, apply_edge, edge_position,
                  edge_factor00, edge_factor_width, edge_alpha,
                  edge_alpha_width, 1);
    }

    const int index = (gy * output_width + gx) * 4;
    for (int c = 0; c < 4; ++c) {
        dst[index + c] = floatToHalf(color[c]);
    }
}
)CUDA";

}  // namespace internal
}  // namespace panostitchkit

#endif  // PANOSTITCHKIT_SRC_GPU_COMPUTE_CUDA_KERNELS_HPP
