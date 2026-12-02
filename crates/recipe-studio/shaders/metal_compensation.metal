
#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)
struct P {
    uint w, h, sw, sh, top, roi, eye, red;
    float iw, ih, ish, ie;
    float offsets[4], factors[4];
    uint col_begin, col_count, optical_flow;
};
// Exact round-to-even of float32 * 255, without Metal double support. A float
// multiplication would first round the product and create false byte ties.
uchar quant(float x) {
    x = clamp(x, 0.0f, 1.0f);
    uint bits = as_type<uint>(x), e = (bits >> 23) & 255;
    if (e < 118)
        return 0;
    uint product = ((bits & 0x7fffff) | 0x800000) * 255;
    if (e == 118)
        return product > 0x80000000u ? 1 : 0;
    uint shift = 150 - e, n = product >> shift;
    uint fraction = product & ((1u << shift) - 1), midpoint = 1u << (shift - 1);
    return uchar(n + uint(fraction > midpoint || (fraction == midpoint && (n & 1))));
}
float halfNearest(float x) { return float(half(x)); }
float halfDown(float x) {
    ushort bits = as_type<ushort>(half(x));
    if (float(as_type<half>(bits)) > x)
        --bits;
    return float(as_type<half>(bits));
}
// Same fixed-point shared-exponent interpolation as the host's Metal sampler
// emulation; inputs are positive half values and the vertical fraction is zero.
float halfSample(float a, float b, uint fraction) {
    uint vals[2] = {as_type<uint>(a), as_type<uint>(b)};
    uint ws[2] = {(256 - fraction) * 256, fraction * 256};
    int shared = -1024;
    for (uint i = 0; i < 2; i++)
        if (vals[i] && ws[i])
            shared = max(shared, int((vals[i] >> 23) & 255) - 127 + (31 - int(clz(ws[i]))) - 15);
    if (shared == -1024)
        return 0;
    ulong acc = 0;
    for (uint i = 0; i < 2; i++)
        if (vals[i] && ws[i]) {
            ulong product = ulong((vals[i] & 0x7fffff) | 0x800000) * ulong(ws[i]);
            int shift = int((vals[i] >> 23) & 255) - 127 - shared;
            acc += shift >= 0 ? product << shift : (-shift >= 64 ? 0ul : product >> (-shift));
        }
    if (!acc)
        return 0;
    int highest = 63 - int(clz(acc)), exponent = highest + shared - 39;
    ulong significand = highest <= 23 ? acc << (23 - highest)
                                      : (acc >> (highest - 23)) + ((acc >> (highest - 24)) & 1ul);
    if (significand == 0x1000000ul) {
        significand >>= 1;
        ++exponent;
    }
    float value = as_type<float>((uint(exponent + 127) << 23) | (uint(significand) & 0x7fffff));
    ushort bits = as_type<ushort>(half(value));
    float rounded = float(as_type<half>(bits));
    if (rounded < value && value == (rounded + float(as_type<half>(ushort(bits + 1)))) * 0.5f)
        ++bits;
    return float(as_type<half>(bits));
}
kernel void crop(constant P &p [[buffer(0)]], device const uchar4 *input [[buffer(1)]],
                 device uchar4 *output [[buffer(2)]], uint2 g [[thread_position_in_grid]]) {
    if (g.x >= p.w || g.y >= p.h)
        return;
    float v = fma(float(p.roi) * (float(g.y) + 0.5f), p.ih, float(p.top)) * p.ish;
    float py = v * float(p.sh) - 0.5f, px = ((float(g.x) + 0.5f) * p.iw) * float(p.sw) - 0.5f;
    int x0 = int(floor(px)), y0 = int(floor(py));
    uint fx = uint(floor((px - float(x0)) * 256.0f + 0.5f));
    uint fy = uint(floor((py - float(y0)) * 256.0f + 0.5f));
    uint4 a = uint4(input[clamp(y0, 0, int(p.sh) - 1) * p.sw + clamp(x0, 0, int(p.sw) - 1)]);
    uint4 b = uint4(input[clamp(y0, 0, int(p.sh) - 1) * p.sw + clamp(x0 + 1, 0, int(p.sw) - 1)]);
    uint4 c = uint4(input[clamp(y0 + 1, 0, int(p.sh) - 1) * p.sw + clamp(x0, 0, int(p.sw) - 1)]);
    uint4 d =
        uint4(input[clamp(y0 + 1, 0, int(p.sh) - 1) * p.sw + clamp(x0 + 1, 0, int(p.sw) - 1)]);
    uint4 sum = (a * (256 - fx) + b * fx) * (256 - fy) + (c * (256 - fx) + d * fx) * fy;
    uchar4 out;
    for (uint k = 0; k < 4; k++)
        out[k] = quant(halfNearest(precise::divide(float((sum[k] + 2048) >> 12), 4080.0f)));
    output[g.y * p.w + g.x] = out;
}
float vertical(device const uchar4 *input, constant P &p, uint x, int y, uint k, float offset) {
    float at = float(y) + offset;
    int lo = int(floor(at));
    uint f = uint(floor((at - float(lo)) * 256.0f + 0.5f));
    uint a = input[clamp(lo, 0, int(p.h) - 1) * p.w + x][k];
    uint b = input[clamp(lo + 1, 0, int(p.h) - 1) * p.w + x][k];
    return precise::divide(float((a * (256 - f) + b * f + 8) >> 4), 4080.0f);
}
kernel void blurV(constant P &p [[buffer(0)]], device const uchar4 *input [[buffer(1)]],
                  device float4 *output [[buffer(2)]], uint2 g [[thread_position_in_grid]]) {
    if (g.x >= p.w || g.y >= p.h + 2)
        return;
    float4 out;
    for (uint k = 0; k < 4; k++) {
        float sum = vertical(input, p, g.x, int(g.y) - 1, k, 0) * p.factors[0];
        for (uint i = 1; i < 4; i++) {
            float pair = vertical(input, p, g.x, int(g.y) - 1, k, p.offsets[i]) +
                         vertical(input, p, g.x, int(g.y) - 1, k, -p.offsets[i]);
            sum = fma(pair, p.factors[i], sum);
        }
        out[k] = halfDown(sum);
    }
    output[g.y * p.w + g.x] = out;
}
float horizontal(device const float4 *input, constant P &p, uint x, uint y, uint k, float offset) {
    float at = float(x) + offset;
    int lo = int(floor(at));
    uint f = uint(floor((at - float(lo)) * 256.0f + 0.5f));
    return halfSample(input[(y + 1) * p.w + clamp(lo, 0, int(p.w) - 1)][k],
                      input[(y + 1) * p.w + clamp(lo + 1, 0, int(p.w) - 1)][k], f);
}
kernel void blurH(constant P &p [[buffer(0)]], device const float4 *input [[buffer(1)]],
                  device uchar4 *output [[buffer(2)]], uint2 g [[thread_position_in_grid]]) {
    if (g.x >= p.w || g.y >= p.h)
        return;
    uchar4 out;
    for (uint k = 0; k < 4; k++) {
        float sum = horizontal(input, p, g.x, g.y, k, 0) * p.factors[0];
        for (uint i = 1; i < 4; i++) {
            float pair = horizontal(input, p, g.x, g.y, k, p.offsets[i]) +
                         horizontal(input, p, g.x, g.y, k, -p.offsets[i]);
            sum = fma(pair, p.factors[i], sum);
        }
        out[k] = quant(sum);
    }
    output[g.y * p.w + g.x] = out;
}
// Same coordinate-seeded noise as edge_compensation_random_texel.
static uint noiseRound(uint s) {
    uint a = (((s << 13) ^ s) >> 19) ^ ((s << 12) & 0x99999000u);
    uint b = (((s << 2) ^ s) >> 25) | ((s << 4) & 0xffffff80u);
    uint c = (((s << 3) ^ s) >> 11) ^ ((s << 17) & 0x2fb00000u);
    return a ^ b ^ c ^ (s * 1664525u + 1013904223u);
}
static float opticalFlowNoise(uint x, uint y) {
    constexpr uint k = 1099087573u;
    uint seed = noiseRound(x*k) ^ (y*k);
    seed = noiseRound(seed) ^ (x*(y/10)*k);
    return float(noiseRound(seed)) * 0x1p-32f - 0.5f;
}
kernel void correct(constant P &p [[buffer(0)]], device const uchar4 *input [[buffer(1)]],
                    device uchar4 *output [[buffer(2)]], device const float *alpha [[buffer(3)]],
                    device const float *factors [[buffer(4)]],
                    device const float *edges [[buffer(5)]],
                    device const float *normalized [[buffer(6)]],
                    uint2 g [[thread_position_in_grid]]) {
    uint cols = p.col_count ? p.col_count : p.w;
    if (g.x >= cols || g.y >= p.h)
        return;
    uint x = (p.col_begin + g.x) % p.w;
    uint idx = g.y * p.w + x;
    uchar4 src = input[idx], out = uchar4(0);
    if (src.a < 253) {
        output[idx] = out;
        return;
    }
    float r = normalized[src[p.red]], green = normalized[src.g], b = normalized[src[2 - p.red]];
    float luma = fma(b, 0.114f, fma(green, 0.587f, r * 0.299f));
    float color[3] = {luma, fma(r - luma, 0.713f, 0.5f), fma(b - luma, 0.564f, 0.5f)};
    float weight = p.eye ? clamp(fma(-float(p.roi - p.h + g.y), p.ie, 1.0f), 0.0f, 1.0f)
                         : clamp(float(g.y) * p.ie, 0.0f, 1.0f);
    float t = float(g.y) * p.ie;
    if (p.optical_flow)
        weight = fma(weight, 0.7f, 0.3f);
    for (uint k = 0; k < 3; k++) {
        float adjusted = clamp((factors[x * 4 + k] * 100.0f) * color[k], 0.0f, 100.0f) * 0.01f;
        float mixed = fma(adjusted, alpha[g.y], fma(-color[k], alpha[g.y], color[k]));
        if (p.optical_flow && k == 0) {
            float noise = opticalFlowNoise(x, g.y);
            float amplitude = (1.0f-mixed)*(1.0f-mixed) * (1.0f/64.0f) * min(t, 1.0f-t);
            mixed = saturate(fma(amplitude, mixed > 0.5f ? noise : -noise, mixed));
        }
        color[k] = clamp(fma(weight, edges[x * 3 + k], mixed), 0.0f, 1.0f);
    }
    b = fma(color[2] - 0.5f, 1.7730495929718018f, color[0]);
    r = fma(color[1] - 0.5f, 1.4025245904922485f, color[0]);
    green = fma(r, -0.299f, fma(b, -0.114f, color[0])) * 1.7035775184631348f;
    out[p.red] = quant(r);
    out.g = quant(green);
    out[2 - p.red] = quant(b);
    out.a = src.a;
    output[idx] = out;
}

float3 blendColor(uchar4 src, uint eye, uint2 g, constant P &p,
 device const float* alpha, device const float* factors, device const float* edges,
 device const float* normalized) {
 if(p.top && normalized[src.a]<0.99f)return float3(0);
 float r=normalized[src[p.red]], green=normalized[src.g], b=normalized[src[2-p.red]];
 float luma=fma(b,0.114f,fma(green,0.587f,r*0.299f));
 float3 c=float3(luma,fma(r-luma,0.713f,0.5f),fma(b-luma,0.564f,0.5f));
 int offset=int(p.roi)-int(p.h)+int(g.y);
 float ew=eye ? (offset<0?0.0f:1.0f-clamp(float(offset)*p.ie,0.0f,1.0f)) : clamp(float(g.y)*p.ie,0.0f,1.0f);
 for(uint k=0;k<3;k++) {
  float gain=factors[g.x*4+k];
  float product=eye ? (gain*100.0f)*c[k] : gain*(100.0f*c[k]);
  float adjusted=clamp(product,0.0f,100.0f)*0.01f;
  float mixed=fma(adjusted,alpha[g.y],fma(-c[k],alpha[g.y],c[k]));
  c[k]=clamp(fma(ew,edges[g.x*3+k],mixed),0.0f,1.0f);
 }
 b=fma(c.z-0.5f,1.7730495929718018f,c.x);
 r=fma(c.y-0.5f,1.4025245904922485f,c.x);
 green=fma(r,-0.299f,fma(b,-0.114f,c.x))*1.7035775184631348f;
 float3 rgb;rgb[p.red]=r;rgb.g=green;rgb[2-p.red]=b;return rgb;
}
kernel void compensatedBlend(constant P &p [[buffer(0)]],
 device const uchar4* first [[buffer(1)]],device const uchar4* second [[buffer(2)]],
 device uchar4* output [[buffer(3)]],device const float4* ramps [[buffer(4)]],
 device const float* alpha0 [[buffer(5)]],device const float* alpha1 [[buffer(6)]],
 device const float* factors0 [[buffer(7)]],device const float* factors1 [[buffer(8)]],
 device const float* edges0 [[buffer(9)]],device const float* edges1 [[buffer(10)]],
 device const float* normalized [[buffer(11)]],uint2 g [[thread_position_in_grid]]) {
 if(g.x>=p.w||g.y>=p.h)return;
 float4 ramp=ramps[g.x];
 float weight=float(g.y)<ramp.x ? 1.0f : float(g.y)>ramp.y ? 0.0f : fma(-(float(g.y)-ramp.x),ramp.z,1.0f);
 float3 a=blendColor(first[g.y*p.w+g.x],0,g,p,alpha0,factors0,edges0,normalized);
 float3 b=blendColor(second[g.y*p.w+g.x],1,g,p,alpha1,factors1,edges1,normalized);
 float3 rgb=fma(a,weight,fma(-b,weight,b));
 output[g.y*p.w+g.x]=uchar4(quant(rgb.r),quant(rgb.g),quant(rgb.b),255);
}
