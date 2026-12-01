// SPDX-License-Identifier: LicenseRef-Proprietary
#include <metal_stdlib>
using namespace metal;

constexpr sampler fieldSampler(coord::normalized, s_address::repeat, t_address::clamp_to_edge,
                               filter::linear);
constexpr sampler eyeSampler(coord::normalized, s_address::repeat, t_address::clamp_to_zero, filter::linear);

float3 phase3Eye(texture2d<float> eye, float2 gid, float2 flow, float2 size) {
    float2 p = gid + flow * (size / float2(1920, 192));
    if (p.y < 0.0f || p.y >= size.y)
        return float3(0);
    p.x -= floor(p.x / size.x) * size.x;
    float2 uv = (rint(p * 32.0f) / 32.0f + 0.5f) / size;
    return floor(eye.sample(eyeSampler, uv).rgb * 255.0f + 0.5f) / 255.0f;
}

float3 phase3Layer(texture2d<float> up, texture2d<float> down, float4 flow, float w, uint2 p, float2 size) {
    float3 a = phase3Eye(up, float2(p), flow.xy, size);
    float3 b = phase3Eye(down, float2(p), flow.zw, size);
    if (p.y == 0)
        return a;
    if (p.y + 1 == uint(size.y))
        return b;
    return w * a + (1.0f - w) * b;
}

float3 phase3Gain(texture2d<float> gains, float2 uv, float falloff) {
    float3 g = gains.sample(fieldSampler, uv).rgb;
    float luma = 0.5f * (1.0f + fast::cos(M_PI_F * falloff));
    float chroma = 0.5f * (1.0f + fast::cos(M_PI_F * min(2.0f * falloff, 1.0f)));
    return g.g * luma + (g - g.g) * chroma;
}

kernel void phase3Blend(texture2d<float> up [[texture(0)]], texture2d<float> down [[texture(1)]],
                        texture2d<float> flow1 [[texture(2)]], texture2d<float> flow2 [[texture(3)]],
                        texture2d<float> weights [[texture(4)]], texture2d<float> gu [[texture(5)]],
                        texture2d<float> gd [[texture(6)]], texture2d<float, access::write> dst [[texture(7)]],
                        constant uint4 &params [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {
    uint2 size(up.get_width(), up.get_height());
    if (any(p >= size))
        return;
    float2 uv = (float2(p) + 0.5f) / float2(size);
    float3 w = weights.sample(fieldSampler, uv).rgb;
    float3 layer1 = phase3Layer(up, down, flow1.sample(fieldSampler, uv), w.x, p, float2(size));
    float3 layer2 = phase3Layer(up, down, flow2.sample(fieldSampler, uv), w.y, p, float2(size));
    float3 color = w.z * layer1 + (1.0f - w.z) * layer2;
    if (params.x) {
        uint seam = params.y, outer = params.z, top = (size.y - seam) / 2, end = top + seam,
             bottom = size.y - end;
        float2 fade(0);
        if (p.y < top && top > 1)
            fade = float(top - 1 - p.y) / float(top - 1) * float2(float(top) / float(top + outer), 1);
        if (p.y >= end && bottom > 1)
            fade = float(p.y - end) / float(bottom - 1) * float2(1, float(bottom) / float(bottom + outer));
        float2 guv(uv.x, (float(p.y) + 0.5f - float(top)) / float(seam));
        float wa = w.z * w.x + (1.0f - w.z) * w.y;
        color += wa * phase3Gain(gu, guv, fade.x);
        color += (1.0f - wa) * phase3Gain(gd, guv, fade.y);
    } else if (p.y == 0) {
        color = layer1;
    } else if (p.y + 1 == size.y) {
        color = layer2;
    }
    float3 qrgb = floor(clamp(color * 255.0f, 0.0f, 255.0f) + 0.5f) * (1.0f / 255.0f);
    dst.write(float4(qrgb, 1.0f), p);
}

float phase3Buffer(device const half *buf, uint channel, float2 pos, bool normalize) {
    float2 p = clamp(pos, float2(0), float2(1919, 191));
    uint2 a = uint2(floor(p)), b = min(a + 1, uint2(1919, 191));
    uint offset = channel * 1920 * 192;
    float4 v = float4(buf[offset + a.y * 1920 + a.x], buf[offset + a.y * 1920 + b.x],
                      buf[offset + b.y * 1920 + a.x], buf[offset + b.y * 1920 + b.x]);
    if (normalize)
        v = clamp(v * (1.0f / 255.0f), 0.0f, 1.0f);
    float2 t = p - float2(a);
    return mix(mix(v.x, v.y, t.x), mix(v.z, v.w, t.x), t.y);
}

kernel void phase3Gather(texture2d<float> f1 [[texture(0)]], texture2d<float> f2 [[texture(1)]],
                         texture2d<float> weights [[texture(2)]],
                         device const half *imgUp [[buffer(1)]], device const half *imgDn [[buffer(2)]],
                         device const half *maskUp [[buffer(3)]], device const half *maskDn [[buffer(4)]],
                         device half *resUp [[buffer(5)]], device half *resDn [[buffer(6)]],
                         uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= 768 || gid.y >= 58)
        return;
    bool lower = gid.y >= 29;
    uint2 p(gid.x, lower ? gid.y - 29 : gid.y);
    device const half *image = lower ? imgDn : imgUp;
    device const half *mask = lower ? maskDn : maskUp;
    device half *result = lower ? resDn : resUp;
    constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::linear);
    float2 pos =
        float2((p.x + 0.5f) * (1.0f / 768.0f) * 1920.0f, 59.0f + (p.y + 0.5f) * (1.0f / 29.0f) * 73.0f);
    float2 uv = (pos + 0.5f) / float2(1920, 192);
    float4 first = f1.sample(s, uv), second = f2.sample(s, uv);
    float2 a = pos + (lower ? first.zw : first.xy), b = pos + (lower ? second.zw : second.xy);
    float alpha = weights.sample(s, uv).z;
    bool valid =
        alpha * phase3Buffer(mask, 0, a, false) + (1.0f - alpha) * phase3Buffer(mask, 0, b, false) > 0.5f;
    for (uint c = 0; c < 3; c++) {
        float rgb =
            valid ? alpha * phase3Buffer(image, c, a, true) + (1.0f - alpha) * phase3Buffer(image, c, b, true)
                  : 0;
        result[(c * 29 + p.y) * 768 + p.x] = half(saturate(rgb));
    }
}

// 原版在独立派发中根据融合权重还原上、下边缘的未衰减 RGB 加数。
kernel void phase3Edges(texture2d<float> weights [[texture(0)]], texture2d<float> upperGain [[texture(1)]],
                        texture2d<float> lowerGain [[texture(2)]], constant uint4 &dims [[buffer(0)]],
                        device float4 *edges [[buffer(1)]], uint2 p [[thread_position_in_grid]]) {
    if (p.x >= dims.x || p.y >= 2)
        return;
    uint row = p.y == 0 ? 0 : dims.y - 1;
    uint top = (dims.y - dims.z) / 2, bottom = dims.y - dims.z - top;
    float start = dims.y - dims.z < 4 ? 0 : float(top) / float(top + dims.w);
    float2 uv = (float2(p.x, row) + 0.5f) / float2(dims.xy);
    float3 w = weights.sample(fieldSampler, uv).rgb;
    float weight = mix(w.y, w.x, w.z);
    float2 guv(uv.x, (float(row) + 0.5f - float(top)) / float(dims.z));
    float2 fade =
        p.y == 0 ? float2(start, 1.0f) : float2(1.0f, float(bottom) / max(float(bottom + dims.w), 1.0f));
    if ((p.y == 0 && top < 2) || (p.y == 1 && bottom < 2))
        fade = 0;
    float3 combined =
        weight * phase3Gain(upperGain, guv, fade.x) + (1.0f - weight) * phase3Gain(lowerGain, guv, fade.y);
    float luma = 0.5f * (1.0f + fast::cos(M_PI_F * start));
    float chroma = 0.5f * (1.0f + fast::cos(M_PI_F * min(2.0f * start, 1.0f)));
    float3 residual = chroma > 1.0e-6f ? (combined - combined.g) / chroma : float3(0);
    edges[p.y * dims.x + p.x] = float4(combined.g / max(luma, 1.0e-6f) + residual, 1);
}

// 按像素覆盖面积做整数盒积分。scale.xy/zw 分别是每个输出/输入像素在公共网格上的跨度。
void phase3PackEye(texture2d<float, access::read> eye, device half *rgb, device half *mask,
                   uint2 p, uint4 scale) {
    uint2 start = p * scale.xy, end = start + scale.xy;
    uint2 first = start / scale.zw;
    uint i = p.y * 1920 + p.x;
    constexpr uint plane = 1920 * 192;
    uint alpha = uint(rint(eye.read(first).a * 255.0f));
    mask[i] = half(alpha > 128u);
    uint3 value = 0;
    if (alpha != 0u) {
        uint2 limit = (end + scale.zw - 1u) / scale.zw;
        ulong3 sum = 0;
        for (uint y = first.y; y < limit.y; ++y) {
            uint wy = min(end.y, (y + 1) * scale.w) - max(start.y, y * scale.w);
            for (uint x = first.x; x < limit.x; ++x) {
                uint wx = min(end.x, (x + 1) * scale.z) - max(start.x, x * scale.z);
                uint3 sample = uint3(rint(eye.read(uint2(x, y)).rgb * 255.0f));
                sum += ulong3(sample * (wx * wy));
            }
        }
        uint area = scale.x * scale.y;
        value = uint3(sum / ulong(area));
        uint3 twiceRem = uint3(sum - ulong3(value) * ulong(area)) * 2u;
        value += select(uint3(0), uint3(1), (twiceRem > area) | ((twiceRem == area) & ((value & 1u) != 0u)));
    }
    rgb[i] = half(value.r);
    rgb[plane + i] = half(value.g);
    rgb[2 * plane + i] = half(value.b);
}

kernel void phase3PackEyes(texture2d<float, access::read> upper [[texture(0)]],
                           texture2d<float, access::read> lower [[texture(1)]],
                           constant uint4 &scale [[buffer(0)]],
                           device half *imgUp [[buffer(1)]], device half *imgDn [[buffer(2)]],
                           device half *maskUp [[buffer(3)]], device half *maskDn [[buffer(4)]],
                           uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= 1920 || gid.y >= 384)
        return;
    if (gid.y < 192)
        phase3PackEye(upper, imgUp, maskUp, gid, scale);
    else
        phase3PackEye(lower, imgDn, maskDn, gid - uint2(0, 192), scale);
}
