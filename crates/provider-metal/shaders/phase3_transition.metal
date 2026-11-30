// SPDX-License-Identifier: LicenseRef-Proprietary
#ifndef PSK_PHASE3_TRANSITION_METAL
#define PSK_PHASE3_TRANSITION_METAL
#include <metal_stdlib>
using namespace metal;

// Phase 3 的加性校色。接缝内部已由融合阶段处理，外侧沿纵向分别衰减灰度与色差。
inline float3 psk_phase3_transition(float3 rgb, float2 uv, float seamWidth, float extent,
                                    texture2d<float> top, texture2d<float> bottom,
                                    texture2d<float> interval, float weight) {
    float distance = abs(uv.y - 0.5f) - 0.5f * seamWidth;
    if (distance <= 0 || distance >= extent || weight <= 0) return rgb;
    constexpr sampler linear(coord::normalized, address::clamp_to_edge, filter::linear);
    float2 range = interval.read(uint2(0)).rg;
    float t = saturate(range.x + range.y * (distance / extent));
    float2 fade = 0.5f * (1.0f + fast::cos(M_PI_F * float2(t, min(2*t, 1.0f))));
    float2 coord(uv.x, 0.5f);
    float3 gain = uv.y < 0.5f ? top.sample(linear, coord).rgb : bottom.sample(linear, coord).rgb;
    return mix(rgb, saturate(rgb + gain.g * fade.x + (gain - gain.g) * fade.y), weight);
}
#endif
