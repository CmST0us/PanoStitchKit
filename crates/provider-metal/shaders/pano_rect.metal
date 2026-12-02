
#include <metal_stdlib>
using namespace metal;

struct PanoRectRasterData {
    float4 position [[position]];
    float2 master_uv;
    float2 slave_uv;
};

vertex PanoRectRasterData panostitchkit_pano_rect_vertex(
    device const float4* positions [[buffer(0)]],
    device const float2* master_uv [[buffer(1)]],
    device const float2* slave_uv [[buffer(2)]],
    constant float& band_height [[buffer(3)]],
    uint vertex_id [[vertex_id]]) {
    PanoRectRasterData output;
    output.position = positions[vertex_id];
    output.position.y /= band_height;
    output.master_uv = master_uv[vertex_id];
    output.slave_uv = slave_uv[vertex_id];
    return output;
}

struct PanoRectMrtOutput {
    float4 upper [[color(0)]];
    float4 lower [[color(1)]];
};

#ifndef PANOSTITCHKIT_VALID_UV
#define PANOSTITCHKIT_VALID_UV
inline bool panostitchkit_valid_uv(float2 uv) {
    return all(isfinite(uv)) &&
           all(uv >= float2(0.0f)) && all(uv <= float2(1.0f));
}
#endif

fragment PanoRectMrtOutput panostitchkit_pano_rect_fragment(
    PanoRectRasterData input [[stage_in]],
    texture2d<half, access::sample> master [[texture(0)]],
    texture2d<half, access::sample> slave [[texture(1)]],
    texture2d<half, access::sample> master_mask [[texture(2)]],
    texture2d<half, access::sample> slave_mask [[texture(3)]],
    constant int2& effect_control [[buffer(0)]]) {
    constexpr sampler linear_clamp_sampler(
        coord::normalized, address::clamp_to_edge, filter::linear);
    // Preserve the native padding-coordinate round trip even for zero padding.
    // (uv - .5) + .5 has observable sampling rounding on real P010 frames.
    const float scale = 1.0f - float(effect_control.y) * 2.0f / float(effect_control.x);
    const float2 master_uv = (input.master_uv - .5f) / scale + .5f;
    const float2 slave_uv = (input.slave_uv - .5f) / scale + .5f;
    PanoRectMrtOutput output;
    output.upper = float4(0.0f);
    output.lower = float4(0.0f);
    if (panostitchkit_valid_uv(slave_uv)) {
        const half4 raw = slave.sample(linear_clamp_sampler, slave_uv);
        const half alpha =
            slave_mask.sample(linear_clamp_sampler, slave_uv).r;
        output.upper = float4(float3(raw.rgb), float(alpha));
    }
    if (panostitchkit_valid_uv(master_uv)) {
        const half4 raw = master.sample(linear_clamp_sampler, master_uv);
        const half alpha =
            master_mask.sample(linear_clamp_sampler, master_uv).r;
        output.lower = float4(float3(raw.rgb), float(alpha));
    }
    return output;
}
