// Experimental source-owned translation of the pinned 1.2.11 global rotation AIR.
// Native differential tests still fail; not wired into the production SDK.
R"METAL(
#include <metal_stdlib>
using namespace metal;
struct GlobalRaster {
    float4 clipSpacePosition [[position]];
    float3 modelPosition;
    float2 texCoordinate00;
};
vertex GlobalRaster psk_global_vertex(
    device const float4* positions [[buffer(0)]],
    device const float2* coordinates [[buffer(1)]],
    uint index [[vertex_id]]) {
    return {positions[index], positions[index].xyz, coordinates[index]};
}
inline float2 psk_sphere_rotate(float2 uv, constant float3x3& rotation) {
    constexpr float pi = 3.141592502593994f;
    constexpr float two_pi = 6.283185005187988f;
    float theta = uv.y * pi;
    float longitude = two_pi - uv.x * two_pi;
    float st = sin(theta);
    float3 direction = float3(cos(longitude) * st, sin(longitude) * st, cos(theta));
    float3 rotated = rotation * direction;
    rotated *= rsqrt(dot(rotated, rotated));
    float angle = atan2(rotated.y, rotated.x);
    float shifted = angle + pi;
    if (shifted < 0.f) shifted = angle + 9.42477798461914f;
    else if (shifted > two_pi) shifted = angle - pi;
    return float2(shifted * 0.1591549515724182f,
                  acos(rotated.z) * 0.3183099031448364f);
}
fragment float4 psk_global_fragment(
    GlobalRaster in [[stage_in]],
    texture2d<half> input [[texture(0)]],
    constant float3x3& rotation [[buffer(0)]],
    constant float2& output_size [[buffer(1)]]) {
    constexpr sampler linear_clamp(coord::normalized, address::clamp_to_edge, filter::linear);
    float2 uv = in.texCoordinate00;
    if (output_size.x > 0.f && output_size.y > 0.f) {
        float half_width = output_size.x * .5f;
        volatile float adjusted = ((half_width - output_size.y) * .5f + output_size.y * uv.y) / half_width;
        uv.y = adjusted;
    }
    return float4(input.sample(linear_clamp, psk_sphere_rotate(uv, rotation)));
}
)METAL"
