
#include <metal_stdlib>
using namespace metal;

#ifndef PANOSTITCHKIT_VALID_UV
#define PANOSTITCHKIT_VALID_UV
inline bool panostitchkit_valid_uv(float2 uv) {
    return all(isfinite(uv)) &&
           all(uv >= float2(0.0f)) && all(uv <= float2(1.0f));
}
#endif


struct CylinderRasterData {
    float4 position [[position]];
    // Native Cylinder interpolates model position separately from model UV.
    // Replacing (position.x + 1) / 2 with UV.x changes CPST sampling on dense grids.
    float3 model_position;
    float2 master_uv;
    float2 slave_uv;
    float2 model_uv;
};

vertex CylinderRasterData panostitchkit_cylinder_vertex(
    device const float4* positions [[buffer(0)]],
    device const float2* master_uv [[buffer(1)]],
    device const float2* slave_uv [[buffer(2)]],
    device const float2* model_uv [[buffer(3)]],
    uint vertex_id [[vertex_id]]) {
    CylinderRasterData output;
    output.position = positions[vertex_id];
    output.model_position = positions[vertex_id].xyz;
    output.master_uv = master_uv[vertex_id];
    output.slave_uv = slave_uv[vertex_id];
    output.model_uv = model_uv[vertex_id];
    return output;
}

struct CpstCylinderParams {
    uint phase3;
    float stitch_width;
    float texture_scale;
    float ext_alpha_ratio;
    float edge_ext_alpha_ratio;
};

// Sample in float through the blend. The half-float render target performs the final rounding.
fragment float4 panostitchkit_ordinary_cylinder_fragment(
    CylinderRasterData input [[stage_in]],
    texture2d<float, access::sample> slave [[texture(0)]],
    texture2d<float, access::sample> master [[texture(1)]],
    texture2d<float, access::sample> seam [[texture(2)]],
    constant CpstCylinderParams& params [[buffer(0)]]) {
    constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::linear);
    const float lower = 0.5f - params.stitch_width * 0.5f;
    const float upper = 0.5f + params.stitch_width * 0.5f;
    const float v = input.model_uv.y;
    if (v < lower) {
        const float2 uv = (input.slave_uv - 0.5f) / params.texture_scale + 0.5f;
        return panostitchkit_valid_uv(uv) ? slave.sample(s, uv) : float4(0, 0, 0, 1);
    }
    if (v > upper) {
        const float2 uv = (input.master_uv - 0.5f) / params.texture_scale + 0.5f;
        return panostitchkit_valid_uv(uv) ? master.sample(s, uv) : float4(0, 0, 0, 1);
    }
    const float2 uv(input.model_uv.x, (v - 0.5f) / params.stitch_width + 0.5f);
    return panostitchkit_valid_uv(uv) ? seam.sample(s, uv) : float4(0, 0, 0, 1);
}

inline float4 panostitchkit_apply_cpst(
    float4 color,
    float posx,
    float alpha_position,
    texture2d<float, access::sample> factor_texture,
    texture2d<float, access::sample> alpha_texture,
    uint alpha_channel,
    bool apply_edge,
    float edge_alpha_position,
    texture2d<float, access::sample> edge_factor_texture,
    texture2d<float, access::sample> edge_alpha_texture,
    uint edge_alpha_channel,
    sampler linear_clamp_sampler) {
    constexpr float3 luma = float3(
        0.29899999499320984f,
        0.5870000123977661f,
        0.11400000005960464f);
    constexpr float cr100_scale = 71.30000305175781f;
    constexpr float cb100_scale = 56.400001525878906f;
    constexpr float cr_scale = 0.71299999952316284f;
    constexpr float cb_scale = 0.56400001049041748f;
    constexpr float hundred_inverse = 0.009999999776482582f;
    constexpr float red_from_cr = 1.4025245904922485f;
    constexpr float blue_from_cb = 1.7730495929718018f;
    constexpr float green_inverse = 1.7035775184631348f;

    const float3 original = color.rgb;
    const float luminance = dot(original, luma);
    const float y100 = luminance * 100.0f;
    const float cr100 =
        (original.r - luminance) * cr100_scale + 50.0f;
    const float cb100 =
        (original.b - luminance) * cb100_scale + 50.0f;
    const float3 factor = factor_texture.sample(
        linear_clamp_sampler, float2(posx, 0.5f)).rgb;
    const float corrected_y = min(y100 * factor.r, 100.0f) *
        hundred_inverse;
    const float corrected_cr = min(cr100 * factor.g, 100.0f);
    const float corrected_cb = min(cb100 * factor.b, 100.0f);
    const float corrected_red = corrected_y - 0.70126229524612427f +
        corrected_cr * 0.014025245793163776f;
    const float corrected_blue = corrected_y - 0.88652479648590088f +
        corrected_cb * 0.017730494961142540f;
    const float corrected_green =
        (corrected_y - corrected_red * luma.r -
         corrected_blue * luma.b) * green_inverse;
    const float alpha = alpha_texture.sample(
        linear_clamp_sampler, float2(alpha_position, 0.5f))[alpha_channel];
    // Preserve the native AIR mix intrinsic, including its rounding behavior.
    color.rgb = mix(
        original,
        float3(corrected_red, corrected_green, corrected_blue),
        float3(alpha));
    if (!apply_edge) return color;

    const float edge_alpha = edge_alpha_texture.sample(
        linear_clamp_sampler,
        float2(edge_alpha_position, 0.5f))[edge_alpha_channel];
    const float edge_luminance = dot(color.rgb, luma);
    const float edge_cr =
        (color.r - edge_luminance) * cr_scale + 0.5f;
    const float edge_cb =
        (color.b - edge_luminance) * cb_scale + 0.5f;
    const float3 edge_factor = edge_factor_texture.sample(
        linear_clamp_sampler, float2(posx, 0.5f)).rgb;
    const float adjusted_y = clamp(
        edge_luminance + edge_factor.r * edge_alpha, 0.0f, 1.0f);
    const float adjusted_cr = clamp(
        edge_cr + edge_factor.g * edge_alpha, 0.0f, 1.0f);
    const float adjusted_cb = clamp(
        edge_cb + edge_factor.b * edge_alpha, 0.0f, 1.0f);
    const float red = adjusted_y +
        (adjusted_cr - 0.5f) * red_from_cr;
    const float blue = adjusted_y +
        (adjusted_cb - 0.5f) * blue_from_cb;
    const float green =
        (adjusted_y - red * luma.r - blue * luma.b) * green_inverse;
    color.rgb = clamp(float3(red, green, blue), 0.0f, 1.0f);
    return color;
}

fragment float4 panostitchkit_cpst_cylinder_fragment(
    CylinderRasterData input [[stage_in]],
    texture2d<float, access::sample> slave [[texture(0)]],
    texture2d<float, access::sample> master [[texture(1)]],
    texture2d<float, access::sample> seam [[texture(2)]],
    texture2d<float, access::sample> factor00 [[texture(3)]],
    texture2d<float, access::sample> factor01 [[texture(4)]],
    texture2d<float, access::sample> alpha [[texture(5)]],
    texture2d<float, access::sample> mean_gray [[texture(6)]],
    texture2d<float, access::sample> edge_factor00 [[texture(7)]],
    texture2d<float, access::sample> edge_factor01 [[texture(8)]],
    texture2d<float, access::sample> edge_alpha [[texture(9)]],
    constant CpstCylinderParams& params [[buffer(0)]]) {
    constexpr sampler linear_clamp_sampler(
        coord::normalized, address::clamp_to_edge, filter::linear);
    const float lower = 0.5f - params.stitch_width * 0.5f;
    const float upper = 0.5f + params.stitch_width * 0.5f;
    const float model_v = input.model_uv.y;
    float4 color;
    if (model_v < lower) {
        const float2 uv =
            (input.slave_uv - 0.5f) / params.texture_scale + 0.5f;
        color = panostitchkit_valid_uv(uv)
            ? float4(slave.sample(linear_clamp_sampler, uv))
            : float4(0.0f, 0.0f, 0.0f, 1.0f);
    } else if (model_v > upper) {
        const float2 uv =
            (input.master_uv - 0.5f) / params.texture_scale + 0.5f;
        color = panostitchkit_valid_uv(uv)
            ? float4(master.sample(linear_clamp_sampler, uv))
            : float4(0.0f, 0.0f, 0.0f, 1.0f);
    } else {
        const float seam_v =
            (model_v - 0.5f) / params.stitch_width + 0.5f;
        const float2 uv = float2(input.model_uv.x, seam_v);
        color = panostitchkit_valid_uv(uv)
            ? float4(seam.sample(linear_clamp_sampler, uv))
            : float4(0.0f, 0.0f, 0.0f, 1.0f);
    }

    // mean-gray 是正式 texture 3，但该 fragment 不读取；保持绑定槽位，
    // payload 仍在 Host 侧完整校验和上传。
    if (params.phase3) {
        color.rgb = psk_phase3_transition(color.rgb, input.model_uv, params.stitch_width,
            params.ext_alpha_ratio, factor00, factor01, alpha, 1.0f);
        return color;
    }
    (void)mean_gray;
    if (params.ext_alpha_ratio > 0.0f &&
        model_v > upper &&
        model_v < upper + params.ext_alpha_ratio) {
        const float alpha_position = 1.0f -
            (model_v - upper) / params.ext_alpha_ratio;
        const bool apply_edge = params.edge_ext_alpha_ratio > 0.0f &&
            model_v < upper + params.edge_ext_alpha_ratio;
        const float edge_position = apply_edge
            ? 1.0f - (model_v - upper) /
                params.edge_ext_alpha_ratio
            : 0.0f;
        color = panostitchkit_apply_cpst(
            color, (input.model_position.x + 1.0f) * 0.5f, alpha_position,
            factor01, alpha, 0u, apply_edge, edge_position,
            edge_factor01, edge_alpha, 0u, linear_clamp_sampler);
    } else if (params.ext_alpha_ratio > 0.0f &&
               model_v > lower - params.ext_alpha_ratio &&
               model_v < lower) {
        const float alpha_position = 1.0f -
            (model_v - (lower - params.ext_alpha_ratio)) /
                params.ext_alpha_ratio;
        const bool apply_edge = params.edge_ext_alpha_ratio > 0.0f &&
            model_v > lower - params.edge_ext_alpha_ratio;
        const float edge_position = apply_edge
            ? 1.0f -
                (model_v - (lower - params.edge_ext_alpha_ratio)) /
                    params.edge_ext_alpha_ratio
            : 0.0f;
        color = panostitchkit_apply_cpst(
            color, (input.model_position.x + 1.0f) * 0.5f, alpha_position,
            factor00, alpha, 1u, apply_edge, edge_position,
            edge_factor00, edge_alpha, 1u, linear_clamp_sampler);
    }
    return color;
}
