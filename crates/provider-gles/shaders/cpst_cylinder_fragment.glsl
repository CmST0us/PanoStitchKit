#version 310 es
precision highp float;
precision highp int;
precision highp sampler2D;
in vec2 v_master_uv;
in vec2 v_slave_uv;
in vec2 v_model_uv;
out vec4 out_color;

uniform highp sampler2D slave_texture;
uniform highp sampler2D master_texture;
uniform highp sampler2D seam_texture;
uniform highp sampler2D factor00_texture;
uniform highp sampler2D factor01_texture;
uniform highp sampler2D alpha_texture;
uniform highp sampler2D edge_factor00_texture;
uniform highp sampler2D edge_factor01_texture;
uniform highp sampler2D edge_alpha_texture;

uniform float stitch_width;
uniform float texture_scale;
uniform float ext_alpha_ratio;
uniform float edge_ext_alpha_ratio;
uniform int factor_width;
uniform int alpha_width;
uniform int edge_factor_width;
uniform int edge_alpha_width;

bool validUv(vec2 uv) {
    return !any(isinf(uv)) && !any(isnan(uv)) &&
           all(greaterThanEqual(uv, vec2(0.0))) &&
           all(lessThanEqual(uv, vec2(1.0)));
}

vec4 sampleRow1D(highp sampler2D tex, float u, int width) {
    float coord = u * float(width) - 0.5;
    float base = floor(coord);
    float weight = coord - base;
    int i0 = clamp(int(base), 0, width - 1);
    int i1 = clamp(int(base) + 1, 0, width - 1);
    return mix(texelFetch(tex, ivec2(i0, 0), 0),
               texelFetch(tex, ivec2(i1, 0), 0), weight);
}

const vec3 kLuma = vec3(0.29899999499320984,
                        0.5870000123977661,
                        0.11400000005960464);

vec4 applyCpst(vec4 color,
               float posx,
               float alpha_position,
               highp sampler2D factor_texture,
               int factor_texture_width,
               int alpha_channel,
               bool apply_edge,
               float edge_alpha_position,
               highp sampler2D edge_factor_texture,
               int edge_factor_texture_width,
               int edge_alpha_channel) {
    const float cr100_scale = 71.30000305175781;
    const float cb100_scale = 56.400001525878906;
    const float cr_scale = 0.71299999952316284;
    const float cb_scale = 0.56400001049041748;
    const float hundred_inverse = 0.009999999776482582;
    const float red_from_cr = 1.4025245904922485;
    const float blue_from_cb = 1.7730495929718018;
    const float green_inverse = 1.7035775184631348;

    vec3 original = color.rgb;
    float luminance = dot(original, kLuma);
    float y100 = luminance * 100.0;
    float cr100 = (original.r - luminance) * cr100_scale + 50.0;
    float cb100 = (original.b - luminance) * cb100_scale + 50.0;
    vec3 factor =
        sampleRow1D(factor_texture, posx, factor_texture_width).rgb;
    float corrected_y = min(y100 * factor.r, 100.0) * hundred_inverse;
    float corrected_cr = min(cr100 * factor.g, 100.0);
    float corrected_cb = min(cb100 * factor.b, 100.0);
    float corrected_red = corrected_y - 0.70126229524612427 +
        corrected_cr * 0.014025245793163776;
    float corrected_blue = corrected_y - 0.88652479648590088 +
        corrected_cb * 0.017730494961142540;
    float corrected_green =
        (corrected_y - corrected_red * kLuma.r -
         corrected_blue * kLuma.b) * green_inverse;
    vec4 alpha_texel =
        sampleRow1D(alpha_texture, alpha_position, alpha_width);
    float alpha = alpha_channel == 0 ? alpha_texel.r : alpha_texel.g;
    color.rgb = vec3(alpha) *
        (vec3(corrected_red, corrected_green, corrected_blue) - original) +
        original;
    if (!apply_edge) {
        return color;
    }

    vec4 edge_alpha_texel =
        sampleRow1D(edge_alpha_texture, edge_alpha_position, edge_alpha_width);
    float edge_alpha =
        edge_alpha_channel == 0 ? edge_alpha_texel.r : edge_alpha_texel.g;
    float edge_luminance = dot(color.rgb, kLuma);
    float edge_cr = (color.r - edge_luminance) * cr_scale + 0.5;
    float edge_cb = (color.b - edge_luminance) * cb_scale + 0.5;
    vec3 edge_factor =
        sampleRow1D(edge_factor_texture, posx, edge_factor_texture_width).rgb;
    float adjusted_y =
        clamp(edge_luminance + edge_factor.r * edge_alpha, 0.0, 1.0);
    float adjusted_cr = clamp(edge_cr + edge_factor.g * edge_alpha, 0.0, 1.0);
    float adjusted_cb = clamp(edge_cb + edge_factor.b * edge_alpha, 0.0, 1.0);
    float red = adjusted_y + (adjusted_cr - 0.5) * red_from_cr;
    float blue = adjusted_y + (adjusted_cb - 0.5) * blue_from_cb;
    float green =
        (adjusted_y - red * kLuma.r - blue * kLuma.b) * green_inverse;
    color.rgb = clamp(vec3(red, green, blue), 0.0, 1.0);
    return color;
}

void main() {
    float lower = 0.5 - stitch_width * 0.5;
    float upper = 0.5 + stitch_width * 0.5;
    float model_v = v_model_uv.y;
    vec4 color;
    if (model_v < lower) {
        vec2 uv = (v_slave_uv - 0.5) / texture_scale + 0.5;
        color = validUv(uv) ? texture(slave_texture, uv)
                            : vec4(0.0, 0.0, 0.0, 1.0);
    } else if (model_v > upper) {
        vec2 uv = (v_master_uv - 0.5) / texture_scale + 0.5;
        color = validUv(uv) ? texture(master_texture, uv)
                            : vec4(0.0, 0.0, 0.0, 1.0);
    } else {
        float seam_v = (model_v - 0.5) / stitch_width + 0.5;
        vec2 uv = vec2(v_model_uv.x, seam_v);
        color = validUv(uv) ? texture(seam_texture, uv)
                            : vec4(0.0, 0.0, 0.0, 1.0);
    }

    if (ext_alpha_ratio > 0.0 && model_v > upper &&
        model_v < upper + ext_alpha_ratio) {
        float alpha_position = 1.0 - (model_v - upper) / ext_alpha_ratio;
        bool apply_edge = edge_ext_alpha_ratio > 0.0 &&
            model_v < upper + edge_ext_alpha_ratio;
        float edge_position = apply_edge
            ? 1.0 - (model_v - upper) / edge_ext_alpha_ratio
            : 0.0;
        color = applyCpst(color, v_model_uv.x, alpha_position,
                          factor01_texture, factor_width, 0,
                          apply_edge, edge_position,
                          edge_factor01_texture, edge_factor_width, 0);
    } else if (ext_alpha_ratio > 0.0 &&
               model_v > lower - ext_alpha_ratio && model_v < lower) {
        float alpha_position = 1.0 -
            (model_v - (lower - ext_alpha_ratio)) / ext_alpha_ratio;
        bool apply_edge = edge_ext_alpha_ratio > 0.0 &&
            model_v > lower - edge_ext_alpha_ratio;
        float edge_position = apply_edge
            ? 1.0 - (model_v - (lower - edge_ext_alpha_ratio)) /
                edge_ext_alpha_ratio
            : 0.0;
        color = applyCpst(color, v_model_uv.x, alpha_position,
                          factor00_texture, factor_width, 1,
                          apply_edge, edge_position,
                          edge_factor00_texture, edge_factor_width, 1);
    }
    out_color = color;
}
