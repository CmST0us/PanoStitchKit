
#include <metal_stdlib>
using namespace metal;

// ---------------------------------------------------------------------------
// DirectReframe & Direct-P010 PanoRect Metal Compute Kernels
//
// 从第一性原理出发，将「Cylinder + GlobalRotation + Reframe + P010Encode」合并为
// 单个 Compute Pass，并支持直接采样 VideoToolbox 产出的零拷贝 P010 双平面（R16Unorm +
// RG16Unorm），彻底消除 3840x3840 RGBA16F 与 8K ERP 中间纹理落地。
// ---------------------------------------------------------------------------

struct PskDrBt709 {
    float4 ycbcr_to_r;
    float4 ycbcr_to_g;
    float4 ycbcr_to_b;
    float4 rgb_to_y;
    float4 rgb_to_cb;
    float4 rgb_to_cr;
    float4 decode_code;
    float4 encode_code;
    float4 code_limits;
    uint4  storage;
};

struct PskDrUniforms {
    // 行主序 M_reframe = M_global * B * R_view；w 分量分别打包 scale_x、scale_y、aspect。
    float4 m_row0;
    float4 m_row1;
    float4 m_row2;
    // x = out_width, y = out_height,
    // z = projection (0=Perspective/GeneralPerspective, 1=Equidistant, 2=Stereographic, 3=Natural),
    // w = flags:
    //   bit 0 (1): has_seam（本帧是否采样 seam）
    //   bit 1 (2): p010_eyes（输入双眼是否为原生 P010 双平面）
    //   bit 2 (4): has_slave（副目有效）
    //   bit 3 (8): has_master（主目有效）
    uint4  dims_proj;
    // x = mesh_width, y = mesh_height, z = 0, w = 0
    uint4  mesh_dims;
    // x = stitch_width, y = texture_scale, z = ext_alpha_ratio, w = edge_ext_alpha_ratio
    float4 stitch_params;
    // x = cpst_weight, y = half_fov_rad, z = stereo_scale, w = eyez (0..1)
    float4 blend_params;
    PskDrBt709 bt709;
    PskDrBt709 encode_ycbcr;
};

struct PskDrPanoRectUniforms {
    // x = seam_width, y = seam_height, z = panorama_height, w = first_row
    uint4  output_dims;
    // x = mesh_width, y = mesh_height, z = col_begin, w = col_end
    uint4  mesh_roi;
    // x = effect_control.x (width), y = effect_control.y (padding), z = 0, w = 0
    int4   effect_control;
    PskDrBt709 bt709;
};

inline float psk_dr_dot3(float4 row, float a, float b, float c) {
    return fma(row.z, c, fma(row.y, b, row.x * a));
}

inline float psk_dr_clip_unit(float v) {
    if (isnan(v) || v <= 0.0f) {
        return 0.0f;
    }
    if (v >= 1.0f) {
        return 1.0f;
    }
    return v;
}

inline bool psk_dr_valid_uv(float2 uv) {
    return all(isfinite(uv)) && all(uv >= float2(0.0f)) && all(uv <= float2(1.0f));
}

inline float2 psk_dr_sample_grid(
    device const float2* grid,
    uint grid_w,
    uint grid_h,
    float u,
    float v) {
    float fx = clamp(u, 0.0f, 1.0f) * float(grid_w - 1u);
    float fy = clamp(v, 0.0f, 1.0f) * float(grid_h - 1u);
    uint x0 = min(uint(floor(fx)), grid_w - 1u);
    uint y0 = min(uint(floor(fy)), grid_h - 1u);
    uint x1 = min(x0 + 1u, grid_w - 1u);
    uint y1 = min(y0 + 1u, grid_h - 1u);
    float tx = fx - float(x0);
    float ty = fy - float(y0);
    uint r0 = y0 * grid_w;
    uint r1 = y1 * grid_w;
    float2 top = mix(grid[r0 + x0], grid[r0 + x1], tx);
    float2 bot = mix(grid[r1 + x0], grid[r1 + x1], tx);
    return mix(top, bot, ty);
}

inline float psk_dr_unorm_max(uint4 storage) {
    return (storage.z != 0u) ? float(storage.z) : 65535.0f;
}

// 直接从 VideoToolbox 原生半平面（P010: R16Unorm+RG16Unorm 或 NV12: R8Unorm+RG8Unorm）
// 硬件双线性采样并按给定色彩矩阵/量化范围转 RGB。
inline float3 psk_dr_sample_p010_linear(
    texture2d<float, access::sample> y_plane,
    texture2d<float, access::sample> cbcr_plane,
    float2 uv,
    constant PskDrBt709& p,
    sampler lin) {
    float unorm_to_code = psk_dr_unorm_max(p.storage) / float(1u << p.storage.x);
    float y_code = clamp(y_plane.sample(lin, uv).r * unorm_to_code, p.code_limits.x, p.code_limits.y);
    float2 cbcr_raw = cbcr_plane.sample(lin, uv).rg * unorm_to_code;
    float cb_code = clamp(cbcr_raw.x, p.code_limits.z, p.code_limits.w);
    float cr_code = clamp(cbcr_raw.y, p.code_limits.z, p.code_limits.w);

    float y = (y_code - p.decode_code.x) * p.decode_code.y;
    float cb = (cb_code - p.decode_code.z) * p.decode_code.w;
    float cr = (cr_code - p.decode_code.z) * p.decode_code.w;
    return float3(
        psk_dr_clip_unit(psk_dr_dot3(p.ycbcr_to_r, y, cb, cr)),
        psk_dr_clip_unit(psk_dr_dot3(p.ycbcr_to_g, y, cb, cr)),
        psk_dr_clip_unit(psk_dr_dot3(p.ycbcr_to_b, y, cb, cr)));
}

inline float3 psk_dr_sample_eye(
    texture2d<float, access::sample> plane0,
    texture2d<float, access::sample> plane1,
    float2 uv,
    bool p010_eyes,
    constant PskDrBt709& bt709,
    sampler lin) {
    if (p010_eyes) {
        return psk_dr_sample_p010_linear(plane0, plane1, uv, bt709, lin);
    }
    return plane0.sample(lin, uv).rgb;
}

inline float3 psk_dr_apply_cpst(
    float3 original,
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
    float cpst_weight,
    sampler lin) {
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

    float luminance = dot(original, luma);
    float y100 = luminance * 100.0f;
    float cr100 = (original.r - luminance) * cr100_scale + 50.0f;
    float cb100 = (original.b - luminance) * cb100_scale + 50.0f;
    float3 factor = factor_texture.sample(lin, float2(posx, 0.5f)).rgb;
    float corrected_y = min(y100 * factor.r, 100.0f) * hundred_inverse;
    float corrected_cr = min(cr100 * factor.g, 100.0f);
    float corrected_cb = min(cb100 * factor.b, 100.0f);
    float corrected_red = corrected_y - 0.70126229524612427f +
        corrected_cr * 0.014025245793163776f;
    float corrected_blue = corrected_y - 0.88652479648590088f +
        corrected_cb * 0.017730494961142540f;
    float corrected_green =
        (corrected_y - corrected_red * luma.r - corrected_blue * luma.b) * green_inverse;
    float alpha = alpha_texture.sample(lin, float2(alpha_position, 0.5f))[alpha_channel];
    float3 color = mix(original, float3(corrected_red, corrected_green, corrected_blue), float3(alpha));

    if (apply_edge) {
        float edge_alpha = edge_alpha_texture.sample(lin, float2(edge_alpha_position, 0.5f))[edge_alpha_channel];
        float edge_luminance = dot(color, luma);
        float edge_cr = (color.r - edge_luminance) * cr_scale + 0.5f;
        float edge_cb = (color.b - edge_luminance) * cb_scale + 0.5f;
        float3 edge_factor = edge_factor_texture.sample(lin, float2(posx, 0.5f)).rgb;
        float adjusted_y = clamp(edge_luminance + edge_factor.r * edge_alpha, 0.0f, 1.0f);
        float adjusted_cr = clamp(edge_cr + edge_factor.g * edge_alpha, 0.0f, 1.0f);
        float adjusted_cb = clamp(edge_cb + edge_factor.b * edge_alpha, 0.0f, 1.0f);
        float red = adjusted_y + (adjusted_cr - 0.5f) * red_from_cr;
        float blue = adjusted_y + (adjusted_cb - 0.5f) * blue_from_cb;
        float green = (adjusted_y - red * luma.r - blue * luma.b) * green_inverse;
        color = clamp(float3(red, green, blue), 0.0f, 1.0f);
    }

    return mix(original, color, float3(cpst_weight));
}

inline float3 psk_dr_camera_ray(uint2 px, constant PskDrUniforms& u) {
    float2 ndc = (float2(px) + 0.5f) / float2(u.dims_proj.xy) * 2.0f - 1.0f;
    uint proj = u.dims_proj.z;
    if (proj == 1u) {
        float px_a = ndc.x * u.m_row2.w;
        float py_a = ndc.y;
        float r = length(float2(px_a, py_a));
        float theta = r * u.blend_params.y;
        float s = sin(theta);
        float c = cos(theta);
        if (r > 1e-7f) {
            return float3(s * px_a / r, s * py_a / r, c);
        }
        return float3(0.0f, 0.0f, 1.0f);
    }
    if (proj == 2u) {
        // Stereographic / 小行星
        float scale = u.blend_params.z;
        float px_s = ndc.x * u.m_row2.w * scale;
        float py_s = ndc.y * scale;
        float r_sq = px_s * px_s + py_s * py_s;
        float inv = 1.0f / (1.0f + r_sq);
        return float3(2.0f * px_s * inv, 2.0f * py_s * inv, (1.0f - r_sq) * inv);
    }
    // Perspective (proj == 0) / Natural (proj == 3) / Linear (proj == 4): General Perspective 球面偏置防拉伸模型
    float ez = clamp(u.blend_params.w, 0.0f, 1.0f);
    float px_p = ndc.x * u.m_row0.w;
    float py_p = ndc.y * u.m_row1.w;
    if (ez <= 1e-6f) {
        return normalize(float3(px_p, py_p, 1.0f));
    }
    float r_sq = px_p * px_p + py_p * py_p;
    float disc = max(0.0f, 1.0f + r_sq * (1.0f - ez * ez));
    float s = (ez + sqrt(disc)) / (1.0f + r_sq);
    return normalize(float3(s * px_p, s * py_p, s - ez));
}

inline float3 psk_dr_sample_reframe_rgb(
    uint2 px,
    constant PskDrUniforms& u,
    texture2d<float, access::sample> slave_p0,
    texture2d<float, access::sample> slave_p1,
    texture2d<float, access::sample> master_p0,
    texture2d<float, access::sample> master_p1,
    texture2d<float, access::sample> seam_tex,
    texture2d<float, access::sample> factor00,
    texture2d<float, access::sample> factor01,
    texture2d<float, access::sample> alpha_lut,
    texture2d<float, access::sample> edge_factor00,
    texture2d<float, access::sample> edge_factor01,
    texture2d<float, access::sample> edge_alpha_lut,
    device const float2* master_grid,
    device const float2* slave_grid,
    sampler lin) {
    float3 d_cam = psk_dr_camera_ray(px, u);
    float3 rotated = float3(
        dot(u.m_row0.xyz, d_cam),
        dot(u.m_row1.xyz, d_cam),
        dot(u.m_row2.xyz, d_cam));
    float len_sq = dot(rotated, rotated);
    if (!(len_sq > 0.0f) || any(isinf(rotated)) || any(isnan(rotated))) {
        return float3(0.0f);
    }
    rotated *= rsqrt(len_sq);

    // 与 global_rotation.glsl 严格对齐的球面→柱面常量
    float pi = as_type<float>(0x40490fdau);
    float two_pi = as_type<float>(0x40c90fdau);
    float angle = atan2(rotated.y, rotated.x);
    float shifted = angle + pi;
    float wrapped = shifted;
    if (shifted < 0.0f) {
        wrapped = angle + as_type<float>(0x4116cbe4u);
    } else if (shifted > two_pi) {
        wrapped = angle - pi;
    }
    float u_cyl = clamp(wrapped * as_type<float>(0x3e22f984u), 0.0f, 1.0f);
    float v_cyl = clamp(acos(clamp(rotated.z, -1.0f, 1.0f)) * as_type<float>(0x3ea2f984u), 0.0f, 1.0f);

    float stitch_width = u.stitch_params.x;
    float texture_scale = u.stitch_params.y;
    float ext_alpha_ratio = u.stitch_params.z;
    float edge_ext_alpha_ratio = u.stitch_params.w;
    float lower = 0.5f - stitch_width * 0.5f;
    float upper = 0.5f + stitch_width * 0.5f;

    bool has_seam = (u.dims_proj.w & 1u) != 0u;
    bool p010_eyes = (u.dims_proj.w & 2u) != 0u;
    bool has_slave = (u.dims_proj.w & 4u) != 0u;
    bool has_master = (u.dims_proj.w & 8u) != 0u;

    float3 rgb = float3(0.0f);
    if (v_cyl < lower || (!has_seam && has_slave && !has_master)) {
        if (has_slave) {
            float2 eye_uv = psk_dr_sample_grid(slave_grid, u.mesh_dims.x, u.mesh_dims.y, u_cyl, v_cyl);
            float2 uv = (eye_uv - 0.5f) / texture_scale + 0.5f;
            if (psk_dr_valid_uv(uv)) {
                rgb = psk_dr_sample_eye(slave_p0, slave_p1, uv, p010_eyes, u.bt709, lin);
            }
        }
    } else if (v_cyl > upper || (!has_seam && has_master)) {
        if (has_master) {
            float2 eye_uv = psk_dr_sample_grid(master_grid, u.mesh_dims.x, u.mesh_dims.y, u_cyl, v_cyl);
            float2 uv = (eye_uv - 0.5f) / texture_scale + 0.5f;
            if (psk_dr_valid_uv(uv)) {
                rgb = psk_dr_sample_eye(master_p0, master_p1, uv, p010_eyes, u.bt709, lin);
            }
        }
    } else {
        float seam_v = (v_cyl - 0.5f) / stitch_width + 0.5f;
        float2 uv = float2(u_cyl, seam_v);
        if (psk_dr_valid_uv(uv)) {
            rgb = seam_tex.sample(lin, uv).rgb;
        }
    }

    float cpst_weight = u.blend_params.x;
    if ((u.dims_proj.w & 16u) && cpst_weight > 0.0f) {
        rgb = psk_phase3_transition(rgb, float2(u_cyl, v_cyl), stitch_width, ext_alpha_ratio,
            factor00, factor01, alpha_lut, cpst_weight);
    } else if (cpst_weight > 0.0f && ext_alpha_ratio > 0.0f) {
        if (v_cyl > upper && v_cyl < upper + ext_alpha_ratio) {
            float alpha_pos = 1.0f - (v_cyl - upper) / ext_alpha_ratio;
            bool apply_edge = edge_ext_alpha_ratio > 0.0f && v_cyl < upper + edge_ext_alpha_ratio;
            float edge_pos = apply_edge ? 1.0f - (v_cyl - upper) / edge_ext_alpha_ratio : 0.0f;
            rgb = psk_dr_apply_cpst(
                rgb, u_cyl, alpha_pos, factor01, alpha_lut, 0u,
                apply_edge, edge_pos, edge_factor01, edge_alpha_lut, 0u,
                cpst_weight, lin);
        } else if (v_cyl > lower - ext_alpha_ratio && v_cyl < lower) {
            float alpha_pos = 1.0f - (v_cyl - (lower - ext_alpha_ratio)) / ext_alpha_ratio;
            bool apply_edge = edge_ext_alpha_ratio > 0.0f && v_cyl > lower - edge_ext_alpha_ratio;
            float edge_pos = apply_edge ? 1.0f - (v_cyl - (lower - edge_ext_alpha_ratio)) / edge_ext_alpha_ratio : 0.0f;
            rgb = psk_dr_apply_cpst(
                rgb, u_cyl, alpha_pos, factor00, alpha_lut, 1u,
                apply_edge, edge_pos, edge_factor00, edge_alpha_lut, 1u,
                cpst_weight, lin);
        }
    }

    return rgb;
}

inline float3 psk_dr_rgb_to_ycbcr(float3 rgb, constant PskDrBt709& p) {
    float r = psk_dr_clip_unit(rgb.r);
    float g = psk_dr_clip_unit(rgb.g);
    float b = psk_dr_clip_unit(rgb.b);
    return float3(
        psk_dr_dot3(p.rgb_to_y, r, g, b),
        psk_dr_dot3(p.rgb_to_cb, r, g, b),
        psk_dr_dot3(p.rgb_to_cr, r, g, b));
}

inline uint psk_dr_quantize(float value, float offset, float scale, float lo, float hi) {
    float code = clamp(fma(value, scale, offset), lo, hi);
    return uint(floor(code + 0.5f));
}

inline float psk_dr_pack_unorm(uint code, uint4 storage) {
    return float((code & storage.y) << storage.x) * (1.0f / psk_dr_unorm_max(storage));
}

// ---------------------------------------------------------------------------
// Kernel 1：直接取景并量化写出半平面（P010 或 NV12，2x2 块/线程，零中间 RGBA16F 纹理）
// ---------------------------------------------------------------------------
kernel void psk_direct_reframe_p010(
    texture2d<float, access::sample> slave_p0 [[texture(0)]],
    texture2d<float, access::sample> slave_p1 [[texture(1)]],
    texture2d<float, access::sample> master_p0 [[texture(2)]],
    texture2d<float, access::sample> master_p1 [[texture(3)]],
    texture2d<float, access::sample> seam_tex [[texture(4)]],
    texture2d<float, access::sample> factor00 [[texture(5)]],
    texture2d<float, access::sample> factor01 [[texture(6)]],
    texture2d<float, access::sample> alpha_lut [[texture(7)]],
    texture2d<float, access::sample> edge_factor00 [[texture(8)]],
    texture2d<float, access::sample> edge_factor01 [[texture(9)]],
    texture2d<float, access::sample> edge_alpha_lut [[texture(10)]],
    texture2d<float, access::write>  out_luma [[texture(11)]],
    texture2d<float, access::write>  out_chroma [[texture(12)]],
    constant PskDrUniforms& u [[buffer(0)]],
    device const float2* master_grid [[buffer(1)]],
    device const float2* slave_grid [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= out_chroma.get_width() || gid.y >= out_chroma.get_height()) {
        return;
    }
    constexpr sampler lin(coord::normalized, address::clamp_to_edge, filter::linear);
    uint2 p00 = gid * 2u;
    uint2 p01 = p00 + uint2(1u, 0u);
    uint2 p10 = p00 + uint2(0u, 1u);
    uint2 p11 = p00 + uint2(1u, 1u);

    constant PskDrBt709& enc = u.encode_ycbcr;
    float3 c00 = psk_dr_rgb_to_ycbcr(psk_dr_sample_reframe_rgb(
        p00, u, slave_p0, slave_p1, master_p0, master_p1, seam_tex,
        factor00, factor01, alpha_lut, edge_factor00, edge_factor01, edge_alpha_lut,
        master_grid, slave_grid, lin), enc);
    float3 c01 = psk_dr_rgb_to_ycbcr(psk_dr_sample_reframe_rgb(
        p01, u, slave_p0, slave_p1, master_p0, master_p1, seam_tex,
        factor00, factor01, alpha_lut, edge_factor00, edge_factor01, edge_alpha_lut,
        master_grid, slave_grid, lin), enc);
    float3 c10 = psk_dr_rgb_to_ycbcr(psk_dr_sample_reframe_rgb(
        p10, u, slave_p0, slave_p1, master_p0, master_p1, seam_tex,
        factor00, factor01, alpha_lut, edge_factor00, edge_factor01, edge_alpha_lut,
        master_grid, slave_grid, lin), enc);
    float3 c11 = psk_dr_rgb_to_ycbcr(psk_dr_sample_reframe_rgb(
        p11, u, slave_p0, slave_p1, master_p0, master_p1, seam_tex,
        factor00, factor01, alpha_lut, edge_factor00, edge_factor01, edge_alpha_lut,
        master_grid, slave_grid, lin), enc);

    out_luma.write(float4(psk_dr_pack_unorm(
        psk_dr_quantize(c00.x, enc.encode_code.x, enc.encode_code.y, enc.code_limits.x, enc.code_limits.y),
        enc.storage), 0.0f, 0.0f, 1.0f), p00);
    out_luma.write(float4(psk_dr_pack_unorm(
        psk_dr_quantize(c01.x, enc.encode_code.x, enc.encode_code.y, enc.code_limits.x, enc.code_limits.y),
        enc.storage), 0.0f, 0.0f, 1.0f), p01);
    out_luma.write(float4(psk_dr_pack_unorm(
        psk_dr_quantize(c10.x, enc.encode_code.x, enc.encode_code.y, enc.code_limits.x, enc.code_limits.y),
        enc.storage), 0.0f, 0.0f, 1.0f), p10);
    out_luma.write(float4(psk_dr_pack_unorm(
        psk_dr_quantize(c11.x, enc.encode_code.x, enc.encode_code.y, enc.code_limits.x, enc.code_limits.y),
        enc.storage), 0.0f, 0.0f, 1.0f), p11);

    float cb = ((c00.y + c01.y) + (c10.y + c11.y)) * 0.25f;
    float cr = ((c00.z + c01.z) + (c10.z + c11.z)) * 0.25f;
    uint cb_code = psk_dr_quantize(
        cb, enc.encode_code.z, enc.encode_code.w, enc.code_limits.z, enc.code_limits.w);
    uint cr_code = psk_dr_quantize(
        cr, enc.encode_code.z, enc.encode_code.w, enc.code_limits.z, enc.code_limits.w);
    out_chroma.write(float4(
        psk_dr_pack_unorm(cb_code, enc.storage),
        psk_dr_pack_unorm(cr_code, enc.storage),
        0.0f, 1.0f), gid);
}

// ---------------------------------------------------------------------------
// Kernel 2：直接取景并写出 RGBA16Float（用于预览/诊断/非转码会话）
// ---------------------------------------------------------------------------
kernel void psk_direct_reframe_rgba16f(
    texture2d<float, access::sample> slave_p0 [[texture(0)]],
    texture2d<float, access::sample> slave_p1 [[texture(1)]],
    texture2d<float, access::sample> master_p0 [[texture(2)]],
    texture2d<float, access::sample> master_p1 [[texture(3)]],
    texture2d<float, access::sample> seam_tex [[texture(4)]],
    texture2d<float, access::sample> factor00 [[texture(5)]],
    texture2d<float, access::sample> factor01 [[texture(6)]],
    texture2d<float, access::sample> alpha_lut [[texture(7)]],
    texture2d<float, access::sample> edge_factor00 [[texture(8)]],
    texture2d<float, access::sample> edge_factor01 [[texture(9)]],
    texture2d<float, access::sample> edge_alpha_lut [[texture(10)]],
    texture2d<half,  access::write>  out_rgba [[texture(11)]],
    constant PskDrUniforms& u [[buffer(0)]],
    device const float2* master_grid [[buffer(1)]],
    device const float2* slave_grid [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= u.dims_proj.x || gid.y >= u.dims_proj.y) {
        return;
    }
    constexpr sampler lin(coord::normalized, address::clamp_to_edge, filter::linear);
    float3 rgb = psk_dr_sample_reframe_rgb(
        gid, u, slave_p0, slave_p1, master_p0, master_p1, seam_tex,
        factor00, factor01, alpha_lut, edge_factor00, edge_factor01, edge_alpha_lut,
        master_grid, slave_grid, lin);
    out_rgba.write(half4(half(rgb.r), half(rgb.g), half(rgb.b), half(1.0f)), gid);
}

// ---------------------------------------------------------------------------
// Kernel 3：零中间 RGBA16F 的直采 P010 PanoRect（写出 lower/master + upper/slave BGRA8）
// ---------------------------------------------------------------------------
kernel void psk_pano_rect_p010(
    texture2d<float, access::sample> master_y [[texture(0)]],
    texture2d<float, access::sample> master_cbcr [[texture(1)]],
    texture2d<float, access::sample> slave_y [[texture(2)]],
    texture2d<float, access::sample> slave_cbcr [[texture(3)]],
    texture2d<float, access::sample> master_mask [[texture(4)]],
    texture2d<float, access::sample> slave_mask [[texture(5)]],
    texture2d<half,  access::write>  out_lower [[texture(6)]],
    texture2d<half,  access::write>  out_upper [[texture(7)]],
    constant PskDrPanoRectUniforms& u [[buffer(0)]],
    device const float2* master_grid [[buffer(1)]],
    device const float2* slave_grid [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
    uint x = u.mesh_roi.z + gid.x;
    uint y = gid.y;
    if (x >= u.mesh_roi.w || x >= u.output_dims.x || y >= u.output_dims.y) {
        return;
    }
    constexpr sampler lin(coord::normalized, address::clamp_to_edge, filter::linear);
    float u_norm = (float(x) + 0.5f) / float(u.output_dims.x);
    float v_norm = (float(u.output_dims.w + y) + 0.5f) / float(u.output_dims.z);

    float scale = 1.0f - float(u.effect_control.y) * 2.0f / float(u.effect_control.x);
    float2 m_uv = (psk_dr_sample_grid(master_grid, u.mesh_roi.x, u.mesh_roi.y, u_norm, v_norm) - 0.5f) / scale + 0.5f;
    float2 s_uv = (psk_dr_sample_grid(slave_grid, u.mesh_roi.x, u.mesh_roi.y, u_norm, v_norm) - 0.5f) / scale + 0.5f;

    half4 lower = half4(0.0h);
    half4 upper = half4(0.0h);
    if (psk_dr_valid_uv(m_uv)) {
        float3 rgb = psk_dr_sample_p010_linear(master_y, master_cbcr, m_uv, u.bt709, lin);
        float alpha = master_mask.sample(lin, m_uv).r;
        lower = half4(half(rgb.r), half(rgb.g), half(rgb.b), half(alpha));
    }
    if (psk_dr_valid_uv(s_uv)) {
        float3 rgb = psk_dr_sample_p010_linear(slave_y, slave_cbcr, s_uv, u.bt709, lin);
        float alpha = slave_mask.sample(lin, s_uv).r;
        upper = half4(half(rgb.r), half(rgb.g), half(rgb.b), half(alpha));
    }
    out_lower.write(lower, uint2(x, y));
    out_upper.write(upper, uint2(x, y));
}
