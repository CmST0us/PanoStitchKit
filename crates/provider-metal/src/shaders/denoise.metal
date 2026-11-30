// SPDX-License-Identifier: LicenseRef-Proprietary
// Metal compute shaders for 1:1 Light & Basic video denoising (RGBA16Float / NV12Float).

#include <metal_stdlib>
using namespace metal;

constant constexpr sampler kLinearClamp(coord::normalized, address::clamp_to_edge, filter::linear);

inline float dn_eval_lut9_255(constant const float* lut, float val255) {
    float v = clamp(val255, 0.0f, 255.0f);
    int idx0 = clamp(int(v) / 32, 0, 8);
    int idx1 = min(idx0 + 1, 8);
    float frac = (v - float(idx0 * 32)) * (1.0f / 32.0f);
    return lut[idx0] + (lut[idx1] - lut[idx0]) * frac;
}

inline float dn_eval_lut9_01(constant const float* lut, float val01) {
    return dn_eval_lut9_255(lut, clamp(val01, 0.0f, 1.0f) * 255.0f);
}

inline float dn_eval_motion_gain(
    float ratio,
    float rx0, float rx1, float rx2, float rx3,
    float ry0, float ry1, float ry2, float ry3
) {
    if (ratio >= rx0) {
        return ry0;
    } else if (ratio >= rx1) {
        float span = max(rx0 - rx1, 1.0e-5f);
        return ry1 + (ry0 - ry1) * ((ratio - rx1) / span);
    } else if (ratio >= rx2) {
        float span = max(rx1 - rx2, 1.0e-5f);
        return ry2 + (ry1 - ry2) * ((ratio - rx2) / span);
    } else if (ratio >= rx3) {
        float span = max(rx2 - rx3, 1.0e-5f);
        return ry3 + (ry2 - ry3) * ((ratio - rx3) / span);
    }
    return 1.0f;
}

inline int dn_clamp_i(int v, int hi) {
    return clamp(v, 0, max(hi - 1, 0));
}

inline int dn_mirror_i(int v, int n) {
    if (n <= 1) return 0;
    if (v < 0) v = -v;
    if (v >= n) v = 2 * n - 2 - v;
    return clamp(v, 0, n - 1);
}

struct DnScaleParams {
    float scale;
};

struct DnSobelThrParams {
    float grad_mul;
    float lut[9];
};

struct DnLinearSearchParams {
    int search_len;
    float grad_scale;
    float edge_detect_cof;
};

struct DnCovEdgeParams {
    int is_basic;
    float sa_l1_min;
    float sa_l2_min;
    float sa_l1divl2;
};

struct DnLightFusionParams {
    float p1;
    float p2;
    float mini_sim;
    float weight_uv_ratio;
    float edge_prot;
    float edge_prot_uv;
    float cof_base_uv;
    float cof_base_lut[9];
};

struct DnFlowAdjustParams {
    uint align_ratio;
    float low_luma;
    float high_luma;
    float low_u;
    float high_u;
    float low_v;
    float high_v;
    float grad_thr;
    float max_dir;
    float adj_ratio;
};

struct DnRemapParams {
    float flow_scale_x;
    float flow_scale_y;
};

struct DnLightMotionParams {
    int md_kernel;
    float rx[4];
    float ry[4];
    float tpl_q_y[9];
};

struct DnLightTemporalBlendParams {
    float uv_ratio_min;
    float uv_ratio_max;
    float w_min_lut[9];
    float w_max_lut[9];
};

struct DnBasicNlmParams {
    int search_half;
    int patch_half;
    float min_scale_value;
    float sig_noise;
    float mini_sim;
    float std_lut[4];
    float sigma_lut[4];
    float sig_h[9];
};

struct DnBasicScaleFusionParams {
    uint passthrough;
    float p1;
    float p2;
    float mini_sim;
    float weight_uv_ratio;
    float edge_prot;
    float edge_prot_uv;
    float scale_weight_uv;
    float scale_weight_lut[9];
};

struct DnBasicKalmanGainParams {
    float r0;
    float rx[4];
    float ry[4];
    float q_y[9];
    float q_uv[9];
};

struct DnBasicKalmanUpdateParams {
    float w3d_min[9];
    float w3d_max[9];
};

struct DnBasicKalmanBlendParams {
    float uv_ratio_min;
    float uv_ratio_max;
    float w2d_min[9];
    float w2d_max[9];
};

struct DnFlowLevelParams {
    uint has_init;
    float init_scale_x;
    float init_scale_y;
    float max_flow;
};

struct DnFlowUpsampleParams {
    float scale_x;
    float scale_y;
};

struct DnLightFusedTemporalParams {
    float flow_scale_x;
    float flow_scale_y;
    uint snr_enable;
    float p1;
    float p2;
    float mini_sim;
    float weight_uv_ratio;
    float edge_prot;
    float edge_prot_uv;
    float cof_base_uv;
    float cof_base_lut[9];
    float w3d_min_lut[9];
    float w3d_max_lut[9];
    float uv_ratio_min;
    float uv_ratio_max;
    float w2d_min_lut[9];
    float w2d_max_lut[9];
};

struct DnBasicSfusKblendParams {
    float p1;
    float p2;
    float mini_sim;
    float weight_uv_ratio;
    float edge_prot;
    float edge_prot_uv;
    float scale_weight_uv;
    float scale_weight_lut[9];
    float uv_ratio_min;
    float uv_ratio_max;
    float w2d_min[9];
    float w2d_max[9];
};

// Matches `pano_contracts::Bt709LimitedParameters` (160 bytes, 16-byte aligned).
struct DnP010Parameters {
    float4 ycbcr_to_r;
    float4 ycbcr_to_g;
    float4 ycbcr_to_b;
    float4 rgb_to_y;
    float4 rgb_to_cb;
    float4 rgb_to_cr;
    float4 decode_code;
    float4 encode_code;
    float4 code_limits;
    uint4 storage;
};

struct DnLutParams {
    float4 domain_min;      // xyz = domain_min, w = float(lut_size - 1)
    float4 inv_domain_span; // xyz = 1.0f / (domain_max - domain_min), w = 0
    uint4 lut_info;         // x = lut_size (0 = disabled), y = tetrahedral, zw = 0
};

struct DnYuvOutParams {
    DnP010Parameters yuv; // 160 bytes
    DnLutParams lut;      // +48 = 208 bytes (16-byte aligned)
};

struct DnLightSpatialYuvParams {
    DnLightFusionParams fus; // 64 bytes
    uint snr_enable;
    uint write_hist;
    uint _pad0;
    uint _pad1;              // +16 = 80 bytes (16-byte aligned)
    DnYuvOutParams out;      // +208 = 288 bytes
};

struct DnLightTemporalYuvParams {
    DnLightFusedTemporalParams tmp; // 228 bytes
    uint _pad0;
    uint _pad1;
    uint _pad2;                     // +12 = 240 bytes (16-byte aligned)
    DnYuvOutParams out;             // +208 = 448 bytes
};

struct AiPackParams {
    uint ml_w;
    uint ml_h;
    uint is_portrait;
    uint _pad;
};

struct AiSigmaPackParams {
    uint ml_w;
    uint ml_h;
    uint is_portrait;
    float luma_weight[9];
};

struct AiUnpackGammaParams {
    uint ml_w;
    uint ml_h;
    uint is_portrait;
    float clip0;
    float clip1;
};

struct AiFlowStatsParams {
    float th_low;
    float th_high;
    uint ds_w;
    uint ds_h;
};

struct AiFlowStabParams {
    uint flow_gate;
    uint ds_w;
    uint ds_h;
    float frac_low_thr;
    float frac_high_thr;
    float flow_sq_a;
    float flow_sq_b;
    float flow_shrink;
};

struct AiCombineParams {
    float enhance_ratio;
    float hf_ratio;
    float flow_scale_x;
    float flow_scale_y;
};

struct AiCombineYuvParams {
    AiCombineParams comb; // 16 bytes
    DnYuvOutParams out;   // +208 = 224 bytes
};

inline float dn_dot3(float4 row, float first, float second, float third) {
    return fma(row.z, third, fma(row.y, second, row.x * first));
}

inline float dn_clip_unit(float value) {
    return (isnan(value) || value <= 0.0f) ? 0.0f : min(value, 1.0f);
}

inline float dn_unorm_max(uint4 storage) {
    return (storage.z != 0u) ? float(storage.z) : 65535.0f;
}

inline uint dn_quantize_code(float value, float offset, float scale, float minimum, float maximum) {
    float code = clamp(fma(value, scale, offset), minimum, maximum);
    return uint(floor(code + 0.5f));
}

inline float dn_pack_unorm(uint code, uint4 storage) {
    uint word = (code & storage.y) << storage.x;
    return float(word) * (1.0f / dn_unorm_max(storage));
}

inline float3 dn_rgb_to_ycbcr(float3 rgb, constant DnP010Parameters& yuv) {
    float r = dn_clip_unit(rgb.x);
    float g = dn_clip_unit(rgb.y);
    float b = dn_clip_unit(rgb.z);
    return float3(
        dn_dot3(yuv.rgb_to_y, r, g, b),
        dn_dot3(yuv.rgb_to_cb, r, g, b),
        dn_dot3(yuv.rgb_to_cr, r, g, b)
    );
}

inline float3 dn_sample_lut_3d(
    float3 rgb_in,
    constant DnLutParams& lut,
    device const float4* table
) {
    float3 rgb = float3(float(half(rgb_in.x)), float(half(rgb_in.y)), float(half(rgb_in.z)));
    uint n = lut.lut_info.x;
    uint max_i = n - 1u;
    float3 norm = clamp((rgb - lut.domain_min.xyz) * lut.inv_domain_span.xyz, 0.0f, 1.0f);
    float3 pos = norm * lut.domain_min.w;

    if (lut.lut_info.y != 0u) {
        uint3 cell = min(uint3(pos), uint3(n-2u));
        float3 w = pos - float3(cell);
        uint3 order = w.r > w.g ? (w.g > w.b ? uint3(0,1,2) : w.r > w.b ? uint3(0,2,1) : uint3(2,0,1))
                                : (w.r > w.b ? uint3(1,0,2) : w.g > w.b ? uint3(1,2,0) : uint3(2,1,0));
        uint3 stride = uint3(1,n,n*n);
        uint base = (cell.z*n + cell.y)*n + cell.x;
        uint first = base + stride[order.x], second = first + stride[order.y];
        return (1-w[order.x])*table[base].rgb + (w[order.x]-w[order.y])*table[first].rgb
             + (w[order.y]-w[order.z])*table[second].rgb + w[order.z]*table[base+1+n+n*n].rgb;
    }

    float3 fl = floor(pos);
    uint r0 = min(uint(max(fl.x, 0.0f)), max_i);
    uint g0 = min(uint(max(fl.y, 0.0f)), max_i);
    uint b0 = min(uint(max(fl.z, 0.0f)), max_i);
    uint r1 = min(r0 + 1u, max_i);
    uint g1 = min(g0 + 1u, max_i);
    uint b1 = min(b0 + 1u, max_i);

    float fr = pos.x - float(r0);
    float fg = pos.y - float(g0);
    float fb = pos.z - float(b0);

    uint b0n = b0 * n;
    uint b1n = b1 * n;
    float3 c000 = table[(b0n + g0) * n + r0].xyz;
    float3 c100 = table[(b0n + g0) * n + r1].xyz;
    float3 c010 = table[(b0n + g1) * n + r0].xyz;
    float3 c110 = table[(b0n + g1) * n + r1].xyz;
    float3 c001 = table[(b1n + g0) * n + r0].xyz;
    float3 c101 = table[(b1n + g0) * n + r1].xyz;
    float3 c011 = table[(b1n + g1) * n + r0].xyz;
    float3 c111 = table[(b1n + g1) * n + r1].xyz;

    float3 c00 = c000 + (c100 - c000) * fr;
    float3 c10 = c010 + (c110 - c010) * fr;
    float3 c01 = c001 + (c101 - c001) * fr;
    float3 c11 = c011 + (c111 - c011) * fr;
    float3 c0 = c00 + (c10 - c00) * fg;
    float3 c1 = c01 + (c11 - c01) * fg;
    return c0 + (c1 - c0) * fb;
}

inline void dn_write_yuv_quad(
    float3 rgb00,
    float3 rgb01,
    float3 rgb10,
    float3 rgb11,
    uint2 qid,
    texture2d<float, access::write> y_plane,
    texture2d<float, access::write> cbcr_plane,
    constant DnYuvOutParams& out,
    device const float4* lut_table
) {
    if (out.lut.lut_info.x > 1u) {
        rgb00 = dn_sample_lut_3d(rgb00, out.lut, lut_table);
        rgb01 = dn_sample_lut_3d(rgb01, out.lut, lut_table);
        rgb10 = dn_sample_lut_3d(rgb10, out.lut, lut_table);
        rgb11 = dn_sample_lut_3d(rgb11, out.lut, lut_table);
    }

    uint2 p00 = qid * 2u;
    uint2 p01 = p00 + uint2(1u, 0u);
    uint2 p10 = p00 + uint2(0u, 1u);
    uint2 p11 = p00 + uint2(1u, 1u);

    float3 c00 = dn_rgb_to_ycbcr(rgb00, out.yuv);
    float3 c01 = dn_rgb_to_ycbcr(rgb01, out.yuv);
    float3 c10 = dn_rgb_to_ycbcr(rgb10, out.yuv);
    float3 c11 = dn_rgb_to_ycbcr(rgb11, out.yuv);

    uint y00 = dn_quantize_code(c00.x, out.yuv.encode_code.x, out.yuv.encode_code.y, out.yuv.code_limits.x, out.yuv.code_limits.y);
    uint y01 = dn_quantize_code(c01.x, out.yuv.encode_code.x, out.yuv.encode_code.y, out.yuv.code_limits.x, out.yuv.code_limits.y);
    uint y10 = dn_quantize_code(c10.x, out.yuv.encode_code.x, out.yuv.encode_code.y, out.yuv.code_limits.x, out.yuv.code_limits.y);
    uint y11 = dn_quantize_code(c11.x, out.yuv.encode_code.x, out.yuv.encode_code.y, out.yuv.code_limits.x, out.yuv.code_limits.y);

    y_plane.write(float4(dn_pack_unorm(y00, out.yuv.storage), 0.0f, 0.0f, 1.0f), p00);
    y_plane.write(float4(dn_pack_unorm(y01, out.yuv.storage), 0.0f, 0.0f, 1.0f), p01);
    y_plane.write(float4(dn_pack_unorm(y10, out.yuv.storage), 0.0f, 0.0f, 1.0f), p10);
    y_plane.write(float4(dn_pack_unorm(y11, out.yuv.storage), 0.0f, 0.0f, 1.0f), p11);

    float cb_avg = ((c00.y + c01.y) + (c10.y + c11.y)) * 0.25f;
    float cr_avg = ((c00.z + c01.z) + (c10.z + c11.z)) * 0.25f;
    uint cb = dn_quantize_code(cb_avg, out.yuv.encode_code.z, out.yuv.encode_code.w, out.yuv.code_limits.z, out.yuv.code_limits.w);
    uint cr = dn_quantize_code(cr_avg, out.yuv.encode_code.z, out.yuv.encode_code.w, out.yuv.code_limits.z, out.yuv.code_limits.w);
    cbcr_plane.write(float4(dn_pack_unorm(cb, out.yuv.storage), dn_pack_unorm(cr, out.yuv.storage), 0.0f, 1.0f), qid);
}

// ============================================================================
// Common Utility Kernels
// ============================================================================

kernel void dn_copy_rgba(
    texture2d<float, access::read> src [[texture(0)]],
    texture2d<float, access::write> dst [[texture(1)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= dst.get_width() || gid.y >= dst.get_height()) return;
    dst.write(src.read(gid), gid);
}

kernel void dn_fill_r8(
    texture2d<float, access::write> dst [[texture(0)]],
    constant DnScaleParams& p [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= dst.get_width() || gid.y >= dst.get_height()) return;
    dst.write(float4(clamp(p.scale, 0.0f, 1.0f), 0.0f, 0.0f, 1.0f), gid);
}

kernel void dn_fill_kalman_cov(
    texture2d<float, access::write> covY [[texture(0)]],
    texture2d<float, access::write> covUV [[texture(1)]],
    constant DnScaleParams& p [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= covY.get_width() || gid.y >= covY.get_height()) return;
    covY.write(float4(p.scale, p.scale, 0.0f, 1.0f), gid);
    if (covUV.get_width() == covY.get_width() && covUV.get_height() == covY.get_height()) {
        covUV.write(float4(p.scale, p.scale, p.scale, p.scale), gid);
    } else if ((gid.x & 1u) == 0u && (gid.y & 1u) == 0u) {
        uint2 cp = gid >> 1u;
        if (cp.x < covUV.get_width() && cp.y < covUV.get_height()) {
            covUV.write(float4(p.scale, p.scale, 0.0f, 1.0f), cp);
        }
    }
}

kernel void dn_resize_rgba(
    texture2d<float, access::sample> src [[texture(0)]],
    texture2d<float, access::write> dst [[texture(1)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint w = dst.get_width();
    uint h = dst.get_height();
    if (gid.x >= w || gid.y >= h) return;
    float2 uv = (float2(gid) + 0.5f) / float2(float(w), float(h));
    dst.write(src.sample(kLinearClamp, uv), gid);
}

kernel void dn_extract_green_u8(
    texture2d<float, access::sample> src [[texture(0)]],
    texture2d<float, access::write> dst [[texture(1)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint w = dst.get_width();
    uint h = dst.get_height();
    if (gid.x >= w || gid.y >= h) return;
    float2 uv = (float2(gid) + 0.5f) / float2(float(w), float(h));
    float g = clamp(src.sample(kLinearClamp, uv).y, 0.0f, 1.0f);
    dst.write(float4(g, 0.0f, 0.0f, 1.0f), gid);
}

kernel void dn_resize_r16f(
    texture2d<float, access::sample> src [[texture(0)]],
    texture2d<float, access::write> dst [[texture(1)]],
    constant DnScaleParams& p [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint w = dst.get_width();
    uint h = dst.get_height();
    if (gid.x >= w || gid.y >= h) return;
    float2 uv = (float2(gid) + 0.5f) / float2(float(w), float(h));
    float v = src.sample(kLinearClamp, uv).x * p.scale;
    dst.write(float4(v, 0.0f, 0.0f, 1.0f), gid);
}

kernel void dn_resize_rg16f(
    texture2d<float, access::sample> src [[texture(0)]],
    texture2d<float, access::write> dst [[texture(1)]],
    constant DnScaleParams& p [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint w = dst.get_width();
    uint h = dst.get_height();
    if (gid.x >= w || gid.y >= h) return;
    float2 uv = (float2(gid) + 0.5f) / float2(float(w), float(h));
    float2 v = src.sample(kLinearClamp, uv).xy * p.scale;
    dst.write(float4(v.x, v.y, 0.0f, 1.0f), gid);
}

kernel void dn_extract_y_u8(
    texture2d<float, access::sample> srcY [[texture(0)]],
    texture2d<float, access::write> dstU8 [[texture(1)]],
    constant DnScaleParams& p [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint w = dstU8.get_width();
    uint h = dstU8.get_height();
    if (gid.x >= w || gid.y >= h) return;
    float2 uv = (float2(gid) + 0.5f) / float2(float(w), float(h));
    float v = clamp(srcY.sample(kLinearClamp, uv).x * p.scale, 0.0f, 1.0f);
    dstU8.write(float4(v, 0.0f, 0.0f, 1.0f), gid);
}

// ============================================================================
// Edge Estimator Kernels (Shared / Parameterized for Light & Basic)
// ============================================================================

// Exact 1D 5-tap box filter via 3 hardware-bilinear taps:
// 0.4 * sample(x - 1.5) + 0.2 * sample(x) + 0.4 * sample(x + 1.5)
// Works for both R8Unorm (Light) and R16Float (Basic).
kernel void dn_box5_h_r8(
    texture2d<float, access::sample> src [[texture(0)]],
    texture2d<float, access::write> dst [[texture(1)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint w = dst.get_width();
    uint h = dst.get_height();
    if (gid.x >= w || gid.y >= h) return;
    float inv_w = 1.0f / float(w);
    float inv_h = 1.0f / float(h);
    float u = (float(gid.x) + 0.5f) * inv_w;
    float v = (float(gid.y) + 0.5f) * inv_h;
    float dx = 1.5f * inv_w;
    float sum = 0.4f * src.sample(kLinearClamp, float2(u - dx, v)).x
              + 0.2f * src.sample(kLinearClamp, float2(u, v)).x
              + 0.4f * src.sample(kLinearClamp, float2(u + dx, v)).x;
    dst.write(float4(sum, 0.0f, 0.0f, 1.0f), gid);
}

kernel void dn_box5_v_r8(
    texture2d<float, access::sample> src [[texture(0)]],
    texture2d<float, access::write> dst [[texture(1)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint w = dst.get_width();
    uint h = dst.get_height();
    if (gid.x >= w || gid.y >= h) return;
    float inv_w = 1.0f / float(w);
    float inv_h = 1.0f / float(h);
    float u = (float(gid.x) + 0.5f) * inv_w;
    float v = (float(gid.y) + 0.5f) * inv_h;
    float dy = 1.5f * inv_h;
    float sum = 0.4f * src.sample(kLinearClamp, float2(u, v - dy)).x
              + 0.2f * src.sample(kLinearClamp, float2(u, v)).x
              + 0.4f * src.sample(kLinearClamp, float2(u, v + dy)).x;
    dst.write(float4(sum, 0.0f, 0.0f, 1.0f), gid);
}

// ============================================================================
// GPU Coarse-to-Fine Optical Flow (Zero CPU Readback)
// ============================================================================

kernel void dn_flow_pack_pair(
    texture2d<float, access::sample> currTex [[texture(0)]],
    texture2d<float, access::sample> prevTex [[texture(1)]],
    texture2d<float, access::write> dstPair [[texture(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint w = dstPair.get_width();
    uint h = dstPair.get_height();
    if (gid.x >= w || gid.y >= h) return;
    float2 uv = (float2(gid) + 0.5f) / float2(float(w), float(h));
    float c = currTex.sample(kLinearClamp, uv).x;
    float p = prevTex.sample(kLinearClamp, uv).x;
    dstPair.write(float4(c, p, 0.0f, 1.0f), gid);
}

kernel void dn_flow_pyr_down(
    texture2d<float, access::sample> srcPair [[texture(0)]],
    texture2d<float, access::write> dstPair [[texture(1)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint w = dstPair.get_width();
    uint h = dstPair.get_height();
    if (gid.x >= w || gid.y >= h) return;
    float2 uv = (float2(gid) + 0.5f) / float2(float(w), float(h));
    float2 v = srcPair.sample(kLinearClamp, uv).xy;
    dstPair.write(float4(v.x, v.y, 0.0f, 1.0f), gid);
}

// Inverse-Compositional 5x5 Lucas-Kanade with 7x7 register-cached curr patch (8 Gauss-Newton iters).
kernel void dn_flow_lk_level(
    texture2d<float, access::sample> pairTex [[texture(0)]],
    texture2d<float, access::sample> initFlow [[texture(1)]],
    texture2d<float, access::write> outFlow [[texture(2)]],
    constant DnFlowLevelParams& p [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int w = int(outFlow.get_width());
    int h = int(outFlow.get_height());
    int x = int(gid.x);
    int y = int(gid.y);
    if (x >= w || y >= h) return;

    float2 inv_sz = 1.0f / float2(float(w), float(h));
    float2 uv = (float2(gid) + 0.5f) * inv_sz;

    float2 flow = float2(0.0f);
    if (p.has_init != 0u) {
        float2 f0 = initFlow.sample(kLinearClamp, uv).xy;
        flow = float2(f0.x * p.init_scale_x, f0.y * p.init_scale_y);
        flow = clamp(flow, float2(-p.max_flow), float2(p.max_flow));
    }

    // Cache 7x7 patch of `curr` (scaled to [0..255]) in registers.
    half c_patch[49];
    for (int dy = -3; dy <= 3; ++dy) {
        int yy = dn_clamp_i(y + dy, h);
        float v_s = (float(yy) + 0.5f) * inv_sz.y;
        int row = (dy + 3) * 7;
        for (int dx = -3; dx <= 3; ++dx) {
            int xx = dn_clamp_i(x + dx, w);
            float u_s = (float(xx) + 0.5f) * inv_sz.x;
            c_patch[row + (dx + 3)] = half(pairTex.sample(kLinearClamp, float2(u_s, v_s)).x * 255.0f);
        }
    }

    float hxx = 1.0f;
    float hxy = 0.0f;
    float hyy = 1.0f;
    for (int dy = -2; dy <= 2; ++dy) {
        int r = (dy + 3) * 7;
        for (int dx = -2; dx <= 2; ++dx) {
            int idx = r + (dx + 3);
            float gx = 0.5f * float(c_patch[idx + 1] - c_patch[idx - 1]);
            float gy = 0.5f * float(c_patch[idx + 7] - c_patch[idx - 7]);
            hxx += gx * gx;
            hxy += gx * gy;
            hyy += gy * gy;
        }
    }

    float det = hxx * hyy - hxy * hxy;
    if (det > 1.0e-3f) {
        float inv_det = 1.0f / det;
        float ixx = hyy * inv_det;
        float ixy = -hxy * inv_det;
        float iyy = hxx * inv_det;

        for (int iter = 0; iter < 8; ++iter) {
            float bx = 0.0f;
            float by = 0.0f;
            float2 base = float2(float(x), float(y)) + flow + 0.5f;
            for (int dy = -2; dy <= 2; ++dy) {
                int r = (dy + 3) * 7;
                float v_p = (base.y + float(dy)) * inv_sz.y;
                for (int dx = -2; dx <= 2; ++dx) {
                    int idx = r + (dx + 3);
                    float u_p = (base.x + float(dx)) * inv_sz.x;
                    float pv = pairTex.sample(kLinearClamp, float2(u_p, v_p)).y * 255.0f;
                    float err = pv - float(c_patch[idx]);
                    float gx = 0.5f * float(c_patch[idx + 1] - c_patch[idx - 1]);
                    float gy = 0.5f * float(c_patch[idx + 7] - c_patch[idx - 7]);
                    bx += err * gx;
                    by += err * gy;
                }
            }
            float dfx = clamp(-(ixx * bx + ixy * by), -2.0f, 2.0f);
            float dfy = clamp(-(ixy * bx + iyy * by), -2.0f, 2.0f);
            flow = clamp(flow + float2(dfx, dfy), float2(-p.max_flow), float2(p.max_flow));
            if (dfx * dfx + dfy * dfy < 1.0e-4f) {
                break;
            }
        }
    }

    outFlow.write(float4(flow.x, flow.y, 0.0f, 1.0f), gid);
}

// 3x3 edge-aware bilateral flow smoothing to suppress noise jitter while keeping motion edges.
kernel void dn_flow_smooth(
    texture2d<float, access::read> flowIn [[texture(0)]],
    texture2d<float, access::read> pairTex [[texture(1)]],
    texture2d<float, access::write> flowOut [[texture(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int w = int(flowOut.get_width());
    int h = int(flowOut.get_height());
    int x = int(gid.x);
    int y = int(gid.y);
    if (x >= w || y >= h) return;

    float c0 = pairTex.read(gid).x;
    float2 sum_f = float2(0.0f);
    float sum_w = 0.0f;
    for (int dy = -1; dy <= 1; ++dy) {
        int yy = dn_clamp_i(y + dy, h);
        for (int dx = -1; dx <= 1; ++dx) {
            uint2 qp = uint2(dn_clamp_i(x + dx, w), yy);
            float cq = pairTex.read(qp).x;
            float w_q = exp(-abs(cq - c0) * 12.0f);
            sum_f += w_q * flowIn.read(qp).xy;
            sum_w += w_q;
        }
    }
    float2 out_f = (sum_w > 1.0e-5f) ? (sum_f / sum_w) : flowIn.read(gid).xy;
    flowOut.write(float4(out_f.x, out_f.y, 0.0f, 1.0f), gid);
}

kernel void dn_flow_upsample(
    texture2d<float, access::sample> srcFlow [[texture(0)]],
    texture2d<float, access::write> dstFlow [[texture(1)]],
    constant DnFlowUpsampleParams& p [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint w = dstFlow.get_width();
    uint h = dstFlow.get_height();
    if (gid.x >= w || gid.y >= h) return;
    float2 uv = (float2(gid) + 0.5f) / float2(float(w), float(h));
    float2 f = srcFlow.sample(kLinearClamp, uv).xy;
    dstFlow.write(float4(f.x * p.scale_x, f.y * p.scale_y, 0.0f, 1.0f), gid);
}

kernel void dn_sobel_thr(
    texture2d<float, access::read> blurTex [[texture(0)]],
    texture2d<float, access::write> gxTex [[texture(1)]],
    texture2d<float, access::write> gyTex [[texture(2)]],
    texture2d<float, access::write> thrTex [[texture(3)]],
    constant DnSobelThrParams& p [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int w = int(blurTex.get_width());
    int h = int(blurTex.get_height());
    int x = int(gid.x);
    int y = int(gid.y);
    if (x >= w || y >= h) return;

    int xm = dn_clamp_i(x - 1, w);
    int xp = dn_clamp_i(x + 1, w);
    int ym = dn_clamp_i(y - 1, h);
    int yp = dn_clamp_i(y + 1, h);

    float tl = blurTex.read(uint2(xm, ym)).x;
    float tm = blurTex.read(uint2(x,  ym)).x;
    float tr = blurTex.read(uint2(xp, ym)).x;
    float ml = blurTex.read(uint2(xm, y)).x;
    float mc = blurTex.read(uint2(x,  y)).x;
    float mr = blurTex.read(uint2(xp, y)).x;
    float bl = blurTex.read(uint2(xm, yp)).x;
    float bm = blurTex.read(uint2(x,  yp)).x;
    float br = blurTex.read(uint2(xp, yp)).x;

    float gx = ((-tl + tr) + 2.0f * (-ml + mr) + (-bl + br)) * p.grad_mul;
    float gy = ((-tl - 2.0f * tm - tr) + (bl + 2.0f * bm + br)) * p.grad_mul;
    float thr = dn_eval_lut9_01(p.lut, mc);

    gxTex.write(float4(gx, 0.0f, 0.0f, 1.0f), gid);
    gyTex.write(float4(gy, 0.0f, 0.0f, 1.0f), gid);
    thrTex.write(float4(thr, 0.0f, 0.0f, 1.0f), gid);
}

kernel void dn_linear_search(
    texture2d<float, access::read> gxTex [[texture(0)]],
    texture2d<float, access::read> gyTex [[texture(1)]],
    texture2d<float, access::read> blurTex [[texture(2)]],
    texture2d<float, access::read> thrTex [[texture(3)]],
    texture2d<float, access::write> edgeOut [[texture(4)]],
    constant DnLinearSearchParams& p [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int w = int(edgeOut.get_width());
    int h = int(edgeOut.get_height());
    int x = int(gid.x);
    int y = int(gid.y);
    if (x >= w || y >= h) return;

    int L = clamp(p.search_len, 1, 8);
    float inv_n = 1.0f / float(2 * L + 1);
    float s0 = 0.0f;
    float s45 = 0.0f;
    float s90 = 0.0f;
    float s135 = 0.0f;

    for (int k = -L; k <= L; ++k) {
        s0 += gyTex.read(uint2(dn_clamp_i(x + k, w), y)).x * p.grad_scale;
        s90 += gxTex.read(uint2(x, dn_clamp_i(y + k, h))).x * p.grad_scale;

        uint2 p45 = uint2(dn_clamp_i(x + k, w), dn_clamp_i(y + k, h));
        float gx45 = gxTex.read(p45).x * p.grad_scale;
        float gy45 = gyTex.read(p45).x * p.grad_scale;
        s45 += (gy45 - gx45) * 0.70710678f;

        uint2 p135 = uint2(dn_clamp_i(x + k, w), dn_clamp_i(y - k, h));
        float gx135 = gxTex.read(p135).x * p.grad_scale;
        float gy135 = gyTex.read(p135).x * p.grad_scale;
        s135 += (gx135 + gy135) * 0.70710678f;
    }

    float v0 = abs(s0 * inv_n);
    float v45 = abs(s45 * inv_n);
    float v90 = abs(s90 * inv_n);
    float v135 = abs(s135 * inv_n);

    float max4 = max(max(v0, v45), max(v90, v135));
    float min4 = min(min(v0, v45), min(v90, v135));
    float diff = max4 - min4;
    float luma255 = blurTex.read(gid).x * 255.0f;
    float thr = thrTex.read(gid).x;
    float omc = 1.0f - p.edge_detect_cof;
    float edge = ((diff / max(luma255, 1.0e-5f) > thr * omc) || (diff > 30.0f * omc)) ? 1.0f : 0.0f;
    edgeOut.write(float4(edge, 0.0f, 0.0f, 1.0f), gid);
}

kernel void dn_cov_edge(
    texture2d<float, access::read> gxTex [[texture(0)]],
    texture2d<float, access::read> gyTex [[texture(1)]],
    texture2d<float, access::write> covEdge [[texture(2)]],
    constant DnCovEdgeParams& p [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint cw = covEdge.get_width();
    uint ch = covEdge.get_height();
    if (gid.x >= cw || gid.y >= ch) return;

    int sw = int(gxTex.get_width());
    int sh = int(gxTex.get_height());
    int bx = int(gid.x) * 2;
    int by = int(gid.y) * 2;

    if (p.is_basic == 0) {
        // Light structure tensor: 2x2 average of (gx*gx*255, gx*gy*255, gy*gy*255) on [0,1] Sobel
        float cxx = 0.0f;
        float cxy = 0.0f;
        float cyy = 0.0f;
        for (int dy = 0; dy < 2; ++dy) {
            int yy = dn_clamp_i(by + dy, sh);
            for (int dx = 0; dx < 2; ++dx) {
                int xx = dn_clamp_i(bx + dx, sw);
                float gx = gxTex.read(uint2(xx, yy)).x;
                float gy = gyTex.read(uint2(xx, yy)).x;
                cxx += gx * gx * 255.0f;
                cxy += gx * gy * 255.0f;
                cyy += gy * gy * 255.0f;
            }
        }
        cxx *= 0.25f;
        cxy *= 0.25f;
        cyy *= 0.25f;

        float tr = cxx * 255.0f + cyy * 255.0f;
        float diff_d = cxx * 255.0f - cyy * 255.0f;
        float disc = sqrt(diff_d * diff_d + cxy * cxy * 260100.0f);
        float lam1 = 0.5f * (tr + disc);
        float lam2 = max(0.5f * (tr - disc), 0.0f);
        float edge = 0.0f;
        if (lam1 * 0.1f >= p.sa_l1_min && (lam1 / (lam2 + 1.02f)) > p.sa_l1divl2) {
            edge = 1.0f;
        }
        covEdge.write(float4(edge, 0.0f, 0.0f, 1.0f), gid);
    } else {
        // Basic structure tensor: 3x3 average on [0..255] Sobel
        float gxx = 0.0f;
        float gxy = 0.0f;
        float gyy = 0.0f;
        for (int dy = -1; dy <= 1; ++dy) {
            int yy = dn_clamp_i(by + dy, sh);
            for (int dx = -1; dx <= 1; ++dx) {
                int xx = dn_clamp_i(bx + dx, sw);
                float gx = gxTex.read(uint2(xx, yy)).x;
                float gy = gyTex.read(uint2(xx, yy)).x;
                gxx += gx * gx;
                gxy += gx * gy;
                gyy += gy * gy;
            }
        }
        gxx *= (1.0f / 9.0f);
        gxy *= (1.0f / 9.0f);
        gyy *= (1.0f / 9.0f);

        float tr = gxx + gyy;
        float diff_d = gxx - gyy;
        float disc = sqrt(diff_d * diff_d + 4.0f * gxy * gxy);
        float lam1 = 0.5f * (tr + disc);
        float lam2 = max(0.5f * (tr - disc), 0.0f);
        float edge = 0.0f;
        if (lam1 * 0.05f >= p.sa_l1_min) {
            if (lam2 * 0.05f > p.sa_l2_min || (lam1 / (lam2 + 1.02f)) > p.sa_l1divl2) {
                edge = 1.0f;
            }
        }
        covEdge.write(float4(edge, 0.0f, 0.0f, 1.0f), gid);
    }
}

kernel void dn_edge_max(
    texture2d<float, access::read> lsEdge [[texture(0)]],
    texture2d<float, access::sample> covEdge [[texture(1)]],
    texture2d<float, access::write> edgeOut [[texture(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint w = edgeOut.get_width();
    uint h = edgeOut.get_height();
    if (gid.x >= w || gid.y >= h) return;
    float2 uv = (float2(gid) + 0.5f) / float2(float(w), float(h));
    float a = lsEdge.read(gid).x;
    float b = covEdge.sample(kLinearClamp, uv).x;
    edgeOut.write(float4(max(a, b), 0.0f, 0.0f, 1.0f), gid);
}

// ============================================================================
// Light Mode Spatial & Temporal Kernels
// ============================================================================

kernel void dn_light_fusion_rgb(
    texture2d<float, access::sample> smallRgb [[texture(0)]],
    texture2d<float, access::read> src [[texture(1)]],
    texture2d<float, access::sample> edgeFinal [[texture(2)]],
    texture2d<float, access::write> dst [[texture(3)]],
    constant DnLightFusionParams& p [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint w = dst.get_width();
    uint h = dst.get_height();
    if (gid.x >= w || gid.y >= h) return;

    float4 c = src.read(gid);
    float r_c = c.x;
    float g_c = c.y;
    float b_c = c.z;

    float2 uv = (float2(gid) + 0.5f) / float2(float(w), float(h));
    float2 step_s = 1.0f / float2(float(smallRgb.get_width()), float(smallRgb.get_height()));

    float sigma = ((1.0f - min(g_c, 127.0f / 255.0f) * (255.0f / 127.0f)) * p.p1 + 0.01f) * g_c;
    float sigma2 = sigma * sigma;
    float k_exp = -100.0f * p.p2;

    float sum_g = g_c;
    float w_g = 1.0f;
    float sum_r = r_c;
    float sum_b = b_c;
    float w_rb = 1.0f;

    const float2 offsets[5] = {
        float2(0.0f, -1.0f),
        float2(-1.0f, 0.0f),
        float2(0.0f, 0.0f),
        float2(1.0f, 0.0f),
        float2(0.0f, 1.0f)
    };
    float center_small_g = g_c;
    for (int i = 0; i < 5; ++i) {
        float4 s = smallRgb.sample(kLinearClamp, uv + offsets[i] * step_s);
        if (i == 2) {
            center_small_g = s.y;
        }
        float dg = s.y - g_c;
        float wt = exp(k_exp * max(0.0f, dg * dg - sigma2));
        if (wt > p.mini_sim) {
            w_g += wt;
            sum_g += wt * s.y;
            float wt_uv = wt * p.weight_uv_ratio;
            w_rb += wt_uv;
            sum_r += wt_uv * s.x;
            sum_b += wt_uv * s.z;
        }
    }

    float den_g = sum_g / w_g;
    float den_r = sum_r / w_rb;
    float den_b = sum_b / w_rb;

    float cof_g = dn_eval_lut9_01(p.cof_base_lut, center_small_g);
    float edge = edgeFinal.sample(kLinearClamp, uv).x;

    float out_g = clamp(mix(g_c, mix(den_g, g_c, clamp(edge * p.edge_prot, 0.0f, 1.0f)), cof_g), 0.0f, 1.0f);
    float edge_uv = clamp(edge * p.edge_prot_uv, 0.0f, 1.0f);
    float out_r = clamp(mix(r_c, mix(den_r, r_c, edge_uv), p.cof_base_uv), 0.0f, 1.0f);
    float out_b = clamp(mix(b_c, mix(den_b, b_c, edge_uv), p.cof_base_uv), 0.0f, 1.0f);

    dst.write(float4(out_r, out_g, out_b, c.w), gid);
}

kernel void dn_light_post_flow(
    texture2d<float, access::read> flowIn [[texture(0)]],
    texture2d<float, access::read> currG8 [[texture(1)]],
    texture2d<float, access::read> srcRgb [[texture(2)]],
    texture2d<float, access::write> flowOut [[texture(3)]],
    constant DnFlowAdjustParams& p [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int gw = int(flowOut.get_width());
    int gh = int(flowOut.get_height());
    int gx = int(gid.x);
    int gy = int(gid.y);
    if (gx >= gw || gy >= gh) return;

    float2 f = flowIn.read(gid).xy;
    float c = currG8.read(gid).x * 255.0f;
    float grad = 0.0f;
    for (int dy = -1; dy <= 1; ++dy) {
        int yy = dn_clamp_i(gy + dy, gh);
        for (int dx = -1; dx <= 1; ++dx) {
            grad += abs(currG8.read(uint2(dn_clamp_i(gx + dx, gw), yy)).x * 255.0f - c);
        }
    }
    grad *= (1.0f / 8.0f);

    uint sx = min(gid.x * p.align_ratio, max(srcRgb.get_width(), 1u) - 1u);
    uint sy = min(gid.y * p.align_ratio, max(srcRgb.get_height(), 1u) - 1u);
    float4 rgb = srcRgb.read(uint2(sx, sy)) * 255.0f;
    float y255 = 0.299f * rgb.x + 0.587f * rgb.y + 0.114f * rgb.z;
    float cr255 = (rgb.x - y255) * 0.713f + 128.0f;
    float cb255 = (rgb.z - y255) * 0.564f + 128.0f;

    if (y255 > p.low_luma && y255 < p.high_luma &&
        cr255 > p.low_u && cr255 < p.high_u &&
        cb255 > p.low_v && cb255 < p.high_v &&
        grad < p.grad_thr &&
        (abs(f.x) + abs(f.y)) < p.max_dir) {
        f *= p.adj_ratio;
    }
    flowOut.write(float4(f.x, f.y, 0.0f, 1.0f), gid);
}

kernel void dn_light_remap_rgba(
    texture2d<float, access::sample> history [[texture(0)]],
    texture2d<float, access::sample> flowTex [[texture(1)]],
    texture2d<float, access::write> remapOut [[texture(2)]],
    constant DnRemapParams& p [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint w = remapOut.get_width();
    uint h = remapOut.get_height();
    if (gid.x >= w || gid.y >= h) return;

    float2 uv = (float2(gid) + 0.5f) / float2(float(w), float(h));
    float2 f = flowTex.sample(kLinearClamp, uv).xy;
    float2 uv_prev = clamp(uv + float2(f.x * p.flow_scale_x, f.y * p.flow_scale_y), 0.0f, 1.0f);
    remapOut.write(history.sample(kLinearClamp, uv_prev), gid);
}

kernel void dn_light_motion_detect(
    texture2d<float, access::read> srcSmall [[texture(0)]],
    texture2d<float, access::read> remapSmall [[texture(1)]],
    texture2d<float, access::write> motionOut [[texture(2)]],
    constant DnLightMotionParams& p [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int w = int(motionOut.get_width());
    int h = int(motionOut.get_height());
    int x = int(gid.x);
    int y = int(gid.y);
    if (x >= w || y >= h) return;

    int R = clamp(p.md_kernel, 1, 2);
    float count = float((2 * R + 1) * (2 * R + 1));
    float3 center = srcSmall.read(gid).xyz * 255.0f;

    float sad_t = 0.0f;
    float sad_s = 0.0f;
    for (int dy = -R; dy <= R; ++dy) {
        int yy = dn_clamp_i(y + dy, h);
        for (int dx = -R; dx <= R; ++dx) {
            uint2 q = uint2(dn_clamp_i(x + dx, w), yy);
            float3 s = srcSmall.read(q).xyz * 255.0f;
            float3 r = remapSmall.read(q).xyz * 255.0f;
            float3 dt = abs(center - r);
            float3 ds = abs(s - center);
            sad_t += (dt.x + dt.y + dt.z) * (1.0f / 3.0f);
            sad_s += (ds.x + ds.y + ds.z) * (1.0f / 3.0f);
        }
    }

    float denom = (sad_s > 2.0f) ? sad_s : count;
    float ratio = sad_t / denom;
    float base = sad_t / count;
    float mult = dn_eval_motion_gain(
        ratio,
        p.rx[0], p.rx[1], p.rx[2], p.rx[3],
        p.ry[0], p.ry[1], p.ry[2], p.ry[3]
    );
    float m = mult * base;
    float q = dn_eval_lut9_255(p.tpl_q_y, center.y);
    float v = m * m * q;
    float mask = clamp(v / (v + 1.0f), 0.0f, 1.0f);
    motionOut.write(float4(mask, 0.0f, 0.0f, 1.0f), gid);
}

kernel void dn_morph_erode_3x3(
    texture2d<float, access::read> src [[texture(0)]],
    texture2d<float, access::write> dst [[texture(1)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int w = int(dst.get_width());
    int h = int(dst.get_height());
    int x = int(gid.x);
    int y = int(gid.y);
    if (x >= w || y >= h) return;
    float mv = 1.0f;
    for (int dy = -1; dy <= 1; ++dy) {
        int yy = dn_clamp_i(y + dy, h);
        for (int dx = -1; dx <= 1; ++dx) {
            mv = min(mv, src.read(uint2(dn_clamp_i(x + dx, w), yy)).x);
        }
    }
    dst.write(float4(mv, 0.0f, 0.0f, 1.0f), gid);
}

kernel void dn_morph_dilate_3x3(
    texture2d<float, access::read> src [[texture(0)]],
    texture2d<float, access::write> dst [[texture(1)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int w = int(dst.get_width());
    int h = int(dst.get_height());
    int x = int(gid.x);
    int y = int(gid.y);
    if (x >= w || y >= h) return;
    float mv = 0.0f;
    for (int dy = -1; dy <= 1; ++dy) {
        int yy = dn_clamp_i(y + dy, h);
        for (int dx = -1; dx <= 1; ++dx) {
            mv = max(mv, src.read(uint2(dn_clamp_i(x + dx, w), yy)).x);
        }
    }
    dst.write(float4(mv, 0.0f, 0.0f, 1.0f), gid);
}

kernel void dn_light_fusion_3d(
    texture2d<float, access::read> src [[texture(0)]],
    texture2d<float, access::read> remapTex [[texture(1)]],
    texture2d<float, access::sample> motionMask [[texture(2)]],
    texture2d<float, access::write> tOut [[texture(3)]],
    texture2d<float, access::write> historyOut [[texture(4)]],
    constant DnLightTemporalBlendParams& p [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint w = tOut.get_width();
    uint h = tOut.get_height();
    if (gid.x >= w || gid.y >= h) return;

    float4 s = src.read(gid);
    float4 r = remapTex.read(gid);
    float2 uv = (float2(gid) + 0.5f) / float2(float(w), float(h));
    float motion = motionMask.sample(kLinearClamp, uv).x;

    float w_min = dn_eval_lut9_01(p.w_min_lut, s.y);
    float w_max = dn_eval_lut9_01(p.w_max_lut, s.y);
    float wt = clamp((w_max > w_min) ? (w_min + motion * (w_max - w_min)) : w_min, 0.0f, 1.0f);

    float3 blended = clamp(mix(r.xyz, s.xyz, wt), 0.0f, 1.0f);
    float4 out = float4(blended, s.w);
    tOut.write(out, gid);
    historyOut.write(out, gid);
}

kernel void dn_light_fusion_2d(
    texture2d<float, access::read> spaOut [[texture(0)]],
    texture2d<float, access::read> tOut [[texture(1)]],
    texture2d<float, access::sample> motionMask [[texture(2)]],
    texture2d<float, access::write> dst [[texture(3)]],
    texture2d<float, access::write> historyOut [[texture(4)]],
    constant DnLightTemporalBlendParams& p [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint w = dst.get_width();
    uint h = dst.get_height();
    if (gid.x >= w || gid.y >= h) return;

    float4 sp = spaOut.read(gid);
    float4 tp = tOut.read(gid);
    float2 uv = (float2(gid) + 0.5f) / float2(float(w), float(h));
    float motion = motionMask.sample(kLinearClamp, uv).x;

    float w_min = dn_eval_lut9_01(p.w_min_lut, sp.y);
    float w_max = dn_eval_lut9_01(p.w_max_lut, sp.y);
    float w_g = clamp((w_max > w_min) ? (w_min + motion * (w_max - w_min)) : w_min, 0.0f, 1.0f);

    float uv_min = w_min * p.uv_ratio_min;
    float uv_max = w_max * p.uv_ratio_max;
    float w_rb = clamp((uv_max > uv_min) ? (uv_min + motion * (uv_max - uv_min)) : uv_min, 0.0f, 1.0f);

    float3 blended = clamp(mix(tp.xyz, sp.xyz, float3(w_rb, w_g, w_rb)), 0.0f, 1.0f);
    float4 out = float4(blended, sp.w);
    dst.write(out, gid);
    historyOut.write(out, gid);
}

// Compute small (1/8) temporal-blended RGB directly without materializing full-res remap/t_out.
kernel void dn_light_t3d_small(
    texture2d<float, access::sample> src [[texture(0)]],
    texture2d<float, access::sample> history [[texture(1)]],
    texture2d<float, access::sample> flowTex [[texture(2)]],
    texture2d<float, access::sample> motionMask [[texture(3)]],
    texture2d<float, access::write> smallOut [[texture(4)]],
    constant DnLightFusedTemporalParams& p [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint w = smallOut.get_width();
    uint h = smallOut.get_height();
    if (gid.x >= w || gid.y >= h) return;

    float2 uv = (float2(gid) + 0.5f) / float2(float(w), float(h));
    float4 s = src.sample(kLinearClamp, uv);
    float2 f = flowTex.sample(kLinearClamp, uv).xy;
    float2 uv_prev = clamp(uv + float2(f.x * p.flow_scale_x, f.y * p.flow_scale_y), 0.0f, 1.0f);
    float4 r = history.sample(kLinearClamp, uv_prev);
    float motion = motionMask.sample(kLinearClamp, uv).x;

    float w_min = dn_eval_lut9_01(p.w3d_min_lut, s.y);
    float w_max = dn_eval_lut9_01(p.w3d_max_lut, s.y);
    float wt = clamp((w_max > w_min) ? (w_min + motion * (w_max - w_min)) : w_min, 0.0f, 1.0f);
    float3 blended = clamp(mix(r.xyz, s.xyz, wt), 0.0f, 1.0f);
    smallOut.write(float4(blended, s.w), gid);
}

// Compute half-res green channel of temporal-blended frame when spe_use_tfilter == false.
kernel void dn_light_t3d_half_g(
    texture2d<float, access::sample> src [[texture(0)]],
    texture2d<float, access::sample> history [[texture(1)]],
    texture2d<float, access::sample> flowTex [[texture(2)]],
    texture2d<float, access::sample> motionMask [[texture(3)]],
    texture2d<float, access::write> halfG [[texture(4)]],
    constant DnLightFusedTemporalParams& p [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint w = halfG.get_width();
    uint h = halfG.get_height();
    if (gid.x >= w || gid.y >= h) return;

    float2 uv = (float2(gid) + 0.5f) / float2(float(w), float(h));
    float s_g = src.sample(kLinearClamp, uv).y;
    float2 f = flowTex.sample(kLinearClamp, uv).xy;
    float2 uv_prev = clamp(uv + float2(f.x * p.flow_scale_x, f.y * p.flow_scale_y), 0.0f, 1.0f);
    float r_g = history.sample(kLinearClamp, uv_prev).y;
    float motion = motionMask.sample(kLinearClamp, uv).x;

    float w_min = dn_eval_lut9_01(p.w3d_min_lut, s_g);
    float w_max = dn_eval_lut9_01(p.w3d_max_lut, s_g);
    float wt = clamp((w_max > w_min) ? (w_min + motion * (w_max - w_min)) : w_min, 0.0f, 1.0f);
    float g = clamp(mix(r_g, s_g, wt), 0.0f, 1.0f);
    halfG.write(float4(g, 0.0f, 0.0f, 1.0f), gid);
}

// Single full-res fused Light temporal pass: remap + 3D fusion + 5-tap spatial bilateral + 2D fusion.
// Eliminates 3 full-res RGBA16Float passes & textures (remap_tex, t_out, spa_out) -> 3x less DRAM traffic!
kernel void dn_light_temporal_fused(
    texture2d<float, access::read> src [[texture(0)]],
    texture2d<float, access::sample> history [[texture(1)]],
    texture2d<float, access::sample> flowTex [[texture(2)]],
    texture2d<float, access::sample> motionMask [[texture(3)]],
    texture2d<float, access::sample> smallRgb [[texture(4)]],
    texture2d<float, access::sample> edgeFinal [[texture(5)]],
    texture2d<float, access::write> dst [[texture(6)]],
    texture2d<float, access::write> historyOut [[texture(7)]],
    constant DnLightFusedTemporalParams& p [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint w = dst.get_width();
    uint h = dst.get_height();
    if (gid.x >= w || gid.y >= h) return;

    float4 s = src.read(gid);
    float2 uv = (float2(gid) + 0.5f) / float2(float(w), float(h));
    float2 f = flowTex.sample(kLinearClamp, uv).xy;
    float2 uv_prev = clamp(uv + float2(f.x * p.flow_scale_x, f.y * p.flow_scale_y), 0.0f, 1.0f);
    float4 r = history.sample(kLinearClamp, uv_prev);
    float motion = motionMask.sample(kLinearClamp, uv).x;

    float w3_min = dn_eval_lut9_01(p.w3d_min_lut, s.y);
    float w3_max = dn_eval_lut9_01(p.w3d_max_lut, s.y);
    float wt = clamp((w3_max > w3_min) ? (w3_min + motion * (w3_max - w3_min)) : w3_min, 0.0f, 1.0f);
    float3 tp = clamp(mix(r.xyz, s.xyz, wt), 0.0f, 1.0f);

    if (p.snr_enable == 0u) {
        float4 out = float4(tp, s.w);
        dst.write(out, gid);
        historyOut.write(out, gid);
        return;
    }

    float r_c = tp.x;
    float g_c = tp.y;
    float b_c = tp.z;

    float2 step_s = 1.0f / float2(float(smallRgb.get_width()), float(smallRgb.get_height()));
    float sigma = ((1.0f - min(g_c, 127.0f / 255.0f) * (255.0f / 127.0f)) * p.p1 + 0.01f) * g_c;
    float sigma2 = sigma * sigma;
    float k_exp = -100.0f * p.p2;

    float sum_g = g_c;
    float w_g_acc = 1.0f;
    float sum_r = r_c;
    float sum_b = b_c;
    float w_rb_acc = 1.0f;

    const float2 offsets[5] = {
        float2(0.0f, -1.0f),
        float2(-1.0f, 0.0f),
        float2(0.0f, 0.0f),
        float2(1.0f, 0.0f),
        float2(0.0f, 1.0f)
    };
    float center_small_g = g_c;
    for (int i = 0; i < 5; ++i) {
        float4 sm = smallRgb.sample(kLinearClamp, uv + offsets[i] * step_s);
        if (i == 2) {
            center_small_g = sm.y;
        }
        float dg = sm.y - g_c;
        float wt_s = exp(k_exp * max(0.0f, dg * dg - sigma2));
        if (wt_s > p.mini_sim) {
            w_g_acc += wt_s;
            sum_g += wt_s * sm.y;
            float wt_uv = wt_s * p.weight_uv_ratio;
            w_rb_acc += wt_uv;
            sum_r += wt_uv * sm.x;
            sum_b += wt_uv * sm.z;
        }
    }

    float den_g = sum_g / w_g_acc;
    float den_r = sum_r / w_rb_acc;
    float den_b = sum_b / w_rb_acc;

    float cof_g = dn_eval_lut9_01(p.cof_base_lut, center_small_g);
    float edge = edgeFinal.sample(kLinearClamp, uv).x;

    float sp_g = clamp(mix(g_c, mix(den_g, g_c, clamp(edge * p.edge_prot, 0.0f, 1.0f)), cof_g), 0.0f, 1.0f);
    float edge_uv = clamp(edge * p.edge_prot_uv, 0.0f, 1.0f);
    float sp_r = clamp(mix(r_c, mix(den_r, r_c, edge_uv), p.cof_base_uv), 0.0f, 1.0f);
    float sp_b = clamp(mix(b_c, mix(den_b, b_c, edge_uv), p.cof_base_uv), 0.0f, 1.0f);

    float w2_min = dn_eval_lut9_01(p.w2d_min_lut, sp_g);
    float w2_max = dn_eval_lut9_01(p.w2d_max_lut, sp_g);
    float w_g = clamp((w2_max > w2_min) ? (w2_min + motion * (w2_max - w2_min)) : w2_min, 0.0f, 1.0f);

    float uv_min = w2_min * p.uv_ratio_min;
    float uv_max = w2_max * p.uv_ratio_max;
    float w_rb = clamp((uv_max > uv_min) ? (uv_min + motion * (uv_max - uv_min)) : uv_min, 0.0f, 1.0f);

    float3 final_rgb = clamp(mix(tp, float3(sp_r, sp_g, sp_b), float3(w_rb, w_g, w_rb)), 0.0f, 1.0f);
    float4 out = float4(final_rgb, s.w);
    dst.write(out, gid);
    historyOut.write(out, gid);
}

// Helper: 5-tap Light spatial bilateral filter for one pixel.
inline float3 dn_light_spatial_px(
    float3 rgb,
    float2 uv,
    float2 step_s,
    float edge,
    texture2d<float, access::sample> smallRgb,
    constant DnLightFusionParams& p
) {
    float r_c = rgb.x;
    float g_c = rgb.y;
    float b_c = rgb.z;

    float sigma = ((1.0f - min(g_c, 127.0f / 255.0f) * (255.0f / 127.0f)) * p.p1 + 0.01f) * g_c;
    float sigma2 = sigma * sigma;
    float k_exp = -100.0f * p.p2;

    float sum_g = g_c;
    float w_g = 1.0f;
    float sum_r = r_c;
    float sum_b = b_c;
    float w_rb = 1.0f;

    const float2 offsets[5] = {
        float2(0.0f, -1.0f),
        float2(-1.0f, 0.0f),
        float2(0.0f, 0.0f),
        float2(1.0f, 0.0f),
        float2(0.0f, 1.0f)
    };
    float center_small_g = g_c;
    for (int i = 0; i < 5; ++i) {
        float4 sm = smallRgb.sample(kLinearClamp, uv + offsets[i] * step_s);
        if (i == 2) {
            center_small_g = sm.y;
        }
        float dg = sm.y - g_c;
        float wt = exp(k_exp * max(0.0f, dg * dg - sigma2));
        if (wt > p.mini_sim) {
            w_g += wt;
            sum_g += wt * sm.y;
            float wt_uv = wt * p.weight_uv_ratio;
            w_rb += wt_uv;
            sum_r += wt_uv * sm.x;
            sum_b += wt_uv * sm.z;
        }
    }

    float den_g = sum_g / w_g;
    float den_r = sum_r / w_rb;
    float den_b = sum_b / w_rb;
    float cof_g = dn_eval_lut9_01(p.cof_base_lut, center_small_g);

    float out_g = clamp(mix(g_c, mix(den_g, g_c, clamp(edge * p.edge_prot, 0.0f, 1.0f)), cof_g), 0.0f, 1.0f);
    float edge_uv = clamp(edge * p.edge_prot_uv, 0.0f, 1.0f);
    float out_r = clamp(mix(r_c, mix(den_r, r_c, edge_uv), p.cof_base_uv), 0.0f, 1.0f);
    float out_b = clamp(mix(b_c, mix(den_b, b_c, edge_uv), p.cof_base_uv), 0.0f, 1.0f);
    return float3(out_r, out_g, out_b);
}

// Fused Light spatial -> direct P010/NV12 output (2x2 quad per thread, optional histOut prime + 3D LUT).
kernel void dn_light_spatial_fused_yuv(
    texture2d<float, access::sample> smallRgb [[texture(0)]],
    texture2d<float, access::read> src [[texture(1)]],
    texture2d<float, access::sample> edgeFinal [[texture(2)]],
    texture2d<float, access::write> yPlane [[texture(3)]],
    texture2d<float, access::write> cbcrPlane [[texture(4)]],
    texture2d<float, access::write> histOut [[texture(5)]],
    constant DnLightSpatialYuvParams& p [[buffer(0)]],
    device const float4* lutTable [[buffer(1)]],
    uint2 qid [[thread_position_in_grid]]
) {
    uint qw = cbcrPlane.get_width();
    uint qh = cbcrPlane.get_height();
    if (qid.x >= qw || qid.y >= qh) return;

    uint2 p00 = qid * 2u;
    uint2 p01 = p00 + uint2(1u, 0u);
    uint2 p10 = p00 + uint2(0u, 1u);
    uint2 p11 = p00 + uint2(1u, 1u);

    float4 s00 = src.read(p00);
    float4 s01 = src.read(p01);
    float4 s10 = src.read(p10);
    float4 s11 = src.read(p11);

    float3 o00 = s00.xyz;
    float3 o01 = s01.xyz;
    float3 o10 = s10.xyz;
    float3 o11 = s11.xyz;

    if (p.snr_enable != 0u) {
        float2 inv_full = 1.0f / float2(float(yPlane.get_width()), float(yPlane.get_height()));
        float2 step_s = 1.0f / float2(float(smallRgb.get_width()), float(smallRgb.get_height()));
        float2 uv_q = (float2(qid) + 0.5f) / float2(float(qw), float(qh));
        float edge = edgeFinal.sample(kLinearClamp, uv_q).x;

        o00 = dn_light_spatial_px(s00.xyz, (float2(p00) + 0.5f) * inv_full, step_s, edge, smallRgb, p.fus);
        o01 = dn_light_spatial_px(s01.xyz, (float2(p01) + 0.5f) * inv_full, step_s, edge, smallRgb, p.fus);
        o10 = dn_light_spatial_px(s10.xyz, (float2(p10) + 0.5f) * inv_full, step_s, edge, smallRgb, p.fus);
        o11 = dn_light_spatial_px(s11.xyz, (float2(p11) + 0.5f) * inv_full, step_s, edge, smallRgb, p.fus);
    }

    if (p.write_hist != 0u) {
        histOut.write(float4(o00, s00.w), p00);
        histOut.write(float4(o01, s01.w), p01);
        histOut.write(float4(o10, s10.w), p10);
        histOut.write(float4(o11, s11.w), p11);
    }
    dn_write_yuv_quad(o00, o01, o10, o11, qid, yPlane, cbcrPlane, p.out, lutTable);
}

// Helper: fused temporal 3D + spatial bilateral + 2D blend for one pixel.
inline float3 dn_light_temporal_px(
    float3 s,
    float2 uv,
    float2 flow_delta,
    float motion,
    float edge,
    float2 step_s,
    texture2d<float, access::sample> history,
    texture2d<float, access::sample> smallRgb,
    constant DnLightFusedTemporalParams& p
) {
    float2 uv_prev = clamp(uv + flow_delta, 0.0f, 1.0f);
    float3 r = history.sample(kLinearClamp, uv_prev).xyz;

    float w3_min = dn_eval_lut9_01(p.w3d_min_lut, s.y);
    float w3_max = dn_eval_lut9_01(p.w3d_max_lut, s.y);
    float wt = clamp((w3_max > w3_min) ? (w3_min + motion * (w3_max - w3_min)) : w3_min, 0.0f, 1.0f);
    float3 tp = clamp(mix(r, s, wt), 0.0f, 1.0f);

    if (p.snr_enable == 0u) {
        return tp;
    }

    float r_c = tp.x;
    float g_c = tp.y;
    float b_c = tp.z;

    float sigma = ((1.0f - min(g_c, 127.0f / 255.0f) * (255.0f / 127.0f)) * p.p1 + 0.01f) * g_c;
    float sigma2 = sigma * sigma;
    float k_exp = -100.0f * p.p2;

    float sum_g = g_c;
    float w_g_acc = 1.0f;
    float sum_r = r_c;
    float sum_b = b_c;
    float w_rb_acc = 1.0f;

    const float2 offsets[5] = {
        float2(0.0f, -1.0f),
        float2(-1.0f, 0.0f),
        float2(0.0f, 0.0f),
        float2(1.0f, 0.0f),
        float2(0.0f, 1.0f)
    };
    float center_small_g = g_c;
    for (int i = 0; i < 5; ++i) {
        float4 sm = smallRgb.sample(kLinearClamp, uv + offsets[i] * step_s);
        if (i == 2) {
            center_small_g = sm.y;
        }
        float dg = sm.y - g_c;
        float wt_s = exp(k_exp * max(0.0f, dg * dg - sigma2));
        if (wt_s > p.mini_sim) {
            w_g_acc += wt_s;
            sum_g += wt_s * sm.y;
            float wt_uv = wt_s * p.weight_uv_ratio;
            w_rb_acc += wt_uv;
            sum_r += wt_uv * sm.x;
            sum_b += wt_uv * sm.z;
        }
    }

    float den_g = sum_g / w_g_acc;
    float den_r = sum_r / w_rb_acc;
    float den_b = sum_b / w_rb_acc;
    float cof_g = dn_eval_lut9_01(p.cof_base_lut, center_small_g);

    float sp_g = clamp(mix(g_c, mix(den_g, g_c, clamp(edge * p.edge_prot, 0.0f, 1.0f)), cof_g), 0.0f, 1.0f);
    float edge_uv = clamp(edge * p.edge_prot_uv, 0.0f, 1.0f);
    float sp_r = clamp(mix(r_c, mix(den_r, r_c, edge_uv), p.cof_base_uv), 0.0f, 1.0f);
    float sp_b = clamp(mix(b_c, mix(den_b, b_c, edge_uv), p.cof_base_uv), 0.0f, 1.0f);

    float w2_min = dn_eval_lut9_01(p.w2d_min_lut, sp_g);
    float w2_max = dn_eval_lut9_01(p.w2d_max_lut, sp_g);
    float w_g = clamp((w2_max > w2_min) ? (w2_min + motion * (w2_max - w2_min)) : w2_min, 0.0f, 1.0f);

    float uv_min = w2_min * p.uv_ratio_min;
    float uv_max = w2_max * p.uv_ratio_max;
    float w_rb = clamp((uv_max > uv_min) ? (uv_min + motion * (uv_max - uv_min)) : uv_min, 0.0f, 1.0f);

    return clamp(mix(tp, float3(sp_r, sp_g, sp_b), float3(w_rb, w_g, w_rb)), 0.0f, 1.0f);
}

// Single full-res fused Light temporal -> direct P010/NV12 output (2x2 quad per thread).
// Eliminates RGBA16Float output texture & separate OQ101_P010_ENCODE_STAGE pass completely!
kernel void dn_light_temporal_fused_yuv(
    texture2d<float, access::read> src [[texture(0)]],
    texture2d<float, access::sample> history [[texture(1)]],
    texture2d<float, access::sample> flowTex [[texture(2)]],
    texture2d<float, access::sample> motionMask [[texture(3)]],
    texture2d<float, access::sample> smallRgb [[texture(4)]],
    texture2d<float, access::sample> edgeFinal [[texture(5)]],
    texture2d<float, access::write> yPlane [[texture(6)]],
    texture2d<float, access::write> cbcrPlane [[texture(7)]],
    texture2d<float, access::write> historyOut [[texture(8)]],
    constant DnLightTemporalYuvParams& p [[buffer(0)]],
    device const float4* lutTable [[buffer(1)]],
    uint2 qid [[thread_position_in_grid]]
) {
    uint qw = cbcrPlane.get_width();
    uint qh = cbcrPlane.get_height();
    if (qid.x >= qw || qid.y >= qh) return;

    uint2 p00 = qid * 2u;
    uint2 p01 = p00 + uint2(1u, 0u);
    uint2 p10 = p00 + uint2(0u, 1u);
    uint2 p11 = p00 + uint2(1u, 1u);

    float2 inv_full = 1.0f / float2(float(yPlane.get_width()), float(yPlane.get_height()));
    float2 uv_q = (float2(qid) + 0.5f) / float2(float(qw), float(qh));

    // Reuse low-res flow, motion, and half-res edge across the 2x2 quad!
    float2 f = flowTex.sample(kLinearClamp, uv_q).xy;
    float2 flow_delta = float2(f.x * p.tmp.flow_scale_x, f.y * p.tmp.flow_scale_y);
    float motion = motionMask.sample(kLinearClamp, uv_q).x;
    float edge = (p.tmp.snr_enable != 0u) ? edgeFinal.sample(kLinearClamp, uv_q).x : 0.0f;
    float2 step_s = 1.0f / float2(float(smallRgb.get_width()), float(smallRgb.get_height()));

    float4 s00 = src.read(p00);
    float4 s01 = src.read(p01);
    float4 s10 = src.read(p10);
    float4 s11 = src.read(p11);

    float3 o00 = dn_light_temporal_px(s00.xyz, (float2(p00) + 0.5f) * inv_full, flow_delta, motion, edge, step_s, history, smallRgb, p.tmp);
    float3 o01 = dn_light_temporal_px(s01.xyz, (float2(p01) + 0.5f) * inv_full, flow_delta, motion, edge, step_s, history, smallRgb, p.tmp);
    float3 o10 = dn_light_temporal_px(s10.xyz, (float2(p10) + 0.5f) * inv_full, flow_delta, motion, edge, step_s, history, smallRgb, p.tmp);
    float3 o11 = dn_light_temporal_px(s11.xyz, (float2(p11) + 0.5f) * inv_full, flow_delta, motion, edge, step_s, history, smallRgb, p.tmp);

    historyOut.write(float4(o00, s00.w), p00);
    historyOut.write(float4(o01, s01.w), p01);
    historyOut.write(float4(o10, s10.w), p10);
    historyOut.write(float4(o11, s11.w), p11);

    dn_write_yuv_quad(o00, o01, o10, o11, qid, yPlane, cbcrPlane, p.out, lutTable);
}

// ============================================================================
// Basic Mode Color Conversion, NLM, Multi-Scale & Kalman Kernels
// ============================================================================

kernel void dn_rgb_to_nv12f(
    texture2d<float, access::read> src [[texture(0)]],
    texture2d<float, access::write> dstY [[texture(1)]],
    texture2d<float, access::write> dstUV [[texture(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint w = dstY.get_width();
    uint h = dstY.get_height();
    if (gid.x >= w || gid.y >= h) return;

    float4 c = clamp(src.read(gid), float4(0.0f), float4(1.0f));
    float y = 0.299f * c.x + 0.587f * c.y + 0.114f * c.z;
    dstY.write(float4(y, 0.0f, 0.0f, 1.0f), gid);

    if ((gid.x & 1u) == 0u && (gid.y & 1u) == 0u) {
        uint2 cp = gid >> 1u;
        if (cp.x < dstUV.get_width() && cp.y < dstUV.get_height()) {
            uint x1 = min(gid.x + 1u, w - 1u);
            uint y1 = min(gid.y + 1u, h - 1u);
            float4 c01 = clamp(src.read(uint2(x1, gid.y)), float4(0.0f), float4(1.0f));
            float4 c10 = clamp(src.read(uint2(gid.x, y1)), float4(0.0f), float4(1.0f));
            float4 c11 = clamp(src.read(uint2(x1, y1)), float4(0.0f), float4(1.0f));
            float3 avg = 0.25f * (c.xyz + c01.xyz + c10.xyz + c11.xyz);
            float ya = 0.299f * avg.x + 0.587f * avg.y + 0.114f * avg.z;
            float cr = clamp((avg.x - ya) * 0.713f + (128.0f / 255.0f), 0.0f, 1.0f);
            float cb = clamp((avg.z - ya) * 0.564f + (128.0f / 255.0f), 0.0f, 1.0f);
            dstUV.write(float4(cr, cb, 0.0f, 1.0f), cp);
        }
    }
}

kernel void dn_nv12f_to_rgb(
    texture2d<float, access::read> srcY [[texture(0)]],
    texture2d<float, access::sample> srcUV [[texture(1)]],
    texture2d<float, access::write> dst [[texture(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint w = dst.get_width();
    uint h = dst.get_height();
    if (gid.x >= w || gid.y >= h) return;

    float y = srcY.read(gid).x;
    float2 uv_coord = (float2(gid) + 0.5f) / float2(float(w), float(h));
    float2 uv = srcUV.sample(kLinearClamp, uv_coord).xy;
    float dcr = uv.x - (128.0f / 255.0f);
    float dcb = uv.y - (128.0f / 255.0f);

    float r = clamp(y + 1.403f * dcr, 0.0f, 1.0f);
    float g = clamp(y - 0.714f * dcr - 0.344f * dcb, 0.0f, 1.0f);
    float b = clamp(y + 1.773f * dcb, 0.0f, 1.0f);
    dst.write(float4(r, g, b, 1.0f), gid);
}

// Fused Basic NV12Float -> direct P010/NV12 output (eliminates RGBA16Float roundtrip & P010 encode stage!).
kernel void dn_basic_nv12f_to_yuv(
    texture2d<float, access::read> srcY [[texture(0)]],
    texture2d<float, access::read> srcUV [[texture(1)]],
    texture2d<float, access::write> yPlane [[texture(2)]],
    texture2d<float, access::write> cbcrPlane [[texture(3)]],
    constant DnYuvOutParams& out [[buffer(0)]],
    device const float4* lutTable [[buffer(1)]],
    uint2 qid [[thread_position_in_grid]]
) {
    uint qw = cbcrPlane.get_width();
    uint qh = cbcrPlane.get_height();
    if (qid.x >= qw || qid.y >= qh) return;

    uint2 p00 = qid * 2u;
    uint2 p01 = p00 + uint2(1u, 0u);
    uint2 p10 = p00 + uint2(0u, 1u);
    uint2 p11 = p00 + uint2(1u, 1u);

    float2 uv = srcUV.read(qid).xy;
    float dcr = uv.x - (128.0f / 255.0f);
    float dcb = uv.y - (128.0f / 255.0f);
    float dr = 1.403f * dcr;
    float dg = -0.714f * dcr - 0.344f * dcb;
    float db = 1.773f * dcb;

    float y00 = srcY.read(p00).x;
    float y01 = srcY.read(p01).x;
    float y10 = srcY.read(p10).x;
    float y11 = srcY.read(p11).x;

    float3 rgb00 = clamp(float3(y00 + dr, y00 + dg, y00 + db), 0.0f, 1.0f);
    float3 rgb01 = clamp(float3(y01 + dr, y01 + dg, y01 + db), 0.0f, 1.0f);
    float3 rgb10 = clamp(float3(y10 + dr, y10 + dg, y10 + db), 0.0f, 1.0f);
    float3 rgb11 = clamp(float3(y11 + dr, y11 + dg, y11 + db), 0.0f, 1.0f);

    dn_write_yuv_quad(rgb00, rgb01, rgb10, rgb11, qid, yPlane, cbcrPlane, out, lutTable);
}

kernel void dn_box3_255_r16f(
    texture2d<float, access::read> srcY [[texture(0)]],
    texture2d<float, access::write> boxOut [[texture(1)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int w = int(boxOut.get_width());
    int h = int(boxOut.get_height());
    int x = int(gid.x);
    int y = int(gid.y);
    if (x >= w || y >= h) return;

    float sum = 0.0f;
    for (int dy = -1; dy <= 1; ++dy) {
        int yy = dn_clamp_i(y + dy, h);
        for (int dx = -1; dx <= 1; ++dx) {
            sum += srcY.read(uint2(dn_clamp_i(x + dx, w), yy)).x;
        }
    }
    boxOut.write(float4(sum * (255.0f / 9.0f), 0.0f, 0.0f, 1.0f), gid);
}

kernel void dn_calc_mad3_r32f(
    texture2d<float, access::read> boxIn [[texture(0)]],
    texture2d<float, access::write> stdOut [[texture(1)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int w = int(stdOut.get_width());
    int h = int(stdOut.get_height());
    int x = int(gid.x);
    int y = int(gid.y);
    if (x >= w || y >= h) return;

    float c = boxIn.read(gid).x;
    float sum = 0.0f;
    for (int dy = -1; dy <= 1; ++dy) {
        int yy = dn_clamp_i(y + dy, h);
        for (int dx = -1; dx <= 1; ++dx) {
            sum += abs(boxIn.read(uint2(dn_clamp_i(x + dx, w), yy)).x - c);
        }
    }
    stdOut.write(float4(sum * (1.0f / 9.0f), 0.0f, 0.0f, 1.0f), gid);
}

inline float dn_eval_nlm_sigma_mul(float std_val, constant const float* std_lut, constant const float* sigma_lut) {
    if (std_val <= std_lut[0]) return sigma_lut[0];
    if (std_val >= std_lut[3]) return sigma_lut[3];
    for (int i = 0; i < 3; ++i) {
        if (std_val >= std_lut[i] && std_val <= std_lut[i + 1]) {
            float span = max(std_lut[i + 1] - std_lut[i], 1.0e-5f);
            return sigma_lut[i] + (sigma_lut[i + 1] - sigma_lut[i]) * ((std_val - std_lut[i]) / span);
        }
    }
    return sigma_lut[3];
}

kernel void dn_basic_nlm_y(
    texture2d<float, access::read> srcY [[texture(0)]],
    texture2d<float, access::read> boxIn [[texture(1)]],
    texture2d<float, access::read> stdTex [[texture(2)]],
    texture2d<float, access::sample> edgeHalf [[texture(3)]],
    texture2d<float, access::write> dstY [[texture(4)]],
    constant DnBasicNlmParams& p [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int w = int(dstY.get_width());
    int h = int(dstY.get_height());
    int x = int(gid.x);
    int y = int(gid.y);
    if (x >= w || y >= h) return;

    float2 uv = (float2(gid) + 0.5f) / float2(float(w), float(h));
    float yc = srcY.read(gid).x;
    float yc255 = yc * 255.0f;
    float box_c = boxIn.read(gid).x;
    float std_val = stdTex.read(gid).x;
    float edge = edgeHalf.sample(kLinearClamp, uv).x;

    float sigma_mul = dn_eval_nlm_sigma_mul(std_val, p.std_lut, p.sigma_lut);
    float h_lut = dn_eval_lut9_255(p.sig_h, box_c);
    float s_n = p.sig_noise * (1.5f - edge) * max(min(yc255, 127.5f) * (1.0f / 256.0f), p.min_scale_value);
    float h_eff = sigma_mul * (edge + 0.5f) * h_lut * max(min(yc255, 255.0f) * (1.0f / 256.0f), p.min_scale_value);
    float inv_h2 = -1.0f / max(h_eff * h_eff, 1.0e-5f);
    float noise_floor = 2.0f * s_n * s_n;

    int S = clamp(p.search_half, 1, 3);
    int P = clamp(p.patch_half, 1, 2);
    float inv_patch = 1.0f / float((2 * P + 1) * (2 * P + 1));

    float sum_w = 1.0f;
    float sum_y = yc;

    for (int sy = -S; sy <= S; ++sy) {
        for (int sx = -S; sx <= S; ++sx) {
            if (sx == 0 && sy == 0) continue;
            float dist2 = 0.0f;
            for (int py = -P; py <= P; ++py) {
                int y0 = dn_mirror_i(y + py, h);
                int y1 = dn_mirror_i(y + sy + py, h);
                for (int px = -P; px <= P; ++px) {
                    float a = srcY.read(uint2(dn_mirror_i(x + px, w), y0)).x * 255.0f;
                    float b = srcY.read(uint2(dn_mirror_i(x + sx + px, w), y1)).x * 255.0f;
                    float d = a - b;
                    dist2 += d * d;
                }
            }
            dist2 *= inv_patch;
            float wt = exp(max(dist2 - noise_floor, 0.0f) * inv_h2);
            if (wt >= sum_w * p.mini_sim) {
                float yq = srcY.read(uint2(dn_mirror_i(x + sx, w), dn_mirror_i(y + sy, h))).x;
                sum_w += wt;
                sum_y += wt * yq;
            }
        }
    }
    dstY.write(float4(clamp(sum_y / sum_w, 0.0f, 1.0f), 0.0f, 0.0f, 1.0f), gid);
}

kernel void dn_chroma_blur5_rg16f(
    texture2d<float, access::read> srcUV [[texture(0)]],
    texture2d<float, access::write> dstUV [[texture(1)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int w = int(dstUV.get_width());
    int h = int(dstUV.get_height());
    int x = int(gid.x);
    int y = int(gid.y);
    if (x >= w || y >= h) return;

    float2 sum = float2(0.0f);
    for (int dy = -2; dy <= 2; ++dy) {
        int yy = dn_clamp_i(y + dy, h);
        for (int dx = -2; dx <= 2; ++dx) {
            sum += srcUV.read(uint2(dn_clamp_i(x + dx, w), yy)).xy;
        }
    }
    dstUV.write(float4(sum * 0.04f, 0.0f, 1.0f), gid);
}

kernel void dn_basic_calc_edge_t(
    texture2d<float, access::sample> tsrcY [[texture(0)]],
    texture2d<float, access::read> pyr2Y [[texture(1)]],
    texture2d<float, access::read> edgeHalf [[texture(2)]],
    texture2d<float, access::write> edgeTOut [[texture(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint w = edgeTOut.get_width();
    uint h = edgeTOut.get_height();
    if (gid.x >= w || gid.y >= h) return;

    float2 uv = (float2(gid) + 0.5f) / float2(float(w), float(h));
    float ty = tsrcY.sample(kLinearClamp, uv).x;
    float py = pyr2Y.read(gid).x;
    float diff255 = abs(ty - py) * 255.0f;
    float et = 1.0f - exp(-0.3f * diff255);
    float eh = edgeHalf.read(gid).x;
    edgeTOut.write(float4(clamp(max(et, eh), 0.0f, 1.0f), 0.0f, 0.0f, 1.0f), gid);
}

kernel void dn_basic_scale_fusion(
    texture2d<float, access::sample> coarseY [[texture(0)]],
    texture2d<float, access::sample> coarseUV [[texture(1)]],
    texture2d<float, access::read> fineSrcY [[texture(2)]],
    texture2d<float, access::read> fineSrcUV [[texture(3)]],
    texture2d<float, access::sample> edgeTex [[texture(4)]],
    texture2d<float, access::write> fineOutY [[texture(5)]],
    texture2d<float, access::write> fineOutUV [[texture(6)]],
    constant DnBasicScaleFusionParams& p [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint w = fineOutY.get_width();
    uint h = fineOutY.get_height();
    if (gid.x >= w || gid.y >= h) return;

    float yc = fineSrcY.read(gid).x;
    if (p.passthrough != 0u) {
        fineOutY.write(float4(yc, 0.0f, 0.0f, 1.0f), gid);
        if ((gid.x & 1u) == 0u && (gid.y & 1u) == 0u) {
            uint2 cp = gid >> 1u;
            if (cp.x < fineOutUV.get_width() && cp.y < fineOutUV.get_height()) {
                float2 uvc = fineSrcUV.read(cp).xy;
                fineOutUV.write(float4(uvc.x, uvc.y, 0.0f, 1.0f), cp);
            }
        }
        return;
    }

    float2 uv = (float2(gid) + 0.5f) / float2(float(w), float(h));
    float2 step_y = 1.0f / float2(float(coarseY.get_width()), float(coarseY.get_height()));

    float sigma = ((1.0f - min(yc, 127.0f / 255.0f) * (255.0f / 127.0f)) * p.p1 + 0.01f) * yc;
    float sigma2 = sigma * sigma;
    float k_exp = -100.0f * p.p2;

    const float2 offsets[5] = {
        float2(0.0f, -1.0f),
        float2(-1.0f, 0.0f),
        float2(0.0f, 0.0f),
        float2(1.0f, 0.0f),
        float2(0.0f, 1.0f)
    };

    float sum_y = yc;
    float w_y = 1.0f;
    float center_coarse_y = yc;
    float tap_w[5];

    for (int i = 0; i < 5; ++i) {
        float sy = coarseY.sample(kLinearClamp, uv + offsets[i] * step_y).x;
        if (i == 2) {
            center_coarse_y = sy;
        }
        float dy = sy - yc;
        float wt = exp(k_exp * max(0.0f, dy * dy - sigma2));
        tap_w[i] = wt;
        if (wt > p.mini_sim) {
            w_y += wt;
            sum_y += wt * sy;
        }
    }

    float den_y = sum_y / w_y;
    float cof_y = dn_eval_lut9_01(p.scale_weight_lut, center_coarse_y);
    float edge = edgeTex.sample(kLinearClamp, uv).x;
    float out_y = clamp(mix(yc, mix(den_y, yc, clamp(edge * p.edge_prot, 0.0f, 1.0f)), cof_y), 0.0f, 1.0f);
    fineOutY.write(float4(out_y, 0.0f, 0.0f, 1.0f), gid);

    if ((gid.x & 1u) == 0u && (gid.y & 1u) == 0u) {
        uint2 cp = gid >> 1u;
        if (cp.x < fineOutUV.get_width() && cp.y < fineOutUV.get_height()) {
            float2 uvc = fineSrcUV.read(cp).xy;
            float2 step_uv = 1.0f / float2(float(coarseUV.get_width()), float(coarseUV.get_height()));
            float2 sum_uv = uvc;
            float w_uv = 1.0f;
            for (int i = 0; i < 5; ++i) {
                if (tap_w[i] > p.mini_sim) {
                    float2 suv = coarseUV.sample(kLinearClamp, uv + offsets[i] * step_uv).xy;
                    float wt_uv = tap_w[i] * p.weight_uv_ratio;
                    w_uv += wt_uv;
                    sum_uv += wt_uv * suv;
                }
            }
            float2 den_uv = sum_uv / w_uv;
            float edge_uv = clamp(edge * p.edge_prot_uv, 0.0f, 1.0f);
            float2 out_uv = clamp(mix(uvc, mix(den_uv, uvc, edge_uv), p.scale_weight_uv), float2(0.0f), float2(1.0f));
            fineOutUV.write(float4(out_uv.x, out_uv.y, 0.0f, 1.0f), cp);
        }
    }
}

kernel void dn_basic_process_flow(
    texture2d<float, access::read> flowIn [[texture(0)]],
    texture2d<float, access::read> currY4 [[texture(1)]],
    texture2d<float, access::read> srcUV [[texture(2)]],
    texture2d<float, access::write> flowOut [[texture(3)]],
    constant DnFlowAdjustParams& p [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int gw = int(flowOut.get_width());
    int gh = int(flowOut.get_height());
    int gx = int(gid.x);
    int gy = int(gid.y);
    if (gx >= gw || gy >= gh) return;

    float2 f = flowIn.read(gid).xy;
    float y255 = currY4.read(gid).x * 255.0f;
    float grad = 0.0f;
    for (int dy = -1; dy <= 1; ++dy) {
        int yy = dn_clamp_i(gy + dy, gh);
        for (int dx = -1; dx <= 1; ++dx) {
            grad += abs(currY4.read(uint2(dn_clamp_i(gx + dx, gw), yy)).x * 255.0f - y255);
        }
    }
    grad *= (1.0f / 8.0f);

    uint ux = min(gid.x * 2u, max(srcUV.get_width(), 1u) - 1u);
    uint uy = min(gid.y * 2u, max(srcUV.get_height(), 1u) - 1u);
    float2 uv255 = srcUV.read(uint2(ux, uy)).xy * 255.0f;

    if (y255 > p.low_luma && y255 < p.high_luma &&
        uv255.x > p.low_u && uv255.x < p.high_u &&
        uv255.y > p.low_v && uv255.y < p.high_v &&
        grad < p.grad_thr &&
        (abs(f.x) + abs(f.y)) < p.max_dir) {
        f *= p.adj_ratio;
    }
    flowOut.write(float4(f.x, f.y, 0.0f, 1.0f), gid);
}

kernel void dn_basic_kalman_kr(
    texture2d<float, access::sample> kPrevY [[texture(0)]],
    texture2d<float, access::sample> kPrevUV [[texture(1)]],
    texture2d<float, access::read> rPrevY [[texture(2)]],
    texture2d<float, access::read> rPrevUV [[texture(3)]],
    texture2d<float, access::write> rOutY [[texture(4)]],
    texture2d<float, access::write> rOutUV [[texture(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint w = rOutY.get_width();
    uint h = rOutY.get_height();
    if (gid.x >= w || gid.y >= h) return;

    float2 uv = (float2(gid) + 0.5f) / float2(float(w), float(h));
    float ky = kPrevY.sample(kLinearClamp, uv).x;
    float ry = rPrevY.read(gid).x;
    float r_next_y = clamp(1.0f + ry / (ky + 1.0f), 0.0f, 65504.0f);
    rOutY.write(float4(r_next_y, 0.0f, 0.0f, 1.0f), gid);

    if ((gid.x & 1u) == 0u && (gid.y & 1u) == 0u) {
        uint2 cp = gid >> 1u;
        if (cp.x < rOutUV.get_width() && cp.y < rOutUV.get_height()) {
            float2 uv_c = (float2(cp) + 0.5f) / float2(float(rOutUV.get_width()), float(rOutUV.get_height()));
            float2 kuv = kPrevUV.sample(kLinearClamp, uv_c).xy;
            float2 ruv = rPrevUV.read(cp).xy;
            float2 r_next_uv = clamp(1.0f + ruv / (kuv + 1.0f), float2(0.0f), float2(65504.0f));
            rOutUV.write(float4(r_next_uv.x, r_next_uv.y, 0.0f, 1.0f), cp);
        }
    }
}

// Fused Kalman R-update + motion-compensated warp (eliminates separate dn_basic_kalman_kr full-res pass & rtmp textures).
kernel void dn_basic_warp_kalman_kr(
    texture2d<float, access::sample> xHatY [[texture(0)]],
    texture2d<float, access::sample> xHatUV [[texture(1)]],
    texture2d<float, access::sample> covY [[texture(2)]],
    texture2d<float, access::sample> covUV [[texture(3)]],
    texture2d<float, access::sample> rPrevY [[texture(4)]],
    texture2d<float, access::sample> rPrevUV [[texture(5)]],
    texture2d<float, access::sample> kPrevY [[texture(6)]],
    texture2d<float, access::sample> kPrevUV [[texture(7)]],
    texture2d<float, access::sample> flowTex [[texture(8)]],
    texture2d<float, access::write> xPredY [[texture(9)]],
    texture2d<float, access::write> xPredUV [[texture(10)]],
    texture2d<float, access::write> covWarpY [[texture(11)]],
    texture2d<float, access::write> covWarpUV [[texture(12)]],
    texture2d<float, access::write> rWarpY [[texture(13)]],
    texture2d<float, access::write> rWarpUV [[texture(14)]],
    constant DnRemapParams& p [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint w = xPredY.get_width();
    uint h = xPredY.get_height();
    if (gid.x >= w || gid.y >= h) return;

    float2 uv = (float2(gid) + 0.5f) / float2(float(w), float(h));
    float2 f = flowTex.sample(kLinearClamp, uv).xy;
    float2 uv_prev = clamp(uv + float2(f.x * p.flow_scale_x, f.y * p.flow_scale_y), 0.0f, 1.0f);

    float ry = rPrevY.sample(kLinearClamp, uv_prev).x;
    float ky = kPrevY.sample(kLinearClamp, uv_prev).x;
    float r_next_y = clamp(1.0f + ry / (ky + 1.0f), 0.0f, 65504.0f);

    xPredY.write(float4(xHatY.sample(kLinearClamp, uv_prev).x, 0.0f, 0.0f, 1.0f), gid);
    covWarpY.write(float4(covY.sample(kLinearClamp, uv_prev).x, 0.0f, 0.0f, 1.0f), gid);
    rWarpY.write(float4(r_next_y, 0.0f, 0.0f, 1.0f), gid);

    if ((gid.x & 1u) == 0u && (gid.y & 1u) == 0u) {
        uint2 cp = gid >> 1u;
        if (cp.x < xPredUV.get_width() && cp.y < xPredUV.get_height()) {
            float2 uv_c = (float2(cp) + 0.5f) / float2(float(xPredUV.get_width()), float(xPredUV.get_height()));
            float2 fc = flowTex.sample(kLinearClamp, uv_c).xy;
            float2 uvc_prev = clamp(uv_c + float2(fc.x * p.flow_scale_x, fc.y * p.flow_scale_y), 0.0f, 1.0f);
            float2 xp = xHatUV.sample(kLinearClamp, uvc_prev).xy;
            float2 cp_v = covUV.sample(kLinearClamp, uvc_prev).xy;
            float2 ruv = rPrevUV.sample(kLinearClamp, uvc_prev).xy;
            float2 kuv = kPrevUV.sample(kLinearClamp, uvc_prev).xy;
            float2 r_next_uv = clamp(1.0f + ruv / (kuv + 1.0f), float2(0.0f), float2(65504.0f));
            xPredUV.write(float4(xp.x, xp.y, 0.0f, 1.0f), cp);
            covWarpUV.write(float4(cp_v.x, cp_v.y, 0.0f, 1.0f), cp);
            rWarpUV.write(float4(r_next_uv.x, r_next_uv.y, 0.0f, 1.0f), cp);
        }
    }
}

kernel void dn_basic_motion_kalman_gain(
    texture2d<float, access::sample> srcY [[texture(0)]],
    texture2d<float, access::read> srcUV [[texture(1)]],
    texture2d<float, access::sample> xPredY [[texture(2)]],
    texture2d<float, access::read> xPredUV [[texture(3)]],
    texture2d<float, access::sample> covWarpY [[texture(4)]],
    texture2d<float, access::read> covWarpUV [[texture(5)]],
    texture2d<float, access::sample> rWarpY [[texture(6)]],
    texture2d<float, access::read> rWarpUV [[texture(7)]],
    texture2d<float, access::write> motionMaskY [[texture(8)]],
    texture2d<float, access::write> kRawY [[texture(9)]],
    texture2d<float, access::write> pPredY [[texture(10)]],
    texture2d<float, access::write> kRawUV [[texture(11)]],
    texture2d<float, access::write> pPredUV [[texture(12)]],
    constant DnBasicKalmanGainParams& p [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint hw = motionMaskY.get_width();
    uint hh = motionMaskY.get_height();
    if (gid.x >= hw || gid.y >= hh) return;

    float2 step = 1.0f / float2(float(hw), float(hh));
    float2 uv = (float2(gid) + 0.5f) * step;
    float center255 = srcY.sample(kLinearClamp, uv).x * 255.0f;

    float sad_t = 0.0f;
    float sad_s = 0.0f;
    float box255 = 0.0f;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            float2 q = clamp(uv + float2(float(dx), float(dy)) * step, 0.0f, 1.0f);
            float sy = srcY.sample(kLinearClamp, q).x * 255.0f;
            float py = xPredY.sample(kLinearClamp, q).x;
            sad_t += abs(center255 - py);
            sad_s += abs(sy - center255);
            box255 += sy;
        }
    }
    box255 *= (1.0f / 9.0f);

    float denom = (sad_s > 2.0f) ? sad_s : 9.0f;
    float ratio = sad_t / denom;
    float base = sad_t * (1.0f / 9.0f);
    float mult = dn_eval_motion_gain(
        ratio,
        p.rx[0], p.rx[1], p.rx[2], p.rx[3],
        p.ry[0], p.ry[1], p.ry[2], p.ry[3]
    );
    float motion_y = (ratio < p.rx[3])
        ? 0.0f
        : ((ratio >= p.rx[0]) ? 1.0f : clamp(1.0f - 1.0f / max(mult, 1.0f), 0.0f, 1.0f));

    float my = mult * base;
    float qy = dn_eval_lut9_255(p.q_y, box255);
    float ry = max(rWarpY.sample(kLinearClamp, uv).x, p.r0);
    float py_pred = clamp(covWarpY.sample(kLinearClamp, uv).x + my * my * qy, 0.0f, 65504.0f);
    float ky = clamp(py_pred / (py_pred + ry), 0.0f, 1.0f);

    float2 suv255 = srcUV.read(gid).xy * 255.0f;
    float2 puv255 = xPredUV.read(gid).xy;
    float2 duv = abs(suv255 - puv255);
    float quv = dn_eval_lut9_255(p.q_uv, box255);
    float2 ruv = max(rWarpUV.read(gid).xy, float2(p.r0));
    float2 puv_pred = clamp(covWarpUV.read(gid).xy + duv * duv * quv, float2(0.0f), float2(65504.0f));
    float2 kuv = clamp(puv_pred / (puv_pred + ruv), float2(0.0f), float2(1.0f));

    motionMaskY.write(float4(motion_y, 0.0f, 0.0f, 1.0f), gid);
    kRawY.write(float4(ky, 0.0f, 0.0f, 1.0f), gid);
    pPredY.write(float4(py_pred, 0.0f, 0.0f, 1.0f), gid);
    kRawUV.write(float4(kuv.x, kuv.y, 0.0f, 1.0f), gid);
    pPredUV.write(float4(puv_pred.x, puv_pred.y, 0.0f, 1.0f), gid);
}

// Split 3x3 morphological opening into 2 passes (3x3 erode -> 3x3 dilate + blend):
// 100% mathematically identical to nested 9x9 opening, with 5.4x fewer texture reads!
kernel void dn_basic_morph_erode_3x3(
    texture2d<float, access::read> kRawY [[texture(0)]],
    texture2d<float, access::read> kRawUV [[texture(1)]],
    texture2d<float, access::write> kErodePacked [[texture(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int hw = int(kErodePacked.get_width());
    int hh = int(kErodePacked.get_height());
    int x = int(gid.x);
    int y = int(gid.y);
    if (x >= hw || y >= hh) return;

    float ero_y = 1.0f;
    float2 ero_uv = float2(1.0f);
    for (int dy = -1; dy <= 1; ++dy) {
        int qy = dn_clamp_i(y + dy, hh);
        for (int dx = -1; dx <= 1; ++dx) {
            uint2 qp = uint2(dn_clamp_i(x + dx, hw), qy);
            ero_y = min(ero_y, kRawY.read(qp).x);
            ero_uv = min(ero_uv, kRawUV.read(qp).xy);
        }
    }
    kErodePacked.write(float4(ero_y, ero_uv.x, ero_uv.y, 1.0f), gid);
}

kernel void dn_basic_morph_dilate_blend(
    texture2d<float, access::read> kErodePacked [[texture(0)]],
    texture2d<float, access::read> kRawY [[texture(1)]],
    texture2d<float, access::read> kRawUV [[texture(2)]],
    texture2d<float, access::read> motionMaskY [[texture(3)]],
    texture2d<float, access::write> kFinalY [[texture(4)]],
    texture2d<float, access::write> kFinalUV [[texture(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int hw = int(kFinalY.get_width());
    int hh = int(kFinalY.get_height());
    int x = int(gid.x);
    int y = int(gid.y);
    if (x >= hw || y >= hh) return;

    float3 dil = float3(0.0f);
    for (int dy = -1; dy <= 1; ++dy) {
        int qy = dn_clamp_i(y + dy, hh);
        for (int dx = -1; dx <= 1; ++dx) {
            uint2 qp = uint2(dn_clamp_i(x + dx, hw), qy);
            dil = max(dil, kErodePacked.read(qp).xyz);
        }
    }

    float m = motionMaskY.read(gid).x;
    float raw_y = kRawY.read(gid).x;
    float2 raw_uv = kRawUV.read(gid).xy;
    float kf_y = mix(raw_y, dil.x, 1.0f - m);
    float2 kf_uv = mix(raw_uv, dil.yz, float2(1.0f - m));
    kFinalY.write(float4(kf_y, dil.x, 0.0f, 1.0f), gid);
    kFinalUV.write(float4(kf_uv.x, kf_uv.y, dil.y, dil.z), gid);
}

kernel void dn_basic_kalman_update(
    texture2d<float, access::read> srcY [[texture(0)]],
    texture2d<float, access::read> srcUV [[texture(1)]],
    texture2d<float, access::read> xPredY [[texture(2)]],
    texture2d<float, access::read> xPredUV [[texture(3)]],
    texture2d<float, access::sample> kGainY [[texture(4)]],
    texture2d<float, access::sample> pPredY [[texture(5)]],
    texture2d<float, access::read> kGainUV [[texture(6)]],
    texture2d<float, access::read> pPredUV [[texture(7)]],
    texture2d<float, access::write> xHatOutY [[texture(8)]],
    texture2d<float, access::write> xHatOutUV [[texture(9)]],
    texture2d<float, access::write> tFiltY [[texture(10)]],
    texture2d<float, access::write> tFiltUV [[texture(11)]],
    texture2d<float, access::write> covOutY [[texture(12)]],
    texture2d<float, access::write> covOutUV [[texture(13)]],
    constant DnBasicKalmanUpdateParams& p [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint w = xHatOutY.get_width();
    uint h = xHatOutY.get_height();
    if (gid.x >= w || gid.y >= h) return;

    float2 uv = (float2(gid) + 0.5f) / float2(float(w), float(h));
    float y255 = srcY.read(gid).x * 255.0f;
    float xpy = xPredY.read(gid).x;
    float2 ky_pair = kGainY.sample(kLinearClamp, uv).xy;
    float ky = ky_pair.x;
    float ky_morph = ky_pair.y;
    float py = pPredY.sample(kLinearClamp, uv).x;

    float w3_min = dn_eval_lut9_255(p.w3d_min, y255);
    float w3_max = dn_eval_lut9_255(p.w3d_max, y255);
    float wy = clamp(w3_min + (w3_max - w3_min) * ky, 0.0f, 1.0f);

    float xny = clamp(xpy + wy * (y255 - xpy), 0.0f, 255.0f);
    xHatOutY.write(float4(xny, 0.0f, 0.0f, 1.0f), gid);
    tFiltY.write(float4(xny * (1.0f / 255.0f), 0.0f, 0.0f, 1.0f), gid);
    covOutY.write(float4(max((1.0f - ky_morph) * py, 0.0f), 0.0f, 0.0f, 1.0f), gid);

    if ((gid.x & 1u) == 0u && (gid.y & 1u) == 0u) {
        uint2 cp = gid >> 1u;
        if (cp.x < xHatOutUV.get_width() && cp.y < xHatOutUV.get_height()) {
            float2 suv255 = srcUV.read(cp).xy * 255.0f;
            float2 xpuv = xPredUV.read(cp).xy;
            float4 kuv_all = kGainUV.read(cp);
            float2 kuv = kuv_all.xy;
            float2 kuv_morph = kuv_all.zw;
            float2 puv = pPredUV.read(cp).xy;
            float2 wuv = clamp(float2(w3_min) + float2(w3_max - w3_min) * kuv, float2(0.0f), float2(1.0f));
            float2 xnuv = clamp(xpuv + wuv * (suv255 - xpuv), float2(0.0f), float2(255.0f));
            xHatOutUV.write(float4(xnuv.x, xnuv.y, 0.0f, 1.0f), cp);
            float2 tfuv = xnuv * (1.0f / 255.0f);
            tFiltUV.write(float4(tfuv.x, tfuv.y, 0.0f, 1.0f), cp);
            float2 cnuv = max((float2(1.0f) - kuv_morph) * puv, float2(0.0f));
            covOutUV.write(float4(cnuv.x, cnuv.y, 0.0f, 1.0f), cp);
        }
    }
}

// Fused L2->L3 scale fusion + Kalman 2D blend (eliminates full-res spa_y/spa_uv pass & textures).
kernel void dn_basic_sfus_kblend(
    texture2d<float, access::sample> coarseY [[texture(0)]],
    texture2d<float, access::sample> coarseUV [[texture(1)]],
    texture2d<float, access::read> xHatInY [[texture(2)]],
    texture2d<float, access::read> xHatInUV [[texture(3)]],
    texture2d<float, access::sample> edgeTex [[texture(4)]],
    texture2d<float, access::sample> kGainY [[texture(5)]],
    texture2d<float, access::read> kGainUV [[texture(6)]],
    texture2d<float, access::write> dstY [[texture(7)]],
    texture2d<float, access::write> dstUV [[texture(8)]],
    texture2d<float, access::write> xHatOutY [[texture(9)]],
    texture2d<float, access::write> xHatOutUV [[texture(10)]],
    constant DnBasicSfusKblendParams& p [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint w = dstY.get_width();
    uint h = dstY.get_height();
    if (gid.x >= w || gid.y >= h) return;

    float yc = xHatInY.read(gid).x * (1.0f / 255.0f);
    float2 uv = (float2(gid) + 0.5f) / float2(float(w), float(h));
    float2 step_y = 1.0f / float2(float(coarseY.get_width()), float(coarseY.get_height()));

    float sigma = ((1.0f - min(yc, 127.0f / 255.0f) * (255.0f / 127.0f)) * p.p1 + 0.01f) * yc;
    float sigma2 = sigma * sigma;
    float k_exp = -100.0f * p.p2;

    const float2 offsets[5] = {
        float2(0.0f, -1.0f),
        float2(-1.0f, 0.0f),
        float2(0.0f, 0.0f),
        float2(1.0f, 0.0f),
        float2(0.0f, 1.0f)
    };

    float sum_y = yc;
    float w_y = 1.0f;
    float center_coarse_y = yc;
    float tap_w[5];

    for (int i = 0; i < 5; ++i) {
        float sy_c = coarseY.sample(kLinearClamp, uv + offsets[i] * step_y).x;
        if (i == 2) {
            center_coarse_y = sy_c;
        }
        float dy = sy_c - yc;
        float wt = exp(k_exp * max(0.0f, dy * dy - sigma2));
        tap_w[i] = wt;
        if (wt > p.mini_sim) {
            w_y += wt;
            sum_y += wt * sy_c;
        }
    }

    float den_y = sum_y / w_y;
    float cof_y = dn_eval_lut9_01(p.scale_weight_lut, center_coarse_y);
    float edge = edgeTex.sample(kLinearClamp, uv).x;
    float sy = clamp(mix(yc, mix(den_y, yc, clamp(edge * p.edge_prot, 0.0f, 1.0f)), cof_y), 0.0f, 1.0f);

    float ky = kGainY.sample(kLinearClamp, uv).x;
    float kmap_y = 1.0f / (1.0f + exp(5.0f - 10.0f * ky));
    float w2_min = dn_eval_lut9_01(p.w2d_min, sy);
    float w2_max = dn_eval_lut9_01(p.w2d_max, sy);
    float wy = clamp((w2_max > w2_min) ? (w2_min + kmap_y * (w2_max - w2_min)) : w2_min, 0.0f, 1.0f);

    float out_y = clamp(mix(yc, sy, wy), 0.0f, 1.0f);
    dstY.write(float4(out_y, 0.0f, 0.0f, 1.0f), gid);
    xHatOutY.write(float4(out_y * 255.0f, 0.0f, 0.0f, 1.0f), gid);

    if ((gid.x & 1u) == 0u && (gid.y & 1u) == 0u) {
        uint2 cp = gid >> 1u;
        if (cp.x < dstUV.get_width() && cp.y < dstUV.get_height()) {
            float2 uvc = xHatInUV.read(cp).xy * (1.0f / 255.0f);
            float2 step_uv = 1.0f / float2(float(coarseUV.get_width()), float(coarseUV.get_height()));
            float2 sum_uv = uvc;
            float w_uv = 1.0f;
            for (int i = 0; i < 5; ++i) {
                if (tap_w[i] > p.mini_sim) {
                    float2 suv = coarseUV.sample(kLinearClamp, uv + offsets[i] * step_uv).xy;
                    float wt_uv = tap_w[i] * p.weight_uv_ratio;
                    w_uv += wt_uv;
                    sum_uv += wt_uv * suv;
                }
            }
            float2 den_uv = sum_uv / w_uv;
            float edge_uv = clamp(edge * p.edge_prot_uv, 0.0f, 1.0f);
            float2 spa_uv = clamp(mix(uvc, mix(den_uv, uvc, edge_uv), p.scale_weight_uv), float2(0.0f), float2(1.0f));

            float2 kuv = kGainUV.read(cp).xy;
            float2 kmap_uv = 1.0f / (1.0f + exp(5.0f - 10.0f * kuv));
            float uv_min = w2_min * p.uv_ratio_min;
            float uv_max = w2_max * p.uv_ratio_max;
            float2 wuv = clamp(
                (uv_max > uv_min) ? (float2(uv_min) + kmap_uv * float2(uv_max - uv_min)) : float2(uv_min),
                float2(0.0f),
                float2(1.0f)
            );
            float2 out_uv = clamp(mix(uvc, spa_uv, wuv), float2(0.0f), float2(1.0f));
            dstUV.write(float4(out_uv.x, out_uv.y, 0.0f, 1.0f), cp);
            float2 xnuv = out_uv * 255.0f;
            xHatOutUV.write(float4(xnuv.x, xnuv.y, 0.0f, 1.0f), cp);
        }
    }
}

kernel void dn_basic_kalman_blend(
    texture2d<float, access::read> xHatInY [[texture(0)]],
    texture2d<float, access::read> xHatInUV [[texture(1)]],
    texture2d<float, access::read> spaOutY [[texture(2)]],
    texture2d<float, access::read> spaOutUV [[texture(3)]],
    texture2d<float, access::sample> motionMaskY [[texture(4)]],
    texture2d<float, access::write> dstY [[texture(5)]],
    texture2d<float, access::write> dstUV [[texture(6)]],
    texture2d<float, access::write> xHatOutY [[texture(7)]],
    texture2d<float, access::write> xHatOutUV [[texture(8)]],
    constant DnBasicKalmanBlendParams& p [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint w = dstY.get_width();
    uint h = dstY.get_height();
    if (gid.x >= w || gid.y >= h) return;

    float2 uv = (float2(gid) + 0.5f) / float2(float(w), float(h));
    float m = motionMaskY.sample(kLinearClamp, uv).x;

    float sy = spaOutY.read(gid).x;
    float w2_min = dn_eval_lut9_01(p.w2d_min, sy);
    float w2_max = dn_eval_lut9_01(p.w2d_max, sy);
    float wy = clamp((w2_max > w2_min) ? (w2_min + m * (w2_max - w2_min)) : w2_min, 0.0f, 1.0f);

    float ty = xHatInY.read(gid).x * (1.0f / 255.0f);
    float out_y = clamp(mix(ty, sy, wy), 0.0f, 1.0f);
    dstY.write(float4(out_y, 0.0f, 0.0f, 1.0f), gid);
    xHatOutY.write(float4(out_y * 255.0f, 0.0f, 0.0f, 1.0f), gid);

    if ((gid.x & 1u) == 0u && (gid.y & 1u) == 0u) {
        uint2 cp = gid >> 1u;
        if (cp.x < dstUV.get_width() && cp.y < dstUV.get_height()) {
            float uv_min = w2_min * p.uv_ratio_min;
            float uv_max = w2_max * p.uv_ratio_max;
            float wuv = clamp((uv_max > uv_min) ? (uv_min + m * (uv_max - uv_min)) : uv_min, 0.0f, 1.0f);
            float2 tuv = xHatInUV.read(cp).xy * (1.0f / 255.0f);
            float2 suv = spaOutUV.read(cp).xy;
            float2 out_uv = clamp(mix(tuv, suv, wuv), float2(0.0f), float2(1.0f));
            dstUV.write(float4(out_uv.x, out_uv.y, 0.0f, 1.0f), cp);
            float2 xnuv = out_uv * 255.0f;
            xHatOutUV.write(float4(xnuv.x, xnuv.y, 0.0f, 1.0f), cp);
        }
    }
}

// ============================================================================
// Direct RGBA16Float -> P010/NV12 Passthrough Quad & AI NN Post-Process Kernels
// ============================================================================

kernel void dn_rgba_to_yuv_quad(
    texture2d<float, access::read> src [[texture(0)]],
    texture2d<float, access::write> yPlane [[texture(1)]],
    texture2d<float, access::write> cbcrPlane [[texture(2)]],
    constant DnYuvOutParams& out [[buffer(0)]],
    device const float4* lutTable [[buffer(1)]],
    uint2 qid [[thread_position_in_grid]]
) {
    uint qw = cbcrPlane.get_width();
    uint qh = cbcrPlane.get_height();
    if (qid.x >= qw || qid.y >= qh) return;
    uint2 p00 = qid * 2u;
    float3 rgb00 = src.read(p00).xyz;
    float3 rgb01 = src.read(p00 + uint2(1u, 0u)).xyz;
    float3 rgb10 = src.read(p00 + uint2(0u, 1u)).xyz;
    float3 rgb11 = src.read(p00 + uint2(1u, 1u)).xyz;
    dn_write_yuv_quad(rgb00, rgb01, rgb10, rgb11, qid, yPlane, cbcrPlane, out, lutTable);
}

kernel void ai_extract_bt601_u8(
    texture2d<float, access::sample> src [[texture(0)]],
    texture2d<float, access::write> dst [[texture(1)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint w = dst.get_width();
    uint h = dst.get_height();
    if (gid.x >= w || gid.y >= h) return;
    float2 uv = (float2(gid) + 0.5f) / float2(float(w), float(h));
    float3 rgb = clamp(src.sample(kLinearClamp, uv).xyz, 0.0f, 1.0f);
    float y = clamp(0.299f * rgb.x + 0.587f * rgb.y + 0.114f * rgb.z, 0.0f, 1.0f);
    dst.write(float4(y, 0.0f, 0.0f, 1.0f), gid);
}

kernel void ai_laplacian_residual(
    texture2d<float, access::read> fullTex [[texture(0)]],
    texture2d<float, access::sample> lowTex [[texture(1)]],
    texture2d<float, access::write> lapOut [[texture(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint w = lapOut.get_width();
    uint h = lapOut.get_height();
    if (gid.x >= w || gid.y >= h) return;
    float2 uv = (float2(gid) + 0.5f) / float2(float(w), float(h));
    float3 hi = fullTex.read(gid).xyz;
    float3 lo = lowTex.sample(kLinearClamp, uv).xyz;
    float3 lap = (hi - lo + 1.0f) * 0.5f;
    lapOut.write(float4(lap, 1.0f), gid);
}

kernel void ai_flow_clear_counts(
    device uint* counts [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x == 0u && gid.y == 0u) {
        counts[0] = 0u;
        counts[1] = 0u;
    }
}

kernel void ai_flow_count_stats(
    texture2d<float, access::read> flowIn [[texture(0)]],
    constant AiFlowStatsParams& p [[buffer(0)]],
    device atomic_uint* counts [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint gw = flowIn.get_width();
    uint gh = flowIn.get_height();
    if (gid.x >= gw || gid.y >= gh) return;
    float2 f = flowIn.read(gid).xy;
    float mag2 = dot(f, f);
    if (mag2 < p.th_low) {
        atomic_fetch_add_explicit(&counts[0], 1u, memory_order_relaxed);
    }
    if (mag2 > p.th_high) {
        atomic_fetch_add_explicit(&counts[1], 1u, memory_order_relaxed);
    }
}

kernel void ai_flow_ratio_prepare_tex(
    texture2d<float, access::read> flowIn [[texture(0)]],
    texture2d<float, access::write> magErodeOut [[texture(1)]],
    constant AiFlowStatsParams& p [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.ds_w || gid.y >= p.ds_h) return;
    uint gw = max(flowIn.get_width(), 1u);
    uint gh = max(flowIn.get_height(), 1u);
    int dx = int(gid.x);
    int dy = int(gid.y);
    int ds_w = int(p.ds_w);
    int ds_h = int(p.ds_h);

    float center_m = 0.0f;
    float eroded = 1.0e30f;
    for (int oy = -1; oy <= 1; ++oy) {
        int ny = clamp(dy + oy, 0, max(ds_h - 1, 0));
        uint fy_i = min(uint(ny) * 4u, gh - 1u);
        for (int ox = -1; ox <= 1; ++ox) {
            int nx = clamp(dx + ox, 0, max(ds_w - 1, 0));
            uint fx_i = min(uint(nx) * 4u, gw - 1u);
            float2 fv = flowIn.read(uint2(fx_i, fy_i)).xy;
            float m = sqrt(dot(fv, fv));
            if (ox == 0 && oy == 0) {
                center_m = m;
            }
            eroded = min(eroded, m);
        }
    }
    magErodeOut.write(float4(center_m, eroded, 0.0f, 1.0f), gid);
}

kernel void ai_flow_stabilize_tex(
    texture2d<float, access::read> flowIn [[texture(0)]],
    texture2d<float, access::read> magErodeDs [[texture(1)]],
    texture2d<float, access::write> flowOut [[texture(2)]],
    constant AiFlowStabParams& p [[buffer(0)]],
    device const uint* counts [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint gw = flowOut.get_width();
    uint gh = flowOut.get_height();
    if (gid.x >= gw || gid.y >= gh) return;

    float total = max(float(gw * gh), 1.0f);
    float frac_low = float(counts[0]) / total;
    float frac_high = float(counts[1]) / total;

    bool gate_sq = (p.flow_gate != 0u) && (frac_low >= p.frac_low_thr);
    bool apply_ratio = (p.flow_gate != 0u) && (frac_high < p.frac_high_thr);
    float A = p.flow_sq_a;
    float B = p.flow_sq_b;
    bool do_sq = gate_sq && (B > 0.0f) && (B <= 1.0f);
    bool hard = do_sq && ((B - A) <= 1.0e-6f);
    float a2 = A * A;
    float b2 = B * B;
    float denom = max(1.0f - B, 1.0e-6f);

    float2 f = flowIn.read(gid).xy;
    float mag2 = dot(f, f);
    float mag = (apply_ratio || do_sq) ? sqrt(mag2) : 0.0f;

    if (do_sq) {
        if (hard) {
            if (mag2 < b2) {
                f = float2(0.0f);
            }
        } else if (a2 > 0.0f && mag2 < a2) {
            f = float2(0.0f);
        } else if (mag2 < b2) {
            f *= mag;
        } else if (mag2 < 1.0f) {
            float numer = b2 + ((mag - B) * (1.0f - b2)) / denom;
            f *= numer / max(mag, 1.0e-6f);
        }
    }

    if (apply_ratio && mag > p.flow_shrink) {
        uint2 ds_coord = uint2(
            min(gid.x >> 2u, max(p.ds_w, 1u) - 1u),
            min(gid.y >> 2u, max(p.ds_h, 1u) - 1u)
        );
        float2 me = magErodeDs.read(ds_coord).xy;
        float r = me.y / (me.x + 1.0e-6f);
        float r2 = r * r;
        float r4 = r2 * r2;
        float r8 = r4 * r4;
        float scale = min(max(r8, (me.y * 0.3f) / max(mag, 1.0e-6f)), 1.0f);
        f *= scale;
    }

    flowOut.write(float4(f.x, f.y, 0.0f, 1.0f), gid);
}

kernel void ai_sigma_map_pack_fp16(
    texture2d<float, access::read> currLow [[texture(0)]],
    constant AiSigmaPackParams& p [[buffer(0)]],
    device half* dstBuf [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.ml_w || gid.y >= p.ml_h) return;

    uint sx = (p.is_portrait == 0u)
        ? (gid.x << 1u)
        : ((p.ml_h - 1u - gid.y) << 1u);
    uint sy = (p.is_portrait == 0u)
        ? (gid.y << 1u)
        : (gid.x << 1u);

    float g = clamp(currLow.read(uint2(sx, sy)).y, 0.0f, 1.0f);
    float u = g * 8.0f;
    int i0 = clamp(int(floor(u)), 0, 8);
    int i1 = min(i0 + 1, 8);
    float frac = u - float(i0);
    float w = mix(p.luma_weight[i0], p.luma_weight[i1], frac);
    float q = floor(clamp(w * 32.0f, 0.0f, 255.0f)) * 0.03125f;
    dstBuf[gid.y * p.ml_w + gid.x] = half(q);
}

kernel void ai_pack_rgb_s2d_fp16(
    texture2d<float, access::read> srcLow [[texture(0)]],
    constant AiPackParams& p [[buffer(0)]],
    device half* dstBuf [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.ml_w || gid.y >= p.ml_h) return;

    uint plane = p.ml_w * p.ml_h;
    uint base = gid.y * p.ml_w + gid.x;

    for (uint py = 0u; py < 2u; ++py) {
        for (uint px = 0u; px < 2u; ++px) {
            uint sub = (py << 1u) | px;
            uint sx = (p.is_portrait == 0u)
                ? ((gid.x << 1u) | px)
                : ((p.ml_h << 1u) - 1u - ((gid.y << 1u) + py));
            uint sy = (p.is_portrait == 0u)
                ? ((gid.y << 1u) | py)
                : ((gid.x << 1u) | px);
            float3 rgb = clamp(srcLow.read(uint2(sx, sy)).xyz, 0.0f, 1.0f);
            dstBuf[(0u + sub) * plane + base] = half(rgb.x);
            dstBuf[(4u + sub) * plane + base] = half(rgb.y);
            dstBuf[(8u + sub) * plane + base] = half(rgb.z);
        }
    }
}

kernel void ai_unpack_rgb12_d2s_fp16(
    texture2d<float, access::write> dstTex0 [[texture(0)]],
    texture2d<float, access::write> dstTex1 [[texture(1)]],
    constant AiPackParams& p [[buffer(0)]],
    device const half* srcBuf [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint low_w = dstTex0.get_width();
    uint low_h = dstTex0.get_height();
    if (gid.x >= low_w || gid.y >= low_h) return;

    uint ml_x;
    uint ml_y;
    uint sub;
    if (p.is_portrait == 0u) {
        ml_x = gid.x >> 1u;
        ml_y = gid.y >> 1u;
        sub = ((gid.y & 1u) << 1u) | (gid.x & 1u);
    } else {
        uint inv_x = low_w - 1u - gid.x;
        ml_y = inv_x >> 1u;
        ml_x = gid.y >> 1u;
        sub = ((inv_x & 1u) << 1u) | (gid.y & 1u);
    }

    uint plane = p.ml_w * p.ml_h;
    uint base = ml_y * p.ml_w + ml_x;
    float r = clamp(float(srcBuf[(0u + sub) * plane + base]), 0.0f, 1.0f);
    float g = clamp(float(srcBuf[(4u + sub) * plane + base]), 0.0f, 1.0f);
    float b = clamp(float(srcBuf[(8u + sub) * plane + base]), 0.0f, 1.0f);
    float4 px = float4(r, g, b, 1.0f);
    dstTex0.write(px, gid);
    dstTex1.write(px, gid);
}

kernel void ai_unpack_gamma_fp16(
    texture2d<float, access::write> weightOut [[texture(0)]],
    constant AiUnpackGammaParams& p [[buffer(0)]],
    device const half* srcBuf [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint w_w = weightOut.get_width();
    uint w_h = weightOut.get_height();
    if (gid.x >= w_w || gid.y >= w_h) return;

    uint idx = (p.is_portrait == 0u)
        ? (gid.y * p.ml_w + gid.x)
        : ((p.ml_h - 1u - gid.x) * p.ml_w + gid.y);
    float w = clamp(float(srcBuf[idx]), p.clip0, p.clip1);
    weightOut.write(float4(w, 0.0f, 0.0f, 1.0f), gid);
}

kernel void ai_final_combine(
    texture2d<float, access::sample> currLow [[texture(0)]],
    texture2d<float, access::sample> resultLow [[texture(1)]],
    texture2d<float, access::read> srcFull [[texture(2)]],
    texture2d<float, access::write> dstFull [[texture(3)]],
    texture2d<float, access::write> prevUnenhOut [[texture(4)]],
    constant AiCombineParams& p [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint w = dstFull.get_width();
    uint h = dstFull.get_height();
    if (gid.x >= w || gid.y >= h) return;

    float2 uv = (float2(gid) + 0.5f) / float2(float(w), float(h));
    float4 src_px = srcFull.read(gid);
    float3 base = resultLow.sample(kLinearClamp, uv).xyz;
    float3 lap = src_px.xyz - currLow.sample(kLinearClamp, uv).xyz;
    float3 enh = clamp(base + lap * p.enhance_ratio, 0.0f, 1.0f);
    float3 unenh = clamp(base + lap, 0.0f, 1.0f);
    dstFull.write(float4(enh, src_px.w), gid);
    prevUnenhOut.write(float4(unenh, src_px.w), gid);
}

kernel void ai_final_combine_yuv(
    texture2d<float, access::read> srcFull [[texture(0)]],
    texture2d<float, access::sample> currLow [[texture(1)]],
    texture2d<float, access::sample> resultLow [[texture(2)]],
    texture2d<float, access::write> yPlane [[texture(3)]],
    texture2d<float, access::write> cbcrPlane [[texture(4)]],
    texture2d<float, access::write> prevUnenhOut [[texture(5)]],
    constant AiCombineYuvParams& p [[buffer(0)]],
    device const float4* lutTable [[buffer(1)]],
    uint2 qid [[thread_position_in_grid]]
) {
    uint qw = cbcrPlane.get_width();
    uint qh = cbcrPlane.get_height();
    if (qid.x >= qw || qid.y >= qh) return;

    float2 inv_full = 1.0f / float2(float(yPlane.get_width()), float(yPlane.get_height()));
    uint2 p00 = qid * 2u;
    uint2 p01 = p00 + uint2(1u, 0u);
    uint2 p10 = p00 + uint2(0u, 1u);
    uint2 p11 = p00 + uint2(1u, 1u);

    float2 uv00 = (float2(p00) + 0.5f) * inv_full;
    float2 uv01 = (float2(p01) + 0.5f) * inv_full;
    float2 uv10 = (float2(p10) + 0.5f) * inv_full;
    float2 uv11 = (float2(p11) + 0.5f) * inv_full;

    float4 s00 = srcFull.read(p00);
    float4 s01 = srcFull.read(p01);
    float4 s10 = srcFull.read(p10);
    float4 s11 = srcFull.read(p11);

    float3 b00 = resultLow.sample(kLinearClamp, uv00).xyz;
    float3 b01 = resultLow.sample(kLinearClamp, uv01).xyz;
    float3 b10 = resultLow.sample(kLinearClamp, uv10).xyz;
    float3 b11 = resultLow.sample(kLinearClamp, uv11).xyz;

    float3 l00 = s00.xyz - currLow.sample(kLinearClamp, uv00).xyz;
    float3 l01 = s01.xyz - currLow.sample(kLinearClamp, uv01).xyz;
    float3 l10 = s10.xyz - currLow.sample(kLinearClamp, uv10).xyz;
    float3 l11 = s11.xyz - currLow.sample(kLinearClamp, uv11).xyz;

    float er = p.comb.enhance_ratio;
    float3 o00 = clamp(b00 + l00 * er, 0.0f, 1.0f);
    float3 o01 = clamp(b01 + l01 * er, 0.0f, 1.0f);
    float3 o10 = clamp(b10 + l10 * er, 0.0f, 1.0f);
    float3 o11 = clamp(b11 + l11 * er, 0.0f, 1.0f);

    prevUnenhOut.write(float4(clamp(b00 + l00, 0.0f, 1.0f), s00.w), p00);
    prevUnenhOut.write(float4(clamp(b01 + l01, 0.0f, 1.0f), s01.w), p01);
    prevUnenhOut.write(float4(clamp(b10 + l10, 0.0f, 1.0f), s10.w), p10);
    prevUnenhOut.write(float4(clamp(b11 + l11, 0.0f, 1.0f), s11.w), p11);

    dn_write_yuv_quad(o00, o01, o10, o11, qid, yPlane, cbcrPlane, p.out, lutTable);
}

kernel void ai_lap_blend_combine(
    texture2d<float, access::sample> prevFull [[texture(0)]],
    texture2d<float, access::sample> flowTex [[texture(1)]],
    texture2d<float, access::sample> lowOfAligned [[texture(2)]],
    texture2d<float, access::sample> currLow [[texture(3)]],
    texture2d<float, access::sample> weightLow [[texture(4)]],
    texture2d<float, access::sample> resultLow [[texture(5)]],
    texture2d<float, access::read> srcFull [[texture(6)]],
    texture2d<float, access::write> dstFull [[texture(7)]],
    texture2d<float, access::write> prevUnenhOut [[texture(8)]],
    constant AiCombineParams& p [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint w = dstFull.get_width();
    uint h = dstFull.get_height();
    if (gid.x >= w || gid.y >= h) return;

    float2 uv = (float2(gid) + 0.5f) / float2(float(w), float(h));
    float2 f = flowTex.sample(kLinearClamp, uv).xy;
    float2 uv_prev = clamp(uv + float2(f.x * p.flow_scale_x, f.y * p.flow_scale_y), 0.0f, 1.0f);

    float4 src_px = srcFull.read(gid);
    float wt = clamp(weightLow.sample(kLinearClamp, uv).x * p.hf_ratio, 0.0f, 1.0f);
    float3 lap_prev = prevFull.sample(kLinearClamp, uv_prev).xyz - lowOfAligned.sample(kLinearClamp, uv).xyz;
    float3 lap_curr = src_px.xyz - currLow.sample(kLinearClamp, uv).xyz;
    float3 lap = mix(lap_prev, lap_curr, wt);
    float3 base = resultLow.sample(kLinearClamp, uv).xyz;

    dstFull.write(float4(clamp(base + lap * p.enhance_ratio, 0.0f, 1.0f), src_px.w), gid);
    prevUnenhOut.write(float4(clamp(base + lap, 0.0f, 1.0f), src_px.w), gid);
}

kernel void ai_lap_blend_combine_yuv(
    texture2d<float, access::sample> prevFull [[texture(0)]],
    texture2d<float, access::sample> flowTex [[texture(1)]],
    texture2d<float, access::sample> lowOfAligned [[texture(2)]],
    texture2d<float, access::sample> currLow [[texture(3)]],
    texture2d<float, access::sample> weightLow [[texture(4)]],
    texture2d<float, access::sample> resultLow [[texture(5)]],
    texture2d<float, access::read> srcFull [[texture(6)]],
    texture2d<float, access::write> yPlane [[texture(7)]],
    texture2d<float, access::write> cbcrPlane [[texture(8)]],
    texture2d<float, access::write> prevUnenhOut [[texture(9)]],
    constant AiCombineYuvParams& p [[buffer(0)]],
    device const float4* lutTable [[buffer(1)]],
    uint2 qid [[thread_position_in_grid]]
) {
    uint qw = cbcrPlane.get_width();
    uint qh = cbcrPlane.get_height();
    if (qid.x >= qw || qid.y >= qh) return;

    float2 inv_full = 1.0f / float2(float(yPlane.get_width()), float(yPlane.get_height()));
    float2 uv_q = (float2(qid) + 0.5f) / float2(float(qw), float(qh));
    float2 f = flowTex.sample(kLinearClamp, uv_q).xy;
    float2 flow_delta = float2(f.x * p.comb.flow_scale_x, f.y * p.comb.flow_scale_y);
    float wt = clamp(weightLow.sample(kLinearClamp, uv_q).x * p.comb.hf_ratio, 0.0f, 1.0f);

    uint2 p00 = qid * 2u;
    uint2 p01 = p00 + uint2(1u, 0u);
    uint2 p10 = p00 + uint2(0u, 1u);
    uint2 p11 = p00 + uint2(1u, 1u);

    float2 uv00 = (float2(p00) + 0.5f) * inv_full;
    float2 uv01 = (float2(p01) + 0.5f) * inv_full;
    float2 uv10 = (float2(p10) + 0.5f) * inv_full;
    float2 uv11 = (float2(p11) + 0.5f) * inv_full;

    float4 s00 = srcFull.read(p00);
    float4 s01 = srcFull.read(p01);
    float4 s10 = srcFull.read(p10);
    float4 s11 = srcFull.read(p11);

    float3 b00 = resultLow.sample(kLinearClamp, uv00).xyz;
    float3 b01 = resultLow.sample(kLinearClamp, uv01).xyz;
    float3 b10 = resultLow.sample(kLinearClamp, uv10).xyz;
    float3 b11 = resultLow.sample(kLinearClamp, uv11).xyz;

    float3 lp00 = prevFull.sample(kLinearClamp, clamp(uv00 + flow_delta, 0.0f, 1.0f)).xyz - lowOfAligned.sample(kLinearClamp, uv00).xyz;
    float3 lp01 = prevFull.sample(kLinearClamp, clamp(uv01 + flow_delta, 0.0f, 1.0f)).xyz - lowOfAligned.sample(kLinearClamp, uv01).xyz;
    float3 lp10 = prevFull.sample(kLinearClamp, clamp(uv10 + flow_delta, 0.0f, 1.0f)).xyz - lowOfAligned.sample(kLinearClamp, uv10).xyz;
    float3 lp11 = prevFull.sample(kLinearClamp, clamp(uv11 + flow_delta, 0.0f, 1.0f)).xyz - lowOfAligned.sample(kLinearClamp, uv11).xyz;

    float3 l00 = mix(lp00, s00.xyz - currLow.sample(kLinearClamp, uv00).xyz, wt);
    float3 l01 = mix(lp01, s01.xyz - currLow.sample(kLinearClamp, uv01).xyz, wt);
    float3 l10 = mix(lp10, s10.xyz - currLow.sample(kLinearClamp, uv10).xyz, wt);
    float3 l11 = mix(lp11, s11.xyz - currLow.sample(kLinearClamp, uv11).xyz, wt);

    float er = p.comb.enhance_ratio;
    float3 o00 = clamp(b00 + l00 * er, 0.0f, 1.0f);
    float3 o01 = clamp(b01 + l01 * er, 0.0f, 1.0f);
    float3 o10 = clamp(b10 + l10 * er, 0.0f, 1.0f);
    float3 o11 = clamp(b11 + l11 * er, 0.0f, 1.0f);

    prevUnenhOut.write(float4(clamp(b00 + l00, 0.0f, 1.0f), s00.w), p00);
    prevUnenhOut.write(float4(clamp(b01 + l01, 0.0f, 1.0f), s01.w), p01);
    prevUnenhOut.write(float4(clamp(b10 + l10, 0.0f, 1.0f), s10.w), p10);
    prevUnenhOut.write(float4(clamp(b11 + l11, 0.0f, 1.0f), s11.w), p11);

    dn_write_yuv_quad(o00, o01, o10, o11, qid, yPlane, cbcrPlane, p.out, lutTable);
}

kernel void ai_light_blend(
    texture2d<float, access::sample> prevFull [[texture(0)]],
    texture2d<float, access::sample> flowTex [[texture(1)]],
    texture2d<float, access::read> currFull [[texture(2)]],
    texture2d<float, access::sample> weightLow [[texture(3)]],
    texture2d<float, access::write> dstFull [[texture(4)]],
    texture2d<float, access::write> prevFullOut [[texture(5)]],
    constant AiCombineParams& p [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint w = dstFull.get_width();
    uint h = dstFull.get_height();
    if (gid.x >= w || gid.y >= h) return;

    float2 uv = (float2(gid) + 0.5f) / float2(float(w), float(h));
    float2 f = flowTex.sample(kLinearClamp, uv).xy;
    float2 uv_prev = clamp(uv + float2(f.x * p.flow_scale_x, f.y * p.flow_scale_y), 0.0f, 1.0f);
    float3 prev_rgb = prevFull.sample(kLinearClamp, uv_prev).xyz;
    float4 curr_px = currFull.read(gid);
    float wt = clamp(weightLow.sample(kLinearClamp, uv).x, 0.0f, 1.0f);
    float4 out = float4(clamp(mix(prev_rgb, curr_px.xyz, wt), 0.0f, 1.0f), curr_px.w);
    dstFull.write(out, gid);
    prevFullOut.write(out, gid);
}

kernel void ai_light_blend_yuv(
    texture2d<float, access::sample> prevFull [[texture(0)]],
    texture2d<float, access::sample> flowTex [[texture(1)]],
    texture2d<float, access::read> currFull [[texture(2)]],
    texture2d<float, access::sample> weightLow [[texture(3)]],
    texture2d<float, access::write> yPlane [[texture(4)]],
    texture2d<float, access::write> cbcrPlane [[texture(5)]],
    texture2d<float, access::write> prevFullOut [[texture(6)]],
    constant AiCombineYuvParams& p [[buffer(0)]],
    device const float4* lutTable [[buffer(1)]],
    uint2 qid [[thread_position_in_grid]]
) {
    uint qw = cbcrPlane.get_width();
    uint qh = cbcrPlane.get_height();
    if (qid.x >= qw || qid.y >= qh) return;

    float2 inv_full = 1.0f / float2(float(yPlane.get_width()), float(yPlane.get_height()));
    float2 uv_q = (float2(qid) + 0.5f) / float2(float(qw), float(qh));
    float2 f = flowTex.sample(kLinearClamp, uv_q).xy;
    float2 flow_delta = float2(f.x * p.comb.flow_scale_x, f.y * p.comb.flow_scale_y);
    float wt = clamp(weightLow.sample(kLinearClamp, uv_q).x, 0.0f, 1.0f);

    uint2 p00 = qid * 2u;
    uint2 p01 = p00 + uint2(1u, 0u);
    uint2 p10 = p00 + uint2(0u, 1u);
    uint2 p11 = p00 + uint2(1u, 1u);

    float4 c00 = currFull.read(p00);
    float4 c01 = currFull.read(p01);
    float4 c10 = currFull.read(p10);
    float4 c11 = currFull.read(p11);

    float3 r00 = prevFull.sample(kLinearClamp, clamp((float2(p00) + 0.5f) * inv_full + flow_delta, 0.0f, 1.0f)).xyz;
    float3 r01 = prevFull.sample(kLinearClamp, clamp((float2(p01) + 0.5f) * inv_full + flow_delta, 0.0f, 1.0f)).xyz;
    float3 r10 = prevFull.sample(kLinearClamp, clamp((float2(p10) + 0.5f) * inv_full + flow_delta, 0.0f, 1.0f)).xyz;
    float3 r11 = prevFull.sample(kLinearClamp, clamp((float2(p11) + 0.5f) * inv_full + flow_delta, 0.0f, 1.0f)).xyz;

    float3 o00 = clamp(mix(r00, c00.xyz, wt), 0.0f, 1.0f);
    float3 o01 = clamp(mix(r01, c01.xyz, wt), 0.0f, 1.0f);
    float3 o10 = clamp(mix(r10, c10.xyz, wt), 0.0f, 1.0f);
    float3 o11 = clamp(mix(r11, c11.xyz, wt), 0.0f, 1.0f);

    prevFullOut.write(float4(o00, c00.w), p00);
    prevFullOut.write(float4(o01, c01.w), p01);
    prevFullOut.write(float4(o10, c10.w), p10);
    prevFullOut.write(float4(o11, c11.w), p11);

    dn_write_yuv_quad(o00, o01, o10, o11, qid, yPlane, cbcrPlane, p.out, lutTable);
}
