
#include <metal_stdlib>
using namespace metal;

struct P010Parameters {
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

inline float psk_dot3(float4 row, float first, float second, float third) {
    return fma(row.z, third, fma(row.y, second, row.x * first));
}

inline float psk_clip_unit(float value) {
    if (isnan(value) || value <= 0.0f) {
        return 0.0f;
    }
    if (value >= 1.0f) {
        return 1.0f;
    }
    return value;
}

inline uint psk_unpack_code(float normalized_word,
                            uint shift,
                            uint mask,
                            float minimum,
                            float maximum) {
    // R16Unorm/RG16Unorm read 返回 word/65535。先重建 16 位 word，再忽略
    // P010 低 6 位；+0.5 仅补偿 UNORM->float 的表示误差，不改变整数位型。
    float reconstructed = floor(fma(normalized_word, 65535.0f, 0.5f));
    uint word = uint(clamp(reconstructed, 0.0f, 65535.0f));
    uint code = (word >> shift) & mask;
    return uint(clamp(float(code), minimum, maximum));
}

inline uint psk_quantize_code(float value,
                              float offset,
                              float scale,
                              float minimum,
                              float maximum) {
    float code = clamp(fma(value, scale, offset), minimum, maximum);
    return uint(floor(code + 0.5f));
}

inline float psk_pack_unorm(uint code, uint shift, uint mask) {
    uint word = (code & mask) << shift;
    return float(word) * (1.0f / 65535.0f);
}

kernel void psk_p010_decode(
    texture2d<float, access::read> y_plane [[texture(0)]],
    texture2d<float, access::read> cbcr_plane [[texture(1)]],
    texture2d<half, access::write> rgba [[texture(2)]],
    constant P010Parameters& parameters [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= rgba.get_width() || gid.y >= rgba.get_height()) {
        return;
    }

    uint y_code = psk_unpack_code(
        y_plane.read(gid).r,
        parameters.storage.x,
        parameters.storage.y,
        parameters.code_limits.x,
        parameters.code_limits.y);
    float2 cbcr_word = cbcr_plane.read(gid / 2u).rg;
    uint cb_code = psk_unpack_code(
        cbcr_word.x,
        parameters.storage.x,
        parameters.storage.y,
        parameters.code_limits.z,
        parameters.code_limits.w);
    uint cr_code = psk_unpack_code(
        cbcr_word.y,
        parameters.storage.x,
        parameters.storage.y,
        parameters.code_limits.z,
        parameters.code_limits.w);

    float y = (float(y_code) - parameters.decode_code.x) *
        parameters.decode_code.y;
    float cb = (float(cb_code) - parameters.decode_code.z) *
        parameters.decode_code.w;
    float cr = (float(cr_code) - parameters.decode_code.z) *
        parameters.decode_code.w;
    float r = psk_clip_unit(psk_dot3(parameters.ycbcr_to_r, y, cb, cr));
    float g = psk_clip_unit(psk_dot3(parameters.ycbcr_to_g, y, cb, cr));
    float b = psk_clip_unit(psk_dot3(parameters.ycbcr_to_b, y, cb, cr));
    rgba.write(half4(half(r), half(g), half(b), half(1.0f)), gid);
}

inline float3 psk_read_rgb(
    texture2d<half, access::read> rgba,
    uint2 coordinate) {
    half4 value = rgba.read(coordinate);
    return float3(
        psk_clip_unit(float(value.r)),
        psk_clip_unit(float(value.g)),
        psk_clip_unit(float(value.b)));
}

inline float3 psk_y_cb_cr(float3 rgb,
                          constant P010Parameters& parameters) {
    return float3(
        psk_dot3(parameters.rgb_to_y, rgb.r, rgb.g, rgb.b),
        psk_dot3(parameters.rgb_to_cb, rgb.r, rgb.g, rgb.b),
        psk_dot3(parameters.rgb_to_cr, rgb.r, rgb.g, rgb.b));
}

kernel void psk_p010_encode(
    texture2d<half, access::read> rgba [[texture(0)]],
    texture2d<float, access::write> y_plane [[texture(1)]],
    texture2d<float, access::write> cbcr_plane [[texture(2)]],
    constant P010Parameters& parameters [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= cbcr_plane.get_width() ||
        gid.y >= cbcr_plane.get_height()) {
        return;
    }

    uint2 p00 = gid * 2u;
    uint2 p01 = p00 + uint2(1u, 0u);
    uint2 p10 = p00 + uint2(0u, 1u);
    uint2 p11 = p00 + uint2(1u, 1u);
    float3 c00 = psk_y_cb_cr(psk_read_rgb(rgba, p00), parameters);
    float3 c01 = psk_y_cb_cr(psk_read_rgb(rgba, p01), parameters);
    float3 c10 = psk_y_cb_cr(psk_read_rgb(rgba, p10), parameters);
    float3 c11 = psk_y_cb_cr(psk_read_rgb(rgba, p11), parameters);

    uint y00 = psk_quantize_code(
        c00.x, parameters.encode_code.x, parameters.encode_code.y,
        parameters.code_limits.x, parameters.code_limits.y);
    uint y01 = psk_quantize_code(
        c01.x, parameters.encode_code.x, parameters.encode_code.y,
        parameters.code_limits.x, parameters.code_limits.y);
    uint y10 = psk_quantize_code(
        c10.x, parameters.encode_code.x, parameters.encode_code.y,
        parameters.code_limits.x, parameters.code_limits.y);
    uint y11 = psk_quantize_code(
        c11.x, parameters.encode_code.x, parameters.encode_code.y,
        parameters.code_limits.x, parameters.code_limits.y);
    y_plane.write(float4(
        psk_pack_unorm(y00, parameters.storage.x, parameters.storage.y),
        0.0f, 0.0f, 1.0f), p00);
    y_plane.write(float4(
        psk_pack_unorm(y01, parameters.storage.x, parameters.storage.y),
        0.0f, 0.0f, 1.0f), p01);
    y_plane.write(float4(
        psk_pack_unorm(y10, parameters.storage.x, parameters.storage.y),
        0.0f, 0.0f, 1.0f), p10);
    y_plane.write(float4(
        psk_pack_unorm(y11, parameters.storage.x, parameters.storage.y),
        0.0f, 0.0f, 1.0f), p11);

    float cb_average =
        ((c00.y + c01.y) + (c10.y + c11.y)) * 0.25f;
    float cr_average =
        ((c00.z + c01.z) + (c10.z + c11.z)) * 0.25f;
    uint cb = psk_quantize_code(
        cb_average, parameters.encode_code.z, parameters.encode_code.w,
        parameters.code_limits.z, parameters.code_limits.w);
    uint cr = psk_quantize_code(
        cr_average, parameters.encode_code.z, parameters.encode_code.w,
        parameters.code_limits.z, parameters.code_limits.w);
    cbcr_plane.write(float4(
        psk_pack_unorm(cb, parameters.storage.x, parameters.storage.y),
        psk_pack_unorm(cr, parameters.storage.x, parameters.storage.y),
        0.0f, 1.0f), gid);
}

