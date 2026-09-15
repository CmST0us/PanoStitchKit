#include "pano/platforms/metal/kernels/p010_convert.hpp"

#include <array>
#include <cstring>
#include <vector>

#include "pano/platforms/metal/compute_pass.hpp"
#include "pano/platforms/metal/render_pass.hpp"

namespace pano::platforms::metal::kernels {
namespace {

// 逐字取自旧实现的 kMetalSource，不重打。
constexpr const char* kP010Source = R"METAL(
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

inline half4 psk_decode_pixel(
    texture2d<float, access::read> y_plane,
    texture2d<float, access::read> cbcr_plane,
    constant P010Parameters& parameters, uint2 gid) {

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
    return half4(half(r), half(g), half(b), half(1.0f));
}

kernel void psk_p010_decode(
    texture2d<float, access::read> y_plane [[texture(0)]],
    texture2d<float, access::read> cbcr_plane [[texture(1)]],
    texture2d<half, access::write> rgba [[texture(2)]],
    constant P010Parameters& parameters [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= rgba.get_width() || gid.y >= rgba.get_height()) return;
    rgba.write(psk_decode_pixel(y_plane, cbcr_plane, parameters, gid), gid);
}

kernel void psk_p010_decode_half(
    texture2d<float, access::read> y_plane [[texture(0)]],
    texture2d<float, access::read> cbcr_plane [[texture(1)]],
    texture2d<half, access::write> rgba [[texture(2)]],
    constant P010Parameters& parameters [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= rgba.get_width() || gid.y >= rgba.get_height()) return;
    // Average each 2x2 cell. The reduced pixel center has the same normalized
    // texture coordinate as the center of its source cell; downstream samplers
    // therefore keep the original normalized calibration/rolling-shutter mesh.
    uint2 p = gid * 2u;
    float4 a = float4(psk_decode_pixel(y_plane, cbcr_plane, parameters, p));
    float4 b = float4(psk_decode_pixel(y_plane, cbcr_plane, parameters, p+uint2(1,0)));
    float4 c = float4(psk_decode_pixel(y_plane, cbcr_plane, parameters, p+uint2(0,1)));
    float4 d = float4(psk_decode_pixel(y_plane, cbcr_plane, parameters, p+uint2(1,1)));
    rgba.write(half4(((a+b)+(c+d))*0.25f), gid);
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

)METAL";

// MTLPixelFormat。Y 平面单通道 16 位归一化，CbCr 双通道。
constexpr std::size_t kPixelFormatR16Unorm = 20;
constexpr std::size_t kPixelFormatRg16Unorm = 60;

}  // namespace

const char* p010ShaderSource() noexcept { return kP010Source; }

Status prepareP010(MetalContext& context) {
    if (auto decode = context.computePipeline(kP010Decode); !decode) {
        return std::move(decode).error();
    }
    if (auto encode = context.computePipeline(kP010Encode); !encode) {
        return std::move(encode).error();
    }
    return success();
}

Status decodeP010Into(MetalContext& context, void* rgba, void* luma,
                      void* chroma, std::size_t width, std::size_t height) {
    const P010DecodeTarget target{rgba, luma, chroma};
    return decodeP010Batch(context, std::span{&target, 1}, width, height);
}

Status decodeP010Batch(MetalContext &context, std::span<const P010DecodeTarget> targets,
                       std::size_t width, std::size_t height, void* commandBuffer, bool halfSize) {
    if (targets.empty() || !width || !height)
        return makeError(domain::platform, ErrorCode::invalidArgument, "Empty P010 decode batch");
    for (const auto &target : targets)
        if (!target.rgba || !target.luma || !target.chroma)
            return makeError(domain::platform, ErrorCode::invalidArgument,
                             "Invalid P010 decode target");
    auto pipeline = context.computePipeline(halfSize ? "psk_p010_decode_half" : kP010Decode);
    if (!pipeline) return std::move(pipeline).error();
    const ObjcRuntime& runtime = context.runtime();
    AutoreleasePool pool(runtime);
    void* command = commandBuffer ? commandBuffer : runtime.send<void*>(context.commandQueue(), "commandBuffer");
    if (command == nullptr) {
        return makeError(domain::platform, ErrorCode::ioError,
                         "无法创建 P010 解码的 command buffer");
    }
    for (const auto &target : targets) {
        const std::array<void *, 3> textures{target.luma, target.chroma, target.rgba};
        const auto &parameters = bt709LimitedParameters();
        ComputeDispatch dispatch;
        dispatch.pipeline = pipeline.value();
        dispatch.textures = textures;
        dispatch.constants = &parameters;
        dispatch.constantsSize = sizeof(parameters);
        dispatch.width = width;
        dispatch.height = height;
        if (Status ok = encodeCompute(runtime, command, dispatch); !ok)
            return ok;
    }
    return commandBuffer ? success() : commitAndWait(runtime, command, "Metal P010 解码");
}

Result<Rgba16FloatBuffer> decodeP010(MetalContext& context,
                                     MetalResourceCache& cache,
                                     const ConstP010Image& input) {
    if (Status valid = input.validate(); !valid) return std::move(valid).error();
    auto pipeline = context.computePipeline(kP010Decode);
    if (!pipeline) return std::move(pipeline).error();

    auto luma = cache.uploadTexture("p010.luma", input.width, input.height,
                                    kPixelFormatR16Unorm, input.luma.data.data(),
                                    input.luma.rowStrideBytes);
    if (!luma) return std::move(luma).error();
    // 色度按 RG16Unorm 采：每个纹素是一对 Cb/Cr，所以宽高都是一半，而行字节数
    // 与亮度相同。把它按 R16Unorm 上传会让 kernel 把 Cb 当成两个纹素读。
    auto chroma = cache.uploadTexture(
        "p010.chroma", input.width / 2U, input.height / 2U, kPixelFormatRg16Unorm,
        input.chroma.data.data(), input.chroma.rowStrideBytes);
    if (!chroma) return std::move(chroma).error();

    TextureDescriptor target;
    target.width = input.width;
    target.height = input.height;
    target.pixelFormat = kPixelFormatRgba16Float;
    target.usage = kTextureUsageShaderRead | kTextureUsageShaderWrite;
    target.storageMode = kStorageModeShared;
    auto rgba = cache.texture("p010.rgba", target);
    if (!rgba) return std::move(rgba).error();

    if (Status ok = decodeP010Into(context, rgba.value(), luma.value(), chroma.value(),
                                  input.width, input.height); !ok) {
        return std::move(ok).error();
    }
    const ObjcRuntime& runtime = context.runtime();

    auto allocated = Rgba16FloatBuffer::allocate(input.width, input.height);
    if (!allocated) return std::move(allocated).error();
    Rgba16FloatBuffer image = std::move(allocated).value();
    runtime.send<void>(rgba.value(), "getBytes:bytesPerRow:fromRegion:mipmapLevel:",
                       static_cast<void*>(image.half_bits.data()), image.rowStride,
                       region2d(input.width, input.height), std::size_t(0));
    return image;
}

Result<P010Buffer> encodeP010(MetalContext& context, MetalResourceCache& cache,
                              const Rgba16FloatSpan& input) {
    if (input.data == nullptr || input.width == 0U || input.height == 0U ||
        (input.width & 1U) != 0U || (input.height & 1U) != 0U) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "P010 编码要求非零偶数尺寸的 RGBA16Float 输入");
    }
    auto rgba = cache.uploadTexture("p010.encode.rgba", input.width, input.height,
                                    kPixelFormatRgba16Float, input.data,
                                    input.rowStride);
    if (!rgba) return std::move(rgba).error();

    TextureDescriptor lumaTarget;
    lumaTarget.width = input.width;
    lumaTarget.height = input.height;
    lumaTarget.pixelFormat = kPixelFormatR16Unorm;
    lumaTarget.usage = kTextureUsageShaderRead | kTextureUsageShaderWrite;
    lumaTarget.storageMode = kStorageModeShared;
    auto luma = cache.texture("p010.encode.luma", lumaTarget);
    if (!luma) return std::move(luma).error();
    TextureDescriptor chromaTarget = lumaTarget;
    chromaTarget.width = input.width / 2U;
    chromaTarget.height = input.height / 2U;
    chromaTarget.pixelFormat = kPixelFormatRg16Unorm;
    auto chroma = cache.texture("p010.encode.chroma", chromaTarget);
    if (!chroma) return std::move(chroma).error();

    if (Status ok = encodeP010Into(context, luma.value(), chroma.value(),
                                   rgba.value(), input.width, input.height);
        !ok) {
        return std::move(ok).error();
    }

    const ObjcRuntime& runtime = context.runtime();
    AutoreleasePool pool(runtime);
    auto allocated = P010Buffer::allocate(static_cast<std::uint32_t>(input.width),
                                          static_cast<std::uint32_t>(input.height));
    if (!allocated) return std::move(allocated).error();
    P010Buffer frame = std::move(allocated).value();
    const std::size_t rowBytes = std::size_t(input.width) * sizeof(std::uint16_t);
    runtime.send<void>(luma.value(), "getBytes:bytesPerRow:fromRegion:mipmapLevel:",
                       static_cast<void*>(frame.luma.data()), rowBytes,
                       region2d(input.width, input.height), std::size_t(0));
    runtime.send<void>(chroma.value(), "getBytes:bytesPerRow:fromRegion:mipmapLevel:",
                       static_cast<void*>(frame.chroma.data()), rowBytes,
                       region2d(input.width / 2U, input.height / 2U), std::size_t(0));
    return frame;
}

Status encodeP010Into(MetalContext &context, void *luma, void *chroma, void *source,
                      std::size_t width, std::size_t height, void *commandBuffer) {
    if (luma == nullptr || chroma == nullptr || source == nullptr) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "P010 编码的三张纹理都不能为空");
    }
    if (width == 0U || height == 0U || (width & 1U) != 0U ||
        (height & 1U) != 0U) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "P010 编码要求非零偶数尺寸");
    }
    auto pipeline = context.computePipeline(kP010Encode);
    if (!pipeline) return std::move(pipeline).error();

    const ObjcRuntime& runtime = context.runtime();
    AutoreleasePool pool(runtime);
    void *command = commandBuffer ? commandBuffer
                                  : runtime.send<void *>(context.commandQueue(), "commandBuffer");
    if (command == nullptr) {
        return makeError(domain::platform, ErrorCode::ioError,
                         "无法创建 P010 编码的 command buffer");
    }
    const std::array<void*, 3> textures{source, luma, chroma};
    const Bt709LimitedParameters& parameters = bt709LimitedParameters();
    ComputeDispatch dispatch;
    dispatch.pipeline = pipeline.value();
    dispatch.textures = textures;
    dispatch.constants = &parameters;
    dispatch.constantsSize = sizeof(parameters);
    // 按色度平面的尺寸派发：kernel 一次处理一个 2×2 块，越界判断也用色度的宽高。
    //
    // 按亮度尺寸派发**结果一样**——kernel 头上那句 `gid >= cbcr_plane.get_width()`
    // 会让多出来的线程立刻返回（变异验证过：零处失败）。差别只是白启动四倍的线程，
    // 其中四分之三是空转。所以这是性能上的选择，不是正确性上的。
    dispatch.width = width / 2U;
    dispatch.height = height / 2U;
    if (Status ok = encodeCompute(runtime, command, dispatch); !ok) {
        return std::move(ok).error();
    }
    return commandBuffer ? success() : commitAndWait(runtime, command, "Metal P010 编码");
}

}  // namespace pano::platforms::metal::kernels
