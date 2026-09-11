#include "pano/platforms/gles/transfer.hpp"

#include <cstring>
#include <utility>
#include <vector>

#include "pano/core/half.hpp"

namespace pano::platforms::gles {

Result<GlUint> uploadRgba16Float(const GlApi& api, GlesResourceCache& cache,
                                 const std::string& slot,
                                 const Rgba16FloatSpan& source) {
    if (Status valid = source.validate(); !valid) return std::move(valid).error();
    auto lease = cache.texture(
        slot, TextureDescriptor{kGlRgba16f, source.width, source.height, true});
    if (!lease) return std::move(lease).error();
    const GlUint texture = lease.value().object;
    api.glBindTexture(kGlTexture2d, texture);
    const std::size_t tightRow = source.width * 4U * sizeof(std::uint16_t);
    if (source.rowStride == tightRow) {
        api.glTexSubImage2D(kGlTexture2d, 0, 0, 0,
                            static_cast<GlSizei>(source.width),
                            static_cast<GlSizei>(source.height), kGlRgba,
                            kGlHalfFloat, source.data);
    } else {
        // 行跨度不紧密时逐行上传，不依赖 GL_UNPACK_ROW_LENGTH 的字节语义——
        // 那个参数以**像素**为单位，而这里的跨度以字节计，换算容易错。
        for (std::size_t row = 0; row < source.height; ++row) {
            const auto* line = reinterpret_cast<const std::uint8_t*>(source.data) +
                               row * source.rowStride;
            api.glTexSubImage2D(kGlTexture2d, 0, 0, static_cast<GlInt>(row),
                                static_cast<GlSizei>(source.width), 1, kGlRgba,
                                kGlHalfFloat, line);
        }
    }
    if (Status ok = checkGlError(api, "上传 RGBA16Float 纹理"); !ok) {
        return std::move(ok).error();
    }
    return texture;
}

Result<Rgba16FloatBuffer> readBackRgba16Float(const GlApi& api,
                                              GlUint framebuffer, GlUint texture,
                                              std::size_t width,
                                              std::size_t height,
                                              bool flipRows) {
    api.glBindFramebuffer(kGlFramebuffer, framebuffer);
    api.glFramebufferTexture2D(kGlFramebuffer, kGlColorAttachment0, kGlTexture2d,
                               texture, 0);
    if (api.glCheckFramebufferStatus(kGlFramebuffer) != kGlFramebufferComplete) {
        return makeError(domain::platform, ErrorCode::ioError,
                         "RGBA16Float 读回帧缓冲不完整");
    }
    api.glReadBuffer(kGlColorAttachment0);
    api.glPixelStorei(kGlPackAlignment, 1);

    auto allocated = Rgba16FloatBuffer::allocate(width, height);
    if (!allocated) return std::move(allocated).error();
    Rgba16FloatBuffer image = std::move(allocated).value();
    const std::size_t rowElements = width * 4U;

    // 实现支持时按 GL_HALF_FLOAT 直接读回：GPU 内部已经是 half，位型无损，
    // 比 float32 读回省一半传输，也完全跳过 CPU 的收窄循环——而收窄是有
    // 舍入的，跳过它就不会引入舍入差异。
    GlInt readFormat = 0;
    GlInt readType = 0;
    api.glGetIntegerv(kGlImplementationColorReadFormat, &readFormat);
    api.glGetIntegerv(kGlImplementationColorReadType, &readType);
    if (readFormat == static_cast<GlInt>(kGlRgba) &&
        readType == static_cast<GlInt>(kGlHalfFloat)) {
        if (!flipRows) {
            api.glReadPixels(0, 0, static_cast<GlSizei>(width),
                             static_cast<GlSizei>(height), kGlRgba, kGlHalfFloat,
                             image.half_bits.data());
            if (Status ok = checkGlError(api, "读回 RGBA16Float(half)"); !ok) {
                return std::move(ok).error();
            }
            return image;
        }
        std::vector<std::uint16_t> rows(rowElements * height);
        api.glReadPixels(0, 0, static_cast<GlSizei>(width),
                         static_cast<GlSizei>(height), kGlRgba, kGlHalfFloat,
                         rows.data());
        if (Status ok = checkGlError(api, "读回 RGBA16Float(half)"); !ok) {
            return std::move(ok).error();
        }
        for (std::size_t row = 0; row < height; ++row) {
            std::memcpy(image.half_bits.data() + row * rowElements,
                        rows.data() + (height - 1U - row) * rowElements,
                        rowElements * sizeof(std::uint16_t));
        }
        return image;
    }

    // 回退：按 float32 读回后用工程自有的 RNE 收窄回 binary16。不用驱动的
    // 收窄，因为它的舍入模式没有保证。
    std::vector<float> pixels(rowElements * height);
    api.glReadPixels(0, 0, static_cast<GlSizei>(width),
                     static_cast<GlSizei>(height), kGlRgba, kGlFloat,
                     pixels.data());
    if (Status ok = checkGlError(api, "读回 RGBA16Float(float)"); !ok) {
        return std::move(ok).error();
    }
    for (std::size_t row = 0; row < height; ++row) {
        const std::size_t sourceRow = flipRows ? height - 1U - row : row;
        const float* line = pixels.data() + sourceRow * rowElements;
        std::uint16_t* target = image.half_bits.data() + row * rowElements;
        for (std::size_t index = 0; index < rowElements; ++index) {
            target[index] = encodeBinary16(line[index]);
        }
    }
    return image;
}

Result<GlUint> uploadBgra8(const GlApi& api, GlesResourceCache& cache,
                           const std::string& slot,
                           std::span<const std::uint8_t> source,
                           std::size_t width, std::size_t height,
                           std::size_t rowStride) {
    if (width == 0 || height == 0) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "BGRA8 上传的尺寸为空");
    }
    const std::size_t tightRow = width * 4U;
    if (rowStride < tightRow) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "BGRA8 上传的行跨度小于一行字节数");
    }
    // 最后一行只需要 tightRow，不必占满一个 stride。
    if (source.size() < rowStride * (height - 1U) + tightRow) {
        return makeError(domain::platform, ErrorCode::outOfBounds,
                         "BGRA8 上传的源缓冲不足以容纳全部行");
    }
    auto lease = cache.texture(
        slot, TextureDescriptor{kGlRgba8, width, height, true});
    if (!lease) return std::move(lease).error();

    std::vector<std::uint8_t> rgba(tightRow * height);
    for (std::size_t row = 0; row < height; ++row) {
        const std::uint8_t* line = source.data() + row * rowStride;
        std::uint8_t* target = rgba.data() + row * tightRow;
        for (std::size_t column = 0; column < width; ++column) {
            target[column * 4U + 0U] = line[column * 4U + 2U];
            target[column * 4U + 1U] = line[column * 4U + 1U];
            target[column * 4U + 2U] = line[column * 4U + 0U];
            target[column * 4U + 3U] = line[column * 4U + 3U];
        }
    }
    api.glBindTexture(kGlTexture2d, lease.value().object);
    api.glPixelStorei(kGlUnpackAlignment, 1);
    api.glPixelStorei(kGlUnpackRowLength, 0);
    api.glTexSubImage2D(kGlTexture2d, 0, 0, 0, static_cast<GlSizei>(width),
                        static_cast<GlSizei>(height), kGlRgba, kGlUnsignedByte,
                        rgba.data());
    if (Status ok = checkGlError(api, "上传 BGRA8 纹理"); !ok) {
        return std::move(ok).error();
    }
    return lease.value().object;
}

Status readBackBgra8(const GlApi& api, GlUint framebuffer, GlUint texture,
                     std::size_t width, std::size_t height, bool flipRows,
                     std::span<std::uint8_t> destination,
                     std::size_t destinationRowStride) {
    if (width == 0 || height == 0) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "BGRA8 读回的尺寸为空");
    }
    const std::size_t tightRow = width * 4U;
    if (destinationRowStride < tightRow) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "BGRA8 读回的目标行跨度小于一行字节数");
    }
    // 最后一行只需要 tightRow，不必占满一个 stride。
    if (destination.size() < destinationRowStride * (height - 1U) + tightRow) {
        return makeError(domain::platform, ErrorCode::outOfBounds,
                         "BGRA8 读回的目标缓冲不足以容纳全部行");
    }
    api.glBindFramebuffer(kGlFramebuffer, framebuffer);
    api.glFramebufferTexture2D(kGlFramebuffer, kGlColorAttachment0, kGlTexture2d,
                               texture, 0);
    if (api.glCheckFramebufferStatus(kGlFramebuffer) != kGlFramebufferComplete) {
        return makeError(domain::platform, ErrorCode::ioError,
                         "BGRA8 读回帧缓冲不完整");
    }
    api.glReadBuffer(kGlColorAttachment0);
    api.glPixelStorei(kGlPackAlignment, 1);
    std::vector<std::uint8_t> pixels(tightRow * height);
    api.glReadPixels(0, 0, static_cast<GlSizei>(width),
                     static_cast<GlSizei>(height), kGlRgba, kGlUnsignedByte,
                     pixels.data());
    if (Status ok = checkGlError(api, "读回 BGRA8"); !ok) return ok;
    // 读回的是 RGBA 顺序，产品要的是 BGRA 物理字节序；行序按 flipRows 处理。
    for (std::size_t row = 0; row < height; ++row) {
        const std::uint8_t* source =
            pixels.data() + (flipRows ? height - 1U - row : row) * tightRow;
        std::uint8_t* target = destination.data() + row * destinationRowStride;
        for (std::size_t column = 0; column < width; ++column) {
            target[column * 4U + 0U] = source[column * 4U + 2U];
            target[column * 4U + 1U] = source[column * 4U + 1U];
            target[column * 4U + 2U] = source[column * 4U + 0U];
            target[column * 4U + 3U] = source[column * 4U + 3U];
        }
    }
    return {};
}

}  // namespace pano::platforms::gles
