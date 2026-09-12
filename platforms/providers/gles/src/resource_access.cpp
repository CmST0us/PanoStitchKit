#include "pano/platforms/gles/resource_access.hpp"

#include <cstring>
#include <string>
#include <utility>

namespace pano::platforms::gles {
namespace {

// 这条理由会被问到四次。写成一个函数，四处说法才一致——不一致会让人以为
// 是四种不同的情况。
Error nothingIsMappable(const char* what) {
    return makeError(domain::platform, ErrorCode::unsupported,
                     std::string{"GLES 域的"} + what +
                         "不可 host 映射：GL 对象是句柄不是地址，"
                         "读写必须走显式传输");
}

struct TransferFormat {
    GlEnum format = 0;
    GlEnum type = 0;
    std::size_t bytesPerPixel = 0;
};

Result<TransferFormat> transferFormatOf(const ImageDescriptor& descriptor) {
    if (descriptor.sample == SampleType::unorm8 &&
        descriptor.channels == ChannelOrder::r) {
        return TransferFormat{kGlRed, kGlUnsignedByte, 1U};
    }
    if (descriptor.sample == SampleType::unorm8 &&
        (descriptor.channels == ChannelOrder::rgba ||
         descriptor.channels == ChannelOrder::bgra)) {
        // GL ES 的 glReadPixels 只保证 GL_RGBA。BGRA 的面在这里按 RGBA 搬运，
        // **通道顺序由调用方负责**——这一条必须写出来，否则回读出来的
        // R 与 B 会静默互换。
        return TransferFormat{kGlRgba, kGlUnsignedByte, 4U};
    }
    if (descriptor.sample == SampleType::float16 &&
        descriptor.channels == ChannelOrder::rgba) {
        return TransferFormat{kGlRgba, kGlHalfFloat, 8U};
    }
    // CPST 的补偿表。两通道与四通道是**两条**，理由同资源池里的内部格式表。
    if (descriptor.sample == SampleType::float32 &&
        descriptor.channels == ChannelOrder::rgba) {
        return TransferFormat{kGlRgba, kGlFloat, 16U};
    }
    if (descriptor.sample == SampleType::float32 &&
        descriptor.channels == ChannelOrder::rg) {
        return TransferFormat{kGlRg, kGlFloat, 8U};
    }
    return makeError(domain::platform, ErrorCode::unsupported,
                     "GLES 传输不支持这种格式")
        .with("descriptor", descriptor.describe());
}

}  // namespace

Result<std::unique_ptr<MappedImageView>> GlesResourceAccess::mapRead(
    const ImageSurface&) {
    return nothingIsMappable("纹理");
}

Result<std::unique_ptr<MappedImageView>> GlesResourceAccess::mapOutput(
    const WritableLease&, const ImageDescriptor&) {
    return nothingIsMappable("纹理");
}

Result<std::unique_ptr<MappedBufferView>> GlesResourceAccess::mapReadBuffer(
    const BufferSurface&) {
    return nothingIsMappable("缓冲");
}

Result<std::unique_ptr<MappedBufferView>> GlesResourceAccess::mapOutputBuffer(
    const WritableLease&, const BufferDescriptor&) {
    return nothingIsMappable("缓冲");
}

Result<ResourceLease> GlesResourceAccess::copyToHost(
    const ImageSurface& source, const ImageDescriptor& descriptor,
    WritableLease destination) {
    if (source.descriptor().width != descriptor.width ||
        source.descriptor().height != descriptor.height ||
        source.descriptor().sample != descriptor.sample ||
        source.descriptor().channels != descriptor.channels) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "显式传输要求两端的图像描述一致");
    }
    if (source.domain() != kGlesDomain) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "源不在 GLES 域上");
    }
    // 参数校验在等待就绪**之前**：参数本来就错的调用不该先去 GPU 栅栏上阻塞。
    if (destination.descriptor().domain != domains::host) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "copyToHost 的目标必须位于 host 域");
    }
    if (!contains(source.lease().access(), Access::deviceCopySource)) {
        return makeError(domain::platform, ErrorCode::unsupported,
                         "源资源不能作为复制源");
    }
    auto format = transferFormatOf(descriptor);
    if (!format) return std::move(format).error();
    if (Status ready = source.ready().wait(); !ready) {
        return std::move(ready).error();
    }

    auto texture = pool_->textureFor(source.lease().descriptor());
    if (!texture) return std::move(texture).error();

    auto target = hostAccess_->mapOutput(destination, descriptor);
    if (!target) return std::move(target).error();
    auto plane = target.value()->plane(0U);
    if (!plane) return std::move(plane).error();

    const GlApi& api = pool_->api();
    auto framebuffer = pool_->readbackFramebuffer();
    if (!framebuffer) return std::move(framebuffer).error();
    api.glBindFramebuffer(kGlFramebuffer, framebuffer.value());
    api.glFramebufferTexture2D(kGlFramebuffer, kGlColorAttachment0,
                               kGlTexture2d, texture.value(), 0);
    const GlEnum status =
        api.glCheckFramebufferStatus(kGlFramebuffer);
    if (status != kGlFramebufferComplete) {
        api.glBindFramebuffer(kGlFramebuffer, 0);
        return makeError(domain::platform, ErrorCode::unsupported,
                         "这张纹理不能作为回读的 framebuffer 附件")
            .with("status", std::to_string(status));
    }

    const std::size_t rowBytes =
        static_cast<std::size_t>(descriptor.width) * format.value().bytesPerPixel;
    // **逐行读。** glReadPixels 只认一个连续的目标缓冲，而目标的行跨度可能
    // 带 padding；一次读满会把 padding 当成像素写进去，整幅错位。
    for (std::uint32_t row = 0; row < descriptor.height; ++row) {
        api.glReadPixels(0, static_cast<GlInt>(row),
                         static_cast<GlSizei>(descriptor.width), 1,
                         format.value().format, format.value().type,
                         plane.value().data + row * plane.value().rowStride);
    }
    api.glBindFramebuffer(kGlFramebuffer, 0);
    if (const GlEnum error = api.glGetError(); error != kGlNoError) {
        return makeError(domain::platform, ErrorCode::internalError,
                         "回读时 GL 报错")
            .with("gl_error", std::to_string(error));
    }

    ++transfers_;
    bytes_ += static_cast<std::uint64_t>(rowBytes) * descriptor.height;
    target.value().reset();
    return std::move(destination).publish(Completion{});
}

Status GlesResourceAccess::uploadFromHost(const ImageSurface& source,
                                          const WritableLease& destination,
                                          const ImageDescriptor& descriptor) {
    if (source.domain() != domains::host) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "上传的源必须在 host 域");
    }
    if (destination.descriptor().domain != kGlesDomain) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "上传的目标必须在 GLES 域");
    }
    if (source.descriptor().width != descriptor.width ||
        source.descriptor().height != descriptor.height ||
        source.descriptor().sample != descriptor.sample ||
        source.descriptor().channels != descriptor.channels) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "上传要求两端的图像描述一致");
    }
    auto format = transferFormatOf(descriptor);
    if (!format) return std::move(format).error();

    auto view = hostAccess_->mapRead(source);
    if (!view) return std::move(view).error();
    auto plane = view.value()->plane(0U);
    if (!plane) return std::move(plane).error();
    auto texture = pool_->textureFor(destination.descriptor());
    if (!texture) return std::move(texture).error();

    const GlApi& api = pool_->api();
    api.glBindTexture(kGlTexture2d, texture.value());
    // 逐行传，理由同回读：源的行跨度可能带 padding。
    for (std::uint32_t row = 0; row < descriptor.height; ++row) {
        api.glTexSubImage2D(kGlTexture2d, 0, 0, static_cast<GlInt>(row),
                            static_cast<GlSizei>(descriptor.width), 1,
                            format.value().format, format.value().type,
                            plane.value().data + row * plane.value().rowStride);
    }
    api.glBindTexture(kGlTexture2d, 0);
    if (const GlEnum error = api.glGetError(); error != kGlNoError) {
        return makeError(domain::platform, ErrorCode::internalError,
                         "上传时 GL 报错")
            .with("gl_error", std::to_string(error));
    }

    ++transfers_;
    bytes_ += static_cast<std::uint64_t>(descriptor.width) *
        format.value().bytesPerPixel * descriptor.height;
    return success();
}

Status GlesResourceAccess::uploadBuffer(const WritableLease& destination,
                                        std::span<const std::byte> bytes) {
    if (destination.descriptor().domain != kGlesDomain) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "上传的目标必须在 GLES 域");
    }
    // 字节数必须与租约一致。`glBufferData` 会重新分配存储——传一个更小的会让
    // 租约记的大小与实际不符，之后所有基于 sizeInBytes 的越界检查都失效。
    if (bytes.size() != destination.descriptor().sizeInBytes) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "上传的字节数与租约记录的分配大小不一致");
    }
    auto buffer = pool_->bufferFor(destination.descriptor());
    if (!buffer) return std::move(buffer).error();

    const GlApi& api = pool_->api();
    api.glBindBuffer(kGlArrayBuffer, buffer.value());
    api.glBufferData(kGlArrayBuffer, static_cast<GlSizeiptr>(bytes.size()),
                     bytes.data(), kGlStaticDraw);
    api.glBindBuffer(kGlArrayBuffer, 0);
    if (const GlEnum error = api.glGetError(); error != kGlNoError) {
        return makeError(domain::platform, ErrorCode::internalError,
                         "上传缓冲时 GL 报错")
            .with("gl_error", std::to_string(error));
    }
    ++transfers_;
    bytes_ += bytes.size();
    return success();
}

}  // namespace pano::platforms::gles
