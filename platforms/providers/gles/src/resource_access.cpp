#include "pano/platforms/gles/resource_access.hpp"

#include <cstring>
#include <string>
#include <utility>
#include <vector>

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


// BGRA 的面在 GLES 域里**以逻辑 RGBA 存储**。
//
// 这是这个域的既有约定，不是这里新定的：资源池把 BGRA8 映到 `GL_RGBA8`
// 内部格式（"通道顺序由着色器与回读时的 format 负责"），片元着色器写的是逻辑
// RGB，而 `transfer.cpp` 里的 `uploadBgra8` / `readBackBgra8` 正是在主机边界上
// 做这次交换。
//
// 缺了它的后果：主机侧按 BGRA 排的字节被原样塞进逻辑 RGBA 的通道里，R 与 B 互换
// ——**不报错**，只是颜色不对。而它一直看不见，因为没有任何用例把 GLES 域的面与
// 另一个域的同一张图比过：`ComputeProviding` 这条路上上传与回读都不交换，两次
// 错误刚好抵消。
void swapRedBlue(std::uint8_t* row, std::uint32_t width) noexcept {
    for (std::uint32_t x = 0; x < width; ++x) {
        std::uint8_t* pixel = row + static_cast<std::size_t>(x) * 4U;
        const std::uint8_t red = pixel[0];
        pixel[0] = pixel[2];
        pixel[2] = red;
    }
}

bool needsRedBlueSwap(const ImageDescriptor& descriptor) noexcept {
    return descriptor.channels == ChannelOrder::bgra &&
        descriptor.sample == SampleType::unorm8;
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
    // **一次读整幅，不逐行读。**
    //
    // 这里原来是 `height` 次 `glReadPixels(0, row, width, 1, ...)`，理由写的是
    // "目标的行跨度可能带 padding"。板子上实测那条路**在宽面上是错的**：
    // 7680×768 的面从 x≈2059 起出现越来越密的像素重复（每行同一列开始，44% 的
    // 字节不同），而同一张纹理一次读整幅就逐字节正确；3840×384 两种写法都对。
    // 上传那一侧有一模一样的毛病，见 `uploadFromHost`。
    //
    // 这条对产品是要紧的：板子上 PanoRect 交出的 seam 正是 7680×768，而 AI 那四
    // 步在主机上，每帧都要经这一步。也就是说**模型看到的那张图一直是错的**，而
    // 它不报错——只让成片上接缝一带多一点噪声。
    //
    // padding 由一次紧密读 + 逐行分发处理；跨度本来就紧密且不需要换 R/B 时直接
    // 读进目标，省掉那次拷贝。
    const bool swap = needsRedBlueSwap(descriptor);
    const bool tight = plane.value().rowStride == rowBytes;
    std::vector<std::uint8_t> scratch;
    std::uint8_t* readInto = plane.value().data;
    if (!tight) {
        scratch.resize(rowBytes * descriptor.height);
        readInto = scratch.data();
    }
    api.glReadPixels(0, 0, static_cast<GlSizei>(descriptor.width),
                     static_cast<GlSizei>(descriptor.height),
                     format.value().format, format.value().type, readInto);
    for (std::uint32_t row = 0; row < descriptor.height; ++row) {
        std::uint8_t* target = plane.value().data + row * plane.value().rowStride;
        if (!tight) {
            std::memcpy(target, scratch.data() +
                                    static_cast<std::size_t>(row) * rowBytes,
                        rowBytes);
        }
        // 回读出来的是逻辑 RGBA；BGRA 的面要在主机边界上换回去。见 `swapRedBlue`。
        if (swap) swapRedBlue(target, descriptor.width);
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

Status GlesResourceAccess::uploadBufferFromHost(
    const BufferSurface& source, const WritableLease& destination,
    const BufferDescriptor& descriptor) {
    if (source.domain() != domains::host) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "上传的源必须在 host 域");
    }
    if (source.descriptor().byteSize != descriptor.byteSize ||
        source.descriptor().elementStride != descriptor.elementStride) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "上传要求两端的缓冲描述一致");
    }
    // **GLES 的缓冲不可主机映射**，所以目标那一侧只能走 `glBufferData`；主机
    // 那一侧照常映射。下面那条 `uploadBuffer` 就是那条路，这里只是它的协议口。
    auto readable = hostAccess_->mapReadBuffer(source);
    if (!readable) return std::move(readable).error();
    const auto* bytes =
        reinterpret_cast<const std::byte*>(readable.value()->data());
    return uploadBuffer(destination,
                        std::span<const std::byte>{
                            bytes, static_cast<std::size_t>(descriptor.byteSize)});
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
    // BGRA 的面要在这里交换 R 与 B：GLES 域里存的是逻辑 RGBA。见 `swapRedBlue`。
    const bool swap = needsRedBlueSwap(descriptor);
    const std::size_t tightRow = static_cast<std::size_t>(descriptor.width) *
        format.value().bytesPerPixel;

    // **一次传整幅，不逐行传。**
    //
    // 这里原来是 `height` 次 `glTexSubImage2D(..., 0, row, width, 1, ...)`，理由
    // 写的是"源的行跨度可能带 padding"。板子上实测那条路**在宽面上是错的**：
    // 7680×768 的面上传再读回，从 x≈2059 起出现越来越密的像素重复（每行同一列
    // 开始，49% 的字节不同），而同一份字节用整幅一次传就逐字节正确。3840×384
    // 的面两种写法都对——所以它只在**产品的那个尺寸**上显形，而产品的 seam
    // 正是 7680×768（composed seam 要传回 GLES 给柱面用）。
    //
    // 不做逐行传之后 padding 由一次紧密拷贝处理；跨度本来就紧密且不需要换 R/B
    // 时连拷贝都省掉，直接从映射视图传。
    const bool tight = plane.value().rowStride == tightRow;
    std::vector<std::uint8_t> scratch;
    const std::uint8_t* pixels = plane.value().data;
    if (swap || !tight) {
        scratch.resize(tightRow * descriptor.height);
        for (std::uint32_t row = 0; row < descriptor.height; ++row) {
            std::uint8_t* target = scratch.data() +
                static_cast<std::size_t>(row) * tightRow;
            std::memcpy(target, plane.value().data + row * plane.value().rowStride,
                        tightRow);
            if (swap) swapRedBlue(target, descriptor.width);
        }
        pixels = scratch.data();
    }
    api.glTexSubImage2D(kGlTexture2d, 0, 0, 0,
                        static_cast<GlSizei>(descriptor.width),
                        static_cast<GlSizei>(descriptor.height),
                        format.value().format, format.value().type, pixels);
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
