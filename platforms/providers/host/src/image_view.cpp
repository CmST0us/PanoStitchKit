#include "pano/platforms/host/image_view.hpp"

#include <cstring>

namespace pano::platforms::host {
namespace {

Error invalid(std::string message) {
    return makeError(domain::platform, ErrorCode::invalidArgument, std::move(message));
}

}  // namespace

Status ImageSpan::validate() const {
    const std::size_t stride =
        bytesPerPixel(descriptor.sample, descriptor.channels);
    if (data == nullptr) return invalid("图像视图没有像素地址");
    if (stride == 0) {
        return invalid("图像视图的样本类型与通道顺序不是交错可寻址格式");
    }
    if (!descriptor.valid()) {
        return invalid("图像描述符无效：" + descriptor.describe());
    }
    if (!descriptor.validRegionInBounds()) {
        return makeError(domain::platform, ErrorCode::outOfBounds,
                         "有效区域落在图像之外");
    }

    const std::size_t width = descriptor.width;
    const std::size_t height = descriptor.height;
    constexpr std::size_t kMax = std::numeric_limits<std::size_t>::max();
    if (width > kMax / stride) return invalid("图像紧密行宽计算溢出");
    const std::size_t tightRow = width * stride;
    if (rowStride < tightRow) {
        return invalid("行跨度小于一行紧密排列像素所需的字节数");
    }
    // 采样路径都会算 data + y * rowStride；在解引用之前先保证末行的
    // 完整有效区间可由 size_t 表示。
    if (height > 1 && rowStride > (kMax - tightRow) / (height - 1)) {
        return makeError(domain::platform, ErrorCode::outOfBounds,
                         "图像末行地址计算溢出");
    }
    return success();
}

Result<ImageBuffer> ImageBuffer::allocate(ImageDescriptor descriptor) {
    const std::size_t stride =
        bytesPerPixel(descriptor.sample, descriptor.channels);
    if (stride == 0) {
        return invalid("请求分配的样本类型与通道顺序不是交错可寻址格式");
    }
    if (!descriptor.valid()) {
        return invalid("请求分配的图像描述符无效：" + descriptor.describe());
    }

    constexpr std::size_t kMax = std::numeric_limits<std::size_t>::max();
    const std::size_t width = descriptor.width;
    const std::size_t height = descriptor.height;
    if (width > kMax / stride) return invalid("输出图像行字节数溢出");
    const std::size_t rowBytes = width * stride;
    if (height > kMax / rowBytes) {
        return makeError(domain::platform, ErrorCode::outOfBounds,
                         "输出图像分配大小溢出");
    }

    ImageBuffer buffer;
    buffer.descriptor = std::move(descriptor);
    buffer.rowStride = rowBytes;
    buffer.pixels.resize(rowBytes * height);
    return buffer;
}

Result<ImageBuffer> reorderRedBlue(const ImageSpan& source,
                                   ChannelOrder target) {
    if (Status ok = source.validate(); !ok) return std::move(ok).error();
    const ChannelOrder from = source.descriptor.channels;
    if ((from != ChannelOrder::rgba && from != ChannelOrder::bgra) ||
        (target != ChannelOrder::rgba && target != ChannelOrder::bgra)) {
        return makeError(domain::platform, ErrorCode::unsupported,
                         "通道置换只在 RGBA8 与 BGRA8 之间进行");
    }
    if (source.descriptor.sample != SampleType::unorm8 ||
        source.descriptor.bitsPerSample != 8) {
        return makeError(domain::platform, ErrorCode::unsupported,
                         "通道置换只做 8 位四通道");
    }
    ImageDescriptor descriptor = source.descriptor;
    descriptor.channels = target;
    auto allocated = ImageBuffer::allocate(descriptor);
    if (!allocated) return std::move(allocated).error();
    ImageBuffer image = std::move(allocated).value();
    // 同一个顺序时**照样拷一份**，不返回一个别名。调用方拿到的是一块它可以
    // 自己拥有的存储；有时是拷贝、有时是别名会让所有权变成调用点的性质。
    const bool swap = from != target;
    for (std::uint32_t y = 0; y < descriptor.height; ++y) {
        const std::uint8_t* in =
            source.data + static_cast<std::size_t>(y) * source.rowStride;
        std::uint8_t* out = image.pixels.data() +
            static_cast<std::size_t>(y) * image.rowStride;
        for (std::uint32_t x = 0; x < descriptor.width; ++x) {
            out[x * 4U + 0U] = in[x * 4U + (swap ? 2U : 0U)];
            out[x * 4U + 1U] = in[x * 4U + 1U];
            out[x * 4U + 2U] = in[x * 4U + (swap ? 0U : 2U)];
            out[x * 4U + 3U] = in[x * 4U + 3U];
        }
    }
    return image;
}

Result<ImageSpan> viewAsSpan(const MappedImageView& view,
                             const ImageDescriptor& descriptor) {
    auto plane = view.plane(0U);
    if (!plane) return std::move(plane).error();
    ImageSpan span;
    span.data = plane.value().data;
    span.rowStride = plane.value().rowStride;
    span.descriptor = descriptor;
    if (Status ok = span.validate(); !ok) return std::move(ok).error();
    return span;
}

Result<ResourceLease> publishReordered(ResourceAccess& access,
                                       WritableLease lease,
                                       const ImageDescriptor& descriptor,
                                       const ImageSpan& source,
                                       bool swapRedBlue) {
    if (source.descriptor.width != descriptor.width ||
        source.descriptor.height != descriptor.height) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "输出面与源图的尺寸不一致");
    }
    if (descriptor.sample != SampleType::unorm8 ||
        descriptor.bitsPerSample != 8 ||
        (descriptor.channels != ChannelOrder::rgba &&
         descriptor.channels != ChannelOrder::bgra)) {
        return makeError(domain::platform, ErrorCode::unsupported,
                         "只写 8 位四通道的 RGBA / BGRA 输出面");
    }
    auto view = access.mapOutput(lease, descriptor);
    if (!view) return std::move(view).error();
    auto plane = view.value()->plane(0U);
    if (!plane) return std::move(plane).error();
    const std::size_t rowBytes =
        static_cast<std::size_t>(descriptor.width) * 4U;
    for (std::uint32_t y = 0; y < descriptor.height; ++y) {
        const std::uint8_t* in = source.row(y);
        std::uint8_t* out = plane.value().data +
            static_cast<std::size_t>(y) * plane.value().rowStride;
        if (!swapRedBlue) {
            std::memcpy(out, in, rowBytes);
            continue;
        }
        for (std::uint32_t x = 0; x < descriptor.width; ++x) {
            out[x * 4U + 0U] = in[x * 4U + 2U];
            out[x * 4U + 1U] = in[x * 4U + 1U];
            out[x * 4U + 2U] = in[x * 4U + 0U];
            out[x * 4U + 3U] = in[x * 4U + 3U];
        }
    }
    view.value().reset();
    return std::move(lease).publish(immediateCompletion());
}

}  // namespace pano::platforms::host
