#include "pano/platforms/host/image_view.hpp"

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

}  // namespace pano::platforms::host
