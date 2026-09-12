#include "pano/platforms/host/domain_interop.hpp"

#include "pano/platforms/host/image_view.hpp"

namespace pano::platforms::host {
namespace {

// 这个池能不能装这样一张面。
//
// 与 `HostResourcePool::acquireImage` 是**同一组条件**：交错格式按
// `bytesPerPixel` 算，半平面要偶数高（4:2:0 的色度是半高，奇数没有唯一的取整
// 方式）。两处分叉的后果是协商说能而分配失败——而那时错误已经离现场很远。
bool representable(const ImageDescriptor& image) {
    if (!image.valid()) return false;
    if (image.channels == ChannelOrder::yuv420SemiPlanar) {
        return image.height % 2U == 0U;
    }
    return bytesPerPixel(image.sample, image.channels) != 0U;
}

}  // namespace

bool HostDomainInterop::canReadToHost(const ImageDescriptor& image) const {
    return representable(image);
}

bool HostDomainInterop::canWriteFromHost(const ImageDescriptor& image) const {
    return representable(image);
}

}  // namespace pano::platforms::host
