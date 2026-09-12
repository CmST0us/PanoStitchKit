#include "pano/platforms/metal/domain_interop.hpp"

namespace pano::platforms::metal {
namespace {

// 这个池能装的像素格式。与 `MetalResourcePool` 的那张表**必须一致**：协商说能
// 而分配失败，错误就离现场很远了。
bool representable(const ImageDescriptor& image) {
    if (!image.valid()) return false;
    if (image.sample == SampleType::unorm8) {
        return image.channels == ChannelOrder::r ||
            image.channels == ChannelOrder::rgba ||
            image.channels == ChannelOrder::bgra;
    }
    if (image.sample == SampleType::float16) {
        return image.channels == ChannelOrder::rgba;
    }
    if (image.sample == SampleType::float32) {
        return image.channels == ChannelOrder::rg ||
            image.channels == ChannelOrder::rgba;
    }
    return false;
}

}  // namespace

bool MetalDomainInterop::canReadToHost(const ImageDescriptor& image) const {
    return representable(image);
}

bool MetalDomainInterop::canWriteFromHost(const ImageDescriptor& image) const {
    return representable(image);
}

}  // namespace pano::platforms::metal
