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
    // 半平面只装 10 bit 的 P010，而且宽高都要是偶数——与池里那张表逐条相同。
    // NV12（8 bit）那条出口在 Rockchip 上，这里说能装就等于承诺一条没有 kernel
    // 会写的路。
    if (image.channels == ChannelOrder::yuv420SemiPlanar) {
        return image.sample == SampleType::unorm16 && image.bitsPerSample == 10 &&
            image.width % 2U == 0U && image.height % 2U == 0U;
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
