#include "pano/interop/dmabuf/domain_interop.hpp"

namespace pano::interop::dmabuf {
namespace {

// 这个域里有对应排布的格式。
//
// 与 `DmaBufResourcePool` 能分配的那一组**必须一致**：协商说能而分配失败，
// 错误就离现场很远了。
bool representable(const ImageDescriptor& image) {
    if (!image.valid()) return false;
    if (image.channels == ChannelOrder::yuv420SemiPlanar) {
        // NV12 / NV15：半平面，色度是半高，所以高度必须是偶数。
        return image.height % 2U == 0U &&
            (image.sample == SampleType::unorm8 ||
             image.sample == SampleType::unorm16);
    }
    return (image.channels == ChannelOrder::rgba ||
            image.channels == ChannelOrder::bgra) &&
        image.sample == SampleType::unorm8;
}

}  // namespace

bool DmaBufDomainInterop::canExport(const ImageDescriptor& image,
                                    const NativeLayoutToken& layout,
                                    Access intendedUse) const {
    (void)intendedUse;
    if (!representable(image)) return false;
    // **布局要么是线性，要么是这个域自己产的。** 别的 producer 的 token 意味着
    // 这块内存不是由这个域排布的，导出它等于把一份别人的布局说成自己的。
    return layout.linear() || layout.producer() == kDmaBufDomain.name();
}

bool DmaBufDomainInterop::canReadToHost(const ImageDescriptor& image) const {
    return representable(image);
}

bool DmaBufDomainInterop::canWriteFromHost(const ImageDescriptor& image) const {
    return representable(image);
}

}  // namespace pano::interop::dmabuf
