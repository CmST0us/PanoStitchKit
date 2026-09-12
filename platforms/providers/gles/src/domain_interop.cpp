#include "pano/platforms/gles/domain_interop.hpp"

#include "pano/platforms/gles/dmabuf_import.hpp"

namespace pano::platforms::gles {
namespace {

// 这个域里有对应纹理格式的面。与 `GlesResourcePool` 能分配的那一组一致。
bool representable(const ImageDescriptor& image) {
    if (!image.valid()) return false;
    if (image.channels == ChannelOrder::rgba ||
        image.channels == ChannelOrder::bgra) {
        return image.sample == SampleType::unorm8 ||
            image.sample == SampleType::float16;
    }
    if (image.channels == ChannelOrder::rg) {
        return image.sample == SampleType::float32;
    }
    if (image.channels == ChannelOrder::r) {
        return image.sample == SampleType::unorm8;
    }
    // 半平面的 YUV 只能作为**导入**的外部纹理，不是这个池分配的格式。
    return false;
}

}  // namespace

bool GlesDomainInterop::canImport(const ImageDescriptor& image,
                                  const NativeLayoutToken& layout,
                                  Access intendedUse) const {
    if (context_ == nullptr || context_->state() != ContextState::ready) {
        return false;
    }
    // **导入的面只能被采样。** 作为 render target 用的话要的是这个池自己分配的
    // 纹理；把导入的外部纹理当 FBO 附件在 GLES 上是未定义的。
    if (contains(intendedUse, Access::deviceWrite)) return false;
    if (!image.valid()) return false;

    const DmaBufImportSupport support = queryDmaBufImportSupport(*context_);
    if (!support.basicImport) return false;
    if (layout.linear()) {
        // 线性的 DMA-BUF：RGBA8 与半平面 YUV 都能导入（后者绑
        // `GL_TEXTURE_EXTERNAL_OES`）。
        return image.channels == ChannelOrder::rgba ||
            image.channels == ChannelOrder::bgra ||
            image.channels == ChannelOrder::yuv420SemiPlanar;
    }
    if (layout.producer() != interop::dmabuf::kDmaBufDomain.name()) {
        // 不是一个 fd，EGL 收不了它。
        return false;
    }
    // 非线性的 DMA-BUF 排布（AFBC）要 modifier 扩展。**只有基础导入时不能
    // 退化成线性**——那会得到一张错位的图。
    return support.modifiers;
}

bool GlesDomainInterop::canReadToHost(const ImageDescriptor& image) const {
    if (context_ == nullptr || context_->state() != ContextState::ready) {
        return false;
    }
    // `GlesResourceAccess::copyToHost` 把纹理挂到 FBO 上用 glReadPixels 读。
    return representable(image);
}

bool GlesDomainInterop::canWriteFromHost(const ImageDescriptor& image) const {
    if (context_ == nullptr || context_->state() != ContextState::ready) {
        return false;
    }
    return representable(image);
}

}  // namespace pano::platforms::gles
