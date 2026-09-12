#pragma once

// GLES 域对外的连接能力。
//
// **它的回答依赖这台机器**，这正是"两端各自确认"的意义：
//
//   * `canImport` 要问 EGL 有没有 `EGL_EXT_image_dma_buf_import`。板子上有
//     （Mali / Panfrost），桌面驱动上常常没有。按域名推断这条边的人会在没有
//     扩展的机器上得到一张错位的图，而不是一条错误。
//   * AFBC 还要 `..._import_modifiers`。只有基础导入时 AFBC **不能**退化成线性
//     ——那会得到一张错位的图。所以非线性布局要单独查询。
//   * `canExport` 是 no：把一张 GL 纹理导出成别人能直连的东西需要
//     `EGL_MESA_image_dma_buf_export`，新树里没有走那条路。
//
// ## 导入的是 DMA-BUF，而不是"任何域"
//
// `canImport` 只对 DMA-BUF 排布的布局说 yes。别的 producer 的 token 意味着那块
// 内存不是一个 fd，EGL 收不了它——而"收不了"必须在协商时说出来，不是在导入时。

#include "pano/interop/dmabuf/resource_pool.hpp"
#include "pano/interop/negotiator.hpp"
#include "pano/platforms/gles/context.hpp"
#include "pano/platforms/gles/resource_pool.hpp"

namespace pano::platforms::gles {

class GlesDomainInterop : public interop::DomainInterop {
public:
    // 上下文的生存期必须覆盖这个 adapter：能力查询要问它的 EGL display。
    explicit GlesDomainInterop(const GlesContext& context) noexcept
        : context_(&context) {}

    ResourceDomainID domain() const noexcept override { return kGlesDomain; }

    // 见抬头：没有走 `EGL_MESA_image_dma_buf_export` 那条路。
    bool canExport(const ImageDescriptor&, const NativeLayoutToken&,
                   Access) const override {
        return false;
    }
    bool canImport(const ImageDescriptor& image, const NativeLayoutToken& layout,
                   Access intendedUse) const override;
    bool canReadToHost(const ImageDescriptor& image) const override;
    bool canWriteFromHost(const ImageDescriptor& image) const override;

private:
    const GlesContext* context_;
};

}  // namespace pano::platforms::gles
