#pragma once

// Metal 域对外的连接能力。
//
// **它两端都说不**，而那是真话，不是缺功能：
//
//   * `canExport` / `canImport`：把 `MTLTexture` 与别人共享要走 `IOSurface`
//     （或 `MTLBuffer` 的 `newTextureWithDescriptor:`），新树里没有那条路。
//     Apple 平台上也没有 DMA-BUF。
//   * 所以 Metal 参与的每一条跨域边都是 `hostTransfer`——而 `resource_access.hpp`
//     的抬头正是为此存在：纹理不可主机映射，读必须走显式的 `copyToHost`。
//
// 把它写成 nativeShare 会让最贵的一条边在预算里变成零。

#include "pano/interop/negotiator.hpp"
#include "pano/platforms/metal/resource_pool.hpp"

namespace pano::platforms::metal {

class MetalDomainInterop : public interop::DomainInterop {
public:
    ResourceDomainID domain() const noexcept override { return kMetalDomain; }

    bool canExport(const ImageDescriptor&, const NativeLayoutToken&,
                   Access) const override {
        return false;
    }
    bool canImport(const ImageDescriptor&, const NativeLayoutToken&,
                   Access) const override {
        return false;
    }
    // 走 `copyToHost` / `uploadFromHost`。条件是这个池能装这张面。
    bool canReadToHost(const ImageDescriptor& image) const override;
    bool canWriteFromHost(const ImageDescriptor& image) const override;
};

}  // namespace pano::platforms::metal
