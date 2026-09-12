#pragma once

// DMA-BUF 域对外的连接能力。
//
// 这是**唯一能真正原生共享的一端**：一块 DMA-BUF 就是一个 fd，谁能导入这个 fd
// 谁就直接读到同一块物理内存。所以它的 `canExport` 是 yes，而由谁导入得去问
// 那一端（GLES 能，Metal 不能，主机域不需要——它直接映射）。
//
// ## 它导入别人吗？不
//
// 把别人的一块内存变成一个 DMA-BUF 需要一个 exporter（udmabuf、或者驱动自己的
// 导出口），新树里没有。所以 `canImport` 是 no——**不是"暂不支持"，是这一端
// 确实没有那条路**。声明 yes 会让协商得出一条不存在的边。
//
// ## 主机映射是真的，但要 SYNC
//
// 堆分配的 DMA-BUF 可以 mmap，代价是每次读写前后要走 `DMA_BUF_IOCTL_SYNC`
// （缓存一致性）。那是 `DmaBufResourceAccess` 的事；在协商这一层它只意味着
// "能读到主机内存"为真。

#include "pano/interop/dmabuf/resource_pool.hpp"
#include "pano/interop/negotiator.hpp"

namespace pano::interop::dmabuf {

class DmaBufDomainInterop : public DomainInterop {
public:
    ResourceDomainID domain() const noexcept override { return kDmaBufDomain; }

    // 一个 fd 谁都能收——**前提是这张面的格式在这个域里有对应的排布**。
    bool canExport(const ImageDescriptor& image, const NativeLayoutToken& layout,
                   Access intendedUse) const override;
    // 见抬头：新树里没有 exporter，这一端导入不了别人。
    bool canImport(const ImageDescriptor&, const NativeLayoutToken&,
                   Access) const override {
        return false;
    }
    bool canReadToHost(const ImageDescriptor& image) const override;
    bool canWriteFromHost(const ImageDescriptor& image) const override;
};

}  // namespace pano::interop::dmabuf
