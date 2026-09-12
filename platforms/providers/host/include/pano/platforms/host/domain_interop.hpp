#pragma once

// 主机域对外的连接能力。
//
// 主机内存是唯一保证可映射的域，所以它的回答很简单——但**简单不等于全是 yes**：
//
//   * 它**不能原生共享**给别的域。别人要读这块内存得先导入，而"导入主机内存"
//     是那一端的能力（DMA-BUF 能，Metal 不能），不是主机这一端的。声明 yes 会
//     让协商得出一条实际上不存在的零拷贝边。
//   * 它**能导入**别人的面吗？同理不能：主机域的面就是 malloc 出来的字节，
//     它没有"把别人的 fd 当成自己的一块"的机制。
//
// 所以主机域参与的每一条跨域边都是 `hostTransfer`——而那正是它该被计入预算的
// 原因。把它写成 nativeShare 会让最贵的一条边在预算里变成零。

#include "pano/interop/negotiator.hpp"

namespace pano::platforms::host {

class HostDomainInterop : public interop::DomainInterop {
public:
    ResourceDomainID domain() const noexcept override { return domains::host; }

    bool canExport(const ImageDescriptor&, const NativeLayoutToken&,
                   Access) const override {
        return false;
    }
    bool canImport(const ImageDescriptor&, const NativeLayoutToken&,
                   Access) const override {
        return false;
    }
    // 读写主机内存就是读写它自己。**唯一的条件是布局能被这个池表达**，
    // 而这个池只做紧密排布的线性存储——所以非线性布局它读不出来也写不进去。
    bool canReadToHost(const ImageDescriptor& image) const override;
    bool canWriteFromHost(const ImageDescriptor& image) const override;
};

}  // namespace pano::platforms::host
