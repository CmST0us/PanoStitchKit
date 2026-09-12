#pragma once

// 跨资源域连接的真实协商方。
//
// `interop.hpp` 的抬头写着「每一条边都要由两端的 adapter 各自确认」，而在这个
// 文件之前，全仓唯一的 `ResourceInterop` 实现是 `modules/Testing` 里的
// `FakeInterop`——它按预先登记的边表回答。也就是说：计划里的 Transfer 节点、
// 传输字节的预算、以及 `allowHostTransfer` 这条策略，**从来没有对着真实的两端
// 问过一次**。P3 出口门里 `--deny-host-transfer` 那条负面路径因此也没有实证。
//
// ## 它不认识任何域的名字
//
// 判断完全来自两端 adapter 的回答。`negotiate()` 里没有一处 `if (domain == ...)`
// ——那正是 `resource_domain.hpp` 开头警告的写法：「同一块 GPU 上的 CUDA 域与
// VAAPI 域也不能默认互通」。名字只用于诊断。
//
// ## 四种结论，三种都要计入预算
//
//   nativeShare    两端都说能直连，且布局对得上。零字节。
//   deviceCopy     同一台设备内复制。有带宽成本，不过 CPU。
//   hostTransfer   经由主机内存。最贵，且**必须由策略显式允许**。
//   unsupported    没有合法路径。诊断里写明是哪一端拒绝的。
//
// 顺序是固定的：先问原生共享，再问设备内复制，最后才是主机搬运。反过来会让一条
// 本可零拷贝的边悄悄退化成一次 8K 回读，而那不报错，只是慢十倍。

#include <memory>
#include <string>
#include <vector>

#include "pano/contracts/interop.hpp"

namespace pano::interop {

// 一个资源域对外的连接能力。由该域的 provider 实现——**它自己最清楚**能不能
// 导出/导入某种布局，而那件事没法从域名推断。
class DomainInterop {
public:
    virtual ~DomainInterop() = default;

    virtual ResourceDomainID domain() const noexcept = 0;

    // 这个域能把这样一张面按这种布局交给别人直连吗。
    //
    // "能" 的含义是**别人拿到的就是这块内存**，不是一份拷贝。做不到就说不——
    // 返回 true 然后在导入时失败，等于把一条边的失败推迟到第一帧。
    virtual bool canExport(const ImageDescriptor& image,
                           const NativeLayoutToken& layout,
                           Access intendedUse) const = 0;

    // 这个域能按这种布局直连别人的面吗。
    virtual bool canImport(const ImageDescriptor& image,
                           const NativeLayoutToken& layout,
                           Access intendedUse) const = 0;

    // 这个域的面能被读到主机内存吗（显式传输，不是偷偷回读）。
    virtual bool canReadToHost(const ImageDescriptor& image) const = 0;
    // 能从主机内存写进这个域吗。
    virtual bool canWriteFromHost(const ImageDescriptor& image) const = 0;

    // 能在设备内直接复制到那个域吗。
    //
    // **今天没有任何 adapter 回答 yes**：新树里还没有跨域的设备内复制路径
    // （Metal↔Metal 是同域，GLES→DMA-BUF 是原生共享）。它在这里是因为
    // `InteropKind::deviceCopy` 在契约里，协商方必须有能力得出那个结论；
    // 否则第一个真的实现它的 adapter 会发现没人问过它。
    virtual bool canDeviceCopyTo(ResourceDomainID target,
                                 const ImageDescriptor& image) const {
        (void)target;
        (void)image;
        return false;
    }

    // 一次主机搬运的字节数。默认按描述算紧密排布；有 padding 的域可以重写。
    virtual std::uint64_t hostTransferBytes(const ImageDescriptor& image) const;
};

class Negotiator : public ResourceInterop {
public:
    // 登记一个域的 adapter。同一个域重复登记会被**拒绝**：两份不同的回答会让
    // 协商结果取决于登记顺序。
    Status add(std::shared_ptr<DomainInterop> adapter);

    Result<InteropEdge> negotiate(const InteropRequest& request) override;

    // 已登记的域。诊断用。
    std::vector<ResourceDomainID> domains() const;

private:
    const DomainInterop* find(ResourceDomainID domain) const;

    std::vector<std::shared_ptr<DomainInterop>> adapters_;
};

}  // namespace pano::interop
