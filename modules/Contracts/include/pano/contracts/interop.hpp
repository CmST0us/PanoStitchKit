#pragma once

// 资源连接是能力图上的一条边，不是一个假设。
//
// "两边都有 GPU" 不能推出它们共享内存；一个 fd 或一个设备指针本身也不构成
// 可导入的证明。每一条边都要由两端的 adapter 各自确认：源域能导出这种布局
// 吗？目标域能按这种布局导入吗？用途和同步要求满足吗？
//
// 协商的结果只有四种，其中三种都要计入预算和诊断——没有一种叫"应该可以"。

#include "pano/contracts/buffer.hpp"
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>

#include "pano/contracts/access.hpp"
#include "pano/contracts/completion.hpp"
#include "pano/contracts/image.hpp"
#include "pano/contracts/native_layout.hpp"
#include "pano/contracts/resource_domain.hpp"
#include "pano/core/result.hpp"

namespace pano {

enum class InteropKind : std::uint8_t {
    // 目标域直接导入源资源，无复制。
    nativeShare,
    // 设备内复制。有带宽成本，但不经过 CPU。
    deviceCopy,
    // 经由主机内存传输。成本最高，必须由策略显式允许。
    hostTransfer,
    // 没有合法路径。
    unsupported,
};

std::string_view describe(InteropKind kind) noexcept;

// 一次连接请求。协商依据的是这些事实，不是资源域的名字。
struct InteropRequest {
    ResourceDomainID source;
    ResourceDomainID target;
    ImageDescriptor image;
    NativeLayoutToken layout;
    // 目标端打算怎么用它。只读采样与作为 render target 的要求不同。
    Access intendedUse = Access::deviceRead;
    // 策略是否允许经由主机内存。禁止时，没有原生共享或设备内复制就是失败。
    bool allowHostTransfer = false;
};

// 协商结果。运行时据此在执行计划里插入显式的 Transfer / Convert 节点，
// 并把字节数计入预算——而不是让某个 data() getter 偷偷做回读。
struct InteropEdge {
    InteropKind kind = InteropKind::unsupported;
    // 估算的传输字节数。nativeShare 为 0。
    std::uint64_t estimatedBytes = 0;
    // 目标端得到的布局。原生共享时可能仍是源的 tiled 布局。
    NativeLayoutToken resultLayout;
    // 不支持时说明原因，来自拒绝的那一端 adapter。
    std::string reason;

    bool usable() const noexcept { return kind != InteropKind::unsupported; }
    bool copies() const noexcept {
        return kind == InteropKind::deviceCopy ||
            kind == InteropKind::hostTransfer;
    }
};

// 跨资源域连接的协商方。由平台层聚合各 adapter 的实现。
class ResourceInterop {
public:
    virtual ~ResourceInterop() = default;

    // 判定一条边。实现方必须真的询问两端能力，不能按域名猜测。
    virtual Result<InteropEdge> negotiate(const InteropRequest& request) = 0;
};

// 直接 host 映射与显式传输是两种不同能力，分别协商。
//
// 业务算法不通过 mapRead() 偷偷完成 GPU → CPU 回退：执行计划需要 CPU 阶段
// 时，先插入显式的 copy / map 节点。设备私有纹理允许不可映射，此时
// mapRead 必须返回 unsupported，而不是内部悄悄做一次 readback。
class ResourceAccess {
public:
    virtual ~ResourceAccess() = default;

    // 仅在资源声明了 hostMappable 时成功。作用域即映射生存期。
    virtual Result<std::unique_ptr<MappedImageView>> mapRead(
        const ImageSurface& surface) = 0;

    // 缓冲的映射。与图像**分开声明**：一个域可以让缓冲可映射而纹理不可，
    // 反过来也成立。合并成一个方法就等于把这两件事绑成一个 bool，而这个文件
    // 的抬头正是在反对那件事。
    virtual Result<std::unique_ptr<MappedBufferView>> mapReadBuffer(
        const BufferSurface& surface) = 0;

    // ## 写入只有一条路：出示写租约
    //
    // 这里**没有** `mapWrite(const ImageSurface&)`。曾经有过，而它正是那个洞：
    // `ImageSurface` 持有的 `ResourceLease` 可复制，一旦这份租约带着
    // `deviceWrite`，同一块内存上就能同时存在任意多个写者——`resource.hpp` 说
    // 「写权限不能同时属于两个人」，但只要写入口接受只读租约，这句话就没有任何
    // 东西在执行。所以写入口只接受 `WritableLease`：它不可复制、只能移动。
    //
    // 代价是调用方多一步：申请写租约 → 映射 → 写 → `publish()` 换成只读租约。
    // 这一步不是仪式——`publish()` 是唯一会剥掉 `deviceWrite` 的地方，走完它
    // 之后那块内存才真的是只读的。

    // 写租约的映射。**参数是写租约本身**，不是从它造出来的一份 ImageSurface。
    //
    // 这条是补出来的：`mapWrite` 要一个 `ImageSurface`，而 `ImageSurface` 持有
    // 的是**只读**租约——provider 在 `submit()` 里拿到的却是 `WritableLease`，
    // 两者之间此前没有任何通路。想从写租约造一份 ImageSurface 就等于同一块内存
    // 上同时存在两个持有者，而 `WritableLease` 的全部意义正是排除这件事
    // （`resource.hpp`：「写权限不能同时属于两个人」）。所以出口只能是这样：
    // **出示写租约本身**，它不可复制、只能移动，因此调用方必须真的独占它。
    //
    // 与 `mapRead` 不同，这里**不检查 ready()**：就绪性描述的是"内容何时可读"，
    // 而这块内存的内容正要由调用方产生。池只在一块的所有租约都消失之后才回收
    // 它，所以写入方不会撞上别人的在途读取。
    virtual Result<std::unique_ptr<MappedImageView>> mapOutput(
        const WritableLease& lease, const ImageDescriptor& descriptor) = 0;
    virtual Result<std::unique_ptr<MappedBufferView>> mapOutputBuffer(
        const WritableLease& lease, const BufferDescriptor& descriptor) = 0;

    // 显式传输到主机内存。目标同样是写租约，返回已发布的只读租约——
    // 拷贝完成前目标内容未定义，所以"何时可读"只能由这一端给出。
    virtual Result<ResourceLease> copyToHost(const ImageSurface& source,
                                             const ImageDescriptor& descriptor,
                                             WritableLease destination) = 0;

    // ## 反方向：主机 → 本域
    //
    // **这两条是补出来的，缺它们的后果是结构性的。** 在此之前协议只声明了到主机
    // 的方向；上行是每个 provider 自己的入口，而
    // `MetalResourceAccess::uploadFromHost` 与 `GlesResourceAccess::uploadFromHost`
    // 的签名**一字不差**却都不在协议里。于是没有任何中立层能把一张表送上 GPU：
    // 两个 GPU 用例各自手写了一份 `uploadImage`、`test_native_decode_chain.cpp`
    // 又写了第三份，而 `Oq101BindingResources`（网格、遮罩、texcoord、七张补偿表）
    // 只能在用例里装起来，组合根装不出来。
    //
    // 机制由各 provider 自己选：主机与 DMA-BUF 域映射后逐行拷，Metal 用
    // `replaceRegion:`，GLES 用 `glTexSubImage2D`。**调用方不做这个选择**——让它
    // 选就等于让它认识每个域的可映射性，而那正是这一层要隐藏的东西。
    //
    // 返回 `Status` 而不是已发布的租约（与 `copyToHost` 不同）：上传之后调用方
    // 常常还要往同一块面里写别的东西，发布的时机由它掌握。
    virtual Status uploadFromHost(const ImageSurface& source,
                                  const WritableLease& destination,
                                  const ImageDescriptor& descriptor) = 0;

    // 缓冲的上行。**与图像分开不是重复**：可映射性对纹理与缓冲是两件事——
    // Metal 的缓冲可主机映射而纹理不可，GLES 两者都不可（要走 `glBufferData`）。
    // 合成一条"能不能映射"的判断，就会在其中一侧上错。
    virtual Status uploadBufferFromHost(const BufferSurface& source,
                                        const WritableLease& destination,
                                        const BufferDescriptor& descriptor) = 0;
};

}  // namespace pano
