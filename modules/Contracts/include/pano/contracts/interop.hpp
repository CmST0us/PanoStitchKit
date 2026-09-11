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
    virtual Result<std::unique_ptr<MappedImageView>> mapWrite(
        const ImageSurface& surface) = 0;

    // 缓冲的映射。与图像**分开声明**：一个域可以让缓冲可映射而纹理不可，
    // 反过来也成立。合并成一个方法就等于把这两件事绑成一个 bool，而这个文件
    // 的抬头正是在反对那件事。
    virtual Result<std::unique_ptr<MappedBufferView>> mapReadBuffer(
        const BufferSurface& surface) = 0;
    virtual Result<std::unique_ptr<MappedBufferView>> mapWriteBuffer(
        const BufferSurface& surface) = 0;

    // 显式传输到主机内存。返回 Completion：拷贝完成前目标内容未定义。
    virtual Result<Completion> copyToHost(const ImageSurface& source,
                                          const ImageSurface& destination) = 0;
};

}  // namespace pano
