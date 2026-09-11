#pragma once

// 非图像的设备缓冲。
//
// `image.hpp` 的抬头已经写明了理由：「纹理不必可字节寻址，Buffer 不必能作为
// render target，因此两者是不同类型而不是同一个"内存块"加几个标志位」。这个
// 文件把那句话兑现。
//
// 它解决的是一个具体问题：配方的 kernel 需要**网格、遮罩、逐列补偿因子**这些
// 既不是图像、也塞不进一段标量参数的东西。此前 `ComputeRequest` 只能声明图像
// 输入，于是 kernel 参数无处安放——那正是执行协议缺的那一块。
//
// ## 它与 ImageSurface 共用同一套资源机制
//
// 同样的 `ResourceLease`：同样的资源域、同样的 `Completion`（持有句柄不等于可
// 以读）、同样由 `ResourceInterop` 协商跨域。**不要**为缓冲另起一套生命周期
// 规则——两套规则的交界处是所有 use-after-free 的温床。
//
// ## 描述里没有"用途"标志位
//
// 不记 vertex / index / uniform 之类的用途：那是后端的概念，而同一段字节在
// Metal 与 GLES 上的用途枚举并不对应。用途由**谁在用它**决定——kernel 的名字
// 约定了第几个缓冲是什么，provider 对着名字校验。

#include <cstddef>
#include <cstdint>
#include <string>

#include "pano/contracts/completion.hpp"
#include "pano/contracts/resource.hpp"
#include "pano/core/result.hpp"

namespace pano {

// 一段设备缓冲的逻辑描述。这里没有地址，也没有后端的用途枚举。
struct BufferDescriptor {
    std::uint64_t byteSize = 0;
    // 元素跨度。为 0 表示这段字节不按元素寻址（例如一整块 uniform）。
    // 非零时 `byteSize` 必须是它的整数倍——否则末尾会留下半个元素，而那在
    // 着色器里读出来是垃圾而不是错误。
    std::uint32_t elementStride = 0;

    bool valid() const noexcept {
        if (byteSize == 0) return false;
        if (elementStride == 0) return true;
        return byteSize % elementStride == 0;
    }
    std::size_t elementCount() const noexcept {
        return elementStride == 0
                   ? 0U
                   : static_cast<std::size_t>(byteSize / elementStride);
    }
    std::string describe() const;
};

// 一段缓冲的存储。句柄不透明：它持有租约，不暴露原生对象。
class BufferSurface {
public:
    BufferSurface() noexcept = default;
    BufferSurface(BufferDescriptor descriptor, ResourceLease lease) noexcept
        : descriptor_(descriptor), lease_(std::move(lease)) {}

    bool valid() const noexcept {
        return descriptor_.valid() && lease_.valid();
    }
    const BufferDescriptor& descriptor() const noexcept { return descriptor_; }
    const ResourceLease& lease() const noexcept { return lease_; }
    ResourceDomainID domain() const noexcept { return lease_.domain(); }
    // 字节何时可读。与图像同一条规则：持有句柄不等于可以读。
    const Completion& ready() const noexcept { return lease_.ready(); }

private:
    BufferDescriptor descriptor_;
    ResourceLease lease_;
};

// 一次有效的 host 映射所产生的线性视图。生存期即映射的作用域：析构即 unmap。
// 与 `MappedImageView` 同一条规则——缓存一致性由 adapter 负责，与设备任务是否
// 完成无关。
class MappedBufferView {
public:
    virtual ~MappedBufferView() = default;

    virtual std::uint8_t* data() const noexcept = 0;
    virtual std::uint64_t byteSize() const noexcept = 0;
    virtual const BufferDescriptor& descriptor() const noexcept = 0;
};

}  // namespace pano
