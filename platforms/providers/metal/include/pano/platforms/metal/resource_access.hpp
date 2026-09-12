#pragma once

// Metal 域的 `ResourceAccess`。
//
// 它与主机域最重要的区别只有一条：**纹理不可映射，而且如实这么说**。
//
// `MTLTexture` 没有 `contents`——即使 storageMode 是 shared，读它也只能
// `getBytes:`，而那是一次拷贝。`interop.hpp` 明确禁止把回读伪装成映射：
// 「设备私有纹理允许不可映射，此时 mapRead 必须返回 unsupported，而不是内部
// 悄悄做一次 readback」。所以 `mapRead` / `mapOutput` 一律拒绝，读写纹理必须
// 走显式的 `copyToHost` / `uploadFromHost`——那条路会计数、会进预算、会出现在
// 诊断里。
//
// 缓冲是另一回事：shared 存储的 `MTLBuffer` 有 `contents`，那是真映射。
// 这正是 `interop.hpp` 把图像与缓冲的映射**分开声明**的理由：一个域可以让
// 缓冲可映射而纹理不可。

#include <cstdint>
#include <memory>

#include "pano/contracts/interop.hpp"
#include "pano/platforms/metal/resource_pool.hpp"

namespace pano::platforms::metal {

class MetalResourceAccess : public ResourceAccess {
public:
    // `hostAccess` 用来解析 `copyToHost` 的**目标**——目标在主机域，本对象
    // 解析不了它。一次传输牵涉两个域，执行它的对象就得同时够得着两边。
    MetalResourceAccess(std::shared_ptr<MetalResourcePool> pool,
                        std::shared_ptr<ResourceAccess> hostAccess)
        : pool_(std::move(pool)), hostAccess_(std::move(hostAccess)) {}

    Result<std::unique_ptr<MappedImageView>> mapRead(
        const ImageSurface& surface) override;
    Result<std::unique_ptr<MappedBufferView>> mapReadBuffer(
        const BufferSurface& surface) override;
    Result<std::unique_ptr<MappedImageView>> mapOutput(
        const WritableLease& lease,
        const ImageDescriptor& descriptor) override;
    Result<std::unique_ptr<MappedBufferView>> mapOutputBuffer(
        const WritableLease& lease,
        const BufferDescriptor& descriptor) override;
    Result<ResourceLease> copyToHost(const ImageSurface& source,
                                     const ImageDescriptor& descriptor,
                                     WritableLease destination) override;

    // 反方向：把主机上的像素写进一张 Metal 纹理。协议里有这一条了（曾经没有，
    // 那正是 D-9），同样计数——上行与下行都要能看见。
    Status uploadFromHost(const ImageSurface& source,
                          const WritableLease& destination,
                          const ImageDescriptor& descriptor) override;
    // 缓冲的上行。**Metal 的缓冲可主机映射，纹理不可**，所以这一条走映射而
    // 上面那一条走 `replaceRegion:`。
    Status uploadBufferFromHost(const BufferSurface& source,
                                const WritableLease& destination,
                                const BufferDescriptor& descriptor) override;

    std::size_t hostTransferCount() const noexcept { return transfers_; }
    std::uint64_t hostTransferBytes() const noexcept { return bytes_; }

private:
    std::shared_ptr<MetalResourcePool> pool_;
    std::shared_ptr<ResourceAccess> hostAccess_;
    std::size_t transfers_ = 0;
    std::uint64_t bytes_ = 0;
};

}  // namespace pano::platforms::metal
