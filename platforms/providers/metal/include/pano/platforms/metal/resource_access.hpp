#pragma once

// Metal 域的 `ResourceAccess`。
//
// 普通纹理不伪装成映射，必须通过显式 copyToHost / uploadFromHost 传输。
// 显式启用的线性小图以 shared MTLBuffer 为真实 backing，映射直接返回
// 同一份 contents 与对齐后的行跨度；读映射等待 completion 并保活租约。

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
