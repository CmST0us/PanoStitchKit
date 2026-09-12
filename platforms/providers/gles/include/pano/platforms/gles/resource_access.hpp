#pragma once

// GLES 域的 `ResourceAccess`。
//
// **四个映射入口全部如实拒绝。** GL 对象是句柄不是地址：纹理只能
// `glReadPixels` / `glTexSubImage2D`，而这个 provider 的入口表里没有
// `glMapBufferRange`，所以缓冲也只能 `glBufferData`。读写一律走显式传输。
//
// 这是三个域里唯一一个连缓冲都不可映射的。`interop.hpp` 把图像与缓冲的可映射性
// 分开声明，理由正是这三种组合都真实存在：
//
//   host  两者皆可 / Metal  只有缓冲可 / GLES  两者皆不可
//
// 所有操作都要求上下文 current，池与这个对象都不自己 make-current。

#include <cstdint>
#include <memory>
#include <span>

#include "pano/contracts/interop.hpp"
#include "pano/platforms/gles/resource_pool.hpp"

namespace pano::platforms::gles {

class GlesResourceAccess : public ResourceAccess {
public:
    // `hostAccess` 用来解析传输的**另一端**——它在主机域，本对象解析不了。
    GlesResourceAccess(std::shared_ptr<GlesResourcePool> pool,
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

    // 上行：主机 → GLES。与 `copyToHost` 一样计数——上行与下行都要能看见。
    Status uploadFromHost(const ImageSurface& source,
                          const WritableLease& destination,
                          const ImageDescriptor& descriptor) override;
    // 缓冲的上行的协议口。**GLES 的缓冲不可主机映射**，所以它把主机那一侧映射
    // 出来、再交给下面那条 `glBufferData` 的路——两条不是重复，是同一件事的
    // 协议口与 GL 口。
    Status uploadBufferFromHost(const BufferSurface& source,
                                const WritableLease& destination,
                                const BufferDescriptor& descriptor) override;
    // 缓冲的上行。`glBufferData` 会重新分配存储，所以字节数必须与租约一致：
    // 传一个更小的会让租约记的大小与实际不符，之后的越界检查随之失效。
    Status uploadBuffer(const WritableLease& destination,
                        std::span<const std::byte> bytes);

    std::size_t hostTransferCount() const noexcept { return transfers_; }
    std::uint64_t hostTransferBytes() const noexcept { return bytes_; }

private:
    std::shared_ptr<GlesResourcePool> pool_;
    std::shared_ptr<ResourceAccess> hostAccess_;
    std::size_t transfers_ = 0;
    std::uint64_t bytes_ = 0;
};

}  // namespace pano::platforms::gles
