#pragma once

// 主机域的 `ResourceAccess` 实现。
//
// 主机内存是唯一保证可映射的域，所以这里的 `mapRead` / `mapWrite` 是**真映射**
// ——直接把池里的字节交出去，没有中间拷贝。这一点很重要：`interop.hpp` 明确
// 禁止在 mapRead 里偷偷做一次 readback，因为那会让"零拷贝"不可验证。
//
// `copyToHost` 在同一个域内退化成一次显式 memcpy。它仍然返回 `Completion`，
// 也仍然计数——**同域拷贝也是拷贝**，把它记成零会让传输预算失真。

#include <memory>

#include "pano/contracts/interop.hpp"
#include "pano/platforms/host/resource_pool.hpp"

namespace pano::platforms::host {

class HostResourceAccess : public ResourceAccess {
public:
    explicit HostResourceAccess(std::shared_ptr<HostResourcePool> pool)
        : pool_(std::move(pool)) {}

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
    // 同域上行。**同域拷贝也是拷贝**，所以它一样计数——记成零会让传输预算失真。
    Status uploadFromHost(const ImageSurface& source,
                          const WritableLease& destination,
                          const ImageDescriptor& descriptor) override;
    Status uploadBufferFromHost(const BufferSurface& source,
                                const WritableLease& destination,
                                const BufferDescriptor& descriptor) override;

    std::size_t hostTransferCount() const noexcept { return transfers_; }
    std::uint64_t hostTransferBytes() const noexcept { return bytes_; }

private:
    std::shared_ptr<HostResourcePool> pool_;
    std::size_t transfers_ = 0;
    std::uint64_t bytes_ = 0;
};

}  // namespace pano::platforms::host
