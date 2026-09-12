#pragma once

// DMA-BUF 域的 `ResourceAccess`。
//
// 它与另外三个域的区别只有一条，但那一条很要紧：**映射前后必须发
// `DMA_BUF_IOCTL_SYNC`**。没有它，CPU 读到的可能是旧缓存行，而那不会报错，
// 只会偶尔给出一帧花屏——偶尔到没法复现。
//
// 所以这里的 `MappedImageView` **持有那个映射对象**，析构时先 `endCpuAccess()`
// 再 munmap。把 SYNC 交给调用方记得调，等于把一类不报错的数据竞争交给人去记。
//
// ## 行跨度来自堆布局
//
// 堆把行跨度对齐到 64 字节、存储高度对齐到 16 行（RGA 的要求），所以这个域的面
// **几乎总是带 padding**。`Plane::rowStride` 报的是堆的跨度，不是 width×bpp。

#include <cstdint>
#include <memory>

#include "pano/contracts/interop.hpp"
#include "pano/interop/dmabuf/resource_pool.hpp"

namespace pano::interop::dmabuf {

class DmaBufResourceAccess : public ResourceAccess {
public:
    // `hostAccess` 用来解析 `copyToHost` 的目标——它在主机域，本对象解析不了。
    DmaBufResourceAccess(std::shared_ptr<DmaBufResourcePool> pool,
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
    // 上行走映射：这个域可映射（AFBC 那种除外，`mapOutput` 会如实拒绝），
    // 所以不需要第二条传输机制。SYNC 由映射对象自己成对发出。
    Status uploadFromHost(const ImageSurface& source,
                          const WritableLease& destination,
                          const ImageDescriptor& descriptor) override;
    Status uploadBufferFromHost(const BufferSurface& source,
                                const WritableLease& destination,
                                const BufferDescriptor& descriptor) override;

    std::size_t hostTransferCount() const noexcept { return transfers_; }
    std::uint64_t hostTransferBytes() const noexcept { return bytes_; }
    // 发过几次 SYNC ioctl。**成对**——每次映射一进一出。
    std::size_t syncCount() const noexcept { return syncs_; }

private:
    std::shared_ptr<DmaBufResourcePool> pool_;
    std::shared_ptr<ResourceAccess> hostAccess_;
    std::size_t transfers_ = 0;
    std::uint64_t bytes_ = 0;
    std::size_t syncs_ = 0;
};

}  // namespace pano::interop::dmabuf
