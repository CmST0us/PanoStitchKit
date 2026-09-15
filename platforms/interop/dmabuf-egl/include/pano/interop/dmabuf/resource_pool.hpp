#pragma once

// DMA-BUF 资源域：按租约管理的堆分配。
//
// 这是第四个资源域，也是唯一一个**存在的理由就是跨设备共享**的：MPP 解出来的
// 帧、GLES 导入的外部纹理、RGA 的源与目的，是同一块内存的三种看法。前三个域
// （host / Metal / GLES）各自属于一个设备；这一个属于**总线**。
//
// ## 可映射性：能，但要发 SYNC ioctl
//
//   | | host | Metal | GLES | dmabuf |
//   | 纹理可映射 | 是 | 否 | 否 | **是（需 SYNC）** |
//   | 缓冲可映射 | 是 | 是 | 否 | 同上 |
//
// `HeapMapping` 的映射前后必须 `beginCpuAccess()` / `endCpuAccess()`——那是
// `DMA_BUF_IOCTL_SYNC`，没有它 CPU 读到的可能是旧缓存行。所以这个域的
// `MappedImageView` **持有映射对象**，析构时先 endCpuAccess 再 munmap：
// 把 SYNC 交给调用方记得调，等于把一类不报错的数据竞争交给人去记。
//
// ## 行跨度来自堆布局，不是宽度
//
// `describeHeapLayout` 把行跨度对齐到 64 字节、存储高度对齐到 16 行（RGA 的
// 要求）。所以这个域的面**几乎总是带 padding**——它是三个域里唯一一个默认如此
// 的，正好用来验那些"行跨度等于宽度"的隐含假设。

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <unordered_map>

#include "pano/contracts/image.hpp"
#include "pano/contracts/resource.hpp"
#include "pano/core/result.hpp"
#include "pano/interop/dmabuf/adopted.hpp"
#include "pano/interop/dmabuf/heap.hpp"
#include "pano/interop/dmabuf/image.hpp"

namespace pano::interop::dmabuf {

// DMA-BUF 的资源域标识。
inline constexpr ResourceDomainID kDmaBufDomain{"dmabuf"};

class DmaBufResourcePool
    : public ResourceOwner,
      public ImageSource,
      public std::enable_shared_from_this<DmaBufResourcePool> {
public:
    // kind 决定一致性策略。默认 systemUncached：CPU 侧无缓存，适合与设备
    // 来回倒的缓冲。
    static Result<std::shared_ptr<DmaBufResourcePool>> create(
        HeapKind kind = HeapKind::systemUncached);

    Result<WritableLease> acquireImage(const ImageDescriptor& descriptor);

    // 取原生的 DMA-BUF 描述。仅供同域的 adapter 与 interop 使用；
    // 域或代次不符时拒绝。
    Result<Image> imageFor(const ResourceDescriptor& resource) const override;

    void onLeaseReleased(const ResourceDescriptor& descriptor) noexcept override;
    bool alive() const noexcept override;
    void markLost() noexcept;

    std::size_t liveAllocationCount() const noexcept;
    std::size_t freeBlockCount() const noexcept;
    std::uint64_t reuseCount() const noexcept;
    std::uint64_t liveBytes() const noexcept;

private:
    explicit DmaBufResourcePool(HeapKind kind) noexcept : kind_(kind) {}

    struct Block {
        Image image;
        std::uint32_t width = 0;
        std::uint32_t height = 0;
        PixelFormat format = PixelFormat::rgba8;
        Generation generation = 0;
        bool inUse = false;
    };

    const Block* find(const ResourceDescriptor& resource) const;

    // Allocation, encoder lookup and lease retirement can run on different threads.
    mutable std::mutex mutex_;
    HeapKind kind_ = HeapKind::systemUncached;
    std::unordered_map<std::uint64_t, Block> blocks_;
    std::uint64_t nextAllocation_ = 1;
    std::uint64_t reuseCount_ = 0;
    bool alive_ = true;
};

}  // namespace pano::interop::dmabuf
