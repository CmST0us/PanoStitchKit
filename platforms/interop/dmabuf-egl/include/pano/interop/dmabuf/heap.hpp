#pragma once

// 从内核的 DMA heap 分配一块 DMA-BUF，并把它映射到 host 地址空间。
//
// 这是 `Image` 的**来源**之一（另一个来源是解码器）。放在 interop 模块里而不是
// 某个 provider 里，是因为分配出来的缓冲要同时喂给 EGL 导入与 RGA——它不属于
// 任何单独一端。
//
// legacy 把这段代码门在 `PANOSTITCHKIT_HAS_RGA` 后面，那是个耦合错误：
// 分配一块 DMA-BUF 只需要 `<linux/dma-heap.h>`，与 librga 无关。少了 RGA 仍然
// 可以分配、映射、导入。
//
// ## 为什么布局算术单独拆出来
//
// `describeHeapLayout()` 不碰内核，任何机器上都能跑。它算出的 stride 与
// storageHeight 正是导入属性表里那几个数的来源——算错了 EGL **不会报错**，只会
// 给出一张错位的图。把它拆成纯函数，才能在没有 dma_heap 的机器上也钉住。
//
// ## CPU 访问
//
// 即使是 system-uncached 堆，读写映射也必须用 `DMA_BUF_IOCTL_SYNC` 括起来。
// 这不是可选的优化：不括，设备端看到的可能是旧内容，而且不报错。

#include <cstddef>
#include <cstdint>

#include "pano/core/result.hpp"
#include "pano/interop/dmabuf/image.hpp"

namespace pano::interop::dmabuf {

// 一块堆分配的字节布局。
struct HeapLayout {
    std::uint32_t strideBytes = 0;
    std::uint32_t storageHeight = 0;
    std::size_t sizeBytes = 0;
    // 仅 AFBC；线性格式保持为零。
    std::uint32_t storageWidth = 0;
};

// 算布局，不分配。
//
// 行跨度对齐到 64 字节、存储高度对齐到 16 行——两者都来自 RGA 对源/目的缓冲的
// 要求，与 legacy 的算术逐字一致。AFBC 另算：16×16 稀疏块，64 字节对齐的头部
// 加上每块 512 字节的主体。
//
// 尺寸要求为偶数（含 RGBA8）。RGBA8 本身不需要，但这个分配器的缓冲要与 YUV
// 缓冲成对使用，放宽只会让一侧能分配、另一侧不能。
Result<HeapLayout> describeHeapLayout(std::uint32_t width, std::uint32_t height,
                                      PixelFormat format);

enum class HeapKind : std::uint8_t {
    // 默认：一致性由 SYNC ioctl 管，CPU 侧无缓存，适合与设备来回倒的缓冲。
    systemUncached,
    system,
    cma,
};

// 这台机器上有没有这个堆。没有 dma_heap 的平台恒为 false。
bool heapAvailable(HeapKind kind) noexcept;

// 分配一块 DMA-BUF。返回的 `Image` 自带 lease，析构时关闭 fd。
Result<Image> allocateFromHeap(std::uint32_t width, std::uint32_t height,
                               PixelFormat format,
                               HeapKind kind = HeapKind::systemUncached);

// 把一块 DMA-BUF 映射到 host 地址空间。
//
// 构造即 mmap，析构即 munmap。读写前后必须调用 `beginCpuAccess()` /
// `endCpuAccess()`——它们发的是 `DMA_BUF_IOCTL_SYNC`。
class HeapMapping {
public:
    HeapMapping() = default;
    ~HeapMapping();
    HeapMapping(HeapMapping&&) noexcept;
    HeapMapping& operator=(HeapMapping&&) noexcept;
    HeapMapping(const HeapMapping&) = delete;
    HeapMapping& operator=(const HeapMapping&) = delete;

    static Result<HeapMapping> map(const Image& image);

    std::uint8_t* data() noexcept { return data_; }
    const std::uint8_t* data() const noexcept { return data_; }
    // 映射的长度：向上取整到页，因此 >= image.sizeBytes。
    std::size_t size() const noexcept { return size_; }
    bool valid() const noexcept { return data_ != nullptr; }

    Status beginCpuAccess();
    Status endCpuAccess();

private:
    std::uint8_t* data_ = nullptr;
    std::size_t size_ = 0;
    int fd_ = -1;
};

}  // namespace pano::interop::dmabuf
