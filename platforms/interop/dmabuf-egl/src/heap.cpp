#include "pano/interop/dmabuf/heap.hpp"

#include <cerrno>
#include <cstring>
#include <string>
#include <utility>

#if defined(__linux__)
#include <fcntl.h>
#include <linux/dma-buf.h>
#include <linux/dma-heap.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace pano::interop::dmabuf {
namespace {

constexpr std::uint32_t kRowAlignment = 64;
constexpr std::uint32_t kRowCountAlignment = 16;
constexpr std::uint32_t kMaxExtent = 8192;
constexpr std::size_t kPageSize = 4096;

constexpr std::uint32_t alignUp(std::uint32_t value, std::uint32_t to) noexcept {
    return (value + to - 1U) / to * to;
}

const char* heapPath(HeapKind kind) noexcept {
    switch (kind) {
        case HeapKind::systemUncached: return "/dev/dma_heap/system-uncached";
        case HeapKind::system: return "/dev/dma_heap/system";
        case HeapKind::cma: return "/dev/dma_heap/cma";
    }
    return nullptr;
}

}  // namespace

Result<HeapLayout> describeHeapLayout(std::uint32_t width, std::uint32_t height,
                                      PixelFormat format) {
    if (width == 0 || height == 0 || width > kMaxExtent || height > kMaxExtent ||
        ((width | height) & 1U) != 0U) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "DMA heap 分配要求偶数尺寸且不超过 8192");
    }
    HeapLayout layout;
    if (format == PixelFormat::afbcYuv420_10bit) {
        // 稀疏 16×16：存储尺寸对齐到块，跨度是 luma 等效字节跨度。
        layout.storageWidth = alignUp(width, 16U);
        layout.storageHeight = alignUp(height, 16U);
        layout.strideBytes = layout.storageWidth * 10U / 8U;
        const auto blocks =
            std::size_t(layout.storageWidth / 16U) * (layout.storageHeight / 16U);
        // 头部 16 字节/块并整体对齐到 64；主体 480 字节/块向上取到 128 的倍数。
        layout.sizeBytes =
            ((blocks * 16U + 63U) & ~std::size_t(63U)) + blocks * 512U;
        return layout;
    }
    std::uint32_t row = 0;
    switch (format) {
        case PixelFormat::rgba8: row = width * 4U; break;
        case PixelFormat::nv12: row = width; break;
        case PixelFormat::nv15: row = (width * 10U + 7U) / 8U; break;
        default:
            return makeError(domain::platform, ErrorCode::invalidArgument,
                             "未知的 DMA heap 像素格式");
    }
    layout.strideBytes = alignUp(row, kRowAlignment);
    layout.storageHeight = alignUp(height, kRowCountAlignment);
    layout.sizeBytes = std::size_t(layout.strideBytes) * layout.storageHeight;
    if (format != PixelFormat::rgba8) {
        // 半平面：色度平面是亮度平面的一半高。
        layout.sizeBytes = layout.sizeBytes * 3U / 2U;
    }
    return layout;
}

#if defined(__linux__)

bool heapAvailable(HeapKind kind) noexcept {
    const char* path = heapPath(kind);
    if (path == nullptr) return false;
    const int heap = ::open(path, O_RDONLY | O_CLOEXEC);
    if (heap < 0) return false;
    ::close(heap);
    return true;
}

Result<Image> allocateFromHeap(std::uint32_t width, std::uint32_t height,
                               PixelFormat format, HeapKind kind) {
    auto layout = describeHeapLayout(width, height, format);
    if (!layout) return std::move(layout).error();
    const char* path = heapPath(kind);
    if (path == nullptr) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "未知的 DMA heap");
    }
    const int heap = ::open(path, O_RDONLY | O_CLOEXEC);
    if (heap < 0) {
        return makeError(domain::platform, ErrorCode::ioError,
                         std::string("无法打开 DMA heap ") + path + "：" +
                             std::strerror(errno));
    }
    dma_heap_allocation_data request{};
    request.len = (layout.value().sizeBytes + kPageSize - 1U) & ~(kPageSize - 1U);
    request.fd_flags = O_RDWR | O_CLOEXEC;
    const int failed = ::ioctl(heap, DMA_HEAP_IOCTL_ALLOC, &request);
    const int allocationErrno = errno;
    ::close(heap);
    if (failed < 0) {
        return makeError(domain::platform, ErrorCode::ioError,
                         std::string("DMA heap 分配失败：") +
                             std::strerror(allocationErrno));
    }

    Image image;
    image.fd = static_cast<int>(request.fd);
    image.width = width;
    image.height = height;
    image.format = format;
    image.strideBytes = layout.value().strideBytes;
    image.storageHeight = layout.value().storageHeight;
    image.storageWidth = layout.value().storageWidth;
    image.sizeBytes = layout.value().sizeBytes;
    image.lease = std::shared_ptr<void>(new int(image.fd), [](void* owned) {
        int* fd = static_cast<int*>(owned);
        ::close(*fd);
        delete fd;
    });
    if (Status valid = image.validate(); !valid) {
        // 布局函数与 validate() 对不上，说明两边的规则漂了。宁可在这里失败，
        // 也不要把一个 EGL 会静默错解的描述交出去。
        return std::move(valid).error();
    }
    return image;
}

HeapMapping::~HeapMapping() {
    if (data_ != nullptr) ::munmap(data_, size_);
}

HeapMapping::HeapMapping(HeapMapping&& other) noexcept
    : data_(other.data_), size_(other.size_), fd_(other.fd_) {
    other.data_ = nullptr;
    other.size_ = 0;
    other.fd_ = -1;
}

HeapMapping& HeapMapping::operator=(HeapMapping&& other) noexcept {
    if (this != &other) {
        if (data_ != nullptr) ::munmap(data_, size_);
        data_ = other.data_;
        size_ = other.size_;
        fd_ = other.fd_;
        other.data_ = nullptr;
        other.size_ = 0;
        other.fd_ = -1;
    }
    return *this;
}

Result<HeapMapping> HeapMapping::map(const Image& image) {
    if (Status valid = image.validate(); !valid) return std::move(valid).error();
    const std::size_t length =
        (image.sizeBytes + kPageSize - 1U) & ~(kPageSize - 1U);
    void* address =
        ::mmap(nullptr, length, PROT_READ | PROT_WRITE, MAP_SHARED, image.fd, 0);
    if (address == MAP_FAILED) {
        return makeError(domain::platform, ErrorCode::ioError,
                         std::string("无法映射 DMA-BUF：") + std::strerror(errno));
    }
    HeapMapping mapping;
    mapping.data_ = static_cast<std::uint8_t*>(address);
    mapping.size_ = length;
    mapping.fd_ = image.fd;
    return mapping;
}

namespace {

Status syncMapping(int fd, std::uint64_t flags) {
    if (fd < 0) {
        return makeError(domain::platform, ErrorCode::notReady,
                         "映射尚未建立");
    }
    dma_buf_sync sync{};
    sync.flags = flags | DMA_BUF_SYNC_RW;
    if (::ioctl(fd, DMA_BUF_IOCTL_SYNC, &sync) < 0) {
        return makeError(domain::platform, ErrorCode::ioError,
                         std::string("DMA-BUF 同步失败：") + std::strerror(errno));
    }
    return success();
}

}  // namespace

Status HeapMapping::beginCpuAccess() {
    return syncMapping(fd_, DMA_BUF_SYNC_START);
}

Status HeapMapping::endCpuAccess() { return syncMapping(fd_, DMA_BUF_SYNC_END); }

#else

bool heapAvailable(HeapKind) noexcept { return false; }

Result<Image> allocateFromHeap(std::uint32_t width, std::uint32_t height,
                               PixelFormat format, HeapKind) {
    // 布局仍然要算：算错了要在这里就报出来，而不是等到搬上板子。
    if (auto layout = describeHeapLayout(width, height, format); !layout) {
        return std::move(layout).error();
    }
    return makeError(domain::platform, ErrorCode::unsupported,
                     "这个平台没有 DMA heap");
}

HeapMapping::~HeapMapping() = default;
HeapMapping::HeapMapping(HeapMapping&&) noexcept = default;
HeapMapping& HeapMapping::operator=(HeapMapping&&) noexcept = default;

Result<HeapMapping> HeapMapping::map(const Image&) {
    return makeError(domain::platform, ErrorCode::unsupported,
                     "这个平台没有 DMA-BUF 映射");
}

Status HeapMapping::beginCpuAccess() {
    return makeError(domain::platform, ErrorCode::unsupported,
                     "这个平台没有 DMA-BUF 映射");
}

Status HeapMapping::endCpuAccess() { return beginCpuAccess(); }

#endif

}  // namespace pano::interop::dmabuf
