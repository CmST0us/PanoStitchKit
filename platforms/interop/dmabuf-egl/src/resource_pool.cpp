#include "pano/interop/dmabuf/resource_pool.hpp"

#include <string>
#include <utility>

namespace pano::interop::dmabuf {
namespace {

// DMA-BUF 的面可以被任何一个导入它的设备读写，也可以被 CPU 映射（要发 SYNC）。
// 它**不是**渲染目标：那是导入方（GLES/Metal）给自己的纹理点的位，不是这块
// 内存的性质。
constexpr Access kDmaBufAccess = Access::deviceRead | Access::deviceWrite |
    Access::hostMappable | Access::deviceCopySource | Access::deviceCopyTarget |
    Access::exportable;

Result<PixelFormat> formatFor(const ImageDescriptor& descriptor) {
    if (descriptor.sample == SampleType::unorm8 &&
        (descriptor.channels == ChannelOrder::rgba ||
         descriptor.channels == ChannelOrder::bgra)) {
        // 堆只认 rgba8 这一种线性 32 位格式；BGRA 的面在这里以同样的字节数
        // 分配，通道顺序由导入方负责——与 GLES 域的处理一致。
        return PixelFormat::rgba8;
    }
    if (descriptor.sample == SampleType::unorm8 &&
        descriptor.channels == ChannelOrder::yuv420SemiPlanar) {
        return PixelFormat::nv12;
    }
    if (descriptor.sample == SampleType::unorm16 &&
        descriptor.channels == ChannelOrder::yuv420SemiPlanar) {
        // 10 bit 紧凑：MPP 的 nativeNv15 输出就是它。
        return PixelFormat::nv15;
    }
    return makeError(domain::platform, ErrorCode::unsupported,
                     "DMA-BUF 堆不分配这种格式")
        .with("descriptor", descriptor.describe());
}

}  // namespace

Result<std::shared_ptr<DmaBufResourcePool>> DmaBufResourcePool::create(
    HeapKind kind) {
    // **没有这个堆时如实拒绝。** 悄悄换一个堆会让一致性策略变掉，而那不会
    // 报错，只会偶尔读到旧缓存行。
    if (!heapAvailable(kind)) {
        return makeError(domain::platform, ErrorCode::unsupported,
                         "这台机器上没有这个 dma_heap");
    }
    return std::shared_ptr<DmaBufResourcePool>{new DmaBufResourcePool{kind}};
}

Result<WritableLease> DmaBufResourcePool::acquireImage(
    const ImageDescriptor& descriptor) {
    std::lock_guard lock(mutex_);
    if (!alive_) {
        return makeError(domain::platform, ErrorCode::deviceLost,
                         "DMA-BUF 资源池已标记为丢失，不再分配");
    }
    if (!descriptor.valid()) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "图像描述非法，不能分配");
    }
    auto format = formatFor(descriptor);
    if (!format) return std::move(format).error();

    // 只复用**尺寸与格式都完全一致**的空闲块。堆布局把行跨度对齐到 64 字节，
    // 所以"字节数相同"完全可能对应不同的宽度——按字节数复用会让采样坐标错。
    for (auto& entry : blocks_) {
        Block& block = entry.second;
        if (block.inUse) continue;
        if (block.width != descriptor.width ||
            block.height != descriptor.height ||
            block.format != format.value()) {
            continue;
        }
        block.inUse = true;
        ++block.generation;
        ++reuseCount_;
        ResourceDescriptor resource;
        resource.domain = kDmaBufDomain;
        resource.allocation = AllocationID{entry.first};
        resource.generation = block.generation;
        resource.sizeInBytes = block.image.sizeBytes;
        resource.access = kDmaBufAccess;
        return WritableLease{resource, shared_from_this()};
    }

    auto image = allocateFromHeap(descriptor.width, descriptor.height,
                                  format.value(), kind_);
    if (!image) return std::move(image).error();

    const std::uint64_t id = nextAllocation_++;
    Block block;
    block.width = descriptor.width;
    block.height = descriptor.height;
    block.format = format.value();
    block.generation = 1;
    block.inUse = true;
    block.image = std::move(image).value();
    const std::size_t bytes = block.image.sizeBytes;
    blocks_.emplace(id, std::move(block));

    ResourceDescriptor resource;
    resource.domain = kDmaBufDomain;
    resource.allocation = AllocationID{id};
    resource.generation = 1;
    resource.sizeInBytes = bytes;
    resource.access = kDmaBufAccess;
    return WritableLease{resource, shared_from_this()};
}

const DmaBufResourcePool::Block* DmaBufResourcePool::find(
    const ResourceDescriptor& resource) const {
    // AllocationID 只在域内唯一——四个池都从 1 开始发号。
    if (resource.domain != kDmaBufDomain) return nullptr;
    const auto found = blocks_.find(resource.allocation.value());
    if (found == blocks_.end() || !found->second.inUse) return nullptr;
    if (found->second.generation != resource.generation) return nullptr;
    return &found->second;
}

Result<Image> DmaBufResourcePool::imageFor(
    const ResourceDescriptor& resource) const {
    std::lock_guard lock(mutex_);
    const Block* block = find(resource);
    if (block == nullptr) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "DMA-BUF 池里没有这块分配（或代次已过期）");
    }
    return block->image;
}

void DmaBufResourcePool::onLeaseReleased(
    const ResourceDescriptor& descriptor) noexcept {
    std::lock_guard lock(mutex_);
    const auto found = blocks_.find(descriptor.allocation.value());
    if (found == blocks_.end()) return;
    found->second.inUse = false;
}

bool DmaBufResourcePool::alive() const noexcept { std::lock_guard lock(mutex_); return alive_; }
void DmaBufResourcePool::markLost() noexcept { std::lock_guard lock(mutex_); alive_ = false; }

std::size_t DmaBufResourcePool::liveAllocationCount() const noexcept {
    std::lock_guard lock(mutex_);
    std::size_t count = 0;
    for (const auto& entry : blocks_) {
        if (entry.second.inUse) ++count;
    }
    return count;
}

std::size_t DmaBufResourcePool::freeBlockCount() const noexcept {
    std::lock_guard lock(mutex_);
    std::size_t count = 0;
    for (const auto& entry : blocks_) {
        if (!entry.second.inUse) ++count;
    }
    return count;
}

std::uint64_t DmaBufResourcePool::reuseCount() const noexcept {
    std::lock_guard lock(mutex_);
    return reuseCount_;
}

std::uint64_t DmaBufResourcePool::liveBytes() const noexcept {
    std::lock_guard lock(mutex_);
    std::uint64_t total = 0;
    for (const auto& entry : blocks_) {
        if (entry.second.inUse) total += entry.second.image.sizeBytes;
    }
    return total;
}

}  // namespace pano::interop::dmabuf
