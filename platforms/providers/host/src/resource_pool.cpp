#include "pano/platforms/host/resource_pool.hpp"

#include <string>

#include <algorithm>
#include <utility>

#include "pano/platforms/host/image_view.hpp"

namespace pano::platforms::host {
namespace {

// 主机内存能做的事。它**没有** renderTarget：主机不是渲染目标，
// 把这一位也点上会让计划编译误以为可以直接往这里画。
constexpr Access kHostAccess = Access::deviceRead | Access::deviceWrite |
                               Access::hostMappable |
                               Access::deviceCopySource |
                               Access::deviceCopyTarget | Access::exportable;

}  // namespace

std::shared_ptr<HostResourcePool> HostResourcePool::create() {
    // 私有构造 + make_shared 不兼容，所以用一个局部的放行类型。
    struct Enabler : HostResourcePool {};
    return std::shared_ptr<HostResourcePool>(new Enabler{});
}

Result<ResourceDescriptor> HostResourcePool::acquire(std::uint64_t byteSize,
                                                     std::size_t rowStride,
                                                     Access access) {
    std::lock_guard<std::mutex> guard(mutex_);
    if (!alive_) {
        return makeError(domain::platform, ErrorCode::deviceLost,
                         "主机资源池已标记为丢失，不再分配");
    }
    if (byteSize == 0) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "分配大小不能为零");
    }
    // 只复用**字节数与行跨度都完全相同**的空闲块，见头文件。
    for (auto& [id, block] : blocks_) {
        if (block.inUse) continue;
        if (block.bytes.size() != byteSize || block.rowStride != rowStride) {
            continue;
        }
        block.inUse = true;
        // **复用时清掉平面布局。** 复用的判据只看字节数与行跨度，所以一块
        // 原先装 P010 的内存完全可能被一张交错图复用走。不清的话新持有者会
        // 看到一个不存在的第二平面——`planeCount()` 报 2，`plane(1)` 给出
        // 一段属于自己却被当成色度的字节。那不会报错。
        block.secondPlaneOffset = 0;
        block.secondPlaneRowStride = 0;
        block.secondPlaneHeight = 0;
        // **复用必须推进 generation**：旧租约的 matches() 因此变成 false。
        ++block.generation;
        ++reuseCount_;
        ResourceDescriptor descriptor;
        descriptor.domain = domains::host;
        descriptor.allocation = AllocationID{id};
        descriptor.generation = block.generation;
        descriptor.sizeInBytes = byteSize;
        descriptor.access = access;
        return descriptor;
    }

    const std::uint64_t id = nextAllocation_++;
    Block block;
    block.bytes.assign(static_cast<std::size_t>(byteSize), 0U);
    block.rowStride = rowStride;
    block.generation = 1;
    block.inUse = true;
    blocks_.emplace(id, std::move(block));

    ResourceDescriptor descriptor;
    descriptor.domain = domains::host;
    descriptor.allocation = AllocationID{id};
    descriptor.generation = 1;
    descriptor.sizeInBytes = byteSize;
    descriptor.access = access;
    return descriptor;
}

Result<std::uint64_t> HostResourcePool::imageByteSize(
    const ImageDescriptor& descriptor) {
    if (!descriptor.valid()) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "图像描述非法，不能算尺寸");
    }
    if (descriptor.channels == ChannelOrder::yuv420SemiPlanar) {
        if (descriptor.sample != SampleType::unorm16 &&
            descriptor.sample != SampleType::unorm8) {
            return makeError(domain::platform, ErrorCode::unsupported,
                             "半平面只支持 8 位与 16 位样本");
        }
        if (descriptor.height % 2U != 0U) {
            return makeError(domain::platform, ErrorCode::invalidArgument,
                             "4:2:0 半平面的高度必须是偶数");
        }
        const std::size_t sampleBytes =
            descriptor.sample == SampleType::unorm16 ? 2U : 1U;
        const std::size_t lumaStride =
            static_cast<std::size_t>(descriptor.width) * sampleBytes;
        // 色度一行是 W/2 个样本对，即与亮度同宽的字节数。
        return static_cast<std::uint64_t>(lumaStride) * descriptor.height +
            static_cast<std::uint64_t>(lumaStride) * (descriptor.height / 2U);
    }
    const std::size_t perPixel =
        pano::bytesPerPixel(descriptor.sample, descriptor.channels);
    if (perPixel == 0) {
        return makeError(domain::platform, ErrorCode::unsupported,
                         "主机池只分配交错排列的格式");
    }
    return static_cast<std::uint64_t>(descriptor.width) * perPixel *
        descriptor.height;
}

Result<WritableLease> HostResourcePool::acquireImage(
    const ImageDescriptor& descriptor) {
    if (!descriptor.valid()) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "图像描述非法，不能分配");
    }
    // 4:2:0 半平面：亮度 W×H、色度 W×(H/2)（两个分量交错），两段连续存储。
    if (descriptor.channels == ChannelOrder::yuv420SemiPlanar) {
        if (descriptor.sample != SampleType::unorm16 &&
            descriptor.sample != SampleType::unorm8) {
            return makeError(domain::platform, ErrorCode::unsupported,
                             "半平面只支持 8 位与 16 位样本");
        }
        // **高度必须是偶数。** 色度平面是半高，奇数高度没有唯一的取整方式，
        // 而各处取整不一致的后果是最后一行错位——那不会报错。
        if (descriptor.height % 2U != 0U) {
            return makeError(domain::platform, ErrorCode::invalidArgument,
                             "4:2:0 半平面的高度必须是偶数");
        }
        const std::size_t sampleBytes =
            descriptor.sample == SampleType::unorm16 ? 2U : 1U;
        const std::size_t lumaStride =
            static_cast<std::size_t>(descriptor.width) * sampleBytes;
        // 色度一行是 W/2 个样本对，即与亮度同宽的字节数。
        const std::size_t chromaStride = lumaStride;
        const std::uint32_t chromaHeight = descriptor.height / 2U;
        const std::size_t lumaBytes = lumaStride * descriptor.height;
        PlaneLayout second;
        second.offset = lumaBytes;
        second.rowStride = chromaStride;
        second.height = chromaHeight;
        const auto byteSize =
            static_cast<std::uint64_t>(lumaBytes + chromaStride * chromaHeight);
        auto resource = acquirePlanar(byteSize, lumaStride, second, kHostAccess);
        if (!resource) return std::move(resource).error();
        return WritableLease{resource.value(), shared_from_this()};
    }
    const std::size_t perPixel =
        pano::bytesPerPixel(descriptor.sample, descriptor.channels);
    if (perPixel == 0) {
        return makeError(domain::platform, ErrorCode::unsupported,
                         "主机池只分配交错排列的格式");
    }
    const std::size_t rowStride =
        static_cast<std::size_t>(descriptor.width) * perPixel;
    const auto byteSize =
        static_cast<std::uint64_t>(rowStride) * descriptor.height;
    auto resource = acquire(byteSize, rowStride, kHostAccess);
    if (!resource) return std::move(resource).error();
    return WritableLease{resource.value(), shared_from_this()};
}

Result<WritableLease> HostResourcePool::acquireBuffer(
    const BufferDescriptor& descriptor) {
    if (!descriptor.valid()) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "缓冲描述非法，不能分配");
    }
    // 缓冲没有行的概念，用 0 作为"无行跨度"，它同时参与复用匹配——
    // 这样一块缓冲不会被当成同尺寸图像的空闲块复用过去。
    auto resource = acquire(descriptor.byteSize, 0U, kHostAccess);
    if (!resource) return std::move(resource).error();
    return WritableLease{resource.value(), shared_from_this()};
}

Result<ResourceDescriptor> HostResourcePool::acquirePlanar(
    std::uint64_t byteSize, std::size_t rowStride, const PlaneLayout& second,
    Access access) {
    auto resource = acquire(byteSize, rowStride, access);
    if (!resource) return resource;
    std::lock_guard<std::mutex> guard(mutex_);
    const auto found = blocks_.find(resource.value().allocation.value());
    if (found == blocks_.end()) {
        return makeError(domain::platform, ErrorCode::internalError,
                         "刚分配的块找不到了");
    }
    found->second.secondPlaneOffset = second.offset;
    found->second.secondPlaneRowStride = second.rowStride;
    found->second.secondPlaneHeight = second.height;
    return resource;
}

Result<HostResourcePool::PlaneLayout> HostResourcePool::secondPlaneFor(
    const ResourceDescriptor& resource) const {
    if (Status ok = requireOwnDomain(resource); !ok) {
        return std::move(ok).error();
    }
    std::lock_guard<std::mutex> guard(mutex_);
    const auto found = blocks_.find(resource.allocation.value());
    if (found == blocks_.end() || !found->second.inUse) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "主机池里没有这个分配");
    }
    if (found->second.generation != resource.generation) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "这个租约的代次已经过期");
    }
    PlaneLayout layout;
    layout.offset = found->second.secondPlaneOffset;
    layout.rowStride = found->second.secondPlaneRowStride;
    layout.height = found->second.secondPlaneHeight;
    return layout;
}

Result<std::span<std::uint8_t>> HostResourcePool::bytesFor(
    const ResourceDescriptor& resource) {
    if (Status ok = requireOwnDomain(resource); !ok) {
        return std::move(ok).error();
    }
    std::lock_guard<std::mutex> guard(mutex_);
    const auto found = blocks_.find(resource.allocation.value());
    if (found == blocks_.end() || !found->second.inUse) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "主机池里没有这个分配");
    }
    // **代次必须对上。** 对不上说明这块已经被回收并重新分配，旧持有者读到的
    // 会是别人的内容。
    if (found->second.generation != resource.generation) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "租约的代次与当前分配不符：这块已经被复用");
    }
    return std::span<std::uint8_t>{found->second.bytes};
}

Result<std::span<const std::uint8_t>> HostResourcePool::bytesFor(
    const ResourceDescriptor& resource) const {
    if (Status ok = requireOwnDomain(resource); !ok) {
        return std::move(ok).error();
    }
    std::lock_guard<std::mutex> guard(mutex_);
    const auto found = blocks_.find(resource.allocation.value());
    if (found == blocks_.end() || !found->second.inUse) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "主机池里没有这个分配");
    }
    if (found->second.generation != resource.generation) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "租约的代次与当前分配不符：这块已经被复用");
    }
    return std::span<const std::uint8_t>{found->second.bytes};
}

// 别的域的描述符必须被拒绝。
//
// **`AllocationID` 只在域内唯一。** 两个池都从 1 开始发号，所以一个 Metal
// 域的 allocation 1 拿到这里来查会**命中主机池的 block 1**——代次也可能恰好
// 相同。那不会报错，会读到完全无关的另一块内存。
Status HostResourcePool::requireOwnDomain(const ResourceDescriptor& resource) {
    if (resource.domain != domains::host) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "这个描述符不属于主机域")
            .with("domain", std::string{resource.domain.name()});
    }
    return success();
}

Result<std::size_t> HostResourcePool::rowStrideFor(
    const ResourceDescriptor& resource) const {
    if (Status ok = requireOwnDomain(resource); !ok) {
        return std::move(ok).error();
    }
    std::lock_guard<std::mutex> guard(mutex_);
    const auto found = blocks_.find(resource.allocation.value());
    if (found == blocks_.end() || !found->second.inUse ||
        found->second.generation != resource.generation) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "主机池里没有这个分配，或代次不符");
    }
    return found->second.rowStride;
}

void HostResourcePool::onLeaseReleased(
    const ResourceDescriptor& descriptor) noexcept {
    std::lock_guard<std::mutex> guard(mutex_);
    const auto found = blocks_.find(descriptor.allocation.value());
    if (found == blocks_.end()) return;
    // **这里不用再判 alive_。** `ResourceLease::State::~State()` 已经在
    // `owner->alive()` 为假时根本不调用本函数（见 contracts/src/resource.cpp），
    // 所以"丢失后不回池"由契约保证。在这里再写一遍是不可达的死代码，而且会让
    // 下一个 provider 以为自己也得抄一遍。
    found->second.inUse = false;
}

bool HostResourcePool::alive() const noexcept {
    std::lock_guard<std::mutex> guard(mutex_);
    return alive_;
}

void HostResourcePool::markLost() noexcept {
    std::lock_guard<std::mutex> guard(mutex_);
    alive_ = false;
}

std::uint64_t HostResourcePool::liveBytes() const noexcept {
    std::lock_guard<std::mutex> guard(mutex_);
    std::uint64_t total = 0;
    for (const auto& entry : blocks_) {
        if (entry.second.inUse) total += entry.second.bytes.size();
    }
    return total;
}

std::size_t HostResourcePool::liveAllocationCount() const noexcept {
    std::lock_guard<std::mutex> guard(mutex_);
    return static_cast<std::size_t>(std::count_if(
        blocks_.begin(), blocks_.end(),
        [](const auto& entry) { return entry.second.inUse; }));
}

std::size_t HostResourcePool::freeBlockCount() const noexcept {
    std::lock_guard<std::mutex> guard(mutex_);
    return static_cast<std::size_t>(std::count_if(
        blocks_.begin(), blocks_.end(),
        [](const auto& entry) { return !entry.second.inUse; }));
}

std::uint64_t HostResourcePool::reuseCount() const noexcept {
    std::lock_guard<std::mutex> guard(mutex_);
    return reuseCount_;
}

}  // namespace pano::platforms::host
