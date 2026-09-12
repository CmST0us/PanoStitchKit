#include "pano/interop/dmabuf/adopted.hpp"

#include <utility>

#include "pano/interop/dmabuf/resource_pool.hpp"

namespace pano::interop::dmabuf {
namespace {

// AFBC 的 DRM format modifier。见 `image.hpp` 的抬头：填错会被驱动拒绝。
constexpr std::uint64_t kAfbcModifier = 0x0800000000000041ULL;
// 这个 adapter 的标识。token 的相等判断把 producer 也比进去，所以它必须稳定。
constexpr const char* kProducer = "interop.dmabuf";

}  // namespace

Result<ImageDescriptor> describeImage(const Image& image) {
    if (Status ok = image.validate(); !ok) return std::move(ok).error();
    ImageDescriptor descriptor;
    descriptor.width = image.width;
    descriptor.height = image.height;
    descriptor.validRegion = Rect{0, 0, image.width, image.height};
    switch (image.format) {
        case PixelFormat::rgba8:
            descriptor.sample = SampleType::unorm8;
            descriptor.channels = ChannelOrder::rgba;
            descriptor.bitsPerSample = 8;
            descriptor.hasAlpha = true;
            return descriptor;
        case PixelFormat::nv12:
            descriptor.sample = SampleType::unorm8;
            descriptor.channels = ChannelOrder::yuv420SemiPlanar;
            descriptor.bitsPerSample = 8;
            break;
        case PixelFormat::nv15:
        case PixelFormat::afbcYuv420_10bit:
            descriptor.sample = SampleType::unorm16;
            descriptor.channels = ChannelOrder::yuv420SemiPlanar;
            // **10，不是 16。** 位深是数据的性质；`unorm16` 只是承载它的样本类型。
            // 写 16 会让下游以为低 6 位也有信息。
            descriptor.bitsPerSample = 10;
            break;
    }
    // 解码器出来的 YUV 是 BT.709 limited——`dmabuf_import.hpp` 的抬头写着这是
    // 产品的约定而不是可调项。**显式写出来**：留 unspecified 会让下游各自猜。
    descriptor.color.primaries = ColorSpec::Primaries::bt709;
    descriptor.color.transfer = ColorSpec::Transfer::bt709;
    descriptor.color.matrix = ColorSpec::Matrix::bt709;
    descriptor.color.range = ColorSpec::Range::limited;
    return descriptor;
}

NativeLayoutToken layoutTokenFor(const Image& image) {
    if (image.format != PixelFormat::afbcYuv420_10bit) {
        // 线性：默认构造的 token 就是 linear，任何拿到映射的一方都能按 stride 解释。
        return NativeLayoutToken{};
    }
    return NativeLayoutToken{kProducer, kAfbcModifier};
}

bool hostMappable(const Image& image) noexcept {
    // AFBC 不行：按线性解读那块内存得到的是一张错位的图。这一位不是"方便与否"，
    // 是"读出来对不对"。
    return image.format != PixelFormat::afbcYuv420_10bit;
}

std::shared_ptr<AdoptedDmaBufTable> AdoptedDmaBufTable::create() {
    struct Enabler : AdoptedDmaBufTable {};
    return std::shared_ptr<AdoptedDmaBufTable>(new Enabler{});
}

Result<WritableLease> AdoptedDmaBufTable::adopt(Image image) {
    if (Status ok = image.validate(); !ok) return std::move(ok).error();
    if (image.lease == nullptr) {
        // 没有 lease 就没人保证那块内存活着。收养一块随时可能被回收的缓冲，
        // 后果是某几帧读到别人的内容——不报错。
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "收养的 DMA-BUF 必须带着让它存活的 lease");
    }
    auto descriptor = describeImage(image);
    if (!descriptor) return std::move(descriptor).error();

    std::lock_guard<std::mutex> guard(mutex_);
    if (!alive_) {
        return makeError(domain::platform, ErrorCode::deviceLost,
                         "收养表已标记为丢失，不再收养");
    }
    const std::uint64_t id = nextAllocation_++;
    ResourceDescriptor resource;
    resource.domain = kDmaBufDomain;
    resource.allocation = AllocationID{id};
    resource.generation = 1;
    resource.sizeInBytes = image.sizeBytes;
    // **每次收养一个新号，不复用。** 池复用同一个 AllocationID 并推进 generation，
    // 因为那块存储确实是同一块；收养的每一帧是解码器**另外**一块缓冲，给它旧号
    // 会让按分配身份缓存的导入（`DmaBufImportCache`）交出上一帧的纹理。
    resource.access = Access::deviceRead | Access::deviceCopySource |
        Access::exportable;
    if (hostMappable(image)) {
        resource.access |= Access::hostMappable;
    }
    resource.layout = layoutTokenFor(image);

    Entry entry;
    entry.generation = 1;
    entry.inUse = true;
    entry.image = std::move(image);
    entries_.emplace(id, std::move(entry));
    ++adoptions_;
    return WritableLease{resource, shared_from_this()};
}

Result<Image> AdoptedDmaBufTable::imageFor(
    const ResourceDescriptor& resource) const {
    // AllocationID 只在域内唯一，所以域不对就一定不是这里的。
    if (resource.domain != kDmaBufDomain) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "这个描述符不在 DMA-BUF 域上");
    }
    std::lock_guard<std::mutex> guard(mutex_);
    const auto found = entries_.find(resource.allocation.value());
    if (found == entries_.end() || !found->second.inUse ||
        found->second.generation != resource.generation) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "收养表里没有这块缓冲（或代次已过期）");
    }
    return found->second.image;
}

void AdoptedDmaBufTable::onLeaseReleased(
    const ResourceDescriptor& descriptor) noexcept {
    std::lock_guard<std::mutex> guard(mutex_);
    // **整条登记删掉**，不是标记空闲：这块缓冲不是我们的，松手就该让
    // `Image::lease` 去决定它什么时候真的被释放。留着它等于把解码器的缓冲
    // 钉住不放。
    entries_.erase(descriptor.allocation.value());
}

bool AdoptedDmaBufTable::alive() const noexcept {
    std::lock_guard<std::mutex> guard(mutex_);
    return alive_;
}

void AdoptedDmaBufTable::markLost() noexcept {
    std::lock_guard<std::mutex> guard(mutex_);
    alive_ = false;
}

std::size_t AdoptedDmaBufTable::liveCount() const noexcept {
    std::lock_guard<std::mutex> guard(mutex_);
    return entries_.size();
}

std::uint64_t AdoptedDmaBufTable::adoptionCount() const noexcept {
    std::lock_guard<std::mutex> guard(mutex_);
    return adoptions_;
}

}  // namespace pano::interop::dmabuf
