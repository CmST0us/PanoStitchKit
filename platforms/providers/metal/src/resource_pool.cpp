#include "pano/platforms/metal/resource_pool.hpp"

#include <utility>

namespace pano::platforms::metal {
namespace {

// 纹理可以是渲染目标——这与主机域不同，那边连这一位都不该点。
constexpr Access kTextureAccess = Access::deviceRead | Access::deviceWrite |
    Access::renderTarget | Access::deviceCopySource | Access::deviceCopyTarget;
// shared 缓冲有 contents，所以它**可以**声明可映射；纹理不行，见头文件。
constexpr Access kBufferAccess = Access::deviceRead | Access::deviceWrite |
    Access::hostMappable | Access::deviceCopySource | Access::deviceCopyTarget;

// MTLPixelFormat 的稳定数值。只列这个 provider 真的会分配的几种。
constexpr std::size_t kPixelFormatR8Unorm = 10U;
constexpr std::size_t kPixelFormatRgba16Float = 115U;
constexpr std::size_t kPixelFormatRgba8Unorm = 70U;
constexpr std::size_t kPixelFormatRgba8UnormSrgb = 71U;
constexpr std::size_t kPixelFormatBgra8Unorm = 80U;
constexpr std::size_t kPixelFormatBgra8UnormSrgb = 81U;
constexpr std::size_t kPixelFormatRg32Float = 105U;

Result<std::size_t> pixelFormatFor(const ImageDescriptor& descriptor) {
    if (descriptor.sample == SampleType::unorm8 &&
        descriptor.channels == ChannelOrder::r) {
        return kPixelFormatR8Unorm;
    }
    if (descriptor.sample == SampleType::float16 &&
        descriptor.channels == ChannelOrder::rgba) {
        return kPixelFormatRgba16Float;
    }
    if (descriptor.sample == SampleType::unorm8 &&
        (descriptor.channels == ChannelOrder::rgba ||
         descriptor.channels == ChannelOrder::bgra)) {
        // **transfer 决定要不要 sRGB 变体。** 采样时的 EOTF 由硬件做，
        // 选错格式不会报错，只会让整条过渡带的亮度偏掉。
        const bool srgb =
            descriptor.color.transfer == ColorSpec::Transfer::sRgb;
        if (descriptor.channels == ChannelOrder::rgba) {
            return srgb ? kPixelFormatRgba8UnormSrgb : kPixelFormatRgba8Unorm;
        }
        return srgb ? kPixelFormatBgra8UnormSrgb : kPixelFormatBgra8Unorm;
    }
    if (descriptor.sample == SampleType::float32 &&
        descriptor.channels == ChannelOrder::rg) {
        return kPixelFormatRg32Float;
    }
    // RGBA32Float。逐列补偿的因子表用它：三个分量装 Y/Cr/Cb，第四个通道空着。
    //
    // **两通道与四通道要分开列**：因子表是四通道、alpha 表是两通道，用错格式
    // 不会报错——采样时多出来的通道读到 0，表现为某一路补偿整体失效
    // （`cylinder.cpp` 的 `uploadFactorRow` 就写着这一条）。
    if (descriptor.sample == SampleType::float32 &&
        descriptor.channels == ChannelOrder::rgba) {
        return kPixelFormatRgba32Float;
    }
    // 不认识的格式如实拒绝。**不要**退到某个"差不多"的像素格式——
    // 那会让颜色悄悄错掉而没有任何地方报错。
    return makeError(domain::platform, ErrorCode::unsupported,
                     "Metal 池不分配这种像素格式")
        .with("descriptor", descriptor.describe());
}

std::uint64_t bytesFor(const ImageDescriptor& descriptor) {
    const std::uint64_t channels =
        descriptor.channels == ChannelOrder::r          ? 1U
        : descriptor.channels == ChannelOrder::rg       ? 2U
        : descriptor.channels == ChannelOrder::rgb      ? 3U
                                                        : 4U;
    const std::uint64_t bits =
        descriptor.bitsPerSample == 0 ? 8U : descriptor.bitsPerSample;
    return static_cast<std::uint64_t>(descriptor.width) * descriptor.height *
        channels * (bits / 8U);
}

}  // namespace

Result<std::shared_ptr<MetalResourcePool>> MetalResourcePool::create(
    MetalContext& context) {
    if (context.state() != ContextState::ready) {
        return makeError(domain::platform, ErrorCode::notReady,
                         "Metal 上下文尚未就绪，不能建资源池");
    }
    return std::shared_ptr<MetalResourcePool>{
        new MetalResourcePool{context.runtime(), context.device()}};
}

MetalResourcePool::~MetalResourcePool() {
    std::lock_guard<std::mutex> guard(mutex_);
    for (auto& entry : blocks_) {
        if (entry.second.object != nullptr) {
            runtime_->send<void>(entry.second.object, "release");
        }
    }
    blocks_.clear();
}

Result<ResourceDescriptor> MetalResourcePool::acquireTexture(
    const TextureDescriptor& texture, std::uint64_t byteSize, Access access) {
    std::lock_guard<std::mutex> guard(mutex_);
    if (!alive_) {
        return makeError(domain::platform, ErrorCode::deviceLost,
                         "Metal 资源池已标记为丢失，不再分配");
    }
    // 只复用**描述完全一致**的空闲纹理。更大的纹理不能当小纹理用——
    // 采样坐标会错。这与 `MetalResourceCache` 的规则一致，理由也一致。
    for (auto& entry : blocks_) {
        Block& block = entry.second;
        if (block.inUse || !block.isTexture) continue;
        if (!(block.texture == texture)) continue;
        block.inUse = true;
        // 复用推进代次：旧租约的 matches() 因此为假。没有它，一个被回收
        // 并重新分配的 allocation 会让旧持有者读到别人的内容而不报错。
        ++block.generation;
        ++reuseCount_;
        ResourceDescriptor resource;
        resource.domain = kMetalDomain;
        resource.allocation = AllocationID{entry.first};
        resource.generation = block.generation;
        resource.sizeInBytes = block.byteSize;
        resource.access = access;
        return resource;
    }

    void* descriptorClass = runtime_->objectClass("MTLTextureDescriptor");
    if (descriptorClass == nullptr) {
        return makeError(domain::platform, ErrorCode::notReady,
                         "取不到 MTLTextureDescriptor 类");
    }
    void* handle = runtime_->send<void*>(
        descriptorClass, "texture2DDescriptorWithPixelFormat:width:height:mipmapped:",
        texture.pixelFormat, texture.width, texture.height,
        static_cast<signed char>(0));
    if (handle == nullptr) {
        return makeError(domain::platform, ErrorCode::internalError,
                         "构造 MTLTextureDescriptor 失败");
    }
    runtime_->send<void>(handle, "setUsage:", texture.usage);
    runtime_->send<void>(handle, "setStorageMode:", texture.storageMode);
    void* object = runtime_->send<void*>(device_, "newTextureWithDescriptor:",
                                         handle);
    if (object == nullptr) {
        return makeError(domain::platform, ErrorCode::insufficientMemory,
                         "创建 MTLTexture 失败");
    }

    const std::uint64_t id = nextAllocation_++;
    Block block;
    block.object = object;
    block.isTexture = true;
    block.texture = texture;
    block.byteSize = byteSize;
    block.generation = 1;
    block.inUse = true;
    blocks_.emplace(id, block);

    ResourceDescriptor resource;
    resource.domain = kMetalDomain;
    resource.allocation = AllocationID{id};
    resource.generation = 1;
    resource.sizeInBytes = byteSize;
    resource.access = access;
    return resource;
}

Result<ResourceDescriptor> MetalResourcePool::acquireBufferBlock(
    std::uint64_t byteSize, Access access) {
    std::lock_guard<std::mutex> guard(mutex_);
    if (!alive_) {
        return makeError(domain::platform, ErrorCode::deviceLost,
                         "Metal 资源池已标记为丢失，不再分配");
    }
    // 缓冲**也按字节数精确匹配**复用。`MetalResourceCache` 那边"够大就用"是
    // 因为它按槽位复用同一个用途的缓冲；这里发的是租约，租约的 sizeInBytes
    // 必须与实际分配一致，否则越界检查会以为自己有更多空间。
    for (auto& entry : blocks_) {
        Block& block = entry.second;
        if (block.inUse || block.isTexture) continue;
        if (block.byteSize != byteSize) continue;
        block.inUse = true;
        ++block.generation;
        ++reuseCount_;
        ResourceDescriptor resource;
        resource.domain = kMetalDomain;
        resource.allocation = AllocationID{entry.first};
        resource.generation = block.generation;
        resource.sizeInBytes = byteSize;
        resource.access = access;
        return resource;
    }

    void* object = runtime_->send<void*>(
        device_, "newBufferWithLength:options:", static_cast<std::size_t>(byteSize),
        kStorageModeShared);
    if (object == nullptr) {
        return makeError(domain::platform, ErrorCode::insufficientMemory,
                         "创建 MTLBuffer 失败");
    }
    const std::uint64_t id = nextAllocation_++;
    Block block;
    block.object = object;
    block.isTexture = false;
    block.byteSize = byteSize;
    block.generation = 1;
    block.inUse = true;
    blocks_.emplace(id, block);

    ResourceDescriptor resource;
    resource.domain = kMetalDomain;
    resource.allocation = AllocationID{id};
    resource.generation = 1;
    resource.sizeInBytes = byteSize;
    resource.access = access;
    return resource;
}

Result<WritableLease> MetalResourcePool::acquireImage(
    const ImageDescriptor& descriptor) {
    if (!descriptor.valid()) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "图像描述非法，不能分配");
    }
    auto format = pixelFormatFor(descriptor);
    if (!format) return std::move(format).error();

    TextureDescriptor texture;
    texture.width = descriptor.width;
    texture.height = descriptor.height;
    texture.pixelFormat = format.value();
    texture.usage = kTextureUsageShaderRead | kTextureUsageShaderWrite |
        kTextureUsageRenderTarget;
    texture.storageMode = kStorageModeShared;

    auto resource = acquireTexture(texture, bytesFor(descriptor),
                                   kTextureAccess);
    if (!resource) return std::move(resource).error();
    return WritableLease{resource.value(), shared_from_this()};
}

Result<WritableLease> MetalResourcePool::acquireBuffer(
    const BufferDescriptor& descriptor) {
    if (!descriptor.valid()) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "缓冲描述非法，不能分配");
    }
    auto resource = acquireBufferBlock(descriptor.byteSize, kBufferAccess);
    if (!resource) return std::move(resource).error();
    return WritableLease{resource.value(), shared_from_this()};
}

const MetalResourcePool::Block* MetalResourcePool::find(
    const ResourceDescriptor& resource) const {
    // **`AllocationID` 只在域内唯一。** 两个池都从 1 开始发号，所以一个主机域
    // 的 allocation 1 拿到这里来查会命中本池的 block 1，代次也可能恰好相同。
    // 那不会报错，会返回一个完全无关的原生对象。
    if (resource.domain != kMetalDomain) return nullptr;
    const auto found = blocks_.find(resource.allocation.value());
    if (found == blocks_.end() || !found->second.inUse) return nullptr;
    // 代次不符说明这块已经被复用给了别人。返回它就是让旧持有者读到别人的
    // 内容——**这正是代次机制存在的全部理由**。
    if (found->second.generation != resource.generation) return nullptr;
    return &found->second;
}

Result<void*> MetalResourcePool::textureFor(
    const ResourceDescriptor& resource) const {
    std::lock_guard<std::mutex> guard(mutex_);
    const Block* block = find(resource);
    if (block == nullptr || !block->isTexture) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "Metal 池里没有这张纹理（或代次已过期）");
    }
    return block->object;
}

Result<void*> MetalResourcePool::bufferFor(
    const ResourceDescriptor& resource) const {
    std::lock_guard<std::mutex> guard(mutex_);
    const Block* block = find(resource);
    if (block == nullptr || block->isTexture) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "Metal 池里没有这块缓冲（或代次已过期）");
    }
    return block->object;
}

Result<std::uint8_t*> MetalResourcePool::bufferContents(
    const ResourceDescriptor& resource) const {
    auto object = bufferFor(resource);
    if (!object) return std::move(object).error();
    void* contents = runtime_->send<void*>(object.value(), "contents");
    if (contents == nullptr) {
        return makeError(domain::platform, ErrorCode::unsupported,
                         "这块缓冲没有可寻址的 contents");
    }
    return static_cast<std::uint8_t*>(contents);
}

void MetalResourcePool::onLeaseReleased(
    const ResourceDescriptor& descriptor) noexcept {
    std::lock_guard<std::mutex> guard(mutex_);
    const auto found = blocks_.find(descriptor.allocation.value());
    if (found == blocks_.end()) return;
    // 设备丢失后的隔离由 `ResourceLease::State::~State()` 的 alive() 守卫
    // 负责，这里不重复一遍——重复的那一份会是死代码。
    found->second.inUse = false;
}

bool MetalResourcePool::alive() const noexcept {
    std::lock_guard<std::mutex> guard(mutex_);
    return alive_;
}

void MetalResourcePool::markLost() noexcept {
    std::lock_guard<std::mutex> guard(mutex_);
    alive_ = false;
}

std::size_t MetalResourcePool::liveAllocationCount() const noexcept {
    std::lock_guard<std::mutex> guard(mutex_);
    std::size_t count = 0;
    for (const auto& entry : blocks_) {
        if (entry.second.inUse) ++count;
    }
    return count;
}

std::size_t MetalResourcePool::freeBlockCount() const noexcept {
    std::lock_guard<std::mutex> guard(mutex_);
    std::size_t count = 0;
    for (const auto& entry : blocks_) {
        if (!entry.second.inUse) ++count;
    }
    return count;
}

std::uint64_t MetalResourcePool::reuseCount() const noexcept {
    std::lock_guard<std::mutex> guard(mutex_);
    return reuseCount_;
}

std::uint64_t MetalResourcePool::liveBytes() const noexcept {
    std::lock_guard<std::mutex> guard(mutex_);
    std::uint64_t total = 0;
    for (const auto& entry : blocks_) {
        if (entry.second.inUse) total += entry.second.byteSize;
    }
    return total;
}

}  // namespace pano::platforms::metal
