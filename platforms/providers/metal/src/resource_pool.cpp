#include "pano/platforms/metal/resource_pool.hpp"
#include <algorithm>

#include <utility>
#include <vector>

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
// 半平面的两个平面。Y 单通道 16 位归一化，CbCr 双通道——与
// `kernels/p010_convert.cpp` 用的是同两个格式，那边的 MSL 按 `read(gid).r` 与
// `.rg` 取，换格式不会报错，只会让色度读错。
constexpr std::size_t kPixelFormatR16Unorm = 20U;
constexpr std::size_t kPixelFormatRg16Unorm = 60U;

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

// 字节数只有一处算法：`pano::imageByteSize`（Contracts）。这里曾经自己算一遍，
// 而主机池、Metal 的分配器与计划编译器各算一遍——四份各自漂移的那天，表现出来的
// 是行错位或一条不该出现的拒绝。
//
// **这里按 `sample` 算，不按 `bitsPerSample`。** 从前那一版用的是有效位深，于是
// unorm16 容器里的 10 bit 样本被算成 1 字节（`10 / 8 == 1`）——只有交错格式走到
// 过那条路，所以它一直没显形。
std::uint64_t bytesFor(const ImageDescriptor& descriptor) {
    return imageByteSize(descriptor);
}

// 一张面在这个池里占哪几个平面。交错格式一个，半平面两个。
Result<std::vector<TextureDescriptor>> planesFor(
    const ImageDescriptor& descriptor, std::size_t usage,
    std::size_t storageMode) {
    std::vector<TextureDescriptor> planes;
    if (descriptor.channels == ChannelOrder::yuv420SemiPlanar) {
        // **这个池只装 10 bit 的半平面。** NV12（8 bit）那条出口在 Rockchip 上，
        // Apple 的编码器收 P010——在这里顺手支持一个没有 kernel 会写的格式，
        // 等于留一条从未被走过的路。
        if (descriptor.sample != SampleType::unorm16 ||
            descriptor.bitsPerSample != 10) {
            return makeError(domain::platform, ErrorCode::unsupported,
                             "Metal 池的半平面只装 10 bit（unorm16 容器）")
                .with("descriptor", descriptor.describe());
        }
        // 色度是半宽半高的样本对。奇数尺寸没有唯一的取整方式，而各处取整不一致
        // 的后果是最后一行或一列错位——那不会报错。
        if (descriptor.width % 2U != 0U || descriptor.height % 2U != 0U) {
            return makeError(domain::platform, ErrorCode::invalidArgument,
                             "4:2:0 半平面的宽高都必须是偶数");
        }
        TextureDescriptor luma;
        luma.width = descriptor.width;
        luma.height = descriptor.height;
        luma.pixelFormat = kPixelFormatR16Unorm;
        luma.usage = usage;
        luma.storageMode = storageMode;
        TextureDescriptor chroma = luma;
        chroma.width = descriptor.width / 2U;
        chroma.height = descriptor.height / 2U;
        chroma.pixelFormat = kPixelFormatRg16Unorm;
        planes.push_back(luma);
        planes.push_back(chroma);
        return planes;
    }
    auto format = pixelFormatFor(descriptor);
    if (!format) return std::move(format).error();
    TextureDescriptor texture;
    texture.width = descriptor.width;
    texture.height = descriptor.height;
    texture.pixelFormat = format.value();
    texture.usage = usage;
    texture.storageMode = storageMode;
    planes.push_back(texture);
    return planes;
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
        if (entry.second.externalOwner) continue;
        if(entry.second.backingBuffer)runtime_->send<void>(entry.second.backingBuffer,"release");
        for (void* object : entry.second.objects) {
            if (object != nullptr) runtime_->send<void>(object, "release");
        }
    }
    blocks_.clear();
}

Result<ResourceDescriptor> MetalResourcePool::acquireTexture(
    std::span<const TextureDescriptor> planes, std::uint64_t byteSize,
    Access access) {
    std::lock_guard<std::mutex> guard(mutex_);
    if (!alive_) {
        return makeError(domain::platform, ErrorCode::deviceLost,
                         "Metal 资源池已标记为丢失，不再分配");
    }
    if (planes.empty() || planes.size() > 2U) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "一个分配只能挂一到两个平面");
    }
    const bool linear = planes.size()==1 && ((planes[0].width<=linearWidth_ &&
        planes[0].height<=linearHeight_ &&
        (planes[0].pixelFormat==pano::platforms::metal::kPixelFormatRgba8Unorm || planes[0].pixelFormat==pano::platforms::metal::kPixelFormatRg32Float)) ||
        (planes[0].width<=linearBgraWidth_ && planes[0].height<=linearBgraHeight_ &&
         planes[0].pixelFormat==pano::platforms::metal::kPixelFormatBgra8Unorm));
    if(linear)access=access|Access::hostMappable;
    // 只复用**每个平面的描述都完全一致**的空闲分配。更大的纹理不能当小纹理用——
    // 采样坐标会错。这与 `MetalResourceCache` 的规则一致，理由也一致。
    for (auto& entry : blocks_) {
        Block& block = entry.second;
        if (block.inUse || !block.isTexture || (block.backingBuffer!=nullptr)!=linear) continue;
        if (block.planeCount != planes.size()) continue;
        bool samePlanes = true;
        for (std::size_t plane = 0; plane < planes.size(); ++plane) {
            if (!(block.textures[plane] == planes[plane])) samePlanes = false;
        }
        if (!samePlanes) continue;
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
    Block block;
    block.isTexture = true;
    block.byteSize = byteSize;
    block.generation = 1;
    block.inUse = true;
    for (std::size_t plane = 0; plane < planes.size(); ++plane) {
        const TextureDescriptor& texture = planes[plane];
        void* handle = runtime_->send<void*>(
            descriptorClass,
            "texture2DDescriptorWithPixelFormat:width:height:mipmapped:",
            texture.pixelFormat, texture.width, texture.height,
            static_cast<signed char>(0));
        if (handle == nullptr) {
            return makeError(domain::platform, ErrorCode::internalError,
                             "构造 MTLTextureDescriptor 失败");
        }
        runtime_->send<void>(handle, "setUsage:", texture.usage);
        runtime_->send<void>(handle, "setStorageMode:", texture.storageMode);
        void* object=nullptr;
        if(linear) {
            const auto alignment=runtime_->send<std::size_t>(device_,"minimumLinearTextureAlignmentForPixelFormat:",texture.pixelFormat);
            if(!alignment)return makeError(domain::platform,ErrorCode::unsupported,"Linear texture alignment unavailable");
            const auto rowBytes=texture.width*(texture.pixelFormat==pano::platforms::metal::kPixelFormatRg32Float?8:4);
            block.rowStride=(rowBytes+alignment-1)/alignment*alignment;
            block.byteSize=block.rowStride*texture.height;
            block.backingBuffer=runtime_->send<void*>(device_,"newBufferWithLength:options:",block.byteSize,std::size_t{0});
            if(block.backingBuffer)object=runtime_->send<void*>(block.backingBuffer,
                "newTextureWithDescriptor:offset:bytesPerRow:",handle,std::size_t{0},block.rowStride);
        } else object=runtime_->send<void*>(device_,"newTextureWithDescriptor:",handle);
        if (object == nullptr) {
            if(block.backingBuffer)runtime_->send<void>(block.backingBuffer,"release");
            // 第二个平面失败时第一个已经建出来了。不释放它就是泄漏一张
            // 全分辨率纹理，而那在逐帧的路径上会很快变成内存耗尽。
            for (void* created : block.objects) {
                if (created != nullptr) runtime_->send<void>(created, "release");
            }
            return makeError(domain::platform, ErrorCode::insufficientMemory,
                             "创建 MTLTexture 失败");
        }
        block.objects[plane] = object;
        block.textures[plane] = texture;
        ++block.planeCount;
    }

    const std::uint64_t id = nextAllocation_++;
    blocks_.emplace(id, block);

    ResourceDescriptor resource;
    resource.domain = kMetalDomain;
    resource.allocation = AllocationID{id};
    resource.generation = 1;
    resource.sizeInBytes = block.byteSize;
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
    block.objects[0] = object;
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
    if (p010Allocator_ && descriptor.channels == ChannelOrder::yuv420SemiPlanar &&
        descriptor.sample == SampleType::unorm16 && descriptor.bitsPerSample == 10) {
        auto external = p010Allocator_(descriptor);
        if (!external) return std::move(external).error();
        return adoptImage(descriptor, std::move(external).value());
    }
    auto planes = planesFor(descriptor,
                            kTextureUsageShaderRead | kTextureUsageShaderWrite |
                                kTextureUsageRenderTarget,
                            kStorageModeShared);
    if (!planes) return std::move(planes).error();

    auto resource = acquireTexture(planes.value(), bytesFor(descriptor),
                                   kTextureAccess);
    if (!resource) return std::move(resource).error();
    return WritableLease{resource.value(), shared_from_this()};
}

Result<WritableLease> MetalResourcePool::adoptImage(
    const ImageDescriptor& descriptor, ExternalTextures external) {
    if (!descriptor.valid() || !external.owner || external.type.empty()) {
        return makeError(domain::platform, ErrorCode::invalidArgument, "Invalid external Metal image");
    }
    auto planes = planesFor(descriptor, kTextureUsageShaderRead | kTextureUsageShaderWrite |
                            kTextureUsageRenderTarget, kStorageModeShared);
    if (!planes) return std::move(planes).error();
    for (std::size_t i = 0; i < planes.value().size(); ++i) {
        void* texture = external.textures[i];
        const auto& expected = planes.value()[i];
        if (!texture || runtime_->send<void*>(texture, "device") != device_ ||
            runtime_->send<std::size_t>(texture, "width") != expected.width ||
            runtime_->send<std::size_t>(texture, "height") != expected.height ||
            runtime_->send<std::size_t>(texture, "pixelFormat") != expected.pixelFormat) {
            return makeError(domain::platform, ErrorCode::incompatibleSurface, "External Metal planes mismatch");
        }
    }
    std::lock_guard<std::mutex> guard(mutex_);
    if (!alive_) return makeError(domain::platform, ErrorCode::deviceLost, "Metal device lost");
    Block block;
    block.objects = external.textures;
    block.externalOwner = std::move(external.owner);
    block.externalType = std::move(external.type);
    block.isTexture = true;
    block.planeCount = planes.value().size();
    for (std::size_t i = 0; i < block.planeCount; ++i) block.textures[i] = planes.value()[i];
    block.byteSize = std::max(bytesFor(descriptor), external.backingBytes);
    block.generation = 1;
    block.inUse = true;
    const auto id = nextAllocation_++;
    ResourceDescriptor resource;
    resource.domain = kMetalDomain;
    resource.allocation = AllocationID{id};
    resource.generation = 1;
    resource.sizeInBytes = block.byteSize;
    resource.access = kTextureAccess;
    blocks_.emplace(id, std::move(block));
    return WritableLease{resource, shared_from_this()};
}

Result<std::shared_ptr<void>> MetalResourcePool::externalOwnerFor(
    const ResourceDescriptor& resource, const std::string& type) const {
    std::lock_guard<std::mutex> guard(mutex_);
    const auto* block = find(resource);
    if (!block || !block->externalOwner || block->externalType != type) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface, "Not a matching external Metal image");
    }
    return block->externalOwner;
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

Status MetalResourcePool::attachBatch(const ResourceDescriptor& resource,
    const std::shared_ptr<MetalCommandBatch>& batch) {
    std::lock_guard guard(mutex_);
    if(!find(resource))return makeError(domain::platform,ErrorCode::invalidArgument,"Invalid batch resource");
    blocks_.at(resource.allocation.value()).batch=batch;
    return success();
}
std::shared_ptr<MetalCommandBatch> MetalResourcePool::batchFor(const ResourceDescriptor& resource) const {
    std::lock_guard guard(mutex_);auto* block=find(resource);
    return block?block->batch.lock():nullptr;
}

Result<MetalResourcePool::LinearImage> MetalResourcePool::linearImage(
    const ResourceDescriptor& resource,const ImageDescriptor& descriptor) const {
    std::lock_guard guard(mutex_);const auto* block=find(resource);
    if(!block||!block->backingBuffer)return makeError(domain::platform,ErrorCode::unsupported,"Texture has no shared buffer backing");
    auto format=pixelFormatFor(descriptor);if(!format)return std::move(format).error();
    if(block->textures[0].width!=descriptor.width||block->textures[0].height!=descriptor.height||block->textures[0].pixelFormat!=format.value())
        return makeError(domain::platform,ErrorCode::incompatibleSurface,"Linear image descriptor mismatch");
    return LinearImage{runtime_->send<std::uint8_t *>(block->backingBuffer, "contents"),
                       block->rowStride, block->backingBuffer};
}

Result<void*> MetalResourcePool::textureFor(const ResourceDescriptor& resource,
                                           std::size_t plane) const {
    std::lock_guard<std::mutex> guard(mutex_);
    const Block* block = find(resource);
    if (block == nullptr || !block->isTexture) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "Metal 池里没有这张纹理（或代次已过期）");
    }
    if (plane >= block->planeCount) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "这个分配没有这个平面")
            .with("plane", std::to_string(plane))
            .with("planeCount", std::to_string(block->planeCount));
    }
    return block->objects[plane];
}

Result<TextureDescriptor> MetalResourcePool::planeDescriptorFor(
    const ResourceDescriptor& resource, std::size_t plane) const {
    std::lock_guard<std::mutex> guard(mutex_);
    const Block* block = find(resource);
    if (block == nullptr || !block->isTexture) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "Metal 池里没有这张纹理（或代次已过期）");
    }
    if (plane >= block->planeCount) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "这个分配没有这个平面");
    }
    return block->textures[plane];
}

Result<std::size_t> MetalResourcePool::planeCountFor(
    const ResourceDescriptor& resource) const {
    std::lock_guard<std::mutex> guard(mutex_);
    const Block* block = find(resource);
    if (block == nullptr || !block->isTexture) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "Metal 池里没有这张纹理（或代次已过期）");
    }
    return block->planeCount;
}

Result<void*> MetalResourcePool::bufferFor(
    const ResourceDescriptor& resource) const {
    std::lock_guard<std::mutex> guard(mutex_);
    const Block* block = find(resource);
    if (block == nullptr || block->isTexture) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "Metal 池里没有这块缓冲（或代次已过期）");
    }
    return block->objects[0];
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
    if (found->second.generation != descriptor.generation) return;
    if (found->second.externalOwner) { blocks_.erase(found); return; }
    found->second.batch.reset();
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
