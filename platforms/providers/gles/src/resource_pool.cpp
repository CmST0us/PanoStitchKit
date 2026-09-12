#include "pano/platforms/gles/resource_pool.hpp"

#include <string>
#include <utility>

namespace pano::platforms::gles {
namespace {

// GL 纹理可以是渲染目标，但**不可 host 映射**——见头文件那张表。
constexpr Access kTextureAccess = Access::deviceRead | Access::deviceWrite |
    Access::renderTarget | Access::deviceCopySource | Access::deviceCopyTarget;
// 缓冲同样不可映射：这个 provider 的入口表里没有 glMapBufferRange。
constexpr Access kBufferAccess = Access::deviceRead | Access::deviceWrite |
    Access::deviceCopySource | Access::deviceCopyTarget;

Result<GlEnum> internalFormatOf(const ImageDescriptor& descriptor) {
    if (descriptor.sample == SampleType::unorm8 &&
        descriptor.channels == ChannelOrder::r) {
        return kGlR8;
    }
    if (descriptor.sample == SampleType::unorm8 &&
        (descriptor.channels == ChannelOrder::rgba ||
         descriptor.channels == ChannelOrder::bgra)) {
        // GL ES 没有 BGRA 内部格式：BGRA8 的面在这里以 RGBA8 存储，通道顺序
        // 由着色器与回读时的 format 负责。**不要**因为名字不同就拒绝——
        // 那会让所有 BGRA 的中间面都分配不出来。
        //
        // **transfer 决定要不要 sRGB 变体。** 采样时的 EOTF 由驱动做，
        // 而 GL ES 核心里只有 4 通道的 sRGB 格式——这正是遮罩必须以 4 通道
        // 到达的原因。
        return descriptor.color.transfer == ColorSpec::Transfer::sRgb
                   ? kGlSrgb8Alpha8
                   : kGlRgba8;
    }
    if (descriptor.sample == SampleType::float16 &&
        descriptor.channels == ChannelOrder::rgba) {
        return kGlRgba16f;
    }
    // CPST 的逐列补偿表：一行高的 float32，四通道装 Y/Cr/Cb，两通道装
    // master/slave 两路。**两种都要列**：只列四通道的那一种时，两通道的表会被
    // 拒绝（于是柱面接不上），而按四通道分配它则每行多读一倍。
    if (descriptor.sample == SampleType::float32 &&
        descriptor.channels == ChannelOrder::rgba) {
        return kGlRgba32f;
    }
    if (descriptor.sample == SampleType::float32 &&
        descriptor.channels == ChannelOrder::rg) {
        return kGlRg32f;
    }
    // 不认识的格式如实拒绝，不退到"差不多"的那个。
    return makeError(domain::platform, ErrorCode::unsupported,
                     "GLES 池不分配这种内部格式")
        .with("descriptor", descriptor.describe());
}

std::uint64_t bytesOf(const ImageDescriptor& descriptor) {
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

Result<std::shared_ptr<GlesResourcePool>> GlesResourcePool::create(
    const GlApi& api) {
    // 逐个检查这个池真的会用到的入口。只看 `loaded()` 不够——库加载成功
    // 不代表每个符号都解析到了，缺一个的后果是解引用空指针。
    if (api.glGenTextures == nullptr || api.glDeleteTextures == nullptr ||
        api.glBindTexture == nullptr || api.glTexStorage2D == nullptr ||
        api.glTexParameteri == nullptr ||
        api.glGenBuffers == nullptr || api.glDeleteBuffers == nullptr ||
        api.glBindBuffer == nullptr || api.glBufferData == nullptr ||
        api.glGetError == nullptr) {
        return makeError(domain::platform, ErrorCode::notReady,
                         "GLES 入口表缺少资源池需要的函数");
    }
    return std::shared_ptr<GlesResourcePool>{new GlesResourcePool{api}};
}

GlesResourcePool::~GlesResourcePool() {
    // GL 对象只能在自己的上下文里删。调用方必须保证析构时上下文仍然 current
    // ——这与 `GlesResourceCache::clear()` 的要求一致。
    for (auto& entry : blocks_) {
        if (entry.second.object == 0U) continue;
        if (entry.second.isTexture) {
            api_->glDeleteTextures(1, &entry.second.object);
        } else {
            api_->glDeleteBuffers(1, &entry.second.object);
        }
    }
    blocks_.clear();
    if (readbackFramebuffer_ != 0U && api_->glDeleteFramebuffers != nullptr) {
        api_->glDeleteFramebuffers(1, &readbackFramebuffer_);
        readbackFramebuffer_ = 0;
    }
}

Result<WritableLease> GlesResourcePool::acquireImage(
    const ImageDescriptor& descriptor) {
    if (!alive_) {
        return makeError(domain::platform, ErrorCode::deviceLost,
                         "GLES 资源池已标记为丢失，不再分配");
    }
    if (!descriptor.valid()) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "图像描述非法，不能分配");
    }
    auto format = internalFormatOf(descriptor);
    if (!format) return std::move(format).error();

    // 只复用**内部格式与尺寸都完全一致**的空闲纹理。更大的纹理不能当小的用，
    // 采样坐标会错——这与 `GlesResourceCache` 的规则一致。
    for (auto& entry : blocks_) {
        Block& block = entry.second;
        if (block.inUse || !block.isTexture) continue;
        if (block.internalFormat != format.value() ||
            block.width != descriptor.width ||
            block.height != descriptor.height) {
            continue;
        }
        block.inUse = true;
        ++block.generation;
        ++reuseCount_;
        ResourceDescriptor resource;
        resource.domain = kGlesDomain;
        resource.allocation = AllocationID{entry.first};
        resource.generation = block.generation;
        resource.sizeInBytes = block.byteSize;
        resource.access = kTextureAccess;
        return WritableLease{resource, shared_from_this()};
    }

    GlUint object = 0;
    api_->glGenTextures(1, &object);
    if (object == 0U) {
        return makeError(domain::platform, ErrorCode::insufficientMemory,
                         "glGenTextures 没有给出对象");
    }
    api_->glBindTexture(kGlTexture2d, object);
    api_->glTexStorage2D(kGlTexture2d, 1, format.value(),
                         static_cast<GlSizei>(descriptor.width),
                         static_cast<GlSizei>(descriptor.height));
    // **必须显式设采样状态。**
    //
    // 不设的话拿到的是 GL 的默认：min filter 是 `NEAREST_MIPMAP_LINEAR`、wrap 是
    // `REPEAT`。而这些 kernel 采样用的是归一化 UV，复刻的是 Metal 那侧的
    // **线性 + clamp_to_edge** 采样器（`kernels/cylinder.cpp` 的抬头逐字写着这
    // 一条）。默认值的后果有两层，都不报错：
    //
    //   * 缩小时按 nearest 取点，warp 之后整片都差一点；
    //   * 边缘按 REPEAT 绕回去，全景接缝处采到另一端的像素。
    //
    // `GlesResourceCache` 那边一直是这么设的，池这边漏了——于是同一张图经缓存
    // 上传与经池分配采出来的结果不同，而两条路的输出从来没有互比过（板子上实测
    // 32768 个半字里有 22526 个不同，其中行序占一部分，采样状态占另一部分）。
    api_->glTexParameteri(kGlTexture2d, kGlTextureMinFilter, kGlLinear);
    api_->glTexParameteri(kGlTexture2d, kGlTextureMagFilter, kGlLinear);
    api_->glTexParameteri(kGlTexture2d, kGlTextureWrapS, kGlClampToEdge);
    api_->glTexParameteri(kGlTexture2d, kGlTextureWrapT, kGlClampToEdge);
    api_->glBindTexture(kGlTexture2d, 0);
    if (const GlEnum error = api_->glGetError(); error != kGlNoError) {
        api_->glDeleteTextures(1, &object);
        return makeError(domain::platform, ErrorCode::internalError,
                         "分配纹理时 GL 报错")
            .with("gl_error", std::to_string(error));
    }

    const std::uint64_t id = nextAllocation_++;
    Block block;
    block.object = object;
    block.isTexture = true;
    block.internalFormat = format.value();
    block.width = descriptor.width;
    block.height = descriptor.height;
    block.byteSize = bytesOf(descriptor);
    block.generation = 1;
    block.inUse = true;
    blocks_.emplace(id, block);

    ResourceDescriptor resource;
    resource.domain = kGlesDomain;
    resource.allocation = AllocationID{id};
    resource.generation = 1;
    resource.sizeInBytes = block.byteSize;
    resource.access = kTextureAccess;
    return WritableLease{resource, shared_from_this()};
}

Result<WritableLease> GlesResourcePool::acquireBuffer(
    const BufferDescriptor& descriptor) {
    if (!alive_) {
        return makeError(domain::platform, ErrorCode::deviceLost,
                         "GLES 资源池已标记为丢失，不再分配");
    }
    if (!descriptor.valid()) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "缓冲描述非法，不能分配");
    }
    // 按字节数精确匹配复用。租约的 sizeInBytes 必须与实际分配一致，
    // 否则越界检查会以为自己有更多空间。
    for (auto& entry : blocks_) {
        Block& block = entry.second;
        if (block.inUse || block.isTexture) continue;
        if (block.byteSize != descriptor.byteSize) continue;
        block.inUse = true;
        ++block.generation;
        ++reuseCount_;
        ResourceDescriptor resource;
        resource.domain = kGlesDomain;
        resource.allocation = AllocationID{entry.first};
        resource.generation = block.generation;
        resource.sizeInBytes = block.byteSize;
        resource.access = kBufferAccess;
        return WritableLease{resource, shared_from_this()};
    }

    GlUint object = 0;
    api_->glGenBuffers(1, &object);
    if (object == 0U) {
        return makeError(domain::platform, ErrorCode::insufficientMemory,
                         "glGenBuffers 没有给出对象");
    }
    api_->glBindBuffer(kGlArrayBuffer, object);
    api_->glBufferData(kGlArrayBuffer,
                       static_cast<GlSizeiptr>(descriptor.byteSize), nullptr,
                       kGlStaticDraw);
    api_->glBindBuffer(kGlArrayBuffer, 0);
    if (const GlEnum error = api_->glGetError(); error != kGlNoError) {
        api_->glDeleteBuffers(1, &object);
        return makeError(domain::platform, ErrorCode::internalError,
                         "分配缓冲时 GL 报错")
            .with("gl_error", std::to_string(error));
    }

    const std::uint64_t id = nextAllocation_++;
    Block block;
    block.object = object;
    block.isTexture = false;
    block.byteSize = descriptor.byteSize;
    block.generation = 1;
    block.inUse = true;
    blocks_.emplace(id, block);

    ResourceDescriptor resource;
    resource.domain = kGlesDomain;
    resource.allocation = AllocationID{id};
    resource.generation = 1;
    resource.sizeInBytes = block.byteSize;
    resource.access = kBufferAccess;
    return WritableLease{resource, shared_from_this()};
}

const GlesResourcePool::Block* GlesResourcePool::find(
    const ResourceDescriptor& resource) const {
    // **`AllocationID` 只在域内唯一。** 三个池都从 1 开始发号，别的域的
    // allocation 1 拿到这里来查会命中本池的 block 1，代次也可能恰好相同。
    if (resource.domain != kGlesDomain) return nullptr;
    const auto found = blocks_.find(resource.allocation.value());
    if (found == blocks_.end() || !found->second.inUse) return nullptr;
    if (found->second.generation != resource.generation) return nullptr;
    return &found->second;
}

Result<GlUint> GlesResourcePool::readbackFramebuffer() {
    if (readbackFramebuffer_ != 0U) return readbackFramebuffer_;
    if (api_->glGenFramebuffers == nullptr) {
        return makeError(domain::platform, ErrorCode::notReady,
                         "GLES 入口表里没有 glGenFramebuffers");
    }
    GlUint object = 0;
    api_->glGenFramebuffers(1, &object);
    if (object == 0U) {
        return makeError(domain::platform, ErrorCode::internalError,
                         "glGenFramebuffers 没有给出对象");
    }
    readbackFramebuffer_ = object;
    return readbackFramebuffer_;
}

Result<GlUint> GlesResourcePool::textureFor(
    const ResourceDescriptor& resource) const {
    const Block* block = find(resource);
    if (block == nullptr || !block->isTexture) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "GLES 池里没有这张纹理（或代次已过期）");
    }
    return block->object;
}

Result<GlUint> GlesResourcePool::bufferFor(
    const ResourceDescriptor& resource) const {
    const Block* block = find(resource);
    if (block == nullptr || block->isTexture) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "GLES 池里没有这块缓冲（或代次已过期）");
    }
    return block->object;
}

Result<GlEnum> GlesResourcePool::internalFormatFor(
    const ResourceDescriptor& resource) const {
    const Block* block = find(resource);
    if (block == nullptr || !block->isTexture) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "GLES 池里没有这张纹理（或代次已过期）");
    }
    return block->internalFormat;
}

void GlesResourcePool::onLeaseReleased(
    const ResourceDescriptor& descriptor) noexcept {
    const auto found = blocks_.find(descriptor.allocation.value());
    if (found == blocks_.end()) return;
    // 设备丢失后的隔离由 `ResourceLease::State::~State()` 的 alive() 守卫
    // 负责，这里不重复一遍。
    found->second.inUse = false;
}

bool GlesResourcePool::alive() const noexcept { return alive_; }
void GlesResourcePool::markLost() noexcept { alive_ = false; }

std::size_t GlesResourcePool::liveAllocationCount() const noexcept {
    std::size_t count = 0;
    for (const auto& entry : blocks_) {
        if (entry.second.inUse) ++count;
    }
    return count;
}

std::size_t GlesResourcePool::freeBlockCount() const noexcept {
    std::size_t count = 0;
    for (const auto& entry : blocks_) {
        if (!entry.second.inUse) ++count;
    }
    return count;
}

std::uint64_t GlesResourcePool::reuseCount() const noexcept {
    return reuseCount_;
}

std::uint64_t GlesResourcePool::liveBytes() const noexcept {
    std::uint64_t total = 0;
    for (const auto& entry : blocks_) {
        if (entry.second.inUse) total += entry.second.byteSize;
    }
    return total;
}

}  // namespace pano::platforms::gles
