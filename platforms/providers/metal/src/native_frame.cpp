#include "pano/platforms/metal/native_frame.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <utility>

#include "pano/platforms/metal/objc_runtime.hpp"
#include "pano/platforms/metal/render_pass.hpp"

namespace pano::platforms::metal {
namespace {

// 旧实现的两个池各有自己的默认容量：BGRA 三槽（一条 MRT 加一个在途帧），
// RGBA16Float 两槽。默认值随格式走，不合并成一个数。
constexpr std::size_t defaultCapacity(NativePixelFormat format) noexcept {
    return format == NativePixelFormat::rgba16Float ? 2U : 3U;
}
// Metal 的线性纹理起始地址至少要 256 对齐；设备可能要求更严。
constexpr std::size_t kMinimumAlignment = 256U;

// 向设备查这块格式的线性对齐，再与 256 取大。写死 256 在对齐更严的设备上会得到
// 一张错位的图，而且不报错。
std::size_t linearAlignment(const ObjcRuntime& runtime, void* device,
                            NativePixelFormat format) {
    const auto reported = runtime.send<std::size_t>(
        device, "minimumLinearTextureAlignmentForPixelFormat:",
        static_cast<std::size_t>(format));
    return std::max(kMinimumAlignment, reported);
}

std::size_t alignUp(std::size_t value, std::size_t to) {
    return (value + to - 1U) / to * to;
}

}  // namespace

struct NativeTexturePool::State {
    MetalContext* context = nullptr;
    NativePixelFormat format = NativePixelFormat::bgra8Unorm;
    std::size_t capacity = 0;
    bool acquired = false;

    struct Slot {
        RetainedMetalObject texture;
        std::size_t width = 0;
        std::size_t height = 0;
        // 只有池自己持有时（use_count == 1）这个槽才算空闲。
        std::shared_ptr<void> lease;

        explicit Slot(const ObjcRuntime& runtime) : texture(runtime) {}
    };
    // 用 unique_ptr 而不是值：RetainedMetalObject 不可移动，而且槽的地址必须
    // 稳定——下面会先拿到指向某个槽的指针再 push_back，vector 重分配会让它悬垂。
    std::vector<std::unique_ptr<Slot>> slots;

    void release() noexcept {
        slots.clear();
        acquired = false;
    }
};

NativeTexturePool::NativeTexturePool(MetalContext& context,
                                     NativePixelFormat format) noexcept
    : state_(std::make_unique<State>()) {
    state_->context = &context;
    state_->format = format;
    state_->capacity = defaultCapacity(format);
}

NativePixelFormat NativeTexturePool::format() const noexcept {
    return state_->format;
}

NativeTexturePool::~NativeTexturePool() {
    if (state_ != nullptr) state_->release();
}

NativeTexturePool::NativeTexturePool(NativeTexturePool&&) noexcept = default;
NativeTexturePool& NativeTexturePool::operator=(NativeTexturePool&&) noexcept =
    default;

void NativeTexturePool::clear() noexcept { state_->release(); }

std::size_t NativeTexturePool::capacity() const noexcept { return state_->capacity; }
std::size_t NativeTexturePool::slotCount() const noexcept {
    return state_->slots.size();
}
std::size_t NativeTexturePool::inUseCount() const noexcept {
    std::size_t used = 0;
    for (const auto& slot : state_->slots) {
        if (slot->lease && slot->lease.use_count() > 1L) ++used;
    }
    return used;
}

Status NativeTexturePool::setCapacity(std::size_t capacity) {
    if (capacity == 0U || capacity > 64U) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "纹理池的容量必须在 1..64 之间");
    }
    if (state_->acquired) {
        // 中途改容量会让"槽满"的含义在一次运行里前后不同，那种时序相关的错误
        // 极难复现。
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "纹理池的容量只能在取出第一张之前设定");
    }
    state_->capacity = capacity;
    return success();
}

Result<NativeFrame> NativeTexturePool::acquire(std::size_t width,
                                              std::size_t height) {
    constexpr std::size_t kMaxExtent =
        static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max());
    if (width == 0U || height == 0U || width > kMaxExtent || height > kMaxExtent ||
        width > std::numeric_limits<std::size_t>::max() / height) {
        return makeError(domain::platform, ErrorCode::outOfBounds,
                         "原生输出尺寸为空、溢出或超过 uint32");
    }
    MetalContext& context = *state_->context;
    if (context.device() == nullptr) {
        return makeError(domain::platform, ErrorCode::notReady,
                         "Metal 上下文尚未就绪");
    }
    const ObjcRuntime& runtime = context.runtime();
    AutoreleasePool autorelease(runtime);

    // 先找尺寸相同的空闲槽；没有就用任一空闲槽重建。
    State::Slot* reusable = nullptr;
    for (auto& slot : state_->slots) {
        if (slot->texture.get() == nullptr || !slot->lease ||
            slot->lease.use_count() != 1L) {
            continue;
        }
        if (slot->width == width && slot->height == height) {
            reusable = slot.get();
            break;
        }
        if (reusable == nullptr) reusable = slot.get();
    }

    if (reusable == nullptr && state_->slots.size() >= state_->capacity) {
        // 失败闭合。不覆盖仍在使用的纹理，也不临时扩容。
        return makeError(domain::platform, ErrorCode::outOfBounds,
                         "纹理池的槽全部被占用；请先释放旧 frame");
    }

    const auto createTexture = [&]() -> void* {
        void* descriptorClass = runtime.objectClass("MTLTextureDescriptor");
        if (descriptorClass == nullptr) return nullptr;
        void* descriptor = runtime.send<void*>(
            descriptorClass,
            "texture2DDescriptorWithPixelFormat:width:height:mipmapped:",
            static_cast<std::size_t>(state_->format), width, height, false);
        if (descriptor == nullptr) return nullptr;
        runtime.send<void>(descriptor, "setUsage:", kTextureUsageShaderRead |
                                                        kTextureUsageShaderWrite |
                                                        kTextureUsageRenderTarget);
        // private：这些是 GPU 侧资源，CPU 访问一律经 staging buffer。
        runtime.send<void>(descriptor, "setStorageMode:", kStorageModePrivate);
        return runtime.send<void*>(context.device(), "newTextureWithDescriptor:",
                                   descriptor);
    };

    if (reusable == nullptr) {
        auto slot = std::make_unique<State::Slot>(runtime);
        void* created = createTexture();
        if (created == nullptr) {
            return makeError(domain::platform, ErrorCode::ioError,
                             "Metal 无法分配原生输出纹理");
        }
        slot->texture.reset(created);
        slot->width = width;
        slot->height = height;
        slot->lease = std::make_shared<unsigned char>(0U);
        reusable = slot.get();
        state_->slots.push_back(std::move(slot));
    } else if (reusable->width != width || reusable->height != height) {
        void* created = createTexture();
        if (created == nullptr) {
            return makeError(domain::platform, ErrorCode::ioError,
                             "Metal 无法重建原生输出纹理");
        }
        reusable->texture.reset(created);
        reusable->width = width;
        reusable->height = height;
    }

    state_->acquired = true;
    NativeFrame frame;
    frame.format_ = state_->format;
    frame.texture_ = reusable->texture.get();
    frame.width_ = reusable->width;
    frame.height_ = reusable->height;
    frame.lease_ = reusable->lease;
    return frame;
}

namespace {

Status checkFrame(const NativeFrame& frame) {
    if (!frame.valid()) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "原生 frame 无效或已被释放");
    }
    return success();
}

}  // namespace

Status readBackNativeFrame(MetalContext& context, MetalResourceCache& cache,
                           const NativeFrame& frame,
                           std::span<std::uint8_t> destination,
                           std::size_t destinationRowStride,
                           NativeTransferCounters& counters) {
    if (Status valid = checkFrame(frame); !valid) return valid;
    const std::size_t rowBytes = frame.width() * bytesPerPixel(frame.format());
    if (destinationRowStride < rowBytes ||
        destination.size() < destinationRowStride * (frame.height() - 1U) + rowBytes) {
        return makeError(domain::platform, ErrorCode::outOfBounds,
                         "读回的目标缓冲装不下这一帧");
    }
    const ObjcRuntime& runtime = context.runtime();
    AutoreleasePool autorelease(runtime);
    const std::size_t stride = alignUp(
        rowBytes, linearAlignment(runtime, context.device(), frame.format()));
    // 两种格式各用一个 staging 槽。共用一个槽**也是正确的**——缓冲"够大就复用、
    // 不缩小"，两条路径都能用。分开是**内存占用**的考虑：共用时小格式那条会一直
    // 占着大格式撑出来的那块（8 bpp 是 4 bpp 的两倍）。
    //
    // 这不是正确性问题，所以对照里没有"结果不对"的断言能抓住它；能观测到的是
    // 缓存里的槽数，用例按那个钉。
    auto staging = cache.buffer(frame.format() == NativePixelFormat::rgba16Float
                                    ? "native_rgba16f.readback"
                                    : "native_bgra.readback",
                                stride * frame.height());
    if (!staging) return std::move(staging).error();

    void* command = runtime.send<void*>(context.commandQueue(), "commandBuffer");
    if (command == nullptr) {
        return makeError(domain::platform, ErrorCode::ioError,
                         "无法创建原生读回的命令缓冲");
    }
    void* encoder = runtime.send<void*>(command, "blitCommandEncoder");
    if (encoder == nullptr) {
        return makeError(domain::platform, ErrorCode::ioError,
                         "无法创建原生读回的 blit encoder");
    }
    const MtlOrigin origin{0, 0, 0};
    const MtlSize size{frame.width(), frame.height(), 1};
    runtime.send<void>(
        encoder,
        "copyFromTexture:sourceSlice:sourceLevel:sourceOrigin:sourceSize:toBuffer:"
        "destinationOffset:destinationBytesPerRow:destinationBytesPerImage:",
        frame.texture(), std::size_t(0), std::size_t(0), origin, size,
        staging.value().buffer, std::size_t(0), stride, stride * frame.height());
    runtime.send<void>(encoder, "endEncoding");
    if (Status done = commitAndWait(runtime, command, "原生纹理线性读回"); !done) {
        return done;
    }

    const auto* contents = static_cast<const std::uint8_t*>(staging.value().contents);
    for (std::size_t y = 0; y < frame.height(); ++y) {
        std::memcpy(destination.data() + y * destinationRowStride,
                    contents + y * stride, rowBytes);
    }
    if (frame.format() == NativePixelFormat::rgba16Float) {
        ++counters.rgba16FloatReadbacks;
    } else {
        ++counters.bgraReadbacks;
    }
    return success();
}

Result<NativeFrame> uploadNativeFrame(MetalContext& context,
                                      MetalResourceCache& cache,
                                      NativeTexturePool& pool,
                                      std::span<const std::uint8_t> source,
                                      std::size_t width, std::size_t height,
                                      std::size_t sourceRowStride,
                                      NativeTransferCounters& counters) {
    const std::size_t rowBytes = width * bytesPerPixel(pool.format());
    if (width == 0U || height == 0U || sourceRowStride < rowBytes ||
        source.size() < sourceRowStride * (height - 1U) + rowBytes) {
        return makeError(domain::platform, ErrorCode::outOfBounds,
                         "上传的源缓冲与声明的尺寸/跨度不符");
    }
    auto acquired = pool.acquire(width, height);
    if (!acquired) return std::move(acquired).error();

    const ObjcRuntime& runtime = context.runtime();
    AutoreleasePool autorelease(runtime);
    const std::size_t stride = alignUp(
        rowBytes, linearAlignment(runtime, context.device(), pool.format()));
    const std::size_t length = stride * height;
    auto staging = cache.buffer(pool.format() == NativePixelFormat::rgba16Float
                                    ? "native_rgba16f.upload"
                                    : "native_bgra.upload",
                                length);
    if (!staging) return std::move(staging).error();
    auto* contents = static_cast<std::uint8_t*>(staging.value().contents);
    for (std::size_t y = 0; y < height; ++y) {
        std::memcpy(contents + y * stride, source.data() + y * sourceRowStride,
                    rowBytes);
    }

    void* command = runtime.send<void*>(context.commandQueue(), "commandBuffer");
    if (command == nullptr) {
        return makeError(domain::platform, ErrorCode::ioError,
                         "无法创建原生上传的命令缓冲");
    }
    void* encoder = runtime.send<void*>(command, "blitCommandEncoder");
    if (encoder == nullptr) {
        return makeError(domain::platform, ErrorCode::ioError,
                         "无法创建原生上传的 blit encoder");
    }
    const MtlOrigin origin{0, 0, 0};
    const MtlSize size{width, height, 1};
    runtime.send<void>(
        encoder,
        "copyFromBuffer:sourceOffset:sourceBytesPerRow:sourceBytesPerImage:"
        "sourceSize:toTexture:destinationSlice:destinationLevel:destinationOrigin:",
        staging.value().buffer, std::size_t(0), stride, length, size,
        acquired.value().texture(), std::size_t(0), std::size_t(0), origin);
    runtime.send<void>(encoder, "endEncoding");
    if (Status done = commitAndWait(runtime, command, "原生纹理线性上传"); !done) {
        return std::move(done).error();
    }
    if (pool.format() == NativePixelFormat::rgba16Float) {
        ++counters.rgba16FloatUploads;
    } else {
        ++counters.bgraUploads;
    }
    return std::move(acquired).value();
}

}  // namespace pano::platforms::metal
