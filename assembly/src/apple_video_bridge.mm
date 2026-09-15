#include "apple_video_bridge.hpp"
#include "pano/platforms/apple/video_codec.hpp"
#import <CoreVideo/CoreVideo.h>
#import <Metal/Metal.h>
#include <map>
#include <mutex>

namespace pano::assembly {
namespace {
using platforms::metal::MetalResourcePool;
constexpr const char* kBackingType = "apple.cv-p010";
struct Backing {
    CVPixelBufferRef buffer = nullptr;
    CVMetalTextureRef planes[2]{};
    ~Backing() {
        for (auto plane : planes) if (plane) CFRelease(plane);
        if (buffer) CFRelease(buffer);
    }
};
struct Bridge : std::enable_shared_from_this<Bridge> {
    std::weak_ptr<MetalResourcePool> pool;
    CVMetalTextureCacheRef cache = nullptr;
    std::map<std::pair<unsigned, unsigned>, CVPixelBufferPoolRef> buffers;
    std::mutex mutex;
    ~Bridge() {
        for (const auto& pair : buffers) CFRelease(pair.second);
        if (cache) CFRelease(cache);
    }
    Result<MetalResourcePool::ExternalTextures> wrap(CVPixelBufferRef buffer,
                                                   const ImageDescriptor& descriptor) {
        if (!buffer || CVPixelBufferGetPixelFormatType(buffer) != kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange ||
            CVPixelBufferGetPlaneCount(buffer) != 2 ||
            CVPixelBufferGetWidth(buffer) != descriptor.width || CVPixelBufferGetHeight(buffer) != descriptor.height) {
            return makeError(domain::platform, ErrorCode::incompatibleSurface, "CVPixelBuffer is not matching P010");
        }
        auto owner = std::make_shared<Backing>();
        owner->buffer = buffer;
        CFRetain(buffer);
        NSDictionary* usage = @{(__bridge NSString*)kCVMetalTextureUsage:
            @(MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsageRenderTarget)};
        MetalResourcePool::ExternalTextures external;
        for (unsigned i = 0; i < 2; ++i) {
            auto status = CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault, cache,
                buffer, (__bridge CFDictionaryRef)usage, i == 0 ? MTLPixelFormatR16Unorm : MTLPixelFormatRG16Unorm,
                descriptor.width / (i + 1), descriptor.height / (i + 1), i, &owner->planes[i]);
            if (status != kCVReturnSuccess || !owner->planes[i]) {
                return makeError(domain::platform, ErrorCode::unsupported, "Cannot import CVPixelBuffer Metal planes")
                    .with("CVReturn", std::to_string(status));
            }
            external.textures[i] = (__bridge void*)CVMetalTextureGetTexture(owner->planes[i]);
        }
        external.backingBytes = CVPixelBufferGetDataSize(buffer);
        external.owner = owner;
        external.type = kBackingType;
        return external;
    }
    Result<MetalResourcePool::ExternalTextures> allocate(const ImageDescriptor& descriptor) {
        std::lock_guard<std::mutex> lock(mutex);
        @autoreleasepool {
            const auto key = std::make_pair(descriptor.width, descriptor.height);
            auto found = buffers.find(key);
            if (found == buffers.end()) {
                NSDictionary* attributes = @{
                    (__bridge NSString*)kCVPixelBufferPixelFormatTypeKey: @(kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange),
                    (__bridge NSString*)kCVPixelBufferWidthKey: @(descriptor.width),
                    (__bridge NSString*)kCVPixelBufferHeightKey: @(descriptor.height),
                    (__bridge NSString*)kCVPixelBufferMetalCompatibilityKey: @YES,
                    (__bridge NSString*)kCVPixelBufferIOSurfacePropertiesKey: @{}
                };
                CVPixelBufferPoolRef created = nullptr;
                auto status = CVPixelBufferPoolCreate(kCFAllocatorDefault, nullptr,
                    (__bridge CFDictionaryRef)attributes, &created);
                if (status != kCVReturnSuccess || !created) {
                    return makeError(domain::platform, ErrorCode::insufficientMemory, "Cannot create native P010 pool");
                }
                found = buffers.emplace(key, created).first;
            }
            CVPixelBufferRef buffer = nullptr;
            auto status = CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, found->second, &buffer);
            if (status != kCVReturnSuccess || !buffer) {
                return makeError(domain::platform, ErrorCode::insufficientMemory, "Cannot allocate native P010 buffer");
            }
            auto result = wrap(buffer, descriptor);
            CFRelease(buffer);
            return result;
        }
    }
    Result<ImageSurface> import(const platforms::apple::DecodedFrame& frame) {
        std::lock_guard<std::mutex> lock(mutex);
        @autoreleasepool {
            auto target = pool.lock();
            if (!target) return makeError(domain::platform, ErrorCode::deviceLost, "Metal pool expired");
            auto wrapped = wrap(static_cast<CVPixelBufferRef>(frame.native.get()), frame.descriptor);
            if (!wrapped) return std::move(wrapped).error();
            auto lease = target->adoptImage(frame.descriptor, std::move(wrapped).value());
            if (!lease) return std::move(lease).error();
            // VT output callback has completed before this queued frame is imported.
            auto ready = std::move(lease).value().publish(immediateCompletion());
            if (!ready) return std::move(ready).error();
            return ImageSurface{frame.descriptor, std::move(ready).value()};
        }
    }
    Result<std::shared_ptr<void>> exportImage(const ImageSurface& image) {
        auto target = pool.lock();
        if (!target) return makeError(domain::platform, ErrorCode::deviceLost, "Metal pool expired");
        auto external = target->externalOwnerFor(image.lease().descriptor(), kBackingType);
        if (!external) return std::move(external).error();
        struct Hold { std::shared_ptr<Backing> backing; ImageSurface image; };
        auto hold = std::make_shared<Hold>(Hold{std::static_pointer_cast<Backing>(external.value()), image});
        return std::shared_ptr<void>(hold, hold->backing->buffer);
    }
};
}  // namespace
Status registerAppleMetalVideo(platforms::metal::MetalContext& context,
    std::shared_ptr<MetalResourcePool> pool, ProviderRegistry& registry, BackendDeviceID device, platforms::apple::AppleEncoderPolicy policy) {
    auto bridge = std::make_shared<Bridge>();
    bridge->pool = pool;
    const auto status = CVMetalTextureCacheCreate(kCFAllocatorDefault, nullptr,
        (__bridge id<MTLDevice>)context.device(), nullptr, &bridge->cache);
    if (status != kCVReturnSuccess || !bridge->cache) {
        return makeError(domain::platform, ErrorCode::unsupported, "Cannot create CVMetalTextureCache");
    }
    auto decoder = std::make_shared<platforms::apple::AppleVideoDecoderFactory>(
        platforms::metal::kMetalDomain, [bridge](const auto& frame) { return bridge->import(frame); });
    auto encoder = std::make_shared<platforms::apple::AppleVideoEncoderFactory>(
        platforms::metal::kMetalDomain, [bridge](const auto& frame) { return bridge->exportImage(frame); }, policy);
    if (Status ok = registry.add<VideoDecoderFactory>("apple.videotoolbox.metal.decode", device, decoder); !ok) return ok;
    if (Status ok = registry.add<VideoEncoderFactory>("apple.videotoolbox.metal.encode", device, encoder); !ok) return ok;
    pool->setP010Allocator([bridge](const auto& descriptor) { return bridge->allocate(descriptor); });
    return success();
}
}  // namespace pano::assembly
