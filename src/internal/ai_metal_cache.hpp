#pragma once
#include "panostitchkit/metal_bgra8_frame.hpp"
#import <Metal/Metal.h>
#include <algorithm>
#include <array>
#include <cstring>
#include <map>
#include <mutex>
#include <sstream>
#include <string>

namespace panostitchkit::internal {
// Immutable programs are shared across workers; scratch textures and queues
// stay thread-local. Temporal histories remain exclusively session-owned.
struct AiMetalObjects {
    std::map<std::string, id> objects;
    std::mutex mutex;
    ~AiMetalObjects() {
        for (auto &entry : objects)
            [entry.second release];
    }
    template <class Factory> id get(const std::string &key, Factory create) {
        std::lock_guard<std::mutex> lock(mutex);
        auto found = objects.find(key);
        if (found != objects.end())
            return found->second;
        id value = create(); // create returns an owned (+1) object
        if (value)
            objects.emplace(key, value);
        return value;
    }
};
inline AiMetalObjects &aiMetalObjects() {
    static AiMetalObjects cache;
    return cache;
}
// Keep a bounded working set of stateless scratch textures. Callers get an
// autoreleased retain so eviction cannot invalidate an in-flight operation.
struct AiTextureSlots {
    std::map<std::string, id<MTLTexture>> textures;
    std::size_t bytes = 0;
    void clear() {
        for (auto &entry : textures)
            [entry.second release];
        textures.clear();
        bytes = 0;
    }
    ~AiTextureSlots() { clear(); }
};
inline id<MTLTexture> aiMetalTexture(id<MTLDevice> device, MTLTextureDescriptor *d,
                                     const char *file, unsigned line, unsigned slot) {
    static thread_local AiTextureSlots cache;
    std::ostringstream key;
    key << file << '/' << line << '/' << slot;
    auto found = cache.textures.find(key.str());
    if (found != cache.textures.end()) {
        auto t = found->second;
        if (t.device == device && t.width == d.width && t.height == d.height &&
            t.depth == d.depth && t.arrayLength == d.arrayLength &&
            t.mipmapLevelCount == d.mipmapLevelCount && t.pixelFormat == d.pixelFormat &&
            t.textureType == d.textureType && t.sampleCount == d.sampleCount &&
            t.storageMode == d.storageMode && t.cpuCacheMode == d.cpuCacheMode &&
            t.usage == d.usage)
            return [[t retain] autorelease];
        cache.bytes -= t.allocatedSize;
        [t release];
        cache.textures.erase(found);
    }
    auto t = [device newTextureWithDescriptor:d];
    if (!t)
        return nil;
    constexpr std::size_t limit = 512ULL * 1024 * 1024;
    if (t.allocatedSize > limit)
        return [t autorelease];
    if (cache.bytes + t.allocatedSize > limit)
        cache.clear();
    cache.bytes += t.allocatedSize;
    cache.textures.emplace(key.str(), t);
    return [[t retain] autorelease];
}
// Returned frames may be retained by callers across subsequent calls. A lease
// keeps their slots busy; only unleased textures can be reused. Oversized or
// excess outputs receive independent allocations instead of growing the cache.
inline Result<MetalBgra8UnormFrame> aiMetalOutputFrame(id<MTLDevice> device,
                                                       MTLTextureDescriptor *descriptor) {
    struct Pool {
        std::mutex mutex;
        std::array<id<MTLTexture>, 4> textures{};
        std::array<bool, 4> busy{};
        ~Pool() {
            for (auto texture : textures)
                [texture release];
        }
    };
    struct Lease {
        std::shared_ptr<Pool> pool;
        std::size_t slot;
        Lease(std::shared_ptr<Pool> p, std::size_t s) : pool(std::move(p)), slot(s) {}
        Lease(const Lease &) = delete;
        ~Lease() {
            std::lock_guard<std::mutex> lock(pool->mutex);
            pool->busy[slot] = false;
        }
    };
    static thread_local auto pool = std::make_shared<Pool>();
    id<MTLTexture> texture = nil;
    std::shared_ptr<void> lease;
    if (descriptor.width * descriptor.height * 4 <= 32ULL * 1024 * 1024) {
        std::lock_guard<std::mutex> lock(pool->mutex);
        for (std::size_t i = 0; i < pool->textures.size(); ++i)
            if (!pool->busy[i]) {
                auto &cached = pool->textures[i];
                if (cached && (cached.device != device || cached.width != descriptor.width ||
                               cached.height != descriptor.height ||
                               cached.pixelFormat != descriptor.pixelFormat ||
                               cached.usage != descriptor.usage ||
                               cached.storageMode != descriptor.storageMode)) {
                    [cached release];
                    cached = nil;
                }
                if (!cached)
                    cached = [device newTextureWithDescriptor:descriptor];
                if (!cached)
                    return Status::error(ErrorCode::unsupported,
                                         "GPU output texture allocation failed");
                lease = std::make_shared<Lease>(pool, i);
                pool->busy[i] = true;
                texture = cached;
                break;
            }
    }
    if (!texture) {
        texture = [[device newTextureWithDescriptor:descriptor] autorelease];
        lease = std::make_shared<int>(0);
    }
    if (!texture)
        return Status::error(ErrorCode::unsupported, "GPU output texture allocation failed");
    return MetalBgra8UnormFrameAppleBridge::retainAppleTexture(static_cast<void *>(texture),
                                                               std::move(lease));
}
inline id<MTLCommandQueue> aiMetalQueue(id<MTLDevice> device) {
    std::ostringstream key;
    key << "queue/" << (void *)device;
    static thread_local AiMetalObjects queues;
    return (id<MTLCommandQueue>)queues.get(key.str(),
                                           [&]() -> id { return [device newCommandQueue]; });
}
inline bool aiMetalUpload(id<MTLDevice> device, id<MTLCommandQueue> queue, id<MTLTexture> texture,
                          const void *input, std::size_t source_stride) {
    // For small statistics textures the extra GPU submission costs more than
    // direct upload. Reserve blits for multi-megabyte panorama/seam images.
    if (texture.width * texture.height * 4 < 4ULL * 1024 * 1024) {
        [texture replaceRegion:MTLRegionMake2D(0, 0, texture.width, texture.height)
                   mipmapLevel:0
                     withBytes:input
                   bytesPerRow:source_stride];
        return true;
    }
    struct Scratch {
        id<MTLBuffer> buffer = nil;
        ~Scratch() { [buffer release]; }
    };
    static thread_local Scratch scratch;
    const std::size_t row_bytes = texture.width * 4; // RGBA8/BGRA8 callers only
    const std::size_t alignment = std::max<std::size_t>(
        256, [device minimumLinearTextureAlignmentForPixelFormat:texture.pixelFormat]);
    const std::size_t stride = (row_bytes + alignment - 1) / alignment * alignment;
    const std::size_t length = stride * texture.height;
    if (!scratch.buffer || scratch.buffer.device != device || scratch.buffer.length < length) {
        [scratch.buffer release];
        scratch.buffer = [device newBufferWithLength:length options:MTLResourceStorageModeShared];
    }
    if (!scratch.buffer)
        return false;
    auto *destination = static_cast<unsigned char *>(scratch.buffer.contents);
    auto *source = static_cast<const unsigned char *>(input);
    for (std::size_t y = 0; y < texture.height; ++y)
        std::memcpy(destination + y * stride, source + y * source_stride, row_bytes);
    auto command = [queue commandBuffer];
    auto blit = [command blitCommandEncoder];
    if (!command || !blit)
        return false;
    [blit copyFromBuffer:scratch.buffer
               sourceOffset:0
          sourceBytesPerRow:stride
        sourceBytesPerImage:length
                 sourceSize:MTLSizeMake(texture.width, texture.height, 1)
                  toTexture:texture
           destinationSlice:0
           destinationLevel:0
          destinationOrigin:MTLOriginMake(0, 0, 0)];
    [blit endEncoding];
    [command commit];
    [command waitUntilCompleted];
    return command.status == MTLCommandBufferStatusCompleted;
}
// getBytes on a render-optimized texture can perform CPU layout conversion.
// A GPU blit produces linear shared bytes; the CPU only copies contiguous rows.
inline bool aiMetalReadback(id<MTLDevice> device, id<MTLCommandQueue> queue, id<MTLTexture> texture,
                            void *output, std::size_t row_bytes) {
    struct Scratch {
        id<MTLBuffer> buffer = nil;
        ~Scratch() { [buffer release]; }
    };
    static thread_local Scratch scratch;
    const std::size_t alignment = std::max<std::size_t>(
        256, [device minimumLinearTextureAlignmentForPixelFormat:texture.pixelFormat]);
    const std::size_t stride = (row_bytes + alignment - 1) / alignment * alignment;
    const std::size_t length = stride * texture.height;
    if (!scratch.buffer || scratch.buffer.device != device || scratch.buffer.length < length) {
        [scratch.buffer release];
        scratch.buffer = [device newBufferWithLength:length options:MTLResourceStorageModeShared];
    }
    if (!scratch.buffer)
        return false;
    auto command = [queue commandBuffer];
    auto blit = [command blitCommandEncoder];
    if (!command || !blit)
        return false;
    [blit copyFromTexture:texture
                     sourceSlice:0
                     sourceLevel:0
                    sourceOrigin:MTLOriginMake(0, 0, 0)
                      sourceSize:MTLSizeMake(texture.width, texture.height, 1)
                        toBuffer:scratch.buffer
               destinationOffset:0
          destinationBytesPerRow:stride
        destinationBytesPerImage:length];
    [blit endEncoding];
    [command commit];
    [command waitUntilCompleted];
    if (command.status != MTLCommandBufferStatusCompleted)
        return false;
    auto *destination = static_cast<unsigned char *>(output);
    auto *source = static_cast<const unsigned char *>(scratch.buffer.contents);
    for (std::size_t y = 0; y < texture.height; ++y)
        std::memcpy(destination + y * row_bytes, source + y * stride, row_bytes);
    return true;
}
inline id<MTLLibrary> aiMetalLibrary(id<MTLDevice> device, const char *source,
                                     MTLCompileOptions *options, NSError **error) {
    // Sources are static literals in these AI modules, never caller-owned text.
    std::ostringstream key;
    key << "library/" << (void *)device << '/' << (const void *)source << '/'
        << options.languageVersion << '/' << options.fastMathEnabled;
    return (id<MTLLibrary>)aiMetalObjects().get(key.str(), [&]() -> id {
        return [device newLibraryWithSource:[NSString stringWithUTF8String:source]
                                    options:options
                                      error:error];
    });
}
inline id<MTLFunction> aiMetalFunction(id<MTLLibrary> library, NSString *name) {
    if (!library || !name)
        return nil;
    std::ostringstream key;
    key << "function/" << (void *)library << '/' << name.UTF8String;
    return (id<MTLFunction>)aiMetalObjects().get(
        key.str(), [&]() -> id { return [library newFunctionWithName:name]; });
}
inline id<MTLComputePipelineState> aiMetalCompute(id<MTLDevice> device, id<MTLLibrary> library,
                                                  id<MTLFunction> function, NSError **error) {
    if (!function)
        return nil;
    std::ostringstream key;
    key << "compute/" << (void *)device << '/' << (void *)library << '/'
        << function.name.UTF8String;
    return (id<MTLComputePipelineState>)aiMetalObjects().get(key.str(), [&]() -> id {
        return [device newComputePipelineStateWithFunction:function error:error];
    });
}
inline id<MTLRenderPipelineState> aiMetalRender(id<MTLDevice> device, id<MTLLibrary> library,
                                                MTLRenderPipelineDescriptor *descriptor,
                                                NSError **error) {
    // These AI passes use vertex_id, no depth/stencil, blending or multisampling.
    // Bypass the cache for other descriptor contracts rather than aliasing them.
    bool simple = descriptor.vertexDescriptor == nil && descriptor.rasterSampleCount == 1 &&
                  descriptor.depthAttachmentPixelFormat == MTLPixelFormatInvalid &&
                  descriptor.stencilAttachmentPixelFormat == MTLPixelFormatInvalid &&
                  !descriptor.alphaToCoverageEnabled && !descriptor.alphaToOneEnabled &&
                  descriptor.rasterizationEnabled;
    for (unsigned i = 0; i < 8; ++i)
        simple = simple && !descriptor.colorAttachments[i].blendingEnabled &&
                 descriptor.colorAttachments[i].writeMask == MTLColorWriteMaskAll;
    if (!simple)
        return [[device newRenderPipelineStateWithDescriptor:descriptor error:error] autorelease];
    if (!descriptor.vertexFunction || !descriptor.fragmentFunction)
        return nil;
    std::ostringstream key;
    key << "render/" << (void *)device << '/' << (void *)library << '/'
        << descriptor.vertexFunction.name.UTF8String << '/'
        << descriptor.fragmentFunction.name.UTF8String;
    for (unsigned i = 0; i < 8; ++i)
        key << '/' << descriptor.colorAttachments[i].pixelFormat;
    return (id<MTLRenderPipelineState>)aiMetalObjects().get(key.str(), [&]() -> id {
        return [device newRenderPipelineStateWithDescriptor:descriptor error:error];
    });
}
} // namespace panostitchkit::internal
