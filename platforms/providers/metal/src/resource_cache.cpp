#include "pano/platforms/metal/resource_cache.hpp"
#include "pano/core/profile.hpp"

#include <cstring>
#include <utility>
#if defined(__APPLE__)
#include <unistd.h>
#endif

namespace pano::platforms::metal {

void* borrowSharedBuffer(const ObjcRuntime& runtime, void* device, const void* data, std::size_t bytes) {
#if defined(__APPLE__)
    const auto page = static_cast<std::size_t>(getpagesize());
    if (!data || !bytes || reinterpret_cast<std::uintptr_t>(data) % page || bytes % page ||
        !runtime.send<bool>(device, "hasUnifiedMemory")) return nullptr;
    auto buffer = runtime.send<void*>(device, "newBufferWithBytesNoCopy:length:options:deallocator:",
        const_cast<void*>(data), bytes, std::size_t{0}, static_cast<void*>(nullptr));
    if (buffer) {
        runtime.send<void*>(buffer, "autorelease");
        if (ProfileScope::enabled()) std::fprintf(stderr, "PANO_SHARED_BUFFER\t%zu\n", bytes);
    }
    return buffer;
#else
    (void)runtime; (void)device; (void)data; (void)bytes;
    return nullptr;
#endif
}

MetalResourceCache::MetalResourceCache(MetalResourceCache&& other) noexcept
    : runtime_(other.runtime_),
      device_(other.device_),
      textures_(std::move(other.textures_)),
      buffers_(std::move(other.buffers_)) {
    other.textures_.clear();
    other.buffers_.clear();
}

MetalResourceCache& MetalResourceCache::operator=(
    MetalResourceCache&& other) noexcept {
    if (this == &other) return *this;
    clear();
    runtime_ = other.runtime_;
    device_ = other.device_;
    textures_ = std::move(other.textures_);
    buffers_ = std::move(other.buffers_);
    other.textures_.clear();
    other.buffers_.clear();
    return *this;
}

void* MetalResourceCache::createTexture(
    const TextureDescriptor& descriptor) const {
    void* descriptorClass = runtime_->objectClass("MTLTextureDescriptor");
    if (descriptorClass == nullptr) return nullptr;
    void* handle = runtime_->send<void*>(
        descriptorClass,
        "texture2DDescriptorWithPixelFormat:width:height:mipmapped:",
        descriptor.pixelFormat, descriptor.width, descriptor.height,
        static_cast<signed char>(0));
    if (handle == nullptr) return nullptr;
    runtime_->send<void>(handle, "setUsage:", descriptor.usage);
    runtime_->send<void>(handle, "setStorageMode:", descriptor.storageMode);
    return runtime_->send<void*>(device_, "newTextureWithDescriptor:", handle);
}

Result<void*> MetalResourceCache::texture(
    const std::string& slot, const TextureDescriptor& descriptor) {
    if (device_ == nullptr) {
        return makeError(domain::platform, ErrorCode::notReady,
                         "Metal 设备尚未就绪");
    }
    if (descriptor.width == 0 || descriptor.height == 0) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "纹理槽位 " + slot + " 的尺寸为零");
    }
    const auto existing = textures_.find(slot);
    // 描述符必须**完全一致**才复用：更大的纹理不能当小纹理用，
    // 采样坐标会错。
    if (existing != textures_.end() && existing->second.object != nullptr &&
        existing->second.descriptor == descriptor) {
        return existing->second.object;
    }

    void* created = createTexture(descriptor);
    if (created == nullptr) {
        return makeError(domain::platform, ErrorCode::insufficientMemory,
                         "Metal 无法分配纹理槽位 " + slot);
    }
    if (existing != textures_.end()) {
        if (existing->second.object != nullptr) {
            runtime_->send<void>(existing->second.object, "release");
        }
        existing->second = CachedTexture{created, descriptor};
    } else {
        textures_.emplace(slot, CachedTexture{created, descriptor});
    }
    return created;
}

Result<MetalResourceCache::MappedBuffer> MetalResourceCache::buffer(
    const std::string& slot, std::size_t requiredSize) {
    if (device_ == nullptr) {
        return makeError(domain::platform, ErrorCode::notReady,
                         "Metal 设备尚未就绪");
    }
    if (requiredSize == 0) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "缓冲槽位不接受零字节：" + slot);
    }
    auto existing = buffers_.find(slot);
    // 缓冲够大就复用——它没有几何，只有容量。
    if (existing == buffers_.end() || existing->second.object == nullptr ||
        existing->second.capacity < requiredSize) {
        void* created = runtime_->send<void*>(
            device_, "newBufferWithLength:options:", requiredSize,
            kStorageModeShared);
        if (created == nullptr) {
            return makeError(domain::platform, ErrorCode::insufficientMemory,
                             "Metal 无法分配缓冲槽位 " + slot);
        }
        if (existing != buffers_.end()) {
            if (existing->second.object != nullptr) {
                runtime_->send<void>(existing->second.object, "release");
            }
            existing->second = CachedBuffer{created, requiredSize};
        } else {
            existing =
                buffers_.emplace(slot, CachedBuffer{created, requiredSize})
                    .first;
        }
    }
    MappedBuffer mapped;
    mapped.buffer = existing->second.object;
    mapped.contents = runtime_->send<void*>(mapped.buffer, "contents");
    if (mapped.contents == nullptr) {
        return makeError(domain::platform, ErrorCode::internalError,
                         "shared 缓冲没有可写的 contents：" + slot);
    }
    return mapped;
}

Status MetalResourceCache::uploadBuffer(const std::string& slot,
                                        const void* bytes, std::size_t size) {
    if (bytes == nullptr) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "缓冲上传缺少数据：" + slot);
    }
    Result<MappedBuffer> mapped = buffer(slot, size);
    if (!mapped) return std::move(mapped).error();
    std::memcpy(mapped.value().contents, bytes, size);
    return success();
}

Result<void*> MetalResourceCache::uploadTexture(
    const std::string& slot, std::size_t width, std::size_t height,
    std::size_t pixelFormat, const void* bytes, std::size_t bytesPerRow) {
    if (bytes == nullptr || bytesPerRow == 0) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "纹理上传缺少数据：" + slot);
    }
    TextureDescriptor descriptor;
    descriptor.width = width;
    descriptor.height = height;
    descriptor.pixelFormat = pixelFormat;
    descriptor.usage = kTextureUsageShaderRead;
    Result<void*> handle = texture(slot, descriptor);
    if (!handle) return handle;
    const MtlRegion region = region2d(width, height);
    runtime_->send<void>(handle.value(),
                         "replaceRegion:mipmapLevel:withBytes:bytesPerRow:",
                         region, static_cast<std::size_t>(0), bytes,
                         bytesPerRow);
    return handle;
}

void MetalResourceCache::clear() noexcept {
    if (runtime_ == nullptr) return;
    for (auto& entry : textures_) {
        if (entry.second.object != nullptr) {
            runtime_->send<void>(entry.second.object, "release");
        }
    }
    textures_.clear();
    for (auto& entry : buffers_) {
        if (entry.second.object != nullptr) {
            runtime_->send<void>(entry.second.object, "release");
        }
    }
    buffers_.clear();
}

}  // namespace pano::platforms::metal
