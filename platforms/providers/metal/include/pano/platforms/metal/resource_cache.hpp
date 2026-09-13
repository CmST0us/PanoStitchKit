#pragma once

// 按槽位复用的 Metal 纹理与缓冲。
//
// 渲染每一帧都需要同样几张中间纹理。每帧重新分配会让 GPU 驱动反复做页表
// 工作，而尺寸和格式在整段视频里几乎不变——所以按**槽位名**缓存，几何或
// 格式变了才重建。
//
// 缓冲的复用规则与纹理**不同**：缓冲只在容量不够时重建，够大就直接用。
// 纹理不能这样——一张更大的纹理不能当作小纹理用，采样坐标会错。
//
// 这个缓存不加锁：它假定调用方已经持有上下文的锁。把锁放在这一层会让
// 一次渲染里的十几次取用各加一次锁，而它们本来就在同一个临界区里。

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>

#include "pano/core/result.hpp"
#include "pano/platforms/metal/objc_runtime.hpp"

namespace pano::platforms::metal {

// Returns an autoreleased, non-owning MTLBuffer only for complete aligned pages
// on a unified-memory device; nullptr selects the copying fallback. Caller must
// keep the backing allocation alive until all encoded work completes and have an
// autorelease pool. No pointer rounding or reading beyond the supplied extent.
void* borrowSharedBuffer(const ObjcRuntime&, void* device, const void* data, std::size_t bytes);

// MTLStorageMode 与 MTLTextureUsage 的稳定数值。
inline constexpr std::size_t kStorageModeShared = 0U;
inline constexpr std::size_t kStorageModePrivate = 2U;
inline constexpr std::size_t kTextureUsageShaderRead = 1U;
inline constexpr std::size_t kTextureUsageShaderWrite = 2U;
inline constexpr std::size_t kTextureUsageRenderTarget = 4U;

struct TextureDescriptor {
    std::size_t width = 0;
    std::size_t height = 0;
    std::size_t pixelFormat = 0;
    std::size_t usage = kTextureUsageShaderRead;
    std::size_t storageMode = kStorageModeShared;

    friend bool operator==(const TextureDescriptor&,
                           const TextureDescriptor&) noexcept = default;
};

class MetalResourceCache {
public:
    MetalResourceCache(const ObjcRuntime& runtime, void* device) noexcept
        : runtime_(&runtime), device_(device) {}
    ~MetalResourceCache() { clear(); }

    MetalResourceCache(const MetalResourceCache&) = delete;
    MetalResourceCache& operator=(const MetalResourceCache&) = delete;
    MetalResourceCache(MetalResourceCache&&) noexcept;
    MetalResourceCache& operator=(MetalResourceCache&&) noexcept;

    // 取一张纹理。描述符与缓存中的完全一致时复用，否则重建。
    Result<void*> texture(const std::string& slot,
                          const TextureDescriptor& descriptor);

    struct MappedBuffer {
        void* buffer = nullptr;
        // shared 存储的可写首地址。
        void* contents = nullptr;
    };

    // 取一个至少 requiredSize 字节的缓冲。够大就复用，不缩小。
    Result<MappedBuffer> buffer(const std::string& slot,
                                std::size_t requiredSize);

    // 取缓冲并写入内容。
    Status uploadBuffer(const std::string& slot, const void* bytes,
                        std::size_t size);

    // 取纹理并整幅写入。usage 固定为 shaderRead——上传目标就是给着色器读的。
    Result<void*> uploadTexture(const std::string& slot, std::size_t width,
                                std::size_t height, std::size_t pixelFormat,
                                const void* bytes, std::size_t bytesPerRow);

    void clear() noexcept;
    std::size_t textureCount() const noexcept { return textures_.size(); }
    std::size_t bufferCount() const noexcept { return buffers_.size(); }

private:
    struct CachedTexture {
        void* object = nullptr;
        TextureDescriptor descriptor;
    };
    struct CachedBuffer {
        void* object = nullptr;
        std::size_t capacity = 0;
    };

    void* createTexture(const TextureDescriptor& descriptor) const;

    const ObjcRuntime* runtime_ = nullptr;
    void* device_ = nullptr;
    std::map<std::string, CachedTexture> textures_;
    std::map<std::string, CachedBuffer> buffers_;
};

}  // namespace pano::platforms::metal
