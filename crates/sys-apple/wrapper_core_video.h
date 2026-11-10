#include <CoreVideo/CoreVideo.h>

/*
 * <CoreVideo/CVMetalTexture.h> 与 <CoreVideo/CVMetalTextureCache.h> 中的函数和
 * 类型置于 #if defined(__OBJC__) 内，因为参数使用了 id<MTLDevice>、id<MTLTexture>
 * 与 NS_ENUM(NSUInteger, MTLPixelFormat)。它们本身是 CoreVideo 导出的 C 函数，
 * 这里按对应的 C ABI（不透明指针与 uintptr_t）声明。
 */
typedef CVImageBufferRef CVMetalTextureRef;
typedef struct __CVMetalTextureCache *CVMetalTextureCacheRef;

CVReturn CVMetalTextureCacheCreate(
    CFAllocatorRef allocator,
    CFDictionaryRef cacheAttributes,
    void *metalDevice,
    CFDictionaryRef textureAttributes,
    CVMetalTextureCacheRef *cacheOut);

CVReturn CVMetalTextureCacheCreateTextureFromImage(
    CFAllocatorRef allocator,
    CVMetalTextureCacheRef textureCache,
    CVImageBufferRef sourceImage,
    CFDictionaryRef textureAttributes,
    uintptr_t pixelFormat,
    size_t width,
    size_t height,
    size_t planeIndex,
    CVMetalTextureRef *textureOut);

void *CVMetalTextureGetTexture(CVMetalTextureRef image);
