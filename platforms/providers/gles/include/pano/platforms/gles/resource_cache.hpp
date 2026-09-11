#pragma once

// GLES 资源缓存：按槽名复用纹理、帧缓冲与缓冲对象。
//
// 一次渲染会反复取同样形状的中间纹理。每帧新建再销毁既慢，又会让驱动的
// 分配器不停搬家，所以按槽名缓存。
//
// 三类资源的复用规则**不同**，这是这里唯一需要记住的事：
//
//   纹理    描述符必须完全一致才复用。更大的纹理不能当小纹理用——采样坐标
//           会错，而且 glTexStorage2D 建立的是不可变存储，尺寸改不了。
//   帧缓冲  只是个挂载点，没有几何，建一次就一直用。
//   缓冲    够大就复用，只在容量不够时重建。
//
// ## 世代号，以及它替换掉了什么
//
// GL 的名字在删除后会被回收：重建一张纹理，很可能拿回**同一个 GLuint**。
// 任何"我上次上传过这张纹理，内容还在"的缓存都会因此失效却察觉不到。
//
// 旧实现的处理方式是在缓存内部写死两个调用方的槽名——
// `strcmp(slot, "dma.global.trig")`、`strcmp(slot, "ai.warp.threshold.coefficients")`
// ——重建时顺手把它们的内容快照清掉。那让缓存认识了自己的调用方：每加一个
// 需要内容快照的调用方，就要回来改这个类。
//
// 这里每个槽带一个**世代号**，重建时加一，调用方比较世代号就知道这张纹理
// 还是不是上次那张。
//
// **世代号只解决"对象是否重建"，不解决"内容是否当前"。** 描述符没变时纹理
// 会被复用、世代号不变，但内容可能已经换了一份。想省掉重复上传就必须比较
// 内容本身——`maskTexture()` 因此保存上一份样本做精确比较，而不是靠世代号
// 推断。把这两件事混为一谈会让缓存交出一张装着上一帧内容的纹理，而且不报错。

#include <cstddef>
#include <memory>
#include <string>

#include "pano/contracts/warp_mesh.hpp"
#include "pano/core/result.hpp"
#include "pano/platforms/gles/gl_api.hpp"

namespace pano::platforms::gles {

struct TextureDescriptor {
    GlEnum internalFormat = 0;
    std::size_t width = 0;
    std::size_t height = 0;
    // 采样滤波。false 是 NEAREST——整数格式与查表纹理必须用它，线性插值
    // 会把索引插成中间值。
    bool linearFilter = false;

    friend bool operator==(const TextureDescriptor&,
                           const TextureDescriptor&) = default;
};

// 一次取用的结果。generation 在这个槽被重建时加一，从 1 开始。
struct TextureLease {
    GlUint object = 0;
    std::uint64_t generation = 0;
    // 这次调用是否重建了纹理。调用方据此决定要不要重新上传内容。
    bool rebuilt = false;
};

class GlesResourceCache {
public:
    // 缓存不持有 GlApi，只引用它。上下文的生存期覆盖缓存的生存期。
    //
    // 这里**不加锁**：它假定调用方已经持有上下文的锁。GL 上下文本身就是
    // 线程绑定的，一次渲染里的十几次取用本来就在同一个临界区里，在这一层
    // 各加一次锁只是白费。
    explicit GlesResourceCache(const GlApi& api) noexcept;
    ~GlesResourceCache();
    GlesResourceCache(GlesResourceCache&&) noexcept;
    GlesResourceCache& operator=(GlesResourceCache&&) noexcept;
    GlesResourceCache(const GlesResourceCache&) = delete;
    GlesResourceCache& operator=(const GlesResourceCache&) = delete;

    Result<TextureLease> texture(const std::string& slot,
                                 const TextureDescriptor& descriptor);

    // 取一张装着这份覆盖遮罩的纹理。
    //
    // 这是一个**有类型**的入口：缓存知道"这张纹理的内容是这份遮罩"，因此能
    // 自己判断要不要重新上传——保存上一份样本做精确比较，内容没变就跳过。
    // 与旧实现在缓存里写死调用方槽名的做法不同，这里没有任何调用方的名字。
    //
    // 内部格式随 `srgbEncoded` 变：sRGB 编码走 SRGB8_ALPHA8（采样时做 EOTF
    // 再在线性域滤波），否则走 RGBA8 按码值采样。两者混用会让接缝亮度错。
    Result<GlUint> maskTexture(const std::string& slot,
                               const CoverageMaskView& mask);
    Result<GlUint> framebuffer(const std::string& slot);
    // target 是 GL_ARRAY_BUFFER / GL_SHADER_STORAGE_BUFFER 之类的绑定点。
    Result<GlUint> buffer(const std::string& slot, GlEnum target,
                          std::size_t requiredBytes);

    // 上传到已缓存的缓冲。容量不足时会先扩容，扩容后原内容不保留。
    Status uploadBuffer(const std::string& slot, GlEnum target, const void* data,
                        std::size_t bytes);

    // 释放全部对象。上下文必须仍然 current——GL 对象只能在自己的上下文里删。
    void clear() noexcept;

    std::size_t textureCount() const noexcept;
    // 遮罩因内容变化而重新上传的次数。测试用它确认"内容没变时不重传"。
    std::size_t maskUploadCount() const noexcept;
    std::size_t framebufferCount() const noexcept;
    std::size_t bufferCount() const noexcept;

private:
    struct State;
    std::unique_ptr<State> state_;
};

}  // namespace pano::platforms::gles
