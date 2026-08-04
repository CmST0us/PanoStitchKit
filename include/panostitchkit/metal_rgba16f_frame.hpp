#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

#include "panostitchkit/image16.hpp"
#include "panostitchkit/status.hpp"

namespace panostitchkit {

// GPU 原生帧的物理像素格式。当前封装有意只接受
// MTLPixelFormatRGBA16Float，禁止调用方把 RGBA16Uint/Unorm 或 BGRA8
// 纹理伪装成 ordinary Main10 的 half-float 中间帧。
enum class MetalRgba16FloatPixelFormat : std::uint32_t {
    rgba16_float = 1U,
};

// 对应 MTLTextureUsage 的可移植子集。数值不是 Apple ABI，调用方必须通过
// hasMetalRgba16FloatTextureUsage() 判断能力，不能直接转成 MTLTextureUsage。
enum class MetalRgba16FloatTextureUsage : std::uint32_t {
    none = 0U,
    shader_read = 1U << 0U,
    shader_write = 1U << 1U,
    render_target = 1U << 2U,
};

constexpr MetalRgba16FloatTextureUsage operator|(
    MetalRgba16FloatTextureUsage left,
    MetalRgba16FloatTextureUsage right) noexcept {
    return static_cast<MetalRgba16FloatTextureUsage>(
        static_cast<std::uint32_t>(left) |
        static_cast<std::uint32_t>(right));
}

constexpr MetalRgba16FloatTextureUsage operator&(
    MetalRgba16FloatTextureUsage left,
    MetalRgba16FloatTextureUsage right) noexcept {
    return static_cast<MetalRgba16FloatTextureUsage>(
        static_cast<std::uint32_t>(left) &
        static_cast<std::uint32_t>(right));
}

constexpr bool hasMetalRgba16FloatTextureUsage(
    MetalRgba16FloatTextureUsage actual,
    MetalRgba16FloatTextureUsage required) noexcept {
    return (actual & required) == required;
}

// 一张 Apple GPU 原生 RGBA16Float 纹理及其资源池 lease。
//
// 对象严格 move-only：移动后源对象失效，析构时同时释放对 MTLTexture 的 retain
// 和 owner_lease。资源池必须把“槽仍被占用”的 release token 放进 owner_lease，
// 因而即使池本身仍缓存同一张纹理，也不能在旧帧存活期间把该槽交给下一帧写入。
//
// native Metal 指针仅能通过下方 AppleBridge 借用，不转移所有权。普通调用方只
// 看到尺寸、格式、usage 与 device identity，避免公共 C++ 头依赖 Metal SDK。
class MetalRgba16FloatFrame final {
public:
    MetalRgba16FloatFrame() noexcept;
    ~MetalRgba16FloatFrame();
    MetalRgba16FloatFrame(MetalRgba16FloatFrame&&) noexcept;
    MetalRgba16FloatFrame& operator=(MetalRgba16FloatFrame&&) noexcept;
    MetalRgba16FloatFrame(const MetalRgba16FloatFrame&) = delete;
    MetalRgba16FloatFrame& operator=(const MetalRgba16FloatFrame&) = delete;

    bool valid() const noexcept;
    std::size_t width() const noexcept;
    std::size_t height() const noexcept;
    MetalRgba16FloatPixelFormat pixelFormat() const noexcept;
    MetalRgba16FloatTextureUsage usage() const noexcept;

    // Apple MTLDevice.registryID。0 表示无效帧；同一 GPU 会话只可消费 identity
    // 完全相等的帧，不能跨设备提交纹理。
    std::uint64_t deviceIdentity() const noexcept;

    // 仅供测试 oracle、诊断和显式 CPU 边界使用。生产 GPU-native 主链不应调用；
    // 私有纹理会先通过 blit 精确复制到共享 buffer，再返回紧密 CPU half 位型。
    Result<Rgba16FloatImage> copyToCpu() const;

private:
    struct Impl;
    explicit MetalRgba16FloatFrame(std::unique_ptr<Impl> impl) noexcept;
    std::unique_ptr<Impl> impl_;

    friend class MetalRgba16FloatFrameAppleBridge;
};

// Apple 原生桥接层。retainAppleTexture() 不接管传入指针，但会独立 retain 纹理；
// owner_lease 必须非空，并一直保存到返回 frame 析构。工厂会 fail closed 校验：
// MTLTexture 协议、2D、RGBA16Float、非零尺寸、单 sample/level/slice、非空 device
// identity，以及至少一种受支持 usage。
class MetalRgba16FloatFrameAppleBridge final {
public:
    static Result<MetalRgba16FloatFrame> retainAppleTexture(
        void* native_mtl_texture,
        std::shared_ptr<void> owner_lease);

    // 返回借用的 id<MTLTexture>/id<MTLDevice> 指针，仅在 frame 存活期间有效。
    // 返回值绝不能 release，也不能跨越 frame 生命周期缓存。
    static void* borrowedAppleTexture(
        const MetalRgba16FloatFrame& frame) noexcept;
    static void* borrowedAppleDevice(
        const MetalRgba16FloatFrame& frame) noexcept;
};

}  // namespace panostitchkit
