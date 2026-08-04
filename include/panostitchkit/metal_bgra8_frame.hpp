#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

#include "panostitchkit/status.hpp"

namespace panostitchkit {

// GPU 原生 BGRA8 seam 的物理像素格式。该类型只接受
// MTLPixelFormatBGRA8Unorm；BGRA8Unorm_sRGB、RGBA8 或其他格式必须明确
// 转换后才能进入普通并行 AI 拼接。
enum class MetalBgra8UnormPixelFormat : std::uint32_t {
    bgra8_unorm = 1U,
};

// 对应 MTLTextureUsage 的可移植子集。枚举值不是 Apple ABI，调用方必须通过
// hasMetalBgra8UnormTextureUsage() 检查能力，不能直接转换成 MTLTextureUsage。
enum class MetalBgra8UnormTextureUsage : std::uint32_t {
    none = 0U,
    shader_read = 1U << 0U,
    shader_write = 1U << 1U,
    render_target = 1U << 2U,
};

constexpr MetalBgra8UnormTextureUsage operator|(
    MetalBgra8UnormTextureUsage left,
    MetalBgra8UnormTextureUsage right) noexcept {
    return static_cast<MetalBgra8UnormTextureUsage>(
        static_cast<std::uint32_t>(left) |
        static_cast<std::uint32_t>(right));
}

constexpr MetalBgra8UnormTextureUsage operator&(
    MetalBgra8UnormTextureUsage left,
    MetalBgra8UnormTextureUsage right) noexcept {
    return static_cast<MetalBgra8UnormTextureUsage>(
        static_cast<std::uint32_t>(left) &
        static_cast<std::uint32_t>(right));
}

constexpr bool hasMetalBgra8UnormTextureUsage(
    MetalBgra8UnormTextureUsage actual,
    MetalBgra8UnormTextureUsage required) noexcept {
    return (actual & required) == required;
}

// 一张 Apple GPU 原生 BGRA8Unorm 纹理及其资源池 lease。
//
// 对象严格 move-only：移动后源对象失效；析构时释放本对象独立持有的
// MTLTexture retain，并同时释放 owner_lease。资源池必须把槽位占用令牌放入
// owner_lease，避免仍被 PanoRect/AiSep/Cylinder 使用的纹理被下一帧覆盖。
//
// 原生 Metal 指针只能通过 AppleBridge 临时借用。普通 C++ 调用方只看到尺寸、
// usage 与 device identity，公共头不依赖 Metal SDK。
class MetalBgra8UnormFrame final {
public:
    MetalBgra8UnormFrame() noexcept;
    ~MetalBgra8UnormFrame();
    MetalBgra8UnormFrame(MetalBgra8UnormFrame&&) noexcept;
    MetalBgra8UnormFrame& operator=(MetalBgra8UnormFrame&&) noexcept;
    MetalBgra8UnormFrame(const MetalBgra8UnormFrame&) = delete;
    MetalBgra8UnormFrame& operator=(const MetalBgra8UnormFrame&) = delete;

    bool valid() const noexcept;
    std::size_t width() const noexcept;
    std::size_t height() const noexcept;
    MetalBgra8UnormPixelFormat pixelFormat() const noexcept;
    MetalBgra8UnormTextureUsage usage() const noexcept;

    // Apple MTLDevice.registryID。0 表示无效帧；消费者还必须核对原生
    // id<MTLDevice> identity，不能仅凭相同 registryID 跨对象/设备提交纹理。
    std::uint64_t deviceIdentity() const noexcept;

private:
    struct Impl;
    explicit MetalBgra8UnormFrame(std::unique_ptr<Impl> impl) noexcept;
    std::unique_ptr<Impl> impl_;

    friend class MetalBgra8UnormFrameAppleBridge;
};

// Apple 原生桥接层。retainAppleTexture() 不接管传入指针，但会为返回 frame
// 独立 retain 一次纹理；owner_lease 必须非空并保持到 frame 析构。
// 工厂 fail closed 校验 MTLTexture、单层单采样 2D、BGRA8Unorm、非零尺寸、
// 非空 device identity，以及至少一种受支持 usage。
class MetalBgra8UnormFrameAppleBridge final {
public:
    static Result<MetalBgra8UnormFrame> retainAppleTexture(
        void* native_mtl_texture,
        std::shared_ptr<void> owner_lease);

    // 返回值是借用的 id<MTLTexture>/id<MTLDevice>，仅在 frame 存活期间有效；
    // 调用方不得 release，也不得跨越 frame 生命周期缓存。
    static void* borrowedAppleTexture(
        const MetalBgra8UnormFrame& frame) noexcept;
    static void* borrowedAppleDevice(
        const MetalBgra8UnormFrame& frame) noexcept;
};

}  // namespace panostitchkit
