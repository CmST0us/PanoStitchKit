#pragma once

// 无头 OpenGL ES 上下文：EGL display、ES 3.1 上下文、设备信息与 program 缓存。
//
// 它是所有 GLES kernel 包共用的那一份状态。拆出来的理由与 Metal provider
// 相同：**每个 kernel 包都需要它，但没有一个 kernel 包应该拥有它**。原实现
// 把 display、上下文、十几个 program 和全部渲染操作放进同一个类，结果是加
// 一个 operation 就要动那个类。
//
// display 的获取顺序是 surfaceless（Mesa）→ device（无 X 的 NVIDIA）→ 默认，
// 让同一份实现覆盖容器、无头服务器与桌面会话。compute shader 需要 ES 3.1，
// 不接受降级到 3.0——降级会让 kernel 在链接期才失败，而且错误信息毫无线索。

#include <cstddef>
#include <memory>
#include <string>

#include "pano/core/result.hpp"
#include "pano/platforms/gles/gl_api.hpp"

namespace pano::platforms::gles {

enum class ContextState : std::uint8_t {
    // 还没尝试初始化。
    idle,
    ready,
    // 初始化失败，原因已记录。再次 initialize() 会重试。
    failed,
};

struct DeviceInfo {
    std::string renderer;
    std::string vendor;
    std::string apiVersion;
    std::size_t maxTextureSize = 0;
    std::size_t maxComputeInvocations = 0;
    // llvmpipe / softpipe / swiftshader / swrast 都是 CPU 光栅化实现。
    // 调用方需要据此判断这条链路**不能**当作硬件加速使用——它能跑出正确
    // 结果，但比 host provider 还慢。
    bool softwareRasterizer = false;
};

class GlesContext {
public:
    GlesContext();
    ~GlesContext();
    GlesContext(GlesContext&&) noexcept;
    GlesContext& operator=(GlesContext&&) noexcept;
    GlesContext(const GlesContext&) = delete;
    GlesContext& operator=(const GlesContext&) = delete;

    // 加载入口表、取 display、建 ES 3.1 上下文并 makeCurrent。已就绪时是空操作。
    Status initialize();

    // 释放全部 GL 对象、销毁上下文、关闭库。之后可以重新 initialize()。
    void reset() noexcept;

    ContextState state() const noexcept;
    const DeviceInfo& deviceInfo() const noexcept;
    const GlApi& api() const noexcept;
    // EGL display。DMA-BUF 导入与扩展查询需要它——扩展字符串必须按 display
    // 查，按 EGL_NO_DISPLAY 查到的是客户端扩展，那是另一张表。
    EglDisplay display() const noexcept;

    // 把当前线程切到这个上下文。GL 上下文是线程绑定的，跨线程使用必须显式
    // 切换——静默地在错误线程上调用 GL 是段错误，不是错误码。
    Status makeCurrent();

    // 按名字取 compute program；缓存命中时不重新编译。同名重复注册不同源码
    // 会被拒绝——那多半是名字撞了，而不是有意替换。
    Result<GlUint> computeProgram(const std::string& name, const char* source);
    // 顶点 + 片元 program。
    Result<GlUint> renderProgram(const std::string& name,
                                 const char* vertexSource,
                                 const char* fragmentSource);
    // 已缓存的 program。没编译过时返回 invalidArgument——问一个不存在的名字
    // 是调用方的错，不是设备能力问题。
    Result<GlUint> cachedProgram(const std::string& name) const;
    std::size_t cachedProgramCount() const noexcept;

private:
    struct State;
    std::unique_ptr<State> state_;
};

}  // namespace pano::platforms::gles
