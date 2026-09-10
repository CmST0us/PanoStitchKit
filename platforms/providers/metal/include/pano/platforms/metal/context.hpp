#pragma once

// Metal 设备上下文：设备、命令队列、着色器库与管线缓存。
//
// 它是所有 kernel 包共用的那一份状态。拆出来的理由是**每个 kernel 包都需要
// 它，但没有一个 kernel 包应该拥有它**——原实现把设备、队列、缓存和十几个
// 渲染操作放在同一个类里，结果是加一个 operation 就要动那个类。
//
// 框架用 dlopen 打开而不是链接：这样"系统上没有 Metal"是一个可以返回的
// 结果，而不是启动时的动态链接失败。
//
// 生存期有一条硬性顺序：Metal 对象必须在 dlclose 之前释放。析构函数按这个
// 顺序做，调用方不需要知道。

#include <cstddef>
#include <memory>
#include <string>

#include "pano/core/result.hpp"
#include "pano/platforms/metal/objc_runtime.hpp"

namespace pano::platforms::metal {

enum class ContextState : std::uint8_t {
    // 还没尝试初始化。
    idle,
    ready,
    // 初始化失败，且失败原因已记录。再次 initialize() 会重试。
    failed,
};

class MetalContext {
public:
    MetalContext();
    ~MetalContext();
    MetalContext(MetalContext&&) noexcept;
    MetalContext& operator=(MetalContext&&) noexcept;
    MetalContext(const MetalContext&) = delete;
    MetalContext& operator=(const MetalContext&) = delete;

    // 打开框架、创建设备与队列、编译着色器库。已就绪时是空操作。
    Status initialize(const std::string& shaderSource);

    // 释放全部 Metal 对象并关闭框架。之后可以重新 initialize()。
    void reset() noexcept;

    ContextState state() const noexcept;
    // 设备名。未就绪时为空串。
    std::string deviceName() const;

    const ObjcRuntime& runtime() const noexcept;
    void* device() const noexcept;
    void* commandQueue() const noexcept;
    void* library() const noexcept;

    // 按函数名取计算管线，缓存命中时不重新编译。
    Result<void*> computePipeline(const std::string& functionName);
    std::size_t cachedPipelineCount() const noexcept;

private:
    struct State;
    std::unique_ptr<State> state_;
};

}  // namespace pano::platforms::metal
