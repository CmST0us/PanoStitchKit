#pragma once

// Metal 的 compute 通道：编码一次 dispatch。
//
// 与 `render_pass.hpp` 并列。之前迁过来的三个 kernel 都是 render pipeline，所以
// provider 里一直没有这条路径；P010 转换是第一个 compute kernel。
//
// ## 线程组大小不是随便选的
//
// 取 `maxTotalThreadsPerThreadgroup` 与 `threadExecutionWidth` 组合出的那一组：
// 宽度取执行宽度（与 SIMD 宽度对齐，否则每个线程组都有一截空转），高度取剩下的
// 商。写死 8×8 在执行宽度是 32 的设备上会让每个线程组只用四分之一的 SIMD 通道
// ——不报错，只是慢四倍。
//
// `dispatchThreads:` 按**元素数**而不是线程组数派发，驱动自己算边界；kernel 里
// 仍要判越界，因为线程组会被补齐到整数倍。

#include <cstddef>
#include <span>

#include "pano/core/result.hpp"
#include "pano/platforms/metal/objc_runtime.hpp"

namespace pano::platforms::metal {

struct ComputeDispatch {
    void* pipeline = nullptr;
    // 按绑定序号排列。空槽用 nullptr 占位——编号错位不报错，只会让 kernel 采到
    // 别人的纹理。
    std::span<void* const> textures;
    // 常量缓冲，绑到 buffer(0)。为空时不绑。
    const void* constants = nullptr;
    std::size_t constantsSize = 0;
    // 派发的元素数（不是线程组数）。
    std::size_t width = 0;
    std::size_t height = 0;
    // Device buffers start at buffer(1); buffer(0) remains the constants slot.
    std::span<void* const> buffers;
};

// 把一次 dispatch 编进给定的 command buffer。**不提交**——调用方可能要在同一个
// command buffer 里串接多级。
Status encodeCompute(const ObjcRuntime& runtime, void* commandBuffer,
                     const ComputeDispatch& dispatch);

}  // namespace pano::platforms::metal
