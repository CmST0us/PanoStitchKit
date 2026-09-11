#pragma once

// 渲染通道与命令提交的最小封装。
//
// 这几个动作每个渲染 kernel 都要做一遍：建 pass descriptor、拿 encoder、
// 提交并等待。旧实现把它们和十几个 operation 写在同一个类里，于是每个
// operation 都重复一次同样的 objc_msgSend 序列。
//
// loadAction 固定为 dontCare、storeAction 固定为 store：这些 kernel 都整幅
// 覆盖输出，清屏是白花的带宽。**这一点不能随手改**——旧实现里有着色器在被
// 抑制的样本上写 `float4(0)` 而不是 discard，正是靠"输出被完全覆盖"这个前提
// 才不受 clear color 影响。

#include <cstddef>
#include <span>

#include "pano/core/result.hpp"
#include "pano/platforms/metal/objc_runtime.hpp"

namespace pano::platforms::metal {

inline constexpr unsigned long long kLoadActionDontCare = 0ULL;
inline constexpr unsigned long long kStoreActionStore = 1ULL;
inline constexpr unsigned long long kPrimitiveTypeTriangle = 3ULL;
inline constexpr unsigned long long kPrimitiveTypeTriangleStrip = 4ULL;
inline constexpr unsigned long long kIndexTypeUInt16 = 0ULL;
inline constexpr unsigned long long kIndexTypeUInt32 = 1ULL;

// 建一个只有 color attachment 的渲染通道描述符。返回的是 autoreleased 对象，
// 调用方必须在同一个 AutoreleasePool 作用域内用完。
Result<void*> makeColorRenderPass(const ObjcRuntime& runtime,
                                  std::span<void* const> colorTextures);

// 提交命令缓冲并等待完成，把 GPU 侧的错误带出来。
Status commitAndWait(const ObjcRuntime& runtime, void* commandBuffer,
                     const char* label);

}  // namespace pano::platforms::metal
