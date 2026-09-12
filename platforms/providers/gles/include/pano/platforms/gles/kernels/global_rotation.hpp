#pragma once

// 全局旋转：把等距柱状全景按一个 3×3 旋转重采样。
//
// 这是第一个搬进 GLES provider 的 kernel 包，也是拆分方式的样板：
//
//   * kernel 只认**纹理**，不认 CPU 图像。上传与读回属于 `transfer.hpp`。
//     旧实现每个 operation 都自带一条 upload→dispatch→readback 全链，结果是
//     调用方手里已经有 GPU 纹理时也得先读回再传上去。
//   * 着色器源码属于 kernel 包，不属于那个装了十几个 operation 的类。
//   * 上下文与资源缓存是**传进来的**，不是 kernel 拥有的。
//
// 着色器里的常量直接取自 `src/metal/global_rotation_fragment.air.ll` 的位型
// （`uintBitsToFloat`），不是数学上的 π——数学 π 高一个 ULP。这些常量本身
// 并不能对齐驱动的三角函数与光栅坐标，经度接缝上的剩余差异仍在记录中。

#include "pano/contracts/global_rotation.hpp"
#include <array>
#include <cstddef>

#include "pano/contracts/image16.hpp"
#include "pano/core/result.hpp"
#include "pano/platforms/gles/context.hpp"
#include "pano/platforms/gles/resource_cache.hpp"

namespace pano::platforms::gles::kernels {

// 行主序的 3×3 旋转。kernel 自己的输入契约，不依赖任何配方的矩阵类型。
// 见 `pano/contracts/global_rotation.hpp`：类型与判据三个后端共用。
// 此前这里默认是**全零**（退化），与 host 的单位阵不一致。
using pano::GlobalRotation3;

// 校验用 contracts 里那一份，见文件头的 using。
using pano::validateGlobalRotation;

// 派发到**调用方给的**输出纹理。流水线里用这一条：执行器已经分配好了输出面，
// 让 kernel 再去 cache 里建一张就多一次全尺寸拷贝，而那张还得有人回收。
Status encodeGlobalRotationInto(GlesContext& context, GlUint target,
                                GlUint inputTexture,
                                const GlobalRotation3& rotation,
                                std::size_t outputWidth,
                                std::size_t outputHeight);

// 派发到已缓存在 cache 里的输出纹理，返回它。调用方负责读回。
Result<GlUint> encodeGlobalRotation(GlesContext& context,
                                   GlesResourceCache& cache, GlUint inputTexture,
                                   const GlobalRotation3& rotation,
                                   std::size_t outputWidth,
                                   std::size_t outputHeight);

// 便利入口：上传、派发、读回。等价性对照与单步调试用它；流水线里应当直接用
// 上面那个，把纹理留在 GPU 上。
Result<Rgba16FloatBuffer> globalRotation(GlesContext& context,
                                         GlesResourceCache& cache,
                                         const Rgba16FloatSpan& input,
                                         const GlobalRotation3& rotation,
                                         std::size_t outputWidth,
                                         std::size_t outputHeight);

}  // namespace pano::platforms::gles::kernels
