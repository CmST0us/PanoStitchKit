#pragma once

// 全局旋转（Metal 渲染路径）：把等距柱状全景按一个 3×3 旋转重采样。
//
// 与 GLES 那条的对应关系要说清：GLES 用 compute + imageStore，Metal 用**渲染
// 管线**——顶点着色器铺一张 240×120 的网格，片元着色器采样。两者不是同一个
// 算法的两种写法，输出也不保证逐位相同；各自与自己那侧的旧实现对照。
//
// 240×120 这个尺寸不是随便取的：1.2.11 的 valid-innate host 把
// `getInnateMeta(240)` 的 240×120 字段经 context+0x140 交给
// initCylinderRotate，网格密度由此固定。改了它采样落点就会变。
//
// 着色器来自**预编译 AIR 数据**，由调用方传入——AIR 是数据，provider 只接受
// 字节，不依赖某个构建目标生成的头文件。

#include "pano/contracts/global_rotation.hpp"
#include <array>
#include <cstddef>
#include <span>

#include "pano/contracts/image16.hpp"
#include "pano/core/result.hpp"
#include "pano/platforms/metal/context.hpp"
#include "pano/platforms/metal/resource_cache.hpp"

namespace pano::platforms::metal::kernels {

// 行主序的 3×3 旋转。kernel 自己的输入契约。
// 见 `pano/contracts/global_rotation.hpp`：类型与判据三个后端共用。
// 此前这里默认是**全零**（退化），与 host 的单位阵不一致。
using pano::GlobalRotation3;

// 着色器库与函数名。库由 `MetalContext::addLibraryFromData` 注册。
inline constexpr const char* kGlobalRotationLibrary = "global_rotation";
inline constexpr const char* kGlobalRotationVertex = "psk_global_rotation_vertex";
inline constexpr const char* kGlobalRotationFragment =
    "psk_global_rotation_fragment";

// 注册 AIR 并建好渲染管线。重复调用是幂等的。
Status prepareGlobalRotation(MetalContext& context, std::span<const std::byte> air);

// 用 provider **内建**的那一份 AIR 注册并建管线。产品路径用这一条：调用方手里
// 没有 AIR，而那份 AIR 是这个 kernel 自己的东西（构建期从两份 `.air.ll` 汇成
// metallib 再嵌进来，见 provider 的 CMakeLists）。
//
// 重复调用幂等。构建时没有 Metal 离线工具（air-as / metallib）时如实返回
// unsupported——那时只有上面那条"调用方自己给 AIR"可用。
Status prepareGlobalRotation(MetalContext& context);

// 校验用 contracts 里那一份，见文件头的 using。
using pano::validateGlobalRotation;

// 渲染到**调用方给的**输出纹理。流水线里用这一条：执行器已经分配好了输出面，
// 让 kernel 再去 cache 里建一张就多一次全尺寸拷贝，而那张还得有人回收。
Status encodeGlobalRotationInto(MetalContext &context, MetalResourceCache &cache, void *target,
                                void *inputTexture, std::size_t inputWidth, std::size_t inputHeight,
                                const GlobalRotation3 &rotation, std::size_t outputWidth,
                                std::size_t outputHeight, void *commandBuffer = nullptr);

// Experimental exact-sampling fused path. Coordinate texture is RG32Float and
// must be regenerated when output geometry changes.
Status encodeRotationCoordinates(MetalContext &, MetalResourceCache &, void *target, void *source,
                                 std::size_t width, std::size_t height);
Status encodeRotatedP010(MetalContext &, void *source, void *uv, void *luma, void *chroma,
                         std::size_t inputWidth, std::size_t inputHeight,
                         const GlobalRotation3 &, std::size_t width, std::size_t height);

// 把 inputTexture 渲染到缓存里的输出纹理，返回它。调用方负责读回。
Result<void*> encodeGlobalRotation(MetalContext& context,
                                   MetalResourceCache& cache, void* inputTexture,
                                   std::size_t inputWidth,
                                   std::size_t inputHeight,
                                   const GlobalRotation3& rotation,
                                   std::size_t outputWidth,
                                   std::size_t outputHeight);

// 便利入口：上传、渲染、读回。等价性对照与单步调试用它。
Result<Rgba16FloatBuffer> globalRotation(MetalContext& context,
                                         MetalResourceCache& cache,
                                         const Rgba16FloatSpan& input,
                                         const GlobalRotation3& rotation,
                                         std::size_t outputWidth,
                                         std::size_t outputHeight);

}  // namespace pano::platforms::metal::kernels
