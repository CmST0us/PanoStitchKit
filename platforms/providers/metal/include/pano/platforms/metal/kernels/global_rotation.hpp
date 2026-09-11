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

#include <array>
#include <cstddef>
#include <span>

#include "pano/contracts/image16.hpp"
#include "pano/core/result.hpp"
#include "pano/platforms/metal/context.hpp"
#include "pano/platforms/metal/resource_cache.hpp"

namespace pano::platforms::metal::kernels {

// 行主序的 3×3 旋转。kernel 自己的输入契约。
struct GlobalRotation3 {
    std::array<float, 9> values{};
};

// 着色器库与函数名。库由 `MetalContext::addLibraryFromData` 注册。
inline constexpr const char* kGlobalRotationLibrary = "global_rotation";
inline constexpr const char* kGlobalRotationVertex = "psk_global_rotation_vertex";
inline constexpr const char* kGlobalRotationFragment =
    "psk_global_rotation_fragment";

// 注册 AIR 并建好渲染管线。重复调用是幂等的。
Status prepareGlobalRotation(MetalContext& context, std::span<const std::byte> air);

Status validateGlobalRotation(const GlobalRotation3& rotation,
                              std::size_t inputWidth, std::size_t inputHeight,
                              std::size_t& outputWidth,
                              std::size_t& outputHeight);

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
