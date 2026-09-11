#pragma once

// CPST Cylinder：把两路输入与中央 seam 按网格光栅化成一张 RGBA16Float，
// 并按逐列补偿因子调整颜色。
//
// 这是 GLES 侧最后一个网格光栅 operation，也是唯一需要 model UV 的那个——
// 顶点着色器额外取 attribute 3，因此 `GlesMeshSlot::upload` 的 withModelUv
// 在这里是 true。
//
// 补偿因子经 `pano/contracts/column_compensation.hpp` 传递。查表纹理是
// width×1 的 RGBA32F，**着色器用 texelFetch 手工插值**：GL ES 3.1 不保证
// float32 纹理可线性过滤（`GL_OES_texture_float_linear` 是扩展），所以这里
// 复刻 Metal 线性采样器在 clamp_to_edge 下的行为——采样位置 u*width-0.5，
// 相邻两 texel 间线性插值，两端各自 clamp。
//
// `extAlphaHeight == 0` 时仍然建占位纹理：纹理绑定编号错位不会报错，只会让
// 某个 stage 采到别人的表。

#include <cstddef>
#include <span>
#include <string>

#include "pano/contracts/column_compensation.hpp"
#include "pano/contracts/image16.hpp"
#include "pano/contracts/warp_mesh.hpp"
#include "pano/core/result.hpp"
#include "pano/platforms/gles/context.hpp"
#include "pano/platforms/gles/mesh_slot.hpp"
#include "pano/platforms/gles/resource_cache.hpp"

namespace pano::platforms::gles::kernels {

struct CylinderOptions {
    // PanoRectPass::getOverlapRatio() 写入 fragment buffer(1) 的值。
    // Osmo 360 10.1.0 普通 AI 路径在 7680×3840 输出上是 768/3840 = 0.2。
    float stitchWidth = 0.2F;
    // seam 纹理相对输出的缩放。
    float textureScale = 1.0F;
    // 两眼原图的高度。ext_alpha_ratio 是 alpha 高度相对**它**的比例，
    // 不是相对 seam 高度——这两者很容易混。
    float sourceHeight = 0.0F;

    Status validate() const;
};

// 光栅化到缓存里的 RGBA16Float 纹理，返回它。调用方负责读回。
//
// seamWidth 必须等于 `compensation.factorWidth`：着色器把因子的列索引直接
// 当作 seam 的列索引用。旧实现在 stage 校验里做这条检查，这里跟着做——
// 不做的话两者错位只会表现为接缝处颜色整体偏移，不报错。
Result<GlUint> encodeCylinder(GlesContext& context, GlesResourceCache& cache,
                              GlesMeshSlot& meshSlot, const WarpMeshView& mesh,
                              const ColumnCompensationView& compensation,
                              const CylinderOptions& options,
                              std::size_t outputWidth, std::size_t outputHeight,
                              GlUint masterTexture, GlUint slaveTexture,
                              GlUint seamTexture, std::size_t seamWidth,
                              const std::string& slotPrefix = "cylinder");

// 便利入口：上传两眼与 seam、光栅化、读回。
// seam 是物理 BGRA8，每行 seamRowStride 字节。
Result<Rgba16FloatBuffer> cylinder(GlesContext& context, GlesResourceCache& cache,
                                   GlesMeshSlot& meshSlot,
                                   const WarpMeshView& mesh,
                                   const ColumnCompensationView& compensation,
                                   const CylinderOptions& options,
                                   std::size_t outputWidth,
                                   std::size_t outputHeight,
                                   const Rgba16FloatSpan& master,
                                   const Rgba16FloatSpan& slave,
                                   std::span<const std::uint8_t> seam,
                                   std::size_t seamWidth, std::size_t seamHeight,
                                   std::size_t seamRowStride);

}  // namespace pano::platforms::gles::kernels
