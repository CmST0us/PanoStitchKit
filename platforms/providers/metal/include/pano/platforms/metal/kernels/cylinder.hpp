#pragma once

// CPST Cylinder（Metal 渲染路径）：把两路输入与中央 seam 按网格光栅化成一张
// RGBA16Float，并按逐列补偿因子调整颜色。
//
// 与 GLES 侧共用 `column_compensation.hpp` 的契约，但**查表纹理的取法不同**：
// Metal 用线性采样器直接采 float32 纹理；GL ES 3.1 不保证 float32 可线性过滤，
// 所以那边在着色器里手工插值。两条路径的输出不保证彼此逐位相同，各自只与自己
// 那侧的旧实现对照。
//
// 纹理绑定编号里有一张**当前用不到**的 mean_gray（texture 6）。着色器明确写了
// `(void)mean_gray;`，但它仍然要上传：中间少一张纹理会让后面每一张都错位，
// 而错位不报错，只会让某个 stage 采到别人的表。
//
// 顶点着色器要 model UV（attribute 3），与 PanoRect 不同。

#include <cstddef>
#include <span>
#include <string>

#include "pano/contracts/column_compensation.hpp"
#include "pano/contracts/image16.hpp"
#include "pano/contracts/warp_mesh.hpp"
#include "pano/core/result.hpp"
#include "pano/platforms/metal/context.hpp"
#include "pano/platforms/metal/resource_cache.hpp"

namespace pano::platforms::metal::kernels {

// 这个 kernel 自带的着色器源码。
const char* cylinderShaderSource() noexcept;

inline constexpr const char* kCylinderVertex = "panostitchkit_cylinder_vertex";
inline constexpr const char* kCylinderFragment =
    "panostitchkit_cpst_cylinder_fragment";

struct CylinderOptions {
    // PanoRectPass::getOverlapRatio() 写入 fragment buffer(0) 的值。
    float stitchWidth = 0.2F;
    float textureScale = 1.0F;
    // 两眼原图高度。ext_alpha_ratio 是 alpha 高度相对**它**的比例，
    // 不是相对 seam 高度。
    float sourceHeight = 0.0F;

    Status validate() const;
};

// 建好渲染管线。重复调用是幂等的。
Status prepareCylinder(MetalContext& context);

// 光栅化到缓存里的 RGBA16Float 纹理，返回它。调用方负责读回。
//
// seamWidth 必须等于 `compensation.factorWidth`：着色器把因子的列索引直接当
// seam 的列索引用。错位不报错，只会让接缝处颜色整体偏移。
Result<void*> encodeCylinder(MetalContext& context, MetalResourceCache& cache,
                             const WarpMeshView& mesh,
                             const ColumnCompensationView& compensation,
                             const CylinderOptions& options,
                             std::size_t outputWidth, std::size_t outputHeight,
                             void* masterTexture, void* slaveTexture,
                             void* seamTexture, std::size_t seamWidth,
                             const std::string& slotPrefix = "cpst_cylinder");

// 便利入口：上传两眼与 seam、光栅化、读回。seam 是物理 BGRA8。
Result<Rgba16FloatBuffer> cylinder(MetalContext& context,
                                   MetalResourceCache& cache,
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

}  // namespace pano::platforms::metal::kernels
