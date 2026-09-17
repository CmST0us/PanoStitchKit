#pragma once

// Cylinder（Metal 渲染路径）：把两路输入与中央 seam 按网格光栅化成一张
// RGBA16Float。普通 fragment 只做采样；CPST fragment 额外应用逐列补偿。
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
#include <cstdint>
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
    // Ordinary stitching samples only the eyes and seam, with no CPST tables.
    bool applyCompensation = true;

    Status validate() const;
};

// 建好渲染管线。重复调用是幂等的。
Status prepareCylinder(MetalContext& context);

// Cylinder 一次派发要绑定的全部原生资源。
//
// 它存在的理由与 `PanoRectResources` 逐字相同：`ComputeProviding` 那条路径上
// 每一样东西都已经是设备对象——网格在 `MTLBuffer` 里、补偿的七张表在
// `MTLTexture` 里（它们本来就是一行高的浮点纹理）、输出是调用方给的写租约所
// 对应的纹理。让它再走一遍"host 字节 → 上传 → 缓存槽位"就是每帧白跑一次上传，
// 而且渲染完还要再从缓存槽位拷进调用方的目标。
//
// **纹理编号的顺序就是着色器的顺序。** 中间少一张会让后面每一张都错位，而错位
// 不报错，只会让某个 stage 采到别人的表。mean_gray 当前用不到（着色器写着
// `(void)mean_gray;`），但它仍然要占住编号 6。
struct CylinderResources {
    // 顶点位置（float4）、两眼 UV（float2）、model UV（float2）、
    // triangle strip 索引（uint32）。
    void* positions = nullptr;
    void* masterUv = nullptr;
    void* slaveUv = nullptr;
    void* modelUv = nullptr;
    void* indices = nullptr;
    std::size_t indexCount = 0;
    // 顺序是 **slave 在前、master 在后**——与 PanoRect 相反。柱面 framebuffer
    // 顶部用 slave/Camera01，底部用 master/Camera00。
    void* slaveTexture = nullptr;
    void* masterTexture = nullptr;
    void* seamTexture = nullptr;
    // CPST 模式的七张表。普通模式无需这些资源。编号 3..9 与着色器一致。
    void* factor00 = nullptr;
    void* factor01 = nullptr;
    void* alpha = nullptr;
    void* meanGray = nullptr;
    void* edgeFactor00 = nullptr;
    void* edgeFactor01 = nullptr;
    void* edgeAlpha = nullptr;
    // 渲染目标：一张 RGBA16Float。
    void* target = nullptr;

    Status validate(bool applyCompensation = true) const;
};

// 逐列补偿的两个标量。它们不在纹理里，也推不出来。
struct CylinderCompensationScalars {
    std::int32_t extAlphaHeight = 0;
    std::int32_t edgeExtAlphaHeight = 0;
};

// 把已经在设备上的资源直接渲染到指定目标。
//
// `encodeCylinder` 是它的便利包装：从缓存取/上传出同一组资源再调这里。
// 两条路走的是**同一段编码逻辑**，所以不会分叉。
// An external command is encoded only; its owner retains resources and submits it.
Status encodeCylinderInto(MetalContext& context,
                          const CylinderResources& resources,
                          const CylinderOptions& options,
                          const CylinderCompensationScalars& scalars,
                          std::size_t outputWidth, std::size_t outputHeight,
                          std::size_t indexCount, void* commandBuffer = nullptr);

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
