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
#include <cstdint>
#include <span>
#include <string>

#include "pano/contracts/column_compensation.hpp"
#include "pano/contracts/image16.hpp"
#include "pano/contracts/warp_mesh.hpp"
#include "pano/core/result.hpp"
#include "pano/interop/dmabuf/image.hpp"
#include "pano/platforms/gles/context.hpp"
#include "pano/platforms/gles/gl_api.hpp"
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

// Cylinder 一次派发要绑定的全部 GL 对象。
//
// 它存在的理由与 `PanoRectBindings` 逐字相同：`ComputeProviding` 那条路径上每一
// 样东西都已经是 GL 对象——两眼与 seam 是纹理、七张逐列补偿表本来就是一行高的
// float32 纹理、网格 UV 在缓冲里、输出是调用方写租约对应的纹理。让它再走一遍
// "主机字节 → 上传 → 缓存槽位"就是每帧白跑七次上传，渲染完还要再拷一次。
//
// **纹理编号的顺序就是着色器的顺序。** 中间少一张会让后面每一张都错位，而错位
// 不报错，只会让某个 stage 采到别人的表——所以字段按绑定顺序排。
struct CylinderBindings {
    GlUint slaveTexture = 0;
    GlUint masterTexture = 0;
    GlUint seamTexture = 0;
    GlUint factor00 = 0;
    GlUint factor01 = 0;
    GlUint alpha = 0;
    GlUint edgeFactor00 = 0;
    GlUint edgeFactor01 = 0;
    GlUint edgeAlpha = 0;
    // 渲染目标：一张 RGBA16Float 纹理。
    GlUint target = 0;
    // **由调用方持有并复用**，理由同 `PanoRectBindings::framebuffer`。
    GlUint framebuffer = 0;
    // 两眼是不是 DMA-BUF 导入的外部纹理，以及裁剪信息。语义与
    // `PanoRectBindings` 逐字相同：`external` 为真时两个描述都要给，为假时都
    // 不能给。
    //
    // **柱面也要这条路。** 板子上旧实现那条零拷贝链里，柱面与 PanoRect 采的是
    // 同一对解码器 DMA-BUF（`cylinderGlobalDmaBuf`：格式不是 rgba8 时走外部
    // 采样）。只给 PanoRect 补外部采样、柱面仍收主机转好的 RGBA16Float，会让
    // 同一帧里两步的 YUV→RGB 来自两条不同的实现——而成片上差最大的恰恰是柱面
    // 直接采两眼的那一大片（真素材上底部 240 行的亮度 RMS 是顶部的近四倍）。
    bool external = false;
    const interop::dmabuf::Image* masterImage = nullptr;
    const interop::dmabuf::Image* slaveImage = nullptr;

    Status validate() const;
};

// 补偿表的那几个标量。
//
// 走 `ColumnCompensationView` 时它们从那份视图里读；走设备纹理时表已经在 GPU
// 上了，宽度只有调用方知道（它手里有那几张纹理的描述符）。所以这条路上必须
// 显式传——**着色器按这几个宽度手工插值**，错一个就是整条接缝偏色。
struct CylinderCompensationScalars {
    std::int32_t extAlphaHeight = 0;
    std::int32_t edgeExtAlphaHeight = 0;
    std::size_t factorWidth = 0;
    std::size_t alphaWidth = 0;
    std::size_t edgeFactorWidth = 0;
    std::size_t edgeAlphaWidth = 0;

    Status validate() const;
};

// 把已经在设备上的资源直接渲染到指定目标。
//
// 网格由调用方的 `meshSlot` 负责（`bindDeviceUv` 或 `upload` 都行，**但必须带
// model UV**——柱面的顶点着色器取 attribute 3），本函数只读它的 `indexCount()`。
// `encodeCylinder` 是它的便利包装：从缓存取/上传出同一组对象再调这里——两条路
// 走同一段编码逻辑，所以不会分叉。
Status encodeCylinderInto(GlesContext& context, GlesMeshSlot& meshSlot,
                          const CylinderBindings& bindings,
                          const CylinderOptions& options,
                          const CylinderCompensationScalars& scalars,
                          std::size_t outputWidth, std::size_t outputHeight);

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
