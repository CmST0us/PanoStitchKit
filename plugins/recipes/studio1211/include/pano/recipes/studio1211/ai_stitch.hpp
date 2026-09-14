#pragma once
#include "pano/recipes/studio1211/ai_images.hpp"

// AI 光流对齐的拼接编排。
//
// 与 `flow_stitch.hpp` 那条的差别不止"换了个估流器"，还多两件事：
//
//   1. **它先往里裁一层。** 输入是 Hwide，推理与融合都只在中间的 core 上做，
//      上下两块 cap 最后原样回填。裁多少由两个原始 float 比例决定，而那两个
//      比例同时参与**两层不同精度**的计算——`studio_dispatch.hpp` 的
//      `calculateSeamGeometry()` 用它们近似提取 Hwide，这里再按原始 float 算
//      core。两处用同一对比例、不同的算法，不能互相替代。
//   2. **它自己找接缝。** 动态 seam 由光流网格上的动态规划求出，再精确放大回
//      core 的尺寸。只有 seam 系列的融合模式读它。
//
// ## cap 的方向是固定的
//
// 输出永远是「upper 的头部 + 融合好的 core + lower 的尾部」，无论 top 与 bottom
// 谁大。按比例去交换这个方向会让画面上下颠倒地拼接，而尺寸仍然对得上。
//
// ## 没有 isDynamic
//
// 产品的 aiStitchSeams 每次都在 AI warp 之后刷新边界，没有静态边界那条路。
// 这里照样不提供——加一个"沿用上次边界"的开关等于发明产品没有的行为。

#include <cstdint>
#include <optional>
#include <vector>

#include "pano/core/result.hpp"
#include "pano/platforms/host/image_view.hpp"
#include "pano/platforms/host/seam_blend.hpp"
#include "pano/recipes/studio1211/ai_compensation.hpp"
#include "pano/recipes/studio1211/ai_flow.hpp"
#include "pano/recipes/studio1211/dynamic_seam.hpp"
#include "pano/recipes/studio1211/exposure_field.hpp"
#include "pano/recipes/studio1211/pano_mesh.hpp"
#include "pano/recipes/studio1211/panorama_remap.hpp"
#include "pano/recipes/studio1211/stitch.hpp"
#include "pano/recipes/studio1211/view_hold.hpp"
#include "pano/recipes/studio1211/warped_blend.hpp"

namespace pano::recipes::studio1211 {

// core 与 cap 的高度。比例相等时没有 cap，输出高度等于输入。
struct AiRuntimeSeamGeometry {
    std::size_t coreHeight = 0;
    std::size_t capHeight = 0;
    std::size_t outputHeight = 0;
};

// 按两个原始 float 比例算 core 的高度。
//
// 舍入顺序逐字保留：先对正数做"最近整数、半值远离零"，**再**只在 factor 与 1 的
// 差超过 1e-6 时向下对齐到偶数。两个条件彼此独立——是否回填 cap 只由两个比例之差
// 决定，与 core 是否需要取偶无关。即使不裁剪也必须先把 factor 算出来，不能让
// inf/inf 静默通过。
Result<AiRuntimeSeamGeometry> calculateAiRuntimeSeamGeometry(
    std::size_t wideHeight, float cropRatioTop, float cropRatioBottom);

// 把融合好的 core 与两块原样保留的 cap 拼成最终 seam。方向固定，见抬头。
Result<platforms::host::ImageBuffer> composeAiSeamWithCaps(
    const platforms::host::ImageSpan& upperWide,
    const platforms::host::ImageSpan& lowerWide,
    const platforms::host::ImageSpan& blendedCore,
    const AiRuntimeSeamGeometry& geometry);

struct AiFlowStitchOptions {
    AiFlowOptions flow;

    // 见抬头：这三个比例同时参与两层不同精度的计算。两个 crop 比例都必须 >= 1。
    float seamCropRatioTop = 1.0F;
    float seamCropRatioBottom = 1.0F;
    float seamInnerRatio = 0.1F;

    AiTemporalState* temporalState = nullptr;
    // 视频可复用同一个 finder 以保留帧间约束；为空时单帧调用自建一个无历史的。
    DynamicSeamFinder* seamFinder = nullptr;

    // 产品默认进 NovelLinearBlendWithSeam；DEVICE_TYPE 4 且开了低级颜色调整时
    // 上层分派会改成 seamLinearAiColor。
    BlendOptions blend{BlendMode::seamLinear, 1.0, 1.0, {}, 2};

    const ExposureGainField* exposureGains = nullptr;
    bool compensate = false;
    ExposurePipelineOptions exposure;

    // 产品 OQ101 那条路的补偿：逐列 CPST + 边缘，**在融合循环里**做，不是先
    // 校正两张图再融合。给了它就走那一条（参考实现
    // `DjiAiOverlapStitcher::process` → `processAndBlend`）：
    //
    //   对齐 warp → 覆盖扫描（阈值 0.99）→ 一次补偿分析 → 补偿融合
    //
    // 分析要的是**对齐 warp 之后、未校正的**那一对，而那一对只在本函数内部存在
    // ——所以这里收的是一个口，不是一份算好的参数。
    //
    // 它与上面那条曝光增益是**两条互斥的路**：同时给会让同一帧被补两次，而那
    // 不会报错，只会让重叠带整体偏暗。两个都给时如实拒绝。
    AiCompensationAnalyzing* columnCompensation = nullptr;
    // 参考实现的 device_type：OQ101 传 2（`keepTranslucent`）。
    platforms::host::CompensationDevice compensationDevice =
        platforms::host::CompensationDevice::keepTranslucent;

    // NNColor 那条路由跳过普通补偿，但仍按"已补偿"用 0.99 阈值。只供上层分派。
    bool compensatedCoverageWithoutExposureGains = false;
    std::shared_ptr<AiImageProcessing> images;
};

struct AiFlowSeamStitchResult {
    platforms::host::ImageBuffer seam;
    // 走了 CPST 那条路时，本帧那一次分析的**两个**产物都在这里：融合已经用掉了
    // 参数那一半，七张表要交给柱面那一步。没走那条路时是空的。
    std::optional<AiCompensationFrame> compensation;
    // 光流与下面两项来自 core 域；边界与路径已平移到最终 seam 的坐标系。
    AiFlowResult flow;
    platforms::host::WarpedMaskBoundaries boundaries;
    std::vector<std::int32_t> seamRow;
};

struct AiFlowStitchResult {
    platforms::host::ImageBuffer panorama;
    AiFlowResult flow;
    platforms::host::WarpedMaskBoundaries boundaries;
    // 已换算到完整全景坐标系的逐列接缝。
    std::vector<std::int32_t> seamRow;
    std::size_t seamCropY = 0;
    std::size_t seamCropHeight = 0;
};

// 对已提取的两张 Hwide seam 执行：裁 core → AI 估流 → 动态接缝 → 对齐 warp →
// 曝光补偿 → 覆盖扫描 → 融合 → 回填 cap。
Result<AiFlowSeamStitchResult> stitchAiFlowSeams(
    const platforms::host::ImageSpan& upper,
    const platforms::host::ImageSpan& lower,
    const AiFlowStitchOptions& options);

// 光流已经在别处算好时的入口：跳过估流，直接做动态接缝 → 对齐 warp → 曝光补偿
// → 覆盖扫描 → 融合 → 回填 cap。
//
// 拆出来是因为**估流可以不在这里发生**：拆成多个 stage 之后，降采样、推理、
// 后处理各自可能落在不同的资源域上，而这一段始终在主机域。上面那条便捷入口
// 现在就是"估流 + 这一段"，所以两条路不会分叉。
//
// `flowResult` 必须是在 **core** 上算的——拿整张 Hwide 上算的流进来会让 warp
// 整体错开一个 cap，而尺寸仍然对得上。这一条在用它之前就被拦住。
Result<AiFlowSeamStitchResult> stitchAiFlowSeamsWithFlow(
    const platforms::host::ImageSpan& upper,
    const platforms::host::ImageSpan& lower, AiFlowResult flowResult,
    const AiFlowStitchOptions& options);

// 从两张鱼眼原图走完整条。
//
// **比例不等时它明确拒绝。** 非对称裁剪会让 core 与两块 cap 组合出比 Hwide 更高
// 的 seam，而便捷入口没有产品的坐标映射，没法把一条比原带还高的 seam 当作中央行
// 带贴回去。要用非对称比例就走上面那个严格入口。
Result<AiFlowStitchResult> stitchDualFisheyeWithAiFlow(
    const platforms::host::ImageSpan& master,
    const platforms::host::ImageSpan& slave,
    const DualLensCalibration& calibration, const RemapOptions& remapOptions,
    const ViewHoldOptions& viewHold, const AiFlowStitchOptions& options);

}  // namespace pano::recipes::studio1211
