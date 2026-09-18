#pragma once

// 光流对齐的拼接编排。
//
// 与 `stitch.hpp` 的 simple 链的区别只有一步：融合之前先估一次双向光流，把两路
// 对齐。其余顺序完全一样，所以这里**没有**重复那条链的代码——不同的部分单独走，
// 相同的部分调用同样的已迁入口。
//
// ## 去眩光与光流之间有一条隐含的顺序
//
// 产品在去眩光**之前**只构建一次 low 纹理，估流复用这两张 low；而 warp 读的是
// 可能已被去眩光改写的 full。所以这里显式用 `estimatePisFlowWithPreparedLow`，把
// 去眩光返回的 low 原样传进去。
//
// 换成 `estimatePisFlow(full, full)` 让它自己下采样，实测在迁移对照的**五档全部**
// 分叉——包括去眩光关闭、full 根本没被改写的四档。也就是说这两条下采样本身就不
// 等价，不只是"去眩光改了 full"那一种情形。这是一处看不出来的分叉：光流只是略有
// 不同，画面仍然合理。
//
// ## 动态边界与静态边界
//
// `updateDynamicBoundaries` 为 false 时用建表时的静态边界，此时**必须**由调用方
// 提供——缺了不是退化成动态刷新，而是错误。悄悄改用动态边界会让"这一帧固定用
// 上一次的几何"这个意图失效，而画面看起来仍然合理。

#include <cstdint>
#include <optional>

#include "pano/core/result.hpp"
#include "pano/platforms/host/image_view.hpp"
#include "pano/platforms/host/seam_blend.hpp"
#include "pano/recipes/studio1211/exposure_field.hpp"
#include "pano/recipes/studio1211/ab_sun_glare.hpp"
#include "pano/recipes/studio1211/optical_flow.hpp"
#include "pano/recipes/studio1211/pano_mesh.hpp"
#include "pano/recipes/studio1211/panorama_remap.hpp"
#include "pano/recipes/studio1211/stitch.hpp"
#include "pano/recipes/studio1211/view_hold.hpp"
#include "pano/recipes/studio1211/warped_blend.hpp"

namespace pano::recipes::studio1211 {

// Optional image accelerator. Inputs/outputs remain host-addressable here;
// implementations must finish device work before returning an owning image.
struct FlowSeamComposition {
    platforms::host::ImageBuffer seam;
    platforms::host::WarpedMaskBoundaries boundaries;
};

class FlowSeamBlending {
public:
    virtual ~FlowSeamBlending() = default;
    virtual AbLowImagePreparing* lowImagePreparer() noexcept { return nullptr; }
    virtual Result<FlowWarpedPair> warp(
        platforms::host::ImageSpan upper, platforms::host::ImageSpan lower,
        const BidirectionalFlow& flow) {
        return warpFlowAlignedPair(upper, lower, flow);
    }
    virtual ExposureStatisticsComputing* exposureStatisticsComputer() noexcept {
        return nullptr;
    }
    virtual Result<platforms::host::ImageBuffer> multiband(
        platforms::host::ImageSpan upper, platforms::host::ImageSpan lower,
        const platforms::host::WarpedMaskBoundaries& boundaries,
        std::int32_t bandStep) = 0;
    // Same order as the host reference: optional exposure compensation, dynamic
    // alpha coverage scan, then multibandLowHigh with unit scalar blend gains.
    // Inputs must not be modified; gains are borrowed only for this call.
    virtual Result<FlowSeamComposition> compose(
        platforms::host::ImageSpan upper, platforms::host::ImageSpan lower,
        const ExposureGainField* gains, float coverageThreshold,
        std::int32_t bandStep) = 0;
    // Synchronous transaction: implementations may reuse image staging across
    // exposure statistics and composition, but must not retain borrowed inputs.
    virtual Result<FlowSeamComposition> composeWithExposure(
        platforms::host::ImageSpan upper, platforms::host::ImageSpan lower,
        const ExposurePipelineOptions& exposure, float coverageThreshold,
        std::int32_t bandStep);
    // Extends the transaction across warp so accelerators need not materialize
    // owning host intermediates. The returned seam still owns its pixels.
    virtual Result<FlowSeamComposition> warpAndComposeWithExposure(
        platforms::host::ImageSpan upper, platforms::host::ImageSpan lower,
        const BidirectionalFlow& flow, const ExposurePipelineOptions& exposure,
        float coverageThreshold, std::int32_t bandStep);
};

struct FlowStitchOptions {
    PisFlowOptions flow;

    bool enableSunGlare = false;
    const platforms::host::ImageSpan* sunGlareGamma = nullptr;
    // 只有 dynamic 那条构造读这个档位；simple 的惰性构造硬编码正常档。
    bool sunGlareLowLevel = false;
    std::int32_t sunGlareDeviceType = 2;

    // 只供整幅双鱼眼的便捷入口挑近似 seam 高度。已提取 seam 的严格入口不读它。
    float seamOverlapRatio = 0.038F;

    // 视频跨帧的持久状态。单帧保持为空。
    PisTemporalState* temporalState = nullptr;

    // 产品零初始化后的默认就是 multiband，不是线性。
    BlendOptions blend{BlendMode::multibandLowHigh, 1.0, 1.0, {}, 2};

    // 为 false 时沿用建表时的静态边界，见抬头。
    bool updateDynamicBoundaries = true;

    const ExposureGainField* exposureGains = nullptr;
    bool compensate = false;
    ExposurePipelineOptions exposure;

    // AI 颜色那条路由仍把自己当作"已补偿"并用 0.99 重扫边界，但它跳过普通的
    // 曝光补偿。只供上层分派表达这条已恢复的分支；底层调用方保持 false。
    bool compensatedCoverageWithoutExposureGains = false;
    FlowSeamBlending* acceleratedBlend = nullptr;
};

struct FlowSeamStitchResult {
    platforms::host::ImageBuffer seam;
    BidirectionalFlow flow;
    platforms::host::WarpedMaskBoundaries boundaries;
    std::optional<platforms::host::ImageBuffer> sunGlareGamma;
};

struct FlowStitchResult {
    platforms::host::ImageBuffer panorama;
    BidirectionalFlow flow;
    platforms::host::WarpedMaskBoundaries boundaries;
    // 便捷入口送进 seam 内核的近似行范围。见 `approximateSeamCrop` 的抬头：
    // 它不是产品 PanoRect 的提取结果。
    std::size_t seamCropY = 0;
    std::size_t seamCropHeight = 0;
    std::optional<platforms::host::ImageBuffer> sunGlareGamma;
};

// 对已提取的两张 seam 纹理执行：去眩光 → 估流 → 对齐 warp → 曝光补偿 →
// 覆盖扫描 → 融合。
//
// `staticBoundaries` 只在 `updateDynamicBoundaries == false` 时读取，且必须每列
// 都有；否则返回错误。
Result<FlowSeamStitchResult> stitchFlowSeams(
    const platforms::host::ImageSpan& upper,
    const platforms::host::ImageSpan& lower, const FlowStitchOptions& options,
    const platforms::host::WarpedMaskBoundaries* staticBoundaries = nullptr);

// 从两张鱼眼原图走完整条：建表 → warp → 截 seam 带 → 上面那条链 → 贴回全景。
Result<FlowStitchResult> stitchDualFisheyeWithFlow(
    const platforms::host::ImageSpan& master,
    const platforms::host::ImageSpan& slave,
    const DualLensCalibration& calibration, const RemapOptions& remapOptions,
    const ViewHoldOptions& viewHold, const FlowStitchOptions& options);

}  // namespace pano::recipes::studio1211
