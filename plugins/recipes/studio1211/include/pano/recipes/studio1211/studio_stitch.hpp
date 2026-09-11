#pragma once

// 产品级的拼接分派。
//
// 它把「应用层配置」翻译成「调用哪条链、用什么参数」，**自己不算任何像素**。
// 上面四条链（simple / flow / AI / 高精度）都已各自迁出并逐位对照过，这里只负责
// 选路。
//
// ## 大量分支的正确行为是**明确拒绝**
//
// 产品的若干条路由由版本锁定的 DJI Host 实现，那些 Host 已按 P0 迁出产品库
// （见 `research/harness/dji-hosts/`）。这里对它们返回 `unsupported`，而**不是**
// 静默改走精度不同的其他实现。这条是整个分派最重要的性质：一次配置落到没有实现
// 的组合上，必须报错，而不是给出一幅"看起来对"的图。
//
// 受此约束明确拒绝的有：并行两阶段分发、dynamic 的 compensate 分发、53.0.0 的
// AI 分发、非并行 ordinary AI 的严格分发。
//
// ## 便捷入口默认 fail-closed
//
// 从鱼眼原图走的那个入口没有产品的 PanoRect/PanoSphere，只能用中央裁剪近似。
// 它默认拒绝，要显式设 `allowApproximatePanoPasses` 才放行——默认放行等于把近似
// 结果当成产品 1:1。

#include <cstdint>
#include <optional>
#include <string>

#include "pano/core/result.hpp"
#include "pano/platforms/host/image_view.hpp"
#include "pano/platforms/host/seam_blend.hpp"
#include "pano/recipes/studio1211/ai_stitch.hpp"
#include "pano/recipes/studio1211/flow_stitch.hpp"
#include "pano/recipes/studio1211/stitch.hpp"
#include "pano/recipes/studio1211/studio_dispatch.hpp"

namespace pano::recipes::studio1211 {

// 高精度那条链是独立子系统，还没迁出来。分派按接口注入它，而不是反过来依赖它的
// 具体类型——那会把一条尚未迁移的链拖进这个文件的依赖里。
class HighPrecisionStitcher {
public:
    virtual ~HighPrecisionStitcher() = default;
    virtual Result<platforms::host::ImageBuffer> stitch(
        const platforms::host::ImageSpan& upper,
        const platforms::host::ImageSpan& lower) = 0;
};

struct StudioStitchOptions {
    std::int32_t stitchType = 0;
    // 已知映射：10.1.0→2、10.2.0→4、53.0.0→3，其余→2。
    std::string productVersion = "53.0.0";
    bool highPrecision = false;
    bool enableSunGlare = false;

    // 见抬头：便捷入口默认 fail-closed。已提取 seam 的严格入口不读它。
    bool allowApproximatePanoPasses = false;

    // 并行拼接由一个总开关与一个 8 位掩码共同控制。掩码 bit 0 对应 dynamic、
    // bit 1 对应 AI。默认取本次已审计环境的有效 profile；要复现"配置缺失"的
    // 底层 fallback 得显式传 false，**不能只看掩码推断**。
    bool enableParallelStitching = true;
    std::uint8_t parallelStitchingMask = 0xFFU;

    // 为空等价于 Objective-C 的 nil：即使开了开关也跳过实际 render。
    const platforms::host::ImageSpan* sunGlareGamma = nullptr;
    bool sunGlareLowLevel = false;

    // 三个独立的运行时开关。主编辑路径三者皆假；proxy/转码会打开后两个。
    bool useLsc = false;
    bool lowLevelColorAdjust = false;
    bool lowLevelColorBlend = false;

    // highPrecision 为真时必须提供，见上面的接口。
    HighPrecisionStitcher* highPrecisionStitcher = nullptr;

    // simple、dynamic 与 DEVICE_TYPE 2/4 的 AI 共用这份补偿配置。
    // equal 两种 selector 根本不接收它。
    bool compensate = false;
    const ExposureGainField* exposureGains = nullptr;
    ExposurePipelineOptions exposure;

    // simple / equal 两条路用它的增益；分派会按 stitchType 覆盖 mode。
    BlendOptions simpleBlend;
    // 分派会按产品版本**强制**覆盖 flow.flow.coarsestScale（2/4→1、3→2）；
    // 只有底层直接入口才读调用方给的值。
    FlowStitchOptions flow;
    AiFlowStitchOptions aiFlow;
};

struct StudioSeamStitchResult {
    platforms::host::ImageBuffer seam;
    StudioStitchType resolvedType = StudioStitchType::dynamicFlow;
    StudioDeviceType deviceType = StudioDeviceType::type2;
    bool usedHighPrecision = false;
    bool usedNnColorAdjustment = false;
    std::optional<platforms::host::ImageBuffer> sunGlareGamma;
};

struct StudioStitchResult {
    platforms::host::ImageBuffer panorama;
    StudioStitchType resolvedType = StudioStitchType::dynamicFlow;
    std::optional<platforms::host::ImageBuffer> sunGlareGamma;
    bool usedNnColorAdjustment = false;
};

// 对已提取的两张 seam 分派。用的是**同步两 seam** 的类型映射，未知值退到 simple。
Result<StudioSeamStitchResult> stitchExtractedSeamsWithStudioDispatch(
    const platforms::host::ImageSpan& upper,
    const platforms::host::ImageSpan& lower, const StudioStitchOptions& options,
    const platforms::host::WarpedMaskBoundaries* staticBoundaries = nullptr);

// 从鱼眼原图分派。用的是**整图**的类型映射，未知值退到 dynamicFlow，且它认得
// raw——认得之后再明确拒绝，因为 raw 要四张 seam。
Result<StudioStitchResult> stitchDualFisheyeWithStudioDispatch(
    const platforms::host::ImageSpan& master,
    const platforms::host::ImageSpan& slave,
    const DualLensCalibration& calibration, const RemapOptions& remapOptions,
    const ViewHoldOptions& viewHold, const StudioStitchOptions& options);

}  // namespace pano::recipes::studio1211
