#include "pano/recipes/studio1211/studio_stitch.hpp"

#include <utility>

namespace pano::recipes::studio1211 {
namespace {

// dynamic 那条路由的 flow 参数装配。seam 入口与便捷入口用的是同一套规则，
// 写两份迟早会分叉。
FlowStitchOptions makeDynamicFlowOptions(const StudioStitchOptions& options,
                                         StudioDeviceType deviceType,
                                         bool useNnColor) {
    FlowStitchOptions flow = options.flow;
    // 这个值由产品版本**固定**，不是由 seam 尺寸或调用方默认值决定。
    flow.flow.coarsestScale = deviceType == StudioDeviceType::type3 ? 2 : 1;
    flow.enableSunGlare = options.enableSunGlare;
    flow.sunGlareGamma = options.sunGlareGamma;
    flow.sunGlareLowLevel = options.sunGlareLowLevel;
    flow.sunGlareDeviceType = static_cast<std::int32_t>(deviceType);
    if (useNnColor) {
        flow.blend.mode = options.lowLevelColorBlend
                              ? BlendMode::novelLinearAiColor
                              : BlendMode::multibandAiColor;
        // NNColor 跳过普通补偿，却仍按"已补偿"用 0.99 重扫边界。
        flow.compensatedCoverageWithoutExposureGains = true;
    } else {
        flow.blend.mode = options.lowLevelColorBlend ? BlendMode::novelLinear
                                                     : BlendMode::multibandLowHigh;
    }
    if (options.compensate && !useNnColor) {
        flow.compensate = true;
        flow.exposure = options.exposure;
    }
    if (options.exposureGains != nullptr) {
        flow.exposureGains = options.exposureGains;
    }
    return flow;
}

// simple / equal 两族的装配。equal 的两种 selector 在产品里只接收两张纹理，
// **既不补偿也不去眩光**——所以这里显式关掉宿主前导，而不是靠调用方不传。
Status fillSimpleOptions(const StudioStitchOptions& options,
                         StudioStitchType resolved, StudioDeviceType deviceType,
                         SimpleStitchOptions& simple) {
    simple.blend = options.simpleBlend;
    simple.exposure = options.exposure;
    switch (resolved) {
        case StudioStitchType::simple:
            simple.blend.mode = BlendMode::novelLinear;
            simple.enableSunGlare = options.enableSunGlare;
            simple.sunGlareGamma = options.sunGlareGamma;
            simple.sunGlareDeviceType = static_cast<std::int32_t>(deviceType);
            simple.compensate = options.compensate;
            simple.exposureGains = options.exposureGains;
            return success();
        case StudioStitchType::equalWeights:
            simple.runSunGlareHost = false;
            simple.blend.mode = BlendMode::equalWeights;
            return success();
        case StudioStitchType::equalWeightsWithMask:
            simple.runSunGlareHost = false;
            simple.blend.mode = BlendMode::equalWeightsWithMask;
            return success();
        case StudioStitchType::dynamicFlow:
        case StudioStitchType::aiFlow:
        case StudioStitchType::raw:
            break;
    }
    return makeError(domain::contracts, ErrorCode::invalidFormat,
                     "分派进入了不可能的简单路径状态");
}

bool nnColorSelected(const StudioStitchOptions& options,
                     StudioDeviceType deviceType) noexcept {
    return options.compensate && deviceType == StudioDeviceType::type4 &&
           options.lowLevelColorAdjust;
}

}  // namespace

Result<StudioSeamStitchResult> stitchExtractedSeamsWithStudioDispatch(
    const platforms::host::ImageSpan& upper,
    const platforms::host::ImageSpan& lower, const StudioStitchOptions& options,
    const platforms::host::WarpedMaskBoundaries* staticBoundaries) {
    StudioSeamStitchResult result;
    result.resolvedType = resolveStitchType(options.stitchType);
    result.deviceType = resolveDeviceType(options.productVersion);

    // 应用先看独立的高精度标志，**之后**才看 stitchType。顺序反过来会让
    // 高精度配置被拼接类型吃掉。
    if (options.highPrecision) {
        if (options.exposureGains != nullptr) {
            return makeError(domain::contracts, ErrorCode::unsupported,
                             "高精度入口不接收外部增益场，普通增益场不能替代它"
                             "内部的 AI 补偿");
        }
        if (options.highPrecisionStitcher == nullptr) {
            return makeError(domain::contracts, ErrorCode::invalidArgument,
                             "高精度分派需要调用方注入本库的源码管线");
        }
        if (options.compensate) {
            return makeError(domain::contracts, ErrorCode::unsupported,
                             "高精度源码管线的补偿分派尚未接通");
        }
        auto stitched = options.highPrecisionStitcher->stitch(upper, lower);
        if (!stitched) return std::move(stitched).error();
        result.seam = std::move(stitched).value();
        result.usedHighPrecision = true;
        return result;
    }

    if (isParallelStitchingEnabled(options.stitchType, options.productVersion,
                                   options.highPrecision,
                                   options.enableParallelStitching,
                                   options.parallelStitchingMask)) {
        return makeError(domain::contracts, ErrorCode::unsupported,
                         "并行两阶段分派需要版本锁定 Host，该对照路径不在产品库内");
    }

    if (result.resolvedType == StudioStitchType::dynamicFlow) {
        const bool useNnColor = nnColorSelected(options, result.deviceType);
        // compensate 为真时产品会进入完整的补偿 selector 或 NNColor selector，
        // 两者都只有版本锁定 Host 实现。用 portable 增益冒充是错的，所以拒绝。
        if (options.compensate) {
            return makeError(domain::contracts, ErrorCode::unsupported,
                             "dynamic 的补偿分派需要版本锁定 Host，"
                             "该对照路径不在产品库内");
        }
        if (useNnColor && options.exposureGains != nullptr) {
            return makeError(domain::contracts, ErrorCode::invalidArgument,
                             "DEVICE_TYPE 4 的 NNColor 分支会跳过普通增益补偿，"
                             "不能同时注入增益场");
        }
        const FlowStitchOptions flow =
            makeDynamicFlowOptions(options, result.deviceType, useNnColor);
        auto stitched = stitchFlowSeams(upper, lower, flow, staticBoundaries);
        if (!stitched) return std::move(stitched).error();
        result.seam = std::move(stitched.value().seam);
        result.sunGlareGamma = std::move(stitched.value().sunGlareGamma);
        result.usedNnColorAdjustment = useNnColor;
        return result;
    }

    if (result.resolvedType == StudioStitchType::aiFlow) {
        if (staticBoundaries != nullptr) {
            return makeError(domain::contracts, ErrorCode::unsupported,
                             "AI selector 每帧刷新内部边界，不能注入静态边界");
        }
        if (result.deviceType == StudioDeviceType::type3) {
            return makeError(domain::contracts, ErrorCode::unsupported,
                             "53.0.0 的 AI 分派需要版本锁定 Host，"
                             "该对照路径不在产品库内");
        }
        // DEVICE_TYPE 2/4 的 ordinary AI 只有 MNN 数值误差级的对照，不是产品
        // runtime 的逐位替身。严格分派因此无条件要求完整 Host；研究用途从
        // `stitchAiFlowSeams()` 直接入口走。
        return makeError(domain::contracts, ErrorCode::unsupported,
                         "非并行 ordinary AI 的严格分派需要版本锁定 Host，"
                         "该对照路径不在产品库内");
    }

    SimpleStitchOptions simple;
    if (Status valid = fillSimpleOptions(options, result.resolvedType,
                                         result.deviceType, simple);
        !valid) {
        return std::move(valid).error();
    }
    auto stitched = stitchSimpleSeams(upper, lower, simple);
    if (!stitched) return std::move(stitched).error();
    result.seam = std::move(stitched.value().seam);
    result.sunGlareGamma = std::move(stitched.value().sunGlareGamma);
    return result;
}

Result<StudioStitchResult> stitchDualFisheyeWithStudioDispatch(
    const platforms::host::ImageSpan& master,
    const platforms::host::ImageSpan& slave,
    const DualLensCalibration& calibration, const RemapOptions& remapOptions,
    const ViewHoldOptions& viewHold, const StudioStitchOptions& options) {
    if (options.highPrecision) {
        return makeError(domain::contracts, ErrorCode::unsupported,
                         "高精度的 seam 内核有精确实现，但便捷入口缺少产品的 "
                         "CSV/EIS PanoRect，不能用中央裁剪替代");
    }
    // 注意这里用的是**整图**的类型映射：它认得 5，未知值退到 dynamicFlow。
    const StudioStitchType resolved =
        resolveWholeImageStitchType(options.stitchType);
    if (resolved == StudioStitchType::raw) {
        return makeError(domain::contracts, ErrorCode::unsupported,
                         "stitchType=5 需要产品 RawStitcher 的四张 seam；"
                         "双鱼眼便捷入口不能用两视图的路径替代");
    }
    StudioStitchResult result;
    result.resolvedType = resolved;
    const StudioDeviceType deviceType = resolveDeviceType(options.productVersion);

    if (isParallelStitchingEnabled(options.stitchType, options.productVersion,
                                   options.highPrecision,
                                   options.enableParallelStitching,
                                   options.parallelStitchingMask)) {
        return makeError(domain::contracts, ErrorCode::unsupported,
                         "并行分派选中了 Sep 后端，但便捷入口既没有那个版本锁定 "
                         "Host，也没有产品的 PanoRect/PanoSphere；不能改走非并行"
                         "的近似链");
    }

    if (resolved == StudioStitchType::aiFlow &&
        deviceType == StudioDeviceType::type3) {
        return makeError(domain::contracts, ErrorCode::unsupported,
                         "53.0.0 的 AI seam 有实现，但便捷入口缺少产品的 "
                         "PanoRect/PanoSphere，不能用 ordinary AI 或中央裁剪"
                         "冒充产品结果");
    }

    if (!options.allowApproximatePanoPasses) {
        return makeError(domain::contracts, ErrorCode::unsupported,
                         "便捷入口缺少产品的 CSV/EIS/mask PanoRect 与 "
                         "PanoSphere；严格模式默认拒绝。只要便携中央裁剪近似的话，"
                         "必须显式设 allowApproximatePanoPasses");
    }

    if (resolved == StudioStitchType::dynamicFlow) {
        const bool useNnColor = nnColorSelected(options, deviceType);
        if (options.compensate && !useNnColor &&
            (options.useLsc || options.lowLevelColorAdjust)) {
            return makeError(domain::contracts, ErrorCode::unsupported,
                             "便捷入口接不进传统补偿器的 useLSC / color-adjust "
                             "路由；请在已提取的 seam 上用完整 Host");
        }
        if (useNnColor && options.exposureGains != nullptr) {
            return makeError(domain::contracts, ErrorCode::invalidArgument,
                             "DEVICE_TYPE 4 的 NNColor 分支会跳过普通增益补偿，"
                             "不能同时注入增益场");
        }
        const FlowStitchOptions flow =
            makeDynamicFlowOptions(options, deviceType, useNnColor);
        auto stitched = stitchDualFisheyeWithFlow(master, slave, calibration,
                                                  remapOptions, viewHold, flow);
        if (!stitched) return std::move(stitched).error();
        result.panorama = std::move(stitched.value().panorama);
        result.sunGlareGamma = std::move(stitched.value().sunGlareGamma);
        result.usedNnColorAdjustment = useNnColor;
        return result;
    }

    if (resolved == StudioStitchType::aiFlow) {
        AiFlowStitchOptions ai = options.aiFlow;
        // DEVICE_TYPE 2/4 的 ordinary AI 签名不接收去眩光，所以那个开关在这条
        // 分支上没有可观察作用——不要在这里"顺手"接上它。
        const bool useNnColor = nnColorSelected(options, deviceType);
        if (options.useLsc && options.compensate && !useNnColor) {
            return makeError(domain::contracts, ErrorCode::unsupported,
                             "便捷入口接不进 ordinary AI 补偿器的 useLSC；"
                             "请在已提取的 seam 上用完整 Host");
        }
        if (useNnColor && options.exposureGains != nullptr) {
            return makeError(domain::contracts, ErrorCode::invalidArgument,
                             "DEVICE_TYPE 4 的 AI NNColor 分支会跳过普通增益补偿，"
                             "不能同时注入增益场");
        }
        ai.blend.mode =
            useNnColor ? BlendMode::seamLinearAiColor : BlendMode::seamLinear;
        ai.compensatedCoverageWithoutExposureGains = useNnColor;
        if (options.compensate && !useNnColor) {
            ai.compensate = true;
            ai.exposure = options.exposure;
        }
        if (options.exposureGains != nullptr) {
            ai.exposureGains = options.exposureGains;
        }
        auto stitched = stitchDualFisheyeWithAiFlow(master, slave, calibration,
                                                    remapOptions, viewHold, ai);
        if (!stitched) return std::move(stitched).error();
        result.panorama = std::move(stitched.value().panorama);
        result.usedNnColorAdjustment = useNnColor;
        return result;
    }

    SimpleStitchOptions simple;
    if (Status valid = fillSimpleOptions(options, resolved, deviceType, simple);
        !valid) {
        return std::move(valid).error();
    }
    auto stitched = stitchDualFisheyeSimple(master, slave, calibration,
                                            remapOptions, viewHold, simple);
    if (!stitched) return std::move(stitched).error();
    result.panorama = std::move(stitched.value().panorama);
    result.sunGlareGamma = std::move(stitched.value().sunGlareGamma);
    return result;
}

}  // namespace pano::recipes::studio1211
