#include "pano/recipes/studio1211/flow_stitch.hpp"

#include <utility>
#include "pano/core/profile.hpp"

#include "pano/recipes/studio1211/ab_sun_glare.hpp"
#include "pano/recipes/studio1211/studio_dispatch.hpp"

namespace pano::recipes::studio1211 {

Result<FlowSeamComposition> FlowSeamBlending::warpAndComposeWithExposure(
    platforms::host::ImageSpan upper, platforms::host::ImageSpan lower,
    const BidirectionalFlow& flow, const ExposurePipelineOptions& exposure,
    float threshold, std::int32_t bandStep) {
    auto warped = warp(upper, lower, flow);
    if (!warped) return std::move(warped).error();
    return composeWithExposure(warped.value().upper.span(),
                               warped.value().lower.span(), exposure, threshold, bandStep);
}

Result<FlowSeamComposition> FlowSeamBlending::composeWithExposure(
    platforms::host::ImageSpan upper, platforms::host::ImageSpan lower,
    const ExposurePipelineOptions& exposure, float threshold, std::int32_t bandStep) {
    ProfileScope exposureProfile("PISFlowAB exposure solver and statistics");
    auto gains = computeExposureGainField(upper, lower, exposure);
    exposureProfile.finish();
    if (!gains) return std::move(gains).error();
    return compose(upper, lower, &gains.value(), threshold, bandStep);
}

Result<FlowSeamStitchResult> stitchFlowSeams(
    const platforms::host::ImageSpan& upper,
    const platforms::host::ImageSpan& lower, const FlowStitchOptions& options,
    const platforms::host::WarpedMaskBoundaries* staticBoundaries) {
    ProfileScope stitchProfile("PISFlowAB stitch total");
    if (Status valid = upper.validate(); !valid) return std::move(valid).error();
    if (Status valid = lower.validate(); !valid) return std::move(valid).error();
    if (upper.descriptor.width != lower.descriptor.width ||
        upper.descriptor.height != lower.descriptor.height) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "光流拼接要求两张 seam 输入尺寸相同");
    }
    if (upper.descriptor.sample != lower.descriptor.sample ||
        upper.descriptor.channels != lower.descriptor.channels ||
        (upper.descriptor.channels != ChannelOrder::rgba &&
         upper.descriptor.channels != ChannelOrder::bgra)) {
        return makeError(domain::contracts, ErrorCode::unsupported,
                         "光流拼接要求同格式、带 alpha 的四通道 seam 输入");
    }
    if (!options.updateDynamicBoundaries) {
        // 缺静态边界不是"退化成动态刷新"，是错误：悄悄改用动态边界会让"这一帧
        // 固定用上一次的几何"这个意图失效，而画面看起来仍然合理。
        if (staticBoundaries == nullptr ||
            staticBoundaries->firstImageLastValidRow.size() !=
                upper.descriptor.width ||
            staticBoundaries->secondImageFirstValidRow.size() !=
                upper.descriptor.width) {
            return makeError(domain::contracts, ErrorCode::invalidArgument,
                             "关闭动态边界刷新时必须提供每列完整的静态边界");
        }
    }

    AbSunGlareOptions sunGlareOptions;
    sunGlareOptions.copy_unmodified_full = false;
    if (options.acceleratedBlend)
        sunGlareOptions.low_preparer = options.acceleratedBlend->lowImagePreparer();
    sunGlareOptions.entry = DjiPisFlowAbSunGlareEntry::flow_stitch;
    sunGlareOptions.enable_sun_glare = options.enableSunGlare;
    sunGlareOptions.low_level = options.sunGlareLowLevel;
    sunGlareOptions.coarsest_scale = options.flow.coarsestScale;
    sunGlareOptions.device_type = options.sunGlareDeviceType;
    ProfileScope preparationProfile("PISFlowAB low preparation");
    auto sunGlare =
        applyAbSunGlare(upper, lower, options.sunGlareGamma, sunGlareOptions);
    preparationProfile.finish();
    if (!sunGlare) return std::move(sunGlare).error();
    AbSunGlareResult sunGlareResult = std::move(sunGlare).value();
    const auto fullUpper = sunGlareResult.rendered ? sunGlareResult.upper.span() : upper;
    const auto fullLower = sunGlareResult.rendered ? sunGlareResult.lower.span() : lower;

    // 见头文件：low 是去眩光**之前**那一份，full 才是可能被改写的。改用
    // estimatePisFlow 让它自己下采样，实测五档全部分叉（含去眩光关闭的四档）。
    ProfileScope flowProfile("PISFlowAB flow solver");
    auto flow = estimatePisFlowWithPreparedLow(
        fullUpper, fullLower,
        sunGlareResult.upper_low.span(), sunGlareResult.lower_low.span(),
        options.flow, options.temporalState);
    flowProfile.finish();
    if (!flow) return std::move(flow).error();
    const bool accelerateBlend = options.acceleratedBlend &&
        options.blend.mode == BlendMode::multibandLowHigh &&
        options.blend.masterGain == 1.0 && options.blend.slaveGain == 1.0;
    auto exposure = options.exposure;
    if (!exposure.statisticsComputer && options.acceleratedBlend)
        exposure.statisticsComputer =
            options.acceleratedBlend->exposureStatisticsComputer();
    if (accelerateBlend && options.updateDynamicBoundaries &&
        !options.exposureGains && options.compensate) {
        auto composed = options.acceleratedBlend->warpAndComposeWithExposure(
            fullUpper, fullLower, flow.value(), exposure, 0.99F,
            options.blend.multibandStep);
        if (!composed) return std::move(composed).error();
        return FlowSeamStitchResult{std::move(composed.value().seam),
                                   std::move(flow).value(),
                                   std::move(composed.value().boundaries),
                                   std::move(sunGlareResult.gamma)};
    }
    ProfileScope warpProfile("PISFlowAB warp complete");
    auto warped = options.acceleratedBlend
        ? options.acceleratedBlend->warp(fullUpper, fullLower, flow.value())
        : warpFlowAlignedPair(fullUpper, fullLower, flow.value());
    warpProfile.finish();
    if (!warped) return std::move(warped).error();

    FlowWarpedPair fusionViews = std::move(warped).value();
    ExposureGainField computedGains;
    const ExposureGainField* activeGains = options.exposureGains;
    if (accelerateBlend && options.updateDynamicBoundaries) {
        const float threshold =
            activeGains == nullptr && !options.compensate &&
                    !options.compensatedCoverageWithoutExposureGains
                ? 0.5F : 0.99F;
        auto composed = options.acceleratedBlend->compose(
                fusionViews.upper.span(), fusionViews.lower.span(), activeGains,
                threshold, options.blend.multibandStep);
        if (!composed) return std::move(composed).error();
        FlowSeamStitchResult result;
        result.seam = std::move(composed.value().seam);
        result.boundaries = std::move(composed.value().boundaries);
        result.flow = std::move(flow).value();
        result.sunGlareGamma = std::move(sunGlareResult.gamma);
        return result;
    }
    if (activeGains == nullptr && options.compensate) {
        ProfileScope profile{"PISFlowAB exposure statistics"};
        auto calculated = computeExposureGainField(
            fusionViews.upper.span(), fusionViews.lower.span(), exposure);
        if (!calculated) return std::move(calculated).error();
        computedGains = std::move(calculated).value();
        activeGains = &computedGains;
    }
    if (activeGains != nullptr) {
        ProfileScope profile{"PISFlowAB exposure apply"};
        auto compensated = applyExposureCompensation(
            fusionViews.upper.span(), fusionViews.lower.span(), *activeGains);
        if (!compensated) return std::move(compensated).error();
        fusionViews.upper = std::move(compensated.value().upper);
        fusionViews.lower = std::move(compensated.value().lower);
    }

    platforms::host::WarpedMaskBoundaries boundaries;
    if (options.updateDynamicBoundaries) {
        ProfileScope profile{"PISFlowAB boundaries"};
        // AI 颜色那条路由没跑普通补偿，却仍要按"已补偿"用 0.99 重扫。
        const float coverageThreshold =
            activeGains == nullptr &&
                    !options.compensatedCoverageWithoutExposureGains
                ? 0.5F
                : 0.99F;
        auto updated = updateWarpedMaskBoundaries(
            fusionViews.upper.span(), fusionViews.lower.span(), coverageThreshold);
        if (!updated) return std::move(updated).error();
        boundaries = std::move(updated).value();
    } else {
        boundaries = *staticBoundaries;
    }

    ProfileScope blendProfile{"PISFlowAB blend"};
    auto seam = accelerateBlend
        ? options.acceleratedBlend->multiband(fusionViews.upper.span(),
                                            fusionViews.lower.span(), boundaries,
                                            options.blend.multibandStep)
        : blendWarpedByMode(fusionViews.upper.span(), fusionViews.lower.span(),
                            boundaries, options.blend);
    if (!seam) return std::move(seam).error();

    FlowSeamStitchResult result;
    result.seam = std::move(seam).value();
    result.flow = std::move(flow).value();
    result.boundaries = std::move(boundaries);
    result.sunGlareGamma = std::move(sunGlareResult.gamma);
    return result;
}

Result<FlowStitchResult> stitchDualFisheyeWithFlow(
    const platforms::host::ImageSpan& master,
    const platforms::host::ImageSpan& slave,
    const DualLensCalibration& calibration, const RemapOptions& remapOptions,
    const ViewHoldOptions& viewHold, const FlowStitchOptions& options) {
    if (Status valid = master.validate(); !valid) return std::move(valid).error();
    if (Status valid = slave.validate(); !valid) return std::move(valid).error();
    if (master.descriptor.sample != slave.descriptor.sample ||
        master.descriptor.channels != slave.descriptor.channels ||
        master.descriptor.channels != ChannelOrder::rgba) {
        return makeError(domain::contracts, ErrorCode::unsupported,
                         "光流拼接要求同格式、带 alpha 的四通道输入，alpha 是有效性掩码");
    }

    auto remap = buildPanoramaRemap(
        calibration, master.descriptor.width, master.descriptor.height,
        slave.descriptor.width, slave.descriptor.height, remapOptions, viewHold);
    if (!remap) return std::move(remap).error();
    auto staticViews = renderRemapViews(master, slave, remap.value());
    if (!staticViews) return std::move(staticViews).error();

    const std::size_t panoramaWidth = staticViews.value().upper.descriptor.width;
    const std::size_t panoramaHeight = staticViews.value().upper.descriptor.height;
    SeamGeometryOptions seamGeometryOptions;
    seamGeometryOptions.halfSize = static_cast<double>(panoramaWidth) * 0.5;
    seamGeometryOptions.stitchType = 0;
    seamGeometryOptions.seamOverlapRatio = options.seamOverlapRatio;
    auto seamGeometry = calculateSeamGeometry(seamGeometryOptions);
    if (!seamGeometry) return std::move(seamGeometry).error();
    const SeamCrop crop = approximateSeamCrop(panoramaHeight, remapOptions,
                                              seamGeometry.value().extractedHeight);

    const auto cropSpan = [&crop](const platforms::host::ImageBuffer& image) {
        platforms::host::ImageSpan span = image.span();
        span.data = image.pixels.data() + crop.firstRow * image.rowStride;
        span.descriptor.height = static_cast<std::uint32_t>(crop.height);
        return span;
    };
    const platforms::host::ImageSpan upperSeam = cropSpan(staticViews.value().upper);
    const platforms::host::ImageSpan lowerSeam = cropSpan(staticViews.value().lower);

    platforms::host::WarpedMaskBoundaries fullStatic;
    fullStatic.firstImageLastValidRow = remap.value().slaveLastValidRow;
    fullStatic.secondImageFirstValidRow = remap.value().masterFirstValidRow;
    const platforms::host::WarpedMaskBoundaries croppedStatic =
        cropMaskBoundaries(fullStatic, crop.firstRow, crop.height);
    auto stitched = stitchFlowSeams(
        upperSeam, lowerSeam, options,
        options.updateDynamicBoundaries ? nullptr : &croppedStatic);
    if (!stitched) return std::move(stitched).error();

    auto panorama = composePanoramaFromSeam(
        staticViews.value().upper.span(), staticViews.value().lower.span(),
        stitched.value().seam.span(), crop.firstRow);
    if (!panorama) return std::move(panorama).error();

    FlowStitchResult result;
    result.panorama = std::move(panorama).value();
    result.flow = std::move(stitched.value().flow);
    result.boundaries = std::move(stitched.value().boundaries);
    translateMaskBoundaries(result.boundaries, crop.firstRow, panoramaHeight);
    result.seamCropY = crop.firstRow;
    result.seamCropHeight = crop.height;
    result.sunGlareGamma = std::move(stitched.value().sunGlareGamma);
    return result;
}

}  // namespace pano::recipes::studio1211
