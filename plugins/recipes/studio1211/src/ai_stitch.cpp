#include "pano/core/profile.hpp"
#include "pano/recipes/studio1211/ai_stitch.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

#include "pano/recipes/studio1211/seam.hpp"
#include "pano/recipes/studio1211/studio_dispatch.hpp"

namespace pano::recipes::studio1211 {
namespace {

bool blendUsesSeam(BlendMode mode) noexcept {
    return mode == BlendMode::seamLinear || mode == BlendMode::seamLinearAiColor ||
           mode == BlendMode::multibandSeamLowHigh;
}

// 把一张图的 alpha 取出来、缩放成光流网格大小的有效性掩码。
// 不带 alpha 的输入视为**全有效**——而不是全无效：产品的 RGB 输入没有掩码概念。
Result<std::vector<std::uint8_t>> resizeValidityMask(
    const platforms::host::ImageSpan& source, std::size_t width,
    std::size_t height) {
    std::vector<std::uint8_t> output(width * height, 255U);
    if (source.descriptor.channels != ChannelOrder::rgba) return output;
    std::vector<std::uint8_t> alpha(source.descriptor.width *
                                    source.descriptor.height);
    for (std::size_t y = 0; y < source.descriptor.height; ++y) {
        const std::uint8_t* row = source.row(y);
        for (std::size_t x = 0; x < source.descriptor.width; ++x) {
            alpha[y * source.descriptor.width + x] = row[x * 4U + 3U];
        }
    }
    const MaskSpan view{alpha.data(), source.descriptor.width,
                        source.descriptor.height, source.descriptor.width};
    return resizeMcvLinearMask(view, width, height);
}

platforms::host::ImageSpan cropRows(const platforms::host::ImageBuffer& image,
                                    std::size_t firstRow, std::size_t height) {
    platforms::host::ImageSpan span = image.span();
    span.data = image.pixels.data() + firstRow * image.rowStride;
    span.descriptor.height = static_cast<std::uint32_t>(height);
    return span;
}

platforms::host::ImageSpan cropRows(const platforms::host::ImageSpan& image,
                                    std::size_t firstRow, std::size_t height) {
    platforms::host::ImageSpan span = image;
    span.data = image.data + firstRow * image.rowStride;
    span.descriptor.height = static_cast<std::uint32_t>(height);
    return span;
}

}  // namespace

Result<AiRuntimeSeamGeometry> calculateAiRuntimeSeamGeometry(
    std::size_t wideHeight, float cropRatioTop, float cropRatioBottom) {
    const auto intMax =
        static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max());
    if (wideHeight == 0U || wideHeight > intMax) {
        return makeError(domain::contracts, ErrorCode::outOfBounds,
                         "AI 的 Hwide 必须落在产品的 int32 尺寸范围内");
    }
    if (!std::isfinite(cropRatioTop) || !std::isfinite(cropRatioBottom) ||
        cropRatioTop < 1.0F || cropRatioBottom < 1.0F) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "AI 的 top/bottom 裁切比例必须是不小于 1 的有限数");
    }

    const float denominator = cropRatioTop + cropRatioBottom;
    const float factor =
        2.0F * std::min(cropRatioTop, cropRatioBottom) / denominator;
    const float scaled = factor * static_cast<float>(wideHeight);
    if (!std::isfinite(denominator) || denominator <= 0.0F ||
        !std::isfinite(factor) || factor <= 0.0F || !std::isfinite(scaled) ||
        scaled < 0.5F) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "AI 的原始裁切比例算不出有效的 core 高度");
    }

    // 先"最近整数、半值远离零"，再只在 factor 偏离 1 时向下对齐到偶数。
    auto coreHeight = static_cast<std::size_t>(std::round(scaled));
    if (static_cast<double>(std::fabs(factor - 1.0F)) > 1.0e-6) {
        coreHeight &= ~std::size_t{1U};
    }
    if (coreHeight == 0U || coreHeight > wideHeight) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "AI 的 core 高度为零或大于 Hwide");
    }

    // 是否回填 cap **只由两个原始比例之差**决定，与上面的取偶条件彼此独立。
    const bool needCrop =
        static_cast<double>(std::fabs(cropRatioTop - cropRatioBottom)) > 1.0e-6;
    if (!needCrop) {
        if (coreHeight != wideHeight) {
            return makeError(domain::contracts, ErrorCode::unsupported,
                             "比例差没触发裁切，但 core 与 Hwide 不同，"
                             "产品的输入契约在这里不安全");
        }
        return AiRuntimeSeamGeometry{wideHeight, 0U, wideHeight};
    }

    const std::size_t capHeight = wideHeight - coreHeight;
    if (wideHeight > intMax - capHeight) {
        return makeError(domain::contracts, ErrorCode::outOfBounds,
                         "回填上下 cap 后的输出高度超出 int32 范围");
    }
    return AiRuntimeSeamGeometry{coreHeight, capHeight, wideHeight + capHeight};
}

Result<platforms::host::ImageBuffer> composeAiSeamWithCaps(
    const platforms::host::ImageSpan& upperWide,
    const platforms::host::ImageSpan& lowerWide,
    const platforms::host::ImageSpan& blendedCore,
    const AiRuntimeSeamGeometry& geometry) {
    if (upperWide.descriptor.width != lowerWide.descriptor.width ||
        upperWide.descriptor.height != lowerWide.descriptor.height ||
        upperWide.descriptor.sample != lowerWide.descriptor.sample ||
        upperWide.descriptor.channels != lowerWide.descriptor.channels ||
        blendedCore.descriptor.width != upperWide.descriptor.width ||
        blendedCore.descriptor.height != geometry.coreHeight ||
        blendedCore.descriptor.sample != upperWide.descriptor.sample ||
        blendedCore.descriptor.channels != upperWide.descriptor.channels ||
        geometry.capHeight + geometry.coreHeight != upperWide.descriptor.height ||
        geometry.outputHeight !=
            upperWide.descriptor.height + geometry.capHeight) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "AI 的 core/cap 组合尺寸不一致");
    }
    ImageDescriptor descriptor = upperWide.descriptor;
    descriptor.height = static_cast<std::uint32_t>(geometry.outputHeight);
    auto allocated = platforms::host::ImageBuffer::allocate(descriptor);
    if (!allocated) return std::move(allocated).error();
    platforms::host::ImageBuffer output = std::move(allocated).value();
    const std::size_t rowBytes =
        pano::bytesPerPixel(upperWide.descriptor.sample,
                                       upperWide.descriptor.channels) *
        upperWide.descriptor.width;

    // 方向固定：upper 的头部、融合好的 core、lower 的尾部。top 与 bottom 谁大
    // 都不交换。
    for (std::size_t y = 0; y < geometry.capHeight; ++y) {
        std::copy_n(upperWide.row(y), rowBytes, output.row(y));
    }
    for (std::size_t y = 0; y < geometry.coreHeight; ++y) {
        std::copy_n(blendedCore.row(y), rowBytes,
                    output.row(geometry.capHeight + y));
    }
    for (std::size_t y = 0; y < geometry.capHeight; ++y) {
        std::copy_n(lowerWide.row(geometry.coreHeight + y), rowBytes,
                    output.row(upperWide.descriptor.height + y));
    }
    return output;
}

Result<AiFlowSeamStitchResult> stitchAiFlowSeams(
    const platforms::host::ImageSpan& upper,
    const platforms::host::ImageSpan& lower,
    const AiFlowStitchOptions& options) {
    if (Status valid = upper.validate(); !valid) return std::move(valid).error();
    if (Status valid = lower.validate(); !valid) return std::move(valid).error();
    if (upper.descriptor.width != lower.descriptor.width ||
        upper.descriptor.height != lower.descriptor.height) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "AI 拼接要求两张 seam 输入尺寸相同");
    }
    if (upper.descriptor.sample != lower.descriptor.sample ||
        upper.descriptor.channels != lower.descriptor.channels ||
        upper.descriptor.channels != ChannelOrder::rgba) {
        return makeError(domain::contracts, ErrorCode::unsupported,
                         "AI 拼接要求同格式、带 alpha 的四通道 seam 输入");
    }

    auto geometry = calculateAiRuntimeSeamGeometry(
        upper.descriptor.height, options.seamCropRatioTop,
        options.seamCropRatioBottom);
    if (!geometry) return std::move(geometry).error();
    const std::size_t capHeight = geometry.value().capHeight;
    // upper 往下让出 cap，lower 从顶部起算：这两个偏移**不对称**，交换它们
    // 会让两路错开整整一个 cap 而尺寸仍然对得上。
    const platforms::host::ImageSpan upperCore =
        cropRows(upper, capHeight, geometry.value().coreHeight);
    const platforms::host::ImageSpan lowerCore =
        cropRows(lower, 0U, geometry.value().coreHeight);

    auto estimated =
        estimateAiFlow(upperCore, lowerCore, options.flow, options.temporalState);
    if (!estimated) return std::move(estimated).error();
    return stitchAiFlowSeamsWithFlow(upper, lower, std::move(estimated).value(),
                                     options);
}

Result<AiFlowSeamStitchResult> stitchAiFlowSeamsWithFlow(
    const platforms::host::ImageSpan& upper,
    const platforms::host::ImageSpan& lower, AiFlowResult flowResult,
    const AiFlowStitchOptions& options) {
    // 几何在这里**重新算一遍**，而不是由上面那条路传下来：这个入口是给
    // "光流已经在别处（可能是别的资源域、别的进程）算好了"的调用方用的，
    // 它手里只有两张 seam 与那份光流。同一对比例算出同一个几何，不需要中间人。
    if (Status valid = upper.validate(); !valid) return std::move(valid).error();
    if (Status valid = lower.validate(); !valid) return std::move(valid).error();
    if (upper.descriptor.width != lower.descriptor.width ||
        upper.descriptor.height != lower.descriptor.height) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "AI 拼接要求两张 seam 输入尺寸相同");
    }
    if (upper.descriptor.sample != lower.descriptor.sample ||
        upper.descriptor.channels != lower.descriptor.channels ||
        upper.descriptor.channels != ChannelOrder::rgba) {
        return makeError(domain::contracts, ErrorCode::unsupported,
                         "AI 拼接要求同格式、带 alpha 的四通道 seam 输入");
    }
    auto geometry = calculateAiRuntimeSeamGeometry(
        upper.descriptor.height, options.seamCropRatioTop,
        options.seamCropRatioBottom);
    if (!geometry) return std::move(geometry).error();
    const std::size_t capHeight = geometry.value().capHeight;
    const platforms::host::ImageSpan upperCore =
        cropRows(upper, capHeight, geometry.value().coreHeight);
    const platforms::host::ImageSpan lowerCore =
        cropRows(lower, 0U, geometry.value().coreHeight);
    // 光流必须是在 **core** 上算的。拿整张 Hwide 上算的流进来会让 warp 整体
    // 错开一个 cap，而尺寸仍然对得上——所以这一条要在用它之前就拦住。
    const auto flowWidthAtSource = flowResult.sourceWidth != 0
        ? flowResult.sourceWidth : flowResult.alignment.width;
    const auto flowHeightAtSource = flowResult.sourceHeight != 0
        ? flowResult.sourceHeight : flowResult.alignment.height;
    if (flowWidthAtSource != upperCore.descriptor.width ||
        flowHeightAtSource != upperCore.descriptor.height) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "传入的光流不是在 core 上算的：尺寸与裁剪后的 seam 不符");
    }
    AiFlowResult flow = std::move(flowResult);

    DynamicSeamFinder localFinder;
    DynamicSeamFinder* finder =
        options.seamFinder != nullptr ? options.seamFinder : &localFinder;
    const std::size_t flowWidth = flow.computationWidth;
    const std::size_t flowHeight = flow.computationHeight;
    ProfileScope seamProfile{"ordinary.seam"};
    auto upperMask = resizeValidityMask(upperCore, flowWidth, flowHeight);
    if (!upperMask) return std::move(upperMask).error();
    auto lowerMask = resizeValidityMask(lowerCore, flowWidth, flowHeight);
    if (!lowerMask) return std::move(lowerMask).error();
    const MaskSpan upperMaskView{upperMask.value().data(), flowWidth, flowHeight,
                                 flowWidth};
    const MaskSpan lowerMaskView{lowerMask.value().data(), flowWidth, flowHeight,
                                 flowWidth};
    auto dynamicSeam =
        finder->compute(flow.firstToSecondGrid.span(), flow.secondToFirstGrid.span(),
                        upperMaskView, lowerMaskView);
    if (!dynamicSeam) return std::move(dynamicSeam).error();
    auto upscaled = upscaleSeamPrecise(
        dynamicSeam.value().seamY, dynamicSeam.value().seamY.size(), flowHeight,
        upperCore.descriptor.width, upperCore.descriptor.height);
    if (!upscaled) return std::move(upscaled).error();
    std::vector<std::int32_t> seamRow = std::move(upscaled).value();

    seamProfile.finish();
    ProfileScope warpProfile{"ordinary.warp"};
    auto warped = options.images
        ? options.images->warpViews(upperCore, lowerCore, flow)
        : ownedAiWarpedViews(warpAiFlowAlignedPair(upperCore, lowerCore, flow));
    if (!warped) return std::move(warped).error();
    warpProfile.finish();
    AiWarpedViews warpedViews = std::move(warped).value();
    auto firstWarped = warpedViews.upper, secondWarped = warpedViews.lower;
    FlowWarpedPair fusionViews;

    // ---- 产品 OQ101 那条：逐列 CPST 补偿，在融合循环里做 ----
    //
    // 顺序逐字照参考实现（`DjiAiOverlapStitcher::process`）：**先**在未校正的
    // warp 对上扫覆盖边界（阈值 0.99），**再**分析，最后一次补偿融合。把扫边界
    // 放到分析之后不会报错，但边界会是另一组数——那一组决定每一列的过渡带，
    // 接缝会整体移位。
    if (options.columnCompensation != nullptr) {
        if (options.exposureGains != nullptr || options.compensate) {
            return makeError(domain::contracts, ErrorCode::unsupportedCombination,
                             "逐列 CPST 补偿与曝光增益补偿是两条互斥的路");
        }
        if (!blendUsesSeam(options.blend.mode)) {
            return makeError(domain::contracts, ErrorCode::unsupportedCombination,
                             "逐列 CPST 补偿的融合要用动态接缝，融合模式不带接缝");
        }
        ProfileScope boundsProfile{"ordinary.bounds"};
        auto updatedForCompensation = updateWarpedMaskBoundaries(
            firstWarped, secondWarped, 0.99F);
        if (!updatedForCompensation) {
            return std::move(updatedForCompensation).error();
        }
        platforms::host::WarpedMaskBoundaries compensatedBounds =
            std::move(updatedForCompensation).value();
        boundsProfile.finish();
        ProfileScope analysisProfile{"ordinary.compensation_analysis"};
        auto analyzed = options.columnCompensation->analyze(
            firstWarped, secondWarped);
        if (!analyzed) return std::move(analyzed).error();
        analysisProfile.finish();
        ProfileScope blendProfile{"ordinary.compensated_blend"};
        auto blendedCore = options.images ? options.images->blend(
            firstWarped, secondWarped,
            compensatedBounds, seamRow, analyzed.value().parameters, options.compensationDevice)
            : platforms::host::blendCompensatedSeam(
            firstWarped, secondWarped,
            compensatedBounds, seamRow, analyzed.value().parameters,
            options.compensationDevice,
            platforms::host::studio1211CompensatedSeamBlend());
        blendProfile.finish();
        if (!blendedCore) return std::move(blendedCore).error();
        auto composedSeam = composeAiSeamWithCaps(
            upper, lower, blendedCore.value().span(), geometry.value());
        if (!composedSeam) return std::move(composedSeam).error();

        AiFlowSeamStitchResult compensatedResult;
        compensatedResult.seam = std::move(composedSeam).value();
        compensatedResult.compensation = std::move(analyzed).value();
        compensatedResult.flow = std::move(flow);
        compensatedResult.boundaries = std::move(compensatedBounds);
        translateMaskBoundaries(compensatedResult.boundaries, capHeight,
                                compensatedResult.seam.descriptor.height);
        compensatedResult.seamRow = std::move(seamRow);
        for (std::int32_t& row : compensatedResult.seamRow) {
            row += static_cast<std::int32_t>(capHeight);
        }
        return compensatedResult;
    }

    ExposureGainField computedGains;
    const ExposureGainField* activeGains = options.exposureGains;
    if (activeGains == nullptr && options.compensate) {
        auto calculated = computeExposureGainField(
            firstWarped, secondWarped, options.exposure);
        if (!calculated) return std::move(calculated).error();
        computedGains = std::move(calculated).value();
        activeGains = &computedGains;
    }
    if (activeGains != nullptr) {
        auto compensated = applyExposureCompensation(
            firstWarped, secondWarped, *activeGains);
        if (!compensated) return std::move(compensated).error();
        fusionViews.upper = std::move(compensated.value().upper);
        fusionViews.lower = std::move(compensated.value().lower);
        firstWarped = fusionViews.upper.span();
        secondWarped = fusionViews.lower.span();
    }

    // aiStitchSeams 没有 isDynamic：产品每次都在 AI warp 之后刷新边界。
    const float coverageThreshold =
        activeGains == nullptr && !options.compensatedCoverageWithoutExposureGains
            ? 0.5F
            : 0.99F;
    auto updated = updateWarpedMaskBoundaries(
        firstWarped, secondWarped, coverageThreshold);
    if (!updated) return std::move(updated).error();
    platforms::host::WarpedMaskBoundaries boundaries = std::move(updated).value();

    BlendOptions blend = options.blend;
    if (blendUsesSeam(blend.mode)) blend.seamRow = seamRow;
    auto blendedCore = blendWarpedByMode(firstWarped,
                                         secondWarped, boundaries,
                                         blend);
    if (!blendedCore) return std::move(blendedCore).error();
    auto composed = composeAiSeamWithCaps(upper, lower, blendedCore.value().span(),
                                          geometry.value());
    if (!composed) return std::move(composed).error();

    AiFlowSeamStitchResult result;
    result.seam = std::move(composed).value();
    result.flow = std::move(flow);
    result.boundaries = std::move(boundaries);
    translateMaskBoundaries(result.boundaries, capHeight,
                            result.seam.descriptor.height);
    result.seamRow = std::move(seamRow);
    for (std::int32_t& row : result.seamRow) {
        row += static_cast<std::int32_t>(capHeight);
    }
    return result;
}

Result<AiFlowStitchResult> stitchDualFisheyeWithAiFlow(
    const platforms::host::ImageSpan& master,
    const platforms::host::ImageSpan& slave,
    const DualLensCalibration& calibration, const RemapOptions& remapOptions,
    const ViewHoldOptions& viewHold, const AiFlowStitchOptions& options) {
    if (Status valid = master.validate(); !valid) return std::move(valid).error();
    if (Status valid = slave.validate(); !valid) return std::move(valid).error();
    if (master.descriptor.sample != slave.descriptor.sample ||
        master.descriptor.channels != slave.descriptor.channels ||
        master.descriptor.channels != ChannelOrder::rgba) {
        return makeError(domain::contracts, ErrorCode::unsupported,
                         "AI 拼接要求同格式、带 alpha 的四通道输入，alpha 是有效性掩码");
    }
    if (static_cast<double>(std::fabs(options.seamCropRatioTop -
                                      options.seamCropRatioBottom)) > 1.0e-6) {
        // 见头文件：非对称裁剪产出的 seam 比原带还高，便捷入口没有坐标映射
        // 能把它贴回中央行带。
        return makeError(domain::contracts, ErrorCode::unsupported,
                         "非对称裁切会产出高于 Hwide 的 seam；便捷入口缺少产品的"
                         "坐标映射，请改用已提取 seam 的严格入口");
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
    seamGeometryOptions.stitchType = 3;
    seamGeometryOptions.aiCropRatioTop = options.seamCropRatioTop;
    seamGeometryOptions.aiCropRatioBottom = options.seamCropRatioBottom;
    seamGeometryOptions.aiInnerRatio = options.seamInnerRatio;
    auto seamGeometry = calculateSeamGeometry(seamGeometryOptions);
    if (!seamGeometry) return std::move(seamGeometry).error();
    const SeamCrop crop = approximateSeamCrop(
        panoramaHeight, remapOptions, seamGeometry.value().extractedHeight);
    const platforms::host::ImageSpan upperSeam =
        cropRows(staticViews.value().upper, crop.firstRow, crop.height);
    const platforms::host::ImageSpan lowerSeam =
        cropRows(staticViews.value().lower, crop.firstRow, crop.height);
    auto stitched = stitchAiFlowSeams(upperSeam, lowerSeam, options);
    if (!stitched) return std::move(stitched).error();

    auto panorama = composePanoramaFromSeam(
        staticViews.value().upper.span(), staticViews.value().lower.span(),
        stitched.value().seam.span(), crop.firstRow);
    if (!panorama) return std::move(panorama).error();

    AiFlowStitchResult result;
    result.panorama = std::move(panorama).value();
    result.flow = std::move(stitched.value().flow);
    result.boundaries = std::move(stitched.value().boundaries);
    translateMaskBoundaries(result.boundaries, crop.firstRow, panoramaHeight);
    result.seamRow = std::move(stitched.value().seamRow);
    for (std::int32_t& row : result.seamRow) {
        row += static_cast<std::int32_t>(crop.firstRow);
    }
    result.seamCropY = crop.firstRow;
    result.seamCropHeight = crop.height;
    return result;
}

}  // namespace pano::recipes::studio1211
