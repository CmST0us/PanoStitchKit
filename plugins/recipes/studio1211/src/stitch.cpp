#include "pano/recipes/studio1211/stitch.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

#include "pano/recipes/studio1211/multiband.hpp"
#include "pano/recipes/studio1211/optical_flow.hpp"

namespace pano::recipes::studio1211 {
namespace {

Result<platforms::host::ImageBuffer> copySpan(
    const platforms::host::ImageSpan& image) {
    auto allocated = platforms::host::ImageBuffer::allocate(image.descriptor);
    if (!allocated) return std::move(allocated).error();
    platforms::host::ImageBuffer output = std::move(allocated).value();
    const std::size_t rowBytes = platforms::host::bytesPerPixel(
                                     image.descriptor.sample,
                                     image.descriptor.channels) *
                                 image.descriptor.width;
    for (std::size_t y = 0; y < image.descriptor.height; ++y) {
        std::copy_n(image.row(y), rowBytes, output.row(y));
    }
    return output;
}

}  // namespace

SeamCrop approximateSeamCrop(std::size_t panoramaHeight,
                             const RemapOptions& options,
                             std::size_t requestedHeight) noexcept {
    const std::size_t height = std::min(requestedHeight, panoramaHeight);
    const double center =
        0.5 * (options.masterOverlapBegin + options.masterOverlapEnd);
    const auto centeredRow = static_cast<std::int64_t>(
        std::llround(center * static_cast<double>(panoramaHeight) -
                     0.5 * static_cast<double>(height)));
    const auto firstRow = static_cast<std::size_t>(
        std::clamp(centeredRow, std::int64_t{0},
                   static_cast<std::int64_t>(panoramaHeight - height)));
    return {firstRow, height};
}

Result<platforms::host::ImageBuffer> composePanoramaFromSeam(
    const platforms::host::ImageSpan& upper,
    const platforms::host::ImageSpan& lower,
    const platforms::host::ImageSpan& seam, std::size_t firstRow) {
    if (Status valid = upper.validate(); !valid) return std::move(valid).error();
    if (Status valid = lower.validate(); !valid) return std::move(valid).error();
    if (Status valid = seam.validate(); !valid) return std::move(valid).error();
    if (upper.descriptor.width != lower.descriptor.width ||
        upper.descriptor.height != lower.descriptor.height ||
        upper.descriptor.sample != lower.descriptor.sample ||
        upper.descriptor.channels != lower.descriptor.channels ||
        seam.descriptor.width != upper.descriptor.width ||
        seam.descriptor.sample != upper.descriptor.sample ||
        seam.descriptor.channels != upper.descriptor.channels ||
        firstRow > upper.descriptor.height ||
        seam.descriptor.height > upper.descriptor.height - firstRow) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "接缝回填要求上下视图同尺寸同格式，且 seam 落在全景行范围内");
    }

    auto allocated = platforms::host::ImageBuffer::allocate(upper.descriptor);
    if (!allocated) return std::move(allocated).error();
    platforms::host::ImageBuffer output = std::move(allocated).value();
    const std::size_t rowBytes =
        platforms::host::bytesPerPixel(upper.descriptor.sample,
                                       upper.descriptor.channels) *
        upper.descriptor.width;
    for (std::size_t y = 0; y < upper.descriptor.height; ++y) {
        const std::uint8_t* source = nullptr;
        if (y < firstRow) {
            source = upper.row(y);
        } else if (y < firstRow + seam.descriptor.height) {
            source = seam.row(y - firstRow);
        } else {
            source = lower.row(y);
        }
        std::copy_n(source, rowBytes, output.row(y));
    }
    return output;
}

platforms::host::WarpedMaskBoundaries cropMaskBoundaries(
    const platforms::host::WarpedMaskBoundaries& source, std::size_t firstRow,
    std::size_t height) {
    platforms::host::WarpedMaskBoundaries output;
    const std::size_t width = source.firstImageLastValidRow.size();
    output.firstImageLastValidRow.resize(width);
    output.secondImageFirstValidRow.resize(width);
    const auto offset = static_cast<std::int64_t>(firstRow);
    const auto last = static_cast<std::int64_t>(height - 1U);
    const auto end = static_cast<std::int64_t>(height);
    for (std::size_t x = 0; x < width; ++x) {
        output.firstImageLastValidRow[x] = static_cast<std::int32_t>(std::clamp(
            static_cast<std::int64_t>(source.firstImageLastValidRow[x]) - offset,
            std::int64_t{0}, last));
        output.secondImageFirstValidRow[x] = static_cast<std::int32_t>(std::clamp(
            static_cast<std::int64_t>(source.secondImageFirstValidRow[x]) - offset,
            std::int64_t{0}, end));
    }
    return output;
}

void translateMaskBoundaries(platforms::host::WarpedMaskBoundaries& boundaries,
                             std::size_t firstRow,
                             std::size_t panoramaHeight) noexcept {
    const auto offset = static_cast<std::int64_t>(firstRow);
    const auto last = static_cast<std::int64_t>(panoramaHeight - 1U);
    const auto end = static_cast<std::int64_t>(panoramaHeight);
    for (std::int32_t& value : boundaries.firstImageLastValidRow) {
        value = static_cast<std::int32_t>(
            std::clamp(static_cast<std::int64_t>(value) + offset,
                       std::int64_t{0}, last));
    }
    for (std::int32_t& value : boundaries.secondImageFirstValidRow) {
        value = static_cast<std::int32_t>(
            std::clamp(static_cast<std::int64_t>(value) + offset,
                       std::int64_t{0}, end));
    }
}

Result<platforms::host::ImageBuffer> blendWarpedByMode(
    const platforms::host::ImageSpan& upper,
    const platforms::host::ImageSpan& lower,
    const platforms::host::WarpedMaskBoundaries& boundaries,
    const BlendOptions& blend) {
    if (isLinearBlendMode(blend.mode)) {
        return blendWarpedPanorama(upper, lower, boundaries, blend);
    }
    // multiband 与 AI-color 在融合内部不乘增益，所以在这里先乘。
    platforms::host::ImageBuffer gainedUpper;
    platforms::host::ImageBuffer gainedLower;
    platforms::host::ImageSpan viewUpper = upper;
    platforms::host::ImageSpan viewLower = lower;
    if (blend.slaveGain != 1.0) {
        auto gained = applyScalarGain(upper, blend.slaveGain);
        if (!gained) return std::move(gained).error();
        gainedUpper = std::move(gained).value();
        viewUpper = gainedUpper.span();
    }
    if (blend.masterGain != 1.0) {
        auto gained = applyScalarGain(lower, blend.masterGain);
        if (!gained) return std::move(gained).error();
        gainedLower = std::move(gained).value();
        viewLower = gainedLower.span();
    }

    const std::size_t panoramaHeight = upper.descriptor.height;
    switch (blend.mode) {
        case BlendMode::multibandAiColor: {
            auto colorOptions =
                makeNnColorBlendOptions(panoramaHeight, NnColorBlendPath::multiband);
            if (!colorOptions) return std::move(colorOptions).error();
            auto blended = blendNnColorMultiBand(
                viewUpper, viewLower, boundaries.firstImageLastValidRow,
                boundaries.secondImageFirstValidRow, colorOptions.value(),
                blend.multibandStep);
            if (!blended) return std::move(blended).error();
            return std::move(blended).value().image;
        }
        case BlendMode::novelLinearAiColor: {
            auto colorOptions = makeNnColorBlendOptions(
                panoramaHeight, NnColorBlendPath::novelLinear);
            if (!colorOptions) return std::move(colorOptions).error();
            auto blended = blendNnColorNovelLinear(
                viewUpper, viewLower, boundaries.firstImageLastValidRow,
                boundaries.secondImageFirstValidRow, colorOptions.value());
            if (!blended) return std::move(blended).error();
            return std::move(blended).value().image;
        }
        case BlendMode::seamLinearAiColor: {
            auto colorOptions =
                makeNnColorBlendOptions(panoramaHeight, NnColorBlendPath::seamLinear);
            if (!colorOptions) return std::move(colorOptions).error();
            auto blended = blendNnColorSeamLinear(
                viewUpper, viewLower, boundaries.firstImageLastValidRow,
                boundaries.secondImageFirstValidRow, blend.seamRow,
                colorOptions.value());
            if (!blended) return std::move(blended).error();
            return std::move(blended).value().image;
        }
        case BlendMode::multibandLowHigh:
        case BlendMode::multibandSeamLowHigh: {
            MultiBandOptions multiband;
            multiband.band_step = blend.multibandStep;
            // seam 行只在 seam 变体上给：非 seam 变体拿到非空 seam_y 会改走
            // 另一条 shader。
            if (blend.mode == BlendMode::multibandSeamLowHigh) {
                multiband.seam_y = blend.seamRow;
            }
            return blendMultiBandLowHigh(viewUpper, viewLower,
                                         boundaries.firstImageLastValidRow,
                                         boundaries.secondImageFirstValidRow,
                                         multiband);
        }
        default:
            return makeError(domain::contracts, ErrorCode::invalidArgument,
                             "未知的融合模式");
    }
}

Result<SimpleSeamStitchResult> stitchSimpleSeams(
    const platforms::host::ImageSpan& upper,
    const platforms::host::ImageSpan& lower,
    const SimpleStitchOptions& options) {
    if (Status valid = upper.validate(); !valid) return std::move(valid).error();
    if (Status valid = lower.validate(); !valid) return std::move(valid).error();
    if (upper.descriptor.width != lower.descriptor.width ||
        upper.descriptor.height != lower.descriptor.height) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "simpleStitchSeams 要求两张 seam 纹理尺寸相同");
    }
    if (upper.descriptor.sample != lower.descriptor.sample ||
        upper.descriptor.channels != lower.descriptor.channels ||
        upper.descriptor.channels != ChannelOrder::rgba) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "simpleStitchSeams 需要同格式、带 alpha 的四通道 seam 纹理");
    }

    platforms::host::ImageBuffer fusionUpper;
    platforms::host::ImageBuffer fusionLower;
    std::optional<platforms::host::ImageBuffer> sunGlareGamma;
    if (options.runSunGlareHost) {
        AbSunGlareOptions sunGlareOptions;
        sunGlareOptions.entry = DjiPisFlowAbSunGlareEntry::simple_stitch;
        sunGlareOptions.enable_sun_glare = options.enableSunGlare;
        sunGlareOptions.device_type = options.sunGlareDeviceType;
        // 未激活的组合仍把有效 gamma 原样带回结果，复现产品纹理未被改写。
        auto sunGlare = applyAbSunGlare(upper, lower, options.sunGlareGamma,
                                        sunGlareOptions);
        if (!sunGlare) return std::move(sunGlare).error();
        AbSunGlareResult result = std::move(sunGlare).value();
        fusionUpper = std::move(result.upper);
        fusionLower = std::move(result.lower);
        sunGlareGamma = std::move(result.gamma);
    } else {
        auto upperCopy = copySpan(upper);
        if (!upperCopy) return std::move(upperCopy).error();
        auto lowerCopy = copySpan(lower);
        if (!lowerCopy) return std::move(lowerCopy).error();
        fusionUpper = std::move(upperCopy).value();
        fusionLower = std::move(lowerCopy).value();
    }

    ExposureGainField computedGains;
    const ExposureGainField* activeGains = options.exposureGains;
    if (activeGains == nullptr && options.compensate) {
        auto calculated = computeExposureGainField(
            fusionUpper.span(), fusionLower.span(), options.exposure);
        if (!calculated) return std::move(calculated).error();
        computedGains = std::move(calculated).value();
        activeGains = &computedGains;
    }
    const bool compensated = activeGains != nullptr;
    if (compensated) {
        auto pair = applyExposureCompensation(fusionUpper.span(),
                                              fusionLower.span(), *activeGains);
        if (!pair) return std::move(pair).error();
        fusionUpper = std::move(pair.value().upper);
        fusionLower = std::move(pair.value().lower);
    }

    // 阈值与补偿联动，见头文件：补偿把接近 1 的 alpha 抬上去，0.5 会外扩过渡带。
    auto boundaries = updateWarpedMaskBoundaries(
        fusionUpper.span(), fusionLower.span(), compensated ? 0.99F : 0.5F);
    if (!boundaries) return std::move(boundaries).error();
    auto seam = blendWarpedByMode(fusionUpper.span(), fusionLower.span(),
                                  boundaries.value(), options.blend);
    if (!seam) return std::move(seam).error();

    SimpleSeamStitchResult result;
    result.seam = std::move(seam).value();
    result.boundaries = std::move(boundaries).value();
    result.computedExposureGains = std::move(computedGains);
    result.compensated = compensated;
    result.sunGlareGamma = std::move(sunGlareGamma);
    return result;
}

Result<SimpleStitchResult> stitchDualFisheyeSimple(
    const platforms::host::ImageSpan& master,
    const platforms::host::ImageSpan& slave,
    const DualLensCalibration& calibration, const RemapOptions& remapOptions,
    const ViewHoldOptions& viewHold, const SimpleStitchOptions& options) {
    if (Status valid = master.validate(); !valid) return std::move(valid).error();
    if (Status valid = slave.validate(); !valid) return std::move(valid).error();
    if (master.descriptor.sample != slave.descriptor.sample ||
        master.descriptor.channels != slave.descriptor.channels ||
        master.descriptor.channels != ChannelOrder::rgba) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "simpleStitchSeams 需要同格式、带 alpha 的四通道输入");
    }

    auto remap = buildPanoramaRemap(
        calibration, master.descriptor.width, master.descriptor.height,
        slave.descriptor.width, slave.descriptor.height, remapOptions, viewHold);
    if (!remap) return std::move(remap).error();
    auto rendered = renderRemapViews(master, slave, remap.value());
    if (!rendered) return std::move(rendered).error();
    auto stitched = stitchSimpleSeams(rendered.value().upper.span(),
                                      rendered.value().lower.span(), options);
    if (!stitched) return std::move(stitched).error();

    SimpleStitchResult result;
    result.panorama = std::move(stitched.value().seam);
    result.boundaries = std::move(stitched.value().boundaries);
    result.computedExposureGains =
        std::move(stitched.value().computedExposureGains);
    result.compensated = stitched.value().compensated;
    result.sunGlareGamma = std::move(stitched.value().sunGlareGamma);
    return result;
}

Result<platforms::host::ImageBuffer> stitchDualFisheye(
    const platforms::host::ImageSpan& master,
    const platforms::host::ImageSpan& slave,
    const DualLensCalibration& calibration, const RemapOptions& remapOptions,
    const ViewHoldOptions& viewHold, const BlendOptions& blend) {
    if (Status valid = master.validate(); !valid) return std::move(valid).error();
    if (Status valid = slave.validate(); !valid) return std::move(valid).error();
    if (master.descriptor.sample == slave.descriptor.sample &&
        master.descriptor.channels == slave.descriptor.channels &&
        master.descriptor.channels == ChannelOrder::rgba) {
        SimpleStitchOptions options;
        options.blend = blend;
        auto stitched = stitchDualFisheyeSimple(master, slave, calibration,
                                                remapOptions, viewHold, options);
        if (!stitched) return std::move(stitched).error();
        return std::move(stitched).value().panorama;
    }
    auto remap = buildPanoramaRemap(
        calibration, master.descriptor.width, master.descriptor.height,
        slave.descriptor.width, slave.descriptor.height, remapOptions, viewHold);
    if (!remap) return std::move(remap).error();
    return blendRemap(master, slave, remap.value(), blend);
}

Result<platforms::host::Rgba16Buffer> stitchDualFisheyeRgba16(
    const platforms::host::Rgba16Span& master,
    const platforms::host::Rgba16Span& slave,
    const DualLensCalibration& calibration, const RemapOptions& remapOptions,
    const ViewHoldOptions& viewHold, const BlendOptions& blend) {
    auto remap =
        buildPanoramaRemap(calibration, master.width, master.height, slave.width,
                           slave.height, remapOptions, viewHold);
    if (!remap) return std::move(remap).error();
    return blendRemapRgba16(master, slave, remap.value(), blend);
}

}  // namespace pano::recipes::studio1211
