#include "pano/recipes/studio1211/warped_blend.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#include "pano/recipes/studio1211/multiband_weights.hpp"

namespace pano::recipes::studio1211 {

bool isLinearBlendMode(BlendMode mode) noexcept {
    return mode == BlendMode::novelLinear || mode == BlendMode::novelLinearShrink ||
           mode == BlendMode::seamLinear || mode == BlendMode::equalWeights ||
           mode == BlendMode::equalWeightsWithMask;
}

namespace {

using platforms::host::WarpedMaskBoundaries;

constexpr double kRgba16Maximum = 65535.0;

std::uint16_t quantizeRgba16(double value) noexcept {
    return static_cast<std::uint16_t>(
        std::lround(std::clamp(value, 0.0, kRgba16Maximum)));
}

std::uint8_t quantizeUnorm8(double value) noexcept {
    return static_cast<std::uint8_t>(std::lround(std::clamp(value, 0.0, 255.0)));
}

// 除等权两式之外的线性模式都要读逐列边界。novelLinear 在这条路上也要读——
// 与 `blendRemap()` 不同，那边的权重建表时就算好了，这边的边界来自 warp 之后
// 的实际 alpha，建表时还不知道。
bool needsBoundaries(BlendMode mode) noexcept {
    return mode != BlendMode::equalWeights &&
           mode != BlendMode::equalWeightsWithMask;
}

Status validateWarpedBlend(std::size_t width, std::size_t height,
                           const WarpedMaskBoundaries& boundaries,
                           const BlendOptions& blend) {
    if (!std::isfinite(blend.masterGain) || !std::isfinite(blend.slaveGain) ||
        blend.masterGain < 0.0 || blend.slaveGain < 0.0) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "相机增益必须是非负有限数");
    }
    if (!isLinearBlendMode(blend.mode)) {
        return makeError(domain::contracts, ErrorCode::unsupported,
                         "warp 后融合只做线性模式；multiband / AI-color 请先用 "
                         "applyScalarGain() 施加增益，再调用 multiband.hpp 的入口");
    }
    if (needsBoundaries(blend.mode)) {
        if (boundaries.firstImageLastValidRow.size() != width ||
            boundaries.secondImageFirstValidRow.size() != width) {
            return makeError(domain::contracts, ErrorCode::invalidArgument,
                             "线性融合需要每个输出列都有两条有效掩码边界");
        }
        if (height == 0U ||
            height >
                static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
            return makeError(domain::contracts, ErrorCode::outOfBounds,
                             "融合高度超出 int32 边界坐标范围");
        }
        const auto last = static_cast<std::int32_t>(height - 1U);
        const auto end = static_cast<std::int32_t>(height);
        for (std::size_t x = 0; x < width; ++x) {
            // upper 的末行上界是 height-1，lower 的首行上界是 **height**——
            // 后者多一格是因为整列都没有下路时它留在 height。两边用同一个上界
            // 会误拒合法的扫描结果。
            if (boundaries.firstImageLastValidRow[x] < 0 ||
                boundaries.firstImageLastValidRow[x] > last ||
                boundaries.secondImageFirstValidRow[x] < 0 ||
                boundaries.secondImageFirstValidRow[x] > end) {
                return makeError(domain::contracts, ErrorCode::invalidArgument,
                                 "掩码边界超出融合高度");
            }
        }
    }
    if (blend.mode == BlendMode::seamLinear) {
        if (blend.seamRow.size() != width) {
            return makeError(domain::contracts, ErrorCode::invalidArgument,
                             "seamLinear 需要每个输出列一个接缝行");
        }
    }
    return success();
}

// 两支融合共用的权重选择。上下两路的比例只取决于模式、边界与行号，与元素
// 类型无关——写两份会让某一天只改一份。
double masterWeightAt(const WarpedMaskBoundaries& boundaries,
                      const BlendOptions& blend, std::size_t width,
                      std::size_t height, std::size_t x, std::size_t y) noexcept {
    switch (blend.mode) {
        case BlendMode::novelLinear:
            return novelLinearMasterWeight(boundaries.firstImageLastValidRow[x],
                                           boundaries.secondImageFirstValidRow[x],
                                           height, y);
        case BlendMode::novelLinearShrink:
            return novelLinearShrinkMasterWeight(
                boundaries.firstImageLastValidRow[x],
                boundaries.secondImageFirstValidRow[x], height, y);
        case BlendMode::seamLinear:
            return seamLinearMasterWeight(boundaries.firstImageLastValidRow[x],
                                          boundaries.secondImageFirstValidRow[x],
                                          blend.seamRow[x], height, y);
        default:
            break;
    }
    static_cast<void>(width);
    // equalWeights 与 equalWeightsWithMask 都是各占一半。
    return 0.5;
}

}  // namespace

Result<platforms::host::ImageBuffer> applyScalarGain(
    const platforms::host::ImageSpan& image, double gain) {
    if (Status valid = image.validate(); !valid) return std::move(valid).error();
    if (!std::isfinite(gain) || gain < 0.0) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "标量增益必须是非负有限数");
    }
    const std::size_t channels = platforms::host::bytesPerPixel(
        image.descriptor.sample, image.descriptor.channels);
    if (image.descriptor.sample != SampleType::unorm8 || channels == 0U ||
        channels > 4U) {
        return makeError(domain::contracts, ErrorCode::unsupported,
                         "标量增益只支持交错的 unorm8");
    }
    auto allocated = platforms::host::ImageBuffer::allocate(image.descriptor);
    if (!allocated) return std::move(allocated).error();
    platforms::host::ImageBuffer output = std::move(allocated).value();
    const bool alpha = channels == 4U;
    for (std::size_t y = 0; y < image.descriptor.height; ++y) {
        const std::uint8_t* source = image.row(y);
        std::uint8_t* destination = output.row(y);
        for (std::size_t x = 0; x < image.descriptor.width; ++x) {
            for (std::size_t channel = 0; channel < channels; ++channel) {
                const std::size_t offset = x * channels + channel;
                // alpha 不乘增益：它在下游当覆盖掩码用。
                const double scale = (alpha && channel == 3U) ? 1.0 : gain;
                destination[offset] =
                    quantizeUnorm8(static_cast<double>(source[offset]) * scale);
            }
        }
    }
    return output;
}

Result<platforms::host::ImageBuffer> blendWarpedPanorama(
    const platforms::host::ImageSpan& upper,
    const platforms::host::ImageSpan& lower,
    const platforms::host::WarpedMaskBoundaries& boundaries,
    const BlendOptions& blend) {
    if (Status valid = upper.validate(); !valid) return std::move(valid).error();
    if (Status valid = lower.validate(); !valid) return std::move(valid).error();
    if (upper.descriptor.width != lower.descriptor.width ||
        upper.descriptor.height != lower.descriptor.height ||
        upper.descriptor.sample != lower.descriptor.sample ||
        upper.descriptor.channels != lower.descriptor.channels) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "warp 后融合要求两路的尺寸与像素格式完全相同");
    }
    const std::size_t channels = platforms::host::bytesPerPixel(
        upper.descriptor.sample, upper.descriptor.channels);
    if (upper.descriptor.sample != SampleType::unorm8 || channels == 0U ||
        channels > 4U) {
        return makeError(domain::contracts, ErrorCode::unsupported,
                         "warp 后的 8 位融合只支持交错的 unorm8");
    }
    const bool alpha = channels == 4U;
    if (blend.mode == BlendMode::equalWeightsWithMask && !alpha) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "带掩码等权融合需要带 alpha 的四通道视图");
    }
    const std::size_t width = upper.descriptor.width;
    const std::size_t height = upper.descriptor.height;
    if (Status valid = validateWarpedBlend(width, height, boundaries, blend);
        !valid) {
        return std::move(valid).error();
    }

    auto allocated = platforms::host::ImageBuffer::allocate(upper.descriptor);
    if (!allocated) return std::move(allocated).error();
    platforms::host::ImageBuffer output = std::move(allocated).value();
    for (std::size_t y = 0; y < height; ++y) {
        const std::uint8_t* rowUpper = upper.row(y);
        const std::uint8_t* rowLower = lower.row(y);
        std::uint8_t* destination = output.row(y);
        for (std::size_t x = 0; x < width; ++x) {
            const std::size_t base = x * channels;
            if (blend.mode == BlendMode::equalWeightsWithMask) {
                const double upperAlpha =
                    static_cast<double>(rowUpper[base + 3U]) / 255.0;
                const double lowerAlpha =
                    static_cast<double>(rowLower[base + 3U]) / 255.0;
                for (std::size_t channel = 0; channel < 3U; ++channel) {
                    destination[base + channel] = quantizeUnorm8(
                        0.5 * (static_cast<double>(rowUpper[base + channel]) *
                                   blend.slaveGain * upperAlpha +
                               static_cast<double>(rowLower[base + channel]) *
                                   blend.masterGain * lowerAlpha));
                }
                destination[base + 3U] =
                    quantizeUnorm8(upperAlpha * lowerAlpha * 255.0);
                continue;
            }
            const double masterWeight =
                masterWeightAt(boundaries, blend, width, height, x, y);
            const double slaveWeight = 1.0 - masterWeight;
            for (std::size_t channel = 0; channel < channels; ++channel) {
                const std::size_t offset = base + channel;
                if (alpha && channel == 3U) {
                    // 三个不带掩码的 Studio 融合内核都把输出 alpha 强制为满值。
                    destination[offset] = 255U;
                    continue;
                }
                destination[offset] = quantizeUnorm8(
                    static_cast<double>(rowUpper[offset]) * blend.slaveGain *
                        slaveWeight +
                    static_cast<double>(rowLower[offset]) * blend.masterGain *
                        masterWeight);
            }
        }
    }
    return output;
}

Result<platforms::host::Rgba16Buffer> blendWarpedPanoramaRgba16(
    const platforms::host::Rgba16Span& upper,
    const platforms::host::Rgba16Span& lower,
    const platforms::host::WarpedMaskBoundaries& boundaries,
    const BlendOptions& blend) {
    if (upper.width != lower.width || upper.height != lower.height) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "warp 后融合要求两路 RGBA16 的尺寸完全相同");
    }
    if (Status valid = validateWarpedBlend(upper.width, upper.height, boundaries,
                                           blend);
        !valid) {
        return std::move(valid).error();
    }
    auto allocated =
        platforms::host::Rgba16Buffer::allocate(upper.width, upper.height);
    if (!allocated) return std::move(allocated).error();
    platforms::host::Rgba16Buffer output = std::move(allocated).value();

    const auto rowOf = [](const platforms::host::Rgba16Span& image, std::size_t y) {
        return reinterpret_cast<const std::uint16_t*>(
            reinterpret_cast<const std::uint8_t*>(image.data) + y * image.rowStride);
    };
    for (std::size_t y = 0; y < upper.height; ++y) {
        const std::uint16_t* rowUpper = rowOf(upper, y);
        const std::uint16_t* rowLower = rowOf(lower, y);
        std::uint16_t* destination = output.pixels.data() + y * upper.width * 4U;
        for (std::size_t x = 0; x < upper.width; ++x) {
            const std::size_t base = x * 4U;
            if (blend.mode == BlendMode::equalWeightsWithMask) {
                const double upperAlpha =
                    static_cast<double>(rowUpper[base + 3U]) / kRgba16Maximum;
                const double lowerAlpha =
                    static_cast<double>(rowLower[base + 3U]) / kRgba16Maximum;
                for (std::size_t channel = 0; channel < 3U; ++channel) {
                    destination[base + channel] = quantizeRgba16(
                        0.5 * (static_cast<double>(rowUpper[base + channel]) *
                                   blend.slaveGain * upperAlpha +
                               static_cast<double>(rowLower[base + channel]) *
                                   blend.masterGain * lowerAlpha));
                }
                destination[base + 3U] =
                    quantizeRgba16(upperAlpha * lowerAlpha * kRgba16Maximum);
                continue;
            }
            const double masterWeight = masterWeightAt(boundaries, blend, upper.width,
                                                       upper.height, x, y);
            const double slaveWeight = 1.0 - masterWeight;
            for (std::size_t channel = 0; channel < 3U; ++channel) {
                destination[base + channel] = quantizeRgba16(
                    static_cast<double>(rowUpper[base + channel]) * blend.slaveGain *
                        slaveWeight +
                    static_cast<double>(rowLower[base + channel]) * blend.masterGain *
                        masterWeight);
            }
            destination[base + 3U] = std::numeric_limits<std::uint16_t>::max();
        }
    }
    return output;
}

}  // namespace pano::recipes::studio1211
