#include "pano/platforms/host/rgba16_warp.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>

namespace pano::platforms::host {
namespace {

// alpha 的边缘过滤。只在实现里用：公开接口收一个 bool，因为上下两路取的过滤
// 是固定搭配的（上图 clearBottom19、下图 clearTop20），任意组合没有产品语义。
enum class AlphaEdgeFilter : std::uint8_t {
    none,
    clearBottom19,
    clearTop20,
};

constexpr std::size_t kChannels = 4U;
constexpr double kUint16Maximum = 65535.0;


const std::uint16_t* rowAt(const Rgba16Span& image,
                           std::size_t y) noexcept {
    const auto* bytes = reinterpret_cast<const std::uint8_t*>(image.data);
    return reinterpret_cast<const std::uint16_t*>(
        bytes + y * image.rowStride);
}

std::uint16_t quantize(double value) noexcept {
    return static_cast<std::uint16_t>(std::lround(
        std::clamp(value, 0.0, kUint16Maximum)));
}

std::array<float, 2> sampleFlowNormalized(const FlowSpan& flow,
                                          float u,
                                          float v) noexcept {
    const float source_x = std::clamp(
        u * static_cast<float>(flow.width) - 0.5F,
        0.0F,
        static_cast<float>(flow.width - 1U));
    const float source_y = std::clamp(
        v * static_cast<float>(flow.height) - 0.5F,
        0.0F,
        static_cast<float>(flow.height - 1U));
    const std::size_t x0 = static_cast<std::size_t>(std::floor(source_x));
    const std::size_t y0 = static_cast<std::size_t>(std::floor(source_y));
    const std::size_t x1 = std::min(x0 + 1U, flow.width - 1U);
    const std::size_t y1 = std::min(y0 + 1U, flow.height - 1U);
    const float tx = source_x - static_cast<float>(x0);
    const float ty = source_y - static_cast<float>(y0);
    std::array<float, 2> output{};
    for (std::size_t channel = 0; channel < 2U; ++channel) {
        const auto at = [&](std::size_t x, std::size_t y) {
            return flow.values[y * flow.rowStride + x * 2U + channel];
        };
        const float top =
            at(x0, y0) + (at(x1, y0) - at(x0, y0)) * tx;
        const float bottom =
            at(x0, y1) + (at(x1, y1) - at(x0, y1)) * tx;
        output[channel] = top + (bottom - top) * ty;
    }
    return output;
}

bool alphaCleared(AlphaEdgeFilter filter,
                  std::size_t y,
                  std::size_t height) noexcept {
    if (filter == AlphaEdgeFilter::clearTop20) {
        return y < 20U;
    }
    return filter == AlphaEdgeFilter::clearBottom19 && height >= 20U &&
           y > height - 20U;
}

void sampleImageAtCenter(const Rgba16Span& image,
                         float center_x,
                         float center_y,
                         AlphaEdgeFilter alpha_filter,
                         std::uint16_t* destination) noexcept {
    const float pixel_x = std::clamp(
        center_x - 0.5F, 0.0F, static_cast<float>(image.width - 1U));
    const float pixel_y = std::clamp(
        center_y - 0.5F, 0.0F, static_cast<float>(image.height - 1U));
    const std::size_t x0 = static_cast<std::size_t>(std::floor(pixel_x));
    const std::size_t y0 = static_cast<std::size_t>(std::floor(pixel_y));
    const std::size_t x1 = std::min(x0 + 1U, image.width - 1U);
    const std::size_t y1 = std::min(y0 + 1U, image.height - 1U);
    const float tx = pixel_x - static_cast<float>(x0);
    const float ty = pixel_y - static_cast<float>(y0);
    const std::uint16_t* row0 = rowAt(image, y0);
    const std::uint16_t* row1 = rowAt(image, y1);
    for (std::size_t channel = 0; channel < kChannels; ++channel) {
        const auto at = [&](const std::uint16_t* row,
                            std::size_t x,
                            std::size_t y) {
            if (channel == 3U && alphaCleared(alpha_filter, y, image.height)) {
                return 0.0;
            }
            return static_cast<double>(row[x * kChannels + channel]);
        };
        const double top = at(row0, x0, y0) +
            (at(row0, x1, y0) - at(row0, x0, y0)) *
                static_cast<double>(tx);
        const double bottom = at(row1, x0, y1) +
            (at(row1, x1, y1) - at(row1, x0, y1)) *
                static_cast<double>(tx);
        destination[channel] = quantize(
            top + (bottom - top) * static_cast<double>(ty));
    }
}

Status validateWarpInputs(const Rgba16Span& upper,
                          const Rgba16Span& lower,
                          const FlowSpan& flow,
                          FlowWarpOptions options) {
    if (Status valid = upper.validate(); !valid) return std::move(valid).error();
    if (Status valid = lower.validate(); !valid) return std::move(valid).error();
    const Status flow_status = flow.validate();
    if (!flow_status) return flow_status;
    if (upper.width != lower.width || upper.height != lower.height) {
        return makeError(domain::platform, 
            ErrorCode::invalidArgument,
            "RGBA16 flow warp 的两张输入必须具有相同尺寸");
    }
    if (!std::isfinite(options.scaleFactorW) ||
        !std::isfinite(options.scaleFactorH) ||
        options.scaleFactorW <= 0.0F || options.scaleFactorH <= 0.0F) {
        return makeError(domain::platform, 
            ErrorCode::invalidArgument,
            "RGBA16 flow warp 的光流缩放必须为有限正数");
    }
    if (upper.width > static_cast<std::size_t>(
                          std::numeric_limits<std::int32_t>::max()) ||
        upper.height > static_cast<std::size_t>(
                           std::numeric_limits<std::int32_t>::max())) {
        return makeError(domain::platform, 
            ErrorCode::outOfBounds,
            "RGBA16 flow warp 的图像尺寸超出 int32 安全域");
    }
    return success();
}

}  // namespace

Result<Rgba16WarpedPair> warpAiProxyRgba16(
    const Rgba16Span& upper,
    const Rgba16Span& lower,
    const FlowSpan& alignment,
    const std::vector<float>& flowThresholds,
    FlowWarpOptions options,
    bool filter_vertical_alpha_edges) {
    if (Status valid = validateWarpInputs(upper, lower, alignment, options);
        !valid) {
        return std::move(valid).error();
    }
    if (flowThresholds.size() < upper.width) {
        return makeError(domain::platform, 
            ErrorCode::outOfBounds,
            "RGBA16 PISFlowAi proxy 的 threshold 列数不足");
    }
    auto upper_allocated = Rgba16Buffer::allocate(upper.width, upper.height);
    if (!upper_allocated) return upper_allocated.error();
    auto lower_allocated = Rgba16Buffer::allocate(lower.width, lower.height);
    if (!lower_allocated) return lower_allocated.error();
    Rgba16WarpedPair output{
        std::move(upper_allocated).value(),
        std::move(lower_allocated).value()};
    const float width = static_cast<float>(upper.width);
    const float height = static_cast<float>(upper.height);
    const AlphaEdgeFilter upper_filter = filter_vertical_alpha_edges
        ? AlphaEdgeFilter::clearBottom19
        : AlphaEdgeFilter::none;
    const AlphaEdgeFilter lower_filter = filter_vertical_alpha_edges
        ? AlphaEdgeFilter::clearTop20
        : AlphaEdgeFilter::none;

    for (std::size_t y = 0; y < upper.height; ++y) {
        const float t = (static_cast<float>(y) + 0.5F) / height;
        const float one_minus_t = 1.0F - t;
        for (std::size_t x = 0; x < upper.width; ++x) {
            const float u = (static_cast<float>(x) + 0.5F) / width;
            const auto sampled = sampleFlowNormalized(alignment, u, t);
            const float flow_x = sampled[0] * options.scaleFactorW;
            const float flow_y = sampled[1] * options.scaleFactorH;
            const float threshold = flowThresholds[x];
            if (!std::isfinite(flow_x) || !std::isfinite(flow_y) ||
                !std::isfinite(threshold) || threshold < 0.0F) {
                return makeError(domain::platform, 
                    ErrorCode::invalidArgument,
                    "RGBA16 PISFlowAi proxy 的光流或 threshold 非法");
            }
            std::uint16_t* upper_pixel = output.upper.pixels.data() +
                (y * upper.width + x) * kChannels;
            std::uint16_t* lower_pixel = output.lower.pixels.data() +
                (y * lower.width + x) * kChannels;

            const float upper_delta_y = std::min(-flow_y, threshold);
            const float upper_center_y = (height + upper_delta_y) * t;
            if (upper_center_y >= 0.0F && upper_center_y <= height) {
                float upper_center_x = width * u + (-flow_x) * t;
                if (upper_center_x > width) {
                    upper_center_x += 1.0F - width;
                }
                sampleImageAtCenter(
                    upper,
                    upper_center_x,
                    upper_center_y,
                    upper_filter,
                    upper_pixel);
            }

            const float lower_delta_y = std::max(flow_y, -threshold);
            const float lower_center_y =
                height * t + lower_delta_y * one_minus_t;
            if (lower_center_y >= 0.0F && lower_center_y <= height) {
                float lower_center_x =
                    width * u + flow_x * one_minus_t;
                if (lower_center_x > width) {
                    lower_center_x += 1.0F - width;
                }
                sampleImageAtCenter(
                    lower,
                    lower_center_x,
                    lower_center_y,
                    lower_filter,
                    lower_pixel);
            }
        }
    }
    return output;
}


Result<Rgba16WarpedPair> warpFlowAlignedPairRgba16(
    const Rgba16Span& upper,
    const Rgba16Span& lower,
    const FlowSpan& upperToLower,
    FlowWarpOptions options) {
    if (Status valid = validateWarpInputs(upper, lower, upperToLower, options);
        !valid) {
        return std::move(valid).error();
    }
    auto upper_allocated = Rgba16Buffer::allocate(upper.width, upper.height);
    if (!upper_allocated) return upper_allocated.error();
    auto lower_allocated = Rgba16Buffer::allocate(lower.width, lower.height);
    if (!lower_allocated) return lower_allocated.error();
    Rgba16WarpedPair output{
        std::move(upper_allocated).value(),
        std::move(lower_allocated).value()};
    const float width = static_cast<float>(upper.width);
    const float height = static_cast<float>(upper.height);

    for (std::size_t y = 0; y < upper.height; ++y) {
        const float t = (static_cast<float>(y) + 0.5F) / height;
        for (std::size_t x = 0; x < upper.width; ++x) {
            const float u = (static_cast<float>(x) + 0.5F) / width;
            const auto flow = sampleFlowNormalized(upperToLower, u, t);
            if (!std::isfinite(flow[0]) || !std::isfinite(flow[1])) {
                return makeError(domain::platform, 
                    ErrorCode::invalidArgument,
                    "RGBA16 proxy 光流包含非有限值");
            }
            std::uint16_t* upper_pixel = output.upper.pixels.data() +
                (y * upper.width + x) * kChannels;
            std::uint16_t* lower_pixel = output.lower.pixels.data() +
                (y * lower.width + x) * kChannels;

            const float upper_center_y =
                (height - options.scaleFactorH * flow[1]) * t;
            if (upper_center_y >= 0.0F && upper_center_y < height) {
                float upper_center_x =
                    width * u - options.scaleFactorH * flow[0] * t;
                if (upper_center_x < 0.0F) upper_center_x += width;
                if (upper_center_x >= width) upper_center_x -= width;
                sampleImageAtCenter(
                    upper,
                    upper_center_x,
                    upper_center_y,
                    AlphaEdgeFilter::none,
                    upper_pixel);
            }

            const float one_minus_t = 1.0F - t;
            const float lower_center_y = height * t +
                options.scaleFactorW * flow[1] * one_minus_t;
            if (lower_center_y >= 0.0F && lower_center_y < height) {
                float lower_center_x = width * u +
                    options.scaleFactorW * flow[0] * one_minus_t;
                if (lower_center_x < 0.0F) lower_center_x += width;
                if (lower_center_x >= width) lower_center_x -= width;
                sampleImageAtCenter(
                    lower,
                    lower_center_x,
                    lower_center_y,
                    AlphaEdgeFilter::none,
                    lower_pixel);
            }
        }
    }
    return output;
}

Result<WarpedMaskBoundaries> updateWarpedMaskBoundariesRgba16(
    const Rgba16Span& upper,
    const Rgba16Span& lower,
    float coverageThreshold) {
    if (Status valid = upper.validate(); !valid) return std::move(valid).error();
    if (Status valid = lower.validate(); !valid) return std::move(valid).error();
    if (upper.width != lower.width || upper.height != lower.height) {
        return makeError(domain::platform, 
            ErrorCode::invalidArgument,
            "RGBA16 warp 掩码刷新要求两张同尺寸图像");
    }
    if (!std::isfinite(coverageThreshold) || coverageThreshold < 0.0F ||
        coverageThreshold > 1.0F ||
        upper.height > static_cast<std::size_t>(
                           std::numeric_limits<std::int32_t>::max())) {
        return makeError(domain::platform, 
            ErrorCode::invalidArgument,
            "RGBA16 warp 掩码阈值或高度无效");
    }

    WarpedMaskBoundaries output;
    output.firstImageLastValidRow.assign(
        upper.width, static_cast<std::int32_t>(upper.height - 1U));
    output.secondImageFirstValidRow.assign(upper.width, 0);
    for (std::size_t x = 0; x < upper.width; ++x) {
        for (std::size_t y = lower.height; y-- > 0U;) {
            const float alpha = static_cast<float>(
                static_cast<double>(rowAt(lower, y)[x * kChannels + 3U]) /
                kUint16Maximum);
            if (alpha < coverageThreshold) {
                output.secondImageFirstValidRow[x] =
                    static_cast<std::int32_t>(y + 1U);
                break;
            }
        }
        for (std::size_t y = 0; y < upper.height; ++y) {
            const float alpha = static_cast<float>(
                static_cast<double>(rowAt(upper, y)[x * kChannels + 3U]) /
                kUint16Maximum);
            if (alpha < coverageThreshold) {
                output.firstImageLastValidRow[x] = y == 0U
                    ? 0
                    : static_cast<std::int32_t>(y - 1U);
                break;
            }
        }
    }
    return output;
}


}  // namespace pano::platforms::host
