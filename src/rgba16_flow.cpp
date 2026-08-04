#include "panostitchkit/flow.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>

namespace panostitchkit {
namespace {

constexpr std::size_t kChannels = 4U;
constexpr double kUint16Maximum = 65535.0;

enum class AlphaEdgeFilter {
    none,
    clear_bottom_19,
    clear_top_20,
};

const std::uint16_t* rowAt(const ConstRgba16ImageView& image,
                           std::size_t y) noexcept {
    const auto* bytes = reinterpret_cast<const std::uint8_t*>(image.data);
    return reinterpret_cast<const std::uint16_t*>(
        bytes + y * image.row_stride);
}

std::uint16_t quantize(double value) noexcept {
    return static_cast<std::uint16_t>(std::lround(
        std::clamp(value, 0.0, kUint16Maximum)));
}

std::array<float, 2> sampleFlowNormalized(const FlowFieldView& flow,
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
            return flow.data[y * flow.row_stride + x * 2U + channel];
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
    if (filter == AlphaEdgeFilter::clear_top_20) {
        return y < 20U;
    }
    return filter == AlphaEdgeFilter::clear_bottom_19 && height >= 20U &&
           y > height - 20U;
}

void sampleImageAtCenter(const ConstRgba16ImageView& image,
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

Status validateWarpInputs(const ConstRgba16ImageView& upper,
                          const ConstRgba16ImageView& lower,
                          const FlowFieldView& flow,
                          DjiFlowWarpOptions options) {
    const Status upper_status = upper.validate();
    if (!upper_status) return upper_status;
    const Status lower_status = lower.validate();
    if (!lower_status) return lower_status;
    const Status flow_status = flow.validate();
    if (!flow_status) return flow_status;
    if (upper.width != lower.width || upper.height != lower.height) {
        return Status::error(
            ErrorCode::invalid_argument,
            "RGBA16 flow warp 的两张输入必须具有相同尺寸");
    }
    if (!std::isfinite(options.scale_factor_w) ||
        !std::isfinite(options.scale_factor_h) ||
        options.scale_factor_w <= 0.0F || options.scale_factor_h <= 0.0F) {
        return Status::error(
            ErrorCode::invalid_argument,
            "RGBA16 flow warp 的光流缩放必须为有限正数");
    }
    if (upper.width > static_cast<std::size_t>(
                          std::numeric_limits<std::int32_t>::max()) ||
        upper.height > static_cast<std::size_t>(
                           std::numeric_limits<std::int32_t>::max())) {
        return Status::error(
            ErrorCode::out_of_bounds,
            "RGBA16 flow warp 的图像尺寸超出 int32 安全域");
    }
    return Status::success();
}

Result<Rgba16WarpedPair> warpAiProxy(
    const ConstRgba16ImageView& upper,
    const ConstRgba16ImageView& lower,
    const FlowFieldView& alignment,
    const std::vector<float>& flow_thresholds,
    DjiFlowWarpOptions options,
    bool filter_vertical_alpha_edges) {
    const Status valid = validateWarpInputs(upper, lower, alignment, options);
    if (!valid) return valid;
    if (flow_thresholds.size() < upper.width) {
        return Status::error(
            ErrorCode::out_of_bounds,
            "RGBA16 PISFlowAi proxy 的 threshold 列数不足");
    }
    auto upper_allocated = Rgba16Image::allocate(upper.width, upper.height);
    if (!upper_allocated) return upper_allocated.status();
    auto lower_allocated = Rgba16Image::allocate(lower.width, lower.height);
    if (!lower_allocated) return lower_allocated.status();
    Rgba16WarpedPair output{
        std::move(upper_allocated).value(),
        std::move(lower_allocated).value()};
    const float width = static_cast<float>(upper.width);
    const float height = static_cast<float>(upper.height);
    const AlphaEdgeFilter upper_filter = filter_vertical_alpha_edges
        ? AlphaEdgeFilter::clear_bottom_19
        : AlphaEdgeFilter::none;
    const AlphaEdgeFilter lower_filter = filter_vertical_alpha_edges
        ? AlphaEdgeFilter::clear_top_20
        : AlphaEdgeFilter::none;

    for (std::size_t y = 0; y < upper.height; ++y) {
        const float t = (static_cast<float>(y) + 0.5F) / height;
        const float one_minus_t = 1.0F - t;
        for (std::size_t x = 0; x < upper.width; ++x) {
            const float u = (static_cast<float>(x) + 0.5F) / width;
            const auto sampled = sampleFlowNormalized(alignment, u, t);
            const float flow_x = sampled[0] * options.scale_factor_w;
            const float flow_y = sampled[1] * options.scale_factor_h;
            const float threshold = flow_thresholds[x];
            if (!std::isfinite(flow_x) || !std::isfinite(flow_y) ||
                !std::isfinite(threshold) || threshold < 0.0F) {
                return Status::error(
                    ErrorCode::invalid_argument,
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

}  // namespace

Result<Rgba16WarpedPair> warpDjiFlowAlignedPairRgba16(
    const ConstRgba16ImageView& upper,
    const ConstRgba16ImageView& lower,
    const FlowFieldView& upper_to_lower,
    DjiFlowWarpOptions options) {
    const Status valid =
        validateWarpInputs(upper, lower, upper_to_lower, options);
    if (!valid) return valid;
    auto upper_allocated = Rgba16Image::allocate(upper.width, upper.height);
    if (!upper_allocated) return upper_allocated.status();
    auto lower_allocated = Rgba16Image::allocate(lower.width, lower.height);
    if (!lower_allocated) return lower_allocated.status();
    Rgba16WarpedPair output{
        std::move(upper_allocated).value(),
        std::move(lower_allocated).value()};
    const float width = static_cast<float>(upper.width);
    const float height = static_cast<float>(upper.height);

    for (std::size_t y = 0; y < upper.height; ++y) {
        const float t = (static_cast<float>(y) + 0.5F) / height;
        for (std::size_t x = 0; x < upper.width; ++x) {
            const float u = (static_cast<float>(x) + 0.5F) / width;
            const auto flow = sampleFlowNormalized(upper_to_lower, u, t);
            if (!std::isfinite(flow[0]) || !std::isfinite(flow[1])) {
                return Status::error(
                    ErrorCode::invalid_argument,
                    "RGBA16 proxy 光流包含非有限值");
            }
            std::uint16_t* upper_pixel = output.upper.pixels.data() +
                (y * upper.width + x) * kChannels;
            std::uint16_t* lower_pixel = output.lower.pixels.data() +
                (y * lower.width + x) * kChannels;

            const float upper_center_y =
                (height - options.scale_factor_h * flow[1]) * t;
            if (upper_center_y >= 0.0F && upper_center_y < height) {
                float upper_center_x =
                    width * u - options.scale_factor_h * flow[0] * t;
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
                options.scale_factor_w * flow[1] * one_minus_t;
            if (lower_center_y >= 0.0F && lower_center_y < height) {
                float lower_center_x = width * u +
                    options.scale_factor_w * flow[0] * one_minus_t;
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

Result<Rgba16WarpedPair> warpDjiFlowAlignedPairRgba16(
    const ConstRgba16ImageView& upper,
    const ConstRgba16ImageView& lower,
    const DjiBidirectionalFlow& flow) {
    const Status grid_status = flow.alignment_grid.validate();
    if (!grid_status) return grid_status;
    if (flow.computation_width != flow.alignment_grid.width ||
        flow.computation_height != flow.alignment_grid.height) {
        return Status::error(
            ErrorCode::invalid_argument,
            "RGBA16 PIS proxy 的产品网格与记录尺寸不一致");
    }
    return warpDjiFlowAlignedPairRgba16(
        upper,
        lower,
        flow.alignment_grid.view(),
        {flow.flow_scale_w, flow.flow_scale_h});
}

Result<Rgba16WarpedPair> warpDjiPisFlowAiAlignedPairRgba16(
    const ConstRgba16ImageView& upper,
    const ConstRgba16ImageView& lower,
    const DjiPisFlowAiResult& flow) {
    const bool has_product_grid =
        flow.alignment_grid.width != 0U ||
        flow.alignment_grid.height != 0U ||
        !flow.alignment_grid.values.empty();
    const FlowFieldView alignment = has_product_grid
        ? flow.alignment_grid.view()
        : flow.alignment.view();
    DjiFlowWarpOptions options;
    if (has_product_grid) {
        if (flow.computation_width != flow.alignment_grid.width ||
            flow.computation_height != flow.alignment_grid.height) {
            return Status::error(
                ErrorCode::invalid_argument,
                "RGBA16 PISFlowAi proxy 网格与记录尺寸不一致");
        }
        options.scale_factor_w = flow.flow_scale_w;
        options.scale_factor_h = flow.flow_scale_h;
    }
    return warpAiProxy(
        upper,
        lower,
        alignment,
        flow.flow_thresholds,
        options,
        flow.filtered_vertical_alpha_edges);
}

Result<DjiWarpedMaskBoundaries> updateDjiWarpedMaskBoundariesRgba16(
    const ConstRgba16ImageView& upper,
    const ConstRgba16ImageView& lower,
    float coverage_threshold) {
    const Status upper_status = upper.validate();
    if (!upper_status) return upper_status;
    const Status lower_status = lower.validate();
    if (!lower_status) return lower_status;
    if (upper.width != lower.width || upper.height != lower.height) {
        return Status::error(
            ErrorCode::invalid_argument,
            "RGBA16 warp 掩码刷新要求两张同尺寸图像");
    }
    if (!std::isfinite(coverage_threshold) || coverage_threshold < 0.0F ||
        coverage_threshold > 1.0F ||
        upper.height > static_cast<std::size_t>(
                           std::numeric_limits<std::int32_t>::max())) {
        return Status::error(
            ErrorCode::invalid_argument,
            "RGBA16 warp 掩码阈值或高度无效");
    }

    DjiWarpedMaskBoundaries output;
    output.imageL_last_valid_row.assign(
        upper.width, static_cast<std::int32_t>(upper.height - 1U));
    output.imageR_first_valid_row.assign(upper.width, 0);
    for (std::size_t x = 0; x < upper.width; ++x) {
        for (std::size_t y = lower.height; y-- > 0U;) {
            const float alpha = static_cast<float>(
                static_cast<double>(rowAt(lower, y)[x * kChannels + 3U]) /
                kUint16Maximum);
            if (alpha < coverage_threshold) {
                output.imageR_first_valid_row[x] =
                    static_cast<std::int32_t>(y + 1U);
                break;
            }
        }
        for (std::size_t y = 0; y < upper.height; ++y) {
            const float alpha = static_cast<float>(
                static_cast<double>(rowAt(upper, y)[x * kChannels + 3U]) /
                kUint16Maximum);
            if (alpha < coverage_threshold) {
                output.imageL_last_valid_row[x] = y == 0U
                    ? 0
                    : static_cast<std::int32_t>(y - 1U);
                break;
            }
        }
    }
    return output;
}

}  // namespace panostitchkit
