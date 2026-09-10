// 动态接缝：掩码缩放与有状态的接缝求解。
//
// 逐位复刻，按机械变换搬运；原有注释全部保留。三段纯函数（动态规划求解
// 与两个放大）在 seam.cpp，这里不重复。

#include "pano/recipes/studio1211/dynamic_seam.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

// 浮点收缩在**源文件级别**关闭，与旧实现一致。
//
// 这条不能只靠 CMake 的 COMPILE_OPTIONS：pragma 跟着源文件走，文件被挪到
// 别的 target 里也仍然有效。迁移时漏掉它，代价场会与参考实现差一个 ulp
// ——接缝随之在等代价的区域里选到相邻的一行。
#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

namespace pano::recipes::studio1211 {
namespace {

constexpr float kSqrtEpsilon = 1.0e-6F;

bool productOverflows(std::size_t a, std::size_t b) {
    return a != 0 && b > std::numeric_limits<std::size_t>::max() / a;
}

std::size_t reflect101(std::ptrdiff_t coordinate, std::size_t length) {
    if (length <= 1) {
        return 0;
    }
    const std::ptrdiff_t size = static_cast<std::ptrdiff_t>(length);
    while (coordinate < 0 || coordinate >= size) {
        if (coordinate < 0) {
            coordinate = -coordinate;
        } else {
            coordinate = size * 2 - coordinate - 2;
        }
    }
    return static_cast<std::size_t>(coordinate);
}

float bilinearCoordinate(double coordinate,
                         std::size_t length,
                         std::size_t* first,
                         std::size_t* second) {
    const double clamped = std::clamp(
        coordinate, 0.0, static_cast<double>(length - 1));
    *first = static_cast<std::size_t>(std::floor(clamped));
    *second = std::min(*first + 1, length - 1);
    return static_cast<float>(clamped - static_cast<double>(*first));
}

std::vector<float> resizeFlowCrop(const platforms::host::FlowSpan& source,
                                  const DynamicSeamOptions& options) {
    const std::size_t crop_height = options.crop_y1 - options.cropY0;
    std::vector<float> output(options.seamWidth * options.seamHeight * 2);
    for (std::size_t y = 0; y < options.seamHeight; ++y) {
        const double source_y =
            (static_cast<double>(y) + 0.5) *
                static_cast<double>(crop_height) /
                static_cast<double>(options.seamHeight) -
            0.5 + static_cast<double>(options.cropY0);
        std::size_t y0 = 0;
        std::size_t y1 = 0;
        const float ty = bilinearCoordinate(source_y, source.height, &y0, &y1);
        for (std::size_t x = 0; x < options.seamWidth; ++x) {
            const double source_x =
                (static_cast<double>(x) + 0.5) *
                    static_cast<double>(source.width) /
                    static_cast<double>(options.seamWidth) -
                0.5;
            std::size_t x0 = 0;
            std::size_t x1 = 0;
            const float tx = bilinearCoordinate(source_x, source.width, &x0, &x1);
            for (std::size_t channel = 0; channel < 2; ++channel) {
                const float top_left =
                    source.values[y0 * source.rowStride + x0 * 2 + channel];
                const float top_right =
                    source.values[y0 * source.rowStride + x1 * 2 + channel];
                const float bottom_left =
                    source.values[y1 * source.rowStride + x0 * 2 + channel];
                const float bottom_right =
                    source.values[y1 * source.rowStride + x1 * 2 + channel];
                // mcv::resize(CV_32F, INTER_LINEAR) 先分别乘两个
                // alpha/beta 系数再相加，不使用 a+(b-a)t 改写。
                const float top =
                    top_left * (1.0F - tx) + top_right * tx;
                const float bottom =
                    bottom_left * (1.0F - tx) + bottom_right * tx;
                output[(y * options.seamWidth + x) * 2 + channel] =
                    top * (1.0F - ty) + bottom * ty;
            }
        }
    }
    return output;
}

std::vector<std::uint8_t> resizeMaskCrop(const MaskSpan& source,
                                         const DynamicSeamOptions& options) {
    const MaskSpan crop{
        source.data + options.cropY0 * source.rowStride,
        source.width,
        options.crop_y1 - options.cropY0,
        source.rowStride};
    return resizeMcvLinearMask(
               crop, options.seamWidth, options.seamHeight)
        .value();
}

std::vector<float> verticalFlowGradient(const std::vector<float>& flow,
                                        std::size_t width,
                                        std::size_t height) {
    std::vector<float> output(width * height, 0.0F);
    // mcv Sobel uses separable row smoothing, then vertical subtraction.
    // A nine-tap accumulation has different float rounding.
    for (std::size_t y = 0; y < height; ++y) {
        for (std::size_t x = 0; x < width; ++x) {
            float gradients[2];
            for (unsigned channel = 0; channel < 2; ++channel) {
                float rows[2];
                for (unsigned row = 0; row < 2; ++row) {
                    const auto sy = reflect101(
                        static_cast<std::ptrdiff_t>(y) + (row ? 1 : -1), height);
                    const auto left = reflect101(
                        static_cast<std::ptrdiff_t>(x) - 1, width);
                    const auto right = reflect101(
                        static_cast<std::ptrdiff_t>(x) + 1, width);
                    rows[row] = (flow[(sy * width + left) * 2 + channel] +
                                 flow[(sy * width + right) * 2 + channel]) +
                                2.0F * flow[(sy * width + x) * 2 + channel];
                }
                gradients[channel] = rows[1] - rows[0];
            }
            output[y * width + x] =
                std::abs(gradients[0]) + std::abs(gradients[1]);
        }
    }
    return output;
}

void dilateTowardTop(std::vector<float>* values,
                     std::size_t width,
                     std::size_t height,
                     int radius) {
    const std::vector<float> source = *values;
    for (int shift = 1; shift <= radius; ++shift) {
        const std::size_t offset = static_cast<std::size_t>(shift);
        if (offset >= height) {
            break;
        }
        for (std::size_t y = 0; y + offset < height; ++y) {
            for (std::size_t x = 0; x < width; ++x) {
                const std::size_t destination = y * width + x;
                (*values)[destination] = std::max(
                    (*values)[destination], source[(y + offset) * width + x]);
            }
        }
    }
}

void dilateTowardBottom(std::vector<float>* values,
                        std::size_t width,
                        std::size_t height,
                        int radius) {
    const std::vector<float> source = *values;
    for (int shift = 1; shift <= radius; ++shift) {
        const std::size_t offset = static_cast<std::size_t>(shift);
        if (offset >= height) {
            break;
        }
        for (std::size_t y = offset; y < height; ++y) {
            for (std::size_t x = 0; x < width; ++x) {
                const std::size_t destination = y * width + x;
                (*values)[destination] = std::max(
                    (*values)[destination], source[(y - offset) * width + x]);
            }
        }
    }
}

std::vector<std::uint8_t> verticalDilateMask(
    const std::vector<std::uint8_t>& source,
    std::size_t width,
    std::size_t height,
    int radius) {
    std::vector<std::uint8_t> output(width * height, 0);
    for (std::size_t y = 0; y < height; ++y) {
        const std::size_t begin = y > static_cast<std::size_t>(radius)
            ? y - static_cast<std::size_t>(radius)
            : 0;
        const std::size_t end = std::min(
            height - 1, y + static_cast<std::size_t>(radius));
        for (std::size_t x = 0; x < width; ++x) {
            for (std::size_t source_y = begin;
                 source_y <= end; ++source_y) {
                if (source[source_y * width + x] != 0) {
                    output[y * width + x] = 255;
                    break;
                }
            }
        }
    }
    return output;
}

std::vector<float> temporalColumnWeights(
    const std::vector<float>& flow_upper_to_lower,
    const std::vector<float>& flow_lower_to_upper,
    std::size_t width,
    std::size_t height,
    const DynamicSeamOptions& options) {
    std::vector<float> output(width, 1.0F);
    std::vector<float> column;
    column.reserve(height);
    for (std::size_t x = 0; x < width; ++x) {
        column.clear();
        for (std::size_t y = 0; y < height; ++y) {
            const std::size_t index = (y * width + x) * 2 + 1;
            column.push_back(0.5F *
                             (std::abs(flow_upper_to_lower[index]) +
                              std::abs(flow_lower_to_upper[index])));
        }
        std::sort(column.begin(), column.end());
        std::size_t tail = static_cast<std::size_t>(std::ceil(
            static_cast<float>(column.size()) *
            options.temporal_tail_fraction));
        tail = std::max<std::size_t>(tail, 1);
        float mean = 0.0F;
        for (std::size_t index = column.size() - tail;
             index < column.size(); ++index) {
            mean += column[index];
        }
        mean /= static_cast<float>(tail);
        const float motion = std::clamp(
            mean / options.temporal_flow_scale, 0.0F, 1.0F);
        output[x] =
            std::fma(1.0F - options.temporal_min_weight, 1.0F - motion,
                     options.temporal_min_weight);
    }
    return output;
}

Status validateOptions(const DynamicSeamOptions& options) {
    if (options.crop_y1 <= options.cropY0 || options.seamWidth == 0 ||
        options.seamHeight == 0 ||
        productOverflows(options.seamWidth, options.seamHeight)) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                             "dynamic seam crop and output dimensions are invalid");
    }
    const float finite_values[] = {
        options.center_weight,
        options.bad_flow_penalty,
        options.temporalWeight,
        options.stepPenalty,
        options.invalid_cost,
        options.gradientWeight,
        options.vertical_flow_scale,
        options.temporal_flow_scale,
        options.temporal_min_weight,
        options.temporal_tail_fraction,
        options.bad_flow_difference_threshold,
        options.bad_flow_gradient_threshold,
    };
    for (float value : finite_values) {
        if (!std::isfinite(value)) {
            return makeError(domain::contracts, ErrorCode::invalidArgument,
                                 "dynamic seam options must be finite");
        }
    }
    if (options.temporal_radius < 0 || options.bad_mask_dilation < 0 ||
        options.temporal_step_limit < 0 || options.stepPenalty < 0.0F ||
        options.invalid_cost < 0.0F || options.vertical_flow_scale <= 0.0F ||
        options.temporal_flow_scale <= 0.0F ||
        options.temporal_tail_fraction <= 0.0F ||
        options.temporal_tail_fraction > 1.0F) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                             "dynamic seam penalties and scale values are invalid");
    }
    return success();
}

}  // namespace

// FlowSpan::validate 在 host provider：光流场的布局约束属于它。

Status MaskSpan::validate() const {
    if (data == nullptr || width == 0 || height == 0 || rowStride < width) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                             "mask has an empty or inconsistent layout");
    }
    return success();
}

Result<std::vector<std::uint8_t>> resizeMcvLinearMask(
    const MaskSpan& source,
    std::size_t destination_width,
    std::size_t destination_height) {
    const Status source_status = source.validate();
    if (!source_status) {
        return std::move(source_status).error();
    }
    if (destination_width == 0 || destination_height == 0 ||
        productOverflows(destination_width, destination_height) ||
        source.width > static_cast<std::size_t>(
                           std::numeric_limits<int>::max()) ||
        source.height > static_cast<std::size_t>(
                            std::numeric_limits<int>::max()) ||
        destination_width > static_cast<std::size_t>(
                                std::numeric_limits<int>::max()) ||
        destination_height > static_cast<std::size_t>(
                                 std::numeric_limits<int>::max())) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            "DJI mcv 掩码缩放尺寸为空、溢出或超过 int32 范围");
    }

    // 1.2.11 mcv HAL dispatches sufficiently large byte masks to Carotene.
    // Its seven-bit vertical-then-horizontal passes each round to a byte.
    if (source.width >= 8 && destination_width >= 8 && destination_height >= 8 &&
        !(source.width == destination_width * 2 && source.height == destination_height * 2)) {
        const float sx = static_cast<float>(static_cast<double>(source.width) / destination_width);
        const float sy = static_cast<float>(static_cast<double>(source.height) / destination_height);
        const float x_offset = std::fma(sx, 0.5F, -0.5F);
        std::vector<std::uint8_t> output(destination_width * destination_height);
        for (std::size_t y = 0; y < destination_height; ++y) {
            const float py = std::fma(static_cast<float>(y) + 0.5F, sy, -0.5F);
            const auto y0 = static_cast<std::ptrdiff_t>(std::floor(py));
            const int wy = static_cast<int>((static_cast<float>(y0 + 1) - py) * 128.0F);
            const auto top = static_cast<std::size_t>(std::clamp<std::ptrdiff_t>(y0, 0, source.height - 1));
            const auto bottom = static_cast<std::size_t>(std::clamp<std::ptrdiff_t>(y0 + 1, 0, source.height - 1));
            for (std::size_t x = 0; x < destination_width; ++x) {
                const float px = std::fma(static_cast<float>(x), sx, x_offset);
                const auto x1 = static_cast<std::ptrdiff_t>(std::ceil(px));
                const int wx = static_cast<int>((static_cast<float>(x1) - px) * 128.0F);
                const auto left = static_cast<std::size_t>(std::clamp<std::ptrdiff_t>(x1 - 1, 0, source.width - 1));
                const auto right = static_cast<std::size_t>(std::clamp<std::ptrdiff_t>(x1, 0, source.width - 1));
                const auto vertical = [&](std::size_t column) {
                    return (source.data[top * source.rowStride + column] * wy +
                            source.data[bottom * source.rowStride + column] * (128 - wy) + 64) >> 7;
                };
                output[y * destination_width + x] = static_cast<std::uint8_t>(
                    (vertical(left) * wx + vertical(right) * (128 - wx) + 64) >> 7);
            }
        }
        return output;
    }

    struct AxisSample {
        std::size_t first = 0;
        std::size_t second = 0;
        std::int32_t first_weight = 0;
        std::int32_t second_weight = 0;
    };
    constexpr std::int32_t coefficient_bits = 11;
    constexpr std::int32_t coefficient_scale = 1 << coefficient_bits;

    const auto make_axis = [](std::size_t source_length,
                              std::size_t destination_length) {
        std::vector<AxisSample> samples(destination_length);
        const double scale = static_cast<double>(source_length) /
                             static_cast<double>(destination_length);
        for (std::size_t destination = 0;
             destination < destination_length; ++destination) {
            // OpenCV 4.10 先用 double 计算，再缩窄为 float 后执行 cvFloor。
            float fraction = static_cast<float>(
                (static_cast<double>(destination) + 0.5) * scale - 0.5);
            std::int64_t first = static_cast<std::int64_t>(
                std::floor(fraction));
            fraction -= static_cast<float>(first);
            if (first < 0) {
                first = 0;
                fraction = 0.0F;
            } else if (first >=
                       static_cast<std::int64_t>(source_length - 1)) {
                first = static_cast<std::int64_t>(source_length - 1);
                fraction = 0.0F;
            }
            AxisSample& sample = samples[destination];
            sample.first = static_cast<std::size_t>(first);
            sample.second = std::min(sample.first + 1, source_length - 1);
            // arm64 的 saturate_cast<short> 使用就近偶数舍入。
            sample.first_weight = static_cast<std::int32_t>(std::lrintf(
                (1.0F - fraction) * coefficient_scale));
            sample.second_weight = static_cast<std::int32_t>(std::lrintf(
                fraction * coefficient_scale));
        }
        return samples;
    };

    const std::vector<AxisSample> horizontal =
        make_axis(source.width, destination_width);
    const std::vector<AxisSample> vertical =
        make_axis(source.height, destination_height);
    std::vector<std::uint8_t> output(
        destination_width * destination_height);

    // openmcv2 的 NEON VResizeLinear 每次先处理 16 像素，再在余数大于 8
    // 时处理 8 像素；最后 1..8 像素回到标量 FixedPtCast。
    std::size_t simd_width = (destination_width / 16) * 16;
    if (destination_width - simd_width > 8) {
        simd_width += 8;
    }

    for (std::size_t y = 0; y < destination_height; ++y) {
        const AxisSample& vertical_sample = vertical[y];
        const std::uint8_t* first_row =
            source.data + vertical_sample.first * source.rowStride;
        const std::uint8_t* second_row =
            source.data + vertical_sample.second * source.rowStride;
        for (std::size_t x = 0; x < destination_width; ++x) {
            const AxisSample& horizontal_sample = horizontal[x];
            const std::int32_t first_horizontal =
                static_cast<std::int32_t>(
                    first_row[horizontal_sample.first]) *
                    horizontal_sample.first_weight +
                static_cast<std::int32_t>(
                    first_row[horizontal_sample.second]) *
                    horizontal_sample.second_weight;
            const std::int32_t second_horizontal =
                static_cast<std::int32_t>(
                    second_row[horizontal_sample.first]) *
                    horizontal_sample.first_weight +
                static_cast<std::int32_t>(
                    second_row[horizontal_sample.second]) *
                    horizontal_sample.second_weight;

            std::int32_t value = 0;
            if (x < simd_width) {
                // 对应 v_shr<4>、有符号 v_mul_hi 与 v_rshr_pack_u<2>。
                const std::int32_t first_product =
                    ((first_horizontal >> 4) *
                     vertical_sample.first_weight) >>
                    16;
                const std::int32_t second_product =
                    ((second_horizontal >> 4) *
                     vertical_sample.second_weight) >>
                    16;
                value = (first_product + second_product + 2) >> 2;
            } else {
                constexpr std::int64_t rounding =
                    std::int64_t{1} << (coefficient_bits * 2 - 1);
                value = static_cast<std::int32_t>(
                    (static_cast<std::int64_t>(first_horizontal) *
                         vertical_sample.first_weight +
                     static_cast<std::int64_t>(second_horizontal) *
                         vertical_sample.second_weight +
                     rounding) >>
                    (coefficient_bits * 2));
            }
            output[y * destination_width + x] =
                static_cast<std::uint8_t>(std::clamp(value, 0, 255));
        }
    }
    return output;
}

Result<std::vector<std::int32_t>> findHorizontalSeam(
    const std::vector<float>& cost,
    std::size_t width,
    std::size_t height,
    float stepPenalty) {
    if (width == 0 || height == 0 || productOverflows(width, height) ||
        cost.size() != width * height || !std::isfinite(stepPenalty) ||
        stepPenalty < 0.0F ||
        height > static_cast<std::size_t>(
                     std::numeric_limits<std::int32_t>::max())) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                             "horizontal seam cost map or step penalty is invalid");
    }
    for (float value : cost) {
        if (!std::isfinite(value)) {
            return makeError(domain::contracts, ErrorCode::invalidArgument,
                                 "horizontal seam cost map contains a non-finite value");
        }
    }

    std::vector<float> previous(height);
    std::vector<float> current(height);
    std::vector<std::int8_t> direction(width * height, 0);
    for (std::size_t y = 0; y < height; ++y) {
        previous[y] = cost[y * width];
    }

    for (std::size_t x = 1; x < width; ++x) {
        for (std::size_t y = 0; y < height; ++y) {
            float best = previous[y];
            std::int8_t move = 0;
            if (y == 0) {
                if (height > 1 && previous[1] + stepPenalty < best) {
                    best = previous[1] + stepPenalty;
                    move = 1;
                }
            } else if (y + 1 == height) {
                const float candidate = previous[y - 1] + stepPenalty;
                if (candidate <= best) {
                    best = candidate;
                    move = -1;
                }
            } else {
                const float up = previous[y - 1] + stepPenalty;
                if (up < best) {
                    best = up;
                    move = -1;
                }
                const float down = previous[y + 1] + stepPenalty;
                if (down < best) {
                    best = down;
                    move = 1;
                }
            }
            current[y] = cost[y * width + x] + best;
            direction[x * height + y] = move;
        }
        previous.swap(current);
    }

    std::size_t best_row = 0;
    for (std::size_t y = 1; y < height; ++y) {
        if (previous[y] < previous[best_row]) {
            best_row = y;
        }
    }
    std::vector<std::int32_t> seam(width, 0);
    seam[width - 1] = static_cast<std::int32_t>(best_row);
    for (std::size_t x = width - 1; x > 0; --x) {
        const std::int8_t move = direction[x * height + best_row];
        best_row = static_cast<std::size_t>(
            static_cast<std::ptrdiff_t>(best_row) + move);
        seam[x - 1] = static_cast<std::int32_t>(best_row);
    }
    return seam;
}

Result<std::vector<std::int32_t>> upscaleSeamPrecise(
    const std::vector<std::int32_t>& seamY,
    std::size_t source_width,
    std::size_t source_height,
    std::size_t destination_width,
    std::size_t destination_height) {
    constexpr std::size_t kMaxInt32 = static_cast<std::size_t>(
        std::numeric_limits<std::int32_t>::max());
    if (source_width == 0 || source_height == 0 || destination_width == 0 ||
        destination_height == 0 || seamY.size() != source_width ||
        source_width > kMaxInt32 || source_height > kMaxInt32 ||
        destination_width > kMaxInt32 || destination_height > kMaxInt32) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                             "seam upscaling dimensions are invalid");
    }
    for (std::int32_t row : seamY) {
        if (row < 0 || static_cast<std::size_t>(row) >= source_height) {
            return makeError(domain::contracts, ErrorCode::outOfBounds,
                                 "source seam row lies outside its grid");
        }
    }

    const float horizontal_scale =
        static_cast<float>(destination_width) /
        static_cast<float>(source_width);
    const float vertical_scale =
        static_cast<float>(destination_height) /
        static_cast<float>(source_height);
    const float final_source_x = static_cast<float>(source_width - 1);
    const std::int32_t final_destination_y =
        static_cast<std::int32_t>(destination_height - 1);
    std::vector<std::int32_t> output(destination_width, 0);
    for (std::size_t x = 0; x < destination_width; ++x) {
        const float source_x = std::clamp(
            (static_cast<float>(x) + 0.5F) / horizontal_scale - 0.5F,
            0.0F, final_source_x);
        const std::int32_t first = static_cast<std::int32_t>(
            std::floor(source_x));
        const std::int32_t second = std::min(
            first + 1, static_cast<std::int32_t>(source_width - 1));
        const float fraction = source_x - static_cast<float>(first);
        const float interpolated =
            std::fma(1.0F - fraction,
                     static_cast<float>(seamY[static_cast<std::size_t>(first)]),
                     fraction * seamY[static_cast<std::size_t>(second)]);
        const float destination_y =
            std::fma(interpolated + 0.5F, vertical_scale, -0.5F);
        output[x] = std::clamp(
            static_cast<std::int32_t>(std::round(destination_y)),
            std::int32_t{0}, final_destination_y);
    }
    return output;
}

Result<std::vector<std::int32_t>> upscaleAiSeamToBuffer(
    const std::vector<std::int32_t>& seamY,
    std::size_t destination_width, std::size_t destination_height) {
    if (!destination_width || !destination_height ||
        destination_width > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
        destination_height > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        return makeError(domain::contracts, ErrorCode::invalidArgument, "Invalid AI seam buffer dimensions");
    // PISFlowAi_Sep::upscaleSeamToBuffer 1.2.11: absent/non-120 seam
    // initializes the center row. Valid seams include the crop offset already.
    if (seamY.size() != 120)
        return std::vector<std::int32_t>(destination_width,
            static_cast<std::int32_t>(destination_height / 2));
    return upscaleSeamPrecise(seamY, 120, 48,
                                destination_width, destination_height);
}

DynamicSeamFinder::DynamicSeamFinder(DynamicSeamOptions options)
    : options_(std::move(options)) {}

Result<DynamicSeamResult> DynamicSeamFinder::compute(
    const platforms::host::FlowSpan& flow_upper_to_lower,
    const platforms::host::FlowSpan& flow_lower_to_upper,
    const MaskSpan& cut_mask_upper,
    const MaskSpan& cut_mask_lower) {
    const Status option_status = validateOptions(options_);
    if (!option_status) {
        return std::move(option_status).error();
    }
    const Status upper_flow_status = flow_upper_to_lower.validate();
    if (!upper_flow_status) {
        return std::move(upper_flow_status).error();
    }
    const Status lower_flow_status = flow_lower_to_upper.validate();
    if (!lower_flow_status) {
        return std::move(lower_flow_status).error();
    }
    const Status upper_mask_status = cut_mask_upper.validate();
    if (!upper_mask_status) {
        return std::move(upper_mask_status).error();
    }
    const Status lower_mask_status = cut_mask_lower.validate();
    if (!lower_mask_status) {
        return std::move(lower_mask_status).error();
    }
    if (flow_upper_to_lower.width != flow_lower_to_upper.width ||
        flow_upper_to_lower.height != flow_lower_to_upper.height ||
        cut_mask_upper.width != flow_upper_to_lower.width ||
        cut_mask_upper.height != flow_upper_to_lower.height ||
        cut_mask_lower.width != flow_upper_to_lower.width ||
        cut_mask_lower.height != flow_upper_to_lower.height ||
        options_.crop_y1 > flow_upper_to_lower.height) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            "dynamic seam flow fields, masks, and crop must share one geometry");
    }

    for (std::size_t y = 0; y < flow_upper_to_lower.height; ++y) {
        for (std::size_t x = 0; x < flow_upper_to_lower.width * 2; ++x) {
            if (!std::isfinite(
                    flow_upper_to_lower.values[y * flow_upper_to_lower.rowStride + x]) ||
                !std::isfinite(
                    flow_lower_to_upper.values[y * flow_lower_to_upper.rowStride + x])) {
                return makeError(domain::contracts, ErrorCode::invalidArgument,
                                     "dynamic seam flow contains a non-finite value");
            }
        }
    }

    const std::size_t width = options_.seamWidth;
    const std::size_t height = options_.seamHeight;
    const std::size_t count = width * height;
    const std::vector<float> upper_flow =
        resizeFlowCrop(flow_upper_to_lower, options_);
    const std::vector<float> lower_flow =
        resizeFlowCrop(flow_lower_to_upper, options_);
    const std::vector<std::uint8_t> upper_mask =
        resizeMaskCrop(cut_mask_upper, options_);
    const std::vector<std::uint8_t> lower_mask =
        resizeMaskCrop(cut_mask_lower, options_);

    std::vector<float> flow_difference(count, 0.0F);
    std::vector<float> average_vertical_flow(count, 0.0F);
    std::vector<std::uint8_t> valid(count, 0);
    for (std::size_t index = 0; index < count; ++index) {
        const float upper_u = upper_flow[index * 2];
        const float upper_v = upper_flow[index * 2 + 1];
        const float lower_u = lower_flow[index * 2];
        const float lower_v = lower_flow[index * 2 + 1];
        flow_difference[index] =
            std::abs(std::abs(upper_u) - std::abs(lower_u)) +
            std::abs(std::abs(upper_v) - std::abs(lower_v));
        average_vertical_flow[index] =
            0.5F * (std::abs(upper_v) + std::abs(lower_v));
        valid[index] = upper_mask[index] > 0 && lower_mask[index] > 0
            ? 255
            : 0;
    }

    std::vector<float> upper_gradient =
        verticalFlowGradient(upper_flow, width, height);
    std::vector<float> lower_gradient =
        verticalFlowGradient(lower_flow, width, height);
    dilateTowardTop(&upper_gradient, width, height, 2);
    dilateTowardBottom(&lower_gradient, width, height, 2);
    std::vector<float> gradient_cost(count, 0.0F);
    std::vector<std::uint8_t> bad(count, 0);
    for (std::size_t index = 0; index < count; ++index) {
        gradient_cost[index] =
            0.5F * (upper_gradient[index] + lower_gradient[index]);
        const bool flow_outlier =
            flow_difference[index] >=
            options_.bad_flow_difference_threshold;
        // Studio 1.1.45 虽然计算了 gradient_cost>=2 的掩码，
        // buildCostMapHorizontalSeamUnion 随后的 OR 却接入了
        // invalid-region 掩码。这一产品级连线特性必须保留：
        // bad penalty 实际覆盖光流异常与无效区的纵向膨胀。
        bad[index] =
            (flow_outlier && valid[index] != 0) || valid[index] == 0
            ? 255
            : 0;
    }
    bad = verticalDilateMask(
        bad, width, height, options_.bad_mask_dilation);
    std::vector<float> cost(count, 0.0F);
    const float center = static_cast<float>(height - 1) * 0.5F;
    const float center_denominator = std::max(
        static_cast<float>(height) * 0.5F, kSqrtEpsilon);
    for (std::size_t y = 0; y < height; ++y) {
        const float center_cost =
            std::abs(static_cast<float>(y) - center) / center_denominator;
        for (std::size_t x = 0; x < width; ++x) {
            const std::size_t index = y * width + x;
            const float normalized_vertical = std::clamp(
                average_vertical_flow[index] *
                    (1.0F / options_.vertical_flow_scale),
                0.0F, 1.0F);
            const float motion_cost =
                1.0F - std::sqrt(normalized_vertical + kSqrtEpsilon);
            cost[index] = std::fma(
                options_.center_weight, center_cost, motion_cost);
        }
    }

    if (previous_small_seam_.size() == width) {
        const std::vector<float> column_weight = temporalColumnWeights(
            upper_flow, lower_flow, width, height, options_);
        const float radius = static_cast<float>(
            std::max(options_.temporal_radius, 1));
        for (std::size_t x = 0; x < width; ++x) {
            for (std::size_t y = 0; y < height; ++y) {
                const float distance = std::min(
                    std::abs(static_cast<float>(y) -
                             static_cast<float>(previous_small_seam_[x])) /
                        radius,
                    1.0F);
                cost[y * width + x] = std::fma(
                    options_.temporalWeight * column_weight[x], distance,
                    cost[y * width + x]);
            }
        }
    }

    // Studio 把裁剪网格的上下各两行从有效区中排除，最终
    // 赋为 invalid_cost；这能防止零光流时 seam 吸附到裁剪边缘。
    for (std::size_t x = 0; x < width; ++x) {
        valid[x] = 0;
        if (height > 1) {
            valid[width + x] = 0;
            valid[(height - 2) * width + x] = 0;
            valid[(height - 1) * width + x] = 0;
        }
    }
    for (std::size_t index = 0; index < count; ++index) {
        cost[index] += options_.gradientWeight * gradient_cost[index];
        if (bad[index] != 0) {
            cost[index] += options_.bad_flow_penalty;
        }
        if (valid[index] == 0) {
            cost[index] = options_.invalid_cost;
        }
    }

    auto seam_result = findHorizontalSeam(
        cost, width, height, options_.stepPenalty);
    if (!seam_result) {
        return std::move(seam_result).error();
    }
    std::vector<std::int32_t> smallSeam =
        std::move(seam_result).value();
    if (previous_small_seam_.size() == smallSeam.size()) {
        for (std::size_t x = 0; x < smallSeam.size(); ++x) {
            const std::int32_t difference = std::clamp(
                smallSeam[x] - previous_small_seam_[x],
                -options_.temporal_step_limit,
                options_.temporal_step_limit);
            smallSeam[x] = previous_small_seam_[x] + difference;
        }
    }
    previous_small_seam_ = smallSeam;

    DynamicSeamResult output;
    output.cost = std::move(cost);
    output.cost_width = width;
    output.cost_height = height;
    output.seamY.resize(width);
    for (std::size_t x = 0; x < width; ++x) {
        output.seamY[x] = static_cast<std::int32_t>(options_.cropY0) +
                           smallSeam[x];
    }
    return output;
}

void DynamicSeamFinder::resetTemporalState() noexcept {
    previous_small_seam_.clear();
}

const std::vector<std::int32_t>&
DynamicSeamFinder::previousSmallSeam() const noexcept {
    return previous_small_seam_;
}

Status DynamicSeamFinder::setPreviousSmallSeam(
    const std::vector<std::int32_t>& seam) {
    if (!seam.empty() && seam.size() != options_.seamWidth) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                             "previous seam width differs from the configured seam grid");
    }
    for (std::int32_t row : seam) {
        if (row < 0 || static_cast<std::size_t>(row) >= options_.seamHeight) {
            return makeError(domain::contracts, ErrorCode::outOfBounds,
                                 "previous seam row lies outside the seam grid");
        }
    }
    previous_small_seam_ = seam;
    return success();
}

}  // namespace pano::recipes::studio1211
