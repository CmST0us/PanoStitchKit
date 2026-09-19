// 曝光补偿的块级增益场。
//
// 这条链把两路的曝光差异解成一张逐块增益场：直方图前置 → 块分析 →
// 初始增益 → 无效块插值 → 离群剔除 → 时域平滑 → 空间平滑 → 展开到列 →
// 列平滑。每一步的输入都是上一步的不可变输出。
//
// 与 compensation_* 那条链**不是**同一条：那条是 AI 路径的光度补偿，
// 这条是传统曝光路径。两者的块划分、平滑核与阈值都不同，名字相近但不能
// 互相替换。
//
// 颜色转换、求解权重、通道增益与亮度边界在 exposure.cpp 里，这里不重复。
// 实现按机械变换搬运：数值顺序与 half 累加位置是契约，逐行重打只会引入
// 转写错误。

#include "pano/recipes/studio1211/exposure_field.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

#include "exposure_rounding.hpp"
#include "pano/platforms/host/image_view.hpp"
#include "pano/platforms/host/parallel_for.hpp"

namespace pano::recipes::studio1211 {

// 图像视图来自 host provider：这条链要读像素，而像素的可寻址表示属于
// provider，不属于配方。
using platforms::host::ImageBuffer;
using platforms::host::ImageSpan;

namespace {

// 四通道带 alpha 才携带有效性信息。
bool hasAlphaChannel(ChannelOrder order) noexcept {
    return order == ChannelOrder::rgba || order == ChannelOrder::bgra;
}

constexpr float kRedLuma = 0.29899999499320984F;
constexpr float kGreenLuma = 0.5870000123977661F;
constexpr float kBlueLuma = 0.11400000005960464F;
constexpr float kCrScale = 0.71299999952316284F;
constexpr float kCbScale = 0.56400001049041748F;
constexpr std::uint16_t kAlpha99Half = 0x3becU;
constexpr std::uint16_t kAlpha90Half = 0x3b33U;

float clamp01(float value) noexcept {
    return std::min(std::max(value, 0.0F), 1.0F);
}

struct HistogramShape {
    float peak_mass = 0.0F;
    float spread_mass = 0.0F;
    std::int32_t peak_bin = 0;
};

HistogramShape analyzeHistogramShape(
    const std::array<float, 24>& histogram) noexcept {
    constexpr double kComparisonEpsilon = 1.0000002970676913e-5;
    HistogramShape output;
    // Studio 只考虑完整的三 bin 窗口，因此报告的中心始终落在 [1, 22]；
    // 即使数值集中在任一端点 bin，也遵循该范围。
    for (std::int32_t first = 0; first < 22; ++first) {
        const std::size_t index = static_cast<std::size_t>(first);
        const float mass =
            (histogram[index] + histogram[index + 1]) +
            histogram[index + 2];
        if (static_cast<double>(mass - output.peak_mass) >
            kComparisonEpsilon) {
            output.peak_mass = mass;
            output.peak_bin = first + 1;
        }
    }

    for (std::int32_t bin = 0; bin < 24; ++bin) {
        float weight = 0.0F;
        std::int32_t half_weight_bin = 0;
        if (bin < output.peak_bin - 1) {
            const float distance = static_cast<float>(
                output.peak_bin - 1 - bin);
            const float normalized = (distance - 2.0F) / 23.0F;
            weight = normalized < 0.0F
                ? 1.0F : std::min(normalized, 1.0F) + 1.0F;
            half_weight_bin = output.peak_bin - 2;
        } else if (bin > output.peak_bin + 1) {
            const float distance = static_cast<float>(
                bin - output.peak_bin);
            const float normalized = (distance - 3.0F) / 23.0F;
            weight = normalized < 0.0F
                ? 1.0F : std::min(normalized, 1.0F) + 1.0F;
            half_weight_bin = output.peak_bin + 2;
        } else {
            continue;
        }
        if (bin == half_weight_bin) {
            weight = 0.5F;
        }
        output.spread_mass = std::fma(
            weight, histogram[static_cast<std::size_t>(bin)],
            output.spread_mass);
    }
    return output;
}


std::uint32_t floatBits(float value) noexcept {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

float bitsFloat(std::uint32_t bits) noexcept {
    float value = 0.0F;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

// IEEE-754 binary32 转 binary16，采用最近偶数舍入。Metal 的 half 纹理转换和
// fptrunc 使用相同表示。
std::uint16_t floatToHalfBits(float value) noexcept {
    const std::uint32_t bits = floatBits(value);
    const std::uint32_t sign = (bits >> 16U) & 0x8000U;
    const std::uint32_t exponent = (bits >> 23U) & 0xffU;
    std::uint32_t mantissa = bits & 0x7fffffU;

    if (exponent == 0xffU) {
        if (mantissa == 0U) {
            return static_cast<std::uint16_t>(sign | 0x7c00U);
        }
        mantissa >>= 13U;
        return static_cast<std::uint16_t>(
            sign | 0x7c00U | mantissa | (mantissa == 0U ? 1U : 0U));
    }

    const int half_exponent = static_cast<int>(exponent) - 127 + 15;
    if (half_exponent >= 31) {
        return static_cast<std::uint16_t>(sign | 0x7c00U);
    }
    if (half_exponent <= 0) {
        if (half_exponent < -10) {
            return static_cast<std::uint16_t>(sign);
        }
        mantissa |= 0x800000U;
        const unsigned shift = static_cast<unsigned>(14 - half_exponent);
        std::uint32_t rounded = mantissa >> shift;
        const std::uint32_t remainder_mask = (1U << shift) - 1U;
        const std::uint32_t remainder = mantissa & remainder_mask;
        const std::uint32_t halfway = 1U << (shift - 1U);
        if (remainder > halfway ||
            (remainder == halfway && (rounded & 1U) != 0U)) {
            ++rounded;
        }
        return static_cast<std::uint16_t>(sign | rounded);
    }

    std::uint32_t rounded = mantissa >> 13U;
    const std::uint32_t remainder = mantissa & 0x1fffU;
    if (remainder > 0x1000U ||
        (remainder == 0x1000U && (rounded & 1U) != 0U)) {
        ++rounded;
        if (rounded == 0x400U) {
            rounded = 0U;
            const std::uint32_t promoted =
                static_cast<std::uint32_t>(half_exponent + 1);
            if (promoted >= 31U) {
                return static_cast<std::uint16_t>(sign | 0x7c00U);
            }
            return static_cast<std::uint16_t>(
                sign | (promoted << 10U));
        }
    }
    return static_cast<std::uint16_t>(
        sign | (static_cast<std::uint32_t>(half_exponent) << 10U) | rounded);
}

float halfBitsToFloat(std::uint16_t half) noexcept {
    const std::uint32_t sign =
        (static_cast<std::uint32_t>(half & 0x8000U)) << 16U;
    std::uint32_t exponent = (half >> 10U) & 0x1fU;
    std::uint32_t mantissa = half & 0x3ffU;
    std::uint32_t bits = 0;
    if (exponent == 0U) {
        if (mantissa == 0U) {
            bits = sign;
        } else {
            int normalized_exponent = -14;
            while ((mantissa & 0x400U) == 0U) {
                mantissa <<= 1U;
                --normalized_exponent;
            }
            mantissa &= 0x3ffU;
            bits = sign |
                   (static_cast<std::uint32_t>(normalized_exponent + 127)
                    << 23U) |
                   (mantissa << 13U);
        }
    } else if (exponent == 0x1fU) {
        bits = sign | 0x7f800000U | (mantissa << 13U);
    } else {
        exponent = exponent - 15U + 127U;
        bits = sign | (exponent << 23U) | (mantissa << 13U);
    }
    return bitsFloat(bits);
}

float roundToHalf(float value) noexcept {
    float rounded;
    if (detail::roundNormalExposureHalf(value, rounded)) return rounded;
    return halfBitsToFloat(floatToHalfBits(value));
}

float halfAdd(float accumulator, float value) noexcept {
    return roundToHalf(accumulator + value);
}

bool supportedColorFormat(ChannelOrder format) noexcept {
    return format == ChannelOrder::rgb || format == ChannelOrder::rgba ||
           format == ChannelOrder::bgra;
}

const std::array<float, 256>& normalizedByteTable() noexcept {
    // UNorm8 has only 256 possible inputs. Cache the exact existing binary16
    // conversion instead of repeating its software bit conversion per sample.
    static const std::array<float, 256> normalized = [] {
        std::array<float, 256> values{};
        for (std::size_t i = 0; i < values.size(); ++i) {
            values[i] = roundToHalf(static_cast<float>(i) / 255.0F);
        }
        return values;
    }();
    return normalized;
}

float normalizedChannel(const ImageSpan& image,
                        std::size_t x,
                        std::size_t y,
                        std::size_t channel) noexcept {
    // Exposure inputs are validated RGB8/RGBA8/BGRA8. Resolve their physical
    // layout here instead of calling general format helpers for every sample.
    const auto order = image.descriptor.channels;
    const std::size_t channels = order == ChannelOrder::rgb ? 3 : 4;
    const std::size_t physical = order == ChannelOrder::bgra && channel < 3
                                     ? 2 - channel : channel;
    const std::uint8_t* pixel = image.data + y * image.rowStride + x * channels;
    return normalizedByteTable()[pixel[physical]];
}

float histogramLuma(const ImageSpan& image,
                    std::size_t x,
                    std::size_t y) noexcept {
    constexpr float kRed = 0.2125999927520752F;
    constexpr float kGreen = 0.7152000069618225F;
    constexpr float kBlue = 0.0722000002861023F;
    const float red = normalizedChannel(image, x, y, 0);
    const float green = normalizedChannel(image, x, y, 1);
    const float blue = normalizedChannel(image, x, y, 2);
    return std::fma(red, kRed,
                    std::fma(green, kGreen, blue * kBlue));
}

float imageAlpha(const ImageSpan& image,
                 std::size_t x,
                 std::size_t y) noexcept {
    if (!hasAlphaChannel(image.descriptor.channels)) {
        return 1.0F;
    }
    return normalizedChannel(image, x, y, 3);
}

bool finiteGain(const ExposureGain& gain) noexcept {
    return std::isfinite(gain.y_gain) && std::isfinite(gain.cr_gain) &&
           std::isfinite(gain.cb_gain) && std::isfinite(gain.mean_gray);
}

std::vector<float> filterDjiExposureCurve(
    const std::vector<float>& source,
    float alpha) {
    if (source.empty()) {
        return {};
    }
    std::vector<float> forward = source;
    std::vector<float> reverse(source.rbegin(), source.rend());
    const auto filter_cyclic_forward = [alpha](std::vector<float>& curve) {
        for (std::size_t index = 0; index < curve.size(); ++index) {
            const std::size_t previous = index == 0
                ? curve.size() - 1 : index - 1;
            curve[index] = std::fma(
                alpha, curve[previous] - curve[index], curve[index]);
        }
    };
    filter_cyclic_forward(forward);
    filter_cyclic_forward(reverse);
    for (std::size_t index = 0; index < forward.size(); ++index) {
        forward[index] =
            (forward[index] + reverse[forward.size() - 1 - index]) * 0.5F;
    }
    return forward;
}

std::vector<std::int32_t> findDjiExposureBoundaries(
    const std::vector<float>& curve,
    float difference_threshold,
    std::int32_t suppression_radius) {
    struct Candidate {
        std::int32_t column = 0;
        float strength = 0.0F;
    };
    std::vector<Candidate> candidates;
    if (curve.size() > 1) {
        candidates.reserve(curve.size() - 1);
    }
    for (std::size_t column = 0; column + 1 < curve.size(); ++column) {
        const float strength = std::fabs(curve[column + 1] - curve[column]);
        if (strength > difference_threshold) {
            candidates.push_back({static_cast<std::int32_t>(column), strength});
        }
    }
    std::sort(candidates.begin(), candidates.end(),
              [](const Candidate& left, const Candidate& right) {
                  if (left.strength != right.strength) {
                      return left.strength > right.strength;
                  }
                  return left.column < right.column;
              });

    std::vector<bool> suppressed(curve.size(), false);
    std::vector<std::int32_t> output;
    output.reserve(candidates.size() / 2);
    const std::int32_t last = static_cast<std::int32_t>(curve.size()) - 1;
    for (const Candidate& candidate : candidates) {
        if (suppressed[static_cast<std::size_t>(candidate.column)]) {
            continue;
        }
        output.push_back(candidate.column);
        const std::int32_t begin = std::max(
            candidate.column - suppression_radius, std::int32_t{0});
        const std::int32_t end = std::min(
            candidate.column + suppression_radius, last);
        for (std::int32_t column = begin; column <= end; ++column) {
            suppressed[static_cast<std::size_t>(column)] = true;
        }
    }
    std::sort(output.begin(), output.end());
    return output;
}

std::int32_t signedHalf(std::int32_t value) noexcept {
    // 匹配 clang 为有符号除以二生成的“加符号位后算术右移”序列，即向零截断。
    return value / 2;
}

ExposureBlockLayout buildExposureBlockLayout(
    std::int32_t width,
    std::int32_t block_count,
    const std::vector<std::int32_t>& boundaries) {
    ExposureBlockLayout output;
    output.nominal_block_width = width / block_count;
    output.block_end_columns.resize(static_cast<std::size_t>(block_count));
    output.block_center_columns.resize(static_cast<std::size_t>(block_count));
    output.boundary_segment.assign(static_cast<std::size_t>(block_count), 0);
    output.column_to_block.assign(static_cast<std::size_t>(width), 0);
    for (std::int32_t block = 0; block < block_count; ++block) {
        output.block_end_columns[static_cast<std::size_t>(block)] =
            block + 1 == block_count
                ? width : (block + 1) * output.nominal_block_width;
        output.block_center_columns[static_cast<std::size_t>(block)] =
            block * output.nominal_block_width +
            signedHalf(output.nominal_block_width);
    }

    if (!boundaries.empty()) {
        std::vector<std::int32_t> candidates = output.block_end_columns;
        std::vector<std::int32_t> distances(
            static_cast<std::size_t>(block_count),
            std::numeric_limits<std::int32_t>::max());
        const std::int32_t half_width =
            signedHalf(output.nominal_block_width);
        for (const std::int32_t boundary : boundaries) {
            const std::int32_t slot =
                (boundary - half_width) / output.nominal_block_width;
            if (slot < 0 || slot >= block_count) {
                continue;
            }
            const std::size_t index = static_cast<std::size_t>(slot);
            const std::int32_t distance = std::abs(
                boundary - output.block_end_columns[index]);
            if (distance < distances[index]) {
                distances[index] = distance;
                candidates[index] = boundary;
            }
        }

        for (std::int32_t block = 0; block + 1 < block_count; ++block) {
            const std::int32_t minimum =
                block * output.nominal_block_width + half_width;
            const std::int32_t maximum =
                (block + 2) * output.nominal_block_width - half_width;
            output.block_end_columns[static_cast<std::size_t>(block)] =
                std::clamp(candidates[static_cast<std::size_t>(block)],
                           minimum, maximum);
            const std::int32_t previous_block =
                (block + block_count - 1) % block_count;
            const std::int32_t previous_end =
                output.block_end_columns[
                    static_cast<std::size_t>(previous_block)] % width;
            output.block_center_columns[static_cast<std::size_t>(block)] =
                signedHalf(previous_end +
                           output.block_end_columns[
                               static_cast<std::size_t>(block)]);
        }

        std::int32_t block = 0;
        const std::size_t last_boundary = boundaries.size() - 1;
        for (std::size_t boundary_index = 0;
             boundary_index < boundaries.size(); ++boundary_index) {
            if (block >= block_count) {
                continue;
            }
            while (block < block_count) {
                const std::int32_t segment = boundary_index == last_boundary
                    ? output.boundary_segment.front()
                    : static_cast<std::int32_t>(boundary_index);
                output.boundary_segment[static_cast<std::size_t>(block)] =
                    segment;
                if (output.block_end_columns[static_cast<std::size_t>(block)] >=
                    boundaries[boundary_index]) {
                    ++block;
                    break;
                }
                ++block;
            }
        }
    }

    std::int32_t begin = 0;
    for (std::int32_t block = 0; block < block_count; ++block) {
        const std::int32_t end =
            output.block_end_columns[static_cast<std::size_t>(block)];
        for (std::int32_t column = begin; column < end; ++column) {
            output.column_to_block[static_cast<std::size_t>(column)] = block;
        }
        begin = end;
    }
    return output;
}

std::vector<float> exposureBlockCurveMeans(
    const std::vector<float>& curve,
    const ExposureBlockLayout& layout) {
    const std::int32_t width = static_cast<std::int32_t>(curve.size());
    const std::int32_t block_count =
        static_cast<std::int32_t>(layout.block_end_columns.size());
    const std::int32_t extension = layout.nominal_block_width / 3;
    std::vector<float> output(static_cast<std::size_t>(block_count));
    for (std::int32_t block = 0; block < block_count; ++block) {
        const std::int32_t begin = block == 0
            ? -extension
            : layout.block_end_columns[static_cast<std::size_t>(block - 1)];
        const std::int32_t end = block + 1 == block_count
            ? width + extension
            : layout.block_end_columns[static_cast<std::size_t>(block)];
        float sum = 0.0F;
        for (std::int32_t column = begin; column < end; ++column) {
            std::int32_t wrapped = (column + width) % width;
            if (wrapped < 0) {
                wrapped += width;
            }
            sum += curve[static_cast<std::size_t>(wrapped)];
        }
        const float count = static_cast<float>(end - begin);
        output[static_cast<std::size_t>(block)] =
            std::clamp(sum / count, 0.0F, 255.0F) / 255.0F;
    }
    return output;
}

std::int32_t classifyDjiExposureBlock(
    std::int32_t state,
    bool edge_block,
    const ExposureAnalyzedBlock& block) noexcept {
    const float peak = block.histogram.peak_mass;
    const float spread = block.histogram.spread_mass;
    const float cosine = block.histogram.cosine_similarity;
    const float invalid = block.invalid_pair_fraction;
    const float overlap = block.mean_overlap_ratio;

    if (state == 0 && !edge_block && peak > 0.95F && invalid < 0.8F) {
        state = 1;
    }
    if (peak < 0.5F ||
        (peak < 0.7F && spread > 0.25F && cosine < 0.75F)) {
        state = 0;
    }

    if (block.strong_overlap != 0 && state == 0) {
        if ((invalid < 0.5F && cosine > 0.75F) ||
            (cosine > 0.8F && invalid < 0.8F) || cosine > 0.9F) {
            return 2;
        }
        if (invalid > 0.9F && cosine > 0.76F && peak > 0.97F) {
            return 4;
        }
    }

    if (block.strong_overlap != 0) {
        const float ratio = std::max(block.mean_upper, block.mean_lower) /
                            std::min(block.mean_upper, block.mean_lower);
        if (ratio > 2.0F && invalid < 0.3F && cosine > 0.9F &&
            peak > 0.97F) {
            return 4;
        }
    }

    if (state == 0 && invalid > 0.9F && overlap > 0.32F &&
        cosine > 0.8F && peak > 0.9F) {
        return 3;
    }
    if (overlap > 0.9F &&
        std::fabs(block.mean_upper - block.mean_lower) < 0.3F &&
        peak >= 0.99F && cosine > 0.75F) {
        return 3;
    }
    return state;
}

Status validatePair(const ImageSpan& upper,
                    const ImageSpan& lower) {
    const Status upper_status = upper.validate();
    if (!upper_status) {
        return std::move(upper_status).error();
    }
    const Status lower_status = lower.validate();
    if (!lower_status) {
        return std::move(lower_status).error();
    }
    if (upper.descriptor.width != lower.descriptor.width || upper.descriptor.height != lower.descriptor.height ||
        upper.descriptor.channels != lower.descriptor.channels) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            "exposure inputs must have identical dimensions and pixel formats");
    }
    if (!supportedColorFormat(upper.descriptor.channels)) {
        return makeError(domain::contracts, ErrorCode::unsupported,
            "DJI 曝光补偿要求 RGB8、RGBA8 或 BGRA8 图像");
    }
    if (upper.descriptor.width > static_cast<std::size_t>(
                          std::numeric_limits<std::int32_t>::max()) ||
        upper.descriptor.height > static_cast<std::size_t>(
                           std::numeric_limits<std::int32_t>::max())) {
        return makeError(domain::contracts, ErrorCode::outOfBounds,
                             "exposure image dimensions exceed Studio's int32 grid");
    }
    return success();
}

std::uint8_t normalizedToByte(float value) noexcept {
    const float scaled = std::clamp(value, 0.0F, 1.0F) * 255.0F;
    return static_cast<std::uint8_t>(std::lround(scaled));
}

template <ChannelOrder order>
void compensatePixel(const std::uint8_t* source,
                     const std::array<float, 256>& normalized,
                     const ExposureGain& gain,
                     float vertical_alpha,
                     std::int32_t device_type,
                     std::uint8_t* destination) noexcept {
    constexpr std::size_t channels = order == ChannelOrder::rgb ? 3 : 4;
    if (device_type == 1 && channels == 4 &&
        floatToHalfBits(normalized[source[3]]) < kAlpha90Half) {
        std::fill(destination, destination + channels, std::uint8_t{0});
        return;
    }

    const float red = normalized[source[platforms::host::channelIndex(order, 0)]];
    const float green = normalized[source[1]];
    const float blue = normalized[source[platforms::host::channelIndex(order, 2)]];
    YCrCb100 corrected = rgbToYCrCb100(red, green, blue);
    corrected.y = std::min(gain.y_gain * corrected.y, 100.0F);
    corrected.cr = std::min(gain.cr_gain * corrected.cr, 100.0F);
    corrected.cb = std::min(gain.cb_gain * corrected.cb, 100.0F);
    const std::array<float, 3> corrected_rgb =
        yCrCb100ToRgb(corrected);
    for (std::size_t logical_channel = 0; logical_channel < 3;
         ++logical_channel) {
        const float original = logical_channel == 0
            ? red
            : (logical_channel == 1 ? green : blue);
        const float mixed = original + vertical_alpha *
            (corrected_rgb[logical_channel] - original);
        destination[platforms::host::channelIndex(order, logical_channel)] =
            normalizedToByte(roundToHalf(mixed));
    }
    if (channels == 4) {
        // Every UNorm8 alpha survives byte -> half -> byte unchanged.
        destination[3] = source[3];
    }
}

}  // namespace

ExposureHistogramAnalysis analyzeExposureHistograms(
    const std::array<std::int32_t, 24>& upper,
    const std::array<std::int32_t, 24>& lower) noexcept {
    constexpr double kComparisonEpsilon = 1.0000002970676913e-5;
    constexpr float kFloatEpsilon = 9.999999747378752e-6F;
    std::array<float, 24> normalized_upper{};
    std::array<float, 24> normalized_lower{};
    float upper_total = 0.0F;
    float lower_total = 0.0F;
    for (std::size_t bin = 0; bin < 24; ++bin) {
        upper_total += static_cast<float>(upper[bin]);
        lower_total += static_cast<float>(lower[bin]);
    }
    for (std::size_t bin = 0; bin < 24; ++bin) {
        if (static_cast<double>(std::fabs(upper_total)) >
            kComparisonEpsilon) {
            normalized_upper[bin] =
                static_cast<float>(upper[bin]) / upper_total;
        }
        if (static_cast<double>(std::fabs(lower_total)) >
            kComparisonEpsilon) {
            normalized_lower[bin] =
                static_cast<float>(lower[bin]) / lower_total;
        }
    }

    float dot = 0.0F;
    float upper_square = kFloatEpsilon;
    float lower_square = kFloatEpsilon;
    for (std::size_t bin = 0; bin < 24; ++bin) {
        dot = std::fma(normalized_upper[bin], normalized_lower[bin], dot);
        upper_square = std::fma(
            normalized_upper[bin], normalized_upper[bin], upper_square);
        lower_square = std::fma(
            normalized_lower[bin], normalized_lower[bin], lower_square);
    }
    const float upper_norm = std::sqrt(upper_square);
    const float lower_norm = std::sqrt(lower_square);
    float cosine = 0.0F;
    if (upper_norm >= 0.0001F && lower_norm >= 0.0001F) {
        cosine = static_cast<float>(
            static_cast<double>(dot / (upper_norm * lower_norm)) +
            kComparisonEpsilon);
    }

    const HistogramShape upper_shape =
        analyzeHistogramShape(normalized_upper);
    const HistogramShape lower_shape =
        analyzeHistogramShape(normalized_lower);
    const float peak_mass = std::min(
        upper_shape.peak_mass, lower_shape.peak_mass);
    const float spread_mass = std::max(
        upper_shape.spread_mass, lower_shape.spread_mass);
    if (spread_mass < 0.35F && cosine <= 0.8F) {
        const float average_peak = std::fma(
            upper_shape.peak_mass + lower_shape.peak_mass,
            0.5F, kFloatEpsilon);
        const float average_spread = std::fma(
            upper_shape.spread_mass + lower_shape.spread_mass,
            0.5F, kFloatEpsilon);
        const float concentration =
            average_peak / (average_peak + average_spread);
        const std::int32_t distance = std::min(
            std::abs(upper_shape.peak_bin - lower_shape.peak_bin), 12);
        const float aligned = clamp01(
            static_cast<float>(24 - distance) * concentration / 24.0F);
        cosine = std::max(cosine, aligned);
    }

    return {
        cosine,
        peak_mass,
        spread_mass,
        upper_shape.peak_bin,
        lower_shape.peak_bin,
    };
}

Result<ExposureHistogramPrepass> computeExposureHistogramPrepass(
    const ImageSpan& upper,
    const ImageSpan& lower,
    const ExposureHistogramPrepassOptions& options) {
    const Status pair_status = validatePair(upper, lower);
    if (!pair_status) {
        return std::move(pair_status).error();
    }
    if (!std::isfinite(options.valid_difference_threshold) ||
        !std::isfinite(options.masked_difference_threshold)) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            "exposure histogram thresholds must be finite");
    }
    if (upper.descriptor.height > std::numeric_limits<std::size_t>::max() /
                           upper.descriptor.width) {
        return makeError(domain::contracts, ErrorCode::outOfBounds,
                             "exposure comparison mask size overflows");
    }

    ExposureHistogramPrepass output;
    output.width = upper.descriptor.width;
    output.height = upper.descriptor.height;
    output.mask_row_stride = upper.descriptor.width;
    output.comparison_mask.assign(upper.descriptor.width * upper.descriptor.height, 0);
    output.columns.resize(upper.descriptor.width);
    const std::int32_t height = static_cast<std::int32_t>(upper.descriptor.height);

    // Eight neighboring columns share cache lines. Interleave their row scans,
    // without changing the increasing row order of any column's accumulation.
    constexpr std::size_t tileWidth = 8;
    const auto tileCount = (upper.descriptor.width + tileWidth - 1) / tileWidth;
    platforms::host::parallelForRows(tileCount, [&](std::size_t begin,
                                                    std::size_t end) {
        for (std::size_t tile = begin; tile < end; ++tile) {
            const auto first = tile * tileWidth;
            const auto last =
                std::min(first + tileWidth, std::size_t(upper.descriptor.width));
            for (std::size_t y = 0; y < upper.descriptor.height; ++y) {
                for (std::size_t x = first; x < last; ++x) {
                    auto& column = output.columns[x];
                    if (floatToHalfBits(imageAlpha(upper, x, y)) > kAlpha99Half) {
                        ++column.upper_valid_height;
                    }
                    if (floatToHalfBits(imageAlpha(lower, x, y)) > kAlpha99Half) {
                        ++column.lower_valid_height;
                    }
                }
            }

            struct Geometry {
                std::int32_t begin, end;
                float threshold;
            } geometry[tileWidth];
            for (std::size_t x = first; x < last; ++x) {
                const auto& column = output.columns[x];
                const std::int32_t overlap_begin = height - column.lower_valid_height;
                const std::int32_t upper_with_margin =
                    column.upper_valid_height + height / -10;
                const bool strong_overlap = overlap_begin < upper_with_margin;
                const std::int32_t row_begin = std::clamp(
                    strong_overlap ? overlap_begin : 0, std::int32_t{0}, height);
                const std::int32_t row_end =
                    std::clamp(strong_overlap ? column.upper_valid_height : height,
                               row_begin, height);
                const std::int32_t overlap_height = std::max(
                    column.upper_valid_height + column.lower_valid_height - height, 0);
                const float overlap_ratio = height > 0
                                                ? static_cast<float>(overlap_height) /
                                                      static_cast<float>(height)
                                                : 0.0F;
                const float gap_amount =
                    std::clamp(1.0F - overlap_ratio, 0.0F, 0.2F) * 5.0F;
                const float gap_half = roundToHalf(gap_amount);
                const float masked_half =
                    roundToHalf(options.masked_difference_threshold);
                const float valid_half =
                    roundToHalf(options.valid_difference_threshold);
                // Metal 将这些步骤分别计算为 half 精度的 fsub/fmul/fadd。显式保留乘积
                // 舍入，避免宿主编译器把乘法和加法收缩成一次 FMA。
                const float threshold_delta =
                    roundToHalf(roundToHalf(valid_half - masked_half) * gap_half);
                const float difference_threshold =
                    roundToHalf(threshold_delta + masked_half);
                geometry[x - first] = {row_begin, row_end, difference_threshold};
            }

            for (std::int32_t row = 0; row < height; ++row) {
                for (std::size_t x = first; x < last; ++x) {
                    const auto& window = geometry[x - first];
                    auto& column = output.columns[x];
                    if (row < window.begin || row >= window.end) {
                        continue;
                    }
                    const std::size_t y = static_cast<std::size_t>(row);
                    const bool upper_valid =
                        floatToHalfBits(imageAlpha(upper, x, y)) >= kAlpha99Half;
                    const bool lower_valid =
                        floatToHalfBits(imageAlpha(lower, x, y)) >= kAlpha99Half;
                    const float upper_luma =
                        upper_valid ? histogramLuma(upper, x, y) : 0.0F;
                    const float lower_luma =
                        lower_valid ? histogramLuma(lower, x, y) : 0.0F;
                    if (upper_valid) {
                        column.gray_info[0] += upper_luma;
                        column.gray_info[1] += 1.0F;
                        const std::int32_t bin = std::clamp(
                            static_cast<std::int32_t>(upper_luma * 23.0F + 0.5F), 0,
                            23);
                        ++column.upper_histogram[static_cast<std::size_t>(bin)];
                    }
                    if (lower_valid) {
                        column.gray_info[2] += lower_luma;
                        column.gray_info[3] += 1.0F;
                        const std::int32_t bin = std::clamp(
                            static_cast<std::int32_t>(lower_luma * 23.0F + 0.5F), 0,
                            23);
                        ++column.lower_histogram[static_cast<std::size_t>(bin)];
                    }
                    if (!upper_valid || !lower_valid) {
                        continue;
                    }

                    float maximum_difference = 0.0F;
                    for (std::size_t channel = 0; channel < 3; ++channel) {
                        const float difference = std::fabs(
                            roundToHalf(normalizedChannel(upper, x, y, channel) -
                                        normalizedChannel(lower, x, y, channel)));
                        maximum_difference = std::max(maximum_difference, difference);
                    }
                    bool rejected = maximum_difference > window.threshold;
                    if (!rejected) {
                        constexpr float kLumaBias = 0.0010004043579101562F;
                        const float bright =
                            roundToHalf(std::max(upper_luma, lower_luma) + kLumaBias);
                        const float dark =
                            roundToHalf(std::min(upper_luma, lower_luma) + kLumaBias);
                        const float contrast_ratio = roundToHalf(bright / dark);
                        const float dark_relative =
                            roundToHalf(maximum_difference / dark);
                        const float bright_relative =
                            roundToHalf(maximum_difference / bright);
                        rejected = contrast_ratio > 2.2000000476837158F ||
                                   dark_relative > 1.2998046875F ||
                                   bright_relative > 0.300048828125F;
                    }
                    if (!rejected) {
                        output.comparison_mask[y * output.mask_row_stride + x] = 255;
                        ++column.valid_pair_count;
                    }
                }
            }
        }
    });
    return output;
}

float exposureCurveFilterAlpha(std::size_t width) noexcept {
    if (width == 0 ||
        width > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
        return 0.0F;
    }
    const float scaled_width = (static_cast<float>(width) * 50.0F) / 7680.0F;
    const float denominator =
        static_cast<float>(std::max(static_cast<double>(scaled_width), 5.0));
    return std::exp(-2.995732307434082F / denominator);
}

Result<ExposureBlockAnalysis> computeExposureBlockAnalysis(
    const ExposureHistogramPrepass& prepass,
    const ExposureBlockAnalysisOptions& options) {
    if (prepass.width == 0 || prepass.height == 0 ||
        prepass.columns.size() != prepass.width) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            "exposure block analysis needs a non-empty, internally consistent prepass");
    }
    if (prepass.width > static_cast<std::size_t>(
                            std::numeric_limits<std::int32_t>::max()) ||
        prepass.height > static_cast<std::size_t>(
                             std::numeric_limits<std::int32_t>::max()) ||
        options.block_count == 0 || options.block_count > prepass.width ||
        options.block_count > static_cast<std::size_t>(
                                  std::numeric_limits<std::int32_t>::max())) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            "exposure block count must fit int32 and not exceed the prepass width");
    }
    if (!std::isfinite(options.curve_filter_alpha) ||
        !std::isfinite(options.boundary_difference_threshold) ||
        options.curve_filter_alpha > 1.0F ||
        options.boundary_difference_threshold < 0.0F ||
        options.boundary_suppression_radius < 0) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            "exposure block-analysis coefficients are invalid");
    }
    if (prepass.mask_row_stride < prepass.width ||
        prepass.height > std::numeric_limits<std::size_t>::max() /
                             prepass.mask_row_stride ||
        prepass.comparison_mask.size() <
            prepass.height * prepass.mask_row_stride) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            "exposure prepass comparison mask is inconsistent with its dimensions");
    }

    const std::int32_t width = static_cast<std::int32_t>(prepass.width);
    const std::int32_t height = static_cast<std::int32_t>(prepass.height);
    const std::int32_t block_count =
        static_cast<std::int32_t>(options.block_count);
    const std::int32_t nominal_block_width = width / block_count;
    const float filter_alpha = options.curve_filter_alpha < 0.0F
        ? exposureCurveFilterAlpha(prepass.width)
        : options.curve_filter_alpha;
    const std::int32_t suppression_radius =
        options.boundary_suppression_radius == 0
            ? nominal_block_width
            : options.boundary_suppression_radius;

    std::vector<float> upper_curve(prepass.width);
    std::vector<float> lower_curve(prepass.width);
    constexpr float kCurveEpsilon = 9.999999747378752e-6F;
    for (std::size_t column = 0; column < prepass.width; ++column) {
        const auto& gray = prepass.columns[column].gray_info;
        upper_curve[column] =
            (gray[0] * 255.0F) / (gray[1] + kCurveEpsilon);
        lower_curve[column] =
            (gray[2] * 255.0F) / (gray[3] + kCurveEpsilon);
    }

    ExposureBlockAnalysis output;
    output.filtered_upper_curve =
        filterDjiExposureCurve(upper_curve, filter_alpha);
    output.filtered_lower_curve =
        filterDjiExposureCurve(lower_curve, filter_alpha);
    output.boundary_columns = findDjiExposureBoundaries(
        output.filtered_upper_curve,
        options.boundary_difference_threshold,
        suppression_radius);
    output.layout = buildExposureBlockLayout(
        width, block_count, output.boundary_columns);
    output.secondary_valid.assign(options.block_count, 1);
    output.blocks.resize(options.block_count);

    // searchValidArea 只在块循环外初始化一次这些累加器，因此每个块都会带入
    // 前一个块完成除法后的值。这里保留该实测行为及其细微的空间平滑效果。
    float carried_invalid = 0.0F;
    float carried_overlap = 0.0F;
    std::vector<std::int32_t> base_valid(options.block_count, 1);
    std::int32_t begin = 0;
    for (std::int32_t block_index = 0;
         block_index < block_count; ++block_index) {
        const std::int32_t end = output.layout.block_end_columns[
            static_cast<std::size_t>(block_index)];
        std::uint32_t strongly_overlapped_columns = 0;
        for (std::int32_t column = begin; column < end; ++column) {
            const ExposureHistogramColumnStatistics& source =
                prepass.columns[static_cast<std::size_t>(column)];
            const std::int32_t raw_overlap =
                source.upper_valid_height + source.lower_valid_height - height;
            const std::int32_t overlap = std::clamp(raw_overlap, 0, height);
            const float overlap_float = static_cast<float>(overlap);
            const float overlap_ratio = overlap_float /
                                        static_cast<float>(height);
            if (overlap_ratio >= 0.7F) {
                ++strongly_overlapped_columns;
            }
            carried_overlap += overlap_float /
                (static_cast<float>(height) + 1.0e-6F);
            carried_invalid += 1.0F -
                (static_cast<float>(source.valid_pair_count) + 0.0001F) /
                (overlap_float + 0.0001F);
        }
        const std::int32_t columns_in_block = end - begin;
        const float denominator = static_cast<float>(
            static_cast<double>(columns_in_block) + 1.0e-6);
        carried_invalid /= denominator;
        const float strong_fraction =
            static_cast<float>(strongly_overlapped_columns) / denominator;
        carried_overlap /= denominator;

        ExposureAnalyzedBlock& block =
            output.blocks[static_cast<std::size_t>(block_index)];
        block.strong_overlap = strong_fraction > 0.45F ? 1 : 0;
        const float invalid_threshold = block.strong_overlap != 0
            ? 0.7F : 0.3F;
        if (carried_invalid > invalid_threshold) {
            base_valid[static_cast<std::size_t>(block_index)] = 0;
        }
        block.invalid_pair_fraction =
            std::clamp(carried_invalid, 0.0F, 1.0F);
        block.mean_overlap_ratio =
            std::clamp(carried_overlap, 0.0F, 1.0F);
        begin = end;
    }
    base_valid.front() = 0;
    base_valid.back() = 0;
    for (std::int32_t block_index = 0;
         block_index < block_count; ++block_index) {
        const std::size_t index = static_cast<std::size_t>(block_index);
        if (base_valid[index] == 0) {
            continue;
        }
        const std::size_t previous = static_cast<std::size_t>(
            (block_index + block_count - 1) % block_count);
        const std::size_t next = static_cast<std::size_t>(
            (block_index + 1) % block_count);
        if (base_valid[previous] != 0 && base_valid[next] != 0) {
            continue;
        }
        const float center = output.blocks[index].strong_overlap != 0
            ? 0.7F : 0.3F;
        const float radius = output.blocks[index].strong_overlap != 0
            ? 0.10000000149011612F : 0.15000000596046448F;
        if (std::fabs(static_cast<double>(
                          output.blocks[index].invalid_pair_fraction) -
                      static_cast<double>(center)) <
            static_cast<double>(radius)) {
            base_valid[index] = 0;
        }
    }

    const std::int32_t histogram_block_width = std::max(
        (width + block_count - 1) / block_count, std::int32_t{1});
    for (std::int32_t column = 0; column < width; ++column) {
        const std::int32_t block_index = std::min(
            column / histogram_block_width, block_count - 1);
        ExposureAnalyzedBlock& block =
            output.blocks[static_cast<std::size_t>(block_index)];
        const ExposureHistogramColumnStatistics& source =
            prepass.columns[static_cast<std::size_t>(column)];
        for (std::size_t bin = 0; bin < 24; ++bin) {
            block.upper_histogram[bin] += source.upper_histogram[bin];
            block.lower_histogram[bin] += source.lower_histogram[bin];
        }
    }

    const std::vector<float> upper_means = exposureBlockCurveMeans(
        output.filtered_upper_curve, output.layout);
    const std::vector<float> lower_means = exposureBlockCurveMeans(
        output.filtered_lower_curve, output.layout);
    for (std::int32_t block_index = 0;
         block_index < block_count; ++block_index) {
        const std::size_t index = static_cast<std::size_t>(block_index);
        ExposureAnalyzedBlock& block = output.blocks[index];
        block.histogram = analyzeExposureHistograms(
            block.upper_histogram, block.lower_histogram);
        block.mean_upper = upper_means[index];
        block.mean_lower = lower_means[index];
        block.state = classifyDjiExposureBlock(
            base_valid[index],
            block_index == 0 || block_index + 1 == block_count,
            block);
    }
    return output;
}

Result<std::vector<ExposureBlockStatistics>>
aggregateExposureBlockStatistics(
    const std::vector<ExposureColumnStatistics>& columns,
    const std::vector<std::int32_t>& block_end_columns) {
    if (columns.empty() || block_end_columns.empty()) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            "exposure block aggregation needs columns and block ends");
    }
    if (columns.size() > static_cast<std::size_t>(
                             std::numeric_limits<std::int32_t>::max())) {
        return makeError(domain::contracts, ErrorCode::outOfBounds,
                             "exposure statistics width exceeds int32");
    }
    std::vector<ExposureBlockStatistics> output;
    output.reserve(block_end_columns.size());
    std::int32_t begin = 0;
    for (const std::int32_t end : block_end_columns) {
        if (end <= begin || end < 0 ||
            static_cast<std::size_t>(end) > columns.size()) {
            return makeError(domain::contracts, ErrorCode::invalidArgument,
                "exposure block ends must be increasing and within the columns");
        }
        ExposureBlockStatistics block;
        std::array<float, 4> sum_y{};
        std::array<float, 4> sum_cr{};
        std::array<float, 4> sum_cb{};
        for (std::int32_t column_index = begin;
             column_index < end; ++column_index) {
            const ExposureColumnStatistics& column =
                columns[static_cast<std::size_t>(column_index)];
            for (std::size_t lane = 0; lane < 4; ++lane) {
                block.sample_count[lane] +=
                    static_cast<float>(column.sample_count[lane]);
                sum_y[lane] += column.sum_y[lane];
                sum_cr[lane] += column.sum_cr[lane];
                sum_cb[lane] += column.sum_cb[lane];
            }
        }
        for (std::size_t lane = 0; lane < 4; ++lane) {
            if (block.sample_count[lane] != 0.0F) {
                block.mean_y[lane] =
                    (sum_y[lane] * 100.0F) / block.sample_count[lane];
                block.mean_cr[lane] =
                    (sum_cr[lane] * 100.0F) / block.sample_count[lane];
                block.mean_cb[lane] =
                    (sum_cb[lane] * 100.0F) / block.sample_count[lane];
            }
        }
        output.push_back(block);
        begin = end;
    }
    if (static_cast<std::size_t>(begin) != columns.size()) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            "final exposure block end must equal the column count");
    }
    return output;
}

ExposureBlockGains solveInitialExposureBlockGains(
    const ExposureBlockStatistics& statistics,
    const SolveWeights& weights,
    float normalized_upper_mean_gray,
    float normalized_lower_mean_gray) noexcept {
    const ChannelGainPair y = solveChannelGains(
        statistics.sample_count,
        statistics.mean_y[1], statistics.mean_y[2], weights.y);
    const ChannelGainPair cr = solveChannelGains(
        statistics.sample_count,
        statistics.mean_cr[1], statistics.mean_cr[2], weights.cr);
    const ChannelGainPair cb = solveChannelGains(
        statistics.sample_count,
        statistics.mean_cb[1], statistics.mean_cb[2], weights.cb);
    const GainBounds upper_bounds =
        luminanceGainBounds(normalized_upper_mean_gray);
    const GainBounds lower_bounds =
        luminanceGainBounds(normalized_lower_mean_gray);
    ExposureBlockGains output;
    output.upper.y_gain = std::min(
        std::max(y.upper, upper_bounds.minimum), upper_bounds.maximum);
    output.lower.y_gain = std::min(
        std::max(y.lower, lower_bounds.minimum), lower_bounds.maximum);
    output.upper.cr_gain = std::clamp(cr.upper, 0.92F, 1.08F);
    output.lower.cr_gain = std::clamp(cr.lower, 0.92F, 1.08F);
    output.upper.cb_gain = std::clamp(cb.upper, 0.92F, 1.08F);
    output.lower.cb_gain = std::clamp(cb.lower, 0.92F, 1.08F);
    output.upper.mean_gray = normalized_upper_mean_gray;
    output.lower.mean_gray = normalized_lower_mean_gray;
    return output;
}

ExposureSolvedBlock solveExposureBlockGains(
    const ExposureBlockStatistics& statistics,
    const SolveWeights& weights,
    const ExposureAnalyzedBlock& analysis,
    const ExposureBlockGains& previous) noexcept {
    constexpr float kStatisticsScale = 0.009999999776482582F;
    constexpr float kUnity = 1.0F;
    constexpr float kSymmetricEpsilon = 9.999999747378752e-6F;
    constexpr float kMeanEpsilon = 9.999999747378752e-5F;

    ExposureSolvedBlock output;
    output.state = analysis.state;
    output.gains = previous;
    output.gains.upper.mean_gray = analysis.mean_upper;
    output.gains.lower.mean_gray = analysis.mean_lower;

    const auto set_unity = [&output]() noexcept {
        output.gains.upper.y_gain = kUnity;
        output.gains.upper.cr_gain = kUnity;
        output.gains.upper.cb_gain = kUnity;
        output.gains.lower.y_gain = kUnity;
        output.gains.lower.cr_gain = kUnity;
        output.gains.lower.cb_gain = kUnity;
    };
    const auto force_chroma_unity = [&output]() noexcept {
        output.gains.upper.cr_gain = kUnity;
        output.gains.upper.cb_gain = kUnity;
        output.gains.lower.cr_gain = kUnity;
        output.gains.lower.cb_gain = kUnity;
    };
    const auto clamp_pair = [](float& upper,
                               float& lower,
                               float minimum,
                               float maximum) noexcept {
        upper = std::clamp(upper, minimum, maximum);
        lower = std::clamp(lower, minimum, maximum);
    };
    const auto symmetric_targets = [](float upper,
                                      float lower,
                                      float minimum,
                                      float maximum) noexcept {
        const float midpoint = std::fma(
            std::fmin(upper, lower) + std::fmax(upper, lower),
            0.5F, kSymmetricEpsilon);
        return ChannelGainPair{
            std::clamp(midpoint / (upper + kSymmetricEpsilon),
                       minimum, maximum),
            std::clamp(midpoint / (lower + kSymmetricEpsilon),
                       minimum, maximum),
        };
    };
    const auto mix = [](float from, float to, float amount) noexcept {
        return std::fma(amount, to - from, from);
    };

    if (output.state == 0) {
        set_unity();
        return output;
    }

    const bool saturated_state = output.state == 4;
    GainBounds upper_y_bounds{0.94F, 1.05F};
    GainBounds lower_y_bounds{0.94F, 1.05F};
    float raw_upper_y = 0.0F;
    float raw_lower_y = 0.0F;
    float raw_upper_cr = 0.0F;
    float raw_lower_cr = 0.0F;
    float raw_upper_cb = 0.0F;
    float raw_lower_cb = 0.0F;

    if (!saturated_state) {
        output.gains = solveInitialExposureBlockGains(
            statistics, weights, analysis.mean_upper, analysis.mean_lower);
        raw_upper_y = statistics.mean_y[0] * kStatisticsScale;
        raw_lower_y = statistics.mean_y[3] * kStatisticsScale;
        raw_upper_cr = statistics.mean_cr[0] * kStatisticsScale;
        raw_lower_cr = statistics.mean_cr[3] * kStatisticsScale;
        raw_upper_cb = statistics.mean_cb[0] * kStatisticsScale;
        raw_lower_cb = statistics.mean_cb[3] * kStatisticsScale;
        upper_y_bounds = luminanceGainBounds(
            analysis.mean_upper);
        lower_y_bounds = luminanceGainBounds(
            analysis.mean_lower);

        if (output.state <= 2 &&
            analysis.histogram.cosine_similarity > 0.7F) {
            const float validity = std::clamp(
                1.0F - analysis.invalid_pair_fraction, 0.25F, 1.0F);
            const float amount = std::fmin(
                analysis.histogram.cosine_similarity * validity, 0.75F);
            // calcGains 对两个对称 Y 目标都使用上方视图的自适应边界，随后在
            // 亮度融合之后再分别应用各视图自身的边界。
            const ChannelGainPair y_target = symmetric_targets(
                raw_upper_y, raw_lower_y,
                upper_y_bounds.minimum, upper_y_bounds.maximum);
            const ChannelGainPair cr_target = symmetric_targets(
                raw_upper_cr, raw_lower_cr, 0.965F, 1.036F);
            const ChannelGainPair cb_target = symmetric_targets(
                raw_upper_cb, raw_lower_cb, 0.965F, 1.036F);
            output.gains.upper.y_gain = mix(
                output.gains.upper.y_gain, y_target.upper, amount);
            output.gains.lower.y_gain = mix(
                output.gains.lower.y_gain, y_target.lower, amount);
            output.gains.upper.cr_gain = mix(
                output.gains.upper.cr_gain, cr_target.upper, amount);
            output.gains.lower.cr_gain = mix(
                output.gains.lower.cr_gain, cr_target.lower, amount);
            output.gains.upper.cb_gain = mix(
                output.gains.upper.cb_gain, cb_target.upper, amount);
            output.gains.lower.cb_gain = mix(
                output.gains.lower.cb_gain, cb_target.lower, amount);
        }
    }

    const float mean_ratio = std::fmax(
        analysis.mean_upper / analysis.mean_lower,
        analysis.mean_lower / analysis.mean_upper);
    const float peak = analysis.histogram.peak_mass;
    const float spread = analysis.histogram.spread_mass;
    const float cosine = analysis.histogram.cosine_similarity;
    const bool use_histogram_heuristics =
        peak > 0.9F ||
        (spread < 0.15F && cosine > 0.7F && peak > 0.85F);

    if (use_histogram_heuristics) {
        const float peak_amount = std::clamp(
            (peak - 0.8F) / 0.2F, 0.0F, 1.0F);
        ChannelGainPair y_target;
        if (saturated_state) {
            const float target_mean = std::fma(
                std::fmin(analysis.mean_upper, analysis.mean_lower),
                0.6F,
                std::fmax(analysis.mean_upper, analysis.mean_lower) * 0.4F) +
                kMeanEpsilon;
            y_target.upper = std::clamp(
                target_mean / (analysis.mean_upper + kMeanEpsilon),
                0.75F, 1.5F);
            y_target.lower = std::clamp(
                target_mean / (analysis.mean_lower + kMeanEpsilon),
                0.75F, 1.5F);
            force_chroma_unity();
        } else {
            const float upper_lightness = std::fma(
                std::cbrt(raw_upper_y), 116.0F, -16.0F);
            const float lower_lightness = std::fma(
                std::cbrt(raw_lower_y), 116.0F, -16.0F);
            const float target_lightness = std::fma(
                std::fmin(upper_lightness, lower_lightness), 0.6F,
                std::fmax(upper_lightness, lower_lightness) * 0.4F);
            const float target_root =
                (target_lightness + 16.0F) / 116.0F;
            const float target_mean = std::clamp(
                (target_root * target_root) * target_root, 0.0F, 1.0F) +
                kMeanEpsilon;
            y_target.upper = std::clamp(
                target_mean / (raw_upper_y + kMeanEpsilon), 0.5F, 2.0F);
            y_target.lower = std::clamp(
                target_mean / (raw_lower_y + kMeanEpsilon), 0.5F, 2.0F);

            if (output.state == 1 && peak > 0.92F && cosine > 0.8F &&
                mean_ratio < 1.02F) {
                const ChannelGainPair cr_target =
                    symmetric_targets(raw_upper_cr, raw_lower_cr,
                                      0.965F, 1.036F);
                const ChannelGainPair cb_target =
                    symmetric_targets(raw_upper_cb, raw_lower_cb,
                                      0.965F, 1.036F);
                output.gains.upper.cr_gain = cr_target.upper;
                output.gains.lower.cr_gain = cr_target.lower;
                output.gains.upper.cb_gain = cb_target.upper;
                output.gains.lower.cb_gain = cb_target.lower;
            }
        }

        output.gains.upper.y_gain = mix(
            output.gains.upper.y_gain, y_target.upper, peak_amount);
        output.gains.lower.y_gain = mix(
            output.gains.lower.y_gain, y_target.lower, peak_amount);
        output.gains.upper.y_gain = std::clamp(
            output.gains.upper.y_gain,
            upper_y_bounds.minimum, upper_y_bounds.maximum);
        output.gains.lower.y_gain = std::clamp(
            output.gains.lower.y_gain,
            lower_y_bounds.minimum, lower_y_bounds.maximum);
    }

    if (mean_ratio > 1.5F) {
        const float attenuation = std::pow(
            std::clamp((mean_ratio - 3.5F) * -0.5F, 0.0F, 1.0F),
            1.5F);
        output.gains.upper.y_gain = std::fma(
            attenuation, output.gains.upper.y_gain - kUnity, kUnity);
        output.gains.lower.y_gain = std::fma(
            attenuation, output.gains.lower.y_gain - kUnity, kUnity);
        output.gains.upper.cr_gain = std::fma(
            attenuation, output.gains.upper.cr_gain - kUnity, kUnity);
        output.gains.lower.cr_gain = std::fma(
            attenuation, output.gains.lower.cr_gain - kUnity, kUnity);
        output.gains.upper.cb_gain = std::fma(
            attenuation, output.gains.upper.cb_gain - kUnity, kUnity);
        output.gains.lower.cb_gain = std::fma(
            attenuation, output.gains.lower.cb_gain - kUnity, kUnity);
        output.state = mean_ratio > 1.85F ? 4 : 3;
    }

    const auto finish_with_narrow_clamp = [&]() noexcept {
        if ((peak < 0.6F || spread > 0.35F) && cosine < 0.7F) {
            clamp_pair(output.gains.upper.y_gain,
                       output.gains.lower.y_gain, 0.97F, 1.025F);
            clamp_pair(output.gains.upper.cr_gain,
                       output.gains.lower.cr_gain, 0.985F, 1.015F);
            clamp_pair(output.gains.upper.cb_gain,
                       output.gains.lower.cb_gain, 0.985F, 1.015F);
        }
        if (output.state == 4) {
            force_chroma_unity();
        }
    };

    if (analysis.strong_overlap != 0) {
        finish_with_narrow_clamp();
        return output;
    }

    clamp_pair(output.gains.upper.y_gain,
               output.gains.lower.y_gain, 0.75F, 1.2F);
    clamp_pair(output.gains.upper.cr_gain,
               output.gains.lower.cr_gain, 0.975F, 1.025F);
    clamp_pair(output.gains.upper.cb_gain,
               output.gains.lower.cb_gain, 0.975F, 1.025F);

    const bool nearly_unity_y =
        std::fabs(output.gains.upper.y_gain - kUnity) < 0.01F ||
        std::fabs(output.gains.lower.y_gain - kUnity) < 0.01F;
    const bool preserve_nearly_uniform_scene =
        peak > 0.999F && cosine > 0.85F &&
        analysis.invalid_pair_fraction < 0.01F &&
        analysis.mean_overlap_ratio < 0.7F && nearly_unity_y;
    if (preserve_nearly_uniform_scene) {
        if (std::fabs(raw_upper_y - raw_lower_y) < 0.02F &&
            (std::fmin(raw_upper_y, raw_lower_y) +
             std::fmax(raw_upper_y, raw_lower_y)) * 0.5F > 0.5F) {
            output.gains.upper.y_gain = std::fma(
                output.gains.upper.y_gain, 0.35F, 0.65F);
            output.gains.lower.y_gain = std::fma(
                output.gains.lower.y_gain, 0.35F, 0.65F);
        }
        if (std::fabs(raw_upper_cr - raw_lower_cr) < 0.015F &&
            (std::fmin(raw_upper_cr, raw_lower_cr) +
             std::fmax(raw_upper_cr, raw_lower_cr)) * 0.5F > 0.3F) {
            output.gains.upper.cr_gain = std::fma(
                output.gains.upper.cr_gain, 0.35F, 0.65F);
            output.gains.lower.cr_gain = std::fma(
                output.gains.lower.cr_gain, 0.35F, 0.65F);
        }
        if (std::fabs(raw_upper_cb - raw_lower_cb) < 0.015F &&
            (std::fmin(raw_upper_cb, raw_lower_cb) +
             std::fmax(raw_upper_cb, raw_lower_cb)) * 0.5F > 0.6F) {
            output.gains.upper.cb_gain = std::fma(
                output.gains.upper.cb_gain, 0.35F, 0.65F);
            output.gains.lower.cb_gain = std::fma(
                output.gains.lower.cb_gain, 0.35F, 0.65F);
        }
        finish_with_narrow_clamp();
        return output;
    }

    if (peak < 0.7F && spread > 0.25F &&
        (std::fabs(output.gains.upper.y_gain - kUnity) > 0.01F ||
         std::fabs(output.gains.lower.y_gain - kUnity) > 0.01F)) {
        set_unity();
        output.state = 0;
    }
    if (output.state == 3 || output.state == 4) {
        force_chroma_unity();
    }
    finish_with_narrow_clamp();
    return output;
}

Status interpolateInvalidExposureGains(
    std::vector<ExposureBlockGains>& gains,
    ExposureBlockAnalysis& analysis) {
    constexpr float kFloatEpsilon = 9.999999747378752e-6F;
    constexpr double kDoubleEpsilon = 1.0e-5;
    const std::size_t count = gains.size();
    const std::size_t width = analysis.filtered_upper_curve.size();
    if (count < 3 || analysis.blocks.size() != count ||
        analysis.secondary_valid.size() != count ||
        analysis.layout.block_center_columns.size() != count ||
        width == 0 || analysis.filtered_lower_curve.size() != width) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            "DJI invalid-gain interpolation needs at least three consistent blocks and curves");
    }
    if (count > static_cast<std::size_t>(
                    std::numeric_limits<std::int32_t>::max()) ||
        width > static_cast<std::size_t>(
                    std::numeric_limits<std::int32_t>::max())) {
        return makeError(domain::contracts, ErrorCode::outOfBounds,
            "DJI invalid-gain interpolation dimensions exceed int32");
    }
    for (std::size_t index = 0; index < count; ++index) {
        const std::int32_t center =
            analysis.layout.block_center_columns[index];
        if (center < 0 || static_cast<std::size_t>(center) >= width) {
            return makeError(domain::contracts, ErrorCode::invalidArgument,
                "DJI invalid-gain interpolation block center is outside the analysis image");
        }
        const ExposureAnalyzedBlock& block = analysis.blocks[index];
        if (!std::isfinite(block.invalid_pair_fraction) ||
            !std::isfinite(gains[index].upper.y_gain) ||
            !std::isfinite(gains[index].lower.y_gain) ||
            !std::isfinite(gains[index].upper.mean_gray) ||
            !std::isfinite(gains[index].lower.mean_gray)) {
            return makeError(domain::contracts, ErrorCode::invalidArgument,
                "DJI invalid-gain interpolation input is non-finite");
        }
        for (std::size_t bin = 0; bin < 24; ++bin) {
            if (block.upper_histogram[bin] < 0 ||
                block.lower_histogram[bin] < 0) {
                return makeError(domain::contracts, ErrorCode::invalidArgument,
                    "DJI invalid-gain interpolation histogram is negative");
            }
        }
    }

    using NormalizedHistogram = std::array<float, 24>;
    std::vector<NormalizedHistogram> normalized_upper(count);
    std::vector<NormalizedHistogram> normalized_lower(count);
    const auto normalize = [](const std::array<std::int32_t, 24>& source,
                              NormalizedHistogram& destination) noexcept {
        float total = 0.0F;
        for (const std::int32_t value : source) {
            total += static_cast<float>(value);
        }
        if (std::fabs(static_cast<double>(total)) <= kDoubleEpsilon) {
            return;
        }
        for (std::size_t bin = 0; bin < 24; ++bin) {
            destination[bin] =
                static_cast<float>(source[bin]) / total;
        }
    };
    for (std::size_t index = 0; index < count; ++index) {
        normalize(analysis.blocks[index].upper_histogram,
                  normalized_upper[index]);
        normalize(analysis.blocks[index].lower_histogram,
                  normalized_lower[index]);
    }

    const auto compatibility = [](const NormalizedHistogram& current,
                                  const NormalizedHistogram& anchor) noexcept {
        float dot = 0.0F;
        float current_square = kFloatEpsilon;
        float anchor_square = kFloatEpsilon;
        for (std::size_t bin = 0; bin < 24; ++bin) {
            dot = std::fma(current[bin], anchor[bin], dot);
            current_square = std::fma(
                current[bin], current[bin], current_square);
            anchor_square = std::fma(
                anchor[bin], anchor[bin], anchor_square);
        }
        const float current_norm = std::sqrt(current_square);
        float similarity = kFloatEpsilon;
        if (current_norm >= 0.0001F) {
            const float anchor_norm = std::sqrt(anchor_square);
            if (anchor_norm >= 0.0001F) {
                similarity = static_cast<float>(
                    static_cast<double>(
                        dot / (current_norm * anchor_norm)) +
                    kDoubleEpsilon);
            }
        }

        const auto peak = [](const NormalizedHistogram& histogram) noexcept {
            std::pair<float, std::int32_t> output{0.0F, 0};
            float middle = histogram[1];
            for (std::int32_t first = 0; first < 22; ++first) {
                const std::size_t index =
                    static_cast<std::size_t>(first);
                const float sum =
                    (middle + histogram[index]) + histogram[index + 2];
                if (static_cast<double>(sum - output.first) >
                    kDoubleEpsilon) {
                    output.first = sum;
                    output.second = first + 1;
                }
                middle = histogram[index + 2];
            }
            return output;
        };
        if (similarity < 0.9F) {
            const auto current_peak = peak(current);
            const auto anchor_peak = peak(anchor);
            const float raw_distance =
                std::fabs(static_cast<float>(
                    current_peak.second - anchor_peak.second)) - 1.0F;
            const float distance = raw_distance > 6.0F
                ? 6.0F : raw_distance;
            const float distance_amount = raw_distance < 0.0F
                ? 6.0F : 6.0F - distance;
            float aligned =
                std::min(current_peak.first, anchor_peak.first) *
                distance_amount / 6.0F;
            aligned = std::min(aligned, 1.0F);
            aligned = std::max(aligned, 0.0F);
            similarity = std::max(similarity, aligned);
        }
        return similarity;
    };
    const auto anchor_amount = [&](const NormalizedHistogram& current,
                                   const NormalizedHistogram& anchor) noexcept {
        const float with_epsilon = static_cast<float>(
            static_cast<double>(compatibility(current, anchor)) +
            kDoubleEpsilon);
        return std::max(with_epsilon, 0.75F);
    };

    const std::int32_t signed_count = static_cast<std::int32_t>(count);
    const std::int32_t signed_width = static_cast<std::int32_t>(width);
    const auto is_anchor = [&](std::int32_t index) noexcept {
        const std::size_t unsigned_index =
            static_cast<std::size_t>(index);
        return analysis.blocks[unsigned_index].state == 1 &&
               analysis.secondary_valid[unsigned_index] != 0;
    };
    for (std::int32_t current = 0;
         current < signed_count; ++current) {
        const std::size_t current_index =
            static_cast<std::size_t>(current);
        const std::int32_t state =
            analysis.blocks[current_index].state;
        if (state == 1) {
            continue;
        }

        std::int32_t left = current;
        std::int32_t right = current;
        for (std::int32_t remaining = signed_count;
             remaining != 0; --remaining) {
            if (!is_anchor(left)) {
                left = (left + signed_count - 1) % signed_count;
            }
            if (!is_anchor(right)) {
                right = (right + signed_count + 1) % signed_count;
            }
        }

        float spatial_amount = 0.5F;
        float upper_left_amount = 1.0F;
        float upper_right_amount = 1.0F;
        float lower_left_amount = 1.0F;
        float lower_right_amount = 1.0F;
        float target_upper = 1.0F;
        float target_lower = 1.0F;
        if (left != current && right != current) {
            const std::int32_t current_center =
                analysis.layout.block_center_columns[current_index];
            std::int32_t left_distance =
                current_center -
                analysis.layout.block_center_columns[
                    static_cast<std::size_t>(left)];
            if (left_distance < 0) {
                left_distance += signed_width;
            }
            std::int32_t right_distance =
                analysis.layout.block_center_columns[
                    static_cast<std::size_t>(right)] - current_center;
            if (right_distance < 0) {
                right_distance += signed_width;
            }
            spatial_amount =
                static_cast<float>(right_distance + 1) /
                (static_cast<float>(
                     left_distance + right_distance + 2) +
                 9.999999974752427e-7F);

            upper_left_amount = anchor_amount(
                normalized_upper[current_index],
                normalized_upper[static_cast<std::size_t>(left)]);
            upper_right_amount = anchor_amount(
                normalized_upper[current_index],
                normalized_upper[static_cast<std::size_t>(right)]);
            lower_left_amount = anchor_amount(
                normalized_lower[current_index],
                normalized_lower[static_cast<std::size_t>(left)]);
            lower_right_amount = anchor_amount(
                normalized_lower[current_index],
                normalized_lower[static_cast<std::size_t>(right)]);

            const float attenuated_upper_left = std::fma(
                upper_left_amount,
                gains[static_cast<std::size_t>(left)].upper.y_gain - 1.0F,
                1.0F);
            const float attenuated_upper_right = std::fma(
                upper_right_amount,
                gains[static_cast<std::size_t>(right)].upper.y_gain - 1.0F,
                1.0F);
            target_upper = std::fma(
                spatial_amount,
                attenuated_upper_left - attenuated_upper_right,
                attenuated_upper_right);

            const float attenuated_lower_left = std::fma(
                lower_left_amount,
                gains[static_cast<std::size_t>(left)].lower.y_gain - 1.0F,
                1.0F);
            const float attenuated_lower_right = std::fma(
                lower_right_amount,
                gains[static_cast<std::size_t>(right)].lower.y_gain - 1.0F,
                1.0F);
            target_lower = std::fma(
                spatial_amount,
                attenuated_lower_left - attenuated_lower_right,
                attenuated_lower_right);
        }

        const auto apply_state = [state](float current_gain,
                                         float target) noexcept {
            switch (state) {
                case 0:
                    return target;
                case 2:
                    return std::fma(
                        current_gain - target, 0.45F, target);
                case 3:
                    return std::fma(
                        current_gain - target, 0.85F, target);
                case 4:
                    return std::fma(
                        current_gain - target, 0.75F, target);
                default:
                    return current_gain;
            }
        };
        gains[current_index].upper.y_gain = apply_state(
            gains[current_index].upper.y_gain, target_upper);
        gains[current_index].lower.y_gain = apply_state(
            gains[current_index].lower.y_gain, target_lower);

        if (analysis.blocks[current_index].invalid_pair_fraction > 0.8F) {
            const float current_upper = gains[current_index].upper.mean_gray;
            const float upper_left = std::fma(
                upper_left_amount,
                gains[static_cast<std::size_t>(left)].upper.mean_gray -
                    current_upper,
                current_upper);
            const float upper_right = std::fma(
                upper_right_amount,
                gains[static_cast<std::size_t>(right)].upper.mean_gray -
                    current_upper,
                current_upper);
            const float updated_upper = std::fma(
                spatial_amount, upper_left - upper_right, upper_right);
            gains[current_index].upper.mean_gray = updated_upper;

            // Studio 从上方视图的均值缓冲区读取两个下方视图锚点样本，并减去
            // 刚更新的上方均值。这里精确保留该实测的跨缓冲区行为。
            const float current_lower = gains[current_index].lower.mean_gray;
            const float lower_left = std::fma(
                lower_left_amount,
                gains[static_cast<std::size_t>(left)].upper.mean_gray -
                    updated_upper,
                current_lower);
            const float lower_right = std::fma(
                lower_right_amount,
                gains[static_cast<std::size_t>(right)].upper.mean_gray -
                    updated_upper,
                current_lower);
            gains[current_index].lower.mean_gray = std::fma(
                spatial_amount, lower_left - lower_right, lower_right);
        }
    }

    gains.front().upper.y_gain = std::fma(
        gains[1].upper.y_gain, 0.65F,
        gains[count - 2].upper.y_gain * 0.35F);
    gains.front().lower.y_gain = std::fma(
        gains[1].lower.y_gain, 0.65F,
        gains[count - 2].lower.y_gain * 0.35F);
    gains.back().upper.y_gain = std::fma(
        gains[1].upper.y_gain, 0.35F,
        gains[count - 2].upper.y_gain * 0.65F);
    gains.back().lower.y_gain = std::fma(
        gains[1].lower.y_gain, 0.35F,
        gains[count - 2].lower.y_gain * 0.65F);

    for (std::size_t index = 0; index < count; ++index) {
        analysis.blocks[index].mean_upper =
            gains[index].upper.mean_gray;
        analysis.blocks[index].mean_lower =
            gains[index].lower.mean_gray;
    }
    return success();
}

Status deleteExposureGainOutliers(
    std::vector<ExposureBlockGains>& gains,
    const ExposureBlockAnalysis& analysis) {
    const std::size_t count = gains.size();
    if (count < 7 || analysis.blocks.size() != count) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            "DJI exposure outlier rejection needs at least seven analyzed gains");
    }
    if (count > static_cast<std::size_t>(
                    std::numeric_limits<std::int32_t>::max())) {
        return makeError(domain::contracts, ErrorCode::outOfBounds,
            "DJI exposure outlier block count exceeds int32");
    }
    for (const ExposureBlockGains& block : gains) {
        const std::array<float, 6> values{{
            block.upper.y_gain, block.upper.cr_gain,
            block.upper.cb_gain, block.lower.y_gain,
            block.lower.cr_gain, block.lower.cb_gain}};
        for (const float value : values) {
            if (!std::isfinite(value)) {
                return makeError(domain::contracts, ErrorCode::invalidArgument,
                    "DJI exposure outlier gain is non-finite");
            }
        }
    }

    const std::vector<ExposureBlockGains> source = gains;
    const std::int32_t signed_count = static_cast<std::int32_t>(count);
    struct PairStatistics {
        float upper_mean = 0.0F;
        float lower_mean = 0.0F;
        float upper_deviation = 0.0F;
        float lower_deviation = 0.0F;
    };
    const auto statistics = [&](std::int32_t current,
                                std::int32_t radius,
                                float ExposureGain::*channel) noexcept {
        PairStatistics output;
        const auto wrapped = [&](std::int32_t raw) noexcept {
            return static_cast<std::size_t>(
                (raw + signed_count) % signed_count);
        };
        for (std::int32_t raw = current - 1;
             raw >= current - radius; --raw) {
            const std::size_t index = wrapped(raw);
            output.upper_mean += source[index].upper.*channel;
            output.lower_mean += source[index].lower.*channel;
        }
        for (std::int32_t raw = current + 1;
             raw <= current + radius; ++raw) {
            const std::size_t index = wrapped(raw);
            output.upper_mean += source[index].upper.*channel;
            output.lower_mean += source[index].lower.*channel;
        }
        const float denominator = std::fma(
            static_cast<float>(radius), 2.0F,
            9.999999747378752e-5F);
        output.upper_mean /= denominator;
        output.lower_mean /= denominator;
        float upper_variance = 0.0F;
        float lower_variance = 0.0F;
        for (std::int32_t raw = current - 1;
             raw >= current - radius; --raw) {
            const std::size_t index = wrapped(raw);
            float difference =
                source[index].upper.*channel - output.upper_mean;
            difference *= difference;
            upper_variance += difference;
            difference =
                source[index].lower.*channel - output.lower_mean;
            difference *= difference;
            lower_variance += difference;
        }
        for (std::int32_t raw = current + 1;
             raw <= current + radius; ++raw) {
            const std::size_t index = wrapped(raw);
            float difference =
                source[index].upper.*channel - output.upper_mean;
            difference *= difference;
            upper_variance += difference;
            difference =
                source[index].lower.*channel - output.lower_mean;
            difference *= difference;
            lower_variance += difference;
        }
        output.upper_deviation = std::sqrt(
            upper_variance / denominator);
        output.lower_deviation = std::sqrt(
            lower_variance / denominator);
        return output;
    };

    const auto select_outlier_bound = [](float value,
                                         float mean,
                                         float deviation,
                                         float amount,
                                         float& target) noexcept {
        const float high = std::fma(amount, deviation, mean);
        const float distance = std::fabs(value - 1.0F);
        if (value > high &&
            distance > std::fabs(high - 1.0F)) {
            target = high;
            return true;
        }
        const float low = std::fma(-amount, deviation, mean);
        if (value < low &&
            distance > std::fabs(low - 1.0F)) {
            target = low;
            return true;
        }
        return false;
    };
    const auto update = [](float& value,
                           float target,
                           float amount) noexcept {
        value = std::fma(amount, target - value, value);
    };

    for (std::int32_t signed_index = 0;
         signed_index < signed_count; ++signed_index) {
        const std::size_t index =
            static_cast<std::size_t>(signed_index);
        if (analysis.blocks[index].state == 0) {
            continue;
        }
        const bool strong = analysis.blocks[index].strong_overlap != 0;
        const std::int32_t radius = strong ? 4 : 6;
        const float correction = strong
            ? 0.8999999761581421F
            : 0.9800000190734863F;

        PairStatistics pair = statistics(
            signed_index, radius, &ExposureGain::y_gain);
        const float upper_scale =
            pair.upper_deviation + 0.019999999552965164F;
        const float lower_scale =
            pair.lower_deviation + 0.019999999552965164F;
        float adaptive_amount = std::fmax(upper_scale, lower_scale);
        adaptive_amount = std::fmax(
            adaptive_amount, 0.02500000037252903F);
        adaptive_amount += -0.05000000074505806F;
        adaptive_amount /= 0.10000000894069672F;
        const float capped = adaptive_amount > 1.0F
            ? 1.0F : adaptive_amount;
        adaptive_amount = adaptive_amount < 0.5F
            ? 0.5F : 1.0F - capped;

        float target = 0.0F;
        if (select_outlier_bound(
                source[index].upper.y_gain,
                pair.upper_mean, upper_scale,
                adaptive_amount, target)) {
            update(gains[index].upper.y_gain, target, correction);
        }
        if (select_outlier_bound(
                source[index].lower.y_gain,
                pair.lower_mean, lower_scale,
                adaptive_amount, target)) {
            update(gains[index].lower.y_gain, target, correction);
        }

        const auto reject_chroma = [&](float ExposureGain::*channel) {
            const PairStatistics chroma = statistics(
                signed_index, radius, channel);
            const float upper_chroma_scale =
                chroma.upper_deviation + 0.019999999552965164F;
            float chroma_target = 0.0F;
            if (select_outlier_bound(
                    source[index].upper.*channel,
                    chroma.upper_mean, upper_chroma_scale,
                    0.5F, chroma_target)) {
                chroma_target = std::fma(
                    1.0F - chroma_target,
                    0.6499999761581421F, chroma_target);
                update(gains[index].upper.*channel,
                       chroma_target, correction);
            }
            const float lower_chroma_scale =
                chroma.lower_deviation + 0.019999999552965164F;
            if (select_outlier_bound(
                    source[index].lower.*channel,
                    chroma.lower_mean, lower_chroma_scale,
                    0.5F, chroma_target)) {
                chroma_target = std::fma(
                    1.0F - chroma_target,
                    0.6499999761581421F, chroma_target);
                update(gains[index].lower.*channel,
                       chroma_target, correction);
            }
        };
        reject_chroma(&ExposureGain::cr_gain);
        reject_chroma(&ExposureGain::cb_gain);
    }
    return success();
}

Status smoothExposureTemporalGains(
    std::vector<ExposureBlockGains>& gains,
    const ExposureBlockAnalysis& analysis,
    const ExposureTemporalState& temporal_state) {
    if (!temporal_state.initialized) {
        return success();
    }
    constexpr float kFloatEpsilon = 9.999999747378752e-6F;
    constexpr double kDoubleEpsilon = 1.0e-5;
    using NormalizedHistogram = std::array<float, 24>;
    const std::size_t count = gains.size();
    if (count < 3 || analysis.blocks.size() != count ||
        temporal_state.previous_gains.size() != count ||
        temporal_state.filtered_upper_histograms.size() != count ||
        temporal_state.filtered_lower_histograms.size() != count ||
        temporal_state.previous_block_states.size() != count) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            "DJI temporal exposure smoothing needs consistent current and previous blocks");
    }
    if (count > static_cast<std::size_t>(
                    std::numeric_limits<std::int32_t>::max())) {
        return makeError(domain::contracts, ErrorCode::outOfBounds,
            "DJI temporal exposure block count exceeds int32");
    }

    const auto finite_gain = [](const ExposureBlockGains& block) noexcept {
        return std::isfinite(block.upper.y_gain) &&
               std::isfinite(block.upper.cr_gain) &&
               std::isfinite(block.upper.cb_gain) &&
               std::isfinite(block.lower.y_gain) &&
               std::isfinite(block.lower.cr_gain) &&
               std::isfinite(block.lower.cb_gain);
    };
    for (std::size_t index = 0; index < count; ++index) {
        if (!finite_gain(gains[index]) ||
            !finite_gain(temporal_state.previous_gains[index]) ||
            !std::isfinite(
                analysis.blocks[index].histogram.peak_mass)) {
            return makeError(domain::contracts, ErrorCode::invalidArgument,
                "DJI temporal exposure input is non-finite");
        }
        for (std::size_t bin = 0; bin < 24; ++bin) {
            if (analysis.blocks[index].upper_histogram[bin] < 0 ||
                analysis.blocks[index].lower_histogram[bin] < 0 ||
                !std::isfinite(
                    temporal_state.filtered_upper_histograms[index][bin]) ||
                !std::isfinite(
                    temporal_state.filtered_lower_histograms[index][bin])) {
                return makeError(domain::contracts, ErrorCode::invalidArgument,
                    "DJI temporal exposure histogram is invalid");
            }
        }
    }

    const auto normalize = [](const std::array<std::int32_t, 24>& source) {
        NormalizedHistogram destination{};
        float total = 0.0F;
        for (const std::int32_t value : source) {
            total += static_cast<float>(value);
        }
        if (std::fabs(static_cast<double>(total)) <= kDoubleEpsilon) {
            return destination;
        }
        for (std::size_t bin = 0; bin < 24; ++bin) {
            destination[bin] =
                static_cast<float>(source[bin]) / total;
        }
        return destination;
    };
    std::vector<NormalizedHistogram> current_upper(count);
    std::vector<NormalizedHistogram> current_lower(count);
    for (std::size_t index = 0; index < count; ++index) {
        current_upper[index] = normalize(
            analysis.blocks[index].upper_histogram);
        current_lower[index] = normalize(
            analysis.blocks[index].lower_histogram);
    }

    const auto compatibility = [](const NormalizedHistogram& current,
                                  const NormalizedHistogram& previous) noexcept {
        float dot = 0.0F;
        float current_square = kFloatEpsilon;
        float previous_square = kFloatEpsilon;
        for (std::size_t bin = 0; bin < 24; ++bin) {
            dot = std::fma(current[bin], previous[bin], dot);
            current_square = std::fma(
                current[bin], current[bin], current_square);
            previous_square = std::fma(
                previous[bin], previous[bin], previous_square);
        }
        const float current_norm = std::sqrt(current_square);
        float similarity = kFloatEpsilon;
        if (current_norm >= 0.0001F) {
            const float previous_norm = std::sqrt(previous_square);
            if (previous_norm >= 0.0001F) {
                similarity = static_cast<float>(
                    static_cast<double>(
                        dot / (current_norm * previous_norm)) +
                    kDoubleEpsilon);
            }
        }

        const auto peak = [](const NormalizedHistogram& histogram) noexcept {
            std::pair<float, std::int32_t> output{0.0F, 0};
            float middle = histogram[1];
            for (std::int32_t first = 0; first < 22; ++first) {
                const std::size_t index =
                    static_cast<std::size_t>(first);
                const float sum =
                    (middle + histogram[index]) + histogram[index + 2];
                if (static_cast<double>(sum - output.first) >
                    kDoubleEpsilon) {
                    output.first = sum;
                    output.second = first + 1;
                }
                middle = histogram[index + 2];
            }
            return output;
        };
        if (similarity < 0.9F) {
            const auto current_peak = peak(current);
            const auto previous_peak = peak(previous);
            const float raw_distance =
                std::fabs(static_cast<float>(
                    current_peak.second - previous_peak.second)) - 1.0F;
            const float distance = raw_distance > 6.0F
                ? 6.0F : raw_distance;
            const float distance_amount = raw_distance < 0.0F
                ? 6.0F : 6.0F - distance;
            float aligned =
                std::min(current_peak.first, previous_peak.first) *
                distance_amount / 6.0F;
            aligned = std::min(aligned, 1.0F);
            aligned = std::max(aligned, 0.0F);
            similarity = std::max(similarity, aligned);
        }
        return similarity;
    };

    const std::int32_t signed_count = static_cast<std::int32_t>(count);
    const auto blend = [](float& current,
                          float previous,
                          float amount) noexcept {
        current = std::fma(amount, previous - current, current);
    };
    for (std::int32_t current = 0;
         current < signed_count; ++current) {
        const std::size_t current_index =
            static_cast<std::size_t>(current);
        std::int32_t selected = current;
        float best_upper = 0.0F;
        float best_lower = 0.0F;
        // arm64 循环的上界不包含端点：它会计算前一个和同索引的历史块，
        // 但不计算偏移 +1。
        for (std::int32_t offset = -1; offset <= 0; ++offset) {
            const std::int32_t candidate =
                (current + offset + signed_count) % signed_count;
            const std::size_t candidate_index =
                static_cast<std::size_t>(candidate);
            const float upper_similarity = compatibility(
                current_upper[current_index],
                temporal_state.filtered_upper_histograms[candidate_index]);
            const float lower_similarity = compatibility(
                current_lower[current_index],
                temporal_state.filtered_lower_histograms[candidate_index]);
            if (best_upper + best_lower <
                upper_similarity + lower_similarity) {
                selected = candidate;
                best_upper = upper_similarity;
                best_lower = lower_similarity;
            }
        }

        if (best_upper < 0.5F || best_lower < 0.5F) {
            blend(gains[current_index].upper.y_gain,
                  temporal_state.previous_gains[current_index]
                      .upper.y_gain,
                  0.5F);
            blend(gains[current_index].lower.y_gain,
                  temporal_state.previous_gains[current_index]
                      .lower.y_gain,
                  0.5F);
            continue;
        }

        const std::size_t selected_index =
            static_cast<std::size_t>(selected);
        const float maximum_similarity =
            std::fmax(best_upper, best_lower);
        const float minimum_y_amount =
            analysis.blocks[current_index].strong_overlap == 0
                ? 0.5F : 0.20000000298023224F;
        float y_amount = std::fmax(
            maximum_similarity * 0.699999988079071F,
            minimum_y_amount);

        const std::size_t previous_index = static_cast<std::size_t>(
            (selected + signed_count - 1) % signed_count);
        const std::size_t next_index = static_cast<std::size_t>(
            (selected + signed_count + 1) % signed_count);
        const auto below_peak_threshold = [&](std::size_t index) noexcept {
            return analysis.blocks[index].histogram.peak_mass <
                   0.800000011920929F;
        };
        const bool peak_transition =
            below_peak_threshold(selected_index) !=
                below_peak_threshold(previous_index) ||
            below_peak_threshold(selected_index) !=
                below_peak_threshold(next_index);
        float chroma_amount = 0.0F;
        if (peak_transition) {
            y_amount = std::fmin(
                y_amount, 0.699999988079071F);
        } else {
            chroma_amount = std::fmin(
                maximum_similarity * 0.4000000059604645F,
                0.3499999940395355F);
        }

        const ExposureBlockGains& previous =
            temporal_state.previous_gains[selected_index];
        blend(gains[current_index].upper.y_gain,
              previous.upper.y_gain, y_amount);
        blend(gains[current_index].lower.y_gain,
              previous.lower.y_gain, y_amount);
        blend(gains[current_index].upper.cr_gain,
              previous.upper.cr_gain, chroma_amount);
        blend(gains[current_index].lower.cr_gain,
              previous.lower.cr_gain, chroma_amount);
        blend(gains[current_index].upper.cb_gain,
              previous.upper.cb_gain, chroma_amount);
        blend(gains[current_index].lower.cb_gain,
              previous.lower.cb_gain, chroma_amount);
    }
    return success();
}

Status refreshExposureTemporalState(
    ExposureTemporalState& temporal_state,
    const std::vector<ExposureBlockGains>& gains,
    const ExposureBlockAnalysis& analysis) {
    using NormalizedHistogram = std::array<float, 24>;
    constexpr double kDoubleEpsilon = 1.0e-5;
    const std::size_t count = gains.size();
    if (count == 0 || analysis.blocks.size() != count) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            "DJI temporal refresh needs matching nonempty gains and analysis");
    }
    if (temporal_state.initialized &&
        (temporal_state.previous_gains.size() != count ||
         temporal_state.filtered_upper_histograms.size() != count ||
         temporal_state.filtered_lower_histograms.size() != count ||
         temporal_state.previous_block_states.size() != count)) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            "DJI temporal refresh block count changed without resetting state");
    }
    const auto normalize = [](const std::array<std::int32_t, 24>& source,
                              NormalizedHistogram& destination) {
        float total = 0.0F;
        for (const std::int32_t value : source) {
            if (value < 0) {
                return false;
            }
            total += static_cast<float>(value);
        }
        destination.fill(0.0F);
        if (std::fabs(static_cast<double>(total)) <= kDoubleEpsilon) {
            return true;
        }
        for (std::size_t bin = 0; bin < 24; ++bin) {
            destination[bin] =
                static_cast<float>(source[bin]) / total;
        }
        return true;
    };
    std::vector<NormalizedHistogram> current_upper(count);
    std::vector<NormalizedHistogram> current_lower(count);
    for (std::size_t index = 0; index < count; ++index) {
        if (!normalize(analysis.blocks[index].upper_histogram,
                       current_upper[index]) ||
            !normalize(analysis.blocks[index].lower_histogram,
                       current_lower[index])) {
            return makeError(domain::contracts, ErrorCode::invalidArgument,
                "DJI temporal refresh histogram is negative");
        }
    }

    if (!temporal_state.initialized) {
        temporal_state.filtered_upper_histograms = current_upper;
        temporal_state.filtered_lower_histograms = current_lower;
    } else {
        const auto refresh_histogram = [](NormalizedHistogram& previous,
                                          const NormalizedHistogram& current) {
            for (std::size_t bin = 0; bin < 24; ++bin) {
                const float difference = previous[bin] - current[bin];
                previous[bin] = static_cast<float>(std::fma(
                    static_cast<double>(difference), 0.75,
                    static_cast<double>(current[bin])));
            }
        };
        for (std::size_t index = 0; index < count; ++index) {
            refresh_histogram(
                temporal_state.filtered_upper_histograms[index],
                current_upper[index]);
            refresh_histogram(
                temporal_state.filtered_lower_histograms[index],
                current_lower[index]);
        }
    }
    temporal_state.previous_gains = gains;
    temporal_state.previous_block_states.resize(count);
    for (std::size_t index = 0; index < count; ++index) {
        temporal_state.previous_block_states[index] =
            analysis.blocks[index].state;
    }
    temporal_state.initialized = true;
    return success();
}

Status smoothExposureBlockYChannel(
    std::vector<ExposureBlockGains>& gains,
    const std::vector<std::int32_t>& boundary_segment) {
    const std::size_t count = gains.size();
    if (count < 3 || boundary_segment.size() != count) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            "DJI block Y smoothing needs at least three gains and one segment per block");
    }
    if (count > static_cast<std::size_t>(
                    std::numeric_limits<std::int32_t>::max())) {
        return makeError(domain::contracts, ErrorCode::outOfBounds,
                             "DJI exposure block count exceeds int32");
    }

    std::vector<float> forward_upper(count);
    std::vector<float> forward_lower(count);
    std::vector<float> backward_upper(count);
    std::vector<float> backward_lower(count);
    std::vector<float> forward_upper_mean(count);
    std::vector<float> forward_lower_mean(count);
    std::vector<float> backward_upper_mean(count);
    std::vector<float> backward_lower_mean(count);
    for (std::size_t index = 0; index < count; ++index) {
        forward_upper[index] = backward_upper[index] =
            gains[index].upper.y_gain;
        forward_lower[index] = backward_lower[index] =
            gains[index].lower.y_gain;
        forward_upper_mean[index] = backward_upper_mean[index] =
            gains[index].upper.mean_gray;
        forward_lower_mean[index] = backward_lower_mean[index] =
            gains[index].lower.mean_gray;
    }

    const auto channel_amount = [](float current_mean,
                                   float adjacent_mean,
                                   bool same_segment) noexcept {
        const float ratio =
            std::fmin(current_mean, adjacent_mean) /
            (std::fmax(current_mean, adjacent_mean) + 0.0001F);
        const float scene_amount = std::clamp(
            std::fma(ratio, 0.2F, (1.0F - ratio) * 0.9F),
            0.5F, 1.0F);
        return (same_segment ? 0.75F : 0.85F) * scene_amount;
    };
    const auto blend_at = [&](std::vector<float>& upper,
                              std::vector<float>& lower,
                              std::vector<float>& upper_mean,
                              std::vector<float>& lower_mean,
                              std::size_t current,
                              std::size_t adjacent) noexcept {
        const bool same_segment =
            boundary_segment[current] == boundary_segment[adjacent];
        const float upper_amount = channel_amount(
            gains[current].upper.mean_gray,
            gains[adjacent].upper.mean_gray,
            same_segment);
        const float lower_amount = channel_amount(
            gains[current].lower.mean_gray,
            gains[adjacent].lower.mean_gray,
            same_segment);
        upper[current] = std::fma(
            upper_amount, upper[adjacent] - upper[current], upper[current]);
        lower[current] = std::fma(
            lower_amount, lower[adjacent] - lower[current], lower[current]);
        upper_mean[current] = std::fma(
            upper_amount,
            upper_mean[adjacent] - upper_mean[current],
            upper_mean[current]);
        lower_mean[current] = std::fma(
            lower_amount,
            lower_mean[adjacent] - lower_mean[current],
            lower_mean[current]);
    };

    const std::int32_t signed_count = static_cast<std::int32_t>(count);
    // Studio 刻意在每趟遍历的两端都访问环绕块：正向顺序为
    // n-1,0,...,n-1，反向顺序为 1,0,n-1,...,1,0。
    for (std::int32_t step = -1; step < signed_count; ++step) {
        const std::int32_t wrapped = (signed_count + step) % signed_count;
        const std::size_t current = static_cast<std::size_t>(wrapped);
        const std::size_t previous = current == 0 ? count - 1 : current - 1;
        blend_at(forward_upper, forward_lower,
                 forward_upper_mean, forward_lower_mean,
                 current, previous);
    }
    std::int32_t raw_index = signed_count * 2 + 1;
    for (std::int32_t remaining = signed_count + 2;
         remaining != 0; --remaining, --raw_index) {
        const std::size_t current = static_cast<std::size_t>(
            raw_index % signed_count);
        const std::size_t next = current + 1 == count ? 0 : current + 1;
        blend_at(backward_upper, backward_lower,
                 backward_upper_mean, backward_lower_mean,
                 current, next);
    }

    for (std::size_t index = 0; index < count; ++index) {
        gains[index].upper.y_gain =
            (forward_upper[index] + backward_upper[index]) * 0.5F;
        gains[index].lower.y_gain =
            (forward_lower[index] + backward_lower[index]) * 0.5F;
        gains[index].upper.mean_gray =
            (forward_upper_mean[index] + backward_upper_mean[index]) * 0.5F;
        gains[index].lower.mean_gray =
            (forward_lower_mean[index] + backward_lower_mean[index]) * 0.5F;
    }

    const float upper_near = gains[1].upper.y_gain;
    const float upper_far = gains[count - 2].upper.y_gain;
    const float lower_near = gains[1].lower.y_gain;
    const float lower_far = gains[count - 2].lower.y_gain;
    gains.front().upper.y_gain =
        std::fma(upper_near, 0.65F, upper_far * 0.35F);
    gains.front().lower.y_gain =
        std::fma(lower_near, 0.65F, lower_far * 0.35F);
    gains.back().upper.y_gain =
        std::fma(upper_near, 0.35F, upper_far * 0.65F);
    gains.back().lower.y_gain =
        std::fma(lower_near, 0.35F, lower_far * 0.65F);

    const float upper_mean_near = gains[1].upper.mean_gray;
    const float upper_mean_far = gains[count - 2].upper.mean_gray;
    const float lower_mean_near = gains[1].lower.mean_gray;
    const float lower_mean_far = gains[count - 2].lower.mean_gray;
    gains.front().upper.mean_gray =
        (gains.front().upper.mean_gray +
         std::fma(upper_mean_near, 0.65F,
                  upper_mean_far * 0.35F)) * 0.5F;
    gains.front().lower.mean_gray =
        (gains.front().lower.mean_gray +
         std::fma(lower_mean_near, 0.65F,
                  lower_mean_far * 0.35F)) * 0.5F;
    gains.back().upper.mean_gray =
        (gains.back().upper.mean_gray +
         std::fma(upper_mean_near, 0.35F,
                  upper_mean_far * 0.65F)) * 0.5F;
    gains.back().lower.mean_gray =
        (gains.back().lower.mean_gray +
         std::fma(lower_mean_near, 0.35F,
                  lower_mean_far * 0.65F)) * 0.5F;

    gains.front().upper.cr_gain = 1.0F;
    gains.front().upper.cb_gain = 1.0F;
    gains.front().lower.cr_gain = 1.0F;
    gains.front().lower.cb_gain = 1.0F;
    gains.back().upper.cr_gain = 1.0F;
    gains.back().upper.cb_gain = 1.0F;
    gains.back().lower.cr_gain = 1.0F;
    gains.back().lower.cb_gain = 1.0F;
    return success();
}

Result<ExposureGainField> extendExposureBlockGains(
    const std::vector<ExposureBlockGains>& gains,
    const std::vector<std::int32_t>& block_end_columns,
    const std::vector<float>& filtered_upper_curve,
    const std::vector<float>& filtered_lower_curve,
    std::size_t output_width) {
    const std::size_t width = filtered_upper_curve.size();
    if (gains.empty() || gains.size() != block_end_columns.size() ||
        width == 0 || filtered_lower_curve.size() != width ||
        output_width == 0) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            "DJI gain extension needs matching blocks, curves, and a nonzero output width");
    }
    if (width > static_cast<std::size_t>(
                    std::numeric_limits<std::int32_t>::max()) ||
        output_width > static_cast<std::size_t>(
                           std::numeric_limits<std::int32_t>::max())) {
        return makeError(domain::contracts, ErrorCode::outOfBounds,
                             "DJI gain-extension width exceeds int32");
    }
    std::int32_t previous_end = 0;
    for (const std::int32_t end : block_end_columns) {
        if (end <= previous_end || end < 0 ||
            static_cast<std::size_t>(end) > width) {
            return makeError(domain::contracts, ErrorCode::invalidArgument,
                "DJI gain-extension block ends must increase within the curve");
        }
        previous_end = end;
    }
    if (static_cast<std::size_t>(previous_end) != width) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            "DJI gain-extension final block end must equal the curve width");
    }
    for (const float value : filtered_upper_curve) {
        if (!std::isfinite(value)) {
            return makeError(domain::contracts, ErrorCode::invalidArgument,
                                 "DJI upper exposure curve contains a non-finite value");
        }
    }
    for (const float value : filtered_lower_curve) {
        if (!std::isfinite(value)) {
            return makeError(domain::contracts, ErrorCode::invalidArgument,
                                 "DJI lower exposure curve contains a non-finite value");
        }
    }

    ExposureGainField output;
    output.upper.resize(output_width);
    output.lower.resize(output_width);
    const std::int32_t analysis_width = static_cast<std::int32_t>(width);
    const std::int32_t extended_width =
        static_cast<std::int32_t>(output_width);
    const float scale = static_cast<float>(extended_width) /
                        static_cast<float>(analysis_width);
    const float inverse_scale = static_cast<float>(analysis_width) /
                                static_cast<float>(extended_width);
    const auto curve_value = [&](const std::vector<float>& curve,
                                 std::int32_t column) noexcept {
        float coordinate = std::fma(
            inverse_scale, static_cast<float>(column) + 0.5F, -0.5F);
        coordinate = std::min(
            std::max(coordinate, 0.0F),
            static_cast<float>(analysis_width));
        const std::int32_t left = static_cast<std::int32_t>(
            std::floor(coordinate));
        const std::int32_t right = (left + 1) % analysis_width;
        const float fraction = coordinate - static_cast<float>(left);
        return std::fma(
                   fraction,
                   curve[static_cast<std::size_t>(right)] -
                       curve[static_cast<std::size_t>(left)],
                   curve[static_cast<std::size_t>(left)]) /
               255.0F;
    };

    const std::size_t block_count = gains.size();
    for (std::size_t block = 0; block < block_count; ++block) {
        const std::int32_t begin = block == 0
            ? 0
            : static_cast<std::int32_t>(
                  scale * static_cast<float>(
                      block_end_columns[block - 1]));
        const std::int32_t end = block + 1 == block_count
            ? extended_width
            : static_cast<std::int32_t>(
                  scale * static_cast<float>(block_end_columns[block]));
        if (begin >= end || begin >= extended_width) {
            continue;
        }
        const std::int32_t clamped_end = std::min(end, extended_width);
        const float mean_amount =
            block < 2 || block + 2 >= block_count ? 0.1F : 0.75F;
        for (std::int32_t column = begin;
             column < clamped_end; ++column) {
            ExposureGain upper = gains[block].upper;
            ExposureGain lower = gains[block].lower;
            const float sampled_upper =
                curve_value(filtered_upper_curve, column);
            const float sampled_lower =
                curve_value(filtered_lower_curve, column);
            upper.mean_gray = std::fma(
                mean_amount,
                sampled_upper - gains[block].upper.mean_gray,
                gains[block].upper.mean_gray);
            lower.mean_gray = std::fma(
                mean_amount,
                sampled_lower - gains[block].lower.mean_gray,
                gains[block].lower.mean_gray);
            output.upper[static_cast<std::size_t>(column)] = upper;
            output.lower[static_cast<std::size_t>(column)] = lower;
        }
    }
    return output;
}

Status smoothExposureExtendedGains(
    ExposureGainField& gains,
    const ExposureBlockAnalysis& analysis) {
    const std::size_t output_width = gains.upper.size();
    const std::size_t analysis_width =
        analysis.filtered_upper_curve.size();
    const std::size_t block_count = analysis.blocks.size();
    if (output_width == 0 || gains.lower.size() != output_width ||
        analysis_width == 0 ||
        analysis.filtered_lower_curve.size() != analysis_width ||
        block_count == 0 ||
        analysis.layout.block_end_columns.size() != block_count ||
        analysis.layout.boundary_segment.size() != block_count) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            "DJI extended-gain smoothing needs consistent fields and block analysis");
    }
    if (output_width > static_cast<std::size_t>(
                           std::numeric_limits<std::int32_t>::max()) ||
        analysis_width > static_cast<std::size_t>(
                             std::numeric_limits<std::int32_t>::max()) ||
        block_count > static_cast<std::size_t>(
                          std::numeric_limits<std::int32_t>::max())) {
        return makeError(domain::contracts, ErrorCode::outOfBounds,
                             "DJI extended-gain smoothing dimensions exceed int32");
    }
    std::int32_t previous_end = 0;
    for (const std::int32_t end : analysis.layout.block_end_columns) {
        if (end <= previous_end || end < 0 ||
            static_cast<std::size_t>(end) > analysis_width) {
            return makeError(domain::contracts, ErrorCode::invalidArgument,
                "DJI extended-gain smoothing block ends are invalid");
        }
        previous_end = end;
    }
    if (static_cast<std::size_t>(previous_end) != analysis_width) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            "DJI extended-gain smoothing final block end differs from the analysis width");
    }

    std::vector<ExposureGain> forward_upper = gains.upper;
    std::vector<ExposureGain> forward_lower = gains.lower;
    std::vector<ExposureGain> backward_upper = gains.upper;
    std::vector<ExposureGain> backward_lower = gains.lower;
    const float scaled_width = static_cast<float>(output_width) * 0.0078125F;
    const float matched_denominator = static_cast<float>(
        std::max(static_cast<double>(scaled_width), 20.0));
    const float transition_denominator = static_cast<float>(
        std::max(static_cast<double>(scaled_width), 25.0));
    const float matched_alpha = std::exp(
        -1.8971199989318848F / matched_denominator);
    const float transition_alpha = std::exp(
        -1.6094379425048828F / transition_denominator);
    const float scale = static_cast<float>(output_width) /
                        static_cast<float>(analysis_width);

    const auto block_alpha = [&](std::size_t current,
                                 std::size_t adjacent) noexcept {
        const bool matched =
            analysis.blocks[current].strong_overlap ==
                analysis.blocks[adjacent].strong_overlap &&
            analysis.blocks[current].state ==
                analysis.blocks[adjacent].state &&
            analysis.layout.boundary_segment[current] ==
                analysis.layout.boundary_segment[adjacent];
        return matched ? matched_alpha : transition_alpha;
    };
    const auto can_smooth = [&](std::size_t current,
                                std::size_t adjacent) noexcept {
        return analysis.blocks[current].mean_overlap_ratio >= 0.01F &&
               analysis.blocks[adjacent].mean_overlap_ratio >= 0.01F;
    };
    const auto blend_record = [](ExposureGain& current,
                                 const ExposureGain& adjacent,
                                 float alpha) noexcept {
        current.y_gain = std::fma(
            alpha, adjacent.y_gain - current.y_gain, current.y_gain);
        current.cr_gain = std::fma(
            alpha, adjacent.cr_gain - current.cr_gain, current.cr_gain);
        current.cb_gain = std::fma(
            alpha, adjacent.cb_gain - current.cb_gain, current.cb_gain);
        current.mean_gray = std::fma(
            alpha, adjacent.mean_gray - current.mean_gray, current.mean_gray);
    };
    const auto scaled_end = [&](std::size_t block) noexcept {
        return block + 1 == block_count
            ? static_cast<std::int32_t>(output_width)
            : static_cast<std::int32_t>(
                  scale * static_cast<float>(
                      analysis.layout.block_end_columns[block]));
    };
    const auto scaled_begin = [&](std::size_t block) noexcept {
        return block == 0
            ? 0
            : static_cast<std::int32_t>(
                  scale * static_cast<float>(
                      analysis.layout.block_end_columns[block - 1]));
    };

    for (std::size_t block = 0; block < block_count; ++block) {
        const std::size_t previous = block == 0 ? block_count - 1 : block - 1;
        const std::int32_t begin = scaled_begin(block);
        const std::int32_t end = scaled_end(block);
        if (!can_smooth(block, previous) || begin >= end) {
            continue;
        }
        const float alpha = block_alpha(block, previous);
        for (std::int32_t column = begin; column < end; ++column) {
            const std::int32_t adjacent = column == 0
                ? static_cast<std::int32_t>(output_width) - 1
                : column - 1;
            blend_record(
                forward_upper[static_cast<std::size_t>(column)],
                forward_upper[static_cast<std::size_t>(adjacent)], alpha);
            blend_record(
                forward_lower[static_cast<std::size_t>(column)],
                forward_lower[static_cast<std::size_t>(adjacent)], alpha);
        }
    }

    for (std::size_t reverse = block_count; reverse != 0; --reverse) {
        const std::size_t block = reverse - 1;
        const std::size_t next = block + 1 == block_count ? 0 : block + 1;
        const std::int32_t begin = scaled_begin(block);
        const std::int32_t end = scaled_end(block);
        if (!can_smooth(block, next) || begin >= end) {
            continue;
        }
        const float alpha = block_alpha(block, next);
        for (std::int32_t column = end - 1; column >= begin; --column) {
            const std::int32_t adjacent =
                static_cast<std::size_t>(column + 1) == output_width
                    ? 0 : column + 1;
            blend_record(
                backward_upper[static_cast<std::size_t>(column)],
                backward_upper[static_cast<std::size_t>(adjacent)], alpha);
            blend_record(
                backward_lower[static_cast<std::size_t>(column)],
                backward_lower[static_cast<std::size_t>(adjacent)], alpha);
        }
    }

    const auto average_record = [](const ExposureGain& forward,
                                   const ExposureGain& backward) noexcept {
        ExposureGain output;
        output.y_gain = (forward.y_gain + backward.y_gain) * 0.5F;
        output.cr_gain = (forward.cr_gain + backward.cr_gain) * 0.5F;
        output.cb_gain = (forward.cb_gain + backward.cb_gain) * 0.5F;
        output.mean_gray =
            (forward.mean_gray + backward.mean_gray) * 0.5F;
        return output;
    };
    for (std::size_t column = 0; column < output_width; ++column) {
        gains.upper[column] = average_record(
            forward_upper[column], backward_upper[column]);
        gains.lower[column] = average_record(
            forward_lower[column], backward_lower[column]);
    }
    return success();
}

Result<ExposureGainField> postProcessExposureGains(
    std::vector<ExposureBlockGains>& gains,
    ExposureBlockAnalysis& analysis,
    std::size_t output_width,
    ExposureTemporalState* temporal_state) {
    if (temporal_state != nullptr && temporal_state->initialized) {
        if (temporal_state->previous_block_states.size() != gains.size()) {
            return makeError(domain::contracts, ErrorCode::invalidArgument,
                "DJI temporal anchor-state block count is inconsistent");
        }
        analysis.secondary_valid =
            temporal_state->previous_block_states;
    }

    Status status = interpolateInvalidExposureGains(gains, analysis);
    if (!status) {
        return std::move(status).error();
    }
    status = deleteExposureGainOutliers(gains, analysis);
    if (!status) {
        return std::move(status).error();
    }
    if (temporal_state != nullptr) {
        status = smoothExposureTemporalGains(
            gains, analysis, *temporal_state);
        if (!status) {
            return std::move(status).error();
        }
    }
    status = smoothExposureBlockYChannel(
        gains, analysis.layout.boundary_segment);
    if (!status) {
        return std::move(status).error();
    }

    Result<ExposureGainField> extended =
        extendExposureBlockGains(
            gains,
            analysis.layout.block_end_columns,
            analysis.filtered_upper_curve,
            analysis.filtered_lower_curve,
            output_width);
    if (!extended) {
        return std::move(extended).error();
    }
    status = smoothExposureExtendedGains(
        extended.value(), analysis);
    if (!status) {
        return std::move(status).error();
    }
    if (temporal_state != nullptr) {
        status = refreshExposureTemporalState(
            *temporal_state, gains, analysis);
        if (!status) {
            return std::move(status).error();
        }
    }
    return extended;
}

Result<std::vector<ExposureColumnStatistics>>
computeExposureColumnStatistics(
    const ImageSpan& upper,
    const ImageSpan& lower,
    const MaskView& valid_mask,
    const ExposureStatisticsOptions& options) {
    const Status pair_status = validatePair(upper, lower);
    if (!pair_status) {
        return std::move(pair_status).error();
    }
    const Status mask_status = valid_mask.validate();
    if (!mask_status) {
        return std::move(mask_status).error();
    }
    if (valid_mask.width != upper.descriptor.width || valid_mask.height != upper.descriptor.height) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                             "exposure comparison mask dimensions differ from the images");
    }
    if (options.upper_valid_height.size() != upper.descriptor.width ||
        options.lower_valid_height.size() != upper.descriptor.width) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            "exposure statistics need two valid-height values per column");
    }
    const bool histogram_disabled = options.column_to_block.empty() &&
                                    options.histogram_blocks.empty();
    if (!histogram_disabled &&
        options.column_to_block.size() != upper.descriptor.width) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            "histogram-enabled statistics need one block index per column");
    }

    const std::int32_t height = static_cast<std::int32_t>(upper.descriptor.height);
    std::vector<ExposureColumnStatistics> output(upper.descriptor.width);
    // Validate before dispatch so worker callbacks only write independent
    // columns. Keep each column's half accumulation in its original row order.
    for (std::size_t x = 0; x < upper.descriptor.width; ++x) {
        const std::int32_t upper_height = options.upper_valid_height[x];
        const std::int32_t lower_height = options.lower_valid_height[x];
        if (upper_height < 0 || upper_height > height || lower_height < 0 ||
            lower_height > height) {
            return makeError(domain::contracts, ErrorCode::invalidArgument,
                             "exposure valid height lies outside the image");
        }
        if (!histogram_disabled) {
            const auto block = options.column_to_block[x];
            if (block < 0 ||
                static_cast<std::size_t>(block) >= options.histogram_blocks.size()) {
                return makeError(
                    domain::contracts, ErrorCode::invalidArgument,
                    "exposure column references an invalid histogram block");
            }
        }
    }
    platforms::host::parallelForRows(upper.descriptor.width, [&](std::size_t begin,
                                                                 std::size_t end) {
        for (std::size_t x = begin; x < end; ++x) {
            const std::int32_t upper_height = options.upper_valid_height[x];
            const std::int32_t lower_height = options.lower_valid_height[x];
            const std::int32_t lower_begin = height - lower_height;
            const float overlap_ratio =
                height > 0 ? std::clamp(static_cast<float>(upper_height - lower_begin) /
                                            static_cast<float>(height),
                                        0.0F, 1.0F)
                           : 0.0F;

            bool histogram_override = false;
            if (!histogram_disabled) {
                const std::int32_t block = options.column_to_block[x];
                const ExposureHistogramBlockInfo& info =
                    options.histogram_blocks[static_cast<std::size_t>(block)];
                histogram_override = info.peak >= 0.99000000953674316F &&
                                     info.cosine_similarity >= 0.75F &&
                                     std::fabs(info.mean_upper - info.mean_lower) <
                                         0.30000001192092896F &&
                                     overlap_ratio > 0.94999998807907104F &&
                                     info.valid != 4;
            }

            if (upper_height <= lower_begin) {
                continue;
            }
            const std::int32_t inner_begin = lower_begin + 4;
            const std::int32_t inner_end = upper_height - 4;
            ExposureColumnStatistics& stats = output[x];
            for (std::int32_t row = lower_begin; row < upper_height; ++row) {
                const std::size_t y = static_cast<std::size_t>(row);
                const bool selected =
                    valid_mask.data[y * valid_mask.rowStride + x] > 127U ||
                    histogram_override;
                if (!selected) {
                    continue;
                }
                const float upper_alpha = imageAlpha(upper, x, y);
                const float lower_alpha = imageAlpha(lower, x, y);
                const bool upper_valid = floatToHalfBits(upper_alpha) >= kAlpha99Half;
                const bool lower_valid = floatToHalfBits(lower_alpha) >= kAlpha99Half;

                const float upper_red =
                    upper_valid ? normalizedChannel(upper, x, y, 0) : 0.0F;
                const float upper_green =
                    upper_valid ? normalizedChannel(upper, x, y, 1) : 0.0F;
                const float upper_blue =
                    upper_valid ? normalizedChannel(upper, x, y, 2) : 0.0F;
                const float lower_red =
                    lower_valid ? normalizedChannel(lower, x, y, 0) : 0.0F;
                const float lower_green =
                    lower_valid ? normalizedChannel(lower, x, y, 1) : 0.0F;
                const float lower_blue =
                    lower_valid ? normalizedChannel(lower, x, y, 2) : 0.0F;

                const YCrCb100 upper_color =
                    rgbToYCrCb100(upper_red, upper_green, upper_blue);
                const YCrCb100 lower_color =
                    rgbToYCrCb100(lower_red, lower_green, lower_blue);
                const float upper_y = upper_color.y * 0.01F;
                const float upper_cr = upper_color.cr * 0.01F;
                const float upper_cb = upper_color.cb * 0.01F;
                const float lower_y = lower_color.y * 0.01F;
                const float lower_cr = lower_color.cr * 0.01F;
                const float lower_cb = lower_color.cb * 0.01F;

                if (upper_valid) {
                    ++stats.sample_count[0];
                    stats.sum_y[0] = halfAdd(stats.sum_y[0], upper_y);
                    stats.sum_cr[0] = halfAdd(stats.sum_cr[0], upper_cr);
                    stats.sum_cb[0] = halfAdd(stats.sum_cb[0], upper_cb);
                }
                if (lower_valid) {
                    ++stats.sample_count[3];
                    stats.sum_y[3] = halfAdd(stats.sum_y[3], lower_y);
                    stats.sum_cr[3] = halfAdd(stats.sum_cr[3], lower_cr);
                    stats.sum_cb[3] = halfAdd(stats.sum_cb[3], lower_cb);
                }
                if (upper_valid && lower_valid && row >= inner_begin &&
                    row < inner_end) {
                    ++stats.sample_count[1];
                    ++stats.sample_count[2];
                    stats.sum_y[1] = halfAdd(stats.sum_y[1], upper_y);
                    stats.sum_cr[1] = halfAdd(stats.sum_cr[1], upper_cr);
                    stats.sum_cb[1] = halfAdd(stats.sum_cb[1], upper_cb);
                    stats.sum_y[2] = halfAdd(stats.sum_y[2], lower_y);
                    stats.sum_cr[2] = halfAdd(stats.sum_cr[2], lower_cr);
                    stats.sum_cb[2] = halfAdd(stats.sum_cb[2], lower_cb);
                }
            }
        }
    });
    return output;
}

Result<CompensatedPair> applyExposureCompensation(const ImageSpan& upper,
                                                  const ImageSpan& lower,
                                                  const ExposureGainField& gains) {
    const Status pair_status = validatePair(upper, lower);
    if (!pair_status) {
        return std::move(pair_status).error();
    }
    if (gains.upper.size() != upper.descriptor.width ||
        gains.lower.size() != upper.descriptor.width) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                             "exposure gain field needs one record per image column");
    }
    if ((!gains.upper_vertical_alpha.empty() &&
         gains.upper_vertical_alpha.size() != upper.descriptor.height) ||
        (!gains.lower_vertical_alpha.empty() &&
         gains.lower_vertical_alpha.size() != upper.descriptor.height)) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                             "exposure vertical alpha field needs one value per image row");
    }
    for (std::size_t x = 0; x < upper.descriptor.width; ++x) {
        if (!finiteGain(gains.upper[x]) || !finiteGain(gains.lower[x])) {
            return makeError(domain::contracts, ErrorCode::invalidArgument,
                                 "exposure gain field contains a non-finite value");
        }
    }
    for (float alpha : gains.upper_vertical_alpha) {
        if (!std::isfinite(alpha)) {
            return makeError(domain::contracts, ErrorCode::invalidArgument,
                                 "upper exposure alpha curve contains a non-finite value");
        }
    }
    for (float alpha : gains.lower_vertical_alpha) {
        if (!std::isfinite(alpha)) {
            return makeError(domain::contracts, ErrorCode::invalidArgument,
                                 "lower exposure alpha curve contains a non-finite value");
        }
    }

    ImageDescriptor descriptor = upper.descriptor;
    auto upper_output = ImageBuffer::allocate(descriptor);
    if (!upper_output) {
        return std::move(upper_output).error();
    }
    auto lower_output = ImageBuffer::allocate(descriptor);
    if (!lower_output) {
        return std::move(lower_output).error();
    }
    CompensatedPair result{std::move(upper_output).value(),
                              std::move(lower_output).value()};
    const auto& normalized = normalizedByteTable();
    // Resolve layout and normalization once, outside the multi-million-pixel loop.
    const auto apply = [&]<ChannelOrder order>() {
        constexpr std::size_t channels = order == ChannelOrder::rgb ? 3 : 4;
        platforms::host::parallelForRows(
            upper.descriptor.height, [&](std::size_t begin, std::size_t end) {
                for (std::size_t y = begin; y < end; ++y) {
                    const float upper_alpha = gains.upper_vertical_alpha.empty()
                                                  ? 1.0F
                                                  : gains.upper_vertical_alpha[y];
                    // 下方分支在 air.mix 前显式把缓冲区值收窄为 half；
                    // 保留 AIR 模块中这一细微的不对称行为。
                    const float lower_alpha =
                        gains.lower_vertical_alpha.empty()
                            ? 1.0F
                            : roundToHalf(gains.lower_vertical_alpha[y]);
                    for (std::size_t x = 0; x < upper.descriptor.width; ++x) {
                        std::uint8_t* upper_pixel = result.upper.pixels.data() +
                                                    y * result.upper.rowStride +
                                                    x * channels;
                        std::uint8_t* lower_pixel = result.lower.pixels.data() +
                                                    y * result.lower.rowStride +
                                                    x * channels;
                        compensatePixel<order>(upper.row(y) + x * channels, normalized,
                                               gains.upper[x], upper_alpha,
                                               gains.device_type, upper_pixel);
                        compensatePixel<order>(lower.row(y) + x * channels, normalized,
                                               gains.lower[x], lower_alpha,
                                               gains.device_type, lower_pixel);
                    }
                }
            });
    };
    switch (upper.descriptor.channels) {
    case ChannelOrder::rgb:
        apply.template operator()<ChannelOrder::rgb>();
        break;
    case ChannelOrder::rgba:
        apply.template operator()<ChannelOrder::rgba>();
        break;
    default:
        apply.template operator()<ChannelOrder::bgra>();
        break;
    }
    return result;
}

Result<ExposureGainField> computeExposureGainField(
    const platforms::host::ImageSpan& upper,
    const platforms::host::ImageSpan& lower,
    const ExposurePipelineOptions& options) {
    auto prepass = options.statisticsComputer
        ? options.statisticsComputer->histogram(upper, lower, options.histogram_prepass)
        : computeExposureHistogramPrepass(upper, lower, options.histogram_prepass);
    if (!prepass) return std::move(prepass).error();

    ExposureBlockAnalysisOptions block_options = options.block_analysis;
    // 块数不能多于列数：多了之后块划分退化成空块，而窄图上这真的会发生。
    if (block_options.block_count > upper.descriptor.width) {
        block_options.block_count = upper.descriptor.width;
    }
    auto analysis_result =
        computeExposureBlockAnalysis(prepass.value(), block_options);
    if (!analysis_result) return std::move(analysis_result).error();
    ExposureBlockAnalysis analysis = std::move(analysis_result).value();

    const std::size_t width = upper.descriptor.width;
    ExposureStatisticsOptions statistics_options;
    statistics_options.upper_valid_height.resize(width);
    statistics_options.lower_valid_height.resize(width);
    for (std::size_t x = 0; x < width; ++x) {
        statistics_options.upper_valid_height[x] =
            prepass.value().columns[x].upper_valid_height;
        statistics_options.lower_valid_height[x] =
            prepass.value().columns[x].lower_valid_height;
    }
    statistics_options.column_to_block = analysis.layout.column_to_block;
    statistics_options.histogram_blocks.resize(analysis.blocks.size());
    for (std::size_t index = 0; index < analysis.blocks.size(); ++index) {
        const ExposureAnalyzedBlock& source = analysis.blocks[index];
        ExposureHistogramBlockInfo& destination =
            statistics_options.histogram_blocks[index];
        destination.cosine_similarity = source.histogram.cosine_similarity;
        destination.peak = source.histogram.peak_mass;
        destination.mean_upper = source.mean_upper;
        destination.mean_lower = source.mean_lower;
        destination.valid = source.state;
    }

    auto columns = options.statisticsComputer
        ? options.statisticsComputer->columns(
              upper, lower, prepass.value().maskView(), statistics_options)
        : computeExposureColumnStatistics(
              upper, lower, prepass.value().maskView(), statistics_options);
    if (!columns) return std::move(columns).error();
    auto block_statistics = aggregateExposureBlockStatistics(
        columns.value(), analysis.layout.block_end_columns);
    if (!block_statistics) return std::move(block_statistics).error();
    if (block_statistics.value().size() != analysis.blocks.size()) {
        return makeError(domain::contracts, ErrorCode::invalidFormat,
                         "曝光统计块数与分析块数不一致");
    }

    const bool has_temporal_history =
        options.temporal_state != nullptr && options.temporal_state->initialized;
    if (has_temporal_history &&
        options.temporal_state->previous_gains.size() != analysis.blocks.size()) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "曝光时域历史的块数与当前分析不一致");
    }

    std::vector<ExposureBlockGains> gains(analysis.blocks.size());
    for (std::size_t index = 0; index < analysis.blocks.size(); ++index) {
        ExposureAnalyzedBlock& block = analysis.blocks[index];
        SceneMetrics metrics;
        metrics.cosineSimilarity = block.histogram.cosine_similarity;
        metrics.peakMass = block.histogram.peak_mass;
        metrics.spreadMass = block.histogram.spread_mass;
        metrics.valid = block.state;
        // 首尾两块是边界块：它们只有一侧有邻居，求解权重因此不同。
        //
        // 这一行在最终增益场上**不可观测**，但不要因此删掉它：实测中首尾两块总是
        // state 0，求解结果随后被 interpolateInvalidExposureGains 用邻块锚点覆盖，
        // 所以标记打不打都一样。把标记挪到第 1 块与倒数第 2 块则立刻改变输出——
        // 通路是活的，只是端点被流水线自己挡住了。详见
        // tests/test_migration_stitch.cpp 里的同名说明。
        metrics.boundary = index == 0 || index + 1 == analysis.blocks.size();
        const SolveWeights weights = adjustSolveWeights(metrics);
        const ExposureBlockGains previous =
            has_temporal_history ? options.temporal_state->previous_gains[index]
                                 : ExposureBlockGains{};
        const ExposureSolvedBlock solved = solveExposureBlockGains(
            block_statistics.value()[index], weights, block, previous);
        gains[index] = solved.gains;
        // 求解会把块提升到状态 3/4 或退回 0，后续的插值与平滑都读这个状态。
        block.state = solved.state;
    }

    auto field = postProcessExposureGains(gains, analysis, width,
                                          options.temporal_state);
    if (!field) return std::move(field).error();
    field.value().device_type = options.device_type;
    return std::move(field).value();
}

}  // namespace pano::recipes::studio1211
