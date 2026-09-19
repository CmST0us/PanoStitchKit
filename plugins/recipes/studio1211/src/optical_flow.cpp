// 传统 PISFlowAB 光流。
//
// 本文件是 DJI Studio 的逐位复刻：金字塔的层数与降采样核、patch 的搜索
// 顺序与平局规则、边框的去除与对称化，都是数值契约。实现按机械变换搬运，
// 原有逐处说明"为什么不能整理"的注释全部保留。
//
// 内部沿用自己的图像视图与光流表示（View / Flow），只在公开入口与
// provider 的 ImageSpan / FlowSpan 转换一次。这条管线里有十几个内部核靠
// 这两个表示串联，换掉它们等于把每一处采样重新推导一遍。

#include "pano/recipes/studio1211/optical_flow.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <future>
#include <limits>
#include <utility>
#if defined(__aarch64__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
#include <arm_neon.h>
#endif

#include "pano/platforms/host/parallel_for.hpp"
#include "optical_flow_image.hpp"

namespace pano::recipes::studio1211 {
namespace {

// 内部光流场搬到公开表示。行跨度以分量计，两边一致，直接搬走存储即可。
platforms::host::FlowBuffer toFlowBuffer(Flow&& flow) {
    platforms::host::FlowBuffer out;
    out.values = std::move(flow.values);
    out.width = flow.width;
    out.height = flow.height;
    out.rowStride = flow.row_stride;
    return out;
}

// 反向：公开表示进内部管线。
FlowView toFlowView(const platforms::host::FlowSpan& span) noexcept {
    return FlowView{span.values, span.width, span.height, span.rowStride};
}

}  // namespace

// 内部的 warp 结果用内部 Image；边界上转成 provider 的 ImageBuffer。
struct WarpedPairInternal {
    Image upper;
    Image lower;
};

struct PisTemporalAccess {
    static std::unique_ptr<PisTemporalState::Impl>& of(
        PisTemporalState& state) noexcept {
        return state.impl_;
    }
};

namespace {

platforms::host::ImageBuffer toImageBuffer(Image&& image) {
    platforms::host::ImageBuffer out;
    out.descriptor.width = static_cast<std::uint32_t>(image.width);
    out.descriptor.height = static_cast<std::uint32_t>(image.height);
    out.descriptor.sample = SampleType::unorm8;
    out.descriptor.channels = image.format;
    out.descriptor.hasAlpha = hasAlpha(image.format);
    out.rowStride = image.row_stride;
    out.pixels = std::move(image.pixels);
    return out;
}

Result<View> toView(const platforms::host::ImageSpan& span) {
    if (Status status = span.validate(); !status) {
        return std::move(status).error();
    }
    if (span.descriptor.sample != SampleType::unorm8) {
        return makeError(domain::contracts, ErrorCode::unsupported,
                         "光流只实现了 8 bit 输入");
    }
    return View{span.data, span.descriptor.width, span.descriptor.height,
                span.rowStride, span.descriptor.channels};
}

}  // namespace

}  // namespace pano::recipes::studio1211


namespace pano::recipes::studio1211 {
namespace {

constexpr float kInvalidPatchError = 1.0e10F;
constexpr float kPatchValidityError = 1.0e5F;
constexpr float kDeterminantEpsilon = 0.001F;
constexpr float kBaseHorizontalFlowLimit = 0.2F;
constexpr float kBaseVerticalFlowLimit = 8.0F;
constexpr float kSmallError = 50.0F;
constexpr float kSmallImprovement = 5.0F;
constexpr float kMaximumDescentDistance = 4.0F;
constexpr float kDiscreteCandidateImprovement = 10.0F;
constexpr float kNeighborhoodAbsoluteError = 20.0F;
constexpr float kNeighborhoodRelativeError = 0.2F;
constexpr float kNeighborhoodWeightEpsilon = 1.0e-5F;
constexpr float kDensificationEdge = 1.0010000467300415F;

constexpr float kGrayBlue = 0.114013671875F;   // 半精度位模式 0x2f4c
constexpr float kGrayGreen = 0.5869140625F;    // 半精度位模式 0x38b2
constexpr float kGrayRed = 0.299072265625F;    // 半精度位模式 0x34c9

bool productOverflows(std::size_t a, std::size_t b) {
    return a != 0 && b > std::numeric_limits<std::size_t>::max() / a;
}

struct Plane {
    std::size_t width = 0;
    std::size_t height = 0;
    std::vector<float> values;

    Plane() = default;
    Plane(std::size_t w, std::size_t h)
        : width(w), height(h), values(w * h, 0.0F) {}

    float& at(std::size_t x, std::size_t y) {
        return values[y * width + x];
    }

    float at(std::size_t x, std::size_t y) const {
        return values[y * width + x];
    }
};

struct GrayMask {
    Plane gray;
    Plane mask;
    // Immutable byte-domain values for repeated patch/gradient reads. The
    // normalized plane remains unchanged for pyramid building and densification.
    Plane gray_bytes;
    // Summed invalid-pixel counts let wholly valid patch rectangles skip mask
    // reads without changing interpolation, reduction order or mixed-mask cases.
    std::vector<std::size_t> invalid_prefix;
    float byteAt(std::size_t x, std::size_t y) const;
};

struct DownsampledColor {
    // 逻辑通道顺序为 R、G、B、A。Metal 对 BGRA 纹理采样时也向着色器提供
    // 逻辑 RGBA，因此这里不受物理存储通道交换影响。
    std::array<Plane, 4> channels;
};

struct DenseFlow {
    Plane horizontal;
    Plane vertical;
};

}  // namespace

struct PisTemporalState::Impl {
    bool initialized = false;
    std::size_t computationWidth = 0;
    std::size_t computationHeight = 0;
    std::size_t horizontalBorder = 0;
    int coarsestScale = 0;
    PixelFormat first_format = ChannelOrder::r;
    PixelFormat second_format = ChannelOrder::r;
    DownsampledColor previous_first_color;
    DownsampledColor previous_second_color;
    DenseFlow previous_first_to_second;
    DenseFlow previous_second_to_first;
};

namespace {

struct SparseFlow {
    std::size_t width = 0;
    std::size_t height = 0;
    std::vector<float> horizontal;
    std::vector<float> vertical;

    SparseFlow() = default;
    SparseFlow(std::size_t w, std::size_t h)
        : width(w),
          height(h),
          horizontal(w * h, 0.0F),
          vertical(w * h, 0.0F) {}
};

struct PatchTensor {
    float sum_x = 0.0F;
    float sum_y = 0.0F;
    float xx = 0.0F;
    float yy = 0.0F;
    float xy = 0.0F;
};

struct PatchStatistics {
    float gradient_x = 0.0F;
    float gradient_y = 0.0F;
    float error = kInvalidPatchError;
    float raw_error = kInvalidPatchError;
    bool valid = false;
};

struct PatchBox {
    int x = 0;
    int y = 0;
    int width = 0;
    int height = 0;
};

struct ForwardPatchTrace {
    std::size_t patch_x = 0;
    std::size_t patch_y = 0;
    float initial_horizontal = 0.0F;
    float initial_vertical = 0.0F;
    float initial_error = kInvalidPatchError;
    float searched_horizontal = 0.0F;
    float searched_vertical = 0.0F;
    float searched_error = kInvalidPatchError;
    float weighted_horizontal = 0.0F;
    float weighted_vertical = 0.0F;
    float output_horizontal = 0.0F;
    float output_vertical = 0.0F;
};

std::uint16_t floatToHalfBits(float value) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const std::uint32_t sign = (bits >> 16U) & 0x8000U;
    const std::uint32_t exponent = (bits >> 23U) & 0xffU;
    const std::uint32_t mantissa = bits & 0x7fffffU;

    if (exponent == 0xffU) {
        if (mantissa == 0) {
            return static_cast<std::uint16_t>(sign | 0x7c00U);
        }
        return static_cast<std::uint16_t>(sign | 0x7e00U);
    }

    int half_exponent = static_cast<int>(exponent) - 127 + 15;
    if (half_exponent >= 31) {
        return static_cast<std::uint16_t>(sign | 0x7c00U);
    }
    if (half_exponent <= 0) {
        if (half_exponent < -10) {
            return static_cast<std::uint16_t>(sign);
        }
        std::uint32_t significand = mantissa | 0x800000U;
        const unsigned shift = static_cast<unsigned>(14 - half_exponent);
        std::uint32_t rounded = significand >> shift;
        const std::uint32_t remainder = significand & ((1U << shift) - 1U);
        const std::uint32_t halfway = 1U << (shift - 1U);
        if (remainder > halfway ||
            (remainder == halfway && (rounded & 1U) != 0U)) {
            ++rounded;
        }
        return static_cast<std::uint16_t>(sign | rounded);
    }

    std::uint32_t rounded_mantissa = mantissa >> 13U;
    const std::uint32_t remainder = mantissa & 0x1fffU;
    if (remainder > 0x1000U ||
        (remainder == 0x1000U && (rounded_mantissa & 1U) != 0U)) {
        ++rounded_mantissa;
        if (rounded_mantissa == 0x400U) {
            rounded_mantissa = 0;
            ++half_exponent;
            if (half_exponent >= 31) {
                return static_cast<std::uint16_t>(sign | 0x7c00U);
            }
        }
    }
    return static_cast<std::uint16_t>(
        sign | (static_cast<std::uint32_t>(half_exponent) << 10U) |
        rounded_mantissa);
}

float halfBitsToFloat(std::uint16_t value) {
    const std::uint32_t sign =
        static_cast<std::uint32_t>(value & 0x8000U) << 16U;
    std::uint32_t exponent = (value >> 10U) & 0x1fU;
    std::uint32_t mantissa = value & 0x3ffU;
    std::uint32_t bits = 0;
    if (exponent == 0) {
        if (mantissa == 0) {
            bits = sign;
        } else {
            int unbiased = -14;
            while ((mantissa & 0x400U) == 0U) {
                mantissa <<= 1U;
                --unbiased;
            }
            mantissa &= 0x3ffU;
            bits = sign |
                   (static_cast<std::uint32_t>(unbiased + 127) << 23U) |
                   (mantissa << 13U);
        }
    } else if (exponent == 0x1fU) {
        bits = sign | 0x7f800000U | (mantissa << 13U);
    } else {
        exponent = exponent - 15U + 127U;
        bits = sign | (exponent << 23U) | (mantissa << 13U);
    }
    float output = 0.0F;
    std::memcpy(&output, &bits, sizeof(output));
    return output;
}

float halfRound(float value) {
    return halfBitsToFloat(floatToHalfBits(value));
}

enum class PlaneQuantization {
    none,
    half,
    unorm8,
};

float quantizePlaneValue(float value, PlaneQuantization quantization) {
    switch (quantization) {
        case PlaneQuantization::none:
            return value;
        case PlaneQuantization::half:
            return halfRound(value);
        case PlaneQuantization::unorm8: {
            const float clamped = std::clamp(value, 0.0F, 1.0F);
            return std::floor(clamped * 255.0F + 0.5F) / 255.0F;
        }
    }
    return value;
}

std::size_t reflectCoordinate(std::ptrdiff_t coordinate,
                              std::size_t length) {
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

float bilinearSample(const Plane& source, double x, double y) {
    x = std::clamp(x, 0.0, static_cast<double>(source.width - 1));
    y = std::clamp(y, 0.0, static_cast<double>(source.height - 1));
    const std::size_t x0 = static_cast<std::size_t>(std::floor(x));
    const std::size_t y0 = static_cast<std::size_t>(std::floor(y));
    const std::size_t x1 = std::min(x0 + 1, source.width - 1);
    const std::size_t y1 = std::min(y0 + 1, source.height - 1);
    const float tx = static_cast<float>(x - static_cast<double>(x0));
    const float ty = static_cast<float>(y - static_cast<double>(y0));
    const float top = source.at(x0, y0) +
                      (source.at(x1, y0) - source.at(x0, y0)) * tx;
    const float bottom = source.at(x0, y1) +
                         (source.at(x1, y1) - source.at(x0, y1)) * tx;
    return top + (bottom - top) * ty;
}

Plane resizePlane(const Plane& source,
                  std::size_t width,
                  std::size_t height,
                  PlaneQuantization quantization) {
    Plane output(width, height);
    for (std::size_t y = 0; y < height; ++y) {
        const double source_y =
            (static_cast<double>(y) + 0.5) * source.height / height - 0.5;
        for (std::size_t x = 0; x < width; ++x) {
            const double source_x =
                (static_cast<double>(x) + 0.5) * source.width / width - 0.5;
            const float value = bilinearSample(source, source_x, source_y);
            output.at(x, y) = quantizePlaneValue(value, quantization);
        }
    }
    return output;
}

Plane gaussianBlurResize5(const Plane& source,
                          std::size_t width,
                          std::size_t height,
                          PlaneQuantization quantization) {
    // gaussianBlur_Sigma1_5_RenderShader。系数是 half 精度常量，即 1/65536
    // 的整数倍；它们刻意相加为 0.99993896484375，而不是一。
    constexpr std::array<std::array<float, 5>, 5> kernel{{
        {{0.0144195556640625F, 0.0280914306640625F,
          0.035064697265625F, 0.0280914306640625F,
          0.0144195556640625F}},
        {{0.0280914306640625F, 0.0546875F, 0.06829833984375F,
          0.0546875F, 0.0280914306640625F}},
        {{0.035064697265625F, 0.06829833984375F, 0.0853271484375F,
          0.06829833984375F, 0.035064697265625F}},
        {{0.0280914306640625F, 0.0546875F, 0.06829833984375F,
          0.0546875F, 0.0280914306640625F}},
        {{0.0144195556640625F, 0.0280914306640625F,
          0.035064697265625F, 0.0280914306640625F,
          0.0144195556640625F}},
    }};
    Plane output(width, height);
    for (std::size_t y = 0; y < height; ++y) {
        const double source_y =
            (static_cast<double>(y) + 0.5) * source.height / height - 0.5;
        for (std::size_t x = 0; x < width; ++x) {
            const double source_x =
                (static_cast<double>(x) + 0.5) * source.width / width - 0.5;
            float sum = 0.0F;
            for (int offset_y = -2; offset_y <= 2; ++offset_y) {
                for (int offset_x = -2; offset_x <= 2; ++offset_x) {
                    sum += bilinearSample(
                               source,
                               source_x + static_cast<double>(offset_x),
                               source_y + static_cast<double>(offset_y)) *
                           kernel[static_cast<std::size_t>(offset_y + 2)]
                                 [static_cast<std::size_t>(offset_x + 2)];
                }
            }
            output.at(x, y) = quantizePlaneValue(sum, quantization);
        }
    }
    return output;
}

Plane extractImageChannel(const View& image,
                          std::size_t logical_channel) {
    Plane result(image.width, image.height);
    const std::size_t channels = channelCount(image.format);
    for (std::size_t y = 0; y < image.height; ++y) {
        const std::uint8_t* row = image.data + y * image.row_stride;
        for (std::size_t x = 0; x < image.width; ++x) {
            const std::uint8_t* pixel = row + x * channels;
            float value = 1.0F;
            if (logical_channel < 3) {
                const std::size_t source_channel =
                    logicalChannelIndex(image.format, logical_channel);
                value = static_cast<float>(pixel[source_channel]) / 255.0F;
            } else if (hasAlpha(image.format)) {
                value = static_cast<float>(pixel[3]) / 255.0F;
            }
            result.at(x, y) = value;
        }
    }
    return result;
}

Plane antiAliasingDownsampleChannel(const View& image,
                                    std::size_t logical_channel,
                                    std::size_t width,
                                    std::size_t height) {
    Plane current = extractImageChannel(image, logical_channel);

    // prepareDownsampleBuffers 仅在第一次二分后的高度仍超过目标高度四倍时进入
    // 多级二分；一旦进入，还会包含比例首次降到不大于四倍的那一级。
    const std::size_t first_half_height = current.height / 2;
    if (static_cast<double>(first_half_height) /
            static_cast<double>(height) >
        4.0) {
        do {
            current = resizePlane(
                current,
                current.width / 2,
                current.height / 2,
                PlaneQuantization::half);
        } while (static_cast<double>(current.height) /
                     static_cast<double>(height) >
                 4.0);
    }

    // gaussianBlur_Sigma1_5_RenderShader 在缩放到目标尺寸的同时模糊 RGB；
    // alpha 则保留未模糊的中心样本，因此这里对 alpha 走普通 ResizeTexture
    // 路径。
    if (logical_channel == 3) {
        return resizePlane(current, width, height, PlaneQuantization::half);
    }
    return gaussianBlurResize5(
        current, width, height, PlaneQuantization::half);
}

DownsampledColor antiAliasingDownsample(const View& image,
                                        std::size_t width,
                                        std::size_t height) {
    DownsampledColor output;
    for (std::size_t channel = 0; channel < output.channels.size(); ++channel) {
        output.channels[channel] = antiAliasingDownsampleChannel(
            image, channel, width, height);
    }
    return output;
}

GrayMask convertDownsampledColor(const DownsampledColor& color,
                                 bool useAlphaMask) {
    const std::size_t width = color.channels[0].width;
    const std::size_t height = color.channels[0].height;
    GrayMask output{Plane(width, height), Plane(width, height)};
    for (std::size_t y = 0; y < height; ++y) {
        for (std::size_t x = 0; x < width; ++x) {
            const float gray =
                color.channels[0].at(x, y) * kGrayRed +
                color.channels[1].at(x, y) * kGrayGreen +
                color.channels[2].at(x, y) * kGrayBlue;
            // CvtGrayWithXBorder 写入 R8Unorm CVMetalTexture。字节转换发生在
            // 这里，早于 Sobel 和金字塔缩放。
            output.gray.at(x, y) =
                quantizePlaneValue(gray, PlaneQuantization::unorm8);
            output.mask.at(x, y) = useAlphaMask
                ? quantizePlaneValue(color.channels[3].at(x, y),
                                     PlaneQuantization::unorm8)
                : 1.0F;
        }
    }
    return output;
}

Plane addHorizontalWrap(const Plane& source, std::size_t border_each_side) {
    Plane output(source.width + border_each_side * 2, source.height);
    for (std::size_t y = 0; y < source.height; ++y) {
        for (std::size_t x = 0; x < output.width; ++x) {
            const std::ptrdiff_t raw = static_cast<std::ptrdiff_t>(x) -
                                       static_cast<std::ptrdiff_t>(border_each_side);
            std::ptrdiff_t wrapped =
                raw % static_cast<std::ptrdiff_t>(source.width);
            if (wrapped < 0) {
                wrapped += static_cast<std::ptrdiff_t>(source.width);
            }
            output.at(x, y) = source.at(static_cast<std::size_t>(wrapped), y);
        }
    }
    return output;
}

GrayMask addHorizontalWrap(GrayMask source, std::size_t border_each_side) {
    source.gray = addHorizontalWrap(source.gray, border_each_side);
    source.mask = addHorizontalWrap(source.mask, border_each_side);
    return source;
}

DownsampledColor addHorizontalWrap(DownsampledColor source,
                                   std::size_t border_each_side) {
    for (Plane& channel : source.channels) {
        channel = addHorizontalWrap(channel, border_each_side);
    }
    return source;
}

Status validateTemporalStateGeometry(
    const PisTemporalState::Impl& state,
    const View& first,
    const View& second,
    std::size_t computationWidth,
    std::size_t computationHeight,
    std::size_t horizontalBorder,
    int coarsestScale) {
    if (!state.initialized) {
        return success();
    }
    if (state.computationWidth != computationWidth ||
        state.computationHeight != computationHeight ||
        state.horizontalBorder != horizontalBorder ||
        state.coarsestScale != coarsestScale ||
        state.first_format != first.format ||
        state.second_format != second.format) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            "DJI PIS temporal state geometry changed; reset it first");
    }
    return success();
}

float halfRgbL1Distance(const DownsampledColor& current,
                        const DownsampledColor& previous,
                        std::size_t x,
                        std::size_t y) {
    std::array<float, 3> differences{};
    for (std::size_t channel = 0; channel < differences.size(); ++channel) {
        differences[channel] = std::fabs(halfRound(
            halfRound(current.channels[channel].at(x, y)) -
            halfRound(previous.channels[channel].at(x, y))));
    }
    return halfRound(
        halfRound(differences[0] + differences[1]) + differences[2]);
}

void filterTemporalComponent(Plane* current,
                             Plane* previous,
                             const Plane& motion) {
    const float height = static_cast<float>(current->height);
    for (std::size_t y = 0; y < current->height; ++y) {
        const float row = static_cast<float>(y);
        for (std::size_t x = 0; x < current->width; ++x) {
            float alpha = std::clamp(
                1.0F - motion.at(x, y) * 4.0F, 0.1F, 0.8F);
            if (row < height * 0.25F || row > height * 0.75F) {
                alpha = std::clamp(alpha, 0.1F, 0.5F);
            }
            const float old_value = previous->at(x, y);
            const float filtered = old_value +
                (current->at(x, y) - old_value) * alpha;
            current->at(x, y) = filtered;
            previous->at(x, y) = filtered;
        }
    }
}

void applyProductTemporalFilter(
    DenseFlow* firstToSecond,
    DenseFlow* secondToFirst,
    const DownsampledColor& first_color,
    const DownsampledColor& second_color,
    const View& first,
    const View& second,
    std::size_t computationWidth,
    std::size_t computationHeight,
    std::size_t horizontalBorder,
    int coarsestScale,
    PisTemporalState::Impl* state) {
    if (!state->initialized) {
        state->initialized = true;
        state->computationWidth = computationWidth;
        state->computationHeight = computationHeight;
        state->horizontalBorder = horizontalBorder;
        state->coarsestScale = coarsestScale;
        state->first_format = first.format;
        state->second_format = second.format;
        state->previous_first_color = first_color;
        state->previous_second_color = second_color;
        state->previous_first_to_second = *firstToSecond;
        state->previous_second_to_first = *secondToFirst;
        return;
    }

    const std::size_t width = first_color.channels[0].width;
    const std::size_t height = first_color.channels[0].height;
    Plane motion(width, height);
    constexpr float motion_scale = 0.637499988079071F;
    for (std::size_t y = 0; y < height; ++y) {
        for (std::size_t x = 0; x < width; ++x) {
            const float first_difference = halfRgbL1Distance(
                first_color, state->previous_first_color, x, y);
            const float second_difference = halfRgbL1Distance(
                second_color, state->previous_second_color, x, y);
            motion.at(x, y) = std::min(
                1.0F,
                std::max(first_difference, second_difference) *
                    motion_scale);
        }
    }

    filterTemporalComponent(
        &firstToSecond->horizontal,
        &state->previous_first_to_second.horizontal, motion);
    filterTemporalComponent(
        &firstToSecond->vertical,
        &state->previous_first_to_second.vertical, motion);
    filterTemporalComponent(
        &secondToFirst->horizontal,
        &state->previous_second_to_first.horizontal, motion);
    filterTemporalComponent(
        &secondToFirst->vertical,
        &state->previous_second_to_first.vertical, motion);
    state->previous_first_color = first_color;
    state->previous_second_color = second_color;
}

float grayByte(float value);

std::vector<GrayMask> buildPyramid(GrayMask finest, int coarsestScale) {
    std::vector<GrayMask> levels;
    levels.reserve(static_cast<std::size_t>(coarsestScale + 1));
    levels.push_back(std::move(finest));
    for (int scale = 1; scale <= coarsestScale; ++scale) {
        const GrayMask& previous = levels.back();
        const std::size_t width = std::max<std::size_t>(1, previous.gray.width / 2);
        const std::size_t height = std::max<std::size_t>(1, previous.gray.height / 2);
        // prepareBuffers 把每一级灰度图和掩码都分配为 L008/R8Unorm；因此
        // ResizeTextureSep 会在每次双线性缩放后执行量化。
        levels.push_back(
            {resizePlane(previous.gray,
                         width,
                         height,
                         PlaneQuantization::unorm8),
             resizePlane(previous.mask,
                         width,
                         height,
                         PlaneQuantization::unorm8)});
    }
    for (auto& level : levels) {
        level.gray_bytes = Plane(level.gray.width, level.gray.height);
        std::transform(level.gray.values.begin(), level.gray.values.end(),
                       level.gray_bytes.values.begin(), grayByte);
        const auto stride = level.mask.width + 1;
        level.invalid_prefix.assign(stride * (level.mask.height + 1), 0);
        for (std::size_t y = 0; y < level.mask.height; ++y) {
            std::size_t invalid = 0;
            for (std::size_t x = 0; x < level.mask.width; ++x) {
                invalid += !(level.mask.at(x, y) >= kPisMaskThreshold);
                level.invalid_prefix[(y + 1) * stride + x + 1] =
                    level.invalid_prefix[y * stride + x + 1] + invalid;
            }
        }
    }
    return levels;
}

float grayByte(float value) {
    return static_cast<float>(std::clamp(
        std::lround(std::clamp(value, 0.0F, 1.0F) * 255.0F),
        0L, 255L));
}

float GrayMask::byteAt(std::size_t x, std::size_t y) const {
#if defined(PANO_TEST_UNCACHED_GRAY_BYTES)
    // Test-only reference executable retains the original per-read conversion.
    return grayByte(gray.at(x, y));
#else
    return gray_bytes.at(x, y);
#endif
}

std::pair<Plane, Plane> sobelGradient(const GrayMask& image) {
    Plane gradient_x(image.gray.width, image.gray.height);
    Plane gradient_y(image.gray.width, image.gray.height);
    for (std::size_t y = 0; y < image.gray.height; ++y) {
        const std::size_t top = reflectCoordinate(
            static_cast<std::ptrdiff_t>(y) - 1, image.gray.height);
        const std::size_t bottom = reflectCoordinate(
            static_cast<std::ptrdiff_t>(y) + 1, image.gray.height);
        for (std::size_t x = 0; x < image.gray.width; ++x) {
            if (!(image.mask.at(x, y) > kPisMaskThreshold)) {
                continue;
            }
            const std::size_t left = reflectCoordinate(
                static_cast<std::ptrdiff_t>(x) - 1, image.gray.width);
            const std::size_t right = reflectCoordinate(
                static_cast<std::ptrdiff_t>(x) + 1, image.gray.width);
            const float top_left = image.byteAt(left, top);
            const float top_center = image.byteAt(x, top);
            const float top_right = image.byteAt(right, top);
            const float center_left = image.byteAt(left, y);
            const float center_right = image.byteAt(right, y);
            const float bottom_left = image.byteAt(left, bottom);
            const float bottom_center = image.byteAt(x, bottom);
            const float bottom_right = image.byteAt(right, bottom);
            gradient_x.at(x, y) =
                (top_right + bottom_right - top_left - bottom_left) +
                2.0F * (center_right - center_left);
            gradient_y.at(x, y) =
                (bottom_left + bottom_right - top_left - top_right) +
                2.0F * (bottom_center - top_center);
        }
    }
    return {std::move(gradient_x), std::move(gradient_y)};
}

std::vector<PatchTensor> computePatchTensors(const Plane& gradient_x,
                                             const Plane& gradient_y,
                                             std::size_t patch_width,
                                             std::size_t patch_height) {
    std::vector<PatchTensor> tensors(patch_width * patch_height);
    for (std::size_t patch_y = 0; patch_y < patch_height; ++patch_y) {
        for (std::size_t patch_x = 0; patch_x < patch_width; ++patch_x) {
            PatchTensor tensor;
            const std::size_t x0 = patch_x * kPisPatchStride;
            const std::size_t y0 = patch_y * kPisPatchStride;
            for (std::size_t dy = 0; dy < kPisPatchSize; ++dy) {
                for (std::size_t dx = 0; dx < kPisPatchSize; ++dx) {
                    const float gx = gradient_x.at(x0 + dx, y0 + dy);
                    const float gy = gradient_y.at(x0 + dx, y0 + dy);
                    tensor.sum_x += gx;
                    tensor.sum_y += gy;
                    tensor.xx += gx * gx;
                    tensor.yy += gy * gy;
                    tensor.xy += gx * gy;
                }
            }
            tensors[patch_y * patch_width + patch_x] = tensor;
        }
    }
    return tensors;
}

bool maskValid(float value) {
    return value >= kPisMaskThreshold;
}

bool computeProductPatchBoxes(std::size_t patch_x,
                              std::size_t patch_y,
                              std::size_t patch_height,
                              std::size_t image_width,
                              std::size_t image_height,
                              float horizontal,
                              float vertical,
                              PatchBox* source_box,
                              PatchBox* target_box) {
    const int width = static_cast<int>(image_width);
    const int height = static_cast<int>(image_height);
    const int source_x =
        static_cast<int>(patch_x * kPisPatchStride);
    int source_y = static_cast<int>(patch_y * kPisPatchStride);
    const int patch_size = static_cast<int>(kPisPatchSize);
    int source_height = patch_size;
    if (patch_y == 0 || patch_y + 1 == patch_height) {
        source_height = height - static_cast<int>(
            (patch_height - 1) * kPisPatchStride);
    }

    source_box->x = source_x;
    source_box->y = source_y;
    source_box->width = patch_size;
    source_box->height = source_height;

    const float raw_target_x = static_cast<float>(source_x) + horizontal;
    float raw_target_y = static_cast<float>(source_y) + vertical;
    // arm64 辅助函数先截断位移，再与整数 patch 原点相加。对于负的小数水平流，
    // 这不同于先求和再截断，例如 10 + int(-0.2) 的结果是 10。
    target_box->x = source_x + static_cast<int>(horizontal);
    target_box->y = static_cast<int>(raw_target_y);
    target_box->width = patch_size;
    target_box->height = source_height;

    if (!(raw_target_x >= 0.0F && raw_target_x < width &&
          raw_target_y < height)) {
        target_box->width = 0;
        target_box->height = 0;
        return false;
    }

    // computePatchBox_AB 至少保留两个可用源行。位移后的矩形越过图像边缘时，
    // 它会同时平移源矩形和目标矩形，再裁剪两者的共同高度。在首尾 patch 行，
    // 这里使用 ceilf 而非截断，对每个小数位移都可观察。
    constexpr int edge_overlap = 2;
    if (raw_target_y < static_cast<float>(edge_overlap - source_height)) {
        target_box->width = 0;
        target_box->height = 0;
        return false;
    }
    if (raw_target_y < 0.0F) {
        const int shift = static_cast<int>(std::ceil(-raw_target_y));
        source_y += shift;
        raw_target_y = 0.0F;
        target_box->y = 0;
    } else if (raw_target_y >
               static_cast<float>(height - source_height)) {
        const int rounded_target =
            static_cast<int>(std::ceil(raw_target_y));
        const int overflow = rounded_target - (height - source_height);
        const int shift = std::min({source_y, overflow, rounded_target});
        source_y -= shift;
        target_box->y = rounded_target - shift;
    }

    if (edge_overlap > source_height) {
        target_box->width = 0;
        target_box->height = 0;
        return false;
    }
    source_box->y = std::max(0, source_y);
    target_box->y = std::max(0, target_box->y);
    const int common_height = std::min(
        source_height,
        height - std::max(source_box->y, target_box->y));
    source_box->height = common_height;
    target_box->height = common_height;

    const auto rectangle_valid = [width, height](const PatchBox& box) {
        return box.x >= 0 && box.y >= 0 && box.width > 0 && box.height > 0 &&
               box.x < width && box.y < height &&
               box.x + box.width <= width &&
               box.y + box.height <= height;
    };
    if (!rectangle_valid(*source_box) || !rectangle_valid(*target_box)) {
        target_box->width = 0;
        target_box->height = 0;
        return false;
    }
    return true;
}

PatchStatistics evaluatePatch(const GrayMask& source,
                              const GrayMask& target,
                              const Plane& gradient_x,
                              const Plane& gradient_y,
                              const PatchTensor& tensor,
                              std::size_t patch_x,
                              std::size_t patch_y,
                              float horizontal,
                              float vertical) {
    const std::size_t patch_height =
        (source.gray.height - kPisPatchSize) / kPisPatchStride + 1;
    PatchBox source_box;
    PatchBox target_box;
    if (!computeProductPatchBoxes(
            patch_x, patch_y, patch_height, source.gray.width,
            source.gray.height, horizontal, vertical, &source_box,
            &target_box)) {
        return {};
    }

    float count = 0.0F;
    float sum_difference = 0.0F;
    float sum_squared_difference = 0.0F;
    float sum_gradient_x_difference = 0.0F;
    float sum_gradient_y_difference = 0.0F;
    const float sample_origin_x = std::clamp(
        static_cast<float>(source_box.x) + horizontal,
        0.0F, static_cast<float>(source.gray.width - 1));
    const float sample_origin_y = std::clamp(
        static_cast<float>(source_box.y) + vertical,
        0.0F, static_cast<float>(source.gray.height - 1));
    const float fraction_x = sample_origin_x - std::floor(sample_origin_x);
    const float fraction_y = sample_origin_y - std::floor(sample_origin_y);
    const float one_minus_x = 1.0F - fraction_x;
    const float one_minus_y = 1.0F - fraction_y;
    const float weight_00 = one_minus_x * one_minus_y;
    const float weight_10 = fraction_x * one_minus_y;
    const float weight_01 = one_minus_x * fraction_y;
    const float weight_11 = fraction_x * fraction_y;

    const auto allValid = [](const GrayMask& image, const PatchBox& box) {
        const auto stride = image.mask.width + 1;
        const auto x = std::size_t(box.x), y = std::size_t(box.y);
        const auto right = x + box.width, bottom = y + box.height;
        const auto& prefix = image.invalid_prefix;
        return prefix[bottom * stride + right] - prefix[y * stride + right] ==
               prefix[bottom * stride + x] - prefix[y * stride + x];
    };
    const auto accumulate = [&]<bool CheckMasks>() {
        for (int dy = 0; dy < source_box.height; ++dy) {
            const std::size_t sy = static_cast<std::size_t>(source_box.y + dy);
            const std::size_t ty = static_cast<std::size_t>(target_box.y + dy);
            for (int dx = 0; dx < source_box.width; ++dx) {
                const std::size_t sx = static_cast<std::size_t>(source_box.x + dx);
                const std::size_t tx = static_cast<std::size_t>(target_box.x + dx);
                if constexpr (CheckMasks) {
                    if (!maskValid(source.mask.at(sx, sy))) {
                        continue;
                    }
                    if (!maskValid(target.mask.at(tx, ty))) {
                        continue;
                    }
                }
                float sampled = target.byteAt(tx, ty);
                const bool interpolate =
                    dx + 1 < source_box.width && dy + 1 < source_box.height;
                if (interpolate) {
                    if constexpr (CheckMasks) {
                        if (!maskValid(target.mask.at(tx + 1, ty)) ||
                            !maskValid(target.mask.at(tx, ty + 1)) ||
                            !maskValid(target.mask.at(tx + 1, ty + 1))) {
                            continue;
                        }
                    }
                    sampled = target.byteAt(tx, ty) * weight_00 +
                              target.byteAt(tx + 1, ty) * weight_10 +
                              target.byteAt(tx, ty + 1) * weight_01 +
                              target.byteAt(tx + 1, ty + 1) * weight_11;
                }
                const float difference = sampled - source.byteAt(sx, sy);
                const float gx = gradient_x.at(sx, sy);
                const float gy = gradient_y.at(sx, sy);
                count += 1.0F;
                sum_difference += difference;
                sum_squared_difference += difference * difference;
                sum_gradient_x_difference += gx * difference;
                sum_gradient_y_difference += gy * difference;
            }
        }
    };
#if defined(PANO_TEST_UNCACHED_GRAY_BYTES)
    accumulate.template operator()<true>();
#else
    if (allValid(source, source_box) && allValid(target, target_box))
        accumulate.template operator()<false>();
    else
        accumulate.template operator()<true>();
#endif

    PatchStatistics statistics;
    if (count < 16.0F) {
        return statistics;
    }
    statistics.gradient_x =
        sum_gradient_x_difference - sum_difference * tensor.sum_x / count;
    statistics.gradient_y =
        sum_gradient_y_difference - sum_difference * tensor.sum_y / count;
    statistics.error =
        (sum_squared_difference -
         sum_difference * sum_difference / count) /
        count;
    statistics.raw_error = sum_squared_difference / count;
    statistics.valid = statistics.error < kPatchValidityError;
    return statistics;
}

std::pair<float, float> descendPatch(const GrayMask& source,
                                     const GrayMask& target,
                                     const Plane& gradient_x,
                                     const Plane& gradient_y,
                                     const PatchTensor& tensor,
                                     std::size_t patch_x,
                                     std::size_t patch_y,
                                     float horizontal,
                                     float vertical,
                                     int direction,
                                     int scale) {
    const float horizontal_limit =
        std::ldexp(kBaseHorizontalFlowLimit, scale);
    const float vertical_limit =
        kBaseVerticalFlowLimit * static_cast<float>(scale + 1);
    float determinant = tensor.yy * tensor.xx - tensor.xy * tensor.xy;
    if (std::abs(determinant) < kDeterminantEpsilon) {
        determinant = kDeterminantEpsilon;
    }
    const float inverse_xx = tensor.yy / determinant;
    const float inverse_xy = -tensor.xy / determinant;
    const float inverse_yy = tensor.xx / determinant;

    const float entry_horizontal = horizontal;
    const float entry_vertical = vertical;
    float accepted_horizontal = horizontal;
    float accepted_vertical = vertical;
    float candidate_horizontal = horizontal;
    float candidate_vertical = vertical;
    float previous_error = kInvalidPatchError;

    for (int iteration = 0; iteration < 4; ++iteration) {
        const PatchStatistics statistics = evaluatePatch(
            source, target, gradient_x, gradient_y, tensor, patch_x, patch_y,
            candidate_horizontal, candidate_vertical);
        const float next_horizontal =
            candidate_horizontal -
            (statistics.gradient_x * inverse_xx +
             statistics.gradient_y * inverse_xy);
        const float next_vertical =
            candidate_vertical -
            (statistics.gradient_x * inverse_xy +
             statistics.gradient_y * inverse_yy);
        const bool invalid_update =
            !statistics.valid ||
            std::abs(next_horizontal) > horizontal_limit ||
            static_cast<float>(direction) * next_vertical <
                -horizontal_limit;
        if (invalid_update || !(statistics.error < previous_error)) {
            break;
        }
        if (previous_error <= kSmallError &&
            previous_error - statistics.error < kSmallImprovement) {
            break;
        }
        accepted_horizontal = candidate_horizontal;
        accepted_vertical = candidate_vertical;
        previous_error = statistics.error;
        candidate_horizontal = next_horizontal;
        candidate_vertical = next_vertical;
    }

    const float delta_horizontal = accepted_horizontal - entry_horizontal;
    const float delta_vertical = accepted_vertical - entry_vertical;
    if (std::sqrt(delta_horizontal * delta_horizontal +
                  delta_vertical * delta_vertical) >
        kMaximumDescentDistance) {
        accepted_horizontal = entry_horizontal;
        accepted_vertical = entry_vertical;
    }
    accepted_horizontal = std::clamp(
        accepted_horizontal, -horizontal_limit, horizontal_limit);
    accepted_vertical = std::clamp(
        accepted_vertical, -vertical_limit, vertical_limit);
    return {accepted_horizontal, accepted_vertical};
}

DenseFlow resizeFlow(const DenseFlow& source,
                     std::size_t width,
                     std::size_t height,
                     float horizontal_scale,
                     float vertical_scale) {
    DenseFlow output{
        resizePlane(source.horizontal,
                    width,
                    height,
                    PlaneQuantization::none),
        resizePlane(source.vertical,
                    width,
                    height,
                    PlaneQuantization::none)};
    for (float& value : output.horizontal.values) {
        value *= horizontal_scale;
    }
    for (float& value : output.vertical.values) {
        value *= vertical_scale;
    }
    return output;
}

SparseFlow productForwardSearch(const GrayMask& source,
                                const GrayMask& target,
                                const Plane& gradient_x,
                                const Plane& gradient_y,
                                const std::vector<PatchTensor>& tensors,
                                const DenseFlow& initial,
                                std::size_t patch_width,
                                std::size_t patch_height,
                                int direction,
                                int scale,
                                std::vector<ForwardPatchTrace>* trace =
                                    nullptr) {
    SparseFlow output(patch_width, patch_height);
    constexpr std::array<float, 4> scale_zero_candidates = {
        -0.2F, 0.2F, 0.5F, 0.8F};
    constexpr std::array<float, 6> scale_zero_low_reliability_candidates = {
        1.0F, 2.0F, 3.0F, 4.0F, 6.0F, 8.0F};
    constexpr std::array<float, 5> scale_one_candidates = {
        -0.4F, 0.5F, 1.0F, 1.5F, 2.0F};
    const float horizontal_limit =
        std::ldexp(kBaseHorizontalFlowLimit, scale);

    // PISFwdCPUNew 按列优先遍历。由于只传播已经计算的左侧和上方 patch，
    // 该顺序会影响可观察结果。
    for (std::size_t patch_x = 0; patch_x < patch_width; ++patch_x) {
        for (std::size_t patch_y = 0; patch_y < patch_height; ++patch_y) {
            const std::size_t index = patch_y * patch_width + patch_x;
            PatchTensor tensor = tensors[index];

            // arm64 调用点按 sumY、sumX 的顺序把一阶梯度和传给
            // processPatchMeanNorm_AB；二次张量分量仍保持自然的 xx/yy/xy 顺序。
            std::swap(tensor.sum_x, tensor.sum_y);

            float horizontal = 0.0F;
            float vertical = 0.0F;
            if (scale > 0) {
                const std::size_t center_x =
                    patch_x * kPisPatchStride + kPisPatchSize / 2;
                const std::size_t center_y =
                    patch_y * kPisPatchStride + kPisPatchSize / 2;
                horizontal = initial.horizontal.at(center_x, center_y);
                vertical = initial.vertical.at(center_x, center_y);
            }

            float error = evaluatePatch(
                source, target, gradient_x, gradient_y, tensor, patch_x,
                patch_y, horizontal, vertical).error;
            ForwardPatchTrace patch_trace;
            patch_trace.patch_x = patch_x;
            patch_trace.patch_y = patch_y;
            patch_trace.initial_horizontal = horizontal;
            patch_trace.initial_vertical = vertical;
            patch_trace.initial_error = error;

            // 尺度 0 仅在可靠度 exp((500-error)/1000) 不小于一时启用短向量。
            // 尺度 1 从稀疏状态邻域选择常规的五项向量；新建的产品缓冲区为零，
            // 因而可观察的独立路径只额外要求初始 patch 有效且种子垂直幅值小于 2.2。
            const float* candidates = nullptr;
            std::size_t candidate_count = 0;
            bool low_reliability_search = false;
            if (scale == 0 && error <= 500.0F) {
                candidates = scale_zero_candidates.data();
                candidate_count = scale_zero_candidates.size();
            } else if (scale == 0 && error < kPatchValidityError) {
                candidates = scale_zero_low_reliability_candidates.data();
                candidate_count =
                    scale_zero_low_reliability_candidates.size();
                low_reliability_search = true;
            } else if (scale == 1 && error < kPatchValidityError &&
                       std::abs(vertical) < 2.2F) {
                candidates = scale_one_candidates.data();
                candidate_count = scale_one_candidates.size();
            }
            if (candidates != nullptr) {
                if (low_reliability_search) {
                    float reliability =
                        std::exp((500.0F - error) / 1000.0F);
                    bool search_stopped = false;
                    bool large_rise_seen = false;
                    bool reliable_candidate_committed = false;
                    for (std::size_t candidate_index = 0;
                         candidate_index < candidate_count;
                         ++candidate_index) {
                        const float candidate_vertical =
                            candidates[candidate_index] *
                            static_cast<float>(direction);
                        const PatchStatistics candidate = evaluatePatch(
                            source, target, gradient_x, gradient_y, tensor,
                            patch_x, patch_y, 0.0F, candidate_vertical);
                        const float difference = candidate.error - error;
                        const float candidate_reliability = std::exp(
                            (500.0F - candidate.error) / 1000.0F);
                        const bool improves =
                            !search_stopped && candidate.valid &&
                            candidate.raw_error < 8000.0F &&
                            candidate.error +
                                    kDiscreteCandidateImprovement <
                                error;
                        large_rise_seen =
                            large_rise_seen || difference > 500.0F;

                        // PISFwdCPUNew 在单调搜索停止后还有一条恢复路径。仅当
                        // 最佳匹配很差（>1000）、随后出现极好 patch（<125），且此前
                        // 没有上升 500 点时才可到达。显式保留该分支也保留了 arm64
                        // 产品的状态机顺序。
                        const bool exceptional_recovery =
                            search_stopped && !large_rise_seen &&
                            candidate_reliability < 1.0F && error > 1000.0F &&
                            candidate.error < 125.0F &&
                            candidate.raw_error < 8000.0F;
                        const bool blocks_commit =
                            reliable_candidate_committed &&
                            difference > 50.0F;
                        const bool commit =
                            (improves || exceptional_recovery) &&
                            !blocks_commit;
                        if (commit) {
                            horizontal = 0.0F;
                            vertical = candidate_vertical;
                            error = candidate.error;
                            reliability = candidate_reliability;
                            reliable_candidate_committed =
                                reliable_candidate_committed ||
                                candidate_reliability >= 1.0F;
                        }

                        // 候选沿局部盆地另一侧上升得足够远后，后续位移更大的探针
                        // 会被抑制。该标志具有粘滞性：之后即使误差更低也不能重新
                        // 开启搜索，除非进入上面的特殊恢复路径。
                        if (!commit) {
                            const float reliability_drop =
                                reliability - candidate_reliability;
                            const bool reliability_stop =
                                reliability_drop > 0.1F ||
                                (reliability_drop > 0.05F &&
                                 reliability < 0.3F);
                            search_stopped =
                                search_stopped || large_rise_seen ||
                                difference > error * 0.1F ||
                                reliability_stop;
                        }
                    }
                } else {
                    for (std::size_t candidate_index = 0;
                         candidate_index < candidate_count;
                         ++candidate_index) {
                        const float candidate_vertical =
                            candidates[candidate_index] *
                            static_cast<float>(direction);
                        const PatchStatistics candidate = evaluatePatch(
                            source, target, gradient_x, gradient_y, tensor,
                            patch_x, patch_y, 0.0F, candidate_vertical);
                        // 第一个探针之后，PIS 把相对当前最佳误差上升 60% 视为越过
                        // 局部最小值的另一侧，并抑制剩余项。
                        if (candidate_index != 0 &&
                            candidate.error > error * 1.6F) {
                            break;
                        }
                        if (candidate.valid &&
                            candidate.error +
                                    kDiscreteCandidateImprovement <
                                error) {
                            horizontal = 0.0F;
                            vertical = candidate_vertical;
                            error = candidate.error;
                        }
                    }
                }
            }
            patch_trace.searched_horizontal = horizontal;
            patch_trace.searched_vertical = vertical;
            patch_trace.searched_error = error;

            std::vector<float> weights{
                1.0F / std::max(1.0F, error)};
            std::vector<float> horizontal_values{horizontal};
            std::vector<float> vertical_values{vertical};
            const auto consider_neighbor =
                [&](float candidate_horizontal, float candidate_vertical) {
                    if (std::abs(candidate_horizontal) > horizontal_limit) {
                        return;
                    }
                    const PatchStatistics candidate = evaluatePatch(
                        source, target, gradient_x, gradient_y, tensor,
                        patch_x, patch_y, candidate_horizontal,
                        candidate_vertical);
                    if (!candidate.valid) {
                        return;
                    }
                    const float difference = candidate.error - error;
                    if (difference > kNeighborhoodAbsoluteError &&
                        difference >
                            error * kNeighborhoodRelativeError) {
                        return;
                    }
                    const float weight =
                        1.0F / std::max(1.0F, candidate.error);
                    if (error - candidate.error >=
                        error * kNeighborhoodRelativeError) {
                        weights.clear();
                        horizontal_values.clear();
                        vertical_values.clear();
                        error = candidate.error;
                    }
                    weights.push_back(weight);
                    horizontal_values.push_back(candidate_horizontal);
                    vertical_values.push_back(candidate_vertical);
                };

            if (patch_x > 0) {
                const std::size_t left = index - 1;
                consider_neighbor(output.horizontal[left],
                                  output.vertical[left]);
            } else {
                // arm64 代码在检查首列之前先计算左侧槽位。x==0 时，它会寻址
                // 前一稠密缓冲行未使用的尾部；首行则寻址分配区前缀。Studio 已
                // 清零的缓冲区会把该位置呈现为零光流候选。
                consider_neighbor(0.0F, 0.0F);
            }
            if (patch_y > 0) {
                const std::size_t top = index - patch_width;
                consider_neighbor(output.horizontal[top],
                                  output.vertical[top]);
            }

            float weight_sum = 0.0F;
            float weighted_horizontal = 0.0F;
            float weighted_vertical = 0.0F;
            for (std::size_t candidate_index = 0;
                 candidate_index < weights.size(); ++candidate_index) {
                weight_sum += weights[candidate_index];
                weighted_horizontal +=
                    weights[candidate_index] *
                    horizontal_values[candidate_index];
                weighted_vertical +=
                    weights[candidate_index] *
                    vertical_values[candidate_index];
            }
            if (weight_sum >= kNeighborhoodWeightEpsilon) {
                horizontal = weighted_horizontal / weight_sum;
                vertical = weighted_vertical / weight_sum;
            }
            patch_trace.weighted_horizontal = horizontal;
            patch_trace.weighted_vertical = vertical;

            const auto refined = descendPatch(
                source, target, gradient_x, gradient_y, tensor, patch_x,
                patch_y, horizontal, vertical, direction, scale);
            output.horizontal[index] = refined.first;
            output.vertical[index] = refined.second;
            if (trace != nullptr) {
                patch_trace.output_horizontal = refined.first;
                patch_trace.output_vertical = refined.second;
                trace->push_back(patch_trace);
            }
        }
    }
    return output;
}

int ceilDivideByStride(int value) {
    if (value > 0) {
        return (value + static_cast<int>(kPisPatchStride) - 1) /
               static_cast<int>(kPisPatchStride);
    }
    return value / static_cast<int>(kPisPatchStride);
}

DenseFlow densify(const GrayMask& source,
                  const GrayMask& target,
                  const SparseFlow& sparse) {
    DenseFlow output{Plane(source.gray.width, source.gray.height),
                     Plane(source.gray.width, source.gray.height)};
    const int sparse_width = static_cast<int>(sparse.width);
    const int sparse_height = static_cast<int>(sparse.height);
    const float maximum_x =
        static_cast<float>(source.gray.width) - kDensificationEdge;
    const float maximum_y =
        static_cast<float>(source.gray.height) - kDensificationEdge;
    for (std::size_t y = 0; y < source.gray.height; ++y) {
        const int start_y = std::max(
            0, ceilDivideByStride(static_cast<int>(y) + 1 -
                                  static_cast<int>(kPisPatchSize)));
        const int end_y = std::min(
            sparse_height - 1,
            static_cast<int>(y / kPisPatchStride));
        for (std::size_t x = 0; x < source.gray.width; ++x) {
            const int start_x = std::max(
                0, ceilDivideByStride(static_cast<int>(x) + 1 -
                                      static_cast<int>(kPisPatchSize)));
            const int end_x = std::min(
                sparse_width - 1,
                static_cast<int>(x / kPisPatchStride));
            float weighted_horizontal = 0.0F;
            float weighted_vertical = 0.0F;
            float weight_sum = 0.0F;
            for (int patch_y = start_y; patch_y <= end_y; ++patch_y) {
                for (int patch_x = start_x; patch_x <= end_x; ++patch_x) {
                    const std::size_t index =
                        static_cast<std::size_t>(patch_y) * sparse.width +
                        static_cast<std::size_t>(patch_x);
                    const float horizontal = sparse.horizontal[index];
                    const float vertical = sparse.vertical[index];
                    const float target_x = std::clamp(
                        static_cast<float>(x) + horizontal, 0.0F, maximum_x);
                    const float target_y = std::clamp(
                        static_cast<float>(y) + vertical, 0.0F, maximum_y);
                    const float sampled =
                        bilinearSample(target.gray, target_x, target_y);
                    const float residual =
                        (sampled - source.gray.at(x, y)) * 255.0F;
                    const float weight = 1.0F / std::max(1.0F, std::abs(residual));
                    weighted_horizontal += horizontal * weight;
                    weighted_vertical += vertical * weight;
                    weight_sum += weight;
                }
            }
            if (weight_sum > 0.0F) {
                output.horizontal.at(x, y) = weighted_horizontal / weight_sum;
                output.vertical.at(x, y) = weighted_vertical / weight_sum;
            }
        }
    }
    return output;
}

void productBackwardSearch(const GrayMask& source,
                           const GrayMask& target,
                           const Plane& gradient_x,
                           const Plane& gradient_y,
                           const std::vector<PatchTensor>& tensors,
                           int direction,
                           int scale,
                           SparseFlow* flow) {
    if (flow == nullptr || flow->width == 0 || flow->height == 0) {
        return;
    }

    const float horizontal_limit =
        std::ldexp(kBaseHorizontalFlowLimit, scale);
    const auto inverseErrorWeight = [](float error) {
        return static_cast<float>(
            1.0 / std::max(1.0, static_cast<double>(error)));
    };

    // PISBwdCPU 从右下向左上遍历稀疏网格，因此右侧和下方候选已经更新。
    // 最后一列环绕到仍只有正向结果的第一列，从而保留全景的水平周期边界。
    for (std::size_t reverse_y = flow->height; reverse_y > 0; --reverse_y) {
        const std::size_t patch_y = reverse_y - 1;
        for (std::size_t reverse_x = flow->width; reverse_x > 0;
             --reverse_x) {
            const std::size_t patch_x = reverse_x - 1;
            const std::size_t index = patch_y * flow->width + patch_x;
            PatchTensor tensor = tensors[index];
            std::swap(tensor.sum_x, tensor.sum_y);

            const float current_horizontal = flow->horizontal[index];
            const float current_vertical = flow->vertical[index];
            const PatchStatistics current = evaluatePatch(
                source, target, gradient_x, gradient_y, tensor, patch_x,
                patch_y, current_horizontal, current_vertical);
            float comparison_error = current.error;

            std::array<float, 3> weights{};
            std::array<float, 3> horizontal_values{};
            std::array<float, 3> vertical_values{};
            std::size_t candidate_count = 1;
            weights[0] = inverseErrorWeight(comparison_error);
            horizontal_values[0] = current_horizontal;
            vertical_values[0] = current_vertical;

            const auto considerNeighbor =
                [&](float candidate_horizontal, float candidate_vertical) {
                    const PatchStatistics candidate = evaluatePatch(
                        source, target, gradient_x, gradient_y, tensor,
                        patch_x, patch_y, candidate_horizontal,
                        candidate_vertical);
                    if (!candidate.valid ||
                        std::abs(candidate_horizontal) > horizontal_limit ||
                        static_cast<float>(direction) * candidate_vertical <
                            -kBaseHorizontalFlowLimit) {
                        return;
                    }

                    const float error_increase =
                        candidate.error - comparison_error;
                    if (error_increase > kNeighborhoodAbsoluteError &&
                        error_increase >
                            comparison_error *
                                kNeighborhoodRelativeError) {
                        return;
                    }

                    // 只有在金字塔第 1 层且匹配很强时，有效邻居才能挽救当前无效
                    // patch；产品实现对每个当前有效 patch 都会绕过该条件。
                    if (!current.valid &&
                        !(scale == 1 && candidate.error < 80.0F)) {
                        return;
                    }

                    if (comparison_error - candidate.error >=
                        comparison_error * kNeighborhoodRelativeError) {
                        candidate_count = 0;
                        comparison_error = candidate.error;
                    }
                    weights[candidate_count] =
                        inverseErrorWeight(candidate.error);
                    horizontal_values[candidate_count] =
                        candidate_horizontal;
                    vertical_values[candidate_count] = candidate_vertical;
                    ++candidate_count;
                };

            const std::size_t right_x =
                patch_x + 1 < flow->width ? patch_x + 1 : 0;
            const std::size_t right = patch_y * flow->width + right_x;
            considerNeighbor(flow->horizontal[right], flow->vertical[right]);
            if (patch_y + 1 < flow->height) {
                const std::size_t below = index + flow->width;
                considerNeighbor(flow->horizontal[below],
                                 flow->vertical[below]);
            }

            float weight_sum = 0.0F;
            float weighted_horizontal = 0.0F;
            float weighted_vertical = 0.0F;
            for (std::size_t candidate_index = 0;
                 candidate_index < candidate_count; ++candidate_index) {
                const float weight = weights[candidate_index];
                weight_sum += weight;
                weighted_horizontal +=
                    weight * horizontal_values[candidate_index];
                weighted_vertical +=
                    weight * vertical_values[candidate_index];
            }
            if (weight_sum >= kNeighborhoodWeightEpsilon) {
                flow->horizontal[index] = weighted_horizontal / weight_sum;
                flow->vertical[index] = weighted_vertical / weight_sum;
            }
        }
    }
}

DenseFlow estimateOneDirection(const std::vector<GrayMask>& source_pyramid,
                               const std::vector<GrayMask>& target_pyramid,
                               int direction) {
    DenseFlow dense;
    for (int scale = static_cast<int>(source_pyramid.size()) - 1;
         scale >= 0; --scale) {
        const GrayMask& source = source_pyramid[static_cast<std::size_t>(scale)];
        const GrayMask& target = target_pyramid[static_cast<std::size_t>(scale)];
        if (dense.horizontal.values.empty()) {
            dense = {Plane(source.gray.width, source.gray.height),
                     Plane(source.gray.width, source.gray.height)};
        } else {
            dense = resizeFlow(dense, source.gray.width, source.gray.height,
                               2.0F, 2.0F);
        }
        const auto gradients = sobelGradient(source);
        const std::size_t patch_width =
            (source.gray.width - kPisPatchSize) / kPisPatchStride + 1;
        const std::size_t patch_height =
            (source.gray.height - kPisPatchSize) / kPisPatchStride + 1;
        const std::vector<PatchTensor> tensors = computePatchTensors(
            gradients.first, gradients.second, patch_width, patch_height);
        SparseFlow sparse = productForwardSearch(
            source, target, gradients.first, gradients.second, tensors, dense,
            patch_width, patch_height, direction, scale);
        productBackwardSearch(source, target, gradients.first,
                              gradients.second, tensors, direction, scale,
                              &sparse);
        dense = densify(source, target, sparse);
    }
    return dense;
}

Plane removeHorizontalBorder(const Plane& source,
                             std::size_t border_each_side,
                             std::size_t output_width) {
    Plane output(output_width, source.height);
    for (std::size_t y = 0; y < source.height; ++y) {
        std::copy_n(source.values.begin() +
                        static_cast<std::ptrdiff_t>(y * source.width +
                                                    border_each_side),
                    output_width,
                    output.values.begin() +
                        static_cast<std::ptrdiff_t>(y * output_width));
    }
    return output;
}

std::size_t boxReflectCoordinate(std::ptrdiff_t coordinate,
                                    std::size_t length) {
    if (length <= 1) {
        return 0;
    }
    const std::ptrdiff_t size = static_cast<std::ptrdiff_t>(length);
    while (coordinate < 0 || coordinate >= size) {
        coordinate = coordinate < 0 ? -coordinate : coordinate;
        if (coordinate >= size) {
            coordinate = size * 2 - coordinate - 1;
        }
    }
    return static_cast<std::size_t>(coordinate);
}

Plane mergeAndFilterComponent(const Plane& firstToSecond,
                              const Plane& secondToFirst,
                              bool apply_filter) {
    Plane output(firstToSecond.width, firstToSecond.height);
    if (!apply_filter) {
        for (std::size_t index = 0; index < output.values.size(); ++index) {
            output.values[index] =
                (firstToSecond.values[index] -
                 secondToFirst.values[index]) * 0.5F;
        }
        return output;
    }

    // boxfilterX 读取两张方向纹理并累加其差值的一半；全景 X 边界只做一次
    // 周期环绕。
    Plane temporary(firstToSecond.width, firstToSecond.height);
    const std::ptrdiff_t width =
        static_cast<std::ptrdiff_t>(firstToSecond.width);
    for (std::size_t y = 0; y < firstToSecond.height; ++y) {
        for (std::size_t x = 0; x < firstToSecond.width; ++x) {
            float sum = 0.0F;
            for (int offset = -2; offset <= 2; ++offset) {
                std::ptrdiff_t coordinate =
                    static_cast<std::ptrdiff_t>(x) + offset;
                if (coordinate < 0) {
                    coordinate += width;
                } else if (coordinate >= width) {
                    coordinate -= width;
                }
                const std::size_t sx =
                    static_cast<std::size_t>(coordinate);
                sum += (firstToSecond.at(sx, y) -
                        secondToFirst.at(sx, y)) * 0.5F;
            }
            temporary.at(x, y) = sum * 0.2F;
        }
    }

    // boxfilterY 使用 DJI 的不对称重复反射：-1 映射到 1，height 映射到
    // height-1。
    for (std::size_t y = 0; y < firstToSecond.height; ++y) {
        for (std::size_t x = 0; x < firstToSecond.width; ++x) {
            float sum = 0.0F;
            for (int offset = -2; offset <= 2; ++offset) {
                const std::size_t sy = boxReflectCoordinate(
                    static_cast<std::ptrdiff_t>(y) + offset,
                    firstToSecond.height);
                sum += temporary.at(x, sy);
            }
            output.at(x, y) = sum * 0.2F;
        }
    }
    return output;
}

DenseFlow mergeProductFlow(const DenseFlow& firstToSecond,
                           const DenseFlow& secondToFirst,
                           bool apply_filter) {
    return {
        mergeAndFilterComponent(firstToSecond.horizontal,
                                secondToFirst.horizontal, apply_filter),
        mergeAndFilterComponent(firstToSecond.vertical,
                                secondToFirst.vertical, apply_filter)};
}

Flow packFlowField(const DenseFlow& flow) {
    Flow output;
    output.width = flow.horizontal.width;
    output.height = flow.horizontal.height;
    output.row_stride = output.width * 2;
    output.values.resize(output.row_stride * output.height);
    for (std::size_t y = 0; y < output.height; ++y) {
        for (std::size_t x = 0; x < output.width; ++x) {
            output.values[y * output.row_stride + x * 2] =
                flow.horizontal.at(x, y);
            output.values[y * output.row_stride + x * 2 + 1] =
                flow.vertical.at(x, y);
        }
    }
    return output;
}

Flow scaleToInput(const DenseFlow& product_flow,
                       std::size_t width,
                       std::size_t height) {
    const DenseFlow resized = resizeFlow(
        product_flow, width, height,
        static_cast<float>(width) /
            static_cast<float>(product_flow.horizontal.width),
        static_cast<float>(height) /
            static_cast<float>(product_flow.horizontal.height));
    return packFlowField(resized);
}

struct FlowSampleAxis {
    std::size_t first, second;
    float fraction;
};

FlowSampleAxis flowSampleAxis(float normalized, std::size_t extent) {
    const float source = std::fma(normalized, static_cast<float>(extent), -0.5F);
    const float clamped = std::clamp(source, 0.0F, static_cast<float>(extent - 1));
    const auto first = static_cast<std::size_t>(std::floor(clamped));
    return {first, std::min(first + 1, extent - 1),
            clamped - static_cast<float>(first)};
}

std::array<float, 2> sampleFlowNormalized(const FlowView& flow,
                                        const FlowSampleAxis& horizontal,
                                        const FlowSampleAxis& vertical) {
    const auto x0 = horizontal.first, x1 = horizontal.second;
    const auto y0 = vertical.first, y1 = vertical.second;
    const float tx = horizontal.fraction, ty = vertical.fraction;
    std::array<float, 2> output{};
    for (std::size_t channel = 0; channel < 2; ++channel) {
        const float top_left =
            flow.data[y0 * flow.row_stride + x0 * 2 + channel];
        const float top_right =
            flow.data[y0 * flow.row_stride + x1 * 2 + channel];
        const float bottom_left =
            flow.data[y1 * flow.row_stride + x0 * 2 + channel];
        const float bottom_right =
            flow.data[y1 * flow.row_stride + x1 * 2 + channel];
        const float top = std::fma(top_right - top_left, tx, top_left);
        const float bottom = std::fma(bottom_right - bottom_left, tx, bottom_left);
        output[channel] = std::fma(bottom - top, ty, top);
    }
    return output;
}

template <std::size_t fixedChannels>
void sampleImageAtCenter(const View& image,
                         float center_x,
                         float center_y,
                         std::uint8_t* destination) {
    const std::size_t channels = fixedChannels ? fixedChannels : channelCount(image.format);
    const float pixel_x = std::clamp(
        center_x - 0.5F, 0.0F, static_cast<float>(image.width - 1));
    const float pixel_y = std::clamp(
        center_y - 0.5F, 0.0F, static_cast<float>(image.height - 1));
    const std::size_t x0 = static_cast<std::size_t>(std::floor(pixel_x));
    const std::size_t y0 = static_cast<std::size_t>(std::floor(pixel_y));
    const std::size_t x1 = std::min(x0 + 1, image.width - 1);
    const std::size_t y1 = std::min(y0 + 1, image.height - 1);
    const float tx = pixel_x - static_cast<float>(x0);
    const float ty = pixel_y - static_cast<float>(y0);
    const std::uint8_t* row0 = image.data + y0 * image.row_stride;
    const std::uint8_t* row1 = image.data + y1 * image.row_stride;
#if defined(__aarch64__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
    if constexpr (fixedChannels == 4) {
        // Four independent physical channels, preserving scalar FMA order.
        // memcpy handles unaligned RGBA/BGRA input without reading padding.
        const auto load = [](const std::uint8_t* pixel) {
            std::uint32_t packed;
            std::memcpy(&packed, pixel, sizeof(packed));
            return vcvtq_f32_u32(vmovl_u16(vget_low_u16(vmovl_u8(vcreate_u8(packed)))));
        };
        const auto a = load(row0 + x0 * 4), b = load(row0 + x1 * 4);
        const auto c = load(row1 + x0 * 4), d = load(row1 + x1 * 4);
        const auto top = vfmaq_n_f32(a, vsubq_f32(b, a), tx);
        const auto bottom = vfmaq_n_f32(c, vsubq_f32(d, c), tx);
        const auto value = vfmaq_n_f32(top, vsubq_f32(bottom, top), ty);
        const auto clamped = vmaxq_f32(vdupq_n_f32(0), vminq_f32(vdupq_n_f32(255), value));
        // FCVTAU rounds ties away from zero, matching positive std::lround.
        const auto words = vmovn_u32(vcvtaq_u32_f32(clamped));
        const auto bytes = vmovn_u16(vcombine_u16(words, words));
        const auto packed = vget_lane_u32(vreinterpret_u32_u8(bytes), 0);
        std::memcpy(destination, &packed, sizeof(packed));
        return;
    }
#endif
    for (std::size_t channel = 0; channel < channels; ++channel) {
        const float top = std::fma(
            (static_cast<float>(row0[x1 * channels + channel]) -
             static_cast<float>(row0[x0 * channels + channel])), tx,
            static_cast<float>(row0[x0 * channels + channel]));
        const float bottom = std::fma(
            (static_cast<float>(row1[x1 * channels + channel]) -
             static_cast<float>(row1[x0 * channels + channel])), tx,
            static_cast<float>(row1[x0 * channels + channel]));
        destination[channel] = static_cast<std::uint8_t>(std::lround(
            std::clamp(std::fma(bottom - top, ty, top), 0.0F, 255.0F)));
    }
}

Status validateGeometry(const View& first,
                        const View& second,
                        const PisFlowOptions& options,
                        std::size_t* computationWidth,
                        std::size_t* computationHeight,
                        std::size_t* border) {
    const Status first_status = first.validate();
    if (!first_status) {
        return std::move(first_status).error();
    }
    const Status second_status = second.validate();
    if (!second_status) {
        return std::move(second_status).error();
    }
    if (first.width != second.width || first.height != second.height) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                             "PIS 光流的两张输入必须具有相同尺寸");
    }
    if (first.format != second.format) {
        return makeError(domain::contracts, ErrorCode::invalidFormat,
                             "PIS 光流的两张输入必须具有相同像素格式");
    }
    if (options.coarsestScale != 1 && options.coarsestScale != 2) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            "DJI PIS coarsestScale must be the recovered value 1 or 2");
    }
    *computationHeight = options.coarsestScale == 2
                              ? kPisLargeFlowHeight
                              : kPisDefaultFlowHeight;
    if (productOverflows(first.width, *computationHeight)) {
        return makeError(domain::contracts, ErrorCode::outOfBounds,
                             "PIS computation width overflows");
    }
    *computationWidth = first.width * *computationHeight / first.height;
    const std::size_t border_factor =
        (*computationHeight * 69U) >> 10U;
    if (productOverflows(border_factor, kPisPatchSize)) {
        return makeError(domain::contracts, ErrorCode::outOfBounds,
                             "PIS horizontal border overflows");
    }
    *border = border_factor * kPisPatchSize;
    if (*computationWidth == 0 || (*border & 1U) != 0U) {
        return makeError(domain::contracts, ErrorCode::unsupported,
                             "input aspect ratio cannot form DJI's PIS grid");
    }
    std::size_t level_width = *computationWidth + *border;
    std::size_t level_height = *computationHeight;
    for (int scale = 0; scale <= options.coarsestScale; ++scale) {
        if (level_width < kPisPatchSize ||
            level_height < kPisPatchSize) {
            return makeError(domain::contracts, ErrorCode::unsupported,
                "input aspect ratio is too narrow for DJI's 8x8 PIS patches");
        }
        level_width /= 2;
        level_height /= 2;
    }
    if (productOverflows(first.width, 2) ||
        productOverflows(first.width * 2, first.height)) {
        return makeError(domain::contracts, ErrorCode::outOfBounds,
                             "PIS output flow allocation overflows");
    }
    return success();
}

}  // namespace

PisTemporalState::PisTemporalState()
    : impl_(std::make_unique<Impl>()) {}

PisTemporalState::~PisTemporalState() = default;

PisTemporalState::PisTemporalState(
    PisTemporalState&&) noexcept = default;

PisTemporalState& PisTemporalState::operator=(
    PisTemporalState&&) noexcept = default;

void PisTemporalState::reset() {
    impl_ = std::make_unique<Impl>();
}

bool PisTemporalState::initialized() const noexcept {
    return impl_ != nullptr && impl_->initialized;
}

Status Flow::validate() const {
    const Status view_status = view().validate();
    if (!view_status) {
        return std::move(view_status).error();
    }
    if (productOverflows(row_stride, height) ||
        values.size() < row_stride * height) {
        return makeError(domain::contracts, ErrorCode::outOfBounds,
                             "owning flow storage is smaller than its layout");
    }
    return success();
}

namespace {

DownsampledColor readPreparedLow(View image) {
    DownsampledColor output;
    for (std::size_t channel = 0; channel < output.channels.size(); ++channel) {
        output.channels[channel] = extractImageChannel(image, channel);
    }
    return output;
}

Result<BidirectionalFlow> estimatePisFlowCore(
    const View& first,
    const View& second,
    const View* first_prepared_low,
    const View* second_prepared_low,
    PisFlowOptions options,
    PisTemporalState::Impl* temporal_state) {
    std::size_t computationWidth = 0;
    std::size_t computationHeight = 0;
    std::size_t border = 0;
    const Status geometry_status = validateGeometry(
        first, second, options, &computationWidth, &computationHeight,
        &border);
    if (!geometry_status) {
        return std::move(geometry_status).error();
    }
    if (temporal_state != nullptr) {
        const Status temporal_status = validateTemporalStateGeometry(
            *temporal_state, first, second, computationWidth,
            computationHeight, border, options.coarsestScale);
        if (!temporal_status) {
            return std::move(temporal_status).error();
        }
    }

    DownsampledColor first_color;
    DownsampledColor second_color;
    if (first_prepared_low != nullptr || second_prepared_low != nullptr) {
        if (first_prepared_low == nullptr || second_prepared_low == nullptr) {
            return makeError(domain::contracts, ErrorCode::invalidArgument,
                "PIS prepared low 必须同时提供两张纹理");
        }
        const Status first_low_status = first_prepared_low->validate();
        if (!first_low_status) {
            return std::move(first_low_status).error();
        }
        const Status second_low_status = second_prepared_low->validate();
        if (!second_low_status) {
            return std::move(second_low_status).error();
        }
        if (first_prepared_low->width != computationWidth ||
            first_prepared_low->height != computationHeight ||
            second_prepared_low->width != computationWidth ||
            second_prepared_low->height != computationHeight) {
            return makeError(domain::contracts, ErrorCode::invalidArgument,
                "PIS prepared low 尺寸必须精确匹配产品计算网格");
        }
        if (first_prepared_low->format != first.format ||
            second_prepared_low->format != second.format ||
            first.format != second.format ||
            (first.format != ChannelOrder::rgba &&
             first.format != ChannelOrder::bgra)) {
            return makeError(domain::contracts, ErrorCode::invalidFormat,
                "PIS prepared low 必须与 full U/D 使用相同的 RGBA8/BGRA8 格式");
        }
        first_color = readPreparedLow(*first_prepared_low);
        second_color = readPreparedLow(*second_prepared_low);
    } else {
        first_color = antiAliasingDownsample(
            first, computationWidth, computationHeight);
        second_color = antiAliasingDownsample(
            second, computationWidth, computationHeight);
    }
    GrayMask first_base = convertDownsampledColor(
        first_color, options.useAlphaMask);
    GrayMask second_base = convertDownsampledColor(
        second_color, options.useAlphaMask);
    const std::size_t border_each_side = border / 2;
    DownsampledColor first_temporal_color;
    DownsampledColor second_temporal_color;
    if (temporal_state != nullptr) {
        first_temporal_color = addHorizontalWrap(
            std::move(first_color), border_each_side);
        second_temporal_color = addHorizontalWrap(
            std::move(second_color), border_each_side);
    }
    first_base = addHorizontalWrap(std::move(first_base), border_each_side);
    second_base = addHorizontalWrap(std::move(second_base), border_each_side);
    const std::vector<GrayMask> first_pyramid =
        buildPyramid(std::move(first_base), options.coarsestScale);
    const std::vector<GrayMask> second_pyramid =
        buildPyramid(std::move(second_base), options.coarsestScale);

    // Studio 分别以 cur_dir=-1 和 cur_dir=+1 分派两个 PIS 方向。
#if defined(PANO_TEST_SERIAL_DIRECTIONS)
    DenseFlow forward = estimateOneDirection(first_pyramid, second_pyramid, -1);
    DenseFlow backward = estimateOneDirection(second_pyramid, first_pyramid, 1);
#else
    // Directions only read the completed pyramids and own all search state.
    // Join before touching the shared temporal history; never parallelize the
    // dependency-ordered patch propagation within a direction.
    auto forwardTask = std::async(std::launch::async, [&] {
        platforms::host::applyWorkerQosClass();
        return estimateOneDirection(first_pyramid, second_pyramid, -1);
    });
    DenseFlow backward = estimateOneDirection(second_pyramid, first_pyramid, 1);
    DenseFlow forward = forwardTask.get();
#endif
    if (temporal_state != nullptr) {
        applyProductTemporalFilter(
            &forward, &backward,
            first_temporal_color, second_temporal_color,
            first, second, computationWidth, computationHeight, border,
            options.coarsestScale, temporal_state);
    }
    forward.horizontal = removeHorizontalBorder(
        forward.horizontal, border_each_side, computationWidth);
    forward.vertical = removeHorizontalBorder(
        forward.vertical, border_each_side, computationWidth);
    backward.horizontal = removeHorizontalBorder(
        backward.horizontal, border_each_side, computationWidth);
    backward.vertical = removeHorizontalBorder(
        backward.vertical, border_each_side, computationWidth);

    const DenseFlow alignment = mergeProductFlow(
        forward, backward, options.applyProductFilter);

    BidirectionalFlow result;
    result.firstToSecondGrid = toFlowBuffer(packFlowField(forward));
    result.secondToFirstGrid = toFlowBuffer(packFlowField(backward));
    result.alignmentGrid = toFlowBuffer(packFlowField(alignment));
    if (options.materializeDiagnosticFields) {
        result.firstToSecond =
            toFlowBuffer(scaleToInput(forward, first.width, first.height));
        result.secondToFirst =
            toFlowBuffer(scaleToInput(backward, first.width, first.height));
        result.alignment =
            toFlowBuffer(scaleToInput(alignment, first.width, first.height));
    }
    result.computationWidth = computationWidth;
    result.computationHeight = computationHeight;
    result.horizontalBorder = border;
    result.flowScaleW =
        static_cast<float>(first.width) /
        static_cast<float>(computationWidth);
    result.flowScaleH =
        static_cast<float>(first.height) /
        static_cast<float>(computationHeight);
    return result;
}

}  // 命名空间

Result<BidirectionalFlow> estimatePisFlowFromViews(
    const View& first,
    const View& second,
    PisFlowOptions options,
    PisTemporalState* temporal_state) {
    PisTemporalState::Impl* state = nullptr;
    if (temporal_state != nullptr) {
        if (PisTemporalAccess::of(*temporal_state) == nullptr) {
            PisTemporalAccess::of(*temporal_state) =
                std::make_unique<PisTemporalState::Impl>();
        }
        state = PisTemporalAccess::of(*temporal_state).get();
    }
    return estimatePisFlowCore(
        first, second, nullptr, nullptr, options, state);
}

Result<BidirectionalFlow> estimatePisFlowWithPreparedLowFromViews(
    const View& first,
    const View& second,
    const View& first_low,
    const View& second_low,
    PisFlowOptions options,
    PisTemporalState* temporal_state) {
    PisTemporalState::Impl* state = nullptr;
    if (temporal_state != nullptr) {
        if (PisTemporalAccess::of(*temporal_state) == nullptr) {
            PisTemporalAccess::of(*temporal_state) =
                std::make_unique<PisTemporalState::Impl>();
        }
        state = PisTemporalAccess::of(*temporal_state).get();
    }
    return estimatePisFlowCore(
        first, second, &first_low, &second_low, options, state);
}

Result<WarpedPairInternal> warpFlowAlignedPairFromViews(
    const View& upper,
    const View& lower,
    const FlowView& upper_to_lower,
    FlowWarpOptions options) {
    const Status upper_status = upper.validate();
    if (!upper_status) {
        return std::move(upper_status).error();
    }
    const Status lower_status = lower.validate();
    if (!lower_status) {
        return std::move(lower_status).error();
    }
    const Status flow_status = upper_to_lower.validate();
    if (!flow_status) {
        return std::move(flow_status).error();
    }
    if (upper.width != lower.width || upper.height != lower.height ||
        upper.format != lower.format) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            "DJI flow warp inputs must have identical dimensions and formats");
    }
    if (!std::isfinite(options.scaleFactorW) ||
        !std::isfinite(options.scaleFactorH) ||
        options.scaleFactorW <= 0.0F ||
        options.scaleFactorH <= 0.0F) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            "DJI flow warp scale factors must be finite and positive");
    }
    if (upper.width > static_cast<std::size_t>(
                          std::numeric_limits<std::int32_t>::max()) ||
        upper.height > static_cast<std::size_t>(
                           std::numeric_limits<std::int32_t>::max())) {
        return makeError(domain::contracts, ErrorCode::outOfBounds,
                             "DJI flow warp image dimensions exceed int32");
    }

    auto upper_allocated = Image::allocate(
        upper.width, upper.height, upper.format);
    if (!upper_allocated) {
        return std::move(upper_allocated).error();
    }
    auto lower_allocated = Image::allocate(
        lower.width, lower.height, lower.format);
    if (!lower_allocated) {
        return std::move(lower_allocated).error();
    }
    WarpedPairInternal output{
        std::move(upper_allocated).value(),
        std::move(lower_allocated).value()};
    const float width = static_cast<float>(upper.width);
    const float height = static_cast<float>(upper.height);

    // Normalized coordinates and grid neighbors depend on the output column,
    // not on the current row or flow values. Preserve the original division and
    // clamp/floor arithmetic, but perform it once per column rather than pixel.
    struct WarpColumn {
        float normalized;
        FlowSampleAxis sample;
    };
    std::vector<WarpColumn> columns(upper.width);
    for (std::size_t x = 0; x < upper.width; ++x) {
        const float u = (static_cast<float>(x) + 0.5F) / width;
        columns[x] = {u, flowSampleAxis(u, upper_to_lower.width)};
    }

    std::atomic<bool> invalidFlow{false};
    // Dispatch pixel layout once: a fixed channel count lets the compiler
    // unroll independent bilinear samples without changing their FMA/rounding.
    const auto warp = [&]<std::size_t fixedChannels>() {
        const std::size_t channels =
            fixedChannels ? fixedChannels : channelCount(upper.format);
        platforms::host::parallelForRows(upper.height, [&](std::size_t begin,
                                                           std::size_t end) {
            for (std::size_t y = begin; y < end; ++y) {
                const float t = (static_cast<float>(y) + 0.5F) / height;
                const auto vertical = flowSampleAxis(t, upper_to_lower.height);
                for (std::size_t x = 0; x < upper.width; ++x) {
                    const float u = columns[x].normalized;
                    const std::array<float, 2> flow =
                        sampleFlowNormalized(upper_to_lower, columns[x].sample, vertical);
                    if (!std::isfinite(flow[0]) || !std::isfinite(flow[1])) {
                        invalidFlow.store(true, std::memory_order_relaxed);
                        continue;
                    }

                    std::uint8_t* upper_pixel = output.upper.pixels.data() +
                                                y * output.upper.row_stride + x * channels;
                    std::uint8_t* lower_pixel = output.lower.pixels.data() +
                                                y * output.lower.row_stride + x * channels;

                    // FlowResizeWithRGBAWarpFragment 先在像素中心坐标中检查范围，再为
                    // 纹理采样器做归一化。
                    // Explicit contraction matches the Metal oracle on every
                    // compiler; GCC and Clang otherwise choose different FMA terms.
                    float upper_center_y =
                        std::fma(-options.scaleFactorH, flow[1], height) * t;
                    if (upper_center_y >= 0.0F && upper_center_y < height) {
                        float upper_center_x =
                            std::fma(width, u, (options.scaleFactorH * flow[0]) * (-t));
                        if (upper_center_x < 0.0F) {
                            upper_center_x += width;
                        }
                        if (upper_center_x >= width) {
                            upper_center_x -= width;
                        }
                        sampleImageAtCenter<fixedChannels>(upper, upper_center_x,
                                                           upper_center_y, upper_pixel);
                    } else {
                        std::fill_n(upper_pixel, channels, std::uint8_t{0});
                    }

                    const float one_minus_t = 1.0F - t;
                    float lower_center_y =
                        std::fma(height, t, (options.scaleFactorW * flow[1]) * one_minus_t);
                    if (lower_center_y >= 0.0F && lower_center_y < height) {
                        float lower_center_x =
                            std::fma(width, u, (options.scaleFactorW * flow[0]) * one_minus_t);
                        if (lower_center_x < 0.0F) {
                            lower_center_x += width;
                        }
                        if (lower_center_x >= width) {
                            lower_center_x -= width;
                        }
                        sampleImageAtCenter<fixedChannels>(lower, lower_center_x,
                                                           lower_center_y, lower_pixel);
                    } else {
                        std::fill_n(lower_pixel, channels, std::uint8_t{0});
                    }
                }
            }
        });
    };
    switch (channelCount(upper.format)) {
    case 4:
        warp.template operator()<4>();
        break;
    case 3:
        warp.template operator()<3>();
        break;
    default:
        warp.template operator()<0>();
        break;
    }
    if (invalidFlow.load(std::memory_order_relaxed)) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "DJI flow warp field contains a non-finite value");
    }
    return output;
}

Result<WarpedPairInternal> warpFlowAlignedPairFromViews(
    const View& upper,
    const View& lower,
    const BidirectionalFlow& flow) {
    const Status grid_status = flow.alignmentGrid.span().validate();
    if (!grid_status) {
        return std::move(grid_status).error();
    }
    if (flow.computationWidth != flow.alignmentGrid.width ||
        flow.computationHeight != flow.alignmentGrid.height) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            "DJI PIS product flow geometry and grid dimensions differ");
    }
    return warpFlowAlignedPairFromViews(
        upper, lower, toFlowView(flow.alignmentGrid.span()),
        {flow.flowScaleW, flow.flowScaleH});
}

Result<platforms::host::WarpedMaskBoundaries> updateWarpedMaskBoundariesFromViews(
    const View& upper,
    const View& lower,
    float coverage_threshold) {
    const Status upper_status = upper.validate();
    if (!upper_status) {
        return std::move(upper_status).error();
    }
    const Status lower_status = lower.validate();
    if (!lower_status) {
        return std::move(lower_status).error();
    }
    if (upper.width != lower.width || upper.height != lower.height ||
        upper.format != lower.format || !hasAlpha(upper.format)) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            "DJI warp 掩码刷新要求两张同尺寸、同格式的四通道 alpha 图像");
    }
    if (!std::isfinite(coverage_threshold) ||
        coverage_threshold < 0.0F || coverage_threshold > 1.0F ||
        upper.height > static_cast<std::size_t>(
                           std::numeric_limits<std::int32_t>::max())) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            "DJI warp 掩码覆盖阈值或图像高度无效");
    }

    platforms::host::WarpedMaskBoundaries output;
    output.firstImageLastValidRow.assign(
        upper.width, static_cast<std::int32_t>(upper.height - 1));
    output.secondImageFirstValidRow.assign(upper.width, 0);
    const auto scan_columns = [&](std::size_t begin,std::size_t end) {
    for (std::size_t x = begin; x < end; ++x) {
        // imageR/lower 的有效区朝向底部。着色器自底向上扫描，遇到首个低于
        // 阈值的 alpha 后保存 y + 1。
        for (std::size_t y = lower.height; y-- > 0;) {
            const float alpha = static_cast<float>(
                lower.data[y * lower.row_stride + x * 4 + 3]) / 255.0F;
            if (alpha < coverage_threshold) {
                output.secondImageFirstValidRow[x] =
                    static_cast<std::int32_t>(y + 1);
                break;
            }
        }

        // imageL/upper 的有效区朝向顶部。首个低于阈值的样本映射到前一行，
        // 并按产品规则钳制到零。
        for (std::size_t y = 0; y < upper.height; ++y) {
            const float alpha = static_cast<float>(
                upper.data[y * upper.row_stride + x * 4 + 3]) / 255.0F;
            if (alpha < coverage_threshold) {
                output.firstImageLastValidRow[x] = y == 0
                    ? 0
                    : static_cast<std::int32_t>(y - 1);
                break;
            }
        }
    }
    };
    if (upper.width >= 256 && upper.height >= 128)
        platforms::host::parallelForRows(upper.width,scan_columns);
    else
        scan_columns(0,upper.width);
    return output;
}

// ---- 公开入口：在这里做一次 ImageSpan/View 与 Image/ImageBuffer 的转换 ----

Result<BidirectionalFlow> estimatePisFlow(
    const platforms::host::ImageSpan& first,
    const platforms::host::ImageSpan& second, PisFlowOptions options,
    PisTemporalState* temporalState) {
    Result<View> a = toView(first);
    if (!a) return std::move(a).error();
    Result<View> b = toView(second);
    if (!b) return std::move(b).error();
    return estimatePisFlowFromViews(a.value(), b.value(), options,
                                    temporalState);
}

Result<BidirectionalFlow> estimatePisFlowWithPreparedLow(
    const platforms::host::ImageSpan& first,
    const platforms::host::ImageSpan& second,
    const platforms::host::ImageSpan& firstLow,
    const platforms::host::ImageSpan& secondLow, PisFlowOptions options,
    PisTemporalState* temporalState) {
    Result<View> a = toView(first);
    if (!a) return std::move(a).error();
    Result<View> b = toView(second);
    if (!b) return std::move(b).error();
    Result<View> c = toView(firstLow);
    if (!c) return std::move(c).error();
    Result<View> d = toView(secondLow);
    if (!d) return std::move(d).error();
    return estimatePisFlowWithPreparedLowFromViews(
        a.value(), b.value(), c.value(), d.value(), options, temporalState);
}

Result<FlowWarpedPair> warpFlowAlignedPair(
    const platforms::host::ImageSpan& upper,
    const platforms::host::ImageSpan& lower,
    const platforms::host::FlowSpan& upperToLower, FlowWarpOptions options) {
    Result<View> a = toView(upper);
    if (!a) return std::move(a).error();
    Result<View> b = toView(lower);
    if (!b) return std::move(b).error();
    Result<WarpedPairInternal> warped = warpFlowAlignedPairFromViews(
        a.value(), b.value(), toFlowView(upperToLower), options);
    if (!warped) return std::move(warped).error();
    WarpedPairInternal pair = std::move(warped).value();
    return FlowWarpedPair{toImageBuffer(std::move(pair.upper)),
                          toImageBuffer(std::move(pair.lower))};
}

Result<FlowWarpedPair> warpFlowAlignedPair(
    const platforms::host::ImageSpan& upper,
    const platforms::host::ImageSpan& lower, const BidirectionalFlow& flow) {
    Result<View> a = toView(upper);
    if (!a) return std::move(a).error();
    Result<View> b = toView(lower);
    if (!b) return std::move(b).error();
    Result<WarpedPairInternal> warped =
        warpFlowAlignedPairFromViews(a.value(), b.value(), flow);
    if (!warped) return std::move(warped).error();
    WarpedPairInternal pair = std::move(warped).value();
    return FlowWarpedPair{toImageBuffer(std::move(pair.upper)),
                          toImageBuffer(std::move(pair.lower))};
}

Result<platforms::host::WarpedMaskBoundaries> updateWarpedMaskBoundaries(
    const platforms::host::ImageSpan& upper,
    const platforms::host::ImageSpan& lower, float coverageThreshold) {
    Result<View> a = toView(upper);
    if (!a) return std::move(a).error();
    Result<View> b = toView(lower);
    if (!b) return std::move(b).error();
    return updateWarpedMaskBoundariesFromViews(a.value(), b.value(),
                                               coverageThreshold);
}

}  // namespace pano::recipes::studio1211
