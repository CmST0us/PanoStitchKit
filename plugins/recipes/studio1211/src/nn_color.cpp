// NN 颜色增益。
//
// 逐位复刻，按机械变换搬运；原有注释全部保留。内部沿用与光流相同的
// View / Image 表示，只在公开入口与 provider 的 ImageSpan / ImageBuffer
// 转换一次。

#include "pano/recipes/studio1211/multiband.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

#include "multiband_internal.hpp"
#include "nn_color_internal.hpp"
#include "optical_flow_image.hpp"

namespace pano::recipes::studio1211 {
namespace {

constexpr std::size_t kInputWidth = 768;
constexpr std::size_t kInputHeight = 29;
constexpr std::size_t kCircularPadding = 32;
constexpr std::size_t kNetworkWidth = 208;
constexpr std::size_t kOutputWidth = 192;
constexpr std::size_t kOutputCrop = 8;

static_assert(kInputWidth == kDjiNnColorInputWidth);
static_assert(kInputHeight == kDjiNnColorInputHeight);
static_assert(kOutputWidth == kDjiNnColorOutputWidth);
static_assert(kInputHeight == kDjiNnColorOutputHeight);

struct NnColorEmbeddedConv {
    std::size_t weight_offset;
    std::size_t weight_count;
    std::size_t bias_offset;
    std::size_t bias_count;
    std::int32_t input_count;
    std::int32_t output_count;
    std::int32_t kernel_x;
    std::int32_t kernel_y;
    std::int32_t pad_x;
    std::int32_t pad_y;
    std::int32_t group;
    bool relu;
    bool relu6;
};

#include "nn_color_model_data.inc"

static_assert(std::size(kNnColorConvs) == 26,
              "the recovered nn_color graph must contain 26 convolutions");

float parameterAt(std::size_t index) noexcept {
    float value = 0.0F;
    const std::uint32_t bits = kNnColorParameterBits[index];
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

struct Tensor {
    std::size_t channels = 0;
    std::size_t height = 0;
    std::size_t width = 0;
    std::vector<float> values;

    Tensor() = default;

    Tensor(std::size_t channels_value,
           std::size_t height_value,
           std::size_t width_value)
        : channels(channels_value),
          height(height_value),
          width(width_value),
          values(channels_value * height_value * width_value, 0.0F) {}

    float& at(std::size_t channel,
              std::size_t row,
              std::size_t column) noexcept {
        return values[(channel * height + row) * width + column];
    }

    float at(std::size_t channel,
             std::size_t row,
             std::size_t column) const noexcept {
        return values[(channel * height + row) * width + column];
    }
};

Tensor makePaddedInput(const GainTexture& upper,
                       const GainTexture& lower) {
    Tensor output(6, kInputHeight,
                  kInputWidth + 2 * kCircularPadding);
    for (std::size_t row = 0; row < kInputHeight; ++row) {
        for (std::size_t column = 0; column < output.width; ++column) {
            const std::size_t wrapped =
                (column + kInputWidth - kCircularPadding) % kInputWidth;
            const auto& upper_pixel =
                upper.pixels[row * kInputWidth + wrapped];
            const auto& lower_pixel =
                lower.pixels[row * kInputWidth + wrapped];
            for (std::size_t channel = 0; channel < 3; ++channel) {
                output.at(channel, row, column) = upper_pixel[channel];
                output.at(channel + 3, row, column) = lower_pixel[channel];
            }
        }
    }
    return output;
}

Tensor resizeHalfPixel(const Tensor& input,
                       std::size_t output_height,
                       std::size_t output_width) {
    Tensor output(input.channels, output_height, output_width);
    const float scale_y = static_cast<float>(input.height) /
                          static_cast<float>(output_height);
    const float scale_x = static_cast<float>(input.width) /
                          static_cast<float>(output_width);
    for (std::size_t row = 0; row < output_height; ++row) {
        const float source_y =
            (static_cast<float>(row) + 0.5F) * scale_y - 0.5F;
        const auto raw_y0 = static_cast<std::int64_t>(std::floor(source_y));
        const auto raw_y1 = raw_y0 + 1;
        const std::size_t y0 = static_cast<std::size_t>(std::clamp(
            raw_y0, std::int64_t{0},
            static_cast<std::int64_t>(input.height - 1)));
        const std::size_t y1 = static_cast<std::size_t>(std::clamp(
            raw_y1, std::int64_t{0},
            static_cast<std::int64_t>(input.height - 1)));
        const float ty = source_y - std::floor(source_y);
        for (std::size_t column = 0; column < output_width; ++column) {
            const float source_x =
                (static_cast<float>(column) + 0.5F) * scale_x - 0.5F;
            const auto raw_x0 =
                static_cast<std::int64_t>(std::floor(source_x));
            const auto raw_x1 = raw_x0 + 1;
            const std::size_t x0 = static_cast<std::size_t>(std::clamp(
                raw_x0, std::int64_t{0},
                static_cast<std::int64_t>(input.width - 1)));
            const std::size_t x1 = static_cast<std::size_t>(std::clamp(
                raw_x1, std::int64_t{0},
                static_cast<std::int64_t>(input.width - 1)));
            const float tx = source_x - std::floor(source_x);
            for (std::size_t channel = 0; channel < input.channels;
                 ++channel) {
                const float top = input.at(channel, y0, x0) +
                    (input.at(channel, y0, x1) -
                     input.at(channel, y0, x0)) * tx;
                const float bottom = input.at(channel, y1, x0) +
                    (input.at(channel, y1, x1) -
                     input.at(channel, y1, x0)) * tx;
                output.at(channel, row, column) =
                    top + (bottom - top) * ty;
            }
        }
    }
    return output;
}

Tensor convolve(const Tensor& input, std::size_t convolution_index) {
    const NnColorEmbeddedConv& model =
        kNnColorConvs[convolution_index];
    const std::size_t input_channels =
        static_cast<std::size_t>(model.input_count);
    const std::size_t output_channels =
        static_cast<std::size_t>(model.output_count);
    const std::size_t groups = static_cast<std::size_t>(model.group);
    const std::size_t input_per_group = input_channels / groups;
    const std::size_t output_per_group = output_channels / groups;
    const std::size_t kernel_height =
        static_cast<std::size_t>(model.kernel_y);
    const std::size_t kernel_width =
        static_cast<std::size_t>(model.kernel_x);
    Tensor output(output_channels, input.height, input.width);

    for (std::size_t output_channel = 0;
         output_channel < output_channels; ++output_channel) {
        const std::size_t group = output_channel / output_per_group;
        const std::size_t input_begin = group * input_per_group;
        for (std::size_t row = 0; row < input.height; ++row) {
            for (std::size_t column = 0; column < input.width; ++column) {
                float sum = parameterAt(model.bias_offset + output_channel);
                for (std::size_t local_input = 0;
                     local_input < input_per_group; ++local_input) {
                    const std::size_t input_channel =
                        input_begin + local_input;
                    for (std::size_t kernel_row = 0;
                         kernel_row < kernel_height; ++kernel_row) {
                        const std::int64_t source_row =
                            static_cast<std::int64_t>(row) +
                            static_cast<std::int64_t>(kernel_row) -
                            model.pad_y;
                        if (source_row < 0 ||
                            source_row >=
                                static_cast<std::int64_t>(input.height)) {
                            continue;
                        }
                        for (std::size_t kernel_column = 0;
                             kernel_column < kernel_width;
                             ++kernel_column) {
                            const std::int64_t source_column =
                                static_cast<std::int64_t>(column) +
                                static_cast<std::int64_t>(kernel_column) -
                                model.pad_x;
                            if (source_column < 0 ||
                                source_column >=
                                    static_cast<std::int64_t>(input.width)) {
                                continue;
                            }
                            const std::size_t weight_index =
                                (((output_channel * input_per_group +
                                   local_input) * kernel_height + kernel_row) *
                                     kernel_width +
                                 kernel_column);
                            sum += input.at(
                                       input_channel,
                                       static_cast<std::size_t>(source_row),
                                       static_cast<std::size_t>(source_column)) *
                                   parameterAt(model.weight_offset +
                                               weight_index);
                        }
                    }
                }
                if (model.relu6) {
                    sum = std::clamp(sum, 0.0F, 6.0F);
                } else if (model.relu) {
                    sum = std::max(sum, 0.0F);
                }
                output.at(output_channel, row, column) = sum;
            }
        }
    }
    return output;
}

void addInPlace(Tensor& destination, const Tensor& source) {
    for (std::size_t index = 0; index < destination.values.size(); ++index) {
        destination.values[index] += source.values[index];
    }
}

Tensor concatenate(const Tensor& first, const Tensor& second) {
    Tensor output(first.channels + second.channels,
                  first.height, first.width);
    std::copy(first.values.begin(), first.values.end(), output.values.begin());
    std::copy(second.values.begin(), second.values.end(),
              output.values.begin() +
                  static_cast<std::ptrdiff_t>(first.values.size()));
    return output;
}

Tensor sigmoidMask(const Tensor& logits) {
    Tensor output(2, logits.height, logits.width);
    for (std::size_t row = 0; row < logits.height; ++row) {
        for (std::size_t column = 0; column < logits.width; ++column) {
            const float first = 1.0F /
                (1.0F + std::exp(-logits.at(0, row, column)));
            const float second = 1.0F /
                (1.0F + std::exp(-logits.at(1, row, column)));
            output.at(0, row, column) = first;
            output.at(1, row, column) = first * second;
        }
    }
    return output;
}

NnColorModelOutput convertOutput(const Tensor& output) {
    NnColorModelOutput result;
    result.upper_residual.width = kOutputWidth;
    result.upper_residual.height = kInputHeight;
    result.upper_residual.pixels.resize(kOutputWidth * kInputHeight);
    result.lower_residual = result.upper_residual;
    for (std::size_t row = 0; row < kInputHeight; ++row) {
        for (std::size_t column = 0; column < kOutputWidth; ++column) {
            auto& upper = result.upper_residual.pixels[
                row * kOutputWidth + column];
            auto& lower = result.lower_residual.pixels[
                row * kOutputWidth + column];
            for (std::size_t channel = 0; channel < 3; ++channel) {
                upper[channel] = std::tanh(output.at(
                    channel, row, column + kOutputCrop));
                lower[channel] = std::tanh(output.at(
                    channel + 3, row, column + kOutputCrop));
            }
            upper[3] = 1.0F;
            lower[3] = 1.0F;
        }
    }
    return result;
}

Status validateModelInput(const GainTexture& texture,
                          const char* name) {
    const Status status = texture.validate();
    if (!status) return std::move(status).error();
    if (texture.width != kInputWidth || texture.height != kInputHeight) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            std::string(name) +
                " NN-color seam must have the fixed 768x29 model shape");
    }
    return success();
}

using Float4 = std::array<float, 4>;

Float4 sampleRgba8Linear(const View& source,
                         float u,
                         float v) noexcept {
    const float source_x =
        u * static_cast<float>(source.width) - 0.5F;
    const float source_y =
        v * static_cast<float>(source.height) - 0.5F;
    const float floor_x = std::floor(source_x);
    const float floor_y = std::floor(source_y);
    const std::int64_t raw_x0 = static_cast<std::int64_t>(floor_x);
    const std::int64_t raw_y0 = static_cast<std::int64_t>(floor_y);
    const std::int64_t last_x =
        static_cast<std::int64_t>(source.width - 1);
    const std::int64_t last_y =
        static_cast<std::int64_t>(source.height - 1);
    const std::size_t x0 = static_cast<std::size_t>(
        std::clamp(raw_x0, std::int64_t{0}, last_x));
    const std::size_t x1 = static_cast<std::size_t>(
        std::clamp(raw_x0 + 1, std::int64_t{0}, last_x));
    const std::size_t y0 = static_cast<std::size_t>(
        std::clamp(raw_y0, std::int64_t{0}, last_y));
    const std::size_t y1 = static_cast<std::size_t>(
        std::clamp(raw_y0 + 1, std::int64_t{0}, last_y));
    const float tx = source_x - floor_x;
    const float ty = source_y - floor_y;
    const std::uint8_t* p00 =
        source.data + y0 * source.row_stride + x0 * 4;
    const std::uint8_t* p10 =
        source.data + y0 * source.row_stride + x1 * 4;
    const std::uint8_t* p01 =
        source.data + y1 * source.row_stride + x0 * 4;
    const std::uint8_t* p11 =
        source.data + y1 * source.row_stride + x1 * 4;
    Float4 result{};
    constexpr float kInv255 = 1.0F / 255.0F;
    for (std::size_t logical_channel = 0;
         logical_channel < result.size(); ++logical_channel) {
        const std::size_t physical_channel =
            logicalChannelIndex(source.format, logical_channel);
        const float top = static_cast<float>(p00[physical_channel]) +
            (static_cast<float>(p10[physical_channel]) -
             static_cast<float>(p00[physical_channel])) * tx;
        const float bottom = static_cast<float>(p01[physical_channel]) +
            (static_cast<float>(p11[physical_channel]) -
             static_cast<float>(p01[physical_channel])) * tx;
        result[logical_channel] =
            (top + (bottom - top) * ty) * kInv255;
    }
    return result;
}

std::uint8_t quantizeUnorm8(float value) noexcept {
    const float scaled = std::clamp(value, 0.0F, 1.0F) * 255.0F;
    // Metal 的 UNorm 渲染写回采用就近偶数舍入。
    return static_cast<std::uint8_t>(std::nearbyint(scaled));
}

GainTexture copyGainRow(const GainTexture& source,
                           std::size_t row) {
    GainTexture output;
    output.width = source.width;
    output.height = 1;
    const auto begin = source.pixels.begin() +
        static_cast<std::ptrdiff_t>(row * source.width);
    output.pixels.assign(begin, begin +
        static_cast<std::ptrdiff_t>(source.width));
    return output;
}

Status validateNnColorOptions(const NnColorOptions& options) {
    if (options.diffuse.seamHeight !=
            static_cast<std::int32_t>(kInputHeight)) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            "DJI NN-color diffuse seamHeight must be the fixed value 29");
    }
    if (options.diffuse.topRows < 0 ||
        options.diffuse.bottomRows < 0 ||
        options.diffuse.combinedHeight <= 0 ||
        options.diffuse.gain_mode != 0 ||
        !std::isfinite(options.diffuse.fraction_at_end) ||
        !std::isfinite(options.diffuse.chroma_ratio)) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            "DJI NN-color options require finite additive diffusion parameters");
    }
    return success();
}

}  // namespace

Result<std::int32_t> nnColorCompensationHeight(
    std::size_t panorama_height) {
    if (panorama_height == 0 ||
        panorama_height > static_cast<std::size_t>(
                              std::numeric_limits<std::int32_t>::max())) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            "DJI NN-color panorama height must fit a positive signed 32-bit integer");
    }

    // Studio 先做 binary32 乘法，再以 FCVTZS 截断并清除最低位。所有可接受
    // 输入均为正数，因此结果是不大于缩放高度的最大偶数。
    const float scaled =
        static_cast<float>(panorama_height) *
        kDjiNnColorCompensationHeightRatio;
    const std::int32_t truncated = static_cast<std::int32_t>(scaled);
    const std::int32_t even_height = truncated & ~std::int32_t{1};
    if (even_height <= 0) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            "DJI NN-color panorama is too short for a compensation strip");
    }
    return even_height;
}

Result<NnColorOptions> makeNnColorBlendOptions(
    std::size_t panorama_height,
    NnColorBlendPath path) {
    auto compensation = nnColorCompensationHeight(panorama_height);
    if (!compensation) return std::move(compensation).error();

    const auto full_height =
        static_cast<std::int32_t>(panorama_height);
    const std::int32_t apply_height = compensation.value();
    if (apply_height > std::numeric_limits<std::int32_t>::max() / 3) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            "DJI NN-color compensation height overflows its 32-bit diffusion domain");
    }

    const std::int32_t half_outer =
        (full_height - apply_height) / 2;
    const std::int32_t denominator = 3 * apply_height;
    const float fraction =
        static_cast<float>(half_outer) /
        static_cast<float>(std::max(denominator, 1));
    const std::int32_t topRows = std::max(
        static_cast<std::int32_t>(std::round(fraction * 87.0F)), 1);

    NnColorOptions options;
    options.diffuse = {
        static_cast<std::int32_t>(kDjiNnColorInputHeight),
        topRows,
        24,
        static_cast<std::int32_t>(kDjiNnColorInputHeight) +
            topRows + 24,
        fraction,
        0.5F,
        0,
    };
    switch (path) {
        case NnColorBlendPath::seamLinear:
            options.crop_y = half_outer;
            options.crop_height = apply_height;
            break;
        case NnColorBlendPath::novelLinear:
        case NnColorBlendPath::multiband:
            options.crop_y = 0;
            options.crop_height = full_height;
            break;
        default:
            return makeError(domain::contracts, ErrorCode::invalidArgument,
                                 "unknown DJI NN-color blend path");
    }
    return options;
}

Result<NnColorModelOutput> runNnColorModel(
    const GainTexture& upper_seam,
    const GainTexture& lower_seam) {
    const Status upper_status = validateModelInput(upper_seam, "upper");
    if (!upper_status) return std::move(upper_status).error();
    const Status lower_status = validateModelInput(lower_seam, "lower");
    if (!lower_status) return std::move(lower_status).error();

    Tensor input = resizeHalfPixel(
        makePaddedInput(upper_seam, lower_seam),
        kInputHeight, kNetworkWidth);

    // WSC 分支（ONNX 中名称以“_1”结尾的节点）。
    Tensor wsc0 = convolve(input, 0);
    Tensor wsc1 = convolve(resizeHalfPixel(wsc0, 15, 104), 1);
    Tensor wsc1_residual = convolve(
        convolve(convolve(wsc1, 2), 3), 4);
    addInPlace(wsc1_residual, wsc1);
    Tensor wsc2 = convolve(resizeHalfPixel(wsc1_residual, 8, 52), 5);
    Tensor wsc2_residual = convolve(
        convolve(convolve(wsc2, 6), 7), 8);
    addInPlace(wsc2_residual, wsc2);

    // 掩码分支及其首个解码器。
    Tensor mask0 = convolve(input, 9);
    Tensor mask1 = convolve(resizeHalfPixel(mask0, 15, 104), 10);
    Tensor mask1_residual = convolve(
        convolve(convolve(mask1, 11), 12), 13);
    addInPlace(mask1_residual, mask1);
    Tensor mask2 = convolve(resizeHalfPixel(mask1_residual, 8, 52), 14);
    Tensor mask2_residual = convolve(
        convolve(convolve(mask2, 15), 16), 17);
    addInPlace(mask2_residual, mask2);
    Tensor mask_decoded = convolve(
        resizeHalfPixel(mask2_residual, 15, 104), 18);
    mask_decoded = convolve(
        resizeHalfPixel(mask_decoded, 29, 208), 19);
    const Tensor logits = convolve(mask_decoded, 20);

    Tensor projected_mask = convolve(
        resizeHalfPixel(sigmoidMask(logits), 8, 52), 21);
    Tensor fused = convolve(
        concatenate(wsc2_residual, projected_mask), 22);
    fused = convolve(resizeHalfPixel(fused, 15, 104), 23);
    fused = convolve(resizeHalfPixel(fused, 29, 208), 24);
    return convertOutput(convolve(fused, 25));
}

Result<GainTexture> makeNnColorModelInputFromViews(
    const View& source,
    std::int32_t crop_y,
    std::int32_t crop_height) {
    const Status source_status = source.validate();
    if (!source_status) return std::move(source_status).error();
    if (!hasAlpha(source.format) ||
        source.width > static_cast<std::size_t>(
                           std::numeric_limits<std::int32_t>::max()) ||
        source.height > static_cast<std::size_t>(
                            std::numeric_limits<std::int32_t>::max())) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            "DJI NN-color 预处理要求带 alpha 的四通道图像，且尺寸可用 int32 表示");
    }
    const std::int32_t source_height =
        static_cast<std::int32_t>(source.height);
    if (crop_height == 0) crop_height = source_height;
    const std::int64_t crop_end =
        static_cast<std::int64_t>(crop_y) + crop_height;
    if (crop_y < 0 || crop_height <= 0 ||
        crop_end > source_height) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            "DJI NN-color 裁剪必须是源图像内部的非空条带");
    }

    GainTexture output;
    output.width = kInputWidth;
    output.height = kInputHeight;
    output.pixels.resize(kInputWidth * kInputHeight);
    const float destination_width = static_cast<float>(kInputWidth);
    const float destination_height = static_cast<float>(kInputHeight);
    const float source_height_f = static_cast<float>(source_height);
    for (std::size_t row = 0; row < kInputHeight; ++row) {
        const float row_center = static_cast<float>(row) + 0.5F;
        const float v =
            (static_cast<float>(crop_height) * row_center /
                 destination_height +
             static_cast<float>(crop_y)) /
            source_height_f;
        for (std::size_t column = 0; column < kInputWidth; ++column) {
            const float u = (static_cast<float>(column) + 0.5F) /
                            destination_width;
            const Float4 sampled = sampleRgba8Linear(source, u, v);
            std::array<std::uint8_t, 4> quantized{};
            for (std::size_t channel = 0; channel < quantized.size();
                 ++channel) {
                quantized[channel] = quantizeUnorm8(sampled[channel]);
            }
            Float4& pixel = output.pixels[row * kInputWidth + column];
            if (quantized[3] >= 129) {
                constexpr float kInv255 = 1.0F / 255.0F;
                pixel[0] = static_cast<float>(quantized[0]) * kInv255;
                pixel[1] = static_cast<float>(quantized[1]) * kInv255;
                pixel[2] = static_cast<float>(quantized[2]) * kInv255;
            } else {
                pixel[0] = 0.0F;
                pixel[1] = 0.0F;
                pixel[2] = 0.0F;
            }
            pixel[3] = static_cast<float>(quantized[3]) / 255.0F;
        }
    }
    return output;
}

Result<NnColorProcessorOutput> prepareNnColorGainsFromViews(
    const View& upper_warped,
    const View& lower_warped,
    const NnColorOptions& options) {
    const Status options_status = validateNnColorOptions(options);
    if (!options_status) return std::move(options_status).error();
    if (upper_warped.width != lower_warped.width ||
        upper_warped.height != lower_warped.height ||
        upper_warped.format != lower_warped.format) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            "DJI NN-color 上、下 warp 图像必须具有完全相同的布局");
    }
    auto upper_input = makeNnColorModelInputFromViews(
        upper_warped, options.crop_y, options.crop_height);
    if (!upper_input) return std::move(upper_input).error();
    auto lower_input = makeNnColorModelInputFromViews(
        lower_warped, options.crop_y, options.crop_height);
    if (!lower_input) return std::move(lower_input).error();
    auto model = runNnColorModel(
        upper_input.value(), lower_input.value());
    if (!model) return std::move(model).error();

    NnColorModelOutput raw = std::move(model).value();
    NnColorProcessorOutput output;
    output.gain_maps.upper = std::move(raw.upper_residual);
    output.gain_maps.lower = std::move(raw.lower_residual);
    output.upper_edge = copyGainRow(output.gain_maps.upper, 0);
    output.lower_edge = copyGainRow(
        output.gain_maps.lower, kInputHeight - 1);
    output.diffuse = options.diffuse;
    return output;
}

Result<NnColorBlendResult> blendNnColorMultiBandFromViews(
    const View& upper_warped,
    const View& lower_warped,
    const std::vector<std::int32_t>& imageL_last_valid_row,
    const std::vector<std::int32_t>& imageR_first_valid_row,
    const NnColorOptions& options,
    std::int32_t band_step) {
    auto prepared = prepareNnColorGainsFromViews(
        upper_warped, lower_warped, options);
    if (!prepared) return std::move(prepared).error();
    NnColorProcessorOutput color = std::move(prepared).value();
    auto image = blendMultiBandWithGainFromViews(
        upper_warped, lower_warped,
        imageL_last_valid_row, imageR_first_valid_row,
        color.gain_maps, color.diffuse, band_step);
    if (!image) return std::move(image).error();
    NnColorBlendResult output;
    output.image = toImageBuffer(std::move(image).value());
    output.color = std::move(color);
    return output;
}

Result<NnColorBlendResult> blendNnColorNovelLinearFromViews(
    const View& upper_warped,
    const View& lower_warped,
    const std::vector<std::int32_t>& imageL_last_valid_row,
    const std::vector<std::int32_t>& imageR_first_valid_row,
    const NnColorOptions& options) {
    auto prepared = prepareNnColorGainsFromViews(
        upper_warped, lower_warped, options);
    if (!prepared) return std::move(prepared).error();
    NnColorProcessorOutput color = std::move(prepared).value();
    auto image = blendNovelLinearWithGainFromViews(
        upper_warped, lower_warped,
        imageL_last_valid_row, imageR_first_valid_row,
        color.gain_maps, color.diffuse);
    if (!image) return std::move(image).error();
    NnColorBlendResult output;
    output.image = toImageBuffer(std::move(image).value());
    output.color = std::move(color);
    return output;
}

Result<NnColorBlendResult> blendNnColorSeamLinearFromViews(
    const View& upper_warped,
    const View& lower_warped,
    const std::vector<std::int32_t>& imageL_last_valid_row,
    const std::vector<std::int32_t>& imageR_first_valid_row,
    const std::vector<std::int32_t>& seam_y,
    const NnColorOptions& options) {
    auto prepared = prepareNnColorGainsFromViews(
        upper_warped, lower_warped, options);
    if (!prepared) return std::move(prepared).error();
    NnColorProcessorOutput color = std::move(prepared).value();
    auto image = blendSeamLinearWithGainFromViews(
        upper_warped, lower_warped,
        imageL_last_valid_row, imageR_first_valid_row, seam_y,
        color.gain_maps, color.diffuse);
    if (!image) return std::move(image).error();
    NnColorBlendResult output;
    output.image = toImageBuffer(std::move(image).value());
    output.color = std::move(color);
    return output;
}


// ---- 公开入口 ----

Result<GainTexture> makeNnColorModelInput(
    const platforms::host::ImageSpan& source, std::int32_t cropY,
    std::int32_t cropHeight) {
    Result<View> view = toView(source);
    if (!view) return std::move(view).error();
    return makeNnColorModelInputFromViews(view.value(), cropY, cropHeight);
}

Result<NnColorProcessorOutput> prepareNnColorGains(
    const platforms::host::ImageSpan& upperWarped,
    const platforms::host::ImageSpan& lowerWarped,
    const NnColorOptions& options) {
    Result<View> a = toView(upperWarped);
    if (!a) return std::move(a).error();
    Result<View> b = toView(lowerWarped);
    if (!b) return std::move(b).error();
    return prepareNnColorGainsFromViews(a.value(), b.value(), options);
}

Result<NnColorBlendResult> blendNnColorMultiBand(
    const platforms::host::ImageSpan& upperWarped,
    const platforms::host::ImageSpan& lowerWarped,
    const std::vector<std::int32_t>& imageLLastValidRow,
    const std::vector<std::int32_t>& imageRFirstValidRow,
    const NnColorOptions& options, std::int32_t bandStep) {
    Result<View> a = toView(upperWarped);
    if (!a) return std::move(a).error();
    Result<View> b = toView(lowerWarped);
    if (!b) return std::move(b).error();
    return blendNnColorMultiBandFromViews(a.value(), b.value(),
                                          imageLLastValidRow,
                                          imageRFirstValidRow, options,
                                          bandStep);
}

Result<NnColorBlendResult> blendNnColorNovelLinear(
    const platforms::host::ImageSpan& upperWarped,
    const platforms::host::ImageSpan& lowerWarped,
    const std::vector<std::int32_t>& imageLLastValidRow,
    const std::vector<std::int32_t>& imageRFirstValidRow,
    const NnColorOptions& options) {
    Result<View> a = toView(upperWarped);
    if (!a) return std::move(a).error();
    Result<View> b = toView(lowerWarped);
    if (!b) return std::move(b).error();
    return blendNnColorNovelLinearFromViews(a.value(), b.value(),
                                            imageLLastValidRow,
                                            imageRFirstValidRow, options);
}

Result<NnColorBlendResult> blendNnColorSeamLinear(
    const platforms::host::ImageSpan& upperWarped,
    const platforms::host::ImageSpan& lowerWarped,
    const std::vector<std::int32_t>& imageLLastValidRow,
    const std::vector<std::int32_t>& imageRFirstValidRow,
    const std::vector<std::int32_t>& seamY, const NnColorOptions& options) {
    Result<View> a = toView(upperWarped);
    if (!a) return std::move(a).error();
    Result<View> b = toView(lowerWarped);
    if (!b) return std::move(b).error();
    return blendNnColorSeamLinearFromViews(a.value(), b.value(),
                                           imageLLastValidRow,
                                           imageRFirstValidRow, seamY,
                                           options);
}

}  // namespace pano::recipes::studio1211
