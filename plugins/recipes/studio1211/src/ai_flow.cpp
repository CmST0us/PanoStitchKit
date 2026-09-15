#include "ai_motion_rounding.hpp"
#include "pano/platforms/host/parallel_for.hpp"
// AI 路径的 PISFlowAi 光流。
//
// 模型推理是无运行时依赖的 CPU 实现——不 dlopen 任何厂商库。本文件是逐位
// 复刻，按机械变换搬运，原有逐处说明"为什么不能整理"的注释全部保留。
//
// 内部沿用与传统光流相同的 View / Flow / Image 表示，只在公开入口与
// provider 的 ImageSpan / FlowSpan 转换一次。

#include "pano/recipes/studio1211/ai_flow.hpp"
#include "pano/core/profile.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "optical_flow_image.hpp"

namespace pano::recipes::studio1211 {

namespace {

platforms::host::FlowBuffer toFlowBuffer(Flow&& flow) {
    platforms::host::FlowBuffer out;
    out.values = std::move(flow.values);
    out.width = flow.width;
    out.height = flow.height;
    out.rowStride = flow.row_stride;
    return out;
}

FlowView toFlowView(const platforms::host::FlowSpan& span) noexcept {
    return FlowView{span.values, span.width, span.height, span.rowStride};
}

// 拷一份进内部表示。`composeAiFlow` 收的是**外部**的模型输出（可能来自 NPU，
// 不是这个文件算出来的），所以它必须能从一份只读跨度重建内部缓冲。
Flow toFlow(const platforms::host::FlowSpan& span) {
    Flow out;
    out.width = span.width;
    out.height = span.height;
    out.row_stride = span.rowStride;
    out.values.resize(span.rowStride * span.height);
    for (std::size_t row = 0; row < span.height; ++row) {
        std::memcpy(out.values.data() + row * span.rowStride,
                    span.values + row * span.rowStride,
                    span.width * 2U * sizeof(float));
    }
    return out;
}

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
                         "AI 光流只实现了 8 bit 输入");
    }
    return View{span.data, span.descriptor.width, span.descriptor.height,
                span.rowStride, span.descriptor.channels};
}

}  // namespace

struct AiTemporalAccess {
    static std::unique_ptr<AiTemporalState::Impl>& of(
        AiTemporalState& state) noexcept {
        return state.impl_;
    }
};


struct AiTemporalState::Impl {
    bool initialized = false;
    std::size_t width = 0;
    std::size_t height = 0;
    PixelFormat first_format = ChannelOrder::rgba;
    PixelFormat second_format = ChannelOrder::rgba;
    Image previous_first_motion;
    Image previous_second_motion;
    Flow previous_fusion;
};

namespace {

constexpr std::size_t kInputWidth = kAiFlowInputWidth;
constexpr std::size_t kInputHeight = kAiFlowInputHeight;
constexpr std::size_t kOutputWidth = kAiFlowOutputWidth;
constexpr std::size_t kOutputHeight = kAiFlowOutputHeight;
constexpr float kInputScale = 0.007842999882996082F;
constexpr std::uint8_t kValidAlphaThreshold = 129;
constexpr float kMotionScale = 0.637499988079071F;
constexpr float kThresholdEpsilon = 9.999999974752427e-7F;
constexpr float kBoxWeight = 0.03999999910593033F;

constexpr std::array<std::array<float, 5>, 5> kGaussianKernel{{
    {{0.0144195556640625F, 0.0280914306640625F, 0.035064697265625F,
      0.0280914306640625F, 0.0144195556640625F}},
    {{0.0280914306640625F, 0.0546875F, 0.06829833984375F,
      0.0546875F, 0.0280914306640625F}},
    {{0.035064697265625F, 0.06829833984375F, 0.0853271484375F,
      0.06829833984375F, 0.035064697265625F}},
    {{0.0280914306640625F, 0.0546875F, 0.06829833984375F,
      0.0546875F, 0.0280914306640625F}},
    {{0.0144195556640625F, 0.0280914306640625F, 0.035064697265625F,
      0.0280914306640625F, 0.0144195556640625F}},
}};

struct PisFlowAiEmbeddedConv {
    std::size_t operation;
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
    std::int32_t stride_x;
    std::int32_t stride_y;
    std::int32_t dilate_x;
    std::int32_t dilate_y;
    std::int32_t group;
    bool relu;
    bool relu6;
};

#include "ai_flow_model_data.inc"

static_assert(sizeof(kPisFlowAiConvs) / sizeof(kPisFlowAiConvs[0]) == 79,
              "恢复的 PISFlowAi 图必须包含 79 个卷积");
static_assert(sizeof(kPisFlowAiParameterBits) /
                      sizeof(kPisFlowAiParameterBits[0]) ==
                  716076,
              "PISFlowAi 嵌入参数数量不匹配");

float parameterAt(std::size_t index) noexcept {
    float value = 0.0F;
    const std::uint32_t bits = kPisFlowAiParameterBits[index];
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

const PisFlowAiEmbeddedConv& convolutionForOperation(
    std::size_t operation) noexcept {
    for (const auto& convolution : kPisFlowAiConvs) {
        if (convolution.operation == operation) {
            return convolution;
        }
    }
    // 调用点均来自下面的固定图；保留首项只为满足 noexcept 返回约束。
    return kPisFlowAiConvs[0];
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

    std::size_t planeSize() const noexcept { return height * width; }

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

void activate(float* values,
              std::size_t count,
              const PisFlowAiEmbeddedConv& model) noexcept {
    if (model.relu6) {
        for (std::size_t index = 0; index < count; ++index) {
            values[index] = std::clamp(values[index], 0.0F, 6.0F);
        }
    } else if (model.relu) {
        for (std::size_t index = 0; index < count; ++index) {
            values[index] = std::max(values[index], 0.0F);
        }
    }
}

Tensor convolvePointwise(const Tensor& input,
                         const PisFlowAiEmbeddedConv& model,
                         std::size_t output_height,
                         std::size_t output_width) {
    const std::size_t input_channels =
        static_cast<std::size_t>(model.input_count);
    const std::size_t output_channels =
        static_cast<std::size_t>(model.output_count);
    const std::size_t groups = static_cast<std::size_t>(model.group);
    const std::size_t input_per_group = input_channels / groups;
    const std::size_t output_per_group = output_channels / groups;
    Tensor output(output_channels, output_height, output_width);
    const std::size_t output_plane = output.planeSize();

    for (std::size_t output_channel = 0;
         output_channel < output_channels; ++output_channel) {
        float* destination = output.values.data() +
            output_channel * output_plane;
        std::fill(destination, destination + output_plane,
                  parameterAt(model.bias_offset + output_channel));
        const std::size_t group = output_channel / output_per_group;
        const std::size_t input_begin = group * input_per_group;
        for (std::size_t local_input = 0;
             local_input < input_per_group; ++local_input) {
            const float weight = parameterAt(
                model.weight_offset + output_channel * input_per_group +
                local_input);
            const float* source = input.values.data() +
                (input_begin + local_input) * input.planeSize();
            if (model.stride_x == 1 && model.stride_y == 1 &&
                output_height == input.height && output_width == input.width) {
                for (std::size_t index = 0; index < output_plane; ++index) {
                    destination[index] += source[index] * weight;
                }
                continue;
            }
            for (std::size_t row = 0; row < output_height; ++row) {
                const std::size_t source_row =
                    row * static_cast<std::size_t>(model.stride_y);
                for (std::size_t column = 0; column < output_width; ++column) {
                    const std::size_t source_column =
                        column * static_cast<std::size_t>(model.stride_x);
                    destination[row * output_width + column] +=
                        source[source_row * input.width + source_column] *
                        weight;
                }
            }
        }
        activate(destination, output_plane, model);
    }
    return output;
}

Tensor convolveSpatial(const Tensor& input,
                       const PisFlowAiEmbeddedConv& model,
                       std::size_t output_height,
                       std::size_t output_width) {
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
    Tensor output(output_channels, output_height, output_width);

    for (std::size_t output_channel = 0;
         output_channel < output_channels; ++output_channel) {
        const std::size_t group = output_channel / output_per_group;
        const std::size_t input_begin = group * input_per_group;
        for (std::size_t row = 0; row < output_height; ++row) {
            for (std::size_t column = 0; column < output_width; ++column) {
                float sum = parameterAt(model.bias_offset + output_channel);
                for (std::size_t local_input = 0;
                     local_input < input_per_group; ++local_input) {
                    const std::size_t input_channel =
                        input_begin + local_input;
                    for (std::size_t kernel_row = 0;
                         kernel_row < kernel_height; ++kernel_row) {
                        const std::int64_t source_row =
                            static_cast<std::int64_t>(row) * model.stride_y +
                            static_cast<std::int64_t>(kernel_row) *
                                model.dilate_y -
                            model.pad_y;
                        if (source_row < 0 ||
                            source_row >=
                                static_cast<std::int64_t>(input.height)) {
                            continue;
                        }
                        for (std::size_t kernel_column = 0;
                             kernel_column < kernel_width; ++kernel_column) {
                            const std::int64_t source_column =
                                static_cast<std::int64_t>(column) *
                                    model.stride_x +
                                static_cast<std::int64_t>(kernel_column) *
                                    model.dilate_x -
                                model.pad_x;
                            if (source_column < 0 ||
                                source_column >=
                                    static_cast<std::int64_t>(input.width)) {
                                continue;
                            }
                            const std::size_t weight_index =
                                (((output_channel * input_per_group +
                                   local_input) *
                                      kernel_height +
                                  kernel_row) *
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

Tensor convolve(const Tensor& input, std::size_t operation) {
    const auto& model = convolutionForOperation(operation);
    const std::size_t effective_height =
        static_cast<std::size_t>(model.dilate_y) *
            (static_cast<std::size_t>(model.kernel_y) - 1) +
        1;
    const std::size_t effective_width =
        static_cast<std::size_t>(model.dilate_x) *
            (static_cast<std::size_t>(model.kernel_x) - 1) +
        1;
    const std::size_t output_height =
        (input.height + 2 * static_cast<std::size_t>(model.pad_y) -
         effective_height) /
            static_cast<std::size_t>(model.stride_y) +
        1;
    const std::size_t output_width =
        (input.width + 2 * static_cast<std::size_t>(model.pad_x) -
         effective_width) /
            static_cast<std::size_t>(model.stride_x) +
        1;
    if (model.kernel_x == 1 && model.kernel_y == 1 &&
        model.pad_x == 0 && model.pad_y == 0) {
        return convolvePointwise(
            input, model, output_height, output_width);
    }
    return convolveSpatial(input, model, output_height, output_width);
}

Tensor add(const Tensor& first, const Tensor& second) {
    Tensor output(first.channels, first.height, first.width);
    for (std::size_t index = 0; index < output.values.size(); ++index) {
        output.values[index] = first.values[index] + second.values[index];
    }
    return output;
}

Tensor multiply(const Tensor& input, float factor) {
    Tensor output(input.channels, input.height, input.width);
    for (std::size_t index = 0; index < output.values.size(); ++index) {
        output.values[index] = input.values[index] * factor;
    }
    return output;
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

Tensor resizeAlignCorners(const Tensor& input,
                          std::size_t output_height,
                          std::size_t output_width) {
    Tensor output(input.channels, output_height, output_width);
    const float scale_y = output_height > 1
        ? static_cast<float>(input.height - 1) /
              static_cast<float>(output_height - 1)
        : 0.0F;
    const float scale_x = output_width > 1
        ? static_cast<float>(input.width - 1) /
              static_cast<float>(output_width - 1)
        : 0.0F;
    for (std::size_t row = 0; row < output_height; ++row) {
        const float source_y = std::min(
            static_cast<float>(row) * scale_y,
            static_cast<float>(input.height - 1));
        const std::size_t y0 = std::min(
            static_cast<std::size_t>(source_y), input.height - 1);
        const std::size_t y1 = std::min(y0 + 1, input.height - 1);
        const float ty = source_y - static_cast<float>(y0);
        for (std::size_t column = 0; column < output_width; ++column) {
            const float source_x = std::min(
                static_cast<float>(column) * scale_x,
                static_cast<float>(input.width - 1));
            const std::size_t x0 = std::min(
                static_cast<std::size_t>(source_x), input.width - 1);
            const std::size_t x1 = std::min(x0 + 1, input.width - 1);
            const float tx = source_x - static_cast<float>(x0);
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

float imageChannel(const View& image,
                   std::size_t row,
                   std::size_t column,
                   std::size_t channel) noexcept {
    const std::size_t channels = channelCount(image.format);
    const std::uint8_t* pixel =
        image.data + row * image.row_stride + column * channels;
    if (hasAlpha(image.format) &&
        pixel[3] < kValidAlphaThreshold) {
        return 0.0F;
    }
    if (image.format == ChannelOrder::r) {
        return static_cast<float>(pixel[0]);
    }
    return static_cast<float>(
        pixel[logicalChannelIndex(image.format, channel)]);
}

Tensor makeModelInput(const View& first,
                      const View& second) {
    Tensor output(6, kInputHeight, kInputWidth);
    for (std::size_t row = 0; row < kInputHeight; ++row) {
        for (std::size_t column = 0; column < kInputWidth; ++column) {
            for (std::size_t channel = 0; channel < 3; ++channel) {
                output.at(channel, row, column) =
                    imageChannel(first, row, column, channel) *
                        kInputScale -
                    1.0F;
                output.at(channel + 3, row, column) =
                    imageChannel(second, row, column, channel) *
                        kInputScale -
                    1.0F;
            }
        }
    }
    return output;
}

Tensor runModelGraph(const Tensor& input, Tensor* second_output) {
    std::array<Tensor, 114> tensor;
    tensor[8] = input;
    tensor[10] = convolve(tensor[8], 10);
    tensor[11] = convolve(tensor[10], 11);
    tensor[12] = convolve(tensor[11], 12);
    tensor[13] = convolve(tensor[12], 13);
    tensor[14] = convolve(tensor[13], 14);
    tensor[15] = convolve(tensor[14], 15);
    tensor[16] = convolve(tensor[15], 16);
    tensor[17] = convolve(tensor[16], 17);
    tensor[18] = convolve(tensor[17], 18);
    tensor[19] = convolve(tensor[18], 19);
    tensor[20] = convolve(tensor[19], 20);
    tensor[21] = convolve(tensor[20], 21);
    tensor[22] = add(tensor[21], tensor[18]);
    tensor[23] = convolve(tensor[22], 23);
    tensor[24] = convolve(tensor[23], 24);
    tensor[25] = convolve(tensor[24], 25);
    tensor[26] = add(tensor[25], tensor[22]);
    tensor[27] = convolve(tensor[26], 27);
    tensor[28] = convolve(tensor[27], 28);
    tensor[29] = convolve(tensor[28], 29);
    tensor[30] = add(tensor[29], tensor[26]);
    tensor[31] = convolve(tensor[30], 31);
    tensor[32] = convolve(tensor[31], 32);
    tensor[33] = convolve(tensor[32], 33);
    tensor[34] = add(tensor[33], tensor[30]);
    tensor[35] = convolve(tensor[34], 35);
    tensor[36] = convolve(tensor[35], 36);
    tensor[37] = convolve(tensor[36], 37);
    tensor[38] = add(tensor[37], tensor[34]);
    tensor[39] = convolve(tensor[38], 39);
    tensor[40] = convolve(tensor[39], 40);
    tensor[41] = convolve(tensor[40], 41);
    tensor[42] = add(tensor[41], tensor[38]);
    tensor[43] = convolve(tensor[42], 43);
    tensor[44] = convolve(tensor[43], 44);
    tensor[45] = convolve(tensor[44], 45);
    tensor[46] = add(tensor[45], tensor[42]);
    tensor[47] = convolve(tensor[46], 47);
    tensor[48] = convolve(tensor[47], 48);
    tensor[49] = convolve(tensor[48], 49);

    // output1 分支。
    tensor[50] = convolve(tensor[49], 50);
    tensor[51] = convolve(tensor[50], 51);
    tensor[52] = convolve(tensor[51], 52);
    tensor[53] = convolve(tensor[52], 53);
    tensor[54] = convolve(tensor[53], 54);
    tensor[56] = resizeAlignCorners(tensor[54], 24, 240);
    tensor[57] = convolve(tensor[56], 57);
    tensor[58] = convolve(tensor[57], 58);
    tensor[59] = convolve(tensor[14], 59);
    tensor[60] = convolve(tensor[59], 60);
    tensor[61] = convolve(tensor[60], 61);
    tensor[62] = convolve(tensor[61], 62);
    tensor[63] = convolve(tensor[62], 63);
    tensor[64] = convolve(tensor[63], 64);
    tensor[65] = convolve(tensor[64], 65);
    tensor[66] = concatenate(tensor[58], tensor[65]);
    tensor[67] = convolve(tensor[66], 67);
    tensor[68] = convolve(tensor[67], 68);
    tensor[69] = convolve(tensor[68], 69);
    tensor[70] = add(tensor[56], tensor[69]);
    tensor[72] = multiply(tensor[70], 2.0F);
    tensor[73] = resizeAlignCorners(tensor[72], 48, 480);
    tensor[74] = convolve(tensor[73], 74);
    tensor[75] = convolve(tensor[74], 75);
    tensor[76] = convolve(tensor[12], 76);
    tensor[77] = convolve(tensor[76], 77);
    tensor[78] = convolve(tensor[77], 78);
    tensor[79] = convolve(tensor[78], 79);
    tensor[80] = convolve(tensor[79], 80);
    tensor[81] = concatenate(tensor[75], tensor[80]);
    tensor[82] = convolve(tensor[81], 82);
    tensor[83] = convolve(tensor[82], 83);
    tensor[84] = convolve(tensor[83], 84);
    tensor[85] = add(tensor[73], tensor[84]);

    // output0 分支。
    tensor[87] = convolve(tensor[49], 87);
    tensor[88] = convolve(tensor[87], 88);
    tensor[89] = convolve(tensor[88], 89);
    tensor[90] = convolve(tensor[89], 90);
    tensor[91] = convolve(tensor[90], 91);
    tensor[92] = resizeAlignCorners(tensor[91], 24, 240);
    tensor[93] = convolve(tensor[92], 93);
    tensor[94] = convolve(tensor[93], 94);
    tensor[95] = convolve(tensor[63], 95);
    tensor[96] = convolve(tensor[95], 96);
    tensor[97] = concatenate(tensor[94], tensor[96]);
    tensor[98] = convolve(tensor[97], 98);
    tensor[99] = convolve(tensor[98], 99);
    tensor[100] = convolve(tensor[99], 100);
    tensor[101] = add(tensor[92], tensor[100]);
    tensor[102] = multiply(tensor[101], 2.0F);
    tensor[103] = resizeAlignCorners(tensor[102], 48, 480);
    tensor[104] = convolve(tensor[103], 104);
    tensor[105] = convolve(tensor[104], 105);
    tensor[106] = convolve(tensor[78], 106);
    tensor[107] = convolve(tensor[106], 107);
    tensor[108] = concatenate(tensor[105], tensor[107]);
    tensor[109] = convolve(tensor[108], 109);
    tensor[110] = convolve(tensor[109], 110);
    tensor[111] = convolve(tensor[110], 111);
    tensor[112] = add(tensor[103], tensor[111]);

    *second_output = std::move(tensor[85]);
    return std::move(tensor[112]);
}

Flow convertFlow(const Tensor& tensor) {
    Flow output;
    output.width = tensor.width;
    output.height = tensor.height;
    output.row_stride = tensor.width * 2;
    output.values.resize(output.row_stride * output.height);
    for (std::size_t row = 0; row < tensor.height; ++row) {
        for (std::size_t column = 0; column < tensor.width; ++column) {
            const std::size_t offset = row * output.row_stride + column * 2;
            output.values[offset] = tensor.at(0, row, column);
            output.values[offset + 1] = tensor.at(1, row, column);
        }
    }
    return output;
}

Status validateInput(const View& image, const char* name) {
    const Status status = image.validate();
    if (!status) {
        return std::move(status).error();
    }
    if (image.width != kInputWidth || image.height != kInputHeight) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            std::string(name) + " 必须使用 PISFlowAi 固定的 960x96 尺寸");
    }
    return success();
}

std::uint16_t floatToHalfBits(float value) noexcept {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const std::uint32_t sign = (bits >> 16U) & 0x8000U;
    const std::uint32_t exponent = (bits >> 23U) & 0xffU;
    const std::uint32_t mantissa = bits & 0x7fffffU;
    if (exponent == 0xffU) {
        return static_cast<std::uint16_t>(
            sign | (mantissa == 0 ? 0x7c00U : 0x7e00U));
    }

    int half_exponent = static_cast<int>(exponent) - 127 + 15;
    if (half_exponent >= 31) {
        return static_cast<std::uint16_t>(sign | 0x7c00U);
    }
    if (half_exponent <= 0) {
        if (half_exponent < -10) {
            return static_cast<std::uint16_t>(sign);
        }
        const std::uint32_t significand = mantissa | 0x800000U;
        const unsigned shift = static_cast<unsigned>(14 - half_exponent);
        std::uint32_t rounded = significand >> shift;
        const std::uint32_t remainder =
            significand & ((1U << shift) - 1U);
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

float halfBitsToFloat(std::uint16_t value) noexcept {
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

float halfRound(float value) noexcept {
    return halfBitsToFloat(floatToHalfBits(value));
}

std::uint8_t quantizeUnorm8(float normalized) noexcept {
    return static_cast<std::uint8_t>(std::lround(
        std::clamp(normalized, 0.0F, 1.0F) * 255.0F));
}

std::array<float, 4> sampleImageLinear(const View& image,
                                       float source_x,
                                       float source_y) noexcept {
    const float floor_x = std::floor(source_x);
    const float floor_y = std::floor(source_y);
    const std::int64_t raw_x0 = static_cast<std::int64_t>(floor_x);
    const std::int64_t raw_y0 = static_cast<std::int64_t>(floor_y);
    const std::int64_t last_x = static_cast<std::int64_t>(image.width - 1);
    const std::int64_t last_y = static_cast<std::int64_t>(image.height - 1);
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
    const std::size_t channels = channelCount(image.format);
    std::array<float, 4> output{};
    for (std::size_t channel = 0; channel < 4; ++channel) {
        const auto read = [&](std::size_t x, std::size_t y) {
            const std::uint8_t* pixel =
                image.data + y * image.row_stride + x * channels;
            if (channel == 3) {
                return hasAlpha(image.format)
                    ? static_cast<float>(pixel[3])
                    : 255.0F;
            }
            if (image.format == ChannelOrder::r) {
                return static_cast<float>(pixel[0]);
            }
            return static_cast<float>(pixel[channel]);
        };
        const float top = read(x0, y0) + (read(x1, y0) - read(x0, y0)) * tx;
        const float bottom =
            read(x0, y1) + (read(x1, y1) - read(x0, y1)) * tx;
        output[channel] = top + (bottom - top) * ty;
    }
    return output;
}

Result<Image> convertToRgba8(const View& source) {
    auto allocated = Image::allocate(
        source.width, source.height, ChannelOrder::rgba);
    if (!allocated) {
        return std::move(allocated).error();
    }
    Image output = std::move(allocated).value();
    if (source.format == ChannelOrder::rgba) {
        for (std::size_t y=0;y<source.height;++y)
            std::memcpy(output.pixels.data()+y*output.row_stride,
                        source.data+y*source.row_stride,source.width*4);
        return output;
    }
    const std::size_t source_channels = channelCount(source.format);
    for (std::size_t y = 0; y < source.height; ++y) {
        for (std::size_t x = 0; x < source.width; ++x) {
            const std::uint8_t* input =
                source.data + y * source.row_stride + x * source_channels;
            std::uint8_t* destination =
                output.pixels.data() + y * output.row_stride + x * 4;
            if (source.format == ChannelOrder::r) {
                destination[0] = input[0];
                destination[1] = input[0];
                destination[2] = input[0];
                destination[3] = 255;
            } else {
                destination[0] =
                    input[logicalChannelIndex(source.format, 0)];
                destination[1] =
                    input[logicalChannelIndex(source.format, 1)];
                destination[2] =
                    input[logicalChannelIndex(source.format, 2)];
                destination[3] = hasAlpha(source.format)
                    ? input[3]
                    : 255;
            }
        }
    }
    return output;
}

Result<Image> copyImagePreservingFormat(const View& source) {
    auto allocated = Image::allocate(
        source.width, source.height, source.format);
    if (!allocated) {
        return std::move(allocated).error();
    }
    Image output = std::move(allocated).value();
    const std::size_t packed_row =
        source.width * channelCount(source.format);
    for (std::size_t y = 0; y < source.height; ++y) {
        std::copy_n(source.data + y * source.row_stride, packed_row,
                    output.pixels.data() + y * output.row_stride);
    }
    return output;
}

void clearVerticalAlphaEdges(Image* first, Image* second) noexcept {
    const std::size_t height = first->height;
    for (std::size_t y = 0; y < height; ++y) {
        const bool clear_first =
            height >= 20 && y > height - 20;
        const bool clear_second = y < 20;
        if (!clear_first && !clear_second) {
            continue;
        }
        for (std::size_t x = 0; x < first->width; ++x) {
            if (clear_first) {
                first->pixels[y * first->row_stride + x * 4 + 3] = 0;
            }
            if (clear_second) {
                second->pixels[y * second->row_stride + x * 4 + 3] = 0;
            }
        }
    }
}

Result<Image> resizeRgba8Half(const View& source,
                              std::size_t width,
                              std::size_t height) {
    auto allocated = Image::allocate(width, height, ChannelOrder::rgba);
    if (!allocated) {
        return std::move(allocated).error();
    }
    Image output = std::move(allocated).value();
    const float scale_x = static_cast<float>(source.width) /
                          static_cast<float>(width);
    const float scale_y = static_cast<float>(source.height) /
                          static_cast<float>(height);
    platforms::host::parallelForRows(height, [&](std::size_t begin, std::size_t end) {
    for (std::size_t y = begin; y < end; ++y) {
        const float source_y =
            (static_cast<float>(y) + 0.5F) * scale_y - 0.5F;
        for (std::size_t x = 0; x < width; ++x) {
            const float source_x =
                (static_cast<float>(x) + 0.5F) * scale_x - 0.5F;
            const auto pixel = sampleImageLinear(source, source_x, source_y);
            std::uint8_t* destination =
                output.pixels.data() + y * output.row_stride + x * 4;
            for (std::size_t channel = 0; channel < 4; ++channel) {
                // DualResampleImageTexture 的返回类型是 half4；先按 half
                // 舍入，再写回 BGRA8/RGBA8 unorm render target。
                destination[channel] = quantizeUnorm8(
                    halfRound(pixel[channel] * (1.0F / 255.0F)));
            }
        }
    }
    });
    return output;
}

Result<Image> gaussianResampleRgba8(const View& source,
                                    std::size_t width,
                                    std::size_t height) {
    auto allocated = Image::allocate(width, height, ChannelOrder::rgba);
    if (!allocated) {
        return std::move(allocated).error();
    }
    Image output = std::move(allocated).value();
    const float scale_x = static_cast<float>(source.width) /
                          static_cast<float>(width);
    const float scale_y = static_cast<float>(source.height) /
                          static_cast<float>(height);
    platforms::host::parallelForRows(height, [&](std::size_t begin, std::size_t end) {
    for (std::size_t y = begin; y < end; ++y) {
        const float center_y =
            (static_cast<float>(y) + 0.5F) * scale_y - 0.5F;
        for (std::size_t x = 0; x < width; ++x) {
            const float center_x =
                (static_cast<float>(x) + 0.5F) * scale_x - 0.5F;
            std::array<float, 3> rgb{};
            for (int kernel_y = -2; kernel_y <= 2; ++kernel_y) {
                for (int kernel_x = -2; kernel_x <= 2; ++kernel_x) {
                    const auto sample = sampleImageLinear(
                        source,
                        center_x + static_cast<float>(kernel_x),
                        center_y + static_cast<float>(kernel_y));
                    const float weight = kGaussianKernel[
                        static_cast<std::size_t>(kernel_y + 2)][
                        static_cast<std::size_t>(kernel_x + 2)];
                    for (std::size_t channel = 0; channel < 3; ++channel) {
                        rgb[channel] +=
                            sample[channel] * (1.0F / 255.0F) * weight;
                    }
                }
            }
            const auto center = sampleImageLinear(
                source, center_x, center_y);
            std::uint8_t* destination =
                output.pixels.data() + y * output.row_stride + x * 4;
            for (std::size_t channel = 0; channel < 3; ++channel) {
                destination[channel] = quantizeUnorm8(rgb[channel]);
            }
            // Gaussian AIR 在循环外重新读取中心像素并只复制 alpha。
            destination[3] = quantizeUnorm8(
                center[3] * (1.0F / 255.0F));
        }
    }
    });
    return output;
}

// 内部的准备结果用内部 Image；边界上再转成 provider 的 ImageBuffer。
struct WarpedPairInternal {
    Image upper;
    Image lower;
};

struct ModelOutputInternal {
    Flow firstToSecond;
    Flow secondToFirst;
};

// 与公开的 AiFlowResult 同形，但用内部的 Flow。
struct AiFlowResultInternal {
    std::size_t sourceWidth = 0, sourceHeight = 0;
    ModelOutputInternal modelOutput;
    Flow firstToSecondGrid;
    Flow secondToFirstGrid;
    Flow alignmentGrid;
    Flow firstToSecond;
    Flow secondToFirst;
    Flow alignment;
    std::size_t computationWidth = 0;
    std::size_t computationHeight = 0;
    float flowScaleW = 1.0F;
    float flowScaleH = 1.0F;
    std::vector<float> flowThresholds;
    bool filteredVerticalAlphaEdges = false;
};

struct PreparedInputsInternal {
    Image firstModel;
    Image secondModel;
    Image firstMotion;
    Image secondMotion;
};

struct PreparedPipeline {
    PreparedInputsInternal public_inputs;
    Image first_filtered;
    Image second_filtered;
};

Result<PreparedPipeline> preparePipeline(
    const View& first,
    const View& second,
    std::size_t motionWidth,
    std::size_t motionHeight,
    bool filterVerticalAlphaEdges) {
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
            "PISFlowAi 预处理的两张输入必须具有相同尺寸");
    }
    if (first.format != second.format) {
        return makeError(domain::contracts, ErrorCode::invalidFormat,
            "PISFlowAi 预处理的两张输入必须具有相同像素格式");
    }
    if (motionWidth == 0 || motionHeight == 0) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            "PISFlowAi motion 纹理尺寸不能为空");
    }

    auto first_rgba = convertToRgba8(first);
    if (!first_rgba) {
        return std::move(first_rgba).error();
    }
    auto second_rgba = convertToRgba8(second);
    if (!second_rgba) {
        return std::move(second_rgba).error();
    }
    PreparedPipeline output;
    output.first_filtered = std::move(first_rgba).value();
    output.second_filtered = std::move(second_rgba).value();
    if (filterVerticalAlphaEdges) {
        clearVerticalAlphaEdges(
            &output.first_filtered, &output.second_filtered);
    }

    Image first_level = output.first_filtered;
    Image second_level = output.second_filtered;
    if (static_cast<double>(first.height) /
            static_cast<double>(kInputHeight) >
        4.0) {
        do {
            const std::size_t next_width = first_level.width / 2;
            const std::size_t next_height = first_level.height / 2;
            if (next_width == 0 || next_height == 0) {
                return makeError(domain::contracts, ErrorCode::unsupported,
                    "PISFlowAi 二分预处理产生了空纹理");
            }
            auto next_first = resizeRgba8Half(
                first_level.view(), next_width, next_height);
            if (!next_first) {
                return std::move(next_first).error();
            }
            auto next_second = resizeRgba8Half(
                second_level.view(), next_width, next_height);
            if (!next_second) {
                return std::move(next_second).error();
            }
            first_level = std::move(next_first).value();
            second_level = std::move(next_second).value();
        } while (static_cast<double>(first_level.height) /
                         static_cast<double>(kInputHeight) >=
                     4.0);
    }

    auto firstModel = gaussianResampleRgba8(
        first_level.view(), kInputWidth, kInputHeight);
    if (!firstModel) {
        return std::move(firstModel).error();
    }
    auto secondModel = gaussianResampleRgba8(
        second_level.view(), kInputWidth, kInputHeight);
    if (!secondModel) {
        return std::move(secondModel).error();
    }
    output.public_inputs.firstModel = std::move(firstModel).value();
    output.public_inputs.secondModel = std::move(secondModel).value();

    // motion 图**完全由 model 图决定**：同一个 5×5 Gaussian，换一个目标尺寸。
    // 这一点是 stage 能拆开的理由——它不需要原始 seam，只需要上一步的产物。
    auto firstMotion = gaussianResampleRgba8(
        output.public_inputs.firstModel.view(), motionWidth, motionHeight);
    if (!firstMotion) {
        return std::move(firstMotion).error();
    }
    auto secondMotion = gaussianResampleRgba8(
        output.public_inputs.secondModel.view(), motionWidth, motionHeight);
    if (!secondMotion) {
        return std::move(secondMotion).error();
    }
    output.public_inputs.firstMotion = std::move(firstMotion).value();
    output.public_inputs.secondMotion = std::move(secondMotion).value();
    return output;
}

Flow resizeFlowToInput(const Flow& source,
                            std::size_t width,
                            std::size_t height) {
    Flow output;
    output.width = width;
    output.height = height;
    output.row_stride = width * 2;
    output.values.resize(output.row_stride * height);
    const float coordinate_scale_x =
        static_cast<float>(source.width) / static_cast<float>(width);
    const float coordinate_scale_y =
        static_cast<float>(source.height) / static_cast<float>(height);
    const float displacement_scale_x =
        static_cast<float>(width) / static_cast<float>(source.width);
    const float displacement_scale_y =
        static_cast<float>(height) / static_cast<float>(source.height);
    for (std::size_t y = 0; y < height; ++y) {
        const float raw_y =
            (static_cast<float>(y) + 0.5F) * coordinate_scale_y - 0.5F;
        const float floor_y = std::floor(raw_y);
        const std::int64_t iy0 = static_cast<std::int64_t>(floor_y);
        const std::size_t y0 = static_cast<std::size_t>(std::clamp(
            iy0, std::int64_t{0},
            static_cast<std::int64_t>(source.height - 1)));
        const std::size_t y1 = static_cast<std::size_t>(std::clamp(
            iy0 + 1, std::int64_t{0},
            static_cast<std::int64_t>(source.height - 1)));
        const float ty = raw_y - floor_y;
        for (std::size_t x = 0; x < width; ++x) {
            const float raw_x =
                (static_cast<float>(x) + 0.5F) * coordinate_scale_x - 0.5F;
            const float floor_x = std::floor(raw_x);
            const std::int64_t ix0 = static_cast<std::int64_t>(floor_x);
            const std::size_t x0 = static_cast<std::size_t>(std::clamp(
                ix0, std::int64_t{0},
                static_cast<std::int64_t>(source.width - 1)));
            const std::size_t x1 = static_cast<std::size_t>(std::clamp(
                ix0 + 1, std::int64_t{0},
                static_cast<std::int64_t>(source.width - 1)));
            const float tx = raw_x - floor_x;
            for (std::size_t channel = 0; channel < 2; ++channel) {
                const auto at = [&](std::size_t sx, std::size_t sy) {
                    return source.values[
                        sy * source.row_stride + sx * 2 + channel];
                };
                const float top = at(x0, y0) +
                    (at(x1, y0) - at(x0, y0)) * tx;
                const float bottom = at(x0, y1) +
                    (at(x1, y1) - at(x0, y1)) * tx;
                const float scale = channel == 0
                    ? displacement_scale_x
                    : displacement_scale_y;
                output.values[y * output.row_stride + x * 2 + channel] =
                    (top + (bottom - top) * ty) * scale;
            }
        }
    }
    return output;
}

Flow cropFlowGrid(const Flow& source,
                       std::size_t width,
                       std::size_t height) {
    Flow output;
    output.width = width;
    output.height = height;
    output.row_stride = width * 2;
    output.values.resize(output.row_stride * height);
    for (std::size_t y = 0; y < height; ++y) {
        std::copy_n(
            source.values.data() + y * source.row_stride,
            output.row_stride,
            output.values.data() + y * output.row_stride);
    }
    return output;
}

Flow copyFlow(const FlowView& source) {
    Flow output;
    output.width = source.width;
    output.height = source.height;
    output.row_stride = source.width * 2;
    output.values.resize(output.row_stride * output.height);
    for (std::size_t y = 0; y < source.height; ++y) {
        std::copy_n(
            source.data + y * source.row_stride,
            source.width * 2,
            output.values.data() + y * output.row_stride);
    }
    return output;
}

Status validateFlowPair(const FlowView& first,
                        const FlowView& second) {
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
            "PISFlowAi 两路方向流必须具有相同尺寸");
    }
    return success();
}

std::array<float, 2> sampleFlowNormalized(const FlowView& flow,
                                          float u,
                                          float v) noexcept {
    const float source_x = std::clamp(
        u * static_cast<float>(flow.width) - 0.5F,
        0.0F, static_cast<float>(flow.width - 1));
    const float source_y = std::clamp(
        v * static_cast<float>(flow.height) - 0.5F,
        0.0F, static_cast<float>(flow.height - 1));
    const std::size_t x0 = static_cast<std::size_t>(std::floor(source_x));
    const std::size_t y0 = static_cast<std::size_t>(std::floor(source_y));
    const std::size_t x1 = std::min(x0 + 1, flow.width - 1);
    const std::size_t y1 = std::min(y0 + 1, flow.height - 1);
    const float tx = source_x - static_cast<float>(x0);
    const float ty = source_y - static_cast<float>(y0);
    std::array<float, 2> output{};
    for (std::size_t channel = 0; channel < 2; ++channel) {
        const auto at = [&](std::size_t x, std::size_t y) {
            return flow.data[y * flow.row_stride + x * 2 + channel];
        };
        const float top = at(x0, y0) + (at(x1, y0) - at(x0, y0)) * tx;
        const float bottom =
            at(x0, y1) + (at(x1, y1) - at(x0, y1)) * tx;
        output[channel] = top + (bottom - top) * ty;
    }
    return output;
}

void sampleImageAtCenter(const View& source,
                         float center_x,
                         float center_y,
                         std::uint8_t* destination) noexcept {
    const auto sampled = sampleImageLinear(
        source, center_x - 0.5F, center_y - 0.5F);
    const std::size_t channels = channelCount(source.format);
    if (source.format == ChannelOrder::r) {
        destination[0] = static_cast<std::uint8_t>(std::lround(
            std::clamp(sampled[0], 0.0F, 255.0F)));
        return;
    }
    for (std::size_t channel = 0; channel < channels; ++channel) {
        destination[channel] = static_cast<std::uint8_t>(std::lround(
            std::clamp(sampled[channel], 0.0F, 255.0F)));
    }
}

std::size_t reflect101(std::int64_t index, std::size_t size) noexcept {
    if (size <= 1) {
        return 0;
    }
    const std::int64_t last = static_cast<std::int64_t>(size - 1);
    while (index < 0 || index > last) {
        if (index < 0) {
            index = -index;
        } else {
            index = 2 * last - index;
        }
    }
    return static_cast<std::size_t>(index);
}

float normalizedImageChannel(const View& image,
                             std::size_t x,
                             std::size_t y,
                             std::size_t channel) noexcept {
    const std::size_t channels = channelCount(image.format);
    const std::uint8_t* pixel =
        image.data + y * image.row_stride + x * channels;
    if (image.format == ChannelOrder::r) {
        return static_cast<float>(pixel[0]) * (1.0F / 255.0F);
    }
    return static_cast<float>(
               pixel[logicalChannelIndex(image.format, channel)]) *
        (1.0F / 255.0F);
}

float alphaAt(const View& image,
              std::size_t x,
              std::size_t y) noexcept {
    if (!hasAlpha(image.format)) {
        return 1.0F;
    }
    return static_cast<float>(
               image.data[y * image.row_stride + x * 4 + 3]) *
        (1.0F / 255.0F);
}

}  // namespace

AiTemporalState::AiTemporalState()
    : impl_(std::make_unique<Impl>()) {}

AiTemporalState::~AiTemporalState() = default;

AiTemporalState::AiTemporalState(
    AiTemporalState&&) noexcept = default;

AiTemporalState& AiTemporalState::operator=(
    AiTemporalState&&) noexcept = default;

void AiTemporalState::reset() {
    impl_ = std::make_unique<Impl>();
}

bool AiTemporalState::initialized() const noexcept {
    return impl_ != nullptr && impl_->initialized;
}

Result<AiPreparedInputs> prepareAiFlowInputs(
    const View& first,
    const View& second,
    std::size_t motionWidth,
    std::size_t motionHeight,
    bool filterVerticalAlphaEdges) {
    auto prepared = preparePipeline(
        first, second, motionWidth, motionHeight,
        filterVerticalAlphaEdges);
    if (!prepared) {
        return std::move(prepared).error();
    }
    PreparedPipeline pipeline = std::move(prepared).value();
    PreparedInputsInternal internal = std::move(pipeline.public_inputs);
    return AiPreparedInputs{toImageBuffer(std::move(internal.firstModel)),
                            toImageBuffer(std::move(internal.secondModel)),
                            toImageBuffer(std::move(internal.firstMotion)),
                            toImageBuffer(std::move(internal.secondMotion))};
}

Result<Flow> fuseAiFlowsFromViews(
    const FlowView& firstToSecond,
    const FlowView& secondToFirst,
    int maxclip = kAiFlowFusionMaxClip) {
    ProfileScope profile{"ordinary.flow.fusion"};
    const Status geometry_status = validateFlowPair(
        firstToSecond, secondToFirst);
    if (!geometry_status) {
        return std::move(geometry_status).error();
    }
    if (maxclip < 0) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            "PISFlowAi fusionMaxFlow 的 maxclip 不能为负数");
    }

    Flow output;
    output.width = firstToSecond.width;
    output.height = firstToSecond.height;
    output.row_stride = output.width * 2;
    output.values.resize(output.row_stride * output.height);
    const float clip = static_cast<float>(maxclip);
    for (std::size_t y = 0; y < output.height; ++y) {
        for (std::size_t x = 0; x < output.width; ++x) {
            for (std::size_t channel = 0; channel < 2; ++channel) {
                const float first = firstToSecond.data[
                    y * firstToSecond.row_stride + x * 2 + channel];
                const float second = secondToFirst.data[
                    y * secondToFirst.row_stride + x * 2 + channel];
                if (!std::isfinite(first) || !std::isfinite(second)) {
                    return makeError(domain::contracts, ErrorCode::invalidArgument,
                        "PISFlowAi fusionMaxFlow 输入包含非有限值");
                }

                const float left_candidate = std::min(-first, clip);
                const float left =
                    std::fabs(left_candidate) > std::fabs(second)
                    ? left_candidate
                    : second;
                const float right_candidate = std::max(-second, -clip);
                const float right =
                    std::fabs(right_candidate) > std::fabs(first)
                    ? right_candidate
                    : first;
                output.values[y * output.row_stride + x * 2 + channel] =
                    0.5F * (right - left);
            }
        }
    }
    return output;
}

Result<Flow> filterAiFlowBox5x5FromViews(
    const FlowView& source) {
    ProfileScope profile{"ordinary.flow.box5"};
    const Status status = source.validate();
    if (!status) {
        return std::move(status).error();
    }
    Flow output;
    output.width = source.width;
    output.height = source.height;
    output.row_stride = output.width * 2;
    output.values.resize(output.row_stride * output.height);
    for (std::size_t y = 0; y < source.height; ++y) {
        for (std::size_t x = 0; x < source.width; ++x) {
            for (std::size_t channel = 0; channel < 2; ++channel) {
                float sum = 0.0F;
                for (int dy = -2; dy <= 2; ++dy) {
                    const std::size_t sy = static_cast<std::size_t>(
                        std::clamp(
                            static_cast<std::int64_t>(y) + dy,
                            std::int64_t{0},
                            static_cast<std::int64_t>(source.height - 1)));
                    for (int dx = -2; dx <= 2; ++dx) {
                        const std::size_t sx = static_cast<std::size_t>(
                            std::clamp(
                                static_cast<std::int64_t>(x) + dx,
                                std::int64_t{0},
                                static_cast<std::int64_t>(source.width - 1)));
                        sum += source.data[
                                   sy * source.row_stride + sx * 2 + channel] *
                            kBoxWeight;
                    }
                }
                output.values[y * output.row_stride + x * 2 + channel] = sum;
            }
        }
    }
    return output;
}

Result<Flow> processAiFlowWrapEdgesFromViews(
    const FlowView& source) {
    ProfileScope profile{"ordinary.flow.wrap"};
    const Status status = source.validate();
    if (!status) {
        return std::move(status).error();
    }
    constexpr std::size_t edge = kAiFlowEdgeWidth;
    constexpr std::size_t span = edge * 2;
    constexpr int radius = static_cast<int>(kAiFlowEdgeKernel / 2);
    if (source.width < edge) {
        return makeError(domain::contracts, ErrorCode::unsupported,
            "PISFlowAi edgeProcess 要求光流宽度至少为 10");
    }

    std::vector<float> raw(source.height * span * 2, 0.0F);
    std::vector<float> smoothed(raw.size(), 0.0F);
    const auto raw_at = [&](std::size_t y,
                            std::size_t x,
                            std::size_t channel) -> float& {
        return raw[(y * span + x) * 2 + channel];
    };
    const auto smoothed_at = [&](std::size_t y,
                                 std::size_t x,
                                 std::size_t channel) -> float& {
        return smoothed[(y * span + x) * 2 + channel];
    };

    for (std::size_t y = 0; y < source.height; ++y) {
        for (std::size_t x = 0; x < edge; ++x) {
            for (std::size_t channel = 0; channel < 2; ++channel) {
                raw_at(y, x, channel) = source.data[
                    y * source.row_stride +
                    (source.width - edge + x) * 2 + channel];
                raw_at(y, edge + x, channel) = source.data[
                    y * source.row_stride + x * 2 + channel];
            }
        }
    }

    const std::size_t center_begin = edge / 2;
    const std::size_t center_end = (edge * 3) / 2;
    for (std::size_t y = 0; y < source.height; ++y) {
        for (std::size_t channel = 0; channel < 2; ++channel) {
            float average = 0.0F;
            for (std::size_t x = center_begin; x < center_end; ++x) {
                average += raw_at(y, x, channel);
            }
            average /= static_cast<float>(edge);
            for (std::size_t x = center_begin; x < center_end; ++x) {
                raw_at(y, x, channel) = average;
            }
        }
    }

    constexpr float denominator =
        static_cast<float>(kAiFlowEdgeKernel *
                           kAiFlowEdgeKernel);
    for (std::size_t y = 0; y < source.height; ++y) {
        for (std::size_t x = 0; x < span; ++x) {
            for (std::size_t channel = 0; channel < 2; ++channel) {
                float sum = 0.0F;
                for (int dy = -radius; dy <= radius; ++dy) {
                    const std::size_t sy = reflect101(
                        static_cast<std::int64_t>(y) + dy,
                        source.height);
                    for (int dx = -radius; dx <= radius; ++dx) {
                        const std::size_t sx = reflect101(
                            static_cast<std::int64_t>(x) + dx, span);
                        sum += raw_at(sy, sx, channel);
                    }
                }
                smoothed_at(y, x, channel) = sum / denominator;
            }
        }
    }

    Flow output = copyFlow(source);
    for (std::size_t y = 0; y < source.height; ++y) {
        for (std::size_t x = 0; x < edge; ++x) {
            for (std::size_t channel = 0; channel < 2; ++channel) {
                output.values[y * output.row_stride +
                              (source.width - edge + x) * 2 + channel] =
                    smoothed_at(y, x, channel);
                output.values[y * output.row_stride + x * 2 + channel] =
                    smoothed_at(y, edge + x, channel);
            }
        }
    }
    return output;
}

Result<std::vector<float>> calculateAiFlowThresholds(
    const View& first,
    const View& second) {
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
            "PISFlowAi flow threshold 输入必须具有相同尺寸");
    }
    if (first.format != second.format) {
        return makeError(domain::contracts, ErrorCode::invalidFormat,
            "PISFlowAi flow threshold 输入必须具有相同像素格式");
    }
    if (first.width > static_cast<std::size_t>(
                          std::numeric_limits<std::int32_t>::max()) ||
        first.height > static_cast<std::size_t>(
                           std::numeric_limits<std::int32_t>::max())) {
        return makeError(domain::contracts, ErrorCode::outOfBounds,
            "PISFlowAi flow threshold 输入尺寸超过 int32");
    }

    std::vector<float> output(first.width, 0.0F);
    const std::int32_t height = static_cast<std::int32_t>(first.height);
    const float height_f = static_cast<float>(height);
    platforms::host::parallelForRows(first.width, [&](std::size_t begin, std::size_t end) {
    for (std::size_t x = begin; x < end; ++x) {
        std::int32_t top = 0;
        for (std::int32_t y = height - 1; y >= 0; --y) {
            if (alphaAt(second, x, static_cast<std::size_t>(y)) < 0.5F) {
                top = y + 1;
                break;
            }
        }

        std::int32_t bottom = height - 1;
        for (std::int32_t y = 0; y < height; ++y) {
            if (alphaAt(first, x, static_cast<std::size_t>(y)) < 0.5F) {
                bottom = y == 0 ? 0 : y - 1;
                break;
            }
        }

        const std::int32_t overlap = bottom - top;
        if (overlap < static_cast<std::int32_t>(
                          kAiFlowMinimumOverlap)) {
            output[x] = 0.0F;
            continue;
        }
        const float half =
            (static_cast<float>(overlap) -
             static_cast<float>(kAiFlowMinimumOverlap)) *
            0.5F;
        const float height_epsilon = height_f + kThresholdEpsilon;
        const float first_limit =
            half /
                (1.0F -
                 (static_cast<float>(bottom) - half) / height_epsilon) +
            kThresholdEpsilon;
        const float second_limit =
            height_epsilon * half /
                (static_cast<float>(top) + half) +
            kThresholdEpsilon;
        output[x] = std::min(
            std::min(first_limit, second_limit), height_f);
    }
    });
    return output;
}

Result<Flow> applyAiTemporalFilterFromViews(
    const View& firstMotion,
    const View& secondMotion,
    const FlowView& current_fusion,
    AiTemporalState* temporal_state) {
    ProfileScope profile{"ordinary.flow.temporal"};
    if (temporal_state == nullptr) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            "PISFlowAi 时序滤波需要有效状态对象");
    }
    const Status first_status = firstMotion.validate();
    if (!first_status) {
        return std::move(first_status).error();
    }
    const Status second_status = secondMotion.validate();
    if (!second_status) {
        return std::move(second_status).error();
    }
    const Status flow_status = current_fusion.validate();
    if (!flow_status) {
        return std::move(flow_status).error();
    }
    if (firstMotion.width != secondMotion.width ||
        firstMotion.height != secondMotion.height ||
        firstMotion.width != current_fusion.width ||
        firstMotion.height != current_fusion.height) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            "PISFlowAi motion 图与融合流必须具有相同尺寸");
    }
    if (firstMotion.format != secondMotion.format) {
        return makeError(domain::contracts, ErrorCode::invalidFormat,
            "PISFlowAi 时序滤波的两张 motion 图必须具有相同像素格式");
    }
    if (AiTemporalAccess::of(*temporal_state) == nullptr) {
        AiTemporalAccess::of(*temporal_state) =
            std::make_unique<AiTemporalState::Impl>();
    }
    AiTemporalState::Impl* state = AiTemporalAccess::of(*temporal_state).get();
    if (state->initialized &&
        (state->width != current_fusion.width ||
         state->height != current_fusion.height ||
         state->first_format != firstMotion.format ||
         state->second_format != secondMotion.format)) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            "PISFlowAi 时序状态几何已改变；请先 reset");
    }

    ProfileScope prepareProfile{"ordinary.flow.temporal.prepare"};
    auto current_first_rgba = convertToRgba8(firstMotion);
    if (!current_first_rgba) {
        return std::move(current_first_rgba).error();
    }
    auto current_second_rgba = convertToRgba8(secondMotion);
    if (!current_second_rgba) {
        return std::move(current_second_rgba).error();
    }
    Image current_first = std::move(current_first_rgba).value();
    Image current_second = std::move(current_second_rgba).value();
    Flow output = copyFlow(current_fusion);

    prepareProfile.finish();
    if (!state->initialized) {
        state->initialized = true;
        state->width = current_fusion.width;
        state->height = current_fusion.height;
        state->first_format = firstMotion.format;
        state->second_format = secondMotion.format;
        state->previous_first_motion = std::move(current_first);
        state->previous_second_motion = std::move(current_second);
        state->previous_fusion = output;
        return output;
    }

    const View current_first_view = current_first.view();
    const View current_second_view = current_second.view();
    const View previous_first_view =
        state->previous_first_motion.view();
    const View previous_second_view =
        state->previous_second_motion.view();
    const std::size_t upper_quarter = current_fusion.height / 4;
    const std::size_t lower_quarter =
        current_fusion.height - (current_fusion.height + 3) / 4;
    // The motion inputs are RGBA8. Materialize their exact normalized-half
    // differences once; no architecture intrinsics or changed FP rounding mode.
    static const auto byteDifference = [] {
        std::array<float,256> normalized{};
        std::array<float,256*256> table{};
        for(std::size_t i=0;i<256;++i)
            normalized[i]=halfRound(float(i)*(1.0F/255.0F));
        for(std::size_t a=0;a<256;++a)for(std::size_t b=0;b<256;++b)
            table[a*256+b]=std::fabs(halfRound(normalized[a]-normalized[b]));
        return table;
    }();
    ProfileScope pixelsProfile{"ordinary.flow.temporal.pixels"};
    for (std::size_t y = 0; y < current_fusion.height; ++y) {
        for (std::size_t x = 0; x < current_fusion.width; ++x) {
            const auto rgb_distance = [&](const View& current,
                                          const View& previous) {
                const auto* now=current.data+y*current.row_stride+x*4;
                const auto* old=previous.data+y*previous.row_stride+x*4;
                const std::array<float,3> difference{
                    byteDifference[std::size_t(now[0])*256+old[0]],
                    byteDifference[std::size_t(now[1])*256+old[1]],
                    byteDifference[std::size_t(now[2])*256+old[2]]};
                return detail::roundMotionSum(
                    detail::roundMotionSum(difference[0] + difference[1]) +
                    difference[2]);
            };
            const float first_difference = rgb_distance(
                current_first_view, previous_first_view);
            const float second_difference = rgb_distance(
                current_second_view, previous_second_view);
            const float motion = std::min(
                1.0F,
                std::max(first_difference, second_difference) *
                    kMotionScale);
            const std::size_t offset =
                y * current_fusion.row_stride + x * 2;
            const float vertical = current_fusion.data[offset + 1];
            if (!std::isfinite(current_fusion.data[offset]) ||
                !std::isfinite(vertical)) {
                return makeError(domain::contracts, ErrorCode::invalidArgument,
                    "PISFlowAi 时序融合流包含非有限值");
            }
            const float cap = y < upper_quarter || y > lower_quarter
                ? 0.5F
                : 0.800000011920929F;
            const float alpha = std::clamp(
                1.0F - (motion * 4.0F) * std::fabs(vertical),
                0.10000000149011612F, cap);
            const std::size_t output_offset =
                y * output.row_stride + x * 2;
            const std::size_t previous_offset =
                y * state->previous_fusion.row_stride + x * 2;
            for (std::size_t channel = 0; channel < 2; ++channel) {
                output.values[output_offset + channel] =
                    (1.0F - alpha) *
                        current_fusion.data[offset + channel] +
                    alpha * state->previous_fusion.values[
                        previous_offset + channel];
            }
        }
    }

    pixelsProfile.finish();
    ProfileScope historyProfile{"ordinary.flow.temporal.history"};
    state->previous_first_motion = std::move(current_first);
    state->previous_second_motion = std::move(current_second);
    state->previous_fusion = output;
    return output;
}

Result<ModelOutputInternal> runAiFlowModelFromViews(
    const View& first,
    const View& second) {
    const Status first_status = validateInput(first, "第一张模型输入图");
    if (!first_status) {
        return std::move(first_status).error();
    }
    const Status second_status = validateInput(second, "第二张模型输入图");
    if (!second_status) {
        return std::move(second_status).error();
    }
    if (first.format != second.format) {
        return makeError(domain::contracts, ErrorCode::invalidFormat,
            "PISFlowAi 模型的两张输入必须具有相同像素格式");
    }

    const Tensor input = makeModelInput(first, second);
    Tensor second_tensor;
    Tensor first_tensor = runModelGraph(input, &second_tensor);
    if (first_tensor.channels != 2 || first_tensor.width != kOutputWidth ||
        first_tensor.height != kOutputHeight || second_tensor.channels != 2 ||
        second_tensor.width != kOutputWidth ||
        second_tensor.height != kOutputHeight) {
        return makeError(domain::contracts, ErrorCode::invalidFormat,
                             "PISFlowAi 固定图产生了意外的输出形状");
    }

    ModelOutputInternal output;
    output.firstToSecond = convertFlow(first_tensor);
    output.secondToFirst = convertFlow(second_tensor);
    return output;
}

// seam 的宽高比决定模型网格（也就是 motion 图）的尺寸。
//
// 单独拿出来，是因为拆开之后**三个 stage 都要算它**：prepare 要它定 motion
// 尺寸、compose 要它把方向流裁到网格上。各算各的就等于同一个事实有三份可以
// 分叉的推导，而分叉的那一刻三边都"看起来对"。
Result<std::pair<std::size_t, std::size_t>> computationSizeForSeam(
    std::size_t seamWidth, std::size_t seamHeight) {
    if (seamWidth == 0 || seamHeight == 0) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            "PISFlowAi seam 尺寸不能为零");
    }
    if (seamWidth > std::numeric_limits<std::size_t>::max() / kOutputHeight) {
        return makeError(domain::contracts, ErrorCode::outOfBounds,
            "PISFlowAi 产品网格宽度计算溢出");
    }
    const std::size_t computationHeight = kOutputHeight;
    const std::size_t computationWidth =
        seamWidth * computationHeight / seamHeight;
    if (computationWidth == 0 || computationWidth > kOutputWidth) {
        return makeError(domain::contracts, ErrorCode::unsupported,
            "PISFlowAi seam 宽高比超出产品 480x48 模型网格");
    }
    return std::pair<std::size_t, std::size_t>{computationWidth,
                                               computationHeight};
}

// 两张 seam 输入的共同前置校验。prepare 与 compose 都要它——compose 不再经过
// prepare，所以那些"两张必须同尺寸同格式"的条件在它那一侧同样要成立。
Status validateSeamPair(const View& first_seam, const View& second_seam,
                        bool filterVerticalAlphaEdges) {
    const Status first_status = first_seam.validate();
    if (!first_status) return first_status;
    const Status second_status = second_seam.validate();
    if (!second_status) return second_status;
    if (first_seam.width != second_seam.width ||
        first_seam.height != second_seam.height) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            "PISFlowAi 的两张 seam 输入必须具有相同尺寸");
    }
    if (first_seam.format != second_seam.format) {
        return makeError(domain::contracts, ErrorCode::invalidFormat,
            "PISFlowAi 的两张 seam 输入必须具有相同像素格式");
    }
    if (filterVerticalAlphaEdges &&
        (!hasAlpha(first_seam.format) || !hasAlpha(second_seam.format))) {
        return makeError(domain::contracts, ErrorCode::invalidFormat,
            "FilterBgraShader 兼容入口要求两张 seam 输入均带四通道 alpha");
    }
    return success();
}

// 模型之后的全部后处理：融合 → 时序 → 5×5 → 边界接合 → 放大 → 逐列阈值。
//
// 它与推理之间**只隔着模型输出与两张 motion 图**，别的都由 seam 本身决定。
// 这一点是拆分能成立的全部理由：中间那一步可以落到 NPU 上，前后两步留在
// 哪个域由计划决定，而不是三步绑在一次函数调用里。
Result<AiFlowResultInternal> composeAiFlowFromGeometry(
    std::size_t width, std::size_t height, const View& first_motion,
    const View& second_motion, ModelOutputInternal modelOutput,
    AiFlowOptions options, AiTemporalState* temporal_state,
    std::vector<float> thresholds) {
    auto size = computationSizeForSeam(width, height);
    if (!size) return std::move(size).error();
    if (thresholds.size() != width || std::any_of(thresholds.begin(), thresholds.end(),
        [](float x){return !std::isfinite(x) || x < 0;}))
        return makeError(domain::contracts, ErrorCode::invalidArgument, "Invalid flow thresholds");
    const auto computationWidth = size.value().first, computationHeight = size.value().second;
    AiFlowResultInternal output;
    output.sourceWidth = width;
    output.sourceHeight = height;
    output.modelOutput = std::move(modelOutput);
    // Studio 在模型结果上直接执行 computeSeam、FusionMaxFlow、
    // 时序、5x5 与 edgeProcess；位移只在最终 warp 前按 seam
    // 尺寸缩放。因此这里保留产品网格，不提前放大方向流。
    output.firstToSecondGrid = cropFlowGrid(
        output.modelOutput.firstToSecond,
        computationWidth, computationHeight);
    output.secondToFirstGrid = cropFlowGrid(
        output.modelOutput.secondToFirst,
        computationWidth, computationHeight);
    if (options.materializeDiagnosticFlows) {
    output.firstToSecond = resizeFlowToInput(
        output.firstToSecondGrid,
        width, height);
    output.secondToFirst = resizeFlowToInput(
        output.secondToFirstGrid,
        width, height);
    }
    auto fused = fuseAiFlowsFromViews(
        output.firstToSecondGrid.view(),
        output.secondToFirstGrid.view());
    if (!fused) {
        return std::move(fused).error();
    }
    output.alignmentGrid = std::move(fused).value();

    if (temporal_state != nullptr) {
        auto filtered = applyAiTemporalFilterFromViews(
            first_motion, second_motion,
            output.alignmentGrid.view(), temporal_state);
        if (!filtered) {
            return std::move(filtered).error();
        }
        output.alignmentGrid = std::move(filtered).value();
    }
    if (options.applyProductFilter) {
        auto filtered = filterAiFlowBox5x5FromViews(
            output.alignmentGrid.view());
        if (!filtered) {
            return std::move(filtered).error();
        }
        output.alignmentGrid = std::move(filtered).value();
    }
    if (options.applyWrapEdgeProcess) {
        auto edge_processed = processAiFlowWrapEdgesFromViews(
            output.alignmentGrid.view());
        if (!edge_processed) {
            return std::move(edge_processed).error();
        }
        output.alignmentGrid = std::move(edge_processed).value();
    }

    output.computationWidth = computationWidth;
    output.computationHeight = computationHeight;
    output.flowScaleW = static_cast<float>(width) /
                          static_cast<float>(computationWidth);
    output.flowScaleH = static_cast<float>(height) /
                          static_cast<float>(computationHeight);
    if (options.materializeDiagnosticFlows)
        output.alignment = resizeFlowToInput(
            output.alignmentGrid, width, height);

    output.flowThresholds = std::move(thresholds);
    output.filteredVerticalAlphaEdges =
        options.filterVerticalAlphaEdges;
    return output;
}

Result<AiFlowResultInternal> composeAiFlowFromViews(
    const View& first_seam,
    const View& second_seam,
    const View& first_motion,
    const View& second_motion,
    ModelOutputInternal modelOutput,
    AiFlowOptions options,
    AiTemporalState* temporal_state) {
    if (Status ok = validateSeamPair(first_seam, second_seam,
                                     options.filterVerticalAlphaEdges);
        !ok) {
        return std::move(ok).error();
    }
    auto size = computationSizeForSeam(first_seam.width, first_seam.height);
    if (!size) return std::move(size).error();
    const std::size_t computationWidth = size.value().first;
    const std::size_t computationHeight = size.value().second;

    // motion 图必须正好在产品网格上，但**这条不写在这里**：
    // `applyAiTemporalFilterFromViews` 已经要求 motion 与融合流同尺寸，而融合流
    // 就在这个网格上——同一个条件，同一个网格。这里曾经加过一条一模一样的前置
    // 检查，变异测试当场指出它是惰性的：删掉之后没有任何输入的行为改变，因为
    // 每一条都被下游那条拦住了。**被后面的检查完全覆盖的检查不是"多一层保险"，
    // 是一段永远不会执行到 else 分支的代码。**

    // 逐列阈值读的是**规范化并按开关处理过**的整张 seam，不是 motion 图。
    // 这一段与 preparePipeline 里那一段是同一件事，所以走同一条路径。
    // Thresholds read alpha only. RGBA/BGRA share its byte position, so retain
    // the mapped image unless the explicit edge filter requires a writable copy.
    Image first_filtered, second_filtered;
    View first_threshold = first_seam, second_threshold = second_seam;
    if (options.filterVerticalAlphaEdges) {
        auto first_rgba = convertToRgba8(first_seam);
        if (!first_rgba) return std::move(first_rgba).error();
        auto second_rgba = convertToRgba8(second_seam);
        if (!second_rgba) return std::move(second_rgba).error();
        first_filtered = std::move(first_rgba).value();
        second_filtered = std::move(second_rgba).value();
        clearVerticalAlphaEdges(&first_filtered, &second_filtered);
        first_threshold = first_filtered.view();
        second_threshold = second_filtered.view();
    }

    auto thresholds = calculateAiFlowThresholds(first_threshold, second_threshold);
    if (!thresholds) return std::move(thresholds).error();
    return composeAiFlowFromGeometry(first_seam.width, first_seam.height,
        first_motion, second_motion, std::move(modelOutput), options, temporal_state,
        std::move(thresholds).value());
}

Result<AiFlowResultInternal> estimateAiFlowFromViews(
    const View& first_seam,
    const View& second_seam,
    AiFlowOptions options,
    AiTemporalState* temporal_state) {
    // **这条便捷入口现在就是三步的组合。** 拆开之后如果它还各写一份，两条路
    // 立刻会分叉，而分叉处正好是最难对照的那些（裁到网格、放大、阈值读哪张图）。
    if (Status ok = validateSeamPair(first_seam, second_seam,
                                     options.filterVerticalAlphaEdges);
        !ok) {
        return std::move(ok).error();
    }
    auto size = computationSizeForSeam(first_seam.width, first_seam.height);
    if (!size) return std::move(size).error();

    auto prepared = preparePipeline(
        first_seam, second_seam, size.value().first, size.value().second,
        options.filterVerticalAlphaEdges);
    if (!prepared) {
        return std::move(prepared).error();
    }
    PreparedPipeline pipeline = std::move(prepared).value();
    auto modelOutput = runAiFlowModelFromViews(
        pipeline.public_inputs.firstModel.view(),
        pipeline.public_inputs.secondModel.view());
    if (!modelOutput) {
        return std::move(modelOutput).error();
    }
    return composeAiFlowFromViews(
        first_seam, second_seam, pipeline.public_inputs.firstMotion.view(),
        pipeline.public_inputs.secondMotion.view(),
        std::move(modelOutput).value(), options, temporal_state);
}

Result<WarpedPairInternal> warpAiFlowAlignedPairFromViews(
    const View& upper,
    const View& lower,
    const FlowView& alignment,
    const std::vector<float>& flowThresholds,
    FlowWarpOptions options) {
    const Status upper_status = upper.validate();
    if (!upper_status) {
        return std::move(upper_status).error();
    }
    const Status lower_status = lower.validate();
    if (!lower_status) {
        return std::move(lower_status).error();
    }
    const Status flow_status = alignment.validate();
    if (!flow_status) {
        return std::move(flow_status).error();
    }
    if (upper.width != lower.width || upper.height != lower.height ||
        upper.format != lower.format) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            "PISFlowAi warp 的两张输入必须具有相同尺寸和格式");
    }
    if (flowThresholds.size() < upper.width) {
        return makeError(domain::contracts, ErrorCode::outOfBounds,
            "PISFlowAi warp 的 flow threshold 列数不足");
    }
    if (!std::isfinite(options.scaleFactorW) ||
        !std::isfinite(options.scaleFactorH) ||
        options.scaleFactorW <= 0.0F ||
        options.scaleFactorH <= 0.0F) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            "PISFlowAi warp 的光流缩放必须为有限正数");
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
    const std::size_t channels = channelCount(upper.format);
    std::atomic<bool> invalidFlow{false};
    platforms::host::parallelForRows(upper.height, [&](std::size_t begin, std::size_t end) {
    for (std::size_t y = begin; y < end; ++y) {
        const float t =
            (static_cast<float>(y) + 0.5F) / height;
        const float one_minus_t = 1.0F - t;
        for (std::size_t x = 0; x < upper.width; ++x) {
            const float u =
                (static_cast<float>(x) + 0.5F) / width;
            const auto sampled_flow = sampleFlowNormalized(alignment, u, t);
            const float flow_x =
                sampled_flow[0] * options.scaleFactorW;
            const float flow_y =
                sampled_flow[1] * options.scaleFactorH;
            const float threshold = flowThresholds[x];
            if (!std::isfinite(flow_x) || !std::isfinite(flow_y) ||
                !std::isfinite(threshold) || threshold < 0.0F) {
                invalidFlow.store(true, std::memory_order_relaxed);
                continue;
            }

            std::uint8_t* upper_pixel =
                output.upper.pixels.data() +
                y * output.upper.row_stride + x * channels;
            std::uint8_t* lower_pixel =
                output.lower.pixels.data() +
                y * output.lower.row_stride + x * channels;

            const float upper_delta_y = std::min(-flow_y, threshold);
            const float upper_center_y =
                (height + upper_delta_y) * t;
            if (upper_center_y >= 0.0F && upper_center_y <= height) {
                float upper_center_x =
                    width * u + (-flow_x) * t;
                if (upper_center_x > width) {
                    upper_center_x += 1.0F - width;
                }
                sampleImageAtCenter(
                    upper, upper_center_x, upper_center_y, upper_pixel);
            } else {
                std::fill_n(upper_pixel, channels, std::uint8_t{0});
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
                    lower, lower_center_x, lower_center_y, lower_pixel);
            } else {
                std::fill_n(lower_pixel, channels, std::uint8_t{0});
            }
        }
    }
    });
    if (invalidFlow.load(std::memory_order_relaxed))
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "PISFlowAi warp 的光流或 threshold 包含非法值");
    return output;
}

Result<WarpedPairInternal> warpAiResultAlignedPairFromViews(
    const View& upper,
    const View& lower,
    const AiFlowResult& flow) {
    const bool has_product_grid =
        flow.alignmentGrid.width != 0 || flow.alignmentGrid.height != 0 ||
        !flow.alignmentGrid.values.empty();
    const FlowView alignment = has_product_grid
        ? toFlowView(flow.alignmentGrid.span())
        : toFlowView(flow.alignment.span());
    FlowWarpOptions warp_options;
    if (has_product_grid) {
        if (flow.computationWidth != flow.alignmentGrid.width ||
            flow.computationHeight != flow.alignmentGrid.height) {
            return makeError(domain::contracts, ErrorCode::invalidArgument,
                "PISFlowAi 产品网格与记录的计算尺寸不一致");
        }
        warp_options.scaleFactorW = flow.flowScaleW;
        warp_options.scaleFactorH = flow.flowScaleH;
    }

    if (flow.filteredVerticalAlphaEdges) {
        if (!hasAlpha(upper.format) || !hasAlpha(lower.format) ||
            upper.format != lower.format ||
            upper.width != lower.width || upper.height != lower.height) {
            return makeError(domain::contracts, ErrorCode::invalidFormat,
                "FilterBgraShader warp 要求同尺寸、同格式的四通道 alpha 输入");
        }
        auto filtered_upper = copyImagePreservingFormat(upper);
        if (!filtered_upper) {
            return std::move(filtered_upper).error();
        }
        auto filtered_lower = copyImagePreservingFormat(lower);
        if (!filtered_lower) {
            return std::move(filtered_lower).error();
        }
        Image first = std::move(filtered_upper).value();
        Image second = std::move(filtered_lower).value();
        clearVerticalAlphaEdges(&first, &second);
        return warpAiFlowAlignedPairFromViews(
            first.view(), second.view(), alignment,
            flow.flowThresholds, warp_options);
    }
    return warpAiFlowAlignedPairFromViews(
        upper, lower, alignment, flow.flowThresholds, warp_options);
}


// ---- 公开入口：在这里做一次 ImageSpan/View 与 Flow/FlowBuffer 的转换 ----

namespace {

Result<AiFlowResult> toPublicResult(AiFlowResultInternal&& value) {
    AiFlowResult out;
    out.sourceWidth = value.sourceWidth;
    out.sourceHeight = value.sourceHeight;
    out.modelOutput.firstToSecond =
        toFlowBuffer(std::move(value.modelOutput.firstToSecond));
    out.modelOutput.secondToFirst =
        toFlowBuffer(std::move(value.modelOutput.secondToFirst));
    out.firstToSecondGrid = toFlowBuffer(std::move(value.firstToSecondGrid));
    out.secondToFirstGrid = toFlowBuffer(std::move(value.secondToFirstGrid));
    out.alignmentGrid = toFlowBuffer(std::move(value.alignmentGrid));
    out.firstToSecond = toFlowBuffer(std::move(value.firstToSecond));
    out.secondToFirst = toFlowBuffer(std::move(value.secondToFirst));
    out.alignment = toFlowBuffer(std::move(value.alignment));
    out.computationWidth = value.computationWidth;
    out.computationHeight = value.computationHeight;
    out.flowScaleW = value.flowScaleW;
    out.flowScaleH = value.flowScaleH;
    out.flowThresholds = std::move(value.flowThresholds);
    out.filteredVerticalAlphaEdges = value.filteredVerticalAlphaEdges;
    return out;
}

FlowWarpedPair toPublicPair(WarpedPairInternal&& pair) {
    return FlowWarpedPair{toImageBuffer(std::move(pair.upper)),
                          toImageBuffer(std::move(pair.lower))};
}

}  // namespace

Result<AiModelOutput> runAiFlowModel(
    const platforms::host::ImageSpan& first,
    const platforms::host::ImageSpan& second) {
    Result<View> a = toView(first);
    if (!a) return std::move(a).error();
    Result<View> b = toView(second);
    if (!b) return std::move(b).error();
    Result<ModelOutputInternal> output =
        runAiFlowModelFromViews(a.value(), b.value());
    if (!output) return std::move(output).error();
    ModelOutputInternal value = std::move(output).value();
    return AiModelOutput{toFlowBuffer(std::move(value.firstToSecond)),
                         toFlowBuffer(std::move(value.secondToFirst))};
}

Result<platforms::host::FlowBuffer> fuseAiFlows(
    const platforms::host::FlowSpan& firstToSecond,
    const platforms::host::FlowSpan& secondToFirst, int maxclip) {
    Result<Flow> fused = fuseAiFlowsFromViews(
        toFlowView(firstToSecond), toFlowView(secondToFirst), maxclip);
    if (!fused) return std::move(fused).error();
    return toFlowBuffer(std::move(fused).value());
}

Result<platforms::host::FlowBuffer> filterAiFlowBox5x5(
    const platforms::host::FlowSpan& source) {
    Result<Flow> filtered = filterAiFlowBox5x5FromViews(toFlowView(source));
    if (!filtered) return std::move(filtered).error();
    return toFlowBuffer(std::move(filtered).value());
}

Result<platforms::host::FlowBuffer> processAiFlowWrapEdges(
    const platforms::host::FlowSpan& source) {
    Result<Flow> processed =
        processAiFlowWrapEdgesFromViews(toFlowView(source));
    if (!processed) return std::move(processed).error();
    return toFlowBuffer(std::move(processed).value());
}

Result<platforms::host::FlowBuffer> applyAiTemporalFilter(
    const platforms::host::ImageSpan& firstMotion,
    const platforms::host::ImageSpan& secondMotion,
    const platforms::host::FlowSpan& currentFusion,
    AiTemporalState* temporalState) {
    Result<View> a = toView(firstMotion);
    if (!a) return std::move(a).error();
    Result<View> b = toView(secondMotion);
    if (!b) return std::move(b).error();
    Result<Flow> filtered = applyAiTemporalFilterFromViews(
        a.value(), b.value(), toFlowView(currentFusion), temporalState);
    if (!filtered) return std::move(filtered).error();
    return toFlowBuffer(std::move(filtered).value());
}

// `prepareAiFlowInputs` 的公开入口。
//
// 头文件里一直声明着它，但**从来没有定义过**——内部那个同名重载收的是内部
// `View`，所以链接期一直没人发现。第一个真的调用它的是把 AI 光流拆成三步的
// 那条路：拆开之后 prepare 成了独立的一步，它必须能从外面调到。
Result<AiPreparedInputs> prepareAiFlowInputs(
    const platforms::host::ImageSpan& first,
    const platforms::host::ImageSpan& second, std::size_t motionWidth,
    std::size_t motionHeight, bool filterVerticalAlphaEdges) {
    Result<View> a = toView(first);
    if (!a) return std::move(a).error();
    Result<View> b = toView(second);
    if (!b) return std::move(b).error();
    return prepareAiFlowInputs(a.value(), b.value(), motionWidth, motionHeight,
                               filterVerticalAlphaEdges);
}

Result<AiPreparedModelInputs> prepareAiFlowModelInputs(
    const platforms::host::ImageSpan& first,
    const platforms::host::ImageSpan& second, bool filterVerticalAlphaEdges) {
    Result<View> a = toView(first);
    if (!a) return std::move(a).error();
    Result<View> b = toView(second);
    if (!b) return std::move(b).error();
    // motion 尺寸在这里无关紧要，但 `preparePipeline` 仍然要一个合法值——
    // 传 1×1 是**最便宜的合法值**，算出来的两张 motion 图随即被丢掉。
    // 让它算一遍 1×1 比给 preparePipeline 加一个"要不要算 motion"的开关便宜：
    // 那个开关会让同一段代码有两条路径，而两条路径迟早会分叉。
    auto prepared = preparePipeline(a.value(), b.value(), 1U, 1U,
                                    filterVerticalAlphaEdges);
    if (!prepared) return std::move(prepared).error();
    PreparedInputsInternal internal = std::move(prepared).value().public_inputs;
    return AiPreparedModelInputs{toImageBuffer(std::move(internal.firstModel)),
                                 toImageBuffer(std::move(internal.secondModel))};
}

Result<platforms::host::ImageBuffer> resampleAiFlowMotion(
    const platforms::host::ImageSpan& modelInput, std::size_t motionWidth,
    std::size_t motionHeight) {
    Result<View> source = toView(modelInput);
    if (!source) return std::move(source).error();
    if (motionWidth == 0 || motionHeight == 0) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "PISFlowAi motion 纹理尺寸不能为空");
    }
    auto resampled =
        gaussianResampleRgba8(source.value(), motionWidth, motionHeight);
    if (!resampled) return std::move(resampled).error();
    return toImageBuffer(std::move(resampled).value());
}

Result<std::pair<std::size_t, std::size_t>> aiFlowComputationSize(
    std::size_t seamWidth, std::size_t seamHeight) {
    return computationSizeForSeam(seamWidth, seamHeight);
}

Result<AiFlowResult> composeAiFlow(
    const platforms::host::ImageSpan& firstSeam,
    const platforms::host::ImageSpan& secondSeam,
    const platforms::host::ImageSpan& firstMotion,
    const platforms::host::ImageSpan& secondMotion,
    const AiModelOutput& modelOutput, AiFlowOptions options,
    AiTemporalState* temporalState) {
    Result<View> a = toView(firstSeam);
    if (!a) return std::move(a).error();
    Result<View> b = toView(secondSeam);
    if (!b) return std::move(b).error();
    // motion 只在有时序状态时被读。没有状态时给一对空视图是合法的，
    // 所以这里不强制它们可转换——但一旦要用，上面那层会校验几何。
    View firstMotionView{};
    View secondMotionView{};
    if (temporalState != nullptr) {
        Result<View> m0 = toView(firstMotion);
        if (!m0) return std::move(m0).error();
        Result<View> m1 = toView(secondMotion);
        if (!m1) return std::move(m1).error();
        firstMotionView = m0.value();
        secondMotionView = m1.value();
    }
    ModelOutputInternal internal;
    internal.firstToSecond = toFlow(modelOutput.firstToSecond.span());
    internal.secondToFirst = toFlow(modelOutput.secondToFirst.span());
    Result<AiFlowResultInternal> result = composeAiFlowFromViews(
        a.value(), b.value(), firstMotionView, secondMotionView,
        std::move(internal), options, temporalState);
    if (!result) return std::move(result).error();
    return toPublicResult(std::move(result).value());
}

Result<AiFlowResult> composeAiFlowWithThresholds(
    std::size_t width, std::size_t height,
    const platforms::host::ImageSpan& firstMotion,
    const platforms::host::ImageSpan& secondMotion,
    const AiModelOutput& modelOutput, std::vector<float> thresholds,
    AiFlowOptions options, AiTemporalState* temporalState) {
    View a{}, b{};
    if (temporalState) {
        auto first = toView(firstMotion), second = toView(secondMotion);
        if (!first) return std::move(first).error();
        if (!second) return std::move(second).error();
        a = first.value(); b = second.value();
    }
    ModelOutputInternal model;
    model.firstToSecond = toFlow(modelOutput.firstToSecond.span());
    model.secondToFirst = toFlow(modelOutput.secondToFirst.span());
    auto result = composeAiFlowFromGeometry(width,height,a,b,std::move(model),
        options,temporalState,std::move(thresholds));
    if (!result) return std::move(result).error();
    return toPublicResult(std::move(result).value());
}

Result<AiFlowResult> estimateAiFlow(
    const platforms::host::ImageSpan& firstSeam,
    const platforms::host::ImageSpan& secondSeam, AiFlowOptions options,
    AiTemporalState* temporalState) {
    Result<View> a = toView(firstSeam);
    if (!a) return std::move(a).error();
    Result<View> b = toView(secondSeam);
    if (!b) return std::move(b).error();
    Result<AiFlowResultInternal> result =
        estimateAiFlowFromViews(a.value(), b.value(), options, temporalState);
    if (!result) return std::move(result).error();
    return toPublicResult(std::move(result).value());
}

Result<FlowWarpedPair> warpAiFlowAlignedPair(
    const platforms::host::ImageSpan& upper,
    const platforms::host::ImageSpan& lower,
    const platforms::host::FlowSpan& alignment,
    const std::vector<float>& flowThresholds, FlowWarpOptions options) {
    Result<View> a = toView(upper);
    if (!a) return std::move(a).error();
    Result<View> b = toView(lower);
    if (!b) return std::move(b).error();
    Result<WarpedPairInternal> warped = warpAiFlowAlignedPairFromViews(
        a.value(), b.value(), toFlowView(alignment), flowThresholds, options);
    if (!warped) return std::move(warped).error();
    return toPublicPair(std::move(warped).value());
}

Result<FlowWarpedPair> warpAiFlowAlignedPair(
    const platforms::host::ImageSpan& upper,
    const platforms::host::ImageSpan& lower, const AiFlowResult& flow) {
    Result<View> a = toView(upper);
    if (!a) return std::move(a).error();
    Result<View> b = toView(lower);
    if (!b) return std::move(b).error();
    Result<WarpedPairInternal> warped =
        warpAiResultAlignedPairFromViews(a.value(), b.value(), flow);
    if (!warped) return std::move(warped).error();
    return toPublicPair(std::move(warped).value());
}

}  // namespace pano::recipes::studio1211
