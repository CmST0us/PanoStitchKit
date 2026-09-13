#include "pano/platforms/host/compensation_correct.hpp"

#include <algorithm>
#include <cmath>

#include "pano/platforms/host/metal_compatible_math.hpp"
#include "pano/platforms/host/parallel_for.hpp"
#include "pixel_quantize.hpp"

namespace pano::platforms::host {
namespace {

constexpr std::size_t kMaximumSide = 16384;
// 253.5/256。alpha 实际按 byte/255 归一化，所以 252 被拒绝、253 被保留。
// 保留原浮点阈值；不要把分母误当成 256 而改成 byte >= 254。
constexpr float kOpaqueThreshold = 0.990234375F;

Error invalid(std::string message) {
    return makeError(domain::platform, ErrorCode::invalidArgument,
                     std::move(message));
}

}  // namespace

Result<std::array<ImageBuffer, 2>> correctCompensation(
    ImageSpan first, ImageSpan second, const AiCompensation& compensation,
    CompensationDevice device) {
    if (Status status = first.validate(); !status) return std::move(status).error();
    if (Status status = second.validate(); !status) {
        return std::move(status).error();
    }
    const ImageDescriptor& a = first.descriptor;
    const ImageDescriptor& b = second.descriptor;
    if (a.width != b.width || a.height != b.height) {
        return invalid("补偿的两路图像尺寸不一致");
    }
    if (a.sample != b.sample || a.channels != b.channels) {
        return invalid("补偿的两路图像像素格式不一致");
    }
    if (a.sample != SampleType::unorm8 || !a.hasAlpha || !b.hasAlpha ||
        (a.channels != ChannelOrder::rgba && a.channels != ChannelOrder::bgra)) {
        return makeError(domain::platform, ErrorCode::unsupported,
                         "补偿只实现了 8 bit 四通道带 alpha 的输入");
    }
    if (a.width > kMaximumSide || a.height > kMaximumSide) {
        return makeError(domain::platform, ErrorCode::outOfBounds,
                         "补偿的图像超出支持的最大边长");
    }
    if (device != CompensationDevice::suppressTranslucent &&
        device != CompensationDevice::keepTranslucent) {
        return invalid("补偿采样策略取值无效");
    }

    const std::size_t width = a.width;
    const std::size_t height = a.height;

    // 水平项先截成整数再与 h*0.5f 相加。这个截断是着色器的写法，不是
    // 笔误——去掉它会让某些宽高上的作用高度差一行。
    unsigned effective = static_cast<unsigned>(height);
    if (static_cast<float>(width) * 0.038F < static_cast<float>(height)) {
        effective = static_cast<unsigned>(
            static_cast<float>(height) * 0.5F +
            static_cast<float>(
                static_cast<unsigned>(static_cast<float>(width) * 0.019F)));
    }
    if (effective == 0) return invalid("补偿的边缘作用高度为零");

    for (unsigned eye = 0; eye < 2; ++eye) {
        if (compensation.verticalAlpha[eye].size() != height ||
            compensation.horizontalFactors[eye].size() != width * 4 ||
            compensation.edgeGains[eye].size() != width * 3) {
            return invalid("补偿参数的长度与图像尺寸不一致");
        }
        for (float alpha : compensation.verticalAlpha[eye]) {
            if (!std::isfinite(alpha) || alpha < 0.0F || alpha > 1.0F) {
                return invalid("补偿的垂直权重不在 [0,1] 内");
            }
        }
        for (const std::vector<float>* values :
             {&compensation.horizontalFactors[eye],
              &compensation.edgeGains[eye]}) {
            for (float gain : *values) {
                if (!std::isfinite(gain)) return invalid("补偿增益不是有限值");
            }
        }
    }

    const float inverseEffective =
        metalFastReciprocal(static_cast<float>(effective));
    const std::size_t redChannel = channelIndex(a.channels, 0);
    const std::size_t blueChannel = channelIndex(a.channels, 2);
    static const NormalizedByte normalized;
    const auto saturate = [](float value) {
        return std::clamp(value, 0.0F, 1.0F);
    };

    std::array<ImageBuffer, 2> out;
    const ImageSpan inputs[] = {first, second};
    for (unsigned eye = 0; eye < 2; ++eye) {
        Result<ImageBuffer> allocated = ImageBuffer::allocate(a);
        if (!allocated) return std::move(allocated).error();
        out[eye] = std::move(allocated).value();
        ImageBuffer& image = out[eye];
        const ImageSpan input = inputs[eye];

        parallelForRows(height, [&](std::size_t begin, std::size_t end) {
            for (std::size_t y = begin; y < end; ++y) {
                // 第二路按 uint32 回绕作差，与着色器一致：行落在作用区
                // 之外时差值是一个巨大的正数，转 float 再 clamp 得到 0。
                // 换成有符号判负会在边界那一行上差一个量化级。
                const float weight =
                    eye != 0
                        ? saturate(std::fma(
                              -static_cast<float>(
                                  static_cast<std::uint32_t>(effective) -
                                  static_cast<std::uint32_t>(height) +
                                  static_cast<std::uint32_t>(y)),
                              inverseEffective, 1.0F))
                        : saturate(static_cast<float>(y) * inverseEffective);
                const float verticalAlpha = compensation.verticalAlpha[eye][y];

                for (std::size_t x = 0; x < width; ++x) {
                    const std::uint8_t* src = input.pixel(x, y);
                    std::uint8_t* dst = image.row(y) + x * 4;
                    const float alpha = normalized.values[src[3]];
                    // 半透明样本整像素跳过，输出留全零——包括 alpha。
                    if (alpha < kOpaqueThreshold) continue;

                    const float r = normalized.values[src[redChannel]];
                    const float g = normalized.values[src[1]];
                    const float blueIn = normalized.values[src[blueChannel]];
                    const float luma = std::fma(
                        blueIn, 0.114F, std::fma(g, 0.587F, r * 0.299F));
                    float color[] = {luma, std::fma(r - luma, 0.713F, 0.5F),
                                     std::fma(blueIn - luma, 0.564F, 0.5F)};

                    for (unsigned k = 0; k < 3; ++k) {
                        const float adjusted =
                            std::clamp((compensation.horizontalFactors[eye]
                                                    [x * 4 + k] *
                                        100.0F) *
                                           color[k],
                                       0.0F, 100.0F) *
                            0.01F;
                        // Metal 的 mix 降解成两次 fma。先把端点相减再乘
                        // 会换一种舍入，结果差一个 ulp。
                        const float mixed = std::fma(
                            adjusted, verticalAlpha,
                            std::fma(-color[k], verticalAlpha, color[k]));
                        color[k] = saturate(std::fma(
                            weight, compensation.edgeGains[eye][x * 3 + k],
                            mixed));
                    }

                    const float blue = std::fma(color[2] - 0.5F,
                                                1.7730495929718018F, color[0]);
                    const float red = std::fma(color[1] - 0.5F,
                                               1.4025245904922485F, color[0]);
                    const float green =
                        std::fma(red, -0.299F,
                                 std::fma(blue, -0.114F, color[0])) *
                        1.7035775184631348F;

                    dst[redChannel] = quantizeUnit(red);
                    dst[1] = quantizeUnit(green);
                    dst[blueChannel] = quantizeUnit(blue);
                    dst[3] = quantizeUnit(alpha);
                }
            }
        });
    }
    return out;
}

}  // namespace pano::platforms::host
