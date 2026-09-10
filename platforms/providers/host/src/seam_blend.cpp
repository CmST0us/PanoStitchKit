#include "pano/platforms/host/seam_blend.hpp"

#include <algorithm>
#include <cmath>

#include "pano/platforms/host/metal_compatible_math.hpp"
#include "pano/platforms/host/parallel_for.hpp"

namespace pano::platforms::host {
namespace {

// 输入宽高的上限。超出它的图像不是本管线会遇到的输入，早报错比让
// 后面的 int 运算悄悄溢出好。
constexpr std::size_t kMaximumSide = 16384;

Error invalid(std::string message) {
    return makeError(domain::platform, ErrorCode::invalidArgument, std::move(message));
}

// 两路必须同尺寸、同格式、且带 alpha：alpha 承载遮罩，缺了它就没有
// "这个样本是否有效"的信息。
Status validatePair(const ImageSpan& first, const ImageSpan& second,
                    const WarpedMaskBoundaries& boundaries,
                    const std::vector<std::int32_t>& seam) {
    if (Status status = first.validate(); !status) return status;
    if (Status status = second.validate(); !status) return status;
    const ImageDescriptor& a = first.descriptor;
    const ImageDescriptor& b = second.descriptor;
    if (a.width != b.width || a.height != b.height) {
        return invalid("接缝混合的两路图像尺寸不一致");
    }
    if (a.sample != b.sample || a.channels != b.channels) {
        return invalid("接缝混合的两路图像像素格式不一致");
    }
    if (a.sample != SampleType::unorm8 || !a.hasAlpha || !b.hasAlpha ||
        (a.channels != ChannelOrder::rgba && a.channels != ChannelOrder::bgra)) {
        return makeError(domain::platform, ErrorCode::unsupported,
                         "接缝混合只实现了 8 bit 四通道带 alpha 的输入");
    }
    if (a.width > kMaximumSide || a.height > kMaximumSide) {
        return makeError(domain::platform, ErrorCode::outOfBounds,
                         "接缝混合的图像超出支持的最大边长");
    }
    if (boundaries.firstImageLastValidRow.size() != a.width ||
        boundaries.secondImageFirstValidRow.size() != a.width ||
        seam.size() != a.width) {
        return invalid("遮罩边界或接缝的长度与图像宽度不一致");
    }

    // 第二路的首个有效行可以等于 height，表示整列都没有有效样本；
    // 另外两个数组是行号，上界是 height-1。
    const std::int32_t height = static_cast<std::int32_t>(a.height);
    const std::vector<std::int32_t>* columns[] = {
        &boundaries.firstImageLastValidRow,
        &boundaries.secondImageFirstValidRow, &seam};
    for (unsigned index = 0; index < 3; ++index) {
        const std::int32_t limit = index == 1 ? height : height - 1;
        for (std::int32_t row : *columns[index]) {
            if (row < 0 || row > limit) {
                return makeError(domain::platform, ErrorCode::outOfBounds,
                                 "遮罩边界或接缝的行号落在图像之外");
            }
        }
    }
    return success();
}

// 一列的过渡带。inverse 用 Metal 的近似倒数，不是 1/(bottom-top)：
// 差别只有 1 ulp，但会在过渡带上留下与 GPU 不同的量化台阶。
struct ColumnRamp {
    std::int32_t top;
    std::int32_t bottom;
    float inverse;
};

ColumnRamp solveColumnRamp(std::int32_t firstLastValid,
                           std::int32_t secondFirstValid, std::int32_t seamRow,
                           std::int32_t height, SeamBlendProfile profile) {
    const float margin =
        static_cast<float>(firstLastValid - secondFirstValid) *
        profile.marginFraction;
    const float low = static_cast<float>(secondFirstValid) + margin;
    const float high = static_cast<float>(firstLastValid) - margin;
    const float start = std::max(
        std::min(static_cast<float>(seamRow + profile.seamOffset), high) -
            profile.rampRows,
        low);
    const std::int32_t top =
        std::clamp(static_cast<std::int32_t>(start), 0, height - 1);
    std::int32_t bottom = std::clamp(
        static_cast<std::int32_t>(std::min(start + profile.rampRows, high)), 0,
        height - 1);
    // 空过渡带会让倒数变成除零。带至少一行宽，硬切换由 top/bottom 的
    // 位置表达，而不是由退化的宽度表达。
    bottom = bottom > top ? bottom : top + 1;
    return ColumnRamp{top, bottom,
                      metalFastReciprocal(static_cast<float>(bottom - top))};
}

// 归一化查表。逐像素做 x/255.f 会引入一次额外的除法舍入，查表则和
// 着色器的常量表一致。
struct NormalizedByte {
    float values[256];
    NormalizedByte() noexcept {
        for (unsigned index = 0; index < 256; ++index) {
            values[index] = static_cast<float>(index) / 255.0F;
        }
    }
};

// 单位区间浮点量化回 8 bit：就近舍入，平局取偶。中间量用 double，
// 因为 float 下 0.5 的平局判定会被前一步的舍入吃掉。
inline std::uint8_t quantize(float value) noexcept {
    const double scaled = static_cast<double>(std::clamp(value, 0.0F, 1.0F)) *
                          255.0;
    const unsigned truncated = static_cast<unsigned>(scaled);
    const double fraction = scaled - truncated;
    return static_cast<std::uint8_t>(
        truncated +
        (fraction > 0.5 || (fraction == 0.5 && (truncated & 1) != 0)));
}

// 输出沿用输入的语义描述，但 alpha 恒为 255：过渡带已经把两路合成一路，
// 再让 alpha 携带遮罩信息，下游会以为这里还有第二次合成的机会。
Result<ImageBuffer> allocateOutput(const ImageDescriptor& source) {
    return ImageBuffer::allocate(source);
}

}  // namespace

Result<ImageBuffer> blendSeam(ImageSpan first, ImageSpan second,
                              const WarpedMaskBoundaries& boundaries,
                              const std::vector<std::int32_t>& seam,
                              SeamBlendProfile profile) {
    if (Status status = validatePair(first, second, boundaries, seam);
        !status) {
        return std::move(status).error();
    }

    Result<ImageBuffer> allocated = allocateOutput(first.descriptor);
    if (!allocated) return std::move(allocated).error();
    ImageBuffer out = std::move(allocated).value();

    const std::size_t width = first.descriptor.width;
    const std::size_t height = first.descriptor.height;
    const std::int32_t rows = static_cast<std::int32_t>(height);
    static const NormalizedByte normalized;

    // 按**列**并行：每列先解一次过渡带，然后自上而下走完整列。
    // 换成按行并行会让每一行都重解一遍所有列的过渡带。
    parallelForRows(width, [&](std::size_t begin, std::size_t end) {
        for (std::size_t x = begin; x < end; ++x) {
            const ColumnRamp ramp = solveColumnRamp(
                boundaries.firstImageLastValidRow[x],
                boundaries.secondImageFirstValidRow[x], seam[x], rows, profile);
            for (std::size_t y = 0; y < height; ++y) {
                const std::int32_t row = static_cast<std::int32_t>(y);
                const float weight =
                    row < ramp.top    ? 1.0F
                    : row > ramp.bottom ? 0.0F
                                      : std::fma(-static_cast<float>(
                                                     row - ramp.top),
                                                 ramp.inverse, 1.0F);
                const std::uint8_t* p = first.pixel(x, y);
                const std::uint8_t* q = second.pixel(x, y);
                std::uint8_t* dst = out.row(y) + x * 4;
                // 逐物理通道混合。线性插值与通道顺序无关，所以这里
                // 不必换算 bgra——两路和输出用的是同一个顺序。
                for (unsigned channel = 0; channel < 3; ++channel) {
                    const float a = normalized.values[p[channel]];
                    const float b = normalized.values[q[channel]];
                    dst[channel] =
                        quantize(std::fma(a, weight, std::fma(-b, weight, b)));
                }
                dst[3] = 255;
            }
        }
    });
    return out;
}

Result<ImageBuffer> blendCompensatedSeam(ImageSpan first, ImageSpan second,
                                         const WarpedMaskBoundaries& boundaries,
                                         const std::vector<std::int32_t>& seam,
                                         const AiCompensation& compensation,
                                         CompensationDevice device,
                                         SeamBlendProfile profile) {
    if (Status status = validatePair(first, second, boundaries, seam);
        !status) {
        return std::move(status).error();
    }
    if (device != CompensationDevice::suppressTranslucent &&
        device != CompensationDevice::keepTranslucent) {
        return invalid("补偿采样策略取值无效");
    }

    const std::size_t width = first.descriptor.width;
    const std::size_t height = first.descriptor.height;

    // 边缘增益的作用高度。窄而高的图像整幅都算边缘，宽图只算上下各一段。
    // 这里的判据和下面的高度表达式在参考实现里就是两个不同的写法，
    // 保持原样：合并它们会改变舍入。
    if (static_cast<unsigned>(static_cast<float>(height) * 0.5F +
                              static_cast<float>(width) * 0.019F) == 0) {
        return invalid("补偿的边缘作用高度为零");
    }
    unsigned effective = static_cast<unsigned>(height);
    if (static_cast<float>(width) * 0.038F < static_cast<float>(height)) {
        effective = static_cast<unsigned>(
            std::fma(static_cast<float>(width), 0.019F,
                     static_cast<float>(height) * 0.5F));
    }
    const float inverseEffective =
        metalFastReciprocal(static_cast<float>(effective));

    for (unsigned eye = 0; eye < 2; ++eye) {
        if (compensation.verticalAlpha[eye].size() != height ||
            compensation.horizontalFactors[eye].size() != width * 4 ||
            compensation.edgeGains[eye].size() != width * 3) {
            return invalid("补偿参数的长度与图像尺寸不一致");
        }
        // 非有限值会在混合里传播成整片 NaN，之后再排查就分不清源头了。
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

    Result<ImageBuffer> allocated = allocateOutput(first.descriptor);
    if (!allocated) return std::move(allocated).error();
    ImageBuffer out = std::move(allocated).value();

    const std::int32_t rows = static_cast<std::int32_t>(height);
    static const NormalizedByte normalized;
    const auto saturate = [](float value) {
        return std::clamp(value, 0.0F, 1.0F);
    };

    // 补偿路径按**行**并行，因此过渡带必须先整体解好：每行都要读全部列。
    std::vector<ColumnRamp> ramps(width);
    for (std::size_t x = 0; x < width; ++x) {
        ramps[x] = solveColumnRamp(boundaries.firstImageLastValidRow[x],
                                   boundaries.secondImageFirstValidRow[x],
                                   seam[x], rows, profile);
    }

    const std::size_t redChannel = channelIndex(first.descriptor.channels, 0);
    const std::size_t blueChannel = channelIndex(first.descriptor.channels, 2);

    parallelForRows(height, [&](std::size_t begin, std::size_t end) {
        for (std::size_t y = begin; y < end; ++y) {
            const float alpha[] = {compensation.verticalAlpha[0][y],
                                   compensation.verticalAlpha[1][y]};
            // 第一路的边缘权重从顶部起算，第二路从底部起算；offset < 0
            // 表示这一行还没进入第二路的边缘作用区。
            const std::int32_t offset = static_cast<std::int32_t>(effective) -
                                        rows + static_cast<std::int32_t>(y);
            const float edgeWeights[] = {
                saturate(static_cast<float>(y) * inverseEffective),
                offset < 0 ? 0.0F
                           : 1.0F - saturate(static_cast<float>(offset) *
                                             inverseEffective)};

            for (std::size_t x = 0; x < width; ++x) {
                const ColumnRamp ramp = ramps[x];
                const std::int32_t row = static_cast<std::int32_t>(y);
                const float weight =
                    row < ramp.top      ? 1.0F
                    : row > ramp.bottom ? 0.0F
                                        : std::fma(-static_cast<float>(
                                                       row - ramp.top),
                                                   ramp.inverse, 1.0F);

                const std::uint8_t* pixels[] = {first.pixel(x, y),
                                                second.pixel(x, y)};
                // 被抑制的样本留 0：混合权重决定它是否可见，这里不能
                // 用另一路的颜色顶替，否则过渡带上会出现重影。
                float rgb[2][3] = {};
                for (unsigned eye = 0; eye < 2; ++eye) {
                    const std::uint8_t* src = pixels[eye];
                    if (device == CompensationDevice::suppressTranslucent &&
                        normalized.values[src[3]] < 0.99F) {
                        continue;
                    }
                    const float r = normalized.values[src[redChannel]];
                    const float g = normalized.values[src[1]];
                    const float b = normalized.values[src[blueChannel]];
                    const float luma =
                        std::fma(b, 0.114F, std::fma(g, 0.587F, r * 0.299F));
                    float color[] = {luma, std::fma(r - luma, 0.713F, 0.5F),
                                     std::fma(b - luma, 0.564F, 0.5F)};

                    const float edgeWeight = edgeWeights[eye];
                    for (unsigned k = 0; k < 3; ++k) {
                        const float gain =
                            compensation.horizontalFactors[eye][x * 4 + k];
                        // 两路的乘法结合方式**不同**，逐字保留：
                        // 改写成同一种会在低位上偏一个 ulp。
                        const float product = eye != 0
                                                  ? (gain * 100.0F) * color[k]
                                                  : gain * (100.0F * color[k]);
                        const float adjusted =
                            std::clamp(product, 0.0F, 100.0F) * 0.01F;
                        const float mixed = std::fma(
                            adjusted, alpha[eye],
                            std::fma(-color[k], alpha[eye], color[k]));
                        color[k] = saturate(std::fma(
                            edgeWeight, compensation.edgeGains[eye][x * 3 + k],
                            mixed));
                    }

                    const float blue =
                        std::fma(color[2] - 0.5F, 1.7730495929718018F, color[0]);
                    const float red =
                        std::fma(color[1] - 0.5F, 1.4025245904922485F, color[0]);
                    rgb[eye][redChannel] = red;
                    rgb[eye][1] =
                        std::fma(red, -0.299F,
                                 std::fma(blue, -0.114F, color[0])) *
                        1.7035775184631348F;
                    rgb[eye][blueChannel] = blue;
                }

                std::uint8_t* dst = out.row(y) + x * 4;
                for (unsigned channel = 0; channel < 3; ++channel) {
                    const float a = rgb[0][channel];
                    const float b = rgb[1][channel];
                    dst[channel] =
                        quantize(std::fma(a, weight, std::fma(-b, weight, b)));
                }
                dst[3] = 255;
            }
        }
    });
    return out;
}

}  // namespace pano::platforms::host
