#include "pano/platforms/host/gaussian_blur.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

#include "pano/core/half.hpp"
#include "pano/platforms/host/metal_compatible_math.hpp"
#include "pano/platforms/host/parallel_for.hpp"

namespace pano::platforms::host {
namespace {

constexpr std::size_t kMaximumSide = 16384;

// 十一抽头核的权重，按十六进制浮点字面量写出——十进制近似会在最低位
// 上与实测值分叉，而这几个常量是从 MPS 的实际输出反推出来的。
constexpr float kWeights[] = {0x1.0b683p-2f,   0x1.afbc4ep-3f, 0x1.c631c4p-4f,
                              0x1.37462ap-5f, 0x1.1620dep-7f, 0x1.47849ep-10f};

// 相邻两个抽头合成一次线性采样：位置按权重加权，权重相加。
// 这是 MPS 把十一抽头压成四次采样的方式。
constexpr float kOffsets[] = {
    0.0F, 1.0F + kWeights[2] / (kWeights[1] + kWeights[2]),
    3.0F + kWeights[4] / (kWeights[3] + kWeights[4]), 5.0F};
constexpr float kFactors[] = {kWeights[0], kWeights[1] + kWeights[2],
                              kWeights[3] + kWeights[4], kWeights[5]};

// 对称抽头成对相加后再乘系数。累加显式写成 fma，不依赖编译器的隐式收缩
// ——这一条在关闭 -ffp-contract 的编译单元里同样成立。
template <typename Sample>
float accumulateTaps(Sample sample) {
    float sum = sample(kOffsets[0]) * kFactors[0];
    for (unsigned index = 1; index < 4; ++index) {
        const float pair = sample(kOffsets[index]) + sample(-kOffsets[index]);
        sum = std::fma(pair, kFactors[index], sum);
    }
    return sum;
}

}  // namespace

Result<ImageBuffer> blurGaussian15(ImageSpan input) {
    if (Status status = input.validate(); !status) return std::move(status).error();
    const ImageDescriptor& descriptor = input.descriptor;
    if (descriptor.sample != SampleType::unorm8 || !descriptor.hasAlpha ||
        (descriptor.channels != ChannelOrder::rgba &&
         descriptor.channels != ChannelOrder::bgra)) {
        return makeError(domain::platform, ErrorCode::unsupported,
                         "σ=1.5 高斯只实现了 8 bit 四通道带 alpha 的输入");
    }
    if (descriptor.width > kMaximumSide || descriptor.height > kMaximumSide) {
        return makeError(domain::platform, ErrorCode::outOfBounds,
                         "输入图像超出支持的最大边长");
    }

    const int width = static_cast<int>(descriptor.width);
    const int height = static_cast<int>(descriptor.height);
    std::vector<float> intermediate(std::size_t(width) * (height + 2) * 4);

    parallelForRows(static_cast<std::size_t>(height) + 2,
                    [&](std::size_t begin, std::size_t end) {
        for (std::size_t y = begin; y < end; ++y) {
            for (int x = 0; x < width; ++x) {
                for (int channel = 0; channel < 4; ++channel) {
                    auto sample = [&](float offset) {
                        const float at =
                            static_cast<float>(static_cast<int>(y) - 1) + offset;
                        const int low = static_cast<int>(std::floor(at));
                        const unsigned fraction = static_cast<unsigned>(
                            std::floor((at - static_cast<float>(low)) * 256.0F +
                                       0.5F));
                        const unsigned a =
                            input.row(std::clamp(low, 0, height - 1))
                                [x * 4 + channel];
                        const unsigned b =
                            input.row(std::clamp(low + 1, 0, height - 1))
                                [x * 4 + channel];
                        // UNORM8 过滤在字节单位上舍入到 4 位小数。
                        return static_cast<float>(
                                   (a * (256 - fraction) + b * fraction + 8) >>
                                   4) /
                               4080.0F;
                    };
                    const float value = accumulateTaps(sample);
                    std::uint16_t bits = encodeBinary16(value);
                    // 写入 RGBA16Float 纹理向零截断，不是就近舍入。
                    if (decodeBinary16(bits) > value) --bits;
                    intermediate[(y * width + x) * 4 + channel] =
                        decodeBinary16(bits);
                }
            }
        }
    });

    Result<ImageBuffer> allocated = ImageBuffer::allocate(descriptor);
    if (!allocated) return std::move(allocated).error();
    ImageBuffer output = std::move(allocated).value();

    parallelForRows(static_cast<std::size_t>(height),
                    [&](std::size_t begin, std::size_t end) {
        for (std::size_t y = begin; y < end; ++y) {
            for (int x = 0; x < width; ++x) {
                for (int channel = 0; channel < 4; ++channel) {
                    auto sample = [&](float offset) {
                        const float at = static_cast<float>(x) + offset;
                        const int low = static_cast<int>(std::floor(at));
                        const unsigned fraction = static_cast<unsigned>(
                            std::floor((at - static_cast<float>(low)) * 256.0F +
                                       0.5F));
                        const std::size_t row = (y + 1) * width;
                        const float a =
                            intermediate[(row + std::clamp(low, 0, width - 1)) *
                                             4 +
                                         channel];
                        const float b =
                            intermediate[(row +
                                          std::clamp(low + 1, 0, width - 1)) *
                                             4 +
                                         channel];
                        float value = 0.0F;
                        sampleMetalBilinear({a, b, a, b}, fraction, 0, value);
                        // 归一化的正 half 输入在这里只会得到有限正常数；
                        // 采样返回 half 精度，中点平局远离零。
                        std::uint16_t bits = encodeBinary16(value);
                        const float rounded = decodeBinary16(bits);
                        if (rounded < value &&
                            value == (rounded + decodeBinary16(
                                                    static_cast<std::uint16_t>(
                                                        bits + 1))) *
                                         0.5F) {
                            ++bits;
                        }
                        return decodeBinary16(bits);
                    };
                    // 用精确的 double 缩放保留 float32 结果落在字节中点的
                    // 哪一侧；中点平局显式取偶。
                    const double scaled =
                        static_cast<double>(accumulateTaps(sample)) * 255.0;
                    double base = std::floor(scaled);
                    const double fraction = scaled - base;
                    if (fraction > 0.5 ||
                        (fraction == 0.5 && std::fmod(base, 2.0) != 0)) {
                        base += 1;
                    }
                    output.row(y)[x * 4 + channel] = static_cast<std::uint8_t>(
                        std::clamp(base, 0.0, 255.0));
                }
            }
        }
    });
    return output;
}

}  // namespace pano::platforms::host
