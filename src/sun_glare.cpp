#include "panostitchkit/sun_glare.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

#ifdef PANOSTITCHKIT_SUN_GLARE_TRACE
#include <fstream>
#include <iostream>
#include <set>
#include <string>
#endif

namespace panostitchkit {
namespace {

constexpr std::size_t kAiWorkHeight = 292;
constexpr std::size_t kStripeHeight = 30;
constexpr std::size_t kAiCutWidth = 789;
constexpr std::size_t kAiCutHeight = 78;
constexpr float kAlphaThreshold = 128.0F / 255.0F;

struct Vec4 {
    float r = 0.0F;
    float g = 0.0F;
    float b = 0.0F;
    float a = 0.0F;
};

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

// IEEE-754 binary32 到 binary16。对本版本 Apple GPU 的真实纹理写回做
// 逐 half 探针后可见其截断尾数（round-toward-zero），而不是语言层常被
// 假定的 RNE；例如 44/255 写入 R16Float 得到 0x3185，而 RNE 会是 0x3186。
// 每个内部 kernel 边界都必须复现这次截断。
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
        return static_cast<std::uint16_t>(sign | 0x7bffU);
    }
    if (half_exponent <= 0) {
        if (half_exponent < -10) {
            return static_cast<std::uint16_t>(sign);
        }
        mantissa |= 0x800000U;
        const unsigned shift = static_cast<unsigned>(14 - half_exponent);
        return static_cast<std::uint16_t>(sign | (mantissa >> shift));
    }
    return static_cast<std::uint16_t>(
        sign | (static_cast<std::uint32_t>(half_exponent) << 10U) |
        (mantissa >> 13U));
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

float clampFloat(float value, float lo, float hi) noexcept {
    return std::min(std::max(value, lo), hi);
}

std::size_t clampIndex(std::int64_t value, std::size_t limit) noexcept {
    if (value <= 0) {
        return 0;
    }
    const auto index = static_cast<std::size_t>(value);
    return std::min(index, limit - 1);
}

std::size_t wrapIndex(std::int64_t value, std::size_t width) noexcept {
    const std::int64_t signed_width = static_cast<std::int64_t>(width);
    std::int64_t wrapped = value % signed_width;
    if (wrapped < 0) {
        wrapped += signed_width;
    }
    return static_cast<std::size_t>(wrapped);
}

class HalfTexture {
public:
    HalfTexture() = default;
    HalfTexture(std::size_t width, std::size_t height, std::size_t channels)
        : width_(width),
          height_(height),
          channels_(channels),
          data_(width * height * channels, 0U) {}

    std::size_t width() const noexcept { return width_; }
    std::size_t height() const noexcept { return height_; }
    std::size_t channels() const noexcept { return channels_; }

#ifdef PANOSTITCHKIT_SUN_GLARE_TRACE
    const std::vector<std::uint16_t>& raw() const noexcept { return data_; }
#endif

    Vec4 read(std::size_t x, std::size_t y) const noexcept {
        // Metal 读取 R/RG 纹理时补齐 (0,0,1)。
        Vec4 value{0.0F, 0.0F, 0.0F, 1.0F};
        const std::size_t offset = (y * width_ + x) * channels_;
        if (channels_ > 0) {
            value.r = halfBitsToFloat(data_[offset]);
        }
        if (channels_ > 1) {
            value.g = halfBitsToFloat(data_[offset + 1]);
        }
        if (channels_ > 2) {
            value.b = halfBitsToFloat(data_[offset + 2]);
        }
        if (channels_ > 3) {
            value.a = halfBitsToFloat(data_[offset + 3]);
        }
        return value;
    }

    void write(std::size_t x, std::size_t y, const Vec4& value) noexcept {
        const std::size_t offset = (y * width_ + x) * channels_;
        if (channels_ > 0) {
            data_[offset] = floatToHalfBits(value.r);
        }
        if (channels_ > 1) {
            data_[offset + 1] = floatToHalfBits(value.g);
        }
        if (channels_ > 2) {
            data_[offset + 2] = floatToHalfBits(value.b);
        }
        if (channels_ > 3) {
            data_[offset + 3] = floatToHalfBits(value.a);
        }
    }

private:
    std::size_t width_ = 0;
    std::size_t height_ = 0;
    std::size_t channels_ = 0;
    std::vector<std::uint16_t> data_;
};

#ifdef PANOSTITCHKIT_SUN_GLARE_TRACE
std::uint64_t traceFnv(const std::uint8_t* bytes, std::size_t size) noexcept {
    std::uint64_t hash = UINT64_C(14695981039346656037);
    for (std::size_t index = 0; index < size; ++index) {
        hash ^= bytes[index];
        hash *= UINT64_C(1099511628211);
    }
    return hash;
}

void traceTexture(const std::string& name, const HalfTexture& texture) {
    const auto& raw = texture.raw();
    const auto* bytes = reinterpret_cast<const std::uint8_t*>(raw.data());
    std::cerr << name << " " << texture.width() << "x" << texture.height()
              << " c=" << texture.channels() << " fnv=0x" << std::hex
              << traceFnv(bytes, raw.size() * sizeof(std::uint16_t))
              << std::dec << '\n';
    static std::set<std::string> dumped;
    if (dumped.insert(name).second) {
        std::string safe_name = name;
        for (char& character : safe_name) {
            if (character == '[' || character == ']' || character == '=') {
                character = '_';
            }
        }
        std::ofstream stream("/private/tmp/cpu_" + safe_name + ".bin",
                             std::ios::binary);
        stream.write(reinterpret_cast<const char*>(bytes),
                     static_cast<std::streamsize>(
                         raw.size() * sizeof(std::uint16_t)));
    }
}

void traceImage(const std::string& name, const Image& image) {
    std::cerr << name << " " << image.width << "x" << image.height
              << " fnv=0x" << std::hex
              << traceFnv(image.pixels.data(), image.pixels.size())
              << std::dec << '\n';
    static std::set<std::string> dumped;
    if (dumped.insert(name).second) {
        std::ofstream stream("/private/tmp/cpu_" + name + ".bin",
                             std::ios::binary);
        stream.write(reinterpret_cast<const char*>(image.pixels.data()),
                     static_cast<std::streamsize>(image.pixels.size()));
    }
}
#else
void traceTexture(const char*, const HalfTexture&) {}
void traceImage(const char*, const Image&) {}
#endif

Vec4 readColor(const ConstImageView& image,
               std::size_t x,
               std::size_t y) noexcept {
    const std::size_t channels = channelCount(image.format);
    const std::uint8_t* pixel =
        image.data + y * image.row_stride + x * channels;
    Vec4 value{0.0F, 0.0F, 0.0F, 1.0F};
    float* logical[] = {&value.r, &value.g, &value.b, &value.a};
    for (std::size_t channel = 0; channel < 4; ++channel) {
        const std::size_t physical =
            logicalChannelIndex(image.format, channel);
        if (physical < channels) {
            // UNorm 读取先把整数转为 float，再执行除法；保留该求值次序可避免
            // 预先折叠的 1/255 常量在 half 写回边界上产生一位差异。
            *logical[channel] =
                static_cast<float>(pixel[physical]) / 255.0F;
        }
    }
    return value;
}

std::uint8_t unormByte(float value) noexcept {
    const float scaled = clampFloat(value, 0.0F, 1.0F) * 255.0F;
    return static_cast<std::uint8_t>(std::lround(scaled));
}

void writeColor(Image& image,
                std::size_t x,
                std::size_t y,
                const Vec4& value) noexcept {
    const std::size_t channels = channelCount(image.format);
    std::uint8_t* pixel =
        image.pixels.data() + y * image.row_stride + x * channels;
    const float logical[] = {value.r, value.g, value.b, value.a};
    for (std::size_t channel = 0; channel < 4; ++channel) {
        const std::size_t physical =
            logicalChannelIndex(image.format, channel);
        if (physical < channels) {
            pixel[physical] = unormByte(logical[channel]);
        }
    }
}

void writeLinearSampleColor(Image& image,
                            std::size_t x,
                            std::size_t y,
                            const Vec4& value) noexcept {
    const std::size_t channels = channelCount(image.format);
    std::uint8_t* pixel =
        image.pixels.data() + y * image.row_stride + x * channels;
    const float logical[] = {value.r, value.g, value.b, value.a};
    for (std::size_t channel = 0; channel < 4; ++channel) {
        const std::size_t physical =
            logicalChannelIndex(image.format, channel);
        if (physical < channels) {
            // resizeFragmentPass 的 8.4 sampler 值可能位于精确半整数稍下方。
            // 用 double 做最终 *255 才能保留该方向；float 乘法会先把它重新
            // 舍入到半整数，再被 lround 错误地推到上一个 UNorm8 桶。
            const double scaled =
                static_cast<double>(clampFloat(logical[channel], 0.0F, 1.0F)) *
                255.0;
            pixel[physical] = static_cast<std::uint8_t>(
                std::floor(scaled + 0.5));
        }
    }
}

Result<Image> copyImage(ConstImageView input) {
    auto result = Image::allocate(input.width, input.height, input.format);
    if (!result) {
        return result.status();
    }
    Image output = std::move(result).value();
    const std::size_t bytes = input.width * channelCount(input.format);
    for (std::size_t y = 0; y < input.height; ++y) {
        std::memcpy(output.pixels.data() + y * output.row_stride,
                    input.data + y * input.row_stride,
                    bytes);
    }
    return output;
}

Result<Image> cropImage(ConstImageView input,
                        std::size_t x0,
                        std::size_t y0,
                        std::size_t width,
                        std::size_t height) {
    auto result = Image::allocate(width, height, input.format);
    if (!result) {
        return result.status();
    }
    Image output = std::move(result).value();
    const std::size_t channels = channelCount(input.format);
    const std::size_t bytes = width * channels;
    for (std::size_t y = 0; y < height; ++y) {
        std::memcpy(output.pixels.data() + y * output.row_stride,
                    input.data + (y0 + y) * input.row_stride + x0 * channels,
                    bytes);
    }
    return output;
}

Vec4 lerpVec(const Vec4& lhs, const Vec4& rhs, float amount) noexcept {
    return {
        std::fma(amount, rhs.r - lhs.r, lhs.r),
        std::fma(amount, rhs.g - lhs.g, lhs.g),
        std::fma(amount, rhs.b - lhs.b, lhs.b),
        std::fma(amount, rhs.a - lhs.a, lhs.a),
    };
}

Vec4 sampleHalfNearest(const HalfTexture& texture,
                       float u,
                       float v) noexcept {
    const std::size_t x = clampIndex(
        static_cast<std::int64_t>(std::floor(u * texture.width())),
        texture.width());
    const std::size_t y = clampIndex(
        static_cast<std::int64_t>(std::floor(v * texture.height())),
        texture.height());
    return texture.read(x, y);
}

Vec4 sampleHalfLinearHardware(const HalfTexture& texture,
                              float u,
                              float v) noexcept {
    const float px = u * static_cast<float>(texture.width()) - 0.5F;
    const float py = v * static_cast<float>(texture.height()) - 0.5F;
    const std::int64_t x0 = static_cast<std::int64_t>(std::floor(px));
    const std::int64_t y0 = static_cast<std::int64_t>(std::floor(py));
    // Apple 纹理单元的线性插值权重是 8 位定点。唯一的 U/D oracle 分歧
    // 位于权重边界；把小数权重舍入到 1/256 后与 updateI GPU 输出一致。
    const auto hardware_weight = [](float value) noexcept {
        return std::floor(value * 256.0F + 0.5F) * (1.0F / 256.0F);
    };
    const float tx = hardware_weight(px - static_cast<float>(x0));
    const float ty = hardware_weight(py - static_cast<float>(y0));
    const Vec4 top = lerpVec(texture.read(clampIndex(x0, texture.width()),
                                          clampIndex(y0, texture.height())),
                             texture.read(clampIndex(x0 + 1, texture.width()),
                                          clampIndex(y0, texture.height())),
                             tx);
    const Vec4 bottom =
        lerpVec(texture.read(clampIndex(x0, texture.width()),
                             clampIndex(y0 + 1, texture.height())),
                texture.read(clampIndex(x0 + 1, texture.width()),
                             clampIndex(y0 + 1, texture.height())),
                tx);
    Vec4 sampled = lerpVec(top, bottom, ty);
    // RGBA16Float 的硬件线性采样结果仍落在 binary16 网格上；目标像素
    // (28,64) 的实测结果为 -0.0039215087890625（half 0x9c04）。
    sampled.r = halfBitsToFloat(floatToHalfBits(sampled.r));
    sampled.g = halfBitsToFloat(floatToHalfBits(sampled.g));
    sampled.b = halfBitsToFloat(floatToHalfBits(sampled.b));
    sampled.a = halfBitsToFloat(floatToHalfBits(sampled.a));
    return sampled;
}

Vec4 sampleColorNearest(ConstImageView image, float u, float v) noexcept {
    const std::size_t x = clampIndex(
        static_cast<std::int64_t>(std::floor(u * image.width)), image.width);
    const std::size_t y = clampIndex(
        static_cast<std::int64_t>(std::floor(v * image.height)), image.height);
    return readColor(image, x, y);
}

Vec4 sampleColorLinear(ConstImageView image, float u, float v) noexcept {
    const float px = u * static_cast<float>(image.width) - 0.5F;
    const float py = v * static_cast<float>(image.height) - 0.5F;
    const std::int64_t x0 = static_cast<std::int64_t>(std::floor(px));
    const std::int64_t y0 = static_cast<std::int64_t>(std::floor(py));
    // resizeFragmentPass 采样 RGBA8 时同样使用 8 位定点线性权重；Apple
    // 纹理单元返回的 UNorm 值还会落在 8.4 定点网格。该量化发生在 shader
    // 读取之后、目标 writeColor 收窄之前，不能只量化最终 RGBA8 输出。
    const auto hardware_weight = [](float value) noexcept {
        return std::floor(value * 256.0F + 0.5F) * (1.0F / 256.0F);
    };
    const float tx = hardware_weight(px - static_cast<float>(x0));
    const float ty = hardware_weight(py - static_cast<float>(y0));
    const Vec4 top = lerpVec(readColor(image,
                                       clampIndex(x0, image.width),
                                       clampIndex(y0, image.height)),
                             readColor(image,
                                       clampIndex(x0 + 1, image.width),
                                       clampIndex(y0, image.height)),
                             tx);
    const Vec4 bottom = lerpVec(readColor(image,
                                          clampIndex(x0, image.width),
                                          clampIndex(y0 + 1, image.height)),
                                readColor(image,
                                          clampIndex(x0 + 1, image.width),
                                          clampIndex(y0 + 1, image.height)),
                                tx);
    Vec4 sampled = lerpVec(top, bottom, ty);
    const auto quantize_unorm_sample = [](float value) noexcept {
        constexpr float kScale = 255.0F * 16.0F;
        const std::uint32_t fixed = static_cast<std::uint32_t>(
            std::floor(value * kScale + 0.5F));
        // Metal 逐 bit 探针确认这里是普通 binary32 除法的 RNE 结果；不能
        // 改写为 reciprocal 乘法，也不能再手工 nextafter 到朝零一侧。
        return static_cast<float>(fixed) / kScale;
    };
    sampled.r = quantize_unorm_sample(sampled.r);
    sampled.g = quantize_unorm_sample(sampled.g);
    sampled.b = quantize_unorm_sample(sampled.b);
    sampled.a = quantize_unorm_sample(sampled.a);
    return sampled;
}

HalfTexture resizeHalf(const HalfTexture& source,
                       std::size_t width,
                       std::size_t height,
                       bool linear) {
    HalfTexture output(width, height, source.channels());
    for (std::size_t y = 0; y < height; ++y) {
        for (std::size_t x = 0; x < width; ++x) {
            const float u = (static_cast<float>(x) + 0.5F) /
                            static_cast<float>(width);
            const float v = (static_cast<float>(y) + 0.5F) /
                            static_cast<float>(height);
            // resizeFragmentRPass 由 Apple 纹理单元采样 RGBA16Float；线性权重
            // 先量化到 1/256，采样结果再落回 binary16 网格。
            output.write(x, y,
                         linear ? sampleHalfLinearHardware(source, u, v)
                                : sampleHalfNearest(source, u, v));
        }
    }
    return output;
}

Result<Image> resizeColorLinear(ConstImageView source,
                                std::size_t width,
                                std::size_t height) {
    auto result = Image::allocate(width, height, source.format);
    if (!result) {
        return result.status();
    }
    Image output = std::move(result).value();
    for (std::size_t y = 0; y < height; ++y) {
        for (std::size_t x = 0; x < width; ++x) {
            const float u = (static_cast<float>(x) + 0.5F) /
                            static_cast<float>(width);
            const float v = (static_cast<float>(y) + 0.5F) /
                            static_cast<float>(height);
            writeLinearSampleColor(
                output, x, y, sampleColorLinear(source, u, v));
        }
    }
    return output;
}

std::int32_t roundedPositive(float value) noexcept {
    return static_cast<std::int32_t>(std::floor(value + 0.5F));
}

struct AlphaWeight {
    HalfTexture alpha;
    HalfTexture weight;
};

AlphaWeight buildAlphaWeight(ConstImageView upper,
                             ConstImageView lower,
                             bool use_ai) {
    AlphaWeight result{HalfTexture(upper.width, upper.height, 1),
                       HalfTexture(upper.width, upper.height, 1)};
    const std::int32_t height = static_cast<std::int32_t>(upper.height);
    const std::int32_t center = height / 2;
    const std::int32_t outer_size = roundedPositive(
        static_cast<float>(upper.width) * (292.0F / 7680.0F));
    const std::int32_t inner_size = roundedPositive(
        static_cast<float>(upper.width) * (146.0F / 7680.0F));
    const std::int32_t outer_half = std::max(outer_size / 2, 0);
    const std::int32_t inner_half = std::max(inner_size / 2, 0);

    for (std::size_t x = 0; x < upper.width; ++x) {
        std::int32_t first = height;
        std::int32_t last = -1;
        for (std::int32_t y = 0; y < height; ++y) {
            const bool valid =
                readColor(upper, x, static_cast<std::size_t>(y)).a >
                    kAlphaThreshold &&
                readColor(lower, x, static_cast<std::size_t>(y)).a >
                    kAlphaThreshold;
            if (valid) {
                result.weight.write(x, static_cast<std::size_t>(y),
                                    {1.0F, 0.0F, 0.0F, 1.0F});
                first = std::min(first, y);
                last = std::max(last, y);
            }
        }
        if (last < first) {
            continue;
        }

        // blendEraseRatio 在产品调用中固定为 0，因此 trim 精确为 0。
        const std::int32_t outer_start =
            std::max(first, center - outer_half);
        const std::int32_t outer_end =
            std::min(last, center + outer_half);
        for (std::int32_t y = 0; y < height; ++y) {
            if (y < outer_start || y >= outer_end) {
                result.weight.write(x, static_cast<std::size_t>(y),
                                    {0.0F, 0.0F, 0.0F, 1.0F});
            }
        }

        const std::int32_t inner_start =
            std::max(outer_start, center - inner_half);
        const std::int32_t inner_end =
            std::min(outer_end, center + inner_half);
        const std::int32_t denominator = inner_end - inner_start;
        for (std::int32_t y = 0; y < height; ++y) {
            float alpha = 0.0F;
            if (use_ai) {
                if (y > inner_end) {
                    alpha = 1.0F;
                } else if (y >= inner_start && denominator != 0) {
                    alpha = static_cast<float>(y - inner_start) /
                            static_cast<float>(denominator);
                }
            } else {
                if (y < inner_start) {
                    alpha = 1.0F;
                } else if (y <= inner_end && denominator != 0) {
                    alpha = 1.0F -
                            static_cast<float>(y - inner_start) /
                                static_cast<float>(denominator);
                }
            }
            result.alpha.write(x, static_cast<std::size_t>(y),
                               {alpha, 0.0F, 0.0F, 1.0F});
        }
    }
    return result;
}

Vec4 addVec(const Vec4& lhs, const Vec4& rhs) noexcept {
    return {lhs.r + rhs.r, lhs.g + rhs.g, lhs.b + rhs.b, lhs.a + rhs.a};
}

Vec4 subtractVec(const Vec4& lhs, const Vec4& rhs) noexcept {
    return {lhs.r - rhs.r, lhs.g - rhs.g, lhs.b - rhs.b, lhs.a - rhs.a};
}

Vec4 divideVec(const Vec4& value, float denominator) noexcept {
    return {value.r / denominator,
            value.g / denominator,
            value.b / denominator,
            value.a / denominator};
}

HalfTexture stripeBoxMean(const HalfTexture& source,
                          std::size_t kernel_x,
                          std::size_t kernel_y) {
    const std::size_t width = source.width();
    const std::size_t height = source.height();
    const std::size_t radius_x = kernel_x / 2;
    const std::size_t radius_y = kernel_y / 2;
    HalfTexture horizontal(width, height, source.channels());
    std::vector<Vec4> row_extended(width + 2 * radius_x);

    // Metal 每行使用 256 个线程。宽度不超过 256 时每个像素都从零按
    // 升序累加；更宽时保留其 x+=256 的滑动更新次序，包括该版本的步长行为。
    for (std::size_t y = 0; y < height; ++y) {
        for (std::size_t x = 0; x < row_extended.size(); ++x) {
            const std::int64_t source_x =
                static_cast<std::int64_t>(x) -
                static_cast<std::int64_t>(radius_x);
            row_extended[x] = source.read(wrapIndex(source_x, width), y);
        }
        const std::size_t lanes = std::min<std::size_t>(width, 256);
        for (std::size_t lane = 0; lane < lanes; ++lane) {
            Vec4 sum{};
            if (source.channels() == 1) {
                for (std::size_t i = lane; i <= lane + 2 * radius_x; ++i) {
                    sum.r = row_extended[i].r + sum.r;
                }
            } else {
                for (std::size_t i = lane; i <= lane + 2 * radius_x; ++i) {
                    sum = addVec(row_extended[i], sum);
                }
            }
            horizontal.write(lane, y, sum);
            for (std::size_t x = lane + 256; x < width; x += 256) {
                if (source.channels() == 1) {
                    sum.r = (row_extended[x + 2 * radius_x].r -
                             row_extended[x - 1].r) +
                            sum.r;
                } else {
                    sum = addVec(
                        subtractVec(row_extended[x + 2 * radius_x],
                                    row_extended[x - 1]),
                        sum);
                }
                horizontal.write(x, y, sum);
            }
        }
    }

    HalfTexture output(width, height, source.channels());
    for (std::size_t y = 0; y < height; ++y) {
        for (std::size_t x = 0; x < width; ++x) {
            Vec4 sum{};
            std::size_t valid_rows = 0;
            for (std::int64_t offset =
                     -static_cast<std::int64_t>(radius_y);
                 offset <= static_cast<std::int64_t>(radius_y);
                 ++offset) {
                const std::int64_t source_y =
                    static_cast<std::int64_t>(y) + offset;
                if (source_y < 0 ||
                    source_y >= static_cast<std::int64_t>(height)) {
                    continue;
                }
                ++valid_rows;
                const Vec4 sample =
                    horizontal.read(x, static_cast<std::size_t>(source_y));
                if (source.channels() == 1) {
                    sum.r = sample.r + sum.r;
                } else {
                    sum = addVec(sample, sum);
                }
            }
            const float denominator = static_cast<float>(kernel_x * valid_rows);
            if (source.channels() == 1) {
                sum.r /= denominator;
            } else {
                sum = divideVec(sum, denominator);
            }
            output.write(x, y, sum);
        }
    }
    return output;
}

HalfTexture integralBoxMean(const HalfTexture& source,
                            std::size_t kernel_x,
                            std::size_t kernel_y) {
    const std::size_t width = source.width();
    const std::size_t height = source.height();
    const std::size_t radius_x = kernel_x / 2;
    const std::size_t radius_y = kernel_y / 2;
    const std::size_t wrapped_width = width + 2 * radius_x;

    HalfTexture wrapped(wrapped_width, height, source.channels());
    for (std::size_t y = 0; y < height; ++y) {
        for (std::size_t x = 0; x < wrapped_width; ++x) {
            const std::int64_t source_x =
                static_cast<std::int64_t>(x) -
                static_cast<std::int64_t>(radius_x);
            wrapped.write(x, y, source.read(wrapIndex(source_x, width), y));
        }
    }

    HalfTexture horizontal(wrapped_width, height, source.channels());
    for (std::size_t y = 0; y < height; ++y) {
        Vec4 accumulator{};
        for (std::size_t x = 0; x < wrapped_width; ++x) {
            const Vec4 sample = wrapped.read(x, y);
            if (source.channels() == 1) {
                accumulator.r = sample.r + accumulator.r;
            } else {
                accumulator = addVec(sample, accumulator);
            }
            horizontal.write(x, y, accumulator);
        }
    }

    HalfTexture integral(wrapped_width, height, source.channels());
    for (std::size_t x = 0; x < wrapped_width; ++x) {
        Vec4 accumulator{};
        for (std::size_t y = 0; y < height; ++y) {
            const Vec4 sample = horizontal.read(x, y);
            if (source.channels() == 1) {
                accumulator.r = sample.r + accumulator.r;
            } else {
                accumulator = addVec(sample, accumulator);
            }
            integral.write(x, y, accumulator);
        }
    }

    HalfTexture output(width, height, source.channels());
    for (std::size_t y = 0; y < height; ++y) {
        const std::size_t bottom = std::min(y + radius_y, height - 1);
        const bool has_top = y > radius_y;
        const std::size_t top = has_top ? y - radius_y - 1 : 0;
        const std::size_t valid_rows = bottom - (has_top ? top + 1 : 0) + 1;
        for (std::size_t x = 0; x < width; ++x) {
            const std::size_t right = x + 2 * radius_x;
            const bool has_left = x != 0;
            const std::size_t left = has_left ? x - 1 : 0;
            const Vec4 right_bottom = integral.read(right, bottom);
            const Vec4 left_bottom =
                has_left ? integral.read(left, bottom) : Vec4{};
            const Vec4 right_top =
                has_top ? integral.read(right, top) : Vec4{};
            const Vec4 left_top =
                has_left && has_top ? integral.read(left, top) : Vec4{};
            // AIR 的求值次序是 right - (left + top) + corner。
            Vec4 sum = addVec(
                subtractVec(right_bottom, addVec(left_bottom, right_top)),
                left_top);
            const float denominator =
                static_cast<float>(kernel_x * valid_rows);
            if (source.channels() == 1) {
                sum.r /= denominator;
            } else {
                sum = divideVec(sum, denominator);
            }
            output.write(x, y, sum);
        }
    }
    return output;
}

HalfTexture boxMean(const HalfTexture& source,
                    std::size_t kernel_x,
                    std::size_t kernel_y) {
    return source.height() < 60
               ? stripeBoxMean(source, kernel_x, kernel_y)
               : integralBoxMean(source, kernel_x, kernel_y);
}

HalfTexture fastBoxRgba(const HalfTexture& source,
                        std::size_t kernel,
                        float kernel_sum) {
    const std::int64_t radius = static_cast<std::int64_t>(kernel / 2);
    HalfTexture output(source.width(), source.height(), source.channels());
    for (std::size_t y = 0; y < source.height(); ++y) {
        const std::size_t yp = clampIndex(
            static_cast<std::int64_t>(y) + radius, source.height());
        const std::size_t ym = clampIndex(
            static_cast<std::int64_t>(y) - radius, source.height());
        for (std::size_t x = 0; x < source.width(); ++x) {
            const std::size_t xp = wrapIndex(
                static_cast<std::int64_t>(x) + radius, source.width());
            const std::size_t xm = wrapIndex(
                static_cast<std::int64_t>(x) - radius, source.width());
            Vec4 sum = addVec(source.read(xp, yp), source.read(xp, ym));
            sum = addVec(sum, source.read(xm, yp));
            sum = addVec(sum, source.read(xm, ym));
            output.write(x, y,
                         {sum.r / kernel_sum,
                          sum.g / kernel_sum,
                          sum.b / kernel_sum,
                          1.0F});
        }
    }
    return output;
}

HalfTexture fastBoxRgClamp(const HalfTexture& source,
                           std::size_t kernel,
                           float kernel_sum) {
    const std::int64_t radius = static_cast<std::int64_t>(kernel / 2);
    const float lower = 1.0F /
                        (static_cast<float>(kernel + 1) *
                         static_cast<float>(kernel + 1));
    HalfTexture output(source.width(), source.height(), 2);
    for (std::size_t y = 0; y < source.height(); ++y) {
        const std::size_t yp = clampIndex(
            static_cast<std::int64_t>(y) + radius, source.height());
        const std::size_t ym = clampIndex(
            static_cast<std::int64_t>(y) - radius, source.height());
        for (std::size_t x = 0; x < source.width(); ++x) {
            const std::size_t xp = wrapIndex(
                static_cast<std::int64_t>(x) + radius, source.width());
            const std::size_t xm = wrapIndex(
                static_cast<std::int64_t>(x) - radius, source.width());
            Vec4 sum = addVec(source.read(xp, yp), source.read(xp, ym));
            sum = addVec(sum, source.read(xm, yp));
            sum = addVec(sum, source.read(xm, ym));
            output.write(x, y,
                         {clampFloat(sum.r / kernel_sum, lower, 1.0F),
                          clampFloat(sum.g / kernel_sum, lower, 1.0F),
                          0.0F,
                          0.0F});
        }
    }
    return output;
}

Result<Image> mixUpperLower(ConstImageView upper,
                            ConstImageView lower,
                            const HalfTexture& alpha) {
    auto result = Image::allocate(upper.width, upper.height, upper.format);
    if (!result) {
        return result.status();
    }
    Image output = std::move(result).value();
    for (std::size_t y = 0; y < upper.height; ++y) {
        for (std::size_t x = 0; x < upper.width; ++x) {
            const Vec4 up = readColor(upper, x, y);
            const Vec4 down = readColor(lower, x, y);
            const float a = alpha.read(x, y).r;
            const float inverse = 1.0F - a;
            writeColor(output, x, y,
                       {a * up.r + inverse * down.r,
                        a * up.g + inverse * down.g,
                        a * up.b + inverse * down.b,
                        1.0F});
        }
    }
    return output;
}

struct SolverConstants {
    HalfTexture delta;
    HalfTexture weight_delta;
    HalfTexture weighted_upper;
    HalfTexture weighted_lower;
};

SolverConstants buildSolverConstants(ConstImageView upper,
                                     ConstImageView lower,
                                     const HalfTexture& alpha,
                                     const HalfTexture& weight) {
    SolverConstants output{
        HalfTexture(upper.width, upper.height, 1),
        HalfTexture(upper.width, upper.height, 2),
        HalfTexture(upper.width, upper.height, 4),
        HalfTexture(upper.width, upper.height, 4),
    };
    for (std::size_t y = 0; y < upper.height; ++y) {
        for (std::size_t x = 0; x < upper.width; ++x) {
            const Vec4 up = readColor(upper, x, y);
            const Vec4 down = readColor(lower, x, y);
            const float a = alpha.read(x, y).r;
            const float w = weight.read(x, y).r;
            const float delta = a + -0.5F;
            const float delta_squared = delta * delta;
            output.delta.write(x, y, {delta, 0.0F, 0.0F, 1.0F});
            output.weight_delta.write(
                x, y, {w, delta_squared * w, 0.0F, 0.0F});
            output.weighted_upper.write(
                x, y, {w * up.r, w * up.g, w * up.b, 1.0F});
            output.weighted_lower.write(
                x, y, {w * down.r, w * down.g, w * down.b, 1.0F});
        }
    }
    return output;
}

HalfTexture normalizeBox(const HalfTexture& box_sum,
                         const HalfTexture& denominator) {
    HalfTexture output(box_sum.width(), box_sum.height(), 4);
    for (std::size_t y = 0; y < box_sum.height(); ++y) {
        for (std::size_t x = 0; x < box_sum.width(); ++x) {
            const Vec4 sum = box_sum.read(x, y);
            const float denom =
                std::max(denominator.read(x, y).r, 1.0e-6F);
            output.write(x, y,
                         {sum.r / denom,
                          sum.g / denom,
                          sum.b / denom,
                          1.0F});
        }
    }
    return output;
}

float luminanceDji(float r, float g, float b) noexcept {
    return (r * 0.114F + g * 0.587F) + b * 0.299F;
}

HalfTexture writeVariance(const HalfTexture& weight,
                          ConstImageView source,
                          const HalfTexture& mean,
                          const HalfTexture& scratch,
                          std::size_t channel) {
    HalfTexture output(scratch.width(), scratch.height(), 4);
    for (std::size_t y = 0; y < scratch.height(); ++y) {
        for (std::size_t x = 0; x < scratch.width(); ++x) {
            const float w = weight.read(x, y).r;
            const Vec4 sample = readColor(source, x, y);
            const Vec4 mu = mean.read(x, y);
            const float dr = sample.r - mu.r;
            const float dg = sample.g - mu.g;
            const float db = sample.b - mu.b;
            const float value = luminanceDji(
                (dr * dr) * w, (dg * dg) * w, (db * db) * w);
            Vec4 combined = scratch.read(x, y);
            if (channel == 0) {
                combined.r = value;
            } else if (channel == 1) {
                combined.g = value;
            }
            combined.a = 1.0F;
            output.write(x, y, combined);
        }
    }
    return output;
}

HalfTexture writeCovariance(const HalfTexture& weight,
                            ConstImageView upper,
                            const HalfTexture& upper_mean,
                            ConstImageView lower,
                            const HalfTexture& lower_mean,
                            const HalfTexture& scratch) {
    HalfTexture output(scratch.width(), scratch.height(), 4);
    for (std::size_t y = 0; y < scratch.height(); ++y) {
        for (std::size_t x = 0; x < scratch.width(); ++x) {
            const float w = weight.read(x, y).r;
            const Vec4 up = readColor(upper, x, y);
            const Vec4 up_mean = upper_mean.read(x, y);
            const Vec4 down = readColor(lower, x, y);
            const Vec4 down_mean = lower_mean.read(x, y);
            const float value = luminanceDji(
                ((up.r - up_mean.r) * w) * (down.r - down_mean.r),
                ((up.g - up_mean.g) * w) * (down.g - down_mean.g),
                ((up.b - up_mean.b) * w) * (down.b - down_mean.b));
            Vec4 combined = scratch.read(x, y);
            combined.b = value;
            combined.a = 1.0F;
            output.write(x, y, combined);
        }
    }
    return output;
}

HalfTexture buildSimilarity(const HalfTexture& covariance,
                            const HalfTexture& numerator,
                            float c) {
    HalfTexture output(covariance.width(), covariance.height(), 1);
    for (std::size_t y = 0; y < covariance.height(); ++y) {
        for (std::size_t x = 0; x < covariance.width(); ++x) {
            const Vec4 cov = covariance.read(x, y);
            const float stabilizer = numerator.read(x, y).r * c;
            const float result =
                (stabilizer + cov.b * 2.0F) /
                ((cov.r + cov.g) + stabilizer);
            output.write(x, y, {result, 0.0F, 0.0F, 0.0F});
        }
    }
    return output;
}

struct SimilarityLevel {
    HalfTexture mean_weight_delta;
    HalfTexture similarity;
};

std::vector<SimilarityLevel> buildSimilarityPyramid(
    ConstImageView upper,
    ConstImageView lower,
    const HalfTexture& weight,
    const SolverConstants& constants,
    const std::vector<std::size_t>& kernels,
    float ssim_c) {
    std::vector<SimilarityLevel> levels;
    levels.reserve(kernels.size());
    for (std::size_t index = 0; index < kernels.size(); ++index) {
        const std::size_t kernel = kernels[index];
        HalfTexture mean_weight_delta =
            index == 0
                ? boxMean(constants.weight_delta, kernel, kernel)
                : fastBoxRgClamp(levels.back().mean_weight_delta,
                                 kernel - 1,
                                 4.0F);

        // 产品从第二层起仍从原始 wS1/wS2 取四角，而不是递推上一层均值。
        HalfTexture weighted_upper_mean =
            index == 0
                ? boxMean(constants.weighted_upper, kernel, kernel)
                : fastBoxRgba(constants.weighted_upper, kernel - 1, 4.0F);
        HalfTexture weighted_lower_mean =
            index == 0
                ? boxMean(constants.weighted_lower, kernel, kernel)
                : fastBoxRgba(constants.weighted_lower, kernel - 1, 4.0F);

        HalfTexture upper_mean =
            normalizeBox(weighted_upper_mean, mean_weight_delta);
        HalfTexture lower_mean =
            normalizeBox(weighted_lower_mean, mean_weight_delta);
        HalfTexture scratch(upper.width, upper.height, 4);
        scratch = writeVariance(weight, upper, upper_mean, scratch, 0);
        scratch = writeVariance(weight, lower, lower_mean, scratch, 1);
        scratch = writeCovariance(weight,
                                  upper,
                                  upper_mean,
                                  lower,
                                  lower_mean,
                                  scratch);
        HalfTexture mean_covariance = boxMean(scratch, kernel, kernel);
        HalfTexture similarity =
            buildSimilarity(mean_covariance, mean_weight_delta, ssim_c);
#ifdef PANOSTITCHKIT_SUN_GLARE_TRACE
        traceTexture("meanWwDD[" + std::to_string(index) + "]",
                     mean_weight_delta);
        traceTexture("sim[" + std::to_string(index) + "]", similarity);
#endif
        levels.push_back(
            {std::move(mean_weight_delta), std::move(similarity)});
    }
    return levels;
}

std::int32_t roundTiesToEvenPositive(double value) noexcept {
    const double floor_value = std::floor(value);
    const double fraction = value - floor_value;
    std::int64_t integer = static_cast<std::int64_t>(floor_value);
    if (fraction > 0.5 ||
        (fraction == 0.5 && (integer & 1LL) != 0LL)) {
        ++integer;
    }
    return static_cast<std::int32_t>(integer);
}

void cutGammaStripe(const HalfTexture& source,
                    HalfTexture& destination,
                    bool ai_cut) {
    std::size_t band = 0;
    std::size_t half = 0;
    if (ai_cut) {
        band = 78;
        half = 39;
    } else {
        const std::int32_t rounded = roundTiesToEvenPositive(
            static_cast<double>(source.width()) * 292.0 / 7680.0);
        half = static_cast<std::size_t>(std::max(rounded / 2, 0));
        band = rounded < 2
                   ? 1U
                   : static_cast<std::size_t>(rounded & ~1);
    }
    const std::size_t copy_width =
        std::min(source.width(), destination.width());
    const std::size_t copy_height =
        std::min({band, source.height(), destination.height()});
    const std::int64_t centered =
        static_cast<std::int64_t>(source.height() / 2) -
        static_cast<std::int64_t>(half);
    const std::size_t source_y = clampIndex(
        std::min(centered,
                 static_cast<std::int64_t>(source.height() - copy_height)),
        source.height());
    for (std::size_t y = 0; y < copy_height; ++y) {
        for (std::size_t x = 0; x < copy_width; ++x) {
            destination.write(x, y, source.read(x, source_y + y));
        }
    }
}

HalfTexture buildTarget(ConstImageView upper,
                        ConstImageView lower,
                        ConstImageView mixed,
                        const HalfTexture& gamma_stripe,
                        const HalfTexture& delta) {
    HalfTexture output(upper.width, upper.height, 4);
    for (std::size_t y = 0; y < upper.height; ++y) {
        for (std::size_t x = 0; x < upper.width; ++x) {
            const float u = (static_cast<float>(x) + 0.5F) /
                            static_cast<float>(output.width());
            const float v = (static_cast<float>(y) + 0.5F) /
                            static_cast<float>(output.height());
            const Vec4 image = sampleColorNearest(mixed, u, v);
            const Vec4 up = readColor(upper, x, y);
            const Vec4 down = readColor(lower, x, y);
            const Vec4 gamma = gamma_stripe.read(x, y);
            const float d = delta.read(x, y).r;
            output.write(
                x,
                y,
                {(up.r + down.r) * 0.5F - (image.r + gamma.r * d),
                 (up.g + down.g) * 0.5F - (image.g + gamma.g * d),
                 (up.b + down.b) * 0.5F - (image.b + gamma.b * d),
                 1.0F});
        }
    }
    return output;
}

HalfTexture buildWeightedTarget(const HalfTexture& weight,
                                const HalfTexture& target,
                                const HalfTexture& delta) {
    HalfTexture output(target.width(), target.height(), 4);
    for (std::size_t y = 0; y < target.height(); ++y) {
        for (std::size_t x = 0; x < target.width(); ++x) {
            const float scale = weight.read(x, y).r * delta.read(x, y).r;
            const Vec4 value = target.read(x, y);
            output.write(x, y,
                         {value.r * scale,
                          value.g * scale,
                          value.b * scale,
                          1.0F});
        }
    }
    return output;
}

HalfTexture clampWeightDelta(const HalfTexture& source) {
    HalfTexture output(source.width(), source.height(), 1);
    for (std::size_t y = 0; y < source.height(); ++y) {
        for (std::size_t x = 0; x < source.width(); ++x) {
            output.write(x, y,
                         {clampFloat(source.read(x, y).g,
                                     1.0e-4F,
                                     1.0F),
                          0.0F,
                          0.0F,
                          1.0F});
        }
    }
    return output;
}

HalfTexture solveGammaTemporary(const HalfTexture& weighted_target_mean,
                                const HalfTexture& clamped_weight_delta,
                                const HalfTexture& similarity,
                                float epsilon) {
    HalfTexture output(weighted_target_mean.width(),
                       weighted_target_mean.height(),
                       4);
    for (std::size_t y = 0; y < output.height(); ++y) {
        for (std::size_t x = 0; x < output.width(); ++x) {
            const Vec4 numerator = weighted_target_mean.read(x, y);
            const float one_minus = 1.0F - similarity.read(x, y).r;
            const float penalty =
                epsilon * clampFloat(one_minus * one_minus, 1.0e-4F, 1.0F);
            const float denominator =
                clamped_weight_delta.read(x, y).r + penalty;
            output.write(x, y,
                         {numerator.r / denominator,
                          numerator.g / denominator,
                          numerator.b / denominator,
                          1.0F});
        }
    }
    return output;
}

void placeGammaBand(const HalfTexture& source, HalfTexture& destination) {
    const std::size_t requested = static_cast<std::size_t>(std::max(
        1.0,
        std::round(static_cast<double>(destination.width()) *
                   292.0 / 7680.0)));
    const std::size_t band = std::min(requested, destination.height());
    const std::size_t destination_start =
        (destination.height() - band) / 2;
    const std::size_t copy_width =
        std::min(source.width(), destination.width());
    if (band <= source.height()) {
        const std::size_t source_start = (source.height() - band) / 2;
        for (std::size_t y = 0; y < band; ++y) {
            for (std::size_t x = 0; x < copy_width; ++x) {
                destination.write(x,
                                  destination_start + y,
                                  source.read(x, source_start + y));
            }
        }
        return;
    }

    // 源条带更矮时，宿主先把一张全零临时纹理写入整个目标 band，再把
    // 源条带居中覆盖；这一步也清掉了上一尺度遗留的值。
    for (std::size_t y = 0; y < band; ++y) {
        for (std::size_t x = 0; x < destination.width(); ++x) {
            destination.write(x,
                              destination_start + y,
                              {0.0F, 0.0F, 0.0F, 0.0F});
        }
    }
    const std::size_t source_height = std::min(source.height(), band);
    const std::size_t source_start =
        source.height() > source_height
            ? (source.height() - source_height) / 2
            : 0;
    const std::size_t centered_destination =
        destination_start + (band - source_height) / 2;
    for (std::size_t y = 0; y < source_height; ++y) {
        for (std::size_t x = 0; x < copy_width; ++x) {
            destination.write(x,
                              centered_destination + y,
                              source.read(x, source_start + y));
        }
    }
}

HalfTexture addAndCopyGamma(const HalfTexture& current,
                            const HalfTexture& increment) {
    HalfTexture intermediate(current.width(), current.height(), 4);
    for (std::size_t y = 0; y < current.height(); ++y) {
        for (std::size_t x = 0; x < current.width(); ++x) {
            const Vec4 a = current.read(x, y);
            const Vec4 b = increment.read(x, y);
            intermediate.write(x, y,
                               {b.r + a.r,
                                b.g + a.g,
                                b.b + a.b,
                                1.0F});
        }
    }
    HalfTexture output(current.width(), current.height(), 4);
    for (std::size_t y = 0; y < current.height(); ++y) {
        for (std::size_t x = 0; x < current.width(); ++x) {
            Vec4 value = intermediate.read(x, y);
            value.a = 1.0F;
            output.write(x, y, value);
        }
    }
    return output;
}

HalfTexture solveGammaPyramid(
    ConstImageView upper,
    ConstImageView lower,
    ConstImageView mixed,
    const HalfTexture& weight,
    const SolverConstants& constants,
    const std::vector<std::size_t>& kernels,
    const std::vector<SimilarityLevel>& levels,
    std::size_t gamma_height,
    float epsilon) {
    const std::size_t gamma_quarter_height = gamma_height / 4;
    HalfTexture gamma_current(upper.width, gamma_quarter_height, 4);
    HalfTexture gamma_stripe(upper.width, kStripeHeight, 4);
    HalfTexture gamma_band(upper.width, gamma_quarter_height, 4);

    for (std::size_t reverse = kernels.size(); reverse > 0; --reverse) {
        const std::size_t index = reverse - 1;
        const std::size_t kernel = kernels[index];
        cutGammaStripe(gamma_current, gamma_stripe, false);
        HalfTexture target = buildTarget(
            upper, lower, mixed, gamma_stripe, constants.delta);
        HalfTexture weighted_target =
            buildWeightedTarget(weight, target, constants.delta);
        HalfTexture weighted_target_mean =
            boxMean(weighted_target, kernel, kernel);
        HalfTexture clamped =
            clampWeightDelta(levels[index].mean_weight_delta);
        HalfTexture temporary = solveGammaTemporary(weighted_target_mean,
                                                    clamped,
                                                    levels[index].similarity,
                                                    epsilon);
        placeGammaBand(temporary, gamma_band);
        HalfTexture mean_temporary = boxMean(gamma_band, kernel, kernel);
        gamma_current = addAndCopyGamma(gamma_current, mean_temporary);
#ifdef PANOSTITCHKIT_SUN_GLARE_TRACE
        traceTexture("gammaStripe[K=" + std::to_string(kernel) + "]",
                     gamma_stripe);
        traceTexture("gammaTmp[K=" + std::to_string(kernel) + "]",
                     temporary);
        traceTexture("gammaHd4[K=" + std::to_string(kernel) + "]",
                     gamma_band);
        traceTexture("meanGammaTmp[K=" + std::to_string(kernel) + "]",
                     mean_temporary);
        traceTexture("gammaCp[K=" + std::to_string(kernel) + "]",
                     gamma_current);
#endif
    }
    return gamma_current;
}

std::uint8_t quantizeRatio(std::int32_t numerator,
                           std::int32_t denominator,
                           bool ties_to_even) noexcept {
    if (denominator <= 0) {
        return 255;
    }
    // 尺寸 uniform 虽然是 int32，但乘 255 仍可能越过 int32；先提升到
    // int64，避免超大合法纹理在这里触发有符号溢出。
    const std::int64_t scaled =
        static_cast<std::int64_t>(numerator) * 255;
    std::int64_t quotient = scaled / denominator;
    const std::int64_t remainder = scaled % denominator;
    const std::int64_t doubled = remainder * 2;
    if (doubled > static_cast<std::int64_t>(denominator) ||
        (doubled == static_cast<std::int64_t>(denominator) &&
         (!ties_to_even || (quotient & 1) != 0))) {
        ++quotient;
    }
    return static_cast<std::uint8_t>(
        std::clamp<std::int64_t>(quotient, 0, 255));
}

Result<Image> expandGamma(const HalfTexture& source,
                          std::size_t width,
                          std::size_t height,
                          PixelFormat format,
                          bool invert) {
    auto result = Image::allocate(width, height, format);
    if (!result) {
        return result.status();
    }
    Image output = std::move(result).value();
    const std::int32_t destination_height = static_cast<std::int32_t>(height);
    const std::int32_t source_height =
        static_cast<std::int32_t>(source.height());
    const std::int32_t start = std::clamp(
        destination_height / 2 - source_height / 2,
        0,
        destination_height - 1);
    const std::int32_t end = std::clamp(
        start + source_height - 1, 0, destination_height - 1);
    const std::int32_t lo = std::min(start, end);
    const std::int32_t hi = std::max(start, end);

    for (std::size_t y = 0; y < height; ++y) {
        const std::int32_t yi = static_cast<std::int32_t>(y);
        std::size_t source_y = 0;
        float fade = 1.0F;
        if (yi <= lo) {
            source_y = 0;
            fade = lo == 0
                       ? 1.0F
                       : static_cast<float>(yi) / static_cast<float>(lo);
        } else if (yi >= hi) {
            source_y = source.height() - 1;
            const std::int32_t remaining = destination_height - 1 - hi;
            fade = remaining < 1
                       ? 1.0F
                       : 1.0F - static_cast<float>(yi - hi) /
                                    static_cast<float>(remaining);
        } else {
            const std::int32_t span = std::max(hi - lo, 1);
            const float mapped =
                static_cast<float>(source_height - 1) *
                static_cast<float>(yi - lo) / static_cast<float>(span);
            source_y = static_cast<std::size_t>(std::lround(mapped));
            source_y = std::min(source_y, source.height() - 1);
        }
        for (std::size_t x = 0; x < width; ++x) {
            const std::size_t source_x = std::min(x, source.width() - 1);
            Vec4 value = source.read(source_x, source_y);
            value.r *= fade;
            value.g *= fade;
            value.b *= fade;
            value.a *= fade;
            if (invert) {
                value.r = -value.r;
                value.g = -value.g;
                value.b = -value.b;
            }
            writeColor(output, x, y, value);
            // updateGamma 的上坡是 fast-div 后直接 UNorm，半格向上；下坡的
            // `1-d/remain` 在 Apple GPU 上落在半格下侧，实测等价于精确比值
            // ties-to-even。gammaCp 的 A 在累加后恒为 1，故可用整数比值消除
            // CPU 中间乘 255 再舍入造成的两条边界行偏差。
            std::uint8_t alpha_byte = 255;
            if (yi <= lo) {
                alpha_byte = lo == 0
                                 ? 255
                                 : quantizeRatio(yi, lo, false);
            } else if (yi >= hi) {
                const std::int32_t remaining = destination_height - 1 - hi;
                alpha_byte = remaining < 1
                                 ? 255
                                 : quantizeRatio(remaining - (yi - hi),
                                                 remaining,
                                                 true);
            }
            output.pixels[y * output.row_stride +
                          x * channelCount(output.format) +
                          logicalChannelIndex(output.format, 3)] = alpha_byte;
        }
    }
    return output;
}

Result<std::pair<Image, Image>> updateInputImages(
    ConstImageView upper,
    ConstImageView lower,
    const HalfTexture& gamma) {
    auto upper_result = copyImage(upper);
    if (!upper_result) {
        return upper_result.status();
    }
    auto lower_result = copyImage(lower);
    if (!lower_result) {
        return lower_result.status();
    }
    Image upper_output = std::move(upper_result).value();
    Image lower_output = std::move(lower_result).value();
    for (std::size_t y = 0; y < upper.height; ++y) {
        for (std::size_t x = 0; x < upper.width; ++x) {
            const float u = (static_cast<float>(x) + 0.5F) /
                            static_cast<float>(upper.width);
            const float v = (static_cast<float>(y) + 0.5F) /
                            static_cast<float>(upper.height);
            const Vec4 correction = sampleHalfLinearHardware(gamma, u, v);
            const Vec4 up = readColor(upper, x, y);
            const Vec4 down = readColor(lower, x, y);
            writeColor(upper_output,
                       x,
                       y,
                       {std::fma(correction.r, 0.5F, up.r),
                        std::fma(correction.g, 0.5F, up.g),
                        std::fma(correction.b, 0.5F, up.b),
                        up.a});
            writeColor(lower_output,
                       x,
                       y,
                       {std::fma(correction.r, -0.5F, down.r),
                        std::fma(correction.g, -0.5F, down.g),
                        std::fma(correction.b, -0.5F, down.b),
                        down.a});
        }
    }
    return std::make_pair(std::move(upper_output), std::move(lower_output));
}

Status validateInputs(ConstImageView upper,
                      ConstImageView lower,
                      ConstImageView upper_low,
                      ConstImageView lower_low,
                      std::size_t gamma_width,
                      std::size_t gamma_height,
                      const SunGlareOptions& options) {
    const ConstImageView inputs[] = {upper, lower, upper_low, lower_low};
    for (const ConstImageView& input : inputs) {
        const Status status = input.validate();
        if (!status) {
            return status;
        }
    }
    if (upper.format != PixelFormat::rgba8 &&
        upper.format != PixelFormat::bgra8) {
        return Status::error(
            ErrorCode::invalid_format,
            "SunGlarePass 只支持 RGBA8 或 BGRA8，且按逻辑 RGBA 通道计算");
    }
    if (lower.format != upper.format || upper_low.format != upper.format ||
        lower_low.format != upper.format) {
        return Status::error(
            ErrorCode::invalid_format,
            "U/D 与 UL/DL 必须使用完全相同的 RGBA8/BGRA8 像素格式");
    }
    if (lower.width != upper.width || lower.height != upper.height) {
        return Status::error(ErrorCode::invalid_argument,
                             "U 与 D 的尺寸必须一致");
    }
    if (lower_low.width != upper_low.width ||
        lower_low.height != upper_low.height) {
        return Status::error(ErrorCode::invalid_argument,
                             "UL 与 DL 的尺寸必须一致");
    }
    if (gamma_width == 0 || gamma_height < 4) {
        return Status::error(
            ErrorCode::invalid_argument,
            "gamma 宽度必须非零，且高度必须至少为 4");
    }
    if (!std::isfinite(options.ssim_eps) ||
        !std::isfinite(options.ssim_c)) {
        return Status::error(ErrorCode::invalid_argument,
                             "SSIM 参数必须是有限浮点数");
    }

    const std::size_t minimum_gamma_width = options.low_level ? 64 : 128;
    if (gamma_width < minimum_gamma_width) {
        return Status::error(
            ErrorCode::invalid_argument,
            options.low_level
                ? "low-level 的 K=127 环绕 box 要求 gamma 宽度至少为 64"
                : "正常档的 K=255 环绕 box 要求 gamma 宽度至少为 128");
    }
    if (gamma_width > 1538) {
        return Status::error(
            ErrorCode::out_of_bounds,
            "gamma 宽度超过 DJI 的 GW+510 scratch / 2048 元素边界");
    }

    const std::size_t target_band = static_cast<std::size_t>(std::max(
        1.0,
        std::round(static_cast<double>(gamma_width) * 292.0 / 7680.0)));
    if (target_band > gamma_height / 4) {
        return Status::error(
            ErrorCode::out_of_bounds,
            "gamma 四分之一高度装不下按宽度计算的中心 band");
    }

    if (options.use_ai) {
        if (upper.height < kAiWorkHeight) {
            return Status::error(
                ErrorCode::invalid_argument,
                "AI SunGlare 路径要求 U/D 高度至少为 292");
        }
        if (upper_low.height < kStripeHeight ||
            upper_low.width < gamma_width) {
            return Status::error(
                ErrorCode::invalid_argument,
                "AI SunGlare 路径要求 low 高度至少为 30、宽度不小于 gamma 宽度");
        }
        if (gamma_width > kAiCutWidth) {
            return Status::error(
                ErrorCode::out_of_bounds,
                "AI 路径会把 gamma 全宽复制到固定 789×78 ai_cut，故 GW 不能超过 789");
        }
    }

    const std::size_t int_max =
        static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max());
    if (upper.width > int_max || upper.height > int_max ||
        upper_low.width > int_max || upper_low.height > int_max ||
        gamma_width > int_max || gamma_height > int_max) {
        return Status::error(ErrorCode::out_of_bounds,
                             "纹理尺寸超过 DJI Metal uniform 的 32 位有符号范围");
    }
    return Status::success();
}

}  // namespace

SunGlarePass::SunGlarePass(SunGlareOptions options) : options_(options) {}

Result<SunGlareResult> SunGlarePass::render(ConstImageView upper,
                                            ConstImageView lower,
                                            ConstImageView upper_low,
                                            ConstImageView lower_low,
                                            std::size_t gamma_width,
                                            std::size_t gamma_height) {
    const Status validation = validateInputs(upper,
                                             lower,
                                             upper_low,
                                             lower_low,
                                             gamma_width,
                                             gamma_height,
                                             options_);
    if (!validation) {
        return validation;
    }

    if (initialized_) {
        const bool same_geometry =
            geometry_.width == upper.width &&
            geometry_.height == upper.height &&
            geometry_.low_width == upper_low.width &&
            geometry_.low_height == upper_low.height &&
            geometry_.gamma_width == gamma_width &&
            geometry_.gamma_height == gamma_height &&
            geometry_.format == upper.format;
        if (!same_geometry) {
            return Status::error(
                ErrorCode::invalid_argument,
                "SunGlarePass 已锁定首帧几何；尺寸或格式变化前必须调用 reset()");
        }
    }

    Image upper_work;
    Image lower_work;
    Image upper_stripe;
    Image lower_stripe;
    if (options_.use_ai) {
        const std::size_t full_y = (upper.height - kAiWorkHeight) / 2;
        auto upper_work_result =
            cropImage(upper, 0, full_y, upper.width, kAiWorkHeight);
        if (!upper_work_result) {
            return upper_work_result.status();
        }
        upper_work = std::move(upper_work_result).value();
        auto lower_work_result =
            cropImage(lower, 0, full_y, lower.width, kAiWorkHeight);
        if (!lower_work_result) {
            return lower_work_result.status();
        }
        lower_work = std::move(lower_work_result).value();

        const std::size_t low_y =
            (upper_low.height - kStripeHeight) / 2;
        auto upper_stripe_result = cropImage(
            upper_low, 0, low_y, gamma_width, kStripeHeight);
        if (!upper_stripe_result) {
            return upper_stripe_result.status();
        }
        upper_stripe = std::move(upper_stripe_result).value();
        auto lower_stripe_result = cropImage(
            lower_low, 0, low_y, gamma_width, kStripeHeight);
        if (!lower_stripe_result) {
            return lower_stripe_result.status();
        }
        lower_stripe = std::move(lower_stripe_result).value();
    } else {
        auto upper_work_result = copyImage(upper);
        if (!upper_work_result) {
            return upper_work_result.status();
        }
        upper_work = std::move(upper_work_result).value();
        auto lower_work_result = copyImage(lower);
        if (!lower_work_result) {
            return lower_work_result.status();
        }
        lower_work = std::move(lower_work_result).value();
        auto upper_stripe_result =
            resizeColorLinear(upper_low, gamma_width, kStripeHeight);
        if (!upper_stripe_result) {
            return upper_stripe_result.status();
        }
        upper_stripe = std::move(upper_stripe_result).value();
        auto lower_stripe_result =
            resizeColorLinear(lower_low, gamma_width, kStripeHeight);
        if (!lower_stripe_result) {
            return lower_stripe_result.status();
        }
        lower_stripe = std::move(lower_stripe_result).value();
    }

    AlphaWeight full_alpha_weight = buildAlphaWeight(
        upper_work.view(), lower_work.view(), options_.use_ai);
    HalfTexture alpha = resizeHalf(
        full_alpha_weight.alpha, gamma_width, kStripeHeight, true);
    HalfTexture weight = resizeHalf(
        full_alpha_weight.weight, gamma_width, kStripeHeight, false);
    traceTexture("alphaTex", full_alpha_weight.alpha);
    traceTexture("wTex", full_alpha_weight.weight);
    traceTexture("alpha_stripe_low", alpha);
    traceTexture("w_stripe_low", weight);
    auto mixed_result =
        mixUpperLower(upper_stripe.view(), lower_stripe.view(), alpha);
    if (!mixed_result) {
        return mixed_result.status();
    }
    Image mixed = std::move(mixed_result).value();
    traceImage("I_stripe_low", mixed);
    SolverConstants constants = buildSolverConstants(upper_stripe.view(),
                                                     lower_stripe.view(),
                                                     alpha,
                                                     weight);
    traceTexture("deltaTex", constants.delta);
    traceTexture("wwDDTex", constants.weight_delta);
    traceTexture("wS1Tex", constants.weighted_upper);
    traceTexture("wS2Tex", constants.weighted_lower);

    const std::vector<std::size_t> kernels =
        options_.low_level
            ? std::vector<std::size_t>{31, 63, 127}
            : std::vector<std::size_t>{31, 63, 127, 255};
    std::vector<SimilarityLevel> levels = buildSimilarityPyramid(
        upper_stripe.view(),
        lower_stripe.view(),
        weight,
        constants,
        kernels,
        options_.ssim_c);
    HalfTexture gamma_current = solveGammaPyramid(upper_stripe.view(),
                                                  lower_stripe.view(),
                                                  mixed.view(),
                                                  weight,
                                                  constants,
                                                  kernels,
                                                  levels,
                                                  gamma_height,
                                                  options_.ssim_eps);

    auto gamma_result = expandGamma(gamma_current,
                                    gamma_width,
                                    gamma_height,
                                    upper.format,
                                    options_.use_ai);
    if (!gamma_result) {
        return gamma_result.status();
    }
    Image gamma_output = std::move(gamma_result).value();
    traceImage("gamma", gamma_output);

    HalfTexture update_gamma =
        options_.use_ai
            ? HalfTexture(kAiCutWidth, kAiCutHeight, 4)
            : HalfTexture(gamma_width, kStripeHeight, 4);
    cutGammaStripe(gamma_current, update_gamma, options_.use_ai);
    auto updated_result =
        updateInputImages(upper, lower, update_gamma);
    if (!updated_result) {
        return updated_result.status();
    }
    auto updated = std::move(updated_result).value();
    traceImage("upper", updated.first);
    traceImage("lower", updated.second);

    if (!initialized_) {
        geometry_ = {upper.width,
                     upper.height,
                     upper_low.width,
                     upper_low.height,
                     gamma_width,
                     gamma_height,
                     upper.format};
        initialized_ = true;
    }
    return SunGlareResult{
        std::move(updated.first),
        std::move(updated.second),
        std::move(gamma_output),
    };
}

void SunGlarePass::reset() noexcept {
    initialized_ = false;
    geometry_ = {};
}

bool SunGlarePass::initialized() const noexcept {
    return initialized_;
}

const SunGlareOptions& SunGlarePass::options() const noexcept {
    return options_;
}

Result<SunGlareResult> applySunGlare(ConstImageView upper,
                                     ConstImageView lower,
                                     ConstImageView upper_low,
                                     ConstImageView lower_low,
                                     std::size_t gamma_width,
                                     std::size_t gamma_height,
                                     SunGlareOptions options) {
    SunGlarePass pass(options);
    return pass.render(upper,
                       lower,
                       upper_low,
                       lower_low,
                       gamma_width,
                       gamma_height);
}

}  // namespace panostitchkit
