// Frozen 920eae3 low-image arithmetic, independent of production lookup tables.
// Keep this reference unoptimized so conversion/ownership changes have an oracle.
#include "../src/optical_flow_image.hpp"
#include "pano/platforms/host/parallel_for.hpp"
#include "pano/recipes/studio1211/ab_sun_glare.hpp"
#if defined(PANO_TEST_METAL_LOW) && defined(__APPLE__)
#include "pano/recipes/traditional/metal_blend.hpp"
#endif
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace pano::recipes::studio1211::reference {
// gaussianBlur_Sigma1_5_RenderShader 中写死的 binary16 系数；总和故意不是 1。
constexpr std::array<std::array<float, 5>, 5> kGaussianKernel{{
    {{0.0144195556640625F, 0.0280914306640625F, 0.035064697265625F, 0.0280914306640625F,
      0.0144195556640625F}},
    {{0.0280914306640625F, 0.0546875F, 0.06829833984375F, 0.0546875F,
      0.0280914306640625F}},
    {{0.035064697265625F, 0.06829833984375F, 0.0853271484375F, 0.06829833984375F,
      0.035064697265625F}},
    {{0.0280914306640625F, 0.0546875F, 0.06829833984375F, 0.0546875F,
      0.0280914306640625F}},
    {{0.0144195556640625F, 0.0280914306640625F, 0.035064697265625F, 0.0280914306640625F,
      0.0144195556640625F}},
}};

std::uint16_t floatToHalfBits(float value) noexcept {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const std::uint32_t sign = (bits >> 16U) & 0x8000U;
    const std::uint32_t exponent = (bits >> 23U) & 0xffU;
    const std::uint32_t mantissa = bits & 0x7fffffU;
    if (exponent == 0xffU) {
        return static_cast<std::uint16_t>(sign | (mantissa == 0U ? 0x7c00U : 0x7e00U));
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
        const std::uint32_t remainder = significand & ((1U << shift) - 1U);
        const std::uint32_t halfway = 1U << (shift - 1U);
        if (remainder > halfway || (remainder == halfway && (rounded & 1U) != 0U)) {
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
            rounded_mantissa = 0U;
            ++half_exponent;
            if (half_exponent >= 31) {
                return static_cast<std::uint16_t>(sign | 0x7c00U);
            }
        }
    }
    return static_cast<std::uint16_t>(
        sign | (static_cast<std::uint32_t>(half_exponent) << 10U) | rounded_mantissa);
}

float halfBitsToFloat(std::uint16_t value) noexcept {
    const std::uint32_t sign = static_cast<std::uint32_t>(value & 0x8000U) << 16U;
    std::uint32_t exponent = (value >> 10U) & 0x1fU;
    std::uint32_t mantissa = value & 0x3ffU;
    std::uint32_t bits = 0U;
    if (exponent == 0U) {
        if (mantissa == 0U) {
            bits = sign;
        } else {
            int unbiased = -14;
            while ((mantissa & 0x400U) == 0U) {
                mantissa <<= 1U;
                --unbiased;
            }
            mantissa &= 0x3ffU;
            bits = sign | (static_cast<std::uint32_t>(unbiased + 127) << 23U) |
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
    return static_cast<std::uint8_t>(
        std::nearbyint(std::clamp(normalized, 0.0F, 1.0F) * 255.0F));
}

// Apple RGBA8 纹理单元先把双线性结果量化到 8.4 定点，再以
// RNE 把精确比值 N/4080 转成 normalized binary32。必须直接做除法；
// `N * (1/4080)` 会多一次常量舍入，实机探针中最多会高 1 ULP。
float normalizeUnorm8Fixed4(float byte_value) noexcept {
    constexpr float kFixedScale = 16.0F;
    constexpr float kNormalizedDenominator = 255.0F * kFixedScale;
    const float numerator = std::floor(byte_value * kFixedScale + 0.5F);
    return numerator / kNormalizedDenominator;
}

std::array<float, 4> sampleLinear(const View& image, float source_x,
                                  float source_y) noexcept {
    const float floor_x = std::floor(source_x);
    const float floor_y = std::floor(source_y);
    const std::int64_t raw_x0 = static_cast<std::int64_t>(floor_x);
    const std::int64_t raw_y0 = static_cast<std::int64_t>(floor_y);
    const std::int64_t last_x = static_cast<std::int64_t>(image.width - 1U);
    const std::int64_t last_y = static_cast<std::int64_t>(image.height - 1U);
    const std::size_t x0 =
        static_cast<std::size_t>(std::clamp(raw_x0, std::int64_t{0}, last_x));
    const std::size_t x1 =
        static_cast<std::size_t>(std::clamp(raw_x0 + 1, std::int64_t{0}, last_x));
    const std::size_t y0 =
        static_cast<std::size_t>(std::clamp(raw_y0, std::int64_t{0}, last_y));
    const std::size_t y1 =
        static_cast<std::size_t>(std::clamp(raw_y0 + 1, std::int64_t{0}, last_y));
    const auto hardware_weight = [](float value) noexcept {
        return std::floor(value * 256.0F + 0.5F) * (1.0F / 256.0F);
    };
    const float tx = hardware_weight(source_x - floor_x);
    const float ty = hardware_weight(source_y - floor_y);
    std::array<float, 4> output{};
    for (std::size_t channel = 0; channel < 4U; ++channel) {
        const auto read = [&](std::size_t x, std::size_t y) {
            return static_cast<float>(
                image.data[y * image.row_stride + x * 4U + channel]);
        };
        const float top = read(x0, y0) + (read(x1, y0) - read(x0, y0)) * tx;
        const float bottom = read(x0, y1) + (read(x1, y1) - read(x0, y1)) * tx;
        const float filtered = top + (bottom - top) * ty;
        // Apple 对 RGBA8/BGRA8 的线性过滤结果落在 8.4 定点网格：Metal
        // 探针读回 float 后乘 255，总是 1/16 的整数倍。
        output[channel] = std::floor(filtered * 16.0F + 0.5F) * (1.0F / 16.0F);
    }
    return output;
}

Result<Image> copyImage(const View& source) {
    auto allocated = Image::allocate(source.width, source.height, source.format);
    if (!allocated) {
        return std::move(allocated).error();
    }
    Image output = std::move(allocated).value();
    const std::size_t row_bytes = source.width * 4U;
    for (std::size_t y = 0; y < source.height; ++y) {
        std::copy_n(source.data + y * source.row_stride, row_bytes,
                    output.pixels.data() + y * output.row_stride);
    }
    return output;
}

Result<Image> resizeHalf(const View& source, std::size_t width, std::size_t height) {
    auto allocated = Image::allocate(width, height, source.format);
    if (!allocated) {
        return std::move(allocated).error();
    }
    Image output = std::move(allocated).value();
    platforms::host::parallelForRows(height, [&](std::size_t begin, std::size_t end) {
        for (std::size_t y = begin; y < end; ++y) {
            const float texture_y =
                (static_cast<float>(y) + 0.5F) / static_cast<float>(height);
            const float source_y = texture_y * static_cast<float>(source.height) - 0.5F;
            for (std::size_t x = 0; x < width; ++x) {
                const float texture_x =
                    (static_cast<float>(x) + 0.5F) / static_cast<float>(width);
                const float source_x =
                    texture_x * static_cast<float>(source.width) - 0.5F;
                const auto pixel = sampleLinear(source, source_x, source_y);
                std::uint8_t* destination =
                    output.pixels.data() + y * output.row_stride + x * 4U;
                for (std::size_t channel = 0; channel < 4U; ++channel) {
                    destination[channel] = quantizeUnorm8(
                        halfRound(normalizeUnorm8Fixed4(pixel[channel])));
                }
            }
        }
    });
    return output;
}

Result<Image> gaussianResize(const View& source, std::size_t width,
                             std::size_t height) {
    auto allocated = Image::allocate(width, height, source.format);
    if (!allocated) {
        return std::move(allocated).error();
    }
    Image output = std::move(allocated).value();
    const float source_width = static_cast<float>(source.width);
    const float source_height = static_cast<float>(source.height);
    platforms::host::parallelForRows(height, [&](std::size_t begin, std::size_t end) {
        for (std::size_t y = begin; y < end; ++y) {
            const float texture_y =
                (static_cast<float>(y) + 0.5F) / static_cast<float>(height);
            for (std::size_t x = 0; x < width; ++x) {
                const float texture_x =
                    (static_cast<float>(x) + 0.5F) / static_cast<float>(width);
                std::array<float, 3> rgb{};
                for (int ky = -2; ky <= 2; ++ky) {
                    for (int kx = -2; kx <= 2; ++kx) {
                        // AIR 先在归一化纹理坐标中计算 offset/srcSize，再由
                        // sampler 转换为 texel 坐标；保留该运算顺序可避免阈值处
                        // 出现另一种代数等价但舍入不同的结果。
                        const float sample_x =
                            (static_cast<float>(kx) / source_width + texture_x) *
                                source_width -
                            0.5F;
                        const float sample_y =
                            (static_cast<float>(ky) / source_height + texture_y) *
                                source_height -
                            0.5F;
                        const auto sample = sampleLinear(source, sample_x, sample_y);
                        const float weight =
                            kGaussianKernel[static_cast<std::size_t>(ky + 2)]
                                           [static_cast<std::size_t>(kx + 2)];
                        for (std::size_t channel = 0; channel < 3U; ++channel) {
                            rgb[channel] =
                                std::fma(normalizeUnorm8Fixed4(sample[channel]), weight,
                                         rgb[channel]);
                        }
                    }
                }
                const auto center =
                    sampleLinear(source, texture_x * source_width - 0.5F,
                                 texture_y * source_height - 0.5F);
                std::uint8_t* destination =
                    output.pixels.data() + y * output.row_stride + x * 4U;
                for (std::size_t channel = 0; channel < 3U; ++channel) {
                    destination[channel] = quantizeUnorm8(rgb[channel]);
                }
                destination[3] = quantizeUnorm8(normalizeUnorm8Fixed4(center[3]));
            }
        }
    });
    return output;
}

Result<Image> antiAliasingDownsample(const View& source, std::size_t target_width,
                                     std::size_t target_height) {
    auto initial = copyImage(source);
    if (!initial) {
        return std::move(initial).error();
    }
    Image current = std::move(initial).value();

    // prepareDownsampleBuffers 在 H/2 >= 4*targetH 时至少创建一个二分层；
    // 之后只要当前层仍大于四倍目标高度，就继续二分。
    const std::size_t half_height = current.height / 2U;
    if (half_height >= target_height * 4U) {
        do {
            const std::size_t next_width = current.width / 2U;
            const std::size_t next_height = current.height / 2U;
            if (next_width == 0U || next_height == 0U) {
                return makeError(domain::contracts, ErrorCode::unsupported,
                                 "PISFlowAB 二分预处理产生了空纹理");
            }
            auto next = resizeHalf(current.view(), next_width, next_height);
            if (!next) {
                return std::move(next).error();
            }
            current = std::move(next).value();
        } while (current.height > target_height * 4U);
    }
    return gaussianResize(current.view(), target_width, target_height);
}

} // namespace pano::recipes::studio1211::reference

int main() {
#if defined(PANO_TEST_METAL_LOW) && !defined(__APPLE__)
    return 77;
#endif
#if defined(PANO_TEST_METAL_LOW) && defined(__APPLE__)
    auto gpu = pano::recipes::traditional::makeMetalFlowSeamBlending();
    if (!gpu) return 1;
#endif
    using namespace pano;
    namespace h = platforms::host;
    namespace s = recipes::studio1211;
    unsigned cases = 0;
    std::uint32_t random = 41;
    for (auto size : {std::pair{1U, 1U},
                      {37U, 19U},
                      {541U, 83U},
                      {517U, 239U},
                      {519U, 240U},
                      {521U, 241U},
                      {523U, 479U},
                      {525U, 480U},
                      {527U, 481U},
                      {7680U, 584U}})
        for (auto order : {ChannelOrder::rgba, ChannelOrder::bgra})
            for (int scale : {1, 2})
                for (int pattern : {0, 1, 2}) {
                    ImageDescriptor d;
                    d.width = size.first;
                    d.height = size.second;
                    d.sample = SampleType::unorm8;
                    d.channels = order;
                    d.hasAlpha = true;
                    const std::size_t stride = d.width * 4 + 13;
                    std::vector<std::uint8_t> bytes(stride * d.height);
                    for (auto& byte : bytes) {
                        random = random * 1664525U + 1013904223U;
                        byte = pattern == 0 ? std::uint8_t(random >> 24)
                                            : (pattern == 1 ? 0 : 255);
                    }
                    const auto before = bytes;
                    h::ImageSpan input{bytes.data(), stride, d};
                    s::AbSunGlareOptions options;
#if defined(PANO_TEST_METAL_LOW) && defined(__APPLE__)
                    options.low_preparer = gpu.value()->lowImagePreparer();
#endif
                    options.entry = s::DjiPisFlowAbSunGlareEntry::flow_stitch;
                    options.coarsest_scale = scale;
                    auto actual = s::applyAbSunGlare(input, input, nullptr, options);
                    const auto targetH = 15U << scale;
                    const auto targetW = std::size_t(d.width) * targetH / d.height;
                    s::View view{bytes.data(), d.width, d.height, stride, order};
                    auto expected =
                        s::reference::antiAliasingDownsample(view, targetW, targetH);
                    if (!actual || !expected ||
                        actual.value().upper_low.pixels != expected.value().pixels ||
                        actual.value().lower_low.pixels != expected.value().pixels ||
                        bytes != before) {
                        std::printf("Low image differs: %ux%u scale=%d\n", d.width,
                                    d.height, scale);
                        return 1;
                    }
                    options.copy_unmodified_full = false;
                    auto borrowed = s::applyAbSunGlare(input, input, nullptr, options);
                    if (!borrowed || borrowed.value().rendered ||
                        !borrowed.value().upper.pixels.empty() ||
                        !borrowed.value().lower.pixels.empty() ||
                        borrowed.value().upper_low.pixels != expected.value().pixels ||
                        borrowed.value().lower_low.pixels != expected.value().pixels ||
                        bytes != before) return 1;
                    ++cases;
                }
    std::printf("Low-image reference cases: %u\n", cases);
    return 0;
}
