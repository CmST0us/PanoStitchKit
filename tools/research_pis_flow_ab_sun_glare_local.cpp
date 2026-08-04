// 与 research_pis_flow_ab_sun_glare_oracle.mm 使用同一组确定性输入，输出纯 C++
// 重建链的 FNV-1a 哈希。该工具仅用于产品/本地逐阶段对照，不进入正式构建。

#include "panostitchkit/pis_flow_ab_sun_glare.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using panostitchkit::Image;
using panostitchkit::PixelFormat;

std::vector<std::uint8_t> makeSeam(int width, int height, bool upper) {
    std::vector<std::uint8_t> bytes(
        static_cast<std::size_t>(width) * height * 4U);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const std::size_t offset =
                (static_cast<std::size_t>(y) * width + x) * 4U;
            if (upper) {
                bytes[offset] = static_cast<std::uint8_t>(
                    std::min(255, 168 + (x * 17 + y * 5) % 83));
                bytes[offset + 1] = static_cast<std::uint8_t>(
                    72 + (x * 3 + y * 11) % 91);
                bytes[offset + 2] = static_cast<std::uint8_t>(
                    35 + (x * 7 + y * 2) % 67);
            } else {
                bytes[offset] = static_cast<std::uint8_t>(
                    24 + (x * 5 + y * 3) % 61);
                bytes[offset + 1] = static_cast<std::uint8_t>(
                    96 + (x * 2 + y * 13) % 77);
                bytes[offset + 2] = static_cast<std::uint8_t>(
                    171 + (x * 11 + y * 7) % 79);
            }
            bytes[offset + 3] = 255;
        }
    }
    return bytes;
}

std::vector<std::uint8_t> makeGamma(int width, int height) {
    std::vector<std::uint8_t> bytes(
        static_cast<std::size_t>(width) * height * 4U);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const std::size_t offset =
                (static_cast<std::size_t>(y) * width + x) * 4U;
            bytes[offset] = static_cast<std::uint8_t>(17 + (x + y) % 13);
            bytes[offset + 1] =
                static_cast<std::uint8_t>(33 + (3 * x + y) % 17);
            bytes[offset + 2] =
                static_cast<std::uint8_t>(49 + (x + 5 * y) % 19);
            bytes[offset + 3] = 91;
        }
    }
    return bytes;
}

Image makeImage(int width,
                int height,
                PixelFormat format,
                std::vector<std::uint8_t> bytes) {
    Image image;
    image.width = static_cast<std::size_t>(width);
    image.height = static_cast<std::size_t>(height);
    image.row_stride = image.width * 4U;
    image.format = format;
    image.pixels = std::move(bytes);
    return image;
}

std::vector<std::uint8_t> readBytes(const std::string& path,
                                    std::size_t expected_size) {
    std::ifstream input(path, std::ios::binary);
    std::vector<std::uint8_t> bytes(expected_size);
    input.read(reinterpret_cast<char*>(bytes.data()),
               static_cast<std::streamsize>(bytes.size()));
    if (!input || input.gcount() != static_cast<std::streamsize>(bytes.size())) {
        throw std::runtime_error("无法读取指定的产品 low 文件: " + path);
    }
    return bytes;
}

float halfToFloat(std::uint16_t half) {
    const std::uint32_t sign =
        static_cast<std::uint32_t>(half & 0x8000U) << 16U;
    std::uint32_t exponent = (half >> 10U) & 0x1fU;
    std::uint32_t mantissa = half & 0x3ffU;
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

enum class UnormMode {
    half_up,
    ties_even,
    truncate,
};

std::uint8_t quantizeUnorm(float value, UnormMode mode) {
    const float scaled = std::clamp(value, 0.0F, 1.0F) * 255.0F;
    float rounded = 0.0F;
    if (mode == UnormMode::half_up) {
        rounded = std::floor(scaled + 0.5F);
    } else if (mode == UnormMode::ties_even) {
        rounded = std::nearbyint(scaled);
    } else {
        rounded = std::floor(scaled);
    }
    return static_cast<std::uint8_t>(rounded);
}

std::vector<std::uint8_t> expandCapturedGamma(
    const std::vector<std::uint8_t>& raw,
    UnormMode mode) {
    constexpr int source_width = 128;
    constexpr int source_height = 16;
    constexpr int destination_width = 128;
    constexpr int destination_height = 64;
    constexpr int lo = destination_height / 2 - source_height / 2;
    constexpr int hi = lo + source_height - 1;
    std::vector<std::uint8_t> output(
        destination_width * destination_height * 4U);
    const auto quantize_ratio = [](int numerator,
                                   int denominator,
                                   bool ties_to_even) {
        const int scaled = numerator * 255;
        int quotient = scaled / denominator;
        const int remainder = scaled % denominator;
        if (remainder * 2 > denominator ||
            (remainder * 2 == denominator &&
             (!ties_to_even || (quotient & 1) != 0))) {
            ++quotient;
        }
        return static_cast<std::uint8_t>(quotient);
    };
    for (int y = 0; y < destination_height; ++y) {
        int source_y = 0;
        float fade = 1.0F;
        if (y <= lo) {
            source_y = 0;
            fade = static_cast<float>(y) / static_cast<float>(lo);
        } else if (y >= hi) {
            source_y = source_height - 1;
            constexpr int remaining = destination_height - 1 - hi;
            fade = 1.0F - static_cast<float>(y - hi) /
                              static_cast<float>(remaining);
        } else {
            constexpr int span = hi - lo;
            const float mapped = static_cast<float>(source_height - 1) *
                                 static_cast<float>(y - lo) /
                                 static_cast<float>(span);
            source_y = static_cast<int>(std::lround(mapped));
        }
        for (int x = 0; x < destination_width; ++x) {
            for (int channel = 0; channel < 4; ++channel) {
                const std::size_t source_offset =
                    (static_cast<std::size_t>(source_y) * source_width + x) *
                        8U +
                    static_cast<std::size_t>(channel) * 2U;
                std::uint16_t bits = 0;
                std::memcpy(&bits, raw.data() + source_offset, sizeof(bits));
                output[(static_cast<std::size_t>(y) * destination_width + x) *
                           4U +
                       channel] = quantizeUnorm(halfToFloat(bits) * fade, mode);
            }
            std::uint8_t alpha = 255;
            if (y <= lo) {
                alpha = quantize_ratio(y, lo, false);
            } else if (y >= hi) {
                constexpr int remaining = destination_height - 1 - hi;
                alpha = quantize_ratio(remaining - (y - hi),
                                       remaining,
                                       true);
            }
            output[(static_cast<std::size_t>(y) * destination_width + x) *
                       4U +
                   3U] = alpha;
        }
    }
    return output;
}

float readCapturedHalf(const std::vector<std::uint8_t>& raw,
                       int width,
                       int x,
                       int y,
                       int channel) {
    const std::size_t offset =
        (static_cast<std::size_t>(y) * width + x) * 8U +
        static_cast<std::size_t>(channel) * 2U;
    std::uint16_t bits = 0;
    std::memcpy(&bits, raw.data() + offset, sizeof(bits));
    return halfToFloat(bits);
}

std::array<float, 4> sampleCapturedHalfLinear(
    const std::vector<std::uint8_t>& raw,
    int width,
    int height,
    float u,
    float v) {
    const float px = u * static_cast<float>(width) - 0.5F;
    const float py = v * static_cast<float>(height) - 0.5F;
    const int raw_x0 = static_cast<int>(std::floor(px));
    const int raw_y0 = static_cast<int>(std::floor(py));
    const int x0 = std::clamp(raw_x0, 0, width - 1);
    const int x1 = std::clamp(raw_x0 + 1, 0, width - 1);
    const int y0 = std::clamp(raw_y0, 0, height - 1);
    const int y1 = std::clamp(raw_y0 + 1, 0, height - 1);
    const auto weight = [](float value) {
        return std::floor(value * 256.0F + 0.5F) * (1.0F / 256.0F);
    };
    const float tx = weight(px - static_cast<float>(raw_x0));
    const float ty = weight(py - static_cast<float>(raw_y0));
    std::array<float, 4> result{};
    for (int channel = 0; channel < 4; ++channel) {
        const float top = std::fma(
            tx,
            readCapturedHalf(raw, width, x1, y0, channel) -
                readCapturedHalf(raw, width, x0, y0, channel),
            readCapturedHalf(raw, width, x0, y0, channel));
        const float bottom = std::fma(
            tx,
            readCapturedHalf(raw, width, x1, y1, channel) -
                readCapturedHalf(raw, width, x0, y1, channel),
            readCapturedHalf(raw, width, x0, y1, channel));
        result[static_cast<std::size_t>(channel)] =
            std::fma(ty, bottom - top, top);
    }
    return result;
}

std::pair<std::vector<std::uint8_t>, std::vector<std::uint8_t>>
updateFromCapturedGamma(const std::vector<std::uint8_t>& raw,
                        const Image& upper,
                        const Image& lower,
                        UnormMode mode) {
    std::vector<std::uint8_t> upper_output = upper.pixels;
    std::vector<std::uint8_t> lower_output = lower.pixels;
    for (std::size_t y = 0; y < upper.height; ++y) {
        for (std::size_t x = 0; x < upper.width; ++x) {
            const float u = (static_cast<float>(x) + 0.5F) /
                            static_cast<float>(upper.width);
            const float v = (static_cast<float>(y) + 0.5F) /
                            static_cast<float>(upper.height);
            const auto correction = sampleCapturedHalfLinear(
                raw, 128, 30, u, v);
            const std::size_t offset = y * upper.row_stride + x * 4U;
            for (std::size_t channel = 0; channel < 3U; ++channel) {
                const float upper_value =
                    static_cast<float>(upper.pixels[offset + channel]) /
                    255.0F;
                const float lower_value =
                    static_cast<float>(lower.pixels[offset + channel]) /
                    255.0F;
                upper_output[offset + channel] = quantizeUnorm(
                    std::fma(correction[channel], 0.5F, upper_value), mode);
                lower_output[offset + channel] = quantizeUnorm(
                    std::fma(correction[channel], -0.5F, lower_value), mode);
            }
        }
    }
    return {std::move(upper_output), std::move(lower_output)};
}

std::string hash(const std::vector<std::uint8_t>& bytes) {
    std::uint64_t value = UINT64_C(14695981039346656037);
    for (std::uint8_t byte : bytes) {
        value ^= byte;
        value *= UINT64_C(1099511628211);
    }
    std::ostringstream stream;
    stream << "0x" << std::hex << std::setw(16) << std::setfill('0')
           << value;
    return stream.str();
}

std::string bytePrefix(const std::vector<std::uint8_t>& bytes) {
    std::ostringstream stream;
    stream << std::hex << std::setfill('0');
    for (std::size_t i = 0; i < std::min<std::size_t>(32U, bytes.size()); ++i) {
        if (i != 0U) {
            stream << ',';
        }
        stream << std::setw(2) << static_cast<unsigned>(bytes[i]);
    }
    return stream.str();
}

}  // 匿名命名空间

int main(int argc, char** argv) {
    try {
    const bool enabled = argc < 2 || std::string(argv[1]) != "disabled";
    const bool gamma_present = argc < 3 || std::string(argv[2]) != "nil";
    const PixelFormat format =
        argc >= 4 && std::string(argv[3]) == "bgra8"
        ? PixelFormat::bgra8
        : PixelFormat::rgba8;
    Image upper = makeImage(128, 16, format, makeSeam(128, 16, true));
    Image lower = makeImage(128, 16, format, makeSeam(128, 16, false));
    Image gamma = makeImage(128, 64, format, makeGamma(128, 64));

    panostitchkit::DjiPisFlowAbSunGlareOptions options;
    const bool low_level = argc >= 7 && std::string(argv[6]) == "low";
    options.entry = low_level
        ? panostitchkit::DjiPisFlowAbSunGlareEntry::flow_stitch
        : panostitchkit::DjiPisFlowAbSunGlareEntry::simple_stitch;
    options.enable_sun_glare = enabled;
    options.low_level = low_level;
    options.coarsest_scale = 2;
    panostitchkit::DjiPisFlowAbSunGlare pass(options);
    const auto gamma_view = gamma.view();
    auto result = pass.process(
        upper.view(), lower.view(), gamma_present ? &gamma_view : nullptr);
    if (!result) {
        std::cerr << result.status().message << '\n';
        return EXIT_FAILURE;
    }
    const auto& output = result.value();
    std::cout << "rendered=" << output.rendered << '\n'
              << "upper=" << hash(output.upper.pixels) << '\n'
              << "lower=" << hash(output.lower.pixels) << '\n'
              << "upper_low=" << hash(output.upper_low.pixels) << '\n'
              << "lower_low=" << hash(output.lower_low.pixels) << '\n';
    std::cout << "upper_low_prefix=" << bytePrefix(output.upper_low.pixels)
              << '\n'
              << "lower_low_prefix=" << bytePrefix(output.lower_low.pixels)
              << '\n';
    if (output.gamma.has_value()) {
        std::cout << "gamma=" << hash(output.gamma->pixels) << '\n';
    }
    if (argc >= 5) {
        const std::string prefix = argv[4];
        std::ofstream(prefix + "-upper-low.bin", std::ios::binary)
            .write(reinterpret_cast<const char*>(output.upper_low.pixels.data()),
                   static_cast<std::streamsize>(output.upper_low.pixels.size()));
        std::ofstream(prefix + "-lower-low.bin", std::ios::binary)
            .write(reinterpret_cast<const char*>(output.lower_low.pixels.data()),
                   static_cast<std::streamsize>(output.lower_low.pixels.size()));
    }
    if (argc >= 6) {
        const std::string product_prefix = argv[5];
        Image product_upper_low = makeImage(
            480, 60, format,
            readBytes(product_prefix + "-upper-low.bin", 480U * 60U * 4U));
        Image product_lower_low = makeImage(
            480, 60, format,
            readBytes(product_prefix + "-lower-low.bin", 480U * 60U * 4U));
        panostitchkit::SunGlareOptions core_options;
        core_options.low_level = false;
        core_options.use_ai = false;
        panostitchkit::SunGlarePass core(core_options);
        auto core_result = core.render(upper.view(),
                                       lower.view(),
                                       product_upper_low.view(),
                                       product_lower_low.view(),
                                       128,
                                       64);
        if (!core_result) {
            throw std::runtime_error(core_result.status().message);
        }
        std::cout << "product_low_core_upper="
                  << hash(core_result.value().upper.pixels) << '\n'
                  << "product_low_core_lower="
                  << hash(core_result.value().lower.pixels) << '\n'
                  << "product_low_core_gamma="
                  << hash(core_result.value().gamma.pixels) << '\n';
        const std::string core_prefix = product_prefix + "-cpu-core";
        std::ofstream(core_prefix + "-upper.bin", std::ios::binary)
            .write(reinterpret_cast<const char*>(
                       core_result.value().upper.pixels.data()),
                   static_cast<std::streamsize>(
                       core_result.value().upper.pixels.size()));
        std::ofstream(core_prefix + "-lower.bin", std::ios::binary)
            .write(reinterpret_cast<const char*>(
                       core_result.value().lower.pixels.data()),
                   static_cast<std::streamsize>(
                       core_result.value().lower.pixels.size()));
        std::ofstream(core_prefix + "-gamma.bin", std::ios::binary)
            .write(reinterpret_cast<const char*>(
                       core_result.value().gamma.pixels.data()),
                   static_cast<std::streamsize>(
                       core_result.value().gamma.pixels.size()));

        const auto gamma_cp = readBytes(
            product_prefix + "-stage-gammaCpTex.bin", 128U * 16U * 8U);
        const auto gamma_half_up =
            expandCapturedGamma(gamma_cp, UnormMode::half_up);
        const auto gamma_ties_even =
            expandCapturedGamma(gamma_cp, UnormMode::ties_even);
        const auto gamma_truncate =
            expandCapturedGamma(gamma_cp, UnormMode::truncate);
        std::cout << "captured_gamma_half_up=" << hash(gamma_half_up) << '\n'
                  << "captured_gamma_ties_even=" << hash(gamma_ties_even)
                  << '\n'
                  << "captured_gamma_truncate=" << hash(gamma_truncate)
                  << '\n';
        const std::array<std::pair<const char*,
                                   const std::vector<std::uint8_t>*>, 3>
            candidates{{
                {"half-up", &gamma_half_up},
                {"ties-even", &gamma_ties_even},
                {"truncate", &gamma_truncate},
            }};
        for (const auto& candidate : candidates) {
            std::ofstream(product_prefix + "-captured-gamma-" +
                              candidate.first + ".bin",
                          std::ios::binary)
                .write(reinterpret_cast<const char*>(candidate.second->data()),
                       static_cast<std::streamsize>(candidate.second->size()));
        }

        const auto gamma_stripe = readBytes(
            product_prefix + "-stage-gamma_low_stripe.bin",
            128U * 30U * 8U);
        const auto update_half_up = updateFromCapturedGamma(
            gamma_stripe, upper, lower, UnormMode::half_up);
        const auto update_ties_even = updateFromCapturedGamma(
            gamma_stripe, upper, lower, UnormMode::ties_even);
        const auto update_truncate = updateFromCapturedGamma(
            gamma_stripe, upper, lower, UnormMode::truncate);
        std::cout << "captured_update_half_up="
                  << hash(update_half_up.first) << '/' << hash(update_half_up.second)
                  << '\n'
                  << "captured_update_ties_even="
                  << hash(update_ties_even.first) << '/'
                  << hash(update_ties_even.second) << '\n'
                  << "captured_update_truncate="
                  << hash(update_truncate.first) << '/'
                  << hash(update_truncate.second) << '\n';
        const std::array<std::pair<
            const char*,
            const std::pair<std::vector<std::uint8_t>,
                            std::vector<std::uint8_t>>*>, 3>
            update_candidates{{
                {"half-up", &update_half_up},
                {"ties-even", &update_ties_even},
                {"truncate", &update_truncate},
            }};
        for (const auto& candidate : update_candidates) {
            std::ofstream(product_prefix + "-captured-update-" +
                              candidate.first + "-upper.bin",
                          std::ios::binary)
                .write(reinterpret_cast<const char*>(
                           candidate.second->first.data()),
                       static_cast<std::streamsize>(
                           candidate.second->first.size()));
            std::ofstream(product_prefix + "-captured-update-" +
                              candidate.first + "-lower.bin",
                          std::ios::binary)
                .write(reinterpret_cast<const char*>(
                           candidate.second->second.data()),
                       static_cast<std::streamsize>(
                           candidate.second->second.size()));
        }
    }
    return EXIT_SUCCESS;
    } catch (const std::exception& exception) {
        std::cerr << "错误: " << exception.what() << '\n';
        return EXIT_FAILURE;
    }
}
