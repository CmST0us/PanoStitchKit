// DJI Studio 1.1.45（26798）SunGlarePass 的 CPU 对照程序。
//
// 编译：
//   c++ -std=c++17 -O2 -Iinclude src/sun_glare.cpp \
//     tools/research_sun_glare_local.cpp \
//     -o /private/tmp/research_sun_glare_local
//
// 运行后会依次核对 RGBA8 正常档、BGRA8 正常档和 RGBA8 low-level
// 三个正式 GPU oracle 哈希。哈希不一致就明确失败，不使用容差替代字节对齐。

#include "panostitchkit/sun_glare.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using panostitchkit::Image;
using panostitchkit::PixelFormat;
using panostitchkit::SunGlareOptions;
using panostitchkit::SunGlarePass;

std::uint64_t fnv1a64(const std::vector<std::uint8_t>& bytes) {
    std::uint64_t hash = UINT64_C(14695981039346656037);
    for (const std::uint8_t value : bytes) {
        hash ^= value;
        hash *= UINT64_C(1099511628211);
    }
    return hash;
}

Image makePattern(std::size_t width,
                  std::size_t height,
                  PixelFormat format,
                  int variant) {
    auto allocated = Image::allocate(width, height, format);
    if (!allocated) {
        throw std::runtime_error(allocated.status().message);
    }
    Image image = std::move(allocated).value();
    for (std::size_t y = 0; y < height; ++y) {
        for (std::size_t x = 0; x < width; ++x) {
            const std::size_t offset = y * image.row_stride + x * 4;
            if (variant == 0) {
                image.pixels[offset] = static_cast<std::uint8_t>(
                    (17 * x + 3 * y + 19) & 255U);
                image.pixels[offset + 1] = static_cast<std::uint8_t>(
                    (5 * x + 11 * y + 47) & 255U);
                image.pixels[offset + 2] = static_cast<std::uint8_t>(
                    (13 * x + 7 * y + 83) & 255U);
                image.pixels[offset + 3] = static_cast<std::uint8_t>(
                    (9 * x + 15 * y + 131) & 255U);
            } else {
                image.pixels[offset] = static_cast<std::uint8_t>(
                    (23 * x + 7 * y + 211) & 255U);
                image.pixels[offset + 1] = static_cast<std::uint8_t>(
                    (3 * x + 17 * y + 157) & 255U);
                image.pixels[offset + 2] = static_cast<std::uint8_t>(
                    (19 * x + 5 * y + 101) & 255U);
                image.pixels[offset + 3] = static_cast<std::uint8_t>(
                    (15 * x + 9 * y + 29) & 255U);
            }
        }
    }
    return image;
}

void printSummary(const Image& image) {
    std::array<unsigned, 4> minimum = {255, 255, 255, 255};
    std::array<unsigned, 4> maximum = {0, 0, 0, 0};
    std::array<std::uint64_t, 4> sum = {};
    for (std::size_t index = 0; index < image.pixels.size(); index += 4) {
        for (std::size_t channel = 0; channel < 4; ++channel) {
            const unsigned value = image.pixels[index + channel];
            minimum[channel] = std::min(minimum[channel], value);
            maximum[channel] = std::max(maximum[channel], value);
            sum[channel] += value;
        }
    }
    const double pixels = static_cast<double>(image.width * image.height);
    for (std::size_t channel = 0; channel < 4; ++channel) {
        std::cout << "  物理通道" << channel << "：最小=" << minimum[channel]
                  << " 最大=" << maximum[channel] << " 均值="
                  << std::fixed << std::setprecision(9)
                  << static_cast<double>(sum[channel]) / pixels << '\n';
    }
}

void printAlphaRows(const Image& image) {
    std::cout << "  alpha 首列：";
    for (std::size_t y = 0; y < image.height; ++y) {
        std::cout << static_cast<unsigned>(
            image.pixels[y * image.row_stride + 3]);
        if (y + 1 != image.height) {
            std::cout << ',';
        }
    }
    std::cout << '\n';
}

bool runCase(const char* name,
             PixelFormat format,
             bool low_level,
             std::uint64_t expected_upper,
             std::uint64_t expected_lower,
             std::uint64_t expected_gamma) {
    Image upper = makePattern(512, 320, format, 0);
    Image lower = makePattern(512, 320, format, 1);
    Image upper_low = makePattern(128, 64, format, 0);
    Image lower_low = makePattern(128, 64, format, 1);
    SunGlareOptions options;
    options.low_level = low_level;
    SunGlarePass pass(options);
    auto rendered = pass.render(upper.view(),
                                lower.view(),
                                upper_low.view(),
                                lower_low.view(),
                                128,
                                64);
    if (!rendered) {
        std::cerr << name << "：执行失败：" << rendered.status().message
                  << '\n';
        return false;
    }
    const auto& output = rendered.value();
    const std::uint64_t actual_upper = fnv1a64(output.upper.pixels);
    const std::uint64_t actual_lower = fnv1a64(output.lower.pixels);
    const std::uint64_t actual_gamma = fnv1a64(output.gamma.pixels);
    const bool hash_matched = actual_upper == expected_upper &&
                              actual_lower == expected_lower &&
                              actual_gamma == expected_gamma;

    // DJI 只在首帧分配中间资源。参考实现用显式错误代替
    // 私有实现在改尺寸后继续访问旧纹理的不安全行为。
    const bool initialized_after_success = pass.initialized();
    auto changed_geometry = pass.render(upper.view(),
                                        lower.view(),
                                        upper_low.view(),
                                        lower_low.view(),
                                        128,
                                        68);
    const bool geometry_rejected =
        !changed_geometry &&
        changed_geometry.status().message.find("锁定首帧几何") !=
            std::string::npos;
    pass.reset();
    const bool reset_worked = !pass.initialized();
    const bool state_matched = initialized_after_success &&
                               geometry_rejected && reset_worked;
    const bool matched = hash_matched && state_matched;
    std::cout << "\n" << name << '\n'
              << "  U CPU/GPU：0x" << std::hex << std::setw(16)
              << std::setfill('0') << actual_upper << " / 0x"
              << std::setw(16) << expected_upper << '\n'
              << "  D CPU/GPU：0x" << std::setw(16) << actual_lower
              << " / 0x" << std::setw(16) << expected_lower << '\n'
              << "  G CPU/GPU：0x" << std::setw(16) << actual_gamma
              << " / 0x" << std::setw(16) << expected_gamma << std::dec
              << std::setfill(' ') << '\n'
              << "  字节对齐：" << (hash_matched ? "通过" : "失败") << '\n'
              << "  几何锁定/reset：" << (state_matched ? "通过" : "失败")
              << '\n';
    printSummary(output.gamma);
    if (!matched) {
        printAlphaRows(output.gamma);
    }
    return matched;
}

}  // namespace

int main() {
    try {
        bool success = true;
        success &= runCase("RGBA8 正常档",
                           PixelFormat::rgba8,
                           false,
                           UINT64_C(0x575e625549f24a13),
                           UINT64_C(0xb058fc920f157464),
                           UINT64_C(0x27fded53d4479f25));
        success &= runCase("BGRA8 正常档",
                           PixelFormat::bgra8,
                           false,
                           UINT64_C(0x7d5c8efcad45ea9c),
                           UINT64_C(0xe3658aed70377345),
                           UINT64_C(0x2a9032476c491105));
        success &= runCase("RGBA8 low-level",
                           PixelFormat::rgba8,
                           true,
                           UINT64_C(0x3b071d23624cc618),
                           UINT64_C(0xfa18f4bcee2468b9),
                           UINT64_C(0x8c9ac5f2a4cd1945));
        std::cout << "\n最终结论："
                  << (success ? "三个正式 oracle 均逐字节对齐"
                              : "至少一个 oracle 未逐字节对齐，不能声称 1:1")
                  << '\n';
        return success ? EXIT_SUCCESS : EXIT_FAILURE;
    } catch (const std::exception& exception) {
        std::cerr << "错误：" << exception.what() << '\n';
        return EXIT_FAILURE;
    }
}
