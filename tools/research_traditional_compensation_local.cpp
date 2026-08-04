// DJI Studio 1.1.45 traditional compensation C++ Host 的本地数值 oracle。
//
// 编译示例：
//   clang++ -std=c++17 -Wall -Wextra -Wpedantic -Werror -Iinclude \
//     tools/research_traditional_compensation_local.cpp \
//     src/traditional_compensation.cpp \
//     -o /private/tmp/research_traditional_compensation_local
//
// 参数：backend(0=dynamic,1=ordinary-ai) product width Hwide compensate
//       useLSC lowColorAdjust lowColorBlend frame cropTop cropBottom。

#include "panostitchkit/traditional_compensation.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

namespace {

using panostitchkit::DjiTraditionalCompensationBackend;
using panostitchkit::DjiTraditionalCompensationFrameOptions;
using panostitchkit::DjiTraditionalCompensationHost;
using panostitchkit::DjiTraditionalCompensationOptions;
using panostitchkit::Image;
using panostitchkit::PixelFormat;
using panostitchkit::Status;

constexpr const char* kFrameworks =
    "/Applications/DJI Studio.app/Contents/Frameworks";
constexpr const char* kDualRoot =
    "/Applications/DJI Studio.app/Contents/Frameworks/"
    "DualStitcher.framework/Versions/A";

[[noreturn]] void fail(const std::string& message) {
    throw std::runtime_error(message);
}

int parseInt(const char* text, const char* label, int minimum) {
    char* end = nullptr;
    const long value = std::strtol(text, &end, 10);
    if (end == text || *end != '\0' || value < minimum ||
        value > std::numeric_limits<std::int32_t>::max()) {
        fail(std::string("无效的 ") + label + ": " + text);
    }
    return static_cast<int>(value);
}

bool parseBool(const char* text) {
    return std::string(text) == "1" || std::string(text) == "true";
}

float parseRatio(const char* text, const char* label) {
    char* end = nullptr;
    const float value = std::strtof(text, &end);
    if (end == text || *end != '\0' || !std::isfinite(value) ||
        value < 1.0F) {
        fail(std::string("无效的 ") + label + ": " + text);
    }
    return value;
}

void requireStatus(Status status, const char* operation) {
    if (!status) {
        fail(std::string(operation) + ": " + status.message);
    }
}

std::uint64_t fnv1a64(const std::uint8_t* data, std::size_t size) {
    std::uint64_t hash = UINT64_C(14695981039346656037);
    for (std::size_t index = 0; index < size; ++index) {
        hash ^= data[index];
        hash *= UINT64_C(1099511628211);
    }
    return hash;
}

Image makeInput(std::size_t width,
                std::size_t height,
                bool lower,
                int frame) {
    auto allocated = Image::allocate(width, height, PixelFormat::bgra8);
    if (!allocated) fail(allocated.status().message);
    Image image = std::move(allocated).value();
    for (std::size_t y = 0; y < height; ++y) {
        for (std::size_t x = 0; x < width; ++x) {
            const std::size_t offset = y * image.row_stride + x * 4U;
            const std::size_t shifted_x = x + (lower ? 11U : 0U);
            int blue = 17 + static_cast<int>(
                (shifted_x * 13U + y * 7U +
                 static_cast<std::size_t>(frame) * 5U) %
                211U);
            int green = 23 + static_cast<int>(
                (shifted_x * 5U + y * 17U +
                 static_cast<std::size_t>(frame) * 11U) %
                199U);
            int red = 31 + static_cast<int>(
                (shifted_x * 19U + y * 3U +
                 static_cast<std::size_t>(frame) * 7U) %
                191U);
            if (lower) {
                blue = blue / 2 + 57;
                green = green / 3 + 83;
                red = red * 2 / 3 + 41;
            }
            image.pixels[offset] = static_cast<std::uint8_t>(blue);
            image.pixels[offset + 1U] = static_cast<std::uint8_t>(green);
            image.pixels[offset + 2U] = static_cast<std::uint8_t>(red);
            const bool valid = lower ? y >= height / 5U
                                     : y < height * 4U / 5U;
            image.pixels[offset + 3U] = valid ? 255U : 0U;
        }
    }
    return image;
}

DjiTraditionalCompensationOptions makeOptions(
    int backend,
    const std::string& product,
    std::size_t width,
    std::size_t height,
    bool low_adjust,
    bool low_blend,
    float crop_top,
    float crop_bottom) {
    DjiTraditionalCompensationOptions options;
    options.paths.dual_stitcher_library =
        std::string(kDualRoot) + "/DualStitcher";
    options.paths.openmcv_library =
        std::string(kFrameworks) + "/openmcv2.framework/openmcv2";
    options.paths.ml_fis_library =
        std::string(kFrameworks) + "/ml_fis.framework/ml_fis";
    options.paths.mnn_library =
        std::string(kFrameworks) + "/libMNN.3.1.2.dylib";
    options.paths.dinfer_library =
        std::string(kFrameworks) + "/libdInfer.dylib";
    options.paths.default_metallib =
        std::string(kDualRoot) + "/Resources/default.metallib";
    options.paths.model_root =
        std::string(kDualRoot) +
        "/Resources/Stitcher-Mac.bundle/case_00/ai_stitcher_model";
    options.backend = backend == 0
        ? DjiTraditionalCompensationBackend::dynamic_flow
        : DjiTraditionalCompensationBackend::ai_flow;
    options.product_version = product;
    options.seam_width = width;
    options.seam_height = height;
    options.pixel_format = PixelFormat::bgra8;
    options.crop_ratio_top = crop_top;
    options.crop_ratio_bottom = crop_bottom;
    options.low_level_color_adjust = low_adjust;
    options.low_level_color_blend = low_blend;
    return options;
}

}  // 匿名命名空间

int main(int argc, char** argv) {
    try {
        const int backend = argc > 1 ? parseInt(argv[1], "backend", 0) : 0;
        if (backend != 0 && backend != 1) fail("backend 只允许 0 或 1");
        const std::string product = argc > 2 ? argv[2] : "10.1.0";
        const int width = argc > 3 ? parseInt(argv[3], "width", 1) : 960;
        const int height = argc > 4 ? parseInt(argv[4], "Hwide", 1) : 96;
        const bool compensate = argc > 5 && parseBool(argv[5]);
        const bool use_lsc = argc > 6 && parseBool(argv[6]);
        const bool low_adjust = argc > 7 && parseBool(argv[7]);
        const bool low_blend = argc > 8 && parseBool(argv[8]);
        const int frame = argc > 9 ? parseInt(argv[9], "frame", 0) : 0;
        const float crop_top =
            argc > 10 ? parseRatio(argv[10], "cropTop") : 1.0F;
        const float crop_bottom =
            argc > 11 ? parseRatio(argv[11], "cropBottom") : crop_top;
        DjiTraditionalCompensationOptions options = makeOptions(
            backend,
            product,
            static_cast<std::size_t>(width),
            static_cast<std::size_t>(height),
            low_adjust,
            low_blend,
            crop_top,
            crop_bottom);
        requireStatus(
            panostitchkit::validateDjiTraditionalCompensation1145Resources(
                options),
            "资源校验失败");

        DjiTraditionalCompensationHost host;
        requireStatus(host.initialize(options), "Host 初始化失败");
        const Image upper = makeInput(options.seam_width,
                                      options.seam_height,
                                      false,
                                      frame);
        const Image lower = makeInput(options.seam_width,
                                      options.seam_height,
                                      true,
                                      frame);
        DjiTraditionalCompensationFrameOptions frame_options;
        frame_options.compensate = compensate;
        frame_options.use_lsc = use_lsc;
        auto stitched = host.stitch(upper.view(), lower.view(), frame_options);
        if (!stitched) fail("Host 拼接失败: " + stitched.status().message);
        const auto& result = stitched.value();

        if (host.seamHeight() != host.seamHeightWide() ||
            host.coreSeamHeight() != result.core_seam_height ||
            host.outputSeamHeight() != result.output_seam_height ||
            result.blended.height != result.output_seam_height ||
            host.cropRatioTop() != crop_top ||
            host.cropRatioBottom() != crop_bottom) {
            fail("Host 几何 getter 与本帧结果不一致");
        }

        std::cout << "backend=" << backend << " product=" << product
                  << " input=" << width << 'x' << height
                  << " core=" << result.core_seam_height
                  << " output=" << result.blended.width << 'x'
                  << result.blended.height
                  << " crop=" << crop_top << '/' << crop_bottom
                  << " compensate=" << compensate
                  << " use_lsc=" << use_lsc
                  << " low_adjust=" << low_adjust
                  << " low_blend=" << low_blend
                  << " used_nn_color=" << result.used_nn_color_adjustment
                  << " used_compensator=" << result.used_product_compensator
                  << " status=0x" << std::hex << result.stitch_status
                  << " fnv1a64=0x" << std::setw(16) << std::setfill('0')
                  << fnv1a64(result.blended.pixels.data(),
                             result.blended.pixels.size())
                  << std::dec << std::setfill(' ') << '\n';
        return EXIT_SUCCESS;
    } catch (const std::exception& error) {
        std::cerr << "research_traditional_compensation_local: "
                  << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
