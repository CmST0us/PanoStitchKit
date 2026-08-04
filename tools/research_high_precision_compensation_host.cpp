// HighPrecision 完整 DualStitcher Host 的独立研究工具。
//
// 编译：
//   c++ -std=c++17 -Iinclude \
//     tools/research_high_precision_compensation_host.cpp \
//     src/high_precision.cpp src/high_precision_compensation.cpp \
//     -o /private/tmp/research_high_precision_compensation_host
//
// 默认路径固定为 DJI Studio 1.1.45 的标准安装位置。正式库本身不会使用这些
// 默认值；它始终要求调用方显式提供并通过指纹校验。

#include "panostitchkit/high_precision_compensation.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr const char* kFrameworks =
    "/Applications/DJI Studio.app/Contents/Frameworks";

struct Options {
    bool compensate = false;
    bool use_lsc = false;
    bool biased = false;
    bool validate_only = false;
};

[[noreturn]] void fail(const std::string& message) {
    throw std::runtime_error(message);
}

Options parseOptions(int argc, char** argv) {
    Options options;
    for (int index = 1; index < argc; ++index) {
        const std::string argument = argv[index];
        if (argument == "--compensate") {
            options.compensate = true;
        } else if (argument == "--use-lsc") {
            options.use_lsc = true;
        } else if (argument == "--biased") {
            options.biased = true;
        } else if (argument == "--validate-only") {
            options.validate_only = true;
        } else {
            fail("未知参数: " + argument);
        }
    }
    return options;
}

panostitchkit::DjiHighPrecisionCompensationOptions makeHostOptions() {
    panostitchkit::DjiHighPrecisionCompensationOptions options;
    options.paths.backend.ml_fis_library =
        std::string(kFrameworks) + "/ml_fis.framework/ml_fis";
    options.paths.backend.inference_dependency_library =
        std::string(kFrameworks) + "/libdInfer.dylib";
    options.paths.backend.model_root =
        std::string(kFrameworks) + "/ml_fis.framework/Resources/model";
    options.paths.backend.config_root =
        std::string(kFrameworks) + "/ml_fis.framework/Resources/cfg";
    options.paths.backend.log_root =
        "/private/tmp/dji-high-precision-compensation-host-log";
    options.paths.dual_stitcher_library =
        std::string(kFrameworks) +
        "/DualStitcher.framework/Versions/A/DualStitcher";
    options.paths.openmcv_library =
        std::string(kFrameworks) + "/openmcv2.framework/openmcv2";
    options.paths.mnn_library =
        std::string(kFrameworks) + "/libMNN.3.1.2.dylib";
    options.paths.default_metallib =
        std::string(kFrameworks) +
        "/DualStitcher.framework/Versions/A/Resources/default.metallib";
    options.seam_width = 3840U;
    options.seam_height = 384U;
    options.product = "53.0.0";
    return options;
}

struct PaddedImage {
    std::size_t width = 0U;
    std::size_t height = 0U;
    std::size_t row_stride = 0U;
    std::vector<std::uint8_t> pixels;

    panostitchkit::DjiHighPrecisionBgraView view() const noexcept {
        return {pixels.data(), width, height, row_stride};
    }
};

PaddedImage makeInput(std::size_t width,
                      std::size_t height,
                      bool second,
                      bool biased) {
    PaddedImage image;
    image.width = width;
    image.height = height;
    image.row_stride = width * 4U + 16U;
    image.pixels.assign(image.row_stride * height, 0xa5U);
    for (std::size_t y = 0; y < height; ++y) {
        for (std::size_t x = 0; x < width; ++x) {
            const std::size_t sx = second ? (x + 7U) % width : x;
            const std::size_t sy = second ? (y + 3U) % height : y;
            const std::size_t offset = y * image.row_stride + x * 4U;
            const std::uint32_t checker = ((sx / 17U) ^ (sy / 13U)) & 1U;
            std::uint32_t blue =
                (sx * 5U + sy * 3U + checker * 71U) & 255U;
            std::uint32_t green =
                (sx * 2U + sy * 7U + checker * 43U) & 255U;
            std::uint32_t red =
                (sx * 11U + sy + checker * 29U) & 255U;
            if (second) {
                if (biased) {
                    blue = blue / 2U + 37U;
                    green = green / 3U + 59U;
                    red = red / 2U + 71U;
                } else {
                    blue = (blue + 11U) & 255U;
                    green = (green + 19U) & 255U;
                    red = (red + 23U) & 255U;
                }
            }
            image.pixels[offset] = static_cast<std::uint8_t>(blue);
            image.pixels[offset + 1U] = static_cast<std::uint8_t>(green);
            image.pixels[offset + 2U] = static_cast<std::uint8_t>(red);
            image.pixels[offset + 3U] = 255U;
        }
    }
    return image;
}

std::uint64_t fnv1a64(const std::vector<std::uint8_t>& bytes) {
    std::uint64_t hash = UINT64_C(14695981039346656037);
    for (const std::uint8_t value : bytes) {
        hash ^= value;
        hash *= UINT64_C(1099511628211);
    }
    return hash;
}

}  // 匿名命名空间

int main(int argc, char** argv) {
    try {
        const Options options = parseOptions(argc, argv);
        const auto host_options = makeHostOptions();
        const panostitchkit::Status validation =
            panostitchkit::validateDjiHighPrecisionCompensation1145Resources(
                host_options);
        std::cout << "validation=" << static_cast<int>(validation.code)
                  << " message=" << validation.message << '\n';
        if (!validation) {
            return EXIT_FAILURE;
        }
        if (options.validate_only) {
            return EXIT_SUCCESS;
        }

        panostitchkit::DjiHighPrecisionCompensationHost host;
        const panostitchkit::Status initialized = host.initialize(host_options);
        std::cout << "initialize=" << static_cast<int>(initialized.code)
                  << " state=" << static_cast<int>(host.state())
                  << " stitch_status=0x" << std::hex << host.stitchStatus()
                  << std::dec << '\n';
        if (!initialized) {
            fail(initialized.message);
        }
        const PaddedImage first = makeInput(
            host_options.seam_width,
            host_options.seam_height,
            false,
            options.biased);
        const PaddedImage second = makeInput(
            host_options.seam_width,
            host_options.seam_height,
            true,
            options.biased);
        auto stitched = host.stitch(
            first.view(),
            second.view(),
            options.compensate,
            options.use_lsc);
        if (!stitched) {
            fail(stitched.status().message);
        }
        const auto& result = stitched.value();
        std::cout << "compensate=" << result.compensated
                  << " use_lsc=" << result.used_lsc
                  << " frame_count=" << host.frameCount()
                  << " stitch_status=0x" << std::hex << result.stitch_status
                  << " fnv1a64=0x" << std::setw(16) << std::setfill('0')
                  << fnv1a64(result.blended.pixels) << std::dec << '\n';
        return EXIT_SUCCESS;
    } catch (const std::exception& error) {
        std::cerr << "错误: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
