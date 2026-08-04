// PanoStitchKit HighPrecision Host 的独立回归工具。
//
// 编译时直接链接 src/high_precision.cpp，不依赖项目构建文件。所有产品路径
// 必须从命令行显式传入；默认执行两帧，以验证首帧标志只在 StepB 成功后清除。

#include "panostitchkit/high_precision.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct Options {
    panostitchkit::DjiHighPrecisionOptions host;
    int frames = 2;
};

[[noreturn]] void fail(const std::string& message) {
    throw std::runtime_error(message);
}

int parsePositive(const char* text, const char* name) {
    char* end = nullptr;
    const long value = std::strtol(text, &end, 10);
    if (end == text || *end != '\0' || value <= 0 ||
        value > std::numeric_limits<int>::max()) {
        fail(std::string("无效的 ") + name + ": " + text);
    }
    return static_cast<int>(value);
}

Options parseOptions(int argc, char** argv) {
    Options options;
    for (int index = 1; index < argc;) {
        const std::string argument = argv[index++];
        auto next = [&](const char* name) -> const char* {
            if (index >= argc) {
                fail(std::string(name) + " 缺少参数");
            }
            return argv[index++];
        };
        if (argument == "--library") {
            options.host.paths.ml_fis_library = next("--library");
        } else if (argument == "--dependency") {
            options.host.paths.inference_dependency_library =
                next("--dependency");
        } else if (argument == "--model-root") {
            options.host.paths.model_root = next("--model-root");
        } else if (argument == "--config-root") {
            options.host.paths.config_root = next("--config-root");
        } else if (argument == "--log-root") {
            options.host.paths.log_root = next("--log-root");
        } else if (argument == "--width") {
            options.host.seam_width = static_cast<std::size_t>(
                parsePositive(next("--width"), "width"));
        } else if (argument == "--height") {
            options.host.seam_height = static_cast<std::size_t>(
                parsePositive(next("--height"), "height"));
        } else if (argument == "--frames") {
            options.frames = parsePositive(next("--frames"), "frames");
        } else {
            fail("未知参数: " + argument);
        }
    }
    if (options.host.paths.ml_fis_library.empty() ||
        options.host.paths.inference_dependency_library.empty() ||
        options.host.paths.model_root.empty() ||
        options.host.paths.config_root.empty() ||
        options.host.paths.log_root.empty() ||
        options.host.seam_width == 0 || options.host.seam_height == 0) {
        fail("必须显式提供全部五条路径以及 --width/--height");
    }
    return options;
}

struct PaddedBgraImage {
    std::size_t width = 0;
    std::size_t height = 0;
    std::size_t row_stride = 0;
    std::vector<std::uint8_t> pixels;

    panostitchkit::DjiHighPrecisionBgraView view() const noexcept {
        return {pixels.data(), width, height, row_stride};
    }
};

PaddedBgraImage makeInput(std::size_t width,
                          std::size_t height,
                          bool second) {
    PaddedBgraImage image;
    image.width = width;
    image.height = height;
    image.row_stride = width * 4U + 16U;
    image.pixels.assign(image.row_stride * height, 0xa5);
    for (std::size_t y = 0; y < height; ++y) {
        for (std::size_t x = 0; x < width; ++x) {
            const std::size_t sx = second ? (x + 7) % width : x;
            const std::size_t sy = second ? (y + 3) % height : y;
            const int checker = static_cast<int>(((sx / 17) ^ (sy / 13)) & 1U);
            const std::size_t offset = y * image.row_stride + x * 4U;
            image.pixels[offset + 0] = static_cast<std::uint8_t>(
                (sx * 5 + sy * 3 + checker * 71 + (second ? 11 : 0)) & 255U);
            image.pixels[offset + 1] = static_cast<std::uint8_t>(
                (sx * 2 + sy * 7 + checker * 43 + (second ? 19 : 0)) & 255U);
            image.pixels[offset + 2] = static_cast<std::uint8_t>(
                (sx * 11 + sy + checker * 29 + (second ? 23 : 0)) & 255U);
            image.pixels[offset + 3] = 255;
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

std::uint64_t expectedFirstFrameHash(std::size_t width) {
    switch (width) {
        case 3840:
            return UINT64_C(0x465559de6ef7ab1f);
        case 6000:
            return UINT64_C(0x0b23eb225da1bade);
        case 7680:
            return UINT64_C(0x93007f89f8acfb52);
        default:
            fail("没有该尺寸的 Objective-C 产品 oracle 基准");
    }
}

}  // 匿名命名空间

int main(int argc, char** argv) {
    try {
        const Options options = parseOptions(argc, argv);
        panostitchkit::DjiHighPrecisionHost host;
        const panostitchkit::Status init = host.initialize(options.host);
        std::cout << "initialize=" << static_cast<int>(init.code)
                  << " state=" << static_cast<int>(host.state())
                  << " first_frame=" << host.firstFrame()
                  << " frame_count=" << host.frameCount() << '\n';
        if (!init) {
            fail(init.message);
        }
        if (host.state() != panostitchkit::DjiHighPrecisionState::ready ||
            !host.firstFrame() || host.frameCount() != 0) {
            fail("初始化后的状态或首帧标志不符合产品契约");
        }

        const PaddedBgraImage first = makeInput(
            options.host.seam_width, options.host.seam_height, false);
        const PaddedBgraImage second = makeInput(
            options.host.seam_width, options.host.seam_height, true);
        for (int frame = 0; frame < options.frames; ++frame) {
            const bool before = host.firstFrame();
            auto output = host.stitch(first.view(), second.view());
            if (!output) {
                fail(output.status().message);
            }
            const auto& image = output.value();
            const std::uint64_t hash = fnv1a64(image.pixels);
            std::cout << "frame=" << frame
                      << " first_before=" << before
                      << " first_after=" << host.firstFrame()
                      << " frame_count=" << host.frameCount()
                      << " state=" << static_cast<int>(host.state())
                      << " output=" << image.width << 'x' << image.height
                      << " stride=" << image.row_stride
                      << " fnv1a64=0x" << std::hex << std::setw(16)
                      << std::setfill('0') << hash
                      << std::dec << std::setfill(' ') << '\n';
            // 第一帧必须与经过 DualStitcher/Metal 的产品 oracle 完全一致；
            // 这同时验证了 padded 输入逐行压紧和 C ABI 输出布局。
            if (frame == 0 &&
                hash != expectedFirstFrameHash(options.host.seam_width)) {
                fail("正式 Host 第一帧与 Objective-C 产品 oracle 哈希不一致");
            }
            if (host.firstFrame() ||
                host.frameCount() != static_cast<std::uint64_t>(frame + 1) ||
                host.state() != panostitchkit::DjiHighPrecisionState::ready) {
                fail("成功帧之后的状态机不符合产品契约");
            }
        }

        host.reset();
        std::cout << "after_reset_state=" << static_cast<int>(host.state())
                  << " first_frame=" << host.firstFrame()
                  << " frame_count=" << host.frameCount() << '\n';
        return EXIT_SUCCESS;
    } catch (const std::exception& error) {
        std::cerr << "错误: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
