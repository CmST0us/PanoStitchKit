// 迁移等价性：多频段/线性融合与 NN 颜色增益与旧实现逐位相同。
//
// 融合决定两路在重叠区怎么合成一路。它错了不会崩溃，会在接缝处留下一条
// 亮度或色调的带——而两边的像素各自看起来都正常。所以这里比较整幅输出的
// 全部字节。
//
// NN 颜色增益还带一个嵌入模型：它的输出是加法增益场，随后参与融合，
// 因此两步接起来比。
//
// 本文件在 P5 旧实现退出时一并删除。

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

#include "panostitchkit/multiband.hpp"
#include "panostitchkit/stitcher.hpp"
#include "pano/recipes/studio1211/multiband.hpp"

namespace {

int failures = 0;
int comparisons = 0;
int changedOutputs = 0;

void note(const char* what) {
    std::cerr << what << " mismatch\n";
    ++failures;
}

namespace recipe = pano::recipes::studio1211;
namespace host = pano::platforms::host;
using panostitchkit::ConstImageView;
using panostitchkit::PixelFormat;

bool sameBits(float a, float b) {
    std::uint32_t left = 0;
    std::uint32_t right = 0;
    std::memcpy(&left, &a, sizeof(left));
    std::memcpy(&right, &b, sizeof(right));
    return left == right;
}

struct Frame {
    std::vector<std::uint8_t> pixels;
    std::size_t width = 0;
    std::size_t height = 0;
    PixelFormat format = PixelFormat::rgba8;

    ConstImageView legacy() const {
        return ConstImageView{pixels.data(), width, height, width * 4, format};
    }
    host::ImageSpan migrated() const {
        pano::ImageDescriptor descriptor;
        descriptor.width = static_cast<std::uint32_t>(width);
        descriptor.height = static_cast<std::uint32_t>(height);
        descriptor.sample = pano::SampleType::unorm8;
        descriptor.channels = format == PixelFormat::bgra8
                                  ? pano::ChannelOrder::bgra
                                  : pano::ChannelOrder::rgba;
        descriptor.hasAlpha = true;
        return host::ImageSpan{pixels.data(), width * 4, descriptor};
    }
};

// 两路要有可测的色差，否则融合出来和输入一样，逐位比较退化成恒真。
Frame makeFrame(std::mt19937& random, std::size_t width, std::size_t height,
                PixelFormat format, int bias, unsigned seed) {
    Frame frame;
    frame.width = width;
    frame.height = height;
    frame.format = format;
    frame.pixels.resize(width * height * 4);
    std::uniform_int_distribution<int> noise(-10, 10);
    for (std::size_t y = 0; y < height; ++y) {
        for (std::size_t x = 0; x < width; ++x) {
            std::uint8_t* pixel = frame.pixels.data() + (y * width + x) * 4;
            const int gradient =
                static_cast<int>((x * 120) / std::max<std::size_t>(width, 1));
            for (unsigned channel = 0; channel < 3; ++channel) {
                const int value = 50 + gradient + bias + noise(random) +
                                  static_cast<int>(channel * 12 + seed * 5);
                pixel[channel] = static_cast<std::uint8_t>(
                    std::min(std::max(value, 0), 255));
            }
            pixel[3] = 255;
        }
    }
    return frame;
}

void compareWeights(std::mt19937& random) {
    std::uniform_int_distribution<std::int32_t> row(0, 1919);
    for (unsigned trial = 0; trial < 400; ++trial) {
        const std::int32_t last = row(random);
        const std::int32_t first = row(random);
        const std::int32_t seam = row(random);
        const std::size_t height = 1920;
        const std::size_t at = static_cast<std::size_t>(row(random));
        if (!sameBits(panostitchkit::djiNovelLinearMasterWeight(last, first,
                                                                height, at),
                      recipe::novelLinearMasterWeight(last, first, height,
                                                      at)) ||
            !sameBits(panostitchkit::djiSeamLinearMasterWeight(
                          last, first, seam, height, at),
                      recipe::seamLinearMasterWeight(last, first, seam, height,
                                                     at))) {
            note("linear master weights");
            return;
        }
    }
    ++comparisons;
}

void compareBlends(std::mt19937& random, std::size_t width,
                   std::size_t height, PixelFormat format) {
    const Frame upper = makeFrame(random, width, height, format, 0, 1);
    const Frame lower = makeFrame(random, width, height, format, 45, 2);
    std::vector<std::int32_t> last(width);
    std::vector<std::int32_t> first(width);
    std::vector<std::int32_t> seam(width);
    for (std::size_t x = 0; x < width; ++x) {
        last[x] = static_cast<std::int32_t>(height * 3 / 4);
        first[x] = static_cast<std::int32_t>(height / 4);
        seam[x] = static_cast<std::int32_t>(height / 2);
    }

    {
        panostitchkit::DjiMultiBandOptions legacyOptions;
        recipe::MultiBandOptions options;
        auto legacy = panostitchkit::blendDjiMultiBandLowHigh(
            upper.legacy(), lower.legacy(), last, first, legacyOptions);
        auto migrated = recipe::blendMultiBandLowHigh(
            upper.migrated(), lower.migrated(), last, first, options);
        if (!legacy || !migrated) {
            note("blendMultiBandLowHigh status");
            return;
        }
        const auto a = std::move(legacy).value();
        const auto b = std::move(migrated).value();
        if (a.pixels != b.pixels) {
            note("blendMultiBandLowHigh");
            return;
        }
        if (a.pixels != upper.pixels) ++changedOutputs;
        ++comparisons;
    }

    // NN 颜色：模型推理 + 增益扩散 + 融合，三条路径各走一遍。
    struct Route {
        const char* label;
        int kind;
        panostitchkit::DjiNnColorBlendPath legacyPath;
        recipe::NnColorBlendPath path;
    };
    const Route routes[] = {
        {"nn multiband", 0, panostitchkit::DjiNnColorBlendPath::multiband,
         recipe::NnColorBlendPath::multiband},
        {"nn novel linear", 1,
         panostitchkit::DjiNnColorBlendPath::novel_linear,
         recipe::NnColorBlendPath::novelLinear},
        {"nn seam linear", 2, panostitchkit::DjiNnColorBlendPath::seam_linear,
         recipe::NnColorBlendPath::seamLinear}};
    for (const Route& route : routes) {
        auto legacyColorResult = panostitchkit::makeDjiNnColorBlendOptions(
            height, route.legacyPath);
        auto colorResult = recipe::makeNnColorBlendOptions(height, route.path);
        if (static_cast<bool>(legacyColorResult) !=
            static_cast<bool>(colorResult)) {
            note("makeNnColorBlendOptions status");
            return;
        }
        if (!legacyColorResult) continue;
        const auto legacyColor = std::move(legacyColorResult).value();
        const auto color = std::move(colorResult).value();
        auto legacy =
            route.kind == 0
                ? panostitchkit::blendDjiNnColorMultiBand(
                      upper.legacy(), lower.legacy(), last, first, legacyColor,
                      2)
            : route.kind == 1
                ? panostitchkit::blendDjiNnColorNovelLinear(
                      upper.legacy(), lower.legacy(), last, first, legacyColor)
                : panostitchkit::blendDjiNnColorSeamLinear(
                      upper.legacy(), lower.legacy(), last, first, seam,
                      legacyColor);
        auto migrated =
            route.kind == 0
                ? recipe::blendNnColorMultiBand(upper.migrated(),
                                                lower.migrated(), last, first,
                                                color, 2)
            : route.kind == 1
                ? recipe::blendNnColorNovelLinear(upper.migrated(),
                                                  lower.migrated(), last,
                                                  first, color)
                : recipe::blendNnColorSeamLinear(upper.migrated(),
                                                 lower.migrated(), last, first,
                                                 seam, color);
        if (static_cast<bool>(legacy) != static_cast<bool>(migrated)) {
            note(route.label);
            return;
        }
        if (!legacy) continue;
        const auto a = std::move(legacy).value();
        const auto b = std::move(migrated).value();
        if (a.image.pixels != b.image.pixels) {
            note(route.label);
            return;
        }
        if (a.image.pixels != upper.pixels) ++changedOutputs;
        ++comparisons;
    }
}

}  // namespace

int main() {
    std::mt19937 random(20260911U);
    compareWeights(random);
    compareBlends(random, 256, 128, PixelFormat::rgba8);
    compareBlends(random, 192, 96, PixelFormat::bgra8);

    if (comparisons == 0) {
        std::cerr << "no comparisons ran\n";
        ++failures;
    }
    // 融合输出若与输入完全相同，逐位比较是恒真的。
    if (changedOutputs == 0) {
        std::cerr << "no blend ever changed the image\n";
        ++failures;
    }
    if (failures != 0) {
        std::cerr << failures << " comparison(s) failed\n";
        return 1;
    }
    std::cout << "multiband migration equivalence ok (" << comparisons
              << " groups)\n";
    return 0;
}
