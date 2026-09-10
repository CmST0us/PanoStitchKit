// 迁移等价性：传统 AB 路径的去眩光与旧实现逐位相同。
//
// 它与 host provider 里那条**不是**同一条：那条是 GPU SunGlarePass 的逐位
// 复刻，这条是 AB 路径自己的简化版本。两者的判据、作用范围与参数都不同。
//
// 通道对象跨帧复用几何，所以连续跑多帧。
//
// 本文件在 P5 旧实现退出时一并删除。

#include <cstdint>
#include <iostream>
#include <random>
#include <vector>

#include "panostitchkit/pis_flow_ab_sun_glare.hpp"
#include "pano/recipes/studio1211/ab_sun_glare.hpp"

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

// 带一块饱和高光——这条通道要处理的正是它。没有高光时求解器几乎不动，
// 逐位比较会退化成恒真。
Frame makeFrame(std::mt19937& random, std::size_t width, std::size_t height,
                PixelFormat format, bool withGlare, unsigned seed) {
    Frame frame;
    frame.width = width;
    frame.height = height;
    frame.format = format;
    frame.pixels.resize(width * height * 4);
    std::uniform_int_distribution<int> byte(0, 255);
    const std::size_t glareX = width / 3;
    const std::size_t glareY = height / 2;
    const std::size_t radius = std::max<std::size_t>(width / 10, 3);
    for (std::size_t y = 0; y < height; ++y) {
        for (std::size_t x = 0; x < width; ++x) {
            std::uint8_t* pixel = frame.pixels.data() + (y * width + x) * 4;
            for (unsigned channel = 0; channel < 3; ++channel) {
                int value = 45 + static_cast<int>((x * 150) /
                                                  std::max<std::size_t>(width, 1)) +
                            byte(random) / 5 + static_cast<int>(seed * 7);
                const std::size_t dx = x > glareX ? x - glareX : glareX - x;
                const std::size_t dy = y > glareY ? y - glareY : glareY - y;
                if (withGlare && dx * dx + dy * dy < radius * radius) {
                    value = 252;
                }
                pixel[channel] = static_cast<std::uint8_t>(
                    std::min(std::max(value, 0), 255));
            }
            pixel[3] = 255;
        }
    }
    return frame;
}

void compare(std::mt19937& random, std::size_t width, std::size_t height,
             PixelFormat format, bool enableSunGlare, bool withGlare,
             unsigned frames, const char* label) {
    panostitchkit::DjiPisFlowAbSunGlareOptions legacyOptions;
    recipe::AbSunGlareOptions options;
    legacyOptions.enable_sun_glare = enableSunGlare;
    options.enable_sun_glare = enableSunGlare;

    panostitchkit::DjiPisFlowAbSunGlare legacyPass(legacyOptions);
    recipe::AbSunGlare pass(options);

    for (unsigned frame = 0; frame < frames; ++frame) {
        const Frame upper =
            makeFrame(random, width, height, format, withGlare, frame);
        const Frame lower =
            makeFrame(random, width, height, format, withGlare, frame + 1);
        const Frame gamma =
            makeFrame(random, 256, 64, format, false, frame);
        const ConstImageView legacyGamma = gamma.legacy();
        const host::ImageSpan migratedGamma = gamma.migrated();

        auto legacy = legacyPass.process(upper.legacy(), lower.legacy(),
                                         &legacyGamma);
        auto migrated = pass.process(upper.migrated(), lower.migrated(),
                                     &migratedGamma);
        if (static_cast<bool>(legacy) != static_cast<bool>(migrated)) {
            note(label);
            return;
        }
        if (!legacy) return;
        const auto a = std::move(legacy).value();
        const auto b = std::move(migrated).value();
        if (a.upper.pixels != b.upper.pixels ||
            a.lower.pixels != b.lower.pixels ||
            a.gamma.has_value() != b.gamma.has_value() ||
            a.rendered != b.rendered) {
            note(label);
            return;
        }
        if (a.gamma.has_value() && a.gamma->pixels != b.gamma->pixels) {
            note(label);
            return;
        }
        // 两张私有 low 纹理即使在禁用时也会刷新——不比它们就漏掉了这条。
        if (a.upper_low.pixels != b.upper_low.pixels ||
            a.lower_low.pixels != b.lower_low.pixels) {
            note(label);
            return;
        }
        if (a.rendered) ++changedOutputs;
        ++comparisons;
    }

    legacyPass.reset();
    pass.reset();
}

}  // namespace

int main() {
    std::mt19937 random(20260911U);
    // AI 分支要求 U/D 高度至少 292、gamma 宽度至少 128：几何不满足时通道
    // 会走"只刷新 low 纹理"的分支，rendered 为假。两种都要覆盖。
    compare(random, 512, 300, PixelFormat::rgba8, true, true, 3, "rgba glare");
    compare(random, 512, 300, PixelFormat::bgra8, true, true, 2, "bgra glare");
    compare(random, 512, 300, PixelFormat::rgba8, false, true, 2, "disabled");
    compare(random, 512, 300, PixelFormat::rgba8, true, false, 2,
            "no glare present");
    compare(random, 256, 128, PixelFormat::rgba8, true, true, 2,
            "geometry below the AI branch");

    if (comparisons == 0) {
        std::cerr << "no comparisons ran\n";
        ++failures;
    }
    if (changedOutputs == 0) {
        std::cerr << "the sun glare branch never actually ran\n";
        ++failures;
    }
    if (failures != 0) {
        std::cerr << failures << " comparison(s) failed\n";
        return 1;
    }
    std::cout << "ab sun glare migration equivalence ok (" << comparisons
              << " frames)\n";
    return 0;
}
