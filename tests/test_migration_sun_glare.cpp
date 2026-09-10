// 迁移等价性：host provider 的太阳眩光通道与旧实现逐位相同。
//
// 这条通道是 Apple GPU 的**逐位复刻**：half 写回按截断舍入、纹理单元的
// 线性权重是 8 位定点、UNorm 采样落在 8.4 定点网格。任何一处"改准一点"
// 都会让 CPU 与 GPU 给出不同的成片，而差异出现在有强光的那几帧上——
// 平时看不出来。
//
// 所以这里比较三张输出图像的全部字节，不设容差。
//
// 本文件在 P5 旧实现退出时一并删除。

#include <cstdint>
#include <iostream>
#include <random>
#include <vector>

#include "panostitchkit/sun_glare.hpp"
#include "pano/platforms/host/sun_glare.hpp"

namespace {

int failures = 0;
int rendersCompared = 0;

void note(const char* what) {
    std::cerr << what << " mismatch\n";
    ++failures;
}

using panostitchkit::ConstImageView;
using panostitchkit::PixelFormat;
namespace host = pano::platforms::host;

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

// 内容混合三类：随机噪声、水平渐变、以及一块饱和的高光区。高光区是这条
// 通道真正要处理的东西——没有它，求解器几乎不动，用例就只在验证"什么都
// 没做"。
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
    const std::size_t radius = std::max<std::size_t>(width / 12, 3);
    for (std::size_t y = 0; y < height; ++y) {
        for (std::size_t x = 0; x < width; ++x) {
            std::uint8_t* pixel = frame.pixels.data() + (y * width + x) * 4;
            const int gradient =
                static_cast<int>((x * 200) / std::max<std::size_t>(width, 1));
            for (unsigned channel = 0; channel < 3; ++channel) {
                int value = gradient + byte(random) / 4 +
                            static_cast<int>(seed * 7 + channel * 13);
                const std::size_t dx =
                    x > glareX ? x - glareX : glareX - x;
                const std::size_t dy =
                    y > glareY ? y - glareY : glareY - y;
                if (withGlare && dx * dx + dy * dy < radius * radius) {
                    value = 250 + static_cast<int>(channel);
                }
                pixel[channel] = static_cast<std::uint8_t>(
                    std::min(std::max(value, 0), 255));
            }
            // alpha 决定重叠区的有效行；上半有效、下半无效，跨过 128 阈值。
            pixel[3] = y * 2 < height * 3 / 2 ? std::uint8_t{255}
                                              : std::uint8_t{0};
        }
    }
    return frame;
}

bool samePixels(const panostitchkit::Image& a, const host::ImageBuffer& b) {
    return a.width == b.descriptor.width && a.height == b.descriptor.height &&
           a.pixels == b.pixels;
}

void compare(std::mt19937& random, std::size_t width, std::size_t height,
             std::size_t lowWidth, std::size_t lowHeight,
             std::size_t gammaWidth, std::size_t gammaHeight,
             PixelFormat format, bool useAi, bool lowLevel, bool withGlare,
             const char* label) {
    const Frame upper = makeFrame(random, width, height, format, withGlare, 1);
    const Frame lower = makeFrame(random, width, height, format, withGlare, 2);
    const Frame upperLow =
        makeFrame(random, lowWidth, lowHeight, format, withGlare, 3);
    const Frame lowerLow =
        makeFrame(random, lowWidth, lowHeight, format, withGlare, 4);

    panostitchkit::SunGlareOptions legacyOptions;
    legacyOptions.use_ai = useAi;
    legacyOptions.low_level = lowLevel;
    host::SunGlareOptions migratedOptions;
    migratedOptions.useAi = useAi;
    migratedOptions.lowLevel = lowLevel;

    auto legacy = panostitchkit::applySunGlare(
        upper.legacy(), lower.legacy(), upperLow.legacy(), lowerLow.legacy(),
        gammaWidth, gammaHeight, legacyOptions);
    auto migrated = host::applySunGlare(
        upper.migrated(), lower.migrated(), upperLow.migrated(),
        lowerLow.migrated(), gammaWidth, gammaHeight, migratedOptions);

    if (static_cast<bool>(legacy) != static_cast<bool>(migrated)) {
        note(label);
        return;
    }
    if (!legacy) return;
    const panostitchkit::SunGlareResult& a = legacy.value();
    const host::SunGlareResult b = std::move(migrated).value();
    if (!samePixels(a.upper, b.upper) || !samePixels(a.lower, b.lower) ||
        !samePixels(a.gamma, b.gamma)) {
        note(label);
        return;
    }
    // 输出与输入完全相同说明这一轮什么都没做，比较是恒真的。
    if (a.upper.pixels == upper.pixels && a.lower.pixels == lower.pixels) {
        note("sun glare made no change");
        return;
    }
    ++rendersCompared;
}

}  // namespace

int main() {
    std::mt19937 random(20260911U);

    // AI 路径的几何约束：U/D 高度至少 292，low 高度至少 30 且宽度不小于
    // gamma 宽度，gamma 宽度在 [128, 789]。
    compare(random, 512, 300, 512, 40, 256, 64, PixelFormat::rgba8, true,
            false, true, "ai rgba");
    compare(random, 512, 300, 512, 40, 256, 64, PixelFormat::bgra8, true,
            false, true, "ai bgra");
    compare(random, 800, 292, 800, 30, 789, 320, PixelFormat::rgba8, true,
            false, true, "ai widest gamma");

    // 非 AI 路径没有 292/30 的下限，但 gamma 宽度下限仍在。
    compare(random, 256, 128, 256, 64, 128, 64, PixelFormat::rgba8, false,
            false, true, "plain rgba");
    compare(random, 256, 128, 256, 64, 64, 32, PixelFormat::rgba8, false, true,
            true, "low level");

    // 没有高光的输入：求解器几乎不动，但结果仍必须逐位一致。
    compare(random, 512, 300, 512, 40, 256, 64, PixelFormat::rgba8, true,
            false, false, "ai without glare");

    // 双方都必须拒绝的几何。
    compare(random, 512, 200, 512, 40, 256, 64, PixelFormat::rgba8, true,
            false, true, "ai too short");
    compare(random, 256, 128, 256, 64, 32, 64, PixelFormat::rgba8, false,
            false, true, "gamma too narrow");

    // 几何锁定：同一个 pass 换尺寸必须被拒绝，reset 之后可以接受。
    {
        const Frame first = makeFrame(random, 256, 128, PixelFormat::rgba8,
                                      true, 5);
        const Frame low = makeFrame(random, 256, 64, PixelFormat::rgba8, true,
                                    6);
        const Frame wider = makeFrame(random, 320, 128, PixelFormat::rgba8,
                                      true, 7);
        const Frame widerLow = makeFrame(random, 320, 64, PixelFormat::rgba8,
                                         true, 8);
        host::SunGlareOptions options;
        options.useAi = false;
        host::SunGlarePass pass(options);
        if (!pass.render(first.migrated(), first.migrated(), low.migrated(),
                         low.migrated(), 128, 64)) {
            note("first render should succeed");
        }
        if (!pass.initialized()) note("pass should be initialized");
        if (pass.render(wider.migrated(), wider.migrated(),
                        widerLow.migrated(), widerLow.migrated(), 160, 64)) {
            note("geometry change should be rejected");
        }
        pass.reset();
        if (pass.initialized()) note("reset should clear initialization");
        if (!pass.render(wider.migrated(), wider.migrated(),
                         widerLow.migrated(), widerLow.migrated(), 160, 64)) {
            note("render after reset should succeed");
        }
    }

    if (rendersCompared == 0) {
        std::cerr << "no successful renders were compared\n";
        ++failures;
    }
    if (failures != 0) {
        std::cerr << failures << " comparison(s) failed\n";
        return 1;
    }
    std::cout << "sun glare migration equivalence ok\n";
    return 0;
}
