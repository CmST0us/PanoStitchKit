// 融合权重的契约测试。
//
// 这些性质决定接缝两侧如何过渡。它们看起来只是几条曲线，但夹取顺序和区间
// 修复的分支会改变最低位，而最低位在长序列上累积成可见的接缝亮度跳变。

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>

#include "pano/recipes/studio1211/multiband_weights.hpp"
#include "pano/recipes/studio1211/multiband.hpp"

namespace {

int failures = 0;

#define CHECK(condition)                                                     \
    do {                                                                     \
        if (!(condition)) {                                                  \
            std::cerr << __FILE__ << ':' << __LINE__                         \
                      << ": CHECK failed: " #condition << '\n';             \
            ++failures;                                                      \
        }                                                                    \
    } while (false)

using namespace pano::recipes::studio1211;

void testDegenerateHeightYieldsNeutralWeights() {
    // 高度为零不是"用默认值继续"，而是没有可算的东西。
    const MultiBandWeights zero = multiBandLowHighWeights(100, 50, 0, 0);
    CHECK(zero.lowImageR == 0.0F);
    CHECK(zero.highImageR == 0.0F);
    CHECK(zero.highFrequencyScale == 1.0F);

    const MultiBandWeights seamZero =
        multiBandSeamLowHighWeights(100, 50, 75, 0, 0);
    CHECK(seamZero.highFrequencyScale == 1.0F);
}

void testWeightsAreBounded() {
    // 权重必须落在 [0,1]。越界会让融合产生负值或过亮的像素，
    // 在高动态范围素材上表现为接缝处的亮斑。
    constexpr std::size_t height = 1920;
    for (std::size_t row = 0; row < height; row += 17) {
        const MultiBandWeights plain =
            multiBandLowHighWeights(1400, 500, height, row);
        CHECK(plain.lowImageR >= 0.0F && plain.lowImageR <= 1.0F);
        CHECK(plain.highImageR >= 0.0F && plain.highImageR <= 1.0F);
        CHECK(std::isfinite(plain.highFrequencyScale));

        const MultiBandWeights seam =
            multiBandSeamLowHighWeights(1400, 500, 960, height, row);
        CHECK(seam.lowImageR >= 0.0F && seam.lowImageR <= 1.0F);
        CHECK(seam.highImageR >= 0.0F && seam.highImageR <= 1.0F);
        CHECK(std::isfinite(seam.highFrequencyScale));
    }
}

void testTransitionIsMonotonic() {
    // 过渡必须单调：非单调的权重会让接缝出现来回摆动的亮度带。
    constexpr std::size_t height = 1920;
    float previousLow = -1.0F;
    float previousHigh = -1.0F;
    for (std::size_t row = 0; row < height; ++row) {
        const MultiBandWeights weights =
            multiBandLowHighWeights(1400, 500, height, row);
        CHECK(weights.lowImageR >= previousLow);
        CHECK(weights.highImageR >= previousHigh);
        previousLow = weights.lowImageR;
        previousHigh = weights.highImageR;
    }
    // 两端到达极值。
    CHECK(multiBandLowHighWeights(1400, 500, height, 0).lowImageR == 0.0F);
    CHECK(multiBandLowHighWeights(1400, 500, height, height - 1).lowImageR ==
          1.0F);
}

void testDegenerateOverlapDoesNotDivideByZero() {
    // 两路重叠退化（上界不高于下界）时，区间修复必须给出可用的宽度，
    // 否则除零会把 inf/NaN 传播进成片。
    constexpr std::size_t height = 64;
    for (std::int32_t imageL = 0; imageL < 8; ++imageL) {
        for (std::int32_t imageR = 0; imageR < 8; ++imageR) {
            for (std::size_t row = 0; row < height; row += 7) {
                const MultiBandWeights plain =
                    multiBandLowHighWeights(imageL, imageR, height, row);
                CHECK(std::isfinite(plain.lowImageR));
                CHECK(std::isfinite(plain.highImageR));
                const MultiBandWeights seam = multiBandSeamLowHighWeights(
                    imageL, imageR, imageL, height, row);
                CHECK(std::isfinite(seam.lowImageR));
                CHECK(std::isfinite(seam.highImageR));
            }
        }
    }
}

void testHighFrequencyScalePeaksAtCentre() {
    // 极点附近横向被极度拉伸，因此高频权重在中间最高、两极最低。
    constexpr std::size_t height = 1000;
    const float atTop = multiBandLowHighWeights(900, 100, height, 0)
                            .highFrequencyScale;
    const float atCentre = multiBandLowHighWeights(900, 100, height, 500)
                               .highFrequencyScale;
    const float atBottom = multiBandLowHighWeights(900, 100, height,
                                                   height - 1)
                               .highFrequencyScale;
    CHECK(atTop < atCentre);
    CHECK(atBottom < atCentre);
    CHECK(std::abs(atCentre - 1.5F) < 1e-6F);
    CHECK(std::abs(atTop - 1.0F) < 1e-6F);
}

void testRowIsClampedToTheLastRow() {
    // 越界的行号按最后一行处理，而不是读出界或产生越界权重。
    constexpr std::size_t height = 100;
    const MultiBandWeights last =
        multiBandLowHighWeights(90, 10, height, height - 1);
    const MultiBandWeights beyond =
        multiBandLowHighWeights(90, 10, height, height + 1000);
    CHECK(last.lowImageR == beyond.lowImageR);
    CHECK(last.highImageR == beyond.highImageR);
    CHECK(last.highFrequencyScale == beyond.highFrequencyScale);
}

void testSeamCentresTheTransition() {
    // seam 路径把过渡围绕 seam 居中：seam 之上权重偏低，之下偏高。
    constexpr std::size_t height = 1920;
    constexpr std::int32_t seam = 960;
    const MultiBandWeights above =
        multiBandSeamLowHighWeights(1400, 500, seam, height, seam - 100);
    const MultiBandWeights below =
        multiBandSeamLowHighWeights(1400, 500, seam, height, seam + 100);
    CHECK(above.lowImageR < below.lowImageR);
    // 高频带很窄（bandStep=2），因此距 seam 100 行处已经到达两端极值。
    CHECK(above.highImageR == 0.0F);
    CHECK(below.highImageR == 1.0F);
}

// Scalar oracle retains the original spatial tap order, normalization and
// rounding. Exercise padded rows, tiny edges and both parallel/serial sizes.
void testPixelParity(unsigned pattern) {
    constexpr std::array<float, 25> kernel{
        .002969F, .013306F, .021938F, .013306F, .002969F, .013306F, .059634F,
        .098320F, .059634F, .013306F, .021938F, .098320F, .162103F, .098320F,
        .021938F, .013306F, .059634F, .098320F, .059634F, .013306F, .002969F,
        .013306F, .021938F, .013306F, .002969F};
    for (auto format : {pano::ChannelOrder::r, pano::ChannelOrder::rgb,
                        pano::ChannelOrder::rgba, pano::ChannelOrder::bgra}) {
        const auto channels = pano::bytesPerPixel(pano::SampleType::unorm8, format);
        for (const auto size :
             {std::array<unsigned, 2>{1, 1}, {2, 3}, {37, 19}, {129, 65}}) {
            const auto width = size[0], height = size[1];
            pano::ImageDescriptor descriptor;
            descriptor.width = width;
            descriptor.height = height;
            descriptor.sample = pano::SampleType::unorm8;
            descriptor.channels = format;
            descriptor.bitsPerSample = 8;
            descriptor.hasAlpha = channels == 4;
            const auto stride = width * channels + 13;
            std::vector<std::uint8_t> a(stride * height), b(stride * height);
            std::uint32_t state = 12345;
            for (std::size_t i = 0; i < a.size(); ++i) {
                state = state * 1664525U + 1013904223U;
                a[i] = state >> 24;
                state = state * 1664525U + 1013904223U;
                b[i] = state >> 24;
                if (pattern == 1) {
                    a[i] = static_cast<std::uint8_t>(i);
                    b[i] = static_cast<std::uint8_t>(255U - (i % 256U));
                } else if (pattern == 2) {
                    a[i] = 0;
                    b[i] = 255;
                }
            }
            pano::platforms::host::ImageSpan left{a.data(), stride, descriptor};
            pano::platforms::host::ImageSpan right{b.data(), stride, descriptor};
            const auto blur = [&](const auto& image, int x, int y, std::size_t c) {
                float sum = 0;
                unsigned k = 0;
                for (int dy = -2; dy <= 2; ++dy)
                    for (int dx = -2; dx <= 2; ++dx) {
                        const auto sx = std::clamp(x + dx, 0, int(width) - 1);
                        const auto sy = std::clamp(y + dy, 0, int(height) - 1);
                        sum += (float(image.row(sy)[sx * channels + c]) / 255.0F) *
                               kernel[k++];
                    }
                return std::round(std::clamp(sum, 0.0F, 1.0F) * 255.0F) / 255.0F;
            };
            std::vector<std::int32_t> last(width), first(width);
            for (unsigned x = 0; x < width; ++x) {
                last[x] = (x * 7) % height;
                first[x] = (x * 11) % height;
            }
            for (bool seam : {false, true}) {
                MultiBandOptions options;
                if (seam)
                    options.seam_y.assign(width, height / 2);
                auto result =
                    blendMultiBandLowHigh(left, right, last, first, options);
                CHECK(result);
                if (!result)
                    continue;
                bool equal = true;
                for (unsigned y = 0; y < height; ++y)
                    for (unsigned x = 0; x < width; ++x) {
                        const auto w =
                            seam ? multiBandSeamLowHighWeights(
                                       last[x], first[x], options.seam_y[x], height,
                                       y, options.band_step)
                                 : multiBandLowHighWeights(last[x], first[x], height,
                                                           y, options.band_step);
                        for (std::size_t c = 0; c < channels; ++c) {
                            const float l = blur(left, x, y, c),
                                        r = blur(right, x, y, c);
                            const float hl =
                                float(left.row(y)[x * channels + c]) / 255.0F - l;
                            const float hr =
                                float(right.row(y)[x * channels + c]) / 255.0F - r;
                            const float low =
                                l * (1.0F - w.lowImageR) + r * w.lowImageR;
                            const float high =
                                hl * (1.0F - w.highImageR) + hr * w.highImageR;
                            const auto expected = std::lround(
                                std::clamp(low + high * w.highFrequencyScale, 0.0F,
                                           1.0F) *
                                255.0F);
                            equal &=
                                result.value().row(y)[x * channels + c] == expected;
                        }
                    }
                CHECK(equal);
            }
        }
    }
}

}  // namespace

int main() {
    for (unsigned pattern = 0; pattern < 3; ++pattern)
        testPixelParity(pattern);
    testDegenerateHeightYieldsNeutralWeights();
    testWeightsAreBounded();
    testTransitionIsMonotonic();
    testDegenerateOverlapDoesNotDivideByZero();
    testHighFrequencyScalePeaksAtCentre();
    testRowIsClampedToTheLastRow();
    testSeamCentresTheTransition();

    if (failures != 0) {
        std::cerr << failures << " multiband weight assertion(s) failed\n";
        return 1;
    }
    std::cout << "studio1211 multiband weight contracts passed\n";
    return 0;
}
