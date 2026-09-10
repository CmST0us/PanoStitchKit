// 光度路径的契约测试：接缝混合、逐路补偿、σ=1.5 高斯与补偿前置。
//
// 钉住的是几类最容易被"整理"掉的行为：过渡带的解算（余量、平局、退化列）、
// bgra 的通道换算、量化的平局取偶、补偿对半透明样本的整像素跳过、以及
// 高斯核的归一性。它们都不会让画面明显出错，只会让与 GPU 的逐位对照失败。

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <vector>

#include "pano/platforms/host/compensation_correct.hpp"
#include "pano/platforms/host/compensation_prepare.hpp"
#include "pano/platforms/host/gaussian_blur.hpp"
#include "pano/platforms/host/metal_compatible_math.hpp"
#include "pano/platforms/host/seam_blend.hpp"

namespace {

int failures = 0;

#define CHECK(condition)                                                     \
    do {                                                                     \
        if (!(condition)) {                                                  \
            std::cerr << __FILE__ << ':' << __LINE__                         \
                      << ": CHECK failed: " #condition << '\n';              \
            ++failures;                                                      \
        }                                                                    \
    } while (false)

using namespace pano;
using namespace pano::platforms::host;

struct Rgba {
    std::vector<std::uint8_t> pixels;
    ImageDescriptor descriptor;

    Rgba(std::uint32_t width, std::uint32_t height, ChannelOrder order,
         std::uint8_t r, std::uint8_t g, std::uint8_t b, std::uint8_t a = 255) {
        descriptor.width = width;
        descriptor.height = height;
        descriptor.sample = SampleType::unorm8;
        descriptor.channels = order;
        descriptor.hasAlpha = true;
        pixels.resize(std::size_t{width} * height * 4);
        for (std::size_t index = 0; index < pixels.size(); index += 4) {
            pixels[index + channelIndex(order, 0)] = r;
            pixels[index + channelIndex(order, 1)] = g;
            pixels[index + channelIndex(order, 2)] = b;
            pixels[index + 3] = a;
        }
    }

    ImageSpan span() const {
        return ImageSpan{pixels.data(), std::size_t{descriptor.width} * 4,
                         descriptor};
    }
};

WarpedMaskBoundaries fullColumns(std::uint32_t width, std::uint32_t height) {
    WarpedMaskBoundaries boundaries;
    boundaries.firstImageLastValidRow.assign(width,
                                             static_cast<std::int32_t>(height) - 1);
    boundaries.secondImageFirstValidRow.assign(width, 0);
    return boundaries;
}

void testWeightsAreMonotonicAcrossTheRamp() {
    // 过渡带上方全取第一路、下方全取第二路，带内单调。用黑白两路时
    // 输出的亮度就是权重，可以直接读出来。
    constexpr std::uint32_t width = 8;
    constexpr std::uint32_t height = 256;
    const Rgba white(width, height, ChannelOrder::rgba, 255, 255, 255);
    const Rgba black(width, height, ChannelOrder::rgba, 0, 0, 0);
    const std::vector<std::int32_t> seam(width, 160);

    auto blended = blendSeam(white.span(), black.span(),
                             fullColumns(width, height), seam);
    CHECK(static_cast<bool>(blended));
    if (!blended) return;
    const ImageBuffer& out = std::move(blended).value();

    int previous = 256;
    bool monotonic = true;
    for (std::uint32_t y = 0; y < height; ++y) {
        const int value = out.pixels[std::size_t{y} * out.rowStride];
        if (value > previous) monotonic = false;
        previous = value;
        CHECK(out.pixels[std::size_t{y} * out.rowStride + 3] == 255);
    }
    CHECK(monotonic);
    // seam 160 + 55 = 215，向上 110 行 → 带顶 105，带底 215。
    CHECK(out.pixels[std::size_t{100} * out.rowStride] == 255);
    CHECK(out.pixels[std::size_t{230} * out.rowStride] == 0);
    CHECK(out.pixels[std::size_t{104} * out.rowStride] == 255);
    CHECK(out.pixels[std::size_t{216} * out.rowStride] == 0);
}

void testDegenerateColumnStillSwitches() {
    // 遮罩跨度为零时过渡带退化。参考实现把它撑成一行而不是报错，
    // 否则整帧会因为一列无效而失败。
    constexpr std::uint32_t width = 4;
    constexpr std::uint32_t height = 16;
    const Rgba white(width, height, ChannelOrder::rgba, 255, 255, 255);
    const Rgba black(width, height, ChannelOrder::rgba, 0, 0, 0);
    WarpedMaskBoundaries boundaries;
    boundaries.firstImageLastValidRow.assign(width, 5);
    boundaries.secondImageFirstValidRow.assign(width, 5);
    const std::vector<std::int32_t> seam(width, 5);

    auto blended = blendSeam(white.span(), black.span(), boundaries, seam);
    CHECK(static_cast<bool>(blended));
    if (!blended) return;
    const ImageBuffer& out = std::move(blended).value();
    // 带顶在 5，带底被撑到 6：上方仍是第一路，下方仍是第二路。
    CHECK(out.pixels[std::size_t{4} * out.rowStride] == 255);
    CHECK(out.pixels[std::size_t{15} * out.rowStride] == 0);
}

void testBgraProducesTheSameColorAsRgba() {
    // bgra 只是字节顺序不同。同一个颜色走两种顺序，输出的**逻辑**颜色
    // 必须一致——把 B 当作 R 会让这条断言失败。
    constexpr std::uint32_t width = 4;
    constexpr std::uint32_t height = 32;
    const std::vector<std::int32_t> seam(width, 16);
    const auto boundaries = fullColumns(width, height);

    AiCompensation compensation;
    for (unsigned eye = 0; eye < 2; ++eye) {
        compensation.verticalAlpha[eye].assign(height, 0.25F);
        compensation.horizontalFactors[eye].assign(std::size_t{width} * 4, 1.0F);
        compensation.edgeGains[eye].assign(std::size_t{width} * 3, 0.0F);
    }

    const Rgba rgbaFirst(width, height, ChannelOrder::rgba, 200, 90, 30);
    const Rgba rgbaSecond(width, height, ChannelOrder::rgba, 20, 180, 240);
    const Rgba bgraFirst(width, height, ChannelOrder::bgra, 200, 90, 30);
    const Rgba bgraSecond(width, height, ChannelOrder::bgra, 20, 180, 240);

    auto viaRgba = blendCompensatedSeam(rgbaFirst.span(), rgbaSecond.span(),
                                        boundaries, seam, compensation,
                                        CompensationDevice::keepTranslucent);
    auto viaBgra = blendCompensatedSeam(bgraFirst.span(), bgraSecond.span(),
                                        boundaries, seam, compensation,
                                        CompensationDevice::keepTranslucent);
    CHECK(static_cast<bool>(viaRgba));
    CHECK(static_cast<bool>(viaBgra));
    if (!viaRgba || !viaBgra) return;
    const ImageBuffer& a = std::move(viaRgba).value();
    const ImageBuffer& b = std::move(viaBgra).value();

    bool identical = true;
    for (std::size_t index = 0; index < a.pixels.size(); index += 4) {
        for (unsigned logical = 0; logical < 3; ++logical) {
            if (a.pixels[index + channelIndex(ChannelOrder::rgba, logical)] !=
                b.pixels[index + channelIndex(ChannelOrder::bgra, logical)]) {
                identical = false;
            }
        }
    }
    CHECK(identical);
}

void testTranslucentSuppressionDiffersFromKeeping() {
    // device 1 丢弃 alpha < 0.99 的样本，device 2 保留。两者在半透明输入上
    // 必须给出不同结果，否则这个开关就是死的。
    constexpr std::uint32_t width = 4;
    constexpr std::uint32_t height = 32;
    const Rgba first(width, height, ChannelOrder::rgba, 200, 200, 200, 128);
    const Rgba second(width, height, ChannelOrder::rgba, 40, 40, 40, 255);
    const std::vector<std::int32_t> seam(width, 16);
    const auto boundaries = fullColumns(width, height);

    AiCompensation compensation;
    for (unsigned eye = 0; eye < 2; ++eye) {
        compensation.verticalAlpha[eye].assign(height, 0.0F);
        compensation.horizontalFactors[eye].assign(std::size_t{width} * 4, 1.0F);
        compensation.edgeGains[eye].assign(std::size_t{width} * 3, 0.0F);
    }

    auto suppressed = blendCompensatedSeam(
        first.span(), second.span(), boundaries, seam, compensation,
        CompensationDevice::suppressTranslucent);
    auto kept = blendCompensatedSeam(first.span(), second.span(), boundaries,
                                     seam, compensation,
                                     CompensationDevice::keepTranslucent);
    CHECK(static_cast<bool>(suppressed));
    CHECK(static_cast<bool>(kept));
    if (!suppressed || !kept) return;
    CHECK(std::move(suppressed).value().pixels !=
          std::move(kept).value().pixels);
}

void testInputContractIsEnforced() {
    constexpr std::uint32_t width = 4;
    constexpr std::uint32_t height = 8;
    const Rgba a(width, height, ChannelOrder::rgba, 1, 2, 3);
    const Rgba b(width, height, ChannelOrder::rgba, 4, 5, 6);
    auto boundaries = fullColumns(width, height);
    const std::vector<std::int32_t> seam(width, 4);

    // 接缝长度不等于宽度。
    CHECK(!blendSeam(a.span(), b.span(), boundaries,
                     std::vector<std::int32_t>(width + 1, 4)));
    // 行号越界。第二路可以等于 height，其余不行。
    auto tooLow = boundaries;
    tooLow.firstImageLastValidRow[0] = static_cast<std::int32_t>(height);
    CHECK(!blendSeam(a.span(), b.span(), tooLow, seam));
    auto atHeight = boundaries;
    atHeight.secondImageFirstValidRow[0] = static_cast<std::int32_t>(height);
    CHECK(static_cast<bool>(blendSeam(a.span(), b.span(), atHeight, seam)));
    // 尺寸不一致。
    const Rgba wider(width + 1, height, ChannelOrder::rgba, 4, 5, 6);
    CHECK(!blendSeam(a.span(), wider.span(), boundaries, seam));
}

void testMetalReciprocalStaysInsideItsVerifiedRange() {
    // ±0 给同号无穷；验证区间之外返回 NaN 而不是外推。
    CHECK(metalFastReciprocal(0.0F) ==
          std::numeric_limits<float>::infinity());
    CHECK(metalFastReciprocal(-0.0F) ==
          -std::numeric_limits<float>::infinity());
    CHECK(std::isnan(metalFastReciprocal(
        std::numeric_limits<float>::denorm_min())));
    CHECK(std::isnan(metalFastReciprocal(std::numeric_limits<float>::max())));
    // 幂次是精确的，近似不该动它们。
    const float powers[] = {0.5F, 1.0F, 2.0F, 4.0F, 1024.0F};
    for (float value : powers) {
        CHECK(metalFastReciprocal(value) == 1.0F / value);
    }
    // 一般值只允许与精确倒数差 1 ulp。
    bool withinOneUlp = true;
    for (int n = 3; n < 2048; ++n) {
        const float value = static_cast<float>(n);
        const float exact = 1.0F / value;
        const float approximate = metalFastReciprocal(value);
        std::uint32_t left = 0;
        std::uint32_t right = 0;
        std::memcpy(&left, &exact, 4);
        std::memcpy(&right, &approximate, 4);
        const std::uint32_t distance = left > right ? left - right : right - left;
        if (distance > 1) withinOneUlp = false;
    }
    CHECK(withinOneUlp);
}

// 补偿参数：两路都恒等。增益走的是 clamp(gain*100 * ycc, 0, 100) * 0.01，
// 所以恒等的增益是 1.0 而不是 0.01——写成 0.01 会把颜色压掉两个数量级。
AiCompensation identityCompensation(std::uint32_t width,
                                          std::uint32_t height) {
    AiCompensation compensation;
    for (unsigned eye = 0; eye < 2; ++eye) {
        compensation.verticalAlpha[eye].assign(height, 1.0F);
        compensation.horizontalFactors[eye].assign(std::size_t{width} * 4, 1.0F);
        compensation.edgeGains[eye].assign(std::size_t{width} * 3, 0.0F);
    }
    return compensation;
}

void testCorrectionSkipsTranslucentSamplesEntirely() {
    // 判据是 alpha/255 < 0.990234375，阈值折回字节是 252.51：252 被跳过，
    // 253 通过。跳过的像素整个留零——**包括 alpha**，下游据此判定该样本
    // 无效。这个阈值写成 0.99 会把 252 也放进来。
    constexpr std::uint32_t width = 4;
    constexpr std::uint32_t height = 8;
    const auto compensation = identityCompensation(width, height);

    const std::uint8_t alphas[] = {251, 252, 253, 254};
    const bool expectSkipped[] = {true, true, false, false};
    for (unsigned index = 0; index < 4; ++index) {
        const Rgba frame(width, height, ChannelOrder::rgba, 180, 90, 40,
                         alphas[index]);
        auto corrected = correctCompensation(frame.span(), frame.span(),
                                             compensation,
                                             CompensationDevice::keepTranslucent);
        CHECK(static_cast<bool>(corrected));
        if (!corrected) continue;
        const auto images = std::move(corrected).value();
        const bool skipped = images[0].pixels[0] == 0 &&
                             images[0].pixels[1] == 0 &&
                             images[0].pixels[2] == 0 && images[0].pixels[3] == 0;
        CHECK(skipped == expectSkipped[index]);
    }
}

void testCorrectionDeviceIsInert() {
    // 着色器的判据是 `alpha < 阈值 && (device == 1 || device == 2)`，
    // 而调用方只接受 1 和 2——合取项恒为真。两种取值必须给出同一结果；
    // 这条断言在哪天有人"实现" device 分支时会立刻响。
    constexpr std::uint32_t width = 8;
    constexpr std::uint32_t height = 16;
    const Rgba first(width, height, ChannelOrder::rgba, 200, 120, 60, 128);
    const Rgba second(width, height, ChannelOrder::rgba, 30, 200, 240, 255);
    const auto compensation = identityCompensation(width, height);

    auto one = correctCompensation(first.span(), second.span(), compensation,
                                   CompensationDevice::suppressTranslucent);
    auto two = correctCompensation(first.span(), second.span(), compensation,
                                   CompensationDevice::keepTranslucent);
    CHECK(static_cast<bool>(one));
    CHECK(static_cast<bool>(two));
    if (!one || !two) return;
    const auto a = std::move(one).value();
    const auto b = std::move(two).value();
    CHECK(a[0].pixels == b[0].pixels);
    CHECK(a[1].pixels == b[1].pixels);
}

void testCorrectionRoundTripsThroughYCbCr() {
    // 恒等增益、零边缘增益：颜色应当穿过 YCbCr 往返后落回原值附近。
    // 往返不是无损的（两次量化），所以这里允许 1 个量化级。
    constexpr std::uint32_t width = 4;
    constexpr std::uint32_t height = 8;
    const auto compensation = identityCompensation(width, height);
    const Rgba frame(width, height, ChannelOrder::bgra, 180, 90, 40);

    auto corrected = correctCompensation(frame.span(), frame.span(),
                                         compensation,
                                         CompensationDevice::keepTranslucent);
    CHECK(static_cast<bool>(corrected));
    if (!corrected) return;
    const auto images = std::move(corrected).value();
    const std::uint8_t expected[] = {180, 90, 40};
    bool close = true;
    for (unsigned logical = 0; logical < 3; ++logical) {
        const int value =
            images[0].pixels[channelIndex(ChannelOrder::bgra, logical)];
        if (std::abs(value - int{expected[logical]}) > 1) close = false;
    }
    CHECK(close);
    CHECK(images[0].pixels[3] == 255);
}

void testGaussianPreservesConstantImages() {
    // 核必须归一：常量图模糊后仍是同一个常量。边界用夹取延拓，所以
    // 这条断言在整幅图上都成立，包括四角。
    constexpr std::uint32_t width = 24;
    constexpr std::uint32_t height = 20;
    const Rgba flat(width, height, ChannelOrder::rgba, 137, 60, 210, 255);
    auto blurred = blurGaussian15(flat.span());
    CHECK(static_cast<bool>(blurred));
    if (!blurred) return;
    const ImageBuffer out = std::move(blurred).value();
    CHECK(out.pixels == flat.pixels);
}

void testPrepareRejectsWindowsOutsideTheSource() {
    constexpr std::uint32_t width = 32;
    constexpr std::uint32_t height = 16;
    const Rgba frame(width, height, ChannelOrder::rgba, 10, 20, 30);
    const auto span = frame.span();
    // top 必须严格小于高度；roi 必须落在窗口内且非零。
    CHECK(!prepareCompensationImages(span, span, height, 1, 8, 8));
    CHECK(!prepareCompensationImages(span, span, 0, 0, 8, 8));
    CHECK(!prepareCompensationImages(span, span, 8, 9, 8, 8));
    CHECK(!prepareCompensationImages(span, span, 0, height, 0, 8));
    CHECK(static_cast<bool>(
        prepareCompensationImages(span, span, 8, 8, 8, 8)));
}

void testPrepareKeepsConstantContentThroughResize() {
    // 常量图经定点双线性与量化后仍是同一个常量：任何采样位置的偏差
    // 都不会在常量上显现，但归一化与量化的偏差会。
    constexpr std::uint32_t width = 40;
    constexpr std::uint32_t height = 24;
    const Rgba flat(width, height, ChannelOrder::bgra, 200, 100, 50, 255);
    auto prepared = prepareCompensationImages(flat.span(), flat.span(), 4, 16,
                                              13, 7);
    CHECK(static_cast<bool>(prepared));
    if (!prepared) return;
    const auto images = std::move(prepared).value();
    bool constant = true;
    for (std::size_t index = 0; index < images.cropped[0].pixels.size();
         index += 4) {
        for (unsigned logical = 0; logical < 3; ++logical) {
            const std::size_t offset = channelIndex(ChannelOrder::bgra, logical);
            const std::uint8_t expected = flat.pixels[offset];
            if (images.cropped[0].pixels[index + offset] != expected) {
                constant = false;
            }
        }
    }
    CHECK(constant);
    CHECK(images.cropped[0].descriptor.width == 13);
    CHECK(images.cropped[0].descriptor.height == 7);
    CHECK(images.statistics[0].descriptor.width == 13);
    // 模糊不改变尺寸，两路都必须产出。
    CHECK(images.statistics[1].pixels.size() == images.cropped[1].pixels.size());
}

}  // namespace

int main() {
    testWeightsAreMonotonicAcrossTheRamp();
    testDegenerateColumnStillSwitches();
    testBgraProducesTheSameColorAsRgba();
    testTranslucentSuppressionDiffersFromKeeping();
    testInputContractIsEnforced();
    testMetalReciprocalStaysInsideItsVerifiedRange();
    testCorrectionSkipsTranslucentSamplesEntirely();
    testCorrectionDeviceIsInert();
    testCorrectionRoundTripsThroughYCbCr();
    testGaussianPreservesConstantImages();
    testPrepareRejectsWindowsOutsideTheSource();
    testPrepareKeepsConstantContentThroughResize();
    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "photometric contract ok\n";
    return 0;
}
