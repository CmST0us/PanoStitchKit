// P010 ↔ RGBA16Float 的契约测试。
//
// 这些用例钉住的是最容易被"优化"掉的几处：固定的 fma 顺序、色度先平均后
// 量化、legal range clamp、以及低 6 位始终清零。它们都不会让画面明显出错，
// 只会让逐位对照失败或让成片轻微偏色。

#include <cmath>
#include <cstring>
#include <iostream>
#include <vector>

#include "pano/core/half.hpp"
#include "pano/platforms/host/p010_bt709.hpp"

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

using namespace pano;
using namespace pano::platforms::host;

struct P010Storage {
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::vector<std::uint16_t> luma;
    std::vector<std::uint16_t> chroma;

    explicit P010Storage(std::uint32_t w, std::uint32_t h)
        : width(w), height(h), luma(static_cast<std::size_t>(w) * h, 0),
          chroma(static_cast<std::size_t>(w) * (h / 2), 0) {}

    P010Image view() {
        return P010Image{width, height,
                         PlaneView{luma, width * sizeof(std::uint16_t)},
                         PlaneView{chroma, width * sizeof(std::uint16_t)}};
    }
    ConstP010Image constView() const {
        return ConstP010Image{
            width, height, ConstPlaneView{luma, width * sizeof(std::uint16_t)},
            ConstPlaneView{chroma, width * sizeof(std::uint16_t)}};
    }
};

struct RgbaStorage {
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::vector<std::uint16_t> data;

    explicit RgbaStorage(std::uint32_t w, std::uint32_t h)
        : width(w), height(h),
          data(static_cast<std::size_t>(w) * h * 4, 0) {}

    Rgba16FloatImage view() {
        return Rgba16FloatImage{data, width, height,
                                width * 4 * sizeof(std::uint16_t)};
    }
    ConstRgba16FloatImage constView() const {
        return ConstRgba16FloatImage{data, width, height,
                                     width * 4 * sizeof(std::uint16_t)};
    }
};

std::uint16_t packCode(std::uint32_t code) {
    return static_cast<std::uint16_t>((code & 0x3ffU) << 6U);
}

void fillRgba(RgbaStorage& storage, float r, float g, float b) {
    for (std::size_t pixel = 0; pixel < storage.data.size() / 4; ++pixel) {
        storage.data[pixel * 4 + 0] = encodeBinary16(r);
        storage.data[pixel * 4 + 1] = encodeBinary16(g);
        storage.data[pixel * 4 + 2] = encodeBinary16(b);
        storage.data[pixel * 4 + 3] = encodeBinary16(1.0F);
    }
}

void testParametersAreASingleSource() {
    const Bt709LimitedParameters& parameters = bt709LimitedParameters();
    // BT.709 的亮度系数是标准值。CPU 与 shader 消费同一份参数块，
    // 两边各写一份"差不多的常量"会造成整体轻微偏色。
    CHECK(parameters.rgbToY[0] == 0.2126F);
    CHECK(parameters.rgbToY[1] == 0.7152F);
    CHECK(parameters.rgbToY[2] == 0.0722F);
    // video range 的 code 边界。
    CHECK(parameters.codeLimits[0] == 64.0F);
    CHECK(parameters.codeLimits[1] == 940.0F);
    CHECK(parameters.codeLimits[2] == 64.0F);
    CHECK(parameters.codeLimits[3] == 960.0F);
    // P010 的有效位在高 10 位。
    CHECK(parameters.storage[0] == 6U);
    CHECK(parameters.storage[1] == 0x3ffU);
}

void testBlackAndWhiteRoundTrip() {
    RgbaStorage rgba{4, 4};
    P010Storage p010{4, 4};

    // 纯黑 → Y 落在 legal range 下界。
    fillRgba(rgba, 0.0F, 0.0F, 0.0F);
    CHECK(convertRgba16FloatToP010(rgba.constView(), p010.view()).hasValue());
    for (std::uint16_t sample : p010.luma) {
        CHECK((sample >> 6U) == 64U);
        // 低 6 位始终清零。
        CHECK((sample & 0x3fU) == 0U);
    }
    // 无彩色 → 色度落在中点。
    for (std::uint16_t sample : p010.chroma) CHECK((sample >> 6U) == 512U);

    // 纯白 → Y 落在上界。
    fillRgba(rgba, 1.0F, 1.0F, 1.0F);
    CHECK(convertRgba16FloatToP010(rgba.constView(), p010.view()).hasValue());
    for (std::uint16_t sample : p010.luma) CHECK((sample >> 6U) == 940U);
    for (std::uint16_t sample : p010.chroma) CHECK((sample >> 6U) == 512U);
}

void testDecodeClampsToLegalRange() {
    P010Storage p010{2, 2};
    RgbaStorage rgba{2, 2};
    // 超出 legal range 的 code 必须被 clamp，而不是产生超出 [0,1] 的 RGB。
    for (auto& sample : p010.luma) sample = packCode(1023);
    for (auto& sample : p010.chroma) sample = packCode(512);
    CHECK(convertP010ToRgba16Float(p010.constView(), rgba.view()).hasValue());
    for (std::size_t pixel = 0; pixel < 4; ++pixel) {
        // code 1023 clamp 到 940 即 Y=1.0，RGB 全部为 1。
        CHECK(rgba.data[pixel * 4 + 0] == encodeBinary16(1.0F));
        CHECK(rgba.data[pixel * 4 + 3] == encodeBinary16(1.0F));
    }

    for (auto& sample : p010.luma) sample = packCode(0);
    CHECK(convertP010ToRgba16Float(p010.constView(), rgba.view()).hasValue());
    for (std::size_t pixel = 0; pixel < 4; ++pixel) {
        CHECK(rgba.data[pixel * 4 + 0] == encodeBinary16(0.0F));
    }
}

void testChromaAveragesBeforeQuantizing() {
    // 2×2 block 内四个像素的色度不同：契约要求对**未量化值**求平均后再量化。
    // 先量化再平均会引入额外的量化噪声，在平坦渐变区表现为色带。
    RgbaStorage rgba{2, 2};
    const float reds[4] = {0.0F, 0.25F, 0.5F, 0.75F};
    for (std::size_t pixel = 0; pixel < 4; ++pixel) {
        rgba.data[pixel * 4 + 0] = encodeBinary16(reds[pixel]);
        rgba.data[pixel * 4 + 1] = encodeBinary16(0.0F);
        rgba.data[pixel * 4 + 2] = encodeBinary16(0.0F);
        rgba.data[pixel * 4 + 3] = encodeBinary16(1.0F);
    }
    P010Storage p010{2, 2};
    CHECK(convertRgba16FloatToP010(rgba.constView(), p010.view()).hasValue());

    // 独立复算契约：四角未量化 Cr 的平均值再量化。
    const Bt709LimitedParameters& p = bt709LimitedParameters();
    float sum[4];
    for (std::size_t pixel = 0; pixel < 4; ++pixel) {
        const float r = reds[pixel];
        sum[pixel] = std::fma(p.rgbToCr[2], 0.0F,
                              std::fma(p.rgbToCr[1], 0.0F, p.rgbToCr[0] * r));
    }
    const float averaged = ((sum[0] + sum[1]) + (sum[2] + sum[3])) * 0.25F;
    const float code = std::fma(averaged, p.encodeCode[3], p.encodeCode[2]);
    const auto expected = static_cast<std::uint32_t>(std::floor(code + 0.5F));
    CHECK((p010.chroma[1] >> 6U) == expected);

    // Y 是逐像素独立量化的：四个 luma 样本互不相同。
    CHECK(p010.luma[0] != p010.luma[3]);
}

void testDimensionsMustBeEven() {
    RgbaStorage odd{3, 2};
    P010Storage p010{4, 4};
    // 4:2:0 的 2×2 block 要求宽高均为偶数。
    CHECK(!odd.constView().validate().hasValue());
    RgbaStorage oddHeight{2, 3};
    CHECK(!oddHeight.constView().validate().hasValue());
    RgbaStorage zero{0, 4};
    CHECK(!zero.constView().validate().hasValue());

    // 尺寸不一致必须拒绝，而不是按较小的一边处理。
    RgbaStorage rgba{2, 2};
    CHECK(!convertRgba16FloatToP010(rgba.constView(), p010.view()).hasValue());
}

void testRowStrideIsRespected() {
    // 行尾 padding 是常态（CVPixelBuffer / staging memory 都会对齐），
    // 转换必须按 stride 走行，而不是假设行紧密排列。
    constexpr std::uint32_t width = 2;
    constexpr std::uint32_t height = 2;
    constexpr std::size_t paddedRgbaStride = width * 4 * sizeof(std::uint16_t)
        + 32;
    std::vector<std::uint16_t> rgba(paddedRgbaStride / sizeof(std::uint16_t) *
                                    height);
    for (std::uint32_t y = 0; y < height; ++y) {
        auto* row = rgba.data() + y * (paddedRgbaStride / sizeof(std::uint16_t));
        for (std::uint32_t x = 0; x < width; ++x) {
            row[x * 4 + 0] = encodeBinary16(1.0F);
            row[x * 4 + 1] = encodeBinary16(1.0F);
            row[x * 4 + 2] = encodeBinary16(1.0F);
            row[x * 4 + 3] = encodeBinary16(1.0F);
        }
    }
    const ConstRgba16FloatImage input{rgba, width, height, paddedRgbaStride};
    CHECK(input.validate().hasValue());

    P010Storage p010{width, height};
    CHECK(convertRgba16FloatToP010(input, p010.view()).hasValue());
    for (std::uint16_t sample : p010.luma) CHECK((sample >> 6U) == 940U);

    // stride 小于一行有效字节数是非法的。
    const ConstRgba16FloatImage tooNarrow{rgba, width, height, 4};
    CHECK(!tooNarrow.validate().hasValue());

    // 范围不足以容纳全部行时必须报越界，而不是读出界。
    const ConstRgba16FloatImage truncated{
        std::span<const std::uint16_t>{rgba.data(), 4}, width, height,
        paddedRgbaStride};
    auto rejected = truncated.validate();
    CHECK(!rejected.hasValue());
    if (!rejected) CHECK(rejected.error().code() == ErrorCode::outOfBounds);
}

void testOverlapIsRejected() {
    std::vector<std::uint16_t> shared(4 * 4 * 4, 0);
    const ConstRgba16FloatImage input{shared, 2, 2, 2 * 4 *
                                                       sizeof(std::uint16_t)};
    P010Image output{2, 2,
                     PlaneView{std::span<std::uint16_t>{shared.data(), 4},
                               2 * sizeof(std::uint16_t)},
                     PlaneView{std::span<std::uint16_t>{shared.data() + 16, 2},
                               2 * sizeof(std::uint16_t)}};
    auto rejected = convertRgba16FloatToP010(input, output);
    CHECK(!rejected.hasValue());
    if (!rejected) {
        CHECK(rejected.error().code() == ErrorCode::invalidArgument);
    }
}

void testNonFiniteInputIsClamped() {
    RgbaStorage rgba{2, 2};
    P010Storage p010{2, 2};
    const std::uint16_t nan = 0x7e00U;
    const std::uint16_t negativeInfinity = 0xfc00U;
    const std::uint16_t positiveInfinity = 0x7c00U;
    for (std::size_t pixel = 0; pixel < 4; ++pixel) {
        rgba.data[pixel * 4 + 0] = nan;
        rgba.data[pixel * 4 + 1] = negativeInfinity;
        rgba.data[pixel * 4 + 2] = positiveInfinity;
        rgba.data[pixel * 4 + 3] = encodeBinary16(1.0F);
    }
    CHECK(convertRgba16FloatToP010(rgba.constView(), p010.view()).hasValue());
    // NaN 与负数记 0，正无穷记 1：结果必须落在 legal range 内，
    // 不能产生越界 code。
    for (std::uint16_t sample : p010.luma) {
        const std::uint32_t code = sample >> 6U;
        CHECK(code >= 64U && code <= 940U);
    }
    for (std::uint16_t sample : p010.chroma) {
        const std::uint32_t code = sample >> 6U;
        CHECK(code >= 64U && code <= 960U);
    }
}

}  // namespace

int main() {
    testParametersAreASingleSource();
    testBlackAndWhiteRoundTrip();
    testDecodeClampsToLegalRange();
    testChromaAveragesBeforeQuantizing();
    testDimensionsMustBeEven();
    testRowStrideIsRespected();
    testOverlapIsRejected();
    testNonFiniteInputIsClamped();

    if (failures != 0) {
        std::cerr << failures << " P010 assertion(s) failed\n";
        return 1;
    }
    std::cout << "P010 BT.709 limited conversion contracts passed\n";
    return 0;
}
