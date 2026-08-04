#include "panostitchkit/image16.hpp"
#include "panostitchkit/p010_bt709.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cfenv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

constexpr std::size_t kChannels = 4U;
constexpr std::uint16_t kGuard = 0x5aa5U;

void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

struct P010Storage {
    std::size_t width = 0U;
    std::size_t height = 0U;
    std::size_t y_stride_words = 0U;
    std::size_t cbcr_stride_words = 0U;
    std::vector<std::uint16_t> y;
    std::vector<std::uint16_t> cbcr;

    P010Storage(std::size_t requested_width,
                std::size_t requested_height,
                std::size_t y_padding = 0U,
                std::size_t cbcr_padding = 0U)
        : width(requested_width),
          height(requested_height),
          y_stride_words(width + y_padding),
          cbcr_stride_words(width + cbcr_padding),
          y(y_stride_words * height, kGuard),
          cbcr(cbcr_stride_words * (height / 2U), kGuard) {}

    panostitchkit::P010Bt709LimitedView mutableView() {
        return {
            width,
            height,
            {y.data(),
             y_stride_words * sizeof(std::uint16_t),
             y.size() * sizeof(std::uint16_t)},
            {cbcr.data(),
             cbcr_stride_words * sizeof(std::uint16_t),
             cbcr.size() * sizeof(std::uint16_t)},
        };
    }

    panostitchkit::ConstP010Bt709LimitedView view() const {
        return {
            width,
            height,
            {y.data(),
             y_stride_words * sizeof(std::uint16_t),
             y.size() * sizeof(std::uint16_t)},
            {cbcr.data(),
             cbcr_stride_words * sizeof(std::uint16_t),
             cbcr.size() * sizeof(std::uint16_t)},
        };
    }
};

struct RgbaStorage {
    std::size_t width = 0U;
    std::size_t height = 0U;
    std::size_t stride_words = 0U;
    std::vector<std::uint16_t> samples;

    RgbaStorage(std::size_t requested_width,
                std::size_t requested_height,
                std::size_t padding_words = 0U)
        : width(requested_width),
          height(requested_height),
          stride_words(width * kChannels + padding_words),
          samples(stride_words * height, kGuard) {}

    panostitchkit::Rgba16FloatBufferView mutableView() {
        return {
            samples.data(),
            width,
            height,
            stride_words * sizeof(std::uint16_t),
            samples.size() * sizeof(std::uint16_t),
        };
    }

    panostitchkit::ConstRgba16FloatBufferView view() const {
        return {
            samples.data(),
            width,
            height,
            stride_words * sizeof(std::uint16_t),
            samples.size() * sizeof(std::uint16_t),
        };
    }

    std::uint16_t* pixel(std::size_t x, std::size_t y) {
        return samples.data() + y * stride_words + x * kChannels;
    }

    const std::uint16_t* pixel(std::size_t x, std::size_t y) const {
        return samples.data() + y * stride_words + x * kChannels;
    }
};

std::uint16_t pack(std::uint32_t code,
                   std::uint16_t low_bits = 0U) noexcept {
    return static_cast<std::uint16_t>(
        ((code & 0x3ffU) << 6U) | (low_bits & 0x3fU));
}

std::uint32_t codeOf(std::uint16_t word) noexcept {
    return static_cast<std::uint32_t>(word) >> 6U;
}

void setRgb(RgbaStorage* image,
            std::size_t x,
            std::size_t y,
            float r,
            float g,
            float b,
            float a = 1.0F) {
    std::uint16_t* destination = image->pixel(x, y);
    destination[0] = panostitchkit::encodeIeee754Binary16(r);
    destination[1] = panostitchkit::encodeIeee754Binary16(g);
    destination[2] = panostitchkit::encodeIeee754Binary16(b);
    destination[3] = panostitchkit::encodeIeee754Binary16(a);
}

float decodedChannel(const RgbaStorage& image,
                     std::size_t x,
                     std::size_t y,
                     std::size_t channel) {
    return panostitchkit::decodeIeee754Binary16(
        image.pixel(x, y)[channel]);
}

float clampUnit(float value) noexcept {
    if (std::isnan(value) || value <= 0.0F) return 0.0F;
    if (value >= 1.0F) return 1.0F;
    return value;
}

float dot3(const std::array<float, 4>& row,
           float first,
           float second,
           float third) noexcept {
    return std::fma(
        row[2], third, std::fma(row[1], second, row[0] * first));
}

std::uint32_t clampCode(std::uint16_t word,
                        std::uint32_t minimum,
                        std::uint32_t maximum) noexcept {
    return std::min(maximum, std::max(minimum, codeOf(word)));
}

std::array<std::uint16_t, 4> referenceDecode(
    std::uint16_t y_word,
    std::uint16_t cb_word,
    std::uint16_t cr_word) {
    const auto& p = panostitchkit::p010Bt709LimitedShaderParameters();
    const float y =
        (static_cast<float>(clampCode(y_word, 64U, 940U)) -
         p.decode_code[0]) * p.decode_code[1];
    const float cb =
        (static_cast<float>(clampCode(cb_word, 64U, 960U)) -
         p.decode_code[2]) * p.decode_code[3];
    const float cr =
        (static_cast<float>(clampCode(cr_word, 64U, 960U)) -
         p.decode_code[2]) * p.decode_code[3];
    return {{
        panostitchkit::encodeIeee754Binary16(
            clampUnit(dot3(p.ycbcr_to_r, y, cb, cr))),
        panostitchkit::encodeIeee754Binary16(
            clampUnit(dot3(p.ycbcr_to_g, y, cb, cr))),
        panostitchkit::encodeIeee754Binary16(
            clampUnit(dot3(p.ycbcr_to_b, y, cb, cr))),
        panostitchkit::encodeIeee754Binary16(1.0F),
    }};
}

struct ReferenceRgb {
    float r = 0.0F;
    float g = 0.0F;
    float b = 0.0F;
};

ReferenceRgb referenceReadRgb(const std::uint16_t* pixel) noexcept {
    return {
        clampUnit(panostitchkit::decodeIeee754Binary16(pixel[0])),
        clampUnit(panostitchkit::decodeIeee754Binary16(pixel[1])),
        clampUnit(panostitchkit::decodeIeee754Binary16(pixel[2])),
    };
}

std::uint32_t referenceQuantize(float value,
                                float offset,
                                float scale,
                                float minimum,
                                float maximum) noexcept {
    const float code = std::max(
        minimum, std::min(maximum, std::fma(value, scale, offset)));
    return static_cast<std::uint32_t>(std::floor(code + 0.5F));
}

struct ReferenceBlock {
    std::array<std::uint16_t, 4> y{};
    std::uint16_t cb = 0U;
    std::uint16_t cr = 0U;
};

ReferenceBlock referenceEncodeBlock(
    const std::array<const std::uint16_t*, 4>& source) {
    const auto& p = panostitchkit::p010Bt709LimitedShaderParameters();
    std::array<float, 4> cb{};
    std::array<float, 4> cr{};
    ReferenceBlock output;
    for (std::size_t index = 0U; index < source.size(); ++index) {
        const ReferenceRgb rgb = referenceReadRgb(source[index]);
        const float y = dot3(p.rgb_to_y, rgb.r, rgb.g, rgb.b);
        cb[index] = dot3(p.rgb_to_cb, rgb.r, rgb.g, rgb.b);
        cr[index] = dot3(p.rgb_to_cr, rgb.r, rgb.g, rgb.b);
        output.y[index] = pack(referenceQuantize(
            y, p.encode_code[0], p.encode_code[1], 64.0F, 940.0F));
    }
    const float cb_average =
        ((cb[0] + cb[1]) + (cb[2] + cb[3])) * 0.25F;
    const float cr_average =
        ((cr[0] + cr[1]) + (cr[2] + cr[3])) * 0.25F;
    output.cb = pack(referenceQuantize(
        cb_average,
        p.encode_code[2],
        p.encode_code[3],
        64.0F,
        960.0F));
    output.cr = pack(referenceQuantize(
        cr_average,
        p.encode_code[2],
        p.encode_code[3],
        64.0F,
        960.0F));
    return output;
}

void requirePixelEquals(const RgbaStorage& image,
                        std::size_t x,
                        std::size_t y,
                        const std::array<std::uint16_t, 4>& expected,
                        const std::string& label) {
    const std::uint16_t* actual = image.pixel(x, y);
    for (std::size_t channel = 0U; channel < kChannels; ++channel) {
        require(actual[channel] == expected[channel],
                label + " channel=" + std::to_string(channel));
    }
}

void fillNeutralChroma(P010Storage* image) {
    for (std::size_t y = 0U; y < image->height / 2U; ++y) {
        std::uint16_t* row =
            image->cbcr.data() + y * image->cbcr_stride_words;
        for (std::size_t x = 0U; x < image->width; x += 2U) {
            row[x] = pack(512U);
            row[x + 1U] = pack(512U);
        }
    }
}

void testParameterBlock() {
    const auto& p = panostitchkit::p010Bt709LimitedShaderParameters();
    require(p.decode_code[0] == 64.0F &&
                p.encode_code[1] == 876.0F &&
                p.decode_code[2] == 512.0F &&
                p.encode_code[3] == 896.0F,
            "P010 limited quantization 参数错误");
    require(p.code_limits == std::array<float, 4>{{64, 940, 64, 960}},
            "P010 legal code 范围错误");
    require(p.storage[0] == 6U && p.storage[1] == 0x3ffU,
            "P010 高 10 位参数错误");
    require(std::abs(
                p.rgb_to_y[0] + p.rgb_to_y[1] + p.rgb_to_y[2] - 1.0F) <
                1.0e-7F,
            "BT.709 luma 系数和不是 1");
    require(reinterpret_cast<std::uintptr_t>(&p) % 16U == 0U,
            "shader 参数块未按 16 字节对齐");
}

void testValidationAndBounds() {
    P010Storage p010(4U, 4U, 3U, 5U);
    RgbaStorage rgba(4U, 4U, 7U);
    require(p010.view().validate().ok(), "合法 padded P010 校验失败");
    require(rgba.view().validate().ok(), "合法 padded RGBA 校验失败");

    auto odd_p010 = p010.view();
    odd_p010.width = 3U;
    require(!odd_p010.validate(), "奇数 P010 width 未被拒绝");
    odd_p010 = p010.view();
    odd_p010.height = 3U;
    require(!odd_p010.validate(), "奇数 P010 height 未被拒绝");

    auto short_y_stride = p010.view();
    short_y_stride.y.row_stride_bytes = 6U;
    require(!short_y_stride.validate(), "过小 Y stride 未被拒绝");
    auto short_cbcr_stride = p010.view();
    short_cbcr_stride.cbcr.row_stride_bytes = 6U;
    require(!short_cbcr_stride.validate(), "过小 CbCr stride 未被拒绝");
    auto odd_stride = p010.view();
    odd_stride.y.row_stride_bytes += 1U;
    require(!odd_stride.validate(), "非 uint16 对齐 stride 未被拒绝");

    auto short_y_size = p010.view();
    short_y_size.y.size_bytes =
        (p010.height - 1U) * short_y_size.y.row_stride_bytes +
        p010.width * sizeof(std::uint16_t) - 1U;
    require(!short_y_size.validate(), "少 1 byte 的 Y plane 未被拒绝");
    auto short_cbcr_size = p010.view();
    short_cbcr_size.cbcr.size_bytes =
        (p010.height / 2U - 1U) *
            short_cbcr_size.cbcr.row_stride_bytes +
        p010.width * sizeof(std::uint16_t) - 1U;
    require(!short_cbcr_size.validate(),
            "少 1 byte 的 CbCr plane 未被拒绝");
    auto short_rgba = rgba.view();
    short_rgba.size_bytes =
        (rgba.height - 1U) * short_rgba.row_stride_bytes +
        rgba.width * kChannels * sizeof(std::uint16_t) - 1U;
    require(!short_rgba.validate(), "少 1 byte 的 RGBA buffer 未被拒绝");

    RgbaStorage wrong_dimensions(6U, 4U);
    require(!panostitchkit::convertP010Bt709LimitedToRgba16Float(
                 p010.view(), wrong_dimensions.mutableView()),
            "decode 未拒绝尺寸不一致");
    require(!panostitchkit::convertRgba16FloatToP010Bt709Limited(
                 wrong_dimensions.view(), p010.mutableView()),
            "encode 未拒绝尺寸不一致");

    std::vector<std::uint16_t> shared(128U, 0U);
    panostitchkit::ConstP010Bt709LimitedView overlapping{
        4U,
        4U,
        {shared.data(), 8U, 32U},
        {shared.data(), 8U, 16U},
    };
    require(overlapping.validate().ok(),
            "overlap fixture 的独立 plane 校验失败");
    require(!panostitchkit::convertP010Bt709LimitedToRgba16Float(
                 overlapping, rgba.mutableView()),
            "decode 未拒绝 Y/CbCr plane overlap");
}

void testRoundingModeIsolation() {
    const int original = std::fegetround();
    require(original != -1 && std::fesetround(FE_TONEAREST) == 0,
            "无法为 P010 fenv oracle 设置 RNE");

    P010Storage p010(6U, 4U, 3U, 5U);
    for (std::size_t y = 0U; y < p010.height; ++y) {
        for (std::size_t x = 0U; x < p010.width; ++x) {
            p010.y[y * p010.y_stride_words + x] = pack(
                64U + static_cast<std::uint32_t>(
                    (x * 113U + y * 71U) % 877U),
                static_cast<std::uint16_t>((x + y) & 0x3fU));
        }
    }
    for (std::size_t y = 0U; y < p010.height / 2U; ++y) {
        for (std::size_t x = 0U; x < p010.width; ++x) {
            p010.cbcr[y * p010.cbcr_stride_words + x] = pack(
                64U + static_cast<std::uint32_t>(
                    (x * 97U + y * 43U) % 897U));
        }
    }
    RgbaStorage rgba(6U, 4U, 7U);
    for (std::size_t y = 0U; y < rgba.height; ++y) {
        for (std::size_t x = 0U; x < rgba.width; ++x) {
            std::uint16_t* pixel = rgba.pixel(x, y);
            pixel[0] = static_cast<std::uint16_t>(
                0x2000U + x * 977U + y * 131U);
            pixel[1] = static_cast<std::uint16_t>(
                0x7c01U + x * 409U + y * 811U);
            pixel[2] = static_cast<std::uint16_t>(
                0xbc00U + x * 53U + y * 29U);
            pixel[3] = static_cast<std::uint16_t>(x * 8191U + y);
        }
    }

    RgbaStorage expected_decoded(6U, 4U, 7U);
    P010Storage expected_encoded(6U, 4U, 3U, 5U);
    require(panostitchkit::convertP010Bt709LimitedToRgba16Float(
                p010.view(), expected_decoded.mutableView()).ok(),
            "RNE decode fixture 失败");
    require(panostitchkit::convertRgba16FloatToP010Bt709Limited(
                rgba.view(), expected_encoded.mutableView()).ok(),
            "RNE encode fixture 失败");

    const std::array<int, 4> modes{{
        FE_TONEAREST, FE_DOWNWARD, FE_UPWARD, FE_TOWARDZERO}};
    for (const int mode : modes) {
        require(std::fesetround(mode) == 0,
                "无法设置对抗浮点舍入模式");
        RgbaStorage actual_decoded(6U, 4U, 7U);
        require(panostitchkit::convertP010Bt709LimitedToRgba16Float(
                    p010.view(), actual_decoded.mutableView()).ok(),
                "非默认 fenv decode 失败");
        require(std::fegetround() == mode,
                "decode 没有恢复调用线程舍入模式");
        require(actual_decoded.samples == expected_decoded.samples,
                "decode 位型依赖调用线程舍入模式");

        P010Storage actual_encoded(6U, 4U, 3U, 5U);
        require(panostitchkit::convertRgba16FloatToP010Bt709Limited(
                    rgba.view(), actual_encoded.mutableView()).ok(),
                "非默认 fenv encode 失败");
        require(std::fegetround() == mode,
                "encode 没有恢复调用线程舍入模式");
        require(actual_encoded.y == expected_encoded.y &&
                    actual_encoded.cbcr == expected_encoded.cbcr,
                "encode code 依赖调用线程舍入模式");
    }
    require(std::fesetround(original) == 0,
            "无法恢复原始浮点舍入模式");
}

void testBlackWhiteGrayAndPrimaryColors() {
    P010Storage p010(2U, 2U);
    RgbaStorage decoded(2U, 2U);
    fillNeutralChroma(&p010);
    p010.y[0] = pack(64U);
    p010.y[1] = pack(940U);
    p010.y[p010.y_stride_words] = pack(502U);
    p010.y[p010.y_stride_words + 1U] = pack(502U, 63U);
    require(panostitchkit::convertP010Bt709LimitedToRgba16Float(
                p010.view(), decoded.mutableView()).ok(),
            "black/white/gray decode 失败");
    requirePixelEquals(
        decoded,
        0U,
        0U,
        {{0U, 0U, 0U, 0x3c00U}},
        "limited black 错误");
    requirePixelEquals(
        decoded,
        1U,
        0U,
        {{0x3c00U, 0x3c00U, 0x3c00U, 0x3c00U}},
        "limited white 错误");
    const std::uint16_t half =
        panostitchkit::encodeIeee754Binary16(0.5F);
    requirePixelEquals(
        decoded,
        0U,
        1U,
        {{half, half, half, 0x3c00U}},
        "neutral gray 错误");
    requirePixelEquals(
        decoded,
        1U,
        1U,
        {{half, half, half, 0x3c00U}},
        "P010 低 6 位影响了 neutral gray");

    struct Primary {
        float r;
        float g;
        float b;
        std::uint32_t y;
        std::uint32_t cb;
        std::uint32_t cr;
        const char* name;
    };
    const std::array<Primary, 5> primaries{{
        {1, 0, 0, 250, 409, 960, "red"},
        {0, 1, 0, 691, 167, 105, "green"},
        {0, 0, 1, 127, 960, 471, "blue"},
        {1, 1, 1, 940, 512, 512, "white"},
        {0, 0, 0, 64, 512, 512, "black"},
    }};
    for (const Primary& primary : primaries) {
        RgbaStorage source(2U, 2U);
        for (std::size_t y = 0U; y < 2U; ++y) {
            for (std::size_t x = 0U; x < 2U; ++x) {
                setRgb(&source, x, y, primary.r, primary.g, primary.b);
            }
        }
        P010Storage encoded(2U, 2U);
        require(panostitchkit::convertRgba16FloatToP010Bt709Limited(
                    source.view(), encoded.mutableView()).ok(),
                std::string(primary.name) + " encode 失败");
        for (const std::uint16_t word : encoded.y) {
            require(codeOf(word) == primary.y && (word & 0x3fU) == 0U,
                    std::string(primary.name) + " Y code 错误");
        }
        require(codeOf(encoded.cbcr[0]) == primary.cb &&
                    codeOf(encoded.cbcr[1]) == primary.cr,
                std::string(primary.name) + " CbCr code 错误");
        RgbaStorage roundtrip(2U, 2U);
        require(panostitchkit::convertP010Bt709LimitedToRgba16Float(
                    encoded.view(), roundtrip.mutableView()).ok(),
                std::string(primary.name) + " decode 失败");
        for (std::size_t channel = 0U; channel < 3U; ++channel) {
            const float expected = channel == 0U ? primary.r :
                (channel == 1U ? primary.g : primary.b);
            require(std::abs(decodedChannel(
                        roundtrip, 0U, 0U, channel) - expected) < 0.003F,
                    std::string(primary.name) + " roundtrip 误差过大");
        }
    }

    const auto requireUniformSpecial = [](
        float r,
        float g,
        float b,
        std::uint32_t expected_y,
        const char* label) {
        RgbaStorage source(2U, 2U);
        for (std::size_t y = 0U; y < 2U; ++y) {
            for (std::size_t x = 0U; x < 2U; ++x) {
                setRgb(&source, x, y, r, g, b);
            }
        }
        P010Storage encoded(2U, 2U);
        require(panostitchkit::convertRgba16FloatToP010Bt709Limited(
                    source.view(), encoded.mutableView()).ok(),
                std::string(label) + " encode 失败");
        require(std::all_of(
                    encoded.y.begin(),
                    encoded.y.end(),
                    [expected_y](std::uint16_t word) {
                        return codeOf(word) == expected_y;
                    }) &&
                    codeOf(encoded.cbcr[0]) == 512U &&
                    codeOf(encoded.cbcr[1]) == 512U,
                std::string(label) + " clip 规则错误");
    };
    requireUniformSpecial(
        std::numeric_limits<float>::quiet_NaN(),
        -std::numeric_limits<float>::infinity(),
        -1.0F,
        64U,
        "NaN/negative");
    requireUniformSpecial(
        std::numeric_limits<float>::infinity(),
        2.0F,
        1.5F,
        940U,
        "+Inf/>1");
}

void testChromaDownsampleAndPadding() {
    RgbaStorage source(4U, 2U, 9U);
    // 第一个 2x2 block 的 RGB 平均值是 neutral 0.5，因此 Cb/Cr 必须为 512。
    setRgb(&source, 0U, 0U, 1, 0, 0);
    setRgb(&source, 1U, 0U, 0, 1, 0);
    setRgb(&source, 0U, 1U, 0, 0, 1);
    setRgb(&source, 1U, 1U, 1, 1, 1);
    for (std::size_t y = 0U; y < 2U; ++y) {
        setRgb(&source, 2U, y, 0.25F, 0.5F, 0.75F);
        setRgb(&source, 3U, y, 0.25F, 0.5F, 0.75F);
    }
    P010Storage encoded(4U, 2U, 5U, 7U);
    require(panostitchkit::convertRgba16FloatToP010Bt709Limited(
                source.view(), encoded.mutableView()).ok(),
            "4:2:0 encode 失败");
    require(codeOf(encoded.cbcr[0]) == 512U &&
                codeOf(encoded.cbcr[1]) == 512U,
            "2x2 chroma 没有在未量化值上平均");

    const auto block = referenceEncodeBlock({{
        source.pixel(2U, 0U),
        source.pixel(3U, 0U),
        source.pixel(2U, 1U),
        source.pixel(3U, 1U),
    }});
    require(encoded.cbcr[2] == block.cb && encoded.cbcr[3] == block.cr,
            "第二个 2x2 block 的 chroma 错误");
    for (std::size_t y = 0U; y < encoded.height; ++y) {
        for (std::size_t x = encoded.width;
             x < encoded.y_stride_words;
             ++x) {
            require(encoded.y[y * encoded.y_stride_words + x] == kGuard,
                    "encode 写坏 Y stride padding");
        }
    }
    for (std::size_t x = encoded.width;
         x < encoded.cbcr_stride_words;
         ++x) {
        require(encoded.cbcr[x] == kGuard,
                "encode 写坏 CbCr stride padding");
    }

    RgbaStorage decoded(4U, 2U, 11U);
    require(panostitchkit::convertP010Bt709LimitedToRgba16Float(
                encoded.view(), decoded.mutableView()).ok(),
            "padded decode 失败");
    for (std::size_t y = 0U; y < decoded.height; ++y) {
        for (std::size_t index = decoded.width * kChannels;
             index < decoded.stride_words;
             ++index) {
            require(decoded.samples[y * decoded.stride_words + index] ==
                        kGuard,
                    "decode 写坏 RGBA stride padding");
        }
    }
}

void testOutOfRangeAndAllP010Words() {
    P010Storage extremes(2U, 2U);
    extremes.y[0] = pack(0U);
    extremes.y[1] = pack(1023U, 63U);
    extremes.y[extremes.y_stride_words] = pack(63U);
    extremes.y[extremes.y_stride_words + 1U] = pack(941U);
    extremes.cbcr[0] = pack(0U);
    extremes.cbcr[1] = pack(1023U, 17U);
    RgbaStorage decoded_extremes(2U, 2U);
    require(panostitchkit::convertP010Bt709LimitedToRgba16Float(
                extremes.view(), decoded_extremes.mutableView()).ok(),
            "越界 P010 decode 失败");
    for (std::size_t y = 0U; y < 2U; ++y) {
        for (std::size_t x = 0U; x < 2U; ++x) {
            requirePixelEquals(
                decoded_extremes,
                x,
                y,
                referenceDecode(
                    extremes.y[y * extremes.y_stride_words + x],
                    extremes.cbcr[0],
                    extremes.cbcr[1]),
                "越界 P010 clamp 错误");
        }
    }

    constexpr std::size_t kWordCount = 65536U;
    P010Storage all_y(kWordCount, 2U);
    fillNeutralChroma(&all_y);
    for (std::size_t value = 0U; value < kWordCount; ++value) {
        all_y.y[value] = static_cast<std::uint16_t>(value);
        all_y.y[all_y.y_stride_words + value] =
            static_cast<std::uint16_t>(value);
    }
    RgbaStorage decoded_y(kWordCount, 2U);
    require(panostitchkit::convertP010Bt709LimitedToRgba16Float(
                all_y.view(), decoded_y.mutableView()).ok(),
            "全部 Y storage word decode 失败");
    for (std::size_t value = 0U; value < kWordCount; ++value) {
        requirePixelEquals(
            decoded_y,
            value,
            0U,
            referenceDecode(
                static_cast<std::uint16_t>(value), pack(512U), pack(512U)),
            "Y 全位型不一致 value=" + std::to_string(value));
    }

    P010Storage all_chroma(kWordCount * 2U, 2U);
    std::fill(all_chroma.y.begin(), all_chroma.y.end(), pack(502U));
    for (std::size_t value = 0U; value < kWordCount; ++value) {
        all_chroma.cbcr[value * 2U] = static_cast<std::uint16_t>(value);
        all_chroma.cbcr[value * 2U + 1U] =
            static_cast<std::uint16_t>(value);
    }
    RgbaStorage decoded_chroma(kWordCount * 2U, 2U);
    require(panostitchkit::convertP010Bt709LimitedToRgba16Float(
                all_chroma.view(), decoded_chroma.mutableView()).ok(),
            "全部 CbCr storage word decode 失败");
    for (std::size_t value = 0U; value < kWordCount; ++value) {
        requirePixelEquals(
            decoded_chroma,
            value * 2U,
            0U,
            referenceDecode(
                pack(502U),
                static_cast<std::uint16_t>(value),
                static_cast<std::uint16_t>(value)),
            "CbCr 全位型不一致 value=" + std::to_string(value));
    }
}

void verifyEncodedAgainstReference(const RgbaStorage& input,
                                   const P010Storage& output,
                                   const std::string& label) {
    for (std::size_t y = 0U; y < input.height; y += 2U) {
        for (std::size_t x = 0U; x < input.width; x += 2U) {
            const ReferenceBlock expected = referenceEncodeBlock({{
                input.pixel(x, y),
                input.pixel(x + 1U, y),
                input.pixel(x, y + 1U),
                input.pixel(x + 1U, y + 1U),
            }});
            require(output.y[y * output.y_stride_words + x] ==
                        expected.y[0] &&
                    output.y[y * output.y_stride_words + x + 1U] ==
                        expected.y[1] &&
                    output.y[(y + 1U) * output.y_stride_words + x] ==
                        expected.y[2] &&
                    output.y[(y + 1U) * output.y_stride_words + x + 1U] ==
                        expected.y[3],
                    label + " Y block 不一致");
            require(output.cbcr[(y / 2U) * output.cbcr_stride_words + x] ==
                        expected.cb &&
                    output.cbcr[(y / 2U) * output.cbcr_stride_words +
                                x + 1U] == expected.cr,
                    label + " CbCr block 不一致");
        }
    }
}

void testAllHalfPatternsAndRandomAdversarial() {
    constexpr std::size_t kWordCount = 65536U;
    RgbaStorage all_half(kWordCount, 2U, 5U);
    for (std::size_t x = 0U; x < kWordCount; ++x) {
        const std::uint16_t value = static_cast<std::uint16_t>(x);
        std::uint16_t* row0 = all_half.pixel(x, 0U);
        std::uint16_t* row1 = all_half.pixel(x, 1U);
        row0[0] = value;
        row0[1] = static_cast<std::uint16_t>(value ^ 0xaaaaU);
        row0[2] = static_cast<std::uint16_t>(~value);
        row0[3] = value;
        row1[0] = static_cast<std::uint16_t>(value ^ 0x5555U);
        row1[1] = static_cast<std::uint16_t>(~value);
        row1[2] = value;
        row1[3] = static_cast<std::uint16_t>(~value);
    }
    P010Storage encoded(kWordCount, 2U, 3U, 7U);
    require(panostitchkit::convertRgba16FloatToP010Bt709Limited(
                all_half.view(), encoded.mutableView()).ok(),
            "RGBA half 全位型 encode 失败");
    verifyEncodedAgainstReference(all_half, encoded, "RGBA half 全位型");
    for (std::size_t y = 0U; y < encoded.height; ++y) {
        for (std::size_t x = 0U; x < encoded.width; ++x) {
            require((encoded.y[y * encoded.y_stride_words + x] & 0x3fU) ==
                        0U,
                    "Y 输出低 6 位非零");
        }
    }
    for (std::size_t x = 0U; x < encoded.width; ++x) {
        require((encoded.cbcr[x] & 0x3fU) == 0U,
                "CbCr 输出低 6 位非零");
    }

    std::uint64_t state = UINT64_C(0x71de3a91c5b7248f);
    const auto next = [&]() {
        state ^= state >> 12U;
        state ^= state << 25U;
        state ^= state >> 27U;
        return state * UINT64_C(2685821657736338717);
    };
    for (std::size_t trial = 0U; trial < 12U; ++trial) {
        P010Storage random_p010(34U, 18U, trial % 5U, (trial * 3U) % 7U);
        for (std::size_t y = 0U; y < random_p010.height; ++y) {
            for (std::size_t x = 0U; x < random_p010.width; ++x) {
                random_p010.y[y * random_p010.y_stride_words + x] =
                    static_cast<std::uint16_t>(next());
            }
        }
        for (std::size_t y = 0U; y < random_p010.height / 2U; ++y) {
            for (std::size_t x = 0U; x < random_p010.width; ++x) {
                random_p010.cbcr[y * random_p010.cbcr_stride_words + x] =
                    static_cast<std::uint16_t>(next());
            }
        }
        RgbaStorage random_decoded(34U, 18U, (trial * 5U) % 11U);
        require(panostitchkit::convertP010Bt709LimitedToRgba16Float(
                    random_p010.view(), random_decoded.mutableView()).ok(),
                "随机 P010 decode 失败");
        for (std::size_t y = 0U; y < random_p010.height; ++y) {
            for (std::size_t x = 0U; x < random_p010.width; ++x) {
                const std::size_t uv_x = x & ~std::size_t{1U};
                const std::uint16_t* uv = random_p010.cbcr.data() +
                    (y / 2U) * random_p010.cbcr_stride_words + uv_x;
                requirePixelEquals(
                    random_decoded,
                    x,
                    y,
                    referenceDecode(
                        random_p010.y[y * random_p010.y_stride_words + x],
                        uv[0],
                        uv[1]),
                    "随机 P010 decode oracle 不一致");
            }
        }

        RgbaStorage random_rgba(34U, 18U, (trial * 7U) % 13U);
        for (std::size_t y = 0U; y < random_rgba.height; ++y) {
            for (std::size_t x = 0U; x < random_rgba.width; ++x) {
                std::uint16_t* pixel = random_rgba.pixel(x, y);
                for (std::size_t channel = 0U;
                     channel < kChannels;
                     ++channel) {
                    pixel[channel] = static_cast<std::uint16_t>(next());
                }
            }
        }
        P010Storage random_encoded(34U, 18U, (trial * 2U) % 5U,
                                   (trial * 4U) % 9U);
        require(panostitchkit::convertRgba16FloatToP010Bt709Limited(
                    random_rgba.view(), random_encoded.mutableView()).ok(),
                "随机 RGBA encode 失败");
        verifyEncodedAgainstReference(
            random_rgba, random_encoded, "随机 RGBA encode oracle");
    }
}

void testRoundtripError() {
    constexpr std::size_t kWidth = 64U;
    constexpr std::size_t kHeight = 32U;
    RgbaStorage source(kWidth, kHeight);
    std::uint64_t state = UINT64_C(0xc61d329fe84705ab);
    const auto nextUnit = [&]() {
        state = state * UINT64_C(6364136223846793005) + 1U;
        return static_cast<float>((state >> 40U) & 0xffffU) / 65535.0F;
    };
    for (std::size_t y = 0U; y < kHeight; y += 2U) {
        for (std::size_t x = 0U; x < kWidth; x += 2U) {
            const float r = nextUnit();
            const float g = nextUnit();
            const float b = nextUnit();
            for (std::size_t dy = 0U; dy < 2U; ++dy) {
                for (std::size_t dx = 0U; dx < 2U; ++dx) {
                    setRgb(&source, x + dx, y + dy, r, g, b);
                }
            }
        }
    }
    P010Storage encoded(kWidth, kHeight);
    RgbaStorage decoded(kWidth, kHeight);
    require(panostitchkit::convertRgba16FloatToP010Bt709Limited(
                source.view(), encoded.mutableView()).ok(),
            "roundtrip 首次 encode 失败");
    require(panostitchkit::convertP010Bt709LimitedToRgba16Float(
                encoded.view(), decoded.mutableView()).ok(),
            "roundtrip decode 失败");

    double sum_error = 0.0;
    double maximum_error = 0.0;
    std::size_t error_count = 0U;
    for (std::size_t y = 0U; y < kHeight; ++y) {
        for (std::size_t x = 0U; x < kWidth; ++x) {
            for (std::size_t channel = 0U; channel < 3U; ++channel) {
                const double error = std::abs(
                    static_cast<double>(decodedChannel(
                        decoded, x, y, channel)) -
                    static_cast<double>(decodedChannel(
                        source, x, y, channel)));
                sum_error += error;
                maximum_error = std::max(maximum_error, error);
                ++error_count;
            }
        }
    }
    require(maximum_error <= 0.0040,
            "RGBA→P010→RGBA 最大误差超过 0.004");

    P010Storage reencoded(kWidth, kHeight);
    require(panostitchkit::convertRgba16FloatToP010Bt709Limited(
                decoded.view(), reencoded.mutableView()).ok(),
            "roundtrip 二次 encode 失败");
    std::uint32_t maximum_code_error = 0U;
    for (std::size_t y = 0U; y < kHeight; ++y) {
        for (std::size_t x = 0U; x < kWidth; ++x) {
            const std::uint32_t first =
                codeOf(encoded.y[y * encoded.y_stride_words + x]);
            const std::uint32_t second =
                codeOf(reencoded.y[y * reencoded.y_stride_words + x]);
            maximum_code_error = std::max(
                maximum_code_error,
                first > second ? first - second : second - first);
        }
    }
    for (std::size_t y = 0U; y < kHeight / 2U; ++y) {
        for (std::size_t x = 0U; x < kWidth; ++x) {
            const std::uint32_t first =
                codeOf(encoded.cbcr[y * encoded.cbcr_stride_words + x]);
            const std::uint32_t second = codeOf(
                reencoded.cbcr[y * reencoded.cbcr_stride_words + x]);
            maximum_code_error = std::max(
                maximum_code_error,
                first > second ? first - second : second - first);
        }
    }
    require(maximum_code_error <= 1U,
            "P010→RGBA→P010 code 漂移超过 1");
    std::cout << std::fixed << std::setprecision(7)
              << "roundtrip_mean_rgb_error="
              << sum_error / static_cast<double>(error_count)
              << " max_rgb_error=" << maximum_error
              << " max_code_error=" << maximum_code_error << '\n';
}

std::uint64_t checksum(const std::vector<std::uint16_t>& values) noexcept {
    std::uint64_t hash = UINT64_C(1469598103934665603);
    const std::size_t stride = std::max<std::size_t>(
        1U, values.size() / 4096U);
    for (std::size_t index = 0U; index < values.size(); index += stride) {
        hash ^= values[index];
        hash *= UINT64_C(1099511628211);
    }
    return hash;
}

void runBenchmark(std::size_t width,
                  std::size_t height,
                  std::size_t iterations) {
    P010Storage p010(width, height);
    for (std::size_t y = 0U; y < height; ++y) {
        for (std::size_t x = 0U; x < width; ++x) {
            p010.y[y * p010.y_stride_words + x] = pack(
                64U + static_cast<std::uint32_t>(
                    (x * 17U + y * 29U) % 877U));
        }
    }
    for (std::size_t y = 0U; y < height / 2U; ++y) {
        for (std::size_t x = 0U; x < width; x += 2U) {
            p010.cbcr[y * p010.cbcr_stride_words + x] = pack(
                64U + static_cast<std::uint32_t>(
                    (x * 13U + y * 31U) % 897U));
            p010.cbcr[y * p010.cbcr_stride_words + x + 1U] = pack(
                64U + static_cast<std::uint32_t>(
                    (x * 23U + y * 11U) % 897U));
        }
    }
    RgbaStorage rgba(width, height);
    require(panostitchkit::convertP010Bt709LimitedToRgba16Float(
                p010.view(), rgba.mutableView()).ok(),
            "benchmark decode 预热失败");
    require(panostitchkit::convertRgba16FloatToP010Bt709Limited(
                rgba.view(), p010.mutableView()).ok(),
            "benchmark encode 预热失败");

    const auto measure = [&](const char* label, const auto& operation) {
        const Clock::time_point begin = Clock::now();
        for (std::size_t iteration = 0U;
             iteration < iterations;
             ++iteration) {
            require(operation().ok(), std::string(label) + " 失败");
        }
        const Clock::time_point end = Clock::now();
        const double mean_seconds =
            std::chrono::duration<double>(end - begin).count() /
            static_cast<double>(iterations);
        const double pixels = static_cast<double>(width * height);
        std::cout << std::left << std::setw(28) << label
                  << std::right << std::fixed << std::setprecision(3)
                  << " mean_ms=" << mean_seconds * 1000.0
                  << " MPix/s=" << pixels / 1.0e6 / mean_seconds
                  << " logical_GB/s=" << pixels * 11.0 / 1.0e9 /
                         mean_seconds
                  << '\n';
    };
    measure("p010_to_rgba16float", [&]() {
        return panostitchkit::convertP010Bt709LimitedToRgba16Float(
            p010.view(), rgba.mutableView());
    });
    measure("rgba16float_to_p010", [&]() {
        return panostitchkit::convertRgba16FloatToP010Bt709Limited(
            rgba.view(), p010.mutableView());
    });
    std::cout << "benchmark=" << width << 'x' << height
              << " iterations=" << iterations
              << " rgba_checksum=0x" << std::hex << checksum(rgba.samples)
              << " p010_checksum=0x" << checksum(p010.y)
              << std::dec << '\n';
}

}  // namespace

int main(int argc, char** argv) {
    try {
        enum class Benchmark { none, quick, eight_k };
        Benchmark benchmark = Benchmark::none;
        if (argc == 2 && std::string(argv[1]) == "--benchmark") {
            benchmark = Benchmark::quick;
        } else if (argc == 2 &&
                   std::string(argv[1]) == "--benchmark-8k") {
            benchmark = Benchmark::eight_k;
        } else if (argc != 1) {
            std::cerr << "用法: " << argv[0]
                      << " [--benchmark|--benchmark-8k]\n";
            return 2;
        }

        testParameterBlock();
        testValidationAndBounds();
        testRoundingModeIsolation();
        testBlackWhiteGrayAndPrimaryColors();
        testChromaDownsampleAndPadding();
        testOutOfRangeAndAllP010Words();
        testAllHalfPatternsAndRandomAdversarial();
        testRoundtripError();
        std::cout << "P010 BT.709 limited oracle tests passed\n";
        if (benchmark == Benchmark::quick) {
            runBenchmark(1920U, 1080U, 5U);
        } else if (benchmark == Benchmark::eight_k) {
            runBenchmark(7680U, 3840U, 1U);
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "P010 BT.709 limited oracle test failed: "
                  << error.what() << '\n';
        return 1;
    }
}
