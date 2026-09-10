#include "pano/platforms/host/p010_bt709.hpp"

#include <algorithm>
#include <cfenv>
#include <cmath>

#include "pano/core/half.hpp"

namespace pano::platforms::host {
namespace {

constexpr std::size_t kChannels = 4;
constexpr std::size_t kBytesPerRgbaPixel = kChannels * sizeof(std::uint16_t);

constexpr Bt709LimitedParameters kParameters{
    // [Y, Cb, Cr] → R/G/B。第四项只用于 float4 对齐。
    {{1.0F, 0.0F, 1.5748F, 0.0F}},
    {{1.0F, -0.1873242729306488F, -0.46812427293064884F, 0.0F}},
    {{1.0F, 1.8556F, 0.0F, 0.0F}},
    // [R, G, B] → Y/Cb/Cr。
    {{0.2126F, 0.7152F, 0.0722F, 0.0F}},
    {{-0.11457210605733996F, -0.38542789394266F, 0.5F, 0.0F}},
    {{0.5F, -0.45415290830581656F, -0.04584709169418339F, 0.0F}},
    {{64.0F, 1.0F / 876.0F, 512.0F, 1.0F / 896.0F}},
    {{64.0F, 876.0F, 512.0F, 896.0F}},
    {{64.0F, 940.0F, 64.0F, 960.0F}},
    {{6U, 0x3ffU, 0U, 0U}},
};

// 批处理期间把舍入模式固定为 FE_TONEAREST，返回前恢复。
// 浮点环境是线程局部的：宿主线程若改过舍入模式，量化结果会随之改变，
// 于是同一份输入在不同调用栈下得到不同位型。
class ScopedNearestRounding {
public:
    ScopedNearestRounding() noexcept : saved_(std::fegetround()) {
        if (saved_ != FE_TONEAREST) {
            applied_ = std::fesetround(FE_TONEAREST) == 0;
        } else {
            applied_ = true;
        }
    }
    ~ScopedNearestRounding() {
        if (saved_ != FE_TONEAREST && applied_) {
            (void)std::fesetround(saved_);
        }
    }
    ScopedNearestRounding(const ScopedNearestRounding&) = delete;
    ScopedNearestRounding& operator=(const ScopedNearestRounding&) = delete;

    bool applied() const noexcept { return applied_; }

private:
    int saved_;
    bool applied_ = false;
};

// 固定的点积顺序，GPU 端使用同一顺序。改动它会改变最低位。
float dot3(const std::array<float, 4>& row, float first, float second,
           float third) noexcept {
    return std::fma(row[2], third, std::fma(row[1], second, row[0] * first));
}

float clampUnit(float value) noexcept {
    // NaN 的比较全为假，因此这个顺序把 NaN 归到 0。
    if (std::isnan(value) || value <= 0.0F) return 0.0F;
    if (value >= 1.0F) return 1.0F;
    return value;
}

std::uint32_t quantizeCode(float value, float offset, float scale,
                           float minimum, float maximum) noexcept {
    const float code =
        std::max(minimum, std::min(maximum, std::fma(value, scale, offset)));
    return static_cast<std::uint32_t>(std::floor(code + 0.5F));
}

std::uint16_t packP010(std::uint32_t code) noexcept {
    return static_cast<std::uint16_t>((code & kParameters.storage[1])
                                      << kParameters.storage[0]);
}

std::uint32_t unpackP010(std::uint16_t sample) noexcept {
    return static_cast<std::uint32_t>(sample) >> kParameters.storage[0];
}

Error dimensionError(const char* what) {
    return makeError(domain::platform, ErrorCode::invalidArgument, what);
}

// 检查 rowCount 行、每行 bytesPerRow 字节是否落在 span 内。
Status validatePlaneExtent(std::size_t sizeBytes, std::size_t rowStrideBytes,
                           std::size_t bytesPerRow, std::size_t rowCount,
                           const char* what) {
    if (bytesPerRow == 0 || rowCount == 0) return dimensionError(what);
    if (rowStrideBytes < bytesPerRow) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "row stride 小于一行的有效字节数")
            .with("plane", what);
    }
    // 最后一行只需要 bytesPerRow，不必占满一个 stride。
    const std::size_t required = rowStrideBytes * (rowCount - 1) + bytesPerRow;
    if (sizeBytes < required) {
        return makeError(domain::platform, ErrorCode::outOfBounds,
                         "plane 范围不足以容纳全部行")
            .with("plane", what)
            .with("requiredBytes", std::to_string(required))
            .with("actualBytes", std::to_string(sizeBytes));
    }
    return success();
}

Status validateDimensions(std::uint32_t width, std::uint32_t height) {
    // 4:2:0 要求宽高均为非零偶数，否则 2×2 block 不完整。
    if (width == 0 || height == 0) return dimensionError("宽高必须非零");
    if ((width % 2) != 0 || (height % 2) != 0) {
        return dimensionError("P010 4:2:0 要求宽高均为偶数");
    }
    return success();
}

bool overlaps(const void* firstBegin, std::size_t firstBytes,
              const void* secondBegin, std::size_t secondBytes) noexcept {
    const auto* a = static_cast<const std::byte*>(firstBegin);
    const auto* b = static_cast<const std::byte*>(secondBegin);
    return a < b + secondBytes && b < a + firstBytes;
}

}  // namespace

const Bt709LimitedParameters& bt709LimitedParameters() noexcept {
    return kParameters;
}

Status ConstP010Image::validate() const {
    Status dimensions = validateDimensions(width, height);
    if (!dimensions) return dimensions;
    Status lumaExtent = validatePlaneExtent(
        luma.data.size_bytes(), luma.rowStrideBytes,
        static_cast<std::size_t>(width) * sizeof(std::uint16_t), height,
        "luma");
    if (!lumaExtent) return lumaExtent;
    return validatePlaneExtent(
        chroma.data.size_bytes(), chroma.rowStrideBytes,
        static_cast<std::size_t>(width) * sizeof(std::uint16_t), height / 2,
        "chroma");
}

Status P010Image::validate() const {
    return ConstP010Image{width, height,
                          ConstPlaneView{luma.data, luma.rowStrideBytes},
                          ConstPlaneView{chroma.data, chroma.rowStrideBytes}}
        .validate();
}

Status ConstRgba16FloatImage::validate() const {
    Status dimensions = validateDimensions(width, height);
    if (!dimensions) return dimensions;
    return validatePlaneExtent(data.size_bytes(), rowStrideBytes,
                               static_cast<std::size_t>(width) *
                                   kBytesPerRgbaPixel,
                               height, "rgba");
}

Status Rgba16FloatImage::validate() const {
    return ConstRgba16FloatImage{data, width, height, rowStrideBytes}
        .validate();
}

Status convertP010ToRgba16Float(const ConstP010Image& input,
                                const Rgba16FloatImage& output) {
    Status inputValid = input.validate();
    if (!inputValid) return inputValid;
    Status outputValid = output.validate();
    if (!outputValid) return outputValid;
    if (input.width != output.width || input.height != output.height) {
        return dimensionError("输入与输出尺寸必须相同");
    }
    if (overlaps(input.luma.data.data(), input.luma.data.size_bytes(),
                 output.data.data(), output.data.size_bytes()) ||
        overlaps(input.chroma.data.data(), input.chroma.data.size_bytes(),
                 output.data.data(), output.data.size_bytes())) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "P010 plane 与 RGBA buffer 不能重叠");
    }

    const ScopedNearestRounding rounding;
    if (!rounding.applied()) {
        return makeError(domain::platform, ErrorCode::unsupported,
                         "当前平台无法为 P010 decode 设置 FE_TONEAREST");
    }

    const auto* lumaBytes =
        reinterpret_cast<const std::byte*>(input.luma.data.data());
    const auto* chromaBytes =
        reinterpret_cast<const std::byte*>(input.chroma.data.data());
    auto* outputBytes = reinterpret_cast<std::byte*>(output.data.data());

    for (std::uint32_t y = 0; y < input.height; ++y) {
        const auto* lumaRow = reinterpret_cast<const std::uint16_t*>(
            lumaBytes + static_cast<std::size_t>(y) * input.luma.rowStrideBytes);
        const auto* chromaRow = reinterpret_cast<const std::uint16_t*>(
            chromaBytes +
            static_cast<std::size_t>(y / 2) * input.chroma.rowStrideBytes);
        auto* destinationRow = reinterpret_cast<std::uint16_t*>(
            outputBytes + static_cast<std::size_t>(y) * output.rowStrideBytes);

        for (std::uint32_t x = 0; x < input.width; ++x) {
            const std::uint32_t lumaCode = std::clamp(
                unpackP010(lumaRow[x]),
                static_cast<std::uint32_t>(kParameters.codeLimits[0]),
                static_cast<std::uint32_t>(kParameters.codeLimits[1]));
            // 每个交错 CbCr 对直接复制给 2×2 block，不做插值。
            const std::uint32_t chromaIndex = (x / 2) * 2;
            const std::uint32_t cbCode = std::clamp(
                unpackP010(chromaRow[chromaIndex]),
                static_cast<std::uint32_t>(kParameters.codeLimits[2]),
                static_cast<std::uint32_t>(kParameters.codeLimits[3]));
            const std::uint32_t crCode = std::clamp(
                unpackP010(chromaRow[chromaIndex + 1]),
                static_cast<std::uint32_t>(kParameters.codeLimits[2]),
                static_cast<std::uint32_t>(kParameters.codeLimits[3]));

            const float luma =
                (static_cast<float>(lumaCode) - kParameters.decodeCode[0]) *
                kParameters.decodeCode[1];
            const float cb =
                (static_cast<float>(cbCode) - kParameters.decodeCode[2]) *
                kParameters.decodeCode[3];
            const float cr =
                (static_cast<float>(crCode) - kParameters.decodeCode[2]) *
                kParameters.decodeCode[3];

            std::uint16_t* pixel = destinationRow + x * kChannels;
            pixel[0] = encodeBinary16(
                clampUnit(dot3(kParameters.ycbcrToR, luma, cb, cr)));
            pixel[1] = encodeBinary16(
                clampUnit(dot3(kParameters.ycbcrToG, luma, cb, cr)));
            pixel[2] = encodeBinary16(
                clampUnit(dot3(kParameters.ycbcrToB, luma, cb, cr)));
            pixel[3] = encodeBinary16(1.0F);
        }
    }
    return success();
}

Status convertRgba16FloatToP010(const ConstRgba16FloatImage& input,
                                const P010Image& output) {
    Status inputValid = input.validate();
    if (!inputValid) return inputValid;
    Status outputValid = output.validate();
    if (!outputValid) return outputValid;
    if (input.width != output.width || input.height != output.height) {
        return dimensionError("输入与输出尺寸必须相同");
    }
    if (overlaps(input.data.data(), input.data.size_bytes(),
                 output.luma.data.data(), output.luma.data.size_bytes()) ||
        overlaps(input.data.data(), input.data.size_bytes(),
                 output.chroma.data.data(), output.chroma.data.size_bytes())) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "RGBA buffer 与 P010 plane 不能重叠");
    }

    const ScopedNearestRounding rounding;
    if (!rounding.applied()) {
        return makeError(domain::platform, ErrorCode::unsupported,
                         "当前平台无法为 P010 encode 设置 FE_TONEAREST");
    }

    const auto* inputBytes =
        reinterpret_cast<const std::byte*>(input.data.data());
    auto* lumaBytes = reinterpret_cast<std::byte*>(output.luma.data.data());
    auto* chromaBytes = reinterpret_cast<std::byte*>(output.chroma.data.data());

    const auto rgbAt = [&](std::uint32_t x, std::uint32_t y) {
        const auto* row = reinterpret_cast<const std::uint16_t*>(
            inputBytes + static_cast<std::size_t>(y) * input.rowStrideBytes);
        const std::uint16_t* pixel = row + x * kChannels;
        struct Rgb {
            float r;
            float g;
            float b;
        };
        // alpha 被忽略。
        return Rgb{clampUnit(decodeBinary16(pixel[0])),
                   clampUnit(decodeBinary16(pixel[1])),
                   clampUnit(decodeBinary16(pixel[2]))};
    };

    for (std::uint32_t blockY = 0; blockY < output.height; blockY += 2) {
        auto* chromaRow = reinterpret_cast<std::uint16_t*>(
            chromaBytes +
            static_cast<std::size_t>(blockY / 2) * output.chroma.rowStrideBytes);

        for (std::uint32_t blockX = 0; blockX < output.width; blockX += 2) {
            float cbSum[4];
            float crSum[4];
            std::size_t corner = 0;
            for (std::uint32_t dy = 0; dy < 2; ++dy) {
                auto* lumaRow = reinterpret_cast<std::uint16_t*>(
                    lumaBytes + static_cast<std::size_t>(blockY + dy) *
                                    output.luma.rowStrideBytes);
                for (std::uint32_t dx = 0; dx < 2; ++dx) {
                    const auto rgb = rgbAt(blockX + dx, blockY + dy);
                    // Y 独立量化。
                    const float luma =
                        dot3(kParameters.rgbToY, rgb.r, rgb.g, rgb.b);
                    lumaRow[blockX + dx] = packP010(quantizeCode(
                        luma, kParameters.encodeCode[0],
                        kParameters.encodeCode[1], kParameters.codeLimits[0],
                        kParameters.codeLimits[1]));
                    // Cb/Cr 先收集未量化值，整块平均后再量化。
                    cbSum[corner] =
                        dot3(kParameters.rgbToCb, rgb.r, rgb.g, rgb.b);
                    crSum[corner] =
                        dot3(kParameters.rgbToCr, rgb.r, rgb.g, rgb.b);
                    ++corner;
                }
            }
            // 求和顺序固定为 ((c00+c01)+(c10+c11))*0.25，换顺序会改变最低位。
            const float cb = ((cbSum[0] + cbSum[1]) + (cbSum[2] + cbSum[3])) *
                0.25F;
            const float cr = ((crSum[0] + crSum[1]) + (crSum[2] + crSum[3])) *
                0.25F;
            const std::uint32_t chromaIndex = blockX;
            chromaRow[chromaIndex] = packP010(quantizeCode(
                cb, kParameters.encodeCode[2], kParameters.encodeCode[3],
                kParameters.codeLimits[2], kParameters.codeLimits[3]));
            chromaRow[chromaIndex + 1] = packP010(quantizeCode(
                cr, kParameters.encodeCode[2], kParameters.encodeCode[3],
                kParameters.codeLimits[2], kParameters.codeLimits[3]));
        }
    }
    return success();
}

}  // namespace pano::platforms::host
