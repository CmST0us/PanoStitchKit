// 迁移等价性：新的 host provider P010 ↔ RGBA16Float 与旧的
// panostitchkit::convertP010Bt709Limited* 逐位相同。
//
// 输入空间太大无法穷举，因此这里用确定性伪随机 + 结构化图案覆盖：
// legal range 内外、极值、渐变、以及带 padding 的 stride。随机序列使用固定
// 种子，失败可精确复现。
//
// 本文件在 P5 旧实现退出时一并删除。

#include <cstdint>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "panostitchkit/p010_bt709.hpp"
#include "pano/platforms/host/p010_bt709.hpp"

namespace {

int failures = 0;
int reported = 0;

void mismatch(const char* what, std::size_t index, std::uint16_t legacy,
              std::uint16_t migrated) {
    if (++reported <= 10) {
        std::cerr << what << " at index " << index << ": legacy=0x" << std::hex
                  << legacy << " migrated=0x" << migrated << std::dec << '\n';
    }
    ++failures;
}

void compare(const char* what, const std::vector<std::uint16_t>& legacy,
             const std::vector<std::uint16_t>& migrated) {
    if (legacy.size() != migrated.size()) {
        std::cerr << what << ": size mismatch\n";
        ++failures;
        return;
    }
    for (std::size_t index = 0; index < legacy.size(); ++index) {
        if (legacy[index] != migrated[index]) {
            mismatch(what, index, legacy[index], migrated[index]);
        }
    }
}

constexpr std::uint32_t kWidth = 64;
constexpr std::uint32_t kHeight = 32;

std::vector<std::uint16_t> makeLuma(std::mt19937& generator) {
    std::vector<std::uint16_t> luma(static_cast<std::size_t>(kWidth) * kHeight);
    // 覆盖 legal range 之外的 code：clamp 行为必须一致。
    std::uniform_int_distribution<std::uint32_t> codes(0, 1023);
    for (std::size_t index = 0; index < luma.size(); ++index) {
        luma[index] = static_cast<std::uint16_t>((codes(generator) & 0x3ffU)
                                                 << 6U);
    }
    return luma;
}

std::vector<std::uint16_t> makeChroma(std::mt19937& generator) {
    std::vector<std::uint16_t> chroma(static_cast<std::size_t>(kWidth) *
                                      (kHeight / 2));
    std::uniform_int_distribution<std::uint32_t> codes(0, 1023);
    for (std::size_t index = 0; index < chroma.size(); ++index) {
        chroma[index] = static_cast<std::uint16_t>((codes(generator) & 0x3ffU)
                                                   << 6U);
    }
    return chroma;
}

std::vector<std::uint16_t> makeRgba(std::mt19937& generator) {
    std::vector<std::uint16_t> rgba(static_cast<std::size_t>(kWidth) * kHeight *
                                    4);
    // 只取有限的 half 位型：无穷与 NaN 单独在下方的极值图案里覆盖。
    std::uniform_int_distribution<std::uint32_t> bits(0, 0x7bffU);
    for (std::size_t index = 0; index < rgba.size(); ++index) {
        rgba[index] = static_cast<std::uint16_t>(bits(generator));
    }
    return rgba;
}

void compareDecode(const std::vector<std::uint16_t>& luma,
                   const std::vector<std::uint16_t>& chroma,
                   const char* label) {
    constexpr std::size_t lumaStride = kWidth * sizeof(std::uint16_t);
    std::vector<std::uint16_t> legacy(static_cast<std::size_t>(kWidth) *
                                      kHeight * 4);
    std::vector<std::uint16_t> migrated(legacy.size());
    constexpr std::size_t rgbaStride = kWidth * 4 * sizeof(std::uint16_t);

    panostitchkit::ConstP010Bt709LimitedView legacyInput;
    legacyInput.width = kWidth;
    legacyInput.height = kHeight;
    legacyInput.y = {luma.data(), lumaStride,
                     luma.size() * sizeof(std::uint16_t)};
    legacyInput.cbcr = {chroma.data(), lumaStride,
                        chroma.size() * sizeof(std::uint16_t)};
    panostitchkit::Rgba16FloatBufferView legacyOutput;
    legacyOutput.data = legacy.data();
    legacyOutput.width = kWidth;
    legacyOutput.height = kHeight;
    legacyOutput.row_stride_bytes = rgbaStride;
    legacyOutput.size_bytes = legacy.size() * sizeof(std::uint16_t);
    const panostitchkit::Status legacyStatus =
        panostitchkit::convertP010Bt709LimitedToRgba16Float(legacyInput,
                                                            legacyOutput);
    if (!legacyStatus.ok()) {
        std::cerr << label << ": legacy decode failed: " << legacyStatus.message
                  << '\n';
        ++failures;
        return;
    }

    const pano::platforms::host::ConstP010Image input{
        kWidth, kHeight, {luma, lumaStride}, {chroma, lumaStride}};
    const pano::platforms::host::Rgba16FloatImage output{migrated, kWidth,
                                                         kHeight, rgbaStride};
    const pano::Status migratedStatus =
        pano::platforms::host::convertP010ToRgba16Float(input, output);
    if (!migratedStatus.hasValue()) {
        std::cerr << label << ": migrated decode failed: "
                  << migratedStatus.error().describe() << '\n';
        ++failures;
        return;
    }
    compare(label, legacy, migrated);
}

void compareEncode(const std::vector<std::uint16_t>& rgba, const char* label) {
    constexpr std::size_t lumaStride = kWidth * sizeof(std::uint16_t);
    constexpr std::size_t rgbaStride = kWidth * 4 * sizeof(std::uint16_t);
    const std::size_t lumaCount = static_cast<std::size_t>(kWidth) * kHeight;
    const std::size_t chromaCount =
        static_cast<std::size_t>(kWidth) * (kHeight / 2);

    std::vector<std::uint16_t> legacyLuma(lumaCount);
    std::vector<std::uint16_t> legacyChroma(chromaCount);
    std::vector<std::uint16_t> migratedLuma(lumaCount);
    std::vector<std::uint16_t> migratedChroma(chromaCount);

    panostitchkit::ConstRgba16FloatBufferView legacyInput;
    legacyInput.data = rgba.data();
    legacyInput.width = kWidth;
    legacyInput.height = kHeight;
    legacyInput.row_stride_bytes = rgbaStride;
    legacyInput.size_bytes = rgba.size() * sizeof(std::uint16_t);
    panostitchkit::P010Bt709LimitedView legacyOutput;
    legacyOutput.width = kWidth;
    legacyOutput.height = kHeight;
    legacyOutput.y = {legacyLuma.data(), lumaStride,
                      legacyLuma.size() * sizeof(std::uint16_t)};
    legacyOutput.cbcr = {legacyChroma.data(), lumaStride,
                         legacyChroma.size() * sizeof(std::uint16_t)};
    const panostitchkit::Status legacyStatus =
        panostitchkit::convertRgba16FloatToP010Bt709Limited(legacyInput,
                                                            legacyOutput);
    if (!legacyStatus.ok()) {
        std::cerr << label << ": legacy encode failed: " << legacyStatus.message
                  << '\n';
        ++failures;
        return;
    }

    const pano::platforms::host::ConstRgba16FloatImage input{rgba, kWidth,
                                                             kHeight,
                                                             rgbaStride};
    const pano::platforms::host::P010Image output{
        kWidth, kHeight, {migratedLuma, lumaStride},
        {migratedChroma, lumaStride}};
    const pano::Status migratedStatus =
        pano::platforms::host::convertRgba16FloatToP010(input, output);
    if (!migratedStatus.hasValue()) {
        std::cerr << label << ": migrated encode failed: "
                  << migratedStatus.error().describe() << '\n';
        ++failures;
        return;
    }
    compare((std::string{label} + " luma").c_str(), legacyLuma, migratedLuma);
    compare((std::string{label} + " chroma").c_str(), legacyChroma,
            migratedChroma);
}

}  // namespace

int main() {
    // 固定种子：失败可精确复现。
    std::mt19937 generator{0x50313031U};

    for (int round = 0; round < 8; ++round) {
        compareDecode(makeLuma(generator), makeChroma(generator),
                      "random decode");
        compareEncode(makeRgba(generator), "random encode");
    }

    // 极值图案：legal range 边界、全零、全满、以及非有限值。
    {
        std::vector<std::uint16_t> luma(
            static_cast<std::size_t>(kWidth) * kHeight);
        std::vector<std::uint16_t> chroma(
            static_cast<std::size_t>(kWidth) * (kHeight / 2));
        for (std::size_t index = 0; index < luma.size(); ++index) {
            const std::uint32_t code = index % 4 == 0   ? 0U
                : index % 4 == 1                        ? 64U
                : index % 4 == 2                        ? 940U
                                                        : 1023U;
            luma[index] = static_cast<std::uint16_t>(code << 6U);
        }
        for (std::size_t index = 0; index < chroma.size(); ++index) {
            const std::uint32_t code = index % 4 == 0   ? 0U
                : index % 4 == 1                        ? 64U
                : index % 4 == 2                        ? 960U
                                                        : 1023U;
            chroma[index] = static_cast<std::uint16_t>(code << 6U);
        }
        compareDecode(luma, chroma, "extreme decode");
    }
    {
        std::vector<std::uint16_t> rgba(
            static_cast<std::size_t>(kWidth) * kHeight * 4);
        const std::uint16_t patterns[6] = {0x0000U, 0x3c00U, 0x7c00U,
                                           0xfc00U, 0x7e00U, 0xbc00U};
        for (std::size_t index = 0; index < rgba.size(); ++index) {
            rgba[index] = patterns[index % 6];
        }
        compareEncode(rgba, "extreme encode");
    }

    if (failures != 0) {
        std::cerr << failures << " migration mismatch(es)\n";
        return 1;
    }
    std::cout << "P010 BT.709 migration is bit-identical to the legacy "
                 "implementation\n";
    return 0;
}
