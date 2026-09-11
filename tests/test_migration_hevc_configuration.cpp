// 迁移等价性对照：新的 hevc 容器插件与旧的 panostitchkit::*Hevc* 逐字节相同。
//
// hvcC 是**按构造**的格式，不是数值管线，所以对照方式与算法迁移不同：两边跑
// 同一批输入，比较字节输出**以及拒绝行为**。只比较成功路径是不够的——严格解析
// 的价值全在拒绝上，两边对同一份坏数据必须给出同样的判断。
//
// 输入用确定性伪随机生成，失败可精确复现。本文件在 P5 旧实现退出时一并删除。

#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "panostitchkit/hevc_configuration.hpp"

#include "pano/containers/hevc/configuration.hpp"

namespace {

int failures = 0;
int reported = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        if (reported < 20) std::printf("  [FAIL] %s\n", what.c_str());
        ++reported;
        ++failures;
    }
}

std::vector<std::uint8_t> randomNal(std::mt19937& rng, std::uint8_t type,
                                    std::size_t bytes) {
    std::vector<std::uint8_t> unit(bytes);
    unit[0] = static_cast<std::uint8_t>(type << 1U);
    unit[1] = 1U;
    std::uniform_int_distribution<unsigned> byteValue(0, 255);
    for (std::size_t index = 2; index < bytes; ++index) {
        unit[index] = static_cast<std::uint8_t>(byteValue(rng));
    }
    return unit;
}

struct Pair {
    panostitchkit::HevcDecoderConfigurationRecord legacy;
    pano::containers::hevc::DecoderConfigurationRecord migrated;
};

// 同一组取值填进两种结构。字段是逐个抄的，不是 memcpy——两边的成员命名不同，
// 靠编译器保证一个都不漏：漏掉的那个会保持默认值，随机取值下必然对不上。
Pair makePair(std::mt19937& rng) {
    std::uniform_int_distribution<unsigned> small(0, 3);
    std::uniform_int_distribution<unsigned> byteValue(0, 255);
    std::uniform_int_distribution<unsigned> level(30, 186);
    std::uniform_int_distribution<unsigned> nalCount(1, 3);
    std::uniform_int_distribution<unsigned> nalSize(2, 64);
    static const std::uint8_t kLengthSizes[] = {1, 2, 4};

    Pair pair;
    const unsigned profileSpace = small(rng);
    const bool tier = (byteValue(rng) & 1U) != 0U;
    const unsigned profileIdc = small(rng) + 1U;
    const std::uint32_t compat = (static_cast<std::uint32_t>(byteValue(rng)) << 24U) |
                                 (static_cast<std::uint32_t>(byteValue(rng)) << 16U);
    std::array<std::uint8_t, 6> constraints{};
    for (auto& value : constraints) value = static_cast<std::uint8_t>(byteValue(rng));
    const unsigned levelIdc = level(rng);
    const unsigned minSeg = byteValue(rng) & 0x0FFFU;
    const unsigned parallelism = small(rng);
    const unsigned chroma = small(rng);
    const unsigned lumaDepth = small(rng);
    const unsigned chromaDepth = small(rng);
    const unsigned frameRate = byteValue(rng) * 7U;
    const unsigned constantRate = small(rng);
    const unsigned layers = small(rng) + 1U;
    const bool nested = (byteValue(rng) & 1U) != 0U;
    const std::uint8_t lengthSize = kLengthSizes[small(rng) % 3U];

    pair.legacy.profile_space = static_cast<std::uint8_t>(profileSpace);
    pair.legacy.tier_flag = tier;
    pair.legacy.profile_idc = static_cast<std::uint8_t>(profileIdc);
    pair.legacy.profile_compatibility_flags = compat;
    pair.legacy.constraint_indicator_flags = constraints;
    pair.legacy.level_idc = static_cast<std::uint8_t>(levelIdc);
    pair.legacy.min_spatial_segmentation_idc = static_cast<std::uint16_t>(minSeg);
    pair.legacy.parallelism_type = static_cast<std::uint8_t>(parallelism);
    pair.legacy.chroma_format_idc = static_cast<std::uint8_t>(chroma);
    pair.legacy.bit_depth_luma_minus8 = static_cast<std::uint8_t>(lumaDepth);
    pair.legacy.bit_depth_chroma_minus8 = static_cast<std::uint8_t>(chromaDepth);
    pair.legacy.average_frame_rate = static_cast<std::uint16_t>(frameRate);
    pair.legacy.constant_frame_rate = static_cast<std::uint8_t>(constantRate);
    pair.legacy.num_temporal_layers = static_cast<std::uint8_t>(layers);
    pair.legacy.temporal_id_nested = nested;
    pair.legacy.nal_length_size = lengthSize;

    pair.migrated.profileSpace = static_cast<std::uint8_t>(profileSpace);
    pair.migrated.tierFlag = tier;
    pair.migrated.profileIdc = static_cast<std::uint8_t>(profileIdc);
    pair.migrated.profileCompatibilityFlags = compat;
    pair.migrated.constraintIndicatorFlags = constraints;
    pair.migrated.levelIdc = static_cast<std::uint8_t>(levelIdc);
    pair.migrated.minSpatialSegmentationIdc = static_cast<std::uint16_t>(minSeg);
    pair.migrated.parallelismType = static_cast<std::uint8_t>(parallelism);
    pair.migrated.chromaFormatIdc = static_cast<std::uint8_t>(chroma);
    pair.migrated.bitDepthLumaMinus8 = static_cast<std::uint8_t>(lumaDepth);
    pair.migrated.bitDepthChromaMinus8 = static_cast<std::uint8_t>(chromaDepth);
    pair.migrated.averageFrameRate = static_cast<std::uint16_t>(frameRate);
    pair.migrated.constantFrameRate = static_cast<std::uint8_t>(constantRate);
    pair.migrated.numTemporalLayers = static_cast<std::uint8_t>(layers);
    pair.migrated.temporalIdNested = nested;
    pair.migrated.nalLengthSize = lengthSize;

    for (const std::uint8_t type : {std::uint8_t{32}, std::uint8_t{33},
                                    std::uint8_t{34}}) {
        const bool completeness = (byteValue(rng) & 1U) != 0U;
        const unsigned count = nalCount(rng);
        std::vector<std::vector<std::uint8_t>> units;
        for (unsigned index = 0; index < count; ++index) {
            units.push_back(randomNal(rng, type, nalSize(rng)));
        }
        pair.legacy.arrays.push_back({completeness, type, units});
        pair.migrated.arrays.push_back({completeness, type, units});
    }
    return pair;
}

}  // namespace

int main() {
    constexpr unsigned kTrials = 400;
    std::mt19937 rng(0x48455643U);  // "HEVC"
    unsigned built = 0;
    unsigned parsed = 0;

    for (unsigned trial = 0; trial < kTrials; ++trial) {
        const Pair pair = makePair(rng);
        const std::string tag = "trial " + std::to_string(trial);

        auto legacyBytes =
            panostitchkit::buildHevcDecoderConfigurationRecord(pair.legacy);
        auto migratedBytes =
            pano::containers::hevc::buildConfigurationRecord(pair.migrated);
        check(legacyBytes.ok() == migratedBytes.operator bool(),
              tag + "：生成的成败判断一致");
        if (!legacyBytes.ok() || !migratedBytes) continue;
        check(legacyBytes.value() == migratedBytes.value(),
              tag + "：生成的字节逐字节相同");
        ++built;

        // 解析回来：两边的字段必须一致。
        auto legacyBack = panostitchkit::parseHevcDecoderConfigurationRecord(
            migratedBytes.value());
        auto migratedBack =
            pano::containers::hevc::parseConfigurationRecord(legacyBytes.value());
        check(legacyBack.ok() == migratedBack.operator bool(),
              tag + "：解析的成败判断一致");
        if (!legacyBack.ok() || !migratedBack) continue;
        ++parsed;
        const auto& a = legacyBack.value();
        const auto& b = migratedBack.value();
        check(a.profile_space == b.profileSpace && a.tier_flag == b.tierFlag &&
                  a.profile_idc == b.profileIdc &&
                  a.profile_compatibility_flags == b.profileCompatibilityFlags &&
                  a.constraint_indicator_flags == b.constraintIndicatorFlags &&
                  a.level_idc == b.levelIdc &&
                  a.min_spatial_segmentation_idc == b.minSpatialSegmentationIdc &&
                  a.parallelism_type == b.parallelismType &&
                  a.chroma_format_idc == b.chromaFormatIdc &&
                  a.bit_depth_luma_minus8 == b.bitDepthLumaMinus8 &&
                  a.bit_depth_chroma_minus8 == b.bitDepthChromaMinus8 &&
                  a.average_frame_rate == b.averageFrameRate &&
                  a.constant_frame_rate == b.constantFrameRate &&
                  a.num_temporal_layers == b.numTemporalLayers &&
                  a.temporal_id_nested == b.temporalIdNested &&
                  a.nal_length_size == b.nalLengthSize,
              tag + "：解析出的标量字段全部一致");
        check(a.arrays.size() == b.arrays.size(), tag + "：array 数量一致");
        if (a.arrays.size() == b.arrays.size()) {
            for (std::size_t index = 0; index < a.arrays.size(); ++index) {
                check(a.arrays[index].array_completeness ==
                              b.arrays[index].arrayCompleteness &&
                          a.arrays[index].nal_unit_type ==
                              b.arrays[index].nalUnitType &&
                          a.arrays[index].nal_units == b.arrays[index].nalUnits,
                      tag + "：array " + std::to_string(index) + " 一致");
            }
        }

        // 参数集抽取。
        auto legacySets = panostitchkit::extractHevcParameterSets(pair.legacy);
        auto migratedSets =
            pano::containers::hevc::extractParameterSets(pair.migrated);
        check(legacySets.ok() == migratedSets.operator bool(),
              tag + "：参数集抽取的成败判断一致");
        if (legacySets.ok() && migratedSets) {
            check(legacySets.value().vps == migratedSets.value().vps &&
                      legacySets.value().sps == migratedSets.value().sps &&
                      legacySets.value().pps == migratedSets.value().pps &&
                      legacySets.value().nal_length_size ==
                          migratedSets.value().nalLengthSize,
                  tag + "：抽出的参数集一致");
        }
    }

    // 成功路径必须真的走到了，否则上面的比较全是在比"两边都失败"。
    check(built >= kTrials / 2,
          "至少一半的用例成功生成（实际 " + std::to_string(built) + "/" +
              std::to_string(kTrials) + "）");
    check(parsed >= kTrials / 2,
          "至少一半的用例成功解析（实际 " + std::to_string(parsed) + "/" +
              std::to_string(kTrials) + "）");

    // 拒绝行为：随机破坏字节，两边必须给出同样的判断。严格解析的价值全在这里。
    std::mt19937 corruptRng(0x424144U);  // "BAD"
    const Pair sample = makePair(corruptRng);
    auto reference = pano::containers::hevc::buildConfigurationRecord(sample.migrated);
    unsigned rejectedBoth = 0;
    unsigned acceptedBoth = 0;
    if (reference) {
        std::uniform_int_distribution<std::size_t> position(
            0, reference.value().size() - 1);
        std::uniform_int_distribution<unsigned> byteValue(0, 255);
        for (unsigned attempt = 0; attempt < 3000; ++attempt) {
            std::vector<std::uint8_t> corrupted = reference.value();
            corrupted[position(corruptRng)] =
                static_cast<std::uint8_t>(byteValue(corruptRng));
            const bool legacyOk =
                panostitchkit::parseHevcDecoderConfigurationRecord(corrupted).ok();
            const bool migratedOk =
                pano::containers::hevc::parseConfigurationRecord(corrupted)
                    .operator bool();
            check(legacyOk == migratedOk,
                  "破坏字节第 " + std::to_string(attempt) + " 次：判断一致");
            if (legacyOk) ++acceptedBoth; else ++rejectedBoth;
        }
    }
    // 两端都要真的出现过，否则"判断一致"是平凡的。
    check(rejectedBoth > 0, "确实有被拒绝的破坏样本");
    check(acceptedBoth > 0,
          "确实有仍被接受的破坏样本（改到 NAL 载荷上不影响格式合法性）");

    // 截断：从每个长度各截一次。
    if (reference) {
        for (std::size_t size = 0; size < reference.value().size(); ++size) {
            const std::vector<std::uint8_t> truncated(
                reference.value().begin(),
                reference.value().begin() + static_cast<std::ptrdiff_t>(size));
            const bool legacyOk =
                panostitchkit::parseHevcDecoderConfigurationRecord(truncated).ok();
            const bool migratedOk =
                pano::containers::hevc::parseConfigurationRecord(truncated)
                    .operator bool();
            check(legacyOk == migratedOk,
                  "截断到 " + std::to_string(size) + " 字节：判断一致");
        }
    }

    // access unit 边界校验：两边对同一批 AU 必须同样判断。
    {
        std::mt19937 auRng(0x415531U);  // "AU1"
        std::uniform_int_distribution<unsigned> nalSize(0, 40);
        std::uniform_int_distribution<unsigned> nalCount(0, 4);
        static const std::uint8_t kLengthSizes[] = {1, 2, 4};
        std::uniform_int_distribution<unsigned> pick(0, 2);
        unsigned auAccepted = 0;
        unsigned auRejected = 0;
        for (unsigned attempt = 0; attempt < 600; ++attempt) {
            const std::uint8_t lengthSize = kLengthSizes[pick(auRng)];
            std::vector<std::uint8_t> au;
            const unsigned count = nalCount(auRng);
            for (unsigned index = 0; index < count; ++index) {
                const unsigned size = nalSize(auRng);
                for (unsigned byte = 0; byte < lengthSize; ++byte) {
                    const unsigned shift = (lengthSize - 1U - byte) * 8U;
                    au.push_back(static_cast<std::uint8_t>((size >> shift) & 0xFFU));
                }
                for (unsigned byte = 0; byte < size; ++byte) {
                    au.push_back(static_cast<std::uint8_t>(byte * 3U + index));
                }
            }
            // 一半的样本刻意截掉尾部，制造越界。
            if ((attempt & 1U) != 0U && !au.empty()) au.pop_back();
            const bool legacyOk =
                panostitchkit::validateLengthPrefixedHevcAccessUnit(au, lengthSize)
                    .ok();
            const bool migratedOk =
                pano::containers::hevc::validateAccessUnit(au, lengthSize)
                    .operator bool();
            check(legacyOk == migratedOk,
                  "AU 第 " + std::to_string(attempt) + " 次：判断一致");
            if (legacyOk) ++auAccepted; else ++auRejected;
        }
        check(auAccepted > 0 && auRejected > 0,
              "AU 样本里通过与拒绝都出现过");
    }

    if (failures == 0) {
        std::printf("%u 组随机 hvcC 生成、解析、参数集抽取，3000 次单字节破坏、"
                    "全长度截断与 600 个 AU 的判断全部一致\n", kTrials);
    } else {
        std::printf("\n共 %d 处不一致（只打印前 20 条）\n", failures);
    }
    return failures == 0 ? 0 : 1;
}
