// 迁移等价性对照：新的 hevc 比特流层与旧的 internal::*HevcAnnexB* 逐字节相同。
//
// 这里比三件事，而不是两件：**旧实现**、**新实现**、以及**构造时就知道的正确
// 答案**。只比前两者的话，两边共有的 bug 会一起通过；SPS 是用位写入器按语法
// 顺序造出来的，所以每个字段的期望值是已知的，第三者能抓住这种情况。
//
// 位写入器还负责插入 emulation prevention 的 0x03——不去掉它的解析器前几个字段
// 照样能读出看似合理的值，错误要到后面某个 Exp-Golomb 才暴露，甚至只表现为位深
// 读错。所以这条路径必须被真正走到，下面有计数器钉住。
//
// 本文件在 P5 旧实现退出时一并删除。

#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "../src/hevc_annexb.hpp"

#include "pano/containers/hevc/bitstream.hpp"

namespace {

namespace legacy = panostitchkit::internal;
namespace migrated = pano::containers::hevc;

int failures = 0;
int reported = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        if (reported < 20) std::printf("  [FAIL] %s\n", what.c_str());
        ++reported;
        ++failures;
    }
}

// 按位写，最后插入 emulation prevention。顺序与解析器逐条对应。
class BitWriter {
public:
    void write(std::uint32_t value, unsigned count) {
        for (unsigned index = 0; index < count; ++index) {
            const unsigned bit = (value >> (count - 1U - index)) & 1U;
            if (used_ == 0U) bytes_.push_back(0U);
            bytes_.back() |= static_cast<std::uint8_t>(bit << (7U - used_));
            used_ = (used_ + 1U) & 7U;
        }
    }

    void writeUe(std::uint32_t value) {
        unsigned bits = 0U;
        std::uint64_t limit = 1U;
        while (std::uint64_t(value) + 1U >= limit * 2U) {
            ++bits;
            limit *= 2U;
        }
        write(0U, bits);
        write(value + 1U, bits + 1U);
    }

    // NAL header 两字节 + 插入 0x03 之后的 RBSP。
    std::vector<std::uint8_t> finishNal(std::uint8_t type,
                                        std::size_t& insertedCount) const {
        std::vector<std::uint8_t> nal;
        nal.push_back(static_cast<std::uint8_t>(type << 1U));
        nal.push_back(1U);
        std::size_t zeros = 0U;
        for (const std::uint8_t value : bytes_) {
            if (zeros >= 2U && value <= 0x03U) {
                nal.push_back(0x03U);
                ++insertedCount;
                zeros = 0U;
            }
            nal.push_back(value);
            zeros = value == 0U ? zeros + 1U : 0U;
        }
        return nal;
    }

private:
    std::vector<std::uint8_t> bytes_;
    unsigned used_ = 0U;
};

struct Expected {
    std::uint8_t profileSpace, profileIdc, levelIdc;
    bool tierFlag, temporalIdNested;
    std::uint32_t compatibilityFlags;
    std::uint8_t constraint[6];
    std::uint8_t chromaFormatIdc, bitDepthLumaMinus8, bitDepthChromaMinus8;
    std::uint8_t numTemporalLayers;
};

std::vector<std::uint8_t> buildSps(std::mt19937& rng, Expected& expected,
                                   std::size_t& insertedCount) {
    std::uniform_int_distribution<unsigned> bit(0, 1);
    std::uniform_int_distribution<unsigned> byteValue(0, 255);
    std::uniform_int_distribution<unsigned> layers(0, 6);
    std::uniform_int_distribution<unsigned> chroma(0, 3);
    std::uniform_int_distribution<unsigned> depth(0, 8);
    std::uniform_int_distribution<unsigned> extent(16, 8192);

    BitWriter writer;
    const std::uint32_t maxSubLayersMinus1 = layers(rng);
    expected.numTemporalLayers = static_cast<std::uint8_t>(maxSubLayersMinus1 + 1U);
    expected.temporalIdNested = bit(rng) != 0U;
    writer.write(byteValue(rng) & 0x0fU, 4U);  // sps_video_parameter_set_id
    writer.write(maxSubLayersMinus1, 3U);
    writer.write(expected.temporalIdNested ? 1U : 0U, 1U);

    expected.profileSpace = static_cast<std::uint8_t>(byteValue(rng) & 0x03U);
    expected.tierFlag = bit(rng) != 0U;
    expected.profileIdc = static_cast<std::uint8_t>(byteValue(rng) & 0x1fU);
    // 有一半的用例把兼容性标志与约束字节全填零：那会造出连续零字节，从而**真的**
    // 触发 emulation prevention 的插入。全用随机值的话这条路径几乎走不到。
    const bool zeroRun = bit(rng) != 0U;
    expected.compatibilityFlags =
        zeroRun ? 0U : (std::uint32_t(byteValue(rng)) << 24) |
                           (std::uint32_t(byteValue(rng)) << 16) |
                           (std::uint32_t(byteValue(rng)) << 8) | byteValue(rng);
    writer.write(expected.profileSpace, 2U);
    writer.write(expected.tierFlag ? 1U : 0U, 1U);
    writer.write(expected.profileIdc, 5U);
    writer.write(expected.compatibilityFlags, 32U);
    for (std::size_t index = 0; index < 6U; ++index) {
        expected.constraint[index] =
            static_cast<std::uint8_t>(zeroRun ? 0U : byteValue(rng));
        writer.write(expected.constraint[index], 8U);
    }
    expected.levelIdc = static_cast<std::uint8_t>(byteValue(rng));
    writer.write(expected.levelIdc, 8U);

    std::vector<bool> profilePresent(maxSubLayersMinus1, false);
    std::vector<bool> levelPresent(maxSubLayersMinus1, false);
    for (std::uint32_t index = 0; index < maxSubLayersMinus1; ++index) {
        profilePresent[index] = bit(rng) != 0U;
        levelPresent[index] = bit(rng) != 0U;
        writer.write(profilePresent[index] ? 1U : 0U, 1U);
        writer.write(levelPresent[index] ? 1U : 0U, 1U);
    }
    if (maxSubLayersMinus1 > 0U) {
        for (std::uint32_t index = maxSubLayersMinus1; index < 8U; ++index) {
            writer.write(0U, 2U);
        }
    }
    for (std::uint32_t index = 0; index < maxSubLayersMinus1; ++index) {
        if (profilePresent[index]) {
            for (unsigned part = 0; part < 11U; ++part) {
                writer.write(zeroRun ? 0U : byteValue(rng), 8U);  // 共 88 位
            }
        }
        if (levelPresent[index]) writer.write(byteValue(rng), 8U);
    }

    writer.writeUe(byteValue(rng) & 0x0fU);  // sps_seq_parameter_set_id
    expected.chromaFormatIdc = static_cast<std::uint8_t>(chroma(rng));
    writer.writeUe(expected.chromaFormatIdc);
    if (expected.chromaFormatIdc == 3U) writer.write(bit(rng), 1U);
    writer.writeUe(extent(rng));
    writer.writeUe(extent(rng));
    const bool conformanceWindow = bit(rng) != 0U;
    writer.write(conformanceWindow ? 1U : 0U, 1U);
    if (conformanceWindow) {
        for (unsigned index = 0; index < 4U; ++index) writer.writeUe(byteValue(rng));
    }
    expected.bitDepthLumaMinus8 = static_cast<std::uint8_t>(depth(rng));
    expected.bitDepthChromaMinus8 = static_cast<std::uint8_t>(depth(rng));
    writer.writeUe(expected.bitDepthLumaMinus8);
    writer.writeUe(expected.bitDepthChromaMinus8);
    // 后面还有大量可选语法，两个解析器都停在这里；补几个字节让它们有得读。
    writer.write(byteValue(rng), 8U);
    writer.write(byteValue(rng), 8U);
    return writer.finishNal(33U, insertedCount);
}

void testSpsFields() {
    std::printf("SPS 配置字段\n");
    std::mt19937 rng(0x5f5a11u);
    std::size_t parsed = 0;
    std::size_t emulationInserted = 0;
    std::size_t distinctChroma[4] = {0, 0, 0, 0};
    std::size_t deepBitDepth = 0;
    std::size_t multiLayer = 0;

    for (int trial = 0; trial < 4000; ++trial) {
        Expected expected{};
        std::size_t inserted = 0;
        const auto sps = buildSps(rng, expected, inserted);
        emulationInserted += inserted;

        const auto before = legacy::parseHevcSpsConfigurationFields(sps);
        const auto after = migrated::parseSpsConfigurationFields(sps);
        check(static_cast<bool>(before) == static_cast<bool>(after),
              "两边对同一份 SPS 的成败判断一致");
        if (!before || !after) continue;
        ++parsed;
        distinctChroma[expected.chromaFormatIdc & 3U] += 1;
        if (expected.bitDepthLumaMinus8 >= 4U) ++deepBitDepth;
        if (expected.numTemporalLayers > 1U) ++multiLayer;

        const auto& a = before.value();
        const auto& b = after.value();
        // 新旧一致
        check(a.profile_space == b.profileSpace && a.tier_flag == b.tierFlag &&
                  a.profile_idc == b.profileIdc &&
                  a.profile_compatibility_flags == b.profileCompatibilityFlags &&
                  a.constraint_indicator_flags == b.constraintIndicatorFlags &&
                  a.level_idc == b.levelIdc &&
                  a.chroma_format_idc == b.chromaFormatIdc &&
                  a.bit_depth_luma_minus8 == b.bitDepthLumaMinus8 &&
                  a.bit_depth_chroma_minus8 == b.bitDepthChromaMinus8 &&
                  a.num_temporal_layers == b.numTemporalLayers &&
                  a.temporal_id_nested == b.temporalIdNested,
              "新旧解析结果逐字段相同");
        // 而且都等于构造时就知道的答案——共有的 bug 才抓得住
        check(b.profileSpace == expected.profileSpace &&
                  b.tierFlag == expected.tierFlag &&
                  b.profileIdc == expected.profileIdc &&
                  b.profileCompatibilityFlags == expected.compatibilityFlags &&
                  b.levelIdc == expected.levelIdc &&
                  b.chromaFormatIdc == expected.chromaFormatIdc &&
                  b.bitDepthLumaMinus8 == expected.bitDepthLumaMinus8 &&
                  b.bitDepthChromaMinus8 == expected.bitDepthChromaMinus8 &&
                  b.numTemporalLayers == expected.numTemporalLayers &&
                  b.temporalIdNested == expected.temporalIdNested,
              "解析结果等于构造时的已知答案");
        bool constraintsMatch = true;
        for (std::size_t index = 0; index < 6U; ++index) {
            if (b.constraintIndicatorFlags[index] != expected.constraint[index]) {
                constraintsMatch = false;
            }
        }
        check(constraintsMatch, "六个约束指示字节等于构造值");
    }

    // 非空洞性：这些路径必须真的被走到，否则"全都一致"可以是"全都没解析"。
    check(parsed > 3500, "绝大多数构造出来的 SPS 都成功解析了");
    check(emulationInserted > 100, "emulation prevention 的 0x03 真的被插入过");
    check(distinctChroma[0] > 0 && distinctChroma[1] > 0 && distinctChroma[2] > 0 &&
              distinctChroma[3] > 0,
          "四种 chroma_format_idc 都出现过（含需要多读一位的 3）");
    check(deepBitDepth > 0, "位深覆盖到需要多字节 Exp-Golomb 的取值");
    check(multiLayer > 0, "多时域层的 sub-layer 分支被走到");
    std::printf("    %zu 份 SPS 解析成功，插入过 %zu 个 0x03\n", parsed,
                emulationInserted);
}

void testAnnexB() {
    std::printf("Annex-B 切分与 length-prefixed 换装\n");
    std::mt19937 rng(0xa11e8bu);
    std::uniform_int_distribution<unsigned> byteValue(0, 255);
    std::uniform_int_distribution<unsigned> count(0, 5);
    std::uniform_int_distribution<unsigned> size(0, 40);
    std::uniform_int_distribution<unsigned> prefix(0, 2);
    std::uniform_int_distribution<unsigned> trailing(0, 3);

    std::size_t nonEmpty = 0;
    std::size_t withFourByte = 0;
    std::size_t withTrailingZeros = 0;
    std::size_t rejectedBoth = 0;
    std::size_t builtBoth = 0;

    for (int trial = 0; trial < 4000; ++trial) {
        std::vector<std::uint8_t> stream;
        // 前面塞点垃圾：两边都必须跳到第一个起始码。
        for (unsigned index = 0, garbage = prefix(rng); index < garbage; ++index) {
            stream.push_back(static_cast<std::uint8_t>(byteValue(rng) | 0x80U));
        }
        const unsigned units = count(rng);
        for (unsigned unit = 0; unit < units; ++unit) {
            const bool fourByte = byteValue(rng) & 1U;
            if (fourByte) {
                stream.push_back(0);
                ++withFourByte;
            }
            stream.insert(stream.end(), {0, 0, 1});
            const unsigned bytes = size(rng);
            for (unsigned index = 0; index < bytes; ++index) {
                stream.push_back(static_cast<std::uint8_t>(byteValue(rng)));
            }
            const unsigned zeros = trailing(rng);
            if (zeros > 0) ++withTrailingZeros;
            for (unsigned index = 0; index < zeros; ++index) stream.push_back(0);
        }

        const auto before = legacy::splitAnnexBNalUnits(stream.data(), stream.size());
        const auto after = migrated::splitAnnexBNalUnits(stream.data(), stream.size());
        check(before == after, "Annex-B 切分结果逐字节相同");
        if (!after.empty()) ++nonEmpty;

        const auto builtBefore = legacy::buildLengthPrefixedAccessUnit(before);
        const auto builtAfter = migrated::buildLengthPrefixedAccessUnit(after);
        check(static_cast<bool>(builtBefore) == static_cast<bool>(builtAfter),
              "换装的成败判断一致");
        if (builtBefore && builtAfter) {
            check(builtBefore.value() == builtAfter.value(), "换装结果逐字节相同");
            ++builtBoth;
        } else {
            ++rejectedBoth;
        }
    }

    check(nonEmpty > 2000, "样本里确实切出过 NAL");
    check(withFourByte > 0 && withTrailingZeros > 0,
          "四字节起始码与尾随零填充都出现过");
    check(builtBoth > 0 && rejectedBoth > 0,
          "换装的成功与拒绝两条路径都走到了");

    // 拒绝路径的逐条对照：空列表、空 NAL。
    check(!legacy::buildLengthPrefixedAccessUnit({}) ==
              !migrated::buildLengthPrefixedAccessUnit({}),
          "空列表两边都拒绝");
    const std::vector<std::vector<std::uint8_t>> withEmpty = {{1, 2, 3}, {}};
    check(!legacy::buildLengthPrefixedAccessUnit(withEmpty) ==
              !migrated::buildLengthPrefixedAccessUnit(withEmpty),
          "含空 NAL 时两边都拒绝");
    std::printf("    %zu 次切出 NAL，%zu 次换装成功、%zu 次被拒\n", nonEmpty,
                builtBoth, rejectedBoth);
}

void testConfigurationFromParameterSets() {
    std::printf("由 VPS/SPS/PPS 组装 hvcC\n");
    std::mt19937 rng(0xc0f16u);
    std::uniform_int_distribution<unsigned> byteValue(0, 255);
    std::size_t built = 0;
    std::size_t rejected = 0;

    for (int trial = 0; trial < 600; ++trial) {
        Expected expected{};
        std::size_t inserted = 0;
        const auto sps = buildSps(rng, expected, inserted);
        // 四分之一的用例故意把 VPS 的 NAL 类型填错，比较拒绝行为。
        const std::uint8_t vpsType = (trial % 4 == 0) ? 31U : 32U;
        std::vector<std::uint8_t> vps = {static_cast<std::uint8_t>(vpsType << 1U), 1U,
                                         static_cast<std::uint8_t>(byteValue(rng))};
        std::vector<std::uint8_t> pps = {static_cast<std::uint8_t>(34U << 1U), 1U,
                                         static_cast<std::uint8_t>(byteValue(rng))};

        const auto before = legacy::buildHevcConfigurationFromParameterSets(vps, sps, pps);
        const auto after = migrated::buildConfigurationFromParameterSets(vps, sps, pps);
        check(static_cast<bool>(before) == static_cast<bool>(after),
              "组装的成败判断一致");
        if (!before || !after) {
            ++rejected;
            continue;
        }
        ++built;
        const auto& a = before.value();
        const auto& b = after.value();
        check(a.profile_space == b.profileSpace && a.tier_flag == b.tierFlag &&
                  a.profile_idc == b.profileIdc &&
                  a.profile_compatibility_flags == b.profileCompatibilityFlags &&
                  a.constraint_indicator_flags == b.constraintIndicatorFlags &&
                  a.level_idc == b.levelIdc &&
                  a.chroma_format_idc == b.chromaFormatIdc &&
                  a.bit_depth_luma_minus8 == b.bitDepthLumaMinus8 &&
                  a.bit_depth_chroma_minus8 == b.bitDepthChromaMinus8 &&
                  a.num_temporal_layers == b.numTemporalLayers &&
                  a.temporal_id_nested == b.temporalIdNested &&
                  a.nal_length_size == b.nalLengthSize &&
                  a.min_spatial_segmentation_idc == b.minSpatialSegmentationIdc &&
                  a.parallelism_type == b.parallelismType &&
                  a.average_frame_rate == b.averageFrameRate &&
                  a.constant_frame_rate == b.constantFrameRate,
              "组装出的 hvcC 记录逐字段相同");
        check(a.arrays.size() == b.arrays.size() && b.arrays.size() == 3U,
              "三个 NAL array 都在");
        bool arraysMatch = a.arrays.size() == b.arrays.size();
        for (std::size_t index = 0; arraysMatch && index < a.arrays.size(); ++index) {
            arraysMatch = a.arrays[index].array_completeness ==
                              b.arrays[index].arrayCompleteness &&
                          a.arrays[index].nal_unit_type == b.arrays[index].nalUnitType &&
                          a.arrays[index].nal_units == b.arrays[index].nalUnits;
        }
        check(arraysMatch, "NAL array 的内容逐字节相同");
    }
    check(built > 0 && rejected > 0, "组装的成功与拒绝两条路径都走到了");
    std::printf("    %zu 次组装成功、%zu 次被拒\n", built, rejected);
}

}  // namespace

int main() {
    testSpsFields();
    testAnnexB();
    testConfigurationFromParameterSets();
    if (failures == 0) {
        std::printf("\n全部一致\n");
        return 0;
    }
    std::printf("\n%d 处不一致\n", failures);
    return 1;
}
