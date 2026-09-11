// hvcC 的契约测试。
//
// 这些是**契约测试**：hvcC 的字节布局由 ISO/IEC 14496-15 规定，不需要参照旧
// 实现——规范本身就是权威。被验证的是往返一致、严格拒绝、以及参数集抽取。
//
// 严格拒绝是这一层的重点。hvcC 出错意味着上游的封装或编码器出错；宽松解析
// 只会把问题推到播放端，那时已经查不出是谁写坏的。

#include <cstdio>
#include <cstdint>
#include <string>
#include <vector>

#include "pano/containers/hevc/configuration.hpp"

namespace {

using namespace pano::containers::hevc;

int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("  %s %s\n", ok ? "[ok]  " : "[FAIL]", what.c_str());
    if (!ok) ++failures;
}

std::vector<std::uint8_t> nal(std::uint8_t type, std::size_t bytes) {
    std::vector<std::uint8_t> unit(bytes);
    // NAL header：forbidden_zero=0、type 在高 6 位、layer=0、tid_plus1=1。
    unit[0] = static_cast<std::uint8_t>(type << 1U);
    unit[1] = 1U;
    for (std::size_t index = 2; index < bytes; ++index) {
        unit[index] = static_cast<std::uint8_t>(index * 7U + type);
    }
    return unit;
}

DecoderConfigurationRecord makeRecord() {
    DecoderConfigurationRecord record;
    record.profileSpace = 0;
    record.tierFlag = true;
    record.profileIdc = 2;      // Main 10
    record.profileCompatibilityFlags = 0x60000000U;
    record.constraintIndicatorFlags = {0x90, 0, 0, 0, 0, 0};
    record.levelIdc = 153;
    record.minSpatialSegmentationIdc = 0;
    record.parallelismType = 0;
    record.chromaFormatIdc = 1;
    record.bitDepthLumaMinus8 = 2;
    record.bitDepthChromaMinus8 = 2;
    record.averageFrameRate = 0;
    record.constantFrameRate = 0;
    record.numTemporalLayers = 1;
    record.temporalIdNested = true;
    record.nalLengthSize = 4;
    record.arrays = {
        {true, 32, {nal(32, 24)}},   // VPS
        {true, 33, {nal(33, 40)}},   // SPS
        {true, 34, {nal(34, 12)}},   // PPS
    };
    return record;
}

void testRoundTrip() {
    std::printf("往返一致\n");
    const DecoderConfigurationRecord original = makeRecord();
    auto built = buildConfigurationRecord(original);
    check(built.operator bool(), "生成 hvcC 成功");
    if (!built) return;
    // 固定头 23 字节 + 3 个 array（各 3 字节头 + 2 字节长度 + 数据）。
    const std::size_t expected = 23U + 3U * (3U + 2U) + 24U + 40U + 12U;
    check(built.value().size() == expected,
          "长度符合规范：固定头 23 + 三个 array");

    auto parsed = parseConfigurationRecord(built.value());
    check(parsed.operator bool(), "解析回来成功");
    if (!parsed) return;
    const DecoderConfigurationRecord& back = parsed.value();
    check(back.profileIdc == original.profileIdc &&
              back.tierFlag == original.tierFlag &&
              back.levelIdc == original.levelIdc,
          "profile/tier/level 一致");
    check(back.bitDepthLumaMinus8 == 2 && back.bitDepthChromaMinus8 == 2,
          "位深一致（Main 10 是 2）");
    check(back.constraintIndicatorFlags == original.constraintIndicatorFlags,
          "六个 constraint 字节一致");
    check(back.nalLengthSize == 4, "NAL 长度字段宽度一致");
    check(back.arrays.size() == 3, "三个 array 都在");
    if (back.arrays.size() == 3) {
        for (std::size_t index = 0; index < 3; ++index) {
            check(back.arrays[index].nalUnitType ==
                      original.arrays[index].nalUnitType &&
                  back.arrays[index].nalUnits == original.arrays[index].nalUnits,
                  "array " + std::to_string(index) + " 的类型与数据一致");
        }
    }
    // 再生成一次必须得到同样的字节——builder 要重新生成 reserved bits，
    // 生成得不一致就说明它写入的和它读出的不是同一套约定。
    auto rebuilt = buildConfigurationRecord(back);
    check(rebuilt.operator bool() && rebuilt.value() == built.value(),
          "二次生成的字节与第一次完全相同");
}

void testParameterSets() {
    std::printf("参数集抽取\n");
    const DecoderConfigurationRecord record = makeRecord();
    auto sets = extractParameterSets(record);
    check(sets.operator bool(), "抽取三个参数集成功");
    if (sets) {
        check(sets.value().vps == record.arrays[0].nalUnits[0], "VPS 正确");
        check(sets.value().sps == record.arrays[1].nalUnits[0], "SPS 正确");
        check(sets.value().pps == record.arrays[2].nalUnits[0], "PPS 正确");
        check(sets.value().nalLengthSize == 4, "长度字段宽度原样带出");
    }
    // 缺一个就必须失败，而不是给出半套参数集——半套会让解码器创建成功却解不出
    // 任何一帧。
    for (std::size_t drop = 0; drop < 3; ++drop) {
        DecoderConfigurationRecord partial = record;
        partial.arrays.erase(partial.arrays.begin() +
                             static_cast<std::ptrdiff_t>(drop));
        check(!extractParameterSets(partial),
              "缺少第 " + std::to_string(drop) + " 个参数集被拒绝");
    }
}

void testRejections() {
    std::printf("拒绝路径\n");
    check(!parseConfigurationRecord(nullptr, 0), "空输入被拒绝");
    const DecoderConfigurationRecord record = makeRecord();
    auto built = buildConfigurationRecord(record);
    if (!built) return;

    // 截断：固定头之内、之后各试一次。
    for (const std::size_t size : {std::size_t{1}, std::size_t{22},
                                   built.value().size() - 1}) {
        std::vector<std::uint8_t> truncated(built.value().begin(),
                                            built.value().begin() +
                                                static_cast<std::ptrdiff_t>(size));
        check(!parseConfigurationRecord(truncated),
              "截断到 " + std::to_string(size) + " 字节被拒绝");
    }
    // 尾随字节：record 的长度是自描述的，多出来的字节说明上游算错了。
    {
        std::vector<std::uint8_t> extra = built.value();
        extra.push_back(0);
        check(!parseConfigurationRecord(extra), "尾随字节被拒绝");
    }
    // configurationVersion 必须是 1。
    {
        std::vector<std::uint8_t> wrong = built.value();
        wrong[0] = 2;
        check(!parseConfigurationRecord(wrong), "版本不是 1 被拒绝");
    }
    // NAL 长度字段只能是 1/2/4。
    for (const std::uint8_t width : {std::uint8_t{0}, std::uint8_t{3}}) {
        DecoderConfigurationRecord bad = record;
        bad.nalLengthSize = width;
        check(!buildConfigurationRecord(bad),
              "长度字段宽度 " + std::to_string(width) + " 被拒绝");
    }
    // array 里的 NAL type 与 array 声明的 type 不一致。
    {
        DecoderConfigurationRecord bad = record;
        bad.arrays[1].nalUnits[0] = nal(34, 40);  // 声明 33 却放了 34
        auto encoded = buildConfigurationRecord(bad);
        if (encoded) {
            check(!parseConfigurationRecord(encoded.value()),
                  "NAL type 与所在 array 不一致被拒绝");
        } else {
            check(true, "NAL type 与所在 array 不一致在生成期就被拒绝");
        }
    }
    // 空 NAL：0 长度的 NAL 连 header 都装不下。
    {
        DecoderConfigurationRecord bad = record;
        bad.arrays[0].nalUnits[0].clear();
        check(!buildConfigurationRecord(bad), "空 NAL 被拒绝");
    }
}

void testAccessUnitBoundaries() {
    std::printf("access unit 边界校验\n");
    const auto makeAu = [](std::uint8_t lengthSize,
                           const std::vector<std::size_t>& sizes) {
        std::vector<std::uint8_t> au;
        for (const std::size_t size : sizes) {
            for (unsigned byte = 0; byte < lengthSize; ++byte) {
                const unsigned shift = (lengthSize - 1U - byte) * 8U;
                au.push_back(static_cast<std::uint8_t>((size >> shift) & 0xFFU));
            }
            const std::vector<std::uint8_t> unit = nal(1, size);
            au.insert(au.end(), unit.begin(), unit.end());
        }
        return au;
    };
    for (const std::uint8_t lengthSize : {std::uint8_t{1}, std::uint8_t{2},
                                          std::uint8_t{4}}) {
        const std::vector<std::uint8_t> au = makeAu(lengthSize, {8, 16, 4});
        check(validateAccessUnit(au, lengthSize).operator bool(),
              "长度字段 " + std::to_string(lengthSize) + " 字节的 AU 通过");
        // 最后一个 NAL 少一个字节：边界刚好越界。
        std::vector<std::uint8_t> truncated = au;
        truncated.pop_back();
        check(!validateAccessUnit(truncated, lengthSize),
              "长度字段 " + std::to_string(lengthSize) + " 字节的 AU 截断被拒绝");
    }
    check(!validateAccessUnit(std::vector<std::uint8_t>{}, 4),
          "空 AU 被拒绝");
    check(!validateAccessUnit(makeAu(4, {8}), 3),
          "长度字段宽度 3 被拒绝");
    // 长度字段声明 0：一个空 NAL，必须拒绝而不是当成"跳过"。
    check(!validateAccessUnit(std::vector<std::uint8_t>{0, 0, 0, 0}, 4),
          "声明长度为 0 的 NAL 被拒绝");
}

}  // namespace

int main() {
    testRoundTrip();
    testParameterSets();
    testRejections();
    testAccessUnitBoundaries();
    std::printf("\n%s\n", failures == 0 ? "全部通过" : "有失败项");
    return failures == 0 ? 0 : 1;
}
