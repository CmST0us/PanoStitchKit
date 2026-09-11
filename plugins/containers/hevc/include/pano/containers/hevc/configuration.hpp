#pragma once

// ISO/IEC 14496-15 的 HEVCDecoderConfigurationRecord（hvcC），以及
// length-prefixed access unit 的边界校验。
//
// 这里没有任何平台依赖：不用 FFmpeg，不用 VideoToolbox，也不碰任何框架。
// hvcC 是**容器与码流之间的描述**，谁来解码、谁来封装都不影响它的字节布局，
// 所以它属于容器插件而不是某个编解码后端。
//
// 解析是**严格**的：错误的 reserved bits、截断、尾随字节、过大的 record、
// NAL type 与所在 array 不一致，全部拒绝。宽松解析在这里没有价值——hvcC
// 出错意味着上游的封装或编码器出错，静默接受只会把问题推到播放端。

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "pano/core/result.hpp"

namespace pano::containers::hevc {

// 一帧同步帧上的三个参数集。
//
// 这个类型原先长在 `video_toolbox_codec.hpp` 里，但它与 VideoToolbox 无关
// ——VPS/SPS/PPS 是 HEVC 的概念。放在这里，编解码 provider 迁移时引用它，
// 而不是反过来让容器去依赖某个平台的编解码头。
struct ParameterSets {
    std::vector<std::uint8_t> vps;
    std::vector<std::uint8_t> sps;
    std::vector<std::uint8_t> pps;
    std::uint8_t nalLengthSize = 4;
};

// ISO/IEC 14496-15 HEVCDecoderConfigurationRecord（通常称为 hvcC）中的一个
// NAL array。NAL 数据不含 Annex-B start code，也不含 sample 内的长度字段。
struct NalArray {
    bool arrayCompleteness = false;
    std::uint8_t nalUnitType = 0;
    std::vector<std::vector<std::uint8_t>> nalUnits;
};

// dependency-free 的 hvcC 表示。字段均保留原始 record 语义；builder 会重新生成
// 规范要求的 reserved bits，不依赖 FFmpeg、VideoToolbox 或平台框架。
struct DecoderConfigurationRecord {
    std::uint8_t profileSpace = 0;
    bool tierFlag = false;
    std::uint8_t profileIdc = 0;
    std::uint32_t profileCompatibilityFlags = 0;
    std::array<std::uint8_t, 6> constraintIndicatorFlags{};
    std::uint8_t levelIdc = 0;
    std::uint16_t minSpatialSegmentationIdc = 0;
    std::uint8_t parallelismType = 0;
    std::uint8_t chromaFormatIdc = 0;
    std::uint8_t bitDepthLumaMinus8 = 0;
    std::uint8_t bitDepthChromaMinus8 = 0;
    std::uint16_t averageFrameRate = 0;
    std::uint8_t constantFrameRate = 0;
    std::uint8_t numTemporalLayers = 0;
    bool temporalIdNested = false;
    std::uint8_t nalLengthSize = 4;
    std::vector<NalArray> arrays;
};

// 严格解析完整 hvcC；拒绝错误 reserved bits、截断、尾随字节、过大 record、
// NAL type 与所在 array 不一致等格式错误。
Result<DecoderConfigurationRecord> parseConfigurationRecord(
    const std::uint8_t* data,
    std::size_t size);

inline Result<DecoderConfigurationRecord>
parseConfigurationRecord(const std::vector<std::uint8_t>& data) {
    return parseConfigurationRecord(data.data(), data.size());
}

// 生成完整 hvcC。数组顺序与每个数组内的 NAL 顺序保持不变。
Result<std::vector<std::uint8_t>> buildConfigurationRecord(
    const DecoderConfigurationRecord& record);

// 从完整 arrays 中抽取第一个 VPS/SPS/PPS；要求三种参数集均存在且 NAL type
// 正确。nalLengthSize 原样写入 ParameterSets，调用方可进一步要求等于 4。
Result<ParameterSets> extractParameterSets(
    const DecoderConfigurationRecord& record);

// 校验一个 length-prefixed HEVC access unit 的所有 NAL 边界；不解析 slice，
// 不调用软件解码器。当前支持 hvcC 允许的 1、2、4 字节长度字段。
Status validateAccessUnit(const std::uint8_t* data,
                                            std::size_t size,
                                            std::uint8_t nalLengthSize);

inline Status validateAccessUnit(
    const std::vector<std::uint8_t>& data,
    std::uint8_t nalLengthSize) {
    return validateAccessUnit(
        data.data(), data.size(), nalLengthSize);
}

}  // namespace pano::containers::hevc
