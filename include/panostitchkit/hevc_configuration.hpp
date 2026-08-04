#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "panostitchkit/status.hpp"
#include "panostitchkit/video_toolbox_codec.hpp"

namespace panostitchkit {

// ISO/IEC 14496-15 HEVCDecoderConfigurationRecord（通常称为 hvcC）中的一个
// NAL array。NAL 数据不含 Annex-B start code，也不含 sample 内的长度字段。
struct HevcConfigurationNalArray {
    bool array_completeness = false;
    std::uint8_t nal_unit_type = 0;
    std::vector<std::vector<std::uint8_t>> nal_units;
};

// dependency-free 的 hvcC 表示。字段均保留原始 record 语义；builder 会重新生成
// 规范要求的 reserved bits，不依赖 FFmpeg、VideoToolbox 或平台框架。
struct HevcDecoderConfigurationRecord {
    std::uint8_t profile_space = 0;
    bool tier_flag = false;
    std::uint8_t profile_idc = 0;
    std::uint32_t profile_compatibility_flags = 0;
    std::array<std::uint8_t, 6> constraint_indicator_flags{};
    std::uint8_t level_idc = 0;
    std::uint16_t min_spatial_segmentation_idc = 0;
    std::uint8_t parallelism_type = 0;
    std::uint8_t chroma_format_idc = 0;
    std::uint8_t bit_depth_luma_minus8 = 0;
    std::uint8_t bit_depth_chroma_minus8 = 0;
    std::uint16_t average_frame_rate = 0;
    std::uint8_t constant_frame_rate = 0;
    std::uint8_t num_temporal_layers = 0;
    bool temporal_id_nested = false;
    std::uint8_t nal_length_size = 4;
    std::vector<HevcConfigurationNalArray> arrays;
};

// 严格解析完整 hvcC；拒绝错误 reserved bits、截断、尾随字节、过大 record、
// NAL type 与所在 array 不一致等格式错误。
Result<HevcDecoderConfigurationRecord> parseHevcDecoderConfigurationRecord(
    const std::uint8_t* data,
    std::size_t size);

inline Result<HevcDecoderConfigurationRecord>
parseHevcDecoderConfigurationRecord(const std::vector<std::uint8_t>& data) {
    return parseHevcDecoderConfigurationRecord(data.data(), data.size());
}

// 生成完整 hvcC。数组顺序与每个数组内的 NAL 顺序保持不变。
Result<std::vector<std::uint8_t>> buildHevcDecoderConfigurationRecord(
    const HevcDecoderConfigurationRecord& record);

// 从完整 arrays 中抽取第一个 VPS/SPS/PPS；要求三种参数集均存在且 NAL type
// 正确。nal_length_size 原样写入 HevcParameterSets，调用方可进一步要求等于 4。
Result<HevcParameterSets> extractHevcParameterSets(
    const HevcDecoderConfigurationRecord& record);

// 校验一个 length-prefixed HEVC access unit 的所有 NAL 边界；不解析 slice，
// 不调用软件解码器。当前支持 hvcC 允许的 1、2、4 字节长度字段。
Status validateLengthPrefixedHevcAccessUnit(const std::uint8_t* data,
                                            std::size_t size,
                                            std::uint8_t nal_length_size);

inline Status validateLengthPrefixedHevcAccessUnit(
    const std::vector<std::uint8_t>& data,
    std::uint8_t nal_length_size) {
    return validateLengthPrefixedHevcAccessUnit(
        data.data(), data.size(), nal_length_size);
}

}  // namespace panostitchkit
