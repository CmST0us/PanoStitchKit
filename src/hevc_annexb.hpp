#ifndef PANOSTITCHKIT_SRC_HEVC_ANNEXB_HPP
#define PANOSTITCHKIT_SRC_HEVC_ANNEXB_HPP

#include <cstddef>
#include <cstdint>
#include <vector>

#include "panostitchkit/hevc_configuration.hpp"
#include "panostitchkit/status.hpp"

// libavcodec 的 HEVC 编码器输出 Annex-B（起始码分隔），而 SDK 的
// EncodedVideoSample 与 HevcMp4Muxer 使用 4 字节 length-prefixed 的 hvcC 风格
// access unit。这里把两者之间的转换、以及从 SPS 生成
// HEVCDecoderConfigurationRecord 的逻辑独立出来：它只依赖比特流语义，不引用
// 任何 FFmpeg 头文件，因此可以在没有硬件的机器上单独测试。

namespace panostitchkit {
namespace internal {

constexpr std::uint8_t kHevcNalVps = 32U;
constexpr std::uint8_t kHevcNalSps = 33U;
constexpr std::uint8_t kHevcNalPps = 34U;

// nal_unit_type 位于第一个字节的 bit1..bit6。
inline std::uint8_t hevcNalUnitType(const std::vector<std::uint8_t>& nal) {
    return nal.empty() ? 0xffU
                       : static_cast<std::uint8_t>((nal[0] >> 1) & 0x3fU);
}

// IRAP（BLA_W_LP..CRA_NUT）表示可作为随机访问点的同步帧。
inline bool isHevcIrapNalType(std::uint8_t type) {
    return type >= 16U && type <= 23U;
}

// 按 3/4 字节起始码切分 Annex-B 流；返回的 NAL 不含起始码，也不做
// emulation prevention 还原。
std::vector<std::vector<std::uint8_t>> splitAnnexBNalUnits(
    const std::uint8_t* data, std::size_t size);

// 拼成 4 字节大端长度前缀的 access unit。参数集 NAL 不会被隐式剔除，
// 调用方决定是否把它们留在样本内。
Result<std::vector<std::uint8_t>> buildLengthPrefixedAccessUnit(
    const std::vector<std::vector<std::uint8_t>>& nal_units);

// 从 SPS RBSP 解析出 hvcC 需要的 profile_tier_level 与色度/位深字段。
// 只解析到 bit_depth_chroma_minus8 为止，不触碰后续可选语法。
struct HevcSpsConfigurationFields {
    std::uint8_t profile_space = 0;
    bool tier_flag = false;
    std::uint8_t profile_idc = 0;
    std::uint32_t profile_compatibility_flags = 0;
    std::array<std::uint8_t, 6> constraint_indicator_flags{};
    std::uint8_t level_idc = 0;
    std::uint8_t chroma_format_idc = 0;
    std::uint8_t bit_depth_luma_minus8 = 0;
    std::uint8_t bit_depth_chroma_minus8 = 0;
    std::uint8_t num_temporal_layers = 1;
    bool temporal_id_nested = false;
};

Result<HevcSpsConfigurationFields> parseHevcSpsConfigurationFields(
    const std::vector<std::uint8_t>& sps_nal);

// 用 VPS/SPS/PPS 组装完整 hvcC。array_completeness 固定为 true：这些参数集
// 就是编码器为整条流生成的全部集合。
Result<HevcDecoderConfigurationRecord> buildHevcConfigurationFromParameterSets(
    const std::vector<std::uint8_t>& vps,
    const std::vector<std::uint8_t>& sps,
    const std::vector<std::uint8_t>& pps);

}  // namespace internal
}  // namespace panostitchkit

#endif  // PANOSTITCHKIT_SRC_HEVC_ANNEXB_HPP
