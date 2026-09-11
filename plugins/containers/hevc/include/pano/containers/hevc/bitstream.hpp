#pragma once

// HEVC 的**比特流**层：Annex-B ↔ length-prefixed 的换装，以及从 SPS NAL 里读出
// hvcC 需要的那几个字段。
//
// 与 `configuration.hpp` 分工：那边是 hvcC **record** 的字节布局（ISO/IEC
// 14496-15），这边是 NAL 与 RBSP 本身（ITU-T H.265）。两者都不依赖任何平台
// ——编码器输出 Annex-B，容器要 length-prefixed，解码器要参数集，三方都用这里
// 这一份，没有谁去依赖另一方的头。
//
// ## RBSP 与 emulation prevention
//
// SPS 的语法元素在 **RBSP** 上，不是在 NAL 的原始字节上：形如 `00 00 03` 的
// 三字节序列里那个 `0x03` 是防伪造起始码插入的，解析前必须去掉。不去掉时前面
// 几个字段照样能读出看似合理的值，错误要到后面某个 Exp-Golomb 才暴露——甚至
// 可能一直不暴露，只是位深读错。

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "pano/containers/hevc/configuration.hpp"
#include "pano/core/result.hpp"
#include "pano/core/time.hpp"

namespace pano::containers::hevc {

constexpr std::uint8_t kNalVps = 32U;
constexpr std::uint8_t kNalSps = 33U;
constexpr std::uint8_t kNalPps = 34U;

// nal_unit_type 在第一个字节的 bit1..bit6。空 NAL 返回 0xff（不是任何合法
// 类型），让调用方的相等比较自然失败。
inline std::uint8_t nalUnitType(const std::vector<std::uint8_t>& nal) noexcept {
    return nal.empty() ? 0xffU : static_cast<std::uint8_t>((nal[0] >> 1) & 0x3fU);
}

// IRAP（BLA_W_LP..CRA_NUT）是可随机访问的同步帧。
inline bool isIrapNalType(std::uint8_t type) noexcept {
    return type >= 16U && type <= 23U;
}

// 按 3/4 字节起始码切分 Annex-B。返回的 NAL 不含起始码，**也不做** emulation
// prevention 还原——那是解析 RBSP 时的事，原样保留才能再封回容器。
std::vector<std::vector<std::uint8_t>> splitAnnexBNalUnits(const std::uint8_t* data,
                                                           std::size_t size);

inline std::vector<std::vector<std::uint8_t>> splitAnnexBNalUnits(
    const std::vector<std::uint8_t>& data) {
    return splitAnnexBNalUnits(data.data(), data.size());
}

// 拼成 4 字节大端长度前缀的 access unit。参数集 NAL **不会**被隐式剔除：留不留
// 由调用方决定，隐式剔除会让某些流失去带内参数集而无法独立解码。
Result<std::vector<std::uint8_t>> buildLengthPrefixedAccessUnit(
    const std::vector<std::vector<std::uint8_t>>& nalUnits);

// 从 SPS RBSP 解析出 profile_tier_level 与色度/位深。
//
// **只解析到 bit_depth_chroma_minus8 为止**，后面的可选语法一概不碰——再往后
// 就要跟随 scaling list、短期参考图片集等一大堆条件分支，而 hvcC 与解码器配置
// 并不需要它们。停在这里是有意的，不是没写完。
struct SpsConfigurationFields {
    std::uint8_t profileSpace = 0;
    bool tierFlag = false;
    std::uint8_t profileIdc = 0;
    std::uint32_t profileCompatibilityFlags = 0;
    std::array<std::uint8_t, 6> constraintIndicatorFlags{};
    std::uint8_t levelIdc = 0;
    std::uint8_t chromaFormatIdc = 0;
    std::uint8_t bitDepthLumaMinus8 = 0;
    std::uint8_t bitDepthChromaMinus8 = 0;
    std::uint8_t numTemporalLayers = 1;
    bool temporalIdNested = false;
};

Result<SpsConfigurationFields> parseSpsConfigurationFields(
    const std::vector<std::uint8_t>& spsNal);

// 一个编码后的 HEVC 样本。
//
// 这个类型原先在 OSV 解复用器里（`osv::VideoSample`），但它不是容器概念：解复用器
// 产它、MP4 muxer 消费它、编码器产它、解码器消费它——四个用户跨三层。放在这里，
// OSV 侧留一个别名。
//
// 数据**始终**是 4 字节长度前缀的 access unit，不是 Annex-B。两者的字节不同，混用
// 不会报错，只会让解码器把长度字段当成 NAL 内容读。
struct Sample {
    std::vector<std::uint8_t> data;
    // 分属不同时钟：presentation 与 decode。类型带 ClockID，混用编译不过。
    MediaTime presentationTime;
    MediaTime decodeTime;
    MediaTime duration;
    bool keyframe = false;
    // 同步帧上携带该路的 VPS/SPS/PPS。
    std::optional<ParameterSets> parameterSets;
    // 同步帧上携带完整的 hvcC（atom payload，不含 atom header）。
    // 用 optional 而不是空 vector 表示"没有"：非同步帧是**根本没有** hvcC，
    // 与"有一个长度为零的 hvcC"不是一回事，后者是坏数据。
    std::optional<std::vector<std::uint8_t>> decoderConfigurationRecord;
};

// 用 VPS/SPS/PPS 组装 hvcC。`arrayCompleteness` 固定为 true：这三个参数集就是
// 编码器为整条流生成的全部集合。
Result<DecoderConfigurationRecord> buildConfigurationFromParameterSets(
    const std::vector<std::uint8_t>& vps,
    const std::vector<std::uint8_t>& sps,
    const std::vector<std::uint8_t>& pps);

}  // namespace pano::containers::hevc
