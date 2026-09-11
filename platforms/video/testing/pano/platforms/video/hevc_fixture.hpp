#pragma once

// 各家视频 provider 的测试共用的 HEVC 夹具。
//
// 单独拿出来，是因为「工厂拒绝了这份请求」这类断言**必须用一份合法的 hvcC**
// 才有意义：配置字节解析不了的话，codec 名、输出域、参数集校验三条检查一条都
// 轮不到，于是它们的变异全是惰性的。造一份能过解析的字节比复制一份 BitWriter
// 便宜得多。

#include <array>
#include <cstdint>
#include <vector>

#include "pano/containers/hevc/configuration.hpp"

namespace pano::platforms::video::testing {

// 按语法顺序写位，最后补上 NAL header。只写到位深为止——解析器也停在那里。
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
    std::vector<std::uint8_t> finishSps() const {
        std::vector<std::uint8_t> nal = {static_cast<std::uint8_t>(33U << 1U), 1U};
        std::size_t zeros = 0U;
        for (const std::uint8_t value : bytes_) {
            if (zeros >= 2U && value <= 0x03U) {
                nal.push_back(0x03U);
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

std::vector<std::uint8_t> makeSps(std::uint32_t chromaFormatIdc,
                                  std::uint32_t bitDepthLumaMinus8,
                                  std::uint32_t bitDepthChromaMinus8) {
    BitWriter writer;
    writer.write(0U, 4U);   // sps_video_parameter_set_id
    writer.write(0U, 3U);   // max_sub_layers_minus1 = 0
    writer.write(1U, 1U);   // temporal_id_nesting
    writer.write(0U, 2U);   // profile_space
    writer.write(0U, 1U);   // tier
    writer.write(2U, 5U);   // profile_idc = 2（Main10）
    writer.write(0U, 32U);  // compatibility flags
    for (int index = 0; index < 6; ++index) writer.write(0U, 8U);
    writer.write(120U, 8U);  // level_idc
    writer.writeUe(0U);      // sps_seq_parameter_set_id
    writer.writeUe(chromaFormatIdc);
    if (chromaFormatIdc == 3U) writer.write(0U, 1U);
    writer.writeUe(3840U);
    writer.writeUe(2160U);
    writer.write(0U, 1U);  // conformance_window_flag
    writer.writeUe(bitDepthLumaMinus8);
    writer.writeUe(bitDepthChromaMinus8);
    writer.write(0U, 8U);
    return writer.finishSps();
}


// 一份能过 `parseConfigurationRecord` 的 hvcC。
//
// `chromaFormatIdc` / 位深由调用方给：合法的 hvcC 配上**不是** 4:2:0 Main10 的
// 参数集，才验得到 `validateDecoderConfig` 那一层——这是那条检查唯一能拦住而
// 别处拦不住的输入。
inline std::vector<std::uint8_t> makeHvcC(std::uint32_t chromaFormatIdc = 1U,
                                          std::uint32_t bitDepthLumaMinus8 = 2U,
                                          std::uint32_t bitDepthChromaMinus8 = 2U) {
    namespace hevc = pano::containers::hevc;
    hevc::DecoderConfigurationRecord record;
    record.profileIdc = 2U;  // Main10
    record.levelIdc = 120U;
    record.chromaFormatIdc = static_cast<std::uint8_t>(chromaFormatIdc);
    record.bitDepthLumaMinus8 = static_cast<std::uint8_t>(bitDepthLumaMinus8);
    record.bitDepthChromaMinus8 = static_cast<std::uint8_t>(bitDepthChromaMinus8);
    record.numTemporalLayers = 1U;
    record.temporalIdNested = true;
    record.nalLengthSize = 4U;

    hevc::NalArray vps;
    vps.arrayCompleteness = true;
    vps.nalUnitType = 32U;
    vps.nalUnits.push_back({static_cast<std::uint8_t>(32U << 1U), 1U, 0x0C});
    hevc::NalArray sps;
    sps.arrayCompleteness = true;
    sps.nalUnitType = 33U;
    sps.nalUnits.push_back(
        makeSps(chromaFormatIdc, bitDepthLumaMinus8, bitDepthChromaMinus8));
    hevc::NalArray pps;
    pps.arrayCompleteness = true;
    pps.nalUnitType = 34U;
    pps.nalUnits.push_back({static_cast<std::uint8_t>(34U << 1U), 1U, 0x30});
    record.arrays = {vps, sps, pps};

    auto built = hevc::buildConfigurationRecord(record);
    return built.hasValue() ? built.value() : std::vector<std::uint8_t>{};
}

}  // namespace pano::platforms::video::testing
