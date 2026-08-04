#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include "panostitchkit/hevc_configuration.hpp"

namespace {

void expect(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "hevc_configuration test failed: " << message << '\n';
        std::exit(1);
    }
}

std::vector<std::uint8_t> decodeHex(const std::string& text) {
    auto nibble = [](char value) -> std::uint8_t {
        if (value >= '0' && value <= '9') {
            return static_cast<std::uint8_t>(value - '0');
        }
        if (value >= 'a' && value <= 'f') {
            return static_cast<std::uint8_t>(value - 'a' + 10);
        }
        if (value >= 'A' && value <= 'F') {
            return static_cast<std::uint8_t>(value - 'A' + 10);
        }
        return 0xff;
    };
    expect((text.size() % 2U) == 0, "hex length");
    std::vector<std::uint8_t> result;
    result.reserve(text.size() / 2U);
    for (std::size_t index = 0; index < text.size(); index += 2) {
        const std::uint8_t high = nibble(text[index]);
        const std::uint8_t low = nibble(text[index + 1]);
        expect(high <= 15 && low <= 15, "hex digit");
        result.push_back(static_cast<std::uint8_t>((high << 4U) | low));
    }
    return result;
}

panostitchkit::HevcDecoderConfigurationRecord makeRecord() {
    panostitchkit::HevcDecoderConfigurationRecord record;
    record.tier_flag = true;
    record.profile_idc = 2;
    record.profile_compatibility_flags = 0x20000000U;
    record.constraint_indicator_flags = {0xb0, 0, 0, 0, 0, 0};
    record.level_idc = 156;
    record.parallelism_type = 0;
    record.chroma_format_idc = 1;
    record.bit_depth_luma_minus8 = 2;
    record.bit_depth_chroma_minus8 = 2;
    record.num_temporal_layers = 1;
    record.temporal_id_nested = true;
    record.nal_length_size = 4;
    record.arrays = {
        {true, 32, {{0x40, 0x01, 0x0c, 0x01}}},
        {true, 33, {{0x42, 0x01, 0x01, 0x02}}},
        {true, 34, {{0x44, 0x01, 0xc0, 0xe4}}},
        {false, 39, {{0x4e, 0x01, 0x80}}},
    };
    return record;
}

}  // namespace

int main() {
    const auto source = makeRecord();
    auto built = panostitchkit::buildHevcDecoderConfigurationRecord(source);
    expect(built.ok(), "build canonical hvcC");
    auto parsed = panostitchkit::parseHevcDecoderConfigurationRecord(
        built.value());
    expect(parsed.ok(), "parse canonical hvcC");
    expect(parsed.value().profile_idc == 2, "profile idc");
    expect(parsed.value().tier_flag, "tier flag");
    expect(parsed.value().chroma_format_idc == 1, "chroma format");
    expect(parsed.value().bit_depth_luma_minus8 == 2, "luma depth");
    expect(parsed.value().bit_depth_chroma_minus8 == 2, "chroma depth");
    expect(parsed.value().nal_length_size == 4, "NAL length size");
    expect(parsed.value().arrays.size() == 4, "array count");
    expect(parsed.value().arrays[3].nal_units[0].size() == 3,
           "additional SEI array preserved");

    auto parameter_sets =
        panostitchkit::extractHevcParameterSets(parsed.value());
    expect(parameter_sets.ok(), "extract VPS/SPS/PPS");
    expect(parameter_sets.value().vps == source.arrays[0].nal_units[0],
           "VPS bytes");
    expect(parameter_sets.value().sps == source.arrays[1].nal_units[0],
           "SPS bytes");
    expect(parameter_sets.value().pps == source.arrays[2].nal_units[0],
           "PPS bytes");

    // 来自真实 OQ101 OSV 第一条 hvc1 sample entry 的 hvcC。
    const auto real_hvcc = decodeHex(
        "012220000000b000000000009cf000fcfdfafa00000f032000010017"
        "40010c01ffff222000000300b0000003000003009cac092100010027"
        "420101222000000300b0000003000003009ca001e02003c04d96bb93"
        "24ba9a8080808176850940220001000c4401c0e43c2241e0f07bd842");
    auto real_parsed =
        panostitchkit::parseHevcDecoderConfigurationRecord(real_hvcc);
    expect(real_parsed.ok(), "parse real OQ101 hvcC");
    expect(real_parsed.value().profile_idc == 2, "real Main10 profile");
    expect(real_parsed.value().chroma_format_idc == 1,
           "real 4:2:0 chroma");
    expect(real_parsed.value().bit_depth_luma_minus8 == 2,
           "real 10-bit luma");
    expect(real_parsed.value().bit_depth_chroma_minus8 == 2,
           "real 10-bit chroma");
    expect(real_parsed.value().nal_length_size == 4,
           "real 4-byte NAL length");
    auto rebuilt_real =
        panostitchkit::buildHevcDecoderConfigurationRecord(
            real_parsed.value());
    expect(rebuilt_real.ok(), "rebuild real hvcC");
    expect(rebuilt_real.value() == real_hvcc,
           "real hvcC exact parse/build round trip");
    auto real_sets =
        panostitchkit::extractHevcParameterSets(real_parsed.value());
    expect(real_sets.ok(), "extract real parameter sets");
    expect(real_sets.value().vps.size() == 23, "real VPS size");
    expect(real_sets.value().sps.size() == 39, "real SPS size");
    expect(real_sets.value().pps.size() == 12, "real PPS size");

    auto bad_reserved = real_hvcc;
    bad_reserved[13] &= 0x7fU;
    expect(!panostitchkit::parseHevcDecoderConfigurationRecord(bad_reserved),
           "reject invalid reserved bits");

    auto truncated = real_hvcc;
    truncated.pop_back();
    expect(!panostitchkit::parseHevcDecoderConfigurationRecord(truncated),
           "reject truncated NAL");

    auto trailing = real_hvcc;
    trailing.push_back(0);
    expect(!panostitchkit::parseHevcDecoderConfigurationRecord(trailing),
           "reject trailing bytes");

    auto wrong_nal_type = source;
    wrong_nal_type.arrays[0].nal_units[0][0] = 0x42;
    expect(!panostitchkit::buildHevcDecoderConfigurationRecord(wrong_nal_type),
           "builder rejects array/NAL type mismatch");

    const std::vector<std::uint8_t> access_unit = {
        0, 0, 0, 3, 0x26, 0x01, 0xaa,
        0, 0, 0, 2, 0x02, 0x01,
    };
    expect(panostitchkit::validateLengthPrefixedHevcAccessUnit(
               access_unit, 4)
               .ok(),
           "valid length-prefixed access unit");
    auto invalid_access_unit = access_unit;
    invalid_access_unit[3] = 100;
    expect(!panostitchkit::validateLengthPrefixedHevcAccessUnit(
                invalid_access_unit, 4),
           "reject out-of-bounds access unit");
    expect(!panostitchkit::validateLengthPrefixedHevcAccessUnit(
                access_unit, 3),
           "reject 3-byte NAL length");

    std::cout << "hevc_configuration tests passed\n";
    return 0;
}
