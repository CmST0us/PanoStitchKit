#include "hevc_annexb.hpp"

#include <limits>

namespace panostitchkit {
namespace internal {
namespace {

// RBSP 位读取器。构造时先去掉 emulation prevention 字节（00 00 03 -> 00 00），
// 否则 profile_tier_level 中连续的零会被 03 打断。
class RbspBitReader {
public:
    RbspBitReader(const std::uint8_t* data, std::size_t size) {
        bytes_.reserve(size);
        std::size_t zeros = 0U;
        for (std::size_t index = 0; index < size; ++index) {
            const std::uint8_t value = data[index];
            if (zeros >= 2U && value == 0x03U) {
                zeros = 0U;
                continue;
            }
            bytes_.push_back(value);
            zeros = value == 0x00U ? zeros + 1U : 0U;
        }
    }

    bool exhausted() const noexcept {
        return position_ >= bytes_.size() * 8U;
    }

    // 读取 count(<=32) 位；越界时置位溢出标记并返回 0。
    std::uint32_t read(unsigned count) {
        std::uint32_t value = 0U;
        for (unsigned index = 0; index < count; ++index) {
            if (position_ >= bytes_.size() * 8U) {
                overflow_ = true;
                return 0U;
            }
            const std::size_t byte = position_ >> 3U;
            const unsigned shift = 7U - static_cast<unsigned>(position_ & 7U);
            value = (value << 1U) |
                    ((bytes_[byte] >> shift) & 0x01U);
            ++position_;
        }
        return value;
    }

    // Exp-Golomb 无符号。限制前导零个数，避免损坏码流导致长循环。
    std::uint32_t readUnsignedExpGolomb() {
        unsigned leading_zeros = 0U;
        while (!overflow_ && read(1U) == 0U) {
            ++leading_zeros;
            if (leading_zeros > 31U) {
                overflow_ = true;
                return 0U;
            }
        }
        if (overflow_) return 0U;
        if (leading_zeros == 0U) return 0U;
        return (1U << leading_zeros) - 1U + read(leading_zeros);
    }

    void skip(unsigned count) {
        for (unsigned index = 0; index < count; ++index) read(1U);
    }

    bool overflow() const noexcept { return overflow_; }

private:
    std::vector<std::uint8_t> bytes_;
    std::size_t position_ = 0U;
    bool overflow_ = false;
};

}  // namespace

std::vector<std::vector<std::uint8_t>> splitAnnexBNalUnits(
    const std::uint8_t* data, std::size_t size) {
    std::vector<std::vector<std::uint8_t>> nal_units;
    if (data == nullptr || size < 4U) return nal_units;

    const auto start_code_length = [&](std::size_t index) -> std::size_t {
        if (index + 3U <= size && data[index] == 0U && data[index + 1U] == 0U &&
            data[index + 2U] == 1U) {
            return 3U;
        }
        if (index + 4U <= size && data[index] == 0U && data[index + 1U] == 0U &&
            data[index + 2U] == 0U && data[index + 3U] == 1U) {
            return 4U;
        }
        return 0U;
    };

    std::size_t cursor = 0U;
    while (cursor < size && start_code_length(cursor) == 0U) ++cursor;
    while (cursor < size) {
        const std::size_t prefix = start_code_length(cursor);
        if (prefix == 0U) break;
        const std::size_t payload_begin = cursor + prefix;
        std::size_t next = payload_begin;
        while (next < size && start_code_length(next) == 0U) ++next;
        std::size_t payload_end = next;
        // 起始码前可能有作为分隔填充的尾随零字节，不属于 NAL 载荷。
        while (payload_end > payload_begin && data[payload_end - 1U] == 0U) {
            --payload_end;
        }
        if (payload_end > payload_begin) {
            nal_units.emplace_back(data + payload_begin, data + payload_end);
        }
        cursor = next;
    }
    return nal_units;
}

Result<std::vector<std::uint8_t>> buildLengthPrefixedAccessUnit(
    const std::vector<std::vector<std::uint8_t>>& nal_units) {
    if (nal_units.empty()) {
        return Status::error(ErrorCode::invalid_argument,
                             "Annex-B access unit 不包含任何 NAL");
    }
    std::size_t total = 0U;
    for (const auto& nal : nal_units) {
        if (nal.empty()) {
            return Status::error(ErrorCode::invalid_argument,
                                 "Annex-B access unit 含空 NAL");
        }
        if (nal.size() >
            static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max())) {
            return Status::error(ErrorCode::out_of_bounds,
                                 "单个 NAL 超过 4 字节长度字段的表示范围");
        }
        if (total > std::numeric_limits<std::size_t>::max() - nal.size() - 4U) {
            return Status::error(ErrorCode::out_of_bounds,
                                 "length-prefixed access unit 长度溢出");
        }
        total += nal.size() + 4U;
    }
    std::vector<std::uint8_t> output;
    output.reserve(total);
    for (const auto& nal : nal_units) {
        const auto length = static_cast<std::uint32_t>(nal.size());
        output.push_back(static_cast<std::uint8_t>((length >> 24) & 0xffU));
        output.push_back(static_cast<std::uint8_t>((length >> 16) & 0xffU));
        output.push_back(static_cast<std::uint8_t>((length >> 8) & 0xffU));
        output.push_back(static_cast<std::uint8_t>(length & 0xffU));
        output.insert(output.end(), nal.begin(), nal.end());
    }
    return output;
}

Result<HevcSpsConfigurationFields> parseHevcSpsConfigurationFields(
    const std::vector<std::uint8_t>& sps_nal) {
    if (sps_nal.size() < 4U || hevcNalUnitType(sps_nal) != kHevcNalSps) {
        return Status::error(ErrorCode::invalid_format,
                             "SPS NAL 缺失或 nal_unit_type 不是 33");
    }
    // 跳过 2 字节 NAL header 后才是 RBSP。
    RbspBitReader reader(sps_nal.data() + 2U, sps_nal.size() - 2U);
    HevcSpsConfigurationFields fields;

    reader.read(4U);  // sps_video_parameter_set_id
    const std::uint32_t max_sub_layers_minus1 = reader.read(3U);
    fields.num_temporal_layers =
        static_cast<std::uint8_t>(max_sub_layers_minus1 + 1U);
    fields.temporal_id_nested = reader.read(1U) != 0U;

    // profile_tier_level(profilePresentFlag=1, max_sub_layers_minus1)
    fields.profile_space = static_cast<std::uint8_t>(reader.read(2U));
    fields.tier_flag = reader.read(1U) != 0U;
    fields.profile_idc = static_cast<std::uint8_t>(reader.read(5U));
    fields.profile_compatibility_flags = reader.read(32U);
    // 紧随其后的 48 位就是 hvcC 的 6 个 constraint indicator 字节。
    for (std::size_t index = 0; index < 6U; ++index) {
        fields.constraint_indicator_flags[index] =
            static_cast<std::uint8_t>(reader.read(8U));
    }
    fields.level_idc = static_cast<std::uint8_t>(reader.read(8U));

    std::vector<bool> sub_layer_profile_present(max_sub_layers_minus1, false);
    std::vector<bool> sub_layer_level_present(max_sub_layers_minus1, false);
    for (std::uint32_t index = 0; index < max_sub_layers_minus1; ++index) {
        sub_layer_profile_present[index] = reader.read(1U) != 0U;
        sub_layer_level_present[index] = reader.read(1U) != 0U;
    }
    if (max_sub_layers_minus1 > 0U) {
        for (std::uint32_t index = max_sub_layers_minus1; index < 8U; ++index) {
            reader.read(2U);  // reserved_zero_2bits
        }
    }
    for (std::uint32_t index = 0; index < max_sub_layers_minus1; ++index) {
        if (sub_layer_profile_present[index]) {
            reader.skip(88U);  // 与 general_ 部分同构，共 88 位
        }
        if (sub_layer_level_present[index]) {
            reader.read(8U);
        }
    }

    reader.readUnsignedExpGolomb();  // sps_seq_parameter_set_id
    const std::uint32_t chroma_format_idc = reader.readUnsignedExpGolomb();
    fields.chroma_format_idc = static_cast<std::uint8_t>(chroma_format_idc);
    if (chroma_format_idc == 3U) {
        reader.read(1U);  // separate_colour_plane_flag
    }
    reader.readUnsignedExpGolomb();  // pic_width_in_luma_samples
    reader.readUnsignedExpGolomb();  // pic_height_in_luma_samples
    if (reader.read(1U) != 0U) {     // conformance_window_flag
        reader.readUnsignedExpGolomb();
        reader.readUnsignedExpGolomb();
        reader.readUnsignedExpGolomb();
        reader.readUnsignedExpGolomb();
    }
    fields.bit_depth_luma_minus8 =
        static_cast<std::uint8_t>(reader.readUnsignedExpGolomb());
    fields.bit_depth_chroma_minus8 =
        static_cast<std::uint8_t>(reader.readUnsignedExpGolomb());

    if (reader.overflow()) {
        return Status::error(ErrorCode::invalid_format,
                             "SPS 在解析到位深字段之前就已耗尽");
    }
    if (fields.chroma_format_idc > 3U || fields.bit_depth_luma_minus8 > 8U ||
        fields.bit_depth_chroma_minus8 > 8U) {
        return Status::error(ErrorCode::invalid_format,
                             "SPS 的色度格式或位深超出 HEVC 允许范围");
    }
    return fields;
}

Result<HevcDecoderConfigurationRecord> buildHevcConfigurationFromParameterSets(
    const std::vector<std::uint8_t>& vps,
    const std::vector<std::uint8_t>& sps,
    const std::vector<std::uint8_t>& pps) {
    if (hevcNalUnitType(vps) != kHevcNalVps) {
        return Status::error(ErrorCode::invalid_format,
                             "VPS NAL 的 nal_unit_type 不是 32");
    }
    if (hevcNalUnitType(pps) != kHevcNalPps) {
        return Status::error(ErrorCode::invalid_format,
                             "PPS NAL 的 nal_unit_type 不是 34");
    }
    auto fields = parseHevcSpsConfigurationFields(sps);
    if (!fields) return fields.status();

    HevcDecoderConfigurationRecord record;
    record.profile_space = fields.value().profile_space;
    record.tier_flag = fields.value().tier_flag;
    record.profile_idc = fields.value().profile_idc;
    record.profile_compatibility_flags =
        fields.value().profile_compatibility_flags;
    record.constraint_indicator_flags =
        fields.value().constraint_indicator_flags;
    record.level_idc = fields.value().level_idc;
    record.chroma_format_idc = fields.value().chroma_format_idc;
    record.bit_depth_luma_minus8 = fields.value().bit_depth_luma_minus8;
    record.bit_depth_chroma_minus8 = fields.value().bit_depth_chroma_minus8;
    record.num_temporal_layers = fields.value().num_temporal_layers;
    record.temporal_id_nested = fields.value().temporal_id_nested;
    record.nal_length_size = 4U;
    // min_spatial_segmentation_idc/parallelism_type/average_frame_rate 需要
    // 解析 VUI 与 PPS 才能确定；hvcC 允许用 0 表示"未指明"，这里保持保守值，
    // 不猜测。
    record.min_spatial_segmentation_idc = 0U;
    record.parallelism_type = 0U;
    record.average_frame_rate = 0U;
    record.constant_frame_rate = 0U;
    record.arrays = {
        {true, kHevcNalVps, {vps}},
        {true, kHevcNalSps, {sps}},
        {true, kHevcNalPps, {pps}},
    };
    return record;
}

}  // namespace internal
}  // namespace panostitchkit
