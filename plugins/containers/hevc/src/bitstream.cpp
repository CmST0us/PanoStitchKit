#include "pano/containers/hevc/bitstream.hpp"

#include <limits>

namespace pano::containers::hevc {
namespace {

// RBSP 位读取器：构造时去掉 emulation prevention 的 0x03，之后按位读。
//
// 越界不抛异常也不返回错误，而是置溢出标记并返回 0——解析路径上每一步都判错
// 会把语法流程淹掉，而这里真正要回答的只有一个问题："读到需要的字段之前，
// 数据够不够。" 读完统一查一次 overflow()。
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

    // 读 count(<=32) 位；越界置溢出标记并返回 0。
    std::uint32_t read(unsigned count) {
        std::uint32_t value = 0U;
        for (unsigned index = 0; index < count; ++index) {
            if (position_ >= bytes_.size() * 8U) {
                overflow_ = true;
                return 0U;
            }
            const std::size_t byte = position_ >> 3U;
            const unsigned shift = 7U - static_cast<unsigned>(position_ & 7U);
            value = (value << 1U) | ((bytes_[byte] >> shift) & 0x01U);
            ++position_;
        }
        return value;
    }

    // 无符号 Exp-Golomb。前导零个数设上限：损坏的码流否则会让这里空转很久。
    std::uint32_t readUnsignedExpGolomb() {
        unsigned leadingZeros = 0U;
        while (!overflow_ && read(1U) == 0U) {
            ++leadingZeros;
            if (leadingZeros > 31U) {
                overflow_ = true;
                return 0U;
            }
        }
        if (overflow_) return 0U;
        if (leadingZeros == 0U) return 0U;
        return (1U << leadingZeros) - 1U + read(leadingZeros);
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

std::vector<std::vector<std::uint8_t>> splitAnnexBNalUnits(const std::uint8_t* data,
                                                           std::size_t size) {
    std::vector<std::vector<std::uint8_t>> nalUnits;
    if (data == nullptr || size < 4U) return nalUnits;

    const auto startCodeLength = [&](std::size_t index) -> std::size_t {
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
    while (cursor < size && startCodeLength(cursor) == 0U) ++cursor;
    while (cursor < size) {
        const std::size_t prefix = startCodeLength(cursor);
        if (prefix == 0U) break;
        const std::size_t payloadBegin = cursor + prefix;
        std::size_t next = payloadBegin;
        while (next < size && startCodeLength(next) == 0U) ++next;
        std::size_t payloadEnd = next;
        // 起始码前可能有作为分隔填充的尾随零字节，不属于 NAL 载荷。
        while (payloadEnd > payloadBegin && data[payloadEnd - 1U] == 0U) {
            --payloadEnd;
        }
        if (payloadEnd > payloadBegin) {
            nalUnits.emplace_back(data + payloadBegin, data + payloadEnd);
        }
        cursor = next;
    }
    return nalUnits;
}

Result<std::vector<std::uint8_t>> buildLengthPrefixedAccessUnit(
    const std::vector<std::vector<std::uint8_t>>& nalUnits) {
    if (nalUnits.empty()) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "Annex-B access unit 不包含任何 NAL");
    }
    std::size_t total = 0U;
    for (const auto& nal : nalUnits) {
        if (nal.empty()) {
            return makeError(domain::contracts, ErrorCode::invalidArgument,
                             "Annex-B access unit 含空 NAL");
        }
        if (nal.size() >
            static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max())) {
            return makeError(domain::contracts, ErrorCode::outOfBounds,
                             "单个 NAL 超过 4 字节长度字段的表示范围");
        }
        if (total > std::numeric_limits<std::size_t>::max() - nal.size() - 4U) {
            return makeError(domain::contracts, ErrorCode::outOfBounds,
                             "length-prefixed access unit 长度溢出");
        }
        total += nal.size() + 4U;
    }
    std::vector<std::uint8_t> output;
    output.reserve(total);
    for (const auto& nal : nalUnits) {
        const auto length = static_cast<std::uint32_t>(nal.size());
        output.push_back(static_cast<std::uint8_t>((length >> 24) & 0xffU));
        output.push_back(static_cast<std::uint8_t>((length >> 16) & 0xffU));
        output.push_back(static_cast<std::uint8_t>((length >> 8) & 0xffU));
        output.push_back(static_cast<std::uint8_t>(length & 0xffU));
        output.insert(output.end(), nal.begin(), nal.end());
    }
    return output;
}

Result<SpsConfigurationFields> parseSpsConfigurationFields(
    const std::vector<std::uint8_t>& spsNal) {
    if (spsNal.size() < 4U || nalUnitType(spsNal) != kNalSps) {
        return makeError(domain::contracts, ErrorCode::invalidFormat,
                         "SPS NAL 缺失或 nal_unit_type 不是 33");
    }
    // 跳过 2 字节 NAL header 之后才是 RBSP。
    RbspBitReader reader(spsNal.data() + 2U, spsNal.size() - 2U);
    SpsConfigurationFields fields;

    reader.read(4U);  // sps_video_parameter_set_id
    const std::uint32_t maxSubLayersMinus1 = reader.read(3U);
    fields.numTemporalLayers = static_cast<std::uint8_t>(maxSubLayersMinus1 + 1U);
    fields.temporalIdNested = reader.read(1U) != 0U;

    // profile_tier_level(profilePresentFlag = 1, maxSubLayersMinus1)
    fields.profileSpace = static_cast<std::uint8_t>(reader.read(2U));
    fields.tierFlag = reader.read(1U) != 0U;
    fields.profileIdc = static_cast<std::uint8_t>(reader.read(5U));
    fields.profileCompatibilityFlags = reader.read(32U);
    // 紧随其后的 48 位就是 hvcC 的 6 个 constraint indicator 字节。
    for (std::size_t index = 0; index < 6U; ++index) {
        fields.constraintIndicatorFlags[index] =
            static_cast<std::uint8_t>(reader.read(8U));
    }
    fields.levelIdc = static_cast<std::uint8_t>(reader.read(8U));

    std::vector<bool> subLayerProfilePresent(maxSubLayersMinus1, false);
    std::vector<bool> subLayerLevelPresent(maxSubLayersMinus1, false);
    for (std::uint32_t index = 0; index < maxSubLayersMinus1; ++index) {
        subLayerProfilePresent[index] = reader.read(1U) != 0U;
        subLayerLevelPresent[index] = reader.read(1U) != 0U;
    }
    if (maxSubLayersMinus1 > 0U) {
        // 规范要求把 present flag 数组补齐到 8 项，多出来的是 reserved。
        for (std::uint32_t index = maxSubLayersMinus1; index < 8U; ++index) {
            reader.read(2U);  // reserved_zero_2bits
        }
    }
    for (std::uint32_t index = 0; index < maxSubLayersMinus1; ++index) {
        if (subLayerProfilePresent[index]) {
            reader.skip(88U);  // 与 general_ 部分同构，共 88 位
        }
        if (subLayerLevelPresent[index]) {
            reader.read(8U);
        }
    }

    reader.readUnsignedExpGolomb();  // sps_seq_parameter_set_id
    const std::uint32_t chromaFormatIdc = reader.readUnsignedExpGolomb();
    fields.chromaFormatIdc = static_cast<std::uint8_t>(chromaFormatIdc);
    if (chromaFormatIdc == 3U) {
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
    fields.bitDepthLumaMinus8 =
        static_cast<std::uint8_t>(reader.readUnsignedExpGolomb());
    fields.bitDepthChromaMinus8 =
        static_cast<std::uint8_t>(reader.readUnsignedExpGolomb());

    if (reader.overflow()) {
        return makeError(domain::contracts, ErrorCode::invalidFormat,
                         "SPS 在解析到位深字段之前就已耗尽");
    }
    if (fields.chromaFormatIdc > 3U || fields.bitDepthLumaMinus8 > 8U ||
        fields.bitDepthChromaMinus8 > 8U) {
        return makeError(domain::contracts, ErrorCode::invalidFormat,
                         "SPS 的色度格式或位深超出 HEVC 允许范围");
    }
    return fields;
}

Result<DecoderConfigurationRecord> buildConfigurationFromParameterSets(
    const std::vector<std::uint8_t>& vps, const std::vector<std::uint8_t>& sps,
    const std::vector<std::uint8_t>& pps) {
    if (nalUnitType(vps) != kNalVps) {
        return makeError(domain::contracts, ErrorCode::invalidFormat,
                         "VPS NAL 的 nal_unit_type 不是 32");
    }
    if (nalUnitType(pps) != kNalPps) {
        return makeError(domain::contracts, ErrorCode::invalidFormat,
                         "PPS NAL 的 nal_unit_type 不是 34");
    }
    auto fields = parseSpsConfigurationFields(sps);
    if (!fields) return std::move(fields).error();

    DecoderConfigurationRecord record;
    record.profileSpace = fields.value().profileSpace;
    record.tierFlag = fields.value().tierFlag;
    record.profileIdc = fields.value().profileIdc;
    record.profileCompatibilityFlags = fields.value().profileCompatibilityFlags;
    record.constraintIndicatorFlags = fields.value().constraintIndicatorFlags;
    record.levelIdc = fields.value().levelIdc;
    record.chromaFormatIdc = fields.value().chromaFormatIdc;
    record.bitDepthLumaMinus8 = fields.value().bitDepthLumaMinus8;
    record.bitDepthChromaMinus8 = fields.value().bitDepthChromaMinus8;
    record.numTemporalLayers = fields.value().numTemporalLayers;
    record.temporalIdNested = fields.value().temporalIdNested;
    record.nalLengthSize = 4U;
    // minSpatialSegmentationIdc / parallelismType / averageFrameRate 要解析 VUI
    // 与 PPS 才能确定；hvcC 允许用 0 表示"未指明"。保持保守值，不猜。
    record.minSpatialSegmentationIdc = 0U;
    record.parallelismType = 0U;
    record.averageFrameRate = 0U;
    record.constantFrameRate = 0U;
    record.arrays = {
        {true, kNalVps, {vps}},
        {true, kNalSps, {sps}},
        {true, kNalPps, {pps}},
    };
    return record;
}

}  // namespace pano::containers::hevc
