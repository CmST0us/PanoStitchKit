#include "panostitchkit/hevc_configuration.hpp"

#include <algorithm>
#include <limits>
#include <utility>

namespace panostitchkit {
namespace {

constexpr std::size_t kHvccFixedHeaderSize = 23;
constexpr std::size_t kMaximumHvccSize = 1024U * 1024U;
constexpr std::size_t kMaximumNalArrays = 64;
constexpr std::size_t kMaximumNalUnits = 4096;

class ByteReader {
public:
    ByteReader(const std::uint8_t* data, std::size_t size)
        : data_(data), size_(size) {}

    bool readU8(std::uint8_t* value) {
        if (offset_ >= size_) {
            return false;
        }
        *value = data_[offset_++];
        return true;
    }

    bool readU16(std::uint16_t* value) {
        if (remaining() < 2) {
            return false;
        }
        *value = static_cast<std::uint16_t>(
            (static_cast<std::uint16_t>(data_[offset_]) << 8U) |
            static_cast<std::uint16_t>(data_[offset_ + 1]));
        offset_ += 2;
        return true;
    }

    bool readU32(std::uint32_t* value) {
        if (remaining() < 4) {
            return false;
        }
        *value = (static_cast<std::uint32_t>(data_[offset_]) << 24U) |
                 (static_cast<std::uint32_t>(data_[offset_ + 1]) << 16U) |
                 (static_cast<std::uint32_t>(data_[offset_ + 2]) << 8U) |
                 static_cast<std::uint32_t>(data_[offset_ + 3]);
        offset_ += 4;
        return true;
    }

    bool readBytes(std::size_t count, std::vector<std::uint8_t>* value) {
        if (remaining() < count) {
            return false;
        }
        value->assign(data_ + offset_, data_ + offset_ + count);
        offset_ += count;
        return true;
    }

    std::size_t remaining() const noexcept { return size_ - offset_; }

private:
    const std::uint8_t* data_ = nullptr;
    std::size_t size_ = 0;
    std::size_t offset_ = 0;
};

void appendU16(std::vector<std::uint8_t>* bytes, std::uint16_t value) {
    bytes->push_back(static_cast<std::uint8_t>(value >> 8U));
    bytes->push_back(static_cast<std::uint8_t>(value));
}

void appendU32(std::vector<std::uint8_t>* bytes, std::uint32_t value) {
    bytes->push_back(static_cast<std::uint8_t>(value >> 24U));
    bytes->push_back(static_cast<std::uint8_t>(value >> 16U));
    bytes->push_back(static_cast<std::uint8_t>(value >> 8U));
    bytes->push_back(static_cast<std::uint8_t>(value));
}

bool validNalLengthSize(std::uint8_t value) {
    return value == 1 || value == 2 || value == 4;
}

Status validateRecordFields(const HevcDecoderConfigurationRecord& record) {
    if (record.profile_space > 3 || record.profile_idc > 31 ||
        record.min_spatial_segmentation_idc > 0x0fff ||
        record.parallelism_type > 3 || record.chroma_format_idc > 3 ||
        record.bit_depth_luma_minus8 > 7 ||
        record.bit_depth_chroma_minus8 > 7 ||
        record.constant_frame_rate > 3 || record.num_temporal_layers > 7) {
        return Status::error(ErrorCode::invalid_argument,
                             "hvcC header 字段超过规定 bit width");
    }
    if (!validNalLengthSize(record.nal_length_size)) {
        return Status::error(ErrorCode::unsupported,
                             "hvcC NAL length size 只支持 1、2、4");
    }
    if (record.arrays.size() > kMaximumNalArrays ||
        record.arrays.size() >
            static_cast<std::size_t>(std::numeric_limits<std::uint8_t>::max())) {
        return Status::error(ErrorCode::out_of_bounds,
                             "hvcC NAL array 数量过多");
    }

    std::size_t total_nal_units = 0;
    for (const auto& array : record.arrays) {
        if (array.nal_unit_type > 63 || array.nal_units.size() > 65535U) {
            return Status::error(ErrorCode::out_of_bounds,
                                 "hvcC NAL array type 或数量越界");
        }
        total_nal_units += array.nal_units.size();
        if (total_nal_units > kMaximumNalUnits) {
            return Status::error(ErrorCode::out_of_bounds,
                                 "hvcC NAL 总数超过安全上限");
        }
        for (const auto& nal : array.nal_units) {
            if (nal.size() < 2 || nal.size() > 65535U) {
                return Status::error(ErrorCode::invalid_argument,
                                     "hvcC NAL 长度不在 2..65535");
            }
            const std::uint8_t actual_type =
                static_cast<std::uint8_t>((nal[0] >> 1U) & 0x3fU);
            if (actual_type != array.nal_unit_type) {
                return Status::error(
                    ErrorCode::invalid_format,
                    "hvcC NAL type 与所在 array type 不一致");
            }
        }
    }
    return Status::success();
}

}  // namespace

Result<HevcDecoderConfigurationRecord> parseHevcDecoderConfigurationRecord(
    const std::uint8_t* data,
    std::size_t size) {
    if (data == nullptr || size < kHvccFixedHeaderSize) {
        return Status::error(ErrorCode::invalid_format,
                             "hvcC 为空或固定 header 被截断");
    }
    if (size > kMaximumHvccSize) {
        return Status::error(ErrorCode::out_of_bounds,
                             "hvcC 超过 1 MiB 安全上限");
    }

    ByteReader reader(data, size);
    HevcDecoderConfigurationRecord record;
    std::uint8_t byte = 0;
    if (!reader.readU8(&byte) || byte != 1) {
        return Status::error(ErrorCode::unsupported,
                             "hvcC configurationVersion 必须为 1");
    }
    if (!reader.readU8(&byte)) {
        return Status::error(ErrorCode::invalid_format, "hvcC profile 被截断");
    }
    record.profile_space = static_cast<std::uint8_t>(byte >> 6U);
    record.tier_flag = (byte & 0x20U) != 0;
    record.profile_idc = static_cast<std::uint8_t>(byte & 0x1fU);
    if (!reader.readU32(&record.profile_compatibility_flags)) {
        return Status::error(ErrorCode::invalid_format,
                             "hvcC compatibility flags 被截断");
    }
    for (auto& value : record.constraint_indicator_flags) {
        if (!reader.readU8(&value)) {
            return Status::error(ErrorCode::invalid_format,
                                 "hvcC constraint flags 被截断");
        }
    }
    if (!reader.readU8(&record.level_idc)) {
        return Status::error(ErrorCode::invalid_format, "hvcC level 被截断");
    }

    std::uint16_t word = 0;
    if (!reader.readU16(&word) || (word & 0xf000U) != 0xf000U) {
        return Status::error(ErrorCode::invalid_format,
                             "hvcC min_spatial reserved bits 非 1 或被截断");
    }
    record.min_spatial_segmentation_idc =
        static_cast<std::uint16_t>(word & 0x0fffU);
    if (!reader.readU8(&byte) || (byte & 0xfcU) != 0xfcU) {
        return Status::error(ErrorCode::invalid_format,
                             "hvcC parallelism reserved bits 非 1 或被截断");
    }
    record.parallelism_type = static_cast<std::uint8_t>(byte & 0x03U);
    if (!reader.readU8(&byte) || (byte & 0xfcU) != 0xfcU) {
        return Status::error(ErrorCode::invalid_format,
                             "hvcC chroma reserved bits 非 1 或被截断");
    }
    record.chroma_format_idc = static_cast<std::uint8_t>(byte & 0x03U);
    if (!reader.readU8(&byte) || (byte & 0xf8U) != 0xf8U) {
        return Status::error(ErrorCode::invalid_format,
                             "hvcC luma depth reserved bits 非 1 或被截断");
    }
    record.bit_depth_luma_minus8 = static_cast<std::uint8_t>(byte & 0x07U);
    if (!reader.readU8(&byte) || (byte & 0xf8U) != 0xf8U) {
        return Status::error(ErrorCode::invalid_format,
                             "hvcC chroma depth reserved bits 非 1 或被截断");
    }
    record.bit_depth_chroma_minus8 = static_cast<std::uint8_t>(byte & 0x07U);
    if (!reader.readU16(&record.average_frame_rate) || !reader.readU8(&byte)) {
        return Status::error(ErrorCode::invalid_format,
                             "hvcC frame-rate/temporal header 被截断");
    }
    record.constant_frame_rate = static_cast<std::uint8_t>(byte >> 6U);
    record.num_temporal_layers = static_cast<std::uint8_t>((byte >> 3U) & 7U);
    record.temporal_id_nested = (byte & 4U) != 0;
    record.nal_length_size = static_cast<std::uint8_t>((byte & 3U) + 1U);
    if (!validNalLengthSize(record.nal_length_size)) {
        return Status::error(ErrorCode::unsupported,
                             "hvcC 使用不支持的 3-byte NAL length");
    }

    std::uint8_t array_count = 0;
    if (!reader.readU8(&array_count)) {
        return Status::error(ErrorCode::invalid_format,
                             "hvcC numOfArrays 被截断");
    }
    if (array_count > kMaximumNalArrays) {
        return Status::error(ErrorCode::out_of_bounds,
                             "hvcC NAL array 数量超过安全上限");
    }
    record.arrays.reserve(array_count);

    std::size_t total_nal_units = 0;
    for (std::uint8_t array_index = 0; array_index < array_count;
         ++array_index) {
        if (!reader.readU8(&byte) || (byte & 0x40U) != 0) {
            return Status::error(ErrorCode::invalid_format,
                                 "hvcC array header 被截断或 reserved bit 非 0");
        }
        HevcConfigurationNalArray array;
        array.array_completeness = (byte & 0x80U) != 0;
        array.nal_unit_type = static_cast<std::uint8_t>(byte & 0x3fU);

        std::uint16_t nal_count = 0;
        if (!reader.readU16(&nal_count)) {
            return Status::error(ErrorCode::invalid_format,
                                 "hvcC numNalus 被截断");
        }
        total_nal_units += nal_count;
        if (total_nal_units > kMaximumNalUnits) {
            return Status::error(ErrorCode::out_of_bounds,
                                 "hvcC NAL 总数超过安全上限");
        }
        array.nal_units.reserve(nal_count);
        for (std::uint16_t nal_index = 0; nal_index < nal_count; ++nal_index) {
            std::uint16_t nal_size = 0;
            std::vector<std::uint8_t> nal;
            if (!reader.readU16(&nal_size) || nal_size < 2 ||
                !reader.readBytes(nal_size, &nal)) {
                return Status::error(ErrorCode::invalid_format,
                                     "hvcC NAL 长度非法或 payload 被截断");
            }
            const std::uint8_t actual_type =
                static_cast<std::uint8_t>((nal[0] >> 1U) & 0x3fU);
            if (actual_type != array.nal_unit_type) {
                return Status::error(
                    ErrorCode::invalid_format,
                    "hvcC NAL type 与所在 array type 不一致");
            }
            array.nal_units.push_back(std::move(nal));
        }
        record.arrays.push_back(std::move(array));
    }
    if (reader.remaining() != 0) {
        return Status::error(ErrorCode::invalid_format,
                             "hvcC arrays 后存在尾随字节");
    }
    return record;
}

Result<std::vector<std::uint8_t>> buildHevcDecoderConfigurationRecord(
    const HevcDecoderConfigurationRecord& record) {
    const Status validation = validateRecordFields(record);
    if (!validation) {
        return validation;
    }

    std::size_t output_size = kHvccFixedHeaderSize;
    for (const auto& array : record.arrays) {
        if (output_size > kMaximumHvccSize - 3U) {
            return Status::error(ErrorCode::out_of_bounds,
                                 "hvcC builder size 溢出");
        }
        output_size += 3;
        for (const auto& nal : array.nal_units) {
            if (output_size > kMaximumHvccSize - 2U - nal.size()) {
                return Status::error(ErrorCode::out_of_bounds,
                                     "hvcC builder 超过 1 MiB 安全上限");
            }
            output_size += 2U + nal.size();
        }
    }

    std::vector<std::uint8_t> bytes;
    bytes.reserve(output_size);
    bytes.push_back(1);
    bytes.push_back(static_cast<std::uint8_t>(
        (record.profile_space << 6U) |
        (record.tier_flag ? 0x20U : 0U) | record.profile_idc));
    appendU32(&bytes, record.profile_compatibility_flags);
    bytes.insert(bytes.end(), record.constraint_indicator_flags.begin(),
                 record.constraint_indicator_flags.end());
    bytes.push_back(record.level_idc);
    appendU16(&bytes, static_cast<std::uint16_t>(
                          0xf000U | record.min_spatial_segmentation_idc));
    bytes.push_back(static_cast<std::uint8_t>(0xfcU |
                                              record.parallelism_type));
    bytes.push_back(static_cast<std::uint8_t>(0xfcU |
                                              record.chroma_format_idc));
    bytes.push_back(static_cast<std::uint8_t>(0xf8U |
                                              record.bit_depth_luma_minus8));
    bytes.push_back(static_cast<std::uint8_t>(
        0xf8U | record.bit_depth_chroma_minus8));
    appendU16(&bytes, record.average_frame_rate);
    bytes.push_back(static_cast<std::uint8_t>(
        (record.constant_frame_rate << 6U) |
        (record.num_temporal_layers << 3U) |
        (record.temporal_id_nested ? 4U : 0U) |
        (record.nal_length_size - 1U)));
    bytes.push_back(static_cast<std::uint8_t>(record.arrays.size()));

    for (const auto& array : record.arrays) {
        bytes.push_back(static_cast<std::uint8_t>(
            (array.array_completeness ? 0x80U : 0U) |
            array.nal_unit_type));
        appendU16(&bytes,
                  static_cast<std::uint16_t>(array.nal_units.size()));
        for (const auto& nal : array.nal_units) {
            appendU16(&bytes, static_cast<std::uint16_t>(nal.size()));
            bytes.insert(bytes.end(), nal.begin(), nal.end());
        }
    }
    return bytes;
}

Result<HevcParameterSets> extractHevcParameterSets(
    const HevcDecoderConfigurationRecord& record) {
    HevcParameterSets result;
    result.nal_length_size = record.nal_length_size;
    for (const auto& array : record.arrays) {
        if (array.nal_units.empty()) {
            continue;
        }
        if (array.nal_unit_type == 32 && result.vps.empty()) {
            result.vps = array.nal_units.front();
        } else if (array.nal_unit_type == 33 && result.sps.empty()) {
            result.sps = array.nal_units.front();
        } else if (array.nal_unit_type == 34 && result.pps.empty()) {
            result.pps = array.nal_units.front();
        }
    }
    if (result.vps.empty() || result.sps.empty() || result.pps.empty()) {
        return Status::error(ErrorCode::invalid_format,
                             "hvcC 缺少 VPS/SPS/PPS 中的一种或多种");
    }
    return result;
}

Status validateLengthPrefixedHevcAccessUnit(const std::uint8_t* data,
                                            std::size_t size,
                                            std::uint8_t nal_length_size) {
    if (!validNalLengthSize(nal_length_size)) {
        return Status::error(ErrorCode::unsupported,
                             "HEVC NAL length size 只支持 1、2、4");
    }
    if (data == nullptr || size == 0) {
        return Status::error(ErrorCode::invalid_argument,
                             "HEVC access unit 不能为空");
    }

    std::size_t offset = 0;
    while (offset < size) {
        if (size - offset < nal_length_size) {
            return Status::error(ErrorCode::invalid_format,
                                 "HEVC NAL 长度字段被截断");
        }
        std::uint32_t nal_size = 0;
        for (std::uint8_t index = 0; index < nal_length_size; ++index) {
            nal_size = (nal_size << 8U) | data[offset + index];
        }
        offset += nal_length_size;
        if (nal_size < 2 || static_cast<std::size_t>(nal_size) > size - offset) {
            return Status::error(ErrorCode::invalid_format,
                                 "HEVC NAL 长度越界或小于 NAL header");
        }
        offset += nal_size;
    }
    return Status::success();
}

}  // namespace panostitchkit
