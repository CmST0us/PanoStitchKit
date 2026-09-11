#include "pano/containers/hevc/configuration.hpp"

#include <algorithm>
#include <limits>
#include <utility>

namespace pano::containers::hevc {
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

Status validateRecordFields(const DecoderConfigurationRecord& record) {
    if (record.profileSpace > 3 || record.profileIdc > 31 ||
        record.minSpatialSegmentationIdc > 0x0fff ||
        record.parallelismType > 3 || record.chromaFormatIdc > 3 ||
        record.bitDepthLumaMinus8 > 7 ||
        record.bitDepthChromaMinus8 > 7 ||
        record.constantFrameRate > 3 || record.numTemporalLayers > 7) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                             "hvcC header 字段超过规定 bit width");
    }
    if (!validNalLengthSize(record.nalLengthSize)) {
        return makeError(domain::contracts, ErrorCode::unsupported,
                             "hvcC NAL length size 只支持 1、2、4");
    }
    if (record.arrays.size() > kMaximumNalArrays ||
        record.arrays.size() >
            static_cast<std::size_t>(std::numeric_limits<std::uint8_t>::max())) {
        return makeError(domain::contracts, ErrorCode::outOfBounds,
                             "hvcC NAL array 数量过多");
    }

    std::size_t total_nal_units = 0;
    for (const auto& array : record.arrays) {
        if (array.nalUnitType > 63 || array.nalUnits.size() > 65535U) {
            return makeError(domain::contracts, ErrorCode::outOfBounds,
                                 "hvcC NAL array type 或数量越界");
        }
        total_nal_units += array.nalUnits.size();
        if (total_nal_units > kMaximumNalUnits) {
            return makeError(domain::contracts, ErrorCode::outOfBounds,
                                 "hvcC NAL 总数超过安全上限");
        }
        for (const auto& nal : array.nalUnits) {
            if (nal.size() < 2 || nal.size() > 65535U) {
                return makeError(domain::contracts, ErrorCode::invalidArgument,
                                     "hvcC NAL 长度不在 2..65535");
            }
            const std::uint8_t actual_type =
                static_cast<std::uint8_t>((nal[0] >> 1U) & 0x3fU);
            if (actual_type != array.nalUnitType) {
                return makeError(domain::contracts, 
                    ErrorCode::invalidFormat,
                    "hvcC NAL type 与所在 array type 不一致");
            }
        }
    }
    return success();
}

}  // namespace

Result<DecoderConfigurationRecord> parseConfigurationRecord(
    const std::uint8_t* data,
    std::size_t size) {
    if (data == nullptr || size < kHvccFixedHeaderSize) {
        return makeError(domain::contracts, ErrorCode::invalidFormat,
                             "hvcC 为空或固定 header 被截断");
    }
    if (size > kMaximumHvccSize) {
        return makeError(domain::contracts, ErrorCode::outOfBounds,
                             "hvcC 超过 1 MiB 安全上限");
    }

    ByteReader reader(data, size);
    DecoderConfigurationRecord record;
    std::uint8_t byte = 0;
    if (!reader.readU8(&byte) || byte != 1) {
        return makeError(domain::contracts, ErrorCode::unsupported,
                             "hvcC configurationVersion 必须为 1");
    }
    if (!reader.readU8(&byte)) {
        return makeError(domain::contracts, ErrorCode::invalidFormat, "hvcC profile 被截断");
    }
    record.profileSpace = static_cast<std::uint8_t>(byte >> 6U);
    record.tierFlag = (byte & 0x20U) != 0;
    record.profileIdc = static_cast<std::uint8_t>(byte & 0x1fU);
    if (!reader.readU32(&record.profileCompatibilityFlags)) {
        return makeError(domain::contracts, ErrorCode::invalidFormat,
                             "hvcC compatibility flags 被截断");
    }
    for (auto& value : record.constraintIndicatorFlags) {
        if (!reader.readU8(&value)) {
            return makeError(domain::contracts, ErrorCode::invalidFormat,
                                 "hvcC constraint flags 被截断");
        }
    }
    if (!reader.readU8(&record.levelIdc)) {
        return makeError(domain::contracts, ErrorCode::invalidFormat, "hvcC level 被截断");
    }

    std::uint16_t word = 0;
    if (!reader.readU16(&word) || (word & 0xf000U) != 0xf000U) {
        return makeError(domain::contracts, ErrorCode::invalidFormat,
                             "hvcC min_spatial reserved bits 非 1 或被截断");
    }
    record.minSpatialSegmentationIdc =
        static_cast<std::uint16_t>(word & 0x0fffU);
    if (!reader.readU8(&byte) || (byte & 0xfcU) != 0xfcU) {
        return makeError(domain::contracts, ErrorCode::invalidFormat,
                             "hvcC parallelism reserved bits 非 1 或被截断");
    }
    record.parallelismType = static_cast<std::uint8_t>(byte & 0x03U);
    if (!reader.readU8(&byte) || (byte & 0xfcU) != 0xfcU) {
        return makeError(domain::contracts, ErrorCode::invalidFormat,
                             "hvcC chroma reserved bits 非 1 或被截断");
    }
    record.chromaFormatIdc = static_cast<std::uint8_t>(byte & 0x03U);
    if (!reader.readU8(&byte) || (byte & 0xf8U) != 0xf8U) {
        return makeError(domain::contracts, ErrorCode::invalidFormat,
                             "hvcC luma depth reserved bits 非 1 或被截断");
    }
    record.bitDepthLumaMinus8 = static_cast<std::uint8_t>(byte & 0x07U);
    if (!reader.readU8(&byte) || (byte & 0xf8U) != 0xf8U) {
        return makeError(domain::contracts, ErrorCode::invalidFormat,
                             "hvcC chroma depth reserved bits 非 1 或被截断");
    }
    record.bitDepthChromaMinus8 = static_cast<std::uint8_t>(byte & 0x07U);
    if (!reader.readU16(&record.averageFrameRate) || !reader.readU8(&byte)) {
        return makeError(domain::contracts, ErrorCode::invalidFormat,
                             "hvcC frame-rate/temporal header 被截断");
    }
    record.constantFrameRate = static_cast<std::uint8_t>(byte >> 6U);
    record.numTemporalLayers = static_cast<std::uint8_t>((byte >> 3U) & 7U);
    record.temporalIdNested = (byte & 4U) != 0;
    record.nalLengthSize = static_cast<std::uint8_t>((byte & 3U) + 1U);
    if (!validNalLengthSize(record.nalLengthSize)) {
        return makeError(domain::contracts, ErrorCode::unsupported,
                             "hvcC 使用不支持的 3-byte NAL length");
    }

    std::uint8_t array_count = 0;
    if (!reader.readU8(&array_count)) {
        return makeError(domain::contracts, ErrorCode::invalidFormat,
                             "hvcC numOfArrays 被截断");
    }
    if (array_count > kMaximumNalArrays) {
        return makeError(domain::contracts, ErrorCode::outOfBounds,
                             "hvcC NAL array 数量超过安全上限");
    }
    record.arrays.reserve(array_count);

    std::size_t total_nal_units = 0;
    for (std::uint8_t array_index = 0; array_index < array_count;
         ++array_index) {
        if (!reader.readU8(&byte) || (byte & 0x40U) != 0) {
            return makeError(domain::contracts, ErrorCode::invalidFormat,
                                 "hvcC array header 被截断或 reserved bit 非 0");
        }
        NalArray array;
        array.arrayCompleteness = (byte & 0x80U) != 0;
        array.nalUnitType = static_cast<std::uint8_t>(byte & 0x3fU);

        std::uint16_t nal_count = 0;
        if (!reader.readU16(&nal_count)) {
            return makeError(domain::contracts, ErrorCode::invalidFormat,
                                 "hvcC numNalus 被截断");
        }
        total_nal_units += nal_count;
        if (total_nal_units > kMaximumNalUnits) {
            return makeError(domain::contracts, ErrorCode::outOfBounds,
                                 "hvcC NAL 总数超过安全上限");
        }
        array.nalUnits.reserve(nal_count);
        for (std::uint16_t nal_index = 0; nal_index < nal_count; ++nal_index) {
            std::uint16_t nal_size = 0;
            std::vector<std::uint8_t> nal;
            if (!reader.readU16(&nal_size) || nal_size < 2 ||
                !reader.readBytes(nal_size, &nal)) {
                return makeError(domain::contracts, ErrorCode::invalidFormat,
                                     "hvcC NAL 长度非法或 payload 被截断");
            }
            const std::uint8_t actual_type =
                static_cast<std::uint8_t>((nal[0] >> 1U) & 0x3fU);
            if (actual_type != array.nalUnitType) {
                return makeError(domain::contracts, 
                    ErrorCode::invalidFormat,
                    "hvcC NAL type 与所在 array type 不一致");
            }
            array.nalUnits.push_back(std::move(nal));
        }
        record.arrays.push_back(std::move(array));
    }
    if (reader.remaining() != 0) {
        return makeError(domain::contracts, ErrorCode::invalidFormat,
                             "hvcC arrays 后存在尾随字节");
    }
    return record;
}

Result<std::vector<std::uint8_t>> buildConfigurationRecord(
    const DecoderConfigurationRecord& record) {
    if (Status validation = validateRecordFields(record); !validation) {
        return std::move(validation).error();
    }

    std::size_t output_size = kHvccFixedHeaderSize;
    for (const auto& array : record.arrays) {
        if (output_size > kMaximumHvccSize - 3U) {
            return makeError(domain::contracts, ErrorCode::outOfBounds,
                                 "hvcC builder size 溢出");
        }
        output_size += 3;
        for (const auto& nal : array.nalUnits) {
            if (output_size > kMaximumHvccSize - 2U - nal.size()) {
                return makeError(domain::contracts, ErrorCode::outOfBounds,
                                     "hvcC builder 超过 1 MiB 安全上限");
            }
            output_size += 2U + nal.size();
        }
    }

    std::vector<std::uint8_t> bytes;
    bytes.reserve(output_size);
    bytes.push_back(1);
    bytes.push_back(static_cast<std::uint8_t>(
        (record.profileSpace << 6U) |
        (record.tierFlag ? 0x20U : 0U) | record.profileIdc));
    appendU32(&bytes, record.profileCompatibilityFlags);
    bytes.insert(bytes.end(), record.constraintIndicatorFlags.begin(),
                 record.constraintIndicatorFlags.end());
    bytes.push_back(record.levelIdc);
    appendU16(&bytes, static_cast<std::uint16_t>(
                          0xf000U | record.minSpatialSegmentationIdc));
    bytes.push_back(static_cast<std::uint8_t>(0xfcU |
                                              record.parallelismType));
    bytes.push_back(static_cast<std::uint8_t>(0xfcU |
                                              record.chromaFormatIdc));
    bytes.push_back(static_cast<std::uint8_t>(0xf8U |
                                              record.bitDepthLumaMinus8));
    bytes.push_back(static_cast<std::uint8_t>(
        0xf8U | record.bitDepthChromaMinus8));
    appendU16(&bytes, record.averageFrameRate);
    bytes.push_back(static_cast<std::uint8_t>(
        (record.constantFrameRate << 6U) |
        (record.numTemporalLayers << 3U) |
        (record.temporalIdNested ? 4U : 0U) |
        (record.nalLengthSize - 1U)));
    bytes.push_back(static_cast<std::uint8_t>(record.arrays.size()));

    for (const auto& array : record.arrays) {
        bytes.push_back(static_cast<std::uint8_t>(
            (array.arrayCompleteness ? 0x80U : 0U) |
            array.nalUnitType));
        appendU16(&bytes,
                  static_cast<std::uint16_t>(array.nalUnits.size()));
        for (const auto& nal : array.nalUnits) {
            appendU16(&bytes, static_cast<std::uint16_t>(nal.size()));
            bytes.insert(bytes.end(), nal.begin(), nal.end());
        }
    }
    return bytes;
}

Result<ParameterSets> extractParameterSets(
    const DecoderConfigurationRecord& record) {
    ParameterSets result;
    result.nalLengthSize = record.nalLengthSize;
    for (const auto& array : record.arrays) {
        if (array.nalUnits.empty()) {
            continue;
        }
        if (array.nalUnitType == 32 && result.vps.empty()) {
            result.vps = array.nalUnits.front();
        } else if (array.nalUnitType == 33 && result.sps.empty()) {
            result.sps = array.nalUnits.front();
        } else if (array.nalUnitType == 34 && result.pps.empty()) {
            result.pps = array.nalUnits.front();
        }
    }
    if (result.vps.empty() || result.sps.empty() || result.pps.empty()) {
        return makeError(domain::contracts, ErrorCode::invalidFormat,
                             "hvcC 缺少 VPS/SPS/PPS 中的一种或多种");
    }
    return result;
}

Status validateAccessUnit(const std::uint8_t* data,
                                            std::size_t size,
                                            std::uint8_t nalLengthSize) {
    if (!validNalLengthSize(nalLengthSize)) {
        return makeError(domain::contracts, ErrorCode::unsupported,
                             "HEVC NAL length size 只支持 1、2、4");
    }
    if (data == nullptr || size == 0) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                             "HEVC access unit 不能为空");
    }

    std::size_t offset = 0;
    while (offset < size) {
        if (size - offset < nalLengthSize) {
            return makeError(domain::contracts, ErrorCode::invalidFormat,
                                 "HEVC NAL 长度字段被截断");
        }
        std::uint32_t nal_size = 0;
        for (std::uint8_t index = 0; index < nalLengthSize; ++index) {
            nal_size = (nal_size << 8U) | data[offset + index];
        }
        offset += nalLengthSize;
        if (nal_size < 2 || static_cast<std::size_t>(nal_size) > size - offset) {
            return makeError(domain::contracts, ErrorCode::invalidFormat,
                                 "HEVC NAL 长度越界或小于 NAL header");
        }
        offset += nal_size;
    }
    return success();
}

}  // namespace pano::containers::hevc
