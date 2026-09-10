#include "pano/core/wire.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace pano::wire {
namespace {

Error malformed(std::string message) {
    return makeError(domain::core, ErrorCode::invalidFormat,
                     std::move(message));
}

// varint 最多 10 字节。第 10 字节只能携带最高 1 位，其余位有值说明
// 这个 varint 表示的数超出了 64 位。
bool readVarint(const std::uint8_t* data, std::size_t size,
                std::size_t& offset, std::uint64_t& value) {
    value = 0;
    for (unsigned shift = 0; shift < 70; shift += 7) {
        if (offset >= size) return false;
        const std::uint8_t byte = data[offset++];
        if (shift == 63 && (byte & 0xFEU) != 0) return false;
        value |= static_cast<std::uint64_t>(byte & 0x7FU) << shift;
        if ((byte & 0x80U) == 0) return true;
    }
    return false;
}

}  // namespace

Result<std::vector<Field>> decodeFields(std::span<const std::uint8_t> data) {
    if (data.data() == nullptr && !data.empty()) {
        return makeError(domain::core, ErrorCode::invalidArgument,
                         "protobuf 输入指针为空但长度不为零");
    }
    const std::uint8_t* bytes = data.data();
    const std::size_t size = data.size();

    std::vector<Field> output;
    std::size_t offset = 0;
    while (offset < size) {
        std::uint64_t key = 0;
        // 字段号 0 不合法，上限是 2^29-1。
        if (!readVarint(bytes, size, offset, key) || key >> 3U == 0 ||
            key >> 3U > 0x1FFFFFFFU) {
            return malformed("protobuf 字段键无效");
        }
        Field field;
        field.number = static_cast<std::uint32_t>(key >> 3U);
        const std::uint8_t wire = static_cast<std::uint8_t>(key & 7U);
        switch (wire) {
            case 0:
                field.type = WireType::varint;
                if (!readVarint(bytes, size, offset, field.scalar)) {
                    return malformed("protobuf varint 被截断");
                }
                break;
            case 1:
                field.type = WireType::fixed64;
                if (size - offset < 8) {
                    return malformed("protobuf fixed64 被截断");
                }
                field.bytes = bytes + offset;
                field.size = 8;
                offset += 8;
                break;
            case 2: {
                field.type = WireType::lengthDelimited;
                std::uint64_t length = 0;
                if (!readVarint(bytes, size, offset, length) ||
                    length > size - offset) {
                    return malformed("protobuf 变长字段被截断");
                }
                field.bytes = bytes + offset;
                field.size = static_cast<std::size_t>(length);
                offset += field.size;
                break;
            }
            case 5:
                field.type = WireType::fixed32;
                if (size - offset < 4) {
                    return malformed("protobuf fixed32 被截断");
                }
                field.bytes = bytes + offset;
                field.size = 4;
                offset += 4;
                break;
            default:
                return makeError(domain::core, ErrorCode::unsupported,
                                 "不支持 protobuf group");
        }
        output.push_back(field);
    }
    return output;
}

const Field* firstField(const std::vector<Field>& fields, std::uint32_t number,
                        std::optional<WireType> type) {
    const auto found = std::find_if(
        fields.begin(), fields.end(), [number, type](const Field& field) {
            return field.number == number &&
                   (!type.has_value() || field.type == *type);
        });
    return found == fields.end() ? nullptr : &*found;
}

float readFloat32(const std::uint8_t* bytes) noexcept {
    const std::uint32_t raw = static_cast<std::uint32_t>(bytes[0]) |
                              (static_cast<std::uint32_t>(bytes[1]) << 8U) |
                              (static_cast<std::uint32_t>(bytes[2]) << 16U) |
                              (static_cast<std::uint32_t>(bytes[3]) << 24U);
    float value = 0.0F;
    std::memcpy(&value, &raw, sizeof(value));
    return value;
}

double readFloat64(const std::uint8_t* bytes) noexcept {
    std::uint64_t raw = 0;
    for (unsigned index = 0; index < 8; ++index) {
        raw |= static_cast<std::uint64_t>(bytes[index]) << (index * 8U);
    }
    double value = 0.0;
    std::memcpy(&value, &raw, sizeof(value));
    return value;
}

Result<std::vector<float>> packedFloat32(const Field* field) {
    std::vector<float> output;
    if (field == nullptr) return output;
    if (field->type != WireType::lengthDelimited ||
        field->size % sizeof(float) != 0U) {
        return malformed("protobuf packed float 数组长度无效");
    }
    output.reserve(field->size / sizeof(float));
    for (std::size_t offset = 0; offset < field->size;
         offset += sizeof(float)) {
        const float value = readFloat32(field->bytes + offset);
        if (!std::isfinite(value)) {
            return malformed("protobuf packed float 数组含非有限值");
        }
        output.push_back(value);
    }
    return output;
}

Result<float> proto3Float32(const std::vector<Field>& fields,
                            std::uint32_t number) {
    const Field* field = firstField(fields, number, WireType::fixed32);
    if (field == nullptr) return 0.0F;
    const float value = readFloat32(field->bytes);
    if (!std::isfinite(value)) return malformed("protobuf float 是非有限值");
    return value;
}

std::optional<float> presentFloat32(const std::vector<Field>& fields,
                                    std::uint32_t number) {
    const Field* field = firstField(fields, number, WireType::fixed32);
    if (field == nullptr) return std::nullopt;
    const float value = readFloat32(field->bytes);
    if (!std::isfinite(value)) return std::nullopt;
    return value;
}

}  // namespace pano::wire
