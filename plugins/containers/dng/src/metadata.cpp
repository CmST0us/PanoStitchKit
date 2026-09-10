// DNG/TIFF 里的 DJI 私有元数据。
//
// 逐位复刻，按机械变换搬运；原有逐处说明"这个偏移从哪里来"的注释全部保留。

#include "pano/containers/dng/metadata.hpp"

#include <algorithm>
#include <cerrno>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <set>
#include <sstream>
#include <utility>

namespace pano::containers::dng {
namespace {

bool rangeFits(std::uint64_t offset,
               std::uint64_t length,
               std::size_t capacity) noexcept {
    return offset <= capacity && length <= capacity - offset;
}

class ScalarReader {
public:
    ScalarReader(const std::uint8_t* data, std::size_t size, ByteOrder order)
        : data_(data), size_(size), order_(order) {}

    bool bytes(std::size_t offset, void* destination, std::size_t count) const {
        if (data_ == nullptr || !rangeFits(offset, count, size_)) {
            return false;
        }
        std::memcpy(destination, data_ + offset, count);
        return true;
    }

    bool u8(std::size_t offset, std::uint8_t& value) const {
        if (data_ == nullptr || !rangeFits(offset, 1, size_)) {
            return false;
        }
        value = data_[offset];
        return true;
    }

    bool u16(std::size_t offset, std::uint16_t& value) const {
        if (data_ == nullptr || !rangeFits(offset, 2, size_)) {
            return false;
        }
        if (order_ == ByteOrder::little_endian) {
            value = static_cast<std::uint16_t>(data_[offset]) |
                    (static_cast<std::uint16_t>(data_[offset + 1]) << 8U);
        } else {
            value = (static_cast<std::uint16_t>(data_[offset]) << 8U) |
                    static_cast<std::uint16_t>(data_[offset + 1]);
        }
        return true;
    }

    bool i16(std::size_t offset, std::int16_t& value) const {
        std::uint16_t raw = 0;
        if (!u16(offset, raw)) {
            return false;
        }
        std::memcpy(&value, &raw, sizeof(value));
        return true;
    }

    bool u32(std::size_t offset, std::uint32_t& value) const {
        if (data_ == nullptr || !rangeFits(offset, 4, size_)) {
            return false;
        }
        if (order_ == ByteOrder::little_endian) {
            value = static_cast<std::uint32_t>(data_[offset]) |
                    (static_cast<std::uint32_t>(data_[offset + 1]) << 8U) |
                    (static_cast<std::uint32_t>(data_[offset + 2]) << 16U) |
                    (static_cast<std::uint32_t>(data_[offset + 3]) << 24U);
        } else {
            value = (static_cast<std::uint32_t>(data_[offset]) << 24U) |
                    (static_cast<std::uint32_t>(data_[offset + 1]) << 16U) |
                    (static_cast<std::uint32_t>(data_[offset + 2]) << 8U) |
                    static_cast<std::uint32_t>(data_[offset + 3]);
        }
        return true;
    }

    bool u64(std::size_t offset, std::uint64_t& value) const {
        if (data_ == nullptr || !rangeFits(offset, 8, size_)) {
            return false;
        }
        value = 0;
        if (order_ == ByteOrder::little_endian) {
            for (int index = 7; index >= 0; --index) {
                value = (value << 8U) | data_[offset + static_cast<std::size_t>(index)];
            }
        } else {
            for (int index = 0; index < 8; ++index) {
                value = (value << 8U) | data_[offset + static_cast<std::size_t>(index)];
            }
        }
        return true;
    }

    bool f32(std::size_t offset, float& value) const {
        std::uint32_t raw = 0;
        if (!u32(offset, raw)) {
            return false;
        }
        std::memcpy(&value, &raw, sizeof(value));
        return true;
    }

    bool f64(std::size_t offset, double& value) const {
        std::uint64_t raw = 0;
        if (!u64(offset, raw)) {
            return false;
        }
        std::memcpy(&value, &raw, sizeof(value));
        return true;
    }

private:
    const std::uint8_t* data_;
    std::size_t size_;
    ByteOrder order_;
};

Status calibrationRecord(const std::uint8_t* data,
                         std::size_t size,
                         ByteOrder order,
                         LensCalibration& output) {
    if (data == nullptr || size < kFactoryCalibrationRecordSize) {
        return makeError(domain::contracts, ErrorCode::outOfBounds,
                             "factory panorama calibration record is shorter than 0x258 bytes");
    }
    const ScalarReader reader(data, size, order);
    if (!reader.bytes(0x000, output.opaque000.data(), output.opaque000.size()) ||
        !reader.bytes(0x010, output.opaque010.data(), output.opaque010.size()) ||
        !reader.bytes(0x020, output.opaque020.data(), output.opaque020.size()) ||
        !reader.f64(0x060, output.cx) ||
        !reader.f64(0x068, output.cy) ||
        !reader.f64(0x070, output.fx) ||
        !reader.f64(0x078, output.fy) ||
        !reader.f64(0x080, output.xi)) {
        return makeError(domain::contracts, ErrorCode::outOfBounds,
                             "factory calibration intrinsic fields are truncated");
    }

    for (std::size_t index = 0; index < output.radial.size(); ++index) {
        if (!reader.f64(0x088 + index * 8, output.radial[index])) {
            return makeError(domain::contracts, ErrorCode::outOfBounds,
                                 "factory calibration radial coefficients are truncated");
        }
    }
    if (!reader.u8(0x0D8, output.radialCount)) {
        return makeError(domain::contracts, ErrorCode::outOfBounds,
                             "factory calibration radial count is truncated");
    }
    if (output.radialCount > output.radial.size()) {
        return makeError(domain::contracts, ErrorCode::invalidFormat,
                             "factory calibration radial count exceeds ten");
    }

    for (std::size_t index = 0; index < output.tangential.size(); ++index) {
        if (!reader.f64(0x0E0 + index * 8, output.tangential[index])) {
            return makeError(domain::contracts, ErrorCode::outOfBounds,
                                 "factory calibration tangential coefficients are truncated");
        }
    }
    if (!reader.u8(0x0F0, output.tangentialCount)) {
        return makeError(domain::contracts, ErrorCode::outOfBounds,
                             "factory calibration tangential count is truncated");
    }
    if (output.tangentialCount > output.tangential.size()) {
        return makeError(domain::contracts, ErrorCode::invalidFormat,
                             "factory calibration tangential count exceeds two");
    }

    if (!reader.i16(0x0F2, output.calibrationTemperature) ||
        !reader.u16(0x0F4, output.imageWidth) ||
        !reader.u16(0x0F6, output.imageHeight) ||
        !reader.f32(0x0F8, output.scalar0f8) ||
        !reader.f64(0x100, output.pitch) ||
        !reader.f64(0x108, output.roll) ||
        !reader.f64(0x110, output.yaw) ||
        !reader.bytes(0x118, output.opaque118.data(), output.opaque118.size())) {
        return makeError(domain::contracts, ErrorCode::outOfBounds,
                             "factory calibration image/orientation fields are truncated");
    }

    auto readQuaternion = [&](std::size_t offset, Quaternion& quaternion) {
        double w = 0.0;
        double x = 0.0;
        double y = 0.0;
        double z = 0.0;
        if (!reader.f64(offset, w) || !reader.f64(offset + 8, x) ||
            !reader.f64(offset + 16, y) || !reader.f64(offset + 24, z)) {
            return false;
        }
        quaternion = {x, y, z, w};
        return true;
    };
    if (!readQuaternion(0x128, output.cameraExtrinsic) ||
        !readQuaternion(0x148, output.cameraImuExtrinsic)) {
        return makeError(domain::contracts, ErrorCode::outOfBounds,
                             "factory calibration quaternion fields are truncated");
    }

    for (std::size_t index = 0; index < output.coefficients168.size(); ++index) {
        if (!reader.f64(0x168 + index * 8, output.coefficients168[index]) ||
            !reader.f64(0x1D8 + index * 8, output.coefficients1d8[index])) {
            return makeError(domain::contracts, ErrorCode::outOfBounds,
                                 "factory calibration coefficient arrays are truncated");
        }
    }

    std::uint8_t camera_imu_enabled = 0;
    std::uint8_t temperature_enabled = 0;
    if (!reader.u8(0x248, camera_imu_enabled) ||
        !reader.u8(0x249, temperature_enabled) ||
        !reader.bytes(0x24A, output.opaque24a.data(), output.opaque24a.size()) ||
        !reader.f64(0x250, output.temperatureCompensationK)) {
        return makeError(domain::contracts, ErrorCode::outOfBounds,
                             "factory calibration flags are truncated");
    }
    output.cameraImuCalibrationEnabled = camera_imu_enabled != 0;
    output.temperatureCompensationEnabled = temperature_enabled != 0;
    return success();
}

std::size_t tiffTypeSize(std::uint16_t type) {
    switch (type) {
        case 1:   // 无符号字节
        case 2:   // ASCII 文本
        case 6:   // 有符号字节
        case 7:   // 未定义字节
            return 1;
        case 3:   // 无符号短整数
        case 8:   // 有符号短整数
            return 2;
        case 4:   // 无符号长整数
        case 9:   // 有符号长整数
        case 11:  // 单精度浮点数
        case 13:  // IFD 偏移
            return 4;
        case 5:   // 无符号有理数
        case 10:  // 有符号有理数
        case 12:  // 双精度浮点数
        case 16:  // 八字节无符号长整数
        case 17:  // 八字节有符号长整数
        case 18:  // 八字节 IFD 偏移
            return 8;
        default:
            return 0;
    }
}

struct TagPayload {
    std::uint16_t type = 0;
    std::uint64_t count = 0;
    std::vector<std::uint8_t> data;
};

struct LocatedTags {
    std::optional<TagPayload> xmp;
    std::optional<TagPayload> calibration;
    std::optional<TagPayload> attitude;
};

class TiffWalker {
public:
    TiffWalker(const std::uint8_t* data,
               std::size_t size,
               ByteOrder order,
               bool bigtiff)
        : data_(data),
          size_(size),
          bigtiff_(bigtiff),
          reader_(data, size, order) {}

    Status walk(std::uint64_t first_ifd) {
        return walkIfdChain(first_ifd, 0);
    }

    LocatedTags takeTags() { return std::move(tags_); }

private:
    Status walkIfdChain(std::uint64_t offset, int depth) {
        while (offset != 0) {
            std::uint64_t next = 0;
            const Status status = walkOneIfd(offset, depth, next);
            if (!status) {
                return std::move(status).error();
            }
            offset = next;
        }
        return success();
    }

    Status walkOneIfd(std::uint64_t offset, int depth, std::uint64_t& next_ifd) {
        if (depth > 32) {
            return makeError(domain::contracts, ErrorCode::invalidFormat,
                                 "TIFF IFD nesting exceeds 32 levels");
        }
        if (!visited_.insert(offset).second) {
            next_ifd = 0;
            return success();
        }

        std::uint64_t entry_count = 0;
        const std::size_t count_size = bigtiff_ ? 8 : 2;
        const std::size_t entry_size = bigtiff_ ? 20 : 12;
        const std::size_t next_size = bigtiff_ ? 8 : 4;
        if (bigtiff_) {
            if (!reader_.u64(static_cast<std::size_t>(offset), entry_count)) {
                return makeError(domain::contracts, ErrorCode::outOfBounds,
                                     "BigTIFF IFD count is outside the file");
            }
        } else {
            std::uint16_t count16 = 0;
            if (!reader_.u16(static_cast<std::size_t>(offset), count16)) {
                return makeError(domain::contracts, ErrorCode::outOfBounds,
                                     "TIFF IFD count is outside the file");
            }
            entry_count = count16;
        }
        if (entry_count > 1000000) {
            return makeError(domain::contracts, ErrorCode::invalidFormat,
                                 "TIFF IFD has an unreasonable entry count");
        }
        if (entry_count >
            (std::numeric_limits<std::uint64_t>::max() - count_size - next_size) /
                entry_size) {
            return makeError(domain::contracts, ErrorCode::outOfBounds,
                                 "TIFF IFD byte count overflows");
        }
        const std::uint64_t ifd_length = count_size + entry_count * entry_size + next_size;
        if (!rangeFits(offset, ifd_length, size_)) {
            return makeError(domain::contracts, ErrorCode::outOfBounds,
                                 "TIFF IFD extends beyond the file");
        }

        std::vector<std::uint64_t> child_ifds;
        for (std::uint64_t index = 0; index < entry_count; ++index) {
            const std::uint64_t entry_offset = offset + count_size + index * entry_size;
            std::uint16_t tag = 0;
            std::uint16_t type = 0;
            std::uint64_t count = 0;
            if (!reader_.u16(static_cast<std::size_t>(entry_offset), tag) ||
                !reader_.u16(static_cast<std::size_t>(entry_offset + 2), type)) {
                return makeError(domain::contracts, ErrorCode::outOfBounds,
                                     "TIFF entry header is truncated");
            }
            if (bigtiff_) {
                if (!reader_.u64(static_cast<std::size_t>(entry_offset + 4), count)) {
                    return makeError(domain::contracts, ErrorCode::outOfBounds,
                                         "BigTIFF entry count is truncated");
                }
            } else {
                std::uint32_t count32 = 0;
                if (!reader_.u32(static_cast<std::size_t>(entry_offset + 4), count32)) {
                    return makeError(domain::contracts, ErrorCode::outOfBounds,
                                         "TIFF entry count is truncated");
                }
                count = count32;
            }

            const std::size_t unit_size = tiffTypeSize(type);
            if (unit_size == 0) {
                continue;
            }
            if (count > std::numeric_limits<std::uint64_t>::max() / unit_size) {
                return makeError(domain::contracts, ErrorCode::outOfBounds,
                                     "TIFF tag payload size overflows");
            }
            const std::uint64_t payload_size = count * unit_size;
            const std::uint64_t value_field = entry_offset + (bigtiff_ ? 12 : 8);
            const std::uint64_t inline_capacity = bigtiff_ ? 8 : 4;
            std::uint64_t payload_offset = value_field;
            if (payload_size > inline_capacity) {
                if (bigtiff_) {
                    if (!reader_.u64(static_cast<std::size_t>(value_field), payload_offset)) {
                        return makeError(domain::contracts, ErrorCode::outOfBounds,
                                             "BigTIFF tag offset is truncated");
                    }
                } else {
                    std::uint32_t offset32 = 0;
                    if (!reader_.u32(static_cast<std::size_t>(value_field), offset32)) {
                        return makeError(domain::contracts, ErrorCode::outOfBounds,
                                             "TIFF tag offset is truncated");
                    }
                    payload_offset = offset32;
                }
            }
            if (!rangeFits(payload_offset, payload_size, size_)) {
                return makeError(domain::contracts, ErrorCode::outOfBounds,
                                     "TIFF tag payload extends beyond the file");
            }

            if (tag == kXmpTag || tag == kDjiPanoCalibrationTag ||
                tag == kDjiDeviceAttitudeTag) {
                TagPayload payload;
                payload.type = type;
                payload.count = count;
                payload.data.assign(data_ + payload_offset,
                                    data_ + payload_offset + payload_size);
                if (tag == kXmpTag && !tags_.xmp) {
                    tags_.xmp = std::move(payload);
                } else if (tag == kDjiPanoCalibrationTag && !tags_.calibration) {
                    tags_.calibration = std::move(payload);
                } else if (tag == kDjiDeviceAttitudeTag && !tags_.attitude) {
                    tags_.attitude = std::move(payload);
                }
            }

            if (tag == 330 || tag == 34665 || tag == 34853 || tag == 40965) {
                const Status pointer_status = appendIfdOffsets(
                    type, count, payload_offset, child_ifds);
                if (!pointer_status) {
                    return std::move(pointer_status).error();
                }
            }
        }

        const std::uint64_t next_offset_location =
            offset + count_size + entry_count * entry_size;
        if (bigtiff_) {
            if (!reader_.u64(static_cast<std::size_t>(next_offset_location), next_ifd)) {
                return makeError(domain::contracts, ErrorCode::outOfBounds,
                                     "BigTIFF next-IFD pointer is truncated");
            }
        } else {
            std::uint32_t next32 = 0;
            if (!reader_.u32(static_cast<std::size_t>(next_offset_location), next32)) {
                return makeError(domain::contracts, ErrorCode::outOfBounds,
                                     "TIFF next-IFD pointer is truncated");
            }
            next_ifd = next32;
        }

        for (const std::uint64_t child : child_ifds) {
            if (child == 0) {
                continue;
            }
            const Status status = walkIfdChain(child, depth + 1);
            if (!status) {
                return std::move(status).error();
            }
        }
        return success();
    }

    Status appendIfdOffsets(std::uint16_t type,
                            std::uint64_t count,
                            std::uint64_t payload_offset,
                            std::vector<std::uint64_t>& output) {
        std::size_t width = 0;
        if (type == 3) {
            width = 2;
        } else if (type == 4 || type == 13) {
            width = 4;
        } else if (type == 16 || type == 18) {
            width = 8;
        } else {
            return success();
        }
        if (count > 1000000) {
            return makeError(domain::contracts, ErrorCode::invalidFormat,
                                 "TIFF child-IFD array is unreasonably large");
        }
        for (std::uint64_t index = 0; index < count; ++index) {
            const std::uint64_t location = payload_offset + index * width;
            std::uint64_t value = 0;
            if (width == 2) {
                std::uint16_t value16 = 0;
                if (!reader_.u16(static_cast<std::size_t>(location), value16)) {
                    return makeError(domain::contracts, ErrorCode::outOfBounds,
                                         "TIFF child-IFD pointer is truncated");
                }
                value = value16;
            } else if (width == 4) {
                std::uint32_t value32 = 0;
                if (!reader_.u32(static_cast<std::size_t>(location), value32)) {
                    return makeError(domain::contracts, ErrorCode::outOfBounds,
                                         "TIFF child-IFD pointer is truncated");
                }
                value = value32;
            } else if (!reader_.u64(static_cast<std::size_t>(location), value)) {
                return makeError(domain::contracts, ErrorCode::outOfBounds,
                                     "BigTIFF child-IFD pointer is truncated");
            }
            output.push_back(value);
        }
        return success();
    }

    const std::uint8_t* data_;
    std::size_t size_;
    bool bigtiff_;
    ScalarReader reader_;
    std::set<std::uint64_t> visited_;
    LocatedTags tags_;
};

std::string trim(std::string value) {
    const auto first = std::find_if_not(value.begin(), value.end(), [](unsigned char ch) {
        return std::isspace(ch) != 0;
    });
    const auto last = std::find_if_not(value.rbegin(), value.rend(), [](unsigned char ch) {
        return std::isspace(ch) != 0;
    }).base();
    if (first >= last) {
        return {};
    }
    return std::string(first, last);
}

std::optional<std::string> xmpValue(const std::string& xmp,
                                    const std::string& key) {
    std::size_t search_from = 0;
    while (true) {
        const std::size_t position = xmp.find(key, search_from);
        if (position == std::string::npos) {
            return std::nullopt;
        }
        std::size_t cursor = position + key.size();
        while (cursor < xmp.size() &&
               std::isspace(static_cast<unsigned char>(xmp[cursor])) != 0) {
            ++cursor;
        }
        if (cursor < xmp.size() && xmp[cursor] == '=') {
            ++cursor;
            while (cursor < xmp.size() &&
                   std::isspace(static_cast<unsigned char>(xmp[cursor])) != 0) {
                ++cursor;
            }
            if (cursor >= xmp.size()) {
                return std::nullopt;
            }
            if (xmp[cursor] == '\'' || xmp[cursor] == '"') {
                const char quote = xmp[cursor++];
                const std::size_t end = xmp.find(quote, cursor);
                if (end != std::string::npos) {
                    return trim(xmp.substr(cursor, end - cursor));
                }
            } else {
                const std::size_t end = xmp.find_first_of(" \t\r\n>", cursor);
                return trim(xmp.substr(cursor, end - cursor));
            }
        } else if (cursor < xmp.size() && xmp[cursor] == '>') {
            ++cursor;
            const std::size_t end = xmp.find('<', cursor);
            if (end != std::string::npos) {
                return trim(xmp.substr(cursor, end - cursor));
            }
        }
        search_from = position + key.size();
    }
}

std::optional<std::uint64_t> parseUnsigned(const std::optional<std::string>& text) {
    if (!text || text->empty() || (*text)[0] == '-') {
        return std::nullopt;
    }
    errno = 0;
    char* end = nullptr;
    const unsigned long long value = std::strtoull(text->c_str(), &end, 10);
    if (errno != 0 || end == text->c_str()) {
        return std::nullopt;
    }
    while (*end != '\0' && std::isspace(static_cast<unsigned char>(*end)) != 0) {
        ++end;
    }
    if (*end != '\0') {
        return std::nullopt;
    }
    return static_cast<std::uint64_t>(value);
}

std::optional<std::int64_t> parseSigned(const std::optional<std::string>& text) {
    if (!text || text->empty()) {
        return std::nullopt;
    }
    errno = 0;
    char* end = nullptr;
    const long long value = std::strtoll(text->c_str(), &end, 10);
    if (errno != 0 || end == text->c_str()) {
        return std::nullopt;
    }
    while (*end != '\0' && std::isspace(static_cast<unsigned char>(*end)) != 0) {
        ++end;
    }
    if (*end != '\0') {
        return std::nullopt;
    }
    return static_cast<std::int64_t>(value);
}

std::optional<std::uint32_t> narrowU32(const std::optional<std::uint64_t>& value) {
    if (!value || *value > std::numeric_limits<std::uint32_t>::max()) {
        return std::nullopt;
    }
    return static_cast<std::uint32_t>(*value);
}

}  // namespace

FThetaCalibration LensCalibration::ftheta() const noexcept {
    FThetaCalibration output;
    output.fx = fx;
    output.fy = fy;
    output.cx = cx;
    output.cy = cy;
    output.radial = radial;
    output.radialCount = radialCount;
    output.tangential = tangential;
    output.tangentialCount = tangentialCount;
    return output;
}

Result<DeviceAttitude> parseDeviceAttitude(const std::uint8_t* data,
                                           std::size_t size,
                                           ByteOrder byteOrder) {
    if (data == nullptr) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                             "device-attitude data pointer is null");
    }
    if (size < kDeviceAttitudeBlobSize) {
        return makeError(domain::contracts, ErrorCode::outOfBounds,
                             "DJI device-attitude tag is shorter than 0xC90 bytes");
    }
    const ScalarReader reader(data, size, byteOrder);
    DeviceAttitude output;
    std::uint32_t count = 0;
    if (!reader.u32(0, output.word0) || !reader.u32(4, output.word1) ||
        !reader.u32(8, count)) {
        return makeError(domain::contracts, ErrorCode::outOfBounds,
                             "DJI device-attitude header is truncated");
    }
    if (count > kMaximumAttitudeQuaternions) {
        return makeError(domain::contracts, ErrorCode::invalidFormat,
                             "DJI device-attitude quaternion count exceeds 200");
    }

    output.imu_to_world.reserve(count);
    for (std::size_t index = 0; index < count; ++index) {
        const std::size_t offset = 12 + index * 16;
        float w = 0.0F;
        float x = 0.0F;
        float y = 0.0F;
        float z = 0.0F;
        if (!reader.f32(offset, w) || !reader.f32(offset + 4, x) ||
            !reader.f32(offset + 8, y) || !reader.f32(offset + 12, z)) {
            return makeError(domain::contracts, ErrorCode::outOfBounds,
                                 "DJI device-attitude quaternion array is truncated");
        }
        if (!std::isfinite(w) || !std::isfinite(x) ||
            !std::isfinite(y) || !std::isfinite(z)) {
            return makeError(domain::contracts, ErrorCode::invalidFormat,
                                 "DJI device-attitude quaternion contains a non-finite value");
        }
        output.imu_to_world.push_back(
            Quaternion{static_cast<double>(x), static_cast<double>(y),
                       static_cast<double>(z), static_cast<double>(w)});
    }
    if (!reader.f32(0xC8C, output.trailing_scalar)) {
        return makeError(domain::contracts, ErrorCode::outOfBounds,
                             "DJI device-attitude trailing scalar is truncated");
    }
    return output;
}

Result<DualLensCalibration> parseDualLensCalibration(const std::uint8_t* data,
                                                     std::size_t size,
                                                     ByteOrder byteOrder) {
    if (data == nullptr) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                             "panorama-calibration data pointer is null");
    }
    if (size < kPanoramaCalibrationBlobSize) {
        return makeError(domain::contracts, ErrorCode::outOfBounds,
            "DJI panorama-calibration tag needs two complete 0x258-byte records");
    }

    DualLensCalibration output;
    Status status = calibrationRecord(data, size, byteOrder, output.master);
    if (!status) {
        return std::move(status).error();
    }
    status = calibrationRecord(data + kFactoryCalibrationRecordSize,
                               size - kFactoryCalibrationRecordSize,
                               byteOrder,
                               output.slave);
    if (!status) {
        return std::move(status).error();
    }
    return output;
}

XmpMetadata parseXmp(const std::string& xmp) {
    XmpMetadata output;
    output.readout_timer = parseUnsigned(xmpValue(xmp, "drone-dji:ReadoutTimer"));
    output.sensor_direction = parseSigned(xmpValue(xmp, "drone-dji:SensorDirection"));
    output.imu_sampling_rate = narrowU32(
        parseUnsigned(xmpValue(xmp, "drone-dji:ImuSamplingRate")));
    output.itd_value = parseSigned(xmpValue(xmp, "drone-dji:ITDValue"));
    output.sensor_width = narrowU32(
        parseUnsigned(xmpValue(xmp, "drone-dji:SensorWidth")));
    output.sensor_height = narrowU32(
        parseUnsigned(xmpValue(xmp, "drone-dji:SensorHeight")));
    output.eposure_ei_mode = narrowU32(
        parseUnsigned(xmpValue(xmp, "drone-dji:EposureEIMode")));
    return output;
}

Result<Metadata> parseMetadata(const std::uint8_t* data,
                                    std::size_t size) {
    if (data == nullptr || size < 8) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                             "input is too short to be a TIFF/DNG file");
    }

    ByteOrder order;
    if (data[0] == 'I' && data[1] == 'I') {
        order = ByteOrder::little_endian;
    } else if (data[0] == 'M' && data[1] == 'M') {
        order = ByteOrder::big_endian;
    } else {
        return makeError(domain::contracts, ErrorCode::invalidFormat,
                             "TIFF byte-order marker is neither II nor MM");
    }
    const ScalarReader reader(data, size, order);
    std::uint16_t version = 0;
    if (!reader.u16(2, version)) {
        return makeError(domain::contracts, ErrorCode::outOfBounds,
                             "TIFF version field is truncated");
    }

    bool bigtiff = false;
    std::uint64_t first_ifd = 0;
    if (version == 42) {
        std::uint32_t offset32 = 0;
        if (!reader.u32(4, offset32)) {
            return makeError(domain::contracts, ErrorCode::outOfBounds,
                                 "TIFF first-IFD pointer is truncated");
        }
        first_ifd = offset32;
    } else if (version == 43) {
        bigtiff = true;
        if (size < 16) {
            return makeError(domain::contracts, ErrorCode::outOfBounds,
                                 "BigTIFF header is truncated");
        }
        std::uint16_t offset_size = 0;
        std::uint16_t reserved = 0;
        if (!reader.u16(4, offset_size) || !reader.u16(6, reserved) ||
            !reader.u64(8, first_ifd)) {
            return makeError(domain::contracts, ErrorCode::outOfBounds,
                                 "BigTIFF header fields are truncated");
        }
        if (offset_size != 8 || reserved != 0) {
            return makeError(domain::contracts, ErrorCode::unsupported,
                                 "unsupported BigTIFF offset-size/reserved fields");
        }
    } else {
        return makeError(domain::contracts, ErrorCode::unsupported,
                             "input is neither Classic TIFF nor BigTIFF");
    }

    Metadata output;
    output.byteOrder = order;
    output.is_bigtiff = bigtiff;
    if (first_ifd == 0) {
        return output;
    }

    TiffWalker walker(data, size, order, bigtiff);
    const Status walk_status = walker.walk(first_ifd);
    if (!walk_status) {
        return std::move(walk_status).error();
    }
    LocatedTags tags = walker.takeTags();

    if (tags.xmp) {
        std::string xmp(tags.xmp->data.begin(), tags.xmp->data.end());
        while (!xmp.empty() && xmp.back() == '\0') {
            xmp.pop_back();
        }
        output.xmp = parseXmp(xmp);
    }
    if (tags.calibration) {
        auto calibration = parseDualLensCalibration(tags.calibration->data.data(),
                                                    tags.calibration->data.size(),
                                                    order);
        if (!calibration) {
            return std::move(calibration).error();
        }
        output.calibration = std::move(calibration).value();
    }
    if (tags.attitude) {
        auto attitude = parseDeviceAttitude(tags.attitude->data.data(),
                                            tags.attitude->data.size(),
                                            order);
        if (!attitude) {
            return std::move(attitude).error();
        }
        output.attitude = std::move(attitude).value();
    }
    return output;
}

Result<Metadata> readMetadata(const std::string& path) {
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    if (!stream) {
        return makeError(domain::contracts, ErrorCode::ioError,
                             "cannot open DNG file: " + path);
    }
    const std::streamoff end = stream.tellg();
    if (end < 0 || static_cast<std::uintmax_t>(end) >
                       std::numeric_limits<std::size_t>::max()) {
        return makeError(domain::contracts, ErrorCode::ioError,
                             "cannot determine DNG file size: " + path);
    }
    std::vector<std::uint8_t> bytes(static_cast<std::size_t>(end));
    stream.seekg(0, std::ios::beg);
    if (!bytes.empty() &&
        !stream.read(reinterpret_cast<char*>(bytes.data()),
                     static_cast<std::streamsize>(bytes.size()))) {
        return makeError(domain::contracts, ErrorCode::ioError,
                             "cannot read complete DNG file: " + path);
    }
    return parseMetadata(bytes.data(), bytes.size());
}

Result<InnateMetadata> makeInnateMetadata(const Metadata& metadata) {
    if (!metadata.calibration) {
        return makeError(domain::contracts, ErrorCode::invalidFormat,
                             "DNG has no DJI panorama-calibration tag 0x100D");
    }
    InnateMetadata output;
    output.cameras = *metadata.calibration;
    output.readout_time = metadata.xmp.readout_timer;
    output.imu_sampling_rate = metadata.xmp.imu_sampling_rate;
    output.itd_value = metadata.xmp.itd_value;
    output.sensor_width = metadata.xmp.sensor_width;
    output.sensor_height = metadata.xmp.sensor_height;
    return output;
}

}  // namespace pano::containers::dng
