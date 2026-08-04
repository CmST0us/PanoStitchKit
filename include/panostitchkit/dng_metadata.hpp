#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "panostitchkit/math.hpp"
#include "panostitchkit/projection.hpp"
#include "panostitchkit/status.hpp"

namespace panostitchkit {

enum class ByteOrder {
    little_endian,
    big_endian,
};

constexpr std::uint16_t kDjiPanoCalibrationTag = 0x100D;
constexpr std::uint16_t kDjiDeviceAttitudeTag = 0x100E;
constexpr std::uint16_t kXmpTag = 700;
constexpr std::size_t kDeviceAttitudeBlobSize = 0xC90;
constexpr std::size_t kFactoryCalibrationRecordSize = 0x258;
constexpr std::size_t kPanoramaCalibrationBlobSize = 0x4B0;
constexpr std::size_t kMaximumAttitudeQuaternions = 200;

struct DeviceAttitude {
    // Studio 把前两个解析字组合成内部 64 位值；二进制中没有它们的语义字段名。
    std::uint32_t word0 = 0;
    std::uint32_t word1 = 0;
    std::vector<Quaternion> imu_to_world;
    float trailing_scalar = 0.0F;

    std::uint64_t packedWordsLowFirst() const noexcept {
        return static_cast<std::uint64_t>(word0) |
               (static_cast<std::uint64_t>(word1) << 32U);
    }
};

struct FactoryLensCalibration {
    std::array<std::uint8_t, 16> opaque_000{};
    std::array<std::uint8_t, 16> opaque_010{};
    std::array<std::uint8_t, 64> opaque_020{};

    double cx = 0.0;
    double cy = 0.0;
    double fx = 0.0;
    double fy = 0.0;
    double xi = 0.0;
    std::array<double, 10> radial{};
    std::uint8_t radial_count = 0;
    std::array<double, 2> tangential{};
    std::uint8_t tangential_count = 0;
    std::int16_t calibration_temperature = 0;
    std::uint16_t image_width = 0;
    std::uint16_t image_height = 0;
    float scalar_0f8 = 0.0F;

    double pitch = 0.0;
    double roll = 0.0;
    double yaw = 0.0;
    std::array<std::uint8_t, 16> opaque_118{};
    Quaternion camera_extrinsic;
    Quaternion camera_imu_extrinsic;
    std::array<double, 14> coefficients_168{};
    std::array<double, 14> coefficients_1d8{};
    bool camera_imu_calibration_enabled = false;
    bool temperature_compensation_enabled = false;
    std::array<std::uint8_t, 6> opaque_24a{};
    double temperature_compensation_k = 0.0;

    FThetaCalibration ftheta() const noexcept;
};

struct PanoramaCalibration {
    // 顺序与 Studio 的 dng::genInnateMeta 一致。
    FactoryLensCalibration master;
    FactoryLensCalibration slave;
};

struct DngXmpMetadata {
    std::optional<std::uint64_t> readout_timer;
    std::optional<std::int64_t> sensor_direction;
    std::optional<std::uint32_t> imu_sampling_rate;
    std::optional<std::int64_t> itd_value;
    std::optional<std::uint32_t> sensor_width;
    std::optional<std::uint32_t> sensor_height;
    // DJI 写入和解析的键名确实采用了这个拼写。
    std::optional<std::uint32_t> eposure_ei_mode;
};

struct InnateMetadata {
    PanoramaCalibration cameras;
    std::optional<std::uint64_t> readout_time;
    std::optional<std::uint32_t> imu_sampling_rate;
    double sensor_frame_rate = 30.0;
    std::optional<std::int64_t> itd_value;
    std::int64_t lro_value = 4702;
    std::optional<std::uint32_t> sensor_width;
    std::optional<std::uint32_t> sensor_height;
    int rolling_shutter_grid_width = 0;
    int rolling_shutter_grid_height = 0;
    int panorama_grid_width = 240;
    int panorama_grid_height = 240;
    int calibration_width = 3840;
    int calibration_height = 3840;
    int camera_lens_type = 8;
    int extrinsic_type = 0;
};

struct DngMetadata {
    ByteOrder byte_order = ByteOrder::little_endian;
    bool is_bigtiff = false;
    std::optional<DeviceAttitude> attitude;
    std::optional<PanoramaCalibration> calibration;
    DngXmpMetadata xmp;
};

Result<DeviceAttitude> parseDeviceAttitude(const std::uint8_t* data,
                                           std::size_t size,
                                           ByteOrder byte_order);
Result<PanoramaCalibration> parsePanoramaCalibration(const std::uint8_t* data,
                                                     std::size_t size,
                                                     ByteOrder byte_order);
DngXmpMetadata parseDjiXmp(const std::string& xmp);

Result<DngMetadata> parseDngMetadata(const std::uint8_t* data,
                                    std::size_t size);
Result<DngMetadata> readDngMetadata(const std::string& path);

Result<InnateMetadata> makeInnateMetadata(const DngMetadata& metadata);

}  // namespace panostitchkit
