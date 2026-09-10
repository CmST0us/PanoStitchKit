#pragma once

// DNG/TIFF 里的 DJI 私有元数据。
//
// DNG 就是带私有标签的 TIFF：这里走 IFD 链找到那几个标签，把里面的
// 结构体按已恢复的偏移读出来。偏移是**逆向得到的 ABI**，不是可以整理的
// 布局——结构里那几个 opaque 字段保留原样正是为了让偏移不漂移。
//
// 全程不信任输入：每一个偏移、长度与计数都对文件实际大小校验过。DNG 是
// 外部数据，损坏的 IFD 可以指向文件之外。

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "pano/core/math.hpp"
#include "pano/core/result.hpp"

namespace pano::containers::dng {

// f-theta 多项式模型的参数子集。
//
// 容器只负责把它从文件里读出来；怎么投影是配方的事，所以这里不依赖配方
// 的同名类型——那会让一个纯解析库反过来依赖渲染配方。
struct FThetaCalibration {
    double fx = 0.0;
    double fy = 0.0;
    double cx = 0.0;
    double cy = 0.0;
    std::array<double, 10> radial{};
    std::size_t radialCount = 0;
    std::array<double, 2> tangential{};
    std::size_t tangentialCount = 0;
};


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

struct LensCalibration {
    std::array<std::uint8_t, 16> opaque000{};
    std::array<std::uint8_t, 16> opaque010{};
    std::array<std::uint8_t, 64> opaque020{};

    double cx = 0.0;
    double cy = 0.0;
    double fx = 0.0;
    double fy = 0.0;
    double xi = 0.0;
    std::array<double, 10> radial{};
    std::uint8_t radialCount = 0;
    std::array<double, 2> tangential{};
    std::uint8_t tangentialCount = 0;
    std::int16_t calibrationTemperature = 0;
    std::uint16_t imageWidth = 0;
    std::uint16_t imageHeight = 0;
    float scalar0f8 = 0.0F;

    double pitch = 0.0;
    double roll = 0.0;
    double yaw = 0.0;
    std::array<std::uint8_t, 16> opaque118{};
    Quaternion cameraExtrinsic;
    Quaternion cameraImuExtrinsic;
    std::array<double, 14> coefficients168{};
    std::array<double, 14> coefficients1d8{};
    bool cameraImuCalibrationEnabled = false;
    bool temperatureCompensationEnabled = false;
    std::array<std::uint8_t, 6> opaque24a{};
    double temperatureCompensationK = 0.0;

    FThetaCalibration ftheta() const noexcept;
};

struct DualLensCalibration {
    // 顺序与 Studio 的 dng::genInnateMeta 一致。
    LensCalibration master;
    LensCalibration slave;
};

struct XmpMetadata {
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
    DualLensCalibration cameras;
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

struct Metadata {
    ByteOrder byteOrder = ByteOrder::little_endian;
    bool is_bigtiff = false;
    std::optional<DeviceAttitude> attitude;
    std::optional<DualLensCalibration> calibration;
    XmpMetadata xmp;
};

Result<DeviceAttitude> parseDeviceAttitude(const std::uint8_t* data,
                                           std::size_t size,
                                           ByteOrder byteOrder);
Result<DualLensCalibration> parseDualLensCalibration(const std::uint8_t* data,
                                                     std::size_t size,
                                                     ByteOrder byteOrder);
XmpMetadata parseXmp(const std::string& xmp);

Result<Metadata> parseMetadata(const std::uint8_t* data,
                                    std::size_t size);
Result<Metadata> readMetadata(const std::string& path);

Result<InnateMetadata> makeInnateMetadata(const Metadata& metadata);

}  // namespace pano::containers::dng
