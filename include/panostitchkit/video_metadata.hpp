#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "panostitchkit/dng_metadata.hpp"
#include "panostitchkit/math.hpp"
#include "panostitchkit/status.hpp"

namespace panostitchkit {

constexpr std::uint32_t kDjiMetadataFourCC = 0x646A6D64U;  // "djmd"
constexpr std::uint32_t kDjiExtendedMetadataFourCC = 0x78746D64U;  // "xtmd"

// DJI 视频元数据使用的 protobuf DeviceAttitude。原始四元数以 w,x,y,z float
// 序列化，对外转换为 SDK 的 x,y,z,w 约定。
struct TimedVideoAttitude {
    std::uint32_t timestamp = 0;
    std::uint32_t vsync = 0;
    float offset = 0.0F;
    std::vector<Quaternion> imu_to_world;
};

struct VideoImuFrame {
    std::uint64_t frame_sequence = 0;
    std::uint64_t frame_timestamp = 0;
    std::uint32_t stream_id = 0;
    std::optional<std::uint64_t> device_timestamp;
    std::optional<float> device_frequency;
    // ImuVsyncPos 外层 message 的 presence。内部 vsync_pos 是 0..7 相位，
    // proto3 会省略零值；message 存在但内部字段缺失时这里仍保存显式 0。
    // 它与 TimedVideoAttitude::vsync 的持续递增 IMU 计数不是同一字段。
    std::optional<std::uint32_t> vsync_position;

    // FrameMetaOfCamera.ExposureTime.exposure_time。Studio 把元素 0、1
    // 作为秒制曝光时间的有理数传给 EIS。
    std::vector<std::int32_t> exposure_time;
    bool exposure_time_present = false;
    bool frame_header_present = false;
    // OQ101/OQB101 FrameMetaOfCamera.sensor_temperature (field 16).
    // Preserve message presence: an empty SensorTemperature message means 0.
    std::optional<float> sensor_temperature;

    // 较旧产品 schema 在 IMU 字段 2 保存单个 DeviceAttitude；WAB530 把单个
    // 融合姿态保存在字段 4。
    std::optional<TimedVideoAttitude> attitude_after_fusion;

    // OQB101/WAB530 还在 DeviceMultiAttitude 中保存当前/前一/后一三组姿态。
    std::optional<TimedVideoAttitude> multi_current;
    std::optional<TimedVideoAttitude> multi_previous;
    std::optional<TimedVideoAttitude> multi_next;

    std::size_t metadata_track = 0;
    std::size_t metadata_sample = 0;

    const TimedVideoAttitude* preferredAttitude() const noexcept;
};

// Camera temperature samples survive even when the track carries no IMU.
// Track and stream identities are retained for explicit dual-camera routing.
struct VideoSensorTemperatureFrame {
    std::uint64_t frame_sequence = 0;
    std::uint64_t frame_timestamp = 0;
    std::uint32_t stream_id = 0;
    std::size_t metadata_track = 0;
    std::size_t metadata_sample = 0;
    float value = 0.0F;
};

// Retain camera-only exposure records, including present-but-empty messages.
// Native secondary temperature lookup uses this timeline and ordinal counts.
struct VideoExposureFrame {
    std::uint64_t frame_sequence = 0;
    std::uint64_t frame_timestamp = 0;
    std::uint32_t stream_id = 0;
    std::size_t metadata_track = 0;
    std::size_t metadata_sample = 0;
    std::vector<std::int32_t> exposure_time;
};

struct DjiVideoMetadata {
    // 例如 "acb204"、"oq101"、"oqb101"、"wab530"。为空表示缺少
    // 片段 header，IMU 路径由结构推断。
    std::string product_schema;
    std::string proto_file_name;
    std::string library_proto_version;
    std::string product_proto_version;
    std::string product_name;
    std::optional<std::uint32_t> imu_sampling_rate;
    std::optional<float> sensor_frame_rate;
    std::optional<std::uint64_t> readout_time;
    std::optional<std::int32_t> sensor_direction;
    // ProductMeta 中原样保存的 ITD。部分产品（已确认 oq101）在进入
    // EisBase 前会按传感器高度改写符号和值，实际采样必须优先使用下方的
    // eis_itd_value，不能把 wire 值直接当作 EIS 构造参数。
    std::optional<std::int32_t> itd_value;
    std::optional<std::int32_t> eis_itd_value;
    std::optional<std::uint32_t> lro_value;
    std::optional<std::uint32_t> sensor_width;
    std::optional<std::uint32_t> sensor_height;

    // oq101/oqb101 的 ProductMeta.stream_meta 内嵌 PanoDewarpParams。
    // Studio 的 InnateMeta 顺序是 master、slave；wire 中字段 1、2 则分别是
    // native_refine_slave、native_refine_master，解析器已在此处完成换序。
    // 这份标定同时提供静态镜头参数和 panorama_to_imu 所需的真实外参，调用方
    // 不应再以单位四元数代替它。
    std::optional<PanoramaCalibration> calibration;
    // Master DewarpParams field 24, retained as the native float before its
    // collector converts it to an integer camera-lens model.
    std::optional<float> calibration_lens_model;

    std::size_t metadata_track_count = 0;
    // Container indices in parser selection order, independent of which
    // selected tracks contain temperature, exposure, or IMU records.
    std::vector<std::size_t> metadata_track_indices;
    std::size_t metadata_sample_count = 0;
    std::vector<VideoImuFrame> imu_frames;
    std::vector<VideoSensorTemperatureFrame> sensor_temperature_frames;
    std::vector<VideoExposureFrame> exposure_frames;
};

// Studio 1.2.11 secondary collector: exposure timestamps form the timeline;
// temperature timestamps are ignored, and values pair by ordinal. A count
// mismatch invalidates the whole temperature sequence. Queries return -1.0f
// when unavailable; time queries choose the later frame at an exact midpoint.
class VideoTemperatureTimeline {
public:
    static Result<VideoTemperatureTimeline> fromMetadata(
        const DjiVideoMetadata& metadata, std::size_t metadata_track);
    bool valid() const noexcept { return valid_; }
    float atIndex(std::int64_t index) const noexcept;
    float atTimeMilliseconds(std::int64_t time) const noexcept;
private:
    bool valid_ = false;
    std::vector<std::int64_t> offsets_;
    std::vector<float> values_;
};

// 对应 EisBase 已恢复切片循环的参数。Studio 用 slice_start 和 slice_extent
// 对从零开始的输出切片索引做减法和除法；slice_extent 必须为正。
// calculation_mode==1 选择居中读出公式，此时 video_mode==2 还会减去半个曝光时长。
struct VideoSliceTiming {
    std::size_t slice_count = 0;
    std::int32_t slice_start = 0;
    std::int32_t slice_extent = 0;
    std::int32_t calculation_mode = 0;
    std::int32_t video_mode = 0;

    // 缺省时使用 VideoImuFrame::exposure_time 的前两个值。同时提供二者可从
    // 已剥离相机帧的容器中采样元数据。
    std::optional<std::int64_t> exposure_numerator;
    std::optional<std::int64_t> exposure_denominator;

    // Ordinary panorama getSliceRotations clamps to current-group end.
    // Other sampling callers may explicitly retain following attitudes.
    bool include_next_attitudes = true;
};

// DJI Studio 1.1.45 build 26798 的 Pano rolling 固定布局。2400 张旋转表
// 包含上下各 240 张保护切片，中间 1920 张对应实际全景高度；中心参考项为
// 240 + (1920 - 1) / 2 == 1199。
constexpr std::size_t kDjiPanoRollingSliceCount = 2400U;
constexpr std::int32_t kDjiPanoRollingSliceStart = 240;
constexpr std::int32_t kDjiPanoRollingSliceExtent = 1920;
constexpr std::size_t kDjiPanoRollingReferenceIndex = 1199U;

// 构造上述产品固定时序。calculation_mode/video_mode 与 VideoSliceTiming
// 同义；普通 Osmo 360 视频均为 0。该结果直接用于完整 2400 张旋转表。
VideoSliceTiming djiPanoRollingSliceTiming(
    std::int32_t calculation_mode = 0,
    std::int32_t video_mode = 0) noexcept;

// 完整旋转表中 [240,2160) 的等价活动区时序，输出 1920 张姿态且第 y 张
// 与完整表第 240+y 张严格使用相同公式。最终 3840x1920 经纬 fallback 应用
// 此结果，避免把上下保护切片错误拉伸到可见画面。
VideoSliceTiming djiPanoRollingActiveSliceTiming(
    std::int32_t calculation_mode = 0,
    std::int32_t video_mode = 0) noexcept;

// 不依赖 FFmpeg 或 protobuf 解析 ISO BMFF/MP4。按 Studio 已观察到的规则，
// 最多选择两个标记为 "djmd" 或 "xtmd" 的 stsd 条目，其样本是产品专属
// ProductMeta protobuf。
Result<DjiVideoMetadata> parseDjiVideoMetadata(const std::uint8_t* data,
                                               std::size_t size);
Result<DjiVideoMetadata> readDjiVideoMetadata(const std::string& path);

// 重建 Studio getSliceRotations 姿态采样，包括前一/当前/后一缓冲区、
// ITD/LRO/vsync 时序、float 舍入和 product_name=="53.0.0" 分支。返回值是
// 直接的 IMU 到世界切片姿态；后续相对中心相机矩阵转换留给调用方或
// makeVideoViewHold()。
Result<std::vector<Quaternion>> sampleVideoSliceAttitudes(
    const DjiVideoMetadata& metadata,
    const VideoImuFrame& current_frame,
    const VideoSliceTiming& timing,
    const VideoImuFrame* previous_frame = nullptr,
    const VideoImuFrame* next_frame = nullptr);

}  // namespace panostitchkit
