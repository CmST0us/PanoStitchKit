#pragma once

// djmd 样本里的片段常量与逐帧记录。
//
// 一个 ProductMeta 样本同时携带三类东西：整段不变的常量（IMU 采样率、
// 读出时间、传感器分辨率）、逐帧的 IMU 姿态、以及逐帧的曝光与温度。
// 它们在同一棵消息树里，所以一次遍历取出。
//
// 两处 presence 语义贯穿全文件，弄反了会静默改变结果：
//
//   - **外层 message 有 presence，内层 proto3 标量没有。** 外层在就说明
//     这一项有效；内层缺失时按生成代码 getter 的语义读成 0，而不是判成
//     “这一项缺失”。相位 0 与“没有相位”是两件事。
//   - **片段常量会在多个样本里重复。** 空 wrapper 给出的 0 是占位，不能
//     覆盖已经观察到的非零值；反过来后来的非零值应当替换早先的占位 0。
//     两个不同的非零值才是容器冲突。
//
// schema 未知时按结构推断 IMU 布局：试几种候选，取姿态最多的那一种。
// 这不是猜——推断结果只影响能读出多少姿态，读错字段号会得到零个。

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "pano/cameras/dji/metadata_schema.hpp"
#include "pano/core/math.hpp"
#include "pano/core/result.hpp"

namespace pano::cameras::dji {

struct TimedAttitude {
    std::uint32_t timestamp = 0;
    // 持续递增的 IMU 计数，与 ImuFrame::vsyncPosition 的 0..7 相位不是
    // 同一个字段。
    std::uint32_t vsync = 0;
    float offset = 0.0F;
    std::vector<Quaternion> imuToWorld;
};

struct ImuFrame {
    std::uint64_t frameSequence = 0;
    std::uint64_t frameTimestamp = 0;
    std::uint32_t streamId = 0;
    std::optional<std::uint64_t> deviceTimestamp;
    std::optional<float> deviceFrequency;
    // ImuVsyncPos 外层 message 的 presence。内部是 0..7 的相位，
    // proto3 省略零值；message 在而内部缺失时这里仍保存显式 0。
    std::optional<std::uint32_t> vsyncPosition;

    // ExposureTime.exposure_time。元素 0、1 是秒制曝光时间的有理数。
    std::vector<std::int32_t> exposureTime;
    bool exposureTimePresent = false;
    bool frameHeaderPresent = false;
    // OQ101/OQB101 的 FrameMetaOfCamera.sensor_temperature（字段 16）。
    // 保留 message presence：空的 SensorTemperature 消息表示 0 度。
    std::optional<float> sensorTemperature;

    // 较旧的 schema 把单个 DeviceAttitude 放在 IMU 字段 2；WAB530 放在
    // 字段 4。
    std::optional<TimedAttitude> attitudeAfterFusion;
    // OQB101/WAB530 还带当前/前一/后一三组。
    std::optional<TimedAttitude> multiCurrent;
    std::optional<TimedAttitude> multiPrevious;
    std::optional<TimedAttitude> multiNext;

    std::size_t metadataTrack = 0;
    std::size_t metadataSample = 0;

    // 本帧的姿态：优先 multiCurrent，其次 attitudeAfterFusion。
    // 前一/后一组是给插值用的邻居，不在候选里。
    const TimedAttitude* preferredAttitude() const noexcept;
};

struct SensorTemperatureFrame {
    std::uint64_t frameSequence = 0;
    std::uint64_t frameTimestamp = 0;
    std::uint32_t streamId = 0;
    std::size_t metadataTrack = 0;
    std::size_t metadataSample = 0;
    float value = 0.0F;
};

struct ExposureFrame {
    std::uint64_t frameSequence = 0;
    std::uint64_t frameTimestamp = 0;
    std::uint32_t streamId = 0;
    std::size_t metadataTrack = 0;
    std::size_t metadataSample = 0;
    std::vector<std::int32_t> exposureTime;
};

// 整段不变的常量。
struct ClipMetadata {
    std::string protoFileName;
    std::string libraryProtoVersion;
    std::string productProtoVersion;
    std::string productName;
    std::optional<std::uint32_t> imuSamplingRate;
    std::optional<float> sensorFrameRate;
    std::optional<std::uint64_t> readoutTime;
    std::optional<std::int32_t> sensorDirection;
    std::optional<std::int32_t> itdValue;
    std::optional<std::uint32_t> lroValue;
    std::optional<std::uint32_t> sensorWidth;
    std::optional<std::uint32_t> sensorHeight;
};

struct SampleContents {
    ClipMetadata clip;
    std::vector<ImuFrame> imuFrames;
    std::vector<SensorTemperatureFrame> temperatureFrames;
    std::vector<ExposureFrame> exposureFrames;
};

// 姿态的丰富程度。用来在推断布局时择优，也用来决定这一帧值不值得保留：
// 得分为零的帧没有任何姿态，留着只会占位置。
std::size_t attitudeScore(const ImuFrame& frame) noexcept;

// 解一个 ProductMeta 样本。schema 为 nullptr 时按结构推断 IMU 布局。
Result<SampleContents> parseProductSample(std::span<const std::uint8_t> sample,
                                          const MetadataSchema* schema,
                                          std::size_t track,
                                          std::size_t sample_index);

// 把一个样本的片段常量并进累积结果。冲突时报错。
Status mergeClipMetadata(ClipMetadata& destination,
                         const ClipMetadata& candidate);

}  // namespace pano::cameras::dji
