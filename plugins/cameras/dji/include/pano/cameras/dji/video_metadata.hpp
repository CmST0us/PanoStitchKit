#pragma once

// 从一个 MP4/OSV 文件里读出 DJI 的全部元数据。
//
// 这是组装层：容器层找样本，线格式切字段，schema 认机型，前面几个模块
// 各自解自己那部分。这里只负责把它们串起来，并处理**跨样本**才能确定的
// 事——机型必须先认出来才能按正确的字段号解帧，而机型写在样本里。
//
// 因此要走两遍：第一遍只认机型，第二遍才解内容。

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "pano/cameras/dji/factory_calibration.hpp"
#include "pano/cameras/dji/metadata_frames.hpp"
#include "pano/core/result.hpp"

namespace pano::cameras::dji {

struct VideoMetadata {
    // 为空表示片段缺少 header，帧布局由结构推断。
    std::string productSchema;
    ClipMetadata clip;
    std::optional<PanoramaCalibration> calibration;
    // master DewarpParams 字段 24，保留为原始 float。
    std::optional<float> calibrationLensModel;

    std::size_t trackCount = 0;
    // 容器里的轨道序号，按解析选中的顺序。
    std::vector<std::size_t> trackIndices;
    std::size_t sampleCount = 0;

    std::vector<ImuFrame> imuFrames;
    std::vector<SensorTemperatureFrame> temperatureFrames;
    std::vector<ExposureFrame> exposureFrames;

    // 部分机型（已确认 oq101/oq102）在进入增稳前会按传感器高度改写 ITD 的
    // 符号和值。wire 上的原值留在 clip.itdValue 供审计，实际采样必须用
    // 这一个——把 wire 值直接当参数会让整条时间轴反向。
    std::optional<std::int32_t> eisItdValue;
};

Result<VideoMetadata> parseVideoMetadata(std::span<const std::uint8_t> data);
Result<VideoMetadata> readVideoMetadata(const std::string& path);

}  // namespace pano::cameras::dji
