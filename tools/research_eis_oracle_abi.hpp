#pragma once
// 仅研究 oracle 使用的 DJI Studio 1.1.45 arm64 ABI；不得导入 SDK。
#include <dlfcn.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "panostitchkit/panostitchkit.hpp"

namespace eis_oracle_abi {

struct Quaternion {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
    double w = 1.0;
};

struct Intrinsic {
    double fx = 0.0;
    double fy = 0.0;
    double cx = 0.0;
    double cy = 0.0;
    std::vector<double> k;
    std::vector<double> p;
    double xi = 0.0;
    double skew = 0.0;
    float calibration_temperature = 0.0F;
    bool temperature_compensation_enabled = false;
    std::uint8_t padding[3]{};
    float temperature_compensation_k = 0.0F;
    std::uint32_t vector_alignment_padding = 0;
    std::vector<float> temperature_compensation_k1;
};

struct Extrinsic {
    double yaw = 0.0;
    double pitch = 0.0;
    double roll = 0.0;
    Quaternion camera_imu{};
    Quaternion camera{};
    std::vector<double> rotation;
    bool camera_imu_calibration_enabled = false;
    std::uint8_t padding[7]{};
};

// FrameMetaOfIMU 的字段和偏移来自 Studio Objective-C type encoding，并由
// VideoMetadataInformationExtractor 的赋值顺序交叉确认。
struct FrameMetaOfIMU {
    std::uint64_t current_timestamp = 0;
    std::vector<Quaternion> current_attitudes;
    float current_offset = 0.0F;
    std::uint32_t current_alignment_padding = 0;
    std::uint64_t previous_timestamp = 0;
    std::vector<Quaternion> previous_attitudes;
    float previous_offset = 0.0F;
    std::uint32_t previous_alignment_padding = 0;
    std::uint64_t next_timestamp = 0;
    std::vector<Quaternion> next_attitudes;
    float next_offset = 0.0F;
    std::uint32_t next_alignment_padding = 0;
    std::int32_t vsync_position = 0;
    std::uint32_t tail_alignment_padding = 0;
};

static_assert(sizeof(Quaternion) == 0x20, "Quaternion ABI 不匹配");
static_assert(sizeof(Intrinsic) == 0x88, "Intrinsic ABI 不匹配");
static_assert(sizeof(Extrinsic) == 0x78, "Extrinsic ABI 不匹配");
static_assert(sizeof(FrameMetaOfIMU) == 0x80,
              "FrameMetaOfIMU ABI 不匹配");
static_assert(offsetof(FrameMetaOfIMU, current_attitudes) == 0x08,
              "当前姿态向量偏移不匹配");
static_assert(offsetof(FrameMetaOfIMU, previous_timestamp) == 0x28,
              "前一组时间戳偏移不匹配");
static_assert(offsetof(FrameMetaOfIMU, next_timestamp) == 0x50,
              "后一组时间戳偏移不匹配");
static_assert(offsetof(FrameMetaOfIMU, vsync_position) == 0x78,
              "vsync 偏移不匹配");

constexpr const char* kEisInitSymbol =
    "_ZN19DUALFISHEYEVIDEOEIS7EisInitEPPvNSt3__112basic_stringIcNS2_"
    "11char_traitsIcEENS2_9allocatorIcEEEES8_NS_13VideoResourceENS_"
    "9VideoModeEfiNS_9IntrinsicESB_NS_9ExtrinsicESC_lidiiiiiiiiNS_"
    "8LensTypeES8_NS_11CamLensTypeENS_13ExtrinsicTypeEi";
constexpr const char* kDirectionLockSymbol =
    "_ZN19DUALFISHEYEVIDEOEIS28EisGetMatrixForDirectionLockEPviRKNS_"
    "14FrameMetaOfIMUES3_S3_lllRNSt3__16vectorINS_10QuaternionENS4_"
    "9allocatorIS6_EEEESA_iiii";
constexpr const char* kEisAndHorizontalSymbol =
    "_ZN19DUALFISHEYEVIDEOEIS31EisGetMatrixForEisAndHorizontalEPviRKNS_"
    "14FrameMetaOfIMUES3_S3_llli";
constexpr const char* kEisReleaseSymbol =
    "_ZN19DUALFISHEYEVIDEOEIS10EisReleaseEPv";

using EisInit = int (*)(void**,
                        std::string,
                        std::string,
                        int,
                        int,
                        float,
                        int,
                        Intrinsic,
                        Intrinsic,
                        Extrinsic,
                        Extrinsic,
                        long,
                        int,
                        double,
                        int,
                        int,
                        int,
                        int,
                        int,
                        int,
                        int,
                        int,
                        int,
                        std::string,
                        int,
                        int,
                        int);
using EisGetMatrixForDirectionLock = double* (*)(
    void*, int, const FrameMetaOfIMU&, const FrameMetaOfIMU&,
    const FrameMetaOfIMU&, long, long, long, std::vector<Quaternion>&,
    std::vector<Quaternion>&, int, int, int, int);
using EisGetMatrixForEisAndHorizontal = double* (*)(
    void*, int, const FrameMetaOfIMU&, const FrameMetaOfIMU&,
    const FrameMetaOfIMU&, long, long, long, int);
using EisRelease = int (*)(void*);

template <typename Function>
Function loadFunction(void* image, const char* symbol) {
    dlerror();
    void* address = dlsym(image, symbol);
    if (const char* error = dlerror()) {
        throw std::runtime_error(std::string("dlsym 失败: ") + error);
    }
    return reinterpret_cast<Function>(address);
}

Quaternion convert(const panostitchkit::Quaternion& value) {
    return {value.x, value.y, value.z, value.w};
}

std::vector<Quaternion> convert(
    const std::vector<panostitchkit::Quaternion>& values) {
    std::vector<Quaternion> output;
    output.reserve(values.size());
    for (const auto& value : values) output.push_back(convert(value));
    return output;
}

Intrinsic makeIntrinsic(
    const panostitchkit::FactoryLensCalibration& calibration) {
    Intrinsic output;
    output.fx = calibration.fx;
    output.fy = calibration.fy;
    output.cx = calibration.cx;
    output.cy = calibration.cy;
    output.k.assign(calibration.radial.begin(),
                    calibration.radial.begin() + calibration.radial_count);
    output.p.assign(
        calibration.tangential.begin(),
        calibration.tangential.begin() + calibration.tangential_count);
    output.xi = calibration.xi;
    output.skew = calibration.scalar_0f8;
    output.calibration_temperature =
        static_cast<float>(calibration.calibration_temperature);
    output.temperature_compensation_enabled =
        calibration.temperature_compensation_enabled;
    output.temperature_compensation_k =
        static_cast<float>(calibration.temperature_compensation_k);
    return output;
}

Extrinsic makeExtrinsic(
    const panostitchkit::FactoryLensCalibration& calibration) {
    Extrinsic output;
    output.yaw = calibration.yaw;
    output.pitch = calibration.pitch;
    output.roll = calibration.roll;
    output.camera_imu = convert(calibration.camera_imu_extrinsic);
    output.camera = convert(calibration.camera_extrinsic);
    output.camera_imu_calibration_enabled =
        calibration.camera_imu_calibration_enabled;
    return output;
}

const panostitchkit::TimedVideoAttitude* groupOrFallback(
    const std::optional<panostitchkit::TimedVideoAttitude>& group,
    const panostitchkit::TimedVideoAttitude* fallback) {
    return group && !group->imu_to_world.empty() ? &*group : fallback;
}

FrameMetaOfIMU makeFrameMeta(
    const panostitchkit::VideoImuFrame& frame) {
    const panostitchkit::TimedVideoAttitude* current =
        frame.preferredAttitude();
    if (current == nullptr || current->imu_to_world.empty()) {
        throw std::runtime_error("视频帧缺少当前 IMU 姿态");
    }
    const auto* previous = groupOrFallback(frame.multi_previous, current);
    const auto* next = groupOrFallback(frame.multi_next, current);

    FrameMetaOfIMU output;
    output.current_timestamp = current->timestamp;
    output.current_attitudes = convert(current->imu_to_world);
    output.current_offset = current->offset;
    output.previous_timestamp = previous->timestamp;
    output.previous_attitudes = convert(previous->imu_to_world);
    output.previous_offset = previous->offset;
    output.next_timestamp = next->timestamp;
    output.next_attitudes = convert(next->imu_to_world);
    output.next_offset = next->offset;
    // ImuVsyncPos.vsync_pos 的 proto3 默认值为 0；DeviceAttitude.vsync 是
    // 另一套累计计数，不能作为相位缺省值，否则 oracle 会复制生产 bug。
    const std::uint32_t vsync = frame.vsync_position.value_or(0U);
    if (vsync > 7U) {
        throw std::runtime_error("OQ101 vsync 相位超出 0..7");
    }
    output.vsync_position = static_cast<std::int32_t>(vsync);
    return output;
}

}  // namespace eis_oracle_abi
