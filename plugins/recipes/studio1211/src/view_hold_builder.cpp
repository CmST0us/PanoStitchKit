#include "pano/recipes/studio1211/view_hold_builder.hpp"

#include <cmath>
#include <utility>

#include "pano/recipes/studio1211/panorama_remap.hpp"
#include "pano/recipes/studio1211/quaternion_slerp.hpp"

namespace pano::recipes::studio1211 {
namespace {

bool finiteQuaternion(const Quaternion& value) noexcept {
    return std::isfinite(value.x) && std::isfinite(value.y) &&
           std::isfinite(value.z) && std::isfinite(value.w);
}

Result<ViewHoldOptions> assemble(const Quaternion& panoramaToImu,
                                 const std::vector<Quaternion>& attitudes,
                                 const Quaternion& referenceImuToWorld,
                                 int sensorDirection,
                                 ViewHoldSampleLayout layout) {
    if (!finiteQuaternion(referenceImuToWorld)) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "参考 IMU 姿态不是有效的四元数");
    }
    if (attitudes.empty()) {
        return makeError(domain::contracts, ErrorCode::invalidFormat,
                         "没有姿态样本");
    }
    for (const Quaternion& quaternion : attitudes) {
        if (!finiteQuaternion(quaternion)) {
            return makeError(domain::contracts, ErrorCode::invalidFormat,
                             "姿态序列里有无效的四元数");
        }
    }
    ViewHoldOptions output;
    output.enabled = true;
    output.referenceImuToWorld = normalizedForDjiViewHold(referenceImuToWorld);
    output.currentImuToWorld = attitudes;
    // **原样存，不再归一化一次。** panoramaToImuFromCalibration 已经归一化过，
    // 再来一次会在末位上与旧实现分叉——归一化不是幂等的：`x * (1/|q|)` 里的
    // `|q|` 第二次算出来未必恰好是 1.0。直接给 panoramaToImu 的那两个入口在
    // 调用这里之前自己归一化一次，对应旧实现的同一处。
    output.panoramaToImu = panoramaToImu;
    // 负号表示自底向上扫描。取不到时调用方传 0，那是"不反转"，不是猜测。
    output.reverseScan = sensorDirection < 0;
    output.sampleLayout = layout;
    return output;
}

}  // namespace

Result<Quaternion> panoramaToImuFromCalibration(const LensCalibration& master) {
    if (!finiteQuaternion(master.cameraImuExtrinsic)) {
        return makeError(domain::contracts, ErrorCode::invalidFormat,
                         "主镜头的相机到 IMU 外参四元数无效");
    }
    if (!std::isfinite(master.pitch) || !std::isfinite(master.yaw) ||
        !std::isfinite(master.roll)) {
        return makeError(domain::contracts, ErrorCode::invalidFormat,
                         "主镜头的欧拉角无效");
    }
    const Quaternion panoramaToRaw =
        djiExtrinsicQuaternion(master.pitch, master.yaw, master.roll);
    // 顺序见头文件：先全景→原始相机，再原始相机→IMU。
    return normalizedForDjiViewHold(
        master.cameraImuExtrinsic.multiplied(panoramaToRaw));
}

Result<ViewHoldOptions> buildViewHold(
    const LensCalibration& master,
    const std::vector<Quaternion>& currentImuToWorld,
    const Quaternion& referenceImuToWorld, int sensorDirection) {
    auto panoramaToImu = panoramaToImuFromCalibration(master);
    if (!panoramaToImu) return std::move(panoramaToImu).error();
    return assemble(panoramaToImu.value(), currentImuToWorld, referenceImuToWorld,
                    sensorDirection,
                    ViewHoldSampleLayout::normalizedEndpoints);
}

Result<ViewHoldOptions> buildViewHoldFromPanoramaToImu(
    const Quaternion& panoramaToImu,
    const std::vector<Quaternion>& currentImuToWorld,
    const Quaternion& referenceImuToWorld, int sensorDirection) {
    if (!finiteQuaternion(panoramaToImu)) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "panoramaToImu 不是有效的四元数");
    }
    return assemble(normalizedForDjiViewHold(panoramaToImu), currentImuToWorld,
                    referenceImuToWorld, sensorDirection,
                    ViewHoldSampleLayout::normalizedEndpoints);
}

Result<ViewHoldOptions> buildSliceViewHold(
    const LensCalibration& master,
    const std::vector<Quaternion>& sliceCentreAttitudes,
    const Quaternion& referenceImuToWorld, int sensorDirection) {
    auto panoramaToImu = panoramaToImuFromCalibration(master);
    if (!panoramaToImu) return std::move(panoramaToImu).error();
    return assemble(panoramaToImu.value(), sliceCentreAttitudes,
                    referenceImuToWorld, sensorDirection,
                    ViewHoldSampleLayout::sliceCenters);
}

Result<ViewHoldOptions> buildSliceViewHoldFromPanoramaToImu(
    const Quaternion& panoramaToImu,
    const std::vector<Quaternion>& sliceCentreAttitudes,
    const Quaternion& referenceImuToWorld, int sensorDirection) {
    if (!finiteQuaternion(panoramaToImu)) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "panoramaToImu 不是有效的四元数");
    }
    return assemble(normalizedForDjiViewHold(panoramaToImu), sliceCentreAttitudes,
                    referenceImuToWorld, sensorDirection,
                    ViewHoldSampleLayout::sliceCenters);
}

}  // namespace pano::recipes::studio1211
