#include "pano/bridge/dji_osv_metadata.hpp"

#include <utility>

namespace pano::bridge {
namespace {

// 旧的 Quaternion 已经是 SDK 的 x/y/z/w 顺序（解析 DNG 元数据时从 wxyz
// 转换过来），因此这里是逐字段直传，不再换序。换序两次等于没换，
// 而症状是画面缓慢漂移。
Quaternion toCoreQuaternion(const panostitchkit::Quaternion& source) noexcept {
    return Quaternion{source.x, source.y, source.z, source.w};
}

std::vector<double> takeCoefficients(const double* values, std::size_t count,
                                     std::size_t capacity) {
    const std::size_t used = count < capacity ? count : capacity;
    return std::vector<double>(values, values + used);
}

cameras::dji::LensCalibrationInput toLensInput(
    const panostitchkit::FactoryLensCalibration& lens) {
    cameras::dji::LensCalibrationInput input;
    input.principalPointX = lens.cx;
    input.principalPointY = lens.cy;
    input.focalLengthX = lens.fx;
    input.focalLengthY = lens.fy;
    // radial_count / tangential_count 是有效系数个数；数组其余部分未定义，
    // 整体拷贝会把未初始化的尾部当成真实系数。
    input.radial = takeCoefficients(lens.radial.data(), lens.radial_count,
                                    lens.radial.size());
    input.tangential = takeCoefficients(
        lens.tangential.data(), lens.tangential_count, lens.tangential.size());
    input.xi = lens.xi;
    input.imageWidth = lens.image_width;
    input.imageHeight = lens.image_height;
    input.cameraExtrinsic = toCoreQuaternion(lens.camera_extrinsic);
    input.cameraImuExtrinsic = toCoreQuaternion(lens.camera_imu_extrinsic);
    input.cameraImuCalibrationEnabled = lens.camera_imu_calibration_enabled;
    return input;
}

}  // namespace

Result<cameras::dji::RigInput> makeRigInput(
    const panostitchkit::DjiVideoMetadata& metadata) {
    if (!metadata.calibration) {
        return makeError(domain::contracts, ErrorCode::invalidFormat,
                         "元数据不含相机标定；缺外参就没有 rig")
            .with("productSchema", metadata.product_schema);
    }

    cameras::dji::RigInput input;
    input.productSchema = metadata.product_schema;
    input.productName = metadata.product_name;
    // 流序：旧公共 API 的 slave 槽位是流 0，master 槽位是流 1。
    // 这两个名字在旧接口里只是槽位标签，不表达几何角色。
    input.stream0 = toLensInput(metadata.calibration->slave);
    input.stream1 = toLensInput(metadata.calibration->master);
    input.readoutTime = metadata.readout_time;
    input.sensorDirection = metadata.sensor_direction;
    input.imuSamplingRate = metadata.imu_sampling_rate;
    input.sensorFrameRate = metadata.sensor_frame_rate;
    input.frameCount = metadata.imu_frames.size();
    return input;
}

Result<cameras::dji::ResolvedProfile> resolveProfile(
    const panostitchkit::DjiVideoMetadata& metadata, ClipID clip) {
    auto input = makeRigInput(metadata);
    if (!input) return std::move(input).error();
    return cameras::dji::resolveProfile(input.value(), clip);
}

}  // namespace pano::bridge
