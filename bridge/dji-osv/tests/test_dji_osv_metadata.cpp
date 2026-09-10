// 迁移桥的契约测试：旧 DjiVideoMetadata → 新 RigInput 的翻译不丢信息、
// 不臆造缺失值、不把未初始化的数组尾部当成真实系数。

#include <cmath>
#include <iostream>

#include "pano/bridge/dji_osv_metadata.hpp"

namespace {

int failures = 0;

#define CHECK(condition)                                                     \
    do {                                                                     \
        if (!(condition)) {                                                  \
            std::cerr << __FILE__ << ':' << __LINE__                         \
                      << ": CHECK failed: " #condition << '\n';             \
            ++failures;                                                      \
        }                                                                    \
    } while (false)

using namespace pano;

panostitchkit::FactoryLensCalibration makeLens(double yaw) {
    panostitchkit::FactoryLensCalibration lens;
    lens.cx = 1920.5;
    lens.cy = 1919.5;
    lens.fx = 1190.25;
    lens.fy = 1190.75;
    lens.xi = 0.813;
    // 只有前 3 个是有效系数；数组其余部分是未定义的尾部。
    lens.radial = {0.012, -0.003, 0.0004, 7.7, 8.8, 9.9, 0, 0, 0, 0};
    lens.radial_count = 3;
    lens.tangential = {1e-4, -2e-4};
    lens.tangential_count = 2;
    lens.image_width = 3840;
    lens.image_height = 3840;
    lens.camera_extrinsic = panostitchkit::Quaternion{
        0.0, std::sin(yaw * 0.5), 0.0, std::cos(yaw * 0.5)};
    lens.camera_imu_extrinsic = panostitchkit::Quaternion{0.0, 0.0, 0.0, 1.0};
    lens.camera_imu_calibration_enabled = true;
    return lens;
}

panostitchkit::DjiVideoMetadata makeMetadata() {
    panostitchkit::DjiVideoMetadata metadata;
    metadata.product_schema = "oq101";
    metadata.product_name = "Osmo 360";
    panostitchkit::PanoramaCalibration calibration;
    calibration.slave = makeLens(0.0);
    calibration.master = makeLens(3.14159265358979323846);
    metadata.calibration = calibration;
    metadata.readout_time = 15000;
    // TOP_LEFT。
    metadata.sensor_direction = 0;
    metadata.imu_sampling_rate = 1000;
    metadata.sensor_frame_rate = 50.0F;
    metadata.imu_frames.resize(455);
    return metadata;
}

void testMissingCalibrationFails() {
    panostitchkit::DjiVideoMetadata metadata = makeMetadata();
    metadata.calibration.reset();
    // 没有外参就没有 rig。用单位四元数代替会得到两眼重叠的全景图，
    // 而且没有任何地方报错。
    auto rejected = bridge::makeRigInput(metadata);
    CHECK(!rejected);
    if (!rejected) {
        CHECK(rejected.error().code() == ErrorCode::invalidFormat);
    }
}

void testStreamOrderFollowsTheOldSlots() {
    auto input = bridge::makeRigInput(makeMetadata());
    CHECK(input.hasValue());
    if (!input) return;
    // 旧公共 API 的 slave 槽位是流 0，master 槽位是流 1。
    CHECK(input.value().stream0.cameraExtrinsic.w > 0.99);
    CHECK(std::abs(input.value().stream1.cameraExtrinsic.y - 1.0) < 1e-6);
}

void testOnlyValidCoefficientsAreCopied() {
    auto input = bridge::makeRigInput(makeMetadata());
    CHECK(input.hasValue());
    if (!input) return;
    // radial_count 是有效系数个数：数组尾部的 7.7/8.8/9.9 是未定义内容，
    // 整体拷贝会把它们当成真实的高阶畸变项。
    CHECK(input.value().stream0.radial.size() == 3);
    CHECK(input.value().stream0.radial.back() == 0.0004);
    CHECK(input.value().stream0.tangential.size() == 2);
    CHECK(input.value().stream0.xi == 0.813);
}

void testQuaternionOrderIsPreserved() {
    // wire 上的 Quaternion 是 w/x/y/z；旧 SDK 在解析时已经换成 x/y/z/w。
    // 这里再换一次等于没换，症状是画面缓慢漂移而不是明显故障。
    panostitchkit::DjiVideoMetadata metadata = makeMetadata();
    metadata.calibration->slave.camera_extrinsic =
        panostitchkit::Quaternion{0.1, 0.2, 0.3, 0.927};
    auto input = bridge::makeRigInput(metadata);
    CHECK(input.hasValue());
    if (input) {
        CHECK(input.value().stream0.cameraExtrinsic.x == 0.1);
        CHECK(input.value().stream0.cameraExtrinsic.y == 0.2);
        CHECK(input.value().stream0.cameraExtrinsic.z == 0.3);
        CHECK(input.value().stream0.cameraExtrinsic.w == 0.927);
    }
}

void testEndToEndProfileFromRealMetadataShape() {
    auto profile = bridge::resolveProfile(makeMetadata(), ClipID{3});
    CHECK(profile.hasValue());
    if (!profile) {
        std::cerr << profile.error().describe() << '\n';
        return;
    }
    CHECK(profile.value().model == cameras::dji::ProductModel::oq101);
    CHECK(profile.value().rig.cameraCount() == 2);
    CHECK(profile.value().capture.frameCount == 455);
    CHECK(profile.value().capture.hasImuSamples);
    // 10.1.0 在原生渲染边界交换两路。
    CHECK(profile.value().projectionOrder.front() == cameras::dji::kStream1);
    // 1000 Hz 的 IMU 采样间隔是精确的 1/1000 秒。
    CHECK(profile.value().imuSampleInterval.has_value());
    if (profile.value().imuSampleInterval) {
        CHECK(profile.value().imuSampleInterval->timescale() == 1000);
    }
    // 出厂标定是 f-theta 模型，高阶项与 xi 都保留下来。
    const CameraDescriptor* camera =
        profile.value().rig.camera(cameras::dji::kStream0);
    CHECK(camera != nullptr);
    if (camera != nullptr) {
        CHECK(camera->intrinsics.model == LensModel::fThetaPolynomial);
        CHECK(camera->intrinsics.xi.has_value());
        CHECK(camera->readout == ReadoutDirection::topToBottom);
    }

    // oq102 走同一条路径，只是投影顺序不同。
    panostitchkit::DjiVideoMetadata second = makeMetadata();
    second.product_schema = "oq102";
    second.product_name = "Osmo 360 II";
    auto other = bridge::resolveProfile(second, ClipID{3});
    CHECK(other.hasValue());
    if (other) {
        CHECK(other.value().projectionOrder.front() == cameras::dji::kStream0);
    }
}

void testUnknownProductIsRejected() {
    panostitchkit::DjiVideoMetadata metadata = makeMetadata();
    metadata.product_schema = "wab530";
    // 不猜测未验证的机型。
    CHECK(!bridge::resolveProfile(metadata, ClipID{1}));
}

}  // namespace

int main() {
    testMissingCalibrationFails();
    testStreamOrderFollowsTheOldSlots();
    testOnlyValidCoefficientsAreCopied();
    testQuaternionOrderIsPreserved();
    testEndToEndProfileFromRealMetadataShape();
    testUnknownProductIsRejected();

    if (failures != 0) {
        std::cerr << failures << " bridge assertion(s) failed\n";
        return 1;
    }
    std::cout << "DJI OSV metadata bridge contracts passed\n";
    return 0;
}
