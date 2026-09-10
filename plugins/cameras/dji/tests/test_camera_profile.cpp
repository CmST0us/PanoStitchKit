// 机型语义只在这里转换一次。
//
// 旧主链有 24 处 `product_schema == "oq102" ? ... : ...`。这些用例钉住的是：
// 转换之后，机型差异只体现为 profile 输出的数据，下游拿到的是与机型无关的
// CameraRig 和一个明确的投影顺序。

#include <iostream>
#include <vector>

#include "pano/cameras/dji/camera_profile.hpp"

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
using namespace pano::cameras::dji;

LensCalibrationInput makeCalibration(double yawDegrees) {
    LensCalibrationInput calibration;
    calibration.principalPointX = 1920.0;
    calibration.principalPointY = 1920.0;
    calibration.focalLengthX = 1190.5;
    calibration.focalLengthY = 1190.5;
    // 出厂标定给出高阶项：等距鱼眼模型装不下，必须用 f-theta。
    calibration.radial = {0.012, -0.003, 0.0004, -5e-05, 6e-06,
                          -7e-07, 8e-08, -9e-09, 1e-09, -2e-10};
    calibration.tangential = {1e-04, -2e-04};
    calibration.xi = 0.81;
    calibration.imageWidth = 3840;
    calibration.imageHeight = 3840;
    calibration.cameraExtrinsic = Quaternion::fromAxisAngle(
        Vector3{0, 1, 0}, Radians::fromDegrees(yawDegrees));
    return calibration;
}

RigInput makeInput(std::string schema) {
    RigInput input;
    input.productSchema = std::move(schema);
    input.productName = "Osmo 360";
    input.stream0 = makeCalibration(0.0);
    input.stream1 = makeCalibration(180.0);
    input.readoutTime = 15000;
    input.readoutTimescale = 1000000;
    input.sensorDirection = 0;
    input.imuSamplingRate = 1000;
    input.sensorFrameRate = 50.0F;
    input.frameCount = 455;
    return input;
}

void testUnknownModelIsRejected() {
    // 不猜测未验证的机型。加一个 product_name 字符串不等于支持一个机型。
    CHECK(!parseProductModel("wab530", "Action"));
    CHECK(!parseProductModel("", ""));
    auto oq101 = parseProductModel("oq101", "Osmo 360");
    CHECK(oq101.hasValue());
    if (oq101) CHECK(oq101.value() == ProductModel::oq101);
    auto oq102 = parseProductModel("oq102", "Osmo 360 II");
    CHECK(oq102.hasValue());
    if (oq102) CHECK(oq102.value() == ProductModel::oq102);
}

void testProjectionOrderIsTheOnlyModelDifference() {
    auto oq101 = resolveProfile(makeInput("oq101"), ClipID{1});
    auto oq102 = resolveProfile(makeInput("oq102"), ClipID{1});
    CHECK(oq101.hasValue());
    CHECK(oq102.hasValue());
    if (!oq101 || !oq102) return;

    // 依据旧主链注释：10.1.0 在原生渲染边界交换两路，10.2.0 不交换。
    CHECK(oq102.value().projectionOrder ==
          std::vector<CameraID>({kStream0, kStream1}));
    CHECK(oq101.value().projectionOrder ==
          std::vector<CameraID>({kStream1, kStream0}));

    // 除顺序之外，两个机型产出的 rig 结构完全相同：CameraID 按 OSV 流序
    // 固定分配，与机型无关。下游因此不需要再问"这是不是 oq102"。
    CHECK(oq101.value().rig.cameraCount() == oq102.value().rig.cameraCount());
    const CameraDescriptor* a = oq101.value().rig.camera(kStream0);
    const CameraDescriptor* b = oq102.value().rig.camera(kStream0);
    CHECK(a != nullptr && b != nullptr);
    if (a != nullptr && b != nullptr) {
        CHECK(a->width == b->width && a->height == b->height);
        CHECK(a->cameraToRig.nearlyEquals(b->cameraToRig, 1e-12));
    }
}

void testRigIsUsableWithoutModelKnowledge() {
    auto profile = resolveProfile(makeInput("oq101"), ClipID{7});
    CHECK(profile.hasValue());
    if (!profile) return;
    const CameraRig& rig = profile.value().rig;

    // 相对外参由各路自身外参推导：两路相差 180°。
    auto between = rig.between(kStream0, kStream1);
    CHECK(between.hasValue());
    if (between) {
        CHECK(between.value()
                  .applyDirection(Vector3{1, 0, 0})
                  .nearlyEquals(Vector3{-1, 0, 0}, 1e-9));
    }
    // 按 ID 取，不按下标；未知 ID 返回 nullptr 而不是第 0 路。
    CHECK(rig.camera(kStream1) != nullptr);
    CHECK(rig.camera(CameraID{99}) == nullptr);
    CHECK(profile.value().calibrationFor(kStream1) != nullptr);
    CHECK(profile.value().calibrationFor(CameraID{99}) == nullptr);

    CHECK(profile.value().capture.clip == ClipID{7});
    CHECK(profile.value().capture.frameCount == 455);
    CHECK(profile.value().capture.hasCalibration);
}

void testReadoutSemantics() {
    RigInput input = makeInput("oq101");
    auto profile = resolveProfile(input, ClipID{1});
    CHECK(profile.hasValue());
    if (profile) {
        const CameraDescriptor* camera = profile.value().rig.camera(kStream0);
        CHECK(camera != nullptr);
        if (camera != nullptr) {
            CHECK(camera->readout == ReadoutDirection::topToBottom);
            CHECK(camera->readoutDuration.value() == 15000);
            // 读出时间在传感器时钟上，不能与呈现时间直接相减。
            CHECK(camera->readoutDuration.clock() == clocks::sensor);
        }
    }

    // 全部 8 个 proto 编码都要解对。这不是二值的正反标志：
    // 值 1 是 TOP_RIGHT，仍然从顶部开始按行扫描。
    const struct {
        std::int32_t code;
        ReadoutDirection expected;
    } kDirections[] = {
        {0, ReadoutDirection::topToBottom},   // TOP_LEFT
        {1, ReadoutDirection::topToBottom},   // TOP_RIGHT
        {2, ReadoutDirection::bottomToTop},   // BOTTOM_RIGHT
        {3, ReadoutDirection::bottomToTop},   // BOTTOM_LEFT
        {4, ReadoutDirection::leftToRight},   // LEFT_TOP
        {5, ReadoutDirection::rightToLeft},   // RIGHT_TOP
        {6, ReadoutDirection::rightToLeft},   // RIGHT_BOTTOM
        {7, ReadoutDirection::leftToRight},   // LEFT_BOTTOM
    };
    for (const auto& entry : kDirections) {
        RigInput directed = makeInput("oq101");
        directed.sensorDirection = entry.code;
        auto resolved = resolveProfile(directed, ClipID{1});
        CHECK(resolved.hasValue());
        if (resolved) {
            const CameraDescriptor* camera = resolved.value().rig.camera(kStream0);
            CHECK(camera != nullptr);
            if (camera != nullptr) CHECK(camera->readout == entry.expected);
        }
    }

    // 有读出时长但方向编码超出枚举范围：这是缺失数据，构造必须失败，
    // 而不是悄悄按"从上到下"处理。
    input.sensorDirection = 42;
    CHECK(!resolveProfile(input, ClipID{1}));

    // 完全没有读出时长时，方向未知也是合法的（全局快门）。
    input.readoutTime.reset();
    auto global = resolveProfile(input, ClipID{1});
    CHECK(global.hasValue());
}

void testImuIntervalIsRational() {
    RigInput input = makeInput("oq101");
    auto profile = resolveProfile(input, ClipID{1});
    CHECK(profile.hasValue());
    if (profile) {
        CHECK(profile.value().imuSampleInterval.has_value());
        if (profile.value().imuSampleInterval) {
            // 1000 Hz 的采样间隔精确等于 1/1000 秒，不是 0.001 的浮点近似。
            const MediaTime& interval = *profile.value().imuSampleInterval;
            CHECK(interval.value() == 1);
            CHECK(interval.timescale() == 1000);
            CHECK(interval.clock() == clocks::sensor);
        }
    }

    // 缺采样率时不臆造默认值。
    input.imuSamplingRate.reset();
    auto missing = resolveProfile(input, ClipID{1});
    CHECK(missing.hasValue());
    if (missing) CHECK(!missing.value().imuSampleInterval.has_value());
}

void testCalibrationMustMatchTheLensModel() {
    RigInput input = makeInput("oq101");
    // f-theta 最多 10 个径向系数。给 11 个说明模型对不上，截断会静默改变
    // 几何，因此必须失败。
    input.stream0.radial = std::vector<double>(11, 0.1);
    auto rejected = resolveProfile(input, ClipID{1});
    CHECK(!rejected);
    if (!rejected) CHECK(rejected.error().code() == ErrorCode::invalidFormat);

    // 缺图像尺寸同样是缺失而不是零。
    RigInput noSize = makeInput("oq101");
    noSize.stream1.imageWidth = 0;
    CHECK(!resolveProfile(noSize, ClipID{1}));
}

void testImuExtrinsicIsReportedHonestly() {
    RigInput input = makeInput("oq101");
    // 两路都没有启用相机-IMU 标定：如实报告"没有 IMU 标定"，
    // 而不是用单位四元数冒充一份外参。
    auto without = resolveProfile(input, ClipID{1});
    CHECK(without.hasValue());
    if (without) CHECK(!without.value().capture.hasImuSamples);

    input.stream0.cameraImuCalibrationEnabled = true;
    input.stream0.cameraImuExtrinsic =
        Quaternion::fromAxisAngle(Vector3{1, 0, 0}, Radians::fromDegrees(90));
    auto with = resolveProfile(input, ClipID{1});
    CHECK(with.hasValue());
    if (with) {
        CHECK(with.value().capture.hasImuSamples);
        CHECK(!with.value().rig.imuToRig().nearlyEquals(
            Transform<ImuFrame, RigFrame>::identity(), 1e-9));
    }
}

}  // namespace

int main() {
    testUnknownModelIsRejected();
    testProjectionOrderIsTheOnlyModelDifference();
    testRigIsUsableWithoutModelKnowledge();
    testReadoutSemantics();
    testImuIntervalIsRational();
    testCalibrationMustMatchTheLensModel();
    testImuExtrinsicIsReportedHonestly();

    if (failures != 0) {
        std::cerr << failures << " camera profile assertion(s) failed\n";
        return 1;
    }
    std::cout << "DJI camera profile contracts passed\n";
    return 0;
}
