// 坐标约定：变换带坐标系标签、接不上的复合编译不过、rig 与光学系的固定
// 翻转、像素中心 n+0.5、rig 由外参推导相对变换。

#include <iostream>
#include <type_traits>

#include "pano/contracts/camera.hpp"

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

// 检测 outer * inner 是否是合法表达式。
template <typename Outer, typename Inner, typename = void>
struct Composable : std::false_type {};
template <typename Outer, typename Inner>
struct Composable<Outer, Inner,
                  std::void_t<decltype(std::declval<Outer>() *
                                       std::declval<Inner>())>>
    : std::true_type {};

void testCompositionIsTypeChecked() {
    using CameraToRig = Transform<CameraOpticalFrame, RigFrame>;
    using RigToWorld = Transform<RigFrame, WorldFrame>;
    using ImuToRig = Transform<ImuFrame, RigFrame>;

    // 相机→rig 接 rig→世界：合法，结果是相机→世界。
    static_assert(Composable<RigToWorld, CameraToRig>::value);
    static_assert(
        std::is_same_v<decltype(std::declval<RigToWorld>() *
                                std::declval<CameraToRig>()),
                       Transform<CameraOpticalFrame, WorldFrame>>);

    // IMU→rig 接不到 rig→世界的左边：中间系对不上，编译期就该拒绝，
    // 而不是产生一个"看起来差不多"的变换。
    static_assert(!Composable<CameraToRig, RigToWorld>::value);
    static_assert(!Composable<ImuToRig, RigToWorld>::value);
}

void testInverseFlipsTheTypeDirection() {
    using CameraToRig = Transform<CameraOpticalFrame, RigFrame>;
    // 方向写在类型里，不靠命名约定。
    static_assert(std::is_same_v<decltype(std::declval<CameraToRig>().inverse()),
                                 Transform<RigFrame, CameraOpticalFrame>>);

    const Quaternion rotation =
        Quaternion::fromAxisAngle(Vector3{0.2, 0.9, 0.3}, Radians{0.4});
    const CameraToRig forward{rotation, Vector3{1.0, -2.0, 0.5}};
    const Vector3 point{3.0, 1.0, -1.0};
    const Vector3 roundTrip = forward.inverse().apply(forward.apply(point));
    CHECK(roundTrip.nearlyEquals(point, 1e-12));

    // 复合到单位变换。
    const auto identity = forward.inverse() * forward;
    CHECK(identity.nearlyEquals(
        Transform<CameraOpticalFrame, CameraOpticalFrame>::identity(), 1e-12));
}

void testRigAndOpticalConventionsDiffer() {
    const auto flip = rigToCameraOpticalConvention();
    // rig 的 +Y 是"上"，光学系的 +Y 是"下"：同一个方向在两个系里符号相反。
    CHECK(flip.applyDirection(Vector3{0, 1, 0})
              .nearlyEquals(Vector3{0, -1, 0}, 1e-12));
    // rig 的 +Z 向后，光学系的 +Z 向前。
    CHECK(flip.applyDirection(Vector3{0, 0, 1})
              .nearlyEquals(Vector3{0, 0, -1}, 1e-12));
    // X 不变。
    CHECK(flip.applyDirection(Vector3{1, 0, 0})
              .nearlyEquals(Vector3{1, 0, 0}, 1e-12));

    // 两次翻转回到原处：约定是对合的。
    const Vector3 v{0.3, -0.7, 0.6};
    CHECK(flip.inverse().applyDirection(flip.applyDirection(v))
              .nearlyEquals(v, 1e-12));
}

void testPixelCenterConvention() {
    // 像素 (0,0) 的中心在 (0.5, 0.5)，不是 (0,0)。差半个像素在 7680 宽
    // 的全景上就是接缝对不齐。
    CHECK(pixelCenter(0) == 0.5);
    CHECK(pixelCenter(1) == 1.5);
    CHECK(kPixelCenterOffset == 0.5);
}

CameraDescriptor makeCamera(CameraID id, Radians yaw) {
    CameraDescriptor camera;
    camera.id = id;
    camera.width = 3840;
    camera.height = 3840;
    camera.intrinsics.model = LensModel::fisheyeEquidistant;
    camera.intrinsics.focalLengthX = 1200.0;
    camera.intrinsics.focalLengthY = 1200.0;
    camera.intrinsics.principalPointX = 1920.0;
    camera.intrinsics.principalPointY = 1920.0;
    camera.intrinsics.imageCircleRadius = 1900.0;
    camera.cameraToRig = Transform<CameraOpticalFrame, RigFrame>{
        Quaternion::fromAxisAngle(Vector3{0, 1, 0}, yaw)};
    return camera;
}

void testRigDerivesRelativeExtrinsics() {
    auto rig = CameraRig::make(
        {makeCamera(CameraID{1}, Radians{0.0}),
         makeCamera(CameraID{2}, Radians::fromDegrees(180.0))},
        Transform<ImuFrame, RigFrame>::identity());
    CHECK(rig.hasValue());
    if (!rig) return;
    CHECK(rig.value().cameraCount() == 2);
    // 按 ID 取，不按下标。
    CHECK(rig.value().camera(CameraID{2}) != nullptr);
    CHECK(rig.value().camera(CameraID{9}) == nullptr);

    // 相对变换由两路各自的外参推导，而不是另存一份再期待两者一致。
    auto between = rig.value().between(CameraID{1}, CameraID{2});
    CHECK(between.hasValue());
    if (between) {
        // 两路相差 180°：绕 Y 轴半圈把 +X 送到 -X。
        CHECK(between.value()
                  .applyDirection(Vector3{1, 0, 0})
                  .nearlyEquals(Vector3{-1, 0, 0}, 1e-12));
    }
    CHECK(!rig.value().between(CameraID{1}, CameraID{9}));
}

void testRigRejectsDuplicateCameraIds() {
    // CameraID 是标签不是下标，重复即错误。
    auto duplicated = CameraRig::make(
        {makeCamera(CameraID{1}, Radians{0.0}),
         makeCamera(CameraID{1}, Radians{1.0})},
        Transform<ImuFrame, RigFrame>::identity());
    CHECK(!duplicated);
    if (!duplicated) {
        CHECK(duplicated.error().code() == ErrorCode::invalidArgument);
    }
    CHECK(!CameraRig::make({}, Transform<ImuFrame, RigFrame>::identity()));
}

void testRollingShutterNeedsADirection() {
    CameraDescriptor camera = makeCamera(CameraID{1}, Radians{0.0});
    CHECK(camera.valid());

    // 声明了非零读出时长却没给方向：这是缺失，不是"默认从上到下"。
    camera.readoutDuration =
        MediaTime::makeUnchecked(1000, 90000, clocks::sensor);
    CHECK(!camera.valid());

    camera.readout = ReadoutDirection::topToBottom;
    CHECK(camera.valid());
}

void testIntrinsicsMatchTheirModel() {
    CameraIntrinsics fisheye;
    fisheye.model = LensModel::fisheyeEquidistant;
    fisheye.focalLengthX = 1200.0;
    fisheye.focalLengthY = 1200.0;
    fisheye.radial = {0.1, 0.02, 0.0, 0.0};
    CHECK(fisheye.valid());

    // 系数数量由模型决定：等距鱼眼最多 4 个径向、无切向。
    CameraIntrinsics tooMany = fisheye;
    tooMany.radial = {0.1, 0.02, 0.0, 0.0, 0.001};
    CHECK(!tooMany.valid());
    CameraIntrinsics withTangential = fisheye;
    withTangential.tangential = {0.0, 0.0};
    CHECK(!withTangential.valid());

    // 针孔 Brown-Conrady 要 3 或 6 个径向加 2 个切向。
    CameraIntrinsics pinhole = fisheye;
    pinhole.model = LensModel::pinholeBrownConrady;
    CHECK(!pinhole.valid());
    pinhole.radial = {0.1, 0.02, 0.001};
    pinhole.tangential = {0.0, 0.0};
    CHECK(pinhole.valid());

    // OQ 出厂标定是 f-theta：最多 10 个径向 + 2 个切向，可带 xi 与 skew。
    CameraIntrinsics ftheta;
    ftheta.model = LensModel::fThetaPolynomial;
    ftheta.focalLengthX = 1190.5;
    ftheta.focalLengthY = 1190.5;
    ftheta.radial = {0.1, 0.02, 0.003, 0.0004, 0.00005,
                     0.000006, 0.0000007, 0.00000008, 0.000000009, 0.0000000001};
    ftheta.tangential = {0.001, -0.002};
    ftheta.xi = 0.8;
    ftheta.skew = 0.0;
    CHECK(ftheta.valid());
    CameraIntrinsics elevenRadial = ftheta;
    elevenRadial.radial.push_back(0.0);
    CHECK(!elevenRadial.valid());

    // xi 与 skew 只属于 f-theta 模型。带到别的模型上没有定义，
    // 静默忽略会让标定看起来被接受了。
    CameraIntrinsics fisheyeWithXi = fisheye;
    fisheyeWithXi.xi = 0.8;
    CHECK(!fisheyeWithXi.valid());

    CameraIntrinsics missingFocal = fisheye;
    missingFocal.focalLengthX = 0.0;
    CHECK(!missingFocal.valid());
}

}  // namespace

int main() {
    testCompositionIsTypeChecked();
    testInverseFlipsTheTypeDirection();
    testRigAndOpticalConventionsDiffer();
    testPixelCenterConvention();
    testRigDerivesRelativeExtrinsics();
    testRigRejectsDuplicateCameraIds();
    testRollingShutterNeedsADirection();
    testIntrinsicsMatchTheirModel();

    if (failures != 0) {
        std::cerr << failures << " geometry assertion(s) failed\n";
        return 1;
    }
    std::cout << "geometry and camera contracts passed\n";
    return 0;
}
