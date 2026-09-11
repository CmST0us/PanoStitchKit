// 迁移等价性对照：ViewHold 的构造。
//
// 旧实现有五个入口，分别吃 DNG 元数据、视频元数据、视频元数据 + 切片时序……差别
// 全在"从哪儿把这几个值取出来"，真正的计算只有两行。迁过来的版本只收**已经取出来
// 的**值，容器解析留在调用方——所以这里对照的是那两行：`panoramaToImu` 的构造
// （含乘法顺序与 DJI 版归一化）与扫描方向的判定。
//
// 本文件在 P5 旧实现退出时一并删除。

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "panostitchkit/dng_metadata.hpp"
#include "panostitchkit/stitcher.hpp"

#include "pano/recipes/studio1211/panorama_remap.hpp"
#include "pano/recipes/studio1211/view_hold_builder.hpp"

namespace {

namespace recipe = pano::recipes::studio1211;

int failures = 0;
int reported = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        if (reported < 20) std::printf("  [FAIL] %s\n", what.c_str());
        ++reported;
        ++failures;
    }
}

bool sameBits(double a, double b) {
    std::uint64_t x = 0;
    std::uint64_t y = 0;
    std::memcpy(&x, &a, sizeof(x));
    std::memcpy(&y, &b, sizeof(y));
    return x == y;
}

bool sameQuaternion(const panostitchkit::Quaternion& a,
                    const pano::Quaternion& b) {
    return sameBits(a.x, b.x) && sameBits(a.y, b.y) && sameBits(a.z, b.z) &&
           sameBits(a.w, b.w);
}

pano::Quaternion normalize(double x, double y, double z, double w) {
    const double length = std::sqrt(x * x + y * y + z * z + w * w);
    return pano::Quaternion{x / length, y / length, z / length, w / length};
}

}  // namespace

int main() {
    std::printf("ViewHold 构造的迁移对照\n");

    // 欧拉角要扫到会换分支的区域：quaternionFromRotationMatrix 按迹与三个对角元
    // 的大小挑四条分支，只测小角度的话永远走第一条。
    struct Angles {
        double pitch;
        double yaw;
        double roll;
    };
    const Angles angleCases[] = {
        {0.0, 0.0, 0.0},       {1.25, -0.75, 0.4},   {180.0, 0.0, 0.0},
        {0.0, 180.0, 0.0},     {0.0, 0.0, 180.0},    {179.9, 0.05, -0.05},
        {90.0, 90.0, 90.0},    {-120.0, 47.0, -33.0}, {180.0, 180.0, 180.0},
        {37.5, -162.25, 88.75},
    };
    const pano::Quaternion extrinsics[] = {
        normalize(0.0, 0.0, 0.0, 1.0),
        normalize(0.01, -0.02, 0.005, 0.9997),
        normalize(0.5, 0.5, 0.5, 0.5),
        normalize(-0.7071, 0.0, 0.0, 0.7071),
    };

    std::size_t compared = 0;
    std::size_t distinctBranches = 0;
    bool sawReverseScan = false;
    bool sawForwardScan = false;
    for (const Angles& angles : angleCases) {
        for (const pano::Quaternion& extrinsic : extrinsics) {
            for (int direction : {-1, 0, 1}) {
                panostitchkit::FactoryLensCalibration legacyMaster;
                recipe::LensCalibration master;
                legacyMaster.pitch = angles.pitch;
                legacyMaster.yaw = angles.yaw;
                legacyMaster.roll = angles.roll;
                legacyMaster.camera_imu_extrinsic = {extrinsic.x, extrinsic.y,
                                                     extrinsic.z, extrinsic.w};
                master.pitch = angles.pitch;
                master.yaw = angles.yaw;
                master.roll = angles.roll;
                master.cameraImuExtrinsic = extrinsic;

                // 旧实现把 panorama_to_imu 的构造埋在五个入口里；这里用视频那条
                // 公开的 djiVideoPanoramaToImu 当对照——它算的正是同一个量。
                panostitchkit::DjiVideoMetadata metadata;
                panostitchkit::PanoramaCalibration calibration;
                calibration.master = legacyMaster;
                calibration.slave = legacyMaster;
                metadata.calibration = calibration;
                metadata.sensor_direction = direction;

                auto want = panostitchkit::djiVideoPanoramaToImu(metadata);
                auto got = recipe::panoramaToImuFromCalibration(master);
                ++compared;
                check(want.ok() == got.operator bool(),
                      "panoramaToImu 成败判断一致");
                if (!want.ok() || !got) continue;
                check(sameQuaternion(want.value(), got.value()),
                      "panoramaToImu 逐位相同 pitch=" +
                          std::to_string(angles.pitch) + " yaw=" +
                          std::to_string(angles.yaw));

                // 完整的 ViewHold：姿态样本随便给几条，重点在 reverseScan 与
                // panoramaToImu 是否原样带出。
                std::vector<pano::Quaternion> attitudes;
                std::vector<panostitchkit::Quaternion> legacyAttitudes;
                for (int index = 0; index < 8; ++index) {
                    const pano::Quaternion sample = normalize(
                        0.01 * index, 0.02 * index - 0.05, 0.003 * index, 0.99);
                    attitudes.push_back(sample);
                    legacyAttitudes.push_back(
                        {sample.x, sample.y, sample.z, sample.w});
                }
                const pano::Quaternion reference =
                    normalize(0.02, -0.01, 0.04, 0.998);

                panostitchkit::VideoImuFrame frame;
                panostitchkit::TimedVideoAttitude timed;
                timed.imu_to_world = legacyAttitudes;
                frame.attitude_after_fusion = timed;

                auto legacyHold = panostitchkit::makeVideoViewHold(
                    metadata, frame, calibration,
                    {reference.x, reference.y, reference.z, reference.w});
                auto hold = recipe::buildViewHold(master, attitudes, reference,
                                                  direction);
                check(legacyHold.ok() == hold.operator bool(),
                      "buildViewHold 成败判断一致");
                if (legacyHold.ok() && hold) {
                    check(legacyHold.value().reverse_scan ==
                              hold.value().reverseScan,
                          "扫描方向一致 direction=" + std::to_string(direction));
                    check(sameQuaternion(legacyHold.value().panorama_to_imu,
                                         hold.value().panoramaToImu),
                          "ViewHold 里的 panoramaToImu 逐位相同");
                    check(sameQuaternion(legacyHold.value().reference_imu_to_world,
                                         hold.value().referenceImuToWorld),
                          "参考姿态归一化后逐位相同");
                    check(legacyHold.value().current_imu_to_world.size() ==
                              hold.value().currentImuToWorld.size(),
                          "姿态样本数一致");
                    if (hold.value().reverseScan) sawReverseScan = true;
                    else sawForwardScan = true;
                }
            }
        }
    }
    check(compared >= 100U, "扫了足够多的组合");
    check(sawReverseScan && sawForwardScan, "两个扫描方向都出现过");

    // 非空性：四条分支都要走到，否则只测了迹为正的那条。
    {
        std::size_t largestX = 0;
        std::size_t largestY = 0;
        std::size_t largestZ = 0;
        std::size_t positiveTrace = 0;
        for (const Angles& angles : angleCases) {
            const pano::Matrix3 rotation = pano::recipes::studio1211::
                djiExtrinsicRotation(angles.pitch, angles.yaw, angles.roll);
            const double trace =
                rotation.rows[0][0] + rotation.rows[1][1] + rotation.rows[2][2];
            if (trace > 0.0) {
                ++positiveTrace;
            } else if (rotation.rows[0][0] > rotation.rows[1][1] &&
                       rotation.rows[0][0] > rotation.rows[2][2]) {
                ++largestX;
            } else if (rotation.rows[1][1] > rotation.rows[2][2]) {
                ++largestY;
            } else {
                ++largestZ;
            }
        }
        distinctBranches = (positiveTrace > 0 ? 1U : 0U) +
                           (largestX > 0 ? 1U : 0U) + (largestY > 0 ? 1U : 0U) +
                           (largestZ > 0 ? 1U : 0U);
        std::printf("    矩阵→四元数的四条分支命中 %zu 条\n", distinctBranches);
        check(distinctBranches == 4U,
              "矩阵→四元数的四条分支都被欧拉角覆盖到");
    }

    // ---- 切片版：只差 sampleLayout ----
    {
        panostitchkit::FactoryLensCalibration legacyMaster;
        recipe::LensCalibration master;
        legacyMaster.pitch = 1.25;
        legacyMaster.yaw = -0.75;
        legacyMaster.roll = 0.4;
        legacyMaster.camera_imu_extrinsic = {0.01, -0.02, 0.005, 0.9997};
        master.pitch = 1.25;
        master.yaw = -0.75;
        master.roll = 0.4;
        master.cameraImuExtrinsic = normalize(0.01, -0.02, 0.005, 0.9997);
        std::vector<pano::Quaternion> attitudes;
        for (int index = 0; index < 6; ++index) {
            attitudes.push_back(normalize(0.01 * index, 0.0, 0.0, 0.999));
        }
        const pano::Quaternion reference = normalize(0.0, 0.0, 0.0, 1.0);
        auto rows = recipe::buildViewHold(master, attitudes, reference, 1);
        auto slices = recipe::buildSliceViewHold(master, attitudes, reference, 1);
        check(rows && slices, "两种布局都建起来了");
        if (rows && slices) {
            check(rows.value().sampleLayout ==
                      recipe::ViewHoldSampleLayout::normalizedEndpoints,
                  "逐行版用归一化端点");
            check(slices.value().sampleLayout ==
                      recipe::ViewHoldSampleLayout::sliceCenters,
                  "切片版用切片中心");
            check(sameQuaternion(
                      {rows.value().panoramaToImu.x, rows.value().panoramaToImu.y,
                       rows.value().panoramaToImu.z, rows.value().panoramaToImu.w},
                      slices.value().panoramaToImu),
                  "两种布局的 panoramaToImu 相同");
            // 布局不同必须真的改变采样结果，否则这个区分是摆设。
            auto rowsMap = recipe::buildViewHoldMap(64, 32, rows.value());
            auto sliceMap = recipe::buildViewHoldMap(64, 32, slices.value());
            check(rowsMap && sliceMap, "两张采样表都建起来了");
            if (rowsMap && sliceMap) {
                bool differs = false;
                for (std::size_t index = 0;
                     index < rowsMap.value().sourceCoordinates.size(); ++index) {
                    if (rowsMap.value().sourceCoordinates[index].y !=
                        sliceMap.value().sourceCoordinates[index].y) {
                        differs = true;
                        break;
                    }
                }
                check(differs, "两种布局给出不同的采样表");
            }
        }
    }

    // ---- 拒绝路径 ----
    {
        recipe::LensCalibration broken;
        broken.cameraImuExtrinsic =
            pano::Quaternion{std::nan(""), 0.0, 0.0, 1.0};
        check(!recipe::panoramaToImuFromCalibration(broken),
              "外参含 NaN 被拒绝");
        recipe::LensCalibration master;
        master.cameraImuExtrinsic = normalize(0.0, 0.0, 0.0, 1.0);
        master.pitch = std::nan("");
        check(!recipe::panoramaToImuFromCalibration(master), "欧拉角含 NaN 被拒绝");
        master.pitch = 0.0;
        check(!recipe::buildViewHold(master, {}, normalize(0, 0, 0, 1), 0),
              "没有姿态样本被拒绝");
        std::vector<pano::Quaternion> withNan{
            pano::Quaternion{0.0, 0.0, std::nan(""), 1.0}};
        check(!recipe::buildViewHold(master, withNan, normalize(0, 0, 0, 1), 0),
              "姿态含 NaN 被拒绝");
        check(!recipe::buildViewHoldFromPanoramaToImu(
                  pano::Quaternion{std::nan(""), 0.0, 0.0, 1.0},
                  {normalize(0, 0, 0, 1)}, normalize(0, 0, 0, 1), 0),
              "直接给的 panoramaToImu 含 NaN 被拒绝");
    }

    if (failures == 0) {
        std::printf("    %zu 组逐位相同\n\n全部一致\n", compared);
        return 0;
    }
    std::printf("\n%d 处不一致\n", failures);
    return 1;
}
