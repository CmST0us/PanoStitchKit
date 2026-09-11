// 迁移等价性：studio1211 配方的 EIS 姿态矩阵运算与旧的 djiEis* 逐位相同。
//
// 增稳的输出是每一帧的全景朝向。这里的最低位差异不会让某一帧明显出错，
// 而是在长序列上累积成缓慢漂移——正因为单帧看不出来，所以必须逐位对照。
//
// 特别关注零的符号：`fma(-a,b,-c)` 与 `-fma(a,b,c)` 在结果为零时符号可能
// 不同，而符号会随后进入 atan2。因此比较的是 double 位型，-0.0 与 +0.0 视为
// 不同。
//
// 本文件在 P5 旧实现退出时一并删除。

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <array>
#include <limits>
#include <random>
#include <vector>

#include "panostitchkit/eis_rotation.hpp"
#include "panostitchkit/dng_metadata.hpp"

#include "pano/recipes/studio1211/eis_rotation.hpp"
#include "pano/recipes/studio1211/pano_mesh.hpp"

namespace {

int failures = 0;
int reported = 0;

bool sameBits(double a, double b) {
    std::uint64_t left = 0;
    std::uint64_t right = 0;
    std::memcpy(&left, &a, sizeof(left));
    std::memcpy(&right, &b, sizeof(right));
    return left == right;
}

void note(const char* what) {
    if (++reported <= 10) std::cerr << what << " mismatch\n";
    ++failures;
}

unsigned sFineTuningCases = 0;
unsigned sIdenticalAcrossProducts = 0;
unsigned sFineTuningSucceeded = 0;

bool sameMatrix(const panostitchkit::DjiEisRotation3d& legacy,
                const pano::recipes::studio1211::EisRotation3d& migrated) {
    for (std::size_t index = 0; index < 9; ++index) {
        if (!sameBits(legacy.values[index], migrated.values[index])) {
            return false;
        }
    }
    return true;
}

panostitchkit::DjiEisRotation3d toLegacy(
    const std::array<double, 9>& values) {
    panostitchkit::DjiEisRotation3d matrix;
    matrix.values = values;
    return matrix;
}

pano::recipes::studio1211::EisRotation3d toMigrated(
    const std::array<double, 9>& values) {
    pano::recipes::studio1211::EisRotation3d matrix;
    matrix.values = values;
    return matrix;
}

std::array<double, 9> randomMatrix(std::mt19937_64& generator) {
    std::uniform_real_distribution<double> value(-2.0, 2.0);
    std::array<double, 9> values{};
    for (double& entry : values) entry = value(generator);
    return values;
}

panostitchkit::Quaternion toLegacyQuaternion(const pano::Quaternion& q) {
    return panostitchkit::Quaternion{q.x, q.y, q.z, q.w};
}


// —— 三个工厂微调入口 ——
//
// 它们已经迁走很久，但一直**没有对照**：清单把它们记成"待迁"，于是没人去补
// 用例。两个机型的判据读的是不同字段（10.2.0 读相机-IMU 的布尔位，10.1.0 读
// 两颗镜头的标定温度是否 >=1），所以随机标定必须让这两个条件都取到两种取值，
// 否则只覆盖了其中一条分支。

bool sameQuaternion(const panostitchkit::Quaternion& legacy,
                    const pano::Quaternion& migrated) {
    return sameBits(legacy.w, migrated.w) && sameBits(legacy.x, migrated.x) &&
           sameBits(legacy.y, migrated.y) && sameBits(legacy.z, migrated.z);
}

bool sameFineTuning(
    const panostitchkit::DjiEisFineTuningParameters& legacy,
    const pano::recipes::studio1211::EisFineTuningParameters& migrated) {
    return sameMatrix(legacy.rotation_0090, migrated.rotation0090) &&
           sameMatrix(legacy.rotation_0120, migrated.rotation0120) &&
           sameMatrix(legacy.rotation_0760, migrated.rotation0760) &&
           sameMatrix(legacy.rotation_07a8, migrated.rotation07a8) &&
           sameQuaternion(legacy.quaternion_0810, migrated.quaternion0810) &&
           sameQuaternion(legacy.quaternion_0850, migrated.quaternion0850);
}

// 同一组取值填进两种标定结构。逐字段抄，靠随机取值让漏掉的字段暴露出来。
void fillCalibration(std::mt19937_64& generator,
                     panostitchkit::FactoryLensCalibration& legacy,
                     pano::recipes::studio1211::LensCalibration& migrated,
                     bool imuEnabled, std::int16_t temperature) {
    std::uniform_real_distribution<double> value(-2.0, 2.0);
    // fx/fy 必须是正的有限值，否则两边都会在"需要有效工厂内外参"这一步失败——
    // 第一版没填它们，16 组**全部两边失败**，"一致"完全是平凡的。计数守住了
    // 这一点：现在 OQ101 成功组数为零直接算失败。
    std::uniform_real_distribution<double> focal(800.0, 1600.0);
    const double fx = focal(generator), fy = focal(generator);
    legacy.fx = migrated.fx = fx;
    legacy.fy = migrated.fy = fy;
    const double yaw = value(generator), pitch = value(generator),
                 roll = value(generator);
    legacy.yaw = migrated.yaw = yaw;
    legacy.pitch = migrated.pitch = pitch;
    legacy.roll = migrated.roll = roll;
    legacy.calibration_temperature = temperature;
    migrated.calibrationTemperature = temperature;
    legacy.camera_imu_calibration_enabled = imuEnabled;
    migrated.cameraImuCalibrationEnabled = imuEnabled;
    const double w = value(generator), x = value(generator),
                 y = value(generator), z = value(generator);
    legacy.camera_imu_extrinsic = {w, x, y, z};
    migrated.cameraImuExtrinsic = {w, x, y, z};
}

void compareFineTuning(std::mt19937_64& generator) {
    for (bool masterImu : {false, true}) {
        for (bool slaveImu : {false, true}) {
            // 温度分别取 <1 与 >=1：10.1.0 的判据读的正是这个。
            for (std::int16_t masterTemperature : {std::int16_t{0},
                                                   std::int16_t{25}}) {
                for (std::int16_t slaveTemperature : {std::int16_t{0},
                                                      std::int16_t{31}}) {
                    panostitchkit::PanoramaCalibration legacy;
                    pano::recipes::studio1211::DualLensCalibration migrated;
                    fillCalibration(generator, legacy.master, migrated.master,
                                    masterImu, masterTemperature);
                    fillCalibration(generator, legacy.slave, migrated.slave,
                                    slaveImu, slaveTemperature);

                    auto legacy101 =
                        panostitchkit::makeDjiOq101EisFineTuning(legacy);
                    auto migrated101 =
                        pano::recipes::studio1211::makeOq101EisFineTuning(
                            migrated);
                    if (legacy101.ok() != migrated101.operator bool()) {
                        note("oq101 fine tuning ok");
                    } else if (legacy101.ok() &&
                               !sameFineTuning(legacy101.value(),
                                               migrated101.value())) {
                        note("oq101 fine tuning");
                    }
                    if (legacy101.ok()) ++sFineTuningSucceeded;

                    auto legacy102 =
                        panostitchkit::makeDjiOq102EisFineTuning(legacy);
                    auto migrated102 =
                        pano::recipes::studio1211::makeOq102EisFineTuning(
                            migrated);
                    if (legacy102.ok() != migrated102.operator bool()) {
                        note("oq102 fine tuning ok");
                    } else if (legacy102.ok() &&
                               !sameFineTuning(legacy102.value(),
                                               migrated102.value())) {
                        note("oq102 fine tuning");
                    }

                    // 两个机型在同一份标定上通常给出**不同**结果——若永远相同，
                    // 说明那条「读不同字段」的差别没有被这组输入触发。
                    if (legacy101.ok() && legacy102.ok() &&
                        sameFineTuning(legacy101.value(), migrated102.value())) {
                        ++sIdenticalAcrossProducts;
                    }
                    ++sFineTuningCases;
                }
            }
        }
    }
}

}  // namespace

int main() {
    std::mt19937_64 generator{0x4549535fULL};
    std::uniform_real_distribution<double> unit(-1.0, 1.0);
    std::uniform_real_distribution<double> angle(-4.0, 4.0);

    // 矩阵乘法与求逆：随机矩阵，含奇异与含零的矩阵。
    for (int round = 0; round < 4000; ++round) {
        const auto a = randomMatrix(generator);
        const auto b = randomMatrix(generator);
        if (!sameMatrix(panostitchkit::multiplyDjiEisRotations(toLegacy(a),
                                                               toLegacy(b)),
                        pano::recipes::studio1211::multiplyEisRotations(
                            toMigrated(a), toMigrated(b)))) {
            note("multiplyEisRotations");
        }
        const auto legacyInverse =
            panostitchkit::invertDjiEisRotation(toLegacy(a));
        const auto migratedInverse =
            pano::recipes::studio1211::invertEisRotation(toMigrated(a));
        if (legacyInverse.ok() != migratedInverse.hasValue()) {
            note("invertEisRotation success/failure");
        } else if (legacyInverse.ok() &&
                   !sameMatrix(legacyInverse.value(), migratedInverse.value())) {
            note("invertEisRotation value");
        }
    }
    // 奇异矩阵与含非有限值的矩阵：两边必须同样拒绝。
    for (const std::array<double, 9>& singular :
         {std::array<double, 9>{0, 0, 0, 0, 0, 0, 0, 0, 0},
          std::array<double, 9>{1, 2, 3, 2, 4, 6, 3, 6, 9},
          std::array<double, 9>{std::numeric_limits<double>::quiet_NaN(), 0, 0,
                                0, 1, 0, 0, 0, 1},
          std::array<double, 9>{std::numeric_limits<double>::infinity(), 0, 0,
                                0, 1, 0, 0, 0, 1}}) {
        const auto legacy = panostitchkit::invertDjiEisRotation(
            toLegacy(singular));
        const auto migrated = pano::recipes::studio1211::invertEisRotation(
            toMigrated(singular));
        if (legacy.ok() != migrated.hasValue()) note("invert degenerate");
    }

    // 四元数转矩阵：随机四元数（不归一化，参考实现也不归一化）与特殊值。
    for (int round = 0; round < 4000; ++round) {
        const pano::Quaternion q{unit(generator), unit(generator),
                                 unit(generator), unit(generator)};
        if (!sameMatrix(panostitchkit::djiEisQuaternionToRotation3d(
                            toLegacyQuaternion(q)),
                        pano::recipes::studio1211::quaternionToEisRotation3d(q))) {
            note("quaternionToEisRotation3d");
        }
    }
    for (const pano::Quaternion& q :
         {pano::Quaternion{0, 0, 0, 1}, pano::Quaternion{0, 0, 0, 0},
          pano::Quaternion{-0.0, -0.0, -0.0, 1.0}}) {
        if (!sameMatrix(panostitchkit::djiEisQuaternionToRotation3d(
                            toLegacyQuaternion(q)),
                        pano::recipes::studio1211::quaternionToEisRotation3d(q))) {
            note("quaternionToEisRotation3d special");
        }
    }

    // 三轴旋转：覆盖零角、直角与随机角。
    const double angles[] = {0.0, -0.0, 1.5707963267948966,
                             -1.5707963267948966, 3.141592653589793};
    for (double pitch : angles) {
        for (double yaw : angles) {
            for (double roll : angles) {
                if (!sameMatrix(panostitchkit::djiEisThreeAxisRotation(
                                    pitch, yaw, roll),
                                pano::recipes::studio1211::threeAxisEisRotation(
                                    pitch, yaw, roll))) {
                    note("threeAxisEisRotation");
                }
            }
        }
    }
    for (int round = 0; round < 2000; ++round) {
        const double pitch = angle(generator);
        const double yaw = angle(generator);
        const double roll = angle(generator);
        if (!sameMatrix(
                panostitchkit::djiEisThreeAxisRotation(pitch, yaw, roll),
                pano::recipes::studio1211::threeAxisEisRotation(pitch, yaw,
                                                                roll))) {
            note("threeAxisEisRotation random");
        }
    }

    // 缺省方向：两根参考轴长度接近时的选择分支尤其敏感。
    for (int round = 0; round < 2000; ++round) {
        std::vector<pano::Quaternion> attitudes;
        const std::size_t count = 1 + (generator() % 4);
        for (std::size_t index = 0; index < count; ++index) {
            attitudes.push_back({unit(generator), unit(generator),
                                 unit(generator), unit(generator)});
        }
        std::vector<panostitchkit::Quaternion> legacyAttitudes;
        for (const auto& q : attitudes) {
            legacyAttitudes.push_back(toLegacyQuaternion(q));
        }
        for (bool product : {false, true}) {
            const auto legacy = panostitchkit::buildDjiEisDefaultDirection(
                legacyAttitudes, product);
            const auto migrated =
                pano::recipes::studio1211::buildEisDefaultDirection(attitudes,
                                                                    product);
            if (legacy.ok() != migrated.hasValue()) {
                note("buildEisDefaultDirection success/failure");
            } else if (legacy.ok() &&
                       !sameMatrix(legacy.value(), migrated.value())) {
                note("buildEisDefaultDirection value");
            }
        }
    }
    // 空姿态组两边同样拒绝。
    if (panostitchkit::buildDjiEisDefaultDirection({}, false).ok() !=
        pano::recipes::studio1211::buildEisDefaultDirection({}, false)
            .hasValue()) {
        note("buildEisDefaultDirection empty");
    }

    // 微调与合成：用随机但可逆的校准参数。
    for (int round = 0; round < 1000; ++round) {
        panostitchkit::DjiEisFineTuningParameters legacyParameters;
        pano::recipes::studio1211::EisFineTuningParameters migratedParameters;
        const auto r0 = randomMatrix(generator);
        const auto r1 = randomMatrix(generator);
        legacyParameters.rotation_0090 = toLegacy(r0);
        legacyParameters.rotation_0120 = toLegacy(r1);
        legacyParameters.rotation_0760.values = {{0, 1, 0, 0, 0, 1, 1, 0, 0}};
        legacyParameters.rotation_07a8.values = {{0, 0, 1, 1, 0, 0, 0, 1, 0}};
        migratedParameters.rotation0090 = toMigrated(r0);
        migratedParameters.rotation0120 = toMigrated(r1);
        migratedParameters.rotation0760.values = {{0, 1, 0, 0, 0, 1, 1, 0, 0}};
        migratedParameters.rotation07a8.values = {{0, 0, 1, 1, 0, 0, 0, 1, 0}};
        const pano::Quaternion q0{unit(generator), unit(generator),
                                  unit(generator), unit(generator)};
        const pano::Quaternion q1{unit(generator), unit(generator),
                                  unit(generator), unit(generator)};
        legacyParameters.quaternion_0810 = toLegacyQuaternion(q0);
        legacyParameters.quaternion_0850 = toLegacyQuaternion(q1);
        migratedParameters.quaternion0810 = q0;
        migratedParameters.quaternion0850 = q1;

        const auto input = randomMatrix(generator);
        const auto legacyTuned = panostitchkit::fineTuneDjiEisRotation(
            toLegacy(input), legacyParameters);
        const auto migratedTuned =
            pano::recipes::studio1211::fineTuneEisRotation(toMigrated(input),
                                                           migratedParameters);
        if (legacyTuned.ok() != migratedTuned.hasValue()) {
            note("fineTuneEisRotation success/failure");
        } else if (legacyTuned.ok() &&
                   !sameMatrix(legacyTuned.value(), migratedTuned.value())) {
            note("fineTuneEisRotation value");
        }

        const pano::Quaternion sampled{unit(generator), unit(generator),
                                       unit(generator), unit(generator)};
        const auto legacyComposed =
            panostitchkit::composeDjiEisAndHorizontalRotation(
                toLegacyQuaternion(sampled), legacyParameters);
        const auto migratedComposed =
            pano::recipes::studio1211::composeEisAndHorizontalRotation(
                sampled, migratedParameters);
        if (legacyComposed.ok() != migratedComposed.hasValue()) {
            note("composeEisAndHorizontalRotation success/failure");
        } else if (legacyComposed.ok() &&
                   !sameMatrix(legacyComposed.value(),
                               migratedComposed.value())) {
            note("composeEisAndHorizontalRotation value");
        }
    }

    {
        std::mt19937_64 tuning{0x46494E45U};  // "FINE"
        compareFineTuning(tuning);
    }
    std::cerr << "工厂微调对照 " << sFineTuningCases << " 组，其中两个机型结果"
                 "相同的有 " << sIdenticalAcrossProducts << " 组\n";
    if (sFineTuningCases == 0) {
        std::cerr << "工厂微调一组都没跑——比较是平凡的\n";
        ++failures;
    }
    std::cerr << "其中 OQ101 成功的有 " << sFineTuningSucceeded << " 组\n";
    if (sFineTuningSucceeded == 0) {
        std::cerr << "工厂微调一组都没成功——比较的全是「两边都失败」\n";
        ++failures;
    }
    if (sIdenticalAcrossProducts == sFineTuningCases) {
        std::cerr << "两个机型在所有输入上结果都相同——那条「读不同字段」的差别"
                     "没有被触发\n";
        ++failures;
    }

    if (failures != 0) {
        std::cerr << failures << " migration mismatch(es)\n";
        return 1;
    }
    std::cout << "studio1211 EIS rotation is bit-identical to the legacy "
                 "implementation\n";
    return 0;
}
