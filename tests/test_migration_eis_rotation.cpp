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
#include "pano/recipes/studio1211/eis_rotation.hpp"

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

    if (failures != 0) {
        std::cerr << failures << " migration mismatch(es)\n";
        return 1;
    }
    std::cout << "studio1211 EIS rotation is bit-identical to the legacy "
                 "implementation\n";
    return 0;
}
