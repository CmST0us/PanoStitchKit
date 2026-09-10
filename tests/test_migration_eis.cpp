// 迁移等价性：EIS 的四元数运算、逐切片旋转表与方向锁定与旧的 eis.cpp
// 逐位相同。
//
// 这些量决定增稳后每一行看到的世界姿态。四元数乘法的参数顺序、squad 的
// 控制点构造、方向锁定的跨帧滤波——任何一处偏差都会让画面缓慢漂移，而
// 单帧看起来完全正常。所以这里比较 double 位型并连续跑多帧。
//
// 本文件在 P5 旧实现退出时一并删除。

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

#include "panostitchkit/dng_metadata.hpp"
#include "panostitchkit/eis.hpp"
#include "panostitchkit/eis_rotation.hpp"
#include "pano/recipes/studio1211/eis.hpp"

namespace {

int failures = 0;
int comparisons = 0;

void note(const char* what) {
    std::cerr << what << " mismatch\n";
    ++failures;
}

namespace recipe = pano::recipes::studio1211;

bool sameBits(double a, double b) {
    std::uint64_t left = 0;
    std::uint64_t right = 0;
    std::memcpy(&left, &a, sizeof(left));
    std::memcpy(&right, &b, sizeof(right));
    return left == right;
}
bool sameBits(float a, float b) {
    std::uint32_t left = 0;
    std::uint32_t right = 0;
    std::memcpy(&left, &a, sizeof(left));
    std::memcpy(&right, &b, sizeof(right));
    return left == right;
}

bool sameQuaternion(const panostitchkit::Quaternion& a,
                    const pano::Quaternion& b) {
    return sameBits(a.x, b.x) && sameBits(a.y, b.y) && sameBits(a.z, b.z) &&
           sameBits(a.w, b.w);
}

bool sameMatrix(const panostitchkit::DjiEisMatrix4& a,
                const recipe::EisMatrix4& b) {
    for (std::size_t index = 0; index < 16; ++index) {
        if (!sameBits(a.values[index], b.values[index])) return false;
    }
    return true;
}

std::vector<panostitchkit::Quaternion> makeAttitudes(std::mt19937& random,
                                                     std::size_t count) {
    std::vector<panostitchkit::Quaternion> out;
    std::uniform_real_distribution<double> value(-1.0, 1.0);
    for (std::size_t index = 0; index < count; ++index) {
        panostitchkit::Quaternion q{value(random), value(random),
                                    value(random), value(random)};
        const double length = std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z +
                                        q.w * q.w);
        if (length < 1.0e-6) {
            q = {0.0, 0.0, 0.0, 1.0};
        } else {
            q = {q.x / length, q.y / length, q.z / length, q.w / length};
        }
        out.push_back(q);
    }
    return out;
}

std::vector<pano::Quaternion> toMigrated(
    const std::vector<panostitchkit::Quaternion>& input) {
    std::vector<pano::Quaternion> out;
    out.reserve(input.size());
    for (const auto& q : input) out.push_back(pano::Quaternion{q.x, q.y, q.z, q.w});
    return out;
}

void compareQuaternionOps(std::mt19937& random) {
    const auto values = makeAttitudes(random, 200);
    const auto migrated = toMigrated(values);
    for (std::size_t index = 0; index + 1 < values.size(); ++index) {
        if (!sameQuaternion(
                panostitchkit::djiEisQuaternionMultiply(values[index],
                                                        values[index + 1]),
                recipe::eisQuaternionMultiply(migrated[index],
                                              migrated[index + 1])) ||
            !sameQuaternion(
                panostitchkit::djiEisQuaternionInverse(values[index]),
                recipe::eisQuaternionInverse(migrated[index])) ||
            !sameQuaternion(
                panostitchkit::djiEisCameraToGimbal(values[index]),
                recipe::eisCameraToGimbal(migrated[index])) ||
            !sameQuaternion(
                panostitchkit::djiEisGimbalToCamera(values[index]),
                recipe::eisGimbalToCamera(migrated[index]))) {
            note("quaternion ops");
            return;
        }
        if (!sameMatrix(
                panostitchkit::djiEisQuaternionToMatrix(values[index]),
                recipe::eisQuaternionToMatrix(migrated[index]))) {
            note("quaternionToMatrix");
            return;
        }
    }
    ++comparisons;
}

panostitchkit::FactoryLensCalibration makeLegacyLens(double seed) {
    panostitchkit::FactoryLensCalibration lens;
    lens.fx = 1200.0 + seed;
    lens.fy = 1201.5 + seed;
    lens.pitch = 0.5 + seed;
    lens.yaw = -1.25 + seed;
    lens.roll = 0.125 + seed;
    lens.calibration_temperature = static_cast<std::int16_t>(40 + seed);
    lens.camera_imu_calibration_enabled = true;
    lens.camera_imu_extrinsic = {0.1, 0.2, 0.3, 0.9};
    return lens;
}

recipe::LensCalibration toRecipeLens(
    const panostitchkit::FactoryLensCalibration& lens) {
    recipe::LensCalibration out;
    out.fx = lens.fx;
    out.fy = lens.fy;
    out.pitch = lens.pitch;
    out.yaw = lens.yaw;
    out.roll = lens.roll;
    out.calibrationTemperature = lens.calibration_temperature;
    out.cameraImuCalibrationEnabled = lens.camera_imu_calibration_enabled;
    out.cameraImuExtrinsic = {lens.camera_imu_extrinsic.x,
                              lens.camera_imu_extrinsic.y,
                              lens.camera_imu_extrinsic.z,
                              lens.camera_imu_extrinsic.w};
    return out;
}

// 10.1.0 与 10.2.0 的判据读的是不同字段，所以两个机型 × 温度/布尔的
// 四种组合都要覆盖。
void compareFineTuning() {
    for (bool oq102 : {false, true}) {
        for (bool enabled : {false, true}) {
            for (std::int16_t temperature : {std::int16_t{0},
                                             std::int16_t{40}}) {
                auto masterLens = makeLegacyLens(0.0);
                auto slaveLens = makeLegacyLens(1.0);
                for (auto* lens : {&masterLens, &slaveLens}) {
                    lens->camera_imu_calibration_enabled = enabled;
                    lens->calibration_temperature = temperature;
                }
                panostitchkit::PanoramaCalibration legacyPair;
                legacyPair.master = masterLens;
                legacyPair.slave = slaveLens;
                recipe::DualLensCalibration pair;
                pair.master = toRecipeLens(masterLens);
                pair.slave = toRecipeLens(slaveLens);

                auto legacy =
                    oq102
                        ? panostitchkit::makeDjiOq102EisFineTuning(legacyPair)
                        : panostitchkit::makeDjiOq101EisFineTuning(legacyPair);
                auto other = oq102 ? recipe::makeOq102EisFineTuning(pair)
                                   : recipe::makeOq101EisFineTuning(pair);
                if (static_cast<bool>(legacy) != static_cast<bool>(other)) {
                    note("fine tuning status");
                    return;
                }
                if (!legacy) continue;
                const auto a = std::move(legacy).value();
                const auto b = std::move(other).value();
                if (!sameQuaternion(a.quaternion_0810, b.quaternion0810) ||
                    !sameQuaternion(a.quaternion_0850, b.quaternion0850)) {
                    note("fine tuning quaternions");
                    return;
                }
                for (std::size_t index = 0; index < 9; ++index) {
                    if (!sameBits(a.rotation_0090.values[index],
                                  b.rotation0090.values[index]) ||
                        !sameBits(a.rotation_0120.values[index],
                                  b.rotation0120.values[index])) {
                        note("fine tuning rotations");
                        return;
                    }
                }
                ++comparisons;
            }
        }
    }
}

void compareSliceRotations(std::mt19937& random) {
    const auto samples = makeAttitudes(random, 64);
    const auto migrated = toMigrated(samples);
    for (std::size_t reference : {std::size_t{0}, std::size_t{31},
                                  std::size_t{63}}) {
        panostitchkit::DjiEisSliceRotationOptions legacyOptions;
        legacyOptions.reference_index = reference;
        legacyOptions.post_rotation_0 = samples[1];
        legacyOptions.post_rotation_1 = samples[2];
        recipe::EisSliceRotationOptions options;
        options.referenceIndex = reference;
        options.postRotation0 = migrated[1];
        options.postRotation1 = migrated[2];

        auto legacy =
            panostitchkit::buildDjiEisSliceRotations(samples, legacyOptions);
        auto other = recipe::buildEisSliceRotations(migrated, options);
        if (!legacy || !other) {
            note("buildEisSliceRotations status");
            return;
        }
        const auto a = std::move(legacy).value();
        const auto b = std::move(other).value();
        if (a.size() != b.size()) {
            note("buildEisSliceRotations size");
            return;
        }
        for (std::size_t index = 0; index < a.size(); ++index) {
            if (!sameMatrix(a[index], b[index])) {
                note("buildEisSliceRotations values");
                return;
            }
        }
        ++comparisons;
    }
}

void compareDirectionLock(std::mt19937& random) {
    // 三种视频模式各跑一段，跨帧状态必须一致地演进。
    const int modes[] = {0, 1, 2};
    for (int mode : modes) {
        panostitchkit::DjiDirectionLockState legacyState;
        recipe::DirectionLockState state;
        panostitchkit::resetDjiDirectionLock(legacyState);
        recipe::resetDirectionLock(state);
        legacyState.video_mode =
            static_cast<panostitchkit::DjiDirectionLockVideoMode>(mode);
        state.videoMode =
            static_cast<recipe::DirectionLockVideoMode>(mode);

        std::vector<panostitchkit::Quaternion> legacyFront;
        std::vector<panostitchkit::Quaternion> legacyBack;
        std::vector<pano::Quaternion> front;
        std::vector<pano::Quaternion> back;

        for (int frame = 0; frame < 6; ++frame) {
            const auto attitudes = makeAttitudes(random, 5);
            const auto migrated = toMigrated(attitudes);

            panostitchkit::DjiDirectionLockFrame legacyFrame;
            legacyFrame.frame_index = frame;
            legacyFrame.current_attitudes = attitudes;
            legacyFrame.sampled_attitude = attitudes.front();
            recipe::DirectionLockFrame migratedFrame;
            migratedFrame.frameIndex = frame;
            migratedFrame.currentAttitudes = migrated;
            migratedFrame.sampledAttitude = migrated.front();

            auto legacy = panostitchkit::updateDjiDirectionLock(
                legacyState, legacyFrame, legacyFront, legacyBack);
            auto other = recipe::updateDirectionLock(state, migratedFrame,
                                                     front, back);
            if (static_cast<bool>(legacy) != static_cast<bool>(other)) {
                note("updateDirectionLock status");
                return;
            }
            if (!legacy) break;
            if (!sameMatrix(std::move(legacy).value(),
                            std::move(other).value())) {
                note("updateDirectionLock matrix");
                return;
            }
            if (legacyState.initialized != state.initialized ||
                !sameBits(legacyState.heading_radians, state.headingRadians) ||
                legacyState.update_count != state.updateCount) {
                note("direction lock state");
                return;
            }
            ++comparisons;
        }
    }
}

}  // namespace

int main() {
    std::mt19937 random(20260911U);
    compareQuaternionOps(random);
    compareFineTuning();
    compareSliceRotations(random);
    compareDirectionLock(random);

    if (comparisons == 0) {
        std::cerr << "no comparisons ran\n";
        ++failures;
    }
    if (failures != 0) {
        std::cerr << failures << " comparison(s) failed\n";
        return 1;
    }
    std::cout << "eis migration equivalence ok (" << comparisons
              << " groups)\n";
    return 0;
}
