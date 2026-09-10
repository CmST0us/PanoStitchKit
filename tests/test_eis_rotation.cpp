#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>

#include "fixtures/eis_rotation_fixture.hpp"
#include "panostitchkit/dng_metadata.hpp"

namespace {

#include "fixtures/eis_rotation_golden.inc"

void require(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        std::exit(1);
    }
}

std::uint64_t bits(double value) {
    std::uint64_t output;
    std::memcpy(&output, &value, sizeof(output));
    return output;
}

void testNativeGoldenBits() {
    using namespace panostitchkit;
    std::size_t count = 0;
    for (std::uint32_t index = 0; index < 32U; ++index) {
        const auto input = eis_rotation_fixture::make(index);
        const auto inverse = invertDjiEisRotation(input.first);
        const auto tuned = fineTuneDjiEisRotation(input.first, input.parameters);
        const auto eis = composeDjiEisAndHorizontalRotation(
            eis_rotation_fixture::sampledAttitude(index), input.parameters);
        const auto d = buildDjiEisDefaultDirection(eis_rotation_fixture::anchors(index));
        const auto d53 = buildDjiEisDefaultDirection(eis_rotation_fixture::anchors(index), true);
        require(inverse.ok() && tuned.ok() && eis.ok() && d.ok() && d53.ok(), "有效输入被拒绝");
        const std::array<DjiEisRotation3d, 7> actual{{
            multiplyDjiEisRotations(input.first, input.second),
            inverse.value(), djiEisQuaternionToRotation3d(input.quaternion),
            tuned.value(), eis.value(), d.value(), d53.value(),
        }};
        for (std::size_t stage = 0; stage < actual.size(); ++stage) {
            for (std::size_t cell = 0; cell < 9; ++cell) {
                if (bits(actual[stage].values[cell]) !=
                    kEisRotationGolden[index][stage][cell]) {
                    std::cerr << "case=" << index << " stage=" << stage
                              << " cell=" << cell << '\n';
                    require(false, "原版 EIS double 位型不一致（含零符号）");
                }
                ++count;
            }
        }
    }
    std::cout << "EIS rotation golden: " << count
              << " double values bit-exact; no DJI runtime loaded\n";
}

void testProductCalibrationGates() {
    using namespace panostitchkit;
    PanoramaCalibration calibration;
    for (auto* lens : {&calibration.master, &calibration.slave}) {
        lens->fx = lens->fy = 1000;
        lens->calibration_temperature = 32;
        lens->camera_imu_extrinsic = {0, 1, 0, 0};
    }
    auto legacy = makeDjiOq101EisFineTuning(calibration);
    auto newer = makeDjiOq102EisFineTuning(calibration);
    require(legacy && newer, "Factory calibration rejected");
    require(legacy.value().quaternion_0850.y == 1 &&
            newer.value().quaternion_0850.w == 1,
            "OQ102 must use camera-IMU flags, OQ101 must retain temperature gate");
    calibration.master.camera_imu_calibration_enabled = true;
    newer = makeDjiOq102EisFineTuning(calibration);
    require(newer && newer.value().quaternion_0850.w == 1,
            "A single camera enable flag must not enable the pair");
    calibration.slave.camera_imu_calibration_enabled = true;
    calibration.master.calibration_temperature = 0;
    newer = makeDjiOq102EisFineTuning(calibration);
    legacy = makeDjiOq101EisFineTuning(calibration);
    require(newer && legacy && newer.value().quaternion_0850.y == 1 &&
            legacy.value().quaternion_0850.w == 1,
            "OQ102 camera calibration must be independent of calibration temperature");
}

void testInvalidInputs() {
    using namespace panostitchkit;
    DjiEisRotation3d invalid;
    invalid.values.fill(0.0);
    require(!invertDjiEisRotation(invalid), "奇异矩阵必须拒绝");
    auto parameters = DjiEisFineTuningParameters{};
    parameters.rotation_0760 = invalid;
    require(!fineTuneDjiEisRotation({}, parameters), "奇异校准必须拒绝");
    require(!composeDjiEisAndHorizontalRotation({}, parameters),
            "E 链不得掩盖奇异校准");
    invalid = {};
    invalid.values[1] = std::numeric_limits<double>::quiet_NaN();
    require(!invertDjiEisRotation(invalid), "NaN 必须拒绝");
    require(!fineTuneDjiEisRotation(invalid, {}), "NaN 输入必须拒绝");
    Quaternion bad;
    bad.x = std::numeric_limits<double>::infinity();
    require(!composeDjiEisAndHorizontalRotation(bad, {}),
            "非有限姿态必须拒绝");
    require(!buildDjiEisDefaultDirection({}), "空的方向锚必须拒绝");
    require(!buildDjiEisDefaultDirection({bad}), "非有限方向锚必须拒绝");
    invalid.values.fill(std::numeric_limits<double>::max());
    require(!invertDjiEisRotation(invalid), "溢出必须拒绝");
}

}  // namespace

int main() {
    testNativeGoldenBits();
    testInvalidInputs();
    testProductCalibrationGates();
    return 0;
}
