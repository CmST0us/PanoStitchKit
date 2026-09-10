// 迁移等价性：切片姿态采样与旧的 sampleVideoSliceAttitudes 逐位相同。
//
// 这条链路决定卷帘快门每一行看到的世界姿态。它的时间轴由四个量拼出来
// ——行读出时长、ITD 偏置、半个曝光时长、vsync 相位——而参考实现刻意让
// 一部分运算停在 float，只在特定位置转 double。改成全 double 会得到
// "更准"但与原版不同的姿态，表现是成片上的水平线随行数轻微摆动。
//
// 因此这里比较四元数的 double 位型，不设容差。
//
// 本文件在 P5 旧实现退出时一并删除。

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

#include "panostitchkit/eis.hpp"
#include "panostitchkit/video_metadata.hpp"
#include "pano/recipes/studio1211/slice_sampling.hpp"

namespace {

int failures = 0;
int sampledSlices = 0;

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

bool sameQuaternion(const panostitchkit::Quaternion& a,
                    const pano::Quaternion& b) {
    return sameBits(a.x, b.x) && sameBits(a.y, b.y) && sameBits(a.z, b.z) &&
           sameBits(a.w, b.w);
}

std::vector<panostitchkit::Quaternion> makeLegacyAttitudes(
    std::mt19937& random, std::size_t count) {
    std::vector<panostitchkit::Quaternion> out;
    std::uniform_real_distribution<double> value(-1.0, 1.0);
    for (std::size_t index = 0; index < count; ++index) {
        panostitchkit::Quaternion quaternion{value(random), value(random),
                                             value(random), value(random)};
        const double length =
            std::sqrt(quaternion.x * quaternion.x + quaternion.y * quaternion.y +
                      quaternion.z * quaternion.z + quaternion.w * quaternion.w);
        if (length < 1.0e-6) {
            quaternion = {0.0, 0.0, 0.0, 1.0};
        } else {
            quaternion = {quaternion.x / length, quaternion.y / length,
                          quaternion.z / length, quaternion.w / length};
        }
        out.push_back(quaternion);
    }
    return out;
}

std::vector<pano::Quaternion> toMigrated(
    const std::vector<panostitchkit::Quaternion>& input) {
    std::vector<pano::Quaternion> out;
    out.reserve(input.size());
    for (const panostitchkit::Quaternion& value : input) {
        out.push_back(pano::Quaternion{value.x, value.y, value.z, value.w});
    }
    return out;
}

void compareSlerp(std::mt19937& random) {
    const auto pairs = makeLegacyAttitudes(random, 400);
    const auto migrated = toMigrated(pairs);
    const double fractions[] = {0.0, 0.25, 0.5, 0.75, 1.0, 0.1234567};
    for (std::size_t index = 0; index + 1 < pairs.size(); ++index) {
        for (double fraction : fractions) {
            const auto legacy = panostitchkit::djiEisQuaternionSlerp(
                pairs[index], pairs[index + 1], fraction);
            const auto other = recipe::quaternionSlerp(
                migrated[index], migrated[index + 1], fraction);
            if (!sameQuaternion(legacy, other)) {
                note("quaternionSlerp");
                return;
            }
        }
    }
    // 近似平行的一对走线性分支，反向的一对走取短弧分支：两条分支都要覆盖。
    const panostitchkit::Quaternion base{0.0, 0.0, 0.0, 1.0};
    const panostitchkit::Quaternion nearly{1.0e-7, 0.0, 0.0, 1.0};
    const panostitchkit::Quaternion opposite{0.0, 0.0, 0.0, -1.0};
    for (const auto& other : {nearly, opposite}) {
        for (double fraction : fractions) {
            const auto legacy =
                panostitchkit::djiEisQuaternionSlerp(base, other, fraction);
            const auto migratedValue = recipe::quaternionSlerp(
                pano::Quaternion{base.x, base.y, base.z, base.w},
                pano::Quaternion{other.x, other.y, other.z, other.w}, fraction);
            if (!sameQuaternion(legacy, migratedValue)) {
                note("quaternionSlerp branch");
                return;
            }
        }
    }
}

struct Scenario {
    std::uint32_t samplingRate = 1000;
    std::int32_t itd = -275;
    std::uint32_t lro = 12;
    std::uint32_t sensorHeight = 3840;
    std::uint32_t vsync = 3;
    std::int32_t exposureNumerator = 1;
    std::int32_t exposureDenominator = 500;
    std::int32_t calculationMode = 0;
    std::int32_t videoMode = 0;
    std::size_t sliceCount = 240;
    std::int32_t sliceStart = 24;
    std::int32_t sliceExtent = 192;
    bool specialProduct = false;
    float sensorFrameRate = 29.97F;
    bool includeNext = true;
    std::size_t previousCount = 40;
    std::size_t currentCount = 40;
    std::size_t nextCount = 40;
};

void compareSampling(std::mt19937& random, const Scenario& scenario,
                     const char* label) {
    const auto previous = makeLegacyAttitudes(random, scenario.previousCount);
    const auto current = makeLegacyAttitudes(random, scenario.currentCount);
    const auto next = makeLegacyAttitudes(random, scenario.nextCount);

    panostitchkit::DjiVideoMetadata metadata;
    metadata.imu_sampling_rate = scenario.samplingRate;
    metadata.itd_value = scenario.itd;
    metadata.lro_value = scenario.lro;
    metadata.sensor_height = scenario.sensorHeight;
    metadata.sensor_frame_rate = scenario.sensorFrameRate;
    if (scenario.specialProduct) metadata.product_name = "53.0.0";

    panostitchkit::VideoImuFrame frame;
    frame.vsync_position = scenario.vsync;
    frame.exposure_time = {scenario.exposureNumerator,
                           scenario.exposureDenominator};
    panostitchkit::TimedVideoAttitude currentAttitude;
    currentAttitude.imu_to_world = current;
    frame.multi_current = currentAttitude;
    if (!previous.empty()) {
        panostitchkit::TimedVideoAttitude previousAttitude;
        previousAttitude.imu_to_world = previous;
        frame.multi_previous = previousAttitude;
    }
    if (!next.empty()) {
        panostitchkit::TimedVideoAttitude nextAttitude;
        nextAttitude.imu_to_world = next;
        frame.multi_next = nextAttitude;
    }

    panostitchkit::VideoSliceTiming timing;
    timing.slice_count = scenario.sliceCount;
    timing.slice_start = scenario.sliceStart;
    timing.slice_extent = scenario.sliceExtent;
    timing.calculation_mode = scenario.calculationMode;
    timing.video_mode = scenario.videoMode;
    timing.include_next_attitudes = scenario.includeNext;

    auto legacy =
        panostitchkit::sampleVideoSliceAttitudes(metadata, frame, timing);

    // 新接口把"选哪一组姿态"留给调用方；这里按参考实现的选择规则填。
    const auto migratedPrevious = toMigrated(previous);
    const auto migratedCurrent = toMigrated(current);
    const auto migratedNext = toMigrated(next);
    recipe::AttitudeBuffers buffers;
    buffers.previous = migratedPrevious;
    buffers.current = migratedCurrent;
    if (scenario.includeNext) buffers.next = migratedNext;

    auto combined =
        recipe::combineAttitudeBuffers(buffers, scenario.samplingRate);
    if (!legacy || !combined) {
        note(label);
        return;
    }
    recipe::SliceSamplingInputs inputs;
    inputs.imuSamplingRate = scenario.samplingRate;
    inputs.itdValue = scenario.itd;
    inputs.lroValue = scenario.lro;
    inputs.sensorHeight = scenario.sensorHeight;
    inputs.sensorFrameRate = scenario.sensorFrameRate;
    inputs.specialProduct = scenario.specialProduct;
    inputs.vsyncPosition = scenario.vsync;
    inputs.exposureNumerator = scenario.exposureNumerator;
    inputs.exposureDenominator = scenario.exposureDenominator;

    recipe::SliceTiming migratedTiming;
    migratedTiming.sliceCount = scenario.sliceCount;
    migratedTiming.sliceStart = scenario.sliceStart;
    migratedTiming.sliceExtent = scenario.sliceExtent;
    migratedTiming.calculationMode = scenario.calculationMode;
    migratedTiming.videoMode = scenario.videoMode;

    auto migrated = recipe::sampleSliceAttitudes(
        inputs, migratedTiming, std::move(combined).value());
    if (!migrated) {
        note(label);
        return;
    }
    const auto& a = legacy.value();
    const auto b = std::move(migrated).value();
    if (a.size() != b.size() || a.empty()) {
        note(label);
        return;
    }
    for (std::size_t index = 0; index < a.size(); ++index) {
        if (!sameQuaternion(a[index], b[index])) {
            note(label);
            return;
        }
    }
    sampledSlices += static_cast<int>(a.size());
}

void compareRollingProfiles() {
    // 完整表与活动区在所有模式组合上都必须与旧的工厂函数一致。
    // 活动区的 sliceStart 是 0 但 sliceExtent 仍是 1920——改 extent 会让
    // 公式整体变形，而两处都写 1920 看起来像是可以合并的重复。
    for (std::int32_t calculation : {0, 1}) {
        for (std::int32_t video : {0, 2, 3, 4}) {
            const auto legacyFull =
                panostitchkit::djiPanoRollingSliceTiming(calculation, video);
            const auto full =
                recipe::panoRollingSliceProfile(calculation, video);
            if (legacyFull.slice_count != full.timing.sliceCount ||
                legacyFull.slice_start != full.timing.sliceStart ||
                legacyFull.slice_extent != full.timing.sliceExtent ||
                legacyFull.calculation_mode != full.timing.calculationMode ||
                legacyFull.video_mode != full.timing.videoMode ||
                legacyFull.include_next_attitudes !=
                    full.includeNextAttitudes) {
                note("panoRollingSliceProfile");
                return;
            }
            const auto legacyActive =
                panostitchkit::djiPanoRollingActiveSliceTiming(calculation,
                                                              video);
            const auto active =
                recipe::panoRollingActiveSliceProfile(calculation, video);
            if (legacyActive.slice_count != active.timing.sliceCount ||
                legacyActive.slice_start != active.timing.sliceStart ||
                legacyActive.slice_extent != active.timing.sliceExtent ||
                legacyActive.calculation_mode !=
                    active.timing.calculationMode ||
                legacyActive.video_mode != active.timing.videoMode ||
                legacyActive.include_next_attitudes !=
                    active.includeNextAttitudes) {
                note("panoRollingActiveSliceProfile");
                return;
            }
        }
    }
    if (recipe::kPanoRollingReferenceIndex !=
        panostitchkit::kDjiPanoRollingReferenceIndex) {
        note("rolling reference index");
    }
}

}  // namespace

int main() {
    std::mt19937 random(20260911U);
    compareSlerp(random);
    compareRollingProfiles();

    // 基准，以及逐个拨动会改变时间轴的量。
    compareSampling(random, Scenario{}, "baseline");

    Scenario centered;
    centered.calculationMode = 1;
    compareSampling(random, centered, "centered readout");

    Scenario centeredHalfExposure = centered;
    centeredHalfExposure.videoMode = 2;
    compareSampling(random, centeredHalfExposure, "centered minus exposure");

    // vsync 相位 0 与 7 是两个端点：偏移是 (8 - phase) 个八分之一周期。
    for (std::uint32_t phase : {std::uint32_t{0}, std::uint32_t{7}}) {
        Scenario scenario;
        scenario.vsync = phase;
        compareSampling(random, scenario, "vsync phase");
    }

    // 采样率决定前缀长度与周期；1000 与 200 Hz 给出不同的前缀。
    Scenario slow;
    slow.samplingRate = 200;
    compareSampling(random, slow, "slow imu");

    // 上一帧姿态不足前缀长度：参考实现在这里会越界读，迁移版向左延展。
    Scenario shortPrevious;
    shortPrevious.previousCount = 4;
    compareSampling(random, shortPrevious, "short previous");

    // 完全没有上一帧。
    Scenario noPrevious;
    noPrevious.previousCount = 0;
    compareSampling(random, noPrevious, "no previous");

    // 不保留后续姿态。
    Scenario withoutNext;
    withoutNext.includeNext = false;
    compareSampling(random, withoutNext, "without next");

    // 产品 53.0.0 的特殊时序分支。
    Scenario special;
    special.specialProduct = true;
    compareSampling(random, special, "special product");

    Scenario specialSlow = special;
    specialSlow.samplingRate = 400;
    specialSlow.sensorFrameRate = 24.0F;
    compareSampling(random, specialSlow, "special product slow");

    // 切片索引跨过 0：sliceStart 大于 0 时前面的切片时间为负。
    Scenario wide;
    wide.sliceCount = 2400;
    wide.sliceStart = 240;
    wide.sliceExtent = 1920;
    compareSampling(random, wide, "full rolling table");

    if (sampledSlices == 0) {
        std::cerr << "no slices were compared\n";
        ++failures;
    }
    if (failures != 0) {
        std::cerr << failures << " comparison(s) failed\n";
        return 1;
    }
    std::cout << "slice sampling migration equivalence ok\n";
    return 0;
}
