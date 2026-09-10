// 迁移等价性：studio1211 配方的边缘补偿块级链路与旧的 dji* 逐位相同。
//
// 边缘补偿的增益是**有符号偏移**，中性值是 0 不是 1。三处保留原样的行为
// 在这里都要覆盖：随机 texel 的 uint32 回绕、mismatch 里保留的 NaN、
// 以及时域平滑对 overlapValid[-1] 的哨兵读取。
//
// 本文件在 P5 旧实现退出时一并删除。

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <algorithm>
#include <random>
#include <vector>

#include "panostitchkit/edge_compensation.hpp"
#include "pano/recipes/studio1211/edge_compensation.hpp"

namespace {

int failures = 0;
int reported = 0;

bool sameBits(float a, float b) {
    std::uint32_t left = 0;
    std::uint32_t right = 0;
    std::memcpy(&left, &a, sizeof(left));
    std::memcpy(&right, &b, sizeof(right));
    // NaN 的位型也要一致：mismatch 里的 NaN 是被保留的信号。
    return left == right;
}

void note(const char* what) {
    if (++reported <= 10) std::cerr << what << " mismatch\n";
    ++failures;
}

bool sameFloats(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return false;
    for (std::size_t index = 0; index < a.size(); ++index) {
        if (!sameBits(a[index], b[index])) return false;
    }
    return true;
}

bool sameSix(const std::array<std::vector<float>, 6>& a,
             const std::array<std::vector<float>, 6>& b) {
    for (std::size_t index = 0; index < 6; ++index) {
        if (!sameFloats(a[index], b[index])) return false;
    }
    return true;
}

constexpr std::size_t kBlocks = 64;

struct Scenario {
    std::array<std::vector<float>, 6> gains;
    std::vector<std::int32_t> ends, overlapValid, classes, centers,
        previousClasses;
    std::array<std::vector<float>, 2> histogram, historyY, historyHistogram;
    std::vector<std::int32_t> groups;
    std::vector<float> similarity, peakMass;
    std::array<std::vector<std::int32_t>, 3> columns;
};

Scenario makeScenario(std::mt19937& generator, std::size_t width,
                      bool allValid) {
    std::uniform_real_distribution<float> offset(-0.2F, 0.2F);
    std::uniform_real_distribution<float> unit(0.0F, 1.0F);
    Scenario s;
    for (auto& channel : s.gains) {
        channel.resize(kBlocks);
        for (float& value : channel) value = offset(generator);
    }
    for (std::size_t index = 0; index < kBlocks; ++index) {
        s.ends.push_back(static_cast<std::int32_t>((index + 1) * width /
                                                   kBlocks));
        s.overlapValid.push_back(
            allValid ? 1 : static_cast<std::int32_t>(generator() % 2));
        s.classes.push_back(static_cast<std::int32_t>(generator() % 5));
        s.previousClasses.push_back(static_cast<std::int32_t>(generator() % 5));
        s.centers.push_back(
            static_cast<std::int32_t>(index * width / kBlocks + 2));
        s.groups.push_back(static_cast<std::int32_t>(generator() % 4));
        s.similarity.push_back(unit(generator));
        s.peakMass.push_back(unit(generator));
    }
    s.ends.back() = static_cast<std::int32_t>(width);
    for (unsigned eye = 0; eye < 2; ++eye) {
        s.histogram[eye].assign(kBlocks * 16, 0.0F);
        s.historyHistogram[eye].assign(kBlocks * 16, 0.0F);
        for (std::size_t index = 0; index < kBlocks * 16; ++index) {
            s.histogram[eye][index] = unit(generator);
            s.historyHistogram[eye][index] = unit(generator);
        }
        s.historyY[eye].resize(kBlocks);
        for (float& value : s.historyY[eye]) value = offset(generator);
    }
    for (auto& column : s.columns) {
        column.resize(width);
        for (std::int32_t& value : column) {
            value = static_cast<std::int32_t>(generator() % 200) - 50;
        }
    }
    return s;
}

void compare(const Scenario& s, std::size_t dspWidth, std::size_t renderWidth,
             float extent, bool firstFrame, std::int32_t preceding,
             const char* label) {
    panostitchkit::DjiEdgeCompensationBlocks legacyBlocks;
    legacyBlocks.gains = s.gains;
    legacyBlocks.ends = s.ends;
    legacyBlocks.overlap_valid = s.overlapValid;
    legacyBlocks.classes = s.classes;
    pano::recipes::studio1211::EdgeCompensationBlocks migratedBlocks;
    migratedBlocks.gains = s.gains;
    migratedBlocks.ends = s.ends;
    migratedBlocks.overlapValid = s.overlapValid;
    migratedBlocks.classes = s.classes;

    panostitchkit::DjiEdgeCompensationSpatialStatistics legacyStats;
    legacyStats.histogram = s.histogram;
    legacyStats.groups = s.groups;
    pano::recipes::studio1211::EdgeCompensationSpatialStatistics migratedStats;
    migratedStats.histogram = s.histogram;
    migratedStats.groups = s.groups;

    panostitchkit::DjiEdgeCompensationHistory legacyHistory;
    legacyHistory.y_gains = s.historyY;
    legacyHistory.histogram = s.historyHistogram;
    legacyHistory.similarity = s.similarity;
    legacyHistory.classes = s.previousClasses;
    pano::recipes::studio1211::EdgeCompensationHistory migratedHistory;
    migratedHistory.yGains = s.historyY;
    migratedHistory.histogram = s.historyHistogram;
    migratedHistory.similarity = s.similarity;
    migratedHistory.classes = s.previousClasses;

    const auto legacyOutliers =
        panostitchkit::removeDjiEdgeCompensationOutliers(legacyBlocks);
    const auto migratedOutliers =
        pano::recipes::studio1211::removeEdgeOutliers(migratedBlocks);
    if (legacyOutliers.ok() != migratedOutliers.hasValue()) {
        note("removeEdgeOutliers success/failure");
        return;
    }
    if (legacyOutliers.ok() &&
        !sameSix(legacyOutliers.value(), migratedOutliers.value())) {
        note("removeEdgeOutliers value");
        return;
    }

    const auto legacySmoothed =
        panostitchkit::smoothDjiEdgeCompensationBlocks(s.gains, legacyStats);
    const auto migratedSmoothed =
        pano::recipes::studio1211::smoothEdgeBlocks(s.gains, migratedStats);
    if (legacySmoothed.ok() != migratedSmoothed.hasValue()) {
        note("smoothEdgeBlocks success/failure");
        return;
    }
    if (legacySmoothed.ok() &&
        !sameSix(legacySmoothed.value(), migratedSmoothed.value())) {
        note("smoothEdgeBlocks value");
        return;
    }

    panostitchkit::DjiEdgeCompensationTemporalOptions legacyOptions;
    legacyOptions.first_frame = firstFrame;
    legacyOptions.preceding_overlap = preceding;
    pano::recipes::studio1211::EdgeCompensationTemporalOptions migratedOptions;
    migratedOptions.firstFrame = firstFrame;
    migratedOptions.precedingOverlap = preceding;

    const auto legacyTemporal =
        panostitchkit::smoothDjiEdgeCompensationTemporalGains(
            legacyBlocks, legacyStats, legacyHistory, s.peakMass,
            legacyOptions);
    const auto migratedTemporal =
        pano::recipes::studio1211::smoothEdgeTemporalGains(
            migratedBlocks, migratedStats, migratedHistory, s.peakMass,
            migratedOptions);
    if (legacyTemporal.ok() != migratedTemporal.hasValue()) {
        note("smoothEdgeTemporalGains success/failure");
        return;
    }
    if (legacyTemporal.ok() &&
        !sameSix(legacyTemporal.value().gains,
                 migratedTemporal.value().gains)) {
        note("smoothEdgeTemporalGains value");
        return;
    }

    const auto legacyInterpolated =
        panostitchkit::interpolateDjiEdgeCompensationGains(
            legacyBlocks, legacyStats, s.previousClasses, s.centers, dspWidth);
    const auto migratedInterpolated =
        pano::recipes::studio1211::interpolateEdgeGains(
            migratedBlocks, migratedStats, s.previousClasses, s.centers,
            dspWidth);
    if (legacyInterpolated.ok() != migratedInterpolated.hasValue()) {
        note("interpolateEdgeGains success/failure");
        return;
    }
    if (legacyInterpolated.ok() &&
        !sameSix(legacyInterpolated.value(), migratedInterpolated.value())) {
        note("interpolateEdgeGains value");
        return;
    }

    const auto legacyColumns =
        panostitchkit::extendDjiEdgeCompensationGains(legacyBlocks, dspWidth,
                                                      renderWidth, extent);
    const auto migratedColumns = pano::recipes::studio1211::extendEdgeGains(
        migratedBlocks, dspWidth, renderWidth, extent);
    if (legacyColumns.ok() != migratedColumns.hasValue()) {
        note("extendEdgeGains success/failure");
        return;
    }
    if (legacyColumns.ok()) {
        if (!sameSix(legacyColumns.value().gains,
                     migratedColumns.value().gains)) {
            note("extendEdgeGains value");
            return;
        }
        for (std::size_t buffer = 0; buffer < 4; ++buffer) {
            if (!sameFloats(legacyColumns.value().expanded[buffer],
                            migratedColumns.value().expanded[buffer]) ||
                !sameFloats(legacyColumns.value().filtered[buffer],
                            migratedColumns.value().filtered[buffer])) {
                note("extendEdgeGains buffers");
                return;
            }
        }
    }

    const auto legacyFinal =
        panostitchkit::postprocessDjiEdgeCompensationGains(
            legacyBlocks, legacyStats, legacyHistory, s.centers, s.peakMass,
            dspWidth, renderWidth, extent, legacyOptions);
    const auto migratedFinal = pano::recipes::studio1211::postprocessEdgeGains(
        migratedBlocks, migratedStats, migratedHistory, s.centers, s.peakMass,
        dspWidth, renderWidth, extent, migratedOptions);
    if (legacyFinal.ok() != migratedFinal.hasValue()) {
        note("postprocessEdgeGains success/failure");
        return;
    }
    if (legacyFinal.ok() &&
        (!sameSix(legacyFinal.value().blocks.gains,
                  migratedFinal.value().blocks.gains) ||
         !sameSix(legacyFinal.value().columns.gains,
                  migratedFinal.value().columns.gains))) {
        note(label);
        return;
    }

    // 区域分类：退化除法会产生 NaN，位型也要一致。
    const auto legacyAreas =
        panostitchkit::classifyDjiEdgeCompensationAreas(s.columns, s.ends, 96);
    const auto migratedAreas =
        pano::recipes::studio1211::classifyEdgeAreas(s.columns, s.ends, 96);
    if (legacyAreas.ok() != migratedAreas.hasValue()) {
        note("classifyEdgeAreas success/failure");
        return;
    }
    if (legacyAreas.ok() &&
        (legacyAreas.value().overlap_valid !=
             migratedAreas.value().overlapValid ||
         legacyAreas.value().classes != migratedAreas.value().classes ||
         !sameFloats(legacyAreas.value().mismatch,
                     migratedAreas.value().mismatch))) {
        note("classifyEdgeAreas value");
    }
}

}  // namespace

int main() {
    std::mt19937 generator{0x45444745U};

    // 随机 texel：uint32 回绕是有意的，必须在大坐标上也一致。
    for (std::uint32_t y = 0; y < 8; ++y) {
        for (std::uint32_t x = 0; x < 64; ++x) {
            if (!sameBits(panostitchkit::djiEdgeCompensationRandomTexel(x, y),
                          pano::recipes::studio1211::
                              edgeCompensationRandomTexel(x, y))) {
                note("randomTexel");
            }
        }
    }
    const std::uint32_t large[] = {0u, 1u, 0x7fffffffu, 0x80000000u,
                                   0xffffffffu};
    for (std::uint32_t x : large) {
        for (std::uint32_t y : large) {
            if (!sameBits(panostitchkit::djiEdgeCompensationRandomTexel(x, y),
                          pano::recipes::studio1211::
                              edgeCompensationRandomTexel(x, y))) {
                note("randomTexel wraparound");
            }
        }
    }

    const std::size_t widths[] = {128, 256, 960};
    for (std::size_t width : widths) {
        for (bool allValid : {true, false}) {
            for (bool firstFrame : {true, false}) {
                for (float extent : {1.0F, 1.25F, 2.0F}) {
                    // preceding_overlap 是那次未定义读取的显式哨兵，
                    // 两个取值都要覆盖。
                    for (std::int32_t preceding : {0, 1}) {
                        compare(makeScenario(generator, width, allValid), width,
                                width, extent, firstFrame, preceding,
                                "edge postprocess");
                    }
                }
            }
        }
    }

    // 退化列计数：制造零分母，mismatch 应当出现 NaN 且两边位型一致。
    {
        Scenario s = makeScenario(generator, 128, true);
        for (auto& column : s.columns) {
            std::fill(column.begin(), column.end(), 0);
        }
        compare(s, 128, 128, 1.25F, false, 0, "degenerate columns");
    }

    if (failures != 0) {
        std::cerr << failures << " migration mismatch(es)\n";
        return 1;
    }
    std::cout << "studio1211 edge compensation is bit-identical to the legacy "
                 "implementation\n";
    return 0;
}
