// 迁移等价性：studio1211 配方的补偿后处理链与旧的 dji* 逐位相同。
//
// 这条链有六步，每一步的输出都是下一步的输入，因此这里逐步对照而不是只比
// 最终结果——只比最终结果的话，两步之间互相抵消的错误会被放过。
//
// 本文件在 P5 旧实现退出时一并删除。

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <vector>

#include "panostitchkit/pis_flow_ai_warp.hpp"
#include "pano/recipes/studio1211/compensation_postprocess.hpp"

namespace {

int failures = 0;
int reported = 0;

bool sameBits(float a, float b) {
    std::uint32_t left = 0;
    std::uint32_t right = 0;
    std::memcpy(&left, &a, sizeof(left));
    std::memcpy(&right, &b, sizeof(right));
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

template <std::size_t N>
bool sameArrays(const std::array<std::vector<float>, N>& a,
                const std::array<std::vector<float>, N>& b) {
    for (std::size_t index = 0; index < N; ++index) {
        if (!sameFloats(a[index], b[index])) return false;
    }
    return true;
}

struct Scenario {
    std::size_t blocks = 8;
    std::size_t width = 256;
    std::array<std::vector<float>, 6> gains, previousGains, factors;
    std::vector<std::int32_t> classes, overlapValid, initialFlags, ends,
        centers, peakGroups, columnBlocks;
    std::vector<float> mismatch, coverage, similarity, peakMass, spread;
    std::array<std::vector<float>, 2> means, normalizedHistogram, columnGray,
        historyMeans, historyHistogram;
    std::vector<float> historySimilarity;
};

Scenario makeScenario(std::mt19937& generator, std::size_t blocks,
                      std::size_t width, bool allOverlapValid) {
    std::uniform_real_distribution<float> unit(0.0F, 1.0F);
    Scenario s;
    s.blocks = blocks;
    s.width = width;
    for (auto& channel : s.gains) {
        channel.resize(blocks);
        for (float& value : channel) value = 0.9F + unit(generator) * 0.2F;
    }
    s.previousGains = s.gains;
    for (auto& channel : s.previousGains) {
        for (float& value : channel) value = 0.9F + unit(generator) * 0.2F;
    }
    for (std::size_t index = 0; index < blocks; ++index) {
        s.classes.push_back(static_cast<std::int32_t>(generator() % 5));
        s.overlapValid.push_back(allOverlapValid
                                     ? 1
                                     : static_cast<std::int32_t>(generator() % 2));
        s.initialFlags.push_back(static_cast<std::int32_t>(generator() % 5));
        s.mismatch.push_back(unit(generator));
        s.coverage.push_back(unit(generator));
        s.similarity.push_back(unit(generator));
        s.peakMass.push_back(unit(generator));
        s.spread.push_back(unit(generator) * 0.5F);
        s.ends.push_back(static_cast<std::int32_t>((index + 1) * width / blocks));
        s.centers.push_back(
            static_cast<std::int32_t>(index * width / blocks + 4));
        s.peakGroups.push_back(static_cast<std::int32_t>(generator() % 3));
    }
    s.ends.back() = static_cast<std::int32_t>(width);
    s.columnBlocks.resize(width);
    for (std::size_t x = 0; x < width; ++x) {
        s.columnBlocks[x] =
            static_cast<std::int32_t>(std::min(x * blocks / width, blocks - 1));
    }
    for (unsigned eye = 0; eye < 2; ++eye) {
        s.means[eye].resize(blocks);
        s.historyMeans[eye].resize(blocks);
        for (std::size_t index = 0; index < blocks; ++index) {
            s.means[eye][index] = 0.1F + unit(generator) * 0.8F;
            s.historyMeans[eye][index] = 0.1F + unit(generator) * 0.8F;
        }
        s.normalizedHistogram[eye].assign(blocks * 24, 0.0F);
        s.historyHistogram[eye].assign(blocks * 24, 0.0F);
        for (std::size_t index = 0; index < blocks * 24; ++index) {
            s.normalizedHistogram[eye][index] = unit(generator);
            s.historyHistogram[eye][index] = unit(generator);
        }
        s.columnGray[eye].resize(width);
        for (float& value : s.columnGray[eye]) value = unit(generator) * 255.0F;
    }
    s.historySimilarity.assign(blocks, 0.5F);
    return s;
}

panostitchkit::DjiCompensationGrayStatistics legacyGray(const Scenario& s) {
    panostitchkit::DjiCompensationGrayStatistics gray;
    gray.means = s.means;
    gray.normalized_histogram = s.normalizedHistogram;
    gray.similarity = s.similarity;
    gray.peak_mass = s.peakMass;
    gray.spread = s.spread;
    gray.classes = s.classes;
    for (std::size_t index = 0; index < s.blocks; ++index) {
        gray.metadata[384 + index] =
            static_cast<std::uint32_t>(s.classes[index]);
    }
    return gray;
}

pano::recipes::studio1211::CompensationGrayStatistics migratedGray(
    const Scenario& s) {
    pano::recipes::studio1211::CompensationGrayStatistics gray;
    gray.means = s.means;
    gray.normalizedHistogram = s.normalizedHistogram;
    gray.similarity = s.similarity;
    gray.peakMass = s.peakMass;
    gray.spread = s.spread;
    gray.classes = s.classes;
    for (std::size_t index = 0; index < s.blocks; ++index) {
        gray.metadata[384 + index] =
            static_cast<std::uint32_t>(s.classes[index]);
    }
    return gray;
}

void compare(const Scenario& s, std::size_t renderWidth, bool includeDsp,
             float extent, bool firstFrame, const char* label) {
    panostitchkit::DjiCompensationBlockGains legacyGains;
    legacyGains.values = s.gains;
    legacyGains.classes = s.classes;
    pano::recipes::studio1211::CompensationBlockGains migratedGains;
    migratedGains.values = s.gains;
    migratedGains.classes = s.classes;

    panostitchkit::DjiCompensationBlocks legacyBlocks;
    legacyBlocks.ends = s.ends;
    legacyBlocks.centers = s.centers;
    legacyBlocks.peak_groups = s.peakGroups;
    legacyBlocks.column_blocks = s.columnBlocks;
    pano::recipes::studio1211::CompensationBlocks migratedBlocks;
    migratedBlocks.ends = s.ends;
    migratedBlocks.centers = s.centers;
    migratedBlocks.peakGroups = s.peakGroups;
    migratedBlocks.columnBlocks = s.columnBlocks;

    panostitchkit::DjiCompensationAreas legacyAreas;
    legacyAreas.overlap_valid = s.overlapValid;
    legacyAreas.initial_flags = s.initialFlags;
    legacyAreas.mismatch = s.mismatch;
    legacyAreas.coverage = s.coverage;
    pano::recipes::studio1211::CompensationAreas migratedAreas;
    migratedAreas.overlapValid = s.overlapValid;
    migratedAreas.initialFlags = s.initialFlags;
    migratedAreas.mismatch = s.mismatch;
    migratedAreas.coverage = s.coverage;

    // 逐步对照：只比最终结果会放过两步之间互相抵消的错误。
    const auto legacyInterpolated =
        panostitchkit::interpolateDjiCompensationInvalidGains(
            legacyGains, legacyGray(s), legacyBlocks, legacyAreas, s.width);
    const auto migratedInterpolated =
        pano::recipes::studio1211::interpolateInvalidGains(
            migratedGains, migratedGray(s), migratedBlocks, migratedAreas,
            s.width);
    if (legacyInterpolated.ok() != migratedInterpolated.hasValue()) {
        note("interpolateInvalidGains success/failure");
        return;
    }
    if (legacyInterpolated.ok()) {
        for (std::size_t channel = 0; channel < 6; ++channel) {
            if (!sameFloats(legacyInterpolated.value().gains.values[channel],
                            migratedInterpolated.value().gains.values[channel])) {
                note("interpolateInvalidGains value");
                return;
            }
        }
        if (!sameArrays(legacyInterpolated.value().means,
                        migratedInterpolated.value().means)) {
            note("interpolateInvalidGains means");
            return;
        }
    }

    const auto legacyOutliers =
        panostitchkit::removeDjiCompensationGainOutliers(legacyGains,
                                                         legacyAreas);
    const auto migratedOutliers =
        pano::recipes::studio1211::removeGainOutliers(migratedGains,
                                                      migratedAreas);
    if (legacyOutliers.ok() != migratedOutliers.hasValue()) {
        note("removeGainOutliers success/failure");
        return;
    }
    if (legacyOutliers.ok()) {
        for (std::size_t channel = 0; channel < 6; ++channel) {
            if (!sameFloats(legacyOutliers.value().values[channel],
                            migratedOutliers.value().values[channel])) {
                note("removeGainOutliers value");
                return;
            }
        }
    }

    panostitchkit::DjiCompensationBlockGains legacyPrevious;
    legacyPrevious.values = s.previousGains;
    legacyPrevious.classes = s.classes;
    pano::recipes::studio1211::CompensationBlockGains migratedPrevious;
    migratedPrevious.values = s.previousGains;
    migratedPrevious.classes = s.classes;

    panostitchkit::DjiCompensationTemporalOptions legacyTemporal;
    legacyTemporal.first_frame = firstFrame;
    pano::recipes::studio1211::CompensationTemporalOptions migratedTemporal;
    migratedTemporal.firstFrame = firstFrame;

    const auto legacyTemporalGains =
        panostitchkit::smoothDjiCompensationTemporalGains(
            legacyGains, legacyGray(s), legacyAreas, legacyPrevious,
            s.historyHistogram, legacyTemporal);
    const auto migratedTemporalGains =
        pano::recipes::studio1211::smoothTemporalGains(
            migratedGains, migratedGray(s), migratedAreas, migratedPrevious,
            s.historyHistogram, migratedTemporal);
    if (legacyTemporalGains.ok() != migratedTemporalGains.hasValue()) {
        note("smoothTemporalGains success/failure");
        return;
    }
    if (legacyTemporalGains.ok()) {
        for (std::size_t channel = 0; channel < 6; ++channel) {
            if (!sameFloats(legacyTemporalGains.value().values[channel],
                            migratedTemporalGains.value().values[channel])) {
                note("smoothTemporalGains value");
                return;
            }
        }
    }

    const auto legacySpatial =
        panostitchkit::smoothDjiCompensationSpatialGains(legacyGains, s.means,
                                                         legacyBlocks);
    const auto migratedSpatial =
        pano::recipes::studio1211::smoothSpatialGains(migratedGains, s.means,
                                                      migratedBlocks);
    if (legacySpatial.ok() != migratedSpatial.hasValue()) {
        note("smoothSpatialGains success/failure");
        return;
    }
    if (legacySpatial.ok()) {
        for (std::size_t channel = 0; channel < 6; ++channel) {
            if (!sameFloats(legacySpatial.value().gains.values[channel],
                            migratedSpatial.value().gains.values[channel])) {
                note("smoothSpatialGains value");
                return;
            }
        }
    }

    // 完整链。
    panostitchkit::DjiCompensationHistory legacyHistory;
    legacyHistory.gains = legacyPrevious;
    legacyHistory.means = s.historyMeans;
    legacyHistory.normalized_histogram = s.historyHistogram;
    legacyHistory.similarity = s.historySimilarity;
    pano::recipes::studio1211::CompensationHistory migratedHistory;
    migratedHistory.gains = migratedPrevious;
    migratedHistory.means = s.historyMeans;
    migratedHistory.normalizedHistogram = s.historyHistogram;
    migratedHistory.similarity = s.historySimilarity;

    const auto legacyFinal = panostitchkit::postprocessDjiCompensationGains(
        legacyGains, legacyGray(s), legacyBlocks, legacyAreas, legacyHistory,
        s.columnGray, renderWidth, includeDsp, extent, legacyTemporal);
    const auto migratedFinal = pano::recipes::studio1211::postprocessGains(
        migratedGains, migratedGray(s), migratedBlocks, migratedAreas,
        migratedHistory, s.columnGray, renderWidth, includeDsp, extent,
        migratedTemporal);
    if (legacyFinal.ok() != migratedFinal.hasValue()) {
        note("postprocessGains success/failure");
        return;
    }
    if (!legacyFinal.ok()) return;
    for (std::size_t channel = 0; channel < 6; ++channel) {
        if (!sameFloats(legacyFinal.value().gains.values[channel],
                        migratedFinal.value().gains.values[channel]) ||
            !sameFloats(legacyFinal.value().columns.gains[channel],
                        migratedFinal.value().columns.gains[channel])) {
            note(label);
            return;
        }
    }
    if (!sameArrays(legacyFinal.value().means, migratedFinal.value().means) ||
        !sameArrays(legacyFinal.value().columns.gray,
                    migratedFinal.value().columns.gray)) {
        note("postprocessGains means/gray");
        return;
    }
    for (std::size_t buffer = 0; buffer < 4; ++buffer) {
        if (!sameFloats(legacyFinal.value().columns.columns.render[buffer],
                        migratedFinal.value().columns.columns.render[buffer]) ||
            !sameFloats(legacyFinal.value().columns.columns.dsp[buffer],
                        migratedFinal.value().columns.columns.dsp[buffer])) {
            note("postprocessGains columns");
            return;
        }
    }
}

void compareSolveFrame(const Scenario& s, std::size_t renderWidth,
                       bool firstFrame) {
    panostitchkit::DjiCompensationColorStatistics legacyColor;
    pano::recipes::studio1211::CompensationColorStatistics migratedColor;
    legacyColor.counts.assign(s.width * 4, 8);
    legacyColor.y.assign(s.width * 4, 12.0F);
    legacyColor.cr.assign(s.width * 4, 10.0F);
    legacyColor.cb.assign(s.width * 4, 11.0F);
    migratedColor.counts = legacyColor.counts;
    migratedColor.y = legacyColor.y;
    migratedColor.cr = legacyColor.cr;
    migratedColor.cb = legacyColor.cb;

    panostitchkit::DjiCompensationBlocks legacyBlocks;
    legacyBlocks.ends = s.ends;
    legacyBlocks.centers = s.centers;
    legacyBlocks.peak_groups = s.peakGroups;
    legacyBlocks.column_blocks = s.columnBlocks;
    pano::recipes::studio1211::CompensationBlocks migratedBlocks;
    migratedBlocks.ends = s.ends;
    migratedBlocks.centers = s.centers;
    migratedBlocks.peakGroups = s.peakGroups;
    migratedBlocks.columnBlocks = s.columnBlocks;

    panostitchkit::DjiCompensationAreas legacyAreas;
    legacyAreas.overlap_valid = s.overlapValid;
    legacyAreas.initial_flags = s.initialFlags;
    legacyAreas.mismatch = s.mismatch;
    legacyAreas.coverage = s.coverage;
    pano::recipes::studio1211::CompensationAreas migratedAreas;
    migratedAreas.overlapValid = s.overlapValid;
    migratedAreas.initialFlags = s.initialFlags;
    migratedAreas.mismatch = s.mismatch;
    migratedAreas.coverage = s.coverage;

    panostitchkit::DjiCompensationBlockGains legacyPrevious;
    legacyPrevious.values = s.previousGains;
    legacyPrevious.classes = s.classes;
    pano::recipes::studio1211::CompensationBlockGains migratedPrevious;
    migratedPrevious.values = s.previousGains;
    migratedPrevious.classes = s.classes;

    panostitchkit::DjiCompensationHistory legacyHistory;
    legacyHistory.gains = legacyPrevious;
    legacyHistory.means = s.historyMeans;
    legacyHistory.normalized_histogram = s.historyHistogram;
    legacyHistory.similarity = s.historySimilarity;
    pano::recipes::studio1211::CompensationHistory migratedHistory;
    migratedHistory.gains = migratedPrevious;
    migratedHistory.means = s.historyMeans;
    migratedHistory.normalizedHistogram = s.historyHistogram;
    migratedHistory.similarity = s.historySimilarity;

    panostitchkit::DjiCompensationHistogramSummary legacySummary;
    pano::recipes::studio1211::CompensationHistogramSummary migratedSummary;
    for (unsigned eye = 0; eye < 2; ++eye) {
        legacySummary.gray[eye] = s.columnGray[eye];
        legacySummary.reversed_gray[eye] = s.columnGray[eye];
        legacySummary.histogram[eye].assign(64 * 24, 1);
        migratedSummary.gray[eye] = s.columnGray[eye];
        migratedSummary.reversedGray[eye] = s.columnGray[eye];
        migratedSummary.histogram[eye] = legacySummary.histogram[eye];
    }

    const auto legacy = panostitchkit::solveDjiCompensationFrame(
        legacyColor, legacyGray(s), legacyBlocks, legacyAreas, legacyHistory,
        legacySummary, renderWidth, false, 1.25F, firstFrame);
    const auto migrated = pano::recipes::studio1211::solveCompensationFrame(
        migratedColor, migratedGray(s), migratedBlocks, migratedAreas,
        migratedHistory, migratedSummary, renderWidth, false, 1.25F,
        firstFrame);
    if (legacy.ok() != migrated.hasValue()) {
        note("solveCompensationFrame success/failure");
        return;
    }
    if (!legacy.ok()) return;
    for (std::size_t channel = 0; channel < 6; ++channel) {
        if (!sameFloats(legacy.value().output.gains.values[channel],
                        migrated.value().output.gains.values[channel]) ||
            !sameFloats(legacy.value().factors.values[channel],
                        migrated.value().factors.values[channel]) ||
            !sameFloats(legacy.value().history.gains.values[channel],
                        migrated.value().history.gains.values[channel])) {
            note("solveCompensationFrame value");
            return;
        }
    }
    // 历史必须在整帧成功之后才被刷新。
    if (!sameArrays(legacy.value().history.means,
                    migrated.value().history.means) ||
        !sameFloats(legacy.value().history.similarity,
                    migrated.value().history.similarity)) {
        note("solveCompensationFrame history");
    }
}

}  // namespace

int main() {
    std::mt19937 generator{0x504f5354U};

    const std::size_t blockCounts[] = {2, 4, 6, 8, 16, 64};
    const std::size_t widths[] = {128, 256, 960};
    for (std::size_t blocks : blockCounts) {
        for (std::size_t width : widths) {
            if (width < blocks) continue;
            for (bool allValid : {true, false}) {
                for (bool firstFrame : {true, false}) {
                    for (bool includeDsp : {true, false}) {
                        // extent <= 1 会导出单位增益而不改变交错的 gains。
                        for (float extent : {1.0F, 1.25F}) {
                            compare(makeScenario(generator, blocks, width,
                                                 allValid),
                                    width, includeDsp, extent, firstFrame,
                                    "postprocess");
                        }
                    }
                }
            }
        }
    }

    // 块数不足的边界：插值需要 >= 2 块，离群剔除需要 >= 4 或 6 块。
    const std::size_t smallCounts[] = {1, 2, 3, 5};
    for (std::size_t blocks : smallCounts) {
        compare(makeScenario(generator, blocks, 128, false), 128, false, 1.25F,
                false, "small block count");
    }

    // 整帧求解：顺序固定为 求解权重 → 求解增益 → 后处理 → 刷新历史，
    // 且历史只在前三步全部成功后才刷新。
    for (std::size_t blocks : blockCounts) {
        for (bool firstFrame : {true, false}) {
            const Scenario s = makeScenario(generator, blocks, 256, true);
            compareSolveFrame(s, 256, firstFrame);
        }
    }

    if (failures != 0) {
        std::cerr << failures << " migration mismatch(es)\n";
        return 1;
    }
    std::cout << "studio1211 compensation postprocess and frame solve are "
                 "bit-identical to the legacy implementation\n";
    return 0;
}
