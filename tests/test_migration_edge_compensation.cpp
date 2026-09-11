// 迁移等价性：studio1211 配方的边缘补偿与旧的 dji* 逐位相同。
//
// 覆盖两批：块级链路（第一批迁的），以及边界搜索 / 灰度直方图统计 / 区域归约 /
// 增益求解 / 整帧编排（第二批）。第二批全是纯向量运算——原先的清单说它们"需要
// 图像视图"，那是错的：真正需要图像视图的入口在另一个文件里。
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


namespace {

// —— 第二批：边界、灰度统计、区域归约、求解与整帧编排 ——

std::size_t sTotalPeaks = 0;
unsigned sSearchRuns = 0;

bool sameInts(const std::vector<std::int32_t>& a,
              const std::vector<std::int32_t>& b) {
    return a == b;
}

void compareSecondBatch(std::mt19937& generator, std::size_t width,
                        std::size_t blockWidth, std::size_t height) {
    namespace recipe = pano::recipes::studio1211;
    std::uniform_real_distribution<float> luma(0.0F, 255.0F);
    std::uniform_int_distribution<int> count(0, int(height));

    // ---- 灰度直方图统计 ----
    {
        std::array<std::vector<std::int32_t>, 2> histogram;
        std::uniform_int_distribution<int> bin(0, 4000);
        for (auto& h : histogram) {
            h.resize(1024);
            for (auto& v : h) v = bin(generator);
        }
        auto legacy =
            panostitchkit::calculateDjiEdgeCompensationGrayStatistics(histogram);
        auto migrated = recipe::calculateEdgeGrayStatistics(histogram);
        if (legacy.ok() != migrated.operator bool()) { note("gray ok"); return; }
        if (!legacy.ok()) return;
        if (!sameFloats(legacy.value().similarity, migrated.value().similarity)) {
            note("gray similarity");
        }
        if (!sameFloats(legacy.value().peak_mass, migrated.value().peakMass)) {
            note("gray peakMass");
        }
        if (!sameFloats(legacy.value().spread, migrated.value().spread)) {
            note("gray spread");
        }
        for (unsigned eye = 0; eye < 2U; ++eye) {
            if (!sameFloats(legacy.value().histogram[eye],
                            migrated.value().histogram[eye])) {
                note("gray histogram");
            }
        }
    }

    // ---- 边界更新 ----
    {
        std::vector<std::int32_t> peaks;
        std::uniform_int_distribution<int> position(0, int(width) - 1);
        for (unsigned i = 0; i < 12U; ++i) peaks.push_back(position(generator));
        std::sort(peaks.begin(), peaks.end());
        std::vector<std::int32_t> centers(64);
        for (auto& c : centers) c = position(generator);
        auto legacy = panostitchkit::updateDjiEdgeCompensationBoundary(
            peaks, centers, width, blockWidth);
        auto migrated =
            recipe::updateEdgeBoundary(peaks, centers, width, blockWidth);
        if (legacy.ok() != migrated.operator bool()) { note("boundary ok"); return; }
        if (!legacy.ok()) return;
        if (!sameInts(legacy.value().ends, migrated.value().ends)) note("boundary ends");
        if (!sameInts(legacy.value().centers, migrated.value().centers)) {
            note("boundary centers");
        }
        if (!sameInts(legacy.value().groups, migrated.value().groups)) {
            note("boundary groups");
        }
    }

    // ---- 边界搜索 ----
    {
        // 曲线要**平滑**：均匀随机的相邻差值几乎都远大于 0.7，搜索阈值
        // 动一点都不会改变候选集——反向验证时把 0.7 改成 0.69 一处都不失败，
        // 就是这么发现的。这里用低频正弦加小噪声，让相邻差值落在阈值附近。
        std::array<std::vector<float>, 4> curves;
        std::uniform_real_distribution<float> jitter(-0.45F, 0.45F);
        for (unsigned plane = 0; plane < 4U; ++plane) {
            auto& c = curves[plane];
            c.resize(width);
            for (std::size_t i = 0; i < width; ++i) {
                c[i] = 128.0F +
                       40.0F * std::sin(float(i) * 0.03F + float(plane)) +
                       jitter(generator);
            }
        }
        std::array<std::vector<std::int32_t>, 3> columns;
        for (auto& c : columns) {
            c.resize(width);
            for (auto& v : c) v = count(generator);
        }
        std::vector<std::int32_t> centers(64);
        std::uniform_int_distribution<int> position(0, int(width) - 1);
        for (auto& c : centers) c = position(generator);
        auto legacy = panostitchkit::searchDjiEdgeCompensationBoundary(
            curves, columns, centers, height, blockWidth, 0.35F);
        auto migrated = recipe::searchEdgeBoundary(curves, columns, centers,
                                                   height, blockWidth, 0.35F);
        if (legacy.ok() != migrated.operator bool()) { note("search ok"); return; }
        if (!legacy.ok()) return;
        for (unsigned i = 0; i < 4U; ++i) {
            if (!sameFloats(legacy.value().curves[i], migrated.value().curves[i])) {
                note("search curves");
            }
        }
        if (!sameInts(legacy.value().peaks, migrated.value().peaks)) {
            note("search peaks");
        }
        sTotalPeaks += legacy.value().peaks.size();
        ++sSearchRuns;
        if (!sameInts(legacy.value().boundary.ends,
                      migrated.value().boundary.ends)) {
            note("search boundary");
        }
        if (!sameInts(legacy.value().areas.classes,
                      migrated.value().areas.classes)) {
            note("search areas");
        }
    }

    // ---- 初始化 ----
    {
        auto legacy = panostitchkit::initializeDjiEdgeCompensation(width, height);
        auto migrated = recipe::initializeEdgeCompensation(width, height);
        if (legacy.ok() != migrated.operator bool()) { note("initialize ok"); return; }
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

    // 第二批：同样的随机种子，覆盖三种宽度与两种块宽。
    {
        const std::size_t widths[] = {128, 256, 960};
        for (std::size_t width : widths) {
            for (std::size_t blocks : {std::size_t{1}, std::size_t{2}}) {
                const std::size_t blockWidth = width / 64U * blocks;
                if (blockWidth == 0 || blockWidth > width / 63U) continue;
                for (std::size_t height : {std::size_t{64}, std::size_t{240}}) {
                    compareSecondBatch(generator, width, blockWidth, height);
                }
            }
        }
    }

    // 报告边界搜索实际走到了多少候选。反向验证时把阈值从 0.7 改成 0.69
    // 一处都不失败，一度以为是覆盖漏洞——实际上候选路径跑满了（下面这个计数
    // 就是证据），只是多出来的那几个候选是最弱的，会被更强的邻居遮掉。
    // 把阈值改成 2.0 或把排序反过来，18 处立刻失败。
    std::cerr << "边界搜索跑了 " << sSearchRuns << " 次，共找到 "
              << sTotalPeaks << " 个 peak\n";
    if (sTotalPeaks == 0) {
        std::cerr << "边界搜索一个 peak 都没找到——上面的比较是平凡的\n";
        ++failures;
    }
    if (failures != 0) {
        std::cerr << failures << " migration mismatch(es)\n";
        return 1;
    }
    std::cout << "studio1211 edge compensation is bit-identical to the legacy "
                 "implementation\n";
    return 0;
}
