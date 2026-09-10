// 迁移等价性：studio1211 配方的直方图归约、曲线滤波、块划分、区域评估、
// 边界搜索与灰度统计，与旧的 dji* 逐位相同。
//
// 这一段决定横向切块的位置。切法变了后面所有增益都跟着变，因此除了随机
// 扫描，还特意构造**密集等强度候选**——峰值排序没有坐标次序作为平局的
// 第二关键字，等强度候选的相对顺序依赖标准库 sort 的实现。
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
#include "pano/recipes/studio1211/compensation_histogram.hpp"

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

struct Partial {
    std::vector<std::int32_t> validLeft, validRight, matches;
    std::vector<float> gray;
    std::vector<std::int32_t> histogram;
};

Partial makePartial(std::mt19937& generator, std::size_t width,
                    bool flatGray = false) {
    std::uniform_real_distribution<float> unit(0.0F, 1.0F);
    Partial partial;
    partial.validLeft.resize(width);
    partial.validRight.resize(width);
    partial.matches.resize(width);
    partial.gray.resize(width * 4);
    partial.histogram.resize(width * 48);
    for (std::size_t x = 0; x < width; ++x) {
        partial.validLeft[x] = static_cast<std::int32_t>(generator() % 100);
        partial.validRight[x] = static_cast<std::int32_t>(generator() % 100);
        partial.matches[x] = static_cast<std::int32_t>(generator() % 100);
        for (unsigned eye = 0; eye < 2; ++eye) {
            const float count = 1.0F + static_cast<float>(generator() % 64);
            const float mean = flatGray ? 0.5F : unit(generator);
            partial.gray[x * 4 + eye * 2] = mean * count;
            partial.gray[x * 4 + eye * 2 + 1] = count;
        }
        for (std::size_t bin = 0; bin < 48; ++bin) {
            partial.histogram[x * 48 + bin] =
                static_cast<std::int32_t>(generator() % 128);
        }
    }
    return partial;
}

panostitchkit::DjiCompensationHistogram toLegacy(const Partial& p) {
    panostitchkit::DjiCompensationHistogram out;
    out.valid_left = p.validLeft;
    out.valid_right = p.validRight;
    out.matches = p.matches;
    out.gray = p.gray;
    out.histogram = p.histogram;
    return out;
}

pano::recipes::studio1211::CompensationHistogram toMigrated(const Partial& p) {
    pano::recipes::studio1211::CompensationHistogram out;
    out.validLeft = p.validLeft;
    out.validRight = p.validRight;
    out.matches = p.matches;
    out.gray = p.gray;
    out.histogram = p.histogram;
    return out;
}

void compareAll(const Partial& partial, std::size_t height,
                std::size_t blockWidth, float alpha,
                const std::vector<std::int32_t>& centers, const char* label) {
    const auto legacySummary =
        panostitchkit::reduceDjiCompensationHistogram(toLegacy(partial));
    const auto migratedSummary =
        pano::recipes::studio1211::reduceHistogram(toMigrated(partial));
    if (legacySummary.ok() != migratedSummary.hasValue()) {
        note("reduceHistogram success/failure");
        return;
    }
    if (!legacySummary.ok()) return;
    for (unsigned eye = 0; eye < 2; ++eye) {
        if (!sameFloats(legacySummary.value().gray[eye],
                        migratedSummary.value().gray[eye]) ||
            !sameFloats(legacySummary.value().reversed_gray[eye],
                        migratedSummary.value().reversedGray[eye]) ||
            legacySummary.value().histogram[eye] !=
                migratedSummary.value().histogram[eye]) {
            note("reduceHistogram value");
            return;
        }
    }

    // 曲线滤波就地修改，因此各自取副本。
    auto legacyFiltered = legacySummary.value();
    auto migratedFiltered = migratedSummary.value();
    const auto legacyStatus =
        panostitchkit::filterDjiCompensationGrayCurves(legacyFiltered, alpha);
    const auto migratedStatus =
        pano::recipes::studio1211::filterGrayCurves(migratedFiltered, alpha);
    if (legacyStatus.ok() != migratedStatus.hasValue()) {
        note("filterGrayCurves success/failure");
        return;
    }
    if (legacyStatus.ok()) {
        for (unsigned eye = 0; eye < 2; ++eye) {
            if (!sameFloats(legacyFiltered.gray[eye],
                            migratedFiltered.gray[eye]) ||
                !sameFloats(legacyFiltered.reversed_gray[eye],
                            migratedFiltered.reversedGray[eye])) {
                note("filterGrayCurves value");
                return;
            }
        }
    }

    const auto legacyBoundary = panostitchkit::searchDjiCompensationBoundary(
        legacySummary.value(), toLegacy(partial), height, blockWidth, centers,
        alpha);
    const auto migratedBoundary = pano::recipes::studio1211::searchBoundary(
        migratedSummary.value(), toMigrated(partial), height, blockWidth,
        centers, alpha);
    if (legacyBoundary.ok() != migratedBoundary.hasValue()) {
        note("searchBoundary success/failure");
        return;
    }
    if (!legacyBoundary.ok()) return;
    if (legacyBoundary.value().peaks != migratedBoundary.value().peaks) {
        note(label);
        return;
    }
    if (legacyBoundary.value().blocks.ends !=
            migratedBoundary.value().blocks.ends ||
        legacyBoundary.value().blocks.centers !=
            migratedBoundary.value().blocks.centers ||
        legacyBoundary.value().areas.overlap_valid !=
            migratedBoundary.value().areas.overlapValid ||
        !sameFloats(legacyBoundary.value().areas.mismatch,
                    migratedBoundary.value().areas.mismatch) ||
        !sameFloats(legacyBoundary.value().areas.coverage,
                    migratedBoundary.value().areas.coverage)) {
        note("searchBoundary blocks/areas");
        return;
    }

    // 灰度统计消费上面的结果。
    const std::size_t blocks = legacyBoundary.value().blocks.ends.size();
    std::array<std::vector<float>, 2> previous;
    for (auto& channel : previous) channel.assign(blocks, 0.5F);
    const auto legacyGray =
        panostitchkit::calculateDjiCompensationGrayStatistics(
            legacyBoundary.value().filtered, legacyBoundary.value().blocks,
            legacyBoundary.value().areas, blockWidth, previous, 0.35F);
    const auto migratedGray =
        pano::recipes::studio1211::calculateGrayStatistics(
            migratedBoundary.value().filtered, migratedBoundary.value().blocks,
            migratedBoundary.value().areas, blockWidth, previous, 0.35F);
    if (legacyGray.ok() != migratedGray.hasValue()) {
        note("calculateGrayStatistics success/failure");
        return;
    }
    if (!legacyGray.ok()) return;
    if (!sameFloats(legacyGray.value().similarity,
                    migratedGray.value().similarity) ||
        !sameFloats(legacyGray.value().peak_mass,
                    migratedGray.value().peakMass) ||
        !sameFloats(legacyGray.value().spread, migratedGray.value().spread) ||
        legacyGray.value().metadata != migratedGray.value().metadata) {
        note("calculateGrayStatistics value");
        return;
    }
    for (unsigned eye = 0; eye < 2; ++eye) {
        if (!sameFloats(legacyGray.value().means[eye],
                        migratedGray.value().means[eye])) {
            note("calculateGrayStatistics means");
            return;
        }
    }
}

}  // namespace

int main() {
    std::mt19937 generator{0x48495354U};

    const std::size_t widths[] = {64, 120, 480, 960};
    const std::size_t blockWidths[] = {8, 16, 64};
    for (std::size_t width : widths) {
        for (std::size_t blockWidth : blockWidths) {
            for (float alpha : {0.0F, 0.25F, 0.9F, 1.0F}) {
                compareAll(makePartial(generator, width), 96, blockWidth,
                           alpha, {}, "random");
                // 带已初始化中心的分支。
                std::vector<std::int32_t> centers;
                for (std::size_t index = 0; index < 8; ++index) {
                    centers.push_back(
                        static_cast<std::int32_t>(index * width / 8));
                }
                compareAll(makePartial(generator, width), 96, blockWidth,
                           alpha, centers, "with centers");
            }
        }
    }

    // 密集等强度候选：峰值排序没有坐标平局关键字，等强度的相对顺序
    // 依赖标准库 sort 的实现。这是最容易在"整理"中被改掉的地方。
    const std::size_t equalStrengthWidths[] = {120, 480};
    for (std::size_t width : equalStrengthWidths) {
        Partial partial = makePartial(generator, width, true);
        // 构造规律的阶梯，让相邻差值大量相等。
        for (std::size_t x = 0; x < width; ++x) {
            const float step = (x / 4) % 2 == 0 ? 0.0F : 5.0F;
            for (unsigned eye = 0; eye < 2; ++eye) {
                const float count = 10.0F;
                partial.gray[x * 4 + eye * 2] = (100.0F + step) * count / 255.0F;
                partial.gray[x * 4 + eye * 2 + 1] = count;
            }
        }
        compareAll(partial, 96, 16, 0.25F, {}, "equal-strength peaks");
    }

    // 平坦曲线：没有候选峰，全部 center 应当保留。
    compareAll(makePartial(generator, 240, true), 96, 16, 0.25F, {}, "flat");

    // 非法输入两边同样拒绝。
    {
        Partial bad = makePartial(generator, 64);
        bad.gray[0] = std::numeric_limits<float>::quiet_NaN();
        compareAll(bad, 96, 16, 0.25F, {}, "nonfinite");
        Partial badAlpha = makePartial(generator, 64);
        compareAll(badAlpha, 96, 16, 2.0F, {}, "bad alpha");
    }

    if (failures != 0) {
        std::cerr << failures << " migration mismatch(es)\n";
        return 1;
    }
    std::cout << "studio1211 compensation histogram stage is bit-identical to "
                 "the legacy implementation\n";
    return 0;
}
