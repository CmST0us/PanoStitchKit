// 迁移等价性：studio1211 配方的曝光数值核心与旧的 dji* 函数逐位相同。
//
// 补偿的失败方式不是崩溃，而是成片上两路交接处出现一条肉眼可见的亮度台阶。
// 决定台阶有无的是最低位，因此这里比较 float 位型，并特意在阈值附近密集
// 取样——`adjustSolveWeights` 的分支用 double 加 epsilon 比较，float 阈值
// 两侧的取值会走进不同分支。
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

#include "panostitchkit/exposure.hpp"
#include "pano/recipes/studio1211/exposure.hpp"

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

void compareColor(float r, float g, float b) {
    const auto legacy = panostitchkit::djiRgbToYCrCb100(r, g, b);
    const auto migrated = pano::recipes::studio1211::rgbToYCrCb100(r, g, b);
    if (!sameBits(legacy.y, migrated.y) || !sameBits(legacy.cr, migrated.cr) ||
        !sameBits(legacy.cb, migrated.cb)) {
        note("rgbToYCrCb100");
        return;
    }
    const auto legacyRgb = panostitchkit::djiYCrCb100ToRgb(legacy);
    const auto migratedRgb =
        pano::recipes::studio1211::yCrCb100ToRgb(migrated);
    for (std::size_t index = 0; index < 3; ++index) {
        if (!sameBits(legacyRgb[index], migratedRgb[index])) {
            note("yCrCb100ToRgb");
            return;
        }
    }
}

void compareWeights(float similarity, float peak, float spread,
                    std::int32_t valid, bool boundary) {
    panostitchkit::DjiExposureSceneMetrics legacyMetrics;
    legacyMetrics.cosine_similarity = similarity;
    legacyMetrics.peak_mass = peak;
    legacyMetrics.spread_mass = spread;
    legacyMetrics.valid = valid;
    legacyMetrics.boundary = boundary;

    pano::recipes::studio1211::SceneMetrics migratedMetrics;
    migratedMetrics.cosineSimilarity = similarity;
    migratedMetrics.peakMass = peak;
    migratedMetrics.spreadMass = spread;
    migratedMetrics.valid = valid;
    migratedMetrics.boundary = boundary;

    const auto legacy =
        panostitchkit::djiAdjustExposureSolveWeights(legacyMetrics);
    const auto migrated =
        pano::recipes::studio1211::adjustSolveWeights(migratedMetrics);
    const auto same = [](const panostitchkit::DjiExposureChannelSolveWeights& a,
                         const pano::recipes::studio1211::ChannelSolveWeights&
                             b) {
        return sameBits(a.overlap_match, b.overlapMatch) &&
            sameBits(a.unity_regularization, b.unityRegularization);
    };
    if (!same(legacy.y, migrated.y) || !same(legacy.cr, migrated.cr) ||
        !same(legacy.cb, migrated.cb)) {
        note("adjustSolveWeights");
    }
}

void compareGains(const std::array<float, 4>& counts, float upperMean,
                  float lowerMean, float match, float regularization) {
    panostitchkit::DjiExposureChannelSolveWeights legacyWeights;
    legacyWeights.overlap_match = match;
    legacyWeights.unity_regularization = regularization;
    pano::recipes::studio1211::ChannelSolveWeights migratedWeights;
    migratedWeights.overlapMatch = match;
    migratedWeights.unityRegularization = regularization;

    const auto legacy = panostitchkit::djiSolveExposureChannelGains(
        counts, upperMean, lowerMean, legacyWeights);
    const auto migrated = pano::recipes::studio1211::solveChannelGains(
        counts, upperMean, lowerMean, migratedWeights);
    if (!sameBits(legacy.upper, migrated.upper) ||
        !sameBits(legacy.lower, migrated.lower)) {
        note("solveChannelGains");
    }
}

void compareBounds(float meanGray) {
    const auto legacy =
        panostitchkit::djiExposureLuminanceGainBounds(meanGray);
    const auto migrated =
        pano::recipes::studio1211::luminanceGainBounds(meanGray);
    if (!sameBits(legacy.minimum, migrated.minimum) ||
        !sameBits(legacy.maximum, migrated.maximum)) {
        note("luminanceGainBounds");
    }
}

}  // namespace

int main() {
    std::mt19937 generator{0x4558504fU};
    std::uniform_real_distribution<float> unit(0.0F, 1.0F);

    // 颜色转换：单位立方体内密集取样，加上端点与超范围输入。
    for (int index = 0; index < 20000; ++index) {
        compareColor(unit(generator), unit(generator), unit(generator));
    }
    for (float value : {0.0F, 1.0F, -0.5F, 1.5F}) {
        compareColor(value, value, value);
        compareColor(value, 0.0F, 1.0F);
    }
    compareColor(std::numeric_limits<float>::infinity(), 0.0F, 0.0F);

    // 求解权重：分支阈值附近密集取样。peak 阈值 0.6，spread 阈值
    // 0.25（内部）/0.35（边界），相似度折点 0.45——都要跨过去。
    const float peaks[] = {0.0F, 0.5F, 0.59999F, 0.6F, 0.600001F, 0.7F, 1.0F};
    const float spreads[] = {0.0F, 0.2F, 0.249999F, 0.25F, 0.250001F,
                             0.349999F, 0.35F, 0.350001F, 0.5F};
    const float similarities[] = {-1.0F, 0.0F, 0.44F, 0.45F, 0.46F, 0.9F, 1.0F};
    for (float peak : peaks) {
        for (float spread : spreads) {
            for (float similarity : similarities) {
                for (std::int32_t valid : {0, 1, 2}) {
                    compareWeights(similarity, peak, spread, valid, false);
                    compareWeights(similarity, peak, spread, valid, true);
                }
            }
        }
    }
    // 非有限输入走保守回退。
    const float nan = std::numeric_limits<float>::quiet_NaN();
    compareWeights(nan, 0.8F, 0.1F, 1, false);
    compareWeights(0.9F, nan, 0.1F, 1, false);
    compareWeights(0.9F, 0.8F, nan, 1, false);

    // 增益求解：随机样本数与均值，含退化的零样本与零均值。
    std::uniform_real_distribution<float> count(0.0F, 10000.0F);
    std::uniform_real_distribution<float> mean(0.0F, 100.0F);
    for (int index = 0; index < 5000; ++index) {
        compareGains({count(generator), count(generator), count(generator),
                      count(generator)},
                     mean(generator), mean(generator), 0.1F, 120.0F);
    }
    compareGains({0.0F, 0.0F, 0.0F, 0.0F}, 0.0F, 0.0F, 0.1F, 120.0F);
    compareGains({0.0F, 0.0F, 0.0F, 0.0F}, 50.0F, 50.0F, 0.0F, 0.0F);
    compareGains({1.0F, 1.0F, 1.0F, 1.0F}, 50.0F, 50.0F, 12.5F, 80.0F);
    // 退化系统：行列式为零。
    compareGains({1.0F, 1.0F, 1.0F, 1.0F}, 0.0F, 0.0F, 0.1F, 0.0F);

    // 亮度边界：全区间扫描，含夹取端点与非有限输入。
    for (int index = 0; index <= 20000; ++index) {
        compareBounds(static_cast<float>(index) / 20000.0F);
    }
    for (float value : {-1.0F, 0.0F, 0.0099F, 0.01F, 1.0F, 2.0F, nan,
                        std::numeric_limits<float>::infinity()}) {
        compareBounds(value);
    }

    if (failures != 0) {
        std::cerr << failures << " migration mismatch(es)\n";
        return 1;
    }
    std::cout << "studio1211 exposure core is bit-identical to the legacy "
                 "implementation\n";
    return 0;
}
