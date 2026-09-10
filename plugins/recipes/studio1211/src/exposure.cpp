#include "pano/recipes/studio1211/exposure.hpp"

#include <algorithm>
#include <cmath>

namespace pano::recipes::studio1211 {
namespace {

// Rec.601 亮度系数，按参考实现的精确 float 值给出——写成 0.299f 会得到
// 不同的最低位。
constexpr float kRedLuma = 0.29899999499320984F;
constexpr float kGreenLuma = 0.5870000123977661F;
constexpr float kBlueLuma = 0.11400000005960464F;
constexpr float kCrScale = 0.71299999952316284F;
constexpr float kCbScale = 0.56400001049041748F;

float clamp01(float value) noexcept {
    return std::min(std::max(value, 0.0F), 1.0F);
}

// 在"峰值集中"与"场景平坦"两组权重之间做双线性插值。
ChannelSolveWeights interpolateSolveWeights(
    float peakAmount, float sceneAmount, float conservativeMatch,
    float peakMatch, float peakRegularization,
    float conservativeRegularization, float flatMatch,
    float flatRegularization, float globalScale) noexcept {
    const float matchAtPeak =
        std::fma(peakAmount, peakMatch - conservativeMatch, conservativeMatch);
    const float regularizationAtPeak =
        std::fma(peakAmount, peakRegularization - conservativeRegularization,
                 conservativeRegularization);
    return {
        std::fma(sceneAmount, flatMatch - matchAtPeak, matchAtPeak) *
            globalScale,
        std::fma(sceneAmount, flatRegularization - regularizationAtPeak,
                 regularizationAtPeak) * globalScale,
    };
}

}  // namespace

YCrCb100 rgbToYCrCb100(float red, float green, float blue) noexcept {
    const float yNormalized =
        red * kRedLuma + green * kGreenLuma + blue * kBlueLuma;
    return {
        yNormalized * 100.0F,
        (red - yNormalized) * (kCrScale * 100.0F) + 50.0F,
        (blue - yNormalized) * (kCbScale * 100.0F) + 50.0F,
    };
}

std::array<float, 3> yCrCb100ToRgb(const YCrCb100& color) noexcept {
    // 这些字面量是参考实现里出现的确切 float 值，不是 1/100 与 1/0.713
    // 的重新推导——重新推导会在最低位上分叉。
    const float y = color.y * 0.009999999776482582F;
    const float red = y - 0.70126229524612427F + color.cr * 0.014025245793163776F;
    const float blue = y - 0.88652479648590088F + color.cb * 0.017730494961142540F;
    const float green =
        (y - red * kRedLuma - blue * kBlueLuma) * 1.7035775184631348F;
    return {red, green, blue};
}

SolveWeights adjustSolveWeights(const SceneMetrics& metrics) noexcept {
    const SolveWeights fallback{
        {0.1F, 120.0F}, {0.1F, 120.0F}, {0.1F, 120.0F}};
    // 比较在 double 上做并带 epsilon：参考实现如此，直接用 float 比较会在
    // 阈值附近产生不同的分支选择。
    constexpr double kComparisonEpsilon = 1.0e-5;
    constexpr float kMinimumPeakMass = 0.6F;
    constexpr float kBoundaryMaximumSpread = 0.35F;
    constexpr float kInteriorMaximumSpread = 0.25F;

    if (metrics.valid == 2 || !std::isfinite(metrics.cosineSimilarity) ||
        !std::isfinite(metrics.peakMass) || !std::isfinite(metrics.spreadMass) ||
        static_cast<double>(metrics.peakMass - kMinimumPeakMass) <
            kComparisonEpsilon) {
        return fallback;
    }
    const float maximumSpread =
        metrics.boundary ? kBoundaryMaximumSpread : kInteriorMaximumSpread;
    if (static_cast<double>(metrics.spreadMass - maximumSpread) >
        kComparisonEpsilon) {
        return fallback;
    }

    const float peakAmount = clamp01((metrics.peakMass - kMinimumPeakMass) /
                                     (1.0F - kMinimumPeakMass));
    const float normalizedSpread =
        std::min(std::max(metrics.spreadMass, 0.0F), kBoundaryMaximumSpread) /
        kBoundaryMaximumSpread;
    const float spreadPower = std::pow(normalizedSpread, 0.8F);
    const float normalizedSimilarity = (metrics.cosineSimilarity - 0.45F) / 0.45F;
    const float similarityTerm = normalizedSimilarity < 0.0F
        ? 0.3F
        : (1.0F - std::min(normalizedSimilarity, 1.0F)) * 0.3F;
    float sceneAmount = std::fma(spreadPower, 0.7F, similarityTerm);
    float globalScale = 1.0F;
    if (!metrics.boundary) {
        sceneAmount = clamp01(sceneAmount + 0.3F);
        globalScale = 0.8F;
    }

    return {
        interpolateSolveWeights(peakAmount, sceneAmount, 0.1F, 12.5F, 80.0F,
                                120.0F, 0.01F, 150.0F, globalScale),
        interpolateSolveWeights(peakAmount, sceneAmount, 0.1F, 1.2F, 100.0F,
                                120.0F, 0.1F, 130.0F, globalScale),
        interpolateSolveWeights(peakAmount, sceneAmount, 0.1F, 1.5F, 100.0F,
                                120.0F, 0.1F, 130.0F, globalScale),
    };
}

ChannelGainPair solveChannelGains(const std::array<float, 4>& sampleCount,
                                  float upperOverlapMean,
                                  float lowerOverlapMean,
                                  const ChannelSolveWeights& weights) noexcept {
    const float zero = 0.0F;
    const float regularizedUpper =
        std::fma(weights.unityRegularization, sampleCount[1],
                 std::fma(weights.unityRegularization, sampleCount[0], zero));
    const float regularizedLower =
        std::fma(weights.unityRegularization, sampleCount[3],
                 std::fma(weights.unityRegularization, sampleCount[2], zero));
    const float twiceMatch = weights.overlapMatch + weights.overlapMatch;
    const float upperCross = (twiceMatch * sampleCount[1]) * upperOverlapMean;
    const float lowerCross = (twiceMatch * sampleCount[2]) * lowerOverlapMean;
    const float diagonalUpper =
        std::fma(upperCross, upperOverlapMean, regularizedUpper);
    const float diagonalLower =
        std::fma(lowerCross, lowerOverlapMean, regularizedLower);
    const float crossUpperLower = upperCross * lowerOverlapMean;
    const float crossLowerUpper = lowerCross * upperOverlapMean;
    const float determinant = std::fma(diagonalUpper, diagonalLower,
                                       -(crossUpperLower * crossLowerUpper));
    // 退化系统返回单位增益，而不是让 inf/NaN 传播进成片。
    if (determinant == 0.0F || !std::isfinite(determinant)) return {};

    const float upperNumerator = std::fma(crossUpperLower, regularizedLower,
                                          diagonalLower * regularizedUpper);
    const float lowerNumerator = std::fma(crossLowerUpper, regularizedUpper,
                                          diagonalUpper * regularizedLower);
    const float upper = upperNumerator / determinant;
    const float lower = lowerNumerator / determinant;
    if (!std::isfinite(upper) || !std::isfinite(lower)) return {};
    return {upper, lower};
}

GainBounds luminanceGainBounds(float normalizedMeanGray) noexcept {
    if (!std::isfinite(normalizedMeanGray)) return {};
    const float mean = std::min(std::max(normalizedMeanGray, 0.01F), 1.0F);
    // CIE L*：L = 116 * cbrt(Y) - 16。
    const float lightness = std::fma(std::cbrt(mean), 116.0F, -16.0F);
    const float darkness = 1.0F - lightness / 100.0F;
    // 暗部允许更大的增益摆动：同样的绝对误差在暗部更不显眼。
    const float relativeExcursion = std::fma(darkness, 0.1F, 0.05F);
    const float excursion = lightness * relativeExcursion;

    const auto inverseLightness = [](float value) noexcept {
        const float clamped = std::min(std::max(value, 0.0F), 100.0F);
        const float root = (clamped + 16.0F) / 116.0F;
        return (root * root) * root;
    };
    // 0.0001 的分母偏置防止极暗块产生巨大的增益。
    const float denominator = mean + 0.0001F;
    const float minimum = std::min(
        std::max(inverseLightness(lightness - excursion) / denominator, 0.5F),
        1.0F);
    const float maximum = std::min(
        std::max(inverseLightness(lightness + excursion) / denominator, 1.0F),
        2.0F);
    return {minimum, maximum};
}

}  // namespace pano::recipes::studio1211
