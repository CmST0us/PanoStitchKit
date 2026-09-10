#pragma once

// studio1211 配方的曝光补偿数值核心。
//
// 补偿决定两路交接处的亮度与色度如何对齐。它的失败方式不是崩溃，而是
// 成片上出现一条肉眼可见的亮度台阶——因此这里的运算顺序、fma 位置与夹取
// 边界都是数值契约，逐字保留自参考实现。

#include <array>
#include <cstdint>

namespace pano::recipes::studio1211 {

// Studio 的 Y/Cr/Cb 表示：三个分量都在 0..100，中性色度为 50。
// 这不是任何标准的 YCbCr——range 与偏移都是这条管线自己的约定。
struct YCrCb100 {
    float y = 0.0F;
    float cr = 50.0F;
    float cb = 50.0F;
};

// 归一化 RGB ↔ Studio Y/Cr/Cb 的精确转换。
YCrCb100 rgbToYCrCb100(float red, float green, float blue) noexcept;
std::array<float, 3> yCrCb100ToRgb(const YCrCb100& color) noexcept;

// 单个通道的重叠匹配权重。
struct ChannelSolveWeights {
    float overlapMatch = 0.1F;
    float unityRegularization = 120.0F;
};

struct SolveWeights {
    ChannelSolveWeights y;
    ChannelSolveWeights cr;
    ChannelSolveWeights cb;
};

// 一个水平块的场景测量值，来自两张归一化 24-bin 亮度直方图。
// peakMass 是较小的局部三 bin 峰值质量；spreadMass 是较大的峰距加权质量。
struct SceneMetrics {
    float cosineSimilarity = 1.0F;
    float peakMass = 1.0F;
    float spreadMass = 0.0F;
    // 2 表示直方图状态不可用。
    std::int32_t valid = 1;
    bool boundary = false;
};

// 根据场景测量值选择求解权重。直方图不可用、峰值不足或分散过大时，
// 退回保守权重——保守不等于"随便给个值"，它是一组固定的、已验证的取值。
SolveWeights adjustSolveWeights(const SceneMetrics& metrics) noexcept;

struct ChannelGainPair {
    float upper = 1.0F;
    float lower = 1.0F;
};

// 求解 2×2 正则化重叠匹配系统。
// sampleCount 的四条 lane 依次是：上路全部有效像素、上路重叠区、
// 下路重叠区、下路全部有效像素。
//
// 行列式为零或非有限时返回单位增益，而不是让 inf/NaN 传播进成片。
ChannelGainPair solveChannelGains(const std::array<float, 4>& sampleCount,
                                  float upperOverlapMean,
                                  float lowerOverlapMean,
                                  const ChannelSolveWeights& weights) noexcept;

struct GainBounds {
    float minimum = 1.0F;
    float maximum = 1.0F;
};

// 由块的归一化平均灰度导出的自适应亮度增益边界。
// 这是 CIE-L* 偏移规则，含 0.0001 分母偏置与最终的 [0.5,1] / [1,2] 夹取。
GainBounds luminanceGainBounds(float normalizedMeanGray) noexcept;

}  // namespace pano::recipes::studio1211
