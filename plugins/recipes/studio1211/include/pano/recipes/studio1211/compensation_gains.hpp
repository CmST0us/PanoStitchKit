#pragma once

// 补偿增益求解。
//
// 这是光度补偿最核心也最密集的一段：它把逐块的灰度/颜色统计变成每个块每个
// 通道的增益。分支多、阈值多，每一个都来自参考实现，不是可调参数。
//
// 两处特别容易在"整理"中被改掉、但会改变成片的地方：
//   - 亮度边界 `bounds` 在块之间**存活**，class 4 会跳过重算；
//   - 均值修正分支对两只眼的 Y 目标都使用**左眼**的边界。
// 这两条都保留原样。

#include <array>
#include <cstdint>
#include <vector>

#include "pano/core/result.hpp"

namespace pano::recipes::studio1211 {

struct CompensationBlocks {
    std::vector<std::int32_t> ends;
    std::vector<std::int32_t> centers;
    std::vector<std::int32_t> peakGroups;
    std::vector<std::int32_t> columnBlocks;
};

struct CompensationAreas {
    // initialFlags 在刷新缓冲后同时携带上一帧的分类（0..4）。
    std::vector<std::int32_t> overlapValid;
    std::vector<std::int32_t> usable;
    std::vector<std::int32_t> initialFlags;
    std::vector<float> mismatch;
    std::vector<float> coverage;
};

struct CompensationGrayStatistics {
    std::array<std::vector<float>, 2> means;
    std::array<std::vector<float>, 2> normalizedHistogram;
    std::vector<float> similarity;
    std::vector<float> peakMass;
    std::vector<float> spread;
    std::vector<std::int32_t> classes;
    // 参考实现的 64 块缓冲：边界、相似度、峰值质量、两个均值、分类。
    // 分类从 metadata[384 + i] 读取，与参考的 adjustGainFactors 一致。
    std::array<std::uint32_t, 448> metadata{};
};

// 哪些块的统计可以信任。
//
// 判据读的是灰度统计的 64 块缓冲：相似度、峰值质量、两个均值之差，
// 外加块分类不能是 4（被判为不可用）。这是**分析**，不是像素工作——
// 所以它在配方里，而颜色统计的像素核在 host provider 里。
//
// 只检查确实被某一列引用到的块。全部 64 个都查会拒绝一些参考实现接受的
// 输入：没有列指向的块，它的 metadata 从来没被读过。
Result<std::array<bool, 64>> trustedColorBlocks(
    const CompensationGrayStatistics& gray, const CompensationBlocks& blocks);

struct CompensationColorStatistics {
    // width * 4 个平面：左全部、左内部、右内部、右全部。
    std::vector<std::int32_t> counts;
    std::vector<float> y;
    std::vector<float> cr;
    std::vector<float> cb;
};

// calcGains 消费的参数对，按 Y/Cr/Cb 顺序。它们是求解器的因子，
// 不是最终的逐列图像增益。
struct CompensationGainFactorChannel {
    std::array<float, 2> baseline;
    std::array<float, 2> peak;
    std::array<float, 2> spread;
};

struct CompensationGainFactorOptions {
    std::array<CompensationGainFactorChannel, 3> channels{{
        {{0.1F, 120.0F}, {12.5F, 80.0F}, {0.01F, 150.0F}},
        {{0.1F, 120.0F}, {1.2F, 100.0F}, {0.1F, 130.0F}},
        {{0.1F, 120.0F}, {1.5F, 100.0F}, {0.1F, 130.0F}},
    }};
    float peakThreshold = 0.6F;
    float spreadThreshold = 0.35F;
};

struct CompensationGainFactors {
    // Y 对、Cr 对、Cb 对；每个向量每块一个值。
    std::array<std::vector<float>, 6> values;
    std::vector<std::int32_t> classes;
};

Result<CompensationGainFactors> adjustGainFactors(
    const CompensationGrayStatistics& gray, const CompensationAreas& areas,
    const CompensationGainFactorOptions& options = {});

struct CompensationGainOptions {
    float peakThreshold = 0.6F;
    float spreadThreshold = 0.35F;
    // 每个区间是 {最小, 最大}；参考配置里最大值在前。
    std::array<float, 2> invalidY{0.75F, 1.2F};
    std::array<float, 2> weakValidY{0.97F, 1.025F};
    std::array<float, 2> invalidChroma{0.975F, 1.025F};
    std::array<float, 2> weakValidChroma{0.985F, 1.015F};
};

struct CompensationBlockGains {
    // 左 Y/Cr/Cb，然后右 Y/Cr/Cb。上一帧的值是显式输入状态。
    std::array<std::vector<float>, 6> values;
    std::vector<std::int32_t> classes;
};

Result<CompensationBlockGains> calculateGains(
    const CompensationColorStatistics& color,
    const CompensationGrayStatistics& gray, const CompensationBlocks& blocks,
    const CompensationAreas& areas, const CompensationGainFactors& factors,
    const CompensationBlockGains& previous,
    const CompensationGainOptions& options = {});

}  // namespace pano::recipes::studio1211
