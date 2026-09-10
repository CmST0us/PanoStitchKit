#pragma once

// 补偿的后处理链。
//
// 顺序是：插值无效块 → 剔除离群 → 时域平滑 → 空间平滑 → 展开到列 →
// 列平滑。每一步的输入都是不可变的，更新后的值随返回值给出——就地修改
// 会让"这一步读到的是上一步的结果还是原值"变得依赖调用顺序。
//
// 历史缓冲的刷新**不在**这条链里：它由调用方在整帧成功后单独执行，
// 这样失败的帧不会污染下一帧的历史。

#include <array>
#include <cstdint>
#include <vector>

#include "pano/core/result.hpp"
#include "pano/recipes/studio1211/compensation_gains.hpp"
#include "pano/recipes/studio1211/compensation_histogram.hpp"

namespace pano::recipes::studio1211 {

struct CompensationGainInterpolation {
    CompensationBlockGains gains;
    std::array<std::vector<float>, 2> means;
};

// 可信锚点是 class 1 且带 initialFlags 的块。至少需要两个块——
// 端点修复会读取块 1。
Result<CompensationGainInterpolation> interpolateInvalidGains(
    const CompensationBlockGains& gains, const CompensationGrayStatistics& gray,
    const CompensationBlocks& blocks, const CompensationAreas& areas,
    std::size_t width);

// 邻域读取全部基于不可变快照——边算边改会让结果依赖遍历方向。
// 重叠有效时至少 4 块，任一重叠标志为零时至少 6 块。
Result<CompensationBlockGains> removeGainOutliers(
    const CompensationBlockGains& gains, const CompensationAreas& areas);

struct CompensationTemporalOptions {
    bool firstFrame = false;
    float yScale = 0.7F;
    float chromaScale = 0.4F;
};

// 历史是显式的不可变输入；本阶段不刷新它。
// firstFrame 绕过历史与统计读取。
Result<CompensationBlockGains> smoothTemporalGains(
    const CompensationBlockGains& gains, const CompensationGrayStatistics& gray,
    const CompensationAreas& areas, const CompensationBlockGains& previous,
    const std::array<std::vector<float>, 2>& previousHistogram,
    const CompensationTemporalOptions& options = {});

struct CompensationHistory {
    CompensationBlockGains gains;
    std::array<std::vector<float>, 2> means;
    std::array<std::vector<float>, 2> normalizedHistogram;
    std::vector<float> similarity;
};

// 复制增益/分类/相似度，滤波历史，然后清空已用的当前直方图 bin。
// 不改变首帧标志。**输入非法时所有参数保持不变**——半更新的历史比
// 没更新更难查。
Status refreshHistory(const CompensationBlockGains& gains,
                      CompensationGrayStatistics& gray,
                      CompensationHistogramSummary& summary,
                      CompensationHistory& history, bool firstFrame);

struct CompensationSpatialGains {
    CompensationBlockGains gains;
    std::array<std::vector<float>, 2> means;
};

// 含端点的 Y/均值修复与单位色度。至少需要两个块——端点修复读取块 1 与 n-2。
Result<CompensationSpatialGains> smoothSpatialGains(
    const CompensationBlockGains& gains,
    const std::array<std::vector<float>, 2>& means,
    const CompensationBlocks& blocks);

struct CompensationColumnGains {
    // 四个 RGBA-float 缓冲：左、右、左副本、右副本。
    // 每列含 Y 增益、Cr 增益、Cb 增益、灰度。副本供后续双向滤波使用。
    std::array<std::vector<float>, 4> render;
    std::array<std::vector<float>, 4> dsp;
};

// DSP 输出是可选的；render 与 DSP 使用不同的边缘块宽与灰度混合权重。
// 坐标使用原生的 float 运算。
Result<CompensationColumnGains> extendGains(
    const CompensationBlockGains& gains,
    const std::array<std::vector<float>, 2>& means,
    const CompensationBlocks& blocks,
    const std::array<std::vector<float>, 2>& columnGray,
    std::size_t renderWidth, bool includeDsp);

struct CompensationSmoothedColumns {
    CompensationColumnGains columns;
    // 渲染宽度的平面导出：左 Y/Cr/Cb，然后右 Y/Cr/Cb，以及两张灰度。
    // extent <= 1 时这里导出单位增益，且**不改变**交错的 gains。
    std::array<std::vector<float>, 6> gains;
    std::array<std::vector<float>, 2> gray;
};

// 平滑权重由各自的宽度导出。
Result<CompensationSmoothedColumns> smoothColumnGains(
    const CompensationColumnGains& columns, const CompensationBlocks& blocks,
    const CompensationAreas& areas, const std::vector<std::int32_t>& classes,
    std::size_t dspWidth, float extent);

struct CompensationPostprocessedGains {
    CompensationBlockGains gains;
    std::array<std::vector<float>, 2> means;
    CompensationSmoothedColumns columns;
};

// 完整的后处理序列，**不含**历史刷新——后者由调用方在整帧成功后执行。
// 输入不可变；更新后的均值随返回值给出。
Result<CompensationPostprocessedGains> postprocessGains(
    const CompensationBlockGains& gains, const CompensationGrayStatistics& gray,
    const CompensationBlocks& blocks, const CompensationAreas& areas,
    const CompensationHistory& history,
    const std::array<std::vector<float>, 2>& columnGray,
    std::size_t renderWidth, bool includeDsp, float extent,
    const CompensationTemporalOptions& temporal = {});

// 一帧补偿的完整求解。
//
// 顺序固定：求解权重 → 求解增益 → 后处理 → 刷新历史。历史刷新在最后，
// 且只在前三步全部成功之后——这与 Runtime 的四步状态提交是同一条原则：
// 半帧成功不能污染下一帧。
struct CompensationSolvedFrame {
    CompensationGainFactors factors;
    CompensationPostprocessedGains output;
    CompensationHistory history;
    CompensationGrayStatistics gray;
    CompensationHistogramSummary summary;
};

Result<CompensationSolvedFrame> solveCompensationFrame(
    const CompensationColorStatistics& color,
    const CompensationGrayStatistics& gray, const CompensationBlocks& blocks,
    const CompensationAreas& areas, const CompensationHistory& history,
    const CompensationHistogramSummary& summary, std::size_t renderWidth,
    bool includeDsp, float extent, bool firstFrame);

}  // namespace pano::recipes::studio1211
