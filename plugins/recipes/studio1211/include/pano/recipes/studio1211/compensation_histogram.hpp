#pragma once

// 补偿的直方图归约、曲线滤波、块划分与区域评估。
//
// 这一段决定"把画面横向切成哪些块"以及"每个块能不能信任"。切法变了，
// 后面所有的增益都跟着变，因此块边界的搜索、抑制半径与排序都逐字保留。
//
// 特别地：候选峰的排序**没有坐标次序作为平局的第二关键字**。等强度候选
// 的相对顺序因此依赖标准库 sort 的实现。参考实现如此，改成稳定排序会
// 改变块划分——这一点由等价对照里的密集等强度用例覆盖。

#include <array>
#include <cstdint>
#include <vector>

#include "pano/core/result.hpp"
#include "pano/recipes/studio1211/compensation_gains.hpp"

namespace pano::recipes::studio1211 {

// 逐列的部分统计。这里只保留向量部分：比较图像本身属于图像采集阶段。
struct CompensationHistogram {
    std::vector<std::int32_t> validLeft;
    std::vector<std::int32_t> validRight;
    std::vector<std::int32_t> matches;
    // 每列：左灰度和/计数、右灰度和/计数；随后是两张 24-bin 直方图。
    std::vector<float> gray;
    std::vector<std::int32_t> histogram;
};

struct CompensationHistogramSummary {
    // 左/右的逐列均值（字节尺度）及其反向副本。
    std::array<std::vector<float>, 2> gray;
    std::array<std::vector<float>, 2> reversedGray;
    // 左/右直方图，各 64 块 × 24 bin。
    std::array<std::vector<std::int32_t>, 2> histogram;
};

Result<CompensationHistogramSummary> reduceHistogram(
    const CompensationHistogram& input);

// 对两条曲线做双向递归滤波：前向曲线更新为双向均值，反向曲线保持在
// 递归后的状态——两者的最终状态不同，不能只算一遍再复制。
Status filterGrayCurves(CompensationHistogramSummary& summary, float alpha);

// centers 同时携带已初始化的先前状态；最后一个 center 被保留，
// 没有峰时全部 center 都保留。
Result<CompensationBlocks> adjustBlocks(
    std::size_t width, std::size_t blockWidth,
    const std::vector<std::int32_t>& centers,
    const std::vector<std::int32_t>& sortedPeaks);

Result<CompensationAreas> evaluateAreas(
    std::size_t height, const std::vector<std::int32_t>& validLeft,
    const std::vector<std::int32_t>& validRight,
    const std::vector<std::int32_t>& matches,
    const std::vector<std::int32_t>& blockEnds);

struct CompensationBoundary {
    CompensationHistogramSummary filtered;
    std::vector<std::int32_t> peaks;
    CompensationBlocks blocks;
    CompensationAreas areas;
};

// 完整的边界搜索序列，含逐帧统计与已初始化的块中心。
// 返回的 filtered 曲线包含反向缓冲的状态。
Result<CompensationBoundary> searchBoundary(
    const CompensationHistogramSummary& summary,
    const CompensationHistogram& partial, std::size_t height,
    std::size_t blockWidth, const std::vector<std::int32_t>& centers,
    float alpha);

// 统计保留上一帧的块均值作为初始累加器。
Result<CompensationGrayStatistics> calculateGrayStatistics(
    const CompensationHistogramSummary& summary,
    const CompensationBlocks& blocks, const CompensationAreas& areas,
    std::size_t blockWidth,
    const std::array<std::vector<float>, 2>& previousMeans,
    float spreadThreshold);

}  // namespace pano::recipes::studio1211
