#pragma once

// 边缘补偿的块级链路。
//
// 与常规补偿的关键差别：这里的增益是**有符号偏移**，不是乘性增益。
// 因此中性值是 0 而不是 1，extent <= 1 时导出零偏移而不是单位增益。
//
// 本头只覆盖不需要图像视图的块级部分；需要逐像素采样的入口仍在旧实现里。

#include <array>
#include <cstdint>
#include <vector>

#include "pano/core/result.hpp"

namespace pano::recipes::studio1211 {

// 1.2.11 intiRndShader 的一个 R32Float texel。坐标作为原生三轮 Loki
// 生成器的种子；**uint32 运算的回绕是有意的**，不是溢出缺陷。
float edgeCompensationRandomTexel(std::uint32_t x, std::uint32_t y) noexcept;

// 六个块偏移：左 Y、右 Y、左 Cr、右 Cr、左 Cb、右 Cb。
struct EdgeCompensationBlocks {
    std::array<std::vector<float>, 6> gains;
    std::vector<std::int32_t> ends;
    std::vector<std::int32_t> overlapValid;
    std::vector<std::int32_t> classes;
};

struct EdgeCompensationColumns {
    // 交错的 Y/Cr/Cb：左/右正向，左/右反向。
    std::array<std::vector<float>, 4> expanded;
    std::array<std::vector<float>, 4> filtered;
    // 与块偏移同样的六平面顺序；extent <= 1 时导出零偏移。
    std::array<std::vector<float>, 6> gains;
};

Result<EdgeCompensationColumns> extendEdgeGains(
    const EdgeCompensationBlocks& blocks, std::size_t dspWidth,
    std::size_t renderWidth, float extent);

// 以下两个例程**总是处理恰好 64 个块**——这是参考实现的固定几何，
// 不是可配置的参数。
Result<std::array<std::vector<float>, 6>> removeEdgeOutliers(
    const EdgeCompensationBlocks& blocks);

struct EdgeCompensationSpatialStatistics {
    // 64 块 × 16 个归一化 bin。
    std::array<std::vector<float>, 2> histogram;
    std::vector<std::int32_t> groups;
};

Result<std::array<std::vector<float>, 6>> smoothEdgeBlocks(
    const std::array<std::vector<float>, 6>& gains,
    const EdgeCompensationSpatialStatistics& statistics,
    float yStrength = 0.8F, float chromaStrength = 0.35F);

struct EdgeCompensationHistory {
    std::array<std::vector<float>, 2> yGains;
    std::array<std::vector<float>, 2> histogram;
    std::vector<float> similarity;
    std::vector<std::int32_t> classes;
};

struct EdgeCompensationScratch {
    std::vector<float> similarity;
    // 只清空前 64 × 16 个 word。
    std::array<std::vector<std::uint32_t>, 2> histogram;
    std::array<std::vector<std::uint32_t>, 3> columns;
};

// 先保存历史，再重置逐帧统计。不推进调用方的首帧标志。
// 校验失败时不修改任何输入。
Status refreshEdgeHistory(EdgeCompensationBlocks& blocks,
                          EdgeCompensationSpatialStatistics& statistics,
                          EdgeCompensationScratch& scratch,
                          EdgeCompensationHistory& history, bool firstFrame);

struct EdgeCompensationTemporalOptions {
    bool firstFrame = false;
    float strength = 0.8F;
    // 参考实现在回绕候选直方图下标之前会读取 overlapValid[-1]。
    // 显式的哨兵值让这次本来未定义的读取可复现。
    std::int32_t precedingOverlap = 0;
};

struct EdgeCompensationTemporalGains {
    std::array<std::vector<float>, 6> gains;
    EdgeCompensationHistory history;
};

Result<EdgeCompensationTemporalGains> smoothEdgeTemporalGains(
    const EdgeCompensationBlocks& blocks,
    const EdgeCompensationSpatialStatistics& statistics,
    const EdgeCompensationHistory& history, const std::vector<float>& peakMass,
    EdgeCompensationTemporalOptions options = {});

Result<std::array<std::vector<float>, 6>> interpolateEdgeGains(
    const EdgeCompensationBlocks& blocks,
    const EdgeCompensationSpatialStatistics& statistics,
    const std::vector<std::int32_t>& previousClasses,
    const std::vector<std::int32_t>& centers, std::size_t dspWidth);

struct EdgeCompensationPostprocessed {
    EdgeCompensationBlocks blocks;
    EdgeCompensationHistory history;
    EdgeCompensationColumns columns;
};

Result<EdgeCompensationPostprocessed> postprocessEdgeGains(
    const EdgeCompensationBlocks& blocks,
    const EdgeCompensationSpatialStatistics& statistics,
    const EdgeCompensationHistory& history,
    const std::vector<std::int32_t>& centers,
    const std::vector<float>& peakMass, std::size_t dspWidth,
    std::size_t renderWidth, float extent,
    EdgeCompensationTemporalOptions options = {});

struct EdgeCompensationAreas {
    std::vector<std::int32_t> overlapValid;
    std::vector<std::int32_t> classes;
    std::vector<std::int32_t> previousClasses;
    std::vector<float> mismatch;
};

// 64 个块结束位置，三个有符号的列计数缓冲。
// **退化的除法会在 mismatch 里产生 NaN，这是保留的行为**——参考实现如此，
// 下游据此判断该块不可用。
Result<EdgeCompensationAreas> classifyEdgeAreas(
    const std::array<std::vector<std::int32_t>, 3>& columns,
    const std::vector<std::int32_t>& ends, std::size_t dspHeight,
    float maskedThreshold = 0.3F);

}  // namespace pano::recipes::studio1211
