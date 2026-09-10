#pragma once

// studio1211 配方的接缝求解与放大。
//
// 接缝是全景图上两路交接的那条线。它的每一处都决定该列取哪一路的像素，
// 因此这里的平局规则、取整方向和边界分支都是数值契约的一部分——
// 差一行在成片上就是一条可见的错位。

#include <cstddef>
#include <cstdint>
#include <vector>

#include "pano/core/result.hpp"

namespace pano::recipes::studio1211 {

// 三邻居动态规划求水平接缝。
//
// cost 是行主序的 height×width 代价矩阵，返回每一列的行号。
//
// 平局规则不是实现细节：除底边前驱分支外，平局保持当前行；底边分支使用
// `<=`，因此平局时改选上方。这两条规则与参考实现一致，改动会让接缝在
// 代价平坦的区域整体偏移。
Result<std::vector<std::int32_t>> findHorizontalSeam(
    const std::vector<float>& cost, std::size_t width, std::size_t height,
    float stepPenalty = 0.1F);

// 把接缝放大到目标网格：X 方向半像素线性插值，Y 方向半像素缩放后最近舍入。
// 半像素偏移来自像素中心约定；省掉它会让接缝整体偏移半个像素。
Result<std::vector<std::int32_t>> upscaleSeamPrecise(
    const std::vector<std::int32_t>& seam, std::size_t sourceWidth,
    std::size_t sourceHeight, std::size_t destinationWidth,
    std::size_t destinationHeight);

// AI Sep 渲染缓冲的专用放大：源网格固定为 48 行 × 120 列。
//
// 缺失或长度不为 120 的接缝**填充中心行**，而不是报错——这是参考实现的
// 行为：AI 推理可能没有产出接缝，此时退化为直线接缝而不是让整帧失败。
Result<std::vector<std::int32_t>> upscaleAiSeamToBuffer(
    const std::vector<std::int32_t>& seam, std::size_t destinationWidth,
    std::size_t destinationHeight);

}  // namespace pano::recipes::studio1211
