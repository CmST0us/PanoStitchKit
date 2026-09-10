#pragma once

// σ=1.5 高斯模糊的 CPU 基线，逐位对齐 MPS 的实现。
//
// 这不是"一个高斯模糊"，是**那一个**：MPS 用四抽头的线性采样近似
// 十一抽头的核，抽头位置带小数偏移，中间结果落在 RGBA16Float 上并按
// 截断写回。任何一处换成教科书写法都会让结果偏一到两个量化级——
// 而这张模糊图是补偿统计量的输入，偏差会一路传到增益上。
//
// 竖直方向先于水平方向。中间缓冲上下各多一行 halo，因为水平抽头会
// 读到相邻行的采样。

#include "pano/platforms/host/image_view.hpp"

namespace pano::platforms::host {

// 输入必须带 alpha；四个通道都被模糊，alpha 不作特殊处理——MPS 也不。
Result<ImageBuffer> blurGaussian15(ImageSpan input);

}  // namespace pano::platforms::host
