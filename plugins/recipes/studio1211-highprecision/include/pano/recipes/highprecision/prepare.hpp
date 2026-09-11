#pragma once

// HighPrecision 的单眼预处理：两级下采样 + 打包成张量。
//
// 产品的 PreProcess 是**两级**：先 `cv::pyrDown`（显式 floor(W/2) × floor(H/2)、
// BORDER_REFLECT_101、四个字节通道），再 INTER_AREA 缩到 768×96。两级不能合成
// 一级——金字塔那一级带 [1,4,6,4,1] 的可分离滤波，直接 INTER_AREA 到底会得到
// 不同的结果，而那不会报错。
//
// ## 三处会改变结果的细节
//
//   1. **REFLECT_101 不重复边缘像素。** 坐标 -1 映射到 1，不是 0。差一个像素
//      的反射在 768 宽上体现为整条边界的偏移。
//   2. **INTER_AREA 有两条路。** 缩放比是整数时走整数累加（2×2 时还是
//      `(sum+2)>>2` 的定点写法），否则走带权重表的浮点路径。两条路的舍入不同。
//   3. **舍入是 banker's rounding**（.5 向偶数），不是 `+0.5` 截断。
//      OpenCV 的 `cvRound` 就是这样，而"看起来更合理"的写法会在半数边界上差 1。

#include <cstddef>
#include <vector>

#include "pano/core/result.hpp"
#include "pano/platforms/host/image_view.hpp"

namespace pano::recipes::highprecision {

// `cv::pyrDown`：显式 floor(W/2) × floor(H/2)，[1,4,6,4,1] 可分离核，
// BORDER_REFLECT_101，最后一次整数舍入。
Result<platforms::host::ImageBuffer> downsamplePyramid(
    const platforms::host::ImageSpan& image);

// INTER_AREA 缩放。**不做**金字塔滤波——那是上一级的事。
Result<platforms::host::ImageBuffer> resizeArea(
    const platforms::host::ImageSpan& image, std::size_t width = 768,
    std::size_t height = 96);

struct PreparedImage {
    // 缩到 768×96 的四通道图。
    platforms::host::ImageBuffer image;
    // `[1,3,96,768]`，RGB 归一到 [-1,1]。
    std::vector<float> color;
    // `[1,3,96,768]`，重复的 alpha 归一到 [0,1]。
    std::vector<float> mask;
};

// 完整的单眼 PreProcess。
//
// 两个维度都必须撑得起原生的两级下采样（输入 ≥ 1536×192）——**如实拒绝**比
// 补一个产品没有的单级路径诚实。不更新任何时序状态。
Result<PreparedImage> prepareImage(const platforms::host::ImageSpan& image);

}  // namespace pano::recipes::highprecision
