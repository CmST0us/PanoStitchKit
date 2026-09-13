#pragma once

// 归一化坐标的双线性重采样。
//
// ONNX 的 `GridSample`、Core ML MIL 的 `resample`、torch 的 `grid_sample` 是同一个
// 算子。HighPrecision 的 PostProcesser 用它做对齐 warp（那一步十个 `resample`），
// 而 RK3588 的 librknnrt **没有它的 CPU 实现**（板子上 `rknn_init` 直接失败），所以
// 这条路上它必须由我们自己算。
//
// ## 四条约定，每一条都会改变结果而都不会报错
//
//   1. **坐标是 xy 序**，不是 yx：`coordinates[..., 0]` 是横向。接反会把画面转置，
//      而在近似方形的带上那不一定一眼看得出来。
//   2. **归一到 [-1, 1]**（MIL 的 `coordinates_mode = normalized_minus_one_to_one`）。
//   3. `alignCorners` 决定 [-1,1] 映到哪里：为真时映到 `[0, n-1]`（两端精确落在
//      首末像素中心），为假时映到 `[-0.5, n-0.5]`（half-pixel）。两者在 n 较小时
//      差得很明显，而 PostProcesser 两种都用（96×768 那一处为假、全尺寸那一处为真）。
//   4. **越界取零，不是夹取**（`padding_mode = zeros`）。warp 的遮罩正是靠这一条
//      表达无效区：夹取会把边缘像素涂满整个越界区，遮罩就没有了。
//      四个邻居各自判断——一个点可以只有两个邻居在界内。
//
// 张量是 planar `[1, C, H, W]` 的 float，与 `highprecision/tensor.hpp` 的打包一致。

#include <cstddef>
#include <span>
#include <vector>

#include "pano/core/result.hpp"

namespace pano::platforms::host {

struct GridSampleOptions {
    // 见抬头第 3 条。
    bool alignCorners = false;
};

// `source` 是 `[1, channels, height, width]`，`coordinates` 是
// `[1, outHeight, outWidth, 2]`，返回 `[1, channels, outHeight, outWidth]`。
Result<std::vector<float>> gridSampleBilinear(
    std::span<const float> source, std::size_t channels, std::size_t height,
    std::size_t width, std::span<const float> coordinates,
    std::size_t outHeight, std::size_t outWidth,
    GridSampleOptions options = {});

}  // namespace pano::platforms::host
