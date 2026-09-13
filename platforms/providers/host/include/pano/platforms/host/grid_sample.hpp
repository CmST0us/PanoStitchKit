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
//   4. **越界怎么办有三种，而产品用的是后两种。** 这一条我第一次读错了：只看了
//      768×7680 那一包的前两个 `resample` 就以为都是零填充，而实际上 warp 那一步
//      六个 resample 里四个低分辨率的是 `border`（夹取）、两个全尺寸的是
//      `reflection`（镜像），**一个零填充都没有**。三种都实现，因为三种的结果都不同
//      而都不会报错。零填充那一种保留：它是 ONNX 的默认，也是这条 kernel 的
//      预言器覆盖到的那一种。
//
// 张量是 planar `[1, C, H, W]` 的 float，与 `highprecision/tensor.hpp` 的打包一致。

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "pano/core/result.hpp"

namespace pano::platforms::host {

// 越界的采样点怎么取。**三种的结果都不同**，见抬头第 4 条。
enum class GridSamplePadding : std::uint8_t {
    // 界外贡献 0（ONNX 的默认）。
    zeros,
    // 夹到最近的边缘像素。warp 那一步四个低分辨率的 resample 用这个。
    border,
    // 把坐标镜像折回界内。warp 那两个全尺寸的 resample 用这个。
    reflection,
};

struct GridSampleOptions {
    // 见抬头第 3 条。
    bool alignCorners = false;
    GridSamplePadding padding = GridSamplePadding::zeros;
};

// `source` 是 `[1, channels, height, width]`，`coordinates` 是
// `[1, outHeight, outWidth, 2]`，返回 `[1, channels, outHeight, outWidth]`。
Result<std::vector<float>> gridSampleBilinear(
    std::span<const float> source, std::size_t channels, std::size_t height,
    std::size_t width, std::span<const float> coordinates,
    std::size_t outHeight, std::size_t outWidth,
    GridSampleOptions options = {});

// 批量版，写进调用方给的缓冲。
//
// **批不是可有可无的。** NNFlow 的十个相关性查找是 `[288,1,6,48]` 与
// `[1152,1,12,96]`——批到一千多，而每一批只有 9×9 个输出点。逐批调用上面那个
// 版本等于一千多次小分配，而它们要在 RKNN 的自定义算子回调里跑，那是每帧十次
// 的路径。批之间互不影响：每一批各有自己的坐标，所以这里只是外面套一层循环，
// 数值规则与上面完全是同一份代码。
//
// `source` 是 `[batch, channels, height, width]`，`coordinates` 是
// `[batch, outHeight, outWidth, 2]`，`destination` 是
// `[batch, channels, outHeight, outWidth]`。
Status gridSampleBilinearBatch(
    std::span<const float> source, std::size_t batch, std::size_t channels,
    std::size_t height, std::size_t width, std::span<const float> coordinates,
    std::size_t outHeight, std::size_t outWidth, std::span<float> destination,
    GridSampleOptions options = {});

}  // namespace pano::platforms::host
