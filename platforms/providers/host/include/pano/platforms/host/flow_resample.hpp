#pragma once

// AI 光流的重采样与模型输入打包。
//
// 两者都紧贴 Metal 的算术：采样位置用**实测的整数倒数表**算，不是
// `1.0f / n`；半像素偏移显式写成 fma。这里差一个 ulp 就会在某些尺寸上
// 选到相邻的源采样点，光流整体错开一格。

#include <cstddef>
#include <vector>

#include "pano/platforms/host/flow_field.hpp"
#include "pano/platforms/host/image_view.hpp"

namespace pano::platforms::host {

// 双线性重采样到 width × height，并把两个分量分别乘上 scaleX / scaleY。
// 采样点落在源外时夹取到边界，而不是外推。
Result<FlowBuffer> resizeFlow(FlowSpan flow, std::size_t width,
                              std::size_t height, float scaleX, float scaleY);

// 打包成模型输入：3 个平面，每个 960×96，按 R/G/B 顺序。
//
// alpha 不超过 127 的像素留 0——模型把它当作"这里没有内容"。取值刻意写成
// `(byte / 255.f) * 255.f` 而不是直接用 byte：UNORM8 纹理读取先做一次带
// 舍入的除法，用预先算好的倒数相乘会改变模型的输入位型。
Result<std::vector<float>> packModelInput(ImageSpan input);

// 逐列的形变阈值。列上重叠不足 45 行时给 0——那一列没有可信的形变量。
Result<std::vector<float>> calculateWarpThresholds(ImageSpan first,
                                                   ImageSpan second);

}  // namespace pano::platforms::host
