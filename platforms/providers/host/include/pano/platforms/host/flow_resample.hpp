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

// **align_corners** 的双线性重采样。与上面那个 `resizeFlow` 是**两种不同的变换**，
// 不能互相替代。
//
// 差别在采样位置的算式上：
//
//   `resizeFlow`（half_pixel，Metal 的约定）  `x_in = (x_out + 0.5) * W_in/W_out - 0.5`
//   这一个（align_corners，ONNX 的约定）      `x_in = x_out * (W_in - 1)/(W_out - 1)`
//
// 前者的两端会外插（被夹取），后者的两端**精确落在源的两端**——这正是
// "align_corners" 这个名字的含义，也是区分两者最直接的判据。
//
// ## 它为什么存在：D-7，以及它现在的处境
//
// `ordinary-fp16.rknn` 的缺陷归因到四个 `Resize`（`mode=linear`、
// `coordinate_transformation_mode=align_corners`、`scales=[1,1,2,2]`），RKNN 把它们
// 指派到 CPU 而编译仍然返回成功——见 `docs/validation/behavior-baseline.md` §4.2。
// 当时看得见的两条修法里，只有"把这四个算子切出模型、自己上采样"保得住复刻语义，
// 而自己上采样就需要**这一个**函数。
//
// **最后走的是第三条**：那四步在导出时写成两次常量矩阵乘（采样位置与权重与
// align_corners 逐个相同），编译器把它变成转置加 1×1 卷积，整张图留在 NPU 上，
// 于是模型不用切开，产品里也就没有调用这个函数的地方了。留着它是因为
// `export_ordinary_onnx.py::align_corners_matrix` 生成的矩阵必须满足的性质正是
// `provider.host.flow_align_corners` 钉住的那些（两端精确、线性场精确重建、两次 2×
// 不等于一次 4×），而那是一份 C++ 里可运行的陈述。**它不在产品路径上。**
//
// **不要用 `resizeFlow` 代替它。** ROADMAP 一度把代价记成"三个后端都已经有流场
// 重采样"，但那两个（`resizeFlow` 与 `ai_resample`）都是 half_pixel 的输入侧缩放，
// 拿它们顶上就等于悄悄换掉了模型的语义——那是另一条修法（"换一种上采样表达"），
// 而那条的代价正是"不再是复刻"。
//
// `W_out == 1` 时源位置取 0（ONNX 的规定），不是 W_in-1。
Result<FlowBuffer> resizeFlowAlignCorners(FlowSpan flow, std::size_t width,
                                          std::size_t height);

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
