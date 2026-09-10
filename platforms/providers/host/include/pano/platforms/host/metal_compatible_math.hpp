#pragma once

// 与 Metal 逐位一致的浮点运算。
//
// GPU 的 `fast::divide` 不是 IEEE 除法：它有自己的近似与舍入。CPU 路径想
// 和 Metal 路径给出同一张成片，就必须复现它，而不是用精确除法"更准一点"
// ——更准的那条路径会在接缝过渡带上与 GPU 结果错开一个量化级。
//
// 修正表是从实测 M1 Max 反推得到的资产，无法由公式重建
// （见 docs/validation/behavior-baseline.md 的"无法重建的资产"）。
// 它按 mantissa 索引、每个 mantissa 占 2 bit，只在实现文件里展开，
// 不通过本头文件泄漏给调用方。

namespace pano::platforms::host {

// 复现 Metal 的 fast reciprocal，适用于结果仍是正常数的正常输入。
//
// 指数缩放只在 2..252 验证过。范围之外返回 NaN 而不是外推：外推会给出
// 看起来合理、但与 GPU 不符的值，那种差异到成片上才会暴露。
// ±0 返回同号无穷，与 fast::divide 一致。
float metalFastReciprocal(float input);

}  // namespace pano::platforms::host
