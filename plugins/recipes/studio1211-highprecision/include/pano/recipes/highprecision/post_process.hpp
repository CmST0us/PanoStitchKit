#pragma once

// PostProcesser 的 warp，由我们自己算。
//
// ## 为什么要有这一份
//
// Apple 上这一步跑在 Core ML 里（`HighPrecisionInference`）。非 Apple 上没有那条
// 路，而它**也编不上 NPU**：四个 `scatter` 与那一串 `reduce_sum` / `real_div` /
// `logical_not` 在 RKNN 2.3.2 上没有 NPU 目标，而它本来就不是神经网络——166 个算子
// 里没有一个学出来的权重，唯一的"权重"是一个 σ=1.7 的可分离高斯核（见下）。
//
// ## 三套几何只差一档
//
// 产品有三个包（384×3840 / 600×6000 / 768×7680）。**低分辨侧三套都是 96×768**，
// 算子表逐项相同，常量逐位相同；只有最后两次 `resample` 的目标尺寸不同，也就是
// 把网格从 96×768 双线性升到全尺寸时的比例不同（4×5 / 6.25×7.8125 / 8×10）。
// 所以这里一个实现带一个几何参数就够了，不需要三份。
//
// ## 唯一的那个"权重"是算得出来的
//
// 修补遮罩那一步是 `pad(reflect, 4) → 9×9 depthwise conv`。那个核两通道逐位相同、
// 和为 1、秩一（SVD 残差 1.4e-9），可分离因子的对数比差是等差的 −0.34602——
// 也就是一个高斯，σ² = 2.8900002，**σ = 1.7**。用 σ=1.7 重算出来的 9×9 与包里那
// 一份最大差 7.45e-9（相对 1.3e-7），就是 float32 的舍入。所以这里不嵌那 81 个数，
// 而是算出来；`recipe.highprecision.post_processing` 会把算出来的与包里的比一遍。
//
// ## 六次 resample 的四条约定各不相同
//
//   * 四次低分辨的（两次遮罩取整、两次最终遮罩）：half-pixel + **border**
//   * 两次全尺寸的（两张图）：align_corners + **reflection**
//
// 这四个组合在 `platforms/host/grid_sample.hpp` 里都实现了，而三种填充的结果互不
// 相同且都不报错——所以这里把每一处用的是哪一种写在调用点上。

#include <array>
#include <cstddef>
#include <span>
#include <vector>

#include "pano/core/result.hpp"

namespace pano::recipes::highprecision {

// 低分辨侧的几何。三个产品包里它都是这个值，见抬头。
inline constexpr std::size_t kPostLowWidth = 768;
inline constexpr std::size_t kPostLowHeight = 96;

// 遮罩被清零的两条带。**是常量，不是数据相关的下标**：包里那两组 `scatter` 的
// indices 是常量数组，摊开看就是 `mask_lr_00` 的第 70..95 行与 `mask_lr_01` 的
// 第 0..27 行（三个通道都清），updates 全零。
inline constexpr std::size_t kMask00ClearFromRow = 70;
inline constexpr std::size_t kMask01ClearRows = 28;

// 缝隙交叉淡化的宽度。绕回 360° 的那 7 列。
inline constexpr std::size_t kSeamColumns = 7;

struct WarpRequest {
    // `[1,2,96,768]`，两个平面依次是 x、y 位移。
    std::span<const float> flowLow00;
    std::span<const float> flowLow01;
    // `[1,3,height,width]`。
    std::span<const float> imageHigh00;
    std::span<const float> imageHigh01;
    // `[1,3,96,768]`。
    std::span<const float> maskLow00;
    std::span<const float> maskLow01;
    std::size_t width = 0;
    std::size_t height = 0;
};

struct WarpResult {
    // `[1,3,height,width]`。
    std::vector<float> warpedImage00;
    std::vector<float> warpedImage01;
    // `[1,3,96,768]`。
    std::vector<float> warpedMask00;
    std::vector<float> warpedMask01;
};

Result<WarpResult> warpPostProcess(const WarpRequest& request);

struct BlendRequest {
    // warp 的两个输出，`[1,3,height,width]`。产品在这中间施加光度补偿，所以它们
    // **不一定**就是 `warpPostProcess` 刚刚返回的那两张。
    std::span<const float> warpedImage00;
    std::span<const float> warpedImage01;
    // warp 的另外两个输出，`[1,3,96,768]`。
    std::span<const float> warpedMask00;
    std::span<const float> warpedMask01;
    std::size_t width = 0;
    std::size_t height = 0;
};

// 成片，`[1,3,height,width]`。
Result<std::vector<float>> blendPostProcess(const BlendRequest& request);

// 修补遮罩那个 9×9 深度卷积核的一维因子（σ=1.7 的归一化高斯，九抽头）。
// 导出来是为了能对着包里的那一份比——见抬头。
std::array<float, 9> repairKernelTaps();

// blend 那个 3×3 深度卷积核的一维因子。同样是高斯，**σ = 0.8**：可分离
// （SVD 残差 3.7e-9）、三通道逐位相同、和为 1，重算出来的 3×3 与包里那一份
// 最大差 2.98e-8。
std::array<float, 3> blendKernelTaps();

// blend 里那条只随行变化的常量权重（`var_95`）。0..39 行为 1，40..56 行按
// `(57−r)/18` 递减，57 行起为 0。
//
// **它与包里那一份差 1 ulp**：七行上 float32 的最后一位不同，而方向两边都有
// （linspace、累减、逐项相除都试过，没有一种逐位相同），所以那是作者当年的运算
// 顺序，不是一个可以猜出来的闭式。5.96e-8 落在一个混合权重上，对成片的影响是
// 8 位色阶的 1.5e-8——这里因此用闭式，并由用例把这 1 ulp 钉在 1e-7 以内。
std::array<float, kPostLowHeight> blendRowRamp();

}  // namespace pano::recipes::highprecision
