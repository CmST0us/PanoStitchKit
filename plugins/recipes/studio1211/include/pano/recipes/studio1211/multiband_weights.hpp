#pragma once

// studio1211 配方的多频带融合权重。
//
// 这些权重决定接缝两侧如何过渡。它们是复刻自参考实现的**数值行为**，
// 不是"看起来合理的过渡曲线"：夹取顺序、区间修复的分支、以及 floor/fmin
// 的先后都会改变最低位，而最低位在长序列上累积成可见的接缝亮度跳变。
//
// 因此这里逐字保留原有的运算顺序，并在迁移测试中与旧实现逐位对照。
// 想改进过渡曲线是另一件事，属于新配方版本，不能就地改写既有参考语义。

#include <cstddef>
#include <cstdint>

namespace pano::recipes::studio1211 {

// 逐像素融合权重。image_l 是上方（先投影）的 warp 视图，image_r 是下方。
struct MultiBandWeights {
    float lowImageR = 0.0F;
    float highImageR = 0.0F;
    float highFrequencyScale = 1.0F;
};

// 非 seam 路径的权重构造。参考实现使用 bandStep = 2。
MultiBandWeights multiBandLowHighWeights(std::int32_t imageLLastValidRow,
                                         std::int32_t imageRFirstValidRow,
                                         std::size_t panoramaHeight,
                                         std::size_t row,
                                         std::int32_t bandStep = 2) noexcept;

// seam 居中路径的权重构造。低频带最宽 110 行，高频带宽 bandStep 行。
MultiBandWeights multiBandSeamLowHighWeights(std::int32_t imageLLastValidRow,
                                             std::int32_t imageRFirstValidRow,
                                             std::int32_t seamY,
                                             std::size_t panoramaHeight,
                                             std::size_t row,
                                             std::int32_t bandStep = 2) noexcept;

// 线性融合的主图权重。
//
// 非 seam 路径把重叠区的中间一半作为过渡带；seam 路径以接缝行为中心取
// 110 行，两端各留 5% 余量——和接缝混合核用的是同一套几何。
float novelLinearMasterWeight(std::int32_t imageLLastValidRow,
                              std::int32_t imageRFirstValidRow,
                              std::size_t panoramaHeight,
                              std::size_t row) noexcept;

float seamLinearMasterWeight(std::int32_t imageLLastValidRow,
                             std::int32_t imageRFirstValidRow,
                             std::int32_t seamY, std::size_t panoramaHeight,
                             std::size_t row) noexcept;

// 与 novelLinearMasterWeight 同一条曲线，但把过渡带再收进画面中部的
// [0.35H, 0.65H]。
//
// 窄化的两行**顺序不能交换**：`narrowedBegin` 取 `min(lowerLimit, end - 1)`，
// `narrowedEnd` 取 `max(upperLimit, narrowedBegin + 1)`——后者依赖前者。交换之后
// 在过渡带本就很窄时会得到 begin > end，权重变成负数或除零，而那不报错。
//
// 另：`int32_t(float(delta) * 0.5F)` 逐字来自 AIR，但它**不承重**——C++ 的整数
// 除法同样向零截断，两者在 |delta| ≤ 2×10⁶ 内一处都不差，首个分叉在
// delta = 2²⁴ + 3（那时 `float(delta)` 自己已经舍入）。保留写法是逐字搬运的规则，
// 不是因为它改变结果。详见 tests/test_migration_blend_weights.cpp。
float novelLinearShrinkMasterWeight(std::int32_t imageLLastValidRow,
                                    std::int32_t imageRFirstValidRow,
                                    std::size_t panoramaHeight,
                                    std::size_t row) noexcept;

}  // namespace pano::recipes::studio1211
