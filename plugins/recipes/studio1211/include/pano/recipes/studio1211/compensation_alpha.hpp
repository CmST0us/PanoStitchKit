#pragma once

// 补偿 alpha 曲线。
//
// 这条曲线决定补偿增益在接缝两侧如何淡入淡出。它由一条幂曲线、一次双向
// 指数平滑和一次归一化构成——三步的顺序和各自的舍入都影响结果。
//
// 曲线本身是可移植实现，使用系统 libm 的 pow/exp。

#include <array>
#include <cstddef>
#include <vector>

#include "pano/core/result.hpp"

namespace pano::recipes::studio1211 {

// 普通构造使用 shape=0.15、exponent_start=2.7、exponent_end=1/45
// （下方的精确 float 字面量）。遮罩的次级曲线用 0.8 与 1/35。
struct CompensationAlphaOptions {
    std::size_t height = 0;
    float extentScale = 1.0F;
    float shape = 0.15F;
    float exponentStart = 2.7F;
    float exponentEnd = 0.02222222276031971F;
};

// 返回长度为 ceil(height * extentScale)。
Result<std::vector<float>> createCompensationAlpha(
    const CompensationAlphaOptions& options);

// 渲染高度分支的遮罩布局。每一对按左/右排列：
// main 含 height 行，caps 含超出的额外范围，secondary 是次级曲线。
struct CompensationAlphaLayout {
    std::array<std::vector<float>, 2> main;
    std::array<std::vector<float>, 2> caps;
    std::array<std::vector<float>, 2> secondary;
};

Result<CompensationAlphaLayout> createCompensationAlphaLayout(
    const CompensationAlphaOptions& options);

}  // namespace pano::recipes::studio1211
