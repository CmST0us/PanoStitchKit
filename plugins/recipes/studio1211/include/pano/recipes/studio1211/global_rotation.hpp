#pragma once

// 全景后置渲染的全局旋转矩阵合成。
//
// 3×3 单精度矩阵在这里刻意规定为**行主序**（`values[row * 3 + column]`），
// 好让 Metal 的列向量布局与 GLKMatrix3 的转置约定都不泄漏到调用方。渲染时按
// 数学意义计算 `direction = M * direction`。
//
// 与 `eis_rotation.hpp` 的 `EisRotation3d`（行主序 double）和 `EisMatrix4`
// （列主序 float）都不是同一个类型——这三者混用过一次就会调半天，所以名字和
// 注释都写死。

#include <array>
#include <cstddef>

#include "pano/core/result.hpp"
#include "pano/recipes/studio1211/eis_rotation.hpp"

namespace pano::recipes::studio1211 {

struct GlobalRotation3 {
    std::array<float, 9> values{
        1.0F, 0.0F, 0.0F,
        0.0F, 1.0F, 0.0F,
        0.0F, 0.0F, 1.0F,
    };

    float operator()(std::size_t row, std::size_t column) const noexcept {
        return values[row * 3U + column];
    }
};

// 复现 PanoRenderer 的正式全局矩阵链：
//   A = DirectionLock * EisAndHorizontal
//   M = (Cᵗ * A * C)ᵗ
//   B = Ry(-π/2)，其中 cos(π/2) 保留产品的 float 常量
//   result = userRotation * M * B
// 其中 C = [[0,0,1],[0,-1,0],[1,0,0]]。
//
// 两个 EisMatrix4 虽然按列主序保存，但会先按其数学行列值读取；返回值始终是
// 明确的行主序。
//
// B 是 MLTEisCylinderNode / FisheyeToCylinderEisPipeline **无条件**传给后置
// sphereRotate 的固定 cylinder 坐标基，不是用户 Euler，也**不能**放到 M 左侧。
Result<GlobalRotation3> composeGlobalRotation(
    const EisMatrix4& directionLock,
    const EisMatrix4& eisAndHorizontal,
    const GlobalRotation3& userRotation = {});

}  // namespace pano::recipes::studio1211
