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

#include "pano/contracts/global_rotation.hpp"
#include <array>
#include <cstddef>

#include "pano/core/result.hpp"
#include "pano/recipes/studio1211/eis_rotation.hpp"
#include "pano/recipes/studio1211/eis_runtime.hpp"

namespace pano::recipes::studio1211 {

// 与 contracts 里那个**逐字相同**，别名过去即可，见
// `pano/contracts/global_rotation.hpp`。
using pano::GlobalRotation3;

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

// 从**已经合成好的** Studio 视图矩阵接着做：把 double 行主序的
// `(Cᵗ·(D·E)·C)ᵗ` 收窄为 float，再按产品顺序组成
// `userRotation * studioView * Ry(-π/2)`。
//
// 与上面那条的区别只在**起点**：那一条从 D 与 E 开始，自己算 `D*E` 与基变换；
// 这一条接的是 `composeStudioViewMatrix` 的产物。逐帧驱动走的是后者——`D*E` 的
// 收窄顺序是契约（先窄到 float 再用 FMA 相乘），让它在两处各算一遍就是留两份
// 可以分叉的事实。
//
// 收窄不了（非有限、超出 float 范围）或退化时**拒绝**，不给一个看起来合法的矩阵。
Result<GlobalRotation3> makeOsmo360GlobalRotation(
    const EisRuntimeMatrix3& studioView,
    const GlobalRotation3& userRotation = {});

}  // namespace pano::recipes::studio1211
