#pragma once

// 与 DJI 逐位一致的四元数球面插值。
//
// 放在配方里而不是 `modules/Core`：它不是"一个 slerp"，是**DJI 那个 slerp**。
// 三处写法与教科书不同，而且都影响结果：
//
//   float 中间量   插值参数是 double 传进来的，但角度、正弦与两个权重全部在
//                  **float** 上算。改成 double 会让结果在多数输入上差最后一两位。
//   0.999999 阈值  超过它就退化成线性插值。教科书常用 0.9995；这个阈值不同，
//                  过渡点也就不同。
//   先归一化再插    两端各自归一化之后才判点积符号。顺序换了，接近反向的一对
//                  四元数会走到另一条分支。
//
// 通用的插值将来若要进 Core，应当是**另一个**函数，而不是把这个改宽——这个的
// 职责是复现，不是"正确"。

#include "pano/core/math.hpp"

namespace pano::recipes::studio1211 {

// t 落在 [0, 1] 之外时不夹取：调用方负责。夹取会掩盖上游的索引错误。
Quaternion slerpDjiCompatible(const Quaternion& a, const Quaternion& b,
                              double t) noexcept;

// 与 DJI 一致的归一化。
//
// 与 `Quaternion::normalized()` **不逐位相同**：Core 那个算 `x / magnitude`
// （一次舍入），这个算 `x * (1.0 / length)`（两次）；退化阈值也不同（1e-15 加上
// 非有限值检查，而不是只看是否恰为零）。ViewHold 这条链上每一步都要用它，混用
// 会让姿态在最后一两位上漂开——而那在长序列上会累积。
Quaternion normalizedForDjiViewHold(const Quaternion& q) noexcept;

// 与 DJI 一致的求逆。
//
// 单位四元数的逆**数学上**等于共轭，但旧实现算的是 `conjugate * (1 / |q|²)`，
// 而归一化之后的 `|q|²` 并不保证恰为 1.0。
//
// 实测下来在 ViewHold 这条链上两者**没有可观测的差异**（变异验证：改用
// `conjugate()` 零处失败）。照搬仍然是对的——差异是否出现取决于输入，而"这批输入
// 上没差"证不了"所有输入上都没差"。这里的成本只有几行。
Quaternion inverseForDjiViewHold(const Quaternion& q) noexcept;

// 旋转矩阵 → 四元数，四分支取最大对角元的那条。
//
// 分支选择不是优化：迹接近 -1 时第一条分支的 `sqrt(trace + 1)` 会趋零，除法放大
// 舍入。四条分支的**比较顺序**逐字保留——`rows[0][0] > rows[1][1] && rows[0][0] >
// rows[2][2]` 在两者相等时选后一条，换成 `>=` 会在对称输入上换分支，结果差在最后
// 一两位。
//
// 收尾用 `normalizedForDjiViewHold()`，不是 Core 的 `normalized()`：见上面那条。
Quaternion quaternionFromRotationMatrix(const Matrix3& matrix) noexcept;

// 四元数 → 旋转矩阵，DJI 版。
//
// 与 `Quaternion::toMatrix()` **不逐位相同**，差两处：
//
//   1. 这里**先归一化**（用 `normalizedForDjiViewHold`），Core 那个不归一化。
//      输入不是单位四元数时两者差的不是最后一位，是整个尺度。
//   2. 对角线写作 `1 - 2yy - 2zz`，Core 写作 `1 - 2(yy + zz)`。非对角线的
//      `2a ± 2b` 与 `2(a ± b)` 逐位相同（乘 2 是精确的），只有对角线这条不是。
//
// 实测：随机四元数先归一化之后，仍有约 74% 的旋转结果逐位不同（20 万组）。
//
// **但那点差异在下游被吃掉了。** ViewHold 把旋转后的射线换成 float 源坐标，
// 12 万组随机姿态/射线在 1024×512、4096×2048、15360×7680 三档上一个 float
// 都不差；把这条换回 Core 的 `rotate()` 跑整套对照也是 165/165 通过。
//
// 照搬仍然是对的，理由和 `inverseForDjiViewHold` 那条一样：差异是否浮出来取决于
// 输入，而"这批输入上没差"证不了"所有输入上都没差"。成本与旧实现相同——它同样
// 是逐像素建一次矩阵。
Matrix3 rotationMatrixDjiCompatible(const Quaternion& q) noexcept;

// 用上面那个矩阵旋转一个向量。ViewHold 的射线与 EIS 的水平轴都走这条。
Vector3 rotateDjiCompatible(const Quaternion& q, const Vector3& v) noexcept;

}  // namespace pano::recipes::studio1211
