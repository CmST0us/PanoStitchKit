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

}  // namespace pano::recipes::studio1211
