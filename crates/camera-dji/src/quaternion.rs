// SPDX-License-Identifier: LicenseRef-Proprietary

//! DJI 元数据里四元数的归一化约定。
//!
//! **与 [`Quaternion::normalized`] 不逐位相同**，而且差别不止最后一位：
//!
//! * 算式不同：这里是 `x * (1.0 / length)`（两次舍入），Core 是 `x / magnitude`
//!   （一次）。实测 20 万组随机四元数里约 62% 逐位不同。
//! * **退化时的结果完全不同**：长度不超过 1e-15 或非有限时这里返回单位四元数；
//!   Core 只在长度**恰为零**时返回单位四元数，长度是 1e-16 时它照除不误，得到的
//!   是一个绕 X 轴 180° 的旋转。畸形元数据上这不是末位差异，是朝向反了。
//!
//! 出厂标定与 IMU 外参都必须走这条：它们的取值最终进入 `ViewHold` 与 EIS，而那两条
//! 链上的每一步都按 DJI 的约定复刻。studio1211 配方里有一份等价实现；改动其中一份
//! 时**两边都要改**。

use pano_core::math::Quaternion;

/// 按 DJI 的约定归一化。
#[must_use]
pub fn normalized_dji_compatible(q: Quaternion) -> Quaternion {
    let length = (q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w).sqrt();
    // 非有限（含 NaN）或不大于 1e-15 都是退化。
    if !length.is_finite() || length <= 1.0e-15 {
        return Quaternion::IDENTITY;
    }
    let scale = 1.0 / length;
    Quaternion::new(q.x * scale, q.y * scale, q.z * scale, q.w * scale)
}
