// SPDX-License-Identifier: LicenseRef-Proprietary

//! AI 时序滤波专用的运动量 half 舍入。
//!
//! 只服务于 [`crate::ai_flow`] 的 RGB 差值求和：输入值域窄到可以省掉通用转换器里的次正规
//! 与特殊值分支。通用的 binary16 转换在 `pano_core::half`。

/// 把非负的运动 RGB 和舍入到 binary16，再扩回 `f32`。
///
/// 前置条件：`value == 0` 或 `2^-14 <= value <= 3`。RGBA8 归一化后的 half 差值要么是零，
/// 要么大于 `2^-14`；至多三个绝对差之和仍落在这个区间内，所以既不会出现 half 次正规，
/// 也不会出现特殊值。通用转换器另有实现，不要拿这个替代它。
#[must_use]
pub const fn round_motion_sum(value: f32) -> f32 {
    let bits = value.to_bits();
    // 丢掉 13 位 float 尾数，就近偶数舍入，进位可以一直传到指数。加法按 C++ 的无符号
    // 语义回绕；满足前置条件时不会真的回绕。
    let rounded = bits.wrapping_add(0xfff + ((bits >> 13) & 1)) & !0x1fff;
    f32::from_bits(rounded)
}
