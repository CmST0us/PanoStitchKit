// SPDX-License-Identifier: LicenseRef-Proprietary

//! 补偿输入的批量取值校验（C++ 私有头 `compensation_validation.hpp`）。
//!
//! 谓词累加成计数，不在每个元素上提前退出，编译器因此可以向量化。调用方给出的上界都是
//! 有限值；有序比较本身也会拒绝 NaN 与无穷。
//!
//! 另有几处补偿单元共用的 C++ 标准库语义（`std::clamp` / `std::min` / `std::max`）：
//! 它们对 NaN 与有符号零的取舍与 Rust 的 `f32` 方法不同，数值复刻必须跟随 C++。

/// 每个光度值都在 `[0, maximum]` 内。
#[must_use]
#[cfg(target_arch = "nvptx64")]
use crate::device_prelude::*;
pub fn valid_light_values(values: &[f32], maximum: f32) -> bool {
    let invalid = values.iter().fold(0usize, |invalid, value| {
        invalid + usize::from(!(0.0..=maximum).contains(value))
    });
    invalid == 0
}

/// RGBA 增益列：RGB 在 `[0, 4]` 内；灰度只要求有限，允许为负。
///
/// 长度不是 4 的倍数时，尾部按 RGB 的规则检查。
#[must_use]
pub fn valid_gain_columns(values: &[f32]) -> bool {
    let gain = |value: &f32| usize::from(!(0.0..=4.0).contains(value));
    let chunks = values.chunks_exact(4);
    let tail = chunks.remainder();
    let mut invalid = 0usize;
    for p in chunks {
        invalid += gain(&p[0]);
        invalid += gain(&p[1]);
        invalid += gain(&p[2]);
        invalid += usize::from(!p[3].is_finite());
    }
    for value in tail {
        invalid += gain(value);
    }
    invalid == 0
}

/// C++ `std::clamp(value, low, high)`：`value < low ? low : high < value ? high : value`。
///
/// 与 `f32::clamp` 不同，它不在 `low > high` 或 NaN 边界上 panic，NaN 输入原样返回。
#[must_use]
pub(crate) fn clamp(value: f32, low: f32, high: f32) -> f32 {
    if value < low {
        low
    } else if high < value {
        high
    } else {
        value
    }
}

/// C++ `std::min(a, b)`：`b < a ? b : a`。NaN 与有符号零的取舍跟随它，而不是 `f32::min`。
#[must_use]
pub(crate) fn cpp_min(a: f32, b: f32) -> f32 {
    if b < a { b } else { a }
}

/// C++ `std::max(a, b)`：`a < b ? b : a`。
#[must_use]
pub(crate) fn cpp_max(a: f32, b: f32) -> f32 {
    if a < b { b } else { a }
}
