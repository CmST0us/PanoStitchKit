// SPDX-License-Identifier: LicenseRef-Proprietary

//! 全局旋转：EIS 施加在整幅全景上的 3×3 姿态修正。
//!
//! 三个后端（host / Metal / GLES）用的是**同一个**矩阵和**同一套**合法性判据，所以它
//! 在契约层。
//!
//! ## 判据是**行列式非退化**，不是"看起来像旋转"
//!
//! 不检查正交性：参考实现允许带缩放的矩阵通过。只要求全部元素有限、且行列式的绝对值
//! 大于 1e-8——退化矩阵会把整幅画面压成一条线，而那在着色器里不报错。

use pano_core::{Error, ErrorCode, Status, domain};

/// 行主序 3×3 矩阵。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GlobalRotation3 {
    /// 行主序元素。默认单位阵：默认构造出来的旋转必须是合法的恒等变换。
    pub values: [f32; 9],
}

impl Default for GlobalRotation3 {
    fn default() -> Self {
        Self {
            values: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        }
    }
}

impl GlobalRotation3 {
    /// 元素 (row, column)。越界时为 `None`。
    #[must_use]
    pub fn get(&self, row: usize, column: usize) -> Option<f32> {
        if row >= 3 || column >= 3 {
            return None;
        }
        self.values.get(row * 3 + column).copied()
    }
}

/// 判据本身：全部有限且行列式绝对值大于 1e-8。
#[must_use]
pub fn finite_non_degenerate_rotation(m: &[f32; 9]) -> bool {
    if m.iter().any(|value| !value.is_finite()) {
        return false;
    }
    let determinant = m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6])
        + m[2] * (m[3] * m[7] - m[4] * m[6]);
    determinant.is_finite() && determinant.abs() > 1.0e-8
}

/// 矩阵有限且非退化；输出尺寸为 0 时**就地**填成输入尺寸。
///
/// 尺寸上界是 u32：kernel 的参数就是 u32，超出的话截断发生在驱动里，表现为几何错乱
/// 而不是错误码。
///
/// # Errors
///
/// 矩阵非法返回 [`ErrorCode::InvalidArgument`]；尺寸为零或超出 u32 返回
/// [`ErrorCode::OutOfBounds`]。
pub fn validate_global_rotation(
    rotation: &GlobalRotation3,
    input_width: usize,
    input_height: usize,
    output_width: &mut usize,
    output_height: &mut usize,
) -> Status {
    const MAXIMUM: usize = u32::MAX as usize;
    if !finite_non_degenerate_rotation(&rotation.values) {
        return Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::InvalidArgument,
            "全局旋转矩阵含非有限值或已经退化",
        ));
    }
    // **先补默认再查上界**：补进来的值也要受同一套上界约束。
    if *output_width == 0 {
        *output_width = input_width;
    }
    if *output_height == 0 {
        *output_height = input_height;
    }
    if input_width == 0
        || input_height == 0
        || input_width > MAXIMUM
        || input_height > MAXIMUM
        || *output_width > MAXIMUM
        || *output_height > MAXIMUM
    {
        return Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::OutOfBounds,
            "全局旋转的尺寸超出 kernel 的 uint32 表示范围",
        ));
    }
    Ok(())
}
