// SPDX-License-Identifier: LicenseRef-Proprietary

//! 光流场的可寻址视图。
//!
//! 每个采样点两个分量（x、y 位移，单位是源图像素）。行跨度以**分量**计，不是像素——一行
//! 是 `width * 2` 个 `f32`。这一点和图像视图不同，混淆会让整个流场错位半行。

use pano_core::{Error, ErrorCode, Status, domain};

/// 只读光流视图。
#[derive(Clone, Copy, Debug, Default)]
pub struct FlowSpan<'a> {
    /// 分量数据。
    pub values: &'a [f32],
    /// 宽（采样点）。
    pub width: usize,
    /// 高（行）。
    pub height: usize,
    /// 以 `f32` 计的行跨度，至少 `width * 2`。
    pub row_stride: usize,
}

impl<'a> FlowSpan<'a> {
    /// 第 `y` 行起的分量。
    #[must_use]
    pub fn row(&self, y: usize) -> &'a [f32] {
        &self.values[y * self.row_stride..]
    }

    /// 采样点 `(x, y)` 的第 `component` 个分量。
    #[must_use]
    pub fn at(&self, x: usize, y: usize, component: usize) -> f32 {
        self.values[y * self.row_stride + x * 2 + component]
    }

    /// 校验布局。
    ///
    /// # Errors
    ///
    /// 布局为空、不自洽或数据不足时返回 [`ErrorCode::InvalidArgument`]。
    pub fn validate(&self) -> Status {
        let invalid = || {
            Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "光流场的布局为空或不自洽",
            )
        };
        if self.values.is_empty()
            || self.width == 0
            || self.height == 0
            || self.width > usize::MAX / 2
            || self.row_stride < self.width * 2
        {
            return Err(invalid());
        }
        let required = self
            .row_stride
            .checked_mul(self.height - 1)
            .and_then(|value| value.checked_add(self.width * 2));
        match required {
            Some(required) if required <= self.values.len() => Ok(()),
            _ => Err(invalid()),
        }
    }
}

/// 自带存储的光流场。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FlowBuffer {
    /// 分量数据。
    pub values: Vec<f32>,
    /// 宽（采样点）。
    pub width: usize,
    /// 高（行）。
    pub height: usize,
    /// 以 `f32` 计的行跨度。
    pub row_stride: usize,
}

impl FlowBuffer {
    /// 紧密排列、全零的光流场。
    #[must_use]
    pub fn zeroed(width: usize, height: usize) -> Self {
        Self {
            values: vec![0.0; width * height * 2],
            width,
            height,
            row_stride: width * 2,
        }
    }

    /// 只读视图。
    #[must_use]
    pub fn span(&self) -> FlowSpan<'_> {
        FlowSpan {
            values: &self.values,
            width: self.width,
            height: self.height,
            row_stride: self.row_stride,
        }
    }
}
