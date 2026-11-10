// SPDX-License-Identifier: LicenseRef-Proprietary

//! 光流管线内部使用的图像与光流表示。
//!
//! 与 provider 的 `ImageSpan` / `FlowSpan` 分开：这条管线里十几个内部核靠这两个
//! 表示串联，换掉它们等于把每一处采样、每一次通道换算重新推导一遍。
//! 边界上转换一次即可。
//!
//! 视图以切片持有像素；`validate()` 除 C++ 版本的检查外还确认切片足以容纳全部行，
//! 校验通过后内部核可以直接按下标访问。

use pano_contracts::ChannelOrder;
use pano_core::{Error, ErrorCode, Result, Status, domain};

/// 内部像素格式就是契约层的通道顺序。
pub type PixelFormat = ChannelOrder;

/// 每像素的分量数；不支持的格式返回 0。
#[must_use]
pub const fn channel_count(format: PixelFormat) -> usize {
    match format {
        ChannelOrder::R => 1,
        ChannelOrder::Rgb => 3,
        ChannelOrder::Rgba | ChannelOrder::Bgra => 4,
        _ => 0,
    }
}

/// 该格式是否带 alpha。
#[must_use]
pub const fn has_alpha(format: PixelFormat) -> bool {
    matches!(format, ChannelOrder::Rgba | ChannelOrder::Bgra)
}

/// 逻辑 R/G/B/A 通道号换算成内存中的分量号。
#[must_use]
pub const fn logical_channel_index(format: PixelFormat, logical: usize) -> usize {
    pano_provider_host::channel_index(format, logical)
}

fn error(code: ErrorCode, message: &str) -> Error {
    Error::new(domain::CONTRACTS, code, message)
}

/// 只读的内部图像视图。
#[derive(Clone, Copy, Debug)]
pub struct View<'a> {
    /// 像素字节。
    pub data: &'a [u8],
    /// 宽（像素）。
    pub width: usize,
    /// 高（行）。
    pub height: usize,
    /// 相邻行首的字节间距。
    pub row_stride: usize,
    /// 像素格式。
    pub format: PixelFormat,
}

impl<'a> View<'a> {
    /// 第 `y` 行起的字节。
    #[must_use]
    pub fn row(&self, y: usize) -> &'a [u8] {
        &self.data[y * self.row_stride..]
    }

    /// 校验布局。
    ///
    /// # Errors
    ///
    /// 图像为空、格式不受支持或行跨度不足返回 [`ErrorCode::InvalidArgument`]；地址计算
    /// 溢出或切片长度不足返回 [`ErrorCode::OutOfBounds`]。
    pub fn validate(&self) -> Status {
        let channels = channel_count(self.format);
        if self.data.is_empty() || self.width == 0 || self.height == 0 || channels == 0 {
            return Err(error(
                ErrorCode::InvalidArgument,
                "光流输入图像为空或格式不受支持",
            ));
        }
        if self.width > usize::MAX / channels {
            return Err(error(ErrorCode::OutOfBounds, "光流输入的行宽计算溢出"));
        }
        let tight = self.width * channels;
        if self.row_stride < tight {
            return Err(error(
                ErrorCode::InvalidArgument,
                "行跨度小于一行紧密排列像素所需字节数",
            ));
        }
        if self.height > 1 && self.row_stride > (usize::MAX - tight) / (self.height - 1) {
            return Err(error(ErrorCode::OutOfBounds, "光流输入的末行地址计算溢出"));
        }
        // 切片必须容纳到末行最后一个像素；C++ 的裸指针由调用方保证这一点。
        if self.data.len() < self.row_stride * (self.height - 1) + tight {
            return Err(error(
                ErrorCode::OutOfBounds,
                "光流输入图像的数据长度不足以容纳全部行",
            ));
        }
        Ok(())
    }
}

/// 内部光流场视图：行跨度以分量计。
#[derive(Clone, Copy, Debug, Default)]
pub struct FlowView<'a> {
    /// 分量数据。
    pub data: &'a [f32],
    /// 宽（采样点）。
    pub width: usize,
    /// 高（行）。
    pub height: usize,
    /// 以 `f32` 计的行跨度。
    pub row_stride: usize,
}

impl<'a> FlowView<'a> {
    /// 第 `y` 行起的分量。
    #[must_use]
    pub fn row(&self, y: usize) -> &'a [f32] {
        &self.data[y * self.row_stride..]
    }

    /// 校验布局。
    ///
    /// # Errors
    ///
    /// 光流场为空、布局不自洽或切片长度不足时返回 [`ErrorCode::InvalidArgument`]。
    pub fn validate(&self) -> Status {
        let invalid = || error(ErrorCode::InvalidArgument, "光流场为空或布局不自洽");
        if self.data.is_empty()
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
            Some(required) if required <= self.data.len() => Ok(()),
            _ => Err(invalid()),
        }
    }
}

/// 拥有存储的内部光流场。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Flow {
    /// 宽（采样点）。
    pub width: usize,
    /// 高（行）。
    pub height: usize,
    /// 以 `f32` 计的行跨度。
    pub row_stride: usize,
    /// 分量数据。
    pub values: Vec<f32>,
}

impl Flow {
    /// 只读视图。
    #[must_use]
    pub fn view(&self) -> FlowView<'_> {
        FlowView {
            data: &self.values,
            width: self.width,
            height: self.height,
            row_stride: self.row_stride,
        }
    }

    /// 校验布局与存储大小。
    ///
    /// # Errors
    ///
    /// 布局不自洽返回 [`ErrorCode::InvalidArgument`]；存储小于布局返回
    /// [`ErrorCode::OutOfBounds`]。
    pub fn validate(&self) -> Status {
        // 先做 C++ 视图校验里与存储无关的那部分，再查存储大小：视图校验还会看切片长度，
        // 直接调用会把存储不足误报成布局错误。
        if self.width == 0
            || self.height == 0
            || self.width > usize::MAX / 2
            || self.row_stride < self.width * 2
        {
            return Err(error(ErrorCode::InvalidArgument, "光流场为空或布局不自洽"));
        }
        let required = self.row_stride.checked_mul(self.height);
        if required.is_none_or(|required| self.values.len() < required) {
            return Err(error(
                ErrorCode::OutOfBounds,
                "owning flow storage is smaller than its layout",
            ));
        }
        self.view().validate()
    }
}

/// 内部拥有像素的紧密排列图像。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Image {
    /// 宽（像素）。
    pub width: usize,
    /// 高（行）。
    pub height: usize,
    /// 行跨度（字节）。
    pub row_stride: usize,
    /// 像素格式。
    pub format: PixelFormat,
    /// 像素字节。
    pub pixels: Vec<u8>,
}

impl Default for Image {
    fn default() -> Self {
        Self {
            width: 0,
            height: 0,
            row_stride: 0,
            format: ChannelOrder::Rgba,
            pixels: Vec::new(),
        }
    }
}

impl Image {
    /// 只读视图。
    #[must_use]
    pub fn view(&self) -> View<'_> {
        View {
            data: &self.pixels,
            width: self.width,
            height: self.height,
            row_stride: self.row_stride,
            format: self.format,
        }
    }

    /// 第 `y` 行起的可写字节。
    #[must_use]
    pub fn row_mut(&mut self, y: usize) -> &mut [u8] {
        let start = y * self.row_stride;
        &mut self.pixels[start..]
    }

    /// 按尺寸与格式分配一张全零图像。
    ///
    /// # Errors
    ///
    /// 尺寸或格式无效返回 [`ErrorCode::InvalidArgument`]；分配大小溢出返回
    /// [`ErrorCode::OutOfBounds`]。
    pub fn allocate(width: usize, height: usize, format: PixelFormat) -> Result<Self> {
        let channels = channel_count(format);
        if width == 0 || height == 0 || channels == 0 || width > usize::MAX / channels {
            return Err(error(
                ErrorCode::InvalidArgument,
                "光流输出图像尺寸或像素格式无效",
            ));
        }
        let stride = width * channels;
        if height > usize::MAX / stride {
            return Err(error(ErrorCode::OutOfBounds, "光流输出图像分配大小溢出"));
        }
        Ok(Self {
            width,
            height,
            row_stride: stride,
            format,
            pixels: vec![0; stride * height],
        })
    }
}
