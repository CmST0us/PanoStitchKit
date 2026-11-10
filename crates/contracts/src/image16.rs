// SPDX-License-Identifier: LicenseRef-Proprietary

//! 16 bit 图像在 host 内存里的具体视图。
//!
//! 与 `image` 的分工：[`crate::ImageDescriptor`] 是**逻辑**描述，刻意不含地址、stride
//! 与原生格式；这里是**具体**的 host 内存布局——数据、行跨度、位型约定。provider 的
//! CPU 侧入口需要后者，而且不止一个 provider 需要，所以它属于契约层。binary16 的两种
//! 舍入仍留在 host provider——那是 GPU 兼容细节，不是布局契约。
//!
//! 行跨度以字节计。视图以切片持有数据，因此除 C++ 版本的尺寸检查外，还检查切片长度
//! 足以容纳全部行：越界在这里是一条错误，而不是一次越界读。

use pano_core::{Error, ErrorCode, Result, Status, domain};

const CHANNELS: usize = 4;
const BYTES_PER_PIXEL: usize = CHANNELS * size_of::<u16>();

/// 视图的公共校验。`label` 是错误信息里的格式名。
fn validate_view(
    data: &[u16],
    width: usize,
    height: usize,
    row_stride: usize,
    label: &str,
) -> Status {
    if data.is_empty() || width == 0 || height == 0 {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::InvalidArgument,
            format!("{label} 图像视图没有数据或尺寸为空"),
        ));
    }
    let Some(tight_row) = width.checked_mul(BYTES_PER_PIXEL) else {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::OutOfBounds,
            format!("{label} 图像紧密行宽计算溢出"),
        ));
    };
    if row_stride < tight_row || row_stride % align_of::<u16>() != 0 {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::InvalidArgument,
            format!("{label} 图像行跨度不足或未按 16 位对齐"),
        ));
    }
    let required = row_stride
        .checked_mul(height - 1)
        .and_then(|value| value.checked_add(tight_row));
    let Some(required) = required else {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::OutOfBounds,
            format!("{label} 图像末行地址计算溢出"),
        ));
    };
    if data.len().saturating_mul(size_of::<u16>()) < required {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::OutOfBounds,
            format!("{label} 图像视图的数据长度不足以容纳全部行"),
        )
        .with("requiredBytes", required)
        .with("actualBytes", data.len().saturating_mul(size_of::<u16>())));
    }
    Ok(())
}

/// 按行宽与行数分配紧密排列的存储，返回 (行跨度, u16 个数)。
fn allocation_size(width: usize, height: usize, label: &str) -> Result<(usize, usize)> {
    if width == 0 || height == 0 || width > usize::MAX / BYTES_PER_PIXEL {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::InvalidArgument,
            format!("{label} 输出图像尺寸无效或行宽溢出"),
        ));
    }
    let stride = width * BYTES_PER_PIXEL;
    let Some(byte_count) = stride.checked_mul(height) else {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::OutOfBounds,
            format!("{label} 输出图像分配大小溢出"),
        ));
    };
    Ok((stride, byte_count / size_of::<u16>()))
}

/// `MTLPixelFormatRGBA16Float` 的可移植 CPU 视图。
///
/// `data` 中每四个 `u16` 依次是 R/G/B/A 的 IEEE 754 binary16 位型，而不是
/// RGBA16Uint/UNORM 码值。
#[derive(Clone, Copy, Debug, Default)]
pub struct Rgba16FloatSpan<'a> {
    /// 位型数据。
    pub data: &'a [u16],
    /// 宽（像素）。
    pub width: usize,
    /// 高（行）。
    pub height: usize,
    /// 行跨度（字节）。
    pub row_stride: usize,
}

impl Rgba16FloatSpan<'_> {
    /// 校验尺寸、行跨度与数据范围。
    ///
    /// # Errors
    ///
    /// 空视图、行跨度不足或未对齐返回 [`ErrorCode::InvalidArgument`]；计算溢出或数据
    /// 不足返回 [`ErrorCode::OutOfBounds`]。
    pub fn validate(&self) -> Status {
        validate_view(
            self.data,
            self.width,
            self.height,
            self.row_stride,
            "RGBA16Float",
        )
    }
}

/// 自带存储的 `RGBA16Float` 图像。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Rgba16FloatBuffer {
    /// 宽（像素）。
    pub width: usize,
    /// 高（行）。
    pub height: usize,
    /// 行跨度（字节）。
    pub row_stride: usize,
    /// 名称刻意使用 `half_bits`，防止调用方把位型当作 u16 颜色码值运算。
    pub half_bits: Vec<u16>,
}

impl Rgba16FloatBuffer {
    /// 只读视图。
    #[must_use]
    pub fn view(&self) -> Rgba16FloatSpan<'_> {
        Rgba16FloatSpan {
            data: &self.half_bits,
            width: self.width,
            height: self.height,
            row_stride: self.row_stride,
        }
    }

    /// 分配一张紧密排列、全零的图像。
    ///
    /// # Errors
    ///
    /// 尺寸为零或溢出时失败。
    pub fn allocate(width: usize, height: usize) -> Result<Self> {
        let (row_stride, count) = allocation_size(width, height, "RGBA16Float")?;
        Ok(Self {
            width,
            height,
            row_stride,
            half_bits: vec![0; count],
        })
    }
}

/// 通用 RGBA16 整数图像视图。
///
/// 每像素依次保存 R/G/B/A 四个原生 `u16`，行跨度以字节计。颜色通道既可承载完整
/// 16 位 UNORM，也可承载解码器输出的 10/12 位码值；本类型和对应重映射/融合 API 不会
/// 先量化到 8 位。alpha 按 0..65535 UNORM 解释，以便带掩码融合具有明确语义。
#[derive(Clone, Copy, Debug, Default)]
pub struct Rgba16Span<'a> {
    /// 像素数据。
    pub data: &'a [u16],
    /// 宽（像素）。
    pub width: usize,
    /// 高（行）。
    pub height: usize,
    /// 行跨度（字节）。
    pub row_stride: usize,
}

impl Rgba16Span<'_> {
    /// 校验尺寸、行跨度与数据范围。
    ///
    /// # Errors
    ///
    /// 与 [`Rgba16FloatSpan::validate`] 相同。
    pub fn validate(&self) -> Status {
        validate_view(
            self.data,
            self.width,
            self.height,
            self.row_stride,
            "RGBA16",
        )
    }
}

/// 自带存储的 RGBA16 整数图像。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Rgba16Buffer {
    /// 宽（像素）。
    pub width: usize,
    /// 高（行）。
    pub height: usize,
    /// 行跨度（字节）。
    pub row_stride: usize,
    /// 像素数据。
    pub pixels: Vec<u16>,
}

impl Rgba16Buffer {
    /// 只读视图。
    #[must_use]
    pub fn view(&self) -> Rgba16Span<'_> {
        Rgba16Span {
            data: &self.pixels,
            width: self.width,
            height: self.height,
            row_stride: self.row_stride,
        }
    }

    /// 分配一张紧密排列、全零的图像。
    ///
    /// # Errors
    ///
    /// 尺寸为零或溢出时失败。
    pub fn allocate(width: usize, height: usize) -> Result<Self> {
        let (row_stride, count) = allocation_size(width, height, "RGBA16")?;
        Ok(Self {
            width,
            height,
            row_stride,
            pixels: vec![0; count],
        })
    }
}

/// 两张同几何的 RGBA16 图像。
///
/// remap 和 flow warp 都用该结构返回尚未融合的 upper/imageL 与 lower/imageR，避免任何
/// 中间 8 位图像。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Rgba16WarpedPair {
    /// upper / imageL。
    pub upper: Rgba16Buffer,
    /// lower / imageR。
    pub lower: Rgba16Buffer,
}
