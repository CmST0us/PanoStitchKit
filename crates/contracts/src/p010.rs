// SPDX-License-Identifier: LicenseRef-Proprietary

//! P010 在 host 内存里的 plane 视图。
//!
//! 具体的 host 内存布局契约。CPU 转换与各家 GPU provider 的上传路径都要用它，所以它
//! 不属于某一个 provider。转换**实现**仍属各自的 provider——这里只有布局与合法性。
//!
//! 切片表达可访问范围，`row_stride_bytes` 是相邻行首的间距。显式给出范围是为了在触碰
//! staging memory 之前就能验证最后一行不会越界。

use pano_core::{Error, ErrorCode, Result, Status, domain};

/// 只读平面。
#[derive(Clone, Copy, Debug, Default)]
pub struct ConstPlaneView<'a> {
    /// 可访问范围。
    pub data: &'a [u16],
    /// 行跨度（字节）。
    pub row_stride_bytes: usize,
}

/// 可写平面。
#[derive(Debug, Default)]
pub struct PlaneView<'a> {
    /// 可访问范围。
    pub data: &'a mut [u16],
    /// 行跨度（字节）。
    pub row_stride_bytes: usize,
}

fn dimension_error(what: &str) -> Error {
    Error::new(domain::CONTRACTS, ErrorCode::InvalidArgument, what)
}

/// 检查 `row_count` 行、每行 `bytes_per_row` 字节是否落在范围内。
fn validate_plane_extent(
    size_bytes: usize,
    row_stride_bytes: usize,
    bytes_per_row: usize,
    row_count: usize,
    what: &str,
) -> Status {
    if row_count == 0 {
        return Err(dimension_error("plane 行数为零"));
    }
    if row_stride_bytes < bytes_per_row {
        return Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::InvalidArgument,
            "row stride 小于一行的有效字节数",
        )
        .with("plane", what));
    }
    // 最后一行只需要 bytes_per_row，不必占满一个 stride。
    let required = row_stride_bytes
        .checked_mul(row_count - 1)
        .and_then(|value| value.checked_add(bytes_per_row));
    match required {
        Some(required) if size_bytes >= required => Ok(()),
        required => Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::OutOfBounds,
            "plane 范围不足以容纳全部行",
        )
        .with("plane", what)
        .with(
            "requiredBytes",
            required.map_or_else(|| "overflow".to_owned(), |value| value.to_string()),
        )
        .with("actualBytes", size_bytes)),
    }
}

fn validate_dimensions(width: u32, height: u32) -> Status {
    // 4:2:0 要求宽高均为非零偶数，否则 2×2 block 不完整。
    if width == 0 || height == 0 {
        return Err(dimension_error("宽高必须非零"));
    }
    if width % 2 != 0 || height % 2 != 0 {
        return Err(dimension_error("P010 4:2:0 要求宽高均为偶数"));
    }
    Ok(())
}

fn validate_p010(width: u32, height: u32, luma: (usize, usize), chroma: (usize, usize)) -> Status {
    validate_dimensions(width, height)?;
    let row_bytes = width as usize * size_of::<u16>();
    validate_plane_extent(luma.0, luma.1, row_bytes, height as usize, "luma")?;
    validate_plane_extent(
        chroma.0,
        chroma.1,
        row_bytes,
        (height / 2) as usize,
        "chroma",
    )
}

/// 只读 P010 图像。
///
/// P010：高 10 位有效，低 6 位忽略。luma 为 width×height；chroma 为交错 CbCr，每行
/// width 个 `u16`、共 height/2 行，即每个 `CbCr` 对应一个 2×2 luma block。宽高必须是
/// 非零偶数。
#[derive(Clone, Copy, Debug, Default)]
pub struct ConstP010Image<'a> {
    /// 宽。
    pub width: u32,
    /// 高。
    pub height: u32,
    /// 亮度平面。
    pub luma: ConstPlaneView<'a>,
    /// 色度平面。
    pub chroma: ConstPlaneView<'a>,
}

impl ConstP010Image<'_> {
    /// 校验尺寸与两个平面的范围。
    ///
    /// # Errors
    ///
    /// 尺寸非法或行跨度不足返回 [`ErrorCode::InvalidArgument`]；范围不足返回
    /// [`ErrorCode::OutOfBounds`]。
    pub fn validate(&self) -> Status {
        validate_p010(
            self.width,
            self.height,
            (size_of_val(self.luma.data), self.luma.row_stride_bytes),
            (size_of_val(self.chroma.data), self.chroma.row_stride_bytes),
        )
    }
}

/// 可写 P010 图像。布局规则与 [`ConstP010Image`] 相同。
#[derive(Debug, Default)]
pub struct P010Image<'a> {
    /// 宽。
    pub width: u32,
    /// 高。
    pub height: u32,
    /// 亮度平面。
    pub luma: PlaneView<'a>,
    /// 色度平面。
    pub chroma: PlaneView<'a>,
}

impl P010Image<'_> {
    /// 校验尺寸与两个平面的范围。
    ///
    /// # Errors
    ///
    /// 与 [`ConstP010Image::validate`] 相同。
    pub fn validate(&self) -> Status {
        validate_p010(
            self.width,
            self.height,
            (size_of_val(&*self.luma.data), self.luma.row_stride_bytes),
            (
                size_of_val(&*self.chroma.data),
                self.chroma.row_stride_bytes,
            ),
        )
    }
}

/// 自带存储的 P010 帧。
///
/// 两个平面都是紧密排布：luma 为 width×height，chroma 为交错 CbCr、width×(height/2)。
/// 行跨度因此恒为 `width * 2`，不单独存——存了就会有人填一个与实际分配不符的值。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct P010Buffer {
    /// 宽。
    pub width: u32,
    /// 高。
    pub height: u32,
    /// 亮度平面。
    pub luma: Vec<u16>,
    /// 色度平面。
    pub chroma: Vec<u16>,
}

impl P010Buffer {
    /// 只读视图。
    #[must_use]
    pub fn view(&self) -> ConstP010Image<'_> {
        let row_stride = self.width as usize * size_of::<u16>();
        ConstP010Image {
            width: self.width,
            height: self.height,
            luma: ConstPlaneView {
                data: &self.luma,
                row_stride_bytes: row_stride,
            },
            chroma: ConstPlaneView {
                data: &self.chroma,
                row_stride_bytes: row_stride,
            },
        }
    }

    /// 分配一帧全零的 P010。
    ///
    /// # Errors
    ///
    /// 宽高不是非零偶数时返回 [`ErrorCode::InvalidArgument`]。
    pub fn allocate(width: u32, height: u32) -> Result<Self> {
        // 与 validate() 同一套规则：先挡住，免得分配出一块永远通不过校验的内存。
        if width == 0 || height == 0 || width & 1 != 0 || height & 1 != 0 {
            return Err(Error::new(
                domain::CONTRACTS,
                ErrorCode::InvalidArgument,
                "P010 要求非零的偶数宽高",
            ));
        }
        Ok(Self {
            width,
            height,
            luma: vec![0; width as usize * height as usize],
            chroma: vec![0; width as usize * (height / 2) as usize],
        })
    }
}
