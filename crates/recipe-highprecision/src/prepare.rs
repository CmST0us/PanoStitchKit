// SPDX-License-Identifier: LicenseRef-Proprietary

//! `HighPrecision` 的单眼预处理：两级下采样（`pyrDown` + `INTER_AREA`）与打包成张量。
//!
//! 数值细节：
//! 1. `BORDER_REFLECT_101` 不重复边缘像素（坐标 `-1` 映射到 `1`）。
//! 2. `INTER_AREA` 在整数缩放比下走整数累加（`2×2` 定点 `(sum + 2) >> 2`），非整数比走权重表浮点累加。
//! 3. `area_round` 采用 banker's rounding（`.5` 向偶数舍入），与 `OpenCV` `cvRound` 一致。

use core::hint::black_box;

use pano_contracts::{ChannelOrder, ImageDescriptor, Rect, SampleType};
use pano_core::{Error, ErrorCode, Result, domain};
use pano_provider_host::{ImageBuffer, ImageSpan};

use crate::tensor::pack_tensor;

/// 单眼预处理产物：缩到 `768×96` 的四通道图以及对应的颜色/遮罩张量。
#[derive(Clone, Debug, Default)]
pub struct PreparedImage {
    /// 缩到 `768×96` 的四通道图。
    pub image: ImageBuffer,
    /// `[1, 3, 96, 768]`，RGB 归一到 `[-1, 1]`。
    pub color: Vec<f32>,
    /// `[1, 3, 96, 768]`，重复的 alpha 归一到 `[0, 1]`。
    pub mask: Vec<f32>,
}

fn is_four_channel8(descriptor: &ImageDescriptor) -> bool {
    descriptor.sample == SampleType::Unorm8
        && descriptor.bits_per_sample == 8
        && matches!(descriptor.channels, ChannelOrder::Bgra | ChannelOrder::Rgba)
}

fn resized(source: &ImageDescriptor, width: usize, height: usize) -> ImageDescriptor {
    let mut descriptor = *source;
    descriptor.width = width as u32;
    descriptor.height = height as u32;
    descriptor.valid_region = Rect {
        x: 0,
        y: 0,
        width: descriptor.width,
        height: descriptor.height,
    };
    descriptor
}

fn reflect101(center: usize, offset: isize, size: usize) -> usize {
    if offset < 0 {
        let distance = (-offset) as usize;
        if center >= distance {
            center - distance
        } else {
            (distance - center) % (2 * (size - 1))
        }
    } else {
        let distance = offset as usize;
        if distance < size - center {
            center + distance
        } else {
            size - 2 - (distance - (size - center))
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct AreaTerm {
    pub(crate) source: usize,
    pub(crate) weight: f32,
}

pub(crate) type AreaTable = Vec<Vec<AreaTerm>>;

pub(crate) fn area_table(source: usize, target: usize) -> AreaTable {
    let scale = 1.0f64 / (target as f64 / source as f64);
    let mut table = vec![Vec::new(); target];
    for (d, row) in table.iter_mut().enumerate() {
        let begin_product = black_box(d as f64 * scale);
        let begin = begin_product;
        let end = begin + scale;
        let cell = scale.min(source as f64 - begin);
        let last = (end.floor() as usize).min(source - 1);
        let first = (begin.ceil() as usize).min(last);
        if (first as f64) - begin > 1e-3 {
            row.push(AreaTerm {
                source: first - 1,
                weight: (((first as f64) - begin) / cell) as f32,
            });
        }
        for s in first..last {
            row.push(AreaTerm {
                source: s,
                weight: (1.0f64 / cell) as f32,
            });
        }
        if end - (last as f64) > 1e-3 {
            row.push(AreaTerm {
                source: last,
                weight: ((end - (last as f64)).min(1.0).min(cell) / cell) as f32,
            });
        }
    }
    table
}

fn area_round(value: f32) -> u8 {
    if value <= 0.0f32 {
        return 0;
    }
    if value >= 255.0f32 {
        return 255;
    }
    let low = value.floor();
    let fraction = value - low;
    let integer = low as u32;
    let bump = u32::from(fraction > 0.5f32 || (fraction == 0.5f32 && (integer & 1) != 0));
    (integer + bump) as u8
}

/// `cv::pyrDown`：显式 `floor(W/2) × floor(H/2)`，`[1, 4, 6, 4, 1]` 可分离核，
/// `BORDER_REFLECT_101`，仅在纵向求和后做一次整数舍入 `(sum + 128) >> 8`。
///
/// # Errors
///
/// - 图像视图无效时透传错误；
/// - 图像不是 BGRA8/RGBA8 时返回 [`ErrorCode::Unsupported`]；
/// - 宽或高小于 2 时返回 [`ErrorCode::InvalidArgument`]。
pub fn downsample_pyramid(image: &ImageSpan<'_>) -> Result<ImageBuffer> {
    image.validate()?;
    if !is_four_channel8(&image.descriptor) {
        return Err(Error::new(
            domain::CORE,
            ErrorCode::Unsupported,
            "HighPrecision 的金字塔下采样只接 BGRA8 或 RGBA8",
        ));
    }
    let width = image.descriptor.width as usize;
    let height = image.descriptor.height as usize;
    if width < 2 || height < 2 {
        return Err(Error::new(
            domain::CORE,
            ErrorCode::InvalidArgument,
            "HighPrecision 的金字塔下采样要求两个维度都 ≥ 2",
        ));
    }
    let out_width = width / 2;
    let out_height = height / 2;
    let mut output = ImageBuffer::allocate(resized(&image.descriptor, out_width, out_height))?;

    let row_elements = out_width * 4;
    let mut columns = vec![[0usize; 5]; out_width];
    for (x, col) in columns.iter_mut().enumerate() {
        for k in -2isize..=2 {
            col[(k + 2) as usize] = reflect101(2 * x, k, width) * 4;
        }
    }

    let mut horizontal: [Vec<u16>; 5] = core::array::from_fn(|_| vec![0u16; row_elements]);
    let mut cached = [usize::MAX; 5];
    for y in 0..out_height {
        let mut slots = [0usize; 5];
        for k in -2isize..=2 {
            let sy = reflect101(2 * y, k, height);
            let slot = sy % 5;
            if cached[slot] != sy {
                let source = image.row(sy);
                let target = &mut horizontal[slot];
                for (x, col) in columns.iter().enumerate() {
                    for c in 0..4 {
                        target[x * 4 + c] = u16::from(source[col[0] + c])
                            + 4 * u16::from(source[col[1] + c])
                            + 6 * u16::from(source[col[2] + c])
                            + 4 * u16::from(source[col[3] + c])
                            + u16::from(source[col[4] + c]);
                    }
                }
                cached[slot] = sy;
            }
            slots[(k + 2) as usize] = slot;
        }
        let target = output.row_mut(y);
        for (i, dst) in target.iter_mut().enumerate().take(row_elements) {
            let sum = u32::from(horizontal[slots[0]][i])
                + 4 * u32::from(horizontal[slots[1]][i])
                + 6 * u32::from(horizontal[slots[2]][i])
                + 4 * u32::from(horizontal[slots[3]][i])
                + u32::from(horizontal[slots[4]][i]);
            *dst = ((sum + 128) >> 8) as u8;
        }
    }
    Ok(output)
}

/// `INTER_AREA` 缩小。不做金字塔滤波。
///
/// # Errors
///
/// - 图像视图无效时透传错误；
/// - 图像不是 BGRA8/RGBA8 时返回 [`ErrorCode::Unsupported`]；
/// - 目标尺寸为 0 或大于源尺寸时返回 [`ErrorCode::InvalidArgument`]；
/// - 源尺寸超出原生上限或整数累加溢出时返回 [`ErrorCode::OutOfBounds`]。
pub fn resize_area(image: &ImageSpan<'_>, width: usize, height: usize) -> Result<ImageBuffer> {
    image.validate()?;
    if !is_four_channel8(&image.descriptor) {
        return Err(Error::new(
            domain::CORE,
            ErrorCode::Unsupported,
            "HighPrecision 的 INTER_AREA 缩放需要四个字节通道",
        ));
    }
    let source_width = image.descriptor.width as usize;
    let source_height = image.descriptor.height as usize;
    if width == 0 || height == 0 || width > source_width || height > source_height {
        return Err(Error::new(
            domain::CORE,
            ErrorCode::InvalidArgument,
            "HighPrecision 的 INTER_AREA 只做非零的缩小",
        ));
    }
    let int_max = i32::MAX as usize;
    if source_width > int_max / 4 || source_height > int_max {
        return Err(Error::new(
            domain::CORE,
            ErrorCode::OutOfBounds,
            "HighPrecision 的 INTER_AREA 超出原生尺寸",
        ));
    }
    let mut result = ImageBuffer::allocate(resized(&image.descriptor, width, height))?;

    if source_width % width == 0 && source_height % height == 0 {
        let sx = source_width / width;
        let sy = source_height / height;
        if sx > int_max / 255 / sy {
            return Err(Error::new(
                domain::CORE,
                ErrorCode::OutOfBounds,
                "HighPrecision 的 INTER_AREA 整数累加溢出",
            ));
        }
        let scale = 1.0f32 / ((sx * sy) as f32);
        for y in 0..height {
            let row = result.row_mut(y);
            for x in 0..width {
                for c in 0..4 {
                    let mut sum = 0u32;
                    for iy in 0..sy {
                        let srow = image.row(y * sy + iy);
                        for ix in 0..sx {
                            sum += u32::from(srow[(x * sx + ix) * 4 + c]);
                        }
                    }
                    row[x * 4 + c] = if sx == 2 && sy == 2 {
                        ((sum + 2) >> 2) as u8
                    } else {
                        area_round((sum as f32) * scale)
                    };
                }
            }
        }
        return Ok(result);
    }

    let xt = area_table(source_width, width);
    let yt = area_table(source_height, height);
    for (y, y_terms) in yt.iter().enumerate() {
        let row = result.row_mut(y);
        for (x, x_terms) in xt.iter().enumerate() {
            for c in 0..4 {
                let mut sum = 0.0f32;
                for ay in y_terms {
                    let srow = image.row(ay.source);
                    let mut horizontal = 0.0f32;
                    for ax in x_terms {
                        let product = black_box(f32::from(srow[ax.source * 4 + c]) * ax.weight);
                        horizontal += product;
                    }
                    let product = black_box(horizontal * ay.weight);
                    sum += product;
                }
                row[x * 4 + c] = area_round(sum);
            }
        }
    }
    Ok(result)
}

/// 完整的单眼 `PreProcess`：`downsample_pyramid` → `resize_area(768, 96)` → `pack_tensor`（颜色 + 遮罩）。
///
/// # Errors
///
/// 当输入小于两级下采样的契约尺寸（`1536×192`）时返回 [`ErrorCode::Unsupported`]。
pub fn prepare_image(image: &ImageSpan<'_>) -> Result<PreparedImage> {
    let _profile = pano_core::profile::ProfileScope::new("hp.prepare_image");
    image.validate()?;
    if image.descriptor.width < 1536 || image.descriptor.height < 192 {
        return Err(Error::new(
            domain::CORE,
            ErrorCode::Unsupported,
            "HighPrecision 的输入小于它两级下采样的契约尺寸",
        ));
    }
    let pyramid = downsample_pyramid(image)?;
    let small = resize_area(&pyramid.span(), 768, 96)?;
    let color = pack_tensor(&small.span(), false)?;
    let mask = pack_tensor(&small.span(), true)?;
    Ok(PreparedImage {
        image: small,
        color,
        mask,
    })
}
