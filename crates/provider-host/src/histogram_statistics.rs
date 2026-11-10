// SPDX-License-Identifier: LicenseRef-Proprietary

//! 重叠区的逐列直方图与一致性掩码。
//!
//! 这一步同时产出三样东西：每列两路的有效行数、每列各 24 桶的灰度直方图，以及"这一
//! 像素两路是否一致"的比较图。三者共用同一次遍历，因为它们的取样条件相互依赖。
//!
//! 一致性判据不是单个阈值：先看最大通道差是否超过逐列阈值，再看两路灰度的比值与相对差。
//! 三条都在 half 精度上比较，逐字保留。

use pano_contracts::{ChannelOrder, SampleType};
use pano_core::{Error, ErrorCode, Result, domain};

use crate::half_rounding::{self, HalfRounding, round_to_half};
use crate::image_view::{ImageBuffer, ImageSpan, channel_index};
use crate::parallel_for::{SharedMut, parallel_for_rows};

const MAXIMUM_SIDE: u32 = 16384;
const TILE_WIDTH: usize = 8;
/// 比较两路灰度时给分母加的偏置。它是 half 能表示的一个具体值，不是"一个小量"。
#[expect(clippy::excessive_precision, reason = "偏置与着色器源码逐字一致")]
const GRAY_BIAS: f32 = 0.001_000_404_357_910_156_25;

fn invalid(message: &str) -> Error {
    Error::new(domain::PLATFORM, ErrorCode::InvalidArgument, message)
}

/// 直方图统计的输出。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HistogramStatistics {
    /// 比较图。只有两路都有效的像素被写入，其余保持全零——包括 alpha。
    pub comparison: ImageBuffer,
    /// 每列第一路的有效行数。
    pub valid_left: Vec<i32>,
    /// 每列第二路的有效行数。
    pub valid_right: Vec<i32>,
    /// 每列判为一致的像素数。
    pub matches: Vec<i32>,
    /// 每列 48 项：前 24 桶是第一路，后 24 桶是第二路。
    pub histogram: Vec<i32>,
    /// 每列 4 项：第一路的灰度和与计数，然后第二路的。
    pub gray: Vec<f32>,
}

#[derive(Clone, Copy, Default)]
struct Column {
    valid_a: i32,
    valid_b: i32,
    start: i32,
    end: i32,
    matches: i32,
    threshold: f32,
    sum_a: f32,
    sum_b: f32,
    count_a: f32,
    count_b: f32,
}

/// 亮度用 BT.709 的系数：这里统计的是感知亮度，不是要转回 RGB 的 YCbCr。
fn luminance(color: &[f32; 4]) -> f32 {
    color[2].mul_add(0.0722, color[1].mul_add(0.7152, color[0] * 0.2126))
}

fn histogram_bin(gray: f32) -> usize {
    (gray.mul_add(23.0, 0.5) as i32).clamp(0, 23) as usize
}

/// 逐列收集直方图与一致性掩码。
///
/// `masked_threshold` 与 `valid_threshold` 是逐列阈值的两个端点：重叠越充分越靠近
/// `valid_threshold`，重叠不足时向 `masked_threshold` 收紧。
///
/// # Errors
///
/// 输入非法、格式不一致或阈值越界返回 [`ErrorCode::InvalidArgument`]；格式不支持返回
/// [`ErrorCode::Unsupported`]；尺寸超限返回 [`ErrorCode::OutOfBounds`]。
pub fn collect_histogram_statistics(
    first: &ImageSpan<'_>,
    second: &ImageSpan<'_>,
    masked_threshold: f32,
    valid_threshold: f32,
    rounding: HalfRounding,
) -> Result<HistogramStatistics> {
    first.validate()?;
    second.validate()?;
    let a = first.descriptor;
    let b = second.descriptor;
    if a.width != b.width
        || a.height != b.height
        || a.sample != b.sample
        || a.channels != b.channels
    {
        return Err(invalid("两路图像尺寸或像素格式不一致"));
    }
    if a.sample != SampleType::Unorm8
        || !a.has_alpha
        || !b.has_alpha
        || (a.channels != ChannelOrder::Rgba && a.channels != ChannelOrder::Bgra)
    {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::Unsupported,
            "直方图统计只实现了 8 bit 四通道带 alpha 的输入",
        ));
    }
    if a.width > MAXIMUM_SIDE || a.height > MAXIMUM_SIDE {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::OutOfBounds,
            "直方图统计的图像超出支持的尺寸",
        ));
    }
    if !masked_threshold.is_finite()
        || !valid_threshold.is_finite()
        || !(0.0..=1.0).contains(&masked_threshold)
        || !(0.0..=1.0).contains(&valid_threshold)
    {
        return Err(invalid("一致性阈值不在 [0,1] 内"));
    }

    let width = a.width as usize;
    let height = a.height as i32;

    let mut out = HistogramStatistics {
        comparison: ImageBuffer::allocate(a)?,
        valid_left: vec![0; width],
        valid_right: vec![0; width],
        matches: vec![0; width],
        histogram: vec![0; width * 48],
        gray: vec![0.0; width * 4],
    };
    let comparison_stride = out.comparison.row_stride;

    let alpha = round_to_half(0.99);
    let valid_in_half = round_to_half(valid_threshold);
    let masked_in_half = round_to_half(masked_threshold);
    // UNORM8 经 binary16 读入，与 texture2d<half>::read 一致。
    let mut normalized = [0.0f32; 256];
    for (index, value) in normalized.iter_mut().enumerate() {
        *value = round_to_half(index as f32 / 255.0);
    }
    let read_pixel = |image: &ImageSpan<'_>, x: usize, y: i32| -> [f32; 4] {
        let p = image.pixel(x, y as usize);
        let mut color = [0.0f32; 4];
        for (logical, value) in color.iter_mut().enumerate() {
            *value = normalized[p[channel_index(image.descriptor.channels, logical)] as usize];
        }
        color
    };

    let comparison = SharedMut::new(&mut out.comparison.pixels);
    let valid_left = SharedMut::new(&mut out.valid_left);
    let valid_right = SharedMut::new(&mut out.valid_right);
    let matches = SharedMut::new(&mut out.matches);
    let histogram = SharedMut::new(&mut out.histogram);
    let gray = SharedMut::new(&mut out.gray);

    parallel_for_rows(width.div_ceil(TILE_WIDTH), |begin, finish| {
        let round_half = half_rounding::select(rounding);
        for tile in begin..finish {
            let first_column = tile * TILE_WIDTH;
            let last_column = (first_column + TILE_WIDTH).min(width);
            let mut columns = [Column::default(); TILE_WIDTH];
            // SAFETY: 每个 tile 独占自己那几列的直方图桶（每列 48 项），tile 区间互不重叠。
            let bins = unsafe { histogram.slice(first_column * 48, last_column * 48) };

            for y in 0..height {
                for x in first_column..last_column {
                    let column = &mut columns[x - first_column];
                    column.valid_a +=
                        i32::from(normalized[first.pixel(x, y as usize)[3] as usize] > alpha);
                    column.valid_b +=
                        i32::from(normalized[second.pixel(x, y as usize)[3] as usize] > alpha);
                }
            }

            for x in first_column..last_column {
                let column = &mut columns[x - first_column];
                let valid_a = column.valid_a;
                let valid_b = column.valid_b;
                // SAFETY: 这一列只属于本 tile。
                unsafe { valid_left.write(x, valid_a) };
                // SAFETY: 同上。
                unsafe { valid_right.write(x, valid_b) };
                // 两路的有效区错开得够多时，只在真正的交叠段上取样；否则整列都算。
                let restricted = height - valid_b < valid_a - height / 10;
                column.start = (if restricted { height - valid_b } else { 0 }).clamp(0, height);
                column.end =
                    (if restricted { valid_a } else { height }).clamp(column.start, height);
                // 重叠越充分，阈值越靠近 valid；factor 被截在 [0,1]（0.2 × 5）。
                let factor = round_half(
                    (1.0 - (valid_a + valid_b - height).max(0) as f32 / height as f32)
                        .clamp(0.0, 0.2)
                        * 5.0,
                );
                column.threshold = round_half(
                    round_half(masked_in_half - valid_in_half).mul_add(factor, valid_in_half),
                );
            }

            for y in 0..height {
                for x in first_column..last_column {
                    let column = &mut columns[x - first_column];
                    let color_a = read_pixel(first, x, y);
                    let color_b = read_pixel(second, x, y);
                    let inside = y >= column.start && y < column.end;
                    let valid_a = inside && color_a[3] >= alpha;
                    let valid_b = inside && color_b[3] >= alpha;

                    let mut gray_a = 0.0f32;
                    let mut gray_b = 0.0f32;
                    let local = x - first_column;
                    if valid_a {
                        gray_a = luminance(&color_a);
                        bins[local * 48 + histogram_bin(gray_a)] += 1;
                        column.sum_a += gray_a;
                        column.count_a += 1.0;
                    }
                    if valid_b {
                        gray_b = luminance(&color_b);
                        bins[local * 48 + 24 + histogram_bin(gray_b)] += 1;
                        column.sum_b += gray_b;
                        column.count_b += 1.0;
                    }
                    if !(valid_a && valid_b) {
                        continue;
                    }

                    let mut difference = 0.0f32;
                    for channel in 0..3 {
                        difference =
                            difference.max(round_half(color_a[channel] - color_b[channel]).abs());
                    }
                    let mut rejected = difference > column.threshold;
                    if !rejected {
                        // 三条判据：亮度比、相对于暗侧的差、相对于亮侧的差。
                        let high = round_half(gray_a.max(gray_b) + GRAY_BIAS);
                        let low = round_half(gray_a.min(gray_b) + GRAY_BIAS);
                        rejected = round_half(high / low) > 2.2
                            || round_half(difference / low) > round_to_half(1.3)
                            || round_half(difference / high) > round_to_half(0.3);
                    }
                    let value = if rejected { 0 } else { 255 };
                    let offset = y as usize * comparison_stride + x * 4;
                    // SAFETY: 比较图里第 x 列的像素只属于本 tile，tile 区间互不重叠。
                    let pixel = unsafe { comparison.slice(offset, offset + 4) };
                    pixel[0] = value;
                    pixel[1] = value;
                    pixel[2] = value;
                    pixel[3] = 255;
                    column.matches += i32::from(!rejected);
                }
            }

            for x in first_column..last_column {
                let column = &columns[x - first_column];
                // SAFETY: 这一列的输出只属于本 tile。
                unsafe { matches.write(x, column.matches) };
                // SAFETY: 同上。
                let entry = unsafe { gray.slice(x * 4, x * 4 + 4) };
                entry[0] = column.sum_a;
                entry[1] = column.count_a;
                entry[2] = column.sum_b;
                entry[3] = column.count_b;
            }
        }
    });
    Ok(out)
}
