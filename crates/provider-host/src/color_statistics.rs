// SPDX-License-Identifier: LicenseRef-Proprietary

//! 重叠区的逐列颜色统计。
//!
//! 每一列在重叠区里累加四个平面的 `YCrCb` 和与计数：左全部、左内部、右内部、右全部。内部
//! 平面只收重叠区两端各让开 4 行之后的样本，因为边界上的像素带着遮罩过渡。
//!
//! 和是在 half 精度上**逐次**累加的，所以列内的行顺序是契约：可以并行不同的列，不能
//! 并行同一列的行。

use pano_contracts::{ChannelOrder, SampleType};
use pano_core::{Error, ErrorCode, Result, domain};

use crate::half_rounding::{self, HalfRounding, round_to_half};
use crate::image_view::{ImageSpan, channel_index};
use crate::parallel_for::{SharedMut, parallel_for_rows};
use crate::photometric::rgb_to_ycrcb;

const MAXIMUM_SIDE: u32 = 16384;
const TILE_WIDTH: usize = 8;

fn invalid(message: &str) -> Error {
    Error::new(domain::PLATFORM, ErrorCode::InvalidArgument, message)
}

/// 逐列颜色统计的输出。`width * 4` 个平面项：左全部、左内部、右内部、右全部，下标
/// `x + plane * width`。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ColorStatistics {
    /// 计数。
    pub counts: Vec<i32>,
    /// Y 和。
    pub y: Vec<f32>,
    /// Cr 和。
    pub cr: Vec<f32>,
    /// Cb 和。
    pub cb: Vec<f32>,
}

/// 列几何。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ColorColumnGeometry {
    /// 每列第一路的有效行数，取值在 [0, height]。
    pub valid_left: Vec<i32>,
    /// 每列第二路的有效行数，取值在 [0, height]。
    pub valid_right: Vec<i32>,
    /// 每列所属的块，取值在 [0, 64)。
    pub column_blocks: Vec<i32>,
    /// 每个块是否可信。由配方从灰度统计的 metadata 推出。
    pub block_trusted: [bool; 64],
}

impl Default for ColorColumnGeometry {
    fn default() -> Self {
        Self {
            valid_left: Vec::new(),
            valid_right: Vec::new(),
            column_blocks: Vec::new(),
            block_trusted: [false; 64],
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Column {
    start: i32,
    end: i32,
    /// 掩码否决时是否仍然收下这一列的样本。
    accept_without_mask: bool,
    sums: [[f32; 3]; 4],
    counts: [i32; 4],
}

/// 逐列收集颜色统计。
///
/// `comparison_mask` 与两路同格式，只采样红通道：它标记这一像素两路是否一致。掩码否决的
/// 样本仍可能被收下——当这一列所属的块可信、且重叠超过 95% 时。
///
/// # Errors
///
/// 输入非法、格式或几何不一致返回 [`ErrorCode::InvalidArgument`]；格式不支持返回
/// [`ErrorCode::Unsupported`]；尺寸超限返回 [`ErrorCode::OutOfBounds`]。
#[expect(
    clippy::needless_range_loop,
    reason = "下标同时索引多张表，与 C++ 逐字对应"
)]
pub fn collect_color_statistics(
    first: &ImageSpan<'_>,
    second: &ImageSpan<'_>,
    comparison_mask: &ImageSpan<'_>,
    geometry: &ColorColumnGeometry,
    rounding: HalfRounding,
) -> Result<ColorStatistics> {
    first.validate()?;
    second.validate()?;
    comparison_mask.validate()?;
    let a = first.descriptor;
    let b = second.descriptor;
    let m = comparison_mask.descriptor;
    if a.width != b.width
        || a.height != b.height
        || a.sample != b.sample
        || a.channels != b.channels
    {
        return Err(invalid("两路图像尺寸或像素格式不一致"));
    }
    if m.width != a.width
        || m.height != a.height
        || m.sample != a.sample
        || m.channels != a.channels
    {
        return Err(invalid("比较掩码与两路图像的尺寸或像素格式不一致"));
    }
    if a.sample != SampleType::Unorm8
        || !a.has_alpha
        || !b.has_alpha
        || (a.channels != ChannelOrder::Rgba && a.channels != ChannelOrder::Bgra)
    {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::Unsupported,
            "颜色统计只实现了 8 bit 四通道带 alpha 的输入",
        ));
    }
    if a.width > MAXIMUM_SIDE || a.height > MAXIMUM_SIDE {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::OutOfBounds,
            "颜色统计的图像超出支持的尺寸",
        ));
    }

    let width = a.width as usize;
    let height = a.height as i32;
    if geometry.valid_left.len() != width
        || geometry.valid_right.len() != width
        || geometry.column_blocks.len() != width
    {
        return Err(invalid("列几何的长度与图像宽度不一致"));
    }
    for x in 0..width {
        for count in [geometry.valid_left[x], geometry.valid_right[x]] {
            if count < 0 || count > height {
                return Err(invalid("列有效行数落在 [0, height] 之外"));
            }
        }
        let block = geometry.column_blocks[x];
        if !(0..64).contains(&block) {
            return Err(invalid("列所属的块号越界"));
        }
    }

    let mut out = ColorStatistics {
        counts: vec![0; width * 4],
        y: vec![0.0; width * 4],
        cr: vec![0.0; width * 4],
        cb: vec![0.0; width * 4],
    };

    // 这里的归一化**不**过 half——与边缘光度统计不同，那边过。
    let mut normalized = [0.0f32; 256];
    for (index, value) in normalized.iter_mut().enumerate() {
        *value = index as f32 / 255.0;
    }
    // 有效性阈值仍然要过一次 half。
    let alpha = round_to_half(0.99);
    let mask_red_channel = channel_index(m.channels, 0);

    let read_pixel = |image: &ImageSpan<'_>, x: usize, row: i32| -> [f32; 4] {
        let p = image.pixel(x, row as usize);
        let mut color = [0.0f32; 4];
        for (logical, value) in color.iter_mut().enumerate() {
            *value = normalized[p[channel_index(image.descriptor.channels, logical)] as usize];
        }
        color
    };

    let counts = SharedMut::new(&mut out.counts);
    let sums_y = SharedMut::new(&mut out.y);
    let sums_cr = SharedMut::new(&mut out.cr);
    let sums_cb = SharedMut::new(&mut out.cb);

    parallel_for_rows(width.div_ceil(TILE_WIDTH), |begin, finish| {
        let round_half = half_rounding::select(rounding);
        for tile in begin..finish {
            let first_column = tile * TILE_WIDTH;
            let last_column = (first_column + TILE_WIDTH).min(width);
            let mut columns = [Column::default(); TILE_WIDTH];
            let mut first_row = height;
            let mut last_row = 0;
            for x in first_column..last_column {
                let column = &mut columns[x - first_column];
                column.start = height - geometry.valid_right[x];
                column.end = geometry.valid_left[x];
                let overlap = ((column.end - column.start) as f32 / height as f32).clamp(0.0, 1.0);
                column.accept_without_mask =
                    geometry.block_trusted[geometry.column_blocks[x] as usize] && overlap > 0.95;
                first_row = first_row.min(column.start);
                last_row = last_row.max(column.end);
            }

            for row in first_row..last_row {
                for x in first_column..last_column {
                    let column = &mut columns[x - first_column];
                    if row < column.start || row >= column.end {
                        continue;
                    }
                    let mask_value = comparison_mask.pixel(x, row as usize)[mask_red_channel];
                    if !(normalized[mask_value as usize] > 0.5 || column.accept_without_mask) {
                        continue;
                    }

                    let mut left = read_pixel(first, x, row);
                    let mut right = read_pixel(second, x, row);
                    let left_valid = left[3] >= alpha;
                    let right_valid = right[3] >= alpha;

                    // 无效样本按黑色参与，而不是被跳过：计数仍然增加。
                    let to_ycrcb = |rgb: &mut [f32; 4], valid: bool| {
                        for value in rgb.iter_mut().take(3) {
                            *value *= f32::from(u8::from(valid));
                        }
                        rgb_to_ycrcb(rgb[0], rgb[1], rgb[2])
                    };
                    let left_color = to_ycrcb(&mut left, left_valid);
                    let right_color = to_ycrcb(&mut right, right_valid);

                    let mut add = |plane: usize, values: &[f32; 3]| {
                        column.counts[plane] += 1;
                        for channel in 0..3 {
                            column.sums[plane][channel] =
                                round_half(column.sums[plane][channel] + values[channel]);
                        }
                    };
                    // 内部平面还要求两路都有效，且离重叠区两端各 4 行。
                    if left_valid && right_valid && row >= column.start + 4 && row < column.end - 4
                    {
                        add(1, &left_color);
                        add(2, &right_color);
                    }
                    if left_valid {
                        add(0, &left_color);
                    }
                    if right_valid {
                        add(3, &right_color);
                    }
                }
            }

            for x in first_column..last_column {
                let column = &columns[x - first_column];
                for plane in 0..4 {
                    let index = x + plane * width;
                    // SAFETY: 每个 tile 只写自己那几列，`parallel_for_rows` 交出的 tile 区间
                    // 互不重叠，所以没有别的线程碰这个下标。
                    unsafe { counts.write(index, column.counts[plane]) };
                    // SAFETY: 同上。
                    unsafe { sums_y.write(index, column.sums[plane][0]) };
                    // SAFETY: 同上。
                    unsafe { sums_cr.write(index, column.sums[plane][1]) };
                    // SAFETY: 同上。
                    unsafe { sums_cb.write(index, column.sums[plane][2]) };
                }
            }
        }
    });
    Ok(out)
}
