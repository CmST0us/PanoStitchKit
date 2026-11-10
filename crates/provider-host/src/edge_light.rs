// SPDX-License-Identifier: LicenseRef-Proprietary

//! 边缘补偿的逐列光度统计。
//!
//! 每一列按遮罩边界解出重叠区，把区内像素按位置 t 归到 8 个（重叠的）区间里，累加
//! `YCrCb` 的和与计数，另外统计中段的亮度与 16 桶直方图。
//!
//! 累加**必须**逐次过 half：着色器在 half 精度上累加。因此列内的 y 顺序也是契约的一部分
//! ——可以并行不同的列，不能并行同一列的行。

use pano_contracts::{ChannelOrder, ColorSpec, SampleType};
use pano_core::{Error, ErrorCode, Result, domain};

use crate::edge_mask_tables::EdgeMaskByteTables;
pub use crate::half_rounding::HalfRounding;
use crate::half_rounding::{self, round_to_half};
use crate::image_view::{ImageBuffer, ImageSpan, channel_index};
use crate::metal_compatible_math::metal_fast_reciprocal;
use crate::parallel_for::{SharedMut, parallel_for_rows};

/// 掩码与统计的列跨度固定 1920，与实际宽度无关：下游按这个跨度索引。
pub const EDGE_INFO_STRIDE: usize = 1920;
const MAXIMUM_WIDTH: u32 = 1920;
const MAXIMUM_HEIGHT: u32 = 16384;
/// 一个 tile 内的列共享一次 y 扫描。
const TILE_WIDTH: usize = 8;
/// 掩码统计的列块：每个 worker 独占完整的列块与其整数桶。
const MASK_TILE_WIDTH: usize = 16;

fn invalid(message: &str) -> Error {
    Error::new(domain::PLATFORM, ErrorCode::InvalidArgument, message)
}

/// 单路边缘光度统计。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EdgeLightStatistics {
    /// 正序与逆序的列亮度曲线，长度都等于图像宽度。
    pub curves: [Vec<f32>; 2],
    /// 64 块 × 16 桶。
    pub histogram: Vec<i32>,
    /// Y / Cr / Cb / count，各 8 个区间 × 1920 列。
    pub infos: Vec<f32>,
}

/// 掩码统计。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EdgeMaskStatistics {
    /// RGBA8：第一路有效、第二路有效、两路一致、零。
    pub mask: ImageBuffer,
    /// 上面三个通道各自的按列计数。
    pub columns: [Vec<i32>; 3],
}

/// "掩码 + 两次光度收集"的合并结果。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EdgeFrameInput {
    /// 第一路正序、逆序，第二路正序、逆序。
    pub curves: [Vec<f32>; 4],
    /// 第一路有效、第二路有效、两路一致，各按列计数。
    pub columns: [Vec<i32>; 3],
    /// 两路的 64 块 × 16 桶。
    pub histogram: [Vec<i32>; 2],
    /// 两路的区间统计。
    pub light_infos: [Vec<f32>; 2],
}

/// 一列的重叠几何与累加状态。
#[derive(Clone, Copy, Default)]
struct Column {
    overlap: i32,
    start: i32,
    low: i32,
    high: i32,
    missing: f32,
    inverse_span: f32,
    edge: f32,
    counts: [i32; 8],
    sums: [[f32; 3]; 8],
    luminance: f32,
}

/// 从两路的有效计数解出这一列的重叠区与取样窗口。
///
/// missing 是"没有重叠的比例"。重叠很少时窗口向外扩 5% 高度；重叠存在时两端各收 4 行。
fn solve_column(left_count: i32, right_count: i32, height: i32, eye: u32) -> Column {
    let mut column = Column {
        overlap: (left_count - height + right_count).max(0),
        start: height - right_count,
        ..Column::default()
    };
    let end = left_count;
    column.low = column.start;
    column.high = end;
    column.missing = (-(column.overlap as f32)).mul_add(metal_fast_reciprocal(height as f32), 1.0);
    let margin = (height as f32 * 0.05).ceil() as i32;
    if eye == 0 && column.missing > 0.3 {
        column.low = (column.start - margin).clamp(0, height);
    } else if eye != 0 && column.missing > 0.3 {
        column.high = (end + margin).clamp(0, height);
    }
    if column.missing > 1e-4 {
        column.low = (column.start + 4).clamp(0, height);
        column.high = (end - 4).clamp(0, height);
    }
    column.inverse_span = if column.overlap > 1 {
        metal_fast_reciprocal(column.overlap as f32 - 1.0)
    } else {
        0.0
    };
    column.edge = if column.overlap > 0 {
        0.1f32.max(4.0 * metal_fast_reciprocal(column.overlap as f32))
    } else {
        0.1
    };
    column
}

/// 一个合格样本的累加。`luma` 是未过 half 的亮度，直方图用它。
#[expect(
    clippy::needless_range_loop,
    reason = "下标同时索引多张表，与 C++ 逐字对应"
)]
fn accumulate(
    column: &mut Column,
    rgb: [f32; 3],
    bins: &mut [i32],
    round_half: fn(f32) -> f32,
    t: f32,
) {
    let [r, g, b] = rgb;
    let luma = b.mul_add(0.114, g.mul_add(0.587, r * 0.299));
    let color = [
        round_half(luma),
        round_half((r - luma).mul_add(0.713, 0.5)),
        round_half((b - luma).mul_add(0.564, 0.5)),
    ];
    let regions = [
        t < column.edge,
        t < 0.3,
        (0.05..0.35).contains(&t),
        (0.2..0.6).contains(&t),
        (0.4..0.8).contains(&t),
        (0.65..0.95).contains(&t),
        t >= 0.7,
        t >= 1.0 - column.edge,
    ];
    for (region, &inside) in regions.iter().enumerate() {
        if !inside {
            continue;
        }
        column.counts[region] += 1;
        for channel in 0..3 {
            column.sums[region][channel] =
                round_half(column.sums[region][channel] + color[channel]);
        }
    }
    if (0.3..0.7).contains(&t) {
        // 亮度累加**不**过 half，与区间和不同。
        column.luminance += color[0];
        bins[(luma.mul_add(15.0, 0.5) as i32).clamp(0, 15) as usize] += 1;
    }
}

/// 这一行在这一列的位置 t。
fn position(column: &Column, y: i32) -> f32 {
    if column.overlap > 1 {
        ((y as f32 - column.start as f32) * column.inverse_span).clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// 写一列的区间统计，返回这一列的曲线值。
fn write_column_outputs(column: &Column, x: usize, infos: &SharedMut<'_, f32>) -> f32 {
    for region in 0..8 {
        for channel in 0..3 {
            // SAFETY: 第 x 列的统计项只属于处理这一列的 tile，tile 区间互不重叠。
            unsafe {
                infos.write(
                    (channel * 8 + region) * EDGE_INFO_STRIDE + x,
                    column.sums[region][channel],
                );
            };
        }
        // SAFETY: 同上。
        unsafe {
            infos.write(
                (24 + region) * EDGE_INFO_STRIDE + x,
                column.counts[region] as f32,
            );
        };
    }
    // 1e-5 不是"防止除零"的装饰：重叠为 0 时它决定曲线的量级。
    column.luminance * 255.0 * metal_fast_reciprocal((column.overlap as f32).mul_add(0.4, 1e-5))
}

/// 直方图按列归到 64 个块里。宽度不足 64 时每列自成一块，多出的列并入最后一块。
fn merge_histogram(bins: &[i32], width: usize, histogram: &mut [i32]) {
    let columns_per_block = (width / 64).max(1);
    for x in 0..width {
        let block = (x / columns_per_block).min(63);
        for bin in 0..16 {
            histogram[block * 16 + bin] += bins[x * 16 + bin];
        }
    }
}

fn require_rgba8_pair(a: &ImageSpan<'_>, b: &ImageSpan<'_>, what: &str) -> Result<()> {
    a.validate()?;
    b.validate()?;
    let x = a.descriptor;
    let y = b.descriptor;
    if x.width != y.width
        || x.height != y.height
        || x.sample != y.sample
        || x.channels != y.channels
    {
        return Err(invalid("两路图像尺寸或像素格式不一致"));
    }
    if x.sample != SampleType::Unorm8
        || !x.has_alpha
        || !y.has_alpha
        || (x.channels != ChannelOrder::Rgba && x.channels != ChannelOrder::Bgra)
    {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::Unsupported,
            format!("{what}只实现了 8 bit 四通道带 alpha 的输入"),
        ));
    }
    Ok(())
}

/// 单路的边缘光度统计。
///
/// `mask` 是 RGBA8，只采样红通道（第一路的有效性）。`left`/`right` 是每列两路的有效像素
/// 计数，取值在 [0, height]。
///
/// # Errors
///
/// 输入非法、长度不一致或视角编号无效返回 [`ErrorCode::InvalidArgument`]；格式不支持
/// 返回 [`ErrorCode::Unsupported`]；尺寸超限返回 [`ErrorCode::OutOfBounds`]。
pub fn collect_edge_light(
    image: &ImageSpan<'_>,
    mask: &ImageSpan<'_>,
    left: &[i32],
    right: &[i32],
    eye: u32,
    rounding: HalfRounding,
) -> Result<EdgeLightStatistics> {
    image.validate()?;
    mask.validate()?;
    let a = image.descriptor;
    let m = mask.descriptor;
    if a.sample != SampleType::Unorm8
        || !a.has_alpha
        || (a.channels != ChannelOrder::Rgba && a.channels != ChannelOrder::Bgra)
    {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::Unsupported,
            "边缘光度统计只实现了 8 bit 四通道带 alpha 的输入",
        ));
    }
    if m.sample != SampleType::Unorm8 || m.channels != ChannelOrder::Rgba {
        return Err(invalid("掩码必须是 RGBA8"));
    }
    if a.width != m.width || a.height != m.height {
        return Err(invalid("掩码与图像尺寸不一致"));
    }
    if a.width > MAXIMUM_WIDTH || a.height > MAXIMUM_HEIGHT {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::OutOfBounds,
            "边缘光度统计的图像超出支持的尺寸",
        ));
    }
    if left.len() != a.width as usize || right.len() != a.width as usize || eye > 1 {
        return Err(invalid("列计数长度与图像宽度不一致，或视角编号无效"));
    }
    let width = a.width as usize;
    let height = a.height as i32;
    if left
        .iter()
        .chain(right.iter())
        .any(|&count| count < 0 || count > height)
    {
        return Err(invalid("列计数落在 [0, height] 之外"));
    }

    let mut curves = [vec![0.0f32; width], vec![0.0f32; width]];
    let mut histogram = vec![0i32; 1024];
    let mut infos = vec![0.0f32; 32 * EDGE_INFO_STRIDE];
    // 每一列独占自己的桶，并行结束后再按整数精确合并。
    let mut bins = vec![0i32; width * 16];

    let red_channel = channel_index(a.channels, 0);
    let blue_channel = channel_index(a.channels, 2);
    // 归一化表**始终**用可移植舍入建，即使像素累加走原生 half：这张表决定了有效性判定
    // 落在哪个字节上。
    let mut normalized = [0.0f32; 256];
    for (index, value) in normalized.iter_mut().enumerate() {
        *value = round_to_half(index as f32 / 255.0);
    }

    {
        let [forward, backward] = &mut curves;
        let forward = SharedMut::new(forward);
        let backward = SharedMut::new(backward);
        let infos = SharedMut::new(&mut infos);
        let bins = SharedMut::new(&mut bins);
        parallel_for_rows(width.div_ceil(TILE_WIDTH), |begin, finish| {
            let round_half = half_rounding::select(rounding);
            for tile in begin..finish {
                let first = tile * TILE_WIDTH;
                let last = (first + TILE_WIDTH).min(width);
                // SAFETY: 本 tile 独占这几列的直方图桶。
                let tile_bins = unsafe { bins.slice(first * 16, last * 16) };
                let mut columns = [Column::default(); TILE_WIDTH];
                let mut first_row = height;
                let mut last_row = 0;
                for x in first..last {
                    columns[x - first] = solve_column(left[x], right[x], height, eye);
                    first_row = first_row.min(columns[x - first].low);
                    last_row = last_row.max(columns[x - first].high);
                }

                for y in first_row..last_row {
                    for x in first..last {
                        let column = &mut columns[x - first];
                        if y < column.low || y >= column.high {
                            continue;
                        }
                        let p = image.pixel(x, y as usize);
                        if normalized[p[3] as usize] < 0.99 {
                            continue;
                        }
                        let t = position(column, y);
                        // 重叠充足、或位置落在中段之外时，还要求掩码判定这一像素两路一致。
                        if (column.missing < 0.3 || (t > 0.1 && t < 0.9))
                            && normalized[mask.pixel(x, y as usize)[0] as usize] <= 0.5
                        {
                            continue;
                        }
                        let rgb = [
                            normalized[p[red_channel] as usize],
                            normalized[p[1] as usize],
                            normalized[p[blue_channel] as usize],
                        ];
                        let local = (x - first) * 16;
                        accumulate(
                            column,
                            rgb,
                            &mut tile_bins[local..local + 16],
                            round_half,
                            t,
                        );
                    }
                }

                for x in first..last {
                    let curve = write_column_outputs(&columns[x - first], x, &infos);
                    // SAFETY: 正序第 x 项与逆序第 width-1-x 项都只属于这一列。
                    unsafe { forward.write(x, curve) };
                    // SAFETY: 同上。
                    unsafe { backward.write(width - 1 - x, curve) };
                }
            }
        });
    }

    merge_histogram(&bins, width, &mut histogram);
    Ok(EdgeLightStatistics {
        curves,
        histogram,
        infos,
    })
}

/// 物化掩码图像的版本。宽度至少 32——原生 dispatch 在更窄时会超出组上限，这个下限跟着
/// 一起保留。
///
/// # Errors
///
/// 输入非法或阈值越界返回 [`ErrorCode::InvalidArgument`]；格式不支持返回
/// [`ErrorCode::Unsupported`]；尺寸超限返回 [`ErrorCode::OutOfBounds`]。
pub fn collect_edge_mask(
    first: &ImageSpan<'_>,
    second: &ImageSpan<'_>,
    threshold: f32,
) -> Result<EdgeMaskStatistics> {
    require_rgba8_pair(first, second, "掩码统计")?;
    let a = first.descriptor;
    if a.width < 32 || a.width > MAXIMUM_HEIGHT || a.height > MAXIMUM_HEIGHT {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::OutOfBounds,
            "掩码统计的图像超出支持的尺寸",
        ));
    }
    if !threshold.is_finite() || !(0.0..=1.0).contains(&threshold) {
        return Err(invalid("图像差异阈值不在 [0,1] 内"));
    }

    let mut mask_descriptor = a;
    // 掩码固定 RGBA8：三个通道分别是两路的有效性与一致性，与输入的字节顺序无关。
    mask_descriptor.channels = ChannelOrder::Rgba;
    mask_descriptor.has_alpha = true;
    mask_descriptor.color = ColorSpec::default();
    let mut mask = ImageBuffer::allocate(mask_descriptor)?;
    let width = a.width as usize;
    let height = a.height as usize;
    let mut columns = [vec![0i32; width], vec![0i32; width], vec![0i32; width]];

    let tables = EdgeMaskByteTables::new(threshold);
    let stride = mask.row_stride;
    {
        let target = SharedMut::new(&mut mask.pixels);
        let [left, right, both] = &mut columns;
        let left = SharedMut::new(left);
        let right = SharedMut::new(right);
        let both = SharedMut::new(both);
        parallel_for_rows(width.div_ceil(MASK_TILE_WIDTH), |begin, end| {
            for tile in begin..end {
                let first_x = tile * MASK_TILE_WIDTH;
                let last = ((tile + 1) * MASK_TILE_WIDTH).min(width);
                // SAFETY: 本 tile 独占这几列的计数。
                let left = unsafe { left.slice(first_x, last) };
                // SAFETY: 同上。
                let right = unsafe { right.slice(first_x, last) };
                // SAFETY: 同上。
                let both = unsafe { both.slice(first_x, last) };
                for y in 0..height {
                    for x in first_x..last {
                        let p = first.pixel(x, y);
                        let q = second.pixel(x, y);
                        let left_valid = tables.normalized[p[3] as usize] > tables.alpha;
                        let right_valid = tables.normalized[q[3] as usize] > tables.alpha;
                        // 两路格式相同，因此"最大 RGB 差"与通道顺序无关。
                        let matched = left_valid && right_valid && tables.matches(p, q);
                        let offset = y * stride + x * 4;
                        // SAFETY: 掩码里第 x 列的像素只属于本 tile。
                        let pixel = unsafe { target.slice(offset, offset + 3) };
                        pixel[0] = if left_valid { 255 } else { 0 };
                        pixel[1] = if right_valid { 255 } else { 0 };
                        pixel[2] = if matched { 255 } else { 0 };
                        left[x - first_x] += i32::from(left_valid);
                        right[x - first_x] += i32::from(right_valid);
                        both[x - first_x] += i32::from(matched);
                    }
                }
            }
        });
    }
    Ok(EdgeMaskStatistics { mask, columns })
}

/// 与"掩码 + 两次光度收集"等价，但不物化掩码图像。列计数在同一个 tile 内先算完，然后
/// 两路的像素还在缓存里时一并消费。
///
/// # Errors
///
/// 同 [`collect_edge_mask`]。
#[expect(
    clippy::needless_range_loop,
    reason = "下标同时索引多张表，与 C++ 逐字对应"
)]
pub fn collect_edge_frame_input(
    first: &ImageSpan<'_>,
    second: &ImageSpan<'_>,
    threshold: f32,
    rounding: HalfRounding,
) -> Result<EdgeFrameInput> {
    require_rgba8_pair(first, second, "边缘统计")?;
    let a = first.descriptor;
    if a.width < 32 || a.width > MAXIMUM_WIDTH || a.height > MAXIMUM_HEIGHT {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::OutOfBounds,
            "边缘统计的图像超出支持的尺寸",
        ));
    }
    if !threshold.is_finite() || !(0.0..=1.0).contains(&threshold) {
        return Err(invalid("图像差异阈值不在 [0,1] 内"));
    }

    let width = a.width as usize;
    let height = a.height as i32;
    let mut out = EdgeFrameInput {
        curves: [
            vec![0.0; width],
            vec![0.0; width],
            vec![0.0; width],
            vec![0.0; width],
        ],
        columns: [vec![0; width], vec![0; width], vec![0; width]],
        histogram: [vec![0; 1024], vec![0; 1024]],
        light_infos: [
            vec![0.0; 32 * EDGE_INFO_STRIDE],
            vec![0.0; 32 * EDGE_INFO_STRIDE],
        ],
    };
    let mut bins = [vec![0i32; width * 16], vec![0i32; width * 16]];

    let tables = EdgeMaskByteTables::new(threshold);
    let red_channel = channel_index(a.channels, 0);
    let blue_channel = channel_index(a.channels, 2);
    let images = [first, second];

    {
        let [c0, c1, c2, c3] = &mut out.curves;
        let curves = [
            SharedMut::new(c0),
            SharedMut::new(c1),
            SharedMut::new(c2),
            SharedMut::new(c3),
        ];
        let [k0, k1, k2] = &mut out.columns;
        let counts = [SharedMut::new(k0), SharedMut::new(k1), SharedMut::new(k2)];
        let [i0, i1] = &mut out.light_infos;
        let infos = [SharedMut::new(i0), SharedMut::new(i1)];
        let [b0, b1] = &mut bins;
        let bins = [SharedMut::new(b0), SharedMut::new(b1)];

        parallel_for_rows(width.div_ceil(TILE_WIDTH), |begin, finish| {
            let round_half = half_rounding::select(rounding);
            for tile in begin..finish {
                let first_x = tile * TILE_WIDTH;
                let last_x = (first_x + TILE_WIDTH).min(width);
                // SAFETY: 本 tile 独占这几列的计数与直方图桶。
                let left = unsafe { counts[0].slice(first_x, last_x) };
                // SAFETY: 同上。
                let right = unsafe { counts[1].slice(first_x, last_x) };
                // SAFETY: 同上。
                let both = unsafe { counts[2].slice(first_x, last_x) };
                // SAFETY: 同上。
                let bins0 = unsafe { bins[0].slice(first_x * 16, last_x * 16) };
                // SAFETY: 同上。
                let bins1 = unsafe { bins[1].slice(first_x * 16, last_x * 16) };
                let tile_bins = [bins0, bins1];

                // 光度统计只依赖本 tile 的列计数，先把计数算完。
                for y in 0..height as usize {
                    for x in first_x..last_x {
                        let p = first.pixel(x, y);
                        let q = second.pixel(x, y);
                        let left_valid = tables.normalized[p[3] as usize] > tables.alpha;
                        let right_valid = tables.normalized[q[3] as usize] > tables.alpha;
                        let matched = left_valid && right_valid && tables.matches(p, q);
                        left[x - first_x] += i32::from(left_valid);
                        right[x - first_x] += i32::from(right_valid);
                        both[x - first_x] += i32::from(matched);
                    }
                }

                let mut columns = [[Column::default(); TILE_WIDTH]; 2];
                let mut first_row = height;
                let mut last_row = 0;
                for (eye, eye_columns) in columns.iter_mut().enumerate() {
                    for x in first_x..last_x {
                        let column =
                            solve_column(left[x - first_x], right[x - first_x], height, eye as u32);
                        first_row = first_row.min(column.low);
                        last_row = last_row.max(column.high);
                        eye_columns[x - first_x] = column;
                    }
                }

                // 交错的是两路，不是一列内的行：每一次 half 求和与亮度累加都保持公开收集器
                // 的 y 顺序。
                let [bins0, bins1] = tile_bins;
                for y in first_row..last_row {
                    for x in first_x..last_x {
                        // 掩码的红通道是**第一路**的有效性，分析第二路时用的也是它。
                        let mask_valid = tables.normalized[first.pixel(x, y as usize)[3] as usize]
                            > tables.alpha;
                        for eye in 0..2 {
                            let column = &mut columns[eye][x - first_x];
                            if y < column.low || y >= column.high {
                                continue;
                            }
                            let p = images[eye].pixel(x, y as usize);
                            if tables.normalized[p[3] as usize] < 0.99 {
                                continue;
                            }
                            let t = position(column, y);
                            if (column.missing < 0.3 || (t > 0.1 && t < 0.9)) && !mask_valid {
                                continue;
                            }
                            let rgb = [
                                tables.normalized[p[red_channel] as usize],
                                tables.normalized[p[1] as usize],
                                tables.normalized[p[blue_channel] as usize],
                            ];
                            let local = (x - first_x) * 16;
                            let eye_bins: &mut [i32] =
                                if eye == 0 { &mut *bins0 } else { &mut *bins1 };
                            accumulate(
                                column,
                                rgb,
                                &mut eye_bins[local..local + 16],
                                round_half,
                                t,
                            );
                        }
                    }
                }

                for (eye, eye_columns) in columns.iter().enumerate() {
                    for x in first_x..last_x {
                        let curve = write_column_outputs(&eye_columns[x - first_x], x, &infos[eye]);
                        // SAFETY: 曲线的第 x 项与第 width-1-x 项只属于这一列。
                        unsafe { curves[eye * 2].write(x, curve) };
                        // SAFETY: 同上。
                        unsafe { curves[eye * 2 + 1].write(width - 1 - x, curve) };
                    }
                }
            }
        });
    }

    for eye in 0..2 {
        merge_histogram(&bins[eye], width, &mut out.histogram[eye]);
    }
    Ok(out)
}
