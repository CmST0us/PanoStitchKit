// SPDX-License-Identifier: LicenseRef-Proprietary

//! 补偿的直方图归约、曲线滤波、块划分与区域评估。
//!
//! 这一段决定"把画面横向切成哪些块"以及"每个块能不能信任"。切法变了，后面所有的增益
//! 都跟着变，因此块边界的搜索、抑制半径与排序都逐字保留。
//!
//! 特别地：候选峰的排序**没有坐标次序作为平局的第二关键字**。等强度候选的相对顺序因此
//! 依赖标准库 sort 的实现。参考实现如此（libc++ 的 `std::sort`），改成稳定排序会改变块
//! 划分——所以这里逐步复刻了 libc++ 的内省排序（`libcxx_sort`），而不是用 Rust 的
//! `sort_unstable_by`。
//!
//! C++ 在这些函数里关闭了浮点收缩，这里逐位一致：显式的 `fma` 写成 `mul_add`，float 与
//! double 的比较边界逐字保留。

#[cfg(target_arch = "nvptx64")]
use crate::device_prelude::*;
use pano_core::profile::ProfileScope;
use pano_core::{Error, ErrorCode, Result, Status, domain};

use crate::compensation_gains::{
    CompensationAreas, CompensationBlocks, CompensationGrayStatistics,
};
use crate::compensation_validation::clamp;

/// 逐列的部分统计。这里只保留向量部分：比较图像本身属于图像采集阶段。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CompensationHistogram {
    /// 每列左路的有效行数。
    pub valid_left: Vec<i32>,
    /// 每列右路的有效行数。
    pub valid_right: Vec<i32>,
    /// 每列一致的像素数。
    pub matches: Vec<i32>,
    /// 每列：左灰度和/计数、右灰度和/计数。
    pub gray: Vec<f32>,
    /// 每列两张 24-bin 直方图。
    pub histogram: Vec<i32>,
}

/// 归约后的直方图与灰度曲线。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CompensationHistogramSummary {
    /// 左/右的逐列均值（字节尺度）。
    pub gray: [Vec<f32>; 2],
    /// 左/右逐列均值的反向副本。
    pub reversed_gray: [Vec<f32>; 2],
    /// 左/右直方图，各 64 块 × 24 bin。
    pub histogram: [Vec<i32>; 2],
}

fn invalid(message: &str) -> Error {
    Error::new(domain::CONTRACTS, ErrorCode::InvalidArgument, message)
}

/// C++ `std::is_sorted`：不存在后一项小于前一项的位置。
fn is_sorted(values: &[i32]) -> bool {
    values.windows(2).all(|pair| pair[1] >= pair[0])
}

/// C++ 整数 `std::clamp`。`low > high` 时不 panic。
fn clamp_i32(value: i32, low: i32, high: i32) -> i32 {
    if value < low {
        low
    } else if high < value {
        high
    } else {
        value
    }
}

/// 把逐列部分统计归约成曲线与块直方图。
///
/// # Errors
///
/// 尺寸或取值非法、均值溢出返回 [`ErrorCode::InvalidArgument`]。
pub fn reduce_histogram(input: &CompensationHistogram) -> Result<CompensationHistogramSummary> {
    let _profile = ProfileScope::new("cpu.reduceHistogram");
    let w = input.valid_left.len();
    if w == 0
        || w > 16384
        || input.valid_right.len() != w
        || input.matches.len() != w
        || input.gray.len() != w * 4
        || input.histogram.len() != w * 48
    {
        return Err(invalid("Invalid partial histogram dimensions"));
    }
    if input.gray.iter().any(|&v| !v.is_finite() || v < 0.0) {
        return Err(invalid("Invalid partial gray statistic"));
    }
    if input.histogram.iter().any(|&v| !(0..=16384).contains(&v)) {
        return Err(invalid("Invalid partial histogram count"));
    }
    let mut out = CompensationHistogramSummary {
        gray: [vec![0.0; w], vec![0.0; w]],
        reversed_gray: [vec![0.0; w], vec![0.0; w]],
        histogram: [vec![0; 64 * 24], vec![0; 64 * 24]],
    };
    let block_width = (w / 64).max(1);
    for x in 0..w {
        let block = (x / block_width).min(63);
        for eye in 0..2 {
            let value =
                (input.gray[x * 4 + eye * 2] * 255.0) / (input.gray[x * 4 + eye * 2 + 1] + 1e-5);
            if !value.is_finite() {
                return Err(invalid("Partial gray average overflow"));
            }
            out.gray[eye][x] = value;
            out.reversed_gray[eye][w - 1 - x] = value;
            for bin in 0..24 {
                out.histogram[eye][block * 24 + bin] += input.histogram[x * 48 + eye * 24 + bin];
            }
        }
    }
    Ok(out)
}

/// 对两条曲线做双向递归滤波：前向曲线更新为双向均值，反向曲线保持在递归后的状态——
/// 两者的最终状态不同，不能只算一遍再复制。
///
/// # Errors
///
/// 参数、尺寸或取值非法返回 [`ErrorCode::InvalidArgument`]；此时 `summary` 不被修改。
#[expect(
    clippy::manual_midpoint,
    reason = "`(a + b) * 0.5` 的舍入与 C++ 逐位一致，`f32::midpoint` 不同"
)]
pub fn filter_gray_curves(summary: &mut CompensationHistogramSummary, alpha: f32) -> Status {
    let w = summary.gray[0].len();
    if w == 0 || w > 16384 || !alpha.is_finite() || alpha < 0.0 || alpha > 1.0 {
        return Err(invalid("Invalid compensation curve filter parameters"));
    }
    for eye in 0..2 {
        if summary.gray[eye].len() != w || summary.reversed_gray[eye].len() != w {
            return Err(invalid("Compensation curve sizes differ"));
        }
        for curve in [&summary.gray[eye], &summary.reversed_gray[eye]] {
            if curve
                .iter()
                .any(|&x| !x.is_finite() || x < 0.0 || x > 255.0)
            {
                return Err(invalid("Invalid compensation gray curve value"));
            }
        }
    }
    for eye in 0..2 {
        let forward = &mut summary.gray[eye];
        let reverse = &mut summary.reversed_gray[eye];
        for i in 0..w {
            let previous = if i != 0 { i - 1 } else { w - 1 };
            forward[i] = alpha.mul_add(forward[previous] - forward[i], forward[i]);
            reverse[i] = alpha.mul_add(reverse[previous] - reverse[i], reverse[i]);
        }
        for i in 0..w {
            forward[i] = (reverse[w - 1 - i] + forward[i]) * 0.5;
        }
    }
    Ok(())
}

/// 按峰位调整块边界。
///
/// `centers` 同时携带已初始化的先前状态；最后一个 center 被保留，没有峰时全部 center
/// 都保留。
///
/// # Errors
///
/// 几何非法、`sorted_peaks` 未排序或坐标越界返回 [`ErrorCode::InvalidArgument`]。
#[expect(
    clippy::needless_range_loop,
    reason = "下标同时索引多张表，与 C++ 逐字对应"
)]
pub fn adjust_blocks(
    width: usize,
    block_width: usize,
    centers: &[i32],
    sorted_peaks: &[i32],
) -> Result<CompensationBlocks> {
    let mut out = adjust_block_boundaries(width, block_width, centers, sorted_peaks)?;
    out.column_blocks.resize(width, 0);
    let n = centers.len();
    let mut x = 0;
    for block in 0..n {
        let end = (out.ends[block].max(0) as usize).min(width);
        while x < end {
            out.column_blocks[x] = block as i32;
            x += 1;
        }
    }
    Ok(out)
}

pub(crate) fn adjust_block_boundaries(
    width: usize,
    block_width: usize,
    centers: &[i32],
    sorted_peaks: &[i32],
) -> Result<CompensationBlocks> {
    let n = centers.len();
    if width == 0
        || width > 16384
        || block_width == 0
        || block_width > width
        || n == 0
        || n > width / block_width
        || !is_sorted(sorted_peaks)
    {
        return Err(invalid("Invalid compensation block geometry"));
    }
    let width_i32 = width as i32;
    if centers
        .iter()
        .chain(sorted_peaks)
        .any(|&x| x < 0 || x >= width_i32)
    {
        return Err(invalid("Compensation block coordinate out of range"));
    }
    let bw = block_width;
    let mut out = CompensationBlocks {
        centers: centers.to_vec(),
        ends: (0..n)
            .map(|i| {
                if i + 1 < n {
                    ((i + 1) * bw) as i32
                } else {
                    width_i32
                }
            })
            .collect(),
        peak_groups: vec![0; n],
        column_blocks: Vec::new(),
    };
    if !sorted_peaks.is_empty() {
        let mut desired = out.ends.clone();
        let mut distance = vec![i32::MAX; n];
        for &peak in sorted_peaks {
            // C++ 的整数除法向零截断，Rust 的 `/` 相同。
            let block = (peak - (bw / 2) as i32) / bw as i32;
            if block >= 0 && block < n as i32 {
                let block = block as usize;
                let d = (peak - out.ends[block]).abs();
                if d < distance[block] {
                    distance[block] = d;
                    desired[block] = peak;
                }
            }
        }
        for i in 0..n - 1 {
            out.ends[i] = clamp_i32(
                desired[i],
                (i * bw + bw / 2) as i32,
                ((i + 2) * bw - bw / 2) as i32,
            );
            out.centers[i] = (out.ends[(i + n - 1) % n] % width_i32 + out.ends[i]) / 2;
        }
        let mut block = 0;
        for (peak, &position) in sorted_peaks.iter().enumerate() {
            while block < n {
                out.peak_groups[block] = if peak + 1 == sorted_peaks.len() {
                    out.peak_groups[0]
                } else {
                    peak as i32
                };
                let reached = out.ends[block] >= position;
                block += 1;
                if reached {
                    break;
                }
            }
        }
    }
    Ok(out)
}

/// 评估每个块的重叠有效性、可用性、不一致比例与覆盖比例。
///
/// # Errors
///
/// 几何或列计数非法返回 [`ErrorCode::InvalidArgument`]。
#[expect(
    clippy::needless_range_loop,
    reason = "下标同时索引多张表，与 C++ 逐字对应"
)]
pub fn evaluate_areas(
    height: usize,
    valid_left: &[i32],
    valid_right: &[i32],
    matches: &[i32],
    block_ends: &[i32],
) -> Result<CompensationAreas> {
    let w = valid_left.len();
    let n = block_ends.len();
    if height == 0
        || height > 16384
        || w == 0
        || w > 16384
        || valid_right.len() != w
        || matches.len() != w
        || n == 0
        || n > w
        || !is_sorted(block_ends)
        || block_ends[0] < 0
        || block_ends[n - 1] != w as i32
    {
        return Err(invalid("Invalid compensation area geometry"));
    }
    let height_i32 = height as i32;
    if valid_left
        .iter()
        .chain(valid_right)
        .chain(matches)
        .any(|&x| x < 0 || x > height_i32)
    {
        return Err(invalid("Invalid compensation column count"));
    }
    Ok(areas_from_columns(block_ends, |x| {
        area_column(valid_left[x], valid_right[x], matches[x], height_i32)
    }))
}

#[inline]
pub(crate) fn area_column(left: i32, right: i32, matches: i32, height: i32) -> (i32, f32, f32) {
    let h = height as f32;
    let overlap = clamp_i32(left + right - height, 0, height) as f32;
    (
        i32::from(overlap / h >= 0.7),
        overlap / (h + 1e-6),
        1.0 - (matches as f32 + 1e-4) / (overlap + 1e-4),
    )
}

pub(crate) fn areas_from_columns(
    block_ends: &[i32],
    column: impl Fn(usize) -> (i32, f32, f32),
) -> CompensationAreas {
    let n = block_ends.len();
    let mut out = CompensationAreas {
        overlap_valid: vec![0; n],
        usable: vec![1; n],
        initial_flags: vec![1; n],
        mismatch: vec![0.0; n],
        coverage: vec![0.0; n],
    };
    // 原始累加器把上一块归一化后的值带进下一块，所以它们在循环外声明。
    let mut mismatch = 0.0f32;
    let mut coverage = 0.0f32;
    let mut start = 0i32;
    for block in 0..n {
        let mut valid = 0i32;
        for x in start as usize..block_ends[block] as usize {
            let (good, fraction, delta) = column(x);
            valid += good;
            coverage += fraction;
            mismatch += delta;
        }
        let size = (f64::from(block_ends[block] - start) + 1e-6) as f32;
        mismatch /= size;
        let valid_ratio = valid as f32 / size;
        if f64::from(valid_ratio) > 0.45 {
            out.overlap_valid[block] = 1;
        }
        let limit = if out.overlap_valid[block] != 0 {
            0.7
        } else {
            0.3
        };
        if f64::from(mismatch) > limit {
            out.usable[block] = 0;
        }
        coverage /= size;
        out.mismatch[block] = clamp(mismatch, 0.0, 1.0);
        out.coverage[block] = clamp(coverage, 0.0, 1.0);
        start = block_ends[block];
    }
    out.usable[0] = 0;
    out.usable[n - 1] = 0;
    for block in 0..n {
        if out.usable[block] == 0 {
            continue;
        }
        let previous = (block + n - 1) % n;
        let next = (block + 1) % n;
        if out.usable[previous] == 0 || out.usable[next] == 0 {
            let overlap = out.overlap_valid[block] != 0;
            let center = if overlap { -0.7 } else { -0.3 };
            let radius = if overlap {
                0.100_000_001_490_116_12
            } else {
                0.150_000_005_960_464_48
            };
            if (f64::from(out.mismatch[block]) + center).abs() < radius {
                out.usable[block] = 0;
            }
        }
    }
    out
}

/// 完整边界搜索的结果。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CompensationBoundary {
    /// 滤波后的曲线，含反向缓冲的状态。
    pub filtered: CompensationHistogramSummary,
    /// 抑制后的峰位，升序。
    pub peaks: Vec<i32>,
    /// 块划分。
    pub blocks: CompensationBlocks,
    /// 区域评估。
    pub areas: CompensationAreas,
}

/// 完整的边界搜索序列，含逐帧统计与已初始化的块中心。返回的 `filtered` 曲线包含反向
/// 缓冲的状态。
///
/// # Errors
///
/// 曲线与列计数宽度不一致、几何或取值非法返回 [`ErrorCode::InvalidArgument`]。
pub fn search_boundary(
    summary: &CompensationHistogramSummary,
    partial: &CompensationHistogram,
    height: usize,
    block_width: usize,
    centers: &[i32],
    alpha: f32,
) -> Result<CompensationBoundary> {
    let _profile = ProfileScope::new("cpu.searchBoundary");
    let w = summary.gray[0].len();
    if w != partial.valid_left.len() {
        return Err(invalid("Boundary curve and count widths differ"));
    }
    adjust_blocks(w, block_width, centers, &[])?;
    let mut filtered = summary.clone();
    filter_gray_curves(&mut filtered, alpha)?;
    boundary_from_filtered(filtered, partial, height, block_width, centers)
}

pub(crate) fn boundary_from_filtered(
    filtered: CompensationHistogramSummary,
    partial: &CompensationHistogram,
    height: usize,
    block_width: usize,
    centers: &[i32],
) -> Result<CompensationBoundary> {
    let w = filtered.gray[0].len();
    let mut candidates: Vec<(i32, f32)> = Vec::new();
    for i in 0..w.saturating_sub(1) {
        let strength = (filtered.gray[0][i + 1] - filtered.gray[0][i]).abs();
        if strength > 0.7 {
            candidates.push((i as i32, strength));
        }
    }
    let peaks = select_boundary_peaks(w, block_width, candidates);
    let blocks = adjust_blocks(w, block_width, centers, &peaks)?;
    let areas = evaluate_areas(
        height,
        &partial.valid_left,
        &partial.valid_right,
        &partial.matches,
        &blocks.ends,
    )?;
    Ok(CompensationBoundary {
        filtered,
        peaks,
        blocks,
        areas,
    })
}

/// Suppress peaks in the reference sort order. Equal strengths retain the
/// comparator's original libc++ tie behavior, including candidates from adjacent tiles.
pub(crate) fn select_boundary_peaks(
    w: usize,
    block_width: usize,
    mut candidates: Vec<(i32, f32)>,
) -> Vec<i32> {
    // 原生比较器没有坐标平局键；等强度候选的次序就是 libc++ sort 给出的次序。
    libcxx_sort(&mut candidates, &|a: &(i32, f32), b: &(i32, f32)| a.1 > b.1);
    let mut peaks = Vec::new();
    let mut suppressed = vec![false; w];
    let bw = block_width as i32;
    for &(position, _) in &candidates {
        if suppressed[position as usize] {
            continue;
        }
        peaks.push(position);
        let first = (position - bw).max(0);
        let last = (w as i32 - 1).min(position + bw);
        for i in first..=last {
            suppressed[i as usize] = true;
        }
    }
    peaks.sort_unstable();
    peaks
}

fn invalid_gray_inputs() -> Error {
    invalid("Invalid compensation gray statistics inputs")
}

#[expect(
    clippy::needless_range_loop,
    reason = "下标同时索引多张表，与 C++ 逐字对应"
)]
fn validate_gray_inputs(
    summary: &CompensationHistogramSummary,
    blocks: &CompensationBlocks,
    areas: &CompensationAreas,
    block_width: usize,
    previous_means: &[Vec<f32>; 2],
    spread_threshold: f32,
) -> Result<(usize, usize)> {
    let w = summary.gray[0].len();
    let n = blocks.ends.len();
    if w == 0
        || w > 16384
        || n == 0
        || n > 64
        || block_width == 0
        || block_width > w
        || n > w / block_width
        || areas.usable.len() != n
        || areas.overlap_valid.len() != n
        || areas.mismatch.len() != n
        || areas.coverage.len() != n
        || !spread_threshold.is_finite()
        || spread_threshold < 0.0
        || spread_threshold > 2.0
    {
        return Err(invalid_gray_inputs());
    }
    let mut start = 0;
    for &end in &blocks.ends {
        if end <= start || end > w as i32 {
            return Err(invalid_gray_inputs());
        }
        start = end;
    }
    if start != w as i32 {
        return Err(invalid_gray_inputs());
    }
    for eye in 0..2 {
        if summary.gray[eye].len() != w
            || summary.histogram[eye].len() != 1536
            || previous_means[eye].len() != n
        {
            return Err(invalid_gray_inputs());
        }
        if summary.gray[eye]
            .iter()
            .any(|&v| !v.is_finite() || v < 0.0 || v > 255.0)
        {
            return Err(invalid_gray_inputs());
        }
        // 先前的块均值在原生的无效块插值后可能为负。
        if previous_means[eye].iter().any(|v| !v.is_finite()) {
            return Err(invalid_gray_inputs());
        }
        if summary.histogram[eye].iter().any(|&v| v < 0) {
            return Err(invalid_gray_inputs());
        }
    }
    for i in 0..n {
        if !(0..=1).contains(&areas.usable[i]) || !(0..=1).contains(&areas.overlap_valid[i]) {
            return Err(invalid_gray_inputs());
        }
        for v in [areas.mismatch[i], areas.coverage[i]] {
            if !v.is_finite() || v < 0.0 || v > 1.0 {
                return Err(invalid_gray_inputs());
            }
        }
    }
    Ok((w, n))
}

/// 计算块级灰度统计。统计保留上一帧的块均值作为初始累加器。
///
/// # Errors
///
/// 输入尺寸或取值非法返回 [`ErrorCode::InvalidArgument`]。
#[expect(
    clippy::needless_range_loop,
    reason = "下标同时索引多张表，与 C++ 逐字对应"
)]
pub fn calculate_gray_statistics(
    summary: &CompensationHistogramSummary,
    blocks: &CompensationBlocks,
    areas: &CompensationAreas,
    block_width: usize,
    previous_means: &[Vec<f32>; 2],
    spread_threshold: f32,
) -> Result<CompensationGrayStatistics> {
    let _profile = ProfileScope::new("cpu.calculateGrayStatistics");
    let (w, n) = validate_gray_inputs(
        summary,
        blocks,
        areas,
        block_width,
        previous_means,
        spread_threshold,
    )?;
    Ok(gray_from_shapes(
        summary,
        blocks,
        areas,
        block_width,
        previous_means,
        w,
        n,
        |b| {
            let from = b * 24;
            let to = from + 24;
            block_histogram_shape(
                [
                    &summary.histogram[0][from..to],
                    &summary.histogram[1][from..to],
                ],
                spread_threshold,
            )
        },
    ))
}

/// Normalized fixed-grid histogram and its per-block descriptors.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct BlockHistogramShape {
    pub(crate) histogram: [[f32; 24]; 2],
    pub(crate) similarity: f32,
    pub(crate) peak_mass: f32,
    pub(crate) spread: f32,
}

pub(crate) fn block_histogram_shape(
    inputs: [&[i32]; 2],
    spread_threshold: f32,
) -> BlockHistogramShape {
    let mut out = BlockHistogramShape::default();
    for eye in 0..2 {
        let counts = inputs[eye];
        let mut sum = 0.0f32;
        for &count in counts {
            sum += count as f32;
        }
        for (b, &count) in counts.iter().enumerate() {
            out.histogram[eye][b] = if f64::from(sum.abs()) > 0.0001 {
                count as f32 / sum
            } else {
                0.0
            };
        }
    }
    let l = &out.histogram[0];
    let r = &out.histogram[1];
    let mut dot = 0.0f32;
    let mut ll = 1e-5f32;
    let mut rr = 1e-5f32;
    for b in 0..24 {
        dot = l[b].mul_add(r[b], dot);
        ll = l[b].mul_add(l[b], ll);
        rr = r[b].mul_add(r[b], rr);
    }
    ll = ll.sqrt();
    rr = rr.sqrt();
    out.similarity = if ll < 1e-4 || rr < 1e-4 {
        1e-5
    } else {
        (f64::from(dot / (ll * rr)) + 1e-5) as f32
    };
    let mut modes = [0i32; 2];
    let mut mass = [0.0f32; 2];
    let mut spread = [0.0f32; 2];
    for eye in 0..2 {
        let h = &out.histogram[eye];
        for b in 0..22 {
            let sum = (h[b] + h[b + 1]) + h[b + 2];
            if f64::from(sum - mass[eye]) > 1e-5 {
                mass[eye] = sum;
                modes[eye] = b as i32 + 1;
            }
        }
        for b in 0..24 {
            let distance = (b as i32 - modes[eye]).abs();
            if distance <= 1 {
                continue;
            }
            let weight = if distance == 2 {
                0.5
            } else {
                1.0 + clamp(((distance - 1) as f32 + -2.0) / 23.0, 0.0, 1.0)
            };
            spread[eye] = weight.mul_add(h[b], spread[eye]);
        }
    }
    let mass_min = mass[0].min(mass[1]);
    out.peak_mass = mass_min;
    let spread_max = spread[0].max(spread[1]);
    out.spread = spread_max;
    if spread_max < spread_threshold && out.similarity < 0.8 {
        let m = (mass[0] + mass[1]).mul_add(0.5, 1e-5);
        let s = (spread[0] + spread[1]).mul_add(0.5, 1e-5);
        let mut score = m / (m + s);
        let mode_distance = f64::from((modes[0] - modes[1]).abs()).min(12.0) as f32;
        score = ((24.0 - mode_distance) * score) / 24.0;
        out.similarity = clamp(score, 0.0, 1.0).max(out.similarity);
    }
    out
}

pub(crate) fn gray_from_shapes(
    summary: &CompensationHistogramSummary,
    blocks: &CompensationBlocks,
    areas: &CompensationAreas,
    block_width: usize,
    previous_means: &[Vec<f32>; 2],
    w: usize,
    n: usize,
    block_shape: impl Fn(usize) -> BlockHistogramShape,
) -> CompensationGrayStatistics {
    let mut out = CompensationGrayStatistics {
        means: previous_means.clone(),
        classes: areas.usable.clone(),
        similarity: vec![0.0; n],
        peak_mass: vec![0.0; n],
        spread: vec![0.0; n],
        normalized_histogram: [vec![0.0; n * 24], vec![0.0; n * 24]],
        ..CompensationGrayStatistics::default()
    };
    let width = w as i32;
    for i in 0..n {
        let begin = if i != 0 {
            blocks.ends[i - 1]
        } else {
            -((block_width / 3) as i32)
        };
        let end = if i + 1 == n {
            (w + block_width / 3) as i32
        } else {
            blocks.ends[i]
        };
        for x in begin..end {
            for eye in 0..2 {
                // C++ 写的是 `gray + mean`；float 加法可交换，`+=` 逐位相同。
                out.means[eye][i] += summary.gray[eye][((x + width) % width) as usize];
            }
        }
        for eye in 0..2 {
            out.means[eye][i] = clamp(out.means[eye][i] / (end - begin) as f32, 0.0, 255.0) / 255.0;
        }
        let shape = block_shape(i);
        for eye in 0..2 {
            out.normalized_histogram[eye][i * 24..(i + 1) * 24]
                .copy_from_slice(&shape.histogram[eye]);
        }
        let mass_min = shape.peak_mass;
        let spread_max = shape.spread;
        out.peak_mass[i] = mass_min;
        out.spread[i] = spread_max;
        out.similarity[i] = shape.similarity;
        let similarity = out.similarity[i];
        // 保留原生的分支顺序与 float/double 比较边界。
        let mut usable = out.classes[i];
        let left = out.means[0][i];
        let right = out.means[1][i];
        let mismatch = areas.mismatch[i];
        let coverage = areas.coverage[i];
        // C++ 用 goto 跳过第二条重分类；这里用标志表达同一条控制流。
        let mut promoted = false;
        if usable == 0 && i != 0 && i + 1 != n && mass_min > 0.95 && mismatch < 0.8 {
            usable = 1;
            out.classes[i] = 1;
            promoted = true;
        }
        if !promoted
            && (mass_min < 0.5 || (mass_min < 0.7 && spread_max > 0.25 && similarity < 0.75))
        {
            usable = 0;
            out.classes[i] = 0;
        }
        if areas.overlap_valid[i] != 0 {
            if usable == 0 {
                if (mismatch < 0.5 && similarity > 0.75)
                    || (similarity > 0.8 && mismatch < 0.8)
                    || similarity > 0.9
                {
                    out.classes[i] = 2;
                    continue;
                }
                if mismatch > 0.9 && f64::from(similarity) > 0.76 && f64::from(mass_min) > 0.97 {
                    out.classes[i] = 4;
                    continue;
                }
            }
            if left.max(right) / left.min(right) > 2.0
                && mismatch < 0.3
                && f64::from(similarity) > 0.9
                && f64::from(mass_min) > 0.97
            {
                out.classes[i] = 4;
                continue;
            }
        }
        if usable == 0
            && mismatch > 0.9
            && f64::from(coverage) > 0.32
            && f64::from(similarity) > 0.8
            && f64::from(mass_min) > 0.9
        {
            out.classes[i] = 3;
            continue;
        }
        if f64::from(coverage) > 0.9
            && (left - right).abs() < 0.3
            && mass_min >= 0.99
            && similarity > 0.75
        {
            out.classes[i] = 3;
        }
    }
    let classes = out.classes.clone();
    for i in 0..n {
        if classes[i] == 4 && (classes[(i + n - 1) % n] != 4 || classes[(i + 1) % n] != 4) {
            out.classes[i] = 3;
        }
        out.metadata[i * 2] = if i != 0 { blocks.ends[i - 1] as u32 } else { 0 };
        out.metadata[i * 2 + 1] = blocks.ends[i] as u32;
        out.metadata[128 + i] = out.similarity[i].to_bits();
        out.metadata[192 + i] = out.peak_mass[i].to_bits();
        out.metadata[256 + i] = out.means[0][i].to_bits();
        out.metadata[320 + i] = out.means[1][i].to_bits();
        out.metadata[384 + i] = out.classes[i] as u32;
    }
    out
}

// ---------------------------------------------------------------------------
// libc++ 的 std::sort（内省排序）。
//
// 候选峰的比较器没有平局键，等强度元素的最终次序由排序算法本身决定。参考结果出自
// libc++（LLVM 16 起的 `__introsort`：24 以下插入排序、128 以上 Tukey ninther、
// 等值靠右的划分、完美划分后的有限插入排序、深度 2*log2(n) 后退到堆排序），这里逐步
// 复刻，元素类型非算术，所以走的是带分支的 `__sort3/4/5`。

/// 按 libc++ `std::sort` 的步骤对 `values` 排序。`less` 必须是严格弱序。
pub(crate) fn libcxx_sort<T: Copy, F: Fn(&T, &T) -> bool>(values: &mut [T], less: &F) {
    let len = values.len();
    if len < 2 {
        return;
    }
    // __log2i：floor(log2(n))。
    let depth = 2 * (usize::BITS - 1 - len.leading_zeros()) as usize;
    introsort(values, 0, len, depth, true, less);
}

fn sort3<T: Copy, F: Fn(&T, &T) -> bool>(v: &mut [T], x: usize, y: usize, z: usize, less: &F) {
    if !less(&v[y], &v[x]) {
        if !less(&v[z], &v[y]) {
            return;
        }
        v.swap(y, z);
        if less(&v[y], &v[x]) {
            v.swap(x, y);
        }
        return;
    }
    if less(&v[z], &v[y]) {
        v.swap(x, z);
        return;
    }
    v.swap(x, y);
    if less(&v[z], &v[y]) {
        v.swap(y, z);
    }
}

fn sort4<T: Copy, F: Fn(&T, &T) -> bool>(v: &mut [T], x: [usize; 4], less: &F) {
    sort3(v, x[0], x[1], x[2], less);
    if less(&v[x[3]], &v[x[2]]) {
        v.swap(x[2], x[3]);
        if less(&v[x[2]], &v[x[1]]) {
            v.swap(x[1], x[2]);
            if less(&v[x[1]], &v[x[0]]) {
                v.swap(x[0], x[1]);
            }
        }
    }
}

fn sort5<T: Copy, F: Fn(&T, &T) -> bool>(v: &mut [T], x: [usize; 5], less: &F) {
    sort4(v, [x[0], x[1], x[2], x[3]], less);
    if less(&v[x[4]], &v[x[3]]) {
        v.swap(x[3], x[4]);
        if less(&v[x[3]], &v[x[2]]) {
            v.swap(x[2], x[3]);
            if less(&v[x[2]], &v[x[1]]) {
                v.swap(x[1], x[2]);
                if less(&v[x[1]], &v[x[0]]) {
                    v.swap(x[0], x[1]);
                }
            }
        }
    }
}

/// 长度 0..=5 的固定网络；返回是否处理了。
fn sort_small<T: Copy, F: Fn(&T, &T) -> bool>(
    v: &mut [T],
    first: usize,
    last: usize,
    less: &F,
) -> bool {
    match last - first {
        0 | 1 => {}
        2 => {
            if less(&v[last - 1], &v[first]) {
                v.swap(first, last - 1);
            }
        }
        3 => sort3(v, first, first + 1, last - 1, less),
        4 => sort4(v, [first, first + 1, first + 2, last - 1], less),
        5 => sort5(v, [first, first + 1, first + 2, first + 3, last - 1], less),
        _ => return false,
    }
    true
}

/// `__insertion_sort`。非最左区间的 unguarded 版本在 libc++ 的前置条件下给出相同结果
/// （左侧哨兵不大于区间内任何元素），所以两者共用这一份。
fn insertion_sort<T: Copy, F: Fn(&T, &T) -> bool>(
    v: &mut [T],
    first: usize,
    last: usize,
    less: &F,
) {
    for i in first + 1..last {
        let mut j = i - 1;
        if less(&v[i], &v[j]) {
            let t = v[i];
            let mut k = j;
            j = i;
            loop {
                v[j] = v[k];
                j = k;
                if j == first {
                    break;
                }
                k -= 1;
                if !less(&t, &v[k]) {
                    break;
                }
            }
            v[j] = t;
        }
    }
}

/// `__insertion_sort_incomplete`：最多移动 8 个元素；返回区间是否已经排好。
fn insertion_sort_incomplete<T: Copy, F: Fn(&T, &T) -> bool>(
    v: &mut [T],
    first: usize,
    last: usize,
    less: &F,
) -> bool {
    const LIMIT: u32 = 8;
    if sort_small(v, first, last, less) {
        return true;
    }
    let mut j = first + 2;
    sort3(v, first, first + 1, j, less);
    let mut count = 0u32;
    for i in j + 1..last {
        if less(&v[i], &v[j]) {
            let t = v[i];
            let mut k = j;
            j = i;
            loop {
                v[j] = v[k];
                j = k;
                if j == first {
                    break;
                }
                k -= 1;
                if !less(&t, &v[k]) {
                    break;
                }
            }
            v[j] = t;
            count += 1;
            if count == LIMIT {
                return i + 1 == last;
            }
        }
        j = i;
    }
    true
}

/// `__partition_with_equals_on_right`：返回枢轴位置与"本来就已划分好"。
fn partition_with_equals_on_right<T: Copy, F: Fn(&T, &T) -> bool>(
    v: &mut [T],
    begin: usize,
    end: usize,
    less: &F,
) -> (usize, bool) {
    let pivot = v[begin];
    let mut first = begin;
    let mut last = end;
    // 三数取中保证这条循环会停下。
    loop {
        first += 1;
        if !less(&v[first], &pivot) {
            break;
        }
    }
    if begin == first - 1 {
        while first < last {
            last -= 1;
            if less(&v[last], &pivot) {
                break;
            }
        }
    } else {
        loop {
            last -= 1;
            if less(&v[last], &pivot) {
                break;
            }
        }
    }
    let already_partitioned = first >= last;
    while first < last {
        v.swap(first, last);
        loop {
            first += 1;
            if !less(&v[first], &pivot) {
                break;
            }
        }
        loop {
            last -= 1;
            if less(&v[last], &pivot) {
                break;
            }
        }
    }
    let pivot_pos = first - 1;
    if begin != pivot_pos {
        v[begin] = v[pivot_pos];
    }
    v[pivot_pos] = pivot;
    (pivot_pos, already_partitioned)
}

/// `__partition_with_equals_on_left`：返回右半区的起点。
fn partition_with_equals_on_left<T: Copy, F: Fn(&T, &T) -> bool>(
    v: &mut [T],
    begin: usize,
    end: usize,
    less: &F,
) -> usize {
    let pivot = v[begin];
    let mut first = begin;
    let mut last = end;
    if less(&pivot, &v[last - 1]) {
        loop {
            first += 1;
            if less(&pivot, &v[first]) {
                break;
            }
        }
    } else {
        loop {
            first += 1;
            if first >= last || less(&pivot, &v[first]) {
                break;
            }
        }
    }
    if first < last {
        loop {
            last -= 1;
            if !less(&pivot, &v[last]) {
                break;
            }
        }
    }
    while first < last {
        v.swap(first, last);
        loop {
            first += 1;
            if less(&pivot, &v[first]) {
                break;
            }
        }
        loop {
            last -= 1;
            if !less(&pivot, &v[last]) {
                break;
            }
        }
    }
    let pivot_pos = first - 1;
    if begin != pivot_pos {
        v[begin] = v[pivot_pos];
    }
    v[pivot_pos] = pivot;
    first
}

/// `__sift_down`，下标相对于 `v` 的起点。
fn sift_down<T: Copy, F: Fn(&T, &T) -> bool>(v: &mut [T], len: usize, mut start: usize, less: &F) {
    let mut child = start;
    if len < 2 || (len - 2) / 2 < child {
        return;
    }
    child = 2 * child + 1;
    if child + 1 < len && less(&v[child], &v[child + 1]) {
        child += 1;
    }
    if less(&v[child], &v[start]) {
        return;
    }
    let top = v[start];
    loop {
        v[start] = v[child];
        start = child;
        if (len - 2) / 2 < child {
            break;
        }
        child = 2 * child + 1;
        if child + 1 < len && less(&v[child], &v[child + 1]) {
            child += 1;
        }
        if less(&v[child], &top) {
            break;
        }
    }
    v[start] = top;
}

/// `__floyd_sift_down`：把空洞一路推到叶子，返回空洞位置。
fn floyd_sift_down<T: Copy, F: Fn(&T, &T) -> bool>(v: &mut [T], len: usize, less: &F) -> usize {
    let mut hole = 0;
    let mut child = 0;
    loop {
        child = 2 * child + 1;
        if child + 1 < len && less(&v[child], &v[child + 1]) {
            child += 1;
        }
        v[hole] = v[child];
        hole = child;
        if child > (len - 2) / 2 {
            return hole;
        }
    }
}

/// `__sift_up`：把 `v[len - 1]` 上浮。
fn sift_up<T: Copy, F: Fn(&T, &T) -> bool>(v: &mut [T], len: usize, less: &F) {
    if len > 1 {
        let mut parent = (len - 2) / 2;
        let mut last = len - 1;
        if less(&v[parent], &v[last]) {
            let t = v[last];
            loop {
                v[last] = v[parent];
                last = parent;
                if parent == 0 {
                    break;
                }
                parent = (parent - 1) / 2;
                if !less(&v[parent], &t) {
                    break;
                }
            }
            v[last] = t;
        }
    }
}

/// 深度耗尽时的 `__partial_sort(first, last, last)`：建堆后逐个弹出。
fn heap_sort<T: Copy, F: Fn(&T, &T) -> bool>(v: &mut [T], less: &F) {
    let n = v.len();
    if n > 1 {
        for start in (0..=(n - 2) / 2).rev() {
            sift_down(v, n, start, less);
        }
    }
    let mut len = n;
    while len > 1 {
        // __pop_heap
        let top = v[0];
        let hole = floyd_sift_down(v, len, less);
        let last = len - 1;
        if hole == last {
            v[hole] = top;
        } else {
            v[hole] = v[last];
            v[last] = top;
            sift_up(v, hole + 1, less);
        }
        len -= 1;
    }
}

fn introsort<T: Copy, F: Fn(&T, &T) -> bool>(
    v: &mut [T],
    mut first: usize,
    mut last: usize,
    mut depth: usize,
    mut leftmost: bool,
    less: &F,
) {
    const INSERTION_LIMIT: usize = 24;
    const NINTHER_THRESHOLD: usize = 128;
    loop {
        if sort_small(v, first, last, less) {
            return;
        }
        let len = last - first;
        if len < INSERTION_LIMIT {
            insertion_sort(v, first, last, less);
            return;
        }
        if depth == 0 {
            heap_sort(&mut v[first..last], less);
            return;
        }
        depth -= 1;
        let half = len / 2;
        if len > NINTHER_THRESHOLD {
            sort3(v, first, first + half, last - 1, less);
            sort3(v, first + 1, first + (half - 1), last - 2, less);
            sort3(v, first + 2, first + (half + 1), last - 3, less);
            sort3(
                v,
                first + (half - 1),
                first + half,
                first + (half + 1),
                less,
            );
            v.swap(first, first + half);
        } else {
            sort3(v, first + half, first, last - 1, less);
        }
        // 非最左区间且枢轴等于左邻（左侧已排好的最大值）时，[first, 枢轴] 全等于枢轴，
        // 只需把等值放到左边，左半不必再排。
        if !leftmost && !less(&v[first - 1], &v[first]) {
            first = partition_with_equals_on_left(v, first, last, less);
            continue;
        }
        let (pivot, already_partitioned) = partition_with_equals_on_right(v, first, last, less);
        if already_partitioned {
            let left_sorted = insertion_sort_incomplete(v, first, pivot, less);
            if insertion_sort_incomplete(v, pivot + 1, last, less) {
                if left_sorted {
                    return;
                }
                last = pivot;
                continue;
            } else if left_sorted {
                first = pivot + 1;
                continue;
            }
        }
        introsort(v, first, pivot, depth, leftmost, less);
        leftmost = false;
        first = pivot + 1;
    }
}
