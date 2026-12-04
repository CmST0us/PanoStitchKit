// SPDX-License-Identifier: LicenseRef-Proprietary

//! 边缘补偿的块级链路。
//!
//! 与常规补偿的关键差别：这里的增益是**有符号偏移**，不是乘性增益。因此中性值是 0 而
//! 不是 1，extent <= 1 时导出零偏移而不是单位增益。
//!
//! 边界搜索、灰度直方图统计、区域归约与增益求解，以及把它们串起来的整帧入口，全是
//! **纯向量运算**，不碰图像：产生列统计的逐像素入口属于 host provider
//! （`collect_edge_mask` / `collect_edge_light` / `collect_edge_frame_input`）。
//! 配方这一侧只消费它们的列统计。
//!
//! ## 整帧编排
//!
//! [`analyze_edge_images`] 跨两层：统计收集在 host provider，求解在本配方。按架构这属于
//! **配方**——配方编排 stage 并使用 provider，provider 不反过来认识配方。两条路由
//! （[`EdgeAnalysisRoute`]）算出的是同一个结果，区别只在中间步骤是否融合。**路由由参数
//! 给出，不读环境变量**：配方读环境变量会让同一份输入在不同 shell 下算出不同东西，而
//! 调用方无从知道。诊断开关属于调用方，不属于算法。
//!
//! ## 数值
//!
//! C++ 在这些函数里关闭了浮点收缩，这里逐位一致：显式的 `fma` 写成 `mul_add`，
//! `std::clamp` / `std::min` / `std::max` 用跟随 C++ 语义的辅助函数，float 与 double
//! 的中间量与比较边界逐字保留。

#[cfg(target_arch = "nvptx64")]
use crate::device_prelude::*;
use pano_core::profile::ProfileScope;
use pano_core::{Error, ErrorCode, Result, Status, domain};
#[cfg(not(target_arch = "nvptx64"))]
pub use pano_provider_host::EdgeFrameInput;
#[cfg(not(target_arch = "nvptx64"))]
use pano_provider_host::{
    HalfRounding, ImageSpan, collect_edge_frame_input, collect_edge_light, collect_edge_mask,
};

use crate::compensation_postprocess::smooth_column_run;
use crate::compensation_validation::{clamp, cpp_max, cpp_min, valid_light_values};

/// 光度统计的列跨度，与实际宽度无关。
const LIGHT_STRIDE: usize = 1920;

fn invalid(message: &str) -> Error {
    Error::new(domain::CONTRACTS, ErrorCode::InvalidArgument, message)
}

#[cfg(not(target_arch = "nvptx64"))]
pub use pano_provider_host::compensation_correct::edge_compensation_random_texel;

/// 块级偏移。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EdgeCompensationBlocks {
    /// 六个块偏移：左 Y、右 Y、左 Cr、右 Cr、左 Cb、右 Cb。
    pub gains: [Vec<f32>; 6],
    /// 每块的结束列（不含）。
    pub ends: Vec<i32>,
    /// 重叠是否有效（0/1）。
    pub overlap_valid: Vec<i32>,
    /// 块分类。
    pub classes: Vec<i32>,
}

/// 展开到逐列的偏移。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EdgeCompensationColumns {
    /// 交错的 Y/Cr/Cb：左/右正向，左/右反向。
    pub expanded: [Vec<f32>; 4],
    /// 递归滤波后的同形状缓冲。
    pub filtered: [Vec<f32>; 4],
    /// 与块偏移同样的六平面顺序；extent <= 1 时导出零偏移。
    pub gains: [Vec<f32>; 6],
}

/// 把块偏移展开到渲染宽度的逐列偏移，并做双向递归滤波。
///
/// # Errors
///
/// 块或尺寸非法返回 [`ErrorCode::InvalidArgument`]。
#[expect(
    clippy::manual_midpoint,
    reason = "`(a + b) * 0.5` 的舍入与 C++ 逐位一致，`f32::midpoint` 不同"
)]
pub fn extend_edge_gains(
    blocks: &EdgeCompensationBlocks,
    dsp_width: usize,
    render_width: usize,
    extent: f32,
) -> Result<EdgeCompensationColumns> {
    let _profile = ProfileScope::new("cpu.extendEdgeGains");
    let error = || invalid("Invalid edge compensation blocks or dimensions");
    let b = blocks;
    let width = render_width;
    let n = b.ends.len();
    if n == 0
        || n > 64
        || dsp_width == 0
        || dsp_width > 16384
        || width == 0
        || width > 16384
        || !extent.is_finite()
        || b.overlap_valid.len() != n
        || b.classes.len() != n
    {
        return Err(error());
    }
    for v in &b.gains {
        if v.len() != n || v.iter().any(|f| !f.is_finite()) {
            return Err(error());
        }
    }
    for i in 0..n {
        if b.ends[i] < 0
            || b.ends[i] as usize > dsp_width
            || (i != 0 && b.ends[i] < b.ends[i - 1])
            || !(0..=1).contains(&b.overlap_valid[i])
            || !(0..=4).contains(&b.classes[i])
        {
            return Err(error());
        }
    }
    let scale = width as f32 / dsp_width as f32;
    let ends: Vec<usize> = (0..n)
        .map(|i| {
            if i + 1 == n {
                width
            } else {
                ((b.ends[i] as f32 * scale) as usize).min(width)
            }
        })
        .collect();
    let mut out = EdgeCompensationColumns {
        expanded: std::array::from_fn(|_| vec![0.0; width * 3]),
        ..EdgeCompensationColumns::default()
    };
    for i in 0..n {
        let begin = if i != 0 { ends[i - 1] } else { 0 };
        for x in begin..ends[i] {
            for eye in 0..2 {
                for c in 0..3 {
                    let value = b.gains[c * 2 + eye][i];
                    out.expanded[eye][x * 3 + c] = value;
                    out.expanded[eye + 2][x * 3 + c] = value;
                }
            }
        }
    }
    out.filtered = out.expanded.clone();
    let span = width as f32 * 0.013_020_833;
    let same = (-2.590_267_2_f32 / span.max(20.0)).exp();
    let different = (-2.995_732_3_f32 / span.max(25.0)).exp();
    for reverse in 0..2 {
        for step in 0..n {
            let i = if reverse != 0 { n - 1 - step } else { step };
            let neighbor = if reverse != 0 {
                (i + 1) % n
            } else {
                (i + n - 1) % n
            };
            let weight = if b.overlap_valid[i] == b.overlap_valid[neighbor]
                && b.classes[i] == b.classes[neighbor]
            {
                same
            } else {
                different
            };
            let begin = if i != 0 { ends[i - 1] } else { 0 };
            let end = ends[i];
            for columns in &mut out.filtered[reverse * 2..reverse * 2 + 2] {
                smooth_column_run::<3>(columns, begin, end, reverse != 0, weight);
            }
        }
    }
    out.gains = std::array::from_fn(|_| vec![0.0; width]);
    for x in 0..width {
        for eye in 0..2 {
            for c in 0..3 {
                let value = (out.filtered[eye][x * 3 + c] + out.filtered[eye + 2][x * 3 + c]) * 0.5;
                out.filtered[eye][x * 3 + c] = value;
                out.gains[c * 2 + eye][x] = if extent > 1.0 { value } else { 0.0 };
            }
        }
    }
    Ok(out)
}

fn valid_edge_block_gains(gains: &[Vec<f32>; 6]) -> bool {
    gains
        .iter()
        .all(|v| v.len() == 64 && v.iter().all(|f| f.is_finite()))
}

/// 16 bin 直方图的余弦相似度；任一范数过小时为 0。
fn edge_histogram_cosine(a: &[f32], b: &[f32]) -> f32 {
    let mut dot = 0.0f32;
    let mut aa = 1e-5f32;
    let mut bb = 1e-5f32;
    for j in 0..16 {
        dot = a[j].mul_add(b[j], dot);
        aa = a[j].mul_add(a[j], aa);
        bb = b[j].mul_add(b[j], bb);
    }
    let an = aa.sqrt();
    let bn = bb.sqrt();
    if an < 1e-4 || bn < 1e-4 {
        0.0
    } else {
        dot / (an * bn)
    }
}

fn block_histogram(histogram: &[f32], block: usize) -> &[f32] {
    &histogram[block * 16..block * 16 + 16]
}

/// 去除块偏移中的离群值。**总是处理恰好 64 个块**——这是参考实现的固定几何，不是可
/// 配置的参数。
///
/// # Errors
///
/// 输入不是合法的 64 块偏移返回 [`ErrorCode::InvalidArgument`]。
pub fn remove_edge_outliers(blocks: &EdgeCompensationBlocks) -> Result<[Vec<f32>; 6]> {
    let b = blocks;
    let error = || invalid("Invalid 64-block edge outlier inputs");
    if !valid_edge_block_gains(&b.gains) || b.overlap_valid.len() != 64 || b.classes.len() != 64 {
        return Err(error());
    }
    for i in 0..64 {
        if !(0..=1).contains(&b.overlap_valid[i]) || !(0..=4).contains(&b.classes[i]) {
            return Err(error());
        }
    }
    let mut out = b.gains.clone();
    for i in 0..64 {
        let row = edge_outlier_block(&b.gains, b.classes[i], b.overlap_valid[i] != 0, i);
        for (p, v) in out.iter_mut().zip(row) {
            p[i] = v;
        }
    }
    Ok(out)
}

pub(crate) fn edge_outlier_block<V: AsRef<[f32]>>(
    gains: &[V; 6],
    class: i32,
    overlap: bool,
    block: usize,
) -> [f32; 6] {
    let mut out = core::array::from_fn(|c| gains[c].as_ref()[block]);
    if class == 0 {
        return out;
    }
    for channel in 0..3 {
        let i = block as i32;
        let radius: i32 = if overlap { 4 } else { 5 };
        let width = if overlap { 1.0f32 } else { 0.75 };
        let strength = if overlap { 0.7f32 } else { 0.85 };
        let denominator = (radius as f32).mul_add(2.0, 1e-4);
        // 先向左（i-1 起递减）再向右，求和顺序跟随 C++。
        let neighbors = || {
            ((i - radius)..i)
                .rev()
                .map(|j| ((j + 64) % 64) as usize)
                .chain(((i + 1)..=(i + radius)).map(|j| (j % 64) as usize))
        };
        for eye in 0..2 {
            let c = channel * 2 + eye;
            let original = gains[c].as_ref();
            let mut sum = 0.0f32;
            for j in neighbors() {
                sum += original[j];
            }
            let mean = sum / denominator;
            let mut variance = 0.0f32;
            for j in neighbors() {
                let delta = original[j] - mean;
                variance += delta * delta;
            }
            let deviation = (variance / denominator).sqrt() + 0.02;
            let current = original[block];
            let mut bound = width.mul_add(deviation, mean);
            let mut replace = current > bound && (current - 1.0).abs() > (bound - 1.0).abs();
            if !replace {
                bound = (-width).mul_add(deviation, mean);
                replace = current < bound && (current - 1.0).abs() > (bound - 1.0).abs();
            }
            if replace {
                out[c] = strength.mul_add(bound - current, current);
            }
        }
        let l = out[channel * 2];
        let r = out[channel * 2 + 1];
        // 原生偏移在这里仍以 1 为参考；保留这一行为。
        if (l + r).mul_add(0.5, -1.0).abs() <= 0.01 || (l - 1.0) * (r - 1.0) < 0.0 {
            out[channel * 2] = 0.0;
            out[channel * 2 + 1] = 0.0;
        }
    }
    out
}

/// 空间平滑用的块统计。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EdgeCompensationSpatialStatistics {
    /// 64 块 × 16 个归一化 bin，左/右。
    pub histogram: [Vec<f32>; 2],
    /// 每块的峰组。
    pub groups: Vec<i32>,
}

/// [`smooth_edge_blocks`] 的默认 Y 强度。
pub const EDGE_SPATIAL_Y_STRENGTH: f32 = 0.8;
/// [`smooth_edge_blocks`] 的默认色度强度。
pub const EDGE_SPATIAL_CHROMA_STRENGTH: f32 = 0.35;

/// 64 块偏移的双向空间平滑。默认强度见 [`EDGE_SPATIAL_Y_STRENGTH`] 与
/// [`EDGE_SPATIAL_CHROMA_STRENGTH`]。
///
/// # Errors
///
/// 输入不是合法的 64 块偏移与统计、强度越界返回 [`ErrorCode::InvalidArgument`]。
#[expect(
    clippy::manual_midpoint,
    reason = "`(a + b) * 0.5` 的舍入与 C++ 逐位一致，`f32::midpoint` 不同"
)]
pub fn smooth_edge_blocks(
    gains: &[Vec<f32>; 6],
    statistics: &EdgeCompensationSpatialStatistics,
    y_strength: f32,
    chroma_strength: f32,
) -> Result<[Vec<f32>; 6]> {
    let _profile = ProfileScope::new("cpu.smoothEdgeBlocks");
    let error = || invalid("Invalid 64-block edge spatial inputs");
    let stats = statistics;
    if !valid_edge_block_gains(gains)
        || stats.groups.len() != 64
        || !y_strength.is_finite()
        || !chroma_strength.is_finite()
        || !(0.0..=1.0).contains(&y_strength)
        || !(0.0..=1.0).contains(&chroma_strength)
    {
        return Err(error());
    }
    for h in &stats.histogram {
        if h.len() != 1024 || h.iter().any(|&v| !v.is_finite() || v < 0.0 || v > 1.0) {
            return Err(error());
        }
    }
    Ok(smooth_edge_with_weights(
        gains,
        y_strength,
        chroma_strength,
        |i, direction| edge_spatial_power(stats, i, direction),
    ))
}

pub(crate) fn edge_spatial_power(
    stats: &EdgeCompensationSpatialStatistics,
    i: usize,
    direction: usize,
) -> f64 {
    let prev = (i + 63) % 64;
    let j = 63 - i;
    let next = (j + 1) % 64;
    let a = if direction != 0 { next } else { i };
    let b = if direction != 0 { j } else { prev };
    let mut similarity = edge_histogram_cosine(
        block_histogram(&stats.histogram[0], a),
        block_histogram(&stats.histogram[0], b),
    )
    .min(edge_histogram_cosine(
        block_histogram(&stats.histogram[1], a),
        block_histogram(&stats.histogram[1], b),
    ));
    // 反向一趟比较的是下一块的组号与正向下标 i（原生的 w20）。
    if stats.groups[if direction != 0 { next } else { prev }] != stats.groups[i] {
        similarity = similarity.max(0.5);
    }
    f64::from(similarity).powf(1.2)
}

pub(crate) fn smooth_edge_with_weights(
    gains: &[Vec<f32>; 6],
    y_strength: f32,
    chroma_strength: f32,
    weight: impl Fn(usize, usize) -> f64,
) -> [Vec<f32>; 6] {
    let mut forward = gains.clone();
    let mut reverse = gains.clone();
    for i in 0..64 {
        let prev = (i + 63) % 64;
        let j = 63 - i;
        let next = (j + 1) % 64;
        for direction in 0..2 {
            let power = weight(i, direction);
            let x = if direction != 0 { j } else { i };
            let neighbor = if direction != 0 { next } else { prev };
            let values = if direction != 0 {
                &mut reverse
            } else {
                &mut forward
            };
            for (c, plane) in values.iter_mut().enumerate() {
                let strength = if c < 2 { y_strength } else { chroma_strength };
                let weight = (power * f64::from(strength)) as f32;
                plane[x] = weight.mul_add(plane[neighbor] - plane[x], plane[x]);
            }
        }
    }
    for (plane, back) in forward.iter_mut().zip(&reverse) {
        for (value, &other) in plane.iter_mut().zip(back) {
            *value = (*value + other) * 0.5;
        }
    }
    forward
}

/// 时域平滑的历史。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EdgeCompensationHistory {
    /// 左/右 Y 偏移。
    pub y_gains: [Vec<f32>; 2],
    /// 左/右直方图。
    pub histogram: [Vec<f32>; 2],
    /// 相似度。
    pub similarity: Vec<f32>,
    /// 块分类。
    pub classes: Vec<i32>,
}

/// 逐帧统计的暂存缓冲。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EdgeCompensationScratch {
    /// 相似度。
    pub similarity: Vec<f32>,
    /// 直方图计数。只清空前 64 × 16 个 word。
    pub histogram: [Vec<u32>; 2],
    /// 列计数。
    pub columns: [Vec<u32>; 3],
}

/// 先保存历史，再重置逐帧统计。不推进调用方的首帧标志。校验失败时不修改任何输入。
///
/// # Errors
///
/// 输入尺寸或取值非法返回 [`ErrorCode::InvalidArgument`]。
pub fn refresh_edge_history(
    blocks: &mut EdgeCompensationBlocks,
    statistics: &mut EdgeCompensationSpatialStatistics,
    scratch: &mut EdgeCompensationScratch,
    history: &mut EdgeCompensationHistory,
    first_frame: bool,
) -> Status {
    let error = || invalid("Invalid edge history inputs");
    if !valid_edge_block_gains(&blocks.gains)
        || blocks.classes.len() != 64
        || blocks.overlap_valid.len() != 64
        || scratch.similarity.len() != 64
    {
        return Err(error());
    }
    for i in 0..64 {
        if !(0..=4).contains(&blocks.classes[i])
            || !(0..=1).contains(&blocks.overlap_valid[i])
            || !scratch.similarity[i].is_finite()
        {
            return Err(error());
        }
    }
    let in_unit = |v: &f32| !v.is_finite() || *v < 0.0 || *v > 1.0;
    for eye in 0..2 {
        if statistics.histogram[eye].len() != 1024 || scratch.histogram[eye].len() < 1024 {
            return Err(error());
        }
        if statistics.histogram[eye].iter().any(in_unit) {
            return Err(error());
        }
        if !first_frame
            && (history.histogram[eye].len() != 1024 || history.histogram[eye].iter().any(in_unit))
        {
            return Err(error());
        }
    }
    let width = scratch.columns[0].len();
    if width == 0 || width > 16384 || scratch.columns.iter().any(|v| v.len() != width) {
        return Err(error());
    }
    let mut next = history.clone();
    for eye in 0..2 {
        next.histogram[eye].clone_from(&statistics.histogram[eye]);
        if !first_frame {
            for j in 0..1024 {
                let current = statistics.histogram[eye][j];
                next.histogram[eye][j] = f64::from(history.histogram[eye][j] - current)
                    .mul_add(0.75, f64::from(current))
                    as f32;
            }
        }
        next.y_gains[eye].clone_from(&blocks.gains[eye]);
    }
    next.similarity.clone_from(&scratch.similarity);
    next.classes.clone_from(&blocks.classes);
    *history = next;
    for h in &mut statistics.histogram {
        h.fill(0.0);
    }
    for h in &mut scratch.histogram {
        h[..1024].fill(0);
    }
    for c in &mut scratch.columns {
        c.fill(0);
    }
    scratch.similarity.fill(0.0);
    blocks.classes.fill(1);
    blocks.overlap_valid.fill(0);
    Ok(())
}

/// 时域平滑的参数。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EdgeCompensationTemporalOptions {
    /// 首帧：不做时域平滑。
    pub first_frame: bool,
    /// 强度。
    pub strength: f32,
    /// 参考实现在回绕候选直方图下标之前会读取 `overlap_valid[-1]`。显式的哨兵值让这次
    /// 本来未定义的读取可复现。
    pub preceding_overlap: i32,
}

impl Default for EdgeCompensationTemporalOptions {
    fn default() -> Self {
        Self {
            first_frame: false,
            strength: 0.8,
            preceding_overlap: 0,
        }
    }
}

/// 时域平滑的结果。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EdgeCompensationTemporalGains {
    /// 平滑后的偏移。
    pub gains: [Vec<f32>; 6],
    /// 更新后的历史。
    pub history: EdgeCompensationHistory,
}

/// 时域相似度：余弦不足 0.9 时，用两路峰位的距离与峰质量补一个下限。
fn edge_temporal_similarity(a: &[f32], b: &[f32]) -> f32 {
    let mut dot = 0.0f32;
    let mut aa = 1e-5f32;
    let mut bb = 1e-5f32;
    for j in 0..16 {
        dot = a[j].mul_add(b[j], dot);
        aa = a[j].mul_add(a[j], aa);
        bb = b[j].mul_add(b[j], bb);
    }
    let an = aa.sqrt();
    let bn = bb.sqrt();
    let mut cosine = if an < 1e-4 || bn < 1e-4 {
        1e-5
    } else {
        (f64::from(dot / (an * bn)) + 1e-5) as f32
    };
    let peak = |h: &[f32]| {
        let mut p = (0i32, 0.0f32);
        for j in 0..14 {
            let sum = (h[j + 1] + h[j]) + h[j + 2];
            if f64::from(sum - p.1) > 1e-5 {
                p = (j as i32 + 1, sum);
            }
        }
        p
    };
    if cosine < 0.9 {
        let pa = peak(a);
        let pb = peak(b);
        let distance = (pa.0 - pb.0).abs() as f32 - 1.0;
        let mass = (pa.1.min(pb.1) * (4.0 - clamp(distance, 0.0, 4.0))) * 0.25;
        cosine = cosine.max(clamp(mass, 0.0, 1.0));
    }
    cosine
}

/// 64 块偏移的时域平滑。
///
/// # Errors
///
/// 输入不是合法的 64 块偏移、统计或历史返回 [`ErrorCode::InvalidArgument`]。
#[expect(
    clippy::needless_range_loop,
    reason = "下标同时索引多张表，与 C++ 逐字对应"
)]
pub fn smooth_edge_temporal_gains(
    blocks: &EdgeCompensationBlocks,
    statistics: &EdgeCompensationSpatialStatistics,
    history: &EdgeCompensationHistory,
    peak_mass: &[f32],
    options: EdgeCompensationTemporalOptions,
) -> Result<EdgeCompensationTemporalGains> {
    let _profile = ProfileScope::new("cpu.smoothEdgeTemporalGains");
    let error = || invalid("Invalid edge temporal inputs");
    let b = blocks;
    let stats = statistics;
    let peak = peak_mass;
    if !valid_edge_block_gains(&b.gains) {
        return Err(error());
    }
    let mut out = EdgeCompensationTemporalGains {
        gains: b.gains.clone(),
        history: history.clone(),
    };
    if options.first_frame {
        return Ok(out);
    }
    if b.classes.len() != 64
        || b.overlap_valid.len() != 64
        || history.classes.len() != 64
        || peak.len() != 64
        || !(0..=1).contains(&options.preceding_overlap)
        || !options.strength.is_finite()
        || !(0.0..=1.0).contains(&options.strength)
    {
        return Err(error());
    }
    for i in 0..64 {
        if !(0..=4).contains(&b.classes[i])
            || !(0..=1).contains(&b.overlap_valid[i])
            || !(0..=4).contains(&history.classes[i])
            || !peak[i].is_finite()
            || peak[i] < 0.0
            || peak[i] > 2.0
        {
            return Err(error());
        }
    }
    for eye in 0..2 {
        if stats.histogram[eye].len() != 1024
            || history.histogram[eye].len() != 1024
            || history.y_gains[eye].len() != 64
        {
            return Err(error());
        }
        for v in [&stats.histogram[eye], &history.histogram[eye]] {
            if v.iter().any(|&f| !f.is_finite() || f < 0.0 || f > 1.0) {
                return Err(error());
            }
        }
        if history.y_gains[eye].iter().any(|f| !f.is_finite()) {
            return Err(error());
        }
    }
    for i in 0..64usize {
        let mut selected = i;
        let mut left = 0.5f32;
        let mut right = 0.5f32;
        if b.overlap_valid[i] != 0 && b.classes[i] != 0 {
            for raw in (i as i32 - 1)..=(i as i32) {
                let j = ((raw + 64) % 64) as usize;
                let raw_overlap = if raw < 0 {
                    options.preceding_overlap
                } else {
                    b.overlap_valid[raw as usize]
                };
                if raw_overlap == 0 || b.classes[j] == 0 {
                    continue;
                }
                let l = edge_temporal_similarity(
                    block_histogram(&stats.histogram[0], i),
                    block_histogram(&history.histogram[0], j),
                );
                let r = edge_temporal_similarity(
                    block_histogram(&stats.histogram[1], i),
                    block_histogram(&history.histogram[1], j),
                );
                if left + right < l + r {
                    selected = j;
                    left = l;
                    right = r;
                }
            }
        }
        if history.classes[i] == 0 || history.classes[selected] == 0 {
            for v in &mut out.gains {
                v[i] *= 0.5;
            }
            continue;
        }
        if left < 0.5 || right < 0.5 {
            for v in &mut out.gains {
                v[i] *= 0.7;
            }
            continue;
        }
        let floor = if b.overlap_valid[i] != 0 { 0.35 } else { 0.7 };
        let mut weight = (left.max(right) * options.strength).max(floor);
        let side = peak[selected] < 0.8;
        if side != (peak[(selected + 63) % 64] < 0.8) || side != (peak[(selected + 1) % 64] < 0.8) {
            weight = weight.min(0.7);
        }
        for eye in 0..2 {
            let current = out.gains[eye][i];
            out.gains[eye][i] =
                weight.mul_add(out.history.y_gains[eye][selected] - current, current);
            out.history.y_gains[eye][i] = out.gains[eye][i];
        }
    }
    Ok(out)
}

/// 用两侧最近的可用块插值不可用块（class 0）的偏移。
///
/// # Errors
///
/// 输入不是合法的 64 块偏移、分类、中心或统计返回 [`ErrorCode::InvalidArgument`]。
#[expect(
    clippy::needless_range_loop,
    reason = "下标同时索引多张表，与 C++ 逐字对应"
)]
pub fn interpolate_edge_gains(
    blocks: &EdgeCompensationBlocks,
    statistics: &EdgeCompensationSpatialStatistics,
    previous_classes: &[i32],
    centers: &[i32],
    dsp_width: usize,
) -> Result<[Vec<f32>; 6]> {
    let _profile = ProfileScope::new("cpu.interpolateEdgeGains");
    let error = || invalid("Invalid edge interpolation inputs");
    let b = blocks;
    let previous = previous_classes;
    let width = dsp_width;
    if !valid_edge_block_gains(&b.gains)
        || b.classes.len() != 64
        || previous.len() != 64
        || centers.len() != 64
        || width == 0
        || width > 16384
    {
        return Err(error());
    }
    for i in 0..64 {
        if !(0..=4).contains(&b.classes[i])
            || !(0..=4).contains(&previous[i])
            || centers[i] < 0
            || centers[i] as usize >= width
        {
            return Err(error());
        }
    }
    for h in &statistics.histogram {
        if h.len() != 1024 || h.iter().any(|&f| !f.is_finite() || f < 0.0 || f > 1.0) {
            return Err(error());
        }
    }
    let mut out = b.gains.clone();
    for i in 0..64 {
        let row = interpolated_edge_block(b, statistics, previous, centers, width, i);
        for (p, v) in out.iter_mut().zip(row) {
            p[i] = v;
        }
    }
    Ok(out)
}

pub(crate) fn interpolated_edge_block(
    b: &EdgeCompensationBlocks,
    statistics: &EdgeCompensationSpatialStatistics,
    previous: &[i32],
    centers: &[i32],
    width: usize,
    i: usize,
) -> [f32; 6] {
    let mut result = core::array::from_fn(|c| b.gains[c][i]);
    if b.classes[i] != 0 {
        return result;
    }
    let mut left = i;
    let mut right = i;
    for _ in 0..64 {
        if b.classes[left] != 0
            && previous[left] != 0
            && b.classes[right] != 0
            && previous[right] != 0
        {
            break;
        }
        if b.classes[left] == 0 || previous[left] == 0 {
            left = (left + 63) % 64;
        }
        if b.classes[right] == 0 || previous[right] == 0 {
            right = (right + 1) % 64;
        }
    }
    let mut dl = centers[i] - centers[left];
    let mut dr = centers[right] - centers[i];
    if dl < 0 {
        dl += width as i32;
    }
    if dr < 0 {
        dr += width as i32;
    }
    dl += 1;
    dr += 1;
    let weight = dr as f32 / ((dl + dr) as f32 + 1e-6);
    let mut sim = [[0.0f32; 2]; 2];
    for eye in 0..2 {
        let h = &statistics.histogram[eye];
        sim[eye][0] = edge_temporal_similarity(block_histogram(h, i), block_histogram(h, left));
        sim[eye][1] = edge_temporal_similarity(block_histogram(h, i), block_histogram(h, right));
    }
    let chroma = dl.max(dr) <= 5 && sim[1][0].min(sim[1][1]) > 0.7;
    for eye in 0..2 {
        for channel in 0..3 {
            let c = channel * 2 + eye;
            if channel != 0 && !chroma {
                result[c] = 0.0;
                continue;
            }
            let a = sim[eye][0].max(0.5) * b.gains[c][left];
            let z = sim[eye][1].max(0.5) * b.gains[c][right];
            result[c] = weight.mul_add(a - z, z);
            if !chroma {
                result[c] *= 0.5;
            }
        }
    }
    result
}

/// 后处理的结果。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EdgeCompensationPostprocessed {
    /// 后处理后的块偏移。
    pub blocks: EdgeCompensationBlocks,
    /// 更新后的历史。
    pub history: EdgeCompensationHistory,
    /// 逐列偏移。
    pub columns: EdgeCompensationColumns,
}

/// 插值 → 去离群 → 时域平滑 → 空间平滑 → 展开到逐列。
///
/// # Errors
///
/// 任一步骤的输入非法返回 [`ErrorCode::InvalidArgument`]。
#[expect(
    clippy::too_many_arguments,
    reason = "参数与 C++ 的 postprocessEdgeGains 一一对应"
)]
pub fn postprocess_edge_gains(
    blocks: &EdgeCompensationBlocks,
    statistics: &EdgeCompensationSpatialStatistics,
    history: &EdgeCompensationHistory,
    centers: &[i32],
    peak_mass: &[f32],
    dsp_width: usize,
    render_width: usize,
    extent: f32,
    options: EdgeCompensationTemporalOptions,
) -> Result<EdgeCompensationPostprocessed> {
    let _profile = ProfileScope::new("cpu.postprocessEdgeGains");
    let mut out = postprocess_edge_blocks(
        blocks, statistics, history, centers, peak_mass, dsp_width, options,
    )?;
    out.columns = extend_edge_gains(&out.blocks, dsp_width, render_width, extent)?;
    Ok(out)
}

pub(crate) fn postprocess_edge_blocks(
    blocks: &EdgeCompensationBlocks,
    statistics: &EdgeCompensationSpatialStatistics,
    history: &EdgeCompensationHistory,
    centers: &[i32],
    peak_mass: &[f32],
    dsp_width: usize,
    options: EdgeCompensationTemporalOptions,
) -> Result<EdgeCompensationPostprocessed> {
    let mut out = EdgeCompensationPostprocessed {
        blocks: blocks.clone(),
        history: history.clone(),
        columns: EdgeCompensationColumns::default(),
    };
    out.blocks.gains =
        interpolate_edge_gains(blocks, statistics, &history.classes, centers, dsp_width)?;
    out.blocks.gains = remove_edge_outliers(&out.blocks)?;
    let temporal =
        smooth_edge_temporal_gains(&out.blocks, statistics, history, peak_mass, options)?;
    out.blocks.gains = temporal.gains;
    out.history = temporal.history;
    out.blocks.gains = smooth_edge_blocks(
        &out.blocks.gains,
        statistics,
        EDGE_SPATIAL_Y_STRENGTH,
        EDGE_SPATIAL_CHROMA_STRENGTH,
    )?;
    Ok(out)
}

/// 块的区域分类。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EdgeCompensationAreas {
    /// 重叠是否有效（0/1）。
    pub overlap_valid: Vec<i32>,
    /// 块分类。
    pub classes: Vec<i32>,
    /// 交给时域历史的分类。
    pub previous_classes: Vec<i32>,
    /// 不一致比例。
    pub mismatch: Vec<f32>,
}

/// 由 64 个块结束位置与三个有符号的列计数缓冲给出区域分类。
///
/// **退化的除法会在 mismatch 里产生 NaN，这是保留的行为**——参考实现如此，下游据此判断
/// 该块不可用。C++ 的默认 `masked_threshold` 是 0.3。
///
/// # Errors
///
/// 输入尺寸或取值非法返回 [`ErrorCode::InvalidArgument`]。
#[expect(
    clippy::needless_range_loop,
    reason = "下标同时索引多张表，与 C++ 逐字对应"
)]
pub fn classify_edge_areas(
    columns: &[Vec<i32>; 3],
    ends: &[i32],
    dsp_height: usize,
    masked_threshold: f32,
) -> Result<EdgeCompensationAreas> {
    let error = || invalid("Invalid edge area inputs");
    let height = dsp_height;
    let threshold = masked_threshold;
    let width = columns[0].len();
    if width == 0
        || width > 16384
        || height == 0
        || height > 16384
        || ends.len() != 64
        || !threshold.is_finite()
        || !(0.0..=2.0).contains(&threshold)
    {
        return Err(error());
    }
    for c in columns {
        if c.len() != width || c.iter().any(|&v| v < 0 || v as usize > height) {
            return Err(error());
        }
    }
    for i in 0..64 {
        if ends[i] < 0 || ends[i] as usize > width || (i != 0 && ends[i] < ends[i - 1]) {
            return Err(error());
        }
    }
    Ok(edge_areas_from_columns(ends, |x| {
        edge_area_column(
            columns[0][x],
            columns[1][x],
            columns[2][x],
            height as i32,
            threshold,
        )
    }))
}
#[inline]
pub(crate) fn edge_area_column(
    left: i32,
    right: i32,
    matches: i32,
    h: i32,
    threshold: f32,
) -> (u32, f32) {
    let invalid = (h - left) as f32 / h as f32 + (h - right) as f32 / h as f32;
    (
        u32::from(invalid < threshold),
        1.0 - matches as f32 / (2 * left - h) as f32,
    )
}
pub(crate) fn edge_areas_from_columns(
    ends: &[i32],
    column: impl Fn(usize) -> (u32, f32),
) -> EdgeCompensationAreas {
    let mut out = EdgeCompensationAreas {
        overlap_valid: vec![0; 64],
        classes: vec![1; 64],
        previous_classes: vec![1; 64],
        mismatch: vec![0.0; 64],
    };
    let mut begin = 0i32;
    for i in 0..64 {
        let end = ends[i];
        let mut accepted = 0u32;
        let mut mismatch = 0.0f32;
        for x in begin as usize..end as usize {
            let (valid, delta) = column(x);
            accepted += valid;
            mismatch += delta;
        }
        let count = (end - begin) as f32;
        let mean = mismatch / count;
        let mut capped = if mean > 1.0 { 1.0 } else { mean };
        capped = if mean < 0.0 { 0.0 } else { capped };
        out.mismatch[i] = capped;
        let valid = f64::from(accepted as f32 / count) > 0.1;
        out.overlap_valid[i] = i32::from(valid);
        let limit = if valid { 0.4 } else { 0.2 };
        out.classes[i] = i32::from(f64::from(mean) <= limit || mean.is_nan());
        begin = end;
    }
    out.classes[0] = 0;
    out.classes[63] = 0;
    out
}

/// 64 块的灰度直方图统计。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EdgeGrayStatistics {
    /// 左/右归一化直方图，64 块 × 16 bin。
    pub histogram: [Vec<f32>; 2],
    /// 两路相似度。
    pub similarity: Vec<f32>,
    /// 峰值质量。
    pub peak_mass: Vec<f32>,
    /// 离散度。
    pub spread: Vec<f32>,
}

/// 由两路 64 块 × 16 桶的计数得到灰度统计。
///
/// # Errors
///
/// 长度不是 1024 或含负计数返回 [`ErrorCode::InvalidArgument`]。
pub fn calculate_edge_gray_statistics(histogram: &[Vec<i32>; 2]) -> Result<EdgeGrayStatistics> {
    let input = histogram;
    for h in input {
        if h.len() != 1024 {
            return Err(invalid("Invalid edge histogram length"));
        }
        if h.iter().any(|&v| v < 0) {
            return Err(invalid("Negative edge histogram count"));
        }
    }
    let mut out = EdgeGrayStatistics {
        histogram: [vec![0.0; 1024], vec![0.0; 1024]],
        similarity: vec![0.0; 64],
        peak_mass: vec![0.0; 64],
        spread: vec![0.0; 64],
    };
    for i in 0..64 {
        let shape = edge_histogram_shape(core::array::from_fn(|eye| {
            &input[eye][i * 16..(i + 1) * 16]
        }));
        for eye in 0..2 {
            out.histogram[eye][i * 16..(i + 1) * 16].copy_from_slice(&shape.histogram[eye]);
        }
        out.similarity[i] = shape.similarity;
        out.peak_mass[i] = shape.peak_mass;
        out.spread[i] = shape.spread;
    }
    Ok(out)
}

pub(crate) struct EdgeHistogramShape {
    pub(crate) histogram: [[f32; 16]; 2],
    pub(crate) similarity: f32,
    pub(crate) peak_mass: f32,
    pub(crate) spread: f32,
}
pub(crate) fn edge_histogram_shape(input: [&[i32]; 2]) -> EdgeHistogramShape {
    let mut histogram = [[0.0; 16]; 2];
    let mut mass = [0.0f32; 2];
    let mut spread = [0.0f32; 2];
    for eye in 0..2 {
        let counts = input[eye];
        let mut total = 0.0f32;
        for &count in counts {
            total += count as f32;
        }
        let h = &mut histogram[eye];
        for (value, &count) in h.iter_mut().zip(counts) {
            *value = if f64::from(total.abs()) > 0.0001 {
                count as f32 / total
            } else {
                0.0
            };
        }
        let mut peak = 0i32;
        for j in 0..14 {
            let sum = (h[j] + h[j + 1]) + h[j + 2];
            if f64::from(sum - mass[eye]) > 1e-5 {
                peak = j as i32 + 1;
                mass[eye] = sum;
            }
        }
        let mut deviation = 0.0f32;
        for j in 0..16i32 {
            if j >= peak - 1 && j <= peak + 1 {
                continue;
            }
            let distance = if j < peak - 1 {
                peak as f32 - 1.0 - j as f32
            } else {
                (j - peak) as f32 - 1.0
            };
            let t = (distance - 2.0) / 15.0;
            let mut weight = if t < 0.0 { 1.0 } else { t.min(1.0) + 1.0 };
            if j == peak - 2 || j == peak + 2 {
                weight = 0.5;
            }
            deviation = weight.mul_add(h[j as usize], deviation);
        }
        spread[eye] = deviation;
    }
    let similarity = edge_temporal_similarity(&histogram[0], &histogram[1]);
    EdgeHistogramShape {
        histogram,
        similarity,
        peak_mass: mass[0].min(mass[1]),
        spread: spread[0].max(spread[1]),
    }
}

/// 64 块的边界。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EdgeBoundary {
    /// 每块的结束列。
    pub ends: Vec<i32>,
    /// 每块的中心列。
    pub centers: Vec<i32>,
    /// 每块的峰组。
    pub groups: Vec<i32>,
}

/// 按峰位更新 64 块的边界。
///
/// # Errors
///
/// 几何非法、峰位未排序或坐标越界返回 [`ErrorCode::InvalidArgument`]。
#[expect(
    clippy::needless_range_loop,
    reason = "下标同时索引多张表，与 C++ 逐字对应"
)]
pub fn update_edge_boundary(
    peaks: &[i32],
    previous_centers: &[i32],
    dsp_width: usize,
    block_width: usize,
) -> Result<EdgeBoundary> {
    let error = || invalid("Invalid edge boundary inputs");
    let width = dsp_width;
    let centers = previous_centers;
    if width == 0
        || width > 16384
        || block_width == 0
        || block_width > width / 63
        || centers.len() != 64
        || peaks.len() > width
    {
        return Err(error());
    }
    if centers.iter().any(|&c| c < 0 || c as usize >= width) {
        return Err(error());
    }
    for i in 0..peaks.len() {
        if peaks[i] < 0 || peaks[i] as usize >= width || (i != 0 && peaks[i] < peaks[i - 1]) {
            return Err(error());
        }
    }
    let bw = block_width as i32;
    let width_i32 = width as i32;
    let mut out = EdgeBoundary {
        centers: centers.to_vec(),
        ends: (0..64)
            .map(|i| if i < 63 { (i + 1) * bw } else { width_i32 })
            .collect(),
        groups: vec![0; 64],
    };
    if peaks.is_empty() {
        return Ok(out);
    }
    let mut proposed = out.ends.clone();
    let mut distance = [i32::MAX; 64];
    for &p in peaks {
        // C++ 的整数除法向零截断，Rust 的 `/` 相同。
        let i = (p - bw / 2) / bw;
        if !(0..64).contains(&i) {
            continue;
        }
        let i = i as usize;
        let delta = (p - out.ends[i]).abs();
        if delta < distance[i] {
            distance[i] = delta;
            proposed[i] = p;
        }
    }
    for i in 0..63usize {
        let k = i as i32;
        let low = bw * k + bw / 2;
        let high = bw * (k + 2) - bw / 2;
        out.ends[i] = if proposed[i] < low {
            low
        } else if high < proposed[i] {
            high
        } else {
            proposed[i]
        };
        out.centers[i] = (out.ends[(i + 63) % 64] % width_i32 + out.ends[i]) / 2;
    }
    let mut block = 0usize;
    for (i, &position) in peaks.iter().enumerate() {
        if block >= 64 {
            break;
        }
        loop {
            out.groups[block] = if i + 1 == peaks.len() {
                out.groups[0]
            } else {
                i as i32
            };
            let end = out.ends[block];
            block += 1;
            if end >= position || block >= 64 {
                break;
            }
        }
    }
    Ok(out)
}

/// 边界搜索的完整结果。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EdgeSearchedBoundary {
    /// 滤波后的曲线：左正向/反向，右正向/反向。
    pub curves: [Vec<f32>; 4],
    /// 抑制后的峰位，升序。
    pub peaks: Vec<i32>,
    /// 64 块边界。
    pub boundary: EdgeBoundary,
    /// 区域分类。
    pub areas: EdgeCompensationAreas,
}

/// 曲线滤波、峰位搜索、边界更新与区域分类。C++ 的默认 `masked_threshold` 是 0.3。
///
/// # Errors
///
/// 曲线、列计数或参数非法返回 [`ErrorCode::InvalidArgument`]。
#[expect(
    clippy::manual_midpoint,
    reason = "`(a + b) * 0.5` 的舍入与 C++ 逐位一致，`f32::midpoint` 不同"
)]
pub fn search_edge_boundary(
    curves: &[Vec<f32>; 4],
    columns: &[Vec<i32>; 3],
    previous_centers: &[i32],
    height: usize,
    block_width: usize,
    alpha: f32,
    masked_threshold: f32,
) -> Result<EdgeSearchedBoundary> {
    let _profile = ProfileScope::new("cpu.searchEdgeBoundary");
    let bw = block_width;
    let width = curves[0].len();
    if width == 0
        || width > 16384
        || bw == 0
        || bw > width / 63
        || !alpha.is_finite()
        || !(0.0..=1.0).contains(&alpha)
    {
        return Err(invalid("Invalid edge boundary curves"));
    }
    for c in curves {
        if c.len() != width {
            return Err(invalid("Mismatched edge curves"));
        }
        if c.iter().any(|v| !v.is_finite()) {
            return Err(invalid("Nonfinite edge curve"));
        }
    }
    if columns.iter().any(|c| c.len() != width) {
        return Err(invalid("Mismatched edge column counts"));
    }
    let mut filtered = curves.clone();
    let [left_forward, left_reverse, right_forward, right_reverse] = &mut filtered;
    for (a, b) in [(left_forward, left_reverse), (right_forward, right_reverse)] {
        for i in 0..width {
            let prev = if i != 0 { i - 1 } else { width - 1 };
            a[i] = alpha.mul_add(a[prev] - a[i], a[i]);
            b[i] = alpha.mul_add(b[prev] - b[i], b[i]);
        }
        for i in 0..width {
            a[i] = (a[i] + b[width - 1 - i]) * 0.5;
        }
    }
    edge_boundary_from_filtered(
        filtered,
        columns,
        previous_centers,
        height,
        bw,
        masked_threshold,
    )
}

pub(crate) fn edge_boundary_from_filtered(
    filtered: [Vec<f32>; 4],
    columns: &[Vec<i32>; 3],
    previous_centers: &[i32],
    height: usize,
    bw: usize,
    masked_threshold: f32,
) -> Result<EdgeSearchedBoundary> {
    let width = filtered[0].len();
    let mut candidates: Vec<(i32, f32)> = Vec::new();
    for i in 0..width - 1 {
        let delta = (filtered[0][i + 1] - filtered[0][i]).abs();
        if delta > 0.7 {
            candidates.push((i as i32, delta));
        }
    }
    let peaks = crate::compensation_histogram::select_boundary_peaks(width, bw, candidates);
    let boundary = update_edge_boundary(&peaks, previous_centers, width, bw)?;
    let areas = classify_edge_areas(columns, &boundary.ends, height, masked_threshold)?;
    Ok(EdgeSearchedBoundary {
        curves: filtered,
        peaks,
        boundary,
        areas,
    })
}

/// 区域光度归约的结果。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EdgeRegionStatistics {
    /// 六个平面：左 Y、右 Y、左 Cr、右 Cr、左 Cb、右 Cb。每个平面 64 块 × 8 区间，取值
    /// 是原生的 0..255 尺度。
    pub means: [Vec<f32>; 6],
    /// 左/右每个区间是否有效。
    pub valid: [Vec<i32>; 2],
}

/// 原生 calcGains 的归约阶段：只归约，不选择也不求解偏移。
///
/// # Errors
///
/// 布局、块或光度值非法返回 [`ErrorCode::InvalidArgument`]。
#[expect(
    clippy::needless_range_loop,
    reason = "下标同时索引多张表，与 C++ 逐字对应"
)]
pub fn reduce_edge_light_statistics(
    light_infos: &[Vec<f32>; 2],
    ends: &[i32],
    overlap_valid: &[i32],
    classes: &[i32],
    height: usize,
    block_width: usize,
) -> Result<EdgeRegionStatistics> {
    let _profile = ProfileScope::new("cpu.reduceEdgeLightStatistics");
    let mut validate_profile = ProfileScope::new("cpu.reduceEdgeLightStatistics.validate");
    let infos = light_infos;
    let overlap = overlap_valid;
    if ends.len() != 64
        || overlap.len() != 64
        || classes.len() != 64
        || height == 0
        || height > 16384
        || block_width == 0
        || block_width > 1920
    {
        return Err(invalid("Invalid edge region layout"));
    }
    let mut previous = 0;
    for i in 0..64 {
        if ends[i] < previous
            || ends[i] > 1920
            || !(0..=1).contains(&overlap[i])
            || !(0..=1).contains(&classes[i])
        {
            return Err(invalid("Invalid edge region blocks"));
        }
        previous = ends[i];
    }
    let last_end = ends[63] as usize;
    for v in infos {
        if v.len() != 32 * LIGHT_STRIDE {
            return Err(invalid("Invalid edge light plane size"));
        }
        for row in 0..32 {
            let start = row * LIGHT_STRIDE;
            if !valid_light_values(&v[start..start + last_end], height as f32) {
                return Err(invalid("Invalid edge light value"));
            }
        }
    }
    validate_profile.finish();
    let mut out = EdgeRegionStatistics {
        means: std::array::from_fn(|_| vec![0.0; 512]),
        valid: [vec![0; 512], vec![0; 512]],
    };
    let mut previous = 0i32;
    for block in 0..64 {
        let end = ends[block];
        let capacity = if overlap[block] != 0 {
            height * block_width / 16
        } else {
            block_width * 4
        };
        let span = f64::from(end - previous) * 4.0;
        let capacity = capacity as f64;
        // std::min(a, b) = b < a ? b : a
        let threshold = if capacity < span { capacity } else { span };
        for region in 0..8 {
            let mut sums = [[0.0f32; 4]; 2];
            for x in previous as usize..end as usize {
                for eye in 0..2 {
                    for plane in 0..4 {
                        sums[eye][plane] += infos[eye][(plane * 8 + region) * LIGHT_STRIDE + x];
                    }
                }
            }
            let index = block * 8 + region;
            let populated = sums[0][3] != 0.0 && sums[1][3] != 0.0;
            for eye in 0..2 {
                for color in 0..3 {
                    out.means[color * 2 + eye][index] = if populated {
                        (sums[eye][color] / (sums[eye][3] + 1e-4)) * 255.0
                    } else {
                        1.0
                    };
                }
                out.valid[eye][index] =
                    i32::from(f64::from(sums[eye][3]) > threshold && classes[block] == 1);
            }
        }
        previous = end;
    }
    Ok(out)
}

/// 求解器参数。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EdgeSolverOptions {
    /// 边缘差异阈值。
    pub difference_threshold: f32,
    /// 内部区间阈值。
    pub interior_threshold: f32,
    /// 原生 host 标志 +0xa2（第二个 calc 布尔），不是时域的首帧标志。
    pub disable_brightness_boost: bool,
}

impl Default for EdgeSolverOptions {
    fn default() -> Self {
        Self {
            difference_threshold: 10.0,
            interior_threshold: 2.0,
            disable_brightness_boost: false,
        }
    }
}

/// 求解结果。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EdgeSolved {
    /// 含偏移与分类修改的块。
    pub blocks: EdgeCompensationBlocks,
    /// 区域归约。
    pub regions: EdgeRegionStatistics,
}

/// 区间在块内的相对位置。
const REGION_POSITION: [f32; 8] = [0.05, 0.15, 0.2, 0.4, 0.6, 0.8, 0.85, 0.95];
/// 左侧外推拟合的系数与权重（权重是系数的平方，均为 float 字面量）。
const LEFT_FIT_COEFFICIENTS: [f32; 2] = [0.9, 0.849_999_96];
const LEFT_FIT_WEIGHTS: [f32; 2] = [0.809_999_94, 0.722_499_97];

/// 偏移上限：亮度越高允许的偏移越大。中间量在 double 上算，跟随 C++。
fn edge_offset_limit(maximum: f32) -> f32 {
    let shifted = maximum - 30.0;
    let t = clamp(shifted / 255.0, 0.0, 1.0);
    let factor = 0.12f64.mul_add(f64::from(t), f64::from((1.0 - t).sqrt()) * 0.2);
    let base = clamp(maximum / 40.0, 0.0, 1.0) * 5.0;
    clamp(
        factor.mul_add(f64::from(shifted), f64::from(base)) as f32,
        0.0,
        20.0,
    )
}

/// 按区间统计选择并求解每块的边缘偏移。
///
/// # Errors
///
/// 归约输入、携带的偏移或统计非法返回 [`ErrorCode::InvalidArgument`]。
#[expect(
    clippy::needless_range_loop,
    clippy::manual_midpoint,
    reason = "下标同时索引多张表，与 C++ 逐字对应；`(a + b) * 0.5` 的舍入与 C++ 逐位一致"
)]
pub fn solve_edge_gains(
    light_infos: &[Vec<f32>; 2],
    previous: &EdgeCompensationBlocks,
    gray: &EdgeGrayStatistics,
    mismatch: &[f32],
    height: usize,
    block_width: usize,
    options: EdgeSolverOptions,
) -> Result<EdgeSolved> {
    let _profile = ProfileScope::new("cpu.solveEdgeGains");
    let regions = reduce_edge_light_statistics(
        light_infos,
        &previous.ends,
        &previous.overlap_valid,
        &previous.classes,
        height,
        block_width,
    )?;
    solve_edge_regions(regions, previous, gray, mismatch, options)
}

#[expect(
    clippy::needless_range_loop,
    clippy::manual_midpoint,
    reason = "Match the reference arithmetic and the order of the six gain planes"
)]
pub(crate) fn solve_edge_regions(
    regions: EdgeRegionStatistics,
    previous: &EdgeCompensationBlocks,
    gray: &EdgeGrayStatistics,
    mismatch: &[f32],
    options: EdgeSolverOptions,
) -> Result<EdgeSolved> {
    for v in &previous.gains {
        if v.len() != 64 {
            return Err(invalid("Invalid edge carried gains"));
        }
        if v.iter().any(|f| !f.is_finite()) {
            return Err(invalid("Invalid edge carried gain"));
        }
    }
    if gray.peak_mass.len() != 64
        || gray.similarity.len() != 64
        || mismatch.len() != 64
        || !options.difference_threshold.is_finite()
        || options.difference_threshold < 0.0
        || !options.interior_threshold.is_finite()
        || options.interior_threshold < 0.0
    {
        return Err(invalid("Invalid edge solver statistics"));
    }
    for i in 0..64 {
        let peak = gray.peak_mass[i];
        let similarity = gray.similarity[i];
        // mismatch 允许 NaN（退化块），但不允许无穷。
        if !peak.is_finite()
            || peak < 0.0
            || peak > 2.0
            || !similarity.is_finite()
            || similarity < 0.0
            || similarity > 2.0
            || mismatch[i].is_infinite()
        {
            return Err(invalid("Invalid edge solver statistic"));
        }
    }
    let mut blocks = previous.clone();
    let position = REGION_POSITION;
    for block in 0..64 {
        let value = |eye: usize, c: usize, r: usize| regions.means[c * 2 + eye][block * 8 + r];
        let valid =
            |r: usize| regions.valid[0][block * 8 + r] != 0 && regions.valid[1][block * 8 + r] != 0;
        let clear = |gains: &mut [Vec<f32>; 6]| {
            for g in gains {
                g[block] = 0.0;
            }
        };
        if previous.classes[block] == 0 {
            clear(&mut blocks.gains);
            continue;
        }
        let peak = gray.peak_mass[block];
        let sim = gray.similarity[block];
        let overlap = previous.overlap_valid[block] != 0;
        let mut score = [
            (value(0, 0, 0) - value(1, 0, 0)).abs() - (value(0, 0, 1) - value(1, 0, 1)).abs(),
            (value(0, 0, 7) - value(1, 0, 7)).abs() - (value(0, 0, 6) - value(1, 0, 6)).abs(),
        ];
        let mut near_left = 0usize;
        let mut near_right = 7usize;
        if !overlap && peak < 0.92 {
            score[0] =
                (value(0, 0, 1) - value(1, 0, 1)).abs() - (value(0, 0, 3) - value(1, 0, 3)).abs();
            score[1] =
                (value(0, 0, 6) - value(1, 0, 6)).abs() - (value(0, 0, 4) - value(1, 0, 4)).abs();
            near_left = 1;
            near_right = 6;
        }
        let mut left = [0.0f32; 3];
        let mut right = [0.0f32; 3];
        let mut left_y = [0.0f32; 2];
        let mut right_y = [0.0f32; 2];
        if score[0] < options.difference_threshold {
            let r = if valid(near_left) && valid(near_left + 1) {
                near_left
            } else {
                1
            };
            for c in 0..3 {
                left[c] = value(0, c, r) - value(1, c, r);
            }
            left_y = [value(0, 0, r), value(1, 0, r)];
        }
        if peak < 0.85 && left[0] <= 1.0 {
            let mut best = 100_000.0f32;
            for r in 1..=2 {
                if !valid(r) {
                    continue;
                }
                let delta = value(0, 0, r) - value(1, 0, r);
                let slope = delta / (0.95 - position[r]);
                let terms: [f32; 2] = std::array::from_fn(|k| {
                    (value(0, 0, k + 1)
                        - LEFT_FIT_COEFFICIENTS[k].mul_add(slope, value(1, 0, k + 1)))
                    .abs()
                        * LEFT_FIT_WEIGHTS[k]
                });
                let error = ((terms[0] + 0.0) + terms[1]) / 2.000_001;
                if error < best {
                    best = error;
                    for c in 0..3 {
                        left[c] = (value(0, c, r) - value(1, c, r)) / (1.0 - position[r]);
                    }
                    left_y = [value(0, 0, r), value(1, 0, r)];
                }
            }
        }
        if score[1] < options.difference_threshold {
            let r = if valid(near_right) && valid(near_right - 1) {
                near_right
            } else {
                6
            };
            for c in 0..3 {
                right[c] = value(1, c, r) - value(0, c, r);
            }
            right_y = [value(0, 0, r), value(1, 0, r)];
        }
        if peak < 0.85 && right[0] <= 1.0 {
            let mut best = 100_000.0f32;
            for r in [6usize, 5] {
                let delta = value(1, 0, r) - value(0, 0, r);
                let slope = delta / (position[r] + 0.05);
                let mut error = 0.0f32;
                for k in 4..=6 {
                    let t = position[k] + 0.05;
                    let predicted = slope.mul_add(t, value(0, 0, k));
                    error = (t * t).mul_add((predicted - value(1, 0, k)).abs(), error);
                }
                if valid(r) {
                    error /= 3.000_001;
                    if error < best {
                        best = error;
                        for c in 0..3 {
                            right[c] = (value(1, c, r) - value(0, c, r)) / position[r];
                        }
                        right_y = [value(0, 0, r), value(1, 0, r)];
                    }
                }
            }
        }
        if right[0] > 0.0 || left[0] > 0.0 {
            let mut selected = None;
            let mut best = 1000.0f32;
            for r in 2..=5 {
                if valid(r) {
                    let d = (value(0, 0, r) - value(1, 0, r)).abs();
                    if d < options.interior_threshold && d < best {
                        best = d;
                        selected = Some(r);
                    }
                }
            }
            if let Some(selected) = selected {
                let p = position[selected];
                let q = 1.0 - p;
                let l = value(0, 0, selected);
                let r = value(1, 0, selected);
                let change_left = (p.mul_add(right[0], l) - r) / q - left[0];
                let change_right = (q.mul_add(left[0], r) - l) / p - right[0];
                let new_right = right[0] + change_right;
                let new_left = left[0] + change_left;
                let a = (new_left - right[0]).abs();
                let b = (new_right - left[0]).abs();
                let old = (left[0] - right[0]).abs();
                if a < b {
                    left[0] = if a < old {
                        new_left
                    } else {
                        (left[0] - new_left).mul_add(0.3, new_left)
                    };
                } else {
                    right[0] = if b < old {
                        new_right
                    } else {
                        (right[0] - new_right).mul_add(0.3, new_right)
                    };
                }
                if right[0] < 0.0 && new_right > 0.0 {
                    right[0] = new_right;
                }
                if left[0] < 0.0 && new_left > 0.0 {
                    left[0] = new_left;
                }
            }
        }
        let special = !(right[0].abs() <= 1.0 && left[0].abs() <= 1.0)
            && cpp_min(right[0], left[0]) < 0.0
            && peak > 0.99
            && sim > 0.98
            && mismatch[block] < 0.05
            && valid(0)
            && valid(7)
            && ((value(0, 0, 0) - value(0, 0, 7)).abs() < 8.0
                || (value(1, 0, 0) - value(1, 0, 7)).abs() < 8.0);
        if special {
            for c in 0..3 {
                let mut l = value(1, c, 4) - value(0, c, 4);
                let mut r = value(0, c, 5) - value(1, c, 5);
                if c == 0 {
                    l = (previous.gains[0][block] - l).mul_add(0.65, l);
                    r = (previous.gains[1][block] - r).mul_add(0.65, r);
                }
                blocks.gains[c * 2][block] = clamp(l, -15.0, 15.0);
                blocks.gains[c * 2 + 1][block] = clamp(r, -15.0, 15.0);
            }
            continue;
        }
        let reject = |blocks: &mut EdgeCompensationBlocks| {
            clear(&mut blocks.gains);
            if peak < 0.85 {
                blocks.classes[block] = 0;
            }
        };
        if !(right[0] > 1.0 && left[0] > 1.0) {
            reject(&mut blocks);
            continue;
        }
        let relative_right = right[0] / value(0, 0, 4);
        let relative_left = left[0] / value(1, 0, 4);
        if relative_right < 0.01 && relative_left < 0.01 {
            reject(&mut blocks);
            continue;
        }
        let mut extra = [0.0f32; 2];
        if !options.disable_brightness_boost && relative_right > 0.01 && relative_left > 0.01 {
            let confidence = peak * sim;
            for (eye, boost) in extra.iter_mut().enumerate() {
                *boost = ((clamp(
                    (value(eye, 0, 4) + value(eye, 0, 5)) * 0.5 - 30.0,
                    0.0,
                    150.0,
                ) * confidence)
                    / 150.0)
                    * 4.0;
            }
        }
        // `c == 0 ? extra : 0` 在 C++ 里是一次真实的加法：-0 + 0 得 +0，所以不能省掉。
        let boost = |c: usize, eye: usize| if c == 0 { extra[eye] } else { 0.0 };
        let mut accepted = false;
        if overlap {
            if (right[0] - left[0]).abs() <= 15.0 && valid(3) && valid(6) {
                for c in 0..3 {
                    blocks.gains[c * 2][block] = right[c] + boost(c, 0);
                    blocks.gains[c * 2 + 1][block] = left[c] + boost(c, 1);
                }
                accepted = true;
            } else {
                clear(&mut blocks.gains);
                blocks.classes[block] = 0;
            }
        } else {
            if sim >= 0.75
                && (right[0] - left[0]).abs() <= 10.0
                && (2..=61).contains(&block)
                && valid(3)
                && valid(6)
            {
                for c in 0..3 {
                    blocks.gains[c * 2][block] = if peak > 0.9 {
                        right[c] + boost(c, 0)
                    } else {
                        (left[c] - right[c]).mul_add(0.2, right[c])
                    };
                    blocks.gains[c * 2 + 1][block] = if peak > 0.9 {
                        left[c] + boost(c, 1)
                    } else {
                        (right[c] - left[c]).mul_add(0.2, left[c])
                    };
                }
                accepted = true;
            } else {
                clear(&mut blocks.gains);
                blocks.classes[block] = 0;
            }
            let weight = sim * sim;
            for c in 0..3 {
                for eye in 0..2 {
                    blocks.gains[c * 2 + eye][block] *= if c == 0 { weight } else { weight * 0.5 };
                }
            }
        }
        let limits = [
            edge_offset_limit(cpp_max(left_y[0], left_y[1])),
            edge_offset_limit(cpp_max(right_y[0], right_y[1])),
        ];
        if blocks.gains[0][block] - limits[0] > 7.5 || blocks.gains[1][block] - limits[1] > 7.5 {
            clear(&mut blocks.gains);
            blocks.classes[block] = 0;
        } else if accepted {
            for eye in 0..2 {
                if limits[eye] < blocks.gains[eye][block] {
                    let ratio = limits[eye] / blocks.gains[eye][block];
                    for c in 0..3 {
                        blocks.gains[c * 2 + eye][block] *= ratio;
                    }
                }
            }
        }
        for c in 2..6 {
            blocks.gains[c][block] = clamp(blocks.gains[c][block], -10.0, 10.0);
        }
    }
    for plane in &mut blocks.gains {
        for v in plane {
            *v /= 255.0;
        }
    }
    Ok(EdgeSolved { blocks, regions })
}

/// 从同一对预处理图像收集的可选统计。值由调用方持有；几何与阈值必须与消费它的分析器
/// 一致。
#[derive(Clone, Debug, Default, PartialEq)]
#[cfg(not(target_arch = "nvptx64"))]
pub struct PreparedEdgeStatistics {
    /// 宽。
    pub width: usize,
    /// 高。
    pub height: usize,
    /// 图像差异阈值。
    pub difference_threshold: f32,
    /// 整帧输入。
    pub input: EdgeFrameInput,
}

/// 跨帧状态。
#[derive(Clone, Debug, PartialEq)]
pub struct EdgeFrameState {
    /// 块中心。
    pub centers: Vec<i32>,
    /// 携带的块偏移。
    pub gains: [Vec<f32>; 6],
    /// 时域历史。
    pub history: EdgeCompensationHistory,
    /// 首帧。
    pub first_frame: bool,
}

impl Default for EdgeFrameState {
    fn default() -> Self {
        Self {
            centers: Vec::new(),
            gains: Default::default(),
            history: EdgeCompensationHistory::default(),
            first_frame: true,
        }
    }
}

/// 整帧分析的参数。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EdgeFrameOptions {
    /// DSP 高度。
    pub height: usize,
    /// 块宽。
    pub block_width: usize,
    /// 渲染宽度。
    pub render_width: usize,
    /// 曲线滤波系数。
    pub curve_alpha: f32,
    /// 遮罩阈值。
    pub masked_threshold: f32,
    /// 范围。
    pub extent: f32,
    /// 时域强度。
    pub temporal_strength: f32,
    /// 显式的原生越界前驱。
    pub preceding_overlap: i32,
    /// 求解器参数。
    pub solver: EdgeSolverOptions,
}

impl Default for EdgeFrameOptions {
    fn default() -> Self {
        Self {
            height: 0,
            block_width: 30,
            render_width: 0,
            curve_alpha: 0.0,
            masked_threshold: 0.3,
            extent: 2.0,
            temporal_strength: 0.8,
            preceding_overlap: 0,
            solver: EdgeSolverOptions::default(),
        }
    }
}

/// Studio 构造器给出的 CPU 状态与分析默认值。
#[derive(Clone, Debug, PartialEq)]
pub struct EdgeInitialization {
    /// 初始状态。
    pub state: EdgeFrameState,
    /// 分析参数。
    pub options: EdgeFrameOptions,
    /// DSP 宽度。
    pub dsp_width: usize,
    /// 图像差异阈值。
    pub image_difference_threshold: f32,
}

impl Default for EdgeInitialization {
    fn default() -> Self {
        Self {
            state: EdgeFrameState::default(),
            options: EdgeFrameOptions::default(),
            dsp_width: 1920,
            image_difference_threshold: 0.08,
        }
    }
}

/// Studio 构造器给出的 CPU 状态与分析默认值，用于渲染尺寸的 seam 图像。
///
/// 历史清零；原生的首帧直方图未指定，首帧跳过时域滤波，之后被替换。GPU 资源与输入
/// 图像的准备是另外的操作。
///
/// # Errors
///
/// 渲染尺寸非法或 DSP 高度超出纹理上限返回 [`ErrorCode::InvalidArgument`]。
pub fn initialize_edge_compensation(
    render_width: usize,
    render_height: usize,
) -> Result<EdgeInitialization> {
    let width = render_width;
    let height = render_height;
    if width == 0 || height == 0 || width > 16384 || height > 16384 {
        return Err(invalid("Invalid edge render dimensions"));
    }
    let mut out = EdgeInitialization::default();
    let dsp_height = ((height as f32 * out.dsp_width as f32) / width as f32).ceil();
    if dsp_height > 16384.0 {
        return Err(invalid("Edge DSP height exceeds texture limit"));
    }
    out.options.height = dsp_height as usize;
    out.options.render_width = width;
    out.options.block_width = out.dsp_width / 64;
    out.options.extent = ((width as f32 * 0.038) / height as f32) * 1.5;
    let span = (out.dsp_width as f32 * 50.0) / 7680.0;
    out.options.curve_alpha = (-2.995_732_3_f32 / f64::from(span).max(5.0) as f32).exp();
    let bw = out.options.block_width;
    out.state.centers = (0..64).map(|i| (i * bw + bw / 2) as i32).collect();
    out.state.gains = std::array::from_fn(|_| vec![0.0; 64]);
    out.state.history.y_gains = [vec![0.0; 64], vec![0.0; 64]];
    out.state.history.histogram = [vec![0.0; 1024], vec![0.0; 1024]];
    out.state.history.similarity = vec![0.0; 64];
    out.state.history.classes = vec![1; 64];
    Ok(out)
}

/// 一帧的全部中间结果与下一帧的状态。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EdgeFrame {
    /// 边界搜索。
    pub searched: EdgeSearchedBoundary,
    /// 灰度统计。
    pub gray: EdgeGrayStatistics,
    /// 求解。
    pub solved: EdgeSolved,
    /// 后处理。
    pub postprocessed: EdgeCompensationPostprocessed,
    /// 下一帧的状态。
    pub next: EdgeFrameState,
}

/// GPU 统计之后的原生 CPU 帧序列。调用方输入不被修改。
///
/// # Errors
///
/// 任一步骤的输入非法返回 [`ErrorCode::InvalidArgument`]。
#[cfg(not(target_arch = "nvptx64"))]
pub fn analyze_edge_frame(
    input: &EdgeFrameInput,
    state: &EdgeFrameState,
    options: &EdgeFrameOptions,
) -> Result<EdgeFrame> {
    let searched = search_edge_boundary(
        &input.curves,
        &input.columns,
        &state.centers,
        options.height,
        options.block_width,
        options.curve_alpha,
        options.masked_threshold,
    )?;
    let gray = calculate_edge_gray_statistics(&input.histogram)?;
    let blocks = EdgeCompensationBlocks {
        gains: state.gains.clone(),
        ends: searched.boundary.ends.clone(),
        overlap_valid: searched.areas.overlap_valid.clone(),
        classes: searched.areas.classes.clone(),
    };
    let solved = solve_edge_gains(
        &input.light_infos,
        &blocks,
        &gray,
        &searched.areas.mismatch,
        options.height,
        options.block_width,
        options.solver,
    )?;
    let mut history = state.history.clone();
    history.classes.clone_from(&searched.areas.previous_classes);
    let mut stats = EdgeCompensationSpatialStatistics {
        histogram: gray.histogram.clone(),
        groups: searched.boundary.groups.clone(),
    };
    let temporal = EdgeCompensationTemporalOptions {
        first_frame: state.first_frame,
        strength: options.temporal_strength,
        preceding_overlap: options.preceding_overlap,
    };
    let postprocessed = postprocess_edge_gains(
        &solved.blocks,
        &stats,
        &history,
        &searched.boundary.centers,
        &gray.peak_mass,
        input.columns[0].len(),
        options.render_width,
        options.extent,
        temporal,
    )?;
    // C++ 把有符号计数逐个转成 uint32（模 2^32）；校验过的计数非负，这里同样按位转换。
    let mut scratch = EdgeCompensationScratch {
        similarity: gray.similarity.clone(),
        histogram: std::array::from_fn(|i| input.histogram[i].iter().map(|&v| v as u32).collect()),
        columns: std::array::from_fn(|i| input.columns[i].iter().map(|&v| v as u32).collect()),
    };
    let mut refreshed = postprocessed.blocks.clone();
    let mut history = postprocessed.history.clone();
    refresh_edge_history(
        &mut refreshed,
        &mut stats,
        &mut scratch,
        &mut history,
        state.first_frame,
    )?;
    let next = EdgeFrameState {
        centers: searched.boundary.centers.clone(),
        gains: refreshed.gains,
        history,
        first_frame: false,
    };
    Ok(EdgeFrame {
        searched,
        gray,
        solved,
        postprocessed,
        next,
    })
}

/// 整帧统计的收集路由。两条路由算出的是同一个结果。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum EdgeAnalysisRoute {
    /// 一次收集直接产出整帧输入。产品路径。
    #[default]
    Fused,
    /// 分步收集（遮罩，再逐路光度）后自己拼装。诊断用：每个公开 kernel 都还能单独调用，
    /// 便于对照单步结果。结果与 `Fused` 相同。
    Separate,
}

/// 从两张 DSP 图直接算到补偿结果。
///
/// C++ 的默认参数是 `difference_threshold = 0.08` 与 `route = Fused`。
///
/// # Errors
///
/// DSP 几何不合法返回 [`ErrorCode::InvalidArgument`]；其余返回统计收集或分析步骤的
/// 错误。
#[cfg(not(target_arch = "nvptx64"))]
pub fn analyze_edge_images(
    first: &ImageSpan<'_>,
    second: &ImageSpan<'_>,
    state: &EdgeFrameState,
    options: &EdgeFrameOptions,
    difference_threshold: f32,
    route: EdgeAnalysisRoute,
) -> Result<EdgeFrame> {
    if options.height != first.descriptor.height as usize || first.descriptor.width > 1920 {
        return Err(invalid("边缘补偿的 DSP 几何不合法"));
    }
    let input = match route {
        EdgeAnalysisRoute::Fused => {
            collect_edge_frame_input(first, second, difference_threshold, HalfRounding::Portable)?
        }
        EdgeAnalysisRoute::Separate => {
            let mask = collect_edge_mask(first, second, difference_threshold)?;
            let mut input = EdgeFrameInput {
                columns: mask.columns.clone(),
                ..EdgeFrameInput::default()
            };
            let images = [first, second];
            for (eye, image) in images.into_iter().enumerate() {
                let light = collect_edge_light(
                    image,
                    &mask.mask.span(),
                    &input.columns[0],
                    &input.columns[1],
                    eye as u32,
                    HalfRounding::Portable,
                )?;
                let [forward, reverse] = light.curves;
                input.curves[eye * 2] = forward;
                input.curves[eye * 2 + 1] = reverse;
                input.histogram[eye] = light.histogram;
                input.light_infos[eye] = light.infos;
            }
            input
        }
    };
    analyze_edge_frame(&input, state, options)
}
