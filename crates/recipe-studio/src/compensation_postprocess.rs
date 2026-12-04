// SPDX-License-Identifier: LicenseRef-Proprietary

//! 补偿的后处理链。
//!
//! 顺序是：插值无效块 → 剔除离群 → 时域平滑 → 空间平滑 → 展开到列 → 列平滑。每一步的
//! 输入都是不可变的，更新后的值随返回值给出——就地修改会让"这一步读到的是上一步的结果
//! 还是原值"变得依赖调用顺序。
//!
//! 历史缓冲的刷新**不在**这条链里：它由调用方在整帧成功后单独执行，这样失败的帧不会
//! 污染下一帧的历史。
//!
//! C++ 在每个函数里关闭了浮点收缩，这里逐位一致：显式的 `fma` 写成 `mul_add`，其余乘加
//! 保持分开；`std::clamp` / `std::min` / `std::max` 用跟随 C++ 语义的辅助函数，
//! `std::fmin` / `std::fmax` 对应 `f32::min` / `f32::max`。
//!
//! 一帧补偿的完整求解（[`solve_compensation_frame`]）在 C++ 里单独放在
//! `compensation_frame.cpp`，这里由 [`crate::compensation_frame`] 实现并在本模块重新导出。

#[cfg(target_arch = "nvptx64")]
use crate::device_prelude::*;
use pano_core::profile::ProfileScope;
use pano_core::{Error, ErrorCode, Result, Status, domain};

use crate::compensation_gains::{
    CompensationAreas, CompensationBlockGains, CompensationBlocks, CompensationGainFactors,
    CompensationGrayStatistics,
};
use crate::compensation_histogram::CompensationHistogramSummary;
use crate::compensation_validation::{clamp, cpp_min, valid_gain_columns};

#[cfg(not(target_arch = "nvptx64"))]
pub use crate::compensation_frame::solve_compensation_frame;

fn invalid(message: &str) -> Error {
    Error::new(domain::CONTRACTS, ErrorCode::InvalidArgument, message)
}

/// 增益或平面里的每个值都有限且在 `[0, 4]` 内，长度为 `n`。
fn valid_planes(values: &[Vec<f32>; 6], n: usize) -> bool {
    values
        .iter()
        .all(|v| v.len() == n && v.iter().all(|f| f.is_finite() && *f >= 0.0 && *f <= 4.0))
}

/// 两块 24 桶直方图的相似度。
fn histogram_similarity(a: &[f32], b: &[f32]) -> f32 {
    let mut dot = 0.0f32;
    let mut aa = 1e-5f32;
    let mut bb = 1e-5f32;
    for bin in 0..24 {
        dot = a[bin].mul_add(b[bin], dot);
        aa = a[bin].mul_add(a[bin], aa);
        bb = b[bin].mul_add(b[bin], bb);
    }
    aa = aa.sqrt();
    bb = bb.sqrt();
    let mut similarity = if aa < 1e-4 || bb < 1e-4 {
        1e-5
    } else {
        (f64::from(dot / (aa * bb)) + 1e-5) as f32
    };
    if similarity < 0.9 {
        // 三桶滑窗的峰：差值要超过 1e-5（在 double 上比较）才换，平局保留先出现的。
        let peak = |h: &[f32]| {
            let mut result = (0i32, 0.0f32);
            for i in 0..22 {
                let sum = (h[i + 1] + h[i]) + h[i + 2];
                if f64::from(sum - result.1) > 1e-5 {
                    result = (i as i32 + 1, sum);
                }
            }
            result
        };
        let pa = peak(a);
        let pb = peak(b);
        let distance = (pa.0 - pb.0).abs() as f32 + -1.0;
        let score = (pa.1.min(pb.1) * (6.0 - clamp(distance, 0.0, 6.0))) / 6.0;
        similarity = clamp(score, 0.0, 1.0).max(similarity);
    }
    similarity
}

fn interpolation_similarity(a: &[f32], b: &[f32]) -> f32 {
    ((f64::from(histogram_similarity(a, b)) + 1e-5) as f32).max(0.75)
}

/// 24 桶直方图里第 `block` 块的那一段。
fn bins(histogram: &[f32], block: usize) -> &[f32] {
    &histogram[block * 24..block * 24 + 24]
}

/// [`interpolate_invalid_gains`] 的结果。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CompensationGainInterpolation {
    /// 插值后的增益。
    pub gains: CompensationBlockGains,
    /// 插值后的两路块均值。
    pub means: [Vec<f32>; 2],
}

/// 用可信锚点插值无效块。
///
/// 可信锚点是 class 1 且带 `initial_flags` 的块。至少需要两个块——端点修复会读取块 1。
///
/// # Errors
///
/// 输入长度或取值非法返回 [`ErrorCode::InvalidArgument`]。
#[expect(
    clippy::needless_range_loop,
    reason = "下标同时索引多个并行数组，跟随 C++ 的循环结构"
)]
pub fn interpolate_invalid_gains(
    gains: &CompensationBlockGains,
    gray: &CompensationGrayStatistics,
    blocks: &CompensationBlocks,
    areas: &CompensationAreas,
    width: usize,
) -> Result<CompensationGainInterpolation> {
    let _profile = ProfileScope::new("cpu.interpolateInvalidGains");
    let error = || invalid("Invalid compensation gain interpolation inputs");
    let n = gains.classes.len();
    // 原生的端点修复读取块 1 与 n-2，所以不支持单块。
    if !(2..=64).contains(&n)
        || width == 0
        || width > 16384
        || blocks.centers.len() != n
        || areas.initial_flags.len() != n
        || areas.mismatch.len() != n
    {
        return Err(error());
    }
    if !valid_planes(&gains.values, n) {
        return Err(error());
    }
    for eye in 0..2 {
        if gray.means[eye].len() != n || gray.normalized_histogram[eye].len() != n * 24 {
            return Err(error());
        }
        if gray.means[eye].iter().any(|f| !f.is_finite()) {
            return Err(error());
        }
        if gray.normalized_histogram[eye]
            .iter()
            .any(|f| !f.is_finite() || *f < 0.0 || *f > 1.0)
        {
            return Err(error());
        }
    }
    for i in 0..n {
        if gains.classes[i] < 0
            || gains.classes[i] > 4
            || blocks.centers[i] < 0
            || blocks.centers[i] >= width as i32
            || areas.initial_flags[i] < 0
            || areas.initial_flags[i] > 4
            || !areas.mismatch[i].is_finite()
            || areas.mismatch[i] < 0.0
            || areas.mismatch[i] > 1.0
        {
            return Err(error());
        }
    }
    let mut out = CompensationGainInterpolation {
        gains: gains.clone(),
        means: gray.means.clone(),
    };
    for i in 0..n {
        let (y, means) = interpolated_block(gains, gray, blocks, areas, width, i);
        for eye in 0..2 {
            out.gains.values[3 * eye][i] = y[eye];
            out.means[eye][i] = means[eye];
        }
    }
    for eye in 0..2 {
        let y = &mut out.gains.values[eye * 3];
        y[0] = y[1].mul_add(0.65, y[n - 2] * 0.35);
        y[n - 1] = y[1].mul_add(0.35, y[n - 2] * 0.65);
    }
    Ok(out)
}

/// Interpolation reads only anchor blocks, or the current block when no anchor exists.
pub(crate) fn interpolated_block(
    gains: &CompensationBlockGains,
    gray: &CompensationGrayStatistics,
    blocks: &CompensationBlocks,
    areas: &CompensationAreas,
    width: usize,
    i: usize,
) -> ([f32; 2], [f32; 2]) {
    let n = gains.classes.len();
    let classification = gains.classes[i];
    let mut y = [gains.values[0][i], gains.values[3][i]];
    let mut means = [gray.means[0][i], gray.means[1][i]];
    if classification == 1 {
        return (y, means);
    }
    let mut left = i;
    let mut right = i;
    for _ in 0..n {
        if gains.classes[left] == 1
            && areas.initial_flags[left] != 0
            && gains.classes[right] == 1
            && areas.initial_flags[right] != 0
        {
            break;
        }
        if gains.classes[left] != 1 || areas.initial_flags[left] == 0 {
            left = (left + n - 1) % n;
        }
        if gains.classes[right] != 1 || areas.initial_flags[right] == 0 {
            right = (right + 1) % n;
        }
    }
    let mut weight = 0.5f32;
    let mut similarity = [[1.0f32; 2]; 2];
    let mut target = [1.0f32; 2];
    if left != i && right != i {
        let mut dl = blocks.centers[i] - blocks.centers[left];
        let mut dr = blocks.centers[right] - blocks.centers[i];
        if dl < 0 {
            dl += width as i32;
        }
        if dr < 0 {
            dr += width as i32;
        }
        weight = (dr + 1) as f32 / ((dl + dr + 2) as f32 + 1e-6);
        for eye in 0..2 {
            let hist = &gray.normalized_histogram[eye];
            similarity[eye][0] = interpolation_similarity(bins(hist, i), bins(hist, left));
            similarity[eye][1] = interpolation_similarity(bins(hist, i), bins(hist, right));
            let y = &gains.values[eye * 3];
            let a = similarity[eye][0].mul_add(y[left] + -1.0, 1.0);
            let b = similarity[eye][1].mul_add(y[right] + -1.0, 1.0);
            target[eye] = weight.mul_add(a - b, b);
        }
    }
    for eye in 0..2 {
        let value = &mut y[eye];
        if classification == 0 {
            *value = target[eye];
        } else {
            let keep = match classification {
                2 => 0.45f32,
                3 => 0.85,
                _ => 0.75,
            };
            *value = (*value - target[eye]).mul_add(keep, target[eye]);
        }
    }
    if areas.mismatch[i] > 0.8 {
        let l = &gray.means[0];
        let r = gray.means[1][i];
        let a = similarity[0][0].mul_add(l[left] - l[i], l[i]);
        let b = similarity[0][1].mul_add(l[right] - l[i], l[i]);
        means[0] = weight.mul_add(a - b, b);
        // 原生实现在这一步读的是**左路**的邻居均值，以及**刚更新过**的左路均值。
        let a =
            similarity[1][0].mul_add((if left == i { means[0] } else { l[left] }) - means[0], r);
        let b =
            similarity[1][1].mul_add((if right == i { means[0] } else { l[right] }) - means[0], r);
        means[1] = weight.mul_add(a - b, b);
    }
    (y, means)
}

/// 剔除离群增益。
///
/// 邻域读取全部基于不可变快照——边算边改会让结果依赖遍历方向。重叠有效时至少 4 块，
/// 任一重叠标志为零时至少 6 块。
///
/// # Errors
///
/// 输入长度或取值非法返回 [`ErrorCode::InvalidArgument`]。
pub fn remove_gain_outliers(
    gains: &CompensationBlockGains,
    areas: &CompensationAreas,
) -> Result<CompensationBlockGains> {
    let _profile = ProfileScope::new("cpu.removeGainOutliers");
    let error = || invalid("Invalid compensation outlier inputs");
    let n = gains.classes.len();
    if !(4..=64).contains(&n) || areas.overlap_valid.len() != n {
        return Err(error());
    }
    if !valid_planes(&gains.values, n) {
        return Err(error());
    }
    for i in 0..n {
        if gains.classes[i] < 0
            || gains.classes[i] > 4
            || areas.overlap_valid[i] < 0
            || areas.overlap_valid[i] > 1
            || (areas.overlap_valid[i] == 0 && n < 6)
        {
            return Err(error());
        }
    }
    let mut out = gains.clone();
    for i in 0..n {
        let block = gain_outlier_block(
            &gains.values,
            gains.classes[i],
            areas.overlap_valid[i] != 0,
            i,
        );
        for (plane, v) in out.values.iter_mut().zip(block) {
            plane[i] = v;
        }
    }
    Ok(out)
}

pub(crate) fn gain_outlier_block<V: AsRef<[f32]>>(
    values: &[V; 6],
    class: i32,
    overlap: bool,
    i: usize,
) -> [f32; 6] {
    let n = values[0].as_ref().len();
    let mut output = core::array::from_fn(|c| values[c].as_ref()[i]);
    if class == 0 {
        return output;
    }
    let count = n as i32;
    let radius: i32 = if overlap { 4 } else { 6 };
    let strength = if overlap { 0.9f32 } else { 0.98 };
    let denominator = (radius as f32).mul_add(2.0, 1e-4);
    let before = |d: i32| ((i as i32 - d + count) % count) as usize;
    let after = |d: i32| (i + d as usize) % n;
    let mut mean = [0.0f32; 6];
    let mut deviation = [0.0f32; 6];
    for c in 0..6 {
        let v = values[c].as_ref();
        for d in 1..=radius {
            mean[c] += v[before(d)];
        }
        for d in 1..=radius {
            mean[c] += v[after(d)];
        }
        mean[c] /= denominator;
        for d in 1..=radius {
            let delta = v[before(d)] - mean[c];
            deviation[c] += delta * delta;
        }
        for d in 1..=radius {
            let delta = v[after(d)] - mean[c];
            deviation[c] += delta * delta;
        }
        deviation[c] = (deviation[c] / denominator).sqrt() + 0.02;
    }
    let scale = (deviation[0].max(deviation[3]).max(0.025) + -0.05) / 0.100_000_01_f32;
    let y_width = if scale < 0.5 {
        0.5
    } else {
        1.0 - cpp_min(1.0, scale)
    };
    for c in 0..6 {
        let value = values[c].as_ref()[i];
        let width = if c % 3 == 0 { y_width } else { 0.5 };
        let mut bound = width.mul_add(deviation[c], mean[c]);
        let mut replace = value > bound && (value + -1.0).abs() > (bound + -1.0).abs();
        if !replace {
            bound = (-width).mul_add(deviation[c], mean[c]);
            replace = value < bound && (value + -1.0).abs() > (bound + -1.0).abs();
        }
        if replace {
            if c % 3 != 0 {
                bound = (1.0 - bound).mul_add(0.65, bound);
            }
            output[c] = strength.mul_add(bound - value, value);
        }
    }
    output
}

/// 时域平滑的选项。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CompensationTemporalOptions {
    /// 首帧：绕过历史与统计读取。
    pub first_frame: bool,
    /// Y 的时域权重上限系数。
    pub y_scale: f32,
    /// 色度的时域权重上限系数。
    pub chroma_scale: f32,
}

impl Default for CompensationTemporalOptions {
    fn default() -> Self {
        Self {
            first_frame: false,
            y_scale: 0.7,
            chroma_scale: 0.4,
        }
    }
}

/// 时域平滑。
///
/// 历史是显式的不可变输入；本阶段不刷新它。`first_frame` 绕过历史与统计读取。
///
/// # Errors
///
/// 输入长度、取值或选项非法返回 [`ErrorCode::InvalidArgument`]。
#[expect(
    clippy::needless_range_loop,
    reason = "下标同时索引多个并行数组，跟随 C++ 的循环结构"
)]
pub fn smooth_temporal_gains(
    gains: &CompensationBlockGains,
    gray: &CompensationGrayStatistics,
    areas: &CompensationAreas,
    previous: &CompensationBlockGains,
    previous_histogram: &[Vec<f32>; 2],
    options: &CompensationTemporalOptions,
) -> Result<CompensationBlockGains> {
    let _profile = ProfileScope::new("cpu.smoothTemporalGains");
    let error = || invalid("Invalid compensation temporal smoothing inputs");
    let n = gains.classes.len();
    if n == 0 || n > 64 {
        return Err(error());
    }
    if !valid_planes(&gains.values, n) {
        return Err(error());
    }
    if gains.classes.iter().any(|c| *c < 0 || *c > 4) {
        return Err(error());
    }
    // 原生的首帧标志跳过整个阶段，也不推进历史。
    if options.first_frame {
        return Ok(gains.clone());
    }
    if !valid_planes(&previous.values, n)
        || areas.overlap_valid.len() != n
        || gray.peak_mass.len() != n
        || !options.y_scale.is_finite()
        || options.y_scale < 0.0
        || options.y_scale > 1.0
        || !options.chroma_scale.is_finite()
        || options.chroma_scale < 0.0
        || options.chroma_scale > 1.0
    {
        return Err(error());
    }
    for eye in 0..2 {
        for h in [&gray.normalized_histogram[eye], &previous_histogram[eye]] {
            if h.len() != n * 24 || h.iter().any(|f| !f.is_finite() || *f < 0.0 || *f > 1.0) {
                return Err(error());
            }
        }
    }
    for i in 0..n {
        if areas.overlap_valid[i] < 0
            || areas.overlap_valid[i] > 1
            || !gray.peak_mass[i].is_finite()
            || gray.peak_mass[i] < 0.0
            || gray.peak_mass[i] > 2.0
        {
            return Err(error());
        }
    }
    let mut out = gains.clone();
    for i in 0..n {
        let current = core::array::from_fn(|c| gains.values[c][i]);
        let row = temporal_block(
            current,
            gray,
            areas.overlap_valid[i] != 0,
            previous,
            previous_histogram,
            *options,
            i,
        );
        for (p, v) in out.values.iter_mut().zip(row) {
            p[i] = v;
        }
    }
    Ok(out)
}

pub(crate) fn temporal_block(
    current: [f32; 6],
    gray: &CompensationGrayStatistics,
    overlap: bool,
    previous: &CompensationBlockGains,
    previous_histogram: &[Vec<f32>; 2],
    options: CompensationTemporalOptions,
    i: usize,
) -> [f32; 6] {
    let n = previous.classes.len();
    let mut output = current;
    let mut selected = i;
    let mut best = [0.0f32; 2];
    // 原生实现只扫描 i-1 与 i，平局保留先出现的候选。
    for candidate in [(i + n - 1) % n, i] {
        let mut score = [0.0f32; 2];
        for eye in 0..2 {
            score[eye] = histogram_similarity(
                bins(&gray.normalized_histogram[eye], i),
                bins(&previous_histogram[eye], candidate),
            );
        }
        if best[1] + best[0] < score[0] + score[1] {
            selected = candidate;
            best = score;
        }
    }
    if best[0] < 0.5 || best[1] < 0.5 {
        for c in [0, 3] {
            output[c] = (previous.values[c][i] - current[c]).mul_add(0.5, current[c]);
        }
        return output;
    }
    let similarity = best[0].max(best[1]);
    let mut y_weight = (similarity * options.y_scale).max(if overlap { 0.2 } else { 0.5 });
    let chroma_weight;
    let peak = &gray.peak_mass;
    let low = peak[selected] < 0.8;
    if low != (peak[(selected + n - 1) % n] < 0.8) || low != (peak[(selected + 1) % n] < 0.8) {
        y_weight = y_weight.min(0.7);
        chroma_weight = 0.0;
    } else {
        chroma_weight = (similarity * options.chroma_scale).min(0.35);
    }
    for c in 0..6 {
        let weight = if c % 3 != 0 { chroma_weight } else { y_weight };
        output[c] = weight.mul_add(previous.values[c][selected] - current[c], current[c]);
    }
    output
}

/// 跨帧的补偿历史。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CompensationHistory {
    /// 上一帧的增益与分类。
    pub gains: CompensationBlockGains,
    /// 滤波后的两路块均值。
    pub means: [Vec<f32>; 2],
    /// 滤波后的两路归一化直方图。
    pub normalized_histogram: [Vec<f32>; 2],
    /// 上一帧的相似度。
    pub similarity: Vec<f32>,
}

/// 刷新历史。
///
/// 复制增益/分类/相似度，滤波历史，然后清空已用的当前直方图 bin。不改变首帧标志。
/// **输入非法时所有参数保持不变**——半更新的历史比没更新更难查。
///
/// # Errors
///
/// 输入长度或取值非法返回 [`ErrorCode::InvalidArgument`]。
pub fn refresh_history(
    gains: &CompensationBlockGains,
    gray: &mut CompensationGrayStatistics,
    summary: &mut CompensationHistogramSummary,
    history: &mut CompensationHistory,
    first_frame: bool,
) -> Status {
    let error = || invalid("Invalid compensation history refresh inputs");
    let n = gains.classes.len();
    if n == 0 || n > 64 {
        return Err(error());
    }
    let valid = |v: &[f32], size: usize, maximum: f32| {
        v.len() == size
            && v.iter()
                .all(|f| f.is_finite() && *f >= 0.0 && *f <= maximum)
    };
    if !gains.values.iter().all(|v| valid(v, n, 4.0)) {
        return Err(error());
    }
    if gains.classes.iter().any(|c| *c < 0 || *c > 4) {
        return Err(error());
    }
    let valid_means = |v: &[f32]| v.len() == n && v.iter().all(|f| f.is_finite());
    if !valid(&gray.similarity, n, 2.0) {
        return Err(error());
    }
    for eye in 0..2 {
        if !valid_means(&gray.means[eye])
            || !valid(&gray.normalized_histogram[eye], n * 24, 1.0)
            || summary.histogram[eye].len() != 64 * 24
        {
            return Err(error());
        }
        if !first_frame
            && (!valid_means(&history.means[eye])
                || !valid(&history.normalized_histogram[eye], n * 24, 1.0))
        {
            return Err(error());
        }
    }
    // 先建好新状态再改调用方的缓冲。历史的增益/分类/相似度直接覆盖。
    let mut next = history.clone();
    next.gains = gains.clone();
    next.similarity.clone_from(&gray.similarity);
    for eye in 0..2 {
        if first_frame {
            next.means[eye].clone_from(&gray.means[eye]);
            next.normalized_histogram[eye].clone_from(&gray.normalized_histogram[eye]);
        } else {
            for i in 0..n {
                for bin in 0..24 {
                    let offset = i * 24 + bin;
                    let current = gray.normalized_histogram[eye][offset];
                    let slot = &mut next.normalized_histogram[eye][offset];
                    *slot = f64::from(*slot - current).mul_add(0.75, f64::from(current)) as f32;
                    // 这次更新在原生的 24 桶循环**里面**；不要把它合并成一步。
                    let current = gray.means[eye][i];
                    let mean = &mut next.means[eye][i];
                    *mean = f64::from(*mean - current).mul_add(0.8, f64::from(current)) as f32;
                }
            }
        }
    }
    *history = next;
    for eye in 0..2 {
        gray.normalized_histogram[eye].fill(0.0);
        summary.histogram[eye][..n * 24].fill(0);
    }
    Ok(())
}

/// [`smooth_spatial_gains`] 的结果。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CompensationSpatialGains {
    /// 平滑后的增益。
    pub gains: CompensationBlockGains,
    /// 平滑后的两路块均值。
    pub means: [Vec<f32>; 2],
}

/// 空间平滑，含端点的 Y/均值修复与单位色度。
///
/// 至少需要两个块——端点修复读取块 1 与 n-2。
///
/// # Errors
///
/// 输入长度或取值非法返回 [`ErrorCode::InvalidArgument`]。
#[expect(
    clippy::manual_midpoint,
    clippy::needless_range_loop,
    reason = "`(a + b) * 0.5` 的舍入与 C++ 逐位一致，`f32::midpoint` 不同；下标同时索引多个并行数组"
)]
pub fn smooth_spatial_gains(
    gains: &CompensationBlockGains,
    means: &[Vec<f32>; 2],
    blocks: &CompensationBlocks,
) -> Result<CompensationSpatialGains> {
    let _profile = ProfileScope::new("cpu.smoothSpatialGains");
    let error = || invalid("Invalid compensation spatial smoothing inputs");
    let n = gains.classes.len();
    if !(2..=64).contains(&n) || blocks.peak_groups.len() != n {
        return Err(error());
    }
    if !valid_planes(&gains.values, n) {
        return Err(error());
    }
    // 原生的无效块插值可能产生有符号的中间均值。
    if means
        .iter()
        .any(|v| v.len() != n || v.iter().any(|f| !f.is_finite()))
    {
        return Err(error());
    }
    if gains.classes.iter().any(|c| *c < 0 || *c > 4) {
        return Err(error());
    }
    let mut out = CompensationSpatialGains {
        gains: gains.clone(),
        means: means.clone(),
    };
    for eye in 0..2 {
        let mut forward = gains.values[eye * 3].clone();
        let mut reverse = forward.clone();
        let mut forward_mean = means[eye].clone();
        let mut reverse_mean = forward_mean.clone();
        let original = &means[eye];
        let step = |y: &mut [f32], m: &mut [f32], i: usize, neighbor: usize| {
            // 权重读原始均值，而被滤波的值是递归的。
            let ratio =
                original[i].min(original[neighbor]) / (original[i].max(original[neighbor]) + 1e-4);
            let same = blocks.peak_groups[i] == blocks.peak_groups[neighbor];
            let weight = (if same { 0.75f32 } else { 0.85 })
                * clamp(ratio.mul_add(0.2, (1.0 - ratio) * 0.9), 0.5, 1.0);
            y[i] = weight.mul_add(y[neighbor] - y[i], y[i]);
            m[i] = weight.mul_add(m[neighbor] - m[i], m[i]);
        };
        // 原生的正向扫描有 n+1 步，反向有 n+2 步，起点也不同。
        for raw in -1..n as i32 {
            let i = (raw + n as i32) as usize % n;
            step(&mut forward, &mut forward_mean, i, (i + n - 1) % n);
        }
        for raw in (n..=2 * n + 1).rev() {
            let i = raw % n;
            step(&mut reverse, &mut reverse_mean, i, (i + 1) % n);
        }
        let y = &mut out.gains.values[eye * 3];
        let m = &mut out.means[eye];
        for i in 0..n {
            y[i] = (forward[i] + reverse[i]) * 0.5;
            m[i] = (forward_mean[i] + reverse_mean[i]) * 0.5;
        }
        y[0] = y[1].mul_add(0.65, y[n - 2] * 0.35);
        y[n - 1] = y[1].mul_add(0.35, y[n - 2] * 0.65);
        m[0] = (m[1].mul_add(0.65, m[n - 2] * 0.35) + m[0]) * 0.5;
        m[n - 1] = (m[1].mul_add(0.35, m[n - 2] * 0.65) + m[n - 1]) * 0.5;
        for c in 1..3 {
            out.gains.values[eye * 3 + c][0] = 1.0;
            out.gains.values[eye * 3 + c][n - 1] = 1.0;
        }
    }
    Ok(out)
}

/// 逐列增益。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CompensationColumnGains {
    /// 四个 RGBA-float 缓冲：左、右、左副本、右副本。每列含 Y 增益、Cr 增益、Cb 增益、
    /// 灰度。副本供后续双向滤波使用。
    pub render: [Vec<f32>; 4],
    /// DSP 宽度的同一组缓冲。可选，不需要时为空。
    pub dsp: [Vec<f32>; 4],
}

/// 把块增益展开到列。
///
/// DSP 输出是可选的；render 与 DSP 使用不同的边缘块宽与灰度混合权重。坐标使用原生的
/// float 运算。
///
/// # Errors
///
/// 输入长度或取值非法返回 [`ErrorCode::InvalidArgument`]。
#[expect(
    clippy::needless_range_loop,
    reason = "下标同时索引多个并行数组，跟随 C++ 的循环结构"
)]
pub fn extend_gains(
    gains: &CompensationBlockGains,
    means: &[Vec<f32>; 2],
    blocks: &CompensationBlocks,
    column_gray: &[Vec<f32>; 2],
    render_width: usize,
    include_dsp: bool,
) -> Result<CompensationColumnGains> {
    let _profile = ProfileScope::new("cpu.extendGains");
    let error = || invalid("Invalid compensation column gain inputs");
    let n = gains.classes.len();
    let width = column_gray[0].len();
    if n == 0
        || n > 64
        || width == 0
        || width > 16384
        || render_width == 0
        || render_width > 16384
        || blocks.ends.len() != n
    {
        return Err(error());
    }
    if !valid_planes(&gains.values, n) {
        return Err(error());
    }
    // 原生的无效块插值可能产生有符号的中间均值。
    if means
        .iter()
        .any(|v| v.len() != n || v.iter().any(|f| !f.is_finite()))
    {
        return Err(error());
    }
    if column_gray
        .iter()
        .any(|v| v.len() != width || v.iter().any(|f| !f.is_finite() || *f < 0.0 || *f > 255.0))
    {
        return Err(error());
    }
    for i in 0..n {
        if gains.classes[i] < 0
            || gains.classes[i] > 4
            || blocks.ends[i] < 0
            || blocks.ends[i] > width as i32
            || (i != 0 && blocks.ends[i] < blocks.ends[i - 1])
        {
            return Err(error());
        }
    }
    let mut out = CompensationColumnGains::default();
    for v in &mut out.render {
        v.resize(render_width * 4, 0.0);
    }
    if include_dsp {
        for v in &mut out.dsp {
            v.resize(width * 4, 0.0);
        }
    }
    let scale = render_width as f32 / width as f32;
    let inverse = width as f32 / render_width as f32;
    let store = |buffers: &mut [Vec<f32>; 4],
                 x: usize,
                 block: usize,
                 eye: usize,
                 gray: f32,
                 weight: f32| {
        let mixed = weight.mul_add(gray / 255.0 - means[eye][block], means[eye][block]);
        for copy in 0..2 {
            let p = &mut buffers[eye + copy * 2][x * 4..x * 4 + 4];
            for c in 0..3 {
                p[c] = gains.values[eye * 3 + c][block];
            }
            p[3] = mixed;
        }
    };
    for block in 0..n {
        let begin = if block != 0 {
            (scale * blocks.ends[block - 1] as f32) as i32
        } else {
            0
        };
        let end = if block + 1 == n {
            render_width as i32
        } else {
            (scale * blocks.ends[block] as f32) as i32
        };
        let weight = if block < 2 || block + 2 >= n {
            0.1f32
        } else {
            0.75
        };
        for x in begin..end.min(render_width as i32) {
            let position = clamp(inverse.mul_add(x as f32 + 0.5, -0.5), 0.0, width as f32);
            let index = position.floor() as usize;
            let next = (index + 1) % width;
            let fraction = position - index as f32;
            for eye in 0..2 {
                let g = &column_gray[eye];
                let gray = (1.0 - fraction).mul_add(g[index], fraction * g[next]);
                store(&mut out.render, x as usize, block, eye, gray, weight);
            }
        }
        if include_dsp {
            let begin = if block != 0 {
                blocks.ends[block - 1]
            } else {
                0
            };
            let end = if block + 1 == n {
                width as i32
            } else {
                blocks.ends[block]
            };
            let weight = if block == 0 || block + 1 == n {
                0.1f32
            } else {
                0.6
            };
            for x in begin..end.min(width as i32) {
                for eye in 0..2 {
                    let gray = column_gray[eye][x as usize];
                    store(&mut out.dsp, x as usize, block, eye, gray, weight);
                }
            }
        }
    }
    Ok(out)
}

/// 列平滑的结果。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CompensationSmoothedColumns {
    /// 平滑后的交错列增益。
    pub columns: CompensationColumnGains,
    /// 渲染宽度的平面导出：左 Y/Cr/Cb，然后右 Y/Cr/Cb。`extent <= 1` 时这里导出单位
    /// 增益，且**不改变**交错的 `columns`。
    pub gains: [Vec<f32>; 6],
    /// 两路的逐列灰度。
    pub gray: [Vec<f32>; 2],
}

// One sweep uses the preceding filtered column, including at the panorama seam.
// Carry its channels in registers across the run.
pub(crate) fn smooth_column_run<const N: usize>(
    values: &mut [f32],
    begin: usize,
    end: usize,
    reverse: bool,
    weight: f32,
) {
    if begin >= end {
        return;
    }
    let width = values.len() / N;
    let neighbor = if reverse {
        end % width
    } else {
        (begin + width - 1) % width
    };
    let mut previous = [0.0; N];
    previous.copy_from_slice(&values[neighbor * N..(neighbor + 1) * N]);
    let region = &mut values[begin * N..end * N];
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("fma") {
        // SAFETY: the CPU and operating system support FMA.
        unsafe { smooth_run_fma(region, previous, reverse, weight) };
        return;
    }
    smooth_run(region, previous, reverse, weight);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "fma")]
unsafe fn smooth_run_fma<const N: usize>(
    region: &mut [f32],
    previous: [f32; N],
    reverse: bool,
    weight: f32,
) {
    smooth_run(region, previous, reverse, weight);
}

#[cfg_attr(target_arch = "x86_64", inline(always))]
fn smooth_run<const N: usize>(
    region: &mut [f32],
    mut previous: [f32; N],
    reverse: bool,
    weight: f32,
) {
    let update = |column: &mut [f32]| {
        for (sample, prior) in column.iter_mut().zip(&mut previous) {
            *sample = weight.mul_add(*prior - *sample, *sample);
            *prior = *sample;
        }
    };
    if reverse {
        region.rchunks_exact_mut(N).for_each(update);
    } else {
        region.chunks_exact_mut(N).for_each(update);
    }
}

/// 列平滑。平滑权重由各自的宽度导出。
///
/// # Errors
///
/// 输入长度或取值非法返回 [`ErrorCode::InvalidArgument`]。
#[expect(
    clippy::manual_midpoint,
    clippy::needless_range_loop,
    reason = "`(a + b) * 0.5` 的舍入与 C++ 逐位一致，`f32::midpoint` 不同；下标同时索引多个并行数组"
)]
pub fn smooth_column_gains(
    columns: &CompensationColumnGains,
    blocks: &CompensationBlocks,
    areas: &CompensationAreas,
    classes: &[i32],
    dsp_width: usize,
    extent: f32,
) -> Result<CompensationSmoothedColumns> {
    let _profile = ProfileScope::new("cpu.smoothColumnGains");
    let mut validate_profile = ProfileScope::new("cpu.smoothColumnGains.validate");
    let error = || invalid("Invalid compensation column smoothing inputs");
    let n = classes.len();
    let width = columns.render[0].len() / 4;
    if n == 0
        || n > 64
        || width == 0
        || width > 16384
        || dsp_width == 0
        || dsp_width > 16384
        || !extent.is_finite()
        || extent < 0.0
        || blocks.ends.len() != n
        || blocks.peak_groups.len() != n
        || areas.overlap_valid.len() != n
        || areas.coverage.len() != n
    {
        return Err(error());
    }
    let has_dsp = columns.dsp.iter().any(|v| !v.is_empty());
    for (buffers, size) in [
        (&columns.render, width * 4),
        (&columns.dsp, if has_dsp { dsp_width * 4 } else { 0 }),
    ] {
        if buffers
            .iter()
            .any(|v| v.len() != size || !valid_gain_columns(v))
        {
            return Err(error());
        }
    }
    for i in 0..n {
        if classes[i] < 0
            || classes[i] > 4
            || areas.overlap_valid[i] < 0
            || areas.overlap_valid[i] > 1
            || !areas.coverage[i].is_finite()
            || areas.coverage[i] < 0.0
            || areas.coverage[i] > 1.0
            || blocks.ends[i] < 0
            || blocks.ends[i] > dsp_width as i32
            || (i != 0 && blocks.ends[i] < blocks.ends[i - 1])
        {
            return Err(error());
        }
    }
    validate_profile.finish();
    let _filter_profile = ProfileScope::new("cpu.smoothColumnGains.filterAndCopy");
    let mut out = CompensationSmoothedColumns {
        columns: columns.clone(),
        ..CompensationSmoothedColumns::default()
    };
    let filter = |buffers: &mut [Vec<f32>; 4], output_width: usize, render: bool| {
        let scaled = output_width as f32 * 0.007_812_5;
        let same_weight = (-1.897_12_f32 / scaled.max(20.0)).exp();
        let different_weight = (-1.609_438_f32 / scaled.max(25.0)).exp();
        let scale = output_width as f32 / dsp_width as f32;
        let end = |b: usize| -> i32 {
            if b + 1 == n {
                output_width as i32
            } else if render {
                (scale * blocks.ends[b] as f32) as i32
            } else {
                blocks.ends[b]
            }
        };
        let mut sweep = |b: usize, reverse: bool| {
            let neighbor = if reverse {
                (b + 1) % n
            } else {
                (b + n - 1) % n
            };
            if areas.coverage[b] < 0.01 || areas.coverage[neighbor] < 0.01 {
                return;
            }
            let weight = if areas.overlap_valid[b] == areas.overlap_valid[neighbor]
                && classes[b] == classes[neighbor]
                && blocks.peak_groups[b] == blocks.peak_groups[neighbor]
            {
                same_weight
            } else {
                different_weight
            };
            let begin = if b != 0 { end(b - 1) } else { 0 };
            let finish = end(b);
            let eyes = if reverse {
                &mut buffers[2..]
            } else {
                &mut buffers[..2]
            };
            for values in eyes {
                smooth_column_run::<4>(
                    &mut values[..output_width * 4],
                    begin as usize,
                    finish as usize,
                    reverse,
                    weight,
                );
            }
        };
        for b in 0..n {
            sweep(b, false);
        }
        for b in (0..n).rev() {
            sweep(b, true);
        }
        let [first, second, first_copy, second_copy] = buffers;
        for (target, copy) in [(first, &*first_copy), (second, &*second_copy)] {
            for (value, other) in target[..output_width * 4].iter_mut().zip(copy) {
                *value = (*value + *other) * 0.5;
            }
        }
    };
    filter(&mut out.columns.render, width, true);
    if has_dsp {
        filter(&mut out.columns.dsp, dsp_width, false);
    }
    for v in &mut out.gains {
        v.resize(width, 0.0);
    }
    for v in &mut out.gray {
        v.resize(width, 0.0);
    }
    for eye in 0..2 {
        for x in 0..width {
            let p = &out.columns.render[eye][x * 4..x * 4 + 4];
            for c in 0..3 {
                out.gains[eye * 3 + c][x] = if extent > 1.0 { p[c] } else { 1.0 };
            }
            out.gray[eye][x] = p[3];
        }
    }
    Ok(out)
}

/// 完整后处理的结果。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CompensationPostprocessedGains {
    /// 空间平滑后的块增益。
    pub gains: CompensationBlockGains,
    /// 空间平滑后的两路块均值。
    pub means: [Vec<f32>; 2],
    /// 列平滑的结果。
    pub columns: CompensationSmoothedColumns,
}

/// 完整的后处理序列，**不含**历史刷新——后者由调用方在整帧成功后执行。
///
/// 输入不可变；更新后的均值随返回值给出。
///
/// # Errors
///
/// 任一步骤的输入非法返回 [`ErrorCode::InvalidArgument`]。
#[expect(
    clippy::too_many_arguments,
    reason = "逐项对应 C++ 的 postprocessGains 参数表"
)]
pub fn postprocess_gains(
    gains: &CompensationBlockGains,
    gray: &CompensationGrayStatistics,
    blocks: &CompensationBlocks,
    areas: &CompensationAreas,
    history: &CompensationHistory,
    column_gray: &[Vec<f32>; 2],
    render_width: usize,
    include_dsp: bool,
    extent: f32,
    temporal: &CompensationTemporalOptions,
) -> Result<CompensationPostprocessedGains> {
    let _profile = ProfileScope::new("cpu.postprocessGains");
    let interpolated = interpolate_invalid_gains(gains, gray, blocks, areas, column_gray[0].len())?;
    let filtered = remove_gain_outliers(&interpolated.gains, areas)?;
    let time = smooth_temporal_gains(
        &filtered,
        gray,
        areas,
        &history.gains,
        &history.normalized_histogram,
        temporal,
    )?;
    let spatial = smooth_spatial_gains(&time, &interpolated.means, blocks)?;
    let extended = extend_gains(
        &spatial.gains,
        &spatial.means,
        blocks,
        column_gray,
        render_width,
        include_dsp,
    )?;
    let columns = smooth_column_gains(
        &extended,
        blocks,
        areas,
        &spatial.gains.classes,
        column_gray[0].len(),
        extent,
    )?;
    Ok(CompensationPostprocessedGains {
        gains: spatial.gains,
        means: spatial.means,
        columns,
    })
}

/// 一帧补偿的完整求解结果。
///
/// 顺序固定：求解权重 → 求解增益 → 后处理 → 刷新历史。历史刷新在最后，且只在前三步全部
/// 成功之后——这与 Runtime 的四步状态提交是同一条原则：半帧成功不能污染下一帧。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CompensationSolvedFrame {
    /// 求解因子。
    pub factors: CompensationGainFactors,
    /// 后处理结果。
    pub output: CompensationPostprocessedGains,
    /// 刷新后的历史。
    pub history: CompensationHistory,
    /// 刷新后的灰度统计（均值换成后处理的结果，已用的直方图清零）。
    pub gray: CompensationGrayStatistics,
    /// 刷新后的直方图归约（已用的直方图清零）。
    pub summary: CompensationHistogramSummary,
}

#[cfg(test)]
mod sweep_tests {
    use super::smooth_column_run;

    #[test]
    fn filtered_columns_match_the_scalar_wrapping_recurrence_bit_for_bit() {
        for width in [1, 3, 17] {
            let seed: Vec<f32> = (0..4 * width)
                .map(|i| ((i * 17) % 29) as f32 / 19.0)
                .collect();
            for (begin, end) in [(0, width), (0, 1), (1, width), (width, width)] {
                for reverse in [false, true] {
                    let mut expected = seed.clone();
                    let weight = 0.913_147_6_f32;
                    for i in 0..end - begin {
                        let x = if reverse { end - 1 - i } else { begin + i };
                        let prior = if reverse {
                            (x + 1) % width
                        } else {
                            (x + width - 1) % width
                        };
                        for c in 0..4 {
                            let value = expected[4 * x + c];
                            expected[4 * x + c] =
                                weight.mul_add(expected[4 * prior + c] - value, value);
                        }
                    }
                    let mut actual = seed.clone();
                    smooth_column_run::<4>(&mut actual, begin, end, reverse, weight);
                    assert!(
                        actual
                            .iter()
                            .zip(expected)
                            .all(|(a, b)| a.to_bits() == b.to_bits())
                    );
                }
            }
        }
    }
}
