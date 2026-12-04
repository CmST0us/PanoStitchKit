// SPDX-License-Identifier: LicenseRef-Proprietary

//! 补偿增益求解。
//!
//! 这是光度补偿最核心也最密集的一段：它把逐块的灰度/颜色统计变成每个块每个通道的
//! 增益。分支多、阈值多，每一个都来自参考实现，不是可调参数。
//!
//! 两处特别容易在"整理"中被改掉、但会改变成片的地方：
//!
//! - 亮度边界 `bounds` 在块之间**存活**，class 4 会跳过重算；
//! - 均值修正分支对两只眼的 Y 目标都使用**左眼**的边界。
//!
//! 这两条都保留原样。C++ 在函数级关闭了浮点收缩，这里逐位一致：显式的 `fma` 写成
//! `mul_add`，`std::clamp` / `std::min` 用跟随 C++ 语义的辅助函数，float 与 double 的
//! 比较边界逐字保留。

#[cfg(target_arch = "nvptx64")]
use crate::device_prelude::*;
use pano_core::profile::ProfileScope;
use pano_core::{Error, ErrorCode, Result, domain};

use crate::compensation_validation::{clamp, cpp_min};

/// 块划分。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CompensationBlocks {
    /// 每块的结束列（不含）。
    pub ends: Vec<i32>,
    /// 每块的中心列。
    pub centers: Vec<i32>,
    /// 每块所属的峰组。
    pub peak_groups: Vec<i32>,
    /// 每列所属的块号。
    pub column_blocks: Vec<i32>,
}

/// 块的区域评估。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CompensationAreas {
    /// 重叠是否有效（0/1）。
    pub overlap_valid: Vec<i32>,
    /// 是否可用（0/1）。
    pub usable: Vec<i32>,
    /// 初始标志。刷新缓冲后同时携带上一帧的分类（0..4）。
    pub initial_flags: Vec<i32>,
    /// 不一致比例。
    pub mismatch: Vec<f32>,
    /// 覆盖比例。
    pub coverage: Vec<f32>,
}

/// 灰度统计。
#[derive(Clone, Debug, PartialEq)]
pub struct CompensationGrayStatistics {
    /// 左/右的块均值。
    pub means: [Vec<f32>; 2],
    /// 左/右的归一化直方图，每块 24 bin。
    pub normalized_histogram: [Vec<f32>; 2],
    /// 两路直方图的相似度。
    pub similarity: Vec<f32>,
    /// 峰值质量。
    pub peak_mass: Vec<f32>,
    /// 离散度。
    pub spread: Vec<f32>,
    /// 块分类。
    pub classes: Vec<i32>,
    /// 参考实现的 64 块缓冲：边界、相似度、峰值质量、两个均值、分类。分类从
    /// `metadata[384 + i]` 读取，与参考的 adjustGainFactors 一致。
    pub metadata: [u32; 448],
}

impl Default for CompensationGrayStatistics {
    fn default() -> Self {
        Self {
            means: Default::default(),
            normalized_histogram: Default::default(),
            similarity: Vec::new(),
            peak_mass: Vec::new(),
            spread: Vec::new(),
            classes: Vec::new(),
            metadata: [0; 448],
        }
    }
}

/// 哪些块的统计可以信任。
///
/// 判据读的是灰度统计的 64 块缓冲：相似度、峰值质量、两个均值之差，外加块分类不能是
/// 4（被判为不可用）。这是**分析**，不是像素工作——所以它在配方里，而颜色统计的像素核
/// 在 host provider 里。
///
/// 只检查确实被某一列引用到的块。全部 64 个都查会拒绝一些参考实现接受的输入：没有列
/// 指向的块，它的 metadata 从来没被读过。
///
/// # Errors
///
/// 列所属的块号越界返回 [`ErrorCode::OutOfBounds`]；块分类超出 0..4 或块统计不是有限
/// 的非负值返回 [`ErrorCode::InvalidFormat`]。
pub fn trusted_color_blocks(
    gray: &CompensationGrayStatistics,
    blocks: &CompensationBlocks,
) -> Result<[bool; 64]> {
    let _profile = ProfileScope::new("cpu.trustedColorBlocks");
    let mut trusted = [false; 64];
    let mut checked = [false; 64];
    for &block in &blocks.column_blocks {
        if !(0..64).contains(&block) {
            return Err(Error::new(
                domain::RUNTIME,
                ErrorCode::OutOfBounds,
                "列所属的块号越界",
            ));
        }
        let block = block as usize;
        if checked[block] {
            continue;
        }
        trusted[block] = trusted_color_block(gray, block)?;
        checked[block] = true;
    }
    Ok(trusted)
}

pub(crate) fn trusted_color_block(gray: &CompensationGrayStatistics, block: usize) -> Result<bool> {
    // metadata 是 uint32 缓冲，前 384 项按平面存 float 位型，之后是分类。
    let plane =
        |index: usize, block: usize| f32::from_bits(gray.metadata[128 + index * 64 + block]);

    if gray.metadata[384 + block] > 4 {
        return Err(Error::new(
            domain::RUNTIME,
            ErrorCode::InvalidFormat,
            "块分类超出 0..4",
        ));
    }
    for index in 0..4 {
        let value = plane(index, block);
        if !value.is_finite() || value < 0.0 {
            return Err(Error::new(
                domain::RUNTIME,
                ErrorCode::InvalidFormat,
                "块统计不是有限的非负值",
            ));
        }
    }
    Ok(plane(1, block) >= 0.99
        && plane(0, block) >= 0.75
        && (plane(2, block) - plane(3, block)).abs() < 0.3
        && gray.metadata[384 + block] != 4)
}

/// 颜色统计。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CompensationColorStatistics {
    /// `width * 4` 个平面：左全部、左内部、右内部、右全部。
    pub counts: Vec<i32>,
    /// Y 和。
    pub y: Vec<f32>,
    /// Cr 和。
    pub cr: Vec<f32>,
    /// Cb 和。
    pub cb: Vec<f32>,
}

/// calcGains 消费的参数对，按 Y/Cr/Cb 顺序。它们是求解器的因子，不是最终的逐列图像
/// 增益。
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CompensationGainFactorChannel {
    /// 基线对。
    pub baseline: [f32; 2],
    /// 峰值对。
    pub peak: [f32; 2],
    /// 离散对。
    pub spread: [f32; 2],
}

/// 求解因子的参数。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CompensationGainFactorOptions {
    /// Y/Cr/Cb 三个通道的参数对。
    pub channels: [CompensationGainFactorChannel; 3],
    /// 峰值质量阈值。
    pub peak_threshold: f32,
    /// 离散度阈值。
    pub spread_threshold: f32,
}

impl Default for CompensationGainFactorOptions {
    fn default() -> Self {
        Self {
            channels: [
                CompensationGainFactorChannel {
                    baseline: [0.1, 120.0],
                    peak: [12.5, 80.0],
                    spread: [0.01, 150.0],
                },
                CompensationGainFactorChannel {
                    baseline: [0.1, 120.0],
                    peak: [1.2, 100.0],
                    spread: [0.1, 130.0],
                },
                CompensationGainFactorChannel {
                    baseline: [0.1, 120.0],
                    peak: [1.5, 100.0],
                    spread: [0.1, 130.0],
                },
            ],
            peak_threshold: 0.6,
            spread_threshold: 0.35,
        }
    }
}

/// 求解因子。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CompensationGainFactors {
    /// Y 对、Cr 对、Cb 对；每个向量每块一个值。
    pub values: [Vec<f32>; 6],
    /// 块分类。
    pub classes: Vec<i32>,
}

fn invalid_factor_inputs() -> Error {
    Error::new(
        domain::CONTRACTS,
        ErrorCode::InvalidArgument,
        "Invalid compensation gain factor inputs",
    )
}

/// 从灰度统计与区域评估得到求解因子。
///
/// # Errors
///
/// 输入长度、取值或参数非法返回 [`ErrorCode::InvalidArgument`]。
pub fn adjust_gain_factors(
    gray: &CompensationGrayStatistics,
    areas: &CompensationAreas,
    options: &CompensationGainFactorOptions,
) -> Result<CompensationGainFactors> {
    let _profile = ProfileScope::new("cpu.adjustGainFactors");
    let n = gray.similarity.len();
    if n == 0
        || n > 64
        || gray.peak_mass.len() != n
        || gray.spread.len() != n
        || areas.overlap_valid.len() != n
        || !options.peak_threshold.is_finite()
        || options.peak_threshold < 0.0
        || options.peak_threshold >= 1.0
        || !options.spread_threshold.is_finite()
        || options.spread_threshold <= 0.0
        || options.spread_threshold > 2.0
    {
        return Err(invalid_factor_inputs());
    }
    for c in &options.channels {
        for pair in [&c.baseline, &c.peak, &c.spread] {
            if pair.iter().any(|v| !v.is_finite() || v.abs() > 1e10) {
                return Err(invalid_factor_inputs());
            }
        }
    }
    for i in 0..n {
        if gray.metadata[384 + i] > 4 || !(0..=1).contains(&areas.overlap_valid[i]) {
            return Err(invalid_factor_inputs());
        }
        for v in [gray.similarity[i], gray.peak_mass[i], gray.spread[i]] {
            if !v.is_finite() || v < 0.0 || v > 2.0 {
                return Err(invalid_factor_inputs());
            }
        }
    }
    let mut out = CompensationGainFactors {
        values: std::array::from_fn(|_| vec![0.0; n]),
        classes: vec![0; n],
    };
    for i in 0..n {
        let classification = gray.metadata[384 + i] as i32;
        out.classes[i] = classification;
        let overlap = areas.overlap_valid[i] != 0;
        let delta_peak = gray.peak_mass[i] - options.peak_threshold;
        let spread = gray.spread[i];
        let spread_rejected = if overlap {
            f64::from(spread - options.spread_threshold) > 1e-5
        } else {
            f64::from(spread + -0.25) > 1e-5
        };
        if classification == 2 || f64::from(delta_peak) < 1e-5 || spread_rejected {
            for (channel, c) in options.channels.iter().enumerate() {
                for side in 0..2 {
                    out.values[channel * 2 + side][i] = c.baseline[side];
                }
            }
            continue;
        }
        let clamped_spread = clamp(spread, 0.0, options.spread_threshold);
        let similarity_scale = (gray.similarity[i] + -0.45) / 0.45;
        let similarity_weight = if similarity_scale < 0.0 {
            0.3
        } else {
            (1.0 - cpp_min(1.0, similarity_scale)) * 0.3
        };
        let peak_weight = clamp(delta_peak / (1.0 - options.peak_threshold), 0.0, 1.0);
        let mut spread_weight = (clamped_spread / options.spread_threshold)
            .powf(0.8)
            .mul_add(0.7, similarity_weight);
        if !overlap {
            spread_weight = clamp(spread_weight + 0.3, 0.0, 1.0);
        }
        let scale = if overlap { 1.0 } else { 0.8 };
        for (channel, c) in options.channels.iter().enumerate() {
            for side in 0..2 {
                let value = peak_weight.mul_add(c.peak[side] - c.baseline[side], c.baseline[side]);
                out.values[channel * 2 + side][i] =
                    spread_weight.mul_add(c.spread[side] - value, value) * scale;
            }
        }
    }
    Ok(out)
}

/// 增益求解的参数。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CompensationGainOptions {
    /// 峰值质量阈值。
    pub peak_threshold: f32,
    /// 离散度阈值。
    pub spread_threshold: f32,
    /// 重叠无效时 Y 的区间 {最小, 最大}；参考配置里最大值在前。
    pub invalid_y: [f32; 2],
    /// 弱有效时 Y 的区间。
    pub weak_valid_y: [f32; 2],
    /// 重叠无效时色度的区间。
    pub invalid_chroma: [f32; 2],
    /// 弱有效时色度的区间。
    pub weak_valid_chroma: [f32; 2],
}

impl Default for CompensationGainOptions {
    fn default() -> Self {
        Self {
            peak_threshold: 0.6,
            spread_threshold: 0.35,
            invalid_y: [0.75, 1.2],
            weak_valid_y: [0.97, 1.025],
            invalid_chroma: [0.975, 1.025],
            weak_valid_chroma: [0.985, 1.015],
        }
    }
}

/// 块增益。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CompensationBlockGains {
    /// 左 Y/Cr/Cb，然后右 Y/Cr/Cb。上一帧的值是显式输入状态。
    pub values: [Vec<f32>; 6],
    /// 块分类。
    pub classes: Vec<i32>,
}

fn invalid_solver_inputs() -> Error {
    Error::new(
        domain::CONTRACTS,
        ErrorCode::InvalidArgument,
        "Invalid compensation gain solver inputs",
    )
}

/// Y 增益按当前的亮度边界夹紧。`eye` 为 0 读左眼边界 `bounds[1]` / `bounds[3]`。
fn clamp_y(bounds: &[f32; 4], value: f32, eye: usize) -> f32 {
    if eye != 0 {
        clamp(value, bounds[0], bounds[2])
    } else {
        clamp(value, bounds[1], bounds[3])
    }
}

fn clamp_pair(g: &mut [f32; 6], c: usize, range: [f32; 2]) {
    g[c] = clamp(g[c], range[0], range[1]);
    g[c + 3] = clamp(g[c + 3], range[0], range[1]);
}

fn validate_gain_inputs(
    color: &CompensationColorStatistics,
    gray: &CompensationGrayStatistics,
    blocks: &CompensationBlocks,
    areas: &CompensationAreas,
    factors: &CompensationGainFactors,
    previous: &CompensationBlockGains,
    options: &CompensationGainOptions,
) -> Result<(usize, usize)> {
    let n = blocks.ends.len();
    let w = color.counts.len() / 4;
    if n == 0
        || n > 64
        || w == 0
        || w > 16384
        || color.counts.len() != w * 4
        || color.y.len() != w * 4
        || color.cr.len() != w * 4
        || color.cb.len() != w * 4
        || gray.means[0].len() != n
        || gray.means[1].len() != n
        || gray.similarity.len() != n
        || gray.peak_mass.len() != n
        || gray.spread.len() != n
        || areas.overlap_valid.len() != n
        || areas.mismatch.len() != n
        || areas.coverage.len() != n
        || factors.classes.len() != n
    {
        return Err(invalid_solver_inputs());
    }
    let mut begin = 0;
    for &end in &blocks.ends {
        if end < begin || end > w as i32 {
            return Err(invalid_solver_inputs());
        }
        begin = end;
    }
    if begin != w as i32 {
        return Err(invalid_solver_inputs());
    }
    for k in 0..6 {
        if previous.values[k].len() != n || factors.values[k].len() != n {
            return Err(invalid_solver_inputs());
        }
        if previous.values[k]
            .iter()
            .any(|&v| !v.is_finite() || v < 0.0 || v > 4.0)
        {
            return Err(invalid_solver_inputs());
        }
        if factors.values[k]
            .iter()
            .any(|&v| !v.is_finite() || v < 0.0 || v > 1e10)
        {
            return Err(invalid_solver_inputs());
        }
    }
    for r in [
        &options.invalid_y,
        &options.weak_valid_y,
        &options.invalid_chroma,
        &options.weak_valid_chroma,
    ] {
        if !r[0].is_finite() || !r[1].is_finite() || r[0] < 0.0 || r[0] > r[1] || r[1] > 4.0 {
            return Err(invalid_solver_inputs());
        }
    }
    if !options.peak_threshold.is_finite()
        || !options.spread_threshold.is_finite()
        || options.peak_threshold < 0.0
        || options.peak_threshold > 1.0
        || options.spread_threshold < 0.0
        || options.spread_threshold > 2.0
    {
        return Err(invalid_solver_inputs());
    }
    if color.counts.iter().any(|&v| !(0..=16384).contains(&v)) {
        return Err(invalid_solver_inputs());
    }
    for plane in [&color.y, &color.cr, &color.cb] {
        if plane
            .iter()
            .any(|&v| !v.is_finite() || v < 0.0 || v > 16384.0)
        {
            return Err(invalid_solver_inputs());
        }
    }
    for i in 0..n {
        if !(0..=4).contains(&factors.classes[i]) || !(0..=1).contains(&areas.overlap_valid[i]) {
            return Err(invalid_solver_inputs());
        }
        for v in [
            gray.means[0][i],
            gray.means[1][i],
            gray.peak_mass[i],
            gray.spread[i],
            gray.similarity[i],
            areas.mismatch[i],
            areas.coverage[i],
        ] {
            if !v.is_finite() || v < 0.0 || v > 2.0 {
                return Err(invalid_solver_inputs());
            }
        }
    }
    Ok((n, w))
}

/// 由颜色统计、灰度统计与求解因子解出逐块增益。
///
/// # Errors
///
/// 输入长度、取值或参数非法返回 [`ErrorCode::InvalidArgument`]。
#[expect(
    clippy::manual_midpoint,
    reason = "`(a + b) * 0.5` 的舍入与 C++ 逐位一致，`f32::midpoint` 不同"
)]
pub fn calculate_gains(
    color: &CompensationColorStatistics,
    gray: &CompensationGrayStatistics,
    blocks: &CompensationBlocks,
    areas: &CompensationAreas,
    factors: &CompensationGainFactors,
    previous: &CompensationBlockGains,
    options: &CompensationGainOptions,
) -> Result<CompensationBlockGains> {
    let _profile = ProfileScope::new("cpu.calculateGains");
    let (n, w) = validate_gain_inputs(color, gray, blocks, areas, factors, previous, options)?;
    let mut out = previous.clone();
    out.classes.clone_from(&factors.classes);
    // 原生的 v17 在块之间存活；class 4 跳过这些边界的重算。
    let mut bounds: [f32; 4] = [0.94, 0.94, 1.05, 1.05];
    for i in 0..n {
        let classification = factors.classes[i];
        let mut g: [f32; 6] = std::array::from_fn(|k| out.values[k][i]);
        if classification == 0 {
            for v in &mut out.values {
                v[i] = 1.0;
            }
            continue;
        }
        let mut all = [[0.0f32; 2]; 3];
        if classification != 4 {
            let mut averages = [[0.0f32; 4]; 3];
            let mut counts = [0.0f32; 4];
            let mut sums = [[0.0f32; 4]; 3];
            let first = if i != 0 { blocks.ends[i - 1] } else { 0 };
            for x in first..blocks.ends[i] {
                for plane in 0..4 {
                    let ix = x as usize + plane * w;
                    counts[plane] += color.counts[ix] as f32;
                    sums[0][plane] += color.y[ix];
                    sums[1][plane] += color.cr[ix];
                    sums[2][plane] += color.cb[ix];
                }
            }
            for c in 0..3 {
                for plane in 0..4 {
                    averages[c][plane] = if counts[plane] == 0.0 {
                        0.0
                    } else {
                        (sums[c][plane] * 100.0) / counts[plane]
                    };
                }
            }
            for eye in 0..2 {
                let mean = clamp(gray.means[eye][i], 0.01, 1.0);
                let light = mean.cbrt().mul_add(116.0, -16.0);
                let distance = 0.1f32.mul_add(1.0 - light / 100.0, 0.05) * light;
                let mut low = light - distance;
                let mut high = light + distance;
                low = if low < 0.0 {
                    0.137_931_03
                } else {
                    (low + 16.0) / 116.0
                };
                high = if high > 100.0 {
                    1.0
                } else {
                    (high + 16.0) / 116.0
                };
                low = low * (low * low);
                high = high * (high * high);
                let (low_slot, high_slot) = if eye != 0 { (0, 2) } else { (1, 3) };
                bounds[low_slot] = clamp(clamp(low, 0.0, 100.0) / (mean + 1e-4), 0.5, 1.0);
                bounds[high_slot] = clamp(clamp(high, 0.0, 100.0) / (mean + 1e-4), 1.0, 2.0);
            }
            for c in 0..3 {
                let a = factors.values[c * 2][i];
                let b = factors.values[c * 2 + 1][i];
                let ml = averages[c][1];
                let mr = averages[c][2];
                let bl = b.mul_add(counts[1], b.mul_add(counts[0], 0.0));
                let br0 = b.mul_add(counts[2], 0.0);
                let twice = a + a;
                let tl = (twice * counts[1]) * ml;
                let tr = (twice * counts[2]) * mr;
                let dl = tl.mul_add(ml, bl);
                let dr = b.mul_add(counts[3], tr.mul_add(mr, br0));
                let lr = (-tl).mul_add(mr, 0.0);
                let rl = (-tr).mul_add(ml, 0.0);
                let determinant = dl.mul_add(dr, -(rl * lr));
                if determinant == 0.0 {
                    g[c] = 1.0;
                    g[c + 3] = 1.0;
                } else {
                    let br = b.mul_add(counts[3], br0);
                    let left = dr.mul_add(bl, -(br * lr)) / determinant;
                    let right = (-rl).mul_add(bl, br * dl) / determinant;
                    g[c] = if c != 0 {
                        clamp(left, 0.92, 1.08)
                    } else {
                        clamp_y(&bounds, left, 0)
                    };
                    g[c + 3] = if c != 0 {
                        clamp(right, 0.92, 1.08)
                    } else {
                        clamp_y(&bounds, right, 1)
                    };
                }
                all[c][0] = averages[c][0] / 100.0;
                all[c][1] = averages[c][3] / 100.0;
            }
            if classification <= 2 && gray.similarity[i] > 0.7 {
                let weight =
                    (gray.similarity[i] * clamp(1.0 - areas.mismatch[i], 0.25, 1.0)).min(0.75);
                for c in 0..3 {
                    let average = (all[c][0] + all[c][1]) * 0.5 + 1e-5;
                    for eye in 0..2 {
                        let mut target = average / (all[c][eye] + 1e-5);
                        // 原生的均值修正分支对两只眼的 Y 目标都用左眼边界。
                        target = if c != 0 {
                            clamp(target, 0.965, 1.036)
                        } else {
                            clamp_y(&bounds, target, 0)
                        };
                        let value = &mut g[c + eye * 3];
                        *value = weight.mul_add(target - *value, *value);
                    }
                }
            }
        }
        let peak = gray.peak_mass[i];
        let spread = gray.spread[i];
        let similarity = gray.similarity[i];
        let ml = gray.means[0][i];
        let mr = gray.means[1][i];
        let ratio = (ml / mr).max(mr / ml);
        if peak > 0.9 || (spread < 0.15 && similarity > 0.7 && peak > 0.85) {
            let weight = clamp((peak + -0.8) / 0.199_999_99, 0.0, 1.0);
            let mut targets = [0.0f32; 2];
            if classification == 4 {
                let value = ml.min(mr).mul_add(0.6, ml.max(mr) * 0.4) + 1e-4;
                targets[0] = clamp(value / (ml + 1e-4), 0.75, 1.5);
                targets[1] = clamp(value / (mr + 1e-4), 0.75, 1.5);
                g[1] = 1.0;
                g[2] = 1.0;
                g[4] = 1.0;
                g[5] = 1.0;
            } else {
                let ll = all[0][0].cbrt().mul_add(116.0, -16.0);
                let lr = all[0][1].cbrt().mul_add(116.0, -16.0);
                let mut value = ll.min(lr).mul_add(0.6, ll.max(lr) * 0.4);
                value = (value + 16.0) / 116.0;
                value = value * (value * value);
                value = clamp(value, 0.0, 100.0) + 1e-4;
                for eye in 0..2 {
                    targets[eye] = clamp(value / (all[0][eye] + 1e-4), 0.5, 2.0);
                }
                if classification == 1 && peak > 0.92 && similarity > 0.8 && ratio < 1.02 {
                    for c in 1..3 {
                        let average =
                            (all[c][0].min(all[c][1]) + all[c][0].max(all[c][1])) * 0.5 + 1e-5;
                        for eye in 0..2 {
                            g[c + eye * 3] = clamp(average / (all[c][eye] + 1e-5), 0.965, 1.036);
                        }
                    }
                }
            }
            for eye in 0..2 {
                g[eye * 3] = clamp_y(
                    &bounds,
                    weight.mul_add(targets[eye] - g[eye * 3], g[eye * 3]),
                    eye,
                );
            }
        }
        if ratio > 1.5 {
            let base = (ratio + -3.5) * -0.5;
            let mut weight = cpp_min(1.0, base).powf(1.5);
            if base < 0.0 {
                weight = 0.0;
            }
            for value in &mut g {
                *value = weight.mul_add(*value + -1.0, 1.0);
            }
            out.classes[i] = if ratio > 1.85 { 4 } else { 3 };
        }
        if areas.overlap_valid[i] == 0 {
            clamp_pair(&mut g, 0, options.invalid_y);
            clamp_pair(&mut g, 1, options.invalid_chroma);
            clamp_pair(&mut g, 2, options.invalid_chroma);
            if peak > 0.999
                && similarity > 0.85
                && areas.mismatch[i] < 0.01
                && areas.coverage[i] < 0.7
                && ((g[0] + -1.0).abs() < 0.01 || (g[3] + -1.0).abs() < 0.01)
            {
                let min_y = all[0][0].min(all[0][1]);
                let max_y = all[0][0].max(all[0][1]);
                if max_y - min_y < 0.02 && (min_y + max_y) * 0.5 > 0.5 {
                    for eye in 0..2 {
                        g[eye * 3] = g[eye * 3].mul_add(0.35, 0.65);
                    }
                }
                for c in 1..3 {
                    let low = all[c][0].min(all[c][1]);
                    let high = all[c][0].max(all[c][1]);
                    let threshold = if c == 1 { 0.3 } else { 0.6 };
                    if (low + high) * 0.5 > threshold && high - low < 0.015 {
                        for eye in 0..2 {
                            g[c + eye * 3] = g[c + eye * 3].mul_add(0.35, 0.65);
                        }
                    }
                }
            } else if peak < 0.7
                && spread > 0.25
                && (f64::from((g[0] + -1.0).abs()) > 0.01 || f64::from((g[3] + -1.0).abs()) > 0.01)
            {
                g = [1.0; 6];
                out.classes[i] = 0;
            } else if out.classes[i] == 3 || out.classes[i] == 4 {
                g[1] = 1.0;
                g[2] = 1.0;
                g[4] = 1.0;
                g[5] = 1.0;
            }
        }
        // 原生的重叠无效处理在这里汇合，然后才是最后这条约束。
        if (peak < options.peak_threshold || spread > options.spread_threshold)
            && f64::from(similarity) < 0.7
        {
            clamp_pair(&mut g, 0, options.weak_valid_y);
            clamp_pair(&mut g, 1, options.weak_valid_chroma);
            clamp_pair(&mut g, 2, options.weak_valid_chroma);
        }
        if out.classes[i] == 4 {
            g[1] = 1.0;
            g[2] = 1.0;
            g[4] = 1.0;
            g[5] = 1.0;
        }
        for (k, &value) in g.iter().enumerate() {
            out.values[k][i] = value;
        }
    }
    Ok(out)
}
