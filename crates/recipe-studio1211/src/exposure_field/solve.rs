// SPDX-License-Identifier: LicenseRef-Proprietary

//! 块统计聚合与 `Compensator::calcGains` 的逐块求解。

use pano_core::{ErrorCode, Result};

use super::common::{contract_error, cpp_clamp, cpp_max, cpp_min, fits_i32};
use super::{
    ExposureAnalyzedBlock, ExposureBlockGains, ExposureBlockStatistics, ExposureColumnStatistics,
    ExposureSolvedBlock,
};
use crate::exposure::{
    ChannelGainPair, GainBounds, SolveWeights, luminance_gain_bounds, solve_channel_gains,
};

/// 按累积、不含末端的块边界聚合四条逐列统计 lane，与 `calcGains` 建立正规方程前一致。
///
/// # Errors
///
/// 输入为空、块边界不递增或越界、末块边界不等于列数时返回
/// [`ErrorCode::InvalidArgument`]；列数超出 int32 返回 [`ErrorCode::OutOfBounds`]。
pub fn aggregate_exposure_block_statistics(
    columns: &[ExposureColumnStatistics],
    block_end_columns: &[i32],
) -> Result<Vec<ExposureBlockStatistics>> {
    if columns.is_empty() || block_end_columns.is_empty() {
        return Err(contract_error(
            ErrorCode::InvalidArgument,
            "exposure block aggregation needs columns and block ends",
        ));
    }
    if !fits_i32(columns.len()) {
        return Err(contract_error(
            ErrorCode::OutOfBounds,
            "exposure statistics width exceeds int32",
        ));
    }
    let mut output = Vec::with_capacity(block_end_columns.len());
    let mut begin = 0_i32;
    for &end in block_end_columns {
        if end <= begin || end < 0 || end as usize > columns.len() {
            return Err(contract_error(
                ErrorCode::InvalidArgument,
                "exposure block ends must be increasing and within the columns",
            ));
        }
        let mut block = ExposureBlockStatistics::default();
        let mut sum_y = [0.0_f32; 4];
        let mut sum_cr = [0.0_f32; 4];
        let mut sum_cb = [0.0_f32; 4];
        for column in &columns[begin as usize..end as usize] {
            for lane in 0..4 {
                block.sample_count[lane] += column.sample_count[lane] as f32;
                sum_y[lane] += column.sum_y[lane];
                sum_cr[lane] += column.sum_cr[lane];
                sum_cb[lane] += column.sum_cb[lane];
            }
        }
        for lane in 0..4 {
            if block.sample_count[lane] != 0.0 {
                block.mean_y[lane] = (sum_y[lane] * 100.0) / block.sample_count[lane];
                block.mean_cr[lane] = (sum_cr[lane] * 100.0) / block.sample_count[lane];
                block.mean_cb[lane] = (sum_cb[lane] * 100.0) / block.sample_count[lane];
            }
        }
        output.push(block);
        begin = end;
    }
    if begin as usize != columns.len() {
        return Err(contract_error(
            ErrorCode::InvalidArgument,
            "final exposure block end must equal the column count",
        ));
    }
    Ok(output)
}

/// `calcGains` 的初始逐块求解。
///
/// 正则化 Y/Cr/Cb 系统，随后应用自适应 CIE-L* 亮度边界和已观察的 [0.92,1.08] 色度边界。
/// 后续状态启发式和时空滤波另行处理。
#[must_use]
pub fn solve_initial_exposure_block_gains(
    statistics: &ExposureBlockStatistics,
    weights: &SolveWeights,
    normalized_upper_mean_gray: f32,
    normalized_lower_mean_gray: f32,
) -> ExposureBlockGains {
    let y = solve_channel_gains(
        &statistics.sample_count,
        statistics.mean_y[1],
        statistics.mean_y[2],
        &weights.y,
    );
    let cr = solve_channel_gains(
        &statistics.sample_count,
        statistics.mean_cr[1],
        statistics.mean_cr[2],
        &weights.cr,
    );
    let cb = solve_channel_gains(
        &statistics.sample_count,
        statistics.mean_cb[1],
        statistics.mean_cb[2],
        &weights.cb,
    );
    let upper_bounds = luminance_gain_bounds(normalized_upper_mean_gray);
    let lower_bounds = luminance_gain_bounds(normalized_lower_mean_gray);
    let mut output = ExposureBlockGains::default();
    output.upper.y_gain = cpp_min(cpp_max(y.upper, upper_bounds.minimum), upper_bounds.maximum);
    output.lower.y_gain = cpp_min(cpp_max(y.lower, lower_bounds.minimum), lower_bounds.maximum);
    output.upper.cr_gain = cpp_clamp(cr.upper, 0.92, 1.08);
    output.lower.cr_gain = cpp_clamp(cr.lower, 0.92, 1.08);
    output.upper.cb_gain = cpp_clamp(cb.upper, 0.92, 1.08);
    output.lower.cb_gain = cpp_clamp(cb.lower, 0.92, 1.08);
    output.upper.mean_gray = normalized_upper_mean_gray;
    output.lower.mean_gray = normalized_lower_mean_gray;
    output
}

const UNITY: f32 = 1.0;
const SYMMETRIC_EPSILON: f32 = 1e-5;
const MEAN_EPSILON: f32 = 1e-4;

fn set_unity(gains: &mut ExposureBlockGains) {
    gains.upper.y_gain = UNITY;
    gains.upper.cr_gain = UNITY;
    gains.upper.cb_gain = UNITY;
    gains.lower.y_gain = UNITY;
    gains.lower.cr_gain = UNITY;
    gains.lower.cb_gain = UNITY;
}

fn force_chroma_unity(gains: &mut ExposureBlockGains) {
    gains.upper.cr_gain = UNITY;
    gains.upper.cb_gain = UNITY;
    gains.lower.cr_gain = UNITY;
    gains.lower.cb_gain = UNITY;
}

fn clamp_pair(upper: &mut f32, lower: &mut f32, minimum: f32, maximum: f32) {
    *upper = cpp_clamp(*upper, minimum, maximum);
    *lower = cpp_clamp(*lower, minimum, maximum);
}

fn symmetric_targets(upper: f32, lower: f32, minimum: f32, maximum: f32) -> ChannelGainPair {
    let midpoint = (upper.min(lower) + upper.max(lower)).mul_add(0.5, SYMMETRIC_EPSILON);
    ChannelGainPair {
        upper: cpp_clamp(midpoint / (upper + SYMMETRIC_EPSILON), minimum, maximum),
        lower: cpp_clamp(midpoint / (lower + SYMMETRIC_EPSILON), minimum, maximum),
    }
}

fn mix(from: f32, to: f32, amount: f32) -> f32 {
    amount.mul_add(to - from, from)
}

/// 直方图形状与收尾夹取共用的场景量。
#[derive(Clone, Copy)]
struct Scene {
    peak: f32,
    spread: f32,
    cosine: f32,
}

fn finish_with_narrow_clamp(output: &mut ExposureSolvedBlock, scene: Scene) {
    if (scene.peak < 0.6 || scene.spread > 0.35) && scene.cosine < 0.7 {
        let gains = &mut output.gains;
        clamp_pair(
            &mut gains.upper.y_gain,
            &mut gains.lower.y_gain,
            0.97,
            1.025,
        );
        clamp_pair(
            &mut gains.upper.cr_gain,
            &mut gains.lower.cr_gain,
            0.985,
            1.015,
        );
        clamp_pair(
            &mut gains.upper.cb_gain,
            &mut gains.lower.cb_gain,
            0.985,
            1.015,
        );
    }
    if output.state == 4 {
        force_chroma_unity(&mut output.gains);
    }
}

/// 未饱和状态下从块统计取出的原始 0..1 均值（lane 0 与 lane 3）。
#[derive(Clone, Copy, Default)]
struct RawMeans {
    upper_y: f32,
    lower_y: f32,
    upper_cr: f32,
    lower_cr: f32,
    upper_cb: f32,
    lower_cb: f32,
}

/// `Compensator::calcGains` 单块有限输入的完整 CPU 翻译。
///
/// 包括直方图驱动对称化、状态专属启发式、场景拒绝和强重叠/内部增益夹取。状态 4 会混合
/// 前一帧增益场的 Y，因而该场是显式输入；默认值表示 Studio 以单位增益初始化的首帧。
#[must_use]
#[expect(
    clippy::manual_midpoint,
    reason = "C++ 写的是 (a + b) * 0.5；f32::midpoint 对极小值改走 a/2 + b/2，可能差一个最低位"
)]
pub fn solve_exposure_block_gains(
    statistics: &ExposureBlockStatistics,
    weights: &SolveWeights,
    analysis: &ExposureAnalyzedBlock,
    previous: &ExposureBlockGains,
) -> ExposureSolvedBlock {
    const STATISTICS_SCALE: f32 = 0.01;

    let mut output = ExposureSolvedBlock {
        gains: *previous,
        state: analysis.state,
    };
    output.gains.upper.mean_gray = analysis.mean_upper;
    output.gains.lower.mean_gray = analysis.mean_lower;

    if output.state == 0 {
        set_unity(&mut output.gains);
        return output;
    }

    let saturated_state = output.state == 4;
    let mut upper_y_bounds = GainBounds {
        minimum: 0.94,
        maximum: 1.05,
    };
    let mut lower_y_bounds = upper_y_bounds;
    let mut raw = RawMeans::default();

    if !saturated_state {
        output.gains = solve_initial_exposure_block_gains(
            statistics,
            weights,
            analysis.mean_upper,
            analysis.mean_lower,
        );
        raw = RawMeans {
            upper_y: statistics.mean_y[0] * STATISTICS_SCALE,
            lower_y: statistics.mean_y[3] * STATISTICS_SCALE,
            upper_cr: statistics.mean_cr[0] * STATISTICS_SCALE,
            lower_cr: statistics.mean_cr[3] * STATISTICS_SCALE,
            upper_cb: statistics.mean_cb[0] * STATISTICS_SCALE,
            lower_cb: statistics.mean_cb[3] * STATISTICS_SCALE,
        };
        upper_y_bounds = luminance_gain_bounds(analysis.mean_upper);
        lower_y_bounds = luminance_gain_bounds(analysis.mean_lower);

        if output.state <= 2 && analysis.histogram.cosine_similarity > 0.7 {
            let validity = cpp_clamp(1.0 - analysis.invalid_pair_fraction, 0.25, 1.0);
            let amount = (analysis.histogram.cosine_similarity * validity).min(0.75);
            // calcGains 对两个对称 Y 目标都使用上方视图的自适应边界，随后在亮度融合之后
            // 再分别应用各视图自身的边界。
            let y_target = symmetric_targets(
                raw.upper_y,
                raw.lower_y,
                upper_y_bounds.minimum,
                upper_y_bounds.maximum,
            );
            let cr_target = symmetric_targets(raw.upper_cr, raw.lower_cr, 0.965, 1.036);
            let cb_target = symmetric_targets(raw.upper_cb, raw.lower_cb, 0.965, 1.036);
            let gains = &mut output.gains;
            gains.upper.y_gain = mix(gains.upper.y_gain, y_target.upper, amount);
            gains.lower.y_gain = mix(gains.lower.y_gain, y_target.lower, amount);
            gains.upper.cr_gain = mix(gains.upper.cr_gain, cr_target.upper, amount);
            gains.lower.cr_gain = mix(gains.lower.cr_gain, cr_target.lower, amount);
            gains.upper.cb_gain = mix(gains.upper.cb_gain, cb_target.upper, amount);
            gains.lower.cb_gain = mix(gains.lower.cb_gain, cb_target.lower, amount);
        }
    }

    let mean_ratio =
        (analysis.mean_upper / analysis.mean_lower).max(analysis.mean_lower / analysis.mean_upper);
    let scene = Scene {
        peak: analysis.histogram.peak_mass,
        spread: analysis.histogram.spread_mass,
        cosine: analysis.histogram.cosine_similarity,
    };
    let use_histogram_heuristics =
        scene.peak > 0.9 || (scene.spread < 0.15 && scene.cosine > 0.7 && scene.peak > 0.85);

    if use_histogram_heuristics {
        let peak_amount = cpp_clamp((scene.peak - 0.8) / 0.2, 0.0, 1.0);
        let y_target;
        if saturated_state {
            let target_mean = analysis
                .mean_upper
                .min(analysis.mean_lower)
                .mul_add(0.6, analysis.mean_upper.max(analysis.mean_lower) * 0.4)
                + MEAN_EPSILON;
            y_target = ChannelGainPair {
                upper: cpp_clamp(
                    target_mean / (analysis.mean_upper + MEAN_EPSILON),
                    0.75,
                    1.5,
                ),
                lower: cpp_clamp(
                    target_mean / (analysis.mean_lower + MEAN_EPSILON),
                    0.75,
                    1.5,
                ),
            };
            force_chroma_unity(&mut output.gains);
        } else {
            let upper_lightness = raw.upper_y.cbrt().mul_add(116.0, -16.0);
            let lower_lightness = raw.lower_y.cbrt().mul_add(116.0, -16.0);
            let target_lightness = upper_lightness
                .min(lower_lightness)
                .mul_add(0.6, upper_lightness.max(lower_lightness) * 0.4);
            let target_root = (target_lightness + 16.0) / 116.0;
            let target_mean =
                cpp_clamp((target_root * target_root) * target_root, 0.0, 1.0) + MEAN_EPSILON;
            y_target = ChannelGainPair {
                upper: cpp_clamp(target_mean / (raw.upper_y + MEAN_EPSILON), 0.5, 2.0),
                lower: cpp_clamp(target_mean / (raw.lower_y + MEAN_EPSILON), 0.5, 2.0),
            };

            if output.state == 1 && scene.peak > 0.92 && scene.cosine > 0.8 && mean_ratio < 1.02 {
                let cr_target = symmetric_targets(raw.upper_cr, raw.lower_cr, 0.965, 1.036);
                let cb_target = symmetric_targets(raw.upper_cb, raw.lower_cb, 0.965, 1.036);
                output.gains.upper.cr_gain = cr_target.upper;
                output.gains.lower.cr_gain = cr_target.lower;
                output.gains.upper.cb_gain = cb_target.upper;
                output.gains.lower.cb_gain = cb_target.lower;
            }
        }

        let gains = &mut output.gains;
        gains.upper.y_gain = mix(gains.upper.y_gain, y_target.upper, peak_amount);
        gains.lower.y_gain = mix(gains.lower.y_gain, y_target.lower, peak_amount);
        gains.upper.y_gain = cpp_clamp(
            gains.upper.y_gain,
            upper_y_bounds.minimum,
            upper_y_bounds.maximum,
        );
        gains.lower.y_gain = cpp_clamp(
            gains.lower.y_gain,
            lower_y_bounds.minimum,
            lower_y_bounds.maximum,
        );
    }

    if mean_ratio > 1.5 {
        let attenuation = cpp_clamp((mean_ratio - 3.5) * -0.5, 0.0, 1.0).powf(1.5);
        let gains = &mut output.gains;
        for value in [
            &mut gains.upper.y_gain,
            &mut gains.lower.y_gain,
            &mut gains.upper.cr_gain,
            &mut gains.lower.cr_gain,
            &mut gains.upper.cb_gain,
            &mut gains.lower.cb_gain,
        ] {
            *value = attenuation.mul_add(*value - UNITY, UNITY);
        }
        output.state = if mean_ratio > 1.85 { 4 } else { 3 };
    }

    if analysis.strong_overlap != 0 {
        finish_with_narrow_clamp(&mut output, scene);
        return output;
    }

    {
        let gains = &mut output.gains;
        clamp_pair(&mut gains.upper.y_gain, &mut gains.lower.y_gain, 0.75, 1.2);
        clamp_pair(
            &mut gains.upper.cr_gain,
            &mut gains.lower.cr_gain,
            0.975,
            1.025,
        );
        clamp_pair(
            &mut gains.upper.cb_gain,
            &mut gains.lower.cb_gain,
            0.975,
            1.025,
        );
    }

    let nearly_unity_y = (output.gains.upper.y_gain - UNITY).abs() < 0.01
        || (output.gains.lower.y_gain - UNITY).abs() < 0.01;
    let preserve_nearly_uniform_scene = scene.peak > 0.999
        && scene.cosine > 0.85
        && analysis.invalid_pair_fraction < 0.01
        && analysis.mean_overlap_ratio < 0.7
        && nearly_unity_y;
    if preserve_nearly_uniform_scene {
        let gains = &mut output.gains;
        if (raw.upper_y - raw.lower_y).abs() < 0.02
            && (raw.upper_y.min(raw.lower_y) + raw.upper_y.max(raw.lower_y)) * 0.5 > 0.5
        {
            gains.upper.y_gain = gains.upper.y_gain.mul_add(0.35, 0.65);
            gains.lower.y_gain = gains.lower.y_gain.mul_add(0.35, 0.65);
        }
        if (raw.upper_cr - raw.lower_cr).abs() < 0.015
            && (raw.upper_cr.min(raw.lower_cr) + raw.upper_cr.max(raw.lower_cr)) * 0.5 > 0.3
        {
            gains.upper.cr_gain = gains.upper.cr_gain.mul_add(0.35, 0.65);
            gains.lower.cr_gain = gains.lower.cr_gain.mul_add(0.35, 0.65);
        }
        if (raw.upper_cb - raw.lower_cb).abs() < 0.015
            && (raw.upper_cb.min(raw.lower_cb) + raw.upper_cb.max(raw.lower_cb)) * 0.5 > 0.6
        {
            gains.upper.cb_gain = gains.upper.cb_gain.mul_add(0.35, 0.65);
            gains.lower.cb_gain = gains.lower.cb_gain.mul_add(0.35, 0.65);
        }
        finish_with_narrow_clamp(&mut output, scene);
        return output;
    }

    if scene.peak < 0.7
        && scene.spread > 0.25
        && ((output.gains.upper.y_gain - UNITY).abs() > 0.01
            || (output.gains.lower.y_gain - UNITY).abs() > 0.01)
    {
        set_unity(&mut output.gains);
        output.state = 0;
    }
    if output.state == 3 || output.state == 4 {
        force_chroma_unity(&mut output.gains);
    }
    finish_with_narrow_clamp(&mut output, scene);
    output
}
