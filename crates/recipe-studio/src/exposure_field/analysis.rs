// SPDX-License-Identifier: LicenseRef-Proprietary

//! 块分析：`statHistInfo`、`searchBoundary`、`updateIdxEndBuf`/`searchValidArea` 与
//! `statGrayInfo` 的 CPU 翻译。

use pano_core::{ErrorCode, Result};

use super::common::{
    FLOAT_EPSILON, clamp01, contract_error, cpp_clamp, cpp_clamp_i32, cpp_max, cpp_min, fits_i32,
};
use super::{
    ExposureAnalyzedBlock, ExposureBlockAnalysis, ExposureBlockAnalysisOptions,
    ExposureBlockLayout, ExposureHistogramAnalysis, ExposureHistogramPrepass,
};

const COMPARISON_EPSILON: f64 = 1.000_000_297_067_691_3e-5;

#[derive(Clone, Copy, Default)]
struct HistogramShape {
    peak_mass: f32,
    spread_mass: f32,
    peak_bin: i32,
}

fn analyze_histogram_shape(histogram: &[f32; 24]) -> HistogramShape {
    let mut output = HistogramShape::default();
    // Studio 只考虑完整的三 bin 窗口，因此报告的中心始终落在 [1, 22]；即使数值集中在
    // 任一端点 bin，也遵循该范围。
    for first in 0..22_usize {
        let mass = (histogram[first] + histogram[first + 1]) + histogram[first + 2];
        if f64::from(mass - output.peak_mass) > COMPARISON_EPSILON {
            output.peak_mass = mass;
            output.peak_bin = first as i32 + 1;
        }
    }

    for (bin, &value) in histogram.iter().enumerate() {
        let bin = bin as i32;
        let mut weight;
        let half_weight_bin;
        if bin < output.peak_bin - 1 {
            let distance = (output.peak_bin - 1 - bin) as f32;
            let normalized = (distance - 2.0) / 23.0;
            weight = if normalized < 0.0 {
                1.0
            } else {
                cpp_min(normalized, 1.0) + 1.0
            };
            half_weight_bin = output.peak_bin - 2;
        } else if bin > output.peak_bin + 1 {
            let distance = (bin - output.peak_bin) as f32;
            let normalized = (distance - 3.0) / 23.0;
            weight = if normalized < 0.0 {
                1.0
            } else {
                cpp_min(normalized, 1.0) + 1.0
            };
            half_weight_bin = output.peak_bin + 2;
        } else {
            continue;
        }
        if bin == half_weight_bin {
            weight = 0.5;
        }
        output.spread_mass = weight.mul_add(value, output.spread_mass);
    }
    output
}

#[expect(
    clippy::manual_midpoint,
    reason = "C++ 写的是 (a + b) * 0.5；f32::midpoint 对极小值改走 a/2 + b/2，可能差一个最低位"
)]
fn filter_dji_exposure_curve(source: &[f32], alpha: f32) -> Vec<f32> {
    if source.is_empty() {
        return Vec::new();
    }
    let mut forward = source.to_vec();
    let mut reverse: Vec<f32> = source.iter().rev().copied().collect();
    let filter_cyclic_forward = |curve: &mut [f32]| {
        let length = curve.len();
        for index in 0..length {
            let previous = if index == 0 { length - 1 } else { index - 1 };
            curve[index] = alpha.mul_add(curve[previous] - curve[index], curve[index]);
        }
    };
    filter_cyclic_forward(&mut forward);
    filter_cyclic_forward(&mut reverse);
    for (value, &reversed) in forward.iter_mut().zip(reverse.iter().rev()) {
        *value = (*value + reversed) * 0.5;
    }
    forward
}

fn find_dji_exposure_boundaries(
    curve: &[f32],
    difference_threshold: f32,
    suppression_radius: i32,
) -> Vec<i32> {
    struct Candidate {
        column: i32,
        strength: f32,
    }
    let mut candidates: Vec<Candidate> = curve
        .windows(2)
        .enumerate()
        .filter_map(|(column, pair)| {
            let strength = (pair[1] - pair[0]).abs();
            (strength > difference_threshold).then_some(Candidate {
                column: column as i32,
                strength,
            })
        })
        .collect();
    // 强度降序、列号升序。强度都通过了 `>` 比较，不会是 NaN，因此这是全序。
    candidates.sort_by(|left, right| {
        right
            .strength
            .total_cmp(&left.strength)
            .then(left.column.cmp(&right.column))
    });

    let mut suppressed = vec![false; curve.len()];
    let mut output = Vec::with_capacity(candidates.len() / 2);
    let last = curve.len() as i32 - 1;
    for candidate in &candidates {
        if suppressed[candidate.column as usize] {
            continue;
        }
        output.push(candidate.column);
        let begin = candidate.column.saturating_sub(suppression_radius).max(0);
        let end = candidate
            .column
            .saturating_add(suppression_radius)
            .min(last);
        for column in begin..=end {
            suppressed[column as usize] = true;
        }
    }
    output.sort_unstable();
    output
}

/// 匹配 clang 为有符号除以二生成的"加符号位后算术右移"序列，即向零截断。
fn signed_half(value: i32) -> i32 {
    value / 2
}

fn build_exposure_block_layout(
    width: i32,
    block_count: i32,
    boundaries: &[i32],
) -> ExposureBlockLayout {
    let nominal = width / block_count;
    let count = block_count as usize;
    let mut output = ExposureBlockLayout {
        nominal_block_width: nominal,
        block_end_columns: vec![0; count],
        block_center_columns: vec![0; count],
        boundary_segment: vec![0; count],
        column_to_block: vec![0; width as usize],
    };
    for block in 0..block_count {
        let index = block as usize;
        output.block_end_columns[index] = if block + 1 == block_count {
            width
        } else {
            (block + 1) * nominal
        };
        output.block_center_columns[index] = block * nominal + signed_half(nominal);
    }

    if !boundaries.is_empty() {
        let mut candidates = output.block_end_columns.clone();
        let mut distances = vec![i32::MAX; count];
        let half_width = signed_half(nominal);
        for &boundary in boundaries {
            let slot = (boundary - half_width) / nominal;
            if slot < 0 || slot >= block_count {
                continue;
            }
            let index = slot as usize;
            let distance = (boundary - output.block_end_columns[index]).abs();
            if distance < distances[index] {
                distances[index] = distance;
                candidates[index] = boundary;
            }
        }

        for block in 0..block_count - 1 {
            let index = block as usize;
            let minimum = block * nominal + half_width;
            let maximum = (block + 2) * nominal - half_width;
            output.block_end_columns[index] = cpp_clamp_i32(candidates[index], minimum, maximum);
            let previous_block = ((block + block_count - 1) % block_count) as usize;
            let previous_end = output.block_end_columns[previous_block] % width;
            output.block_center_columns[index] =
                signed_half(previous_end + output.block_end_columns[index]);
        }

        let mut block = 0_i32;
        let last_boundary = boundaries.len() - 1;
        for (boundary_index, &boundary) in boundaries.iter().enumerate() {
            if block >= block_count {
                continue;
            }
            while block < block_count {
                let segment = if boundary_index == last_boundary {
                    output.boundary_segment[0]
                } else {
                    boundary_index as i32
                };
                let index = block as usize;
                output.boundary_segment[index] = segment;
                block += 1;
                if output.block_end_columns[index] >= boundary {
                    break;
                }
            }
        }
    }

    let mut begin = 0_i32;
    for block in 0..block_count {
        let end = output.block_end_columns[block as usize];
        if begin < end {
            for slot in output
                .column_to_block
                .iter_mut()
                .take(end as usize)
                .skip(begin as usize)
            {
                *slot = block;
            }
        }
        begin = end;
    }
    output
}

fn exposure_block_curve_means(curve: &[f32], layout: &ExposureBlockLayout) -> Vec<f32> {
    let width = curve.len() as i32;
    let block_count = layout.block_end_columns.len() as i32;
    let extension = layout.nominal_block_width / 3;
    let mut output = vec![0.0_f32; block_count as usize];
    for block in 0..block_count {
        let begin = if block == 0 {
            -extension
        } else {
            layout.block_end_columns[block as usize - 1]
        };
        let end = if block + 1 == block_count {
            width + extension
        } else {
            layout.block_end_columns[block as usize]
        };
        let mut sum = 0.0_f32;
        for column in begin..end {
            let mut wrapped = (column + width) % width;
            if wrapped < 0 {
                wrapped += width;
            }
            sum += curve[wrapped as usize];
        }
        let count = (end - begin) as f32;
        output[block as usize] = cpp_clamp(sum / count, 0.0, 255.0) / 255.0;
    }
    output
}

fn classify_dji_exposure_block(
    mut state: i32,
    edge_block: bool,
    block: &ExposureAnalyzedBlock,
) -> i32 {
    let peak = block.histogram.peak_mass;
    let spread = block.histogram.spread_mass;
    let cosine = block.histogram.cosine_similarity;
    let invalid = block.invalid_pair_fraction;
    let overlap = block.mean_overlap_ratio;

    if state == 0 && !edge_block && peak > 0.95 && invalid < 0.8 {
        state = 1;
    }
    if peak < 0.5 || (peak < 0.7 && spread > 0.25 && cosine < 0.75) {
        state = 0;
    }

    if block.strong_overlap != 0 && state == 0 {
        if (invalid < 0.5 && cosine > 0.75) || (cosine > 0.8 && invalid < 0.8) || cosine > 0.9 {
            return 2;
        }
        if invalid > 0.9 && cosine > 0.76 && peak > 0.97 {
            return 4;
        }
    }

    if block.strong_overlap != 0 {
        let ratio = cpp_max(block.mean_upper, block.mean_lower)
            / cpp_min(block.mean_upper, block.mean_lower);
        if ratio > 2.0 && invalid < 0.3 && cosine > 0.9 && peak > 0.97 {
            return 4;
        }
    }

    if state == 0 && invalid > 0.9 && overlap > 0.32 && cosine > 0.8 && peak > 0.9 {
        return 3;
    }
    if overlap > 0.9
        && (block.mean_upper - block.mean_lower).abs() < 0.3
        && peak >= 0.99
        && cosine > 0.75
    {
        return 3;
    }
    state
}

/// `statGrayInfo` 比较两张 24-bin 亮度直方图的 CPU 翻译。
///
/// 除余弦相似度外，峰值集中且 bin 位置接近时 Studio 会提高分数。
#[must_use]
pub fn analyze_exposure_histograms(
    upper: &[i32; 24],
    lower: &[i32; 24],
) -> ExposureHistogramAnalysis {
    let mut normalized_upper = [0.0_f32; 24];
    let mut normalized_lower = [0.0_f32; 24];
    let mut upper_total = 0.0_f32;
    let mut lower_total = 0.0_f32;
    for bin in 0..24 {
        upper_total += upper[bin] as f32;
        lower_total += lower[bin] as f32;
    }
    for bin in 0..24 {
        if f64::from(upper_total.abs()) > COMPARISON_EPSILON {
            normalized_upper[bin] = upper[bin] as f32 / upper_total;
        }
        if f64::from(lower_total.abs()) > COMPARISON_EPSILON {
            normalized_lower[bin] = lower[bin] as f32 / lower_total;
        }
    }

    let mut dot = 0.0_f32;
    let mut upper_square = FLOAT_EPSILON;
    let mut lower_square = FLOAT_EPSILON;
    for (&u, &l) in normalized_upper.iter().zip(normalized_lower.iter()) {
        dot = u.mul_add(l, dot);
        upper_square = u.mul_add(u, upper_square);
        lower_square = l.mul_add(l, lower_square);
    }
    let upper_norm = upper_square.sqrt();
    let lower_norm = lower_square.sqrt();
    let mut cosine = 0.0_f32;
    if upper_norm >= 0.0001 && lower_norm >= 0.0001 {
        cosine = (f64::from(dot / (upper_norm * lower_norm)) + COMPARISON_EPSILON) as f32;
    }

    let upper_shape = analyze_histogram_shape(&normalized_upper);
    let lower_shape = analyze_histogram_shape(&normalized_lower);
    let peak_mass = cpp_min(upper_shape.peak_mass, lower_shape.peak_mass);
    let spread_mass = cpp_max(upper_shape.spread_mass, lower_shape.spread_mass);
    if spread_mass < 0.35 && cosine <= 0.8 {
        let average_peak =
            (upper_shape.peak_mass + lower_shape.peak_mass).mul_add(0.5, FLOAT_EPSILON);
        let average_spread =
            (upper_shape.spread_mass + lower_shape.spread_mass).mul_add(0.5, FLOAT_EPSILON);
        let concentration = average_peak / (average_peak + average_spread);
        let distance = (upper_shape.peak_bin - lower_shape.peak_bin).abs().min(12);
        let aligned = clamp01((24 - distance) as f32 * concentration / 24.0);
        cosine = cpp_max(cosine, aligned);
    }

    ExposureHistogramAnalysis {
        cosine_similarity: cosine,
        peak_mass,
        spread_mass,
        upper_peak_bin: upper_shape.peak_bin,
        lower_peak_bin: lower_shape.peak_bin,
    }
}

/// 传给 `Compensator::filterCurve`、随分辨率变化的 alpha。
///
/// 默认 1920 列分析图得到 `exp(log(0.05) / 12.5)`。宽为 0 或超出 int32 时返回 0。
#[must_use]
pub fn exposure_curve_filter_alpha(width: usize) -> f32 {
    if width == 0 || !fits_i32(width) {
        return 0.0;
    }
    let scaled_width = (width as f32 * 50.0) / 7680.0;
    let denominator = f64::from(scaled_width).max(5.0) as f32;
    (-2.995_732_3 / denominator).exp()
}

/// `statHistInfo`、`searchBoundary`、`updateIdxEndBuf`/`searchValidArea` 和
/// `statGrayInfo` 的精确 CPU 翻译。
///
/// 它把直方图预处理转成 `adjustGainFactors` 与 Y/Cr/Cb 统计 shader 使用的逐块场景状态。
/// 默认复现 Studio 1920×N/64 块路径。
///
/// # Errors
///
/// 前置为空或不自洽、块数为 0 或超过宽度、系数非法、比较掩码与尺寸不符时返回
/// [`ErrorCode::InvalidArgument`]。
pub fn compute_exposure_block_analysis(
    prepass: &ExposureHistogramPrepass,
    options: &ExposureBlockAnalysisOptions,
) -> Result<ExposureBlockAnalysis> {
    let mask_fits = prepass.columns.len() == prepass.width
        && prepass.mask_row_stride >= prepass.width
        && prepass
            .height
            .checked_mul(prepass.mask_row_stride)
            .is_some_and(|required| prepass.comparison_mask.len() >= required);
    if !mask_fits {
        return Err(contract_error(
            ErrorCode::InvalidArgument,
            "exposure prepass comparison mask is inconsistent with its dimensions",
        ));
    }

    analyze_columns(prepass.height, &prepass.columns, options)
}

pub(super) fn analyze_columns(
    image_height: usize,
    columns: &[super::ExposureHistogramColumnStatistics],
    options: &ExposureBlockAnalysisOptions,
) -> Result<ExposureBlockAnalysis> {
    const CURVE_EPSILON: f32 = 1e-5;
    if columns.is_empty() || image_height == 0 {
        return Err(contract_error(
            ErrorCode::InvalidArgument,
            "exposure block analysis needs a non-empty, internally consistent prepass",
        ));
    }
    if !fits_i32(columns.len())
        || !fits_i32(image_height)
        || options.block_count == 0
        || options.block_count > columns.len()
        || !fits_i32(options.block_count)
    {
        return Err(contract_error(
            ErrorCode::InvalidArgument,
            "exposure block count must fit int32 and not exceed the prepass width",
        ));
    }
    if !options.curve_filter_alpha.is_finite()
        || !options.boundary_difference_threshold.is_finite()
        || options.curve_filter_alpha > 1.0
        || options.boundary_difference_threshold < 0.0
        || options.boundary_suppression_radius < 0
    {
        return Err(contract_error(
            ErrorCode::InvalidArgument,
            "exposure block-analysis coefficients are invalid",
        ));
    }
    let width = columns.len() as i32;
    let height = image_height as i32;
    let block_count = options.block_count as i32;
    let count = options.block_count;
    let nominal_block_width = width / block_count;
    let filter_alpha = if options.curve_filter_alpha < 0.0 {
        exposure_curve_filter_alpha(columns.len())
    } else {
        options.curve_filter_alpha
    };
    let suppression_radius = if options.boundary_suppression_radius == 0 {
        nominal_block_width
    } else {
        options.boundary_suppression_radius
    };

    let mut upper_curve = vec![0.0_f32; columns.len()];
    let mut lower_curve = vec![0.0_f32; columns.len()];
    for (column, source) in columns.iter().enumerate() {
        let gray = &source.gray_info;
        upper_curve[column] = (gray[0] * 255.0) / (gray[1] + CURVE_EPSILON);
        lower_curve[column] = (gray[2] * 255.0) / (gray[3] + CURVE_EPSILON);
    }

    let filtered_upper_curve = filter_dji_exposure_curve(&upper_curve, filter_alpha);
    let filtered_lower_curve = filter_dji_exposure_curve(&lower_curve, filter_alpha);
    let boundary_columns = find_dji_exposure_boundaries(
        &filtered_upper_curve,
        options.boundary_difference_threshold,
        suppression_radius,
    );
    let layout = build_exposure_block_layout(width, block_count, &boundary_columns);
    let mut blocks = vec![ExposureAnalyzedBlock::default(); count];

    // searchValidArea 只在块循环外初始化一次这些累加器，因此每个块都会带入前一个块完成
    // 除法后的值。这里保留该实测行为及其细微的空间平滑效果。
    let mut carried_invalid = 0.0_f32;
    let mut carried_overlap = 0.0_f32;
    let mut base_valid = vec![1_i32; count];
    let mut begin = 0_i32;
    for (block_index, block) in blocks.iter_mut().enumerate() {
        let end = layout.block_end_columns[block_index];
        let mut strongly_overlapped_columns = 0_u32;
        for column in begin..end {
            let source = &columns[column as usize];
            let raw_overlap = source.upper_valid_height + source.lower_valid_height - height;
            let overlap = raw_overlap.clamp(0, height);
            let overlap_float = overlap as f32;
            let overlap_ratio = overlap_float / height as f32;
            if overlap_ratio >= 0.7 {
                strongly_overlapped_columns += 1;
            }
            carried_overlap += overlap_float / (height as f32 + 1.0e-6);
            carried_invalid +=
                1.0 - (source.valid_pair_count as f32 + 0.0001) / (overlap_float + 0.0001);
        }
        let columns_in_block = end - begin;
        let denominator = (f64::from(columns_in_block) + 1.0e-6) as f32;
        carried_invalid /= denominator;
        let strong_fraction = strongly_overlapped_columns as f32 / denominator;
        carried_overlap /= denominator;

        block.strong_overlap = i32::from(strong_fraction > 0.45);
        let invalid_threshold = if block.strong_overlap != 0 { 0.7 } else { 0.3 };
        if carried_invalid > invalid_threshold {
            base_valid[block_index] = 0;
        }
        block.invalid_pair_fraction = cpp_clamp(carried_invalid, 0.0, 1.0);
        block.mean_overlap_ratio = cpp_clamp(carried_overlap, 0.0, 1.0);
        begin = end;
    }
    base_valid[0] = 0;
    base_valid[count - 1] = 0;
    for block_index in 0..block_count {
        let index = block_index as usize;
        if base_valid[index] == 0 {
            continue;
        }
        let previous = ((block_index + block_count - 1) % block_count) as usize;
        let next = ((block_index + 1) % block_count) as usize;
        if base_valid[previous] != 0 && base_valid[next] != 0 {
            continue;
        }
        let strong = blocks[index].strong_overlap != 0;
        let center: f32 = if strong { 0.7 } else { 0.3 };
        let radius: f32 = if strong { 0.1 } else { 0.15 };
        if (f64::from(blocks[index].invalid_pair_fraction) - f64::from(center)).abs()
            < f64::from(radius)
        {
            base_valid[index] = 0;
        }
    }

    let histogram_block_width =
        ((i64::from(width) + i64::from(block_count) - 1) / i64::from(block_count)).max(1) as i32;
    for (column, source) in columns.iter().enumerate() {
        let block_index = (column as i32 / histogram_block_width).min(block_count - 1);
        let block = &mut blocks[block_index as usize];
        for bin in 0..24 {
            block.upper_histogram[bin] =
                block.upper_histogram[bin].wrapping_add(source.upper_histogram[bin]);
            block.lower_histogram[bin] =
                block.lower_histogram[bin].wrapping_add(source.lower_histogram[bin]);
        }
    }

    let upper_means = exposure_block_curve_means(&filtered_upper_curve, &layout);
    let lower_means = exposure_block_curve_means(&filtered_lower_curve, &layout);
    for (index, block) in blocks.iter_mut().enumerate() {
        block.histogram =
            analyze_exposure_histograms(&block.upper_histogram, &block.lower_histogram);
        block.mean_upper = upper_means[index];
        block.mean_lower = lower_means[index];
        block.state =
            classify_dji_exposure_block(base_valid[index], index == 0 || index + 1 == count, block);
    }

    Ok(ExposureBlockAnalysis {
        filtered_upper_curve,
        filtered_lower_curve,
        boundary_columns,
        layout,
        secondary_valid: vec![1; count],
        blocks,
    })
}
