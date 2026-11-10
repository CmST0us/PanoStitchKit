// SPDX-License-Identifier: LicenseRef-Proprietary

//! `Compensator::postProcessGains` 的各阶段：无效块插值、离群剔除、时域平滑、块 Y 平滑、
//! 展开到列与列平滑，以及跨帧历史刷新。

use pano_core::{ErrorCode, Result, Status};

use super::common::{
    contract_error, cpp_clamp, cpp_max, cpp_min, fits_i32, histogram_compatibility,
    normalize_histogram,
};
use super::{
    ExposureBlockAnalysis, ExposureBlockGains, ExposureGain, ExposureGainField,
    ExposureTemporalState,
};

const DOUBLE_EPSILON: f64 = 1.0e-5;

/// postProcessGains 起始阶段使用的环形无效块修复。
///
/// `secondary_valid != 0` 的状态 1 块作为 anchor。Studio 比较每个无效块和最近 anchor 的
/// 归一化 24-bin 直方图，把 anchor 向单位增益衰减且只更新 Y。无效配对比例超过 0.8 时还
/// 更新保存的平均灰度，包括已观察到的 lower-mean/upper-anchor 特例。`gains` 与
/// `analysis` 保持同步，供后续平滑和扩展使用。
///
/// # Errors
///
/// 块数少于 3、各数组长度不一致、块中心越界、输入非有限或直方图为负时返回
/// [`ErrorCode::InvalidArgument`]；尺寸超出 int32 返回 [`ErrorCode::OutOfBounds`]。
pub fn interpolate_invalid_exposure_gains(
    gains: &mut [ExposureBlockGains],
    analysis: &mut ExposureBlockAnalysis,
) -> Status {
    let count = gains.len();
    let width = analysis.filtered_upper_curve.len();
    if count < 3
        || analysis.blocks.len() != count
        || analysis.secondary_valid.len() != count
        || analysis.layout.block_center_columns.len() != count
        || width == 0
        || analysis.filtered_lower_curve.len() != width
    {
        return Err(contract_error(
            ErrorCode::InvalidArgument,
            "DJI invalid-gain interpolation needs at least three consistent blocks and curves",
        ));
    }
    if !fits_i32(count) || !fits_i32(width) {
        return Err(contract_error(
            ErrorCode::OutOfBounds,
            "DJI invalid-gain interpolation dimensions exceed int32",
        ));
    }
    for (index, gain) in gains.iter().enumerate() {
        let center = analysis.layout.block_center_columns[index];
        if usize::try_from(center).map_or(true, |center| center >= width) {
            return Err(contract_error(
                ErrorCode::InvalidArgument,
                "DJI invalid-gain interpolation block center is outside the analysis image",
            ));
        }
        let block = &analysis.blocks[index];
        if !block.invalid_pair_fraction.is_finite()
            || !gain.upper.y_gain.is_finite()
            || !gain.lower.y_gain.is_finite()
            || !gain.upper.mean_gray.is_finite()
            || !gain.lower.mean_gray.is_finite()
        {
            return Err(contract_error(
                ErrorCode::InvalidArgument,
                "DJI invalid-gain interpolation input is non-finite",
            ));
        }
        if block
            .upper_histogram
            .iter()
            .zip(block.lower_histogram.iter())
            .any(|(&upper, &lower)| upper < 0 || lower < 0)
        {
            return Err(contract_error(
                ErrorCode::InvalidArgument,
                "DJI invalid-gain interpolation histogram is negative",
            ));
        }
    }

    let normalized_upper: Vec<[f32; 24]> = analysis
        .blocks
        .iter()
        .map(|block| normalize_histogram(&block.upper_histogram))
        .collect();
    let normalized_lower: Vec<[f32; 24]> = analysis
        .blocks
        .iter()
        .map(|block| normalize_histogram(&block.lower_histogram))
        .collect();
    let anchor_amount = |current: &[f32; 24], anchor: &[f32; 24]| {
        let with_epsilon =
            (f64::from(histogram_compatibility(current, anchor)) + DOUBLE_EPSILON) as f32;
        cpp_max(with_epsilon, 0.75)
    };

    let signed_count = count as i32;
    let signed_width = width as i32;
    let is_anchor = |index: i32| {
        let index = index as usize;
        analysis.blocks[index].state == 1 && analysis.secondary_valid[index] != 0
    };
    for current in 0..signed_count {
        let current_index = current as usize;
        let state = analysis.blocks[current_index].state;
        if state == 1 {
            continue;
        }

        let mut left = current;
        let mut right = current;
        for _ in 0..signed_count {
            if !is_anchor(left) {
                left = (left + signed_count - 1) % signed_count;
            }
            if !is_anchor(right) {
                right = (right + signed_count + 1) % signed_count;
            }
        }
        let left_index = left as usize;
        let right_index = right as usize;

        let mut spatial_amount = 0.5_f32;
        let mut upper_left_amount = 1.0_f32;
        let mut upper_right_amount = 1.0_f32;
        let mut lower_left_amount = 1.0_f32;
        let mut lower_right_amount = 1.0_f32;
        let mut target_upper = 1.0_f32;
        let mut target_lower = 1.0_f32;
        if left != current && right != current {
            let centers = &analysis.layout.block_center_columns;
            let current_center = centers[current_index];
            let mut left_distance = current_center - centers[left_index];
            if left_distance < 0 {
                left_distance += signed_width;
            }
            let mut right_distance = centers[right_index] - current_center;
            if right_distance < 0 {
                right_distance += signed_width;
            }
            spatial_amount =
                (right_distance + 1) as f32 / ((left_distance + right_distance + 2) as f32 + 1e-6);

            upper_left_amount = anchor_amount(
                &normalized_upper[current_index],
                &normalized_upper[left_index],
            );
            upper_right_amount = anchor_amount(
                &normalized_upper[current_index],
                &normalized_upper[right_index],
            );
            lower_left_amount = anchor_amount(
                &normalized_lower[current_index],
                &normalized_lower[left_index],
            );
            lower_right_amount = anchor_amount(
                &normalized_lower[current_index],
                &normalized_lower[right_index],
            );

            let attenuated_upper_left =
                upper_left_amount.mul_add(gains[left_index].upper.y_gain - 1.0, 1.0);
            let attenuated_upper_right =
                upper_right_amount.mul_add(gains[right_index].upper.y_gain - 1.0, 1.0);
            target_upper = spatial_amount.mul_add(
                attenuated_upper_left - attenuated_upper_right,
                attenuated_upper_right,
            );

            let attenuated_lower_left =
                lower_left_amount.mul_add(gains[left_index].lower.y_gain - 1.0, 1.0);
            let attenuated_lower_right =
                lower_right_amount.mul_add(gains[right_index].lower.y_gain - 1.0, 1.0);
            target_lower = spatial_amount.mul_add(
                attenuated_lower_left - attenuated_lower_right,
                attenuated_lower_right,
            );
        }

        let apply_state = |current_gain: f32, target: f32| match state {
            0 => target,
            2 => (current_gain - target).mul_add(0.45, target),
            3 => (current_gain - target).mul_add(0.85, target),
            4 => (current_gain - target).mul_add(0.75, target),
            _ => current_gain,
        };
        gains[current_index].upper.y_gain =
            apply_state(gains[current_index].upper.y_gain, target_upper);
        gains[current_index].lower.y_gain =
            apply_state(gains[current_index].lower.y_gain, target_lower);

        if analysis.blocks[current_index].invalid_pair_fraction > 0.8 {
            let current_upper = gains[current_index].upper.mean_gray;
            let upper_left = upper_left_amount.mul_add(
                gains[left_index].upper.mean_gray - current_upper,
                current_upper,
            );
            let upper_right = upper_right_amount.mul_add(
                gains[right_index].upper.mean_gray - current_upper,
                current_upper,
            );
            let updated_upper = spatial_amount.mul_add(upper_left - upper_right, upper_right);
            gains[current_index].upper.mean_gray = updated_upper;

            // Studio 从上方视图的均值缓冲区读取两个下方视图锚点样本，并减去刚更新的上方
            // 均值。这里精确保留该实测的跨缓冲区行为。
            let current_lower = gains[current_index].lower.mean_gray;
            let lower_left = lower_left_amount.mul_add(
                gains[left_index].upper.mean_gray - updated_upper,
                current_lower,
            );
            let lower_right = lower_right_amount.mul_add(
                gains[right_index].upper.mean_gray - updated_upper,
                current_lower,
            );
            gains[current_index].lower.mean_gray =
                spatial_amount.mul_add(lower_left - lower_right, lower_right);
        }
    }

    gains[0].upper.y_gain = gains[1]
        .upper
        .y_gain
        .mul_add(0.65, gains[count - 2].upper.y_gain * 0.35);
    gains[0].lower.y_gain = gains[1]
        .lower
        .y_gain
        .mul_add(0.65, gains[count - 2].lower.y_gain * 0.35);
    gains[count - 1].upper.y_gain = gains[1]
        .upper
        .y_gain
        .mul_add(0.35, gains[count - 2].upper.y_gain * 0.65);
    gains[count - 1].lower.y_gain = gains[1]
        .lower
        .y_gain
        .mul_add(0.35, gains[count - 2].lower.y_gain * 0.65);

    for (block, gain) in analysis.blocks.iter_mut().zip(gains.iter()) {
        block.mean_upper = gain.upper.mean_gray;
        block.mean_lower = gain.lower.mean_gray;
    }
    Ok(())
}

/// [`delete_exposure_gain_outliers`] 处理的一个通道。
#[derive(Clone, Copy)]
enum Channel {
    Y,
    Cr,
    Cb,
}

impl Channel {
    fn get(self, gain: &ExposureGain) -> f32 {
        match self {
            Self::Y => gain.y_gain,
            Self::Cr => gain.cr_gain,
            Self::Cb => gain.cb_gain,
        }
    }

    fn get_mut(self, gain: &mut ExposureGain) -> &mut f32 {
        match self {
            Self::Y => &mut gain.y_gain,
            Self::Cr => &mut gain.cr_gain,
            Self::Cb => &mut gain.cb_gain,
        }
    }
}

#[derive(Clone, Copy, Default)]
struct PairStatistics {
    upper_mean: f32,
    lower_mean: f32,
    upper_deviation: f32,
    lower_deviation: f32,
}

/// 环形邻域（不含自身）的均值与标准差，按 Studio 的先左后右累加顺序。
fn neighbor_statistics(
    source: &[ExposureBlockGains],
    current: i32,
    radius: i32,
    channel: Channel,
) -> PairStatistics {
    let signed_count = source.len() as i32;
    let wrapped = |raw: i32| ((raw + signed_count) % signed_count) as usize;
    let neighbors = || {
        (1..=radius)
            .map(move |step| current - step)
            .chain((1..=radius).map(move |step| current + step))
    };
    let mut output = PairStatistics::default();
    for raw in neighbors() {
        let block = &source[wrapped(raw)];
        output.upper_mean += channel.get(&block.upper);
        output.lower_mean += channel.get(&block.lower);
    }
    let denominator = (radius as f32).mul_add(2.0, 1e-4);
    output.upper_mean /= denominator;
    output.lower_mean /= denominator;
    let mut upper_variance = 0.0_f32;
    let mut lower_variance = 0.0_f32;
    for raw in neighbors() {
        let block = &source[wrapped(raw)];
        let mut difference = channel.get(&block.upper) - output.upper_mean;
        difference *= difference;
        upper_variance += difference;
        difference = channel.get(&block.lower) - output.lower_mean;
        difference *= difference;
        lower_variance += difference;
    }
    output.upper_deviation = (upper_variance / denominator).sqrt();
    output.lower_deviation = (lower_variance / denominator).sqrt();
    output
}

/// 值越过 `mean ± amount * deviation` 且比该边界离 1 更远时，返回该边界。
fn select_outlier_bound(value: f32, mean: f32, deviation: f32, amount: f32) -> Option<f32> {
    let high = amount.mul_add(deviation, mean);
    let distance = (value - 1.0).abs();
    if value > high && distance > (high - 1.0).abs() {
        return Some(high);
    }
    let low = (-amount).mul_add(deviation, mean);
    if value < low && distance > (low - 1.0).abs() {
        return Some(low);
    }
    None
}

fn update(value: &mut f32, target: f32, amount: f32) {
    *value = amount.mul_add(target - *value, *value);
}

/// `deleteOutliers` 的环形局部标准差拒绝。
///
/// 状态 0 块不变；强重叠块使用四邻居半径和 0.9 校正量，其他块使用六邻居和 0.98。统计
/// 始终从快照读取，因此本次调用内的校正不会影响其他块边界。
///
/// # Errors
///
/// 块数少于 7、与分析不一致或增益非有限时返回 [`ErrorCode::InvalidArgument`]；块数超出
/// int32 返回 [`ErrorCode::OutOfBounds`]。
pub fn delete_exposure_gain_outliers(
    gains: &mut [ExposureBlockGains],
    analysis: &ExposureBlockAnalysis,
) -> Status {
    let count = gains.len();
    if count < 7 || analysis.blocks.len() != count {
        return Err(contract_error(
            ErrorCode::InvalidArgument,
            "DJI exposure outlier rejection needs at least seven analyzed gains",
        ));
    }
    if !fits_i32(count) {
        return Err(contract_error(
            ErrorCode::OutOfBounds,
            "DJI exposure outlier block count exceeds int32",
        ));
    }
    for block in gains.iter() {
        let values = [
            block.upper.y_gain,
            block.upper.cr_gain,
            block.upper.cb_gain,
            block.lower.y_gain,
            block.lower.cr_gain,
            block.lower.cb_gain,
        ];
        if values.iter().any(|value| !value.is_finite()) {
            return Err(contract_error(
                ErrorCode::InvalidArgument,
                "DJI exposure outlier gain is non-finite",
            ));
        }
    }

    let source = gains.to_vec();
    for (index, block) in analysis.blocks.iter().enumerate() {
        if block.state == 0 {
            continue;
        }
        let signed_index = index as i32;
        let strong = block.strong_overlap != 0;
        let radius = if strong { 4 } else { 6 };
        let correction: f32 = if strong { 0.9 } else { 0.98 };

        let pair = neighbor_statistics(&source, signed_index, radius, Channel::Y);
        let upper_scale = pair.upper_deviation + 0.02;
        let lower_scale = pair.lower_deviation + 0.02;
        let mut adaptive_amount = upper_scale.max(lower_scale);
        adaptive_amount = adaptive_amount.max(0.025);
        adaptive_amount += -0.05;
        adaptive_amount /= 0.100_000_01;
        let capped = if adaptive_amount > 1.0 {
            1.0
        } else {
            adaptive_amount
        };
        adaptive_amount = if adaptive_amount < 0.5 {
            0.5
        } else {
            1.0 - capped
        };

        if let Some(target) = select_outlier_bound(
            source[index].upper.y_gain,
            pair.upper_mean,
            upper_scale,
            adaptive_amount,
        ) {
            update(&mut gains[index].upper.y_gain, target, correction);
        }
        if let Some(target) = select_outlier_bound(
            source[index].lower.y_gain,
            pair.lower_mean,
            lower_scale,
            adaptive_amount,
        ) {
            update(&mut gains[index].lower.y_gain, target, correction);
        }

        for channel in [Channel::Cr, Channel::Cb] {
            let chroma = neighbor_statistics(&source, signed_index, radius, channel);
            let upper_chroma_scale = chroma.upper_deviation + 0.02;
            if let Some(bound) = select_outlier_bound(
                channel.get(&source[index].upper),
                chroma.upper_mean,
                upper_chroma_scale,
                0.5,
            ) {
                let chroma_target = (1.0 - bound).mul_add(0.65, bound);
                update(
                    channel.get_mut(&mut gains[index].upper),
                    chroma_target,
                    correction,
                );
            }
            let lower_chroma_scale = chroma.lower_deviation + 0.02;
            if let Some(bound) = select_outlier_bound(
                channel.get(&source[index].lower),
                chroma.lower_mean,
                lower_chroma_scale,
                0.5,
            ) {
                let chroma_target = (1.0 - bound).mul_add(0.65, bound);
                update(
                    channel.get_mut(&mut gains[index].lower),
                    chroma_target,
                    correction,
                );
            }
        }
    }
    Ok(())
}

fn finite_block(block: &ExposureBlockGains) -> bool {
    block.upper.y_gain.is_finite()
        && block.upper.cr_gain.is_finite()
        && block.upper.cb_gain.is_finite()
        && block.lower.y_gain.is_finite()
        && block.lower.cr_gain.is_finite()
        && block.lower.cb_gain.is_finite()
}

fn blend(current: &mut f32, previous: f32, amount: f32) {
    *current = amount.mul_add(previous - *current, *current);
}

/// `smoothTemporalYchannel` 的跨帧块匹配。
///
/// 每个当前块按上下直方图兼容性在前一帧偏移 -1/0 搜索。首帧（未初始化状态）刻意不处理。
/// 必须等后续块 Y 平滑完成后再调用 [`refresh_exposure_temporal_state`]，以匹配
/// `Compensator::calc` 顺序。
///
/// # Errors
///
/// 块数少于 3、当前与历史块数不一致、输入非有限或直方图非法时返回
/// [`ErrorCode::InvalidArgument`]；块数超出 int32 返回 [`ErrorCode::OutOfBounds`]。
pub fn smooth_exposure_temporal_gains(
    gains: &mut [ExposureBlockGains],
    analysis: &ExposureBlockAnalysis,
    temporal_state: &ExposureTemporalState,
) -> Status {
    if !temporal_state.initialized {
        return Ok(());
    }
    let count = gains.len();
    if count < 3
        || analysis.blocks.len() != count
        || temporal_state.previous_gains.len() != count
        || temporal_state.filtered_upper_histograms.len() != count
        || temporal_state.filtered_lower_histograms.len() != count
        || temporal_state.previous_block_states.len() != count
    {
        return Err(contract_error(
            ErrorCode::InvalidArgument,
            "DJI temporal exposure smoothing needs consistent current and previous blocks",
        ));
    }
    if !fits_i32(count) {
        return Err(contract_error(
            ErrorCode::OutOfBounds,
            "DJI temporal exposure block count exceeds int32",
        ));
    }
    for (index, gain) in gains.iter().enumerate() {
        if !finite_block(gain)
            || !finite_block(&temporal_state.previous_gains[index])
            || !analysis.blocks[index].histogram.peak_mass.is_finite()
        {
            return Err(contract_error(
                ErrorCode::InvalidArgument,
                "DJI temporal exposure input is non-finite",
            ));
        }
        let block = &analysis.blocks[index];
        let invalid = (0..24).any(|bin| {
            block.upper_histogram[bin] < 0
                || block.lower_histogram[bin] < 0
                || !temporal_state.filtered_upper_histograms[index][bin].is_finite()
                || !temporal_state.filtered_lower_histograms[index][bin].is_finite()
        });
        if invalid {
            return Err(contract_error(
                ErrorCode::InvalidArgument,
                "DJI temporal exposure histogram is invalid",
            ));
        }
    }

    let current_upper: Vec<[f32; 24]> = analysis
        .blocks
        .iter()
        .map(|block| normalize_histogram(&block.upper_histogram))
        .collect();
    let current_lower: Vec<[f32; 24]> = analysis
        .blocks
        .iter()
        .map(|block| normalize_histogram(&block.lower_histogram))
        .collect();

    let signed_count = count as i32;
    for current in 0..signed_count {
        let current_index = current as usize;
        let mut selected = current;
        let mut best_upper = 0.0_f32;
        let mut best_lower = 0.0_f32;
        // arm64 循环的上界不包含端点：它会计算前一个和同索引的历史块，但不计算偏移 +1。
        for offset in -1..=0 {
            let candidate = (current + offset + signed_count) % signed_count;
            let candidate_index = candidate as usize;
            let upper_similarity = histogram_compatibility(
                &current_upper[current_index],
                &temporal_state.filtered_upper_histograms[candidate_index],
            );
            let lower_similarity = histogram_compatibility(
                &current_lower[current_index],
                &temporal_state.filtered_lower_histograms[candidate_index],
            );
            if best_upper + best_lower < upper_similarity + lower_similarity {
                selected = candidate;
                best_upper = upper_similarity;
                best_lower = lower_similarity;
            }
        }

        if best_upper < 0.5 || best_lower < 0.5 {
            let previous = &temporal_state.previous_gains[current_index];
            blend(
                &mut gains[current_index].upper.y_gain,
                previous.upper.y_gain,
                0.5,
            );
            blend(
                &mut gains[current_index].lower.y_gain,
                previous.lower.y_gain,
                0.5,
            );
            continue;
        }

        let selected_index = selected as usize;
        let maximum_similarity = best_upper.max(best_lower);
        let minimum_y_amount = if analysis.blocks[current_index].strong_overlap == 0 {
            0.5
        } else {
            0.2
        };
        let mut y_amount = (maximum_similarity * 0.7).max(minimum_y_amount);

        let previous_index = ((selected + signed_count - 1) % signed_count) as usize;
        let next_index = ((selected + signed_count + 1) % signed_count) as usize;
        let below_peak_threshold = |index: usize| analysis.blocks[index].histogram.peak_mass < 0.8;
        let peak_transition = below_peak_threshold(selected_index)
            != below_peak_threshold(previous_index)
            || below_peak_threshold(selected_index) != below_peak_threshold(next_index);
        let mut chroma_amount = 0.0_f32;
        if peak_transition {
            y_amount = y_amount.min(0.7);
        } else {
            chroma_amount = (maximum_similarity * 0.4).min(0.35);
        }

        let previous = &temporal_state.previous_gains[selected_index];
        let current_gains = &mut gains[current_index];
        blend(
            &mut current_gains.upper.y_gain,
            previous.upper.y_gain,
            y_amount,
        );
        blend(
            &mut current_gains.lower.y_gain,
            previous.lower.y_gain,
            y_amount,
        );
        blend(
            &mut current_gains.upper.cr_gain,
            previous.upper.cr_gain,
            chroma_amount,
        );
        blend(
            &mut current_gains.lower.cr_gain,
            previous.lower.cr_gain,
            chroma_amount,
        );
        blend(
            &mut current_gains.upper.cb_gain,
            previous.upper.cb_gain,
            chroma_amount,
        );
        blend(
            &mut current_gains.lower.cb_gain,
            previous.lower.cb_gain,
            chroma_amount,
        );
    }
    Ok(())
}

/// 为下一次时域处理保存已完成帧。
///
/// 后续帧以 `current + 0.75 * (prior - current)` 更新旧直方图，并使用 Studio 的 binary32
/// 减法/double FMA 顺序；同时记录下一帧无效 anchor 门控使用的块状态。
///
/// # Errors
///
/// 输入为空、与分析不一致、历史块数变化而未重置或直方图为负时返回
/// [`ErrorCode::InvalidArgument`]。
pub fn refresh_exposure_temporal_state(
    temporal_state: &mut ExposureTemporalState,
    gains: &[ExposureBlockGains],
    analysis: &ExposureBlockAnalysis,
) -> Status {
    let count = gains.len();
    if count == 0 || analysis.blocks.len() != count {
        return Err(contract_error(
            ErrorCode::InvalidArgument,
            "DJI temporal refresh needs matching nonempty gains and analysis",
        ));
    }
    if temporal_state.initialized
        && (temporal_state.previous_gains.len() != count
            || temporal_state.filtered_upper_histograms.len() != count
            || temporal_state.filtered_lower_histograms.len() != count
            || temporal_state.previous_block_states.len() != count)
    {
        return Err(contract_error(
            ErrorCode::InvalidArgument,
            "DJI temporal refresh block count changed without resetting state",
        ));
    }
    let mut current_upper = Vec::with_capacity(count);
    let mut current_lower = Vec::with_capacity(count);
    for block in &analysis.blocks {
        if block.upper_histogram.iter().any(|&value| value < 0)
            || block.lower_histogram.iter().any(|&value| value < 0)
        {
            return Err(contract_error(
                ErrorCode::InvalidArgument,
                "DJI temporal refresh histogram is negative",
            ));
        }
        current_upper.push(normalize_histogram(&block.upper_histogram));
        current_lower.push(normalize_histogram(&block.lower_histogram));
    }

    if temporal_state.initialized {
        let refresh_histogram = |previous: &mut [f32; 24], current: &[f32; 24]| {
            for (prior, &value) in previous.iter_mut().zip(current.iter()) {
                let difference = *prior - value;
                *prior = f64::from(difference).mul_add(0.75, f64::from(value)) as f32;
            }
        };
        for (previous, current) in temporal_state
            .filtered_upper_histograms
            .iter_mut()
            .zip(current_upper.iter())
        {
            refresh_histogram(previous, current);
        }
        for (previous, current) in temporal_state
            .filtered_lower_histograms
            .iter_mut()
            .zip(current_lower.iter())
        {
            refresh_histogram(previous, current);
        }
    } else {
        temporal_state.filtered_upper_histograms = current_upper;
        temporal_state.filtered_lower_histograms = current_lower;
    }
    temporal_state.previous_gains = gains.to_vec();
    temporal_state.previous_block_states =
        analysis.blocks.iter().map(|block| block.state).collect();
    temporal_state.initialized = true;
    Ok(())
}

/// 一趟块 Y 平滑的四条工作曲线。
struct YPass {
    upper: Vec<f32>,
    lower: Vec<f32>,
    upper_mean: Vec<f32>,
    lower_mean: Vec<f32>,
}

impl YPass {
    fn new(gains: &[ExposureBlockGains]) -> Self {
        Self {
            upper: gains.iter().map(|gain| gain.upper.y_gain).collect(),
            lower: gains.iter().map(|gain| gain.lower.y_gain).collect(),
            upper_mean: gains.iter().map(|gain| gain.upper.mean_gray).collect(),
            lower_mean: gains.iter().map(|gain| gain.lower.mean_gray).collect(),
        }
    }

    fn blend_at(
        &mut self,
        gains: &[ExposureBlockGains],
        boundary_segment: &[i32],
        current: usize,
        adjacent: usize,
    ) {
        let same_segment = boundary_segment[current] == boundary_segment[adjacent];
        let upper_amount = channel_amount(
            gains[current].upper.mean_gray,
            gains[adjacent].upper.mean_gray,
            same_segment,
        );
        let lower_amount = channel_amount(
            gains[current].lower.mean_gray,
            gains[adjacent].lower.mean_gray,
            same_segment,
        );
        self.upper[current] = upper_amount.mul_add(
            self.upper[adjacent] - self.upper[current],
            self.upper[current],
        );
        self.lower[current] = lower_amount.mul_add(
            self.lower[adjacent] - self.lower[current],
            self.lower[current],
        );
        self.upper_mean[current] = upper_amount.mul_add(
            self.upper_mean[adjacent] - self.upper_mean[current],
            self.upper_mean[current],
        );
        self.lower_mean[current] = lower_amount.mul_add(
            self.lower_mean[adjacent] - self.lower_mean[current],
            self.lower_mean[current],
        );
    }
}

fn channel_amount(current_mean: f32, adjacent_mean: f32, same_segment: bool) -> f32 {
    let ratio = current_mean.min(adjacent_mean) / (current_mean.max(adjacent_mean) + 0.0001);
    let scene_amount = cpp_clamp(ratio.mul_add(0.2, (1.0 - ratio) * 0.9), 0.5, 1.0);
    (if same_segment { 0.75 } else { 0.85 }) * scene_amount
}

/// `smoothBlockYchannel` 使用的环形正向/反向 Y/均值处理。
///
/// 除 Studio 强制首尾块色度为 1 外，色度保持不变。
///
/// # Errors
///
/// 块数少于 3 或分段数不一致时返回 [`ErrorCode::InvalidArgument`]；块数超出 int32 返回
/// [`ErrorCode::OutOfBounds`]。
#[expect(
    clippy::manual_midpoint,
    reason = "C++ 写的是 (a + b) * 0.5；f32::midpoint 对极小值改走 a/2 + b/2，可能差一个最低位"
)]
pub fn smooth_exposure_block_y_channel(
    gains: &mut [ExposureBlockGains],
    boundary_segment: &[i32],
) -> Status {
    let count = gains.len();
    if count < 3 || boundary_segment.len() != count {
        return Err(contract_error(
            ErrorCode::InvalidArgument,
            "DJI block Y smoothing needs at least three gains and one segment per block",
        ));
    }
    if !fits_i32(count) {
        return Err(contract_error(
            ErrorCode::OutOfBounds,
            "DJI exposure block count exceeds int32",
        ));
    }

    let mut forward = YPass::new(gains);
    let mut backward = YPass::new(gains);
    let signed_count = count as i32;
    // Studio 刻意在每趟遍历的两端都访问环绕块：正向顺序为 n-1,0,...,n-1，反向顺序为
    // 1,0,n-1,...,1,0。
    for step in -1..signed_count {
        let current = ((signed_count + step) % signed_count) as usize;
        let previous = if current == 0 { count - 1 } else { current - 1 };
        forward.blend_at(gains, boundary_segment, current, previous);
    }
    let mut raw_index = signed_count * 2 + 1;
    for _ in 0..signed_count + 2 {
        let current = (raw_index % signed_count) as usize;
        let next = if current + 1 == count { 0 } else { current + 1 };
        backward.blend_at(gains, boundary_segment, current, next);
        raw_index -= 1;
    }

    for (index, gain) in gains.iter_mut().enumerate() {
        gain.upper.y_gain = (forward.upper[index] + backward.upper[index]) * 0.5;
        gain.lower.y_gain = (forward.lower[index] + backward.lower[index]) * 0.5;
        gain.upper.mean_gray = (forward.upper_mean[index] + backward.upper_mean[index]) * 0.5;
        gain.lower.mean_gray = (forward.lower_mean[index] + backward.lower_mean[index]) * 0.5;
    }

    let last = count - 1;
    let upper_near = gains[1].upper.y_gain;
    let upper_far = gains[count - 2].upper.y_gain;
    let lower_near = gains[1].lower.y_gain;
    let lower_far = gains[count - 2].lower.y_gain;
    gains[0].upper.y_gain = upper_near.mul_add(0.65, upper_far * 0.35);
    gains[0].lower.y_gain = lower_near.mul_add(0.65, lower_far * 0.35);
    gains[last].upper.y_gain = upper_near.mul_add(0.35, upper_far * 0.65);
    gains[last].lower.y_gain = lower_near.mul_add(0.35, lower_far * 0.65);

    let upper_mean_near = gains[1].upper.mean_gray;
    let upper_mean_far = gains[count - 2].upper.mean_gray;
    let lower_mean_near = gains[1].lower.mean_gray;
    let lower_mean_far = gains[count - 2].lower.mean_gray;
    gains[0].upper.mean_gray =
        (gains[0].upper.mean_gray + upper_mean_near.mul_add(0.65, upper_mean_far * 0.35)) * 0.5;
    gains[0].lower.mean_gray =
        (gains[0].lower.mean_gray + lower_mean_near.mul_add(0.65, lower_mean_far * 0.35)) * 0.5;
    gains[last].upper.mean_gray =
        (gains[last].upper.mean_gray + upper_mean_near.mul_add(0.35, upper_mean_far * 0.65)) * 0.5;
    gains[last].lower.mean_gray =
        (gains[last].lower.mean_gray + lower_mean_near.mul_add(0.35, lower_mean_far * 0.65)) * 0.5;

    for index in [0, last] {
        gains[index].upper.cr_gain = 1.0;
        gains[index].upper.cb_gain = 1.0;
        gains[index].lower.cr_gain = 1.0;
        gains[index].lower.cb_gain = 1.0;
    }
    Ok(())
}

/// 校验累积、不含末端的块边界：严格递增、落在 `width` 内，末块恰好等于 `width`。
fn block_ends_valid(block_end_columns: &[i32], width: usize) -> Result<(), bool> {
    let mut previous_end = 0_i32;
    for &end in block_end_columns {
        if end <= previous_end || end < 0 || end as usize > width {
            return Err(false);
        }
        previous_end = end;
    }
    if previous_end as usize == width {
        Ok(())
    } else {
        Err(true)
    }
}

/// 把块增益扩展为 Studio 水平 `HOR_FACTORS` 记录。
///
/// 过滤曲线是 0..255 的 `statHistInfo` 曲线；其第四分量按 `extendGains` 精确边缘/内部系数
/// 混入每条记录。
///
/// # Errors
///
/// 块数与边界数不一致、曲线为空或长度不一致、输出宽为 0、块边界非法、曲线含非有限值时返回
/// [`ErrorCode::InvalidArgument`]；宽度超出 int32 返回 [`ErrorCode::OutOfBounds`]。
pub fn extend_exposure_block_gains(
    gains: &[ExposureBlockGains],
    block_end_columns: &[i32],
    filtered_upper_curve: &[f32],
    filtered_lower_curve: &[f32],
    output_width: usize,
) -> Result<ExposureGainField> {
    let width = filtered_upper_curve.len();
    if gains.is_empty()
        || gains.len() != block_end_columns.len()
        || width == 0
        || filtered_lower_curve.len() != width
        || output_width == 0
    {
        return Err(contract_error(
            ErrorCode::InvalidArgument,
            "DJI gain extension needs matching blocks, curves, and a nonzero output width",
        ));
    }
    if !fits_i32(width) || !fits_i32(output_width) {
        return Err(contract_error(
            ErrorCode::OutOfBounds,
            "DJI gain-extension width exceeds int32",
        ));
    }
    match block_ends_valid(block_end_columns, width) {
        Ok(()) => {}
        Err(false) => {
            return Err(contract_error(
                ErrorCode::InvalidArgument,
                "DJI gain-extension block ends must increase within the curve",
            ));
        }
        Err(true) => {
            return Err(contract_error(
                ErrorCode::InvalidArgument,
                "DJI gain-extension final block end must equal the curve width",
            ));
        }
    }
    if filtered_upper_curve.iter().any(|value| !value.is_finite()) {
        return Err(contract_error(
            ErrorCode::InvalidArgument,
            "DJI upper exposure curve contains a non-finite value",
        ));
    }
    if filtered_lower_curve.iter().any(|value| !value.is_finite()) {
        return Err(contract_error(
            ErrorCode::InvalidArgument,
            "DJI lower exposure curve contains a non-finite value",
        ));
    }

    let mut output = ExposureGainField {
        upper: vec![ExposureGain::default(); output_width],
        lower: vec![ExposureGain::default(); output_width],
        ..ExposureGainField::default()
    };
    let analysis_width = width as i32;
    let extended_width = output_width as i32;
    let scale = extended_width as f32 / analysis_width as f32;
    let inverse_scale = analysis_width as f32 / extended_width as f32;
    let curve_value = |curve: &[f32], column: i32| {
        let mut coordinate = inverse_scale.mul_add(column as f32 + 0.5, -0.5);
        coordinate = cpp_min(cpp_max(coordinate, 0.0), analysis_width as f32);
        let left = coordinate.floor() as i32;
        let right = (left + 1) % analysis_width;
        let fraction = coordinate - left as f32;
        // 坐标恒小于 analysis_width - 0.5，左右下标都在曲线内；`get` 只为不 panic。
        let left_value = curve.get(left as usize).copied().unwrap_or(0.0);
        let right_value = curve.get(right as usize).copied().unwrap_or(0.0);
        fraction.mul_add(right_value - left_value, left_value) / 255.0
    };

    let block_count = gains.len();
    for (block, gain) in gains.iter().enumerate() {
        let begin = if block == 0 {
            0
        } else {
            (scale * block_end_columns[block - 1] as f32) as i32
        };
        let end = if block + 1 == block_count {
            extended_width
        } else {
            (scale * block_end_columns[block] as f32) as i32
        };
        if begin >= end || begin >= extended_width {
            continue;
        }
        let clamped_end = end.min(extended_width);
        let mean_amount: f32 = if block < 2 || block + 2 >= block_count {
            0.1
        } else {
            0.75
        };
        for column in begin..clamped_end {
            let mut upper = gain.upper;
            let mut lower = gain.lower;
            let sampled_upper = curve_value(filtered_upper_curve, column);
            let sampled_lower = curve_value(filtered_lower_curve, column);
            upper.mean_gray =
                mean_amount.mul_add(sampled_upper - gain.upper.mean_gray, gain.upper.mean_gray);
            lower.mean_gray =
                mean_amount.mul_add(sampled_lower - gain.lower.mean_gray, gain.lower.mean_gray);
            output.upper[column as usize] = upper;
            output.lower[column as usize] = lower;
        }
    }
    Ok(output)
}

fn blend_record(current: &mut ExposureGain, adjacent: &ExposureGain, alpha: f32) {
    current.y_gain = alpha.mul_add(adjacent.y_gain - current.y_gain, current.y_gain);
    current.cr_gain = alpha.mul_add(adjacent.cr_gain - current.cr_gain, current.cr_gain);
    current.cb_gain = alpha.mul_add(adjacent.cb_gain - current.cb_gain, current.cb_gain);
    current.mean_gray = alpha.mul_add(adjacent.mean_gray - current.mean_gray, current.mean_gray);
}

#[expect(
    clippy::manual_midpoint,
    reason = "C++ 写的是 (a + b) * 0.5；f32::midpoint 对极小值改走 a/2 + b/2，可能差一个最低位"
)]
fn average_record(forward: &ExposureGain, backward: &ExposureGain) -> ExposureGain {
    ExposureGain {
        y_gain: (forward.y_gain + backward.y_gain) * 0.5,
        cr_gain: (forward.cr_gain + backward.cr_gain) * 0.5,
        cb_gain: (forward.cb_gain + backward.cb_gain) * 0.5,
        mean_gray: (forward.mean_gray + backward.mean_gray) * 0.5,
    }
}

/// `smoothExtendedGains` 的双向递归边界平滑。
///
/// `analysis` 提供块状态、重叠类别、分段和端点；`gains` 必须已扩展到最终水平宽度。
///
/// # Errors
///
/// 增益场与块分析不一致或块边界非法时返回 [`ErrorCode::InvalidArgument`]；尺寸超出 int32
/// 返回 [`ErrorCode::OutOfBounds`]。
pub fn smooth_exposure_extended_gains(
    gains: &mut ExposureGainField,
    analysis: &ExposureBlockAnalysis,
) -> Status {
    let output_width = gains.upper.len();
    let analysis_width = analysis.filtered_upper_curve.len();
    let block_count = analysis.blocks.len();
    if output_width == 0
        || gains.lower.len() != output_width
        || analysis_width == 0
        || analysis.filtered_lower_curve.len() != analysis_width
        || block_count == 0
        || analysis.layout.block_end_columns.len() != block_count
        || analysis.layout.boundary_segment.len() != block_count
    {
        return Err(contract_error(
            ErrorCode::InvalidArgument,
            "DJI extended-gain smoothing needs consistent fields and block analysis",
        ));
    }
    if !fits_i32(output_width) || !fits_i32(analysis_width) || !fits_i32(block_count) {
        return Err(contract_error(
            ErrorCode::OutOfBounds,
            "DJI extended-gain smoothing dimensions exceed int32",
        ));
    }
    match block_ends_valid(&analysis.layout.block_end_columns, analysis_width) {
        Ok(()) => {}
        Err(false) => {
            return Err(contract_error(
                ErrorCode::InvalidArgument,
                "DJI extended-gain smoothing block ends are invalid",
            ));
        }
        Err(true) => {
            return Err(contract_error(
                ErrorCode::InvalidArgument,
                "DJI extended-gain smoothing final block end differs from the analysis width",
            ));
        }
    }

    let mut forward_upper = gains.upper.clone();
    let mut forward_lower = gains.lower.clone();
    let mut backward_upper = gains.upper.clone();
    let mut backward_lower = gains.lower.clone();
    let scaled_width = output_width as f32 * 0.007_812_5;
    let matched_denominator = f64::from(scaled_width).max(20.0) as f32;
    let transition_denominator = f64::from(scaled_width).max(25.0) as f32;
    let matched_alpha = (-1.897_12 / matched_denominator).exp();
    let transition_alpha = (-1.609_438 / transition_denominator).exp();
    let scale = output_width as f32 / analysis_width as f32;

    let blocks = &analysis.blocks;
    let layout = &analysis.layout;
    let block_alpha = |current: usize, adjacent: usize| {
        let matched = blocks[current].strong_overlap == blocks[adjacent].strong_overlap
            && blocks[current].state == blocks[adjacent].state
            && layout.boundary_segment[current] == layout.boundary_segment[adjacent];
        if matched {
            matched_alpha
        } else {
            transition_alpha
        }
    };
    let can_smooth = |current: usize, adjacent: usize| {
        blocks[current].mean_overlap_ratio >= 0.01 && blocks[adjacent].mean_overlap_ratio >= 0.01
    };
    // 输出列数之外的端点只可能来自浮点放大的极端舍入；夹到输出宽度只为不越界。
    let signed_output_width = output_width as i32;
    let scaled_end = |block: usize| {
        if block + 1 == block_count {
            signed_output_width
        } else {
            ((scale * layout.block_end_columns[block] as f32) as i32).min(signed_output_width)
        }
    };
    let scaled_begin = |block: usize| {
        if block == 0 {
            0
        } else {
            (scale * layout.block_end_columns[block - 1] as f32) as i32
        }
    };

    for block in 0..block_count {
        let previous = if block == 0 {
            block_count - 1
        } else {
            block - 1
        };
        let begin = scaled_begin(block);
        let end = scaled_end(block);
        if !can_smooth(block, previous) || begin >= end {
            continue;
        }
        let alpha = block_alpha(block, previous);
        for column in begin..end {
            let column_index = column as usize;
            let adjacent = if column == 0 {
                output_width - 1
            } else {
                column_index - 1
            };
            let upper_adjacent = forward_upper[adjacent];
            blend_record(&mut forward_upper[column_index], &upper_adjacent, alpha);
            let lower_adjacent = forward_lower[adjacent];
            blend_record(&mut forward_lower[column_index], &lower_adjacent, alpha);
        }
    }

    for block in (0..block_count).rev() {
        let next = if block + 1 == block_count {
            0
        } else {
            block + 1
        };
        let begin = scaled_begin(block);
        let end = scaled_end(block);
        if !can_smooth(block, next) || begin >= end {
            continue;
        }
        let alpha = block_alpha(block, next);
        for column in (begin..end).rev() {
            let column_index = column as usize;
            let adjacent = if column_index + 1 == output_width {
                0
            } else {
                column_index + 1
            };
            let upper_adjacent = backward_upper[adjacent];
            blend_record(&mut backward_upper[column_index], &upper_adjacent, alpha);
            let lower_adjacent = backward_lower[adjacent];
            blend_record(&mut backward_lower[column_index], &lower_adjacent, alpha);
        }
    }

    for column in 0..output_width {
        gains.upper[column] = average_record(&forward_upper[column], &backward_upper[column]);
        gains.lower[column] = average_record(&forward_lower[column], &backward_lower[column]);
    }
    Ok(())
}

/// 完整 `Compensator::postProcessGains` 顺序：interpolateInvalidGains → deleteOutliers →
/// smoothTemporalYchannel → smoothBlockYchannel → extendGains → smoothExtendedGains。
///
/// 传入时域状态还会在首阶段前恢复上一帧 anchor 有效性向量，并只在末阶段后刷新全部历史；
/// `None` 选择 Studio 静态图/首帧行为。
///
/// # Errors
///
/// 时域 anchor 状态块数不一致返回 [`ErrorCode::InvalidArgument`]；其余透传各阶段的错误。
pub fn post_process_exposure_gains(
    gains: &mut [ExposureBlockGains],
    analysis: &mut ExposureBlockAnalysis,
    output_width: usize,
    temporal_state: Option<&mut ExposureTemporalState>,
) -> Result<ExposureGainField> {
    if let Some(state) = temporal_state.as_deref().filter(|state| state.initialized) {
        if state.previous_block_states.len() != gains.len() {
            return Err(contract_error(
                ErrorCode::InvalidArgument,
                "DJI temporal anchor-state block count is inconsistent",
            ));
        }
        analysis
            .secondary_valid
            .clone_from(&state.previous_block_states);
    }

    interpolate_invalid_exposure_gains(gains, analysis)?;
    delete_exposure_gain_outliers(gains, analysis)?;
    if let Some(state) = temporal_state.as_deref() {
        smooth_exposure_temporal_gains(gains, analysis, state)?;
    }
    smooth_exposure_block_y_channel(gains, &analysis.layout.boundary_segment)?;

    let mut extended = extend_exposure_block_gains(
        gains,
        &analysis.layout.block_end_columns,
        &analysis.filtered_upper_curve,
        &analysis.filtered_lower_curve,
        output_width,
    )?;
    smooth_exposure_extended_gains(&mut extended, analysis)?;
    if let Some(state) = temporal_state {
        refresh_exposure_temporal_state(state, gains, analysis)?;
    }
    Ok(extended)
}
