// SPDX-License-Identifier: LicenseRef-Proprietary

//! 读写像素的三个阶段：直方图前置、逐列 Y/Cr/Cb 统计与补偿内核。
//!
//! 图像视图来自 host provider：这条链要读像素，而像素的可寻址表示属于 provider，不属于
//! 配方。

use pano_contracts::ChannelOrder;
use pano_core::{ErrorCode, Result, Status};
use pano_provider_host::{ImageBuffer, ImageSpan, SharedMut, channel_index, parallel_for_rows};

use super::common::{
    ALPHA90_HALF, ALPHA99_HALF, NORMALIZED_BYTE, contract_error, cpp_clamp, cpp_clamp_i32, cpp_max,
    cpp_min, float_to_half_bits, half_add, has_alpha_channel, round_to_half,
    supported_color_format,
};
use super::{
    CompensatedPair, ExposureColumnStatistics, ExposureGain, ExposureGainField,
    ExposureHistogramColumnStatistics, ExposureHistogramPrepass, ExposureHistogramPrepassOptions,
    ExposureStatisticsOptions, MaskView,
};
use crate::exposure::{rgb_to_y_cr_cb100, y_cr_cb100_to_rgb};

/// 已校验的 RGB8/RGBA8/BGRA8 输入的物理布局。在这里解析，而不是每个样本都调用通用格式
/// 辅助函数。
fn normalized_channel(image: &ImageSpan<'_>, x: usize, y: usize, channel: usize) -> f32 {
    let order = image.descriptor.channels;
    let channels = if order == ChannelOrder::Rgb { 3 } else { 4 };
    let physical = if order == ChannelOrder::Bgra && channel < 3 {
        2 - channel
    } else {
        channel
    };
    let byte = image.data[y * image.row_stride + x * channels + physical];
    NORMALIZED_BYTE[usize::from(byte)]
}

fn histogram_luma(image: &ImageSpan<'_>, x: usize, y: usize) -> f32 {
    const RED: f32 = 0.212_6;
    const GREEN: f32 = 0.715_2;
    const BLUE: f32 = 0.072_2;
    let red = normalized_channel(image, x, y, 0);
    let green = normalized_channel(image, x, y, 1);
    let blue = normalized_channel(image, x, y, 2);
    red.mul_add(RED, green.mul_add(GREEN, blue * BLUE))
}

fn image_alpha(image: &ImageSpan<'_>, x: usize, y: usize) -> f32 {
    if !has_alpha_channel(image.descriptor.channels) {
        return 1.0;
    }
    normalized_channel(image, x, y, 3)
}

fn finite_gain(gain: &ExposureGain) -> bool {
    gain.y_gain.is_finite()
        && gain.cr_gain.is_finite()
        && gain.cb_gain.is_finite()
        && gain.mean_gray.is_finite()
}

fn validate_pair(upper: &ImageSpan<'_>, lower: &ImageSpan<'_>) -> Status {
    upper.validate()?;
    lower.validate()?;
    if upper.descriptor.width != lower.descriptor.width
        || upper.descriptor.height != lower.descriptor.height
        || upper.descriptor.channels != lower.descriptor.channels
    {
        return Err(contract_error(
            ErrorCode::InvalidArgument,
            "exposure inputs must have identical dimensions and pixel formats",
        ));
    }
    if !supported_color_format(upper.descriptor.channels) {
        return Err(contract_error(
            ErrorCode::Unsupported,
            "DJI 曝光补偿要求 RGB8、RGBA8 或 BGRA8 图像",
        ));
    }
    if i32::try_from(upper.descriptor.width).is_err()
        || i32::try_from(upper.descriptor.height).is_err()
    {
        return Err(contract_error(
            ErrorCode::OutOfBounds,
            "exposure image dimensions exceed Studio's int32 grid",
        ));
    }
    Ok(())
}

fn normalized_to_byte(value: f32) -> u8 {
    let scaled = cpp_clamp(value, 0.0, 1.0) * 255.0;
    // std::lround：四舍五入（远离零）。
    scaled.round() as u8
}

/// 一种通道顺序的物理布局：每像素分量数与 R、B 的分量号。
#[derive(Clone, Copy)]
struct PixelLayout {
    channels: usize,
    red: usize,
    blue: usize,
}

impl PixelLayout {
    fn new(order: ChannelOrder) -> Self {
        Self {
            channels: if order == ChannelOrder::Rgb { 3 } else { 4 },
            red: channel_index(order, 0),
            blue: channel_index(order, 2),
        }
    }
}

/// 每像素的补偿参数。
#[derive(Clone, Copy)]
struct PixelGain<'a> {
    gain: &'a ExposureGain,
    vertical_alpha: f32,
    device_type: i32,
}

fn compensate_pixel(
    layout: PixelLayout,
    source: &[u8],
    gain: PixelGain<'_>,
    destination: &mut [u8],
) {
    let channels = layout.channels;
    if gain.device_type == 1
        && channels == 4
        && float_to_half_bits(NORMALIZED_BYTE[usize::from(source[3])]) < ALPHA90_HALF
    {
        destination[..channels].fill(0);
        return;
    }

    let red = NORMALIZED_BYTE[usize::from(source[layout.red])];
    let green = NORMALIZED_BYTE[usize::from(source[1])];
    let blue = NORMALIZED_BYTE[usize::from(source[layout.blue])];
    let mut corrected = rgb_to_y_cr_cb100(red, green, blue);
    corrected.y = cpp_min(gain.gain.y_gain * corrected.y, 100.0);
    corrected.cr = cpp_min(gain.gain.cr_gain * corrected.cr, 100.0);
    corrected.cb = cpp_min(gain.gain.cb_gain * corrected.cb, 100.0);
    let corrected_rgb = y_cr_cb100_to_rgb(&corrected);
    let originals = [red, green, blue];
    let physical = [layout.red, 1, layout.blue];
    for logical in 0..3 {
        let original = originals[logical];
        let mixed = original + gain.vertical_alpha * (corrected_rgb[logical] - original);
        destination[physical[logical]] = normalized_to_byte(round_to_half(mixed));
    }
    if channels == 4 {
        // 每个 UNorm8 alpha 经 byte -> half -> byte 往返后都保持不变。
        destination[3] = source[3];
    }
}

/// `StatisticsHistPreShader` 的精确 CPU 形式：寻找逐列 alpha 范围、建立成对比较掩码并输出
/// Rec.709 直方图和灰度累加器。RGB 通道先像 Metal 一样收窄到 binary16。
///
/// # Errors
///
/// 图像非法、两路尺寸或格式不同、格式不是 RGB8/RGBA8/BGRA8、尺寸超出 int32、阈值非有限
/// 或掩码大小溢出时返回错误。
pub fn compute_exposure_histogram_prepass(
    upper: &ImageSpan<'_>,
    lower: &ImageSpan<'_>,
    options: &ExposureHistogramPrepassOptions,
) -> Result<ExposureHistogramPrepass> {
    const TILE_WIDTH: usize = 8;
    validate_pair(upper, lower)?;
    if !options.valid_difference_threshold.is_finite()
        || !options.masked_difference_threshold.is_finite()
    {
        return Err(contract_error(
            ErrorCode::InvalidArgument,
            "exposure histogram thresholds must be finite",
        ));
    }
    let width = upper.descriptor.width as usize;
    let image_height = upper.descriptor.height as usize;
    let Some(mask_size) = width.checked_mul(image_height) else {
        return Err(contract_error(
            ErrorCode::OutOfBounds,
            "exposure comparison mask size overflows",
        ));
    };

    let mut output = ExposureHistogramPrepass {
        width,
        height: image_height,
        mask_row_stride: width,
        comparison_mask: vec![0; mask_size],
        columns: vec![ExposureHistogramColumnStatistics::default(); width],
    };
    let height = image_height as i32;
    let mask_row_stride = output.mask_row_stride;

    // 相邻八列共享 cache line。交错扫描它们的行，但不改变任何一列按行递增的累加顺序。
    let tile_count = width.div_ceil(TILE_WIDTH);
    let columns = SharedMut::new(&mut output.columns);
    let mask = SharedMut::new(&mut output.comparison_mask);
    parallel_for_rows(tile_count, |begin, end| {
        for tile in begin..end {
            let first = tile * TILE_WIDTH;
            let last = (first + TILE_WIDTH).min(width);
            // SAFETY: 每个 tile 只访问自己的 `[first, last)` 列，`parallel_for_rows` 交出的
            // tile 区间互不重叠，所以这段切片在本次回调期间是独占的。
            let tile_columns = unsafe { columns.slice(first, last) };
            for y in 0..image_height {
                for (offset, column) in tile_columns.iter_mut().enumerate() {
                    let x = first + offset;
                    if float_to_half_bits(image_alpha(upper, x, y)) > ALPHA99_HALF {
                        column.upper_valid_height += 1;
                    }
                    if float_to_half_bits(image_alpha(lower, x, y)) > ALPHA99_HALF {
                        column.lower_valid_height += 1;
                    }
                }
            }

            let mut geometry = [(0_i32, 0_i32, 0.0_f32); TILE_WIDTH];
            for (window, column) in geometry.iter_mut().zip(tile_columns.iter()) {
                let overlap_begin = height - column.lower_valid_height;
                let upper_with_margin = column.upper_valid_height + height / -10;
                let strong_overlap = overlap_begin < upper_with_margin;
                let row_begin =
                    cpp_clamp_i32(if strong_overlap { overlap_begin } else { 0 }, 0, height);
                let row_end = cpp_clamp_i32(
                    if strong_overlap {
                        column.upper_valid_height
                    } else {
                        height
                    },
                    row_begin,
                    height,
                );
                let overlap_height =
                    (column.upper_valid_height + column.lower_valid_height - height).max(0);
                let overlap_ratio = if height > 0 {
                    overlap_height as f32 / height as f32
                } else {
                    0.0
                };
                let gap_amount = cpp_clamp(1.0 - overlap_ratio, 0.0, 0.2) * 5.0;
                let gap_half = round_to_half(gap_amount);
                let masked_half = round_to_half(options.masked_difference_threshold);
                let valid_half = round_to_half(options.valid_difference_threshold);
                // Metal 将这些步骤分别计算为 half 精度的 fsub/fmul/fadd。显式保留乘积舍入，
                // 避免把乘法和加法收缩成一次 FMA。
                let threshold_delta =
                    round_to_half(round_to_half(valid_half - masked_half) * gap_half);
                let difference_threshold = round_to_half(threshold_delta + masked_half);
                *window = (row_begin, row_end, difference_threshold);
            }

            for row in 0..height {
                for (offset, column) in tile_columns.iter_mut().enumerate() {
                    let x = first + offset;
                    let (window_begin, window_end, threshold) = geometry[offset];
                    if row < window_begin || row >= window_end {
                        continue;
                    }
                    let y = row as usize;
                    let upper_valid = float_to_half_bits(image_alpha(upper, x, y)) >= ALPHA99_HALF;
                    let lower_valid = float_to_half_bits(image_alpha(lower, x, y)) >= ALPHA99_HALF;
                    let upper_luma = if upper_valid {
                        histogram_luma(upper, x, y)
                    } else {
                        0.0
                    };
                    let lower_luma = if lower_valid {
                        histogram_luma(lower, x, y)
                    } else {
                        0.0
                    };
                    if upper_valid {
                        column.gray_info[0] += upper_luma;
                        column.gray_info[1] += 1.0;
                        let bin = ((upper_luma * 23.0 + 0.5) as i32).clamp(0, 23);
                        column.upper_histogram[bin as usize] += 1;
                    }
                    if lower_valid {
                        column.gray_info[2] += lower_luma;
                        column.gray_info[3] += 1.0;
                        let bin = ((lower_luma * 23.0 + 0.5) as i32).clamp(0, 23);
                        column.lower_histogram[bin as usize] += 1;
                    }
                    if !upper_valid || !lower_valid {
                        continue;
                    }

                    let mut maximum_difference = 0.0_f32;
                    for channel in 0..3 {
                        let difference = round_to_half(
                            normalized_channel(upper, x, y, channel)
                                - normalized_channel(lower, x, y, channel),
                        )
                        .abs();
                        maximum_difference = cpp_max(maximum_difference, difference);
                    }
                    let mut rejected = maximum_difference > threshold;
                    if !rejected {
                        const LUMA_BIAS: f32 = 0.001_000_404_4;
                        let bright = round_to_half(cpp_max(upper_luma, lower_luma) + LUMA_BIAS);
                        let dark = round_to_half(cpp_min(upper_luma, lower_luma) + LUMA_BIAS);
                        let contrast_ratio = round_to_half(bright / dark);
                        let dark_relative = round_to_half(maximum_difference / dark);
                        let bright_relative = round_to_half(maximum_difference / bright);
                        rejected = contrast_ratio > 2.2
                            || dark_relative > 1.299_804_7
                            || bright_relative > 0.300_048_83;
                    }
                    if !rejected {
                        // SAFETY: 本 tile 独占 `[first, last)` 列，`y * stride + x` 只会被
                        // 本次回调写入；下标越界时 `write` 什么都不做。
                        unsafe { mask.write(y * mask_row_stride + x, 255) };
                        column.valid_pair_count += 1;
                    }
                }
            }
        }
    });
    Ok(output)
}

/// 复现 `StatisticsYCrCbInfoShader` 的逐列原始统计缓冲区，包括 shader 的 binary16 累加。
///
/// `upper`/`lower` 必须是同尺寸 RGB8/RGBA8/BGRA8；`valid_mask` 表示 Studio 比较掩码
/// texture 的红通道。
///
/// # Errors
///
/// 图像或掩码非法、尺寸不一致、有效高度越界、块索引非法时返回错误。
pub fn compute_exposure_column_statistics(
    upper: &ImageSpan<'_>,
    lower: &ImageSpan<'_>,
    valid_mask: &MaskView<'_>,
    options: &ExposureStatisticsOptions,
) -> Result<Vec<ExposureColumnStatistics>> {
    validate_pair(upper, lower)?;
    valid_mask.validate()?;
    let width = upper.descriptor.width as usize;
    if valid_mask.width != width || valid_mask.height != upper.descriptor.height as usize {
        return Err(contract_error(
            ErrorCode::InvalidArgument,
            "exposure comparison mask dimensions differ from the images",
        ));
    }
    if options.upper_valid_height.len() != width || options.lower_valid_height.len() != width {
        return Err(contract_error(
            ErrorCode::InvalidArgument,
            "exposure statistics need two valid-height values per column",
        ));
    }
    let histogram_disabled =
        options.column_to_block.is_empty() && options.histogram_blocks.is_empty();
    if !histogram_disabled && options.column_to_block.len() != width {
        return Err(contract_error(
            ErrorCode::InvalidArgument,
            "histogram-enabled statistics need one block index per column",
        ));
    }

    let height = upper.descriptor.height as i32;
    let mut output = vec![ExposureColumnStatistics::default(); width];
    // 在分派前校验，使 worker 回调只写互相独立的列。每列的 half 累加保持原始行顺序。
    for x in 0..width {
        let upper_height = options.upper_valid_height[x];
        let lower_height = options.lower_valid_height[x];
        if upper_height < 0 || upper_height > height || lower_height < 0 || lower_height > height {
            return Err(contract_error(
                ErrorCode::InvalidArgument,
                "exposure valid height lies outside the image",
            ));
        }
        if !histogram_disabled {
            let block = options.column_to_block[x];
            if usize::try_from(block).map_or(true, |block| block >= options.histogram_blocks.len())
            {
                return Err(contract_error(
                    ErrorCode::InvalidArgument,
                    "exposure column references an invalid histogram block",
                ));
            }
        }
    }

    let shared = SharedMut::new(&mut output);
    parallel_for_rows(width, |begin, end| {
        // SAFETY: `parallel_for_rows` 交出的列区间互不重叠，这段切片在本次回调期间独占。
        let columns = unsafe { shared.slice(begin, end) };
        for (offset, stats) in columns.iter_mut().enumerate() {
            let x = begin + offset;
            let upper_height = options.upper_valid_height[x];
            let lower_height = options.lower_valid_height[x];
            let lower_begin = height - lower_height;
            let overlap_ratio = if height > 0 {
                cpp_clamp(
                    (upper_height - lower_begin) as f32 / height as f32,
                    0.0,
                    1.0,
                )
            } else {
                0.0
            };

            let mut histogram_override = false;
            if !histogram_disabled {
                let block = options.column_to_block[x] as usize;
                let info = &options.histogram_blocks[block];
                histogram_override = info.peak >= 0.99
                    && info.cosine_similarity >= 0.75
                    && (info.mean_upper - info.mean_lower).abs() < 0.3
                    && overlap_ratio > 0.95
                    && info.valid != 4;
            }

            if upper_height <= lower_begin {
                continue;
            }
            let inner_begin = lower_begin + 4;
            let inner_end = upper_height - 4;
            for row in lower_begin..upper_height {
                let y = row as usize;
                let selected =
                    valid_mask.data[y * valid_mask.row_stride + x] > 127 || histogram_override;
                if !selected {
                    continue;
                }
                let upper_valid = float_to_half_bits(image_alpha(upper, x, y)) >= ALPHA99_HALF;
                let lower_valid = float_to_half_bits(image_alpha(lower, x, y)) >= ALPHA99_HALF;

                let sample = |image: &ImageSpan<'_>, valid: bool, channel: usize| {
                    if valid {
                        normalized_channel(image, x, y, channel)
                    } else {
                        0.0
                    }
                };
                let upper_color = rgb_to_y_cr_cb100(
                    sample(upper, upper_valid, 0),
                    sample(upper, upper_valid, 1),
                    sample(upper, upper_valid, 2),
                );
                let lower_color = rgb_to_y_cr_cb100(
                    sample(lower, lower_valid, 0),
                    sample(lower, lower_valid, 1),
                    sample(lower, lower_valid, 2),
                );
                let upper_y = upper_color.y * 0.01;
                let upper_cr = upper_color.cr * 0.01;
                let upper_cb = upper_color.cb * 0.01;
                let lower_y = lower_color.y * 0.01;
                let lower_cr = lower_color.cr * 0.01;
                let lower_cb = lower_color.cb * 0.01;

                let mut accumulate = |lane: usize, luma: f32, cr: f32, cb: f32| {
                    stats.sample_count[lane] += 1;
                    stats.sum_y[lane] = half_add(stats.sum_y[lane], luma);
                    stats.sum_cr[lane] = half_add(stats.sum_cr[lane], cr);
                    stats.sum_cb[lane] = half_add(stats.sum_cb[lane], cb);
                };
                if upper_valid {
                    accumulate(0, upper_y, upper_cr, upper_cb);
                }
                if lower_valid {
                    accumulate(3, lower_y, lower_cr, lower_cb);
                }
                if upper_valid && lower_valid && row >= inner_begin && row < inner_end {
                    accumulate(1, upper_y, upper_cr, upper_cb);
                    accumulate(2, lower_y, lower_cr, lower_cb);
                }
            }
        }
    });
    Ok(output)
}

impl ExposureGainField {
    /// Check the per-column gains and optional per-row weights for a render size.
    ///
    /// # Errors
    /// Returns an error for inconsistent dimensions or non-finite values.
    pub fn validate(&self, width: usize, height: usize) -> Status {
        if self.upper.len() != width || self.lower.len() != width {
            return Err(contract_error(
                ErrorCode::InvalidArgument,
                "exposure gain field needs one record per image column",
            ));
        }
        if (!self.upper_vertical_alpha.is_empty() && self.upper_vertical_alpha.len() != height)
            || (!self.lower_vertical_alpha.is_empty() && self.lower_vertical_alpha.len() != height)
        {
            return Err(contract_error(
                ErrorCode::InvalidArgument,
                "exposure vertical alpha field needs one value per image row",
            ));
        }
        for (upper_gain, lower_gain) in self.upper.iter().zip(self.lower.iter()) {
            if !finite_gain(upper_gain) || !finite_gain(lower_gain) {
                return Err(contract_error(
                    ErrorCode::InvalidArgument,
                    "exposure gain field contains a non-finite value",
                ));
            }
        }
        if self
            .upper_vertical_alpha
            .iter()
            .any(|alpha| !alpha.is_finite())
        {
            return Err(contract_error(
                ErrorCode::InvalidArgument,
                "upper exposure alpha curve contains a non-finite value",
            ));
        }
        if self
            .lower_vertical_alpha
            .iter()
            .any(|alpha| !alpha.is_finite())
        {
            return Err(contract_error(
                ErrorCode::InvalidArgument,
                "lower exposure alpha curve contains a non-finite value",
            ));
        }

        Ok(())
    }
}

/// `CompensateSeamsShader` 的 CPU 实现。
///
/// 在 Studio Y/Cr/Cb 域应用逐列增益，按逐行 alpha 曲线混合，普通分支保留源 alpha，并输出
/// 两张同格式 8 位图。
///
/// # Errors
///
/// 图像非法、两路不一致、增益场尺寸不符或含非有限值、输出分配失败时返回错误。
pub fn apply_exposure_compensation(
    upper: &ImageSpan<'_>,
    lower: &ImageSpan<'_>,
    gains: &ExposureGainField,
) -> Result<CompensatedPair> {
    validate_pair(upper, lower)?;
    let width = upper.descriptor.width as usize;
    let height = upper.descriptor.height as usize;
    gains.validate(width, height)?;

    let descriptor = upper.descriptor;
    let mut upper_output = ImageBuffer::allocate(descriptor)?;
    let mut lower_output = ImageBuffer::allocate(descriptor)?;
    // 布局与归一化在数百万像素的循环外解析一次。
    let layout = PixelLayout::new(descriptor.channels);
    let channels = layout.channels;
    let upper_stride = upper_output.row_stride;
    let lower_stride = lower_output.row_stride;
    let upper_pixels = SharedMut::new(&mut upper_output.pixels);
    let lower_pixels = SharedMut::new(&mut lower_output.pixels);
    parallel_for_rows(height, |begin, end| {
        for y in begin..end {
            let upper_alpha = gains.upper_vertical_alpha.get(y).copied().unwrap_or(1.0);
            // 下方分支在 air.mix 前显式把缓冲区值收窄为 half；保留 AIR 模块中这一细微的
            // 不对称行为。
            let lower_alpha = gains
                .lower_vertical_alpha
                .get(y)
                .map_or(1.0, |&alpha| round_to_half(alpha));
            // SAFETY: 行区间互不重叠，每一行的输出字节只在这里被取一次。
            let upper_row = unsafe { upper_pixels.slice(y * upper_stride, (y + 1) * upper_stride) };
            // SAFETY: 同上，下路输出是另一块独立缓冲。
            let lower_row = unsafe { lower_pixels.slice(y * lower_stride, (y + 1) * lower_stride) };
            let upper_source = upper.row(y);
            let lower_source = lower.row(y);
            for x in 0..width {
                let start = x * channels;
                compensate_pixel(
                    layout,
                    &upper_source[start..start + channels],
                    PixelGain {
                        gain: &gains.upper[x],
                        vertical_alpha: upper_alpha,
                        device_type: gains.device_type,
                    },
                    &mut upper_row[start..start + channels],
                );
                compensate_pixel(
                    layout,
                    &lower_source[start..start + channels],
                    PixelGain {
                        gain: &gains.lower[x],
                        vertical_alpha: lower_alpha,
                        device_type: gains.device_type,
                    },
                    &mut lower_row[start..start + channels],
                );
            }
        }
    });
    Ok(CompensatedPair {
        upper: upper_output,
        lower: lower_output,
    })
}
