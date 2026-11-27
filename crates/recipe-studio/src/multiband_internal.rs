// SPDX-License-Identifier: LicenseRef-Proprietary

//! 融合的内部入口：接收内部的 [`View`] / [`Image`]，不做边界转换。
//!
//! NN 颜色那条链在内部就要调用融合，中间不该来回转一次表示——每转一次就多一次拷贝，而
//! 这几张图是全景尺寸的。
//!
//! 融合本体逐位复刻 Studio 的 shader，按机械变换搬运。内部沿用与光流相同的 View / Image
//! 表示，只在 [`crate::multiband`] 的公开入口与 provider 的 [`ImageSpan`] /
//! [`ImageBuffer`] 转换一次；转换函数 [`to_view`] 与 [`to_image_buffer`] 也供 NN 颜色链
//! 使用。

use pano_contracts::SampleType;
use pano_core::{Error, ErrorCode, Result, Status, domain};
use pano_provider_host::{ImageBuffer, ImageSpan, parallel_for_each_row_mut};

use crate::multiband::{DiffuseGainParams, GainTexture, MultiBandGainMaps, MultiBandOptions};
use crate::multiband_weights::{
    multi_band_low_high_weights, multi_band_seam_low_high_weights, novel_linear_master_weight,
    seam_linear_master_weight,
};
use crate::optical_flow_image::{Image, View, channel_count, has_alpha, logical_channel_index};

/// 字面值来自 `FlowBlender` 的 `MPSImageConvolution` 构造器。这里刻意不从 sigma 重新生成：
/// Studio 保存的是已舍入十进制系数，其和为 0.9999949988，并非 1。
#[rustfmt::skip]
const DJI_GAUSSIAN_5X5: [f32; 25] = [
    0.002_969, 0.013_306, 0.021_938, 0.013_306, 0.002_969,
    0.013_306, 0.059_634, 0.098_320, 0.059_634, 0.013_306,
    0.021_938, 0.098_320, 0.162_103, 0.098_320, 0.021_938,
    0.013_306, 0.059_634, 0.098_320, 0.059_634, 0.013_306,
    0.002_969, 0.013_306, 0.021_938, 0.013_306, 0.002_969,
];

type Float4 = [f32; 4];

fn error(code: ErrorCode, message: &str) -> Error {
    Error::new(domain::CONTRACTS, code, message)
}

/// C 的 `fmin(fmax(value, low), high)`。
fn clamp_float(value: f32, low: f32, high: f32) -> f32 {
    value.max(low).min(high)
}

/// 最终一次 `UNorm8` 写入：`std::lround(std::clamp(value, 0, 1) * 255)`。
fn quantize_unorm8(value: f32) -> u8 {
    (value.clamp(0.0, 1.0) * 255.0).round() as u8
}

fn gaussian5x5_channels<const CHANNELS: usize>(image: &View<'_>) -> Vec<u8> {
    let width = image.width;
    let mut output = vec![0_u8; width * image.height * CHANNELS];
    let last_x = width as i64 - 1;
    let last_y = image.height as i64 - 1;
    // 精确的 UNorm8 除法，每个 tap 复用（不是倒数近似）。
    let mut normalized = [0.0_f32; 256];
    for (index, value) in normalized.iter_mut().enumerate() {
        *value = index as f32 / 255.0;
    }
    // 夹取与跨度计算只取决于列或行，与通道和 tap 值无关；复用它们不改变浮点顺序。
    let columns: Vec<[usize; 5]> = (0..width)
        .map(|x| {
            core::array::from_fn(|k| (x as i64 + k as i64 - 2).clamp(0, last_x) as usize * CHANNELS)
        })
        .collect();

    // 各行相互独立，保留原有 25 tap 的累加顺序。
    parallel_for_each_row_mut(
        &mut output,
        width * CHANNELS,
        image.height,
        |y, destination| {
            let rows: [&[u8]; 5] = core::array::from_fn(|k| {
                let sy = (y as i64 + k as i64 - 2).clamp(0, last_y) as usize;
                image.row(sy)
            });
            for (pixel, column) in destination.chunks_exact_mut(CHANNELS).zip(&columns) {
                // 各通道独立累加；固定通道数允许 SIMD 而不重排 25 个空间 tap。
                let mut sums = [0.0_f32; CHANNELS];
                let mut kernel_index = 0;
                for row in &rows {
                    for &offset in column {
                        let weight = DJI_GAUSSIAN_5X5[kernel_index];
                        kernel_index += 1;
                        let source = &row[offset..offset + CHANNELS];
                        for (sum, &byte) in sums.iter_mut().zip(source) {
                            *sum += normalized[usize::from(byte)] * weight;
                        }
                    }
                }
                // 在 8 位 SDK 路径中，Studio 的 MPS 卷积目标与 warp 输入使用相同 UNorm 格式。
                // 因此片元阶段采样到的是已按 8 位舍入的低频，而不是累加器的完整精度。
                for (target, sum) in pixel.iter_mut().zip(sums) {
                    *target = (sum.clamp(0.0, 1.0) * 255.0).round() as u8;
                }
            }
        },
    );
    output
}

/// 卷积后的低频已经是 UNorm8。存这些字节，再在使用处做同样的 float / 255，避免用四字节
/// 存一个只有 256 种取值的量。
fn gaussian5x5(image: &View<'_>) -> Vec<u8> {
    match channel_count(image.format) {
        1 => gaussian5x5_channels::<1>(image),
        3 => gaussian5x5_channels::<3>(image),
        _ => gaussian5x5_channels::<4>(image),
    }
}

fn sample_gain_texture(texture: &GainTexture, u: f32, v: f32) -> Float4 {
    let sample_x = u * texture.width as f32 - 0.5;
    let sample_y = v * texture.height as f32 - 0.5;
    let floor_x = sample_x.floor();
    let floor_y = sample_y.floor();
    let x0_raw = floor_x as i64;
    let y0_raw = floor_y as i64;
    let last_x = texture.width as i64 - 1;
    let last_y = texture.height as i64 - 1;
    let x0 = x0_raw.clamp(0, last_x) as usize;
    let x1 = (x0_raw + 1).clamp(0, last_x) as usize;
    let y0 = y0_raw.clamp(0, last_y) as usize;
    let y1 = (y0_raw + 1).clamp(0, last_y) as usize;
    let tx = sample_x - floor_x;
    let ty = sample_y - floor_y;
    let p00 = &texture.pixels[y0 * texture.width + x0];
    let p10 = &texture.pixels[y0 * texture.width + x1];
    let p01 = &texture.pixels[y1 * texture.width + x0];
    let p11 = &texture.pixels[y1 * texture.width + x1];
    core::array::from_fn(|channel| {
        let top = p00[channel] + (p10[channel] - p00[channel]) * tx;
        let bottom = p01[channel] + (p11[channel] - p01[channel]) * tx;
        top + (bottom - top) * ty
    })
}

fn diffuse_gain_stack(
    texture: &GainTexture,
    params: &DiffuseGainParams,
    u: f32,
    combined_y: f32,
    upper: bool,
    additive: bool,
) -> Float4 {
    let leading_rows = if upper {
        params.top_rows
    } else {
        params.bottom_rows
    };
    let trailing_rows = if upper {
        params.bottom_rows
    } else {
        params.top_rows
    };
    let seam_height = params.seam_height as f32;
    let mut sample_v = 0.5 / seam_height;
    let mut amount = 0.0_f32;
    let mut diffuse = false;

    if combined_y < leading_rows as f32 {
        if leading_rows > 1 {
            let denominator = (leading_rows - 1) as f32;
            amount = (denominator - combined_y) / denominator;
        } else {
            // AIR 对两组环绕堆叠采用不对称的回退值。
            amount = if upper { 1.0 } else { 0.0 };
        }
        if upper {
            amount *= params.fraction_at_end;
        }
        amount = clamp_float(amount, 0.0, 1.0);
        diffuse = true;
    } else if combined_y < seam_height + leading_rows as f32 {
        sample_v = (combined_y + 0.5 - leading_rows as f32) / seam_height;
    } else {
        if trailing_rows > 1 {
            amount = (combined_y - seam_height - leading_rows as f32) / (trailing_rows - 1) as f32;
            amount = clamp_float(amount, 0.0, 1.0);
        }
        if !upper {
            amount *= params.fraction_at_end;
            amount = clamp_float(amount, 0.0, 1.0);
        }
        sample_v = (seam_height - 0.5) / seam_height;
        diffuse = true;
    }

    let mut gain = sample_gain_texture(texture, u, sample_v);
    if diffuse {
        gain = crate::multiband::apply_diffuse_gain(
            &gain,
            amount,
            params.chroma_ratio,
            if additive { 0 } else { params.gain_mode },
        );
    }
    gain
}

fn corrected_gain_pixel(
    source: &Float4,
    gain: &Float4,
    add: &Float4,
    multiplicative: bool,
    gaussian: bool,
    source_valid: bool,
) -> Float4 {
    let valid = if source_valid { 1.0 } else { 0.0 };
    let mut output = *source;
    for channel in 0..3 {
        let candidate = if multiplicative {
            add[channel] + source[channel] * gain[channel]
        } else {
            source[channel] + gain[channel]
        };
        output[channel] = clamp_float(
            source[channel] + (candidate - source[channel]) * valid,
            0.0,
            1.0,
        );
    }
    output[3] = if gaussian { 1.0 } else { source[3] };
    output
}

/// 四张增益堆叠在当前像素处的采样：上方、下方乘数（或加法值）与两张加法图。
struct GainSamples {
    upper_gain: Float4,
    lower_gain: Float4,
    upper_add: Float4,
    lower_add: Float4,
}

fn sample_gains(
    gain_maps: &MultiBandGainMaps,
    diffuse: &DiffuseGainParams,
    u: f32,
    combined_y: f32,
    multiplicative: bool,
) -> GainSamples {
    const ZERO_ADD: Float4 = [0.0, 0.0, 0.0, 1.0];
    GainSamples {
        upper_gain: diffuse_gain_stack(&gain_maps.upper, diffuse, u, combined_y, true, false),
        lower_gain: diffuse_gain_stack(&gain_maps.lower, diffuse, u, combined_y, false, false),
        upper_add: if multiplicative {
            diffuse_gain_stack(&gain_maps.upper_add, diffuse, u, combined_y, true, true)
        } else {
            ZERO_ADD
        },
        lower_add: if multiplicative {
            diffuse_gain_stack(&gain_maps.lower_add, diffuse, u, combined_y, false, true)
        } else {
            ZERO_ADD
        },
    }
}

fn validate_diffuse(diffuse: &DiffuseGainParams) -> Status {
    if diffuse.seam_height <= 0
        || diffuse.top_rows < 0
        || diffuse.bottom_rows < 0
        || diffuse.combined_height <= 0
        || !diffuse.fraction_at_end.is_finite()
        || !diffuse.chroma_ratio.is_finite()
    {
        return Err(error(
            ErrorCode::InvalidArgument,
            "DiffuseGainParams contains invalid dimensions or values",
        ));
    }
    Ok(())
}

fn dimensions_overflow(image: &View<'_>) -> bool {
    image.width > i32::MAX as usize
        || image.height > i32::MAX as usize
        || image.width > usize::MAX / image.height
}

fn validate_gain_blend_common(
    image_l: &View<'_>,
    image_r: &View<'_>,
    image_l_last_valid_row: &[i32],
    image_r_first_valid_row: &[i32],
    gain_maps: &MultiBandGainMaps,
    diffuse: &DiffuseGainParams,
) -> Status {
    image_l.validate()?;
    image_r.validate()?;
    if image_l.width != image_r.width
        || image_l.height != image_r.height
        || image_l.format != image_r.format
        || !has_alpha(image_l.format)
    {
        return Err(error(
            ErrorCode::InvalidArgument,
            "DJI 增益融合要求两张同尺寸、同格式且带 alpha 的四通道 warp 图像",
        ));
    }
    if dimensions_overflow(image_l)
        || image_l_last_valid_row.len() != image_l.width
        || image_r_first_valid_row.len() != image_l.width
    {
        return Err(error(
            ErrorCode::InvalidArgument,
            "DJI gain blend dimensions or mask boundaries are invalid",
        ));
    }
    validate_diffuse(diffuse)?;
    let seam_height = diffuse.seam_height as usize;
    gain_maps.upper.validate()?;
    gain_maps.lower.validate()?;
    if gain_maps.upper.height != seam_height || gain_maps.lower.height != seam_height {
        return Err(error(
            ErrorCode::InvalidArgument,
            "gain texture height differs from DiffuseGainParams seamHeight",
        ));
    }
    if diffuse.gain_mode == 2 {
        gain_maps.upper_add.validate()?;
        gain_maps.lower_add.validate()?;
        if gain_maps.upper_add.height != seam_height || gain_maps.lower_add.height != seam_height {
            return Err(error(
                ErrorCode::InvalidArgument,
                "additive gain texture height differs from seamHeight",
            ));
        }
    }
    Ok(())
}

/// 读出一个像素的逻辑 RGBA 并归一化到 0..1。
fn read_normalized(
    row: &[u8],
    offset: usize,
    format: crate::optical_flow_image::PixelFormat,
) -> Float4 {
    core::array::from_fn(|logical| {
        f32::from(row[offset + logical_channel_index(format, logical)]) / 255.0
    })
}

fn blend_linear_with_gain_impl(
    image_l: &View<'_>,
    image_r: &View<'_>,
    image_l_last_valid_row: &[i32],
    image_r_first_valid_row: &[i32],
    seam_y: Option<&[i32]>,
    gain_maps: &MultiBandGainMaps,
    diffuse: &DiffuseGainParams,
) -> Result<Image> {
    const CHANNELS: usize = 4;

    validate_gain_blend_common(
        image_l,
        image_r,
        image_l_last_valid_row,
        image_r_first_valid_row,
        gain_maps,
        diffuse,
    )?;
    if seam_y.is_some_and(|seam| seam.len() != image_l.width) {
        return Err(error(
            ErrorCode::InvalidArgument,
            "DJI seam gain blend needs one seam row per image column",
        ));
    }

    let mut output = Image::allocate(image_l.width, image_l.height, image_l.format)?;
    let multiplicative = diffuse.gain_mode == 2;
    let format = image_l.format;

    for y in 0..image_l.height {
        let row_l = image_l.row(y);
        let row_r = image_r.row(y);
        let destination = output.row_mut(y);
        let v = (y as f32 + 0.5) / image_l.height as f32;
        let combined_y = diffuse.combined_height as f32 * v;
        for x in 0..image_l.width {
            let u = (x as f32 + 0.5) / image_l.width as f32;
            let gains = sample_gains(gain_maps, diffuse, u, combined_y, multiplicative);

            let offset = x * CHANNELS;
            let source_l = read_normalized(row_l, offset, format);
            let source_r = read_normalized(row_r, offset, format);
            let corrected_l = corrected_gain_pixel(
                &source_l,
                &gains.upper_gain,
                &gains.upper_add,
                multiplicative,
                false,
                source_l[3] >= 0.001,
            );
            let corrected_r = corrected_gain_pixel(
                &source_r,
                &gains.lower_gain,
                &gains.lower_add,
                multiplicative,
                false,
                source_r[3] >= 0.001,
            );
            let master_weight = match seam_y {
                None => novel_linear_master_weight(
                    image_l_last_valid_row[x],
                    image_r_first_valid_row[x],
                    image_l.height,
                    y,
                ),
                Some(seam) => seam_linear_master_weight(
                    image_l_last_valid_row[x],
                    image_r_first_valid_row[x],
                    seam[x],
                    image_l.height,
                    y,
                ),
            };
            for logical_channel in 0..3 {
                let value = corrected_l[logical_channel]
                    + (corrected_r[logical_channel] - corrected_l[logical_channel]) * master_weight;
                let physical_channel = logical_channel_index(format, logical_channel);
                destination[offset + physical_channel] = quantize_unorm8(value);
            }
            destination[offset + 3] = 255;
        }
    }
    Ok(output)
}

/// [`crate::multiband::blend_multi_band_low_high`] 的内部入口。
///
/// # Errors
///
/// 视图非法、两路尺寸或格式不同、尺寸溢出、边界或 seam 数组长度不符、`band_step` 非正时
/// 返回错误。
pub fn blend_multi_band_low_high_from_views(
    image_l: &View<'_>,
    image_r: &View<'_>,
    image_l_last_valid_row: &[i32],
    image_r_first_valid_row: &[i32],
    options: &MultiBandOptions,
) -> Result<Image> {
    image_l.validate()?;
    image_r.validate()?;
    if image_l.width != image_r.width
        || image_l.height != image_r.height
        || image_l.format != image_r.format
    {
        return Err(error(
            ErrorCode::InvalidArgument,
            "DJI multiband inputs must have identical dimensions and formats",
        ));
    }
    if dimensions_overflow(image_l) {
        return Err(error(
            ErrorCode::OutOfBounds,
            "DJI multiband image dimensions overflow",
        ));
    }
    if image_l_last_valid_row.len() != image_l.width
        || image_r_first_valid_row.len() != image_l.width
        || (!options.seam_y.is_empty() && options.seam_y.len() != image_l.width)
    {
        return Err(error(
            ErrorCode::InvalidArgument,
            "DJI multiband blend needs one mask boundary and optional seam per column",
        ));
    }
    if options.band_step <= 0 {
        return Err(error(
            ErrorCode::InvalidArgument,
            "DJI multiband band_step must be positive",
        ));
    }

    let channels = channel_count(image_l.format);
    let width = image_l.width;
    let height = image_l.height;
    let pixel_count = width * height;
    if pixel_count > usize::MAX / channels {
        return Err(error(
            ErrorCode::OutOfBounds,
            "DJI multiband channel count overflows",
        ));
    }

    let gaussian_l = gaussian5x5(image_l);
    let gaussian_r = gaussian5x5(image_r);
    let mut output = Image::allocate(width, height, image_l.format)?;
    let row_stride = output.row_stride;

    parallel_for_each_row_mut(&mut output.pixels, row_stride, height, |y, destination| {
        let row_l = image_l.row(y);
        let row_r = image_r.row(y);
        for x in 0..width {
            let weights = if options.seam_y.is_empty() {
                multi_band_low_high_weights(
                    image_l_last_valid_row[x],
                    image_r_first_valid_row[x],
                    height,
                    y,
                    options.band_step,
                )
            } else {
                multi_band_seam_low_high_weights(
                    image_l_last_valid_row[x],
                    image_r_first_valid_row[x],
                    options.seam_y[x],
                    height,
                    y,
                    options.band_step,
                )
            };
            let low_l_weight = 1.0 - weights.low_image_r;
            let high_l_weight = 1.0 - weights.high_image_r;
            let image_offset = (y * width + x) * channels;
            let row_offset = x * channels;
            for channel in 0..channels {
                let low_l = f32::from(gaussian_l[image_offset + channel]) / 255.0;
                let low_r = f32::from(gaussian_r[image_offset + channel]) / 255.0;
                let high_l = f32::from(row_l[row_offset + channel]) / 255.0 - low_l;
                let high_r = f32::from(row_r[row_offset + channel]) / 255.0 - low_r;
                let low = low_l * low_l_weight + low_r * weights.low_image_r;
                let high = high_l * high_l_weight + high_r * weights.high_image_r;
                let value = low + high * weights.high_frequency_scale;
                destination[row_offset + channel] = quantize_unorm8(value);
            }
        }
    });
    Ok(output)
}

/// [`crate::multiband::blend_multi_band_with_gain`] 的内部入口。
///
/// # Errors
///
/// 视图非法、不是带 alpha 的同格式四通道、尺寸或边界或 `band_step` 无效、扩散参数或
/// 增益图不自洽时返回错误。
pub fn blend_multi_band_with_gain_from_views(
    image_l: &View<'_>,
    image_r: &View<'_>,
    image_l_last_valid_row: &[i32],
    image_r_first_valid_row: &[i32],
    gain_maps: &MultiBandGainMaps,
    diffuse: &DiffuseGainParams,
    band_step: i32,
) -> Result<Image> {
    const CHANNELS: usize = 4;

    image_l.validate()?;
    image_r.validate()?;
    if image_l.width != image_r.width
        || image_l.height != image_r.height
        || image_l.format != image_r.format
        || !has_alpha(image_l.format)
    {
        return Err(error(
            ErrorCode::InvalidArgument,
            "DJI 增益多频融合要求两张同尺寸、同格式且带 alpha 的四通道 warp 图像",
        ));
    }
    if dimensions_overflow(image_l)
        || image_l_last_valid_row.len() != image_l.width
        || image_r_first_valid_row.len() != image_l.width
        || band_step <= 0
    {
        return Err(error(
            ErrorCode::InvalidArgument,
            "DJI gain multiband dimensions, boundaries, or band step are invalid",
        ));
    }
    validate_diffuse(diffuse)?;
    let seam_height = diffuse.seam_height as usize;
    gain_maps.upper.validate()?;
    gain_maps.lower.validate()?;
    if gain_maps.upper.height != seam_height || gain_maps.lower.height != seam_height {
        return Err(error(
            ErrorCode::InvalidArgument,
            "multiplicative/additive gain stack height differs from seamHeight",
        ));
    }
    let multiplicative = diffuse.gain_mode == 2;
    if multiplicative {
        gain_maps.upper_add.validate()?;
        gain_maps.lower_add.validate()?;
        if gain_maps.upper_add.height != seam_height || gain_maps.lower_add.height != seam_height {
            return Err(error(
                ErrorCode::InvalidArgument,
                "additive gain stack height differs from seamHeight",
            ));
        }
    }

    let gaussian_l = gaussian5x5(image_l);
    let gaussian_r = gaussian5x5(image_r);
    let mut output = Image::allocate(image_l.width, image_l.height, image_l.format)?;
    let format = image_l.format;

    for y in 0..image_l.height {
        let row_l = image_l.row(y);
        let row_r = image_r.row(y);
        let destination = output.row_mut(y);
        let v = (y as f32 + 0.5) / image_l.height as f32;
        let combined_y = diffuse.combined_height as f32 * v;
        for x in 0..image_l.width {
            let u = (x as f32 + 0.5) / image_l.width as f32;
            let gains = sample_gains(gain_maps, diffuse, u, combined_y, multiplicative);

            let row_offset = x * CHANNELS;
            let image_offset = (y * image_l.width + x) * CHANNELS;
            let source_l = read_normalized(row_l, row_offset, format);
            let source_r = read_normalized(row_r, row_offset, format);
            let low_l = read_normalized(&gaussian_l, image_offset, format);
            let low_r = read_normalized(&gaussian_r, image_offset, format);
            let valid_l = source_l[3] >= 0.001;
            let valid_r = source_r[3] >= 0.001;
            let corrected_l = corrected_gain_pixel(
                &source_l,
                &gains.upper_gain,
                &gains.upper_add,
                multiplicative,
                false,
                valid_l,
            );
            let corrected_r = corrected_gain_pixel(
                &source_r,
                &gains.lower_gain,
                &gains.lower_add,
                multiplicative,
                false,
                valid_r,
            );
            let corrected_low_l = corrected_gain_pixel(
                &low_l,
                &gains.upper_gain,
                &gains.upper_add,
                multiplicative,
                true,
                valid_l,
            );
            let corrected_low_r = corrected_gain_pixel(
                &low_r,
                &gains.lower_gain,
                &gains.lower_add,
                multiplicative,
                true,
                valid_r,
            );

            let weights = multi_band_low_high_weights(
                image_l_last_valid_row[x],
                image_r_first_valid_row[x],
                image_l.height,
                y,
                band_step,
            );
            for logical_channel in 0..CHANNELS {
                let high_l = corrected_l[logical_channel] - corrected_low_l[logical_channel];
                let high_r = corrected_r[logical_channel] - corrected_low_r[logical_channel];
                let high = high_l * (1.0 - weights.high_image_r) + high_r * weights.high_image_r;
                let low = corrected_low_l[logical_channel] * (1.0 - weights.low_image_r)
                    + corrected_low_r[logical_channel] * weights.low_image_r;
                let value = low + high * weights.high_frequency_scale;
                let physical_channel = logical_channel_index(format, logical_channel);
                destination[row_offset + physical_channel] = quantize_unorm8(value);
            }
        }
    }
    Ok(output)
}

/// [`crate::multiband::blend_novel_linear_with_gain`] 的内部入口。
///
/// # Errors
///
/// 视图、边界、扩散参数或增益图不自洽时返回错误。
pub fn blend_novel_linear_with_gain_from_views(
    image_l: &View<'_>,
    image_r: &View<'_>,
    image_l_last_valid_row: &[i32],
    image_r_first_valid_row: &[i32],
    gain_maps: &MultiBandGainMaps,
    diffuse: &DiffuseGainParams,
) -> Result<Image> {
    blend_linear_with_gain_impl(
        image_l,
        image_r,
        image_l_last_valid_row,
        image_r_first_valid_row,
        None,
        gain_maps,
        diffuse,
    )
}

/// [`crate::multiband::blend_seam_linear_with_gain`] 的内部入口。
///
/// # Errors
///
/// 视图、边界、seam、扩散参数或增益图不自洽时返回错误。
pub fn blend_seam_linear_with_gain_from_views(
    image_l: &View<'_>,
    image_r: &View<'_>,
    image_l_last_valid_row: &[i32],
    image_r_first_valid_row: &[i32],
    seam_y: &[i32],
    gain_maps: &MultiBandGainMaps,
    diffuse: &DiffuseGainParams,
) -> Result<Image> {
    blend_linear_with_gain_impl(
        image_l,
        image_r,
        image_l_last_valid_row,
        image_r_first_valid_row,
        Some(seam_y),
        gain_maps,
        diffuse,
    )
}

/// 内部图像转成 provider 的 8 bit 缓冲，移交像素存储。
#[must_use]
pub fn to_image_buffer(image: Image) -> ImageBuffer {
    let mut output = ImageBuffer::default();
    output.descriptor.width = image.width as u32;
    output.descriptor.height = image.height as u32;
    output.descriptor.sample = SampleType::Unorm8;
    output.descriptor.channels = image.format;
    output.descriptor.has_alpha = has_alpha(image.format);
    output.row_stride = image.row_stride;
    output.pixels = image.pixels;
    output
}

/// provider 视图转成内部视图。
///
/// # Errors
///
/// 视图非法时返回其校验错误；不是 8 bit 时返回 [`ErrorCode::Unsupported`]。
pub fn to_view<'a>(span: &ImageSpan<'a>) -> Result<View<'a>> {
    span.validate()?;
    if span.descriptor.sample != SampleType::Unorm8 {
        return Err(error(ErrorCode::Unsupported, "融合只实现了 8 bit 输入"));
    }
    Ok(View {
        data: span.data,
        width: span.descriptor.width as usize,
        height: span.descriptor.height as usize,
        row_stride: span.row_stride,
        format: span.descriptor.channels,
    })
}
