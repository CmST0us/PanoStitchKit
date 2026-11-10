// SPDX-License-Identifier: LicenseRef-Proprietary

//! 按光流把两路 RGBA16 图像对齐（warp），以及在结果上扫描 alpha 覆盖边界。
//!
//! 这是 8 位 proxy 光流之后的**高位深**路径：光流本身在 8 位代理图上算，warp 却直接作用
//! 在 16 位原图上，所以 10/12/16 位的低位都保留。
//!
//! 两个入口的采样规则不同，混用会在接缝上错开：
//!
//! - [`warp_flow_aligned_pair_rgba16`]：传统 `PISFlowAB` 路径的 warp。
//! - [`warp_ai_proxy_rgba16`]：`FlowResizeWithRGBAWarpAiFragment` 的翻译。它用逐列阈值分别
//!   限制上/下图的垂直位移，并保留 AI shader 的像素中心、右边界**单次**环绕与 Y 越界
//!   透明规则。
//!
//! `filter_vertical_alpha_edges` 是**一个**标志，但上下两路取的过滤**不同**：上图清掉底部
//! 19 行的 alpha，下图清掉顶部 20 行。这个不对称是 Studio 自拍杆残影处理的原样行为。

use pano_contracts::{Rgba16Buffer, Rgba16Span, Rgba16WarpedPair};
use pano_core::{Error, ErrorCode, Result, Status, domain};

use crate::flow_field::FlowSpan;
use crate::seam_blend::WarpedMaskBoundaries;

/// alpha 的边缘过滤。公开接口收一个 bool，因为上下两路取的过滤是固定搭配的。
#[derive(Clone, Copy, PartialEq, Eq)]
enum AlphaEdgeFilter {
    None,
    ClearBottom19,
    ClearTop20,
}

const CHANNELS: usize = 4;
const UINT16_MAXIMUM: f64 = 65535.0;

/// 光流的缩放参数。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlowWarpOptions {
    /// `FlowResizeWithRGBAWarpFragment` 的缓冲区参数。光流已用完整分辨率图像像素表示时是 1。
    pub scale_factor_w: f32,
    /// 同上，纵向。
    pub scale_factor_h: f32,
}

impl Default for FlowWarpOptions {
    fn default() -> Self {
        Self {
            scale_factor_w: 1.0,
            scale_factor_h: 1.0,
        }
    }
}

fn row_at<'a>(image: &Rgba16Span<'a>, y: usize) -> &'a [u16] {
    &image.data[y * (image.row_stride / size_of::<u16>())..]
}

/// `lround`：就近，平局远离零。
fn quantize(value: f64) -> u16 {
    value.clamp(0.0, UINT16_MAXIMUM).round() as u16
}

fn sample_flow_normalized(flow: &FlowSpan<'_>, u: f32, v: f32) -> [f32; 2] {
    let source_x = (u * flow.width as f32 - 0.5).clamp(0.0, (flow.width - 1) as f32);
    let source_y = (v * flow.height as f32 - 0.5).clamp(0.0, (flow.height - 1) as f32);
    let x0 = source_x.floor() as usize;
    let y0 = source_y.floor() as usize;
    let x1 = (x0 + 1).min(flow.width - 1);
    let y1 = (y0 + 1).min(flow.height - 1);
    let tx = source_x - x0 as f32;
    let ty = source_y - y0 as f32;
    let mut output = [0.0f32; 2];
    for (channel, value) in output.iter_mut().enumerate() {
        let at = |x: usize, y: usize| flow.values[y * flow.row_stride + x * 2 + channel];
        let top = at(x0, y0) + (at(x1, y0) - at(x0, y0)) * tx;
        let bottom = at(x0, y1) + (at(x1, y1) - at(x0, y1)) * tx;
        *value = top + (bottom - top) * ty;
    }
    output
}

fn alpha_cleared(filter: AlphaEdgeFilter, y: usize, height: usize) -> bool {
    if filter == AlphaEdgeFilter::ClearTop20 {
        return y < 20;
    }
    filter == AlphaEdgeFilter::ClearBottom19 && height >= 20 && y > height - 20
}

fn sample_image_at_center(
    image: &Rgba16Span<'_>,
    center_x: f32,
    center_y: f32,
    alpha_filter: AlphaEdgeFilter,
    destination: &mut [u16],
) {
    let pixel_x = (center_x - 0.5).clamp(0.0, (image.width - 1) as f32);
    let pixel_y = (center_y - 0.5).clamp(0.0, (image.height - 1) as f32);
    let x0 = pixel_x.floor() as usize;
    let y0 = pixel_y.floor() as usize;
    let x1 = (x0 + 1).min(image.width - 1);
    let y1 = (y0 + 1).min(image.height - 1);
    let tx = f64::from(pixel_x - x0 as f32);
    let ty = f64::from(pixel_y - y0 as f32);
    let row0 = row_at(image, y0);
    let row1 = row_at(image, y1);
    for (channel, target) in destination.iter_mut().enumerate().take(CHANNELS) {
        let at = |row: &[u16], x: usize, y: usize| {
            if channel == 3 && alpha_cleared(alpha_filter, y, image.height) {
                return 0.0;
            }
            f64::from(row[x * CHANNELS + channel])
        };
        let top = at(row0, x0, y0) + (at(row0, x1, y0) - at(row0, x0, y0)) * tx;
        let bottom = at(row1, x0, y1) + (at(row1, x1, y1) - at(row1, x0, y1)) * tx;
        *target = quantize(top + (bottom - top) * ty);
    }
}

fn validate_warp_inputs(
    upper: &Rgba16Span<'_>,
    lower: &Rgba16Span<'_>,
    flow: &FlowSpan<'_>,
    options: FlowWarpOptions,
) -> Status {
    upper.validate()?;
    lower.validate()?;
    flow.validate()?;
    if upper.width != lower.width || upper.height != lower.height {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::InvalidArgument,
            "RGBA16 flow warp 的两张输入必须具有相同尺寸",
        ));
    }
    if !options.scale_factor_w.is_finite()
        || !options.scale_factor_h.is_finite()
        || options.scale_factor_w <= 0.0
        || options.scale_factor_h <= 0.0
    {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::InvalidArgument,
            "RGBA16 flow warp 的光流缩放必须为有限正数",
        ));
    }
    if upper.width > i32::MAX as usize || upper.height > i32::MAX as usize {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::OutOfBounds,
            "RGBA16 flow warp 的图像尺寸超出 int32 安全域",
        ));
    }
    Ok(())
}

fn allocate_pair(upper: &Rgba16Span<'_>, lower: &Rgba16Span<'_>) -> Result<Rgba16WarpedPair> {
    Ok(Rgba16WarpedPair {
        upper: Rgba16Buffer::allocate(upper.width, upper.height)?,
        lower: Rgba16Buffer::allocate(lower.width, lower.height)?,
    })
}

/// AI 代理路径。`flow_thresholds` 是逐列的垂直位移上限，长度不少于图像宽度。
///
/// # Errors
///
/// 输入非法、光流或阈值非法返回 [`ErrorCode::InvalidArgument`]；阈值列数不足或尺寸超限
/// 返回 [`ErrorCode::OutOfBounds`]。
#[expect(
    clippy::needless_range_loop,
    reason = "下标同时索引多张表，与 C++ 逐字对应"
)]
pub fn warp_ai_proxy_rgba16(
    upper: &Rgba16Span<'_>,
    lower: &Rgba16Span<'_>,
    alignment: &FlowSpan<'_>,
    flow_thresholds: &[f32],
    options: FlowWarpOptions,
    filter_vertical_alpha_edges: bool,
) -> Result<Rgba16WarpedPair> {
    validate_warp_inputs(upper, lower, alignment, options)?;
    if flow_thresholds.len() < upper.width {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::OutOfBounds,
            "RGBA16 PISFlowAi proxy 的 threshold 列数不足",
        ));
    }
    let mut output = allocate_pair(upper, lower)?;
    let width = upper.width as f32;
    let height = upper.height as f32;
    let (upper_filter, lower_filter) = if filter_vertical_alpha_edges {
        (AlphaEdgeFilter::ClearBottom19, AlphaEdgeFilter::ClearTop20)
    } else {
        (AlphaEdgeFilter::None, AlphaEdgeFilter::None)
    };

    for y in 0..upper.height {
        let t = (y as f32 + 0.5) / height;
        let one_minus_t = 1.0 - t;
        for x in 0..upper.width {
            let u = (x as f32 + 0.5) / width;
            let sampled = sample_flow_normalized(alignment, u, t);
            let flow_x = sampled[0] * options.scale_factor_w;
            let flow_y = sampled[1] * options.scale_factor_h;
            let threshold = flow_thresholds[x];
            if !flow_x.is_finite()
                || !flow_y.is_finite()
                || !threshold.is_finite()
                || threshold < 0.0
            {
                return Err(Error::new(
                    domain::PLATFORM,
                    ErrorCode::InvalidArgument,
                    "RGBA16 PISFlowAi proxy 的光流或 threshold 非法",
                ));
            }
            let upper_offset = (y * upper.width + x) * CHANNELS;
            let lower_offset = (y * lower.width + x) * CHANNELS;

            let upper_delta_y = (-flow_y).min(threshold);
            let upper_center_y = (height + upper_delta_y) * t;
            if (0.0..=height).contains(&upper_center_y) {
                let mut upper_center_x = width * u + (-flow_x) * t;
                if upper_center_x > width {
                    upper_center_x += 1.0 - width;
                }
                sample_image_at_center(
                    upper,
                    upper_center_x,
                    upper_center_y,
                    upper_filter,
                    &mut output.upper.pixels[upper_offset..upper_offset + CHANNELS],
                );
            }

            let lower_delta_y = flow_y.max(-threshold);
            let lower_center_y = height * t + lower_delta_y * one_minus_t;
            if (0.0..=height).contains(&lower_center_y) {
                let mut lower_center_x = width * u + flow_x * one_minus_t;
                if lower_center_x > width {
                    lower_center_x += 1.0 - width;
                }
                sample_image_at_center(
                    lower,
                    lower_center_x,
                    lower_center_y,
                    lower_filter,
                    &mut output.lower.pixels[lower_offset..lower_offset + CHANNELS],
                );
            }
        }
    }
    Ok(output)
}

/// 传统 `PISFlowAB` 路径的 warp。
///
/// # Errors
///
/// 输入非法或光流含非有限值返回 [`ErrorCode::InvalidArgument`]；尺寸超限返回
/// [`ErrorCode::OutOfBounds`]。
pub fn warp_flow_aligned_pair_rgba16(
    upper: &Rgba16Span<'_>,
    lower: &Rgba16Span<'_>,
    upper_to_lower: &FlowSpan<'_>,
    options: FlowWarpOptions,
) -> Result<Rgba16WarpedPair> {
    validate_warp_inputs(upper, lower, upper_to_lower, options)?;
    let mut output = allocate_pair(upper, lower)?;
    let width = upper.width as f32;
    let height = upper.height as f32;

    for y in 0..upper.height {
        let t = (y as f32 + 0.5) / height;
        for x in 0..upper.width {
            let u = (x as f32 + 0.5) / width;
            let flow = sample_flow_normalized(upper_to_lower, u, t);
            if !flow[0].is_finite() || !flow[1].is_finite() {
                return Err(Error::new(
                    domain::PLATFORM,
                    ErrorCode::InvalidArgument,
                    "RGBA16 proxy 光流包含非有限值",
                ));
            }
            let upper_offset = (y * upper.width + x) * CHANNELS;
            let lower_offset = (y * lower.width + x) * CHANNELS;

            let upper_center_y = (height - options.scale_factor_h * flow[1]) * t;
            if upper_center_y >= 0.0 && upper_center_y < height {
                let mut upper_center_x = width * u - options.scale_factor_h * flow[0] * t;
                if upper_center_x < 0.0 {
                    upper_center_x += width;
                }
                if upper_center_x >= width {
                    upper_center_x -= width;
                }
                sample_image_at_center(
                    upper,
                    upper_center_x,
                    upper_center_y,
                    AlphaEdgeFilter::None,
                    &mut output.upper.pixels[upper_offset..upper_offset + CHANNELS],
                );
            }

            let one_minus_t = 1.0 - t;
            let lower_center_y = height * t + options.scale_factor_w * flow[1] * one_minus_t;
            if lower_center_y >= 0.0 && lower_center_y < height {
                let mut lower_center_x = width * u + options.scale_factor_w * flow[0] * one_minus_t;
                if lower_center_x < 0.0 {
                    lower_center_x += width;
                }
                if lower_center_x >= width {
                    lower_center_x -= width;
                }
                sample_image_at_center(
                    lower,
                    lower_center_x,
                    lower_center_y,
                    AlphaEdgeFilter::None,
                    &mut output.lower.pixels[lower_offset..lower_offset + CHANNELS],
                );
            }
        }
    }
    Ok(output)
}

/// 在 RGBA16 warp 图上扫描 0..65535 的 alpha，供高位深融合使用。Studio 在无曝光补偿时
/// 传 0.5，补偿后传 0.99。
///
/// # Errors
///
/// 输入非法、尺寸不一致或阈值越界返回 [`ErrorCode::InvalidArgument`]。
pub fn update_warped_mask_boundaries_rgba16(
    upper: &Rgba16Span<'_>,
    lower: &Rgba16Span<'_>,
    coverage_threshold: f32,
) -> Result<WarpedMaskBoundaries> {
    upper.validate()?;
    lower.validate()?;
    if upper.width != lower.width || upper.height != lower.height {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::InvalidArgument,
            "RGBA16 warp 掩码刷新要求两张同尺寸图像",
        ));
    }
    if !coverage_threshold.is_finite()
        || !(0.0..=1.0).contains(&coverage_threshold)
        || upper.height > i32::MAX as usize
    {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::InvalidArgument,
            "RGBA16 warp 掩码阈值或高度无效",
        ));
    }

    let mut output = WarpedMaskBoundaries {
        first_image_last_valid_row: vec![(upper.height - 1) as i32; upper.width],
        second_image_first_valid_row: vec![0; upper.width],
    };
    for x in 0..upper.width {
        for y in (0..lower.height).rev() {
            let alpha = (f64::from(row_at(lower, y)[x * CHANNELS + 3]) / UINT16_MAXIMUM) as f32;
            if alpha < coverage_threshold {
                output.second_image_first_valid_row[x] = (y + 1) as i32;
                break;
            }
        }
        for y in 0..upper.height {
            let alpha = (f64::from(row_at(upper, y)[x * CHANNELS + 3]) / UINT16_MAXIMUM) as f32;
            if alpha < coverage_threshold {
                output.first_image_last_valid_row[x] = if y == 0 { 0 } else { (y - 1) as i32 };
                break;
            }
        }
    }
    Ok(output)
}
