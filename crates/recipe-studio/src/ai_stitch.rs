// SPDX-License-Identifier: LicenseRef-Proprietary

//! AI 光流对齐的拼接编排。
//!
//! 与 [`crate::flow_stitch`] 那条的差别不止“换了个估流器”，还多两件事：
//!
//! 1. **它先往里裁一层。** 输入是 `Hwide`，推理与融合都只在中间的 `core` 上做，上下两块
//!    `cap` 最后原样回填。裁多少由两个原始 `f32` 比例决定，而那两个比例同时参与**两层不同
//!    精度**的计算——[`crate::studio_dispatch::calculate_seam_geometry`] 用它们近似提取
//!    `Hwide`，这里再按原始 `f32` 算 `core`。两处用同一对比例、不同的算法，不能互相替代。
//! 2. **它自己找接缝。** 动态 seam 由光流网格上的动态规划求出，再精确放大回 `core` 的尺寸。
//!    只有 seam 系列的融合模式读它。
//!
//! ## cap 的方向是固定的
//!
//! 输出永远是「upper 的头部 + 融合好的 core + lower 的尾部」，无论 top 与 bottom 谁大。
//! 按比例去交换这个方向会让画面上下颠倒地拼接，而尺寸仍然对得上。
//!
//! ## 没有 `is_dynamic`
//!
//! 产品的 `aiStitchSeams` 每次都在 AI warp 之后刷新边界，没有静态边界那条路。这里照样不
//! 提供——加一个“沿用上次边界”的开关等于发明产品没有的行为。

use std::sync::{Arc, LazyLock};

use pano_contracts::{ChannelOrder, bytes_per_pixel};
use pano_core::profile::ProfileScope;
use pano_core::{Error, ErrorCode, Result, domain};
use pano_provider_host::seam_blend::{
    WarpedMaskBoundaries, blend_compensated_seam, studio_compensated_seam_blend,
};
use pano_provider_host::{CompensationDevice, ImageBuffer, ImageSpan};

use crate::ai_compensation::{AiCompensationAnalyzing, AiCompensationFrame};
use crate::ai_flow::{
    AI_FLOW_INPUT_HEIGHT, AI_FLOW_INPUT_WIDTH, AiFlowOptions, AiFlowResult, AiTemporalState,
    estimate_ai_flow, warp_ai_result_aligned_pair,
};
use crate::ai_images::{AiImageProcessing, owned_ai_warped_views};
use crate::dynamic_seam::{DynamicSeamFinder, MaskSpan};
use crate::exposure_field::{
    ExposureGainField, ExposurePipelineOptions, apply_exposure_compensation,
    compute_exposure_gain_field,
};
use crate::optical_flow::{FlowWarpedPair, update_warped_mask_boundaries};
use crate::pano_mesh::DualLensCalibration;
use crate::panorama_remap::{RemapOptions, build_panorama_remap, render_remap_views};
use crate::seam::upscale_seam_precise;
use crate::stitch::{
    SeamCrop, approximate_seam_crop, blend_warped_by_mode, compose_panorama_from_seam,
    translate_mask_boundaries,
};
use crate::studio_dispatch::{SeamGeometryOptions, calculate_seam_geometry};
use crate::view_hold::ViewHoldOptions;
use crate::warped_blend::{BlendMode, BlendOptions};

/// `core` 与 `cap` 的高度。比例相等时没有 `cap`，输出高度等于输入。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AiRuntimeSeamGeometry {
    /// 核心区高度。
    pub core_height: usize,
    /// 单侧原样回填的 cap 高度。
    pub cap_height: usize,
    /// 回填后的输出总高度。
    pub output_height: usize,
}

/// AI 光流拼接选项。
pub struct AiFlowStitchOptions<'a> {
    /// AI 光流估计选项。
    pub flow: AiFlowOptions,
    /// 顶部裁剪比例（必须 >= 1）。
    pub seam_crop_ratio_top: f32,
    /// 底部裁剪比例（必须 >= 1）。
    pub seam_crop_ratio_bottom: f32,
    /// 接缝内侧比例。
    pub seam_inner_ratio: f32,
    /// 跨帧时序状态（可选）。
    pub temporal_state: Option<&'a mut AiTemporalState>,
    /// 视频可复用同一个 finder 以保留帧间约束；为空时单帧调用自建一个无历史的。
    pub seam_finder: Option<&'a mut DynamicSeamFinder>,
    /// 产品默认进 `NovelLinearBlendWithSeam`；`DEVICE_TYPE` 4 且开了低级颜色调整时上层分派会
    /// 改成 `SeamLinearAiColor`。
    pub blend: BlendOptions,
    /// 外部提供的曝光增益场（可选）。
    pub exposure_gains: Option<&'a ExposureGainField>,
    /// 是否在内部求解并应用曝光增益补偿。
    pub compensate: bool,
    /// 曝光增益场求解管线选项。
    pub exposure: ExposurePipelineOptions<'a>,
    /// 产品 OQ101 那条路的补偿：逐列 CPST + 边缘，**在融合循环里**做，不是先校正两张图再融合。
    pub column_compensation: Option<&'a mut dyn AiCompensationAnalyzing>,
    /// 参考实现的 `device_type`：OQ101 传 2（[`CompensationDevice::KeepTranslucent`]）。
    pub compensation_device: CompensationDevice,
    /// `NNColor` 那条路由跳过普通补偿，但仍按“已补偿”用 0.99 阈值。只供上层分派。
    pub compensated_coverage_without_exposure_gains: bool,
    /// AI 图像准备、变形与融合加速后端（可选）。
    pub images: Option<Arc<dyn AiImageProcessing>>,
}

impl Default for AiFlowStitchOptions<'_> {
    fn default() -> Self {
        Self {
            flow: AiFlowOptions::default(),
            seam_crop_ratio_top: 1.0,
            seam_crop_ratio_bottom: 1.0,
            seam_inner_ratio: 0.1,
            temporal_state: None,
            seam_finder: None,
            blend: BlendOptions {
                mode: BlendMode::SeamLinear,
                master_gain: 1.0,
                slave_gain: 1.0,
                seam_row: Vec::new(),
                multiband_step: 2,
            },
            exposure_gains: None,
            compensate: false,
            exposure: ExposurePipelineOptions::default(),
            column_compensation: None,
            compensation_device: CompensationDevice::KeepTranslucent,
            compensated_coverage_without_exposure_gains: false,
            images: None,
        }
    }
}

/// [`stitch_ai_flow_seams`] 与 [`stitch_ai_flow_seams_with_flow`] 的结果。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AiFlowSeamStitchResult {
    /// 融合并回填 cap 后的 seam 图像。
    pub seam: ImageBuffer,
    /// 走了 CPST 那条路时，本帧那一次分析的**两个**产物都在这里：融合已经用掉了参数那一半，
    /// 七张表要交给柱面那一步。没走那条路时是 `None`。
    pub compensation: Option<AiCompensationFrame>,
    /// 光流与下面两项来自 core 域；边界与路径已平移到最终 seam 的坐标系。
    pub flow: AiFlowResult,
    /// 平移到最终 seam 坐标系的覆盖边界。
    pub boundaries: WarpedMaskBoundaries,
    /// 平移到最终 seam 坐标系的逐列接缝行号。
    pub seam_row: Vec<i32>,
}

/// [`stitch_dual_fisheye_with_ai_flow`] 的结果。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AiFlowStitchResult {
    /// 合成后的全景图。
    pub panorama: ImageBuffer,
    /// AI 光流结果。
    pub flow: AiFlowResult,
    /// 已换算到完整全景坐标系的覆盖边界。
    pub boundaries: WarpedMaskBoundaries,
    /// 已换算到完整全景坐标系的逐列接缝。
    pub seam_row: Vec<i32>,
    /// seam 带在全景中的起始行。
    pub seam_crop_y: usize,
    /// seam 带高度。
    pub seam_crop_height: usize,
}

fn make_error(code: ErrorCode, message: &'static str) -> Error {
    Error::new(domain::CONTRACTS, code, message)
}

const fn blend_uses_seam(mode: BlendMode) -> bool {
    matches!(
        mode,
        BlendMode::SeamLinear | BlendMode::SeamLinearAiColor | BlendMode::MultibandSeamLowHigh
    )
}

/// 把一张图的 alpha 取出来、缩放成光流网格大小的有效性掩码。
/// 不带 alpha 的输入视为**全有效**——而不是全无效：产品的 RGB 输入没有掩码概念。
fn resize_validity_mask(source: &ImageSpan<'_>, width: usize, height: usize) -> Result<Vec<u8>> {
    if !matches!(
        source.descriptor.channels,
        ChannelOrder::Rgba | ChannelOrder::Bgra
    ) {
        return Ok(vec![255u8; width * height]);
    }
    source.validate()?;
    let (mut w, mut h) = (
        source.descriptor.width as usize,
        source.descriptor.height as usize,
    );
    let interleaved_alpha = MaskSpan {
        data: &source.data[3..],
        width: w,
        height: h,
        row_stride: source.row_stride,
    };
    let model_size = (AI_FLOW_INPUT_WIDTH, AI_FLOW_INPUT_HEIGHT);
    // Each render pass quantizes to UNorm8 before the next pass samples it.
    let model = if h > 4 * AI_FLOW_INPUT_HEIGHT {
        let mut level = if h >= 8 * AI_FLOW_INPUT_HEIGHT && w % 4 == 0 && h % 4 == 0 {
            w /= 4;
            h /= 4;
            quarter_seam_alpha(source, w, h)
        } else {
            w = (w / 2).max(1);
            h /= 2;
            resample_seam_alpha::<4>(interleaved_alpha, (w, h), true)
        };
        while h >= 4 * AI_FLOW_INPUT_HEIGHT {
            let next = ((w / 2).max(1), h / 2);
            level = resample_seam_alpha::<1>(packed_mask(&level, w, h), next, true);
            (w, h) = next;
        }
        resample_seam_alpha::<1>(packed_mask(&level, w, h), model_size, false)
    } else {
        resample_seam_alpha::<4>(interleaved_alpha, model_size, false)
    };
    Ok(resample_seam_alpha::<1>(
        packed_mask(&model, model_size.0, model_size.1),
        (width, height),
        true,
    ))
}

fn packed_mask(data: &[u8], width: usize, height: usize) -> MaskSpan<'_> {
    MaskSpan {
        data,
        width,
        height,
        row_stride: width,
    }
}

fn quantize_seam_alpha(v: f32, half: bool) -> u8 {
    use pano_core::half::{decode_binary16, encode_binary16};
    let normalized = v / 255.0;
    let sampled = if half {
        decode_binary16(encode_binary16(normalized))
    } else {
        normalized
    };
    // Use the exact UNorm8 rounding, including values slightly to either side of a tie.
    (f64::from(sampled) * 255.0).round_ties_even() as u8
}

fn alpha_quad_lut(half: bool) -> &'static [u8; 1021] {
    static HALF: LazyLock<[u8; 1021]> =
        LazyLock::new(|| std::array::from_fn(|i| quantize_seam_alpha(i as f32 * 0.25, true)));
    static FLOAT: LazyLock<[u8; 1021]> =
        LazyLock::new(|| std::array::from_fn(|i| quantize_seam_alpha(i as f32 * 0.25, false)));
    if half { &HALF } else { &FLOAT }
}

// Reduce 4×4 RGBA/BGRA tiles with the same two half-precision quantizations as separate
// render passes. This reads each source row once and avoids two full intermediate planes.
fn quarter_seam_alpha(source: &ImageSpan<'_>, width: usize, height: usize) -> Vec<u8> {
    let lut = alpha_quad_lut(true);
    let mut output = vec![0; width * height];
    pano_provider_host::parallel_for_each_row_mut(&mut output, width, height, |y, row| {
        let tiles = |dy| source.row(4 * y + dy)[..width * 16].chunks_exact(16);
        let pair = |a: &[u8], b: &[u8], x: usize| {
            usize::from(
                lut[usize::from(a[x])
                    + usize::from(a[x + 4])
                    + usize::from(b[x])
                    + usize::from(b[x + 4])],
            )
        };
        for (dst, ((a, b), (c, d))) in row
            .iter_mut()
            .zip(tiles(0).zip(tiles(1)).zip(tiles(2).zip(tiles(3))))
        {
            *dst = lut[pair(a, b, 3) + pair(a, b, 11) + pair(c, d, 3) + pair(c, d, 11)];
        }
    });
    output
}

fn resample_seam_alpha<const STEP: usize>(
    src: MaskSpan<'_>,
    (dw, dh): (usize, usize),
    half: bool,
) -> Vec<u8> {
    let (w, h) = (src.width, src.height);
    let mut output = vec![0; dw * dh];
    if w == dw * 2 && h == dh * 2 {
        let lut = alpha_quad_lut(half);
        pano_provider_host::parallel_for_each_row_mut(&mut output, dw, dh, |y, row| {
            let a = &src.data[2 * y * src.row_stride..];
            let b = &a[src.row_stride..];
            for (x, dst) in row.iter_mut().enumerate() {
                let i = 2 * x * STEP;
                *dst = lut[usize::from(a[i])
                    + usize::from(a[i + STEP])
                    + usize::from(b[i])
                    + usize::from(b[i + STEP])];
            }
        });
    } else {
        let axis = |i: usize, from: usize, to: usize| {
            let v =
                ((i as f32 + 0.5) * (from as f32 / to as f32) - 0.5).clamp(0.0, (from - 1) as f32);
            let a = v as usize;
            (a, (a + 1).min(from - 1), v - a as f32)
        };
        let xs: Vec<_> = (0..dw).map(|x| axis(x, w, dw)).collect();
        pano_provider_host::parallel_for_each_row_mut(&mut output, dw, dh, |y, row| {
            let (j, k, t) = axis(y, h, dh);
            for (dst, &(a, b, u)) in row.iter_mut().zip(&xs) {
                let sample = |iy| {
                    let row = &src.data[iy * src.row_stride..];
                    let left = f32::from(row[a * STEP]);
                    left + u * (f32::from(row[b * STEP]) - left)
                };
                let top = sample(j);
                *dst = quantize_seam_alpha(top + t * (sample(k) - top), half);
            }
        });
    }
    output
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "height 来自已验证落在图像高度范围内的子区间，不超出 u32"
)]
fn crop_rows<'a>(image: &ImageSpan<'a>, first_row: usize, height: usize) -> ImageSpan<'a> {
    let mut span = *image;
    span.data = &image.data[first_row * image.row_stride..];
    span.descriptor.height = height as u32;
    span
}

/// 按两个原始 `f32` 比例算 `core` 的高度。
///
/// 舍入顺序逐字保留：先对正数做“最近整数、半值远离零”，**再**只在 `factor` 与 1 的差超过
/// `1e-6` 时向下对齐到偶数。两个条件彼此独立——是否回填 cap 只由两个比例之差决定，与 `core`
/// 是否需要取偶无关。即使不裁剪也必须先把 `factor` 算出来，不能让 `inf/inf` 静默通过。
///
/// # Errors
///
/// `wide_height` 超出正 `i32` 范围或回填后高度超出 `i32` 时返回 [`ErrorCode::OutOfBounds`]；
/// 裁剪比例非有限、小于 1 或算不出有效 `core` 高度时返回 [`ErrorCode::InvalidArgument`]；
/// 比例差未触发裁切但 `core` 与 `Hwide` 不同时返回 [`ErrorCode::Unsupported`]。
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "与 C++ calculateAiRuntimeSeamGeometry 的 float 算术和 std::round 一致"
)]
pub fn calculate_ai_runtime_seam_geometry(
    wide_height: usize,
    crop_ratio_top: f32,
    crop_ratio_bottom: f32,
) -> Result<AiRuntimeSeamGeometry> {
    let int_max = i32::MAX as usize;
    if wide_height == 0 || wide_height > int_max {
        return Err(make_error(
            ErrorCode::OutOfBounds,
            "AI 的 Hwide 必须落在产品的 int32 尺寸范围内",
        ));
    }
    if !crop_ratio_top.is_finite()
        || !crop_ratio_bottom.is_finite()
        || crop_ratio_top < 1.0
        || crop_ratio_bottom < 1.0
    {
        return Err(make_error(
            ErrorCode::InvalidArgument,
            "AI 的 top/bottom 裁切比例必须是不小于 1 的有限数",
        ));
    }

    let denominator = crop_ratio_top + crop_ratio_bottom;
    let min_ratio = if crop_ratio_bottom < crop_ratio_top {
        crop_ratio_bottom
    } else {
        crop_ratio_top
    };
    let factor = 2.0_f32 * min_ratio / denominator;
    let scaled = factor * (wide_height as f32);
    if !denominator.is_finite()
        || denominator <= 0.0
        || !factor.is_finite()
        || factor <= 0.0
        || !scaled.is_finite()
        || scaled < 0.5
    {
        return Err(make_error(
            ErrorCode::InvalidArgument,
            "AI 的原始裁切比例算不出有效的 core 高度",
        ));
    }

    // 先"最近整数、半值远离零"，再只在 factor 偏离 1 时向下对齐到偶数。
    let mut core_height = scaled.round() as usize;
    if f64::from((factor - 1.0_f32).abs()) > 1.0e-6 {
        core_height &= !1;
    }
    if core_height == 0 || core_height > wide_height {
        return Err(make_error(
            ErrorCode::InvalidArgument,
            "AI 的 core 高度为零或大于 Hwide",
        ));
    }

    // 是否回填 cap **只由两个原始比例之差**决定，与上面的取偶条件彼此独立。
    let need_crop = f64::from((crop_ratio_top - crop_ratio_bottom).abs()) > 1.0e-6;
    if !need_crop {
        if core_height != wide_height {
            return Err(make_error(
                ErrorCode::Unsupported,
                "比例差没触发裁切，但 core 与 Hwide 不同，产品的输入契约在这里不安全",
            ));
        }
        return Ok(AiRuntimeSeamGeometry {
            core_height: wide_height,
            cap_height: 0,
            output_height: wide_height,
        });
    }

    let cap_height = wide_height - core_height;
    if wide_height > int_max - cap_height {
        return Err(make_error(
            ErrorCode::OutOfBounds,
            "回填上下 cap 后的输出高度超出 int32 范围",
        ));
    }
    Ok(AiRuntimeSeamGeometry {
        core_height,
        cap_height,
        output_height: wide_height + cap_height,
    })
}

/// 把融合好的 `core` 与两块原样保留的 `cap` 拼成最终 seam。方向固定，见模块文档。
///
/// # Errors
///
/// 当 `upper_wide`、`lower_wide`、`blended_core` 与 `geometry` 的尺寸或像素格式不一致，或
/// 分配输出缓冲失败时返回错误。
#[expect(
    clippy::cast_possible_truncation,
    reason = "geometry.output_height 已在 calculate_ai_runtime_seam_geometry 中校验不超出 i32"
)]
pub fn compose_ai_seam_with_caps(
    upper_wide: &ImageSpan<'_>,
    lower_wide: &ImageSpan<'_>,
    blended_core: &ImageSpan<'_>,
    geometry: &AiRuntimeSeamGeometry,
) -> Result<ImageBuffer> {
    let wide_height = upper_wide.descriptor.height as usize;
    if upper_wide.descriptor.width != lower_wide.descriptor.width
        || upper_wide.descriptor.height != lower_wide.descriptor.height
        || upper_wide.descriptor.sample != lower_wide.descriptor.sample
        || upper_wide.descriptor.channels != lower_wide.descriptor.channels
        || blended_core.descriptor.width != upper_wide.descriptor.width
        || (blended_core.descriptor.height as usize) != geometry.core_height
        || blended_core.descriptor.sample != upper_wide.descriptor.sample
        || blended_core.descriptor.channels != upper_wide.descriptor.channels
        || geometry.cap_height + geometry.core_height != wide_height
        || geometry.output_height != wide_height + geometry.cap_height
    {
        return Err(make_error(
            ErrorCode::InvalidArgument,
            "AI 的 core/cap 组合尺寸不一致",
        ));
    }
    let mut descriptor = upper_wide.descriptor;
    descriptor.height = geometry.output_height as u32;
    let mut output = ImageBuffer::allocate(descriptor)?;
    let row_bytes = bytes_per_pixel(upper_wide.descriptor.sample, upper_wide.descriptor.channels)
        * (upper_wide.descriptor.width as usize);

    // 方向固定：upper 的头部、融合好的 core、lower 的尾部。top 与 bottom 谁大都不交换。
    for y in 0..geometry.cap_height {
        output.row_mut(y)[..row_bytes].copy_from_slice(&upper_wide.row(y)[..row_bytes]);
    }
    for y in 0..geometry.core_height {
        output.row_mut(geometry.cap_height + y)[..row_bytes]
            .copy_from_slice(&blended_core.row(y)[..row_bytes]);
    }
    for y in 0..geometry.cap_height {
        output.row_mut(wide_height + y)[..row_bytes]
            .copy_from_slice(&lower_wide.row(geometry.core_height + y)[..row_bytes]);
    }
    Ok(output)
}

// Called after both wide images and the runtime geometry have been validated. Without
// caps, a tightly packed core with matching metadata is already the final output.
fn finish_ai_seam(
    upper: &ImageSpan<'_>,
    lower: &ImageSpan<'_>,
    core: ImageBuffer,
    geometry: &AiRuntimeSeamGeometry,
) -> Result<ImageBuffer> {
    let descriptor = upper.descriptor;
    let row_bytes =
        descriptor.width as usize * bytes_per_pixel(descriptor.sample, descriptor.channels);
    if geometry.cap_height == 0
        && core.descriptor == descriptor
        && core.row_stride == row_bytes
        && core.pixels.len() == row_bytes * descriptor.height as usize
    {
        return Ok(core);
    }
    compose_ai_seam_with_caps(upper, lower, &core.span(), geometry)
}

pub(crate) fn find_flow_seam(
    upper_core: &ImageSpan<'_>,
    lower_core: &ImageSpan<'_>,
    flow: &AiFlowResult,
    finder: &mut DynamicSeamFinder,
) -> Result<Vec<i32>> {
    let flow_width = flow.computation_width;
    let flow_height = flow.computation_height;
    let _seam_profile = ProfileScope::new("ordinary.seam");
    let upper_mask = resize_validity_mask(upper_core, flow_width, flow_height)?;
    let lower_mask = resize_validity_mask(lower_core, flow_width, flow_height)?;
    seam_from_masks(
        [flow.source_width, flow.source_height],
        [flow_width, flow_height],
        [
            flow.first_to_second_grid.span(),
            flow.second_to_first_grid.span(),
        ],
        finder,
        [&upper_mask, &lower_mask],
    )
}

pub(crate) fn seam_from_masks(
    source: [usize; 2],
    [flow_width, flow_height]: [usize; 2],
    flows: [pano_provider_host::FlowSpan<'_>; 2],
    finder: &mut DynamicSeamFinder,
    [upper_mask, lower_mask]: [&[u8]; 2],
) -> Result<Vec<i32>> {
    let upper_mask_view = MaskSpan {
        data: upper_mask,
        width: flow_width,
        height: flow_height,
        row_stride: flow_width,
    };
    let lower_mask_view = MaskSpan {
        data: lower_mask,
        width: flow_width,
        height: flow_height,
        row_stride: flow_width,
    };
    let dynamic_seam = finder.compute(&flows[0], &flows[1], &upper_mask_view, &lower_mask_view)?;
    upscale_seam_precise(
        &dynamic_seam.seam_y,
        dynamic_seam.seam_y.len(),
        flow_height,
        source[0],
        source[1],
    )
}

/// 对已提取的两张 `Hwide` seam 执行：裁 core → AI 估流 → 动态接缝 → 对齐 warp →
/// 曝光补偿 → 覆盖扫描 → 融合 → 回填 cap。
///
/// # Errors
///
/// 输入视图非法、尺寸或格式不匹配、裁剪比例非法，或估流与融合各步失败时返回错误。
pub fn stitch_ai_flow_seams(
    upper: &ImageSpan<'_>,
    lower: &ImageSpan<'_>,
    options: &mut AiFlowStitchOptions<'_>,
) -> Result<AiFlowSeamStitchResult> {
    upper.validate()?;
    lower.validate()?;
    if upper.descriptor.width != lower.descriptor.width
        || upper.descriptor.height != lower.descriptor.height
    {
        return Err(make_error(
            ErrorCode::InvalidArgument,
            "AI 拼接要求两张 seam 输入尺寸相同",
        ));
    }
    if upper.descriptor.sample != lower.descriptor.sample
        || upper.descriptor.channels != lower.descriptor.channels
        || upper.descriptor.channels != ChannelOrder::Rgba
    {
        return Err(make_error(
            ErrorCode::Unsupported,
            "AI 拼接要求同格式、带 alpha 的四通道 seam 输入",
        ));
    }

    let geometry = calculate_ai_runtime_seam_geometry(
        upper.descriptor.height as usize,
        options.seam_crop_ratio_top,
        options.seam_crop_ratio_bottom,
    )?;
    let cap_height = geometry.cap_height;
    // upper 往下让出 cap，lower 从顶部起算：这两个偏移**不对称**，交换它们会让两路错开整整
    // 一个 cap 而尺寸仍然对得上。
    let upper_core = crop_rows(upper, cap_height, geometry.core_height);
    let lower_core = crop_rows(lower, 0, geometry.core_height);

    let estimated = estimate_ai_flow(
        &upper_core,
        &lower_core,
        options.flow,
        options.temporal_state.as_deref_mut(),
    )?;
    stitch_ai_flow_seams_with_flow(upper, lower, estimated, options)
}

/// 光流已经在别处算好时的入口：跳过估流，直接做动态接缝 → 对齐 warp → 曝光补偿 →
/// 覆盖扫描 → 融合 → 回填 cap。
///
/// `flow_result` 必须是在 **`core`** 上算的——拿整张 `Hwide` 上算的流进来会让 warp 整体错开
/// 一个 cap，而尺寸仍然对得上。这一条在用它之前就被拦住。
///
/// # Errors
///
/// 输入视图非法、尺寸或格式不匹配、光流尺寸与 `core` 不一致、补偿配置互斥，或动态接缝、
/// warp、补偿与融合失败时返回错误。
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    reason = "cap_height 已校验落在 i32 范围内"
)]
pub fn stitch_ai_flow_seams_with_flow(
    upper: &ImageSpan<'_>,
    lower: &ImageSpan<'_>,
    flow_result: AiFlowResult,
    options: &mut AiFlowStitchOptions<'_>,
) -> Result<AiFlowSeamStitchResult> {
    upper.validate()?;
    lower.validate()?;
    if upper.descriptor.width != lower.descriptor.width
        || upper.descriptor.height != lower.descriptor.height
    {
        return Err(make_error(
            ErrorCode::InvalidArgument,
            "AI 拼接要求两张 seam 输入尺寸相同",
        ));
    }
    if upper.descriptor.sample != lower.descriptor.sample
        || upper.descriptor.channels != lower.descriptor.channels
        || !(upper.descriptor.channels == ChannelOrder::Rgba
            || upper.descriptor.channels == ChannelOrder::Bgra
                && options.column_compensation.is_some())
    {
        return Err(make_error(
            ErrorCode::Unsupported,
            "AI 拼接要求同格式、带 alpha 的四通道 seam 输入",
        ));
    }
    let geometry = calculate_ai_runtime_seam_geometry(
        upper.descriptor.height as usize,
        options.seam_crop_ratio_top,
        options.seam_crop_ratio_bottom,
    )?;
    let cap_height = geometry.cap_height;
    let upper_core = crop_rows(upper, cap_height, geometry.core_height);
    let lower_core = crop_rows(lower, 0, geometry.core_height);

    // 光流必须是在 **core** 上算的。拿整张 Hwide 上算的流进来会让 warp 整体错开一个 cap，
    // 而尺寸仍然对得上——所以这一条要在用它之前就拦住。
    let flow_width_at_source = if flow_result.source_width != 0 {
        flow_result.source_width
    } else {
        flow_result.alignment.width
    };
    let flow_height_at_source = if flow_result.source_height != 0 {
        flow_result.source_height
    } else {
        flow_result.alignment.height
    };
    if flow_width_at_source != upper_core.descriptor.width as usize
        || flow_height_at_source != upper_core.descriptor.height as usize
    {
        return Err(make_error(
            ErrorCode::InvalidArgument,
            "传入的光流不是在 core 上算的：尺寸与裁剪后的 seam 不符",
        ));
    }
    let flow = flow_result;

    let mut local_finder = DynamicSeamFinder::default();
    let finder: &mut DynamicSeamFinder = if let Some(external) = options.seam_finder.as_deref_mut()
    {
        external
    } else {
        &mut local_finder
    };
    let seam_row = find_flow_seam(&upper_core, &lower_core, &flow, finder)?;

    let warped_views = {
        let _warp_profile = ProfileScope::new("ordinary.warp");
        if let Some(images) = options.images.as_ref() {
            images.warp_views(upper_core, lower_core, &flow)?
        } else {
            owned_ai_warped_views(warp_ai_result_aligned_pair(&upper_core, &lower_core, &flow))?
        }
    };
    let mut first_warped = warped_views.upper();
    let mut second_warped = warped_views.lower();
    let fusion_views: FlowWarpedPair;

    // ---- 产品 OQ101 那条：逐列 CPST 补偿，在融合循环里做 ----
    //
    // 顺序逐字照参考实现（`DjiAiOverlapStitcher::process`）：**先**在未校正的 warp 对上扫
    // 覆盖边界（阈值 0.99），**再**分析，最后一次补偿融合。
    let has_exposure_gains = options.exposure_gains.is_some();
    let compensate_flag = options.compensate;
    let blend_mode = options.blend.mode;
    let compensation_device = options.compensation_device;
    let images_clone = options.images.clone();
    if let Some(column_comp) = options.column_compensation.as_deref_mut() {
        if has_exposure_gains || compensate_flag {
            return Err(make_error(
                ErrorCode::UnsupportedCombination,
                "逐列 CPST 补偿与曝光增益补偿是两条互斥的路",
            ));
        }
        if !blend_uses_seam(blend_mode) {
            return Err(make_error(
                ErrorCode::UnsupportedCombination,
                "逐列 CPST 补偿的融合要用动态接缝，融合模式不带接缝",
            ));
        }
        let mut compensated_bounds = {
            let _bounds_profile = ProfileScope::new("ordinary.bounds");
            update_warped_mask_boundaries(&first_warped, &second_warped, 0.99_f32)?
        };
        let analyzed = {
            let _analysis_profile = ProfileScope::new("ordinary.compensation_analysis");
            column_comp.analyze(&first_warped, &second_warped)?
        };
        let blended_core = {
            let _blend_profile = ProfileScope::new("ordinary.compensated_blend");
            if let Some(images) = images_clone.as_ref() {
                images.blend(
                    first_warped,
                    second_warped,
                    &compensated_bounds,
                    &seam_row,
                    &analyzed.parameters,
                    compensation_device,
                )?
            } else {
                blend_compensated_seam(
                    &first_warped,
                    &second_warped,
                    &compensated_bounds,
                    &seam_row,
                    &analyzed.parameters,
                    compensation_device,
                    studio_compensated_seam_blend(),
                )?
            }
        };
        let composed_seam = finish_ai_seam(upper, lower, blended_core, &geometry)?;
        translate_mask_boundaries(
            &mut compensated_bounds,
            cap_height,
            composed_seam.descriptor.height as usize,
        );
        let mut adjusted_seam_row = seam_row;
        for row in &mut adjusted_seam_row {
            *row += cap_height as i32;
        }
        return Ok(AiFlowSeamStitchResult {
            seam: composed_seam,
            compensation: Some(analyzed),
            flow,
            boundaries: compensated_bounds,
            seam_row: adjusted_seam_row,
        });
    }

    let computed_gains: ExposureGainField;
    let active_gains = if let Some(gains) = options.exposure_gains {
        Some(gains)
    } else if options.compensate {
        computed_gains =
            compute_exposure_gain_field(&first_warped, &second_warped, &mut options.exposure)?;
        Some(&computed_gains)
    } else {
        None
    };

    if let Some(gains) = active_gains {
        let compensated = apply_exposure_compensation(&first_warped, &second_warped, gains)?;
        fusion_views = FlowWarpedPair {
            upper: compensated.upper,
            lower: compensated.lower,
        };
        first_warped = fusion_views.upper.span();
        second_warped = fusion_views.lower.span();
    }

    // aiStitchSeams 没有 isDynamic：产品每次都在 AI warp 之后刷新边界。
    let coverage_threshold =
        if active_gains.is_none() && !options.compensated_coverage_without_exposure_gains {
            0.5_f32
        } else {
            0.99_f32
        };
    let mut boundaries =
        update_warped_mask_boundaries(&first_warped, &second_warped, coverage_threshold)?;

    let mut blend = options.blend.clone();
    if blend_uses_seam(blend.mode) {
        blend.seam_row.clone_from(&seam_row);
    }
    let blended_core = blend_warped_by_mode(&first_warped, &second_warped, &boundaries, &blend)?;
    let composed = finish_ai_seam(upper, lower, blended_core, &geometry)?;

    translate_mask_boundaries(
        &mut boundaries,
        cap_height,
        composed.descriptor.height as usize,
    );
    let mut adjusted_seam_row = seam_row;
    for row in &mut adjusted_seam_row {
        *row += cap_height as i32;
    }
    Ok(AiFlowSeamStitchResult {
        seam: composed,
        compensation: None,
        flow,
        boundaries,
        seam_row: adjusted_seam_row,
    })
}

/// 从两张鱼眼原图走完整条 AI 光流拼接管线。
///
/// **比例不等时它明确拒绝。** 非对称裁剪会让 `core` 与两块 `cap` 组合出比 `Hwide` 更高的
/// seam，而便捷入口没有产品的坐标映射，没法把一条比原带还高的 seam 当作中央行带贴回去。
/// 要用非对称比例就走 [`stitch_ai_flow_seams`]。
///
/// # Errors
///
/// 输入视图非法、格式不是 RGBA、上下裁切比例非对称，或建表、采样、AI 接缝拼接与全景回填
/// 失败时返回错误。
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    reason = "与 C++ stitchDualFisheyeWithAiFlow 的 halfSize 和 firstRow 换算一致"
)]
pub fn stitch_dual_fisheye_with_ai_flow(
    master: &ImageSpan<'_>,
    slave: &ImageSpan<'_>,
    calibration: &DualLensCalibration,
    remap_options: &RemapOptions,
    view_hold: &ViewHoldOptions,
    options: &mut AiFlowStitchOptions<'_>,
) -> Result<AiFlowStitchResult> {
    master.validate()?;
    slave.validate()?;
    if master.descriptor.sample != slave.descriptor.sample
        || master.descriptor.channels != slave.descriptor.channels
        || master.descriptor.channels != ChannelOrder::Rgba
    {
        return Err(make_error(
            ErrorCode::Unsupported,
            "AI 拼接要求同格式、带 alpha 的四通道输入，alpha 是有效性掩码",
        ));
    }
    if f64::from((options.seam_crop_ratio_top - options.seam_crop_ratio_bottom).abs()) > 1.0e-6 {
        return Err(make_error(
            ErrorCode::Unsupported,
            "非对称裁切会产出高于 Hwide 的 seam；便捷入口缺少产品的坐标映射，请改用已提取 seam 的严格入口",
        ));
    }

    let remap = build_panorama_remap(
        calibration,
        master.descriptor.width as usize,
        master.descriptor.height as usize,
        slave.descriptor.width as usize,
        slave.descriptor.height as usize,
        remap_options,
        view_hold,
    )?;
    let static_views = render_remap_views(master, slave, &remap)?;

    let panorama_width = static_views.upper.descriptor.width as usize;
    let panorama_height = static_views.upper.descriptor.height as usize;
    let seam_geometry_options = SeamGeometryOptions {
        half_size: (panorama_width as f64) * 0.5,
        stitch_type: 3,
        ai_crop_ratio_top: options.seam_crop_ratio_top,
        ai_crop_ratio_bottom: options.seam_crop_ratio_bottom,
        ai_inner_ratio: options.seam_inner_ratio,
        ..SeamGeometryOptions::default()
    };
    let seam_geometry = calculate_seam_geometry(&seam_geometry_options)?;
    let crop: SeamCrop = approximate_seam_crop(
        panorama_height,
        remap_options,
        seam_geometry.extracted_height,
    );
    let upper_span = static_views.upper.span();
    let lower_span = static_views.lower.span();
    let upper_seam = crop_rows(&upper_span, crop.first_row, crop.height);
    let lower_seam = crop_rows(&lower_span, crop.first_row, crop.height);
    let mut stitched = stitch_ai_flow_seams(&upper_seam, &lower_seam, options)?;

    let panorama = compose_panorama_from_seam(
        &upper_span,
        &lower_span,
        &stitched.seam.span(),
        crop.first_row,
    )?;

    translate_mask_boundaries(&mut stitched.boundaries, crop.first_row, panorama_height);
    for row in &mut stitched.seam_row {
        *row += crop.first_row as i32;
    }
    Ok(AiFlowStitchResult {
        panorama,
        flow: stitched.flow,
        boundaries: stitched.boundaries,
        seam_row: stitched.seam_row,
        seam_crop_y: crop.first_row,
        seam_crop_height: crop.height,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use pano_contracts::ImageDescriptor;

    #[test]
    fn compensated_bgra_matches_swizzled_rgba_on_padded_seams() -> Result<()> {
        use crate::ai_compensation::AiCompensationDriver;
        use pano_provider_host::{FlowBuffer, reorder_red_blue};

        let (width, height) = (1921, 193);
        let grid = FlowBuffer {
            width: 480,
            height: 48,
            row_stride: 960,
            values: [0.25, -0.5].repeat(480 * 48),
        };
        let flow = AiFlowResult {
            source_width: width,
            source_height: height,
            computation_width: grid.width,
            computation_height: grid.height,
            flow_scale_w: width as f32 / grid.width as f32,
            flow_scale_h: height as f32 / grid.height as f32,
            first_to_second_grid: grid.clone(),
            second_to_first_grid: grid.clone(),
            alignment_grid: grid,
            flow_thresholds: vec![2.0; width],
            ..AiFlowResult::default()
        };
        let stride = width * 4 + 7;
        let eyes = [0, 1].map(|eye| {
            let mut buffer = ImageBuffer {
                descriptor: ImageDescriptor {
                    width: width as u32,
                    height: height as u32,
                    channels: ChannelOrder::Bgra,
                    has_alpha: true,
                    ..ImageDescriptor::default()
                },
                pixels: vec![17; stride * (height - 1) + width * 4],
                row_stride: stride,
            };
            for y in 0..height {
                for (x, pixel) in buffer.row_mut(y)[..width * 4]
                    .chunks_exact_mut(4)
                    .enumerate()
                {
                    pixel.copy_from_slice(&[
                        (x + y + 7 * eye) as u8,
                        (x / 8 + 3 * y) as u8,
                        (x / 2 + 22 * eye) as u8,
                        if y < x % 7 || y + x % 5 >= height {
                            0
                        } else {
                            255
                        },
                    ]);
                }
            }
            buffer
        });
        let render = |upper: &ImageSpan<'_>, lower: &ImageSpan<'_>| {
            let mut compensation = AiCompensationDriver::create(width, height, false, 0, None)?;
            stitch_ai_flow_seams_with_flow(
                upper,
                lower,
                flow.clone(),
                &mut AiFlowStitchOptions {
                    column_compensation: Some(&mut compensation),
                    ..Default::default()
                },
            )
        };
        let bgra = render(&eyes[0].span(), &eyes[1].span())?;
        let rgba = render(
            &reorder_red_blue(&eyes[0].span(), ChannelOrder::Rgba)?.span(),
            &reorder_red_blue(&eyes[1].span(), ChannelOrder::Rgba)?.span(),
        )?;
        assert_eq!(rgba.seam_row, bgra.seam_row);
        assert_eq!(rgba.boundaries, bgra.boundaries);
        assert!(rgba.compensation == bgra.compensation);
        assert!(rgba.seam == reorder_red_blue(&bgra.seam.span(), ChannelOrder::Rgba)?);
        Ok(())
    }

    #[test]
    fn no_cap_output_reuses_only_matching_packed_storage() -> Result<()> {
        let descriptor = ImageDescriptor {
            width: 3,
            height: 2,
            has_alpha: true,
            ..ImageDescriptor::default()
        };
        let upper = ImageBuffer::allocate(descriptor)?;
        let mut core = ImageBuffer::allocate(descriptor)?;
        core.pixels.fill(42);
        let address = core.pixels.as_ptr();
        let geometry = calculate_ai_runtime_seam_geometry(2, 1.0, 1.0)?;
        let out = finish_ai_seam(&upper.span(), &upper.span(), core, &geometry)?;
        assert_eq!(out.pixels.as_ptr(), address);
        let padded = ImageBuffer {
            descriptor,
            row_stride: 16,
            pixels: [vec![42; 12], vec![9; 4], vec![42; 12]].concat(),
        };
        assert_eq!(
            finish_ai_seam(&upper.span(), &upper.span(), padded, &geometry)?,
            out
        );
        Ok(())
    }

    #[test]
    fn seam_alpha_rounds_float_and_half_samples_to_unorm8() {
        let row = [0, 1, 24, 25, 127, 128, 128, 129, 129, 130, 254, 255];
        let pixels = row.repeat(2);
        assert_eq!(
            resample_seam_alpha::<1>(packed_mask(&pixels, 12, 2), (6, 1), false),
            [1, 25, 128, 128, 129, 254]
        );
        assert_eq!(
            resample_seam_alpha::<1>(packed_mask(&pixels, 12, 2), (6, 1), true),
            [0, 24, 128, 128, 129, 255]
        );
    }

    #[test]
    fn interleaved_masks_match_separate_alpha_pyramid() -> Result<()> {
        // Exercise the cutoff, odd sizes, and two exact 2×2 passes. Split planes serve
        // as the reference, including UNorm8 quantization between every pair of passes.
        for (width, height) in [(93, 384), (95, 385), (94, 767), (96, 768), (96, 1536)] {
            let stride = width * 4 + 19;
            let mut pixels = vec![17; stride * (height - 1) + width * 4];
            let mut alpha = vec![0; width * height];
            for (i, value) in alpha.iter_mut().enumerate() {
                let (x, y) = (i % width, i / width);
                *value = ((43 * x + 73 * y + (x ^ y) * 11) % 256) as u8;
                pixels[y * stride + x * 4 + 3] = *value;
            }
            let source = ImageSpan {
                data: &pixels,
                descriptor: ImageDescriptor {
                    width: width as u32,
                    height: height as u32,
                    channels: ChannelOrder::Bgra,
                    has_alpha: true,
                    ..ImageDescriptor::default()
                },
                row_stride: stride,
            };
            let (mut w, mut h) = (width, height);
            if h > 4 * AI_FLOW_INPUT_HEIGHT {
                while h >= 4 * AI_FLOW_INPUT_HEIGHT {
                    let next = ((w / 2).max(1), h / 2);
                    alpha = resample_seam_alpha::<1>(packed_mask(&alpha, w, h), next, true);
                    (w, h) = next;
                }
            }
            let model = resample_seam_alpha::<1>(
                packed_mask(&alpha, w, h),
                (AI_FLOW_INPUT_WIDTH, AI_FLOW_INPUT_HEIGHT),
                false,
            );
            let expected = resample_seam_alpha::<1>(
                packed_mask(&model, AI_FLOW_INPUT_WIDTH, AI_FLOW_INPUT_HEIGHT),
                (480, 48),
                true,
            );
            assert_eq!(resize_validity_mask(&source, 480, 48)?, expected);
        }
        Ok(())
    }

    #[test]
    fn seam_mask_preserves_coverage_across_model_pyramid() -> Result<()> {
        let width = 2 * AI_FLOW_INPUT_WIDTH;
        let height = 2 * AI_FLOW_INPUT_HEIGHT;
        let stride = width * 4 + 16;
        let mut pixels = vec![0; stride * height];
        for row in pixels.chunks_exact_mut(stride) {
            for x in (0..width).step_by(4) {
                row[x * 4 + 3] = 255;
            }
        }
        let span = ImageSpan {
            data: &pixels,
            descriptor: ImageDescriptor {
                width: width as u32,
                height: height as u32,
                has_alpha: true,
                ..ImageDescriptor::default()
            },
            row_stride: stride,
        };
        // A single bilinear lookup at this reduction would miss every opaque pixel.
        let mask = resize_validity_mask(&span, width / 4, height / 4)?;
        assert!(mask.iter().all(|&alpha| alpha == 64));
        Ok(())
    }
}
