// SPDX-License-Identifier: LicenseRef-Proprietary

//! 光流对齐的拼接编排。
//!
//! 与 [`crate::stitch`] 的 simple 链的区别只有一步：融合之前先估一次双向光流，把两路对齐。其余顺序
//! 完全一样，所以这里**没有**重复那条链的代码——不同的部分单独走，相同的部分调用同样的已迁入口。
//!
//! ## 去眩光与光流之间有一条隐含的顺序
//!
//! 产品在去眩光**之前**只构建一次 low 纹理，估流复用这两张 low；而 warp 读的是可能已被去眩光改写的
//! full。所以这里显式用 [`estimate_pis_flow_with_prepared_low`]，把去眩光返回的 low 原样传进去。
//!
//! 换成 `estimate_pis_flow(full, full)` 让它自己下采样，实测在迁移对照的**五档全部**分叉——包括去
//! 眩光关闭、full 根本没被改写的四档。也就是说这两条下采样本身就不等价，不只是"去眩光改了 full"那
//! 一种情形。这是一处看不出来的分叉：光流只是略有不同，画面仍然合理。
//!
//! ## 动态边界与静态边界
//!
//! `update_dynamic_boundaries` 为 `false` 时用建表时的静态边界，此时**必须**由调用方提供——缺了不是
//! 退化成动态刷新，而是错误。悄悄改用动态边界会让"这一帧固定用上一次的几何"这个意图失效，而画面
//! 看起来仍然合理。

use pano_contracts::ChannelOrder;
use pano_core::profile::ProfileScope;
use pano_core::{Error, ErrorCode, Result, domain};
use pano_provider_host::seam_blend::WarpedMaskBoundaries;
use pano_provider_host::{ImageBuffer, ImageSpan};

use crate::ab_sun_glare::{
    AbLowImagePreparing, AbSunGlareOptions, DjiPisFlowAbSunGlareEntry, apply_ab_sun_glare,
};
use crate::exposure_field::{
    ExposureGainField, ExposurePipelineOptions, ExposureStatisticsComputing,
    apply_exposure_compensation, compute_exposure_gain_field,
};
use crate::optical_flow::{
    BidirectionalFlow, FlowWarpedPair, PisFlowOptions, PisTemporalState,
    estimate_pis_flow_with_prepared_low, update_warped_mask_boundaries,
    warp_flow_aligned_pair_with_flow,
};
use crate::pano_mesh::DualLensCalibration;
use crate::panorama_remap::{RemapOptions, build_panorama_remap, render_remap_views};
use crate::stitch::{
    SeamCrop, approximate_seam_crop, blend_warped_by_mode, compose_panorama_from_seam,
    crop_mask_boundaries, translate_mask_boundaries,
};
use crate::studio_dispatch::{SeamGeometryOptions, calculate_seam_geometry};
use crate::view_hold::ViewHoldOptions;
use crate::warped_blend::{BlendMode, BlendOptions};

/// [`FlowSeamBlending::compose`] 产出的接缝与覆盖边界。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FlowSeamComposition {
    /// 融合后的 seam 图像。
    pub seam: ImageBuffer,
    /// 扫描出的逐列覆盖边界。
    pub boundaries: WarpedMaskBoundaries,
}

/// 可选的图像加速器。
///
/// 输入与输出在此处保持 host 可寻址；实现必须在返回拥有存储的图像之前完成设备工作。
pub trait FlowSeamBlending {
    /// 可选的 low 图像准备器。
    fn low_image_preparer(&mut self) -> Option<&mut dyn AbLowImagePreparing> {
        None
    }

    /// 光流对齐 warp。默认调用 [`warp_flow_aligned_pair_with_flow`]。
    ///
    /// # Errors
    ///
    /// 透传底层 warp 实现的错误。
    fn warp(
        &mut self,
        upper: &ImageSpan<'_>,
        lower: &ImageSpan<'_>,
        flow: &BidirectionalFlow,
    ) -> Result<FlowWarpedPair> {
        warp_flow_aligned_pair_with_flow(upper, lower, flow)
    }

    /// 可选的曝光统计计算器。
    fn exposure_statistics_computer(&mut self) -> Option<&mut dyn ExposureStatisticsComputing> {
        None
    }

    /// 多频段融合。
    ///
    /// # Errors
    ///
    /// 由实现决定。
    fn multiband(
        &mut self,
        upper: &ImageSpan<'_>,
        lower: &ImageSpan<'_>,
        boundaries: &WarpedMaskBoundaries,
        band_step: i32,
    ) -> Result<ImageBuffer>;

    /// 与 host 参考一致的顺序：可选曝光补偿、动态 alpha 覆盖扫描、随后以单位标量增益执行
    /// `MultibandLowHigh`。
    ///
    /// 输入不得被修改；`gains` 仅在本次调用期间借用。
    ///
    /// # Errors
    ///
    /// 由实现决定。
    fn compose(
        &mut self,
        upper: &ImageSpan<'_>,
        lower: &ImageSpan<'_>,
        gains: Option<&ExposureGainField>,
        coverage_threshold: f32,
        band_step: i32,
    ) -> Result<FlowSeamComposition>;

    /// 同步事务：实现可以在曝光统计与合成之间复用图像暂存，但不得保留借用的输入。
    ///
    /// # Errors
    ///
    /// 透传增益场计算与 [`Self::compose`] 的错误。
    fn compose_with_exposure(
        &mut self,
        upper: &ImageSpan<'_>,
        lower: &ImageSpan<'_>,
        exposure: &mut ExposurePipelineOptions<'_>,
        coverage_threshold: f32,
        band_step: i32,
    ) -> Result<FlowSeamComposition> {
        let gains = {
            let mut exposure_profile =
                ProfileScope::new("PISFlowAB exposure solver and statistics");
            let calculated = if exposure.statistics_computer.is_some() {
                compute_exposure_gain_field(upper, lower, exposure)
            } else {
                let mut local_exposure = ExposurePipelineOptions {
                    histogram_prepass: exposure.histogram_prepass,
                    block_analysis: exposure.block_analysis,
                    temporal_state: exposure.temporal_state.as_deref_mut(),
                    device_type: exposure.device_type,
                    statistics_computer: self.exposure_statistics_computer(),
                };
                compute_exposure_gain_field(upper, lower, &mut local_exposure)
            };
            exposure_profile.finish();
            calculated?
        };
        self.compose(upper, lower, Some(&gains), coverage_threshold, band_step)
    }

    /// 将事务扩展到包含 warp，使加速器无需物化拥有存储的 host 中间图；返回的 seam 仍拥有自己的像素。
    ///
    /// # Errors
    ///
    /// 透传 [`Self::warp`] 与 [`Self::compose_with_exposure`] 的错误。
    fn warp_and_compose_with_exposure(
        &mut self,
        upper: &ImageSpan<'_>,
        lower: &ImageSpan<'_>,
        flow: &BidirectionalFlow,
        exposure: &mut ExposurePipelineOptions<'_>,
        coverage_threshold: f32,
        band_step: i32,
    ) -> Result<FlowSeamComposition> {
        let warped = self.warp(upper, lower, flow)?;
        self.compose_with_exposure(
            &warped.upper.span(),
            &warped.lower.span(),
            exposure,
            coverage_threshold,
            band_step,
        )
    }
}

/// 根据本帧对齐后的重叠带，校正两眼并交接柱面补偿表。
pub type FlowColorCorrection<'a> =
    dyn FnMut(&ImageSpan<'_>, &ImageSpan<'_>) -> Result<[ImageBuffer; 2]> + 'a;

/// 光流拼接选项。
#[expect(
    clippy::struct_excessive_bools,
    reason = "逐字段对齐 C++ FlowStitchOptions 公开契约"
)]
pub struct FlowStitchOptions<'a> {
    /// PIS 光流估计选项。
    pub flow: PisFlowOptions,
    /// 是否执行去眩光渲染。
    pub enable_sun_glare: bool,
    /// 去眩光 gamma 图（可选）。
    pub sun_glare_gamma: Option<&'a ImageSpan<'a>>,
    /// 只有 dynamic 那条构造读这个档位；simple 的惰性构造硬编码正常档。
    pub sun_glare_low_level: bool,
    /// 去眩光设备类型。
    pub sun_glare_device_type: i32,
    /// 只供整幅双鱼眼的便捷入口挑近似 seam 高度。已提取 seam 的严格入口不读它。
    pub seam_overlap_ratio: f32,
    /// 视频跨帧的持久状态。单帧保持为空。
    pub temporal_state: Option<&'a mut PisTemporalState>,
    /// 产品零初始化后的默认就是 multiband，不是线性。
    pub blend: BlendOptions,
    /// 为 `false` 时沿用建表时的静态边界，见模块文档。
    pub update_dynamic_boundaries: bool,
    /// 外部提供的曝光增益场（可选）。
    pub exposure_gains: Option<&'a ExposureGainField>,
    /// 是否在内部求解并应用曝光补偿。
    pub compensate: bool,
    /// 同一次分析同时用于接缝内外的色彩补偿。
    pub column_correction: Option<&'a mut FlowColorCorrection<'a>>,
    /// 曝光增益场求解选项。
    pub exposure: ExposurePipelineOptions<'a>,
    /// AI 颜色那条路由仍把自己当作"已补偿"并用 0.99 重扫边界，但它跳过普通的曝光补偿。只供上层
    /// 分派表达这条已恢复的分支；底层调用方保持 `false`。
    pub compensated_coverage_without_exposure_gains: bool,
    /// 可选的融合加速器。
    pub accelerated_blend: Option<&'a mut dyn FlowSeamBlending>,
}

impl Default for FlowStitchOptions<'_> {
    fn default() -> Self {
        Self {
            flow: PisFlowOptions::default(),
            enable_sun_glare: false,
            sun_glare_gamma: None,
            sun_glare_low_level: false,
            sun_glare_device_type: 2,
            seam_overlap_ratio: 0.038,
            temporal_state: None,
            blend: BlendOptions {
                mode: BlendMode::MultibandLowHigh,
                master_gain: 1.0,
                slave_gain: 1.0,
                seam_row: Vec::new(),
                multiband_step: 2,
            },
            update_dynamic_boundaries: true,
            exposure_gains: None,
            compensate: false,
            column_correction: None,
            exposure: ExposurePipelineOptions::default(),
            compensated_coverage_without_exposure_gains: false,
            accelerated_blend: None,
        }
    }
}

/// [`stitch_flow_seams`] 的结果。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FlowSeamStitchResult {
    /// 融合后的 seam 带。
    pub seam: ImageBuffer,
    /// 双向光流估计结果。
    pub flow: BidirectionalFlow,
    /// 覆盖边界。
    pub boundaries: WarpedMaskBoundaries,
    /// 去眩光带回的 gamma 图。
    pub sun_glare_gamma: Option<ImageBuffer>,
}

/// [`stitch_dual_fisheye_with_flow`] 的结果。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FlowStitchResult {
    /// 合成后的全景图。
    pub panorama: ImageBuffer,
    /// 双向光流估计结果。
    pub flow: BidirectionalFlow,
    /// 换算回完整全景坐标系的覆盖边界。
    pub boundaries: WarpedMaskBoundaries,
    /// 便捷入口送进 seam 内核的近似起始行。见 [`approximate_seam_crop`]：它不是产品 `PanoRect` 的提取
    /// 结果。
    pub seam_crop_y: usize,
    /// 便捷入口送进 seam 内核的近似高度。
    pub seam_crop_height: usize,
    /// 去眩光带回的 gamma 图。
    pub sun_glare_gamma: Option<ImageBuffer>,
}

fn make_error(code: ErrorCode, message: &'static str) -> Error {
    Error::new(domain::CONTRACTS, code, message)
}

fn crop_span(image: &ImageBuffer, crop: SeamCrop) -> ImageSpan<'_> {
    let mut span = image.span();
    let offset = crop.first_row * image.row_stride;
    span.data = &image.pixels[offset..];
    span.descriptor.height = crop.height as u32;
    span
}

/// 对已提取的两张 seam 纹理执行：去眩光 → 估流 → 对齐 warp → 曝光补偿 → 覆盖扫描 → 融合。
///
/// `static_boundaries` 只在 `update_dynamic_boundaries == false` 时读取，且必须每列都有；否则返回
/// 错误。
///
/// # Errors
///
/// 输入视图不合法、两路尺寸或格式不一致、不是 RGBA/BGRA、关闭动态边界但未提供完整静态边界，或内部
/// 去眩光、光流估计、warp、曝光补偿、边界扫描、融合任一步失败时返回错误。
pub fn stitch_flow_seams(
    upper: &ImageSpan<'_>,
    lower: &ImageSpan<'_>,
    options: &mut FlowStitchOptions<'_>,
    static_boundaries: Option<&WarpedMaskBoundaries>,
) -> Result<FlowSeamStitchResult> {
    let _stitch_profile = ProfileScope::new("PISFlowAB stitch total");
    upper.validate()?;
    lower.validate()?;
    if upper.descriptor.width != lower.descriptor.width
        || upper.descriptor.height != lower.descriptor.height
    {
        return Err(make_error(
            ErrorCode::InvalidArgument,
            "光流拼接要求两张 seam 输入尺寸相同",
        ));
    }
    if upper.descriptor.sample != lower.descriptor.sample
        || upper.descriptor.channels != lower.descriptor.channels
        || (upper.descriptor.channels != ChannelOrder::Rgba
            && upper.descriptor.channels != ChannelOrder::Bgra)
    {
        return Err(make_error(
            ErrorCode::Unsupported,
            "光流拼接要求同格式、带 alpha 的四通道 seam 输入",
        ));
    }
    let width = upper.descriptor.width as usize;
    if !options.update_dynamic_boundaries {
        // 缺静态边界不是"退化成动态刷新"，是错误：悄悄改用动态边界会让"这一帧固定用上一次的几何"
        // 这个意图失效，而画面看起来仍然合理。
        let Some(bounds) = static_boundaries else {
            return Err(make_error(
                ErrorCode::InvalidArgument,
                "关闭动态边界刷新时必须提供每列完整的静态边界",
            ));
        };
        if bounds.first_image_last_valid_row.len() != width
            || bounds.second_image_first_valid_row.len() != width
        {
            return Err(make_error(
                ErrorCode::InvalidArgument,
                "关闭动态边界刷新时必须提供每列完整的静态边界",
            ));
        }
    }

    let sun_glare_result = {
        let mut preparation_profile = ProfileScope::new("PISFlowAB low preparation");
        let low_preparer = options
            .accelerated_blend
            .as_deref_mut()
            .and_then(FlowSeamBlending::low_image_preparer);
        let sun_glare_options = AbSunGlareOptions {
            copy_unmodified_full: false,
            low_preparer,
            entry: DjiPisFlowAbSunGlareEntry::FlowStitch,
            enable_sun_glare: options.enable_sun_glare,
            low_level: options.sun_glare_low_level,
            coarsest_scale: options.flow.coarsest_scale,
            device_type: options.sun_glare_device_type,
        };
        let sun_glare =
            apply_ab_sun_glare(*upper, *lower, options.sun_glare_gamma, sun_glare_options);
        preparation_profile.finish();
        sun_glare?
    };

    let full_upper = if sun_glare_result.rendered {
        sun_glare_result.upper.span()
    } else {
        *upper
    };
    let full_lower = if sun_glare_result.rendered {
        sun_glare_result.lower.span()
    } else {
        *lower
    };

    // 见模块文档：low 是去眩光**之前**那一份，full 才是可能被改写的。改用 estimate_pis_flow 让它自己
    // 下采样，实测五档全部分叉（含去眩光关闭的四档）。
    let flow = {
        let mut flow_profile = ProfileScope::new("PISFlowAB flow solver");
        let estimated = estimate_pis_flow_with_prepared_low(
            &full_upper,
            &full_lower,
            &sun_glare_result.upper_low.span(),
            &sun_glare_result.lower_low.span(),
            options.flow,
            options.temporal_state.as_deref_mut(),
        );
        flow_profile.finish();
        estimated?
    };

    let accelerate_blend = options.accelerated_blend.is_some()
        && options.blend.mode == BlendMode::MultibandLowHigh
        && options.blend.master_gain == 1.0
        && options.blend.slave_gain == 1.0;

    if accelerate_blend
        && options.update_dynamic_boundaries
        && options.exposure_gains.is_none()
        && options.compensate
        && options.column_correction.is_none()
        && let Some(blend) = options.accelerated_blend.as_deref_mut()
    {
        let composed = blend.warp_and_compose_with_exposure(
            &full_upper,
            &full_lower,
            &flow,
            &mut options.exposure,
            0.99,
            options.blend.multiband_step,
        )?;
        return Ok(FlowSeamStitchResult {
            seam: composed.seam,
            flow,
            boundaries: composed.boundaries,
            sun_glare_gamma: sun_glare_result.gamma,
        });
    }

    let mut fusion_views = {
        let mut warp_profile = ProfileScope::new("PISFlowAB warp complete");
        let warped = match options.accelerated_blend.as_deref_mut() {
            Some(blend) => blend.warp(&full_upper, &full_lower, &flow),
            None => warp_flow_aligned_pair_with_flow(&full_upper, &full_lower, &flow),
        };
        warp_profile.finish();
        warped?
    };

    let corrected_columns = if let Some(correct) = options.column_correction.as_deref_mut() {
        [fusion_views.upper, fusion_views.lower] =
            correct(&fusion_views.upper.span(), &fusion_views.lower.span())?;
        true
    } else {
        false
    };
    let computed_gains;
    let mut active_gains = if corrected_columns {
        None
    } else {
        options.exposure_gains
    };
    if accelerate_blend
        && options.update_dynamic_boundaries
        && let Some(blend) = options.accelerated_blend.as_deref_mut()
    {
        let threshold = if active_gains.is_none()
            && !corrected_columns
            && !options.compensate
            && !options.compensated_coverage_without_exposure_gains
        {
            0.5
        } else {
            0.99
        };
        let composed = blend.compose(
            &fusion_views.upper.span(),
            &fusion_views.lower.span(),
            active_gains,
            threshold,
            options.blend.multiband_step,
        )?;
        return Ok(FlowSeamStitchResult {
            seam: composed.seam,
            flow,
            boundaries: composed.boundaries,
            sun_glare_gamma: sun_glare_result.gamma,
        });
    }

    if active_gains.is_none() && options.compensate && !corrected_columns {
        let _profile = ProfileScope::new("PISFlowAB exposure statistics");
        computed_gains = if options.exposure.statistics_computer.is_some() {
            compute_exposure_gain_field(
                &fusion_views.upper.span(),
                &fusion_views.lower.span(),
                &mut options.exposure,
            )?
        } else {
            let mut local_exposure = ExposurePipelineOptions {
                histogram_prepass: options.exposure.histogram_prepass,
                block_analysis: options.exposure.block_analysis,
                temporal_state: options.exposure.temporal_state.as_deref_mut(),
                device_type: options.exposure.device_type,
                statistics_computer: options
                    .accelerated_blend
                    .as_deref_mut()
                    .and_then(FlowSeamBlending::exposure_statistics_computer),
            };
            compute_exposure_gain_field(
                &fusion_views.upper.span(),
                &fusion_views.lower.span(),
                &mut local_exposure,
            )?
        };
        active_gains = Some(&computed_gains);
    }

    if let Some(gains) = active_gains {
        let _profile = ProfileScope::new("PISFlowAB exposure apply");
        let compensated = apply_exposure_compensation(
            &fusion_views.upper.span(),
            &fusion_views.lower.span(),
            gains,
        )?;
        fusion_views.upper = compensated.upper;
        fusion_views.lower = compensated.lower;
    }

    let boundaries = if options.update_dynamic_boundaries {
        let _profile = ProfileScope::new("PISFlowAB boundaries");
        // AI 颜色那条路由没跑普通补偿，却仍要按"已补偿"用 0.99 重扫。
        let coverage_threshold = if active_gains.is_none()
            && !corrected_columns
            && !options.compensated_coverage_without_exposure_gains
        {
            0.5
        } else {
            0.99
        };
        update_warped_mask_boundaries(
            &fusion_views.upper.span(),
            &fusion_views.lower.span(),
            coverage_threshold,
        )?
    } else if let Some(bounds) = static_boundaries {
        bounds.clone()
    } else {
        return Err(make_error(
            ErrorCode::InvalidArgument,
            "关闭动态边界刷新时必须提供每列完整的静态边界",
        ));
    };

    let seam = {
        let _blend_profile = ProfileScope::new("PISFlowAB blend");
        if accelerate_blend && let Some(blend) = options.accelerated_blend.as_deref_mut() {
            blend.multiband(
                &fusion_views.upper.span(),
                &fusion_views.lower.span(),
                &boundaries,
                options.blend.multiband_step,
            )?
        } else {
            blend_warped_by_mode(
                &fusion_views.upper.span(),
                &fusion_views.lower.span(),
                &boundaries,
                &options.blend,
            )?
        }
    };

    Ok(FlowSeamStitchResult {
        seam,
        flow,
        boundaries,
        sun_glare_gamma: sun_glare_result.gamma,
    })
}

/// 从两张鱼眼原图走完整条：建表 → warp → 截 seam 带 → [`stitch_flow_seams`] → 贴回全景。
///
/// # Errors
///
/// 输入视图不合法、不是同格式四通道 RGBA，或建表、remap 渲染、seam 几何计算、光流 seam 拼接、全景
/// 合成任一步失败时返回错误。
pub fn stitch_dual_fisheye_with_flow(
    master: &ImageSpan<'_>,
    slave: &ImageSpan<'_>,
    calibration: &DualLensCalibration,
    remap_options: &RemapOptions,
    view_hold: &ViewHoldOptions,
    options: &mut FlowStitchOptions<'_>,
) -> Result<FlowStitchResult> {
    master.validate()?;
    slave.validate()?;
    if master.descriptor.sample != slave.descriptor.sample
        || master.descriptor.channels != slave.descriptor.channels
        || master.descriptor.channels != ChannelOrder::Rgba
    {
        return Err(make_error(
            ErrorCode::Unsupported,
            "光流拼接要求同格式、带 alpha 的四通道输入，alpha 是有效性掩码",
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
        stitch_type: 0,
        seam_overlap_ratio: options.seam_overlap_ratio,
        ..SeamGeometryOptions::default()
    };
    let seam_geometry = calculate_seam_geometry(&seam_geometry_options)?;
    let crop = approximate_seam_crop(
        panorama_height,
        remap_options,
        seam_geometry.extracted_height,
    );

    let upper_seam = crop_span(&static_views.upper, crop);
    let lower_seam = crop_span(&static_views.lower, crop);

    let full_static = WarpedMaskBoundaries {
        first_image_last_valid_row: remap.slave_last_valid_row,
        second_image_first_valid_row: remap.master_first_valid_row,
    };
    let cropped_static = crop_mask_boundaries(&full_static, crop.first_row, crop.height);
    let static_ref = if options.update_dynamic_boundaries {
        None
    } else {
        Some(&cropped_static)
    };
    let mut stitched = stitch_flow_seams(&upper_seam, &lower_seam, options, static_ref)?;

    let panorama = compose_panorama_from_seam(
        &static_views.upper.span(),
        &static_views.lower.span(),
        &stitched.seam.span(),
        crop.first_row,
    )?;

    translate_mask_boundaries(&mut stitched.boundaries, crop.first_row, panorama_height);
    Ok(FlowStitchResult {
        panorama,
        flow: stitched.flow,
        boundaries: stitched.boundaries,
        seam_crop_y: crop.first_row,
        seam_crop_height: crop.height,
        sun_glare_gamma: stitched.sun_glare_gamma,
    })
}
