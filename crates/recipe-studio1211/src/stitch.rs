// SPDX-License-Identifier: LicenseRef-Proprietary

//! 双鱼眼拼接的**编排**。
//!
//! 这里没有算法。每一步——去眩光、曝光增益场、曝光补偿、alpha 覆盖扫描、remap 建表、
//! warp、融合——都在各自的模块里，都已逐位对照过。这个模块只负责把它们按产品的顺序串
//! 起来。
//!
//! 之所以单独成模块而不是塞进 [`crate::panorama_remap`]：顺序本身是契约。补偿必须在扫描
//! 之前（补偿会改写 alpha，扫描的阈值也随之从 0.5 变成 0.99），扫描必须在融合之前。换一个
//! 次序不报错，只是接缝挪位、过渡带变宽。把顺序和算法放在同一个文件里，正是旧实现里
//! `applyPanoramaRemap` 长到三百行的起点。
//!
//! ## 补偿与阈值是**联动**的
//!
//! [`update_warped_mask_boundaries`] 的覆盖阈值在未补偿时是 0.5、补偿后是 0.99。这不是
//! 可调参数：补偿内核会把 alpha 略小于 1 的像素抬到接近 1，用 0.5 去扫补偿后的图会把过渡
//! 带整体外扩。两者必须一起改。

use pano_contracts::{ChannelOrder, bytes_per_pixel};
use pano_core::{Error, ErrorCode, Result, domain};
use pano_provider_host::image16::{Rgba16Buffer, Rgba16Span};
use pano_provider_host::seam_blend::WarpedMaskBoundaries;
use pano_provider_host::{ImageBuffer, ImageSpan};

use crate::ab_sun_glare::{AbSunGlareOptions, DjiPisFlowAbSunGlareEntry, apply_ab_sun_glare};
use crate::exposure_field::{
    ExposureGainField, ExposurePipelineOptions, apply_exposure_compensation,
    compute_exposure_gain_field,
};
use crate::multiband::{MultiBandOptions, NnColorBlendPath, blend_multi_band_low_high};
use crate::nn_color::{
    blend_nn_color_multi_band, blend_nn_color_novel_linear, blend_nn_color_seam_linear,
    nn_color_blend_options,
};
use crate::optical_flow::update_warped_mask_boundaries;
use crate::pano_mesh::DualLensCalibration;
use crate::panorama_remap::{
    RemapOptions, blend_remap, blend_remap_rgba16, build_panorama_remap, render_remap_views,
};
use crate::view_hold::ViewHoldOptions;
use crate::warped_blend::{
    BlendMode, BlendOptions, apply_scalar_gain, blend_warped_panorama, is_linear_blend_mode,
};

/// seam 带在全景里的位置。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SeamCrop {
    /// 起始行。
    pub first_row: usize,
    /// 行数。
    pub height: usize,
}

fn invalid_argument(message: &str) -> Error {
    Error::new(domain::CONTRACTS, ErrorCode::InvalidArgument, message)
}

/// `std::clamp` 的语义：先比下界、再比上界。上下界颠倒时 C++ 是未定义行为，这里不 panic，
/// 按比较顺序给出一个值。
fn cpp_clamp(value: i64, low: i64, high: i64) -> i64 {
    if value < low {
        low
    } else if high < value {
        high
    } else {
        value
    }
}

fn row_bytes(image: &ImageSpan<'_>) -> usize {
    bytes_per_pixel(image.descriptor.sample, image.descriptor.channels)
        * image.descriptor.width as usize
}

fn copy_span(image: &ImageSpan<'_>) -> Result<ImageBuffer> {
    let mut output = ImageBuffer::allocate(image.descriptor)?;
    let bytes = row_bytes(image);
    for y in 0..image.descriptor.height as usize {
        output.row_mut(y)[..bytes].copy_from_slice(&image.row(y)[..bytes]);
    }
    Ok(output)
}

/// 为**没有** CSV/EIS 网格的便捷入口挑一条近似的中央带。
///
/// 它不冒充产品的 `PanoRect` 提取：产品按标定网格取 seam，这里只是按重叠区中心居中截
/// 一条。两者在同一张图上给出的行范围不同，所以便捷入口的结果**不能**当作产品输出的对照
/// 基准——它只是"没有网格时也能跑完整条链"的那条路。
#[must_use]
#[expect(clippy::manual_midpoint, reason = "逐字保留 0.5 * (a + b) 的求值顺序")]
pub fn approximate_seam_crop(
    panorama_height: usize,
    options: &RemapOptions,
    requested_height: usize,
) -> SeamCrop {
    let height = requested_height.min(panorama_height);
    let center = 0.5 * (options.master_overlap_begin + options.master_overlap_end);
    // std::llround：四舍五入（中点远离零）。
    let centered_row = (center * panorama_height as f64 - 0.5 * height as f64).round() as i64;
    let first_row = cpp_clamp(centered_row, 0, (panorama_height - height) as i64) as usize;
    SeamCrop { first_row, height }
}

/// 把拼好的 seam 带贴回全景：带以上取 upper、带以内取 seam、带以下取 lower。
///
/// # Errors
///
/// 视图非法时透传其错误；上下视图尺寸或格式不同、seam 格式不同或落在全景行范围外时返回
/// [`ErrorCode::InvalidArgument`]。
pub fn compose_panorama_from_seam(
    upper: &ImageSpan<'_>,
    lower: &ImageSpan<'_>,
    seam: &ImageSpan<'_>,
    first_row: usize,
) -> Result<ImageBuffer> {
    upper.validate()?;
    lower.validate()?;
    seam.validate()?;
    let height = upper.descriptor.height as usize;
    let seam_height = seam.descriptor.height as usize;
    if upper.descriptor.width != lower.descriptor.width
        || upper.descriptor.height != lower.descriptor.height
        || upper.descriptor.sample != lower.descriptor.sample
        || upper.descriptor.channels != lower.descriptor.channels
        || seam.descriptor.width != upper.descriptor.width
        || seam.descriptor.sample != upper.descriptor.sample
        || seam.descriptor.channels != upper.descriptor.channels
        || first_row > height
        || seam_height > height - first_row
    {
        return Err(invalid_argument(
            "接缝回填要求上下视图同尺寸同格式，且 seam 落在全景行范围内",
        ));
    }

    let mut output = ImageBuffer::allocate(upper.descriptor)?;
    let bytes = row_bytes(upper);
    for y in 0..height {
        let source = if y < first_row {
            upper.row(y)
        } else if y < first_row + seam_height {
            seam.row(y - first_row)
        } else {
            lower.row(y)
        };
        output.row_mut(y)[..bytes].copy_from_slice(&source[..bytes]);
    }
    Ok(output)
}

/// 把全景坐标系的逐列边界搬进 seam 带的坐标系，越界夹取。
///
/// 两条边界的上界**不同**：upper 的末行夹到 height-1，lower 的首行夹到 height。后者多
/// 一格是因为"整列都没有下路"用 height 表示，夹到 height-1 会把它误作"最后一行有效"。
#[must_use]
pub fn crop_mask_boundaries(
    source: &WarpedMaskBoundaries,
    first_row: usize,
    height: usize,
) -> WarpedMaskBoundaries {
    let width = source.first_image_last_valid_row.len();
    let offset = first_row as i64;
    let last = height.wrapping_sub(1) as i64;
    let end = height as i64;
    let first_image_last_valid_row = source
        .first_image_last_valid_row
        .iter()
        .map(|&value| cpp_clamp(i64::from(value) - offset, 0, last) as i32)
        .collect();
    // C++ 先按第一条边界的列数 resize 第二条，再逐列读源的第二条边界。
    let second_image_first_valid_row = (0..width)
        .map(|x| {
            let value = source
                .second_image_first_valid_row
                .get(x)
                .copied()
                .unwrap_or_default();
            cpp_clamp(i64::from(value) - offset, 0, end) as i32
        })
        .collect();
    WarpedMaskBoundaries {
        first_image_last_valid_row,
        second_image_first_valid_row,
    }
}

/// 反向：把 seam 带坐标系的边界搬回全景坐标系。
pub fn translate_mask_boundaries(
    boundaries: &mut WarpedMaskBoundaries,
    first_row: usize,
    panorama_height: usize,
) {
    let offset = first_row as i64;
    let last = panorama_height.wrapping_sub(1) as i64;
    let end = panorama_height as i64;
    for value in &mut boundaries.first_image_last_valid_row {
        *value = cpp_clamp(i64::from(*value) + offset, 0, last) as i32;
    }
    for value in &mut boundaries.second_image_first_valid_row {
        *value = cpp_clamp(i64::from(*value) + offset, 0, end) as i32;
    }
}

/// 简单拼接链的选项。
pub struct SimpleStitchOptions<'a> {
    /// 融合参数。
    pub blend: BlendOptions,
    /// 对应产品 simpleStitchSeams 的宿主前导。equal / equal-mask 两种选择必须设为
    /// `false`——产品在那两条路上根本不进入去眩光。
    pub run_sun_glare_host: bool,
    /// 是否执行去眩光渲染。
    pub enable_sun_glare: bool,
    /// 为空等价于 Objective-C 的 nil：只刷新产品的私有 low，不执行去眩光 render。
    pub sun_glare_gamma: Option<&'a ImageSpan<'a>>,
    /// 去眩光的设备类型。
    pub sun_glare_device_type: i32,
    /// 为 `true` 且 `exposure_gains` 为空时，内部跑完整的分析/求解链。
    pub compensate: bool,
    /// 调用方给的增益场优先。保留这个入口是为了让分析阶段可以复用或替换。
    pub exposure_gains: Option<&'a ExposureGainField>,
    /// 内部求解增益场时的编排选项。
    pub exposure: ExposurePipelineOptions<'a>,
}

impl Default for SimpleStitchOptions<'_> {
    fn default() -> Self {
        Self {
            blend: BlendOptions::default(),
            run_sun_glare_host: true,
            enable_sun_glare: false,
            sun_glare_gamma: None,
            sun_glare_device_type: 2,
            compensate: false,
            exposure_gains: None,
            exposure: ExposurePipelineOptions::default(),
        }
    }
}

/// [`stitch_simple_seams`] 的结果。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SimpleSeamStitchResult {
    /// 融合后的 seam 带。
    pub seam: ImageBuffer,
    /// 扫描出的逐列边界。
    pub boundaries: WarpedMaskBoundaries,
    /// 未启用补偿时为空；内部计算时返回实际用上的那一份。
    pub computed_exposure_gains: ExposureGainField,
    /// 是否施加了补偿。
    pub compensated: bool,
    /// 去眩光带回的 gamma 图。
    pub sun_glare_gamma: Option<ImageBuffer>,
}

/// [`stitch_dual_fisheye_simple`] 的结果。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SimpleStitchResult {
    /// 拼好的全景。
    pub panorama: ImageBuffer,
    /// 扫描出的逐列边界。
    pub boundaries: WarpedMaskBoundaries,
    /// 未启用补偿时为空；内部计算时返回实际用上的那一份。
    pub computed_exposure_gains: ExposureGainField,
    /// 是否施加了补偿。
    pub compensated: bool,
    /// 去眩光带回的 gamma 图。
    pub sun_glare_gamma: Option<ImageBuffer>,
}

/// 按融合模式路由到已迁好的入口。**这是编排，算法一条都不在这里：**
///
/// - 五种线性模式 → [`blend_warped_panorama`]；
/// - multiband 两种 → 先 [`apply_scalar_gain`] 施加两路增益，再
///   [`blend_multi_band_low_high`]；
/// - 三种 AI-color → 同样先施加增益，再交给 [`crate::nn_color`] 的 NN 入口。
///
/// 增益那一步**只对 multiband 与 AI-color 做**：线性模式在融合内部乘增益，在外面先乘一遍
/// 会乘两次。这条不对称来自产品，不是简化。
///
/// # Errors
///
/// 透传各融合入口与增益施加的错误。
pub fn blend_warped_by_mode(
    upper: &ImageSpan<'_>,
    lower: &ImageSpan<'_>,
    boundaries: &WarpedMaskBoundaries,
    blend: &BlendOptions,
) -> Result<ImageBuffer> {
    if is_linear_blend_mode(blend.mode) {
        return blend_warped_panorama(upper, lower, boundaries, blend);
    }
    // multiband 与 AI-color 在融合内部不乘增益，所以在这里先乘。
    let gained_upper;
    let gained_lower;
    let view_upper = if blend.slave_gain == 1.0 {
        *upper
    } else {
        gained_upper = apply_scalar_gain(upper, blend.slave_gain)?;
        gained_upper.span()
    };
    let view_lower = if blend.master_gain == 1.0 {
        *lower
    } else {
        gained_lower = apply_scalar_gain(lower, blend.master_gain)?;
        gained_lower.span()
    };

    let panorama_height = upper.descriptor.height as usize;
    let last_valid = &boundaries.first_image_last_valid_row;
    let first_valid = &boundaries.second_image_first_valid_row;
    match blend.mode {
        BlendMode::MultibandAiColor => {
            let color_options =
                nn_color_blend_options(panorama_height, NnColorBlendPath::Multiband)?;
            let blended = blend_nn_color_multi_band(
                &view_upper,
                &view_lower,
                last_valid,
                first_valid,
                &color_options,
                blend.multiband_step,
            )?;
            Ok(blended.image)
        }
        BlendMode::NovelLinearAiColor => {
            let color_options =
                nn_color_blend_options(panorama_height, NnColorBlendPath::NovelLinear)?;
            let blended = blend_nn_color_novel_linear(
                &view_upper,
                &view_lower,
                last_valid,
                first_valid,
                &color_options,
            )?;
            Ok(blended.image)
        }
        BlendMode::SeamLinearAiColor => {
            let color_options =
                nn_color_blend_options(panorama_height, NnColorBlendPath::SeamLinear)?;
            let blended = blend_nn_color_seam_linear(
                &view_upper,
                &view_lower,
                last_valid,
                first_valid,
                &blend.seam_row,
                &color_options,
            )?;
            Ok(blended.image)
        }
        BlendMode::MultibandLowHigh | BlendMode::MultibandSeamLowHigh => {
            let multiband = MultiBandOptions {
                band_step: blend.multiband_step,
                // seam 行只在 seam 变体上给：非 seam 变体拿到非空 seam_y 会改走另一条
                // shader。
                seam_y: if blend.mode == BlendMode::MultibandSeamLowHigh {
                    blend.seam_row.clone()
                } else {
                    Vec::new()
                },
            };
            blend_multi_band_low_high(
                &view_upper,
                &view_lower,
                last_valid,
                first_valid,
                &multiband,
            )
        }
        _ => Err(invalid_argument("未知的融合模式")),
    }
}

/// 对**已经 warp 好**的两张 seam 纹理执行产品的 simpleStitchSeams 顺序：去眩光 → 曝光
/// 增益场 → 曝光补偿 → alpha 覆盖扫描 → 融合。
///
/// 两张输入必须同尺寸、同格式且带 alpha：alpha 在这条链上是覆盖掩码，不带 alpha 的话扫描
/// 无从下手。
///
/// `options` 以可变引用传入：内部求解增益场时可能更新调用方挂在
/// [`ExposurePipelineOptions::temporal_state`] 上的跨帧状态。
///
/// # Errors
///
/// 视图非法时透传其错误；两张输入尺寸或格式不同、不是 RGBA 时返回
/// [`ErrorCode::InvalidArgument`]；透传各步骤的错误。
pub fn stitch_simple_seams(
    upper: &ImageSpan<'_>,
    lower: &ImageSpan<'_>,
    options: &mut SimpleStitchOptions<'_>,
) -> Result<SimpleSeamStitchResult> {
    upper.validate()?;
    lower.validate()?;
    if upper.descriptor.width != lower.descriptor.width
        || upper.descriptor.height != lower.descriptor.height
    {
        return Err(invalid_argument(
            "simpleStitchSeams 要求两张 seam 纹理尺寸相同",
        ));
    }
    if upper.descriptor.sample != lower.descriptor.sample
        || upper.descriptor.channels != lower.descriptor.channels
        || upper.descriptor.channels != ChannelOrder::Rgba
    {
        return Err(invalid_argument(
            "simpleStitchSeams 需要同格式、带 alpha 的四通道 seam 纹理",
        ));
    }

    let mut fusion_upper;
    let mut fusion_lower;
    let mut sun_glare_gamma = None;
    if options.run_sun_glare_host {
        let sun_glare_options = AbSunGlareOptions {
            entry: DjiPisFlowAbSunGlareEntry::SimpleStitch,
            enable_sun_glare: options.enable_sun_glare,
            device_type: options.sun_glare_device_type,
            ..AbSunGlareOptions::default()
        };
        // 未激活的组合仍把有效 gamma 原样带回结果，复现产品纹理未被改写。
        let result =
            apply_ab_sun_glare(*upper, *lower, options.sun_glare_gamma, sun_glare_options)?;
        fusion_upper = result.upper;
        fusion_lower = result.lower;
        sun_glare_gamma = result.gamma;
    } else {
        fusion_upper = copy_span(upper)?;
        fusion_lower = copy_span(lower)?;
    }

    let mut computed_gains = ExposureGainField::default();
    let mut active_gains = options.exposure_gains;
    if active_gains.is_none() && options.compensate {
        computed_gains = compute_exposure_gain_field(
            &fusion_upper.span(),
            &fusion_lower.span(),
            &mut options.exposure,
        )?;
        active_gains = Some(&computed_gains);
    }
    let compensated = active_gains.is_some();
    if let Some(gains) = active_gains {
        let pair = apply_exposure_compensation(&fusion_upper.span(), &fusion_lower.span(), gains)?;
        fusion_upper = pair.upper;
        fusion_lower = pair.lower;
    }

    // 阈值与补偿联动，见模块文档：补偿把接近 1 的 alpha 抬上去，0.5 会外扩过渡带。
    let boundaries = update_warped_mask_boundaries(
        &fusion_upper.span(),
        &fusion_lower.span(),
        if compensated { 0.99 } else { 0.5 },
    )?;
    let seam = blend_warped_by_mode(
        &fusion_upper.span(),
        &fusion_lower.span(),
        &boundaries,
        &options.blend,
    )?;

    Ok(SimpleSeamStitchResult {
        seam,
        boundaries,
        computed_exposure_gains: computed_gains,
        compensated,
        sun_glare_gamma,
    })
}

/// 从两张鱼眼原图走完整条：建表 → warp → [`stitch_simple_seams`] 那条 seam 链。
///
/// # Errors
///
/// 视图非法时透传其错误；两眼格式不同或不是 RGBA 时返回 [`ErrorCode::InvalidArgument`]；
/// 透传建表、warp 与 seam 链的错误。
pub fn stitch_dual_fisheye_simple(
    master: &ImageSpan<'_>,
    slave: &ImageSpan<'_>,
    calibration: &DualLensCalibration,
    remap_options: &RemapOptions,
    view_hold: &ViewHoldOptions,
    options: &mut SimpleStitchOptions<'_>,
) -> Result<SimpleStitchResult> {
    master.validate()?;
    slave.validate()?;
    if master.descriptor.sample != slave.descriptor.sample
        || master.descriptor.channels != slave.descriptor.channels
        || master.descriptor.channels != ChannelOrder::Rgba
    {
        return Err(invalid_argument(
            "simpleStitchSeams 需要同格式、带 alpha 的四通道输入",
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
    let rendered = render_remap_views(master, slave, &remap)?;
    let stitched = stitch_simple_seams(&rendered.upper.span(), &rendered.lower.span(), options)?;

    Ok(SimpleStitchResult {
        panorama: stitched.seam,
        boundaries: stitched.boundaries,
        computed_exposure_gains: stitched.computed_exposure_gains,
        compensated: stitched.compensated,
        sun_glare_gamma: stitched.sun_glare_gamma,
    })
}

/// 最短的便捷入口。
///
/// 带 alpha 的四通道（RGBA）输入走上面那条 DJI 链；其余格式退回"建表 + 直接融合"。这个
/// 分叉不是优化：不带 alpha 就没有覆盖掩码，去眩光与补偿都无从谈起，只能用建表时的几何
/// 边界。
///
/// # Errors
///
/// 视图非法时透传其错误；透传建表、seam 链或融合的错误。
pub fn stitch_dual_fisheye(
    master: &ImageSpan<'_>,
    slave: &ImageSpan<'_>,
    calibration: &DualLensCalibration,
    remap_options: &RemapOptions,
    view_hold: &ViewHoldOptions,
    blend: &BlendOptions,
) -> Result<ImageBuffer> {
    master.validate()?;
    slave.validate()?;
    if master.descriptor.sample == slave.descriptor.sample
        && master.descriptor.channels == slave.descriptor.channels
        && master.descriptor.channels == ChannelOrder::Rgba
    {
        let mut options = SimpleStitchOptions {
            blend: blend.clone(),
            ..SimpleStitchOptions::default()
        };
        let stitched = stitch_dual_fisheye_simple(
            master,
            slave,
            calibration,
            remap_options,
            view_hold,
            &mut options,
        )?;
        return Ok(stitched.panorama);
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
    blend_remap(master, slave, &remap, blend)
}

/// RGBA16 通路**没有**那条 DJI 链：去眩光与曝光补偿都只有 8 位实现。所以这里永远走"建表
/// + 直接融合"，不做格式分叉——分叉会让人以为高位深也享受补偿。
///
/// # Errors
///
/// 透传建表与融合的错误。
pub fn stitch_dual_fisheye_rgba16(
    master: &Rgba16Span<'_>,
    slave: &Rgba16Span<'_>,
    calibration: &DualLensCalibration,
    remap_options: &RemapOptions,
    view_hold: &ViewHoldOptions,
    blend: &BlendOptions,
) -> Result<Rgba16Buffer> {
    let remap = build_panorama_remap(
        calibration,
        master.width,
        master.height,
        slave.width,
        slave.height,
        remap_options,
        view_hold,
    )?;
    blend_remap_rgba16(master, slave, &remap, blend)
}
