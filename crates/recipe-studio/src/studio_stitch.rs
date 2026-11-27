// SPDX-License-Identifier: LicenseRef-Proprietary

//! 产品级的拼接分派。
//!
//! 它把「应用层配置」翻译成「调用哪条链、用什么参数」，**自己不算任何像素**。上面四条链
//! （simple / flow / AI / 高精度）都已各自迁出并逐位对照过，这里只负责选路。
//!
//! ## 大量分支的正确行为是**明确拒绝**
//!
//! 产品的若干条路由由版本锁定的 DJI Host 实现，那些 Host 已按 P0 迁出产品库
//! （见 `research/harness/dji-hosts/`）。这里对它们返回 [`ErrorCode::Unsupported`]，而**不是**静默
//! 改走精度不同的其他实现。这条是整个分派最重要的性质：一次配置落到没有实现的组合上，必须报错，而
//! 不是给出一幅"看起来对"的图。
//!
//! 受此约束明确拒绝的有：并行两阶段分发、dynamic 的 compensate 分发、53.0.0 的 AI 分发、非并行
//! ordinary AI 的严格分发。
//!
//! ## 便捷入口默认 fail-closed
//!
//! 从鱼眼原图走的那个入口没有产品的 `PanoRect`/`PanoSphere`，只能用中央裁剪近似。它默认拒绝，要显式
//! 设 `allow_approximate_pano_passes` 才放行——默认放行等于把近似结果当成产品 1:1。

use pano_core::{Error, ErrorCode, Result, domain};
use pano_provider_host::seam_blend::WarpedMaskBoundaries;
use pano_provider_host::{ImageBuffer, ImageSpan};

use crate::ai_stitch::{AiFlowStitchOptions, stitch_dual_fisheye_with_ai_flow};
use crate::exposure_field::{ExposureGainField, ExposurePipelineOptions};
use crate::flow_stitch::{FlowStitchOptions, stitch_dual_fisheye_with_flow, stitch_flow_seams};
use crate::pano_mesh::DualLensCalibration;
use crate::panorama_remap::RemapOptions;
use crate::stitch::{SimpleStitchOptions, stitch_dual_fisheye_simple, stitch_simple_seams};
use crate::studio_dispatch::{
    StudioDeviceType, StudioStitchType, is_parallel_stitching_enabled, resolve_device_type,
    resolve_stitch_type, resolve_whole_image_stitch_type,
};
use crate::view_hold::ViewHoldOptions;
use crate::warped_blend::{BlendMode, BlendOptions};

/// 高精度拼接子系统接口。
///
/// 高精度那条链是独立子系统，分派按接口注入它，而不是反过来依赖它的具体类型。
pub trait HighPrecisionStitcher {
    /// 拼接上下两张已提取的 seam 纹理。
    ///
    /// # Errors
    ///
    /// 由实现决定。
    fn stitch(&mut self, upper: &ImageSpan<'_>, lower: &ImageSpan<'_>) -> Result<ImageBuffer>;
}

/// 产品级拼接分派选项。
#[expect(
    clippy::struct_excessive_bools,
    reason = "逐字段对齐 C++ StudioStitchOptions 公开契约"
)]
pub struct StudioStitchOptions<'a> {
    /// 应用层拼接类型枚举值。
    pub stitch_type: i32,
    /// 产品版本字符串。已知映射：`10.1.0`→2、`10.2.0`→4、`53.0.0`→3，其余→2。
    pub product_version: String,
    /// 是否启用高精度路径。
    pub high_precision: bool,
    /// 是否启用去眩光渲染。
    pub enable_sun_glare: bool,
    /// 见模块文档：便捷入口默认 fail-closed。已提取 seam 的严格入口不读它。
    pub allow_approximate_pano_passes: bool,
    /// 并行拼接由一个总开关与一个 8 位掩码共同控制。掩码 bit 0 对应 dynamic、bit 1 对应 AI。默认取
    /// 本次已审计环境的有效 profile；要复现"配置缺失"的底层 fallback 得显式传 `false`，**不能只看
    /// 掩码推断**。
    pub enable_parallel_stitching: bool,
    /// 并行拼接位掩码。
    pub parallel_stitching_mask: u8,
    /// 为空等价于 Objective-C 的 nil：即使开了开关也跳过实际 render。
    pub sun_glare_gamma: Option<&'a ImageSpan<'a>>,
    /// 去眩光低档标志。
    pub sun_glare_low_level: bool,
    /// 三个独立的运行时开关。主编辑路径三者皆假；proxy/转码会打开后两个。
    pub use_lsc: bool,
    /// 低级颜色调整开关。
    pub low_level_color_adjust: bool,
    /// 低级颜色混合开关。
    pub low_level_color_blend: bool,
    /// `high_precision` 为真时必须提供。
    pub high_precision_stitcher: Option<&'a mut dyn HighPrecisionStitcher>,
    /// simple、dynamic 与 `DEVICE_TYPE` 2/4 的 AI 共用这份补偿配置。equal 两种 selector 根本不接收它。
    pub compensate: bool,
    /// 外部提供的曝光增益场（可选）。
    pub exposure_gains: Option<&'a ExposureGainField>,
    /// 曝光增益场求解管线选项。
    pub exposure: ExposurePipelineOptions<'a>,
    /// simple / equal 两条路用它的增益；分派会按 `stitch_type` 覆盖 mode。
    pub simple_blend: BlendOptions,
    /// 分派会按产品版本**强制**覆盖 `flow.flow.coarsest_scale`（2/4→1、3→2）；只有底层直接入口才读
    /// 调用方给的值。
    pub flow: FlowStitchOptions<'a>,
    /// AI 光流拼接选项。
    pub ai_flow: AiFlowStitchOptions<'a>,
}

impl Default for StudioStitchOptions<'_> {
    fn default() -> Self {
        Self {
            stitch_type: 0,
            product_version: "53.0.0".to_owned(),
            high_precision: false,
            enable_sun_glare: false,
            allow_approximate_pano_passes: false,
            enable_parallel_stitching: true,
            parallel_stitching_mask: 0xFF,
            sun_glare_gamma: None,
            sun_glare_low_level: false,
            use_lsc: false,
            low_level_color_adjust: false,
            low_level_color_blend: false,
            high_precision_stitcher: None,
            compensate: false,
            exposure_gains: None,
            exposure: ExposurePipelineOptions::default(),
            simple_blend: BlendOptions::default(),
            flow: FlowStitchOptions::default(),
            ai_flow: AiFlowStitchOptions::default(),
        }
    }
}

/// [`stitch_extracted_seams_with_studio_dispatch`] 的结果。
#[derive(Clone, Debug, PartialEq)]
pub struct StudioSeamStitchResult {
    /// 融合后的 seam 图像。
    pub seam: ImageBuffer,
    /// 解析出的拼接类型。
    pub resolved_type: StudioStitchType,
    /// 解析出的设备类型。
    pub device_type: StudioDeviceType,
    /// 是否走了高精度分支。
    pub used_high_precision: bool,
    /// 是否走了 `NNColor` 颜色调整分支。
    pub used_nn_color_adjustment: bool,
    /// 去眩光带回的 gamma 图。
    pub sun_glare_gamma: Option<ImageBuffer>,
}

impl Default for StudioSeamStitchResult {
    fn default() -> Self {
        Self {
            seam: ImageBuffer::default(),
            resolved_type: StudioStitchType::DynamicFlow,
            device_type: StudioDeviceType::Type2,
            used_high_precision: false,
            used_nn_color_adjustment: false,
            sun_glare_gamma: None,
        }
    }
}

/// [`stitch_dual_fisheye_with_studio_dispatch`] 的结果。
#[derive(Clone, Debug, PartialEq)]
pub struct StudioStitchResult {
    /// 合成后的全景图。
    pub panorama: ImageBuffer,
    /// 解析出的拼接类型。
    pub resolved_type: StudioStitchType,
    /// 去眩光带回的 gamma 图。
    pub sun_glare_gamma: Option<ImageBuffer>,
    /// 是否走了 `NNColor` 颜色调整分支。
    pub used_nn_color_adjustment: bool,
}

impl Default for StudioStitchResult {
    fn default() -> Self {
        Self {
            panorama: ImageBuffer::default(),
            resolved_type: StudioStitchType::DynamicFlow,
            sun_glare_gamma: None,
            used_nn_color_adjustment: false,
        }
    }
}

fn make_error(code: ErrorCode, message: &'static str) -> Error {
    Error::new(domain::CONTRACTS, code, message)
}

/// dynamic 那条路由的 flow 参数装配。seam 入口与便捷入口用的是同一套规则，写两份迟早会分叉。
fn with_dynamic_flow_options<'a, R>(
    options: &mut StudioStitchOptions<'a>,
    device_type: StudioDeviceType,
    use_nn_color: bool,
    f: impl FnOnce(&mut FlowStitchOptions<'a>) -> Result<R>,
) -> Result<R> {
    let mut flow = core::mem::take(&mut options.flow);
    let saved_flow = flow.flow;
    let saved_enable_sun_glare = flow.enable_sun_glare;
    let saved_sun_glare_gamma = flow.sun_glare_gamma;
    let saved_sun_glare_low_level = flow.sun_glare_low_level;
    let saved_sun_glare_device_type = flow.sun_glare_device_type;
    let saved_blend = flow.blend.clone();
    let saved_compensated_coverage = flow.compensated_coverage_without_exposure_gains;
    let saved_compensate = flow.compensate;
    let saved_exposure_gains = flow.exposure_gains;

    // 这个值由产品版本**固定**，不是由 seam 尺寸或调用方默认值决定。
    flow.flow.coarsest_scale = if device_type == StudioDeviceType::Type3 {
        2
    } else {
        1
    };
    flow.enable_sun_glare = options.enable_sun_glare;
    flow.sun_glare_gamma = options.sun_glare_gamma;
    flow.sun_glare_low_level = options.sun_glare_low_level;
    flow.sun_glare_device_type = device_type as i32;
    if use_nn_color {
        flow.blend.mode = if options.low_level_color_blend {
            BlendMode::NovelLinearAiColor
        } else {
            BlendMode::MultibandAiColor
        };
        // NNColor 跳过普通补偿，却仍按"已补偿"用 0.99 重扫边界。
        flow.compensated_coverage_without_exposure_gains = true;
    } else {
        flow.blend.mode = if options.low_level_color_blend {
            BlendMode::NovelLinear
        } else {
            BlendMode::MultibandLowHigh
        };
    }
    let swapped_exposure = options.compensate && !use_nn_color;
    if swapped_exposure {
        flow.compensate = true;
        core::mem::swap(&mut flow.exposure, &mut options.exposure);
    }
    if options.exposure_gains.is_some() {
        flow.exposure_gains = options.exposure_gains;
    }

    let result = f(&mut flow);

    if swapped_exposure {
        core::mem::swap(&mut flow.exposure, &mut options.exposure);
    }
    flow.flow = saved_flow;
    flow.enable_sun_glare = saved_enable_sun_glare;
    flow.sun_glare_gamma = saved_sun_glare_gamma;
    flow.sun_glare_low_level = saved_sun_glare_low_level;
    flow.sun_glare_device_type = saved_sun_glare_device_type;
    flow.blend = saved_blend;
    flow.compensated_coverage_without_exposure_gains = saved_compensated_coverage;
    flow.compensate = saved_compensate;
    flow.exposure_gains = saved_exposure_gains;
    options.flow = flow;

    result
}

/// simple / equal 两族的装配。equal 的两种 selector 在产品里只接收两张纹理，**既不补偿也不去
/// 眩光**——所以这里显式关掉宿主前导，而不是靠调用方不传。
fn with_simple_options<'a, R>(
    options: &mut StudioStitchOptions<'a>,
    resolved: StudioStitchType,
    device_type: StudioDeviceType,
    f: impl FnOnce(&mut SimpleStitchOptions<'a>) -> Result<R>,
) -> Result<R> {
    let mut blend = options.simple_blend.clone();
    let exposure = core::mem::take(&mut options.exposure);
    let mut simple = match resolved {
        StudioStitchType::Simple => {
            blend.mode = BlendMode::NovelLinear;
            SimpleStitchOptions {
                blend,
                run_sun_glare_host: true,
                enable_sun_glare: options.enable_sun_glare,
                sun_glare_gamma: options.sun_glare_gamma,
                sun_glare_device_type: device_type as i32,
                compensate: options.compensate,
                exposure_gains: options.exposure_gains,
                exposure,
            }
        }
        StudioStitchType::EqualWeights => {
            blend.mode = BlendMode::EqualWeights;
            SimpleStitchOptions {
                blend,
                run_sun_glare_host: false,
                exposure,
                ..SimpleStitchOptions::default()
            }
        }
        StudioStitchType::EqualWeightsWithMask => {
            blend.mode = BlendMode::EqualWeightsWithMask;
            SimpleStitchOptions {
                blend,
                run_sun_glare_host: false,
                exposure,
                ..SimpleStitchOptions::default()
            }
        }
        StudioStitchType::DynamicFlow | StudioStitchType::AiFlow | StudioStitchType::Raw => {
            options.exposure = exposure;
            return Err(make_error(
                ErrorCode::InvalidFormat,
                "分派进入了不可能的简单路径状态",
            ));
        }
    };
    let result = f(&mut simple);
    options.exposure = simple.exposure;
    result
}

fn nn_color_selected(options: &StudioStitchOptions<'_>, device_type: StudioDeviceType) -> bool {
    options.compensate && device_type == StudioDeviceType::Type4 && options.low_level_color_adjust
}

/// 对已提取的两张 seam 分派。用的是**同步两 seam** 的类型映射，未知值退到 `Simple`。
///
/// # Errors
///
/// 配置组合命中版本锁定 Host（并行两阶段、dynamic 补偿、53.0.0 AI、非并行 ordinary AI 严格分派等）、
/// 高精度缺注入或参数冲突、或所选拼接链自身失败时返回错误。
pub fn stitch_extracted_seams_with_studio_dispatch(
    upper: &ImageSpan<'_>,
    lower: &ImageSpan<'_>,
    options: &mut StudioStitchOptions<'_>,
    static_boundaries: Option<&WarpedMaskBoundaries>,
) -> Result<StudioSeamStitchResult> {
    let resolved_type = resolve_stitch_type(options.stitch_type);
    let device_type = resolve_device_type(&options.product_version);

    // 应用先看独立的高精度标志，**之后**才看 stitchType。顺序反过来会让高精度配置被拼接类型吃掉。
    if options.high_precision {
        if options.exposure_gains.is_some() {
            return Err(make_error(
                ErrorCode::Unsupported,
                "高精度入口不接收外部增益场，普通增益场不能替代它内部的 AI 补偿",
            ));
        }
        let Some(stitcher) = options.high_precision_stitcher.as_deref_mut() else {
            return Err(make_error(
                ErrorCode::InvalidArgument,
                "高精度分派需要调用方注入本库的源码管线",
            ));
        };
        if options.compensate {
            return Err(make_error(
                ErrorCode::Unsupported,
                "高精度源码管线的补偿分派尚未接通",
            ));
        }
        let seam = stitcher.stitch(upper, lower)?;
        return Ok(StudioSeamStitchResult {
            seam,
            resolved_type,
            device_type,
            used_high_precision: true,
            used_nn_color_adjustment: false,
            sun_glare_gamma: None,
        });
    }

    if is_parallel_stitching_enabled(
        options.stitch_type,
        &options.product_version,
        options.high_precision,
        options.enable_parallel_stitching,
        options.parallel_stitching_mask,
    ) {
        return Err(make_error(
            ErrorCode::Unsupported,
            "并行两阶段分派需要版本锁定 Host，该对照路径不在产品库内",
        ));
    }

    if resolved_type == StudioStitchType::DynamicFlow {
        let use_nn_color = nn_color_selected(options, device_type);
        // compensate 为真时产品会进入完整的补偿 selector 或 NNColor selector，两者都只有版本锁定
        // Host 实现。用 portable 增益冒充是错的，所以拒绝。
        if options.compensate {
            return Err(make_error(
                ErrorCode::Unsupported,
                "dynamic 的补偿分派需要版本锁定 Host，该对照路径不在产品库内",
            ));
        }
        if use_nn_color && options.exposure_gains.is_some() {
            return Err(make_error(
                ErrorCode::InvalidArgument,
                "DEVICE_TYPE 4 的 NNColor 分支会跳过普通增益补偿，不能同时注入增益场",
            ));
        }
        let stitched = with_dynamic_flow_options(options, device_type, use_nn_color, |flow| {
            stitch_flow_seams(upper, lower, flow, static_boundaries)
        })?;
        return Ok(StudioSeamStitchResult {
            seam: stitched.seam,
            resolved_type,
            device_type,
            used_high_precision: false,
            used_nn_color_adjustment: use_nn_color,
            sun_glare_gamma: stitched.sun_glare_gamma,
        });
    }

    if resolved_type == StudioStitchType::AiFlow {
        if static_boundaries.is_some() {
            return Err(make_error(
                ErrorCode::Unsupported,
                "AI selector 每帧刷新内部边界，不能注入静态边界",
            ));
        }
        if device_type == StudioDeviceType::Type3 {
            return Err(make_error(
                ErrorCode::Unsupported,
                "53.0.0 的 AI 分派需要版本锁定 Host，该对照路径不在产品库内",
            ));
        }
        // DEVICE_TYPE 2/4 的 ordinary AI 只有 MNN 数值误差级的对照，不是产品 runtime 的逐位替身。严格
        // 分派因此无条件要求完整 Host；研究用途从 `stitch_ai_flow_seams()` 直接入口走。
        return Err(make_error(
            ErrorCode::Unsupported,
            "非并行 ordinary AI 的严格分派需要版本锁定 Host，该对照路径不在产品库内",
        ));
    }

    let stitched = with_simple_options(options, resolved_type, device_type, |simple| {
        stitch_simple_seams(upper, lower, simple)
    })?;
    Ok(StudioSeamStitchResult {
        seam: stitched.seam,
        resolved_type,
        device_type,
        used_high_precision: false,
        used_nn_color_adjustment: false,
        sun_glare_gamma: stitched.sun_glare_gamma,
    })
}

/// 从鱼眼原图分派。用的是**整图**的类型映射，未知值退到 `DynamicFlow`，且它认得 `Raw`——认得之后再
/// 明确拒绝，因为 `Raw` 要四张 seam。
///
/// # Errors
///
/// 未开启 `allow_approximate_pano_passes`、命中高精度或 `Raw` 或并行或 53.0.0 AI 或不支持的 LSC
/// 组合、参数冲突，或所选拼接链自身失败时返回错误。
pub fn stitch_dual_fisheye_with_studio_dispatch(
    master: &ImageSpan<'_>,
    slave: &ImageSpan<'_>,
    calibration: &DualLensCalibration,
    remap_options: &RemapOptions,
    view_hold: &ViewHoldOptions,
    options: &mut StudioStitchOptions<'_>,
) -> Result<StudioStitchResult> {
    if options.high_precision {
        return Err(make_error(
            ErrorCode::Unsupported,
            "高精度的 seam 内核有精确实现，但便捷入口缺少产品的 CSV/EIS PanoRect，不能用中央裁剪替代",
        ));
    }
    // 注意这里用的是**整图**的类型映射：它认得 5，未知值退到 DynamicFlow。
    let resolved = resolve_whole_image_stitch_type(options.stitch_type);
    if resolved == StudioStitchType::Raw {
        return Err(make_error(
            ErrorCode::Unsupported,
            "stitchType=5 需要产品 RawStitcher 的四张 seam；双鱼眼便捷入口不能用两视图的路径替代",
        ));
    }
    let device_type = resolve_device_type(&options.product_version);

    if is_parallel_stitching_enabled(
        options.stitch_type,
        &options.product_version,
        options.high_precision,
        options.enable_parallel_stitching,
        options.parallel_stitching_mask,
    ) {
        return Err(make_error(
            ErrorCode::Unsupported,
            "并行分派选中了 Sep 后端，但便捷入口既没有那个版本锁定 Host，也没有产品的 PanoRect/PanoSphere；不能改走非并行的近似链",
        ));
    }

    if resolved == StudioStitchType::AiFlow && device_type == StudioDeviceType::Type3 {
        return Err(make_error(
            ErrorCode::Unsupported,
            "53.0.0 的 AI seam 有实现，但便捷入口缺少产品的 PanoRect/PanoSphere，不能用 ordinary AI 或中央裁剪冒充产品结果",
        ));
    }

    if !options.allow_approximate_pano_passes {
        return Err(make_error(
            ErrorCode::Unsupported,
            "便捷入口缺少产品的 CSV/EIS/mask PanoRect 与 PanoSphere；严格模式默认拒绝。只要便携中央裁剪近似的话，必须显式设 allowApproximatePanoPasses",
        ));
    }

    if resolved == StudioStitchType::DynamicFlow {
        let use_nn_color = nn_color_selected(options, device_type);
        if options.compensate
            && !use_nn_color
            && (options.use_lsc || options.low_level_color_adjust)
        {
            return Err(make_error(
                ErrorCode::Unsupported,
                "便捷入口接不进传统补偿器的 useLSC / color-adjust 路由；请在已提取的 seam 上用完整 Host",
            ));
        }
        if use_nn_color && options.exposure_gains.is_some() {
            return Err(make_error(
                ErrorCode::InvalidArgument,
                "DEVICE_TYPE 4 的 NNColor 分支会跳过普通增益补偿，不能同时注入增益场",
            ));
        }
        let stitched = with_dynamic_flow_options(options, device_type, use_nn_color, |flow| {
            stitch_dual_fisheye_with_flow(
                master,
                slave,
                calibration,
                remap_options,
                view_hold,
                flow,
            )
        })?;
        return Ok(StudioStitchResult {
            panorama: stitched.panorama,
            resolved_type: resolved,
            sun_glare_gamma: stitched.sun_glare_gamma,
            used_nn_color_adjustment: use_nn_color,
        });
    }

    if resolved == StudioStitchType::AiFlow {
        // DEVICE_TYPE 2/4 的 ordinary AI 签名不接收去眩光，所以那个开关在这条分支上没有可观察作用——
        // 不要在这里"顺手"接上它。
        let use_nn_color = nn_color_selected(options, device_type);
        if options.use_lsc && options.compensate && !use_nn_color {
            return Err(make_error(
                ErrorCode::Unsupported,
                "便捷入口接不进 ordinary AI 补偿器的 useLSC；请在已提取的 seam 上用完整 Host",
            ));
        }
        if use_nn_color && options.exposure_gains.is_some() {
            return Err(make_error(
                ErrorCode::InvalidArgument,
                "DEVICE_TYPE 4 的 AI NNColor 分支会跳过普通增益补偿，不能同时注入增益场",
            ));
        }
        let mut ai = core::mem::take(&mut options.ai_flow);
        let saved_blend = ai.blend.clone();
        let saved_compensated_coverage = ai.compensated_coverage_without_exposure_gains;
        let saved_compensate = ai.compensate;
        let saved_exposure_gains = ai.exposure_gains;

        ai.blend.mode = if use_nn_color {
            BlendMode::SeamLinearAiColor
        } else {
            BlendMode::SeamLinear
        };
        ai.compensated_coverage_without_exposure_gains = use_nn_color;
        let swapped_exposure = options.compensate && !use_nn_color;
        if swapped_exposure {
            ai.compensate = true;
            core::mem::swap(&mut ai.exposure, &mut options.exposure);
        }
        if options.exposure_gains.is_some() {
            ai.exposure_gains = options.exposure_gains;
        }

        let stitched = stitch_dual_fisheye_with_ai_flow(
            master,
            slave,
            calibration,
            remap_options,
            view_hold,
            &mut ai,
        );

        if swapped_exposure {
            core::mem::swap(&mut ai.exposure, &mut options.exposure);
        }
        ai.blend = saved_blend;
        ai.compensated_coverage_without_exposure_gains = saved_compensated_coverage;
        ai.compensate = saved_compensate;
        ai.exposure_gains = saved_exposure_gains;
        options.ai_flow = ai;

        let stitched = stitched?;
        return Ok(StudioStitchResult {
            panorama: stitched.panorama,
            resolved_type: resolved,
            sun_glare_gamma: None,
            used_nn_color_adjustment: use_nn_color,
        });
    }

    let stitched = with_simple_options(options, resolved, device_type, |simple| {
        stitch_dual_fisheye_simple(master, slave, calibration, remap_options, view_hold, simple)
    })?;
    Ok(StudioStitchResult {
        panorama: stitched.panorama,
        resolved_type: resolved,
        sun_glare_gamma: stitched.sun_glare_gamma,
        used_nn_color_adjustment: false,
    })
}
