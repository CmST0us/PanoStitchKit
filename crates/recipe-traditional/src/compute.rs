// SPDX-License-Identifier: LicenseRef-Proprietary

//! 传统（PISFlowAB）那条链的 kernel 与 stage 图。
//!
//! 它与 `studio`（AI 重叠）的区别不只是换了个估流器：融合方式、滤波、
//! warp 时的垂直位移限制都不同。所以它是另一条数值链、另一个配方，而不是同一条链上的一个开关。
//!
//! 传统链的接缝那一步就是 `stitch_flow_seams`——DJI Studio 的 `PISFlowAB`，
//! 它与 AI 那条链共用去眩光、曝光补偿、覆盖扫描、融合的同一批入口。

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use pano_contracts::{
    ChannelOrder, ColorMatrix, ColorPrimaries, ColorRange, ColorSpec, ComputeProviding,
    ComputeRequest, ImageDescriptor, ImageSurface, Rect, ResourceAccess, ResourceDomainId,
    ResourceLease, SampleType, TransferFunction, WritableLease, capabilities,
};
use pano_core::{Error, ErrorCode, Result, StageId, domain};
use pano_provider_host::{
    ImageSpan, compensation_correct::correct_optical_flow_compensation, publish_reordered,
    view_as_span,
};
use pano_recipe_studio::ai_compensation::{AiCompensationDriver, SharedAiCompensationStatistics};
use pano_recipe_studio::compensate_pair::PairCorrection;
use pano_recipe_studio::flow_stitch::{
    FlowSeamBlending, FlowSeamStitchResult, FlowStitchOptions, stitch_flow_seams,
};
use pano_recipe_studio::host_compute::{
    CYLINDER_KERNEL, CylinderKernelParameters, PANO_RECT_KERNEL, PanoRectKernelParameters,
};
use pano_recipe_studio::optical_flow::PisTemporalState;
use pano_recipe_studio::oq101_bindings::SharedCompensationTableExchange;
use pano_recipe_studio::warped_blend::BlendMode;
use pano_runtime::{StageGraph, StageRequirement};

/// kernel 名。与 `studio.*` / `highprecision.*` 分属不同命名空间。
pub const FLOW_SEAM_KERNEL: &str = "traditional.flow_seam";

/// stage 的稳定标识。
pub const PANO_RECT_STAGE: StageId = StageId::new(1);
/// 光流接缝 stage。
pub const FLOW_SEAM_STAGE: StageId = StageId::new(2);
/// 圆柱投影 stage。
pub const CYLINDER_STAGE: StageId = StageId::new(3);

/// `FLOW_SEAM_KERNEL` 的标量参数块。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct FlowSeamKernelParameters {
    /// 融合模式。默认与 DJI dynamic/PISFlowAB 一致：非 AI multiband。
    pub blend_mode: u32,
    /// 多频段 step。
    pub multiband_step: i32,
    /// 0/1。产品默认关。
    pub enable_sun_glare: u32,
    /// 0/1。为 0 时沿用建表时的静态边界。
    pub update_dynamic_boundaries: u32,
    /// 0/1。是否曝光补偿。
    pub compensate: u32,
}

impl Default for FlowSeamKernelParameters {
    fn default() -> Self {
        Self {
            blend_mode: BlendMode::MultibandLowHigh as u32,
            multiband_step: 2,
            enable_sun_glare: 0,
            update_dynamic_boundaries: 1,
            compensate: 0,
        }
    }
}

impl FlowSeamKernelParameters {
    /// 结构体字节数。
    pub const BYTES: usize = 20;

    /// 编码为小端/本机字节。
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(Self::BYTES);
        out.extend_from_slice(&self.blend_mode.to_ne_bytes());
        out.extend_from_slice(&self.multiband_step.to_ne_bytes());
        out.extend_from_slice(&self.enable_sun_glare.to_ne_bytes());
        out.extend_from_slice(&self.update_dynamic_boundaries.to_ne_bytes());
        out.extend_from_slice(&self.compensate.to_ne_bytes());
        out
    }

    /// 从字节解码。
    #[must_use]
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() != Self::BYTES {
            return None;
        }
        let blend_mode = u32::from_ne_bytes(bytes[0..4].try_into().ok()?);
        let multiband_step = i32::from_ne_bytes(bytes[4..8].try_into().ok()?);
        let enable_sun_glare = u32::from_ne_bytes(bytes[8..12].try_into().ok()?);
        let update_dynamic_boundaries = u32::from_ne_bytes(bytes[12..16].try_into().ok()?);
        let compensate = u32::from_ne_bytes(bytes[16..20].try_into().ok()?);
        Some(Self {
            blend_mode,
            multiband_step,
            enable_sun_glare,
            update_dynamic_boundaries,
            compensate,
        })
    }
}

pub(crate) fn is_seam(descriptor: &ImageDescriptor) -> bool {
    if descriptor.sample != SampleType::Unorm8
        || descriptor.bits_per_sample != 8
        || !descriptor.has_alpha
    {
        return false;
    }
    descriptor.channels == ChannelOrder::Bgra || descriptor.channels == ChannelOrder::Rgba
}

fn is_boolean(value: u32) -> bool {
    value == 0 || value == 1
}

fn blend_mode_from_u32(value: u32) -> Option<BlendMode> {
    match value {
        0 => Some(BlendMode::NovelLinear),
        1 => Some(BlendMode::NovelLinearAiColor),
        2 => Some(BlendMode::SeamLinear),
        3 => Some(BlendMode::SeamLinearAiColor),
        4 => Some(BlendMode::EqualWeights),
        5 => Some(BlendMode::MultibandLowHigh),
        6 => Some(BlendMode::MultibandSeamLowHigh),
        7 => Some(BlendMode::MultibandAiColor),
        8 => Some(BlendMode::EqualWeightsWithMask),
        9 => Some(BlendMode::NovelLinearShrink),
        _ => None,
    }
}

fn is_accepted_blend_mode(value: u32) -> bool {
    if value > BlendMode::NovelLinearShrink as u32 {
        return false;
    }
    let Some(mode) = blend_mode_from_u32(value) else {
        return false;
    };
    if mode == BlendMode::SeamLinear || mode == BlendMode::MultibandSeamLowHigh {
        return false;
    }
    mode != BlendMode::NovelLinearAiColor
        && mode != BlendMode::SeamLinearAiColor
        && mode != BlendMode::MultibandAiColor
}

fn make_bgra8(width: u32, height: u32) -> ImageDescriptor {
    ImageDescriptor {
        width,
        height,
        sample: SampleType::Unorm8,
        channels: ChannelOrder::Bgra,
        bits_per_sample: 8,
        has_alpha: true,
        valid_region: Rect {
            x: 0,
            y: 0,
            width,
            height,
        },
        color: ColorSpec {
            primaries: ColorPrimaries::Bt709,
            transfer: TransferFunction::Bt709,
            matrix: ColorMatrix::Identity,
            range: ColorRange::Full,
        },
    }
}

fn make_rgba16_float(width: u32, height: u32) -> ImageDescriptor {
    ImageDescriptor {
        width,
        height,
        sample: SampleType::Float16,
        channels: ChannelOrder::Rgba,
        bits_per_sample: 16,
        has_alpha: true,
        valid_region: Rect {
            x: 0,
            y: 0,
            width,
            height,
        },
        color: ColorSpec {
            primaries: ColorPrimaries::Bt709,
            transfer: TransferFunction::Linear,
            matrix: ColorMatrix::Identity,
            range: ColorRange::Full,
        },
    }
}

/// 自定义接缝缝合函数类型。
pub type TraditionalStitchFn = Arc<
    dyn Fn(
            &ImageSpan<'_>,
            &ImageSpan<'_>,
            &mut FlowStitchOptions<'_>,
            &[ImageSurface],
        ) -> Result<FlowSeamStitchResult>
        + Send
        + Sync,
>;

/// host 域上的传统接缝 kernel。
pub struct TraditionalHostCompute {
    access: Arc<dyn ResourceAccess>,
    domain: ResourceDomainId,
    temporal: Mutex<PisTemporalState>,
    compensation: Mutex<Option<AiCompensationDriver>>,
    tables: SharedCompensationTableExchange,
    acceleration: OnceLock<(SharedAiCompensationStatistics, PairCorrection)>,
    blend: Option<Arc<Mutex<dyn FlowSeamBlending + Send>>>,
    stitch_fn: Option<TraditionalStitchFn>,
    dispatches: AtomicUsize,
}

impl TraditionalHostCompute {
    /// 创建传统 host compute。
    #[must_use]
    pub fn new(
        access: Arc<dyn ResourceAccess>,
        domain: ResourceDomainId,
        blend: Option<Arc<Mutex<dyn FlowSeamBlending + Send>>>,
    ) -> Self {
        Self {
            access,
            domain,
            temporal: Mutex::new(PisTemporalState::default()),
            blend,
            compensation: Mutex::default(),
            tables: Arc::default(),
            acceleration: OnceLock::new(),
            stitch_fn: None,
            dispatches: AtomicUsize::new(0),
        }
    }

    /// 创建带自定义 stitch 回调的实例（如 Metal 共享面缝合）。
    #[must_use]
    pub fn with_stitch_fn(
        access: Arc<dyn ResourceAccess>,
        domain: ResourceDomainId,
        blend: Option<Arc<Mutex<dyn FlowSeamBlending + Send>>>,
        stitch_fn: TraditionalStitchFn,
    ) -> Self {
        Self {
            stitch_fn: Some(stitch_fn),
            ..Self::new(access, domain, blend)
        }
    }

    /// 本会话的接缝与柱面共享这一帧的颜色补偿表。
    #[must_use]
    pub fn compensation_tables(&self) -> &SharedCompensationTableExchange {
        &self.tables
    }

    /// 在绑定本次导出的柱面补偿时安装可选的图像统计与校正后端。
    pub fn set_compensation_acceleration(
        &self,
        statistics: SharedAiCompensationStatistics,
        correct: PairCorrection,
    ) {
        self.acceleration.get_or_init(|| (statistics, correct));
    }

    /// 重置时序历史。
    pub fn reset(&self) {
        if let Ok(mut lock) = self.temporal.lock() {
            lock.reset();
        }
        if let Ok(mut driver) = self.compensation.lock() {
            *driver = None;
        }
        if let Ok(mut tables) = self.tables.lock() {
            tables.clear();
        }
    }

    /// 取得当前派发次数。
    #[must_use]
    pub fn dispatch_count(&self) -> usize {
        self.dispatches.load(Ordering::Relaxed)
    }
}

impl ComputeProviding for TraditionalHostCompute {
    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn supports(&self, request: &ComputeRequest) -> bool {
        if request.kernel != FLOW_SEAM_KERNEL {
            return false;
        }
        if !request.output.valid() {
            return false;
        }
        request.image_input_count == 2
            && request.buffer_input_count == 0
            && request.output_count == 1
            && request.parameter_bytes == FlowSeamKernelParameters::BYTES
            && is_seam(&request.output)
    }

    fn requires_per_session_instance(&self) -> bool {
        true
    }

    fn submit(
        &self,
        request: &ComputeRequest,
        images: &[ImageSurface],
        buffers: &[pano_contracts::BufferSurface],
        parameters: &[u8],
        outputs: &mut [WritableLease],
    ) -> Result<Vec<ResourceLease>> {
        if !self.supports(request) {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::Unsupported,
                format!("传统配方 kernel 不支持这次请求：{}", request.kernel),
            ));
        }
        if images.len() != request.image_input_count
            || buffers.len() != request.buffer_input_count
            || parameters.len() != request.parameter_bytes
            || outputs.len() != request.output_count as usize
        {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "提交的输入或输出数量与请求声明不一致",
            ));
        }
        for image in images {
            if !image.valid() || image.domain() != self.domain {
                return Err(Error::new(
                    domain::PLATFORM,
                    ErrorCode::IncompatibleSurface,
                    "输入图像无效或不在本 provider 的资源域上",
                ));
            }
        }
        if outputs.is_empty()
            || !outputs[0].valid()
            || outputs[0].descriptor().domain != self.domain
        {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::IncompatibleSurface,
                "输出写租约无效或不在本 provider 的资源域上",
            ));
        }

        let Some(params) = FlowSeamKernelParameters::from_bytes(parameters) else {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "参数块长度非法",
            ));
        };
        if !is_accepted_blend_mode(params.blend_mode) {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::Unsupported,
                "传统 kernel 只接不需要模型、也不需要逐列 seamRow 的融合模式",
            ));
        }
        if !is_boolean(params.enable_sun_glare)
            || !is_boolean(params.update_dynamic_boundaries)
            || !is_boolean(params.compensate)
        {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "参数块里的开关只能是 0 或 1",
            ));
        }
        if params.update_dynamic_boundaries == 0 {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::Unsupported,
                "静态融合边界要逐列给出，参数块表达不了；这个 kernel 只做动态边界",
            ));
        }
        if params.multiband_step <= 0 {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "multiband_step 必须为正",
            ));
        }

        if !is_seam(images[0].descriptor()) || !is_seam(images[1].descriptor()) {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::IncompatibleSurface,
                "传统接缝的两张输入必须是带 alpha 的 8 位 seam",
            ));
        }
        if images[0].descriptor() != images[1].descriptor() {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::IncompatibleSurface,
                "两张 seam 输入的描述必须完全一致",
            ));
        }
        if *images[0].descriptor() != request.output {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::IncompatibleSurface,
                "拼好的 seam 与输入 seam 的描述必须一致",
            ));
        }

        let upper_view = self.access.map_read(&images[0])?;
        let lower_view = self.access.map_read(&images[1])?;
        let upper_span = view_as_span(upper_view.as_ref(), images[0].descriptor())?;
        let lower_span = view_as_span(lower_view.as_ref(), images[1].descriptor())?;

        let mut temporal_guard = self.temporal.lock().map_err(|_| {
            Error::new(domain::PLATFORM, ErrorCode::InternalError, "获取时序锁失败")
        })?;

        let mut blend_guard = match &self.blend {
            Some(arc) => Some(arc.lock().map_err(|_| {
                Error::new(domain::PLATFORM, ErrorCode::InternalError, "获取融合锁失败")
            })?),
            None => None,
        };

        let poisoned = || {
            Error::new(
                domain::PLATFORM,
                ErrorCode::InternalError,
                "传统光流补偿锁已失效",
            )
        };
        let expected = self.tables.lock().map_err(|_| poisoned())?.expecting();
        let mut correction = |upper: &ImageSpan<'_>, lower: &ImageSpan<'_>| {
            let mut driver = self.compensation.lock().map_err(|_| poisoned())?;
            if driver.is_none() {
                *driver = Some(AiCompensationDriver::for_optical_flow(
                    upper.descriptor.width as usize,
                    upper.descriptor.height as usize,
                    self.acceleration.get().map(|(stats, _)| stats.clone()),
                )?);
            }
            let analyzed = driver
                .as_mut()
                .ok_or_else(poisoned)?
                .analyze_with_preparation(upper, lower, None)?;
            let corrected = if let Some((_, correct)) = self.acceleration.get() {
                correct(upper, lower, &analyzed.parameters)?
            } else {
                correct_optical_flow_compensation(upper, lower, &analyzed.parameters)?
            };
            self.tables
                .lock()
                .map_err(|_| poisoned())?
                .publish(analyzed.tables)?;
            Ok(corrected)
        };
        let mut options = FlowStitchOptions::default();
        if params.compensate != 0 && expected {
            options.column_correction = Some(&mut correction);
        }
        options.flow.materialize_diagnostic_fields = false;
        options.accelerated_blend = blend_guard
            .as_deref_mut()
            .map(|g| g as &mut dyn FlowSeamBlending);
        options.blend.mode =
            blend_mode_from_u32(params.blend_mode).unwrap_or(BlendMode::MultibandLowHigh);
        options.blend.multiband_step = params.multiband_step;
        options.enable_sun_glare = params.enable_sun_glare != 0;
        options.update_dynamic_boundaries = true;
        options.compensate = params.compensate != 0;
        options.temporal_state = Some(&mut *temporal_guard);

        let stitched = match &self.stitch_fn {
            Some(func) => func(&upper_span, &lower_span, &mut options, images)?,
            None => stitch_flow_seams(&upper_span, &lower_span, &mut options, None)?,
        };

        let output_lease = core::mem::take(&mut outputs[0]);
        let published = publish_reordered(
            &*self.access,
            output_lease,
            &request.output,
            &stitched.seam.span(),
            false,
        )?;

        self.dispatches.fetch_add(1, Ordering::Relaxed);
        Ok(vec![published])
    }
}

/// 传统链的 stage 图。
///
/// # Errors
///
/// 任何尺寸为零时返回错误。
pub fn build_traditional_stage_graph(
    seam_width: u32,
    seam_height: u32,
    output_width: u32,
    output_height: u32,
    require_acceleration: bool,
) -> Result<StageGraph> {
    if seam_width == 0 || seam_height == 0 || output_width == 0 || output_height == 0 {
        return Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::InvalidArgument,
            "stage 图的尺寸不能为零",
        ));
    }

    let mut graph = StageGraph::default();

    let pano_rect = StageRequirement {
        stage: PANO_RECT_STAGE,
        name: "Traditional PanoRect".to_string(),
        capability: capabilities::COMPUTE_PROVIDING,
        output: make_bgra8(seam_width, seam_height),
        output_count: 2,
        requires_acceleration: require_acceleration,
        compute_probe: Some(ComputeRequest {
            kernel: PANO_RECT_KERNEL.to_string(),
            image_input_count: 4,
            buffer_input_count: 2,
            parameter_bytes: PanoRectKernelParameters::BYTES,
            output: make_bgra8(seam_width, seam_height),
            output_count: 2,
        }),
        ..StageRequirement::default()
    };
    graph.stages.push(pano_rect);

    let seam = StageRequirement {
        stage: FLOW_SEAM_STAGE,
        name: "Traditional 光流接缝".to_string(),
        capability: capabilities::COMPUTE_PROVIDING,
        output: make_bgra8(seam_width, seam_height),
        output_count: 1,
        requires_acceleration: require_acceleration,
        compute_probe: Some(ComputeRequest {
            kernel: FLOW_SEAM_KERNEL.to_string(),
            image_input_count: 2,
            buffer_input_count: 0,
            parameter_bytes: FlowSeamKernelParameters::BYTES,
            output: make_bgra8(seam_width, seam_height),
            output_count: 1,
        }),
        ..StageRequirement::default()
    };
    graph.stages.push(seam);

    let cylinder = StageRequirement {
        stage: CYLINDER_STAGE,
        name: "Traditional Cylinder".to_string(),
        capability: capabilities::COMPUTE_PROVIDING,
        output: make_rgba16_float(output_width, output_height),
        output_count: 1,
        requires_acceleration: require_acceleration,
        compute_probe: Some(ComputeRequest {
            kernel: CYLINDER_KERNEL.to_string(),
            image_input_count: 3,
            buffer_input_count: 2,
            parameter_bytes: CylinderKernelParameters::BYTES,
            output: make_rgba16_float(output_width, output_height),
            output_count: 1,
        }),
        ..StageRequirement::default()
    };
    graph.stages.push(cylinder);

    Ok(graph)
}
