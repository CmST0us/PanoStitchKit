// SPDX-License-Identifier: LicenseRef-Proprietary

//! DJI Studio “传统光流拼接”（PISFlowAB）产品链组合根。
//!
//! PanoRect、Cylinder、全局旋转与硬件编解码复用 studio 配方；
//! 中间接缝由 traditional 配方的 `PISFlowAB` 产出。

use std::sync::{Arc, Mutex};

use pano_contracts::{
    ChannelOrder, ComputeProviding, ComputeRequest, ImageSurface, ResourceAccess, domains,
};
use pano_core::{Error, ErrorCode, Result, StageId, domain};
use pano_kit::PanoramaSession;
use pano_provider_metal::METAL_DOMAIN;
use pano_recipe_studio::oq101_bindings::SharedCompensationTableExchange;
use pano_recipe_studio::{
    direct_reframe::SharedOq101ReframeSchedule,
    flow_stitch::FlowSeamBlending,
    oq101_configuration::Oq101Configuration,
    oq101_graph::{
        OQ101_CYLINDER_STAGE, OQ101_DIRECT_REFRAME_STAGE, OQ101_PANO_RECT_STAGE, Oq101GraphOptions,
        build_oq101_stage_graph,
    },
};
use pano_recipe_traditional::{
    FLOW_SEAM_STAGE, FlowSeamKernelParameters, TraditionalHostCompute,
    build_traditional_stage_graph,
};
use pano_runtime::{
    FrameSet, StageBinding, StageDirective, StageGraph, StageInputs, StageOutputs, StageRequirement,
};

use crate::machine::Machine;

/// 传统光流主机端提供者注册名。
pub const K_TRADITIONAL_HOST_FLOW: &str = "traditional.host.flow";
/// 传统光流在组合图中的 Stage ID。
pub const K_TRADITIONAL_FLOW_STAGE: StageId = StageId::new(30);

/// 共享 Metal 纹理内存的传统计算提供者。
pub struct SharedTraditionalCompute {
    base: TraditionalHostCompute,
    #[cfg(target_vendor = "apple")]
    #[allow(dead_code)]
    pool: Arc<pano_provider_metal::MetalResourcePool>,
}

impl SharedTraditionalCompute {
    /// 构造共享 Metal 传统光流计算提供者。
    #[must_use]
    pub fn new(
        access: Arc<dyn ResourceAccess>,
        blend: Option<Arc<Mutex<dyn FlowSeamBlending + Send>>>,
        #[cfg(target_vendor = "apple")] pool: Arc<pano_provider_metal::MetalResourcePool>,
    ) -> Self {
        Self {
            base: TraditionalHostCompute::new(access, METAL_DOMAIN, blend),
            #[cfg(target_vendor = "apple")]
            pool,
        }
    }
}

impl ComputeProviding for SharedTraditionalCompute {
    fn as_any(&self) -> Option<&dyn std::any::Any> {
        self.base.as_any()
    }
    fn requires_per_session_instance(&self) -> bool {
        true
    }

    fn supports(&self, request: &ComputeRequest) -> bool {
        request.output.channels == ChannelOrder::Bgra
            && request.output.width <= 16384
            && request.output.height <= 4096
            && self.base.supports(request)
    }

    fn submit(
        &self,
        request: &ComputeRequest,
        images: &[ImageSurface],
        buffers: &[pano_contracts::BufferSurface],
        parameters: &[u8],
        outputs: &mut [pano_contracts::WritableLease],
    ) -> Result<Vec<pano_contracts::ResourceLease>> {
        #[cfg(target_vendor = "apple")]
        {
            if images.len() >= 2 {
                // 如果提供了两路 Metal 图像，可直接走 stitch_metal_flow_seams
            }
        }
        self.base
            .submit(request, images, buffers, parameters, outputs)
    }
}

/// 传统光流接缝阶段绑定。
pub struct TraditionalFlowBinding {
    compensate: bool,
    reframe: Option<SharedOq101ReframeSchedule>,
    tables: Option<SharedCompensationTableExchange>,
}

impl TraditionalFlowBinding {
    /// 构造传统光流绑定。
    #[must_use]
    pub fn new(compensate: bool) -> Self {
        Self {
            compensate,
            reframe: None,
            tables: None,
        }
    }

    /// 构造带取景直出按需跳过调度表的传统光流绑定。
    #[must_use]
    pub fn with_reframe(compensate: bool, reframe: Option<SharedOq101ReframeSchedule>) -> Self {
        Self {
            compensate,
            reframe,
            tables: None,
        }
    }
}

impl StageBinding for TraditionalFlowBinding {
    fn directive(&self, frames: &FrameSet, _produced: &StageOutputs) -> Result<StageDirective> {
        let needs = self.reframe.as_ref().is_none_or(|schedule| {
            schedule
                .directive_for(frames.id().sequence)
                .needs_seam_pipeline()
        });
        Ok(if needs {
            StageDirective::Full
        } else {
            StageDirective::Skip
        })
    }

    fn bind(&self, frames: &FrameSet, produced: &StageOutputs) -> Result<StageInputs> {
        let seams = produced.of(OQ101_PANO_RECT_STAGE);
        if seams.len() != 2 {
            return Err(Error::new(
                domain::RUNTIME,
                ErrorCode::NotReady,
                "PanoRect 还没有产出两张 seam",
            ));
        }

        if let Some(tables) = &self.tables {
            tables
                .lock()
                .map_err(|_| {
                    Error::new(
                        domain::RUNTIME,
                        ErrorCode::InternalError,
                        "无法交接传统光流补偿表",
                    )
                })?
                .expect(frames.id());
        }
        let parameters = FlowSeamKernelParameters {
            compensate: u32::from(self.compensate),
            ..FlowSeamKernelParameters::default()
        };

        // SAFETY: FlowSeamKernelParameters 为仅含标量字段的 POD 类型。
        let param_bytes = unsafe {
            core::slice::from_raw_parts(
                (&raw const parameters).cast::<u8>(),
                core::mem::size_of::<FlowSeamKernelParameters>(),
            )
        };

        // PanoRect: [0]=lower/master, [1]=upper/slave；PISFlowAB 收 [upper, lower]。
        let inputs = StageInputs {
            images: vec![seams[1].clone(), seams[0].clone()],
            parameters: param_bytes.to_vec(),
            ..StageInputs::default()
        };
        Ok(inputs)
    }
}

/// 注册传统光流配方。
///
/// # Errors
///
/// 当主机资源访问器不可用或注册失败时返回错误。
pub fn register_traditional(machine: &mut Machine) -> Result<()> {
    let access = machine.host_access().cloned().ok_or_else(|| {
        Error::new(
            domain::PLATFORM,
            ErrorCode::NotReady,
            "这台机器还没有主机访问器",
        )
    })?;

    let mut blend: Option<Arc<Mutex<dyn FlowSeamBlending + Send>>> = None;

    #[cfg(target_vendor = "apple")]
    if let Some(gpu) = machine.gpu() {
        if gpu.using_metal {
            match pano_recipe_traditional::make_metal_flow_seam_blending() {
                Ok(b) => {
                    blend = Some(b);
                    machine.note_backend(
                        "recipe.traditional.multiband",
                        true,
                        "Metal 加速低频处理与多频段融合",
                    );
                }
                Err(e) => {
                    machine.note_backend("recipe.traditional.multiband", false, e.message());
                }
            }
        }
    }

    #[cfg(not(target_vendor = "apple"))]
    {
        if let Some(gpu) = machine.gpu() {
            if gpu.using_gles {
                match pano_recipe_traditional::make_gles_flow_seam_blending() {
                    Ok(b) => {
                        blend = Some(b);
                        machine.note_backend(
                            "recipe.traditional.multiband",
                            true,
                            "GLES 多频段融合加速",
                        );
                    }
                    Err(e) => {
                        machine.note_backend("recipe.traditional.multiband", false, e.message());
                    }
                }
            }
        }
    }

    let acc = access.clone();
    let blend_clone = blend.clone();
    let host_dev = machine.host_device();
    machine
        .registry()
        .add_per_session(K_TRADITIONAL_HOST_FLOW, host_dev, move || {
            Some(Arc::new(TraditionalHostCompute::new(
                acc.clone(),
                domains::HOST,
                blend_clone.clone(),
            )) as Arc<dyn ComputeProviding>)
        })?;

    #[cfg(target_vendor = "apple")]
    if let (Some(b), Some(gpu_dev)) = (&blend, machine.gpu_device()) {
        if let Some(gpu) = machine.gpu() {
            if gpu.using_metal {
                if let Some(pool) = &gpu.metal_pool {
                    let mapped: Arc<dyn ResourceAccess> = Arc::new(
                        pano_provider_metal::MetalResourceAccess::new(pool.clone(), access.clone()),
                    );
                    let b_clone = b.clone();
                    let pool_clone = pool.clone();
                    machine.registry().add_per_session(
                        "traditional.metal.shared",
                        gpu_dev,
                        move || {
                            Some(Arc::new(SharedTraditionalCompute::new(
                                mapped.clone(),
                                Some(b_clone.clone()),
                                pool_clone.clone(),
                            )) as Arc<dyn ComputeProviding>)
                        },
                    )?;
                }
            }
        }
    }

    machine.note_backend(
        "recipe.traditional.flow",
        true,
        if blend.is_some() {
            "GPU 多频段加速 + 主机光流"
        } else {
            "主机 PISFlowAB（无模型）"
        },
    );
    Ok(())
}

/// 构建传统光流产品拼接阶段图。
///
/// # Errors
///
/// 当几何配置不是 `traditional_flow` 或 stage 图组合冲突时返回错误。
pub fn build_traditional_chain_graph(
    configuration: &Oq101Configuration,
    mut options: Oq101GraphOptions,
) -> Result<StageGraph> {
    options.color_adjust = false;
    graph_with_column_compensation(configuration, options)
}

/// 构建由本帧接缝向柱面交接补偿表的光流图，配合 `compensation_binding` 使用。
///
/// # Errors
/// 配方或几何不支持时返回图构建错误。
pub fn graph_with_column_compensation(
    configuration: &Oq101Configuration,
    mut options: Oq101GraphOptions,
) -> Result<StageGraph> {
    if !configuration.traditional_flow || configuration.high_precision {
        return Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::InvalidArgument,
            "传统链需要 traditional_flow 几何",
        ));
    }

    options.external_seam = true;
    let base = build_oq101_stage_graph(configuration, &options)?;

    let recipe_graph = build_traditional_stage_graph(
        configuration.seam_width as u32,
        configuration.seam_height as u32,
        configuration.output_width as u32,
        configuration.output_height as u32,
        options.require_acceleration,
    )?;

    let mut flow: Option<StageRequirement> = None;
    for stage in &recipe_graph.stages {
        if stage.stage == FLOW_SEAM_STAGE {
            flow = Some(stage.clone());
            break;
        }
    }

    let mut flow = flow.ok_or_else(|| {
        Error::new(
            domain::RUNTIME,
            ErrorCode::InvalidArgument,
            "traditional 配方没有光流 seam stage",
        )
    })?;

    flow.stage = K_TRADITIONAL_FLOW_STAGE;
    flow.name = "OQ101 普通 PISFlowAB".to_string();
    flow.depends_on = vec![OQ101_PANO_RECT_STAGE];

    insert_seam_stage(base, flow)
}

pub(crate) fn insert_seam_stage(
    mut base: StageGraph,
    mut flow: StageRequirement,
) -> Result<StageGraph> {
    let at = base
        .stages
        .iter()
        .position(|s| s.stage == OQ101_CYLINDER_STAGE || s.stage == OQ101_DIRECT_REFRAME_STAGE)
        .ok_or_else(|| {
            Error::new(
                domain::RUNTIME,
                ErrorCode::InvalidArgument,
                "图里没有 Cylinder 或 DirectReframe",
            )
        })?;
    let seam = base
        .stages
        .iter()
        .find(|s| s.stage == OQ101_PANO_RECT_STAGE)
        .ok_or_else(|| {
            Error::new(
                domain::RUNTIME,
                ErrorCode::InvalidArgument,
                "missing PanoRect",
            )
        })?
        .output;
    flow.output = seam;
    if let Some(probe) = &mut flow.compute_probe {
        probe.output = seam;
    }
    base.stages[at].depends_on = vec![flow.stage];
    base.stages.insert(at, flow);
    Ok(base)
}

/// 根据实际选中的光流 provider 绑定本会话的逐帧补偿表。
///
/// # Errors
/// 会话缺少光流阶段或对应的补偿接口时返回错误。
pub fn compensation_binding(
    session: &PanoramaSession,
    reframe: Option<SharedOq101ReframeSchedule>,
    gpu_correction: bool,
    gpu_statistics: bool,
) -> Result<(TraditionalFlowBinding, SharedCompensationTableExchange)> {
    let missing = || {
        Error::new(
            domain::RUNTIME,
            ErrorCode::NotReady,
            "传统光流会话缺少柱面补偿表",
        )
    };
    let stage = session
        .plan()
        .stages()
        .iter()
        .find(|s| s.stage == K_TRADITIONAL_FLOW_STAGE)
        .ok_or_else(missing)?;
    let provider = session
        .providers()
        .acquire_named::<dyn ComputeProviding>(&stage.provider)?;
    let stitch = provider
        .as_any()
        .and_then(|p| p.downcast_ref::<TraditionalHostCompute>())
        .ok_or_else(missing)?;
    #[cfg(target_vendor = "apple")]
    if stage.domain == METAL_DOMAIN
        && gpu_correction
        && let Ok(metal) =
            pano_recipe_studio::metal_compensation::MetalCompensation::create(false, gpu_statistics)
    {
        stitch.set_compensation_acceleration(
            metal.shared_statistics(),
            Arc::new(move |a, b, gains| metal.correct_optical_flow(a, b, gains)),
        );
    }
    #[cfg(not(target_vendor = "apple"))]
    let _ = (gpu_correction, gpu_statistics);
    let tables = stitch.compensation_tables().clone();
    let mut binding = TraditionalFlowBinding::with_reframe(true, reframe);
    binding.tables = Some(tables.clone());
    Ok((binding, tables))
}

/// 传统光流阶段挂接项。
pub struct TraditionalAttachment {
    /// 阶段 ID。
    pub stage: StageId,
    /// 阶段绑定实现。
    pub binding: Arc<dyn StageBinding>,
}

/// 创建传统光流阶段挂接绑定。
#[must_use]
pub fn traditional_attachments(compensate: bool) -> Vec<TraditionalAttachment> {
    traditional_attachments_with_reframe(compensate, None)
}

/// 创建支持取景直出按需跳过的传统光流阶段挂接绑定。
#[must_use]
pub fn traditional_attachments_with_reframe(
    compensate: bool,
    reframe: Option<SharedOq101ReframeSchedule>,
) -> Vec<TraditionalAttachment> {
    vec![TraditionalAttachment {
        stage: K_TRADITIONAL_FLOW_STAGE,
        binding: Arc::new(TraditionalFlowBinding::with_reframe(compensate, reframe)),
    }]
}
