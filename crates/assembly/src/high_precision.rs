// SPDX-License-Identifier: LicenseRef-Proprietary

//! `HighPrecision` 配方组合根：将 studio1211 与 highprecision 两个独立配方拼接为端到端产品链。
//!
//! 解码、PanoRect、Cylinder、全局旋转与编码来自 studio1211，
//! 中间接缝的 warp 与 blend 阶段来自 highprecision（基于 Core ML 神经网络推理）。

use std::sync::Arc;

use pano_contracts::{ComputeProviding, ComputeRequest, InferenceProviding, capabilities, domains};
use pano_core::{Error, ErrorCode, Result, StageId, domain};
use pano_kit::session::PanoramaSession;
use pano_platform::BackendDeviceId;
use pano_provider_apple_coreml::CoreMlComputeUnits;
use pano_recipe_highprecision::{
    COMPENSATED_BLEND_MODEL, HighPrecisionInference, HighPrecisionInferenceConfig,
    build_high_precision_stage_graph,
};
use pano_recipe_studio1211::{
    compensate_pair::{COMPENSATE_PAIR_KERNEL, Studio1211PairCompensation},
    oq101_bindings::{Oq101BindingResources, SharedCompensationTableExchange},
    oq101_configuration::Oq101Configuration,
    oq101_graph::{
        OQ101_CYLINDER_STAGE, OQ101_PANO_RECT_STAGE, Oq101GraphOptions, build_oq101_stage_graph,
    },
};
use pano_runtime::{
    FrameSet, StageBinding, StageGraph, StageInputs, StageOutputs, StageRequirement,
};

use crate::machine::Machine;
use crate::studio1211::K_STUDIO1211_PAIR_COMPENSATION;

/// `HighPrecision` 神经网络提供者注册名。
pub const K_HIGH_PRECISION_MODELS: &str = "highprecision.coreml.models";

/// 组合链中 Warp 步骤的 Stage ID。
pub const K_HIGH_PRECISION_WARP_STAGE: StageId = StageId::new(20);
/// 组合链中 Blend 步骤的 Stage ID。
pub const K_HIGH_PRECISION_BLEND_STAGE: StageId = StageId::new(21);
/// 组合链中逐路光度补偿步骤的 Stage ID。
pub const K_HIGH_PRECISION_COMPENSATE_STAGE: StageId = StageId::new(22);

/// `HighPrecision` 配方素材与参数选项。
#[derive(Clone, Debug)]
#[allow(clippy::struct_excessive_bools)]
pub struct HighPrecisionAssets {
    /// 包含 `NNBackbone` / `NNFlow` / `PostProcesser` 模型的目录路径。
    pub model_root: String,
    /// 重叠带宽度。
    pub band_width: usize,
    /// 重叠带高度。
    pub band_height: usize,
    /// 是否在 Metal 上执行前处理。
    pub metal_preparation: bool,
    /// 是否在 Metal 上执行张量 IO。
    pub metal_tensor_io: bool,
    /// 光流模型计算单元档位。
    pub flow_units: CoreMlComputeUnits,
    /// 是否执行重叠模型前处理。
    pub overlap_model_preparation: bool,
    /// 是否使用原生 Metal 后处理。
    pub native_metal_post: bool,
    /// 是否收集光流重采样。
    pub gather_flow_resamples: bool,
}

impl Default for HighPrecisionAssets {
    fn default() -> Self {
        Self {
            model_root: String::new(),
            band_width: 384,
            band_height: 3840,
            metal_preparation: false,
            metal_tensor_io: false,
            flow_units: CoreMlComputeUnits::All,
            overlap_model_preparation: false,
            native_metal_post: false,
            gather_flow_resamples: false,
        }
    }
}

/// 注册 `HighPrecision` 配方提供者。
///
/// # Errors
///
/// 当模型目录未指定或模型初始化失败时返回错误。
pub fn register_high_precision(machine: &mut Machine, assets: &HighPrecisionAssets) -> Result<()> {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    crate::high_precision_gpu::register(machine, assets)?;
    register_high_precision_inference(machine, assets)
}

/// Register the standalone warp and blend inference stages used by the portable graph.
/// # Errors
/// Propagates registration and model validation errors.
pub fn register_high_precision_inference(
    machine: &mut Machine,
    assets: &HighPrecisionAssets,
) -> Result<()> {
    let host_access = machine.host_access().cloned().ok_or_else(|| {
        Error::new(
            domain::PLATFORM,
            ErrorCode::NotReady,
            "这台机器还没有主机访问器",
        )
    })?;

    if assets.model_root.is_empty() {
        machine.note_backend("highprecision.inference", false, "没有给模型根");
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::InvalidArgument,
            "HighPrecision 需要显式给出模型根",
        ));
    }

    let config = HighPrecisionInferenceConfig {
        metal_preparation: assets.metal_preparation,
        metal_tensor_io: assets.metal_tensor_io,
        flow_units: Some(assets.flow_units),
        overlap_model_preparation: assets.overlap_model_preparation,
        native_metal_post: assets.native_metal_post,
        gather_flow_resamples: assets.gather_flow_resamples,
    };

    let model_root = assets.model_root.clone();
    let factory_config = config;
    let band_w = assets.band_width;
    let band_h = assets.band_height;
    let host_dev = machine.host_device();
    machine
        .registry()
        .add_per_session(K_HIGH_PRECISION_MODELS, host_dev, move || {
            match HighPrecisionInference::create_with_config(
                &model_root,
                band_w,
                band_h,
                CoreMlComputeUnits::All,
                CoreMlComputeUnits::CpuAndGpu,
                host_access.clone(),
                domains::HOST,
                factory_config.clone(),
            ) {
                Ok(instance) => Some(Arc::new(instance) as Arc<dyn InferenceProviding>),
                Err(_) => None,
            }
        })?;

    machine.note_backend(
        "highprecision.inference",
        true,
        if cfg!(target_vendor = "apple") {
            "Core ML（每会话一个）"
        } else if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
            "CUDA MIL 执行器（同一份 Core ML 模型，每会话一个）"
        } else {
            "每会话一个"
        },
    );
    Ok(())
}

/// Warp 阶段绑定。
pub struct WarpBinding;

impl StageBinding for WarpBinding {
    fn bind(&self, _frames: &FrameSet, produced: &StageOutputs) -> Result<StageInputs> {
        let seams = produced.of(OQ101_PANO_RECT_STAGE);
        if seams.len() != 2 {
            return Err(Error::new(
                domain::RUNTIME,
                ErrorCode::NotReady,
                "PanoRect 还没有产出两张 seam",
            ));
        }
        // [1]=upper/slave, [0]=lower/master
        let inputs = StageInputs {
            images: vec![seams[1].clone(), seams[0].clone()],
            ..StageInputs::default()
        };
        Ok(inputs)
    }
}

/// 逐路光度补偿阶段绑定。
pub struct CompensateBinding {
    exchange: Option<SharedCompensationTableExchange>,
}

impl CompensateBinding {
    /// 构造补偿阶段绑定。
    #[must_use]
    pub fn new(exchange: Option<SharedCompensationTableExchange>) -> Self {
        Self { exchange }
    }
}

impl StageBinding for CompensateBinding {
    fn bind(&self, frames: &FrameSet, produced: &StageOutputs) -> Result<StageInputs> {
        let warped = produced.of(K_HIGH_PRECISION_WARP_STAGE);
        if warped.len() != 2 {
            return Err(Error::new(
                domain::RUNTIME,
                ErrorCode::NotReady,
                "warp 还没有产出两张已对齐的图",
            ));
        }
        if let Some(exchange) = &self.exchange {
            if let Ok(mut ex) = exchange.lock() {
                ex.expect(frames.id());
            }
        }
        let inputs = StageInputs {
            images: vec![warped[0].clone(), warped[1].clone()],
            ..StageInputs::default()
        };
        Ok(inputs)
    }
}

/// Blend 阶段绑定。
pub struct BlendBinding {
    upstream: StageId,
}

impl BlendBinding {
    /// 构造融合阶段绑定。
    #[must_use]
    pub fn new(upstream: StageId) -> Self {
        Self { upstream }
    }
}

impl StageBinding for BlendBinding {
    fn bind(&self, _frames: &FrameSet, produced: &StageOutputs) -> Result<StageInputs> {
        let ready = produced.of(self.upstream);
        if ready.len() != 2 {
            return Err(Error::new(
                domain::RUNTIME,
                ErrorCode::NotReady,
                "blend 的上一步还没有产出两张图",
            )
            .with("upstream", self.upstream.value().to_string()));
        }
        let inputs = StageInputs {
            images: vec![ready[0].clone(), ready[1].clone()],
            ..StageInputs::default()
        };
        Ok(inputs)
    }
}

/// 构建 `HighPrecision` 组合阶段图。
///
/// # Errors
///
/// 当依赖图构建失败或缺失必要节点时返回错误。
pub fn build_high_precision_chain_graph(
    configuration: &Oq101Configuration,
    mut options: Oq101GraphOptions,
    fuse_metal_post: bool,
) -> Result<StageGraph> {
    if fuse_metal_post && !options.color_adjust {
        return Err(Error::new(
            domain::RUNTIME,
            ErrorCode::InvalidArgument,
            "Fused Metal post 必须开启颜色补偿",
        ));
    }

    options.external_seam = true;
    let base = build_oq101_stage_graph(configuration, &options)?;

    let middle = build_high_precision_stage_graph(
        configuration.seam_width,
        configuration.seam_height,
        options.require_acceleration,
    )?;

    if middle.stages.len() != 2 {
        return Err(Error::new(
            domain::RUNTIME,
            ErrorCode::InvalidArgument,
            "HighPrecision 的图不是两步，组合假设不成立",
        ));
    }

    let stages_vec = middle.stages;
    let mut warp = stages_vec[0].clone();
    let mut blend = stages_vec[1].clone();

    warp.stage = K_HIGH_PRECISION_WARP_STAGE;
    warp.depends_on = vec![OQ101_PANO_RECT_STAGE];
    blend.stage = K_HIGH_PRECISION_BLEND_STAGE;
    blend.depends_on = vec![K_HIGH_PRECISION_WARP_STAGE];

    if fuse_metal_post {
        blend.name = "HighPrecision Metal compensation + Blend".to_string();
        if let Some(probe) = &mut blend.inference_probe {
            probe.model = COMPENSATED_BLEND_MODEL.to_string();
        }
    }

    let mut compensate: Option<StageRequirement> = None;
    if options.color_adjust && !fuse_metal_post {
        let probe = ComputeRequest {
            kernel: COMPENSATE_PAIR_KERNEL.to_string(),
            image_input_count: 2,
            buffer_input_count: 0,
            parameter_bytes: 0,
            ..ComputeRequest::default()
        };

        let comp = StageRequirement {
            stage: K_HIGH_PRECISION_COMPENSATE_STAGE,
            name: "HighPrecision 逐路补偿".to_string(),
            capability: capabilities::COMPUTE_PROVIDING,
            output: warp.output,
            output_count: 2,
            compute_probe: Some(probe),
            requires_acceleration: options.require_acceleration,
            depends_on: vec![K_HIGH_PRECISION_WARP_STAGE],
            ..StageRequirement::default()
        };
        blend.depends_on = vec![K_HIGH_PRECISION_COMPENSATE_STAGE];
        compensate = Some(comp);
    }

    let mut combined = StageGraph::default();
    let mut inserted = false;

    for mut stage in base.stages {
        if !inserted && stage.stage == OQ101_CYLINDER_STAGE {
            combined.stages.push(warp.clone());
            if let Some(comp) = &compensate {
                combined.stages.push(comp.clone());
            }
            combined.stages.push(blend.clone());
            inserted = true;
            stage.depends_on = vec![K_HIGH_PRECISION_BLEND_STAGE];
        }
        combined.stages.push(stage);
    }

    if !inserted {
        return Err(Error::new(
            domain::RUNTIME,
            ErrorCode::InvalidArgument,
            "图里没有 Cylinder，插不进 warp 与 blend",
        ));
    }

    Ok(combined)
}

/// `HighPrecision` 阶段挂接项。
pub struct HighPrecisionAttachment {
    /// 阶段 ID。
    pub stage: StageId,
    /// 阶段绑定。
    pub binding: Arc<dyn StageBinding>,
}

/// 构造 `HighPrecision` 绑定挂接项。
#[must_use]
pub fn high_precision_attachments(
    exchange: Option<SharedCompensationTableExchange>,
    fuse_metal_post: bool,
) -> Vec<HighPrecisionAttachment> {
    let mut entries = Vec::new();
    entries.push(HighPrecisionAttachment {
        stage: K_HIGH_PRECISION_WARP_STAGE,
        binding: Arc::new(WarpBinding),
    });
    if fuse_metal_post {
        entries.push(HighPrecisionAttachment {
            stage: K_HIGH_PRECISION_BLEND_STAGE,
            binding: Arc::new(CompensateBinding::new(exchange)),
        });
        return entries;
    }
    if let Some(ex) = &exchange {
        entries.push(HighPrecisionAttachment {
            stage: K_HIGH_PRECISION_COMPENSATE_STAGE,
            binding: Arc::new(CompensateBinding::new(Some(ex.clone()))),
        });
    }
    entries.push(HighPrecisionAttachment {
        stage: K_HIGH_PRECISION_BLEND_STAGE,
        binding: Arc::new(BlendBinding::new(if exchange.is_some() {
            K_HIGH_PRECISION_COMPENSATE_STAGE
        } else {
            K_HIGH_PRECISION_WARP_STAGE
        })),
    });
    entries
}

/// 挂接 `HighPrecision` 逐路补偿表。
///
/// # Errors
///
/// 当会话中找不到逐路补偿提供者或获取失败时返回错误。
pub fn attach_high_precision_compensation(
    machine: &Machine,
    device: BackendDeviceId,
    session: &PanoramaSession,
    resources: &mut Oq101BindingResources,
    _fuse_metal_post: bool,
) -> Result<()> {
    let provider = session
        .providers()
        .acquire_named::<dyn ComputeProviding>(K_STUDIO1211_PAIR_COMPENSATION)?;

    let any_ref = provider.as_any().ok_or_else(|| {
        Error::new(
            domain::RUNTIME,
            ErrorCode::Unsupported,
            "提供者未实现 Any 反射",
        )
    })?;
    let comp = any_ref
        .downcast_ref::<Studio1211PairCompensation>()
        .ok_or_else(|| {
            Error::new(
                domain::RUNTIME,
                ErrorCode::Unsupported,
                "提供者不是 Studio1211PairCompensation 实现",
            )
        })?;

    let uploader = machine.uploader_for(device)?;
    resources.compensation_exchange = Some(comp.compensation_tables().clone());
    resources.compensation_uploader = Some(Arc::new(uploader));
    resources.compensation_tables.clear();
    Ok(())
}

/// 获取会话中的 `HighPrecision` 逐路光度补偿表交换接口。
#[must_use]
pub fn high_precision_compensation_exchange(
    session: &PanoramaSession,
) -> Option<SharedCompensationTableExchange> {
    let provider = session
        .providers()
        .acquire_named::<dyn ComputeProviding>(K_STUDIO1211_PAIR_COMPENSATION)
        .ok()?;
    let any_ref = provider.as_any()?;
    let comp = any_ref.downcast_ref::<Studio1211PairCompensation>()?;
    Some(comp.compensation_tables().clone())
}
