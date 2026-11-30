// SPDX-License-Identifier: LicenseRef-Proprietary

//! Apple Silicon 双层光流接缝的装配。模型与时域历史归属单次导出会话。

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use crate::machine::Machine;
use pano_contracts::{
    BufferSurface, ChannelOrder, ComputeProviding, ComputeRequest, ImageSurface, ResourceAccess,
    ResourceLease, SampleType, WritableLease, capabilities,
};
use pano_core::{Error, ErrorCode, Result, StageId, domain};
use pano_kit::PanoramaSession;
use pano_provider_host::{publish_reordered, view_as_span};
use pano_recipe_studio::{
    direct_reframe::SharedOq101ReframeSchedule,
    oq101_configuration::Oq101Configuration,
    oq101_graph::{OQ101_PANO_RECT_STAGE, Oq101GraphOptions, build_oq101_stage_graph},
    phase3::Phase3Stitcher,
};
use pano_recipe_studio::{
    oq101_bindings::SharedCompensationTableExchange,
    oq101_graph::{OQ101_CYLINDER_STAGE, OQ101_PHASE3_STAGE, PHASE3_CYLINDER_KERNEL},
};
use pano_runtime::{
    FrameSet, StageBinding, StageDirective, StageGraph, StageInputs, StageOutputs, StageRequirement,
};

/// 增强拼接融合后的接缝。
pub const STAGE: StageId = OQ101_PHASE3_STAGE;
const KERNEL: &str = "studio.phase3.layered_seam";

/// 由几何配方供应双目重叠带，并把融合结果送往 Cylinder 或 DirectReframe。
///
/// # Errors
///
/// 缺少接缝输入或展示阶段时返回错误。
pub fn graph(config: &Oq101Configuration, mut options: Oq101GraphOptions) -> Result<StageGraph> {
    options.external_seam = true;
    let mut base = build_oq101_stage_graph(config, &options)?;
    if options.color_adjust
        && let Some(probe) = base
            .stages
            .iter_mut()
            .find(|s| s.stage == OQ101_CYLINDER_STAGE)
            .and_then(|s| s.compute_probe.as_mut())
    {
        PHASE3_CYLINDER_KERNEL.clone_into(&mut probe.kernel);
    }
    let output = base
        .stages
        .iter()
        .find(|s| s.stage == OQ101_PANO_RECT_STAGE)
        .ok_or_else(|| Error::new(domain::RUNTIME, ErrorCode::InvalidArgument, "缺少 PanoRect"))?
        .output;
    let stage = StageRequirement {
        stage: STAGE,
        name: "DJI Studio Phase 3 分层拼接".into(),
        capability: capabilities::COMPUTE_PROVIDING,
        output,
        output_count: 1,
        requires_acceleration: true,
        depends_on: vec![OQ101_PANO_RECT_STAGE],
        compute_probe: Some(ComputeRequest {
            kernel: KERNEL.into(),
            image_input_count: 2,
            buffer_input_count: 0,
            output,
            output_count: 1,
            parameter_bytes: 8,
        }),
        ..Default::default()
    };
    crate::traditional::insert_seam_stage(base, stage)
}

/// 接缝的输入顺序与 PanoRect 的输出顺序相反。
pub struct Binding {
    /// 随取景跳过本帧接缝。
    pub schedule: Option<SharedOq101ReframeSchedule>,
    /// 逐帧向柱面或取景投影交接增益。
    pub exchange: Option<SharedCompensationTableExchange>,
}

impl StageBinding for Binding {
    fn directive(&self, frames: &FrameSet, _: &StageOutputs) -> Result<StageDirective> {
        Ok(
            if self
                .schedule
                .as_ref()
                .is_none_or(|s| s.directive_for(frames.id().sequence).needs_seam_pipeline())
            {
                StageDirective::Full
            } else {
                StageDirective::Skip
            },
        )
    }
    fn bind(&self, frames: &FrameSet, produced: &StageOutputs) -> Result<StageInputs> {
        let [lower, upper] = produced.of(OQ101_PANO_RECT_STAGE) else {
            return Err(Error::new(
                domain::RUNTIME,
                ErrorCode::NotReady,
                "Phase 3 需要两路 PanoRect 输出",
            ));
        };
        if let Some(tables) = &self.exchange {
            tables
                .lock()
                .map_err(|_| invalid_exchange())?
                .expect(frames.id());
        }
        Ok(StageInputs {
            images: vec![upper.clone(), lower.clone()],
            parameters: frames.id().sequence.to_le_bytes().to_vec(),
            ..Default::default()
        })
    }
}

struct Compute {
    access: Arc<dyn ResourceAccess>,
    root: PathBuf,
    compensate: bool,
    state: Mutex<Option<(Phase3Stitcher, Option<u64>)>>,
    tables: SharedCompensationTableExchange,
}

impl ComputeProviding for Compute {
    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }
    fn supports(&self, r: &ComputeRequest) -> bool {
        r.kernel == KERNEL
            && r.image_input_count == 2
            && r.output_count == 1
            && r.buffer_input_count == 0
            && r.parameter_bytes == 8
            && r.output.sample == SampleType::Unorm8
            && matches!(r.output.channels, ChannelOrder::Rgba | ChannelOrder::Bgra)
            && r.output.has_alpha
    }
    fn requires_per_session_instance(&self) -> bool {
        true
    }
    fn submit(
        &self,
        r: &ComputeRequest,
        images: &[ImageSurface],
        buffers: &[BufferSurface],
        params: &[u8],
        outputs: &mut [WritableLease],
    ) -> Result<Vec<ResourceLease>> {
        let invalid = || {
            Error::new(
                domain::RUNTIME,
                ErrorCode::InvalidArgument,
                "Phase 3 输入与图描述不符",
            )
        };
        let ([upper, lower], [dst]) = (images, outputs) else {
            return Err(invalid());
        };
        if !self.supports(r)
            || !buffers.is_empty()
            || upper.descriptor() != &r.output
            || lower.descriptor() != &r.output
        {
            return Err(invalid());
        }
        let seq = u64::from_le_bytes(params.try_into().map_err(|_| invalid())?);
        let a = self.access.map_read(upper)?;
        let b = self.access.map_read(lower)?;
        let upper = view_as_span(a.as_ref(), upper.descriptor())?;
        let lower = view_as_span(b.as_ref(), lower.descriptor())?;
        let mut state = self.state.lock().map_err(|_| {
            Error::new(
                domain::RUNTIME,
                ErrorCode::InternalError,
                "Phase 3 会话锁失效",
            )
        })?;
        if state.is_none() {
            *state = Some((Phase3Stitcher::open(&self.root)?, None));
        }
        let (stitch, next) = state.as_mut().ok_or_else(invalid)?;
        if *next != Some(seq) {
            stitch.reset();
        }
        *next = None;
        let image = stitch.stitch(&upper, &lower, self.compensate)?;
        let lease = publish_reordered(
            self.access.as_ref(),
            std::mem::take(dst),
            &r.output,
            &image.span(),
            false,
        )?;
        if let Some(tables) = stitch.take_transition() {
            self.tables
                .lock()
                .map_err(|_| invalid_exchange())?
                .publish(tables)?;
        }
        *next = seq.checked_add(1);
        Ok(vec![lease])
    }
}

/// 为增强拼接注册每会话独立的模型与时域历史。
///
/// # Errors
///
/// 后端不可用或注册失败时返回错误。
pub fn register(machine: &mut Machine, root: PathBuf, compensate: bool) -> Result<()> {
    if !cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::Unsupported,
            "增强拼接需要 Apple Silicon",
        ));
    }
    let (Some(access), Some(device)) = (machine.gpu_access().cloned(), machine.gpu_device()) else {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::Unsupported,
            "智能增强需要启用 Metal 设备",
        ));
    };
    machine
        .registry()
        .add_per_session(KERNEL, device, move || {
            Some(Arc::new(Compute {
                access: access.clone(),
                root: root.clone(),
                compensate,
                state: Mutex::new(None),
                tables: Default::default(),
            }) as Arc<dyn ComputeProviding>)
        })?;
    machine.note_backend(KERNEL, true, "Phase 3 分层光流与色彩模型（Core ML）");
    Ok(())
}

fn invalid_exchange() -> Error {
    Error::new(
        domain::RUNTIME,
        ErrorCode::InternalError,
        "无法取得智能增强会话的色彩补偿表",
    )
}

/// 获取本次会话的色彩补偿交接口。
///
/// # Errors
///
/// 会话缺少智能增强阶段时返回错误。
pub fn exchange(session: &PanoramaSession) -> Result<SharedCompensationTableExchange> {
    let provider = session
        .providers()
        .acquire_named::<dyn ComputeProviding>(KERNEL)?;
    provider
        .as_any()
        .and_then(|p| p.downcast_ref::<Compute>())
        .map(|p| p.tables.clone())
        .ok_or_else(invalid_exchange)
}
