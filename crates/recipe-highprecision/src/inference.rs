// SPDX-License-Identifier: LicenseRef-Proprietary

//! `HighPrecision` 的 [`InferenceProviding`] 适配：两步推理（`highprecision.warp` 与 `highprecision.blend`）。
//!
//! 遮罩张量与时序特征历史住在 provider 内部，因此每个会话必须独立持有一个 [`HighPrecisionInference`]
//! 实例（`requires_per_session_instance() == true`）。

use core::ptr;
use std::any::Any;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use pano_contracts::{
    ChannelOrder, ColorMatrix, ColorPrimaries, ColorRange, ColorSpec, ImageDescriptor,
    ImageSurface, InferencePreparation, InferenceProviding, InferenceRequest, Rect, ResourceAccess,
    ResourceDomainId, ResourceLease, SampleType, SeamColumnRoi, TransferFunction, WritableLease,
    capabilities, immediate_completion,
};
use pano_core::{Error, ErrorCode, Result, StageId, Status, domain};
use pano_provider_apple_coreml::{CoreMlComputeUnits, CoreMlOutputView};
use pano_provider_host::{ImageSpan, view_as_span};
use pano_runtime::{StageGraph, StageRequirement};

use crate::metal_post::MetalPost;
use crate::metal_prepare::MetalPrepare;
use crate::models::{
    BackboneModel, FlowModel, ImageTensorViews, ImageTensors, PostModels, post_geometries,
};
use crate::prepare::{PreparedImage, prepare_image};
use crate::temporal::{Features, FlowHistory, Flows};
use crate::tensor::{pack_tensor, unpack_tensor};

/// Warp 推理模型名。
pub const WARP_MODEL: &str = "highprecision.warp";
/// Blend 推理模型名。
pub const BLEND_MODEL: &str = "highprecision.blend";
/// 带光度补偿回调的 Blend 推理模型名。
pub const COMPENSATED_BLEND_MODEL: &str = "highprecision.compensated_blend";

/// Warp stage 的稳定标识。
pub const WARP_STAGE: StageId = StageId::new(10);
/// Blend stage 的稳定标识。
pub const BLEND_STAGE: StageId = StageId::new(11);

/// 光度补偿 + 原生 Metal 融合的同步回调。
pub type CompensatedBlend = Box<
    dyn Fn(&MetalPost, &[ImageSpan<'_>; 2], &ImageTensors, &mut [u8], usize) -> Status
        + Send
        + Sync,
>;

/// [`HighPrecisionInference`] 的创建选项。
#[expect(
    clippy::struct_excessive_bools,
    reason = "对应 C++ HighPrecisionInferenceConfig 的布尔开关配置集"
)]
#[derive(Clone, Debug)]
pub struct HighPrecisionInferenceConfig {
    /// 是否使用 Metal 执行预处理。
    pub metal_preparation: bool,
    /// 是否使用 Metal 打包输入张量与解包输出张量。
    pub metal_tensor_io: bool,
    /// 可选的独立 `NNFlow` 计算单元策略（为 `None` 时沿用 `cnn_units`）。
    pub flow_units: Option<CoreMlComputeUnits>,
    /// 是否将高分辨输入张量打包与 `NNFlow` 推理重叠执行。
    pub overlap_model_preparation: bool,
    /// 是否使用原生 Metal 后处理替代 Core ML `PostProcesser`。
    pub native_metal_post: bool,
    /// 是否将 `NNFlow` 中的大尺寸相关性 `resample` 改写为 `gather`。
    pub gather_flow_resamples: bool,
}

impl Default for HighPrecisionInferenceConfig {
    fn default() -> Self {
        Self {
            metal_preparation: true,
            metal_tensor_io: true,
            flow_units: None,
            overlap_model_preparation: true,
            native_metal_post: false,
            gather_flow_resamples: false,
        }
    }
}

fn is_chain_image(descriptor: &ImageDescriptor) -> bool {
    descriptor.sample == SampleType::Unorm8
        && descriptor.bits_per_sample == 8
        && descriptor.channels == ChannelOrder::Bgra
        && descriptor.has_alpha
}

fn publish_image(
    access: &dyn ResourceAccess,
    lease: WritableLease,
    descriptor: &ImageDescriptor,
    source: &ImageSpan<'_>,
) -> Result<ResourceLease> {
    {
        let view = access.map_output(&lease, descriptor)?;
        let plane = view.plane(0)?;
        let row_bytes = descriptor.width as usize * 4;
        let dst_stride = plane.row_stride;
        for row in 0..descriptor.height as usize {
            let src = &source.row(row)[..row_bytes];
            // SAFETY: `plane.data` 指向映射后的可写输出平面，每行至少 `row_bytes` 字节。
            let dst = unsafe { plane.data.add(row * dst_stride) };
            // SAFETY: 源与目标不重叠，范围已由 `map_output` 校验。
            unsafe { ptr::copy_nonoverlapping(src.as_ptr(), dst, row_bytes) };
        }
    }
    lease.publish(immediate_completion())
}

fn chain_descriptor(width: usize, height: usize) -> ImageDescriptor {
    ImageDescriptor {
        width: width as u32,
        height: height as u32,
        sample: SampleType::Unorm8,
        channels: ChannelOrder::Bgra,
        bits_per_sample: 8,
        has_alpha: true,
        valid_region: Rect {
            x: 0,
            y: 0,
            width: width as u32,
            height: height as u32,
        },
        color: ColorSpec {
            primaries: ColorPrimaries::Bt709,
            transfer: TransferFunction::Bt709,
            matrix: ColorMatrix::Identity,
            range: ColorRange::Full,
        },
    }
}

fn supported_geometry(width: usize, height: usize) -> bool {
    post_geometries()
        .iter()
        .any(|g| g.width == width && g.height == height)
}

struct PreparedInputs {
    owner: Arc<()>,
    sources: [ImageSurface; 2],
    images: [PreparedImage; 2],
}

impl InferencePreparation for PreparedInputs {
    fn into_any(self: Box<Self>) -> Box<dyn Any + Send> {
        self
    }
}

struct Prepared {
    owner: Arc<()>,
    sources: [ImageSurface; 2],
    images: [PreparedImage; 2],
    features: Features,
    /// worker 用私有影子历史投机预计算的流场。**非权威提交**：权威 `FlowHistory` 仍只在
    /// 主线程 BLEND 推进（见 `submit_prepared` 的 `state.history.commit`）。主线程 WARP
    /// 在 `epoch`/`history_frame` 校验通过时直接消费它（跳过 ANE），否则用 `features` 经
    /// 权威历史内联重算。本结构不含已提交的权威时序状态（调和 `media.rs` 的 preparation 契约）。
    flows: Flows,
    /// 影子历史提交本帧后的帧计数（1-based），用于与主线程 `state.frames + 1` 对齐校验。
    history_frame: u64,
    /// 产生本预备时的会话 epoch，用于 `reset_history` 后的陈旧检测。
    epoch: u64,
}

impl InferencePreparation for Prepared {
    fn into_any(self: Box<Self>) -> Box<dyn Any + Send> {
        self
    }
}

struct Frame {
    flows: Flows,
    masks: ImageTensors,
}

/// 预取工作线程独占的工具：独立的 `MetalPrepare`、`BackboneModel` 与 `FlowModel` 实例，
/// 以及 worker 私有的影子时序历史。
///
/// 把它们与主线程的 [`MutableState`] 分到两把锁，是为了让 worker 的预备（预处理 GPU +
/// 主干 ANE + 光流 ANE）与主线程的提交（warp/blend GPU）真正并行，而不是在同一把
/// `state` 锁上排队（互斥车队）。worker 从不锁 `state`；主线程仅在 WARP 内联回退与
/// `reset_history` 时按固定顺序 `state`→`prefetch` 锁 `prefetch`（无环→无死锁）。
///
/// `flow` 是单一 `FlowModel` 实例（create 时即编译就位），worker 投机与主线程内联回退
/// 共用它，所有 `predict_views` 都在 `prefetch` 锁内串行（`CoreMlModel` 是 `Send` 但
/// `!Sync`）。`shadow` 是 worker 私有的投机历史副本：worker 在其上 `prepare`→`predict`
/// →`commit` 推进以预计算流场，**绝不触碰权威 `state.history`**——权威转移序列仍逐字
/// 只在主线程 WARP `prepare` / BLEND `commit` 发生。
struct PrefetchTools {
    prepare: Option<MetalPrepare>,
    backbone: Option<BackboneModel>,
    flow: FlowModel,
    shadow: FlowHistory,
    shadow_epoch: u64,
}

struct MutableState {
    backbone: BackboneModel,
    post: Option<PostModels>,
    compensated_blend: Option<CompensatedBlend>,
    history: FlowHistory,
    pending_frame: Option<Frame>,
    frames: u64,
}

/// `HighPrecision` 两阶段推理 [`InferenceProviding`] 实现。
pub struct HighPrecisionInference {
    access: Arc<dyn ResourceAccess>,
    domain: ResourceDomainId,
    width: usize,
    height: usize,
    native_post: Option<MetalPost>,
    prepare: Option<MetalPrepare>,
    model_root: String,
    cnn_units: CoreMlComputeUnits,
    metal_preparation: bool,
    metal_tensor_io: bool,
    overlap_model_preparation: bool,
    identity: Arc<()>,
    state: Mutex<MutableState>,
    input_prepare: Mutex<Option<MetalPrepare>>,
    prefetch: Mutex<PrefetchTools>,
    /// 会话 epoch：`reset_history` 递增。worker `prepare` 与主线程 WARP 读取它做陈旧
    /// 检测——epoch 失配的投机 `Prepared.flows` 绝不被静默消费（退化为内联重算或 `NotReady`）。
    epoch: AtomicU64,
}

impl core::fmt::Debug for HighPrecisionInference {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("HighPrecisionInference")
            .field("domain", &self.domain)
            .field("width", &self.width)
            .field("height", &self.height)
            .finish_non_exhaustive()
    }
}

impl HighPrecisionInference {
    /// 使用默认 [`HighPrecisionInferenceConfig`] 创建 [`HighPrecisionInference`]。
    ///
    /// # Errors
    ///
    /// 同 [`Self::create_with_config`]。
    pub fn create(
        model_root: &str,
        width: usize,
        height: usize,
        cnn_units: CoreMlComputeUnits,
        post_units: CoreMlComputeUnits,
        access: Arc<dyn ResourceAccess>,
        domain: ResourceDomainId,
    ) -> Result<Self> {
        Self::create_with_config(
            model_root,
            width,
            height,
            cnn_units,
            post_units,
            access,
            domain,
            HighPrecisionInferenceConfig::default(),
        )
    }

    /// 使用显式 [`HighPrecisionInferenceConfig`] 创建 [`HighPrecisionInference`]。
    ///
    /// # Errors
    ///
    /// - 资源域无效时返回 [`ErrorCode::InvalidArgument`]；
    /// - `(width, height)` 不受支持时返回 [`ErrorCode::Unsupported`]；
    /// - Metal 或 Core ML 模型初始化失败时透传错误。
    #[expect(
        clippy::too_many_arguments,
        clippy::needless_pass_by_value,
        reason = "对应 C++ HighPrecisionInference::create 的完整配置集"
    )]
    pub fn create_with_config(
        model_root: &str,
        width: usize,
        height: usize,
        cnn_units: CoreMlComputeUnits,
        post_units: CoreMlComputeUnits,
        access: Arc<dyn ResourceAccess>,
        domain: ResourceDomainId,
        config: HighPrecisionInferenceConfig,
    ) -> Result<Self> {
        if !domain.valid() {
            return Err(Error::new(
                domain::CONTRACTS,
                ErrorCode::InvalidArgument,
                "推理需要一个资源域和它的访问器来读输入、写输出",
            ));
        }
        if !supported_geometry(width, height) {
            return Err(Error::new(
                domain::CONTRACTS,
                ErrorCode::Unsupported,
                "HighPrecision 只有三套 PostProcesser 包的几何",
            ));
        }
        let prepare = if config.metal_preparation || config.metal_tensor_io {
            Some(MetalPrepare::create()?)
        } else {
            None
        };
        let native_post = if config.native_metal_post {
            Some(MetalPost::create()?)
        } else {
            None
        };

        let post = if config.native_metal_post {
            None
        } else {
            Some(PostModels::open(model_root, width, height, post_units)?)
        };
        let backbone = BackboneModel::open(model_root, cnn_units)?;
        let flow = FlowModel::open(
            model_root,
            config.flow_units.unwrap_or(cnn_units),
            config.gather_flow_resamples,
        )?;

        Ok(Self {
            access,
            domain,
            width,
            height,
            native_post,
            prepare,
            model_root: model_root.to_owned(),
            cnn_units,
            metal_preparation: config.metal_preparation,
            metal_tensor_io: config.metal_tensor_io,
            overlap_model_preparation: config.overlap_model_preparation,
            identity: Arc::new(()),
            state: Mutex::new(MutableState {
                backbone,
                post,
                compensated_blend: None,
                history: FlowHistory::new(),
                pending_frame: None,
                frames: 0,
            }),
            input_prepare: Mutex::new(None),
            prefetch: Mutex::new(PrefetchTools {
                prepare: None,
                backbone: None,
                flow,
                shadow: FlowHistory::new(),
                shadow_epoch: 0,
            }),
            epoch: AtomicU64::new(0),
        })
    }

    /// 配置 [`COMPENSATED_BLEND_MODEL`] 使用的同步光度补偿融合回调。
    ///
    /// 契约收窄（影子流水）：`frames == 0 && pending_frame.is_none()` 守卫在 worker 跑
    /// ahead 下不再充分——影子历史可能已投机提交数帧而权威 `state.frames` 仍为 0。当前
    /// 全 workspace 无调用方，无实际影响；未来接入须把守卫扩展到 prefetch 侧影子状态。
    ///
    /// # Errors
    ///
    /// 当未开启 `native_metal_post`、已有已提交/待定帧或已设置过回调时返回 [`ErrorCode::InvalidArgument`]。
    pub fn set_compensated_blend(&self, callback: CompensatedBlend) -> Status {
        let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if self.native_post.is_none()
            || guard.frames != 0
            || guard.pending_frame.is_some()
            || guard.compensated_blend.is_some()
        {
            return Err(Error::new(
                domain::CONTRACTS,
                ErrorCode::InvalidArgument,
                "Compensated blend requires an unused native Metal session",
            ));
        }
        guard.compensated_blend = Some(callback);
        Ok(())
    }

    /// 设置原生 Metal 融合阶段的高分辨局部列窗口（未开启 `native_metal_post` 时为空操作）。
    pub fn set_blend_column_roi(&self, roi: SeamColumnRoi) {
        if let Some(ref post) = self.native_post {
            post.set_column_roi(roi);
        }
    }

    /// 已经提交成功的帧数（只在 `blend` 成功之后增长）。
    #[must_use]
    pub fn frame_count(&self) -> u64 {
        self.state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .frames
    }

    /// 是否有等待 `blend` 的待定帧。
    #[must_use]
    pub fn pending(&self) -> bool {
        self.state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .pending_frame
            .is_some()
    }

    /// 清空跨帧时序历史与待定帧（seek 或几何变化后调用）。
    ///
    /// 按固定顺序锁 `state`→`prefetch`（与 WARP 内联回退一致，无环），同时复位权威历史
    /// 与 worker 影子历史，并递增 epoch 作废所有在途投机 `Prepared`。
    ///
    /// 前置条件：跑 ahead 时续跑需会话层先排空管线（quiesce）。本方法仅保证陈旧投机流场
    /// 绝不被静默消费（epoch 失配→内联重算或 `NotReady`），不自动恢复已丢弃的帧。
    pub fn reset_history(&self) {
        let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let mut prefetch = self.prefetch.lock().unwrap_or_else(PoisonError::into_inner);
        guard.history.reset();
        guard.pending_frame = None;
        guard.frames = 0;
        prefetch.shadow.reset();
        let new_epoch = self.epoch.fetch_add(1, Ordering::AcqRel) + 1;
        prefetch.shadow_epoch = new_epoch;
    }
}

impl InferenceProviding for HighPrecisionInference {
    fn supports(&self, request: &InferenceRequest) -> bool {
        if request.batch != 1 {
            return false;
        }
        let mut expected = chain_descriptor(self.width, self.height);
        // Warp and blend preserve the signal carried by the incoming RGB seam.
        expected.color.primaries = request.input.color.primaries;
        expected.color.transfer = request.input.color.transfer;
        if request.input != expected || request.output != expected {
            return false;
        }
        if request.input_count != 2 {
            return false;
        }
        if request.model == WARP_MODEL {
            return request.output_count == 2;
        }
        if request.model == BLEND_MODEL
            || (request.model == COMPENSATED_BLEND_MODEL && self.native_post.is_some())
        {
            return request.output_count == 1;
        }
        false
    }

    fn requires_per_session_instance(&self) -> bool {
        true
    }

    fn as_any(&self) -> Option<&dyn Any> {
        Some(self)
    }

    fn supports_preparation(&self, request: &InferenceRequest) -> bool {
        self.supports(request) && request.model == WARP_MODEL
    }

    fn supports_split_preparation(&self, request: &InferenceRequest) -> bool {
        self.supports_preparation(request)
    }

    fn prepare_inputs(
        &self,
        request: &InferenceRequest,
        inputs: &[ImageSurface],
    ) -> Result<Box<dyn InferencePreparation>> {
        if !self.supports_preparation(request) || inputs.len() != 2 {
            return Err(Error::new(
                domain::CONTRACTS,
                ErrorCode::InvalidArgument,
                "Invalid preparation request",
            ));
        }
        let sources = [inputs[0].clone(), inputs[1].clone()];
        for input in inputs {
            if !input.valid()
                || input.domain() != self.domain
                || *input.descriptor() != request.input
            {
                return Err(Error::new(
                    domain::CONTRACTS,
                    ErrorCode::InvalidArgument,
                    "Invalid preparation image",
                ));
            }
            input.ready().wait()?;
        }
        let view0 = self.access.map_read(&inputs[0])?;
        let view1 = self.access.map_read(&inputs[1])?;
        let span0 = view_as_span(view0.as_ref(), inputs[0].descriptor())?;
        let span1 = view_as_span(view1.as_ref(), inputs[1].descriptor())?;
        let images = if self.metal_preparation {
            let mut prep_guard = self
                .input_prepare
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if prep_guard.is_none() {
                *prep_guard = Some(MetalPrepare::create()?);
            }
            let Some(ref mp) = *prep_guard else {
                return Err(Error::new(
                    domain::CONTRACTS,
                    ErrorCode::InternalError,
                    "Missing input MetalPrepare",
                ));
            };
            mp.prepare_pair([span0, span1])?
        } else {
            [prepare_image(&span0)?, prepare_image(&span1)?]
        };
        Ok(Box::new(PreparedInputs {
            owner: self.identity.clone(),
            sources,
            images,
        }))
    }

    fn prepare_from_inputs(
        &self,
        request: &InferenceRequest,
        inputs: &[ImageSurface],
        prepared_inputs: Box<dyn InferencePreparation>,
    ) -> Result<Box<dyn InferencePreparation>> {
        if !self.supports_preparation(request) || inputs.len() != 2 {
            return Err(Error::new(
                domain::CONTRACTS,
                ErrorCode::InvalidArgument,
                "Invalid split preparation request",
            ));
        }
        let Ok(concrete) = prepared_inputs.into_any().downcast::<PreparedInputs>() else {
            return Err(Error::new(
                domain::CONTRACTS,
                ErrorCode::InvalidArgument,
                "Foreign split input preparation",
            ));
        };
        if !Arc::ptr_eq(&concrete.owner, &self.identity) {
            return Err(Error::new(
                domain::CONTRACTS,
                ErrorCode::InvalidArgument,
                "Foreign split input preparation",
            ));
        }
        let PreparedInputs {
            sources, images, ..
        } = *concrete;
        let mut guard = self.prefetch.lock().unwrap_or_else(PoisonError::into_inner);
        if guard.backbone.is_none() {
            guard.backbone = Some(BackboneModel::open(&self.model_root, self.cnn_units)?);
        }
        let Some(ref pb) = guard.backbone else {
            return Err(Error::new(
                domain::CONTRACTS,
                ErrorCode::InternalError,
                "Missing prefetch backbone",
            ));
        };
        let features = pb.predict(&images[0].color, &images[1].color)?;
        let epoch = self.epoch.load(Ordering::Acquire);
        let tools = &mut *guard;
        if tools.shadow_epoch != epoch {
            tools.shadow.reset();
            tools.shadow_epoch = epoch;
        }
        let flow_inputs = tools.shadow.prepare(features.clone())?;
        let flows = match tools
            .flow
            .predict_views(&images[0].color, &images[1].color, &flow_inputs)
        {
            Ok(flows) => flows,
            Err(e) => {
                tools.shadow.discard();
                return Err(e);
            }
        };
        tools.shadow.commit(flows.clone())?;
        let history_frame = tools.shadow.frame_count();
        Ok(Box::new(Prepared {
            owner: self.identity.clone(),
            sources,
            images,
            features,
            flows,
            history_frame,
            epoch,
        }))
    }

    fn prepare(
        &self,
        request: &InferenceRequest,
        inputs: &[ImageSurface],
    ) -> Result<Box<dyn InferencePreparation>> {
        if !self.supports_preparation(request) || inputs.len() != 2 {
            return Err(Error::new(
                domain::CONTRACTS,
                ErrorCode::InvalidArgument,
                "Invalid preparation request",
            ));
        }
        // 只锁 worker 独占的 `prefetch`：主线程的提交锁的是 `state`，两把锁互不相干，
        // 预备的设备工作（主干 ANE + 预处理 GPU）得以与主线程的 warp/blend 并行。
        let mut guard = self.prefetch.lock().unwrap_or_else(PoisonError::into_inner);
        if guard.backbone.is_none() {
            guard.backbone = Some(BackboneModel::open(&self.model_root, self.cnn_units)?);
        }
        if self.metal_preparation && guard.prepare.is_none() {
            guard.prepare = Some(MetalPrepare::create()?);
        }
        let mut images = [PreparedImage::default(), PreparedImage::default()];
        let sources = [inputs[0].clone(), inputs[1].clone()];
        for i in 0..2 {
            if !inputs[i].valid()
                || inputs[i].domain() != self.domain
                || *inputs[i].descriptor() != request.input
            {
                return Err(Error::new(
                    domain::CONTRACTS,
                    ErrorCode::InvalidArgument,
                    "Invalid preparation image",
                ));
            }
            inputs[i].ready().wait()?;
            let view = self.access.map_read(&inputs[i])?;
            let span = view_as_span(view.as_ref(), inputs[i].descriptor())?;
            images[i] = if let Some(ref mp) = guard.prepare {
                mp.prepare(span)?
            } else {
                prepare_image(&span)?
            };
        }
        let Some(ref pb) = guard.backbone else {
            return Err(Error::new(
                domain::CONTRACTS,
                ErrorCode::InternalError,
                "Missing prefetch backbone",
            ));
        };
        let features = pb.predict(&images[0].color, &images[1].color)?;
        // 影子投机 flow 链：在 worker 私有影子历史上 prepare→predict→commit，预计算本帧
        // 流场，使 backbone+flow ANE 与主线程 warp/blend GPU 重叠。**绝不触碰权威
        // state.history**——权威转移序列仍逐字只在主线程 WARP prepare / BLEND commit 发生。
        // 单一 FlowModel 实例的所有 predict 都在本 prefetch 锁内串行（Send 但 !Sync）。
        let epoch = self.epoch.load(Ordering::Acquire);
        // 一次性解引用为 &mut PrefetchTools，使 shadow 与 flow 成为普通结构体的不相交
        // 字段借用（NLL）：flow_inputs 借 shadow，predict_views 借 flow，二者共存；
        // flow_inputs  last use 在 predict_views，其后 commit 再 mutable 借 shadow 合法。
        let tools = &mut *guard;
        if tools.shadow_epoch != epoch {
            tools.shadow.reset();
            tools.shadow_epoch = epoch;
        }
        let flow_inputs = tools.shadow.prepare(features.clone())?;
        let flows = match tools
            .flow
            .predict_views(&images[0].color, &images[1].color, &flow_inputs)
        {
            Ok(flows) => flows,
            Err(e) => {
                tools.shadow.discard();
                return Err(e);
            }
        };
        tools.shadow.commit(flows.clone())?;
        let history_frame = tools.shadow.frame_count();
        Ok(Box::new(Prepared {
            owner: self.identity.clone(),
            sources,
            images,
            features,
            flows,
            history_frame,
            epoch,
        }))
    }

    fn submit(
        &self,
        request: &InferenceRequest,
        inputs: &[ImageSurface],
        outputs: &mut [WritableLease],
    ) -> Result<Vec<ResourceLease>> {
        self.submit_prepared(request, inputs, outputs, None)
    }

    fn submit_prepared(
        &self,
        request: &InferenceRequest,
        inputs: &[ImageSurface],
        outputs: &mut [WritableLease],
        preparation: Option<Box<dyn InferencePreparation>>,
    ) -> Result<Vec<ResourceLease>> {
        let prefetched = if let Some(prep) = preparation {
            let Ok(concrete) = prep.into_any().downcast::<Prepared>() else {
                return Err(Error::new(
                    domain::CONTRACTS,
                    ErrorCode::InvalidArgument,
                    "Foreign preparation",
                ));
            };
            if !Arc::ptr_eq(&concrete.owner, &self.identity)
                || request.model != WARP_MODEL
                || inputs.len() != 2
            {
                return Err(Error::new(
                    domain::CONTRACTS,
                    ErrorCode::InvalidArgument,
                    "Foreign preparation",
                ));
            }
            for (src_a, src_b) in concrete.sources.iter().zip(inputs.iter()) {
                let a = src_a.lease().descriptor();
                let b = src_b.lease().descriptor();
                if a.domain != b.domain
                    || a.allocation != b.allocation
                    || a.generation != b.generation
                    || src_a.descriptor() != src_b.descriptor()
                {
                    return Err(Error::new(
                        domain::CONTRACTS,
                        ErrorCode::InvalidArgument,
                        "Preparation belongs to different inputs",
                    ));
                }
            }
            Some(*concrete)
        } else {
            None
        };

        if !self.supports(request) {
            return Err(Error::new(
                domain::CONTRACTS,
                ErrorCode::Unsupported,
                format!("HighPrecision 不支持这次请求：{}", request.model),
            ));
        }
        if inputs.len() != request.input_count as usize
            || outputs.len() != request.output_count as usize
        {
            return Err(Error::new(
                domain::CONTRACTS,
                ErrorCode::InvalidArgument,
                "提交的输入或输出数量与请求声明不一致",
            ));
        }
        for input in inputs {
            if !input.valid() || input.domain() != self.domain {
                return Err(Error::new(
                    domain::CONTRACTS,
                    ErrorCode::IncompatibleSurface,
                    "输入面无效或不在本 provider 的资源域上",
                ));
            }
            if !is_chain_image(input.descriptor()) || *input.descriptor() != request.input {
                return Err(Error::new(
                    domain::CONTRACTS,
                    ErrorCode::IncompatibleSurface,
                    "输入面的描述与请求不一致",
                ));
            }
            input.ready().wait()?;
        }
        for output in outputs.iter() {
            if !output.valid() || output.descriptor().domain != self.domain {
                return Err(Error::new(
                    domain::CONTRACTS,
                    ErrorCode::IncompatibleSurface,
                    "输出写租约无效或不在本 provider 的资源域上",
                ));
            }
        }
        if outputs.len() == 2
            && outputs[0].descriptor().allocation == outputs[1].descriptor().allocation
        {
            return Err(Error::new(
                domain::CONTRACTS,
                ErrorCode::InvalidArgument,
                "两路输出必须是两块不同的分配",
            ));
        }

        let view0 = self.access.map_read(&inputs[0])?;
        let view1 = self.access.map_read(&inputs[1])?;
        let eye0 = view_as_span(view0.as_ref(), inputs[0].descriptor())?;
        let eye1 = view_as_span(view1.as_ref(), inputs[1].descriptor())?;
        let eyes = [eye0, eye1];

        let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let state = &mut *guard;

        if request.model == WARP_MODEL {
            if state.pending_frame.is_some() {
                return Err(Error::new(
                    domain::CONTRACTS,
                    ErrorCode::NotReady,
                    "上一帧的 blend 还没做；先 blend 或 resetHistory",
                ));
            }
            let (prepared, feature_values, speculative) = if let Some(pre) = prefetched {
                let speculative = (pre.flows, pre.history_frame, pre.epoch);
                (pre.images, pre.features, Some(speculative))
            } else {
                let mut prep = [PreparedImage::default(), PreparedImage::default()];
                for slot in 0..2 {
                    prep[slot] = if let (true, Some(mp)) = (self.metal_preparation, &self.prepare) {
                        mp.prepare(eyes[slot])?
                    } else {
                        prepare_image(&eyes[slot])?
                    };
                }
                let feats = state.backbone.predict(&prep[0].color, &prep[1].color)?;
                (prep, feats, None)
            };

            let flows_res = {
                let flow_inputs = state.history.prepare(feature_values)?;
                let mut pending_pack = if self.metal_tensor_io
                    && self.overlap_model_preparation
                    && self.native_post.is_none()
                {
                    if let Some(ref mp) = self.prepare {
                        Some(mp.start_pack_pair(&eyes)?)
                    } else {
                        None
                    }
                } else {
                    None
                };

                // 投机流场通过 epoch + 帧序校验时直接消费（跳过 ANE，与权威本应算出的
                // 逐位相同）；否则（内联路径或 epoch 陈旧/帧序失配）锁 prefetch 用单一
                // FlowModel 实例经权威 flow_inputs 重算——与今日路径逐位相同。锁序
                // state→prefetch（state 已持），worker 只锁 prefetch 绝不锁 state，无环。
                let predicted_flows = match speculative {
                    Some((spec_flows, spec_frame, spec_epoch))
                        if spec_epoch == self.epoch.load(Ordering::Acquire)
                            && spec_frame == state.frames + 1 =>
                    {
                        Ok(spec_flows)
                    }
                    _ => {
                        let prefetch = self.prefetch.lock().unwrap_or_else(PoisonError::into_inner);
                        prefetch.flow.predict_views(
                            &prepared[0].color,
                            &prepared[1].color,
                            &flow_inputs,
                        )
                    }
                };

                match predicted_flows {
                    Ok(flows) => Ok((flows, pending_pack.take())),
                    Err(e) => Err(e),
                }
            };

            let (flows, mut pending_pack) = match flows_res {
                Ok(pair) => pair,
                Err(e) => {
                    state.history.discard();
                    return Err(e);
                }
            };

            let warp_step = (|| -> Result<(Vec<ResourceLease>, ImageTensors)> {
                let masks: ImageTensors = [prepared[0].mask.clone(), prepared[1].mask.clone()];
                if let Some(ref native_post) = self.native_post {
                    let result_masks = {
                        let m0 = self.access.map_output(&outputs[0], &request.output)?;
                        let m1 = self.access.map_output(&outputs[1], &request.output)?;
                        let p0 = m0.plane(0)?;
                        let p1 = m1.plane(0)?;
                        let s0 = p0.row_stride;
                        let s1 = p1.row_stride;
                        let len0 = s0 * self.height;
                        let len1 = s1 * self.height;
                        // SAFETY: `p0.data` 指向第一个独占写租约的映射平面，至少含 `len0` 字节。
                        let dst0 = unsafe { core::slice::from_raw_parts_mut(p0.data, len0) };
                        // SAFETY: `p1.data` 指向第二个独立写租约的映射平面，至少含 `len1` 字节。
                        let dst1 = unsafe { core::slice::from_raw_parts_mut(p1.data, len1) };
                        native_post.warp(&eyes, &flows, &masks, [dst0, dst1], [s0, s1])?
                    };
                    let mut published = Vec::with_capacity(2);
                    for output in outputs.iter_mut() {
                        published.push(core::mem::take(output).publish(immediate_completion())?);
                    }
                    return Ok((published, result_masks));
                }

                let mut host_images: ImageTensors = [Vec::new(), Vec::new()];
                let image_views: ImageTensorViews<'_> = if self.metal_tensor_io {
                    if let Some(ref mut ticket) = pending_pack {
                        ticket.wait()?
                    } else if let Some(ref mp) = self.prepare {
                        mp.pack_pair(&eyes)?
                    } else {
                        return Err(Error::new(
                            domain::CONTRACTS,
                            ErrorCode::InternalError,
                            "Missing MetalPrepare",
                        ));
                    }
                } else {
                    for slot in 0..2 {
                        host_images[slot] = pack_tensor(&eyes[slot], false)?;
                    }
                    [host_images[0].as_slice(), host_images[1].as_slice()]
                };

                let Some(ref post_models) = state.post else {
                    return Err(Error::new(
                        domain::CONTRACTS,
                        ErrorCode::InternalError,
                        "Missing PostModels when native_metal_post is disabled",
                    ));
                };
                let warped = if self.metal_tensor_io {
                    let Some(ref mp) = self.prepare else {
                        return Err(Error::new(
                            domain::CONTRACTS,
                            ErrorCode::InternalError,
                            "Missing MetalPrepare",
                        ));
                    };
                    let m0 = self.access.map_output(&outputs[0], &request.output)?;
                    let m1 = self.access.map_output(&outputs[1], &request.output)?;
                    let p0 = m0.plane(0)?;
                    let p1 = m1.plane(0)?;
                    let planes = [
                        (p0.data as usize, p0.row_stride),
                        (p1.data as usize, p1.row_stride),
                    ];
                    let mp_clone = mp.clone();
                    let height = self.height;
                    let reader = move |view: &CoreMlOutputView<'_>| -> Result<Vec<f32>> {
                        let name = &view.tensor().name;
                        if name != "warped_image_00" && name != "warped_image_01" {
                            return view.copy();
                        }
                        let slot = usize::from(name != "warped_image_00");
                        let (addr, row_stride) = planes[slot];
                        let total = row_stride * height;
                        // SAFETY: `addr` 指向 `m0`/`m1` 存活期间有效且互不重叠的独占输出平面，至少含 `total` 字节。
                        let dst =
                            unsafe { core::slice::from_raw_parts_mut(addr as *mut u8, total) };
                        mp_clone.unpack_to(view, dst, row_stride)?;
                        Ok(Vec::new())
                    };
                    let res = post_models.warp_views(image_views, &flows, &masks, Some(&reader));
                    drop(m1);
                    drop(m0);
                    res?
                } else {
                    post_models.warp_views(image_views, &flows, &masks, None)?
                };

                let mut published = Vec::with_capacity(2);
                for (slot, output) in outputs.iter_mut().enumerate().take(2) {
                    let lease = if self.metal_tensor_io {
                        core::mem::take(output).publish(immediate_completion())?
                    } else {
                        let bytes = unpack_tensor(
                            &warped.images[slot],
                            self.width,
                            self.height,
                            ChannelOrder::Bgra,
                        )?;
                        publish_image(
                            self.access.as_ref(),
                            core::mem::take(output),
                            &request.output,
                            &bytes.span(),
                        )?
                    };
                    published.push(lease);
                }
                Ok((published, warped.masks))
            })();

            match warp_step {
                Ok((published, masks)) => {
                    state.pending_frame = Some(Frame { flows, masks });
                    return Ok(published);
                }
                Err(e) => {
                    state.history.discard();
                    return Err(e);
                }
            }
        }

        // ---- blend ----
        let Some(pending_frame) = state.pending_frame.take() else {
            return Err(Error::new(
                domain::CONTRACTS,
                ErrorCode::NotReady,
                "blend 之前必须有一次成功的 warp：遮罩来自那一步",
            ));
        };

        let blend_step = (|| -> Result<Vec<ResourceLease>> {
            if let Some(ref native_post) = self.native_post {
                {
                    let view = self.access.map_output(&outputs[0], &request.output)?;
                    let plane = view.plane(0)?;
                    let stride = plane.row_stride;
                    let total = stride * self.height;
                    // SAFETY: `plane.data` 指向独占写租约的映射平面，至少含 `total` 字节。
                    let dst = unsafe { core::slice::from_raw_parts_mut(plane.data, total) };
                    if request.model == COMPENSATED_BLEND_MODEL {
                        let Some(ref cb) = state.compensated_blend else {
                            return Err(Error::new(
                                domain::CONTRACTS,
                                ErrorCode::NotReady,
                                "Compensated blend callback not attached",
                            ));
                        };
                        cb(native_post, &eyes, &pending_frame.masks, dst, stride)?;
                    } else {
                        native_post.blend(&eyes, &pending_frame.masks, dst, stride)?;
                    }
                }
                let lease = core::mem::take(&mut outputs[0]).publish(immediate_completion())?;
                state.history.commit(pending_frame.flows)?;
                state.frames += 1;
                return Ok(vec![lease]);
            }

            let mut host_images: ImageTensors = [Vec::new(), Vec::new()];
            let image_views: ImageTensorViews<'_> = if self.metal_tensor_io {
                let Some(ref mp) = self.prepare else {
                    return Err(Error::new(
                        domain::CONTRACTS,
                        ErrorCode::InternalError,
                        "Missing MetalPrepare",
                    ));
                };
                mp.pack_pair(&eyes)?
            } else {
                for slot in 0..2 {
                    host_images[slot] = pack_tensor(&eyes[slot], false)?;
                }
                [host_images[0].as_slice(), host_images[1].as_slice()]
            };

            let Some(ref post_models) = state.post else {
                return Err(Error::new(
                    domain::CONTRACTS,
                    ErrorCode::InternalError,
                    "Missing PostModels when native_metal_post is disabled",
                ));
            };
            let blended = if self.metal_tensor_io {
                let Some(ref mp) = self.prepare else {
                    return Err(Error::new(
                        domain::CONTRACTS,
                        ErrorCode::InternalError,
                        "Missing MetalPrepare",
                    ));
                };
                let m0 = self.access.map_output(&outputs[0], &request.output)?;
                let p0 = m0.plane(0)?;
                let addr = p0.data as usize;
                let row_stride = p0.row_stride;
                let mp_clone = mp.clone();
                let height = self.height;
                let reader = move |view: &CoreMlOutputView<'_>| -> Result<Vec<f32>> {
                    let total = row_stride * height;
                    // SAFETY: `addr` 指向 `m0` 存活期间有效的独占输出平面，至少含 `total` 字节。
                    let dst = unsafe { core::slice::from_raw_parts_mut(addr as *mut u8, total) };
                    mp_clone.unpack_to(view, dst, row_stride)?;
                    Ok(Vec::new())
                };
                let res =
                    post_models.blend_views(image_views, &pending_frame.masks, Some(&reader));
                drop(m0);
                res?
            } else {
                post_models.blend_views(image_views, &pending_frame.masks, None)?
            };

            let lease = if self.metal_tensor_io {
                core::mem::take(&mut outputs[0]).publish(immediate_completion())?
            } else {
                let bytes = unpack_tensor(&blended, self.width, self.height, ChannelOrder::Bgra)?;
                publish_image(
                    self.access.as_ref(),
                    core::mem::take(&mut outputs[0]),
                    &request.output,
                    &bytes.span(),
                )?
            };
            state.history.commit(pending_frame.flows)?;
            state.frames += 1;
            Ok(vec![lease])
        })();

        if blend_step.is_err() {
            state.history.discard();
        }
        blend_step
    }
}

/// 构造生产链的 [`StageGraph`]：`warp` → `blend`。
///
/// # Errors
///
/// 当 `(width, height)` 不在 [`post_geometries()`] 中时返回 [`ErrorCode::Unsupported`]。
pub fn build_high_precision_stage_graph(
    width: usize,
    height: usize,
    require_acceleration: bool,
) -> Result<StageGraph> {
    if !supported_geometry(width, height) {
        return Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::Unsupported,
            "HighPrecision 只有三套 PostProcesser 包的几何",
        ));
    }
    let descriptor = chain_descriptor(width, height);

    let warp_probe = InferenceRequest {
        model: WARP_MODEL.to_owned(),
        input: descriptor,
        output: descriptor,
        batch: 1,
        input_count: 2,
        output_count: 2,
    };
    let warp = StageRequirement {
        stage: WARP_STAGE,
        name: "HighPrecision Warp".to_owned(),
        capability: capabilities::INFERENCE_PROVIDING,
        output: descriptor,
        output_count: 2,
        requires_acceleration: require_acceleration,
        inference_probe: Some(warp_probe),
        ..StageRequirement::default()
    };

    let blend_probe = InferenceRequest {
        model: BLEND_MODEL.to_owned(),
        input: descriptor,
        output: descriptor,
        batch: 1,
        input_count: 2,
        output_count: 1,
    };
    let blend = StageRequirement {
        stage: BLEND_STAGE,
        name: "HighPrecision Blend".to_owned(),
        capability: capabilities::INFERENCE_PROVIDING,
        output: descriptor,
        output_count: 1,
        requires_acceleration: require_acceleration,
        depends_on: vec![WARP_STAGE],
        inference_probe: Some(blend_probe),
        ..StageRequirement::default()
    };

    Ok(StageGraph {
        stages: vec![warp, blend],
    })
}
