// SPDX-License-Identifier: LicenseRef-Proprietary

//! `HighPrecision` 的 [`InferenceProviding`] 适配：两步推理（`highprecision.warp` 与 `highprecision.blend`）。
//!
//! 遮罩张量与时序特征历史住在 provider 内部，因此每个会话必须独立持有一个 [`HighPrecisionInference`]
//! 实例（`requires_per_session_instance() == true`）。

use core::ptr;
use std::any::Any;
use std::sync::{Arc, Mutex, PoisonError};

use pano_contracts::{
    ChannelOrder, ColorMatrix, ColorPrimaries, ColorRange, ColorSpec, ImageDescriptor,
    ImageSurface, InferencePreparation, InferenceProviding, InferenceRequest, Rect, ResourceAccess,
    ResourceDomainId, ResourceLease, SampleType, TransferFunction, WritableLease, capabilities,
    immediate_completion,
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

struct Prepared {
    owner: Arc<()>,
    sources: [ImageSurface; 2],
    images: [PreparedImage; 2],
    features: Features,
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

struct MutableState {
    backbone: BackboneModel,
    flow: FlowModel,
    post: PostModels,
    prefetch_prepare: Option<MetalPrepare>,
    prefetch_backbone: Option<BackboneModel>,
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

        let post = PostModels::open(model_root, width, height, post_units)?;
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
                flow,
                post,
                prefetch_prepare: None,
                prefetch_backbone: None,
                compensated_blend: None,
                history: FlowHistory::new(),
                pending_frame: None,
                frames: 0,
            }),
        })
    }

    /// 配置 [`COMPENSATED_BLEND_MODEL`] 使用的同步光度补偿融合回调。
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
    pub fn reset_history(&self) {
        let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        guard.history.reset();
        guard.pending_frame = None;
        guard.frames = 0;
    }
}

impl InferenceProviding for HighPrecisionInference {
    fn supports(&self, request: &InferenceRequest) -> bool {
        if request.batch != 1 {
            return false;
        }
        let expected = chain_descriptor(self.width, self.height);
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

    fn supports_preparation(&self, request: &InferenceRequest) -> bool {
        self.supports(request) && request.model == WARP_MODEL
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
        let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if guard.prefetch_backbone.is_none() {
            guard.prefetch_backbone = Some(BackboneModel::open(&self.model_root, self.cnn_units)?);
        }
        if self.metal_preparation && guard.prefetch_prepare.is_none() {
            guard.prefetch_prepare = Some(MetalPrepare::create()?);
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
            images[i] = if let Some(ref mp) = guard.prefetch_prepare {
                mp.prepare(span)?
            } else {
                prepare_image(&span)?
            };
        }
        let Some(ref pb) = guard.prefetch_backbone else {
            return Err(Error::new(
                domain::CONTRACTS,
                ErrorCode::InternalError,
                "Missing prefetch backbone",
            ));
        };
        let features = pb.predict(&images[0].color, &images[1].color)?;
        Ok(Box::new(Prepared {
            owner: self.identity.clone(),
            sources,
            images,
            features,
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
            let (prepared, feature_values) = if let Some(pre) = prefetched {
                (pre.images, pre.features)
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
                (prep, feats)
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

                let predicted_flows =
                    state
                        .flow
                        .predict_views(&prepared[0].color, &prepared[1].color, &flow_inputs);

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
                    let res = state
                        .post
                        .warp_views(image_views, &flows, &masks, Some(&reader));
                    drop(m1);
                    drop(m0);
                    res?
                } else {
                    state.post.warp_views(image_views, &flows, &masks, None)?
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
                let res = state
                    .post
                    .blend_views(image_views, &pending_frame.masks, Some(&reader));
                drop(m0);
                res?
            } else {
                state
                    .post
                    .blend_views(image_views, &pending_frame.masks, None)?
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
