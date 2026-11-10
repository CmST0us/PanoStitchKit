// SPDX-License-Identifier: LicenseRef-Proprietary

//! OQ101 AI 重叠三步 kernel 的 **Metal 常驻实现**。
//!
//! 与 [`Studio1211AiCompute`](crate::ai_compute::Studio1211AiCompute) 实现同一份三步 kernel
//! 契约（[`AI_PREPARE_KERNEL`]、[`AI_MOTION_KERNEL`]、[`AI_COMPOSE_KERNEL`]），但将 seam 导入、
//! 模型输入降采样、motion 图重采样、光流对齐 warp、覆盖边界扫描以及补偿融合全部保持在
//! Metal 纹理与共享缓冲上，只把縮小后的遮罩、逐列边界与模型网格交回 CPU 做动态接缝和
//! 跨帧增益求解。

use core::any::Any;
use std::sync::{Arc, Mutex, MutexGuard, Weak};

use pano_contracts::{
    BufferSurface, ChannelOrder, ComputePreparation, ComputeProviding, ComputeRequest,
    ImageDescriptor, ImageSurface, ResourceLease, SampleType, WritableLease, immediate_completion,
};
use pano_core::profile::ProfileScope;
use pano_core::{Error, ErrorCode, Result, Status, domain};
use pano_provider_host::{CompensationDevice, ImageSpan};
use pano_provider_metal::{METAL_DOMAIN, MetalCommandBatch, MetalObject, MetalResourcePool};

use crate::ai_compensation::{
    AiCompensationAnalyzing, AiCompensationFrame, AiCompensationSession, AiCompensationThresholds,
    AiCompensationWindow, CompensationTableExchange, SharedAiCompensationStatistics,
};
use crate::ai_compute::{
    AI_COMPOSE_KERNEL, AI_MOTION_KERNEL, AI_PREPARE_KERNEL, AiComposeKernelParameters,
    AiPrepareKernelParameters, supports_ai_compute_request,
};
use crate::ai_flow::{
    AI_FLOW_MINIMUM_OVERLAP, AI_FLOW_OUTPUT_HEIGHT, AI_FLOW_OUTPUT_WIDTH, AiFlowOptions,
    AiModelOutput, AiTemporalState, ai_flow_computation_size, compose_ai_flow_with_thresholds,
};
use crate::ai_images::AiWarpedViews;
use crate::dynamic_seam::{DynamicSeamFinder, MaskSpan};
use crate::metal_ai_images::{
    MetalAiImages, NativeSeamInspection, NativeWarp, make_resident_metal_ai_images,
};
use crate::metal_compensation::MetalCompensation;
use crate::oq101_bindings::SharedCompensationTableExchange;
use crate::seam::upscale_seam_precise;

fn platform_error(code: ErrorCode, message: impl Into<String>) -> Error {
    Error::new(domain::PLATFORM, code, message)
}

/// C++ `std::min(a, b)`：`b < a ? b : a`。
fn cpp_min(a: f32, b: f32) -> f32 {
    if b < a { b } else { a }
}

#[derive(Clone, Debug)]
struct PreparedSource {
    inputs: [ImageSurface; 2],
    views: AiWarpedViews,
    inspection: NativeSeamInspection,
}

impl PreparedSource {
    fn matches(&self, images: &[ImageSurface]) -> bool {
        if images.len() < 2 {
            return false;
        }
        for (input, image) in self.inputs.iter().zip(images.iter().take(2)) {
            if input.descriptor() != image.descriptor()
                || !input.lease().matches(image.lease().descriptor())
            {
                return false;
            }
        }
        true
    }
}

struct PreparedPacket {
    source: PreparedSource,
    images: Arc<MetalAiImages>,
    reservation: Arc<()>,
}

impl ComputePreparation for PreparedPacket {
    fn into_any(self: Box<Self>) -> Box<dyn Any + Send> {
        self
    }
}

struct MetalAiComputeState {
    compensation: AiCompensationSession,
    temporal: AiTemporalState,
    seam_finder: DynamicSeamFinder,
    dispatches: usize,
    preparation_images: [Option<Arc<MetalAiImages>>; 2],
    reservations: [Weak<()>; 2],
    preparation_slot: usize,
    prepared_source: Option<PreparedSource>,
    pending_postprocess: Option<Arc<MetalCommandBatch>>,
    native: Arc<MetalAiImages>,
}

/// OQ101 AI 重叠三步 kernel 的 Metal 常驻实现（每会话一个实例）。
pub struct Studio1211MetalAiCompute {
    pool: Arc<MetalResourcePool>,
    metal_statistics: Option<MetalCompensation>,
    tables: SharedCompensationTableExchange,
    state: Mutex<MetalAiComputeState>,
}

impl core::fmt::Debug for Studio1211MetalAiCompute {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Studio1211MetalAiCompute")
            .field("has_metal_statistics", &self.metal_statistics.is_some())
            .finish_non_exhaustive()
    }
}

impl Drop for Studio1211MetalAiCompute {
    fn drop(&mut self) {
        if let Ok(mut state) = self.state.lock()
            && let Some(batch) = state.pending_postprocess.take()
        {
            let _ = batch.finish();
        }
    }
}

impl Studio1211MetalAiCompute {
    /// 构造一个绑定到 `pool` 与 `images` 的 Metal AI 计算 provider。
    ///
    /// `statistics` 给出时，同时作为补偿会话的统计口与批处理统计后端使用。
    #[must_use]
    pub fn new(
        pool: Arc<MetalResourcePool>,
        images: Arc<MetalAiImages>,
        statistics: Option<MetalCompensation>,
    ) -> Self {
        let shared_stats = statistics
            .as_ref()
            .map(MetalCompensation::shared_statistics);
        Self::with_shared_statistics(pool, images, shared_stats, statistics)
    }

    /// 以显式的共享统计口与可选的 [`MetalCompensation`] 句柄构造。
    #[must_use]
    pub fn with_shared_statistics(
        pool: Arc<MetalResourcePool>,
        images: Arc<MetalAiImages>,
        statistics: Option<SharedAiCompensationStatistics>,
        metal_statistics: Option<MetalCompensation>,
    ) -> Self {
        Self {
            pool,
            metal_statistics,
            tables: Arc::new(Mutex::new(CompensationTableExchange::default())),
            state: Mutex::new(MetalAiComputeState {
                compensation: AiCompensationSession::new(false, 0, statistics),
                temporal: AiTemporalState::default(),
                seam_finder: DynamicSeamFinder::default(),
                dispatches: 0,
                preparation_images: [None, None],
                reservations: [Weak::new(), Weak::new()],
                preparation_slot: 0,
                prepared_source: None,
                pending_postprocess: None,
                native: images,
            }),
        }
    }

    fn lock_state(&self) -> Result<MutexGuard<'_, MetalAiComputeState>> {
        self.state.lock().map_err(|_| {
            platform_error(
                ErrorCode::InternalError,
                "Studio1211MetalAiCompute 状态互斥量已中毒",
            )
        })
    }

    /// 已成功派发的次数。
    #[must_use]
    pub fn dispatch_count(&self) -> usize {
        self.state.lock().map_or(0, |state| state.dispatches)
    }

    /// 本帧七张表的交接口。
    #[must_use]
    pub fn compensation_tables(&self) -> &SharedCompensationTableExchange {
        &self.tables
    }

    /// 已完成补偿分析的帧数。
    #[must_use]
    pub fn compensation_frame_count(&self) -> usize {
        self.state
            .lock()
            .map_or(0, |state| state.compensation.frame_count())
    }

    /// 重置时序滤波、动态接缝、补偿历史以及未取走的补偿表。
    pub fn reset(&self) {
        if let Ok(mut state) = self.state.lock() {
            state.temporal.reset();
            state.seam_finder.reset_temporal_state();
            state.compensation.reset();
            state.prepared_source = None;
            if let Ok(mut tables) = self.tables.lock() {
                tables.clear();
            }
        }
    }

    #[expect(
        clippy::too_many_lines,
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "与 C++ Studio1211MetalAiCompute::submit 逐段对应，保留阈值浮点求值顺序"
    )]
    fn submit_locked(
        &self,
        state: &mut MetalAiComputeState,
        request: &ComputeRequest,
        images: &[ImageSurface],
        buffers: &[BufferSurface],
        parameters: &[u8],
        outputs: &mut [WritableLease],
    ) -> Result<Vec<ResourceLease>> {
        if !self.supports(request)
            || images.len() != request.image_input_count
            || !buffers.is_empty()
            || parameters.len() != request.parameter_bytes
            || outputs.len() != request.output_count as usize
        {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "Invalid native ordinary request",
            ));
        }
        if let Some(batch) = state.pending_postprocess.take() {
            batch.finish()?;
        }

        let mut textures = Vec::with_capacity(images.len());
        for image in images {
            if !image.valid() || image.domain() != METAL_DOMAIN {
                return Err(platform_error(
                    ErrorCode::IncompatibleSurface,
                    "Native ordinary needs Metal inputs",
                ));
            }
            image.lease().ready().wait()?;
            let descriptor = self
                .pool
                .plane_descriptor_for(image.lease().descriptor(), 0)?;
            if descriptor.width != image.descriptor().width as usize
                || descriptor.height != image.descriptor().height as usize
            {
                return Err(platform_error(
                    ErrorCode::InvalidArgument,
                    "Native input descriptor does not match its texture",
                ));
            }
            let tex = self.pool.texture_for(image.lease().descriptor(), 0)?;
            textures.push(tex);
        }

        let mut destinations = Vec::with_capacity(outputs.len());
        for output in outputs.iter() {
            let desc = self.pool.plane_descriptor_for(output.descriptor(), 0)?;
            if desc.width != request.output.width as usize
                || desc.height != request.output.height as usize
            {
                return Err(platform_error(
                    ErrorCode::InvalidArgument,
                    "Native output geometry mismatch",
                ));
            }
            let tex = self.pool.texture_for(output.descriptor(), 0)?;
            destinations.push(tex);
        }

        if request.kernel == AI_PREPARE_KERNEL {
            let Some(p) = AiPrepareKernelParameters::from_bytes(parameters) else {
                return Err(platform_error(
                    ErrorCode::InvalidArgument,
                    "Invalid native prepare geometry",
                ));
            };
            if p.filter_vertical_alpha_edges > 1 || images[0].descriptor() != images[1].descriptor()
            {
                return Err(platform_error(
                    ErrorCode::InvalidArgument,
                    "Invalid native prepare geometry",
                ));
            }
            state.prepared_source = None;
            if state.preparation_images[0].is_none() {
                state.preparation_images[0] = Some(Arc::clone(&state.native));
            }
            let mut slot = 0usize;
            while slot < state.reservations.len() && state.reservations[slot].strong_count() != 0 {
                slot += 1;
            }
            if slot == state.reservations.len() {
                return Err(platform_error(
                    ErrorCode::NotReady,
                    "Both native preparation slots are in use",
                ));
            }
            if state.preparation_images[slot].is_none() {
                let backend = make_resident_metal_ai_images()?;
                state.preparation_images[slot] = Some(backend);
            }
            state.preparation_slot = slot;
            if let Some(selected) = state.preparation_images[slot].as_ref() {
                state.native = Arc::clone(selected);
            }
            let size = ai_flow_computation_size(
                images[0].descriptor().width as usize,
                images[0].descriptor().height as usize,
            )?;
            // SAFETY: `textures` 与 `destinations` 来自同一 `MetalResourcePool`，尺寸与描述已核对，
            // 且租约在本函数返回前保持存活。
            let prepared = unsafe {
                state.native.prepare_native(
                    textures[0],
                    textures[1],
                    *images[0].descriptor(),
                    p.filter_vertical_alpha_edges != 0,
                    [destinations[0], destinations[1]],
                    size.0,
                    size.1,
                )
            }?;
            state.prepared_source = Some(PreparedSource {
                inputs: [images[0].clone(), images[1].clone()],
                views: prepared.views,
                inspection: prepared.inspection,
            });
        } else if request.kernel == AI_MOTION_KERNEL {
            let first_linear = self
                .pool
                .linear_image(images[0].lease().descriptor(), images[0].descriptor())?;
            let second_linear = self
                .pool
                .linear_image(images[1].lease().descriptor(), images[1].descriptor())?;
            let first_desc = *images[0].descriptor();
            let second_desc = *images[1].descriptor();
            // SAFETY: `linear_image` 已核对共享缓冲非空且尺寸与描述匹配，租约在本次调用期间存活。
            let first_data = unsafe {
                core::slice::from_raw_parts(
                    first_linear.data.cast_const(),
                    first_linear.row_stride * (first_desc.height as usize),
                )
            };
            // SAFETY: 同上。
            let second_data = unsafe {
                core::slice::from_raw_parts(
                    second_linear.data.cast_const(),
                    second_linear.row_stride * (second_desc.height as usize),
                )
            };
            let spans = [
                ImageSpan {
                    data: first_data,
                    row_stride: first_linear.row_stride,
                    descriptor: first_desc,
                },
                ImageSpan {
                    data: second_data,
                    row_stride: second_linear.row_stride,
                    descriptor: second_desc,
                },
            ];
            let input_buffers = [first_linear.buffer, second_linear.buffer];
            // SAFETY: `destinations` 是可写目标纹理，`input_buffers` 是对应的共享缓冲，在本次调用期间存活。
            unsafe {
                state.native.motion_textures(
                    spans,
                    request.output.width as usize,
                    request.output.height as usize,
                    [destinations[0], destinations[1]],
                    input_buffers,
                )
            }?;
        } else {
            let _profile = ProfileScope::new("ordinary.native.compose");
            let Some(p) = AiComposeKernelParameters::from_bytes(parameters) else {
                return Err(platform_error(
                    ErrorCode::InvalidArgument,
                    "Invalid native compose parameters",
                ));
            };
            if p.filter_vertical_alpha_edges != 0
                || p.column_compensation != 1
                || p.use_temporal > 1
                || p.apply_product_filter > 1
                || p.apply_wrap_edge_process > 1
                || images[0].descriptor() != images[1].descriptor()
                || images[0].descriptor() != &request.output
            {
                return Err(platform_error(
                    ErrorCode::UnsupportedCombination,
                    "Native ordinary requires unfiltered CPST seams of equal size",
                ));
            }
            let size = ai_flow_computation_size(
                request.output.width as usize,
                request.output.height as usize,
            )?;
            if size.0 != p.motion_width as usize || size.1 != p.motion_height as usize {
                return Err(platform_error(
                    ErrorCode::InvalidArgument,
                    "Native motion geometry mismatch",
                ));
            }
            for eye in 0..2 {
                let d = images[2 + eye].descriptor();
                if d.width != p.motion_width
                    || d.height != p.motion_height
                    || d.channels != ChannelOrder::Rgba
                    || d.sample != SampleType::Unorm8
                    || d.bits_per_sample != 8
                {
                    return Err(platform_error(
                        ErrorCode::InvalidArgument,
                        "Native motion input mismatch",
                    ));
                }
            }

            let mut prepared_inspection: Option<NativeSeamInspection> = None;
            let source: AiWarpedViews = if let Some(prepared) = state.prepared_source.take() {
                if prepared.matches(images) {
                    prepared_inspection = Some(prepared.inspection);
                    prepared.views
                } else {
                    // SAFETY: `textures` 来自 `self.pool`，尺寸与 `request.output` 相符。
                    unsafe {
                        state
                            .native
                            .import_textures(textures[0], textures[1], request.output)
                    }?
                }
            } else {
                // SAFETY: `textures` 来自 `self.pool`，尺寸与 `request.output` 相符。
                unsafe {
                    state
                        .native
                        .import_textures(textures[0], textures[1], request.output)
                }?
            };

            let upper = source.upper();
            let lower = source.lower();
            let empty_span = ImageSpan {
                data: &[],
                row_stride: 0,
                descriptor: ImageDescriptor::default(),
            };
            let mut motion = [empty_span, empty_span];
            let mut model = AiModelOutput::default();
            for eye in 0..2 {
                if p.use_temporal != 0 {
                    let v = self.pool.linear_image(
                        images[2 + eye].lease().descriptor(),
                        images[2 + eye].descriptor(),
                    )?;
                    let desc = *images[2 + eye].descriptor();
                    // SAFETY: `linear_image` 已核对共享缓冲非空且尺寸与 `desc` 一致，租约在本次调用期间存活。
                    let slice = unsafe {
                        core::slice::from_raw_parts(
                            v.data.cast_const(),
                            v.row_stride * (desc.height as usize),
                        )
                    };
                    motion[eye] = ImageSpan {
                        data: slice,
                        row_stride: v.row_stride,
                        descriptor: desc,
                    };
                }
                let flow_desc = images[4 + eye].descriptor();
                if flow_desc.width as usize != AI_FLOW_OUTPUT_WIDTH
                    || flow_desc.height as usize != AI_FLOW_OUTPUT_HEIGHT
                    || flow_desc.channels != ChannelOrder::Rg
                    || flow_desc.sample != SampleType::Float32
                    || flow_desc.bits_per_sample != 32
                {
                    return Err(platform_error(
                        ErrorCode::InvalidArgument,
                        "Native flow geometry mismatch",
                    ));
                }
                let f = self
                    .pool
                    .linear_image(images[4 + eye].lease().descriptor(), flow_desc)?;
                let out = if eye != 0 {
                    &mut model.second_to_first
                } else {
                    &mut model.first_to_second
                };
                out.width = AI_FLOW_OUTPUT_WIDTH;
                out.height = AI_FLOW_OUTPUT_HEIGHT;
                out.row_stride = out.width * 2;
                out.values.resize(out.row_stride * out.height, 0.0);
                let row_bytes = out.row_stride * size_of::<f32>();
                for y in 0..out.height {
                    let start = f.data.wrapping_add(y * f.row_stride);
                    // SAFETY: `f` 是经校验的 RG32Float 线性图像缓冲，第 `y` 行的 `row_bytes` 字节在范围内。
                    let bytes =
                        unsafe { core::slice::from_raw_parts(start.cast_const(), row_bytes) };
                    let dst_row = &mut out.values[y * out.row_stride..(y + 1) * out.row_stride];
                    for (dst, chunk) in dst_row.iter_mut().zip(bytes.chunks_exact(4)) {
                        let mut word = [0u8; 4];
                        word.copy_from_slice(chunk);
                        *dst = f32::from_ne_bytes(word);
                    }
                }
            }

            let initial = if let Some(inspection) = prepared_inspection {
                inspection
            } else {
                state.native.inspect(
                    &upper,
                    &lower,
                    p.motion_width as usize,
                    p.motion_height as usize,
                )?
            };

            let width_usize = request.output.width as usize;
            let mut thresholds = vec![0.0_f32; width_usize];
            let height = request.output.height as f32;
            let epsilon = 1.0e-6_f32;
            let min_overlap_i32 = AI_FLOW_MINIMUM_OVERLAP as i32;
            let min_overlap_f32 = AI_FLOW_MINIMUM_OVERLAP as f32;
            for (x, threshold_slot) in thresholds.iter_mut().enumerate() {
                let bottom = initial.bounds.first_image_last_valid_row[x];
                let top = initial.bounds.second_image_first_valid_row[x];
                if bottom - top < min_overlap_i32 {
                    continue;
                }
                let half = ((bottom - top) as f32 - min_overlap_f32) * 0.5_f32;
                let he = height + epsilon;
                *threshold_slot = cpp_min(
                    cpp_min(
                        half / (1.0_f32 - ((bottom as f32) - half) / he) + epsilon,
                        he * half / ((top as f32) + half) + epsilon,
                    ),
                    height,
                );
            }

            let options = AiFlowOptions {
                materialize_diagnostic_flows: false,
                apply_product_filter: p.apply_product_filter != 0,
                apply_wrap_edge_process: p.apply_wrap_edge_process != 0,
                filter_vertical_alpha_edges: false,
            };
            let flow = {
                let _flow_profile = ProfileScope::new("ordinary.native.flow");
                compose_ai_flow_with_thresholds(
                    request.output.width as usize,
                    request.output.height as usize,
                    &motion[0],
                    &motion[1],
                    &model,
                    thresholds,
                    options,
                    if p.use_temporal != 0 {
                        Some(&mut state.temporal)
                    } else {
                        None
                    },
                )?
            };

            let rows = {
                let _seam_profile = ProfileScope::new("ordinary.native.seam");
                let motion_w = p.motion_width as usize;
                let motion_h = p.motion_height as usize;
                let seam = state.seam_finder.compute(
                    &flow.first_to_second_grid.span(),
                    &flow.second_to_first_grid.span(),
                    &MaskSpan {
                        data: &initial.masks[0],
                        width: motion_w,
                        height: motion_h,
                        row_stride: motion_w,
                    },
                    &MaskSpan {
                        data: &initial.masks[1],
                        width: motion_w,
                        height: motion_h,
                        row_stride: motion_w,
                    },
                )?;
                upscale_seam_precise(
                    &seam.seam_y,
                    seam.seam_y.len(),
                    motion_h,
                    request.output.width as usize,
                    request.output.height as usize,
                )?
            };

            let mut batched_gains: Option<AiCompensationFrame> = None;
            let native_clone = Arc::clone(&state.native);
            let warped: NativeWarp = if let Some(metal_stats) = self
                .metal_statistics
                .as_ref()
                .filter(|stats| stats.can_batch_analysis())
            {
                let compensation = &mut state.compensation;
                let mut consume = |batch: &Arc<MetalCommandBatch>,
                                   a: ImageSpan<'_>,
                                   b: ImageSpan<'_>,
                                   bufs: [MetalObject; 2]|
                 -> Status {
                    let mut prep =
                        |window: &AiCompensationWindow, thresholds: &AiCompensationThresholds| {
                            // SAFETY: `batch` 与 `bufs` 由 `warp_bounds_and_consume` 提供，
                            // `a` 与 `b` 是紧密排列的共享缓冲视图，缓冲在命令批完成前保持存活。
                            unsafe {
                                metal_stats.prepare_analysis_in_batch(
                                    &a,
                                    &b,
                                    window,
                                    thresholds,
                                    Some(batch),
                                    bufs,
                                )
                            }
                        };
                    let analyzed =
                        compensation.analyze_with_preparation(&a, &b, Some(&mut prep))?;
                    batched_gains = Some(analyzed);
                    Ok(())
                };
                native_clone.warp_bounds_and_consume(&upper, &lower, &flow, &mut consume)?
            } else {
                native_clone.warp_bounds(&upper, &lower, &flow)?
            };

            let gains = if let Some(analyzed) = batched_gains {
                analyzed
            } else {
                state
                    .compensation
                    .analyze(&warped.views.upper(), &warped.views.lower())?
            };

            // SAFETY: `destinations[0]` 是经校验的可写输出纹理；`warped.views` 的持有者在下方交给
            // `batch.hold_owner` 保活直到命令批完成。
            let batch = unsafe {
                state.native.blend_texture_batch(
                    &warped.views.upper(),
                    &warped.views.lower(),
                    &warped.bounds,
                    &rows,
                    &gains.parameters,
                    CompensationDevice::KeepTranslucent,
                    destinations[0],
                )
            }?;
            batch.hold_owner(Arc::new(warped.views));
            for image in images {
                batch.hold(image.lease().clone());
            }
            state.pending_postprocess = Some(Arc::clone(&batch));

            let publish_status = self
                .tables
                .lock()
                .map_err(|_| {
                    platform_error(
                        ErrorCode::InternalError,
                        "CompensationTableExchange 互斥量已中毒",
                    )
                })
                .and_then(|mut tables| tables.publish(gains.tables));
            if let Err(err) = publish_status {
                if let Some(pending) = state.pending_postprocess.take() {
                    let _ = pending.finish();
                }
                return Err(err);
            }
        }

        let mut result = Vec::with_capacity(outputs.len());
        for output in outputs.iter_mut() {
            let completion = state
                .pending_postprocess
                .as_ref()
                .map_or_else(immediate_completion, |batch| batch.completion());
            let lease = match core::mem::take(output).publish(completion) {
                Ok(lease) => lease,
                Err(err) => {
                    if let Some(pending) = state.pending_postprocess.take() {
                        let _ = pending.finish();
                    }
                    return Err(err);
                }
            };
            if let Some(batch) = state.pending_postprocess.as_ref() {
                batch.hold(lease.clone());
                self.pool.attach_batch(lease.descriptor(), batch)?;
            }
            result.push(lease);
        }
        state.dispatches += 1;
        Ok(result)
    }
}

impl ComputeProviding for Studio1211MetalAiCompute {
    fn supports(&self, request: &ComputeRequest) -> bool {
        supports_ai_compute_request(request)
    }

    fn requires_per_session_instance(&self) -> bool {
        true
    }

    fn take_frame_preparation(&self) -> Option<Box<dyn ComputePreparation>> {
        let mut state = self.state.lock().ok()?;
        let source = state.prepared_source.take()?;
        let reservation = Arc::new(());
        let slot = state.preparation_slot;
        state.reservations[slot] = Arc::downgrade(&reservation);
        Some(Box::new(PreparedPacket {
            source,
            images: Arc::clone(&state.native),
            reservation,
        }))
    }

    fn submit_prepared(
        &self,
        request: &ComputeRequest,
        images: &[ImageSurface],
        buffers: &[BufferSurface],
        parameters: &[u8],
        outputs: &mut [WritableLease],
        preparation: Option<Box<dyn ComputePreparation>>,
    ) -> Result<Vec<ResourceLease>> {
        let Some(preparation) = preparation else {
            return self.submit(request, images, buffers, parameters, outputs);
        };
        let Ok(packet) = preparation.into_any().downcast::<PreparedPacket>() else {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "Mismatched native frame preparation",
            ));
        };
        if request.kernel != AI_COMPOSE_KERNEL || !packet.source.matches(images) {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "Mismatched native frame preparation",
            ));
        }
        let mut state = self.lock_state()?;
        let previous = Arc::clone(&state.native);
        state.native = packet.images;
        state.prepared_source = Some(packet.source);
        let result = self.submit_locked(&mut state, request, images, buffers, parameters, outputs);
        if let Some(batch) = state.pending_postprocess.as_ref() {
            batch.hold_owner(packet.reservation);
        }
        state.prepared_source = None;
        state.native = previous;
        result
    }

    fn submit(
        &self,
        request: &ComputeRequest,
        images: &[ImageSurface],
        buffers: &[BufferSurface],
        parameters: &[u8],
        outputs: &mut [WritableLease],
    ) -> Result<Vec<ResourceLease>> {
        let mut state = self.lock_state()?;
        self.submit_locked(&mut state, request, images, buffers, parameters, outputs)
    }
}
