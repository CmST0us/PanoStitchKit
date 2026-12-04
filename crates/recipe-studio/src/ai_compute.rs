// SPDX-License-Identifier: LicenseRef-Proprietary

//! AI 重叠这一步的三个 kernel。
//!
//! 它在 stage 图上原本是**一个** `inferenceProviding` 的 stage，而那是一处已知的粗粒度：
//! 真实的 AI seam 是「降采样 → 模型 → 后处理 + 合成」，只有中间那段是推理。合成一个 stage
//! 的后果不是"看起来简单"，是**编不出计划**——那一步没有探针可写，因为"seam 尺寸 BGRA8 进、
//! seam 尺寸 BGRA8 出"没有任何推理 provider 能满足，而模型要的是 960×96 进、480×48 的两张
//! 流场出。
//!
//! 拆成四个 stage 之后每一步都有真实的形状：
//!
//! ```text
//! ai.prepare   compute    2×seam BGRA8            → 2×960×96 RGBA8
//! ai.motion    compute    2×960×96 RGBA8          → 2×网格 RGBA8
//! ai.model     inference  2×960×96 RGBA8          → 2×480×48 rg/float32
//! ai.compose   compute    2×seam + 2×motion + 2×流场 → 1×seam BGRA8
//! ```
//!
//! ## 为什么 motion 单独一步
//!
//! motion 图完全由 model 图决定（同一个 5×5 Gaussian、换一个目标尺寸），但它的**尺寸不同**。
//! `StageRequirement` 是一个输出描述符加一个数量，表达不了"这一步产出两种尺寸的四张图"，
//! 所以它只能是另一步。
//!
//! ## 这个 provider 有跨帧状态，因此**一个会话一个实例**
//!
//! 时序滤波的历史与动态接缝的帧间约束都住在这里。两路共用会把两条流的历史混在一起，而
//! 那不会报错，只会让接缝在某几帧上跳。[`StudioHostCompute`](crate::host_compute::StudioHostCompute)
//! 保持无状态，正是为了不把这件事传染给它。
//!
//! `ComputeProviding` 的方法收 `&self`，所以跨帧状态放在 [`AiComputeState`] 里、由互斥量
//! 保护；同一个会话的提交本来就是串行的，锁只把这件事写成类型。

use std::sync::{Arc, Mutex, MutexGuard};

use pano_contracts::{
    BufferSurface, ChannelOrder, ComputeProviding, ComputeRequest, ImageDescriptor, ImageSurface,
    MappedImageView, ResourceAccess, ResourceDomainId, ResourceLease, SampleType, WritableLease,
    bytes_per_pixel, immediate_completion,
};
use pano_core::profile::ProfileScope;
use pano_core::{Error, ErrorCode, Result, domain};
use pano_provider_host::{
    FlowBuffer, ImageBuffer, ImageSpan, publish_reordered, reorder_red_blue, view_as_span,
};

use crate::ai_compensation::{
    AiCompensationFrame, AiCompensationSession, CompensationTableExchange,
    SharedAiCompensationStatistics,
};
use crate::ai_flow::{
    AI_FLOW_INPUT_HEIGHT, AI_FLOW_INPUT_WIDTH, AI_FLOW_OUTPUT_HEIGHT, AI_FLOW_OUTPUT_WIDTH,
    AiFlowOptions, AiFlowResult, AiModelOutput, AiTemporalState, ai_flow_computation_size,
    compose_ai_flow, compose_ai_flow_with_thresholds, prepare_ai_flow_model_inputs,
    resample_ai_flow_motion,
};
use crate::ai_images::AiImageProcessing;
use crate::ai_stitch::{AiFlowStitchOptions, stitch_ai_flow_seams_with_flow};
use crate::dynamic_seam::DynamicSeamFinder;
use crate::oq101_bindings::SharedCompensationTableExchange;

/// AI 降采样：两张 seam → 两张模型输入。
pub const AI_PREPARE_KERNEL: &str = "studio.ai_prepare";
/// Resident compensated seam composition with GLES texture leases.
pub const AI_TEXTURE_COMPOSE_KERNEL: &str = "studio.gles.ai_compose";
/// AI motion：两张模型输入 → 两张产品网格上的 motion 图。
pub const AI_MOTION_KERNEL: &str = "studio.ai_motion";
/// AI 合成：两张 seam + 两张 motion + 两张流场 → 一张拼好的 seam。
pub const AI_COMPOSE_KERNEL: &str = "studio.ai_compose";

/// 按 C++ 结构体逐字段读写参数块（全部 4 字节、无填充、本机字节序）。
fn words<const N: usize>(bytes: &[u8]) -> Option<[[u8; 4]; N]> {
    if bytes.len() != N * 4 {
        return None;
    }
    let mut out = [[0u8; 4]; N];
    for (slot, chunk) in out.iter_mut().zip(bytes.chunks_exact(4)) {
        slot.copy_from_slice(chunk);
    }
    Some(out)
}

/// [`AI_PREPARE_KERNEL`] 的标量参数块。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct AiPrepareKernelParameters {
    /// 对应默认关闭的 `FilterBgraShader` alpha 边界开关。0/1，别的值拒绝——"非零即真"会让
    /// 一个写错的字段悄悄开启一个产品默认关着的行为。
    pub filter_vertical_alpha_edges: u32,
}

impl AiPrepareKernelParameters {
    /// 参数块的字节数（C++ 的 `sizeof`）。
    pub const BYTES: usize = 4;

    /// 编码成参数字节。
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        self.filter_vertical_alpha_edges.to_ne_bytes().to_vec()
    }

    /// 从参数字节解码。长度不是 [`Self::BYTES`] 时返回 `None`。
    #[must_use]
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let [word] = words::<1>(bytes)?;
        Some(Self {
            filter_vertical_alpha_edges: u32::from_ne_bytes(word),
        })
    }
}

/// [`AI_COMPOSE_KERNEL`] 的标量参数块。
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct AiComposeKernelParameters {
    /// 产品网格宽，也就是 motion 图与方向流被裁到的那个网格。
    pub motion_width: u32,
    /// 产品网格高。
    pub motion_height: u32,
    /// 产品滤波。0/1。
    pub apply_product_filter: u32,
    /// 环绕边处理。0/1。
    pub apply_wrap_edge_process: u32,
    /// alpha 边界滤波。0/1。
    pub filter_vertical_alpha_edges: u32,
    /// 为 0 时不做时序滤波，两张 motion 图也不会被读。
    pub use_temporal: u32,
    /// 接缝内侧比例。
    pub seam_inner_ratio: f32,
    /// 走产品那条逐列 CPST 补偿。0/1，别的值拒绝。
    ///
    /// 为 1 时这一步多做一件事：**一次补偿分析**，它的参数那一半用在融合里，七张表那一半
    /// 交给柱面那一步（[`CompensationTableExchange`]）。为 0 时融合是不带补偿的纯接缝混合。
    /// **帧号不在这里**：七张表按整个 `FrameId` 交接，由 ai.compose 的绑定在 `expect()` 里
    /// 声明。
    pub column_compensation: u32,
}

impl Default for AiComposeKernelParameters {
    fn default() -> Self {
        Self {
            motion_width: 0,
            motion_height: 0,
            apply_product_filter: 1,
            apply_wrap_edge_process: 1,
            filter_vertical_alpha_edges: 0,
            use_temporal: 1,
            seam_inner_ratio: 0.1,
            column_compensation: 0,
        }
    }
}

impl AiComposeKernelParameters {
    /// 参数块的字节数（C++ 的 `sizeof`）。
    pub const BYTES: usize = 32;

    /// 编码成参数字节。
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let fields = [
            self.motion_width.to_ne_bytes(),
            self.motion_height.to_ne_bytes(),
            self.apply_product_filter.to_ne_bytes(),
            self.apply_wrap_edge_process.to_ne_bytes(),
            self.filter_vertical_alpha_edges.to_ne_bytes(),
            self.use_temporal.to_ne_bytes(),
            self.seam_inner_ratio.to_ne_bytes(),
            self.column_compensation.to_ne_bytes(),
        ];
        fields.concat()
    }

    /// 从参数字节解码。长度不是 [`Self::BYTES`] 时返回 `None`。
    #[must_use]
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let [a, b, c, d, e, f, g, h] = words::<8>(bytes)?;
        Some(Self {
            motion_width: u32::from_ne_bytes(a),
            motion_height: u32::from_ne_bytes(b),
            apply_product_filter: u32::from_ne_bytes(c),
            apply_wrap_edge_process: u32::from_ne_bytes(d),
            filter_vertical_alpha_edges: u32::from_ne_bytes(e),
            use_temporal: u32::from_ne_bytes(f),
            seam_inner_ratio: f32::from_ne_bytes(g),
            column_compensation: u32::from_ne_bytes(h),
        })
    }
}

fn platform_error(code: ErrorCode, message: impl Into<String>) -> Error {
    Error::new(domain::PLATFORM, code, message)
}

pub(crate) fn is_seam(descriptor: &ImageDescriptor) -> bool {
    // seam 是 PanoRect 的 MRT：4 通道 8 位、带 alpha。alpha 是**有效性掩码**，不是透明度
    // ——没有它的话降采样与逐列阈值都无从判断哪些像素在重叠带里。
    if descriptor.sample != SampleType::Unorm8
        || descriptor.bits_per_sample != 8
        || !descriptor.has_alpha
    {
        return false;
    }
    descriptor.channels == ChannelOrder::Bgra || descriptor.channels == ChannelOrder::Rgba
}

pub(crate) fn is_model_input(descriptor: &ImageDescriptor) -> bool {
    descriptor.width as usize == AI_FLOW_INPUT_WIDTH
        && descriptor.height as usize == AI_FLOW_INPUT_HEIGHT
        && descriptor.sample == SampleType::Unorm8
        && descriptor.bits_per_sample == 8
        && descriptor.channels == ChannelOrder::Rgba
}

pub(crate) fn is_flow(descriptor: &ImageDescriptor) -> bool {
    descriptor.sample == SampleType::Float32
        && descriptor.channels == ChannelOrder::Rg
        && descriptor.bits_per_sample == 32
        && descriptor.width as usize == AI_FLOW_OUTPUT_WIDTH
        && descriptor.height as usize == AI_FLOW_OUTPUT_HEIGHT
}

pub(crate) fn is_rgba8(descriptor: &ImageDescriptor) -> bool {
    descriptor.sample == SampleType::Unorm8
        && descriptor.bits_per_sample == 8
        && descriptor.channels == ChannelOrder::Rgba
}

/// 布尔字段只接受 0 或 1。
///
/// "非零即真"会让一个写错的字段悄悄开启一个产品默认关着的行为，而那不会报错。
pub(crate) const fn is_boolean(value: u32) -> bool {
    value == 0 || value == 1
}

/// 判定请求是否符合 AI 重叠三个 kernel 的签名。
#[must_use]
pub(crate) fn supports_ai_compute_request(request: &ComputeRequest) -> bool {
    if !request.output.valid() {
        return false;
    }
    if request.kernel == AI_PREPARE_KERNEL {
        // 两张 seam 进、两张模型输入出。
        return request.image_input_count == 2
            && request.buffer_input_count == 0
            && request.output_count == 2
            && request.parameter_bytes == AiPrepareKernelParameters::BYTES
            && is_model_input(&request.output);
    }
    if request.kernel == AI_MOTION_KERNEL {
        // 两张模型输入进、两张 motion 图出。**没有参数字节**：目标尺寸就在输出描述里，
        // 再传一遍就是给同一件事留了两份可以分叉的事实。
        return request.image_input_count == 2
            && request.buffer_input_count == 0
            && request.output_count == 2
            && request.parameter_bytes == 0
            && is_rgba8(&request.output)
            && request.output.width > 0
            && request.output.height > 0;
    }
    if request.kernel == AI_COMPOSE_KERNEL {
        // 两张 seam + 两张 motion + 两张流场 → 一张拼好的 seam。
        return request.image_input_count == 6
            && request.buffer_input_count == 0
            && request.output_count == 1
            && request.parameter_bytes == AiComposeKernelParameters::BYTES
            && is_seam(&request.output);
    }
    false
}

/// 把一张映射出来的面拷成自带存储的图。
///
/// **逐行拷**：映射视图的行跨度未必等于宽度，而 [`ImageBuffer`] 是紧密排列的。
fn copy_from(view: &dyn MappedImageView, descriptor: &ImageDescriptor) -> Result<ImageBuffer> {
    let plane = view.plane(0)?;
    let mut image = ImageBuffer::allocate(*descriptor)?;
    let row_bytes =
        (descriptor.width as usize) * bytes_per_pixel(descriptor.sample, descriptor.channels);
    if plane.data.is_null() || plane.row_stride < row_bytes || plane.height < descriptor.height {
        return Err(platform_error(
            ErrorCode::IncompatibleSurface,
            "映射出的输入平面容不下图像",
        ));
    }
    for row in 0..descriptor.height as usize {
        let start = plane.data.wrapping_add(row * plane.row_stride);
        // SAFETY: 映射视图 `view` 在本函数内一直存活；已核对 `plane.row_stride >= row_bytes`
        // 且 `plane.height >= descriptor.height`，第 `row` 行的 `row_bytes` 字节落在只读映射内。
        let src = unsafe { core::slice::from_raw_parts(start.cast_const(), row_bytes) };
        image.row_mut(row)[..row_bytes].copy_from_slice(src);
    }
    Ok(image)
}

/// 把 `rg/float32` 的面读成流场。行跨度的单位在这两侧不一样：`FlowSpan::row_stride` 以
/// `f32` 计，`MappedPlane::row_stride` 以字节计。混淆会让整个流场错位半行。
fn read_flow(view: &dyn MappedImageView, descriptor: &ImageDescriptor) -> Result<FlowBuffer> {
    let plane = view.plane(0)?;
    let width = descriptor.width as usize;
    let height = descriptor.height as usize;
    let row_stride = width * 2;
    let row_bytes = row_stride * size_of::<f32>();
    if plane.data.is_null() || plane.row_stride < row_bytes || (plane.height as usize) < height {
        return Err(platform_error(
            ErrorCode::IncompatibleSurface,
            "映射出的输入平面容不下流场",
        ));
    }
    let mut flow = FlowBuffer {
        values: vec![0.0; row_stride * height],
        width,
        height,
        row_stride,
    };
    for row in 0..height {
        let start = plane.data.wrapping_add(row * plane.row_stride);
        // SAFETY: 映射视图 `view` 在本函数内一直存活；已核对 `plane.row_stride >= row_bytes`
        // 且 `plane.height >= height`，第 `row` 行的 `row_bytes` 字节落在只读映射内。
        let bytes = unsafe { core::slice::from_raw_parts(start.cast_const(), row_bytes) };
        let dst_row = &mut flow.values[row * row_stride..(row + 1) * row_stride];
        for (dst, chunk) in dst_row.iter_mut().zip(bytes.chunks_exact(4)) {
            let mut word = [0u8; 4];
            word.copy_from_slice(chunk);
            *dst = f32::from_ne_bytes(word);
        }
    }
    Ok(flow)
}

/// 把一张自带存储的图写进写租约并发布。
fn publish_image(
    access: &dyn ResourceAccess,
    lease: WritableLease,
    descriptor: &ImageDescriptor,
    source: &ImageSpan<'_>,
) -> Result<ResourceLease> {
    {
        let view = access.map_output(&lease, descriptor)?;
        let plane = view.plane(0)?;
        let row_bytes =
            (descriptor.width as usize) * bytes_per_pixel(descriptor.sample, descriptor.channels);
        if plane.data.is_null() || plane.row_stride < row_bytes || plane.height < descriptor.height
        {
            return Err(platform_error(
                ErrorCode::IncompatibleSurface,
                "映射出的输出平面容不下图像",
            ));
        }
        for row in 0..descriptor.height as usize {
            let start = plane.data.wrapping_add(row * plane.row_stride);
            // SAFETY: 映射视图 `view` 在本块内一直存活；写租约保证独占可写，第 `row` 行的
            // `row_bytes` 字节落在映射范围内。
            let dst = unsafe { core::slice::from_raw_parts_mut(start, row_bytes) };
            dst.copy_from_slice(&source.row(row)[..row_bytes]);
        }
    }
    lease.publish(immediate_completion())
}

/// AI 重叠 provider 的会话级跨帧可变状态。
#[derive(Debug, Default)]
pub struct AiComputeState {
    /// 逐列与边缘光度补偿会话。
    pub compensation: AiCompensationSession,
    /// AI 光流跨帧时序状态。
    pub temporal: AiTemporalState,
    /// 动态接缝查找器跨帧状态。
    pub seam_finder: DynamicSeamFinder,
    /// 累计成功派发次数。
    pub dispatches: usize,
}

impl AiComputeState {
    /// 以指定 `use_lsc` 与统计口构造初始状态。
    #[must_use]
    pub fn new(use_lsc: bool, statistics: Option<SharedAiCompensationStatistics>) -> Self {
        Self {
            compensation: AiCompensationSession::new(use_lsc, 0, statistics),
            temporal: AiTemporalState::default(),
            seam_finder: DynamicSeamFinder::default(),
            dispatches: 0,
        }
    }

    /// 重置时序滤波、动态接缝、补偿历史以及未消费的补偿表。
    pub fn reset(&mut self, tables: &SharedCompensationTableExchange) {
        self.temporal.reset();
        self.seam_finder.reset_temporal_state();
        self.compensation.reset();
        if let Ok(mut guard) = tables.lock() {
            guard.clear();
        }
    }
}

/// OQ101 AI 重叠三步 kernel 的计算 provider（每会话一个实例）。
pub struct StudioAiCompute {
    access: Arc<dyn ResourceAccess>,
    domain: ResourceDomainId,
    images: Option<Arc<dyn AiImageProcessing>>,
    #[cfg(feature = "gles")]
    gles_compose: Option<Mutex<crate::gles_ai_compose::GlesAiCompose>>,
    #[cfg(feature = "gles")]
    texture_pool: Option<Arc<pano_provider_gles::GlesResourcePool>>,
    tables: SharedCompensationTableExchange,
    state: Mutex<AiComputeState>,
}

impl core::fmt::Debug for StudioAiCompute {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("StudioAiCompute")
            .field("domain", &self.domain)
            .field("has_images", &self.images.is_some())
            .finish_non_exhaustive()
    }
}

impl StudioAiCompute {
    /// 构造一个会话专属的 [`StudioAiCompute`]。
    ///
    /// `use_lsc` 只改边缘补偿求解器的一个开关（参考实现每帧传的 `use_lsc`），在一个片段里
    /// 不变。`statistics` 为空时用主机那一份（MPS）。
    #[must_use]
    pub fn new(
        access: Arc<dyn ResourceAccess>,
        domain: ResourceDomainId,
        use_lsc: bool,
        statistics: Option<SharedAiCompensationStatistics>,
        images: Option<Arc<dyn AiImageProcessing>>,
    ) -> Self {
        Self {
            access,
            domain,
            images,
            #[cfg(feature = "gles")]
            gles_compose: None,
            #[cfg(feature = "gles")]
            texture_pool: None,
            tables: Arc::new(Mutex::new(CompensationTableExchange::default())),
            state: Mutex::new(AiComputeState::new(use_lsc, statistics)),
        }
    }

    /// Enable resident warp, GLES statistics and compensated blend for this session.
    /// The host provider retains its normal path on unsupported renderers.
    #[cfg(feature = "gles")]
    pub fn enable_gles_composition(&mut self, context: &crate::gles_compute::SharedGlesContext) {
        self.gles_compose = crate::gles_ai_compose::GlesAiCompose::new(context)
            .ok()
            .map(Mutex::new);
    }

    /// Enable GPU input and output leases for the compensated seam kernel.
    /// # Errors
    /// Propagates GLES initialization failures.
    #[cfg(feature = "gles")]
    pub fn with_texture_composition(
        mut self,
        context: &crate::gles_compute::SharedGlesContext,
        pool: Arc<pano_provider_gles::GlesResourcePool>,
    ) -> Result<Self> {
        self.gles_compose = Some(Mutex::new(crate::gles_ai_compose::GlesAiCompose::new(
            context,
        )?));
        self.texture_pool = Some(pool);
        self.domain = pano_provider_gles::GLES_DOMAIN;
        Ok(self)
    }

    fn lock_state(&self) -> Result<MutexGuard<'_, AiComputeState>> {
        self.state.lock().map_err(|_| {
            platform_error(ErrorCode::InternalError, "StudioAiCompute 状态互斥量已中毒")
        })
    }

    /// 已成功派发的次数。
    #[must_use]
    pub fn dispatch_count(&self) -> usize {
        self.state.lock().map_or(0, |state| state.dispatches)
    }

    /// 本帧七张表的交接口。**这个实例自己的那一份**——它每会话一个，所以宿主必须从会话自己
    /// 的那个实例上取，交给同一个会话的 `Oq101BindingResources`。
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

    /// seek 或几何变化之后必须调用：时序历史与接缝的帧间约束都属于上一段。
    pub fn reset(&self) {
        if let Ok(mut state) = self.state.lock() {
            state.reset(&self.tables);
            #[cfg(feature = "gles")]
            if let Some(backend) = &self.gles_compose {
                backend
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .reset_history();
            }
        }
    }

    fn submit_prepare(
        &self,
        request: &ComputeRequest,
        images: &[ImageSurface],
        parameters: &[u8],
        outputs: &mut [WritableLease],
    ) -> Result<Vec<ResourceLease>> {
        let _profile = ProfileScope::new("ordinary.prepare");
        let Some(params) = AiPrepareKernelParameters::from_bytes(parameters) else {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "AI 降采样参数字节长度不符",
            ));
        };
        if !is_boolean(params.filter_vertical_alpha_edges) {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "filterVerticalAlphaEdges 只能是 0 或 1",
            ));
        }
        if !is_seam(images[0].descriptor()) || !is_seam(images[1].descriptor()) {
            return Err(platform_error(
                ErrorCode::IncompatibleSurface,
                "AI 降采样的两张输入必须是带 alpha 的 8 位 seam",
            ));
        }

        let upper_view = self.access.map_read(&images[0])?;
        let lower_view = self.access.map_read(&images[1])?;
        let upper = view_as_span(&*upper_view, images[0].descriptor())?;
        let lower = view_as_span(&*lower_view, images[1].descriptor())?;
        let filter_edges = params.filter_vertical_alpha_edges != 0;
        let prepared = if let Some(images_backend) = self.images.as_ref() {
            images_backend.prepare(upper, lower, filter_edges)?
        } else {
            prepare_ai_flow_model_inputs(&upper, &lower, filter_edges)?
        };

        let ordered = [&prepared.first_model, &prepared.second_model];
        let mut published = Vec::with_capacity(outputs.len());
        for (index, output_slot) in outputs.iter_mut().enumerate() {
            let lease = publish_image(
                &*self.access,
                core::mem::take(output_slot),
                &request.output,
                &ordered[index].span(),
            )?;
            published.push(lease);
        }
        let mut state = self.lock_state()?;
        state.dispatches += 1;
        Ok(published)
    }

    fn submit_motion(
        &self,
        request: &ComputeRequest,
        images: &[ImageSurface],
        outputs: &mut [WritableLease],
    ) -> Result<Vec<ResourceLease>> {
        let _profile = ProfileScope::new("ordinary.motion");
        if !is_model_input(images[0].descriptor()) || !is_model_input(images[1].descriptor()) {
            return Err(platform_error(
                ErrorCode::IncompatibleSurface,
                "motion 这一步收的是模型输入，不是 seam",
            ));
        }
        let mut published = Vec::with_capacity(outputs.len());
        let width = request.output.width as usize;
        let height = request.output.height as usize;
        for (index, output_slot) in outputs.iter_mut().enumerate() {
            let view = self.access.map_read(&images[index])?;
            let source = view_as_span(&*view, images[index].descriptor())?;
            let motion = if let Some(images_backend) = self.images.as_ref() {
                images_backend.motion(source, width, height)?
            } else {
                resample_ai_flow_motion(&source, width, height)?
            };
            let lease = publish_image(
                &*self.access,
                core::mem::take(output_slot),
                &request.output,
                &motion.span(),
            )?;
            published.push(lease);
        }
        let mut state = self.lock_state()?;
        state.dispatches += 1;
        Ok(published)
    }

    fn submit_compose(
        &self,
        request: &ComputeRequest,
        images: &[ImageSurface],
        parameters: &[u8],
        outputs: &mut [WritableLease],
    ) -> Result<Vec<ResourceLease>> {
        let _profile = ProfileScope::new("ordinary.compose");
        let Some(params) = AiComposeKernelParameters::from_bytes(parameters) else {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "AI 合成参数字节长度不符",
            ));
        };
        if !is_boolean(params.apply_product_filter)
            || !is_boolean(params.apply_wrap_edge_process)
            || !is_boolean(params.filter_vertical_alpha_edges)
            || !is_boolean(params.use_temporal)
            || !is_boolean(params.column_compensation)
        {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "参数块里的开关只能是 0 或 1",
            ));
        }
        if !is_seam(images[0].descriptor()) || !is_seam(images[1].descriptor()) {
            return Err(platform_error(
                ErrorCode::IncompatibleSurface,
                "AI 合成的两张 seam 输入必须是带 alpha 的 8 位面",
            ));
        }
        if images[0].descriptor() != images[1].descriptor() {
            return Err(platform_error(
                ErrorCode::IncompatibleSurface,
                "两张 seam 输入的描述必须完全一致",
            ));
        }
        if images[0].descriptor() != &request.output {
            return Err(platform_error(
                ErrorCode::IncompatibleSurface,
                "拼好的 seam 与输入 seam 的描述必须一致",
            ));
        }
        if !is_rgba8(images[2].descriptor()) || !is_rgba8(images[3].descriptor()) {
            return Err(platform_error(
                ErrorCode::IncompatibleSurface,
                "两张 motion 图必须是 RGBA8",
            ));
        }
        if images[2].descriptor().width != params.motion_width
            || images[2].descriptor().height != params.motion_height
            || images[2].descriptor() != images[3].descriptor()
        {
            return Err(platform_error(
                ErrorCode::IncompatibleSurface,
                "两张 motion 图必须同尺寸，且与参数块里的产品网格一致",
            ));
        }
        if !is_flow(images[4].descriptor()) || !is_flow(images[5].descriptor()) {
            return Err(platform_error(
                ErrorCode::IncompatibleSurface,
                "两张流场必须是模型网格上的 rg/float32",
            ));
        }
        let expected = ai_flow_computation_size(
            request.output.width as usize,
            request.output.height as usize,
        )?;
        if expected.0 != params.motion_width as usize || expected.1 != params.motion_height as usize
        {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "参数块里的产品网格与 seam 的宽高比推出来的不一致",
            ));
        }

        #[cfg(feature = "gles")]
        if let (Some(pool), Some(backend)) = (&self.texture_pool, &self.gles_compose) {
            let mut state = self.lock_state()?;
            let (ready, frame) = backend
                .lock()
                .map_err(|_| {
                    platform_error(ErrorCode::InternalError, "GLES compose lock poisoned")
                })?
                .submit_textures(pool, images, &outputs[0], &params, &mut state)?;
            if let Some(frame) = frame {
                let mut exchange = self.tables.lock().map_err(|_| {
                    platform_error(
                        ErrorCode::InternalError,
                        "Compensation exchange lock poisoned",
                    )
                })?;
                exchange.publish_resident(frame)?;
            }
            let output = core::mem::take(&mut outputs[0]).publish(ready)?;
            state.dispatches += 1;
            return Ok(vec![output]);
        }

        let upper_view = self.access.map_read(&images[0])?;
        let lower_view = self.access.map_read(&images[1])?;
        // **不拷成自有缓冲**：`compose_ai_flow` 只读它们，而映射在这之后一直活着。
        let upper = view_as_span(&*upper_view, images[0].descriptor())?;
        let lower = view_as_span(&*lower_view, images[1].descriptor())?;

        let mut first_motion = ImageBuffer::default();
        let mut second_motion = ImageBuffer::default();
        if params.use_temporal != 0 {
            let first_view = self.access.map_read(&images[2])?;
            let second_view = self.access.map_read(&images[3])?;
            first_motion = copy_from(&*first_view, images[2].descriptor())?;
            second_motion = copy_from(&*second_view, images[3].descriptor())?;
        }

        let first_flow_view = self.access.map_read(&images[4])?;
        let second_flow_view = self.access.map_read(&images[5])?;
        let first_flow = read_flow(&*first_flow_view, images[4].descriptor())?;
        let second_flow = read_flow(&*second_flow_view, images[5].descriptor())?;

        let model = AiModelOutput {
            first_to_second: first_flow,
            second_to_first: second_flow,
        };

        let flow_options = AiFlowOptions {
            materialize_diagnostic_flows: false,
            apply_product_filter: params.apply_product_filter != 0,
            apply_wrap_edge_process: params.apply_wrap_edge_process != 0,
            filter_vertical_alpha_edges: params.filter_vertical_alpha_edges != 0,
        };

        let mut state = self.lock_state()?;
        let empty_span = ImageSpan {
            data: &[],
            row_stride: 0,
            descriptor: ImageDescriptor::default(),
        };
        let first_motion_span = if params.use_temporal != 0 {
            first_motion.span()
        } else {
            empty_span
        };
        let second_motion_span = if params.use_temporal != 0 {
            second_motion.span()
        } else {
            empty_span
        };

        let flow = {
            let _flow_profile = ProfileScope::new("ordinary.flow_post");
            let temporal = (params.use_temporal != 0).then_some(&mut state.temporal);
            if let Some(backend) = self.images.as_deref()
                && !flow_options.filter_vertical_alpha_edges
            {
                let thresholds = backend.warp_thresholds(&upper, &lower)?;
                compose_ai_flow_with_thresholds(
                    upper.descriptor.width as usize,
                    upper.descriptor.height as usize,
                    &first_motion_span,
                    &second_motion_span,
                    &model,
                    thresholds,
                    flow_options,
                    temporal,
                )?
            } else {
                compose_ai_flow(
                    &upper,
                    &lower,
                    &first_motion_span,
                    &second_motion_span,
                    &model,
                    flow_options,
                    temporal,
                )?
            }
        };

        let (seam, analyzed) =
            self.render_seam(&upper, &lower, flow, flow_options, &params, &mut state)?;
        if params.column_compensation != 0 {
            let Some(comp_frame) = analyzed else {
                return Err(platform_error(
                    ErrorCode::InternalError,
                    "要求逐列补偿，但编排没有交出本帧的分析结果",
                ));
            };
            self.tables
                .lock()
                .map_err(|_| {
                    platform_error(
                        ErrorCode::InternalError,
                        "CompensationTableExchange 互斥量已中毒",
                    )
                })?
                .publish(comp_frame.tables)?;
        }

        let lease = publish_reordered(
            &*self.access,
            core::mem::take(&mut outputs[0]),
            &request.output,
            &seam.span(),
            seam.descriptor.channels != request.output.channels,
        )?;
        state.dispatches += 1;
        Ok(vec![lease])
    }

    fn render_seam(
        &self,
        upper: &ImageSpan<'_>,
        lower: &ImageSpan<'_>,
        flow: AiFlowResult,
        flow_options: AiFlowOptions,
        params: &AiComposeKernelParameters,
        state: &mut AiComputeState,
    ) -> Result<(ImageBuffer, Option<AiCompensationFrame>)> {
        #[cfg(feature = "gles")]
        if params.column_compensation != 0
            && let Some(backend) = &self.gles_compose
        {
            let mut backend = backend.lock().map_err(|_| {
                platform_error(ErrorCode::InternalError, "GLES AI compose lock poisoned")
            })?;
            if backend.supports([upper, lower], &flow) {
                let seam =
                    crate::ai_stitch::find_flow_seam(upper, lower, &flow, &mut state.seam_finder)?;
                let (blended, analyzed) =
                    backend.compose([upper, lower], &flow, &seam, &mut state.compensation)?;
                return Ok((blended, Some(analyzed)));
            }
        }
        // PanoRect produces BGRA. The compensated path can preserve that layout
        // through warp, statistics and blend, including the published output.
        let rgba;
        let (upper, lower) = if upper.descriptor.channels == ChannelOrder::Bgra
            && (params.column_compensation == 0
                || self
                    .images
                    .as_ref()
                    .is_some_and(|backend| !backend.supports_bgra_composition()))
        {
            rgba = [
                reorder_red_blue(upper, ChannelOrder::Rgba)?,
                reorder_red_blue(lower, ChannelOrder::Rgba)?,
            ];
            (rgba[0].span(), rgba[1].span())
        } else {
            (*upper, *lower)
        };

        let AiComputeState {
            compensation,
            temporal,
            seam_finder,
            ..
        } = state;

        let mut stitch_options = AiFlowStitchOptions {
            images: self.images.clone(),
            flow: flow_options,
            seam_inner_ratio: params.seam_inner_ratio,
            temporal_state: if params.use_temporal != 0 {
                Some(temporal)
            } else {
                None
            },
            seam_finder: Some(seam_finder),
            column_compensation: if params.column_compensation != 0 {
                Some(compensation)
            } else {
                None
            },
            ..AiFlowStitchOptions::default()
        };
        let stitched = stitch_ai_flow_seams_with_flow(&upper, &lower, flow, &mut stitch_options)?;
        Ok((stitched.seam, stitched.compensation))
    }
}

impl ComputeProviding for StudioAiCompute {
    fn supports(&self, request: &ComputeRequest) -> bool {
        #[cfg(feature = "gles")]
        if self.texture_pool.is_some() {
            if request.kernel != AI_TEXTURE_COMPOSE_KERNEL {
                return false;
            }
            let mut signature = request.clone();
            signature.kernel = AI_COMPOSE_KERNEL.to_owned();
            return supports_ai_compute_request(&signature)
                && self
                    .gles_compose
                    .as_ref()
                    .and_then(|b| b.lock().ok())
                    .is_some_and(|b| b.supports_texture_geometry(&request.output));
        }
        supports_ai_compute_request(request)
    }

    fn requires_per_session_instance(&self) -> bool {
        true
    }

    fn as_any(&self) -> Option<&dyn core::any::Any> {
        Some(self)
    }

    fn submit(
        &self,
        request: &ComputeRequest,
        images: &[ImageSurface],
        buffers: &[BufferSurface],
        parameters: &[u8],
        outputs: &mut [WritableLease],
    ) -> Result<Vec<ResourceLease>> {
        if !self.supports(request) {
            return Err(platform_error(
                ErrorCode::Unsupported,
                format!("AI 配方 kernel 不支持这次请求：{}", request.kernel),
            ));
        }
        if images.len() != request.image_input_count
            || buffers.len() != request.buffer_input_count
            || parameters.len() != request.parameter_bytes
            || outputs.len() != request.output_count as usize
        {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "提交的输入或输出数量与请求声明不一致",
            ));
        }
        for image in images {
            if !image.valid() || image.domain() != self.domain {
                return Err(platform_error(
                    ErrorCode::IncompatibleSurface,
                    "输入图像无效或不在本 provider 的资源域上",
                ));
            }
        }
        for output in outputs.iter() {
            if !output.valid() || output.descriptor().domain != self.domain {
                return Err(platform_error(
                    ErrorCode::IncompatibleSurface,
                    "输出写租约无效或不在本 provider 的资源域上",
                ));
            }
        }

        if request.kernel == AI_PREPARE_KERNEL {
            return self.submit_prepare(request, images, parameters, outputs);
        }
        if request.kernel == AI_MOTION_KERNEL {
            return self.submit_motion(request, images, outputs);
        }
        self.submit_compose(request, images, parameters, outputs)
    }
}
