// SPDX-License-Identifier: LicenseRef-Proprietary

//! `studio.pano_rect` 与 `studio.cylinder_cpst` 等配方 kernel 的 **Metal 实现**。
//!
//! 它与 [`StudioHostCompute`](crate::host_compute::StudioHostCompute) 实现的是**同一个
//! kernel 契约**——这句话是这个模块存在的全部意义。第一个实现证明协议能跑通；第二个实现、
//! 而且是在另一个资源域上的第二个实现，才证明协议是协议，不是第一个实现的形状。
//!
//! ## 所有输入都必须已经在 Metal 域上
//!
//! 这个 adapter **不做**跨域搬运。两眼、遮罩、网格、输出全都要是 Metal 域的资源；不是的话
//! 如实拒绝。跨域要由 `ResourceInterop` 协商出一条边、由计划插入显式的 Transfer 节点——在
//! kernel 里"顺手上传一下"就等于绕过预算与诊断。
//!
//! 普通 Cylinder 与 CPST Cylinder 使用独立 fragment。普通模式只绑定两眼和 seam 三张纹理；
//! CPST 模式额外绑定七张补偿表，共用网格和命令批处理。
//!
//! ## 顶点位置与索引不随请求传
//!
//! 它们完全由 `mesh_width × mesh_height` 决定（`build_pano_rect_cpu_grid`），所以让它们占两个
//! 缓冲输入位是多余的——**能推导出来的东西不进契约**。adapter 自己按网格尺寸生成并缓存，
//! 尺寸不变就不重新上传。
//!
//! ## 可变状态
//!
//! [`ComputeProviding`] 的方法收 `&self`；资源缓存、挂起的命令批与计数都放在互斥量里。
//! 这个实现本来就是每会话一份（[`ComputeProviding::requires_per_session_instance`]），
//! 提交是串行的，锁只把这件事写成类型。

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use pano_contracts::{
    BufferSurface, ChannelOrder, ComputeProviding, ComputeRequest, ImageDescriptor, ImageSurface,
    ResourceLease, SampleType, TransferFunction, WritableLease, bt709_limited_parameters,
    immediate_completion, ycbcr_parameters,
};
use pano_core::{Error, ErrorCode, Result, Status, domain};
use pano_provider_metal::kernels::cylinder::{
    CylinderCompensationScalars, CylinderOptions, CylinderResources, encode_cylinder_into,
};
use pano_provider_metal::kernels::direct_reframe::{
    DirectReframeResources, DirectReframeUniforms, PanoRectP010Resources,
    encode_direct_reframe_p010_into, encode_direct_reframe_rgba16f_into,
    encode_pano_rect_p010_into, flags as dr_flags, make_pano_rect_p010_uniforms_with_parameters,
};
use pano_provider_metal::kernels::global_rotation::{
    GlobalRotation3, encode_global_rotation_into, prepare_global_rotation,
};
use pano_provider_metal::kernels::p010_convert::{
    P010DecodeTarget, decode_p010_batch_with_parameters, encode_p010_into_with_parameters,
};
use pano_provider_metal::kernels::pano_rect::{
    PanoRectGeometry, PanoRectResources, encode_pano_rect_with_band,
};
use pano_provider_metal::objc_runtime::PIXEL_FORMAT_RGBA8_UNORM;
use pano_provider_metal::resource_cache::{
    STORAGE_MODE_SHARED, TEXTURE_USAGE_SHADER_READ, TextureDescriptor, as_bytes,
};
use pano_provider_metal::{
    METAL_DOMAIN, MetalCommandBatch, MetalContext, MetalObject, MetalResourceCache,
    MetalResourcePool,
};

use crate::compensation_tables::{
    CYLINDER_CPST_FIRST_TABLE_INPUT, CompensationTableSlot, cylinder_cpst_image_index,
};
use crate::direct_reframe::{
    DIRECT_REFRAME_P010_KERNEL, DIRECT_REFRAME_RGBA16F_KERNEL, DirectReframeKernelParameters,
    PANO_RECT_P010_KERNEL, PanoRectP010KernelParameters, reframe_flags,
};
use crate::oq101_graph::PHASE3_CYLINDER_KERNEL;
use crate::host_compute::{
    CYLINDER_CPST_KERNEL, CYLINDER_KERNEL, CylinderCpstKernelParameters, CylinderKernelParameters,
    GLOBAL_ROTATION_KERNEL, GlobalRotationKernelParameters, NV12_ENCODE_KERNEL,
    Nv12EncodeKernelParameters, P010_DECODE_KERNEL, P010_ENCODE_KERNEL,
    P010DecodeKernelParameters, P010EncodeKernelParameters, PANO_RECT_KERNEL,
    PanoRectKernelParameters,
};
use crate::pano_mesh::{PanoMeshTexCoord, build_pano_rect_cpu_grid};

const POSITIONS_SLOT: &str = "studio.pano_rect.positions";
const INDICES_SLOT: &str = "studio.pano_rect.indices";
const MODEL_UV_SLOT: &str = "studio.cylinder.model_uv";

// 表的位置只有 `compensation_tables` 一份说法。这里用它核对，而不是让第 3 到第 9 格的
// 下标在这个文件里再写一遍。
const _: () = assert!(
    CYLINDER_CPST_FIRST_TABLE_INPUT == 3,
    "七张表前面是 slave、master、seam 三张图"
);
const _: () = assert!(
    cylinder_cpst_image_index(CompensationTableSlot::MeanGray) == 6,
    "mean_gray 占第 6 格"
);

fn platform_error(code: ErrorCode, message: impl Into<String>) -> Error {
    Error::new(domain::PLATFORM, code, message)
}

fn is_bgra8(descriptor: &ImageDescriptor) -> bool {
    descriptor.sample == SampleType::Unorm8
        && descriptor.channels == ChannelOrder::Bgra
        && descriptor.bits_per_sample == 8
        && descriptor.has_alpha
}

fn is_rgba16_float(descriptor: &ImageDescriptor) -> bool {
    descriptor.sample == SampleType::Float16
        && descriptor.channels == ChannelOrder::Rgba
        && descriptor.bits_per_sample == 16
}

fn is_fisheye_texture(descriptor: &ImageDescriptor) -> bool {
    is_rgba16_float(descriptor) || descriptor.is_bgr10a2()
}

/// 与 host 实现**逐条相同**的判据：10 bit 的半平面。容器宽度由 `sample` 说，
/// `bits_per_sample` 说的是有效位深。
fn is_p010(descriptor: &ImageDescriptor) -> bool {
    descriptor.sample == SampleType::Unorm16
        && descriptor.channels == ChannelOrder::Yuv420SemiPlanar
        && descriptor.bits_per_sample == 10
}

/// 8 bit 半平面 NV12（Y=`R8Unorm`, `CbCr`=`RG8Unorm`）。
fn is_nv12(descriptor: &ImageDescriptor) -> bool {
    descriptor.sample == SampleType::Unorm8
        && descriptor.channels == ChannelOrder::Yuv420SemiPlanar
        && descriptor.bits_per_sample == 8
}

/// 半平面 4:2:0 YUV（10-bit P010 或 8-bit NV12）。
fn is_semi_planar_yuv(descriptor: &ImageDescriptor) -> bool {
    is_p010(descriptor) || is_nv12(descriptor)
}

/// 与 host 实现**逐条相同**的遮罩判据。两边不一致就等于同一个契约有两种解释。
fn is_mask(descriptor: &ImageDescriptor) -> bool {
    if descriptor.sample != SampleType::Unorm8 || descriptor.bits_per_sample != 8 {
        return false;
    }
    if descriptor.channels != ChannelOrder::Rgba && descriptor.channels != ChannelOrder::Bgra {
        return false;
    }
    // 编码方式必须显式：Unspecified 不能默认成 sRGB。
    descriptor.color.transfer == TransferFunction::SRgb
        || descriptor.color.transfer == TransferFunction::Linear
}

fn decode<T>(parameters: &[u8], decode: impl FnOnce(&[u8]) -> Option<T>) -> Result<T> {
    decode(parameters).ok_or_else(|| {
        platform_error(
            ErrorCode::InvalidArgument,
            "提交的输入或输出数量与请求声明不一致",
        )
    })
}

fn same_batch(a: Option<&Arc<MetalCommandBatch>>, b: Option<&Arc<MetalCommandBatch>>) -> bool {
    match (a, b) {
        (Some(a), Some(b)) => Arc::ptr_eq(a, b),
        (None, None) => true,
        _ => false,
    }
}

/// 网格缓冲的元素跨度与元素数核对。
fn validate_mesh_buffers(buffers: &[BufferSurface], mesh_width: u32, mesh_height: u32) -> Status {
    let points = (mesh_width as usize)
        .checked_mul(mesh_height as usize)
        .ok_or_else(|| platform_error(ErrorCode::InvalidArgument, "网格尺寸溢出"))?;
    for buffer in buffers {
        if buffer.descriptor().element_stride as usize != size_of::<PanoMeshTexCoord>() {
            return Err(platform_error(
                ErrorCode::IncompatibleSurface,
                "网格缓冲的元素跨度与 PanoMeshTexCoord 不符",
            ));
        }
        if buffer.descriptor().element_count() != points {
            return Err(platform_error(
                ErrorCode::IncompatibleSurface,
                "网格缓冲的元素数与网格尺寸不符",
            ));
        }
    }
    Ok(())
}

/// 可变的那一半：资源缓存、挂起的命令批与计数。
struct State {
    pending_batch: Option<Arc<MetalCommandBatch>>,
    cache: MetalResourceCache,
    fused_submissions: usize,
    topology_width: u32,
    topology_height: u32,
    index_count: usize,
    positions_bytes: usize,
    indices_bytes: usize,
    model_uv_width: u32,
    model_uv_height: u32,
    model_uv_bytes: usize,
    dispatches: usize,
    uploads: usize,
    model_uv_uploads: usize,
}

impl State {
    fn ensure_topology(&mut self, mesh_width: u32, mesh_height: u32) -> Status {
        // 尺寸没变就不重传。每帧重传一次 8K 网格的顶点与索引是白付的带宽，而网格拓扑在
        // 整段视频里不变——变的是 UV，那两块由调用方每帧给。
        if mesh_width == self.topology_width
            && mesh_height == self.topology_height
            && self.index_count != 0
        {
            return Ok(());
        }
        let grid = build_pano_rect_cpu_grid(mesh_width as usize, mesh_height as usize)?;
        let positions: Vec<f32> = grid
            .vertices
            .iter()
            .flat_map(|vertex| [vertex.x, vertex.y, vertex.z, vertex.w])
            .collect();
        let positions = as_bytes(&positions);
        let indices = as_bytes(&grid.indices);
        self.positions_bytes = positions.len();
        self.indices_bytes = indices.len();
        self.cache.upload_buffer(POSITIONS_SLOT, positions)?;
        self.cache.upload_buffer(INDICES_SLOT, indices)?;
        self.topology_width = mesh_width;
        self.topology_height = mesh_height;
        self.index_count = grid.indices.len();
        self.uploads += 1;
        Ok(())
    }

    /// 柱面的顶点着色器多要一路 model UV（attribute 3），PanoRect 不要。它同样由
    /// `mesh_width × mesh_height` 决定，所以同样按尺寸缓存。
    fn ensure_model_uv(&mut self, mesh_width: u32, mesh_height: u32) -> Status {
        if mesh_width == self.model_uv_width
            && mesh_height == self.model_uv_height
            && self.model_uv_bytes != 0
        {
            return Ok(());
        }
        // 归一化的网格坐标，逐行。它与顶点位置是**两件事**：柱面的顶点着色器单独插值
        // model position 与 model UV（把 `(position.x + 1) / 2` 换成 UV.x 会改变密网格上的
        // CPST 采样）。
        let mut model_uv = Vec::with_capacity((mesh_width as usize) * (mesh_height as usize) * 2);
        for y in 0..mesh_height {
            for x in 0..mesh_width {
                model_uv.push(if mesh_width > 1 {
                    x as f32 / (mesh_width - 1) as f32
                } else {
                    0.0
                });
                model_uv.push(if mesh_height > 1 {
                    y as f32 / (mesh_height - 1) as f32
                } else {
                    0.0
                });
            }
        }
        let bytes = as_bytes(&model_uv);
        self.model_uv_bytes = bytes.len();
        self.cache.upload_buffer(MODEL_UV_SLOT, bytes)?;
        self.model_uv_width = mesh_width;
        self.model_uv_height = mesh_height;
        self.model_uv_uploads += 1;
        Ok(())
    }
}

/// 配方 kernel 的 Metal 实现。
pub struct StudioMetalCompute {
    context: MetalContext,
    pool: Arc<MetalResourcePool>,
    batch_commands: bool,
    state: Mutex<State>,
}

impl core::fmt::Debug for StudioMetalCompute {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("StudioMetalCompute")
            .field("batch_commands", &self.batch_commands)
            .finish_non_exhaustive()
    }
}

impl StudioMetalCompute {
    /// 建一个实例。
    ///
    /// `context` 必须已经初始化过（PanoRect / Cylinder / P010 的着色器源码），`pool` 是
    /// 产出与接收这些面的 Metal 资源池。`batch_commands` 为真时相邻的 stage 共用一条命令
    /// 链（C++ 的默认值）。
    #[must_use]
    pub fn new(context: MetalContext, pool: Arc<MetalResourcePool>, batch_commands: bool) -> Self {
        let cache = MetalResourceCache::new(&context);
        Self {
            context,
            pool,
            batch_commands,
            state: Mutex::new(State {
                pending_batch: None,
                cache,
                fused_submissions: 0,
                topology_width: 0,
                topology_height: 0,
                index_count: 0,
                positions_bytes: 0,
                indices_bytes: 0,
                model_uv_width: 0,
                model_uv_height: 0,
                model_uv_bytes: 0,
                dispatches: 0,
                uploads: 0,
                model_uv_uploads: 0,
            }),
        }
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// P010 编码并进上一级命令链的次数。
    #[must_use]
    pub fn fused_submission_count(&self) -> usize {
        self.lock().fused_submissions
    }

    /// 成功派发的次数。
    #[must_use]
    pub fn dispatch_count(&self) -> usize {
        self.lock().dispatches
    }

    /// 网格拓扑重新上传了几次。尺寸不变时它不该增长——每帧重传一次 8K 网格的顶点与索引
    /// 是白付的带宽。
    #[must_use]
    pub fn topology_upload_count(&self) -> usize {
        self.lock().uploads
    }

    /// 柱面用的 model UV 重新上传了几次。它与拓扑同理：完全由网格尺寸决定。
    #[must_use]
    pub fn model_uv_upload_count(&self) -> usize {
        self.lock().model_uv_uploads
    }

    fn texture(&self, surface: &ImageSurface) -> Result<MetalObject> {
        self.pool.texture_for(surface.lease().descriptor(), 0)
    }

    /// 发布一张输出：链上推迟时挂上链的完成信号并注记批次，否则立即就绪。
    fn publish_deferred(
        &self,
        output: &mut WritableLease,
        pending: Option<&Arc<MetalCommandBatch>>,
    ) -> Result<ResourceLease> {
        let ready = pending.map_or_else(immediate_completion, |batch| batch.completion());
        let lease = match core::mem::take(output).publish(ready) {
            Ok(lease) => lease,
            Err(error) => {
                if let Some(batch) = pending {
                    let _ = batch.finish();
                }
                return Err(error);
            }
        };
        if let Some(batch) = pending {
            batch.hold(lease.clone());
            self.pool.attach_batch(lease.descriptor(), batch)?;
        }
        Ok(lease)
    }

    fn take_or_create_batch(&self, state: &State) -> Result<Option<Arc<MetalCommandBatch>>> {
        let pending = state.pending_batch.clone();
        if self.batch_commands && pending.is_none() {
            return MetalCommandBatch::create(&self.context, None).map(Some);
        }
        Ok(pending)
    }

    fn submit_global_rotation(
        &self,
        state: &mut State,
        request: &ComputeRequest,
        images: &[ImageSurface],
        parameters: &[u8],
        outputs: &mut [WritableLease],
    ) -> Result<Vec<ResourceLease>> {
        let params = decode(parameters, GlobalRotationKernelParameters::from_bytes)?;
        if params.output_width != request.output.width
            || params.output_height != request.output.height
        {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "全局旋转的参数尺寸与输出描述不一致",
            ));
        }
        let [input] = images else {
            return Err(count_mismatch());
        };
        let [output] = outputs else {
            return Err(count_mismatch());
        };
        if !is_rgba16_float(input.descriptor()) {
            return Err(platform_error(
                ErrorCode::IncompatibleSurface,
                "全局旋转的输入必须是 RGBA16Float",
            ));
        }
        // **管线要先建起来。** 这条着色器是预编译 AIR，不像 PanoRect / Cylinder 那样运行时
        // 从源码串编译——所以有人得把那份 AIR 注册进上下文。幂等，所以每帧叫一次没有代价。
        prepare_global_rotation(&self.context)?;
        // **输入输出都已经是 Metal 纹理。** 走便利入口会让它们从 host 字节再走一遍。
        let source = self.texture(input)?;
        let target = self.pool.texture_for(output.descriptor(), 0)?;
        let rotation = GlobalRotation3 {
            values: params.row_major,
        };
        let pending = self.take_or_create_batch(state)?;
        let input_width = input.descriptor().width as usize;
        let input_height = input.descriptor().height as usize;
        let cache = &mut state.cache;
        let context = &self.context;
        let mut encode = |command: MetalObject| {
            // SAFETY: `target` 是池里的 RGBA16Float 渲染目标、`source` 是池里的可采样纹理，
            // 两者由租约保活（推迟时由命令链持有租约）；`command` 为 nil 或链上尚未提交的
            // 命令缓冲。
            unsafe {
                encode_global_rotation_into(
                    context,
                    cache,
                    target,
                    source,
                    input_width,
                    input_height,
                    &rotation,
                    params.output_width as usize,
                    params.output_height as usize,
                    command,
                )
            }
        };
        let mut deferred = false;
        if let Some(batch) = &pending {
            batch.hold(input.lease().clone());
            deferred = batch.append(&mut encode, false)?;
        }
        if !deferred {
            encode(core::ptr::null_mut())?;
        }
        let chain = if deferred { pending.as_ref() } else { None };
        let lease = self.publish_deferred(output, chain)?;
        if deferred {
            state.pending_batch = pending;
        }
        state.dispatches += 1;
        Ok(vec![lease])
    }

    fn submit_p010_decode(
        &self,
        state: &mut State,
        request: &ComputeRequest,
        images: &[ImageSurface],
        parameters: &[u8],
        outputs: &mut [WritableLease],
    ) -> Result<Vec<ResourceLease>> {
        let params = decode(parameters, P010DecodeKernelParameters::from_bytes)?;
        if params.width != request.output.width
            || params.height != request.output.height
            || params.width % 2 != 0
            || params.height % 2 != 0
        {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "P010 解码参数必须与输出尺寸一致且宽高为偶数",
            ));
        }
        // 两只眼都核对完再派发任何一只。支持 10-bit P010 与 8-bit NV12。
        for image in images {
            let source = image.descriptor();
            if !is_semi_planar_yuv(source)
                || source.width != params.width
                || source.height != params.height
            {
                return Err(platform_error(
                    ErrorCode::IncompatibleSurface,
                    "半平面 YUV 解码输入格式或尺寸不匹配",
                ));
            }
        }
        if images.len() != 2 || outputs.len() != 2 {
            return Err(count_mismatch());
        }
        let ycbcr = ycbcr_parameters(
            images[0].descriptor().color,
            images[0].descriptor().bits_per_sample,
        );
        let mut targets = Vec::with_capacity(2);
        for (image, output) in images.iter().zip(outputs.iter()) {
            let luma = self.pool.texture_for(image.lease().descriptor(), 0)?;
            let chroma = self.pool.texture_for(image.lease().descriptor(), 1)?;
            let rgba = self.pool.texture_for(output.descriptor(), 0)?;
            targets.push(P010DecodeTarget { rgba, luma, chroma });
        }
        let pending = if self.batch_commands {
            let batch =
                MetalCommandBatch::create(&self.context, Some("Metal decode + PanoRect batch"))?;
            for image in images {
                batch.hold(image.lease().clone());
            }
            Some(batch)
        } else {
            None
        };
        let context = &self.context;
        let encode = |command: MetalObject| {
            // SAFETY: 每个目标的三张纹理都来自池（格式由池按描述符分配，已核对 P010/NV12 与
            // RGBA16Float），由租约保活；`command` 为 nil 或新建链上尚未提交的命令缓冲。
            unsafe {
                decode_p010_batch_with_parameters(
                    context,
                    &targets,
                    &ycbcr,
                    params.width as usize,
                    params.height as usize,
                    command,
                )
            }
        };
        match &pending {
            Some(batch) => {
                batch.append(encode, false)?;
            }
            None => encode(core::ptr::null_mut())?,
        }
        let mut published = Vec::with_capacity(outputs.len());
        for output in outputs.iter_mut() {
            let ready = pending
                .as_ref()
                .map_or_else(immediate_completion, |batch| batch.completion());
            let lease = core::mem::take(output).publish(ready)?;
            if let Some(batch) = &pending {
                batch.hold(lease.clone());
                self.pool.attach_batch(lease.descriptor(), batch)?;
            }
            published.push(lease);
        }
        state.pending_batch = pending;
        state.dispatches += 1;
        Ok(published)
    }

    fn submit_p010_encode(
        &self,
        state: &mut State,
        request: &ComputeRequest,
        images: &[ImageSurface],
        parameters: &[u8],
        outputs: &mut [WritableLease],
    ) -> Result<Vec<ResourceLease>> {
        let params = decode(parameters, P010EncodeKernelParameters::from_bytes)?;
        if params.width != request.output.width || params.height != request.output.height {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "P010 编码转换的参数尺寸与输出描述不一致",
            ));
        }
        // Cb/Cr 每 2×2 一对，所以宽高必须都是偶数。奇数不会报错，只会让最后一行或一列的
        // 色度取到越界的那一对。
        if params.width % 2 != 0 || params.height % 2 != 0 {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "P010 的宽高必须都是偶数",
            ));
        }
        let [input] = images else {
            return Err(count_mismatch());
        };
        let [output] = outputs else {
            return Err(count_mismatch());
        };
        let source = input.descriptor();
        if !is_rgba16_float(source) {
            return Err(platform_error(
                ErrorCode::IncompatibleSurface,
                "P010 编码转换的输入必须是 RGBA16Float",
            ));
        }
        if source.width != params.width || source.height != params.height {
            return Err(platform_error(
                ErrorCode::IncompatibleSurface,
                "P010 编码转换的输入尺寸与参数不一致",
            ));
        }
        // **这里不叫 `prepare_p010`**：编码入口自己就会取编码那一条管线，这一步不依赖解码
        // 管线。输出为两张纹理：P010 为 R16Unorm/RG16Unorm，NV12 为 R8Unorm/RG8Unorm。
        let rgba = self.texture(input)?;
        let luma = self.pool.texture_for(output.descriptor(), 0)?;
        let chroma = self.pool.texture_for(output.descriptor(), 1)?;
        let width = params.width as usize;
        let height = params.height as usize;
        let ycbcr = ycbcr_parameters(request.output.color, request.output.bits_per_sample);
        let context = &self.context;
        let encode = |command: MetalObject| {
            // SAFETY: 三张纹理来自池，格式由池按已核对的描述符分配（RGBA16Float 与 P010/NV12
            // 两个平面），由租约保活；`command` 为 nil 或链上尚未提交的命令缓冲。
            unsafe {
                encode_p010_into_with_parameters(
                    context, luma, chroma, rgba, &ycbcr, width, height, command,
                )
            }
        };

        let mut batched = false;
        let incoming = self.pool.batch_for(input.lease().descriptor());
        if let Some(pending) = state.pending_batch.take() {
            if same_batch(Some(&pending), incoming.as_ref()) {
                batched = pending.append(encode, true)?;
                if batched {
                    state.fused_submissions += 1;
                }
            } else {
                state.pending_batch = Some(pending);
            }
        }
        if !batched {
            encode(core::ptr::null_mut())?;
        }
        // 已经提交并等待过，所以发布时给一个立即就绪的 Completion。
        let lease = core::mem::take(output).publish(immediate_completion())?;
        state.dispatches += 1;
        Ok(vec![lease])
    }

    fn submit_pano_rect(
        &self,
        state: &mut State,
        request: &ComputeRequest,
        images: &[ImageSurface],
        buffers: &[BufferSurface],
        parameters: &[u8],
        outputs: &mut [WritableLease],
    ) -> Result<Vec<ResourceLease>> {
        let [master, slave, master_mask, slave_mask] = images else {
            return Err(count_mismatch());
        };
        let [master_uv, slave_uv] = buffers else {
            return Err(count_mismatch());
        };
        if !is_fisheye_texture(master.descriptor()) || !is_fisheye_texture(slave.descriptor()) {
            return Err(platform_error(
                ErrorCode::IncompatibleSurface,
                "PanoRect 的两眼输入必须是 RGBA16Float 或 BGR10A2",
            ));
        }
        if !is_mask(master_mask.descriptor()) || !is_mask(slave_mask.descriptor()) {
            return Err(platform_error(
                ErrorCode::IncompatibleSurface,
                "PanoRect 的两张遮罩必须是 4 通道 8 位，且显式标明 sRGB 或线性编码",
            ));
        }
        let (base, band_height) = if parameters.len() == PanoRectKernelParameters::BAND_BYTES {
            let (base, band) = parameters.split_at(PanoRectKernelParameters::BYTES);
            (
                base,
                Some(decode(band, |b| {
                    Some(f32::from_ne_bytes(b.try_into().ok()?))
                })?),
            )
        } else {
            (parameters, None)
        };
        let params = decode(base, PanoRectKernelParameters::from_bytes)?;
        if params.output_width != request.output.width
            || params.output_height != request.output.height
        {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "参数块里的输出尺寸与请求的输出描述不一致",
            ));
        }
        if params.mesh_width == 0 || params.mesh_height == 0 {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "参数块里的网格尺寸不能为零",
            ));
        }
        validate_mesh_buffers(buffers, params.mesh_width, params.mesh_height)?;

        state.ensure_topology(params.mesh_width, params.mesh_height)?;
        let positions = state.cache.buffer(POSITIONS_SLOT, state.positions_bytes)?;
        let indices = state.cache.buffer(INDICES_SLOT, state.indices_bytes)?;

        // **顺序按 camera 序号**：outputs[0] = lower = master = camera 0，outputs[1] =
        // upper = slave = camera 1。`PanoRectResources` 的字段名是 upper/lower，两处顺序
        // 不同是有意的，所以这一步必须显式写出来。
        let [lower, upper] = &*outputs else {
            return Err(count_mismatch());
        };
        let resources = PanoRectResources {
            positions: positions.buffer,
            indices: indices.buffer,
            index_count: state.index_count,
            master_texture: self.texture(master)?,
            slave_texture: self.texture(slave)?,
            master_mask: self.texture(master_mask)?,
            slave_mask: self.texture(slave_mask)?,
            master_uv: self.pool.buffer_for(master_uv.lease().descriptor())?,
            slave_uv: self.pool.buffer_for(slave_uv.lease().descriptor())?,
            lower: self.pool.texture_for(lower.descriptor(), 0)?,
            upper: self.pool.texture_for(upper.descriptor(), 0)?,
        };

        // 光栅坐标按**全幅**算，只渲染 [first_row, first_row + 输出面高度) 这几行。
        let geometry = PanoRectGeometry {
            output_width: params.output_width as usize,
            output_height: if params.panorama_height != 0 {
                params.panorama_height as usize
            } else {
                params.output_height as usize
            },
            first_row: params.first_row as usize,
            row_count: params.output_height as usize,
        };
        if geometry
            .first_row
            .checked_add(geometry.row_count)
            .is_none_or(|end| end > geometry.output_height)
        {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "PanoRect 的带子越出全幅光栅",
            ));
        }

        let context = &self.context;
        let encode = |command: MetalObject| {
            // SAFETY: 资源都来自池或缓存（类型与着色器绑定一致），在这次调用内由租约与缓存
            // 保活；链上追加时立即提交并等待，所以返回前 GPU 已用完它们。`command` 为 nil
            // 或链上尚未提交的命令缓冲。
            unsafe {
                encode_pano_rect_with_band(context, &resources, &geometry, band_height, command)
            }
        };
        let mut appended = false;
        if let Some(pending) = &state.pending_batch {
            // 返回前做完：遮罩、网格缓冲与输出写租约在这次调用里都活着，失败路径也一样。
            appended = pending.append(encode, true)?;
        }
        if !appended {
            encode(core::ptr::null_mut())?;
        }
        state.pending_batch = None;

        let mut published = Vec::with_capacity(outputs.len());
        for output in outputs.iter_mut() {
            // 渲染已经提交并等待过，所以发布时给一个立即就绪的 Completion。若将来改成不
            // 等待提交，这里必须换成真正的 GPU 完成信号。
            published.push(core::mem::take(output).publish(immediate_completion())?);
        }
        state.dispatches += 1;
        Ok(published)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "与 C++ 的 submitCylinderCpst 逐段对应"
    )]
    fn submit_cylinder(
        &self,
        state: &mut State,
        request: &ComputeRequest,
        images: &[ImageSurface],
        buffers: &[BufferSurface],
        parameters: &[u8],
        outputs: &mut [WritableLease],
    ) -> Result<Vec<ResourceLease>> {
        // 顺序：slave 原图、master 原图、AI seam，然后七张逐列补偿表。
        let cpst = matches!(
            request.kernel.as_str(),
            CYLINDER_CPST_KERNEL | PHASE3_CYLINDER_KERNEL
        );
        let (Some(slave), Some(master), Some(seam)) =
            (images.first(), images.get(1), images.get(2))
        else {
            return Err(count_mismatch());
        };
        let [master_uv, slave_uv] = buffers else {
            return Err(count_mismatch());
        };
        let [output] = outputs else {
            return Err(count_mismatch());
        };
        // **与 PanoRect 相反**——柱面 framebuffer 顶部用 slave/Camera01。
        if !is_fisheye_texture(slave.descriptor()) || !is_fisheye_texture(master.descriptor()) {
            return Err(platform_error(
                ErrorCode::IncompatibleSurface,
                "Cylinder 的两眼原图必须是 RGBA16Float 或 BGR10A2",
            ));
        }
        if !is_bgra8(seam.descriptor()) {
            return Err(platform_error(
                ErrorCode::IncompatibleSurface,
                "Cylinder 的 seam 输入必须是 BGRA8",
            ));
        }
        // 七张表：一行高的 float32。四通道的三个分量装 Y/Cr/Cb，两通道的装 master/slave
        // 两路——与 host 那边逐条相同的判据。
        if cpst {
            const WIDE: [bool; 7] = [true, true, false, false, true, true, false];
            let tables = images.get(3..10).ok_or_else(count_mismatch)?;
            for (table, wide) in tables.iter().zip(WIDE) {
                let descriptor = table.descriptor();
                if descriptor.height != 1
                    || descriptor.width == 0
                    || descriptor.sample != SampleType::Float32
                    || descriptor.bits_per_sample != 32
                {
                    return Err(platform_error(
                        ErrorCode::IncompatibleSurface,
                        "逐列补偿表必须是一行高的 float32",
                    ));
                }
                let expected = if wide {
                    ChannelOrder::Rgba
                } else {
                    ChannelOrder::Rg
                };
                if descriptor.channels != expected {
                    return Err(platform_error(
                        ErrorCode::IncompatibleSurface,
                        "逐列补偿表的通道数与它承载的分量数不符",
                    ));
                }
            }
        }

        let params = if cpst {
            decode(parameters, CylinderCpstKernelParameters::from_bytes)?
        } else {
            let plain = decode(parameters, CylinderKernelParameters::from_bytes)?;
            if plain.effect_texture_height < 0 {
                return Err(platform_error(
                    ErrorCode::InvalidArgument,
                    "Cylinder effect texture height must not be negative",
                ));
            }
            CylinderCpstKernelParameters {
                output_width: plain.output_width,
                output_height: plain.output_height,
                mesh_width: plain.mesh_width,
                mesh_height: plain.mesh_height,
                stitch_width: plain.stitch_width,
                texture_scale: 1.0,
                ..CylinderCpstKernelParameters::default()
            }
        };
        if params.output_width != request.output.width
            || params.output_height != request.output.height
        {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "参数块里的输出尺寸与请求的输出描述不一致",
            ));
        }
        if params.mesh_width == 0 || params.mesh_height == 0 {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "参数块里的网格尺寸不能为零",
            ));
        }
        // **因子表的宽度必须等于 seam 的宽度。** 着色器把因子的列索引直接当 seam 的列索引
        // 用；错位不报错，只会让接缝处颜色整体偏移。
        if cpst
            && images
                .get(3)
                .is_none_or(|factor| factor.descriptor().width != seam.descriptor().width)
        {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "CPST 因子表的宽度必须等于 seam 宽度",
            ));
        }
        if cpst && params.cpst_source_height <= 0 {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "CPST 的源图高度必须为正",
            ));
        }
        validate_mesh_buffers(buffers, params.mesh_width, params.mesh_height)?;

        state.ensure_topology(params.mesh_width, params.mesh_height)?;
        state.ensure_model_uv(params.mesh_width, params.mesh_height)?;
        let positions = state.cache.buffer(POSITIONS_SLOT, state.positions_bytes)?;
        let indices = state.cache.buffer(INDICES_SLOT, state.indices_bytes)?;
        let model_uv = state.cache.buffer(MODEL_UV_SLOT, state.model_uv_bytes)?;

        // **这七张表本来就是 Metal 纹理。** 这正是 `CylinderResources` 存在的理由：走便利
        // 入口会让它们从 host 字节再上传一遍。
        let mut resources = CylinderResources {
            positions: positions.buffer,
            indices: indices.buffer,
            model_uv: model_uv.buffer,
            index_count: state.index_count,
            ..CylinderResources::default()
        };
        let used = if cpst { 10 } else { 3 };
        let mut handles = [core::ptr::null_mut(); 10];
        for (handle, image) in handles.iter_mut().zip(images.iter().take(used)) {
            *handle = self.texture(image)?;
        }
        let [
            slave_texture,
            master_texture,
            seam_texture,
            factor00,
            factor01,
            alpha,
            mean_gray,
            edge_factor00,
            edge_factor01,
            edge_alpha,
        ] = handles;
        resources.slave_texture = slave_texture;
        resources.master_texture = master_texture;
        resources.seam_texture = seam_texture;
        resources.factor00 = factor00;
        resources.factor01 = factor01;
        resources.alpha = alpha;
        resources.mean_gray = mean_gray;
        resources.edge_factor00 = edge_factor00;
        resources.edge_factor01 = edge_factor01;
        resources.edge_alpha = edge_alpha;
        resources.master_uv = self.pool.buffer_for(master_uv.lease().descriptor())?;
        resources.slave_uv = self.pool.buffer_for(slave_uv.lease().descriptor())?;
        resources.target = self.pool.texture_for(output.descriptor(), 0)?;

        let options = CylinderOptions {
            apply_compensation: cpst,
            stitch_width: params.stitch_width,
            texture_scale: params.texture_scale,
            source_height: params.cpst_source_height as f32,
        };
        let scalars = CylinderCompensationScalars {
            phase3: request.kernel == PHASE3_CYLINDER_KERNEL,
            ext_alpha_height: params.ext_alpha_height,
            edge_ext_alpha_height: params.edge_ext_alpha_height,
        };

        let pending = self.take_or_create_batch(state)?;
        let index_count = state.index_count;
        let context = &self.context;
        let encode = |command: MetalObject| {
            // SAFETY: 资源都来自池或缓存（类型与着色器绑定一致）；推迟时命令链持有全部输入
            // 租约，缓存的网格缓冲随本对象存活；`index_count` 来自同一份索引缓冲；`command`
            // 为 nil 或链上尚未提交的命令缓冲。
            unsafe {
                encode_cylinder_into(
                    context,
                    &resources,
                    &options,
                    &scalars,
                    params.output_width as usize,
                    params.output_height as usize,
                    index_count,
                    command,
                )
            }
        };
        let mut deferred = false;
        if let Some(batch) = &pending {
            for image in images {
                batch.hold(image.lease().clone());
            }
            for buffer in buffers {
                batch.hold(buffer.lease().clone());
            }
            deferred = batch.append(encode, false)?;
        }
        if !deferred {
            encode(core::ptr::null_mut())?;
        }
        let chain = if deferred { pending.as_ref() } else { None };
        let lease = self.publish_deferred(output, chain)?;
        if deferred {
            state.pending_batch = pending;
        }
        state.dispatches += 1;
        Ok(vec![lease])
    }

    fn dummy_texture(state: &mut State) -> Result<MetalObject> {
        state.cache.texture(
            "studio.direct_reframe.dummy_1x1",
            &TextureDescriptor {
                width: 1,
                height: 1,
                pixel_format: PIXEL_FORMAT_RGBA8_UNORM,
                usage: TEXTURE_USAGE_SHADER_READ,
                storage_mode: STORAGE_MODE_SHARED,
            },
        )
    }

    fn submit_pano_rect_p010(
        &self,
        state: &mut State,
        request: &ComputeRequest,
        images: &[ImageSurface],
        buffers: &[BufferSurface],
        parameters: &[u8],
        outputs: &mut [WritableLease],
    ) -> Result<Vec<ResourceLease>> {
        let [master, slave, master_mask, slave_mask] = images else {
            return Err(count_mismatch());
        };
        let [master_uv, slave_uv] = buffers else {
            return Err(count_mismatch());
        };
        let [lower, upper] = &*outputs else {
            return Err(count_mismatch());
        };
        if !is_semi_planar_yuv(master.descriptor()) || !is_semi_planar_yuv(slave.descriptor()) {
            return Err(platform_error(
                ErrorCode::IncompatibleSurface,
                "PanoRect P010 的两眼输入必须是原生 P010 或 NV12",
            ));
        }
        if !is_mask(master_mask.descriptor()) || !is_mask(slave_mask.descriptor()) {
            return Err(platform_error(
                ErrorCode::IncompatibleSurface,
                "PanoRect P010 的两张遮罩必须是 4 通道 8 位，且显式标明 sRGB 或线性编码",
            ));
        }
        let params = decode(parameters, PanoRectP010KernelParameters::from_bytes)?;
        if params.output_width != request.output.width
            || params.output_height != request.output.height
            || params.mesh_width < 2
            || params.mesh_height < 2
        {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "PanoRect P010 参数尺寸与请求描述不符",
            ));
        }
        validate_mesh_buffers(buffers, params.mesh_width, params.mesh_height)?;
        let panorama_height = if params.panorama_height != 0 {
            params.panorama_height
        } else {
            params.output_height
        };
        let col_begin = params.col_begin.min(params.output_width);
        let col_end = if params.col_end == 0 {
            params.output_width
        } else {
            params.col_end.min(params.output_width)
        };
        let ycbcr = ycbcr_parameters(
            master.descriptor().color,
            master.descriptor().bits_per_sample,
        );
        let uniforms = make_pano_rect_p010_uniforms_with_parameters(
            params.output_width,
            params.output_height,
            panorama_height,
            params.first_row,
            params.mesh_width,
            params.mesh_height,
            col_begin,
            col_end,
            ycbcr,
        );
        let resources = PanoRectP010Resources {
            master_y: self.pool.texture_for(master.lease().descriptor(), 0)?,
            master_cbcr: self.pool.texture_for(master.lease().descriptor(), 1)?,
            slave_y: self.pool.texture_for(slave.lease().descriptor(), 0)?,
            slave_cbcr: self.pool.texture_for(slave.lease().descriptor(), 1)?,
            master_mask: self.texture(master_mask)?,
            slave_mask: self.texture(slave_mask)?,
            out_lower: self.pool.texture_for(lower.descriptor(), 0)?,
            out_upper: self.pool.texture_for(upper.descriptor(), 0)?,
            master_mesh: self.pool.buffer_for(master_uv.lease().descriptor())?,
            slave_mesh: self.pool.buffer_for(slave_uv.lease().descriptor())?,
        };
        let context = &self.context;
        // SAFETY: 所有纹理与网格缓冲均来自 Metal 池，调用期间由输入租约保活，立即提交并等待。
        unsafe {
            encode_pano_rect_p010_into(context, &resources, &uniforms, core::ptr::null_mut())
        }?;
        let mut published = Vec::with_capacity(outputs.len());
        for output in outputs.iter_mut() {
            published.push(core::mem::take(output).publish(immediate_completion())?);
        }
        state.dispatches += 1;
        Ok(published)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "DirectReframe 单 Pass 同时支持 P010/RGBA16F 双眼、单目跳过与 CPST 绑定"
    )]
    fn submit_direct_reframe(
        &self,
        state: &mut State,
        request: &ComputeRequest,
        images: &[ImageSurface],
        buffers: &[BufferSurface],
        parameters: &[u8],
        outputs: &mut [WritableLease],
    ) -> Result<Vec<ResourceLease>> {
        let p010_output = request.kernel == DIRECT_REFRAME_P010_KERNEL;
        let (Some(slave), Some(master), Some(seam)) =
            (images.first(), images.get(1), images.get(2))
        else {
            return Err(count_mismatch());
        };
        let [master_uv, slave_uv] = buffers else {
            return Err(count_mismatch());
        };
        let [output] = outputs else {
            return Err(count_mismatch());
        };
        let params = decode(parameters, DirectReframeKernelParameters::from_bytes)?;
        if params.output_width != request.output.width
            || params.output_height != request.output.height
            || params.mesh_width < 2
            || params.mesh_height < 2
        {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "DirectReframe 参数尺寸与请求输出描述不符",
            ));
        }
        if !slave.valid() && !master.valid() {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "DirectReframe 至少需要一路有效鱼眼输入",
            ));
        }
        validate_mesh_buffers(buffers, params.mesh_width, params.mesh_height)?;
        let dummy = Self::dummy_texture(state)?;

        let mut p010_eyes = (params.flags & reframe_flags::P010_EYES) != 0;
        let mut shader_flags = if params.flags & reframe_flags::PHASE3_COLOR != 0 {
            dr_flags::PHASE3_COLOR
        } else {
            0
        };
        let mut eye_ycbcr = *bt709_limited_parameters();

        let mut resolve_eye =
            |surface: &ImageSurface, bit: u32| -> Result<(MetalObject, MetalObject)> {
                if !surface.valid() {
                    return Ok((dummy, dummy));
                }
                shader_flags |= bit;
                let desc = surface.descriptor();
                if is_semi_planar_yuv(desc) {
                    p010_eyes = true;
                    eye_ycbcr = ycbcr_parameters(desc.color, desc.bits_per_sample);
                    Ok((
                        self.pool.texture_for(surface.lease().descriptor(), 0)?,
                        self.pool.texture_for(surface.lease().descriptor(), 1)?,
                    ))
                } else if is_rgba16_float(desc) {
                    Ok((
                        self.pool.texture_for(surface.lease().descriptor(), 0)?,
                        dummy,
                    ))
                } else {
                    Err(platform_error(
                        ErrorCode::IncompatibleSurface,
                        "DirectReframe 鱼眼输入必须是原生 P010/NV12 或 RGBA16Float",
                    ))
                }
            };

        let (slave_plane0, slave_plane1) = resolve_eye(slave, dr_flags::HAS_SLAVE)?;
        let (master_plane0, master_plane1) = resolve_eye(master, dr_flags::HAS_MASTER)?;
        if p010_eyes {
            shader_flags |= dr_flags::P010_EYES;
        }

        let seam_texture = if (params.flags & reframe_flags::HAS_SEAM) != 0 && seam.valid() {
            if !is_bgra8(seam.descriptor()) {
                return Err(platform_error(
                    ErrorCode::IncompatibleSurface,
                    "DirectReframe 的 seam 输入必须是 BGRA8",
                ));
            }
            shader_flags |= dr_flags::HAS_SEAM;
            self.texture(seam)?
        } else {
            dummy
        };

        let mut cpst_weight = params.cpst_weight;
        let mut table_handles = [dummy; 7];
        if images.len() == 10 && cpst_weight > 0.0 {
            let all_valid = images[3..10].iter().all(ImageSurface::valid);
            if all_valid {
                for (dst, src) in table_handles.iter_mut().zip(&images[3..10]) {
                    *dst = self.texture(src)?;
                }
            } else {
                cpst_weight = 0.0;
            }
        } else {
            cpst_weight = 0.0;
        }

        let output_plane0 = self.pool.texture_for(output.descriptor(), 0)?;
        let output_plane1 = if p010_output {
            self.pool.texture_for(output.descriptor(), 1)?
        } else {
            core::ptr::null_mut()
        };

        let resources = DirectReframeResources {
            slave_plane0,
            slave_plane1,
            master_plane0,
            master_plane1,
            seam_texture,
            factor00: table_handles[0],
            factor01: table_handles[1],
            alpha: table_handles[2],
            edge_factor00: table_handles[4],
            edge_factor01: table_handles[5],
            edge_alpha: table_handles[6],
            output_plane0,
            output_plane1,
            master_mesh: self.pool.buffer_for(master_uv.lease().descriptor())?,
            slave_mesh: self.pool.buffer_for(slave_uv.lease().descriptor())?,
        };

        let aspect = params.output_width as f32 / params.output_height as f32;
        let half_fov = params.fov_deg.to_radians() * 0.5;
        let proj = pano_contracts::ReframeProjection::from_u32(params.projection)
            .unwrap_or(pano_contracts::ReframeProjection::Perspective);
        let ez = pano_contracts::ReframeCamera {
            fov_deg: params.fov_deg,
            projection: proj,
            eyez: params.eyez,
            ..pano_contracts::ReframeCamera::default()
        }
        .effective_eyez_for_aspect(aspect);
        let scale_y = if ez <= 1e-6 {
            half_fov.tan()
        } else {
            let (sh, ch) = half_fov.sin_cos();
            sh / (ch + ez).max(1e-5)
        };
        let scale_x = scale_y * aspect;
        let stereo_scale = (half_fov * 0.5).tan();
        let m = params.m_reframe;

        let encode_ycbcr = if p010_output {
            ycbcr_parameters(request.output.color, request.output.bits_per_sample)
        } else {
            *bt709_limited_parameters()
        };
        let uniforms = DirectReframeUniforms {
            m_row0: [m[0], m[1], m[2], scale_x],
            m_row1: [m[3], m[4], m[5], scale_y],
            m_row2: [m[6], m[7], m[8], aspect],
            dims_proj: [
                params.output_width,
                params.output_height,
                params.projection,
                shader_flags,
            ],
            mesh_dims: [params.mesh_width, params.mesh_height, 0, 0],
            stitch_params: [
                params.stitch_width,
                params.texture_scale,
                params.ext_alpha_ratio,
                params.edge_ext_alpha_ratio,
            ],
            blend_params: [cpst_weight, half_fov, stereo_scale, ez],
            bt709: eye_ycbcr,
            encode_ycbcr,
        };

        let context = &self.context;
        let encode = |command: MetalObject| {
            if p010_output {
                // SAFETY: 资源来自池或缓存且类型匹配，在完成前保活。
                unsafe { encode_direct_reframe_p010_into(context, &resources, &uniforms, command) }
            } else {
                // SAFETY: 同上。
                unsafe {
                    encode_direct_reframe_rgba16f_into(context, &resources, &uniforms, command)
                }
            }
        };

        let mut batched = false;
        if let Some(pending) = state.pending_batch.take() {
            for image in images.iter().filter(|img| img.valid()) {
                pending.hold(image.lease().clone());
            }
            for buffer in buffers {
                pending.hold(buffer.lease().clone());
            }
            batched = pending.append(encode, true)?;
            if batched {
                state.fused_submissions += 1;
            }
        }
        if !batched {
            encode(core::ptr::null_mut())?;
        }
        let lease = core::mem::take(output).publish(immediate_completion())?;
        state.dispatches += 1;
        Ok(vec![lease])
    }
}

fn count_mismatch() -> Error {
    platform_error(
        ErrorCode::InvalidArgument,
        "提交的输入或输出数量与请求声明不一致",
    )
}

impl Drop for StudioMetalCompute {
    fn drop(&mut self) {
        if let Some(batch) = self.lock().pending_batch.take() {
            let _ = batch.finish();
        }
    }
}

impl ComputeProviding for StudioMetalCompute {
    /// **与 host 实现逐条相同的判据。** 两边对同一个 kernel 名给出不同的 `supports()`，
    /// 就等于同一个契约有两种解释。
    fn supports(&self, request: &ComputeRequest) -> bool {
        if !request.output.valid() {
            return false;
        }
        let shape = |images: usize, buffers: usize, outputs: u32, bytes: usize| {
            request.image_input_count == images
                && request.buffer_input_count == buffers
                && request.output_count == outputs
                && request.parameter_bytes == bytes
        };
        match request.kernel.as_str() {
            PANO_RECT_KERNEL => {
                (shape(4, 2, 2, PanoRectKernelParameters::BYTES)
                    || shape(4, 2, 2, PanoRectKernelParameters::BAND_BYTES))
                    && is_bgra8(&request.output)
            }
            PANO_RECT_P010_KERNEL => {
                shape(4, 2, 2, PanoRectP010KernelParameters::BYTES) && is_bgra8(&request.output)
            }
            CYLINDER_KERNEL => {
                shape(3, 2, 1, CylinderKernelParameters::BYTES) && is_rgba16_float(&request.output)
            }
            CYLINDER_CPST_KERNEL | PHASE3_CYLINDER_KERNEL => {
                shape(10, 2, 1, CylinderCpstKernelParameters::BYTES)
                    && is_rgba16_float(&request.output)
            }
            DIRECT_REFRAME_P010_KERNEL => {
                (shape(3, 2, 1, DirectReframeKernelParameters::BYTES)
                    || shape(10, 2, 1, DirectReframeKernelParameters::BYTES))
                    && is_semi_planar_yuv(&request.output)
            }
            DIRECT_REFRAME_RGBA16F_KERNEL => {
                (shape(3, 2, 1, DirectReframeKernelParameters::BYTES)
                    || shape(10, 2, 1, DirectReframeKernelParameters::BYTES))
                    && is_rgba16_float(&request.output)
            }
            GLOBAL_ROTATION_KERNEL => {
                shape(1, 0, 1, GlobalRotationKernelParameters::BYTES)
                    && is_rgba16_float(&request.output)
            }
            P010_DECODE_KERNEL => {
                shape(2, 0, 2, P010DecodeKernelParameters::BYTES)
                    && is_rgba16_float(&request.output)
            }
            // P010 与 NV12 编码转换共用参数化 Metal compute kernel（按 `storage.z` 区分 10-bit 与 8-bit）。
            P010_ENCODE_KERNEL => {
                shape(1, 0, 1, P010EncodeKernelParameters::BYTES) && is_p010(&request.output)
            }
            NV12_ENCODE_KERNEL => {
                shape(1, 0, 1, Nv12EncodeKernelParameters::BYTES) && is_nv12(&request.output)
            }
            _ => false,
        }
    }

    fn requires_per_session_instance(&self) -> bool {
        true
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
                format!("Metal 配方 kernel 不支持这次请求：{}", request.kernel),
            ));
        }
        if images.len() != request.image_input_count
            || buffers.len() != request.buffer_input_count
            || parameters.len() != request.parameter_bytes
            || outputs.len() != request.output_count as usize
        {
            return Err(count_mismatch());
        }
        let kernel = request.kernel.as_str();
        let allow_optional_images =
            kernel == DIRECT_REFRAME_P010_KERNEL || kernel == DIRECT_REFRAME_RGBA16F_KERNEL;
        // 所有有效资源都必须已经在 Metal 域上。这个 adapter 不做跨域搬运。
        if images.iter().any(|image| {
            if allow_optional_images && !image.valid() {
                false
            } else {
                !image.valid() || image.domain() != METAL_DOMAIN
            }
        }) {
            return Err(platform_error(
                ErrorCode::IncompatibleSurface,
                "输入图像无效或不在 Metal 资源域上",
            ));
        }
        if buffers
            .iter()
            .any(|buffer| !buffer.valid() || buffer.domain() != METAL_DOMAIN)
        {
            return Err(platform_error(
                ErrorCode::IncompatibleSurface,
                "输入缓冲无效或不在 Metal 资源域上",
            ));
        }
        if outputs
            .iter()
            .any(|output| !output.valid() || output.descriptor().domain != METAL_DOMAIN)
        {
            return Err(platform_error(
                ErrorCode::IncompatibleSurface,
                "输出写租约无效或不在 Metal 资源域上",
            ));
        }

        let batch_of = |index: usize| {
            images
                .get(index)
                .filter(|image| image.valid())
                .and_then(|image| self.pool.batch_for(image.lease().descriptor()))
        };
        let mut incoming = None;
        if self.batch_commands {
            match kernel {
                PANO_RECT_KERNEL => {
                    incoming = batch_of(0);
                    if !same_batch(incoming.as_ref(), batch_of(1).as_ref()) {
                        incoming = None;
                    }
                }
                PHASE3_CYLINDER_KERNEL
                | CYLINDER_CPST_KERNEL
                | CYLINDER_KERNEL
                | DIRECT_REFRAME_P010_KERNEL
                | DIRECT_REFRAME_RGBA16F_KERNEL => incoming = batch_of(2),
                GLOBAL_ROTATION_KERNEL | P010_ENCODE_KERNEL | NV12_ENCODE_KERNEL => {
                    incoming = batch_of(0);
                }
                _ => {}
            }
        }
        let mut state = self.lock();
        if let Some(pending) = state.pending_batch.take() {
            if !same_batch(Some(&pending), incoming.as_ref()) {
                pending.finish()?;
            }
        }
        state.pending_batch.clone_from(&incoming);
        for image in images {
            if !image.valid() {
                continue;
            }
            if let Some(incoming) = &incoming {
                if self
                    .pool
                    .batch_for(image.lease().descriptor())
                    .is_some_and(|batch| Arc::ptr_eq(&batch, incoming))
                {
                    continue;
                }
            }
            image.ready().wait()?;
        }
        for buffer in buffers {
            buffer.ready().wait()?;
        }

        let state = &mut *state;
        match kernel {
            PHASE3_CYLINDER_KERNEL | CYLINDER_CPST_KERNEL | CYLINDER_KERNEL => {
                self.submit_cylinder(state, request, images, buffers, parameters, outputs)
            }
            DIRECT_REFRAME_P010_KERNEL | DIRECT_REFRAME_RGBA16F_KERNEL => {
                self.submit_direct_reframe(state, request, images, buffers, parameters, outputs)
            }
            PANO_RECT_P010_KERNEL => {
                self.submit_pano_rect_p010(state, request, images, buffers, parameters, outputs)
            }
            GLOBAL_ROTATION_KERNEL => {
                self.submit_global_rotation(state, request, images, parameters, outputs)
            }
            P010_ENCODE_KERNEL | NV12_ENCODE_KERNEL => {
                self.submit_p010_encode(state, request, images, parameters, outputs)
            }
            P010_DECODE_KERNEL => {
                self.submit_p010_decode(state, request, images, parameters, outputs)
            }
            _ => self.submit_pano_rect(state, request, images, buffers, parameters, outputs),
        }
    }
}
