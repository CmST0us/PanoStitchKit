// SPDX-License-Identifier: LicenseRef-Proprietary

//! AI 路径图像工作的 Metal 后端：模型输入准备、运动图、按光流 warp、补偿融合与常驻纹理
//! 的导入导出。
//!
//! 原生纹理与共享缓冲留在 GPU 上，只有缩小后的遮罩、逐列边界与模型网格回到 CPU。
//!
//! ## 数值
//!
//! C++ 源文件带 `#pragma clang fp contract(off)`：host 侧的浮点运算（采样步长、阈值的
//! 整数截断）按 C++ 的顺序与类型逐字写出。着色器原文在 `shaders/metal_ai_images.metal`。
//!
//! ## 句柄与借出的视图
//!
//! [`MetalAiImages`] 是可复制的共享句柄（C++ 的 `shared_ptr<MetalAiImages>`）。warp 与导入
//! 的结果以 [`AiWarpedViews`] 借出 GPU 共享缓冲；借出期间同一类操作被拒绝（`NotReady`），
//! 释放持有者之后才允许复用 scratch。
//!
//! ## 原生纹理参数
//!
//! 收 `MetalObject` 纹理或缓冲的入口都是 `unsafe fn`：这些对象会被直接编码进命令缓冲，
//! 调用方必须保证它们是与本后端同一设备上、类型与用途相符的存活对象。

use core::ffi::c_void;
use core::ptr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use pano_contracts::{ChannelOrder, ImageDescriptor, Rect, SampleType};
use pano_core::{Error, ErrorCode, Result, Status, domain};
use pano_provider_host::{
    AiCompensation, CompensationDevice, ImageBuffer, ImageSpan, WarpedMaskBoundaries,
};
use pano_provider_metal::{
    AutoreleasePool, MappedBuffer, MetalCommandBatch, MetalContext, MetalObject,
    MetalResourceCache, borrow_shared_buffer,
};

use crate::ai_flow::{AiFlowResult, AiPreparedModelInputs, warp_ai_result_aligned_pair};
use crate::ai_images::{AiImageProcessing, AiWarpedStorage, AiWarpedViews, owned_ai_warped_views};
use crate::metal_compensation::{MetalCompensation, dispatch_params, run_command};
use crate::optical_flow::FlowWarpedPair;

/// AI 图像库的 MSL。
const SOURCE: &str = include_str!("../shaders/metal_ai_images.metal");

/// 着色器的常量块。布局与 MSL 的 `struct P` 逐字段一致。
#[derive(Clone, Copy, Debug)]
#[repr(C)]
struct Params {
    w: u32,
    h: u32,
    sw: u32,
    sh: u32,
    red: u32,
    eye: u32,
    edges: u32,
    fw: u32,
    fh: u32,
    sx: f32,
    sy: f32,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            w: 0,
            h: 0,
            sw: 0,
            sh: 0,
            red: 0,
            eye: 0,
            edges: 0,
            fw: 0,
            fh: 0,
            sx: 1.0,
            sy: 1.0,
        }
    }
}

fn platform_error(code: ErrorCode, message: impl Into<String>) -> Error {
    Error::new(domain::PLATFORM, code, message)
}

fn invalid(message: impl Into<String>) -> Error {
    platform_error(ErrorCode::InvalidArgument, message)
}

fn null_buffer() -> MappedBuffer {
    MappedBuffer {
        buffer: ptr::null_mut(),
        contents: ptr::null_mut(),
    }
}

fn valid(a: &ImageSpan<'_>) -> Status {
    a.validate()?;
    let d = &a.descriptor;
    if d.sample != SampleType::Unorm8
        || d.bits_per_sample != 8
        || !d.has_alpha
        || (d.channels != ChannelOrder::Rgba && d.channels != ChannelOrder::Bgra)
        || d.width > 16384
        || d.height > 16384
    {
        return Err(invalid("Invalid ordinary Metal image"));
    }
    Ok(())
}

/// 编码一次 compute：派发尺寸取常量块的 `w`×`h`。
fn dispatch(
    context: &MetalContext,
    command: MetalObject,
    name: &str,
    params: &Params,
    buffers: &[MetalObject],
    textures: &[MetalObject],
) -> Status {
    dispatch_params(
        context,
        command,
        name,
        params,
        params.w as usize,
        params.h as usize,
        buffers,
        textures,
    )
}

/// 从 shared 缓冲读出 `count` 个元素。
///
/// # Safety
///
/// `contents` 指向至少 `count` 个已初始化、按 `T` 对齐的元素，且写它们的 GPU 工作已经
/// 完成。
unsafe fn read_buffer<T: Copy>(contents: *const c_void, count: usize) -> Vec<T> {
    // SAFETY: 调用方保证范围、对齐与完成。
    let values = unsafe { core::slice::from_raw_parts(contents.cast::<T>(), count) };
    values.to_vec()
}

/// 借出一段 shared 缓冲作为图像视图。
///
/// # Safety
///
/// `data` 指向至少 `row_stride * descriptor.height` 个字节，在返回的视图存活期间有效、
/// 不被 CPU 改写。
unsafe fn lend_span<'a>(
    data: *const u8,
    row_stride: usize,
    descriptor: ImageDescriptor,
) -> ImageSpan<'a> {
    // SAFETY: 调用方保证范围与有效期。
    let data =
        unsafe { core::slice::from_raw_parts(data, row_stride * descriptor.height as usize) };
    ImageSpan {
        data,
        row_stride,
        descriptor,
    }
}

/// 读出 shared 缓冲里的紧密排列图像。调用方保证写它的命令已经完成。
fn read(buffer: &MappedBuffer, descriptor: ImageDescriptor) -> Result<ImageBuffer> {
    let mut result = ImageBuffer::allocate(descriptor)?;
    let bytes = descriptor.width as usize * descriptor.height as usize * 4;
    // SAFETY: 缓冲至少 `bytes` 字节（按这张图的尺寸分配），命令已完成。
    let pixels: Vec<u8> = unsafe { read_buffer(buffer.contents, bytes) };
    result
        .pixels
        .get_mut(..bytes)
        .ok_or_else(|| platform_error(ErrorCode::OutOfBounds, "读回的图像尺寸不符"))?
        .copy_from_slice(&pixels);
    Ok(result)
}

/// 互斥量保护的那一部分状态。
///
/// # Invariants
///
/// 每个 [`MappedBuffer`] 为空，或是 `cache` 持有的存活缓冲；`resident_addresses` 只用于
/// 比较，不被解引用。
struct Locked {
    cache: MetalResourceCache,
    resident_addresses: [*const c_void; 4],
    imported_buffers: [MappedBuffer; 2],
}

// SAFETY: 缓冲指针都指向 `cache` 持有的 Metal 共享缓冲；它们只在互斥锁内被访问。
unsafe impl Send for Locked {}

struct InspectionBuffers {
    bounds: MappedBuffer,
    masks: [MappedBuffer; 2],
}

impl Locked {
    /// 把一张图送上 GPU：复用导入的常驻缓冲、零拷贝借用页对齐的 host 内存，否则拷进
    /// 槽位缓冲。调用方必须持有自动释放池，并让 `a` 活到命令完成。
    fn upload(&mut self, shared: &Shared, name: &str, a: &ImageSpan<'_>) -> Result<MappedBuffer> {
        let width = a.descriptor.width as usize;
        let height = a.descriptor.height as usize;
        let address = a.data.as_ptr().cast::<c_void>();
        // 复用真正的那块资源，而不是再建一个 no-copy 别名：Metal 要在同一个命令缓冲里
        // 跟踪导入的写与之后的读。
        if shared.imported_views_live.load(Ordering::Acquire) && a.row_stride == width * 4 {
            for buffer in &self.imported_buffers {
                if buffer.contents.cast_const() == address {
                    return Ok(*buffer);
                }
            }
        }
        if a.row_stride == width * 4 {
            // SAFETY: 设备存活；`a` 经过校验，覆盖 `row_stride * height` 字节；调用方持有
            // 自动释放池并让 `a` 活到命令完成。
            let borrowed = unsafe {
                borrow_shared_buffer(shared.context.device(), address, a.row_stride * height)
            };
            if !borrowed.is_null() {
                return Ok(MappedBuffer {
                    buffer: borrowed,
                    contents: address.cast_mut(),
                });
            }
        }
        if shared.require_shared_inputs && self.resident_addresses.contains(&address) {
            return Err(platform_error(
                ErrorCode::Unsupported,
                "Resident ordinary buffers cannot fall back to CPU copies",
            ));
        }
        let buffer = self.cache.buffer(name, width * height * 4)?;
        for y in 0..height {
            let row = a
                .row(y)
                .get(..width * 4)
                .ok_or_else(|| platform_error(ErrorCode::OutOfBounds, "输入图像的行越界"))?;
            // SAFETY: 缓冲至少 `width * height * 4` 字节，偏移在范围内。
            let target = unsafe { buffer.contents.cast::<u8>().add(y * width * 4) };
            // SAFETY: 目标处至少还有 `width * 4` 个可写字节；槽位缓冲此刻没有在途的 GPU
            // 工作；源是独立的 host 切片。
            unsafe { ptr::copy_nonoverlapping(row.as_ptr(), target, width * 4) };
        }
        Ok(buffer)
    }

    #[expect(clippy::too_many_arguments, reason = "与 C++ 的 resample 逐参数对应")]
    fn resample(
        &mut self,
        context: &MetalContext,
        command: MetalObject,
        kernel: &str,
        slot: &str,
        input: MappedBuffer,
        sw: u32,
        sh: u32,
        w: u32,
        height: u32,
    ) -> Result<MappedBuffer> {
        let out = self.cache.buffer(slot, w as usize * height as usize * 4)?;
        let p = Params {
            w,
            h: height,
            sw,
            sh,
            sx: sw as f32 / w as f32,
            sy: sh as f32 / height as f32,
            ..Params::default()
        };
        dispatch(
            context,
            command,
            kernel,
            &p,
            &[input.buffer, out.buffer],
            &[],
        )?;
        Ok(out)
    }

    fn encode_inspection(
        &mut self,
        shared: &Shared,
        a: &ImageSpan<'_>,
        b: &ImageSpan<'_>,
        w: usize,
        height: usize,
        command: MetalObject,
    ) -> Result<InspectionBuffers> {
        valid(a)?;
        valid(b)?;
        let aw = a.descriptor.width as usize;
        let ah = a.descriptor.height as usize;
        if a.descriptor.width != b.descriptor.width
            || a.descriptor.height != b.descriptor.height
            || aw < 8
            || w < 8
            || height < 8
            || w > 16384
            || height > 16384
            || (aw == w * 2 && ah == height * 2)
        {
            return Err(invalid("Unsupported inspection geometry"));
        }
        let x = self.upload(shared, "inspect.a", a)?;
        let y = self.upload(shared, "inspect.b", b)?;
        let bounds = self.cache.buffer("inspect.bounds", aw * 8)?;
        let context = &shared.context;
        let mut p = Params {
            w: a.descriptor.width,
            h: 1,
            sh: a.descriptor.height,
            edges: 128,
            ..Params::default()
        };
        dispatch(
            context,
            command,
            "columnBounds",
            &p,
            &[x.buffer, y.buffer, bounds.buffer],
            &[],
        )?;
        // 同一份常量块继续用：`edges` 与 `sh` 原样带进遮罩核，与 C++ 一致。
        p.w = w as u32;
        p.h = height as u32;
        p.sw = a.descriptor.width;
        p.sx = (f64::from(p.sw) / w as f64) as f32;
        p.sy = (f64::from(p.sh) / height as f64) as f32;
        let sources = [x, y];
        let mut masks = [null_buffer(); 2];
        for eye in 0..2 {
            let out = self
                .cache
                .buffer(&format!("inspect.mask{eye}"), w * height)?;
            masks[eye] = out;
            dispatch(
                context,
                command,
                "validityMask",
                &p,
                &[sources[eye].buffer, out.buffer],
                &[],
            )?;
        }
        Ok(InspectionBuffers { bounds, masks })
    }
}

/// 读出逐列边界与两张遮罩。调用方保证写它们的命令已经完成。
fn read_inspection(
    buffers: &InspectionBuffers,
    width: usize,
    w: usize,
    height: usize,
) -> NativeSeamInspection {
    // SAFETY: 边界缓冲至少 `2 * width` 个 i32，命令已完成。
    let rows: Vec<i32> = unsafe { read_buffer(buffers.bounds.contents, 2 * width) };
    let mut result = NativeSeamInspection::default();
    for x in 0..width {
        result.bounds.first_image_last_valid_row.push(rows[2 * x]);
        result
            .bounds
            .second_image_first_valid_row
            .push(rows[2 * x + 1]);
    }
    for eye in 0..2 {
        // SAFETY: 遮罩缓冲至少 `w * height` 字节，命令已完成。
        result.masks[eye] = unsafe { read_buffer(buffers.masks[eye].contents, w * height) };
    }
    result
}

fn read_bounds(buffer: &MappedBuffer, width: usize) -> WarpedMaskBoundaries {
    // SAFETY: 边界缓冲至少 `2 * width` 个 i32，写它的命令已经完成（调用方保证）。
    let rows: Vec<i32> = unsafe { read_buffer(buffer.contents, 2 * width) };
    let mut result = WarpedMaskBoundaries::default();
    for x in 0..width {
        result.first_image_last_valid_row.push(rows[2 * x]);
        result.second_image_first_valid_row.push(rows[2 * x + 1]);
    }
    result
}

/// 一个 [`MetalAiImages`] 句柄背后的共享状态。
struct Shared {
    context: MetalContext,
    compensation: MetalCompensation,
    locked: Mutex<Locked>,
    require_shared_inputs: bool,
    warped_views_live: AtomicBool,
    imported_views_live: AtomicBool,
}

/// 借出的一对常驻图像。释放时撤销对应的"视图仍存活"标记。
///
/// # Invariants
///
/// 两个指针指向 `shared` 的缓存持有的共享缓冲，至少 `width * height * 4` 字节；本值存活
/// 期间对应的标记为真，产生这对缓冲的操作被拒绝，它们不会被改写或重建。
struct LentPair {
    shared: Arc<Shared>,
    data: [*const u8; 2],
    descriptors: [ImageDescriptor; 2],
    imported: bool,
}

// SAFETY: 指针指向的缓冲在本值存活期间不被 CPU 改写、不被重建（见类型不变量）；
// `Shared` 本身是 Send + Sync。
unsafe impl Send for LentPair {}
// SAFETY: 同上，所有访问都是只读的。
unsafe impl Sync for LentPair {}

impl LentPair {
    fn view(&self, eye: usize) -> ImageSpan<'_> {
        let descriptor = self.descriptors[eye];
        // SAFETY: 按类型不变量，指针覆盖 `width * 4 * height` 字节，在 `self` 存活期间有效。
        unsafe { lend_span(self.data[eye], descriptor.width as usize * 4, descriptor) }
    }
}

impl AiWarpedStorage for LentPair {
    fn upper(&self) -> ImageSpan<'_> {
        self.view(0)
    }

    fn lower(&self) -> ImageSpan<'_> {
        self.view(1)
    }
}

impl Drop for LentPair {
    fn drop(&mut self) {
        let flag = if self.imported {
            &self.shared.imported_views_live
        } else {
            &self.shared.warped_views_live
        };
        flag.store(false, Ordering::Release);
    }
}

/// 一次检查的结果：逐列边界与产品网格上的两张有效性遮罩。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct NativeSeamInspection {
    /// 逐列有效行边界。
    pub bounds: WarpedMaskBoundaries,
    /// 两张遮罩（产品网格宽 × 高，每像素一字节）。
    pub masks: [Vec<u8>; 2],
}

/// 一次原生准备的结果：导入的两张 seam 与它们的检查结果。
#[derive(Clone, Debug)]
pub struct NativePreparation {
    /// 导入的两张 seam（常驻缓冲，RGBA）。持有者释放之前不能再导入。
    pub views: AiWarpedViews,
    /// 检查结果。
    pub inspection: NativeSeamInspection,
}

/// 一次原生 warp 的结果：两张 warp 后的视图与它们的逐列边界。
#[derive(Clone, Debug)]
pub struct NativeWarp {
    /// warp 后的两张视图（常驻缓冲）。持有者释放之前不能再 warp。
    pub views: AiWarpedViews,
    /// warp 结果上的逐列边界（阈值 253）。
    pub bounds: WarpedMaskBoundaries,
}

/// warp 之后的消费者：拿到命令批（warp 已追加、未提交）、两张 warp 结果的视图与它们的
/// Metal 缓冲。它追加自己的统计工作，并在读结果之前等待完成。视图与缓冲在这次同步调用期间
/// 有效；批完成之前视图里的像素尚未写好，只能取地址与描述。
pub type WarpedConsumer<'a> = dyn FnMut(&Arc<MetalCommandBatch>, ImageSpan<'_>, ImageSpan<'_>, [MetalObject; 2]) -> Status
    + 'a;

/// AI 图像工作的 Metal 后端。可复制的共享句柄，见模块文档。
#[derive(Clone)]
pub struct MetalAiImages {
    shared: Arc<Shared>,
}

impl core::fmt::Debug for MetalAiImages {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("MetalAiImages")
            .field("require_shared_inputs", &self.shared.require_shared_inputs)
            .finish_non_exhaustive()
    }
}

/// 常驻（每会话一份）的后端：输入不能退回 CPU 拷贝，warp 不能退回 host 参考实现。
///
/// # Errors
///
/// Metal 不可用或着色器编译失败时返回错误。
pub fn make_resident_metal_ai_images() -> Result<Arc<MetalAiImages>> {
    Ok(Arc::new(MetalAiImages::create(true)?))
}

/// 共享的后端，作为 [`AiImageProcessing`] 交出。
///
/// # Errors
///
/// Metal 不可用或着色器编译失败时返回错误。
pub fn make_metal_ai_images() -> Result<Arc<dyn AiImageProcessing>> {
    Ok(Arc::new(MetalAiImages::create(false)?))
}

impl MetalAiImages {
    fn create(strict: bool) -> Result<Self> {
        let context = MetalContext::new();
        context.initialize(SOURCE, false)?;
        let cache = MetalResourceCache::new(&context);
        let compensation = MetalCompensation::create(strict, true)?;
        // INVARIANT: 所有缓冲句柄都为空。
        let locked = Locked {
            cache,
            resident_addresses: [ptr::null(); 4],
            imported_buffers: [null_buffer(); 2],
        };
        Ok(Self {
            shared: Arc::new(Shared {
                context,
                compensation,
                locked: Mutex::new(locked),
                require_shared_inputs: strict,
                warped_views_live: AtomicBool::new(false),
                imported_views_live: AtomicBool::new(false),
            }),
        })
    }

    fn lock(&self) -> Result<MutexGuard<'_, Locked>> {
        self.shared.locked.lock().map_err(|_| {
            platform_error(ErrorCode::InternalError, "Metal AI 图像后端的互斥量已中毒")
        })
    }

    /// 编码两张纹理的导入。调用方持有锁并拥有尚未提交的命令缓冲；这里不读 CPU 像素。
    ///
    /// # Safety
    ///
    /// `first`、`second` 是与本后端同一设备上可读的存活 `id<MTLTexture>`，`command` 是存活、
    /// 尚未提交的命令缓冲。
    unsafe fn import_textures_locked(
        &self,
        locked: &mut Locked,
        first: MetalObject,
        second: MetalObject,
        mut d: ImageDescriptor,
        command: MetalObject,
    ) -> Result<AiWarpedViews> {
        if first.is_null()
            || second.is_null()
            || d.width == 0
            || d.height == 0
            || d.width > 16384
            || d.height > 16384
            || d.sample != SampleType::Unorm8
            || d.bits_per_sample != 8
            || !d.has_alpha
            || (d.channels != ChannelOrder::Rgba && d.channels != ChannelOrder::Bgra)
        {
            return Err(invalid("Invalid native ordinary textures"));
        }
        if self.shared.imported_views_live.load(Ordering::Acquire) {
            return Err(platform_error(
                ErrorCode::NotReady,
                "Native ordinary inputs still in use",
            ));
        }
        let textures = [first, second];
        let mut out = [null_buffer(); 2];
        let p = Params {
            w: d.width,
            h: d.height,
            ..Params::default()
        };
        let bytes = d.width as usize * d.height as usize * 4;
        for eye in 0..2 {
            let b = locked.cache.buffer(&format!("native.input{eye}"), bytes)?;
            out[eye] = b;
            locked.imported_buffers[eye] = b;
            locked.resident_addresses[eye] = b.contents.cast_const();
            dispatch(
                &self.shared.context,
                command,
                "importTexture",
                &p,
                &[b.buffer],
                &[textures[eye]],
            )?;
        }
        d.channels = ChannelOrder::Rgba;
        // INVARIANT: 两块是缓存的槽位缓冲；标记置位之后导入被拒绝，直到持有者释放。
        let owner = Arc::new(LentPair {
            shared: Arc::clone(&self.shared),
            data: [
                out[0].contents.cast_const().cast(),
                out[1].contents.cast_const().cast(),
            ],
            descriptors: [d, d],
            imported: true,
        });
        self.shared
            .imported_views_live
            .store(true, Ordering::Release);
        Ok(AiWarpedViews::new(owner))
    }

    /// 把两张原生纹理导入为常驻缓冲（一次命令，同步完成）。
    ///
    /// # Errors
    ///
    /// 描述非法、上一对导入仍在用或 GPU 执行失败时返回错误。
    ///
    /// # Safety
    ///
    /// `first`、`second` 是与本后端同一设备上可读的存活 `id<MTLTexture>`，尺寸与 `d` 相符。
    pub unsafe fn import_textures(
        &self,
        first: MetalObject,
        second: MetalObject,
        d: ImageDescriptor,
    ) -> Result<AiWarpedViews> {
        let mut locked = self.lock()?;
        let _pool = AutoreleasePool::new();
        let mut views = None;
        run_command(&self.shared.context, "ordinary native import", |command| {
            // SAFETY: 纹理由调用方保证；`command` 是刚取得、尚未提交的命令缓冲。
            views = Some(unsafe {
                self.import_textures_locked(&mut locked, first, second, d, command)
            }?);
            Ok(())
        })?;
        views.ok_or_else(|| platform_error(ErrorCode::InternalError, "导入没有编码"))
    }

    /// 检查两张 seam：逐列边界（阈值 128）与产品网格上的两张有效性遮罩。
    ///
    /// # Errors
    ///
    /// 输入或网格非法、GPU 执行失败时返回错误。
    pub fn inspect(
        &self,
        a: &ImageSpan<'_>,
        b: &ImageSpan<'_>,
        w: usize,
        height: usize,
    ) -> Result<NativeSeamInspection> {
        let mut locked = self.lock()?;
        let _pool = AutoreleasePool::new();
        let mut buffers = None;
        run_command(
            &self.shared.context,
            "ordinary inspection batch",
            |command| {
                buffers = Some(locked.encode_inspection(&self.shared, a, b, w, height, command)?);
                Ok(())
            },
        )?;
        let buffers =
            buffers.ok_or_else(|| platform_error(ErrorCode::InternalError, "检查没有编码"))?;
        Ok(read_inspection(
            &buffers,
            a.descriptor.width as usize,
            w,
            height,
        ))
    }

    /// 一个命令里完成：导入两张原生纹理、准备模型输入（写进 `targets`）、检查 seam。
    ///
    /// 返回的视图保活常驻存储，直到合成那一步释放它们。
    ///
    /// # Errors
    ///
    /// 缺目标、描述非法、上一对导入仍在用或 GPU 执行失败时返回错误。
    ///
    /// # Safety
    ///
    /// `first`、`second` 是与本后端同一设备上可读的存活 `id<MTLTexture>`，尺寸与 `d` 相符；
    /// `targets` 是可写的 960×96 RGBA8 存活纹理。
    #[expect(
        clippy::too_many_arguments,
        reason = "与 C++ 的 prepareNative 逐参数对应"
    )]
    pub unsafe fn prepare_native(
        &self,
        first: MetalObject,
        second: MetalObject,
        d: ImageDescriptor,
        edges: bool,
        targets: [MetalObject; 2],
        motion_width: usize,
        motion_height: usize,
    ) -> Result<NativePreparation> {
        if targets[0].is_null() || targets[1].is_null() {
            return Err(invalid("Missing model targets"));
        }
        let mut locked = self.lock()?;
        let _pool = AutoreleasePool::new();
        let mut produced = None;
        run_command(
            &self.shared.context,
            "ordinary preprocessing batch",
            |command| {
                // SAFETY: 纹理由调用方保证；`command` 是刚取得、尚未提交的命令缓冲。
                let views =
                    unsafe { self.import_textures_locked(&mut locked, first, second, d, command) }?;
                let (upper, lower) = (views.upper(), views.lower());
                // SAFETY: 目标纹理由调用方保证；`command` 同上。
                unsafe {
                    self.prepare_impl(
                        &mut locked,
                        &upper,
                        &lower,
                        edges,
                        Some(targets),
                        Some(command),
                    )
                }?;
                let buffers = locked.encode_inspection(
                    &self.shared,
                    &upper,
                    &lower,
                    motion_width,
                    motion_height,
                    command,
                )?;
                produced = Some((views.clone(), buffers));
                Ok(())
            },
        )?;
        let (views, buffers) =
            produced.ok_or_else(|| platform_error(ErrorCode::InternalError, "原生准备没有编码"))?;
        let inspection = read_inspection(&buffers, d.width as usize, motion_width, motion_height);
        Ok(NativePreparation { views, inspection })
    }

    /// 两只眼的运动图，一个命令写进 `targets`。
    ///
    /// # Errors
    ///
    /// 缺缓冲或目标、输入非法、GPU 执行失败时返回错误。
    ///
    /// # Safety
    ///
    /// `targets` 是可写的 `width`×`height` RGBA8 存活纹理；`input_buffers` 是存活的
    /// `id<MTLBuffer>`，内容分别就是 `inputs` 的像素（紧密排列），在本次调用期间有效。
    pub unsafe fn motion_textures(
        &self,
        inputs: [ImageSpan<'_>; 2],
        width: usize,
        height: usize,
        targets: [MetalObject; 2],
        input_buffers: [MetalObject; 2],
    ) -> Status {
        for eye in 0..2 {
            if targets[eye].is_null() || input_buffers[eye].is_null() {
                return Err(invalid("Missing native motion buffers"));
            }
        }
        let mut locked = self.lock()?;
        let _pool = AutoreleasePool::new();
        run_command(
            &self.shared.context,
            "ordinary motion pair batch",
            |command| {
                for eye in 0..2 {
                    // SAFETY: 目标与输入缓冲由调用方保证；`command` 是尚未提交的命令缓冲。
                    unsafe {
                        self.motion_impl(
                            &mut locked,
                            &inputs[eye],
                            width,
                            height,
                            Some(targets[eye]),
                            Some(input_buffers[eye]),
                            Some(command),
                        )
                    }?;
                }
                Ok(())
            },
        )
    }

    /// 两张图的逐列有效行边界：alpha 字节 / 255 小于 `threshold` 视为无效。
    ///
    /// # Errors
    ///
    /// 输入或阈值非法、GPU 执行失败时返回错误。
    pub fn bounds(
        &self,
        a: &ImageSpan<'_>,
        b: &ImageSpan<'_>,
        threshold: f32,
    ) -> Result<WarpedMaskBoundaries> {
        valid(a)?;
        valid(b)?;
        if a.descriptor.width != b.descriptor.width
            || a.descriptor.height != b.descriptor.height
            || !threshold.is_finite()
            || threshold < 0.0
            || threshold > 1.0
        {
            return Err(invalid("Invalid native bounds"));
        }
        let mut locked = self.lock()?;
        let _pool = AutoreleasePool::new();
        let x = locked.upload(&self.shared, "bounds.a", a)?;
        let y = locked.upload(&self.shared, "bounds.b", b)?;
        let width = a.descriptor.width as usize;
        let out = locked.cache.buffer("native.bounds", width * 8)?;
        let mut p = Params {
            w: a.descriptor.width,
            h: 1,
            sh: a.descriptor.height,
            ..Params::default()
        };
        // 整数截断点与 CPU 上 `byte / 255 < threshold` 完全一致。
        while p.edges < 256 && p.edges as f32 / 255.0 < threshold {
            p.edges += 1;
        }
        let context = &self.shared.context;
        run_command(context, "ordinary native bounds", |command| {
            dispatch(
                context,
                command,
                "columnBounds",
                &p,
                &[x.buffer, y.buffer, out.buffer],
                &[],
            )
        })?;
        Ok(read_bounds(&out, width))
    }

    /// 产品网格上的有效性遮罩（每像素一字节）。
    ///
    /// # Errors
    ///
    /// 输入非法、网格是 Carotene 的二分之一几何或 GPU 执行失败时返回错误。
    pub fn mask(&self, a: &ImageSpan<'_>, w: usize, height: usize) -> Result<Vec<u8>> {
        valid(a)?;
        let aw = a.descriptor.width as usize;
        let ah = a.descriptor.height as usize;
        if aw < 8
            || w < 8
            || height < 8
            || w > 16384
            || height > 16384
            || (aw == w * 2 && ah == height * 2)
        {
            return Err(platform_error(
                ErrorCode::Unsupported,
                "Native mask requires Carotene geometry",
            ));
        }
        let mut locked = self.lock()?;
        let _pool = AutoreleasePool::new();
        let input = locked.upload(&self.shared, "mask.input", a)?;
        let out = locked.cache.buffer("native.mask", w * height)?;
        let p = Params {
            w: w as u32,
            h: height as u32,
            sw: a.descriptor.width,
            sh: a.descriptor.height,
            sx: (f64::from(a.descriptor.width) / w as f64) as f32,
            sy: (f64::from(a.descriptor.height) / height as f64) as f32,
            ..Params::default()
        };
        let context = &self.shared.context;
        run_command(context, "ordinary native mask", |command| {
            dispatch(
                context,
                command,
                "validityMask",
                &p,
                &[input.buffer, out.buffer],
                &[],
            )
        })?;
        // SAFETY: 遮罩缓冲至少 `w * height` 字节，命令已完成。
        Ok(unsafe { read_buffer(out.contents, w * height) })
    }

    /// 把一张 RGBA 图写进纹理。
    ///
    /// # Errors
    ///
    /// 输入非法、不是 RGBA、缺纹理或 GPU 执行失败时返回错误。
    ///
    /// # Safety
    ///
    /// `texture` 为 nil 或与本后端同一设备上、与 `a` 同尺寸的可写 RGBA8 存活纹理。
    pub unsafe fn write_texture(&self, a: &ImageSpan<'_>, texture: MetalObject) -> Status {
        valid(a)?;
        if texture.is_null() || a.descriptor.channels != ChannelOrder::Rgba {
            return Err(invalid("Native output requires RGBA pixels and a texture"));
        }
        let mut locked = self.lock()?;
        let _pool = AutoreleasePool::new();
        let input = locked.upload(&self.shared, "native.write", a)?;
        let p = Params {
            w: a.descriptor.width,
            h: a.descriptor.height,
            ..Params::default()
        };
        let context = &self.shared.context;
        run_command(context, "ordinary native export", |command| {
            dispatch(
                context,
                command,
                "exportTexture",
                &p,
                &[input.buffer],
                &[texture],
            )
        })
    }

    /// 读回一张小纹理（模型网格大小以内的 RGBA8 或 rg/float32）。
    ///
    /// # Errors
    ///
    /// 纹理为空、尺寸超过模型网格、格式不符或 GPU 执行失败时返回错误。
    ///
    /// # Safety
    ///
    /// `texture` 为 nil 或与本后端同一设备上、尺寸与格式与 `d` 相符的可读存活纹理。
    pub unsafe fn read_small_texture(
        &self,
        texture: MetalObject,
        d: ImageDescriptor,
    ) -> Result<ImageBuffer> {
        let flow = d.sample == SampleType::Float32 && d.channels == ChannelOrder::Rg;
        if texture.is_null()
            || d.width == 0
            || d.height == 0
            || d.width as usize * d.height as usize > 960 * 96
            || (!flow && (d.sample != SampleType::Unorm8 || d.channels != ChannelOrder::Rgba))
        {
            return Err(invalid("Only small model grids may be read back"));
        }
        let mut locked = self.lock()?;
        let _pool = AutoreleasePool::new();
        let bytes = d.width as usize * d.height as usize * if flow { 8 } else { 4 };
        let out = locked.cache.buffer("native.small", bytes)?;
        let p = Params {
            w: d.width,
            h: d.height,
            ..Params::default()
        };
        let context = &self.shared.context;
        run_command(context, "ordinary small grid readback", |command| {
            dispatch(
                context,
                command,
                if flow {
                    "readFlowTexture"
                } else {
                    "importTexture"
                },
                &p,
                &[out.buffer],
                &[texture],
            )
        })?;
        let mut result = ImageBuffer::allocate(d)?;
        let length = result.pixels.len();
        // SAFETY: 缓冲至少 `bytes` 字节，等于这张紧密排列图的像素字节数；命令已完成。
        let pixels: Vec<u8> = unsafe { read_buffer(out.contents, length) };
        result.pixels.copy_from_slice(&pixels);
        Ok(result)
    }

    /// 补偿融合并导出到纹理，编码进一个新的命令批（未提交）。批持有本后端。
    ///
    /// # Errors
    ///
    /// 输入不是 RGBA、缺纹理、参数不合 GPU 路径或编码失败时返回错误。
    ///
    /// # Safety
    ///
    /// `texture` 为 nil 或与本后端同一设备上、与输入同尺寸的可写 RGBA8 存活纹理；`a`、`b`
    /// 的存储必须活到返回的批完成（例如把它们的持有者交给批的 `hold_owner`）。
    #[expect(
        clippy::too_many_arguments,
        reason = "与 C++ 的 blendTextureBatch 逐参数对应"
    )]
    pub unsafe fn blend_texture_batch(
        &self,
        a: &ImageSpan<'_>,
        b: &ImageSpan<'_>,
        bounds: &WarpedMaskBoundaries,
        seam: &[i32],
        gains: &AiCompensation,
        device: CompensationDevice,
        texture: MetalObject,
    ) -> Result<Arc<MetalCommandBatch>> {
        let batch = MetalCommandBatch::create(&self.shared.context, None)?;
        batch.hold_owner(self.shared.clone());
        batch.append(
            |command| {
                // SAFETY: 纹理与输入存储由调用方保证；`command` 是批持有、尚未提交的命令
                // 缓冲，本后端由批保活。
                unsafe {
                    self.blend_texture_impl(
                        a,
                        b,
                        bounds,
                        seam,
                        gains,
                        device,
                        texture,
                        Some(command),
                    )
                }
            },
            false,
        )?;
        Ok(batch)
    }

    /// 补偿融合并导出到纹理（提交并等待）。
    ///
    /// # Errors
    ///
    /// 同 [`MetalAiImages::blend_texture_batch`]；以及 GPU 执行失败。
    ///
    /// # Safety
    ///
    /// `texture` 为 nil 或与本后端同一设备上、与输入同尺寸的可写 RGBA8 存活纹理。
    #[expect(
        clippy::too_many_arguments,
        reason = "与 C++ 的 blendTexture 逐参数对应"
    )]
    pub unsafe fn blend_texture(
        &self,
        a: &ImageSpan<'_>,
        b: &ImageSpan<'_>,
        bounds: &WarpedMaskBoundaries,
        seam: &[i32],
        gains: &AiCompensation,
        device: CompensationDevice,
        texture: MetalObject,
    ) -> Status {
        // SAFETY: 纹理由调用方保证；不给外部命令缓冲。
        unsafe { self.blend_texture_impl(a, b, bounds, seam, gains, device, texture, None) }
    }

    /// # Safety
    ///
    /// 同 [`MetalAiImages::blend_texture_batch`]；`command` 给出时是存活、尚未提交的命令缓冲。
    #[expect(
        clippy::too_many_arguments,
        reason = "与 C++ 的 blendTextureImpl 逐参数对应"
    )]
    unsafe fn blend_texture_impl(
        &self,
        a: &ImageSpan<'_>,
        b: &ImageSpan<'_>,
        bounds: &WarpedMaskBoundaries,
        seam: &[i32],
        gains: &AiCompensation,
        device: CompensationDevice,
        texture: MetalObject,
        command: Option<MetalObject>,
    ) -> Status {
        if texture.is_null()
            || a.descriptor.channels != ChannelOrder::Rgba
            || b.descriptor.channels != ChannelOrder::Rgba
        {
            return Err(invalid("Native blend requires RGBA inputs and a texture"));
        }
        let _locked = self.lock()?;
        let p = Params {
            w: a.descriptor.width,
            h: a.descriptor.height,
            ..Params::default()
        };
        let context = &self.shared.context;
        let mut consume = |_: &MetalContext, cmd: MetalObject, buffer: MetalObject| -> Status {
            dispatch(context, cmd, "exportTexture", &p, &[buffer], &[texture])
        };
        let compensation = &self.shared.compensation;
        match command {
            // SAFETY: 调用方保证命令缓冲存活、尚未提交，并让输入存储与后端活到它完成。
            Some(command) => unsafe {
                compensation.blend_and_consume_in(
                    a,
                    b,
                    bounds,
                    seam,
                    gains,
                    device,
                    &mut consume,
                    command,
                )
            },
            None => compensation.blend_and_consume(a, b, bounds, seam, gains, device, &mut consume),
        }
    }

    /// 准备模型输入，写进两张纹理。
    ///
    /// # Errors
    ///
    /// 缺目标、输入非法或 GPU 执行失败时返回错误。
    ///
    /// # Safety
    ///
    /// `targets` 是与本后端同一设备上可写的 960×96 RGBA8 存活纹理。
    pub unsafe fn prepare_textures(
        &self,
        a: &ImageSpan<'_>,
        b: &ImageSpan<'_>,
        edges: bool,
        targets: [MetalObject; 2],
    ) -> Status {
        if targets[0].is_null() || targets[1].is_null() {
            return Err(invalid("Missing model targets"));
        }
        let mut locked = self.lock()?;
        // SAFETY: 目标纹理由调用方保证；不给外部命令缓冲。
        unsafe { self.prepare_impl(&mut locked, a, b, edges, Some(targets), None) }.map(|_| ())
    }

    /// 一只眼的运动图，写进纹理。
    ///
    /// # Errors
    ///
    /// 缺目标、输入或网格非法、GPU 执行失败时返回错误。
    ///
    /// # Safety
    ///
    /// `target` 是可写的 `width`×`height` RGBA8 存活纹理；`input_buffer` 给出时是存活的
    /// `id<MTLBuffer>`，内容就是 `a` 的像素（紧密排列）。
    pub unsafe fn motion_texture(
        &self,
        a: &ImageSpan<'_>,
        width: usize,
        height: usize,
        target: MetalObject,
        input_buffer: Option<MetalObject>,
    ) -> Status {
        if target.is_null() {
            return Err(invalid("Missing motion target"));
        }
        let mut locked = self.lock()?;
        // SAFETY: 目标与输入缓冲由调用方保证；不给外部命令缓冲。
        unsafe {
            self.motion_impl(
                &mut locked,
                a,
                width,
                height,
                Some(target),
                input_buffer,
                None,
            )
        }
        .map(|_| ())
    }

    /// 准备模型输入。`command` 给出时只编码（调用方持锁、负责提交），且必须给目标。
    ///
    /// # Safety
    ///
    /// `targets` 给出时是可写的 960×96 RGBA8 存活纹理；`command` 给出时是存活、尚未提交
    /// 的命令缓冲，`a`、`b` 的存储活到它完成。
    unsafe fn prepare_impl(
        &self,
        locked: &mut Locked,
        a: &ImageSpan<'_>,
        b: &ImageSpan<'_>,
        edges: bool,
        targets: Option<[MetalObject; 2]>,
        command: Option<MetalObject>,
    ) -> Result<AiPreparedModelInputs> {
        valid(a)?;
        valid(b)?;
        if a.descriptor.width != b.descriptor.width
            || a.descriptor.height != b.descriptor.height
            || a.descriptor.channels != b.descriptor.channels
        {
            return Err(invalid("Mismatched ordinary images"));
        }
        let shared = &*self.shared;
        let context = &shared.context;
        let _pool = AutoreleasePool::new();
        let mut results = [null_buffer(); 2];
        let inputs = [a, b];
        let bgra = a.descriptor.channels == ChannelOrder::Bgra;
        let mut encode = |command: MetalObject| -> Status {
            for eye in 0..2_u32 {
                let index = eye as usize;
                let mut w = a.descriptor.width;
                let mut height = a.descriptor.height;
                let input = locked.upload(shared, &format!("{eye}.input"), inputs[index])?;
                let mut level = input;
                if edges || bgra {
                    let converted = locked
                        .cache
                        .buffer(&format!("{eye}.rgba"), w as usize * height as usize * 4)?;
                    let p = Params {
                        w,
                        h: height,
                        red: if bgra { 2 } else { 0 },
                        eye,
                        edges: u32::from(edges),
                        ..Params::default()
                    };
                    dispatch(
                        context,
                        command,
                        "convert",
                        &p,
                        &[input.buffer, converted.buffer],
                        &[],
                    )?;
                    level = converted;
                }
                if f64::from(height) / 96.0 > 4.0 {
                    let mut half = 0_u32;
                    loop {
                        if w < 2 || height < 2 {
                            return Err(invalid("Empty ordinary pyramid"));
                        }
                        let slot = format!("{eye}.half{half}");
                        half += 1;
                        level = locked.resample(
                            context,
                            command,
                            "halfsize",
                            &slot,
                            level,
                            w,
                            height,
                            w / 2,
                            height / 2,
                        )?;
                        w /= 2;
                        height /= 2;
                        if f64::from(height) / 96.0 < 4.0 {
                            break;
                        }
                    }
                }
                let model = locked.resample(
                    context,
                    command,
                    "gauss",
                    &format!("{eye}.model"),
                    level,
                    w,
                    height,
                    960,
                    96,
                )?;
                results[index] = model;
                if let Some(targets) = targets {
                    let p = Params {
                        w: 960,
                        h: 96,
                        ..Params::default()
                    };
                    dispatch(
                        context,
                        command,
                        "exportTexture",
                        &p,
                        &[model.buffer],
                        &[targets[index]],
                    )?;
                }
            }
            Ok(())
        };
        if let Some(command) = command {
            encode(command)?;
            return Ok(AiPreparedModelInputs::default());
        }
        run_command(context, "ordinary Metal prepare", encode)?;
        if targets.is_some() {
            return Ok(AiPreparedModelInputs::default());
        }
        let mut d = a.descriptor;
        d.width = 960;
        d.height = 96;
        d.valid_region = Rect::default();
        d.channels = ChannelOrder::Rgba;
        Ok(AiPreparedModelInputs {
            first_model: read(&results[0], d)?,
            second_model: read(&results[1], d)?,
        })
    }

    /// 运动图。批处理时必须给目标与已有的输入缓冲——两只眼不能先后 CPU 上传进同一块
    /// scratch 再交给 GPU。
    ///
    /// # Safety
    ///
    /// `target` 给出时是可写的 `width`×`height` RGBA8 存活纹理；`input_buffer` 给出时是
    /// 存活的 `id<MTLBuffer>`，内容就是 `a` 的像素；`command` 给出时是存活、尚未提交的命令
    /// 缓冲。
    #[expect(clippy::too_many_arguments, reason = "与 C++ 的 motionImpl 逐参数对应")]
    unsafe fn motion_impl(
        &self,
        locked: &mut Locked,
        a: &ImageSpan<'_>,
        width: usize,
        height: usize,
        target: Option<MetalObject>,
        input_buffer: Option<MetalObject>,
        command: Option<MetalObject>,
    ) -> Result<ImageBuffer> {
        valid(a)?;
        if width == 0
            || height == 0
            || width > 16384
            || height > 16384
            || a.descriptor.channels != ChannelOrder::Rgba
        {
            return Err(invalid("Invalid motion grid"));
        }
        let shared = &*self.shared;
        let context = &shared.context;
        let _pool = AutoreleasePool::new();
        if input_buffer.is_some() && a.row_stride != a.descriptor.width as usize * 4 {
            return Err(invalid("Motion model buffer must have packed rows"));
        }
        let input = match input_buffer {
            Some(buffer) => MappedBuffer {
                buffer,
                contents: a.data.as_ptr().cast_mut().cast(),
            },
            None => locked.upload(shared, "motion.input", a)?,
        };
        let mut output = null_buffer();
        let mut encode = |command: MetalObject| -> Status {
            output = locked.resample(
                context,
                command,
                "gauss",
                "motion.output",
                input,
                a.descriptor.width,
                a.descriptor.height,
                width as u32,
                height as u32,
            )?;
            if let Some(target) = target {
                let p = Params {
                    w: width as u32,
                    h: height as u32,
                    ..Params::default()
                };
                dispatch(
                    context,
                    command,
                    "exportTexture",
                    &p,
                    &[output.buffer],
                    &[target],
                )?;
            }
            Ok(())
        };
        if let Some(command) = command {
            encode(command)?;
            return Ok(ImageBuffer::default());
        }
        run_command(context, "ordinary Metal motion", encode)?;
        if target.is_some() {
            return Ok(ImageBuffer::default());
        }
        let mut d = a.descriptor;
        d.width = width as u32;
        d.height = height as u32;
        d.valid_region = Rect::default();
        read(&output, d)
    }

    /// 按光流 warp 两路并求 warp 结果上的逐列边界；warp 编码进一个命令批后交给
    /// `consume` 追加统计工作，最后等待整个批完成。
    ///
    /// # Errors
    ///
    /// 输入或光流非法、需要 host 参考实现、上一对 warp 视图仍在用、消费者或 GPU 失败时
    /// 返回错误。
    pub fn warp_bounds_and_consume(
        &self,
        a: &ImageSpan<'_>,
        b: &ImageSpan<'_>,
        f: &AiFlowResult,
        consume: &mut WarpedConsumer<'_>,
    ) -> Result<NativeWarp> {
        let (views, bounds) = self.warp_impl(a, b, f, true, Some(consume))?;
        Ok(NativeWarp { views, bounds })
    }

    /// 按光流 warp 两路并求 warp 结果上的逐列边界。
    ///
    /// # Errors
    ///
    /// 输入或光流非法、上一对 warp 视图仍在用、GPU 失败时返回错误。
    pub fn warp_bounds(
        &self,
        a: &ImageSpan<'_>,
        b: &ImageSpan<'_>,
        f: &AiFlowResult,
    ) -> Result<NativeWarp> {
        let (views, bounds) = self.warp_impl(a, b, f, true, None)?;
        Ok(NativeWarp { views, bounds })
    }

    fn warp_impl(
        &self,
        a: &ImageSpan<'_>,
        b: &ImageSpan<'_>,
        f: &AiFlowResult,
        output_bounds: bool,
        consume: Option<&mut WarpedConsumer<'_>>,
    ) -> Result<(AiWarpedViews, WarpedMaskBoundaries)> {
        valid(a)?;
        valid(b)?;
        // 少见的显式 alpha 过滤与旧的全分辨率网格保留参考实现那条路。
        if f.filtered_vertical_alpha_edges || f.alignment_grid.values.is_empty() {
            if self.shared.require_shared_inputs || consume.is_some() {
                return Err(platform_error(
                    ErrorCode::Unsupported,
                    "Resident warp cannot use the CPU reference fallback",
                ));
            }
            let views = owned_ai_warped_views(warp_ai_result_aligned_pair(a, b, f))?;
            return Ok((views, WarpedMaskBoundaries::default()));
        }
        let grid = f.alignment_grid.span();
        grid.validate()?;
        let width = a.descriptor.width as usize;
        let height = a.descriptor.height as usize;
        if a.descriptor.width != b.descriptor.width
            || a.descriptor.height != b.descriptor.height
            || a.descriptor.channels != b.descriptor.channels
            || grid.width != f.computation_width
            || grid.height != f.computation_height
            || grid.width > 16384
            || grid.height > 16384
            || f.flow_thresholds.len() < width
            || !f.flow_scale_w.is_finite()
            || !f.flow_scale_h.is_finite()
            || f.flow_scale_w <= 0.0
            || f.flow_scale_h <= 0.0
        {
            return Err(invalid("Invalid ordinary warp geometry"));
        }
        if f.flow_thresholds.iter().any(|v| !v.is_finite() || *v < 0.0) {
            return Err(invalid("Invalid flow threshold"));
        }
        for y in 0..grid.height {
            let row = grid
                .values
                .get(y * grid.row_stride..y * grid.row_stride + grid.width * 2)
                .ok_or_else(|| invalid("Invalid flow value"))?;
            if row.iter().any(|v| !v.is_finite()) {
                return Err(invalid("Invalid flow value"));
            }
        }
        let mut locked = self.lock()?;
        if self.shared.warped_views_live.load(Ordering::Acquire) {
            return Err(platform_error(
                ErrorCode::NotReady,
                "Previous ordinary warp views are still in use",
            ));
        }
        let shared = &*self.shared;
        let context = &shared.context;
        let _pool = AutoreleasePool::new();
        let flow = locked
            .cache
            .buffer("warp.flow", grid.width * grid.height * 8)?;
        for y in 0..grid.height {
            let row = &grid.values[y * grid.row_stride..y * grid.row_stride + grid.width * 2];
            // SAFETY: 缓冲至少 `grid.width * grid.height * 8` 字节，偏移在范围内。
            let target = unsafe { flow.contents.cast::<f32>().add(y * grid.width * 2) };
            // SAFETY: 目标处至少还有 `grid.width * 2` 个 f32；此刻没有 GPU 在用它。
            unsafe { ptr::copy_nonoverlapping(row.as_ptr(), target, grid.width * 2) };
        }
        let thresholds = locked.cache.buffer("warp.thresholds", width * 4)?;
        // SAFETY: 缓冲至少 `width * 4` 字节，阈值至少 `width` 项；此刻没有 GPU 在用它。
        unsafe {
            ptr::copy_nonoverlapping(
                f.flow_thresholds.as_ptr(),
                thresholds.contents.cast::<f32>(),
                width,
            );
        }
        let axes = locked.cache.buffer("warp.axes", (width + height) * 16)?;
        let mut results = [null_buffer(); 2];
        let mut boundary = null_buffer();
        let inputs = [a, b];
        let mut encode = |command: MetalObject| -> Status {
            let mut sources = [null_buffer(); 2];
            for eye in 0..2 {
                let input = locked.upload(shared, &format!("{eye}.warpinput"), inputs[eye])?;
                let out = locked
                    .cache
                    .buffer(&format!("{eye}.warpoutput"), width * height * 4)?;
                results[eye] = out;
                locked.resident_addresses[2 + eye] = out.contents.cast_const();
                sources[eye] = input;
            }
            let p = Params {
                w: a.descriptor.width,
                h: a.descriptor.height,
                fw: grid.width as u32,
                fh: grid.height as u32,
                sx: f.flow_scale_w,
                sy: f.flow_scale_h,
                ..Params::default()
            };
            let mut axis_params = p;
            axis_params.sw = p.w;
            axis_params.sh = p.h;
            axis_params.w = p.w.max(p.h);
            axis_params.h = 1;
            dispatch(
                context,
                command,
                "warpAxes",
                &axis_params,
                &[axes.buffer],
                &[],
            )?;
            let buffers = [
                sources[0].buffer,
                results[0].buffer,
                sources[1].buffer,
                results[1].buffer,
                flow.buffer,
                thresholds.buffer,
                axes.buffer,
            ];
            dispatch(context, command, "warpPair", &p, &buffers, &[])?;
            if output_bounds {
                let out = locked.cache.buffer("warp.bounds", width * 8)?;
                boundary = out;
                let p = Params {
                    w: a.descriptor.width,
                    h: 1,
                    sh: a.descriptor.height,
                    edges: 253,
                    ..Params::default()
                };
                dispatch(
                    context,
                    command,
                    "columnBounds",
                    &p,
                    &[results[0].buffer, results[1].buffer, out.buffer],
                    &[],
                )?;
            }
            Ok(())
        };
        match consume {
            Some(consume) => {
                let batch = MetalCommandBatch::create(
                    context,
                    Some("ordinary warp + compensation statistics"),
                )?;
                batch.append(&mut encode, false)?;
                // SAFETY: 两块是缓存的槽位缓冲，至少 `width * 4 * height` 字节，在这次同步
                // 调用期间不被重建；GPU 写完之前 CPU 不读它们（消费者先等批完成）。
                let first = unsafe {
                    lend_span(
                        results[0].contents.cast_const().cast(),
                        width * 4,
                        a.descriptor,
                    )
                };
                // SAFETY: 同上。
                let second = unsafe {
                    lend_span(
                        results[1].contents.cast_const().cast(),
                        width * 4,
                        b.descriptor,
                    )
                };
                let status = consume(
                    &batch,
                    first,
                    second,
                    [results[0].buffer, results[1].buffer],
                );
                let done = batch.finish();
                status?;
                done?;
            }
            None => run_command(context, "ordinary Metal warp", encode)?,
        }
        let bounds = if output_bounds {
            read_bounds(&boundary, width)
        } else {
            WarpedMaskBoundaries::default()
        };
        // INVARIANT: 两块是缓存的槽位缓冲，命令已完成；标记置位之后 warp 被拒绝，直到持有者
        // 释放。
        let owner = Arc::new(LentPair {
            shared: Arc::clone(&self.shared),
            data: [
                results[0].contents.cast_const().cast(),
                results[1].contents.cast_const().cast(),
            ],
            descriptors: [a.descriptor, b.descriptor],
            imported: false,
        });
        self.shared.warped_views_live.store(true, Ordering::Release);
        drop(locked);
        Ok((AiWarpedViews::new(owner), bounds))
    }
}

impl AiImageProcessing for MetalAiImages {
    fn prepare(
        &self,
        first: ImageSpan<'_>,
        second: ImageSpan<'_>,
        filter_edges: bool,
    ) -> Result<AiPreparedModelInputs> {
        let mut locked = self.lock()?;
        // SAFETY: 不给目标纹理与外部命令缓冲。
        unsafe { self.prepare_impl(&mut locked, &first, &second, filter_edges, None, None) }
    }

    fn motion(
        &self,
        model_input: ImageSpan<'_>,
        width: usize,
        height: usize,
    ) -> Result<ImageBuffer> {
        let mut locked = self.lock()?;
        // SAFETY: 不给目标纹理、输入缓冲与外部命令缓冲。
        unsafe { self.motion_impl(&mut locked, &model_input, width, height, None, None, None) }
    }

    fn warp(
        &self,
        first: ImageSpan<'_>,
        second: ImageSpan<'_>,
        flow: &AiFlowResult,
    ) -> Result<FlowWarpedPair> {
        let views = self.warp_views(first, second, flow)?;
        let mut upper = ImageBuffer::allocate(first.descriptor)?;
        let mut lower = ImageBuffer::allocate(second.descriptor)?;
        let (x, y) = (views.upper(), views.lower());
        let row_bytes = first.descriptor.width as usize * 4;
        for row in 0..first.descriptor.height as usize {
            upper.row_mut(row)[..row_bytes].copy_from_slice(&x.row(row)[..row_bytes]);
            lower.row_mut(row)[..row_bytes].copy_from_slice(&y.row(row)[..row_bytes]);
        }
        Ok(FlowWarpedPair { upper, lower })
    }

    fn warp_views(
        &self,
        first: ImageSpan<'_>,
        second: ImageSpan<'_>,
        flow: &AiFlowResult,
    ) -> Result<AiWarpedViews> {
        Ok(self.warp_impl(&first, &second, flow, false, None)?.0)
    }

    fn blend(
        &self,
        first: ImageSpan<'_>,
        second: ImageSpan<'_>,
        boundaries: &WarpedMaskBoundaries,
        seam: &[i32],
        gains: &AiCompensation,
        device: CompensationDevice,
    ) -> Result<ImageBuffer> {
        self.shared
            .compensation
            .blend(&first, &second, boundaries, seam, gains, device)
    }
}
