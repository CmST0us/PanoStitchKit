// SPDX-License-Identifier: LicenseRef-Proprietary

//! `HighPrecision` 预处理、高分辨张量打包与解包的 Metal 实现。
//!
//! 每个会话持有固定槽位的共享缓冲（scratch）。除 [`MetalPrepare::start_pack_pair`] 可与
//! CPU/Core ML 光流推理并发外，其余操作与借用切片的消费均按会话串行。

use core::ffi::c_void;
use core::marker::PhantomData;
use core::ptr;
use std::sync::{Arc, Mutex, PoisonError};

use pano_contracts::{ChannelOrder, ImageDescriptor, Rect, SampleType};
use pano_core::{Error, ErrorCode, Result, Status, domain};
use pano_provider_apple_coreml::{CoreMlDataType, CoreMlOutputView};
use pano_provider_host::{ImageBuffer, ImageSpan};
use pano_provider_metal::resource_cache::as_bytes;
use pano_provider_metal::{
    AutoreleasePool, ComputeDispatch, MappedBuffer, MetalCommandBatch, MetalContext, MetalObject,
    MetalResourceCache, borrow_shared_buffer, encode_compute,
};

use crate::prepare::{PreparedImage, area_table};

const SOURCE: &str = include_str!("../shaders/metal_prepare.metal");

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
struct Params {
    w: u32,
    h: u32,
    red: u32,
    sx: u32,
    sy: u32,
    scale: f32,
}

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
struct UnpackParams {
    w: u32,
    h: u32,
    sc: u32,
    sy: u32,
    sx: u32,
    half_type: u32,
}

fn platform_error(code: ErrorCode, message: impl Into<String>) -> Error {
    Error::new(domain::PLATFORM, code, message)
}

struct State {
    cache: MetalResourceCache,
    packing: bool,
    table_width: u32,
    table_height: u32,
}

impl State {
    fn upload_table(&mut self, prefix: &str, from: usize, to: usize) -> Status {
        let mut indices = Vec::with_capacity(to + 1);
        let mut term_words = Vec::new();
        for row in area_table(from, to) {
            indices.push((term_words.len() / 2) as u32);
            for term in row {
                term_words.push(term.source as u32);
                term_words.push(term.weight.to_bits());
            }
        }
        indices.push((term_words.len() / 2) as u32);
        self.cache
            .upload_buffer(&format!("{prefix}i"), as_bytes(&indices))?;
        self.cache
            .upload_buffer(&format!("{prefix}t"), as_bytes(&term_words))
    }
}

struct Shared {
    context: MetalContext,
    state: Mutex<State>,
}

/// 在途的双目张量异步打包票据。
///
/// 析构时若尚未调用 [`Self::wait`]，会自动等待 GPU 命令完成并释放 `packing` 锁状态。
pub struct PendingPack<'a> {
    shared: Arc<Shared>,
    batch: Arc<MetalCommandBatch>,
    tensors: [(*const f32, usize); 2],
    completion: Status,
    done: bool,
    _marker: PhantomData<&'a MetalPrepare>,
}

impl core::fmt::Debug for PendingPack<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("PendingPack")
            .field("done", &self.done)
            .finish_non_exhaustive()
    }
}

// SAFETY: `tensors` 指向 `MetalResourceCache` 持有的 Metal Shared 缓冲区，在 `PendingPack`
// 存活及 `wait` 返回的生命周期内不会被覆写。
unsafe impl Send for PendingPack<'_> {}

impl<'a> PendingPack<'a> {
    /// 等待异步打包命令完成并返回双目张量的共享内存切片。
    ///
    /// # Errors
    ///
    /// 当 GPU 命令执行失败时返回 [`ErrorCode::DeviceLost`]。
    pub fn wait(&mut self) -> Result<[&'a [f32]; 2]> {
        if !self.done {
            let mut guard = self
                .shared
                .state
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            let _pool = AutoreleasePool::new();
            if let Err(err) = self.batch.finish() {
                self.completion = Err(platform_error(
                    ErrorCode::DeviceLost,
                    format!("Pack failed: {}", err.message()),
                ));
            }
            guard.packing = false;
            self.done = true;
        }
        self.completion.clone()?;
        let (ptr0, len0) = self.tensors[0];
        let (ptr1, len1) = self.tensors[1];
        // SAFETY: GPU 写入已经完成，`ptr0` 与 `ptr1` 指向 `cache` 中容量为 `len * 4` 字节的
        // 存活共享缓冲，且绑定在 `&'a MetalPrepare` 的生命周期上。
        let s0 = unsafe { core::slice::from_raw_parts(ptr0, len0) };
        // SAFETY: 同上，第二槽位独立于第一槽位。
        let s1 = unsafe { core::slice::from_raw_parts(ptr1, len1) };
        Ok([s0, s1])
    }
}

impl Drop for PendingPack<'_> {
    fn drop(&mut self) {
        let _ = self.wait();
    }
}

/// `HighPrecision` 的 Metal 图像准备与张量打包/解包器。
#[derive(Clone)]
pub struct MetalPrepare {
    shared: Arc<Shared>,
}

impl core::fmt::Debug for MetalPrepare {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("MetalPrepare").finish_non_exhaustive()
    }
}

impl MetalPrepare {
    /// 创建并初始化 [`MetalPrepare`]。
    ///
    /// # Errors
    ///
    /// 当 Metal 设备不可用或着色器编译失败时返回错误。
    pub fn create() -> Result<Self> {
        let context = MetalContext::new();
        context.initialize(SOURCE, false)?;
        let cache = MetalResourceCache::new(&context);
        Ok(Self {
            shared: Arc::new(Shared {
                context,
                state: Mutex::new(State {
                    cache,
                    packing: false,
                    table_width: 0,
                    table_height: 0,
                }),
            }),
        })
    }

    /// 在 GPU 上执行单眼两级下采样并打包出 `768×96` 图像、颜色张量与遮罩张量。
    ///
    /// # Errors
    ///
    /// - 输入视图无效时透传错误；
    /// - 尺寸不在 `[1536..=16384] × [192..=16384]` 或不是 BGRA8/RGBA8 时返回 [`ErrorCode::Unsupported`]；
    /// - 存在未完成的 [`PendingPack`] 时返回 [`ErrorCode::NotReady`]。
    pub fn prepare(&self, image: ImageSpan<'_>) -> Result<PreparedImage> {
        image.validate()?;
        let d = &image.descriptor;
        if d.width < 1536
            || d.height < 192
            || d.width > 16384
            || d.height > 16384
            || d.sample != SampleType::Unorm8
            || d.bits_per_sample != 8
            || (d.channels != ChannelOrder::Rgba && d.channels != ChannelOrder::Bgra)
        {
            return Err(platform_error(
                ErrorCode::Unsupported,
                "Invalid Metal preparation image",
            ));
        }
        let mut guard = self
            .shared
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if guard.packing {
            return Err(platform_error(
                ErrorCode::NotReady,
                "Pack ticket must finish before reusing scratch",
            ));
        }
        let ctx = &self.shared.context;
        let _pool = AutoreleasePool::new();
        let mut p = Params {
            w: d.width,
            h: d.height,
            red: if d.channels == ChannelOrder::Bgra {
                2
            } else {
                0
            },
            sx: 0,
            sy: 0,
            scale: 0.0,
        };
        if (d.width / 2) % 768 == 0 && (d.height / 2) % 96 == 0 {
            p.sx = (d.width / 2) / 768;
            p.sy = (d.height / 2) / 96;
            p.scale = 1.0f32 / ((p.sx * p.sy) as f32);
        }
        if guard.table_width != d.width || guard.table_height != d.height {
            guard.upload_table("x", (d.width / 2) as usize, 768)?;
            guard.upload_table("y", (d.height / 2) as usize, 96)?;
            guard.table_width = d.width;
            guard.table_height = d.height;
        }

        let names = [
            "input", "pyramid", "image", "color", "mask", "xi", "xt", "yi", "yt",
        ];
        let sizes = [
            d.width as usize * d.height as usize * 4,
            (d.width as usize / 2) * (d.height as usize / 2) * 4,
            73728 * 4,
            73728 * 12,
            73728 * 12,
            1,
            1,
            1,
            1,
        ];
        let mut buffers = [MappedBuffer {
            buffer: ptr::null_mut(),
            contents: ptr::null_mut(),
        }; 9];
        // 输入零拷贝借用（与 pack_into 同款）：紧密排列且页对齐时直接借 host 租约内存，
        // 省去每帧 width*height*4 字节的逐行拷贝。数值不变由构造保证：pyramid/areaPack
        // 收到的字节完全相同。生存期不变量：输入租约 `image` 活过整个 prepare()，且
        // batch.append(..., true) 在返回前等待 GPU 完成——若未来把此批改异步，必须延长
        // 租约到对应 GPU event 完成（阶段4b 前置不变量）。
        let plane = d.width as usize * d.height as usize;
        let borrowed_input = if image.row_stride == d.width as usize * 4 {
            // SAFETY: `ctx.device()` 存活；`image.data` 覆盖 `plane * 4` 字节；持有自动释放池。
            unsafe {
                borrow_shared_buffer(
                    ctx.device(),
                    image.data.as_ptr().cast::<c_void>(),
                    plane * 4,
                )
            }
        } else {
            ptr::null_mut()
        };
        for i in 0..9 {
            if i == 0 && !borrowed_input.is_null() {
                // 借用成功：跳过 "input" cache 分配，pyramid 直接读借用缓冲（contents 不被读取）。
                buffers[0] = MappedBuffer {
                    buffer: borrowed_input,
                    contents: ptr::null_mut(),
                };
                continue;
            }
            buffers[i] = guard.cache.buffer(names[i], sizes[i])?;
        }
        if borrowed_input.is_null() {
            let row_bytes = d.width as usize * 4;
            for y in 0..d.height as usize {
                let src = &image.row(y)[..row_bytes];
                // SAFETY: `buffers[0]` 分配了 `width * height * 4` 字节，`y * row_bytes` 在界内。
                let dst = unsafe { buffers[0].contents.cast::<u8>().add(y * row_bytes) };
                // SAFETY: 源与目标不重叠，且此时无在途 GPU 命令。
                unsafe { ptr::copy_nonoverlapping(src.as_ptr(), dst, row_bytes) };
            }
        }

        let pyr = ctx.compute_pipeline("pyramid")?;
        let area = ctx.compute_pipeline("areaPack")?;
        let batch = MetalCommandBatch::create(ctx, Some("highprecision prepare"))?;
        batch.append(
            |command| {
                let first = [buffers[0].buffer, buffers[1].buffer];
                let d1 = ComputeDispatch {
                    pipeline: pyr,
                    textures: &[],
                    constants: (&raw const p).cast::<c_void>(),
                    constants_size: core::mem::size_of::<Params>(),
                    width: (d.width / 2) as usize,
                    height: (d.height / 2) as usize,
                    buffers: &first,
                };
                // SAFETY: `command`、`pyr` 与 `first` 缓冲均存活且属于同一设备。
                unsafe { encode_compute(command, &d1) }?;

                let second = [
                    buffers[1].buffer,
                    buffers[2].buffer,
                    buffers[3].buffer,
                    buffers[4].buffer,
                    buffers[5].buffer,
                    buffers[6].buffer,
                    buffers[7].buffer,
                    buffers[8].buffer,
                ];
                let d2 = ComputeDispatch {
                    pipeline: area,
                    textures: &[],
                    constants: (&raw const p).cast::<c_void>(),
                    constants_size: core::mem::size_of::<Params>(),
                    width: 768,
                    height: 96,
                    buffers: &second,
                };
                // SAFETY: `command`、`area` 与 `second` 缓冲均存活且属于同一设备。
                unsafe { encode_compute(command, &d2) }
            },
            true,
        )?;

        let mut descriptor = *d;
        descriptor.width = 768;
        descriptor.height = 96;
        descriptor.valid_region = Rect {
            x: 0,
            y: 0,
            width: 768,
            height: 96,
        };
        let mut small = ImageBuffer::allocate(descriptor)?;
        // SAFETY: `buffers[2]` 含 `73728 * 4` 字节且 GPU 已完成写入。
        let small_src =
            unsafe { core::slice::from_raw_parts(buffers[2].contents.cast::<u8>(), 73728 * 4) };
        small.pixels[..73728 * 4].copy_from_slice(small_src);

        // SAFETY: `buffers[3]` 含 `73728 * 3` 个 `f32` 且 GPU 已完成写入。
        let color_src =
            unsafe { core::slice::from_raw_parts(buffers[3].contents.cast::<f32>(), 73728 * 3) };
        // SAFETY: `buffers[4]` 含 `73728 * 3` 个 `f32` 且 GPU 已完成写入。
        let mask_src =
            unsafe { core::slice::from_raw_parts(buffers[4].contents.cast::<f32>(), 73728 * 3) };

        Ok(PreparedImage {
            image: small,
            color: color_src.to_vec(),
            mask: mask_src.to_vec(),
        })
    }

    /// 在单次 Metal 命令缓冲中成对执行双眼两级下采样并打包出 `768×96` 图像、颜色与遮罩张量，
    /// 将两次同步等待合并为一次，减少命令提交开销。
    ///
    /// # Errors
    ///
    /// - 输入视图无效或双眼尺寸/格式不一致时返回错误；
    /// - 存在未完成的 [`PendingPack`] 时返回 [`ErrorCode::NotReady`]。
    pub fn prepare_pair(&self, images: [ImageSpan<'_>; 2]) -> Result<[PreparedImage; 2]> {
        for image in &images {
            image.validate()?;
            let d = &image.descriptor;
            if d.width < 1536
                || d.height < 192
                || d.width > 16384
                || d.height > 16384
                || d.sample != SampleType::Unorm8
                || d.bits_per_sample != 8
                || (d.channels != ChannelOrder::Rgba && d.channels != ChannelOrder::Bgra)
            {
                return Err(platform_error(
                    ErrorCode::Unsupported,
                    "Invalid Metal preparation image",
                ));
            }
        }
        if images[0].descriptor != images[1].descriptor {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "Mismatched Metal preparation image pair",
            ));
        }
        let d = &images[0].descriptor;
        let mut guard = self
            .shared
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if guard.packing {
            return Err(platform_error(
                ErrorCode::NotReady,
                "Pack ticket must finish before reusing scratch",
            ));
        }
        let ctx = &self.shared.context;
        let _pool = AutoreleasePool::new();
        let mut p = Params {
            w: d.width,
            h: d.height,
            red: if d.channels == ChannelOrder::Bgra {
                2
            } else {
                0
            },
            sx: 0,
            sy: 0,
            scale: 0.0,
        };
        if (d.width / 2) % 768 == 0 && (d.height / 2) % 96 == 0 {
            p.sx = (d.width / 2) / 768;
            p.sy = (d.height / 2) / 96;
            p.scale = 1.0f32 / ((p.sx * p.sy) as f32);
        }
        if guard.table_width != d.width || guard.table_height != d.height {
            guard.upload_table("x", (d.width / 2) as usize, 768)?;
            guard.upload_table("y", (d.height / 2) as usize, 96)?;
            guard.table_width = d.width;
            guard.table_height = d.height;
        }
        let xi = guard.cache.buffer("xi", 1)?;
        let xt = guard.cache.buffer("xt", 1)?;
        let yi = guard.cache.buffer("yi", 1)?;
        let yt = guard.cache.buffer("yt", 1)?;

        let full_bytes = d.width as usize * d.height as usize * 4;
        let half_bytes = (d.width as usize / 2) * (d.height as usize / 2) * 4;
        let row_bytes = d.width as usize * 4;
        let mut eye_bufs = [[MappedBuffer {
            buffer: ptr::null_mut(),
            contents: ptr::null_mut(),
        }; 5]; 2];
        for slot in 0..2 {
            let borrowed_input = if images[slot].row_stride == row_bytes {
                // SAFETY: `ctx.device()` 存活；`images[slot].data` 覆盖 `full_bytes` 字节；持有自动释放池。
                unsafe {
                    borrow_shared_buffer(
                        ctx.device(),
                        images[slot].data.as_ptr().cast::<c_void>(),
                        full_bytes,
                    )
                }
            } else {
                ptr::null_mut()
            };
            eye_bufs[slot][0] = if borrowed_input.is_null() {
                let buf = guard
                    .cache
                    .buffer(&format!("pair.{slot}.input"), full_bytes)?;
                for y in 0..d.height as usize {
                    let src = &images[slot].row(y)[..row_bytes];
                    // SAFETY: `buf.contents` 分配了 `full_bytes` 字节，`y * row_bytes` 在界内。
                    let dst = unsafe { buf.contents.cast::<u8>().add(y * row_bytes) };
                    // SAFETY: 源与目标不重叠，且此时无在途 GPU 命令。
                    unsafe { ptr::copy_nonoverlapping(src.as_ptr(), dst, row_bytes) };
                }
                buf
            } else {
                MappedBuffer {
                    buffer: borrowed_input,
                    contents: ptr::null_mut(),
                }
            };
            eye_bufs[slot][1] = guard
                .cache
                .buffer(&format!("pair.{slot}.pyramid"), half_bytes)?;
            eye_bufs[slot][2] = guard
                .cache
                .buffer(&format!("pair.{slot}.image"), 73728 * 4)?;
            eye_bufs[slot][3] = guard
                .cache
                .buffer(&format!("pair.{slot}.color"), 73728 * 12)?;
            eye_bufs[slot][4] = guard
                .cache
                .buffer(&format!("pair.{slot}.mask"), 73728 * 12)?;
        }

        let pyr = ctx.compute_pipeline("pyramid")?;
        let area = ctx.compute_pipeline("areaPack")?;
        let batch = MetalCommandBatch::create(ctx, Some("highprecision prepare pair"))?;
        batch.append(
            |command| {
                for eye in &eye_bufs {
                    let first = [eye[0].buffer, eye[1].buffer];
                    let d1 = ComputeDispatch {
                        pipeline: pyr,
                        textures: &[],
                        constants: (&raw const p).cast::<c_void>(),
                        constants_size: core::mem::size_of::<Params>(),
                        width: (d.width / 2) as usize,
                        height: (d.height / 2) as usize,
                        buffers: &first,
                    };
                    // SAFETY: `command`、`pyr` 与 `first` 缓冲均存活且属于同一设备。
                    unsafe { encode_compute(command, &d1) }?;

                    let second = [
                        eye[1].buffer,
                        eye[2].buffer,
                        eye[3].buffer,
                        eye[4].buffer,
                        xi.buffer,
                        xt.buffer,
                        yi.buffer,
                        yt.buffer,
                    ];
                    let d2 = ComputeDispatch {
                        pipeline: area,
                        textures: &[],
                        constants: (&raw const p).cast::<c_void>(),
                        constants_size: core::mem::size_of::<Params>(),
                        width: 768,
                        height: 96,
                        buffers: &second,
                    };
                    // SAFETY: `command`、`area` 与 `second` 缓冲均存活且属于同一设备。
                    unsafe { encode_compute(command, &d2) }?;
                }
                Ok(())
            },
            true,
        )?;

        let mut descriptor = *d;
        descriptor.width = 768;
        descriptor.height = 96;
        descriptor.valid_region = Rect {
            x: 0,
            y: 0,
            width: 768,
            height: 96,
        };
        let mut out = [PreparedImage::default(), PreparedImage::default()];
        for slot in 0..2 {
            let mut small = ImageBuffer::allocate(descriptor)?;
            // SAFETY: `eye_bufs[slot][2]` 含 `73728 * 4` 字节且 GPU 已完成写入。
            let small_src = unsafe {
                core::slice::from_raw_parts(eye_bufs[slot][2].contents.cast::<u8>(), 73728 * 4)
            };
            small.pixels[..73728 * 4].copy_from_slice(small_src);
            // SAFETY: `eye_bufs[slot][3]` 含 `73728 * 3` 个 `f32` 且 GPU 已完成写入。
            let color_src = unsafe {
                core::slice::from_raw_parts(eye_bufs[slot][3].contents.cast::<f32>(), 73728 * 3)
            };
            // SAFETY: `eye_bufs[slot][4]` 含 `73728 * 3` 个 `f32` 且 GPU 已完成写入。
            let mask_src = unsafe {
                core::slice::from_raw_parts(eye_bufs[slot][4].contents.cast::<f32>(), 73728 * 3)
            };
            out[slot] = PreparedImage {
                image: small,
                color: color_src.to_vec(),
                mask: mask_src.to_vec(),
            };
        }
        Ok(out)
    }

    /// 将单张全尺寸图打包进指定槽位（`0` 或 `1`），返回借用的共享缓冲切片。
    ///
    /// # Errors
    ///
    /// 当存在未完成的 [`PendingPack`]、输入图像/槽位非法或 GPU 执行失败时返回错误。
    pub fn pack(&self, image: ImageSpan<'_>, slot: usize) -> Result<&[f32]> {
        let mut guard = self
            .shared
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if guard.packing {
            return Err(platform_error(
                ErrorCode::NotReady,
                "Pack ticket must finish before reusing scratch",
            ));
        }
        let ctx = &self.shared.context;
        let _pool = AutoreleasePool::new();
        let batch = MetalCommandBatch::create(ctx, Some("highprecision pack"))?;
        let mut slice_raw = (ptr::null::<f32>(), 0usize);
        batch.append(
            |command| {
                slice_raw = Self::pack_into(&mut guard, ctx, image, slot, command)?;
                Ok(())
            },
            true,
        )?;
        // SAFETY: GPU 命令已同步完成，槽位缓冲在下次 `pack` 前有效。
        Ok(unsafe { core::slice::from_raw_parts(slice_raw.0, slice_raw.1) })
    }

    /// 启动双目图像异步打包，返回 [`PendingPack`] 票据。
    ///
    /// 调用方必须保证 `images` 底层的像素内存在 [`PendingPack`] 存活期间保持有效。
    ///
    /// # Errors
    ///
    /// 当已有在途 [`PendingPack`]、输入图像非法或命令缓冲创建失败时返回错误。
    pub fn start_pack_pair<'a>(&'a self, images: &[ImageSpan<'_>; 2]) -> Result<PendingPack<'a>> {
        let mut guard = self
            .shared
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if guard.packing {
            return Err(platform_error(
                ErrorCode::NotReady,
                "A pack is already in flight",
            ));
        }
        let ctx = &self.shared.context;
        let _pool = AutoreleasePool::new();
        let batch = MetalCommandBatch::create(ctx, Some("highprecision pack"))?;
        let mut tensors = [(ptr::null::<f32>(), 0usize); 2];
        batch.append(
            |command| {
                for slot in 0..2 {
                    tensors[slot] = Self::pack_into(&mut guard, ctx, images[slot], slot, command)?;
                }
                Ok(())
            },
            false,
        )?;
        // 触发 `commit` 而不等待完成。
        let _ = batch.completion().state();
        guard.packing = true;
        Ok(PendingPack {
            shared: self.shared.clone(),
            batch,
            tensors,
            completion: Ok(()),
            done: false,
            _marker: PhantomData,
        })
    }

    /// 同步打包双目图像，返回两个槽位的共享内存切片。
    ///
    /// # Errors
    ///
    /// 同 [`Self::start_pack_pair`] 与 [`PendingPack::wait`]。
    pub fn pack_pair(&self, images: &[ImageSpan<'_>; 2]) -> Result<[&[f32]; 2]> {
        let mut pending = self.start_pack_pair(images)?;
        pending.wait()
    }

    fn pack_into(
        state: &mut State,
        ctx: &MetalContext,
        image: ImageSpan<'_>,
        slot: usize,
        command: MetalObject,
    ) -> Result<(*const f32, usize)> {
        image.validate()?;
        let d = &image.descriptor;
        let plane = (d.width as usize) * (d.height as usize);
        if slot > 1
            || d.width > 16384
            || d.height > 16384
            || plane < 8
            || d.sample != SampleType::Unorm8
            || d.bits_per_sample != 8
            || (d.channels != ChannelOrder::Rgba && d.channels != ChannelOrder::Bgra)
        {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "Invalid pack image/slot",
            ));
        }
        let mut input_buffer = if image.row_stride == d.width as usize * 4 {
            // SAFETY: `ctx.device()` 存活，`image.data` 至少覆盖 `plane * 4` 字节。
            unsafe {
                borrow_shared_buffer(
                    ctx.device(),
                    image.data.as_ptr().cast::<c_void>(),
                    plane * 4,
                )
            }
        } else {
            ptr::null_mut()
        };
        if input_buffer.is_null() {
            let input = state
                .cache
                .buffer(&format!("pack.input.{slot}"), plane * 4)?;
            let row_bytes = d.width as usize * 4;
            for y in 0..d.height as usize {
                let src = &image.row(y)[..row_bytes];
                // SAFETY: `input` 分配了 `plane * 4` 字节，偏移在界内。
                let dst = unsafe { input.contents.cast::<u8>().add(y * row_bytes) };
                // SAFETY: 源与目标不重叠，此时无在途 GPU 命令。
                unsafe { ptr::copy_nonoverlapping(src.as_ptr(), dst, row_bytes) };
            }
            input_buffer = input.buffer;
        }
        let output = state.cache.buffer(&format!("pack.{slot}"), plane * 12)?;
        let p = Params {
            w: d.width,
            h: d.height,
            red: if d.channels == ChannelOrder::Bgra {
                2
            } else {
                0
            },
            sx: 0,
            sy: 0,
            scale: 0.0,
        };
        let pipeline = ctx.compute_pipeline("packHigh")?;
        let buffers = [input_buffer, output.buffer];
        let dispatch = ComputeDispatch {
            pipeline,
            textures: &[],
            constants: (&raw const p).cast::<c_void>(),
            constants_size: core::mem::size_of::<Params>(),
            width: p.w as usize,
            height: p.h as usize,
            buffers: &buffers,
        };
        // SAFETY: `command`、`pipeline` 与 `buffers` 均存活且属于同一设备。
        unsafe { encode_compute(command, &dispatch) }?;
        Ok((output.contents.cast::<f32>().cast_const(), plane * 3))
    }

    /// 将 Core ML 输出视图直接解包为 BGRA8 像素并写入 `destination`。
    ///
    /// # Errors
    ///
    /// - 当视图形状/步长非法、目标切片过小、存在未完成 [`PendingPack`] 时返回错误；
    /// - 当输出张量中含有非有限浮点数（NaN/Inf）时返回 [`ErrorCode::InvalidFormat`]。
    pub fn unpack_to(
        &self,
        view: &CoreMlOutputView<'_>,
        destination: &mut [u8],
        row_stride: usize,
    ) -> Status {
        let shape = &view.tensor().shape;
        let strides = view.strides();
        if view.data().is_null() || shape.len() != 4 || strides.len() != 4 {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "Invalid image tensor view",
            ));
        }
        if shape[0] != 1
            || shape[1] != 3
            || shape[2] == 0
            || shape[3] == 0
            || shape[2] > 16384
            || shape[3] > 16384
            || (shape[2] * shape[3]) % 8 != 0
        {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "Invalid image tensor shape",
            ));
        }
        let mut extent = 1usize;
        for i in 0..4 {
            if strides[i] == 0
                || strides[i] > 0x3fff_ffff
                || (shape[i] - 1) > (0x3fff_ffff - extent) / strides[i]
            {
                return Err(platform_error(
                    ErrorCode::OutOfBounds,
                    "Invalid image tensor extent",
                ));
            }
            extent += (shape[i] - 1) * strides[i];
        }
        let p = UnpackParams {
            w: shape[3] as u32,
            h: shape[2] as u32,
            sc: strides[1] as u32,
            sy: strides[2] as u32,
            sx: strides[3] as u32,
            half_type: u32::from(view.tensor().data_type == CoreMlDataType::Float16),
        };
        let mut guard = self
            .shared
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if guard.packing {
            return Err(platform_error(
                ErrorCode::NotReady,
                "Pack ticket must finish before reusing scratch",
            ));
        }
        let ctx = &self.shared.context;
        let _pool = AutoreleasePool::new();
        let row_bytes = p.w as usize * 4;
        if row_stride < row_bytes || destination.len() / row_stride < p.h as usize {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "Invalid unpack destination",
            ));
        }
        let input_bytes = extent * if p.half_type != 0 { 2 } else { 4 };
        // SAFETY: `ctx.device()` 存活，`view.data()` 至少含 `input_bytes` 字节。
        let mut input_buffer =
            unsafe { borrow_shared_buffer(ctx.device(), view.data(), input_bytes) };
        if input_buffer.is_null() {
            let input = guard.cache.buffer("unpack.input", input_bytes)?;
            // SAFETY: `view.data()` 与 `input.contents` 均至少 `input_bytes` 字节且不重叠。
            unsafe {
                ptr::copy_nonoverlapping(
                    view.data().cast::<u8>(),
                    input.contents.cast::<u8>(),
                    input_bytes,
                );
            }
            input_buffer = input.buffer;
        }
        let total_out_bytes = row_bytes * p.h as usize;
        let mut output_buffer = if row_stride == row_bytes {
            // SAFETY: `ctx.device()` 存活，`destination` 至少含 `total_out_bytes` 字节。
            unsafe {
                borrow_shared_buffer(
                    ctx.device(),
                    destination.as_ptr().cast::<c_void>(),
                    total_out_bytes,
                )
            }
        } else {
            ptr::null_mut()
        };
        let mut copied_output: *mut c_void = ptr::null_mut();
        if output_buffer.is_null() {
            let output = guard.cache.buffer("unpack.output", total_out_bytes)?;
            output_buffer = output.buffer;
            copied_output = output.contents;
        }
        let bad = guard.cache.buffer("unpack.bad", 4)?;
        // SAFETY: `bad.contents` 指向 4 字节对齐的共享缓冲。
        unsafe { *bad.contents.cast::<u32>() = 0 };

        let pipeline = ctx.compute_pipeline("unpack")?;
        let batch = MetalCommandBatch::create(ctx, Some("highprecision unpack"))?;
        batch.append(
            |command| {
                let buffers = [input_buffer, output_buffer, bad.buffer];
                let dispatch = ComputeDispatch {
                    pipeline,
                    textures: &[],
                    constants: (&raw const p).cast::<c_void>(),
                    constants_size: core::mem::size_of::<UnpackParams>(),
                    width: p.w as usize,
                    height: p.h as usize,
                    buffers: &buffers,
                };
                // SAFETY: `command`、`pipeline` 与 `buffers` 均存活且属于同一设备。
                unsafe { encode_compute(command, &dispatch) }
            },
            true,
        )?;

        // SAFETY: GPU 命令已完成，`bad.contents` 含 1 个 `u32`。
        let bad_flag = unsafe { *bad.contents.cast::<u32>() };
        if bad_flag != 0 {
            return Err(platform_error(
                ErrorCode::InvalidFormat,
                "Non-finite image tensor",
            ));
        }
        if !copied_output.is_null() {
            for y in 0..p.h as usize {
                // SAFETY: `copied_output` 含 `total_out_bytes` 字节，`y * row_bytes` 在界内。
                let row_ptr = unsafe { copied_output.cast::<u8>().add(y * row_bytes) };
                // SAFETY: `row_ptr` 指向已完成 GPU 写入的 `row_bytes` 字节。
                let src = unsafe { core::slice::from_raw_parts(row_ptr, row_bytes) };
                destination[y * row_stride..y * row_stride + row_bytes].copy_from_slice(src);
            }
        }
        Ok(())
    }

    /// 将 Core ML 输出视图解包为新分配的 BGRA8 [`ImageBuffer`]。
    ///
    /// # Errors
    ///
    /// 同 [`Self::unpack_to`]。
    pub fn unpack(&self, view: &CoreMlOutputView<'_>) -> Result<ImageBuffer> {
        let shape = &view.tensor().shape;
        if shape.len() != 4
            || shape[2] == 0
            || shape[3] == 0
            || shape[2] > 16384
            || shape[3] > 16384
        {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "Invalid unpack shape",
            ));
        }
        let d = ImageDescriptor {
            width: shape[3] as u32,
            height: shape[2] as u32,
            sample: SampleType::Unorm8,
            channels: ChannelOrder::Bgra,
            bits_per_sample: 8,
            has_alpha: true,
            valid_region: Rect {
                x: 0,
                y: 0,
                width: shape[3] as u32,
                height: shape[2] as u32,
            },
            ..ImageDescriptor::default()
        };
        let mut image = ImageBuffer::allocate(d)?;
        let stride = image.row_stride;
        self.unpack_to(view, &mut image.pixels, stride)?;
        Ok(image)
    }
}
