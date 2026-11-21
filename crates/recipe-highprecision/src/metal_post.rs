// SPDX-License-Identifier: LicenseRef-Proprietary

//! `HighPrecision` 原生 Metal 后处理（warp 与 blend）。

use core::ffi::c_void;
use core::ptr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use pano_contracts::{ChannelOrder, SampleType, SeamColumnRoi};
use pano_core::{Error, ErrorCode, Result, Status, domain};
use pano_provider_host::ImageSpan;
use pano_provider_metal::{
    AutoreleasePool, ComputeDispatch, MappedBuffer, MetalCommandBatch, MetalContext, MetalObject,
    MetalResourceCache, borrow_shared_buffer, encode_compute,
};

use crate::models::ImageTensors;
use crate::post_process::{blend_kernel_taps, blend_row_ramp, repair_kernel_taps};
use crate::temporal::Flows;

const SOURCE: &str = include_str!("../shaders/metal_post.metal");
const PLANE: usize = 768 * 96;

/// 接收打包后的 GPU 图像缓冲并在给定命令缓冲中编码融合步骤的回调。
pub type ImageConsumer<'a> =
    dyn FnMut(&MetalContext, MetalObject, &[MetalObject; 2]) -> Status + 'a;
/// 产生两张已校正 GPU 图像缓冲并调用 [`ImageConsumer`] 编码、提交与等待的生产者。
pub type ImageProducer<'a> = dyn Fn(&mut ImageConsumer<'_>) -> Status + 'a;

#[derive(Clone, Copy, Debug)]
#[repr(C)]
struct Params {
    w: u32,
    h: u32,
    slot: u32,
    axis: u32,
    taps: u32,
    col_begin: u32,
    col_count: u32,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            w: 768,
            h: 96,
            slot: 0,
            axis: 0,
            taps: 0,
            col_begin: 0,
            col_count: 0,
        }
    }
}

fn platform_error(code: ErrorCode, message: impl Into<String>) -> Error {
    Error::new(domain::PLATFORM, code, message)
}

fn null_buffer() -> MappedBuffer {
    MappedBuffer {
        buffer: ptr::null_mut(),
        contents: ptr::null_mut(),
    }
}

struct State {
    ctx: MetalContext,
    cache: MetalResourceCache,
}

impl State {
    fn buffer(&mut self, key: &str, bytes: usize) -> Result<MappedBuffer> {
        self.cache.buffer(key, bytes)
    }

    fn dispatch(
        &self,
        command: MetalObject,
        name: &str,
        p: Params,
        buffers: &[MetalObject],
    ) -> Status {
        let pipeline = self.ctx.compute_pipeline(name)?;
        let dispatch_width = if p.col_count != 0 {
            p.col_count as usize
        } else {
            p.w as usize
        };
        let d = ComputeDispatch {
            pipeline,
            textures: &[],
            constants: (&raw const p).cast::<c_void>(),
            constants_size: core::mem::size_of::<Params>(),
            width: dispatch_width,
            height: p.h as usize,
            buffers,
        };
        // SAFETY: `command`、`pipeline` 与 `buffers` 均存活且属于同一设备。
        unsafe { encode_compute(command, &d) }
    }

    fn upload_f32(&mut self, name: &str, data: &[f32]) -> Result<MetalObject> {
        let bytes = core::mem::size_of_val(data);
        let b = self.buffer(name, bytes)?;
        // SAFETY: `b.contents` 分配了 `bytes` 字节，与 `data` 不重叠。
        unsafe {
            ptr::copy_nonoverlapping(data.as_ptr().cast::<u8>(), b.contents.cast::<u8>(), bytes);
        }
        Ok(b.buffer)
    }

    fn image(&mut self, name: &str, image: ImageSpan<'_>) -> Result<MetalObject> {
        let w = image.descriptor.width as usize;
        let h = image.descriptor.height as usize;
        let bytes = w * h * 4;
        if image.row_stride == w * 4 {
            // SAFETY: `ctx.device()` 存活，`image.data` 覆盖 `bytes` 字节。
            let b = unsafe {
                borrow_shared_buffer(
                    self.ctx.device(),
                    image.data.as_ptr().cast::<c_void>(),
                    bytes,
                )
            };
            if !b.is_null() {
                return Ok(b);
            }
        }
        let b = self.buffer(name, bytes)?;
        let row_bytes = w * 4;
        for y in 0..h {
            let src = &image.row(y)[..row_bytes];
            // SAFETY: `b.contents` 分配了 `bytes` 字节，`y * row_bytes` 在界内。
            let dst = unsafe { b.contents.cast::<u8>().add(y * row_bytes) };
            // SAFETY: 源与目标不重叠。
            unsafe { ptr::copy_nonoverlapping(src.as_ptr(), dst, row_bytes) };
        }
        Ok(b.buffer)
    }

    fn validate(images: &[ImageSpan<'_>; 2], masks: &ImageTensors) -> Status {
        for s in 0..2 {
            images[s].validate()?;
            let d = &images[s].descriptor;
            if d.width < 2
                || d.height < 2
                || d.width > 16384
                || d.height > 16384
                || d.channels != ChannelOrder::Bgra
                || d.sample != SampleType::Unorm8
                || d.bits_per_sample != 8
                || masks[s].len() != PLANE * 3
            {
                return Err(platform_error(
                    ErrorCode::InvalidArgument,
                    "Invalid Metal post input",
                ));
            }
            for &v in &masks[s] {
                if !v.is_finite() || !(-0.000_001f32..=1.000_001f32).contains(&v) {
                    return Err(platform_error(
                        ErrorCode::InvalidArgument,
                        "Invalid Metal post mask range",
                    ));
                }
            }
        }
        if images[0].descriptor != images[1].descriptor {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "Mismatched Metal post images",
            ));
        }
        Ok(())
    }

    fn destination(
        &mut self,
        key: &str,
        dst: &mut [u8],
        stride: usize,
        images: &[ImageSpan<'_>; 2],
        independent: bool,
    ) -> Result<MappedBuffer> {
        let w = images[0].descriptor.width as usize;
        let h = images[0].descriptor.height as usize;
        let bytes = w * h * 4;
        let mut separate = independent;
        let a = dst.as_ptr().addr();
        for input in images {
            let b = input.data.as_ptr().addr();
            let input_bytes = input.row_stride * (h - 1) + w * 4;
            separate &= if a >= b {
                a - b >= input_bytes
            } else {
                b - a >= bytes
            };
        }
        if separate && stride == w * 4 {
            // SAFETY: `ctx.device()` 存活，`dst` 至少含 `bytes` 字节。
            let borrowed = unsafe {
                borrow_shared_buffer(self.ctx.device(), dst.as_ptr().cast::<c_void>(), bytes)
            };
            if !borrowed.is_null() {
                return Ok(MappedBuffer {
                    buffer: borrowed,
                    contents: dst.as_mut_ptr().cast::<c_void>(),
                });
            }
        }
        self.buffer(key, bytes)
    }

    fn copy_output(b: &MappedBuffer, dst: &mut [u8], stride: usize, w: usize, h: usize) {
        if ptr::eq(b.contents.cast::<u8>().cast_const(), dst.as_ptr()) {
            return;
        }
        let row_bytes = w * 4;
        for y in 0..h {
            // SAFETY: `b.contents` 含 `w * h * 4` 字节，`y * row_bytes` 在界内。
            let row_ptr = unsafe { b.contents.cast::<u8>().add(y * row_bytes) };
            // SAFETY: `row_ptr` 指向 `row_bytes` 字节的已完成 GPU 输出。
            let src = unsafe { core::slice::from_raw_parts(row_ptr, row_bytes) };
            dst[y * stride..y * stride + row_bytes].copy_from_slice(src);
        }
    }
}

/// `HighPrecision` 原生 Metal 后处理器。
#[derive(Clone)]
pub struct MetalPost {
    state: Arc<Mutex<State>>,
    column_roi: Arc<AtomicU64>,
}

impl core::fmt::Debug for MetalPost {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("MetalPost").finish_non_exhaustive()
    }
}

impl MetalPost {
    /// 创建并初始化 [`MetalPost`]。
    ///
    /// # Errors
    ///
    /// 当 Metal 不可用或着色器编译失败时返回错误。
    pub fn create() -> Result<Self> {
        let ctx = MetalContext::new();
        ctx.initialize(SOURCE, false)?;
        let cache = MetalResourceCache::new(&ctx);
        Ok(Self {
            state: Arc::new(Mutex::new(State { ctx, cache })),
            column_roi: Arc::new(AtomicU64::new(SeamColumnRoi::full().pack())),
        })
    }

    /// 设置下一次 `blend` / `blend_produced` 的高分辨局部列窗口。
    pub fn set_column_roi(&self, roi: SeamColumnRoi) {
        self.column_roi.store(roi.pack(), Ordering::Release);
    }

    /// 读取当前生效的高分辨局部列窗口。
    #[must_use]
    pub fn column_roi(&self) -> SeamColumnRoi {
        SeamColumnRoi::unpack(self.column_roi.load(Ordering::Acquire))
    }

    /// 在 GPU 上执行 `warp` 后处理，将对齐后的两张图写入 `output`，并返回对齐后的两张遮罩张量。
    ///
    /// # Errors
    ///
    /// 当输入图像/光流/遮罩/输出缓冲非法或 GPU 执行失败时返回错误。
    #[expect(
        clippy::needless_pass_by_value,
        reason = "调用方直接构造 [&mut [u8]; 2] 传入两个独立写切片"
    )]
    pub fn warp(
        &self,
        images: &[ImageSpan<'_>; 2],
        flows: &Flows,
        masks: &ImageTensors,
        output: [&mut [u8]; 2],
        strides: [usize; 2],
    ) -> Result<ImageTensors> {
        let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let s = &mut *guard;
        State::validate(images, masks)?;
        let w = images[0].descriptor.width as usize;
        let h = images[0].descriptor.height as usize;
        for i in 0..2 {
            if flows[i].len() != PLANE * 2 || strides[i] < w * 4 || output[i].len() / strides[i] < h
            {
                return Err(platform_error(
                    ErrorCode::InvalidArgument,
                    "Invalid Metal warp output/flow",
                ));
            }
            for &f in &flows[i] {
                if !f.is_finite() || f.abs() > 1e6f32 {
                    return Err(platform_error(
                        ErrorCode::InvalidArgument,
                        "Invalid Metal warp coordinate",
                    ));
                }
            }
        }
        let _pool = AutoreleasePool::new();
        let a = output[0].as_ptr().addr();
        let b = output[1].as_ptr().addr();
        let independent = if a >= b {
            a - b >= strides[1] * h
        } else {
            b - a >= strides[0] * h
        };

        let mut faded = [null_buffer(); 2];
        let mut cleared = [null_buffer(); 2];
        let mut binary = [null_buffer(); 2];
        let mut eroded = [null_buffer(); 2];
        let mut repair = [null_buffer(); 2];
        let mut mid = [null_buffer(); 2];
        let mut blurred = [null_buffer(); 2];
        let mut repaired = [null_buffer(); 2];
        let mut out_mask = [null_buffer(); 2];
        let mut out_image = [null_buffer(); 2];
        let mut flow_buf = [ptr::null_mut(); 2];
        let mut mask_buf = [ptr::null_mut(); 2];
        let mut in_image = [ptr::null_mut(); 2];

        for i in 0..2 {
            faded[i] = s.buffer(&format!("warp.{i}.0"), PLANE * 3 * 4)?;
            cleared[i] = s.buffer(&format!("warp.{i}.1"), PLANE * 3 * 4)?;
            binary[i] = s.buffer(&format!("warp.{i}.2"), PLANE * 3 * 4)?;
            eroded[i] = s.buffer(&format!("warp.{i}.3"), PLANE * 3 * 4)?;
            repair[i] = s.buffer(&format!("warp.{i}.4"), PLANE * 3 * 4)?;
            mid[i] = s.buffer(&format!("warp.{i}.5"), PLANE * 3 * 4)?;
            blurred[i] = s.buffer(&format!("warp.{i}.6"), PLANE * 3 * 4)?;
            repaired[i] = s.buffer(&format!("warp.{i}.7"), PLANE * 3 * 4)?;
            out_mask[i] = s.buffer(&format!("warp.{i}.8"), PLANE * 3 * 4)?;
            out_image[i] = s.destination(
                &format!("warp.image.{i}"),
                output[i],
                strides[i],
                images,
                independent,
            )?;
            flow_buf[i] = s.upload_f32(&format!("flow.{i}"), &flows[1 - i])?;
            mask_buf[i] = s.upload_f32(&format!("mask.{i}"), &masks[i])?;
            in_image[i] = s.image(&format!("warp.input.{i}"), images[i])?;
        }
        let taps = repair_kernel_taps();
        let t_buf = s.upload_f32("repair.taps", &taps)?;

        let batch = MetalCommandBatch::create(&s.ctx, Some("highprecision metal warp"))?;
        batch.append(
            |cmd| {
                for i in 0..2 {
                    s.dispatch(
                        cmd,
                        "initialize",
                        Params {
                            w: 768,
                            h: 96,
                            slot: i as u32,
                            axis: 0,
                            taps: 0,
                            ..Params::default()
                        },
                        &[flow_buf[i], mask_buf[i], faded[i].buffer, cleared[i].buffer],
                    )?;
                    s.dispatch(
                        cmd,
                        "sampleMask",
                        Params {
                            w: 768,
                            h: 96,
                            slot: i as u32,
                            axis: 1,
                            taps: 0,
                            ..Params::default()
                        },
                        &[faded[i].buffer, cleared[i].buffer, binary[i].buffer],
                    )?;
                    s.dispatch(
                        cmd,
                        "erode",
                        Params::default(),
                        &[binary[i].buffer, eroded[i].buffer],
                    )?;
                }
                for i in 0..2 {
                    s.dispatch(
                        cmd,
                        "repair",
                        Params {
                            w: 768,
                            h: 1,
                            slot: i as u32,
                            axis: 0,
                            taps: 0,
                            ..Params::default()
                        },
                        &[
                            eroded[0].buffer,
                            eroded[1].buffer,
                            cleared[i].buffer,
                            repair[i].buffer,
                        ],
                    )?;
                    s.dispatch(
                        cmd,
                        "blur",
                        Params {
                            w: 768,
                            h: 96,
                            slot: 2,
                            axis: 0,
                            taps: 9,
                            ..Params::default()
                        },
                        &[repair[i].buffer, t_buf, mid[i].buffer],
                    )?;
                    s.dispatch(
                        cmd,
                        "blur",
                        Params {
                            w: 768,
                            h: 96,
                            slot: 2,
                            axis: 1,
                            taps: 9,
                            ..Params::default()
                        },
                        &[mid[i].buffer, t_buf, blurred[i].buffer],
                    )?;
                    s.dispatch(
                        cmd,
                        "repairedFlow",
                        Params::default(),
                        &[faded[i].buffer, blurred[i].buffer, repaired[i].buffer],
                    )?;
                    s.dispatch(
                        cmd,
                        "sampleMask",
                        Params::default(),
                        &[repaired[i].buffer, cleared[i].buffer, out_mask[i].buffer],
                    )?;
                    s.dispatch(
                        cmd,
                        "warpImage",
                        Params {
                            w: w as u32,
                            h: h as u32,
                            slot: 0,
                            axis: 0,
                            taps: 0,
                            ..Params::default()
                        },
                        &[repaired[i].buffer, in_image[i], out_image[i].buffer],
                    )?;
                }
                Ok(())
            },
            true,
        )?;

        let mut result: ImageTensors = [Vec::new(), Vec::new()];
        for i in 0..2 {
            // SAFETY: `out_mask[i]` 含 `PLANE * 3` 个 `f32` 且 GPU 已完成写入。
            let mask_slice = unsafe {
                core::slice::from_raw_parts(out_mask[i].contents.cast::<f32>(), PLANE * 3)
            };
            result[i] = mask_slice.to_vec();
            State::copy_output(&out_image[i], output[i], strides[i], w, h);
        }
        Ok(result)
    }

    /// 在 GPU 上执行 `blend` 后处理，将融合图像写入 `output`。
    ///
    /// # Errors
    ///
    /// 当输入图像/遮罩/输出缓冲非法或 GPU 执行失败时返回错误。
    pub fn blend(
        &self,
        images: &[ImageSpan<'_>; 2],
        masks: &ImageTensors,
        output: &mut [u8],
        stride: usize,
    ) -> Status {
        self.blend_impl(images, masks, output, stride, None)
    }

    /// 使用外部生产者提供的已校正 GPU 图像缓冲执行 `blend` 后处理。
    ///
    /// # Errors
    ///
    /// 当输入非法、生产者未调用消费者回调或 GPU 执行失败时返回错误。
    pub fn blend_produced(
        &self,
        source_images: &[ImageSpan<'_>; 2],
        masks: &ImageTensors,
        output: &mut [u8],
        stride: usize,
        producer: &ImageProducer<'_>,
    ) -> Status {
        self.blend_impl(source_images, masks, output, stride, Some(producer))
    }

    fn blend_impl(
        &self,
        images: &[ImageSpan<'_>; 2],
        masks: &ImageTensors,
        output: &mut [u8],
        stride: usize,
        producer: Option<&ImageProducer<'_>>,
    ) -> Status {
        let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let s = &mut *guard;
        State::validate(images, masks)?;
        let w = images[0].descriptor.width as usize;
        let h = images[0].descriptor.height as usize;
        if stride < w * 4 || output.len() / stride < h {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "Invalid Metal blend output",
            ));
        }
        let roi = self.column_roi();
        if roi.is_skip() {
            return Ok(());
        }
        let (col_begin, col_count) = if roi.col_count > 0 && (roi.col_count as usize) < w {
            (roi.col_begin % w as u32, roi.col_count)
        } else {
            (0, 0)
        };
        let _pool = AutoreleasePool::new();
        let out = s.destination("blend.output", output, stride, images, true)?;
        let ctx_clone = s.ctx.clone();

        let mut encoded = false;
        let mut encode =
            |context: &MetalContext, cmd: MetalObject, supplied: &[MetalObject; 2]| -> Status {
                if encoded || cmd.is_null() || context.device() != s.ctx.device() {
                    return Err(platform_error(
                        ErrorCode::InvalidArgument,
                        "Invalid Metal blend producer command/device",
                    ));
                }
                encoded = true;
                let mut e = [null_buffer(); 2];
                let mut images_gpu = [ptr::null_mut(); 2];
                for i in 0..2 {
                    e[i] = s.buffer(&format!("blend.erode.{i}"), PLANE * 3 * 4)?;
                    let m = s.upload_f32(&format!("blend.mask.{i}"), &masks[i])?;
                    s.dispatch(cmd, "erode", Params::default(), &[m, e[i].buffer])?;
                    if producer.is_some() {
                        if supplied[i].is_null() {
                            return Err(platform_error(
                                ErrorCode::InvalidArgument,
                                "Missing Metal blend producer buffer",
                            ));
                        }
                        images_gpu[i] = supplied[i];
                    } else {
                        images_gpu[i] = s.image(&format!("blend.input.{i}"), images[i])?;
                    }
                }
                let weight = s.buffer("blend.weight", PLANE * 3 * 4)?;
                let mid = s.buffer("blend.mid", PLANE * 3 * 4)?;
                let blur = s.buffer("blend.blur", PLANE * 3 * 4)?;
                let ramp = blend_row_ramp();
                let r = s.upload_f32("blend.ramp", &ramp)?;
                let taps = blend_kernel_taps();
                let t = s.upload_f32("blend.taps", &taps)?;
                s.dispatch(
                    cmd,
                    "weight",
                    Params::default(),
                    &[e[0].buffer, e[1].buffer, r, weight.buffer],
                )?;
                s.dispatch(
                    cmd,
                    "blur",
                    Params {
                        w: 768,
                        h: 96,
                        slot: 3,
                        axis: 0,
                        taps: 3,
                        ..Params::default()
                    },
                    &[weight.buffer, t, mid.buffer],
                )?;
                s.dispatch(
                    cmd,
                    "blur",
                    Params {
                        w: 768,
                        h: 96,
                        slot: 3,
                        axis: 1,
                        taps: 3,
                        ..Params::default()
                    },
                    &[mid.buffer, t, blur.buffer],
                )?;
                s.dispatch(
                    cmd,
                    "blendImage",
                    Params {
                        w: w as u32,
                        h: h as u32,
                        slot: 0,
                        axis: 0,
                        taps: 0,
                        col_begin,
                        col_count,
                    },
                    &[blur.buffer, images_gpu[0], images_gpu[1], out.buffer],
                )
            };

        if let Some(prod) = producer {
            prod(&mut encode)?;
            if !encoded {
                return Err(platform_error(
                    ErrorCode::InvalidArgument,
                    "Metal blend producer did not encode images",
                ));
            }
        } else {
            let batch = MetalCommandBatch::create(&ctx_clone, Some("highprecision metal blend"))?;
            batch.append(
                |cmd| encode(&ctx_clone, cmd, &[ptr::null_mut(), ptr::null_mut()]),
                true,
            )?;
        }
        State::copy_output(&out, output, stride, w, h);
        Ok(())
    }
}
