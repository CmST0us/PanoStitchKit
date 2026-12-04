// SPDX-License-Identifier: LicenseRef-Proprietary

//! NVDEC 解码器的驱动实现。
//!
//! 回调状态用 `Box<CallbackState>` 固定在堆上，`pUserData` 指向它；parser 与 decoder
//! 都由 [`Decoder`] 持有并在析构时按序销毁，回调不会活过状态本身。

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use pano_contracts::P010Buffer;
use pano_core::{Error, ErrorCode, MediaTime, Result, Status, domain};
use pano_sys_nvidia as sys;

use super::HevcDecoderConfig;
use crate::CudaResourcePool;
use crate::context::CudaContext;
use crate::cuda_api::check_cuda;
use crate::resource_pool::{CudaPlane, CudaPlanes};
use pano_contracts::ImageSurface;
use pano_video::{QueuedDecodedFrame, p010_descriptor};

/// parser 的重排序窗口上限。HEVC 的 DPB 最多 16 张，这里给驱动足够的周转空间。
const MAX_DECODE_SURFACES: u32 = 20;
/// 容纳已解码队列、重排序窗口和流水线在途的帧。满时在 map 前报错，不能卡在驱动里。
const OUTPUT_SURFACES: usize = pano_video::MAX_PENDING_FRAMES + MAX_DECODE_SURFACES as usize;

fn io_error(message: impl Into<String>) -> Error {
    Error::new(domain::PLATFORM, ErrorCode::IoError, message)
}

fn unsupported(message: impl Into<String>) -> Error {
    Error::new(domain::PLATFORM, ErrorCode::Unsupported, message)
}

#[derive(Clone, Copy)]
struct Timing {
    presentation_time: MediaTime,
    duration: MediaTime,
}

/// 已发布的解码面可以比 parser 或解码会话活得更久。
struct DecodeHandle {
    context: Arc<CudaContext>,
    raw: sys::CUvideodecoder,
    lock: sys::CUvideoctxlock,
    mapped: AtomicUsize,
}

// SAFETY: 句柄发布后不可变。NVDEC 的 ctxlock 保护编解码，map/unmap 使用同一个 CUDA 上下文。
unsafe impl Send for DecodeHandle {}
// SAFETY: 只有解析线程提交解码，各只读面只由自己的租约 unmap 一次。
unsafe impl Sync for DecodeHandle {}

impl Drop for DecodeHandle {
    fn drop(&mut self) {
        if let Some(cuvid) = &self.context.api().cuvid
            && let Ok(_guard) = self.context.enter()
        {
            if !self.raw.is_null() {
                // SAFETY: 最后一个映射已释放，且有效句柄只析构一次。
                unsafe { cuvid.cuvidDestroyDecoder(self.raw) };
            }
            if !self.lock.is_null() {
                // SAFETY: 此锁专属的 decoder 已销毁。
                unsafe { cuvid.cuvidCtxLockDestroy(self.lock) };
            }
        }
    }
}

struct MappedFrame {
    decoder: Arc<DecodeHandle>,
    pointer: sys::CUdeviceptr,
}

impl Drop for MappedFrame {
    fn drop(&mut self) {
        if let Some(cuvid) = &self.decoder.context.api().cuvid
            && let Ok(_guard) = self.decoder.context.enter()
        {
            // SAFETY: 此守卫独占一次成功的 mapping，decoder 仍由 Arc 持有。
            unsafe { cuvid.cuvidUnmapVideoFrame64(self.decoder.raw, self.pointer) };
        }
        self.decoder.mapped.fetch_sub(1, Ordering::Release);
    }
}

/// 回调共享的状态。只被提交线程访问（驱动在 `cuvidParseVideoData` 内同步回调）。
struct CallbackState {
    context: Arc<CudaContext>,
    config: HevcDecoderConfig,
    decoder: Option<Arc<DecodeHandle>>,
    /// 已按码流建立的解码面数。sequence 回调返回值要告诉 parser 实际用了几张。
    decode_surfaces: u32,
    ten_bit: bool,
    width: u32,
    height: u32,
    /// 编码高度。色度面基址按它对齐，不能用显示高度。
    coded_height: u32,
    /// 时间随标识走：pts 字段当标识符用，真正的时间由这张表带过去。
    pending: BTreeMap<i64, Timing>,
    completed: Vec<QueuedDecodedFrame>,
    device_pool: Option<Arc<CudaResourcePool>>,
    output_stream: sys::CUstream,
    failure: Option<String>,
}

impl CallbackState {
    fn fail(&mut self, message: impl Into<String>) -> i32 {
        if self.failure.is_none() {
            self.failure = Some(message.into());
        }
        0
    }

    fn create_decoder(&mut self, format: &sys::CUVIDEOFORMAT) -> i32 {
        let Some(cuvid) = &self.context.api().cuvid else {
            return self.fail("没有 NVDEC");
        };
        if format.codec != sys::cudaVideoCodec_HEVC
            || format.chroma_format != sys::cudaVideoChromaFormat_420
            || format.bit_depth_luma_minus8 != format.bit_depth_chroma_minus8
        {
            return self.fail("码流不是 4:2:0 HEVC");
        }
        let ten_bit = match format.bit_depth_luma_minus8 {
            0 => false,
            2 => true,
            _ => return self.fail("只支持 8 bit 或 10 bit"),
        };
        let display = &format.display_area;
        let width = (display.right - display.left).max(0) as u32;
        let height = (display.bottom - display.top).max(0) as u32;
        if width == 0 || height == 0 || width % 2 != 0 || height % 2 != 0 {
            return self.fail("码流的显示尺寸非法");
        }
        let surfaces = u32::from(format.min_num_decode_surfaces).max(1);
        if self.decoder.is_none() {
            let coded_width = sys::tcu_ulong::from(format.coded_width);
            let coded_height = sys::tcu_ulong::from(format.coded_height);
            let mut info = sys::CUVIDDECODECREATEINFO {
                ulWidth: coded_width,
                ulHeight: coded_height,
                ulNumDecodeSurfaces: sys::tcu_ulong::from(surfaces),
                CodecType: sys::cudaVideoCodec_HEVC,
                ChromaFormat: sys::cudaVideoChromaFormat_420,
                ulCreationFlags: sys::tcu_ulong::from(sys::cudaVideoCreate_PreferCUVID),
                bitDepthMinus8: sys::tcu_ulong::from(format.bit_depth_luma_minus8),
                ulMaxWidth: coded_width,
                ulMaxHeight: coded_height,
                OutputFormat: if ten_bit {
                    sys::cudaVideoSurfaceFormat_P016
                } else {
                    sys::cudaVideoSurfaceFormat_NV12
                },
                DeinterlaceMode: sys::cudaVideoDeinterlaceMode_Weave,
                ulTargetWidth: sys::tcu_ulong::from(width),
                ulTargetHeight: sys::tcu_ulong::from(height),
                ulNumOutputSurfaces: if self.device_pool.is_some() {
                    OUTPUT_SURFACES as _
                } else {
                    2
                },
                ..Default::default()
            };
            info.display_area.left = display.left as i16;
            info.display_area.top = display.top as i16;
            info.display_area.right = display.right as i16;
            info.display_area.bottom = display.bottom as i16;
            let _guard = match self.context.enter() {
                Ok(guard) => guard,
                Err(error) => return self.fail(error.message().to_owned()),
            };
            let mut handle = DecodeHandle {
                context: self.context.clone(),
                raw: core::ptr::null_mut(),
                lock: core::ptr::null_mut(),
                mapped: AtomicUsize::new(0),
            };
            // SAFETY: 有效 CUDA 上下文及空句柄槽，成功后由 handle 托管。
            let status =
                unsafe { cuvid.cuvidCtxLockCreate(&raw mut handle.lock, self.context.raw()) };
            if let Err(error) = check_cuda(&self.context.api().cuda, status, "cuvidCtxLockCreate") {
                return self.fail(error.message().to_owned());
            }
            info.vidLock = handle.lock;
            // SAFETY: info 已初始化，decoder 与 ctxlock 一直存活到最后一份映射释放。
            let status = unsafe { cuvid.cuvidCreateDecoder(&raw mut handle.raw, &raw mut info) };
            if let Err(error) = check_cuda(&self.context.api().cuda, status, "cuvidCreateDecoder") {
                return self.fail(error.message().to_owned());
            }
            self.decoder = Some(Arc::new(handle));
            self.decode_surfaces = surfaces;
            self.ten_bit = ten_bit;
            self.width = width;
            self.height = height;
            self.coded_height = format.coded_height;
        } else if ten_bit != self.ten_bit || width != self.width || height != self.height {
            // 流中途改几何/位深：如实失败，让上层按 FormatChanged 重建会话。
            return self.fail("NVDEC 不支持流中途改变几何或位深");
        }
        // 返回值 > 1 时 parser 按它调整 DPB 周转。
        (self.decode_surfaces as i32).max(1)
    }

    /// 将映射的设备面发布给消费者；主机解码 API 在自己的调用内完成读回。
    fn display(&mut self, info: &sys::CUVIDPARSERDISPINFO) -> i32 {
        let Some(cuvid) = &self.context.api().cuvid else {
            return self.fail("没有 NVDEC");
        };
        let Some(decoder) = self.decoder.as_ref() else {
            return self.fail("display 回调先于解码器建立");
        };
        if decoder.mapped.load(Ordering::Acquire) >= OUTPUT_SURFACES {
            return self.fail("NVDEC 映射面已用尽，消费者仍持有之前的帧");
        }
        let Some(timing) = self.pending.remove(&info.timestamp) else {
            return self.fail("NVDEC 返回了未知或重复的帧标识");
        };
        let mut params = sys::CUVIDPROCPARAMS {
            progressive_frame: info.progressive_frame,
            output_stream: self.output_stream,
            second_field: 0,
            top_field_first: info.top_field_first,
            unpaired_field: 0,
            ..Default::default()
        };
        let mut pointer: sys::CUdeviceptr = 0;
        let mut pitch: u32 = 0;
        let _guard = match self.context.enter() {
            Ok(guard) => guard,
            Err(error) => return self.fail(error.message().to_owned()),
        };
        // SAFETY: decoder 有效；params 清零并填写；pointer/pitch 是本地变量。
        let status = unsafe {
            cuvid.cuvidMapVideoFrame64(
                decoder.raw,
                info.picture_index,
                &raw mut pointer,
                &raw mut pitch,
                &raw mut params,
            )
        };
        if let Err(error) = check_cuda(&self.context.api().cuda, status, "cuvidMapVideoFrame") {
            return self.fail(error.message().to_owned());
        }
        decoder.mapped.fetch_add(1, Ordering::Relaxed);
        let mapped = MappedFrame {
            decoder: decoder.clone(),
            pointer,
        };
        let read = if let Some(pool) = &self.device_pool {
            self.publish_device_frame(pool, mapped, pitch as usize)
                .map(|surface| QueuedDecodedFrame {
                    surface,
                    ..Default::default()
                })
        } else {
            self.read_frame(pointer, pitch as usize)
                .map(|host| QueuedDecodedFrame {
                    host: Some(Arc::new(host)),
                    ..Default::default()
                })
        };
        match read {
            Ok(frame) => {
                self.completed.push(QueuedDecodedFrame {
                    presentation_time: timing.presentation_time,
                    duration: timing.duration,
                    ..frame
                });
                1
            }
            Err(error) => self.fail(error.message().to_owned()),
        }
    }

    fn publish_device_frame(
        &self,
        pool: &Arc<CudaResourcePool>,
        mapped: MappedFrame,
        pitch: usize,
    ) -> Result<ImageSurface> {
        if !self.ten_bit || pitch < self.width as usize * 2 || self.height > self.coded_height {
            self.context.synchronize_stream(self.output_stream)?;
            return Err(io_error("NVDEC P016 映射布局不匹配"));
        }
        let plane = |pointer, height| CudaPlane {
            pointer,
            row_stride: pitch,
            height,
            bytes: pitch * height as usize,
        };
        let planes = CudaPlanes {
            luma: plane(mapped.pointer, self.height),
            chroma: plane(
                mapped.pointer + (pitch * self.coded_height as usize) as u64,
                self.height / 2,
            ),
        };
        let ready = crate::context::CudaEvent::record(&self.context, self.output_stream).or_else(
            |error| {
                // Without a recorded marker the mapping must be drained before returning it.
                self.context.synchronize_stream(self.output_stream)?;
                Err(error)
            },
        )?;
        // SAFETY: ready follows NVDEC postprocessing. The mapping retains the decoder and
        // its output surface until both this recording and every leased reader have finished.
        let lease = unsafe { pool.publish_mapped(planes, ready, mapped) }?;
        Ok(ImageSurface::new(
            p010_descriptor(self.width, self.height),
            lease,
        ))
    }

    /// 把映射出的 NV12/P016 面拷回主机并统一成 P010。
    fn read_frame(&self, pointer: sys::CUdeviceptr, pitch: usize) -> Result<P010Buffer> {
        let width = self.width as usize;
        let height = self.height as usize;
        if pitch < width * if self.ten_bit { 2 } else { 1 } {
            return Err(io_error("NVDEC 输出面的行跨度小于一行"));
        }
        let mut host = P010Buffer {
            width: self.width,
            height: self.height,
            luma: vec![0_u16; width * height],
            chroma: vec![0_u16; width * (height / 2)],
        };
        let sample_bytes = if self.ten_bit { 2 } else { 1 };
        let row_bytes = width * sample_bytes;
        // 色度面基址 = pitch × 编码高度（不是显示高度）：驱动按 coded 尺寸排布两个
        // 平面，显示裁剪只决定读哪些行。用显示高度会在带 conformance window 的流上
        // 把色度整段读错位。
        let chroma_base = pointer + (pitch * self.coded_height as usize) as u64;
        if self.ten_bit {
            self.copy_plane_16(&mut host.luma, pointer, pitch, row_bytes, height)?;
            self.copy_plane_16(&mut host.chroma, chroma_base, pitch, row_bytes, height / 2)?;
        } else {
            self.copy_plane_8(&mut host.luma, pointer, pitch, width, height)?;
            self.copy_plane_8(&mut host.chroma, chroma_base, pitch, width, height / 2)?;
        }
        Ok(host)
    }

    fn copy_plane_16(
        &self,
        target: &mut [u16],
        source: sys::CUdeviceptr,
        pitch: usize,
        row_bytes: usize,
        rows: usize,
    ) -> Status {
        if row_bytes.checked_mul(rows) != Some(std::mem::size_of_val(target)) {
            return Err(io_error("P010 目标缓冲大小不匹配"));
        }
        self.context.copy_2d(
            target.as_mut_ptr().cast(),
            row_bytes,
            source,
            pitch,
            row_bytes,
            rows,
            false,
        )
    }

    fn copy_plane_8(
        &self,
        target: &mut [u16],
        source: sys::CUdeviceptr,
        pitch: usize,
        width: usize,
        rows: usize,
    ) -> Status {
        if width.checked_mul(rows) != Some(target.len()) {
            return Err(io_error("P010 目标缓冲大小不匹配"));
        }
        let mut packed = vec![0_u8; target.len()];
        self.context.copy_2d(
            packed.as_mut_ptr(),
            width,
            source,
            pitch,
            width,
            rows,
            false,
        )?;
        for (sample, byte) in target.iter_mut().zip(packed) {
            *sample = u16::from(byte) << 8;
        }
        Ok(())
    }
}

unsafe extern "C" fn on_sequence(
    user: *mut core::ffi::c_void,
    format: *mut sys::CUVIDEOFORMAT,
) -> i32 {
    if user.is_null() || format.is_null() {
        return 0;
    }
    // SAFETY: user 指向 Box<CallbackState>，由 Decoder 持有且活过 parser；驱动在提交
    // 线程上同步回调，无并发访问。format 由驱动保证有效。
    let state = unsafe { &mut *user.cast::<CallbackState>() };
    // SAFETY: 同上。
    let format = unsafe { &*format };
    state.create_decoder(format)
}

unsafe extern "C" fn on_decode(
    user: *mut core::ffi::c_void,
    picture: *mut sys::CUVIDPICPARAMS,
) -> i32 {
    if user.is_null() || picture.is_null() {
        return 0;
    }
    // SAFETY: 同 on_sequence。
    let state = unsafe { &mut *user.cast::<CallbackState>() };
    let Some(decoder) = &state.decoder else {
        return state.fail("decode 回调先于解码器建立");
    };
    let Some(cuvid) = &state.context.api().cuvid else {
        return state.fail("没有 NVDEC");
    };
    let _guard = match state.context.enter() {
        Ok(guard) => guard,
        Err(error) => return state.fail(error.message().to_owned()),
    };
    // SAFETY: decoder 有效，picture 由驱动保证有效。
    let status = unsafe { cuvid.cuvidDecodePicture(decoder.raw, picture) };
    match check_cuda(&state.context.api().cuda, status, "cuvidDecodePicture") {
        Ok(()) => 1,
        Err(error) => state.fail(error.message().to_owned()),
    }
}

unsafe extern "C" fn on_display(
    user: *mut core::ffi::c_void,
    info: *mut sys::CUVIDPARSERDISPINFO,
) -> i32 {
    if user.is_null() {
        return 0;
    }
    // SAFETY: 同 on_sequence。
    let state = unsafe { &mut *user.cast::<CallbackState>() };
    if info.is_null() {
        // 空 display 是驱动的 EOS 通知，没有帧要产出。
        return 1;
    }
    // SAFETY: 同上。
    let info = unsafe { &*info };
    state.display(info)
}

/// 探测：建上下文、问 HEVC 4:2:0 10bit 的 caps。
pub(super) fn probe() -> bool {
    let Ok(context) = CudaContext::initialize(0) else {
        return false;
    };
    let Some(cuvid) = &context.api().cuvid else {
        return false;
    };
    let mut caps = sys::CUVIDDECODECAPS {
        eCodecType: sys::cudaVideoCodec_HEVC,
        eChromaFormat: sys::cudaVideoChromaFormat_420,
        nBitDepthMinus8: 2,
        ..Default::default()
    };
    let Ok(_guard) = context.enter() else {
        return false;
    };
    // SAFETY: caps 清零并填写输入字段；上下文已绑定。
    let status = unsafe { cuvid.cuvidGetDecoderCaps(&raw mut caps) };
    status == sys::CUDA_SUCCESS && caps.bIsSupported != 0
}

/// 链接了 NVDEC 的解码器状态。
///
/// 字段顺序就是析构顺序：先销毁 parser（之后不再有回调），再销毁 decoder 与 ctxlock，
/// 最后释放回调状态与上下文。
pub(super) struct Decoder {
    context: Arc<CudaContext>,
    parser: sys::CUvideoparser,
    state: Box<CallbackState>,
    next_id: i64,
    submitted: usize,
    produced: usize,
    eos: bool,
    finished: bool,
    failure: Option<String>,
}

// SAFETY: parser/decoder 句柄不绑定创建线程；所有访问经 &mut self 串行发生，CUDA 上下文
// 由 enter() 按线程绑定，整体移交给另一个线程是安全的。
unsafe impl Send for Decoder {}

impl Decoder {
    pub(super) fn create(context: Arc<CudaContext>, config: &HevcDecoderConfig) -> Result<Self> {
        if context.api().cuvid.is_none() {
            return Err(unsupported(
                context
                    .api()
                    .cuvid_error
                    .clone()
                    .unwrap_or_else(|| "没有 NVDEC".to_owned()),
            ));
        }
        let cuvid = context
            .api()
            .cuvid
            .as_ref()
            .ok_or_else(|| unsupported("没有 NVDEC"))?;
        let mut state = Box::new(CallbackState {
            context: Arc::clone(&context),
            config: config.clone(),
            decoder: None,
            decode_surfaces: 0,
            ten_bit: false,
            width: 0,
            height: 0,
            coded_height: 0,
            pending: BTreeMap::new(),
            completed: Vec::new(),
            device_pool: None,
            output_stream: core::ptr::null_mut(),
            failure: None,
        });
        let mut params = sys::CUVIDPARSERPARAMS {
            CodecType: sys::cudaVideoCodec_HEVC,
            ulMaxNumDecodeSurfaces: MAX_DECODE_SURFACES,
            ulClockRate: 0,
            ulErrorThreshold: 0,
            ulMaxDisplayDelay: 4,
            pUserData: core::ptr::from_mut(state.as_mut()).cast::<core::ffi::c_void>(),
            pfnSequenceCallback: Some(on_sequence),
            pfnDecodePicture: Some(on_decode),
            pfnDisplayPicture: Some(on_display),
            ..Default::default()
        };
        let mut parser: sys::CUvideoparser = core::ptr::null_mut();
        {
            let _guard = context.enter()?;
            // SAFETY: params 清零并填写；pUserData 指向的 state 由本对象持有，析构顺序
            // 保证 parser 先于 state 销毁。
            let status = unsafe { cuvid.cuvidCreateVideoParser(&raw mut parser, &raw mut params) };
            check_cuda(&context.api().cuda, status, "cuvidCreateVideoParser")?;
        }
        Ok(Self {
            context,
            parser,
            state,
            next_id: 1,
            submitted: 0,
            produced: 0,
            eos: false,
            finished: false,
            failure: None,
        })
    }

    pub(super) fn set_device_pool(&mut self, pool: Arc<CudaResourcePool>) -> Status {
        if self.state.output_stream.is_null() {
            self.state.output_stream = self.context.create_stream()?;
        }
        self.state.device_pool = Some(pool);
        Ok(())
    }

    fn fail(&mut self, message: impl Into<String>) -> Error {
        let failure = self.failure.get_or_insert_with(|| message.into());
        io_error(failure.clone())
    }

    fn failed(&self) -> Option<Error> {
        self.failure.clone().map(io_error)
    }

    /// 把回调里攒下的帧与失败搬出来。
    fn harvest(&mut self, completed: &mut Vec<QueuedDecodedFrame>) -> Status {
        self.produced += self.state.completed.len();
        completed.append(&mut self.state.completed);
        if let Some(failure) = self.state.failure.take() {
            return Err(self.fail(failure));
        }
        Ok(())
    }

    fn parse(&mut self, packet: &mut sys::CUVIDSOURCEDATAPACKET) -> Status {
        let cuvid = self
            .context
            .api()
            .cuvid
            .as_ref()
            .ok_or_else(|| io_error("没有 NVDEC"))?;
        let _guard = self.context.enter()?;
        // SAFETY: parser 有效；packet 由调用方填写且 payload 在调用期间存活。
        let status = unsafe { cuvid.cuvidParseVideoData(self.parser, packet) };
        check_cuda(&self.context.api().cuda, status, "cuvidParseVideoData")
    }

    pub(super) fn decode(
        &mut self,
        access_unit: &[u8],
        presentation_time: MediaTime,
        duration: MediaTime,
        keyframe: bool,
        completed: &mut Vec<QueuedDecodedFrame>,
    ) -> Status {
        if let Some(failed) = self.failed() {
            return Err(failed);
        }
        if self.finished || self.eos {
            return Err(self.fail("NVDEC 解码器已经结束"));
        }
        if !presentation_time.valid() || access_unit.is_empty() {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "NVDEC 提交需要有效的 PTS 与非空数据",
            ));
        }
        if self.next_id == i64::MAX {
            return Err(self.fail("NVDEC 的帧标识用尽"));
        }

        // parser 收 Annex-B。参数集在第一帧与每个同步帧前重发（理由见模块文档）。
        let mut bytes = Vec::with_capacity(access_unit.len() + 64);
        let append_nal = |bytes: &mut Vec<u8>, nal: &[u8]| {
            bytes.extend_from_slice(&[0, 0, 0, 1]);
            bytes.extend_from_slice(nal);
        };
        if self.next_id == 1 || keyframe {
            let sets = &self.state.config.parameter_sets;
            append_nal(&mut bytes, &sets.vps);
            append_nal(&mut bytes, &sets.sps);
            append_nal(&mut bytes, &sets.pps);
        }
        let mut rest = access_unit;
        while !rest.is_empty() {
            let Some((prefix, body)) = rest.split_first_chunk::<4>() else {
                return Err(self.fail("HEVC 的 NAL 长度字段被截断"));
            };
            let length = u32::from_be_bytes(*prefix) as usize;
            if length < 2 || length > body.len() {
                return Err(self.fail("HEVC 的 NAL 长度非法"));
            }
            let (nal, tail) = body.split_at(length);
            append_nal(&mut bytes, nal);
            rest = tail;
        }

        let id = self.next_id;
        self.next_id += 1;
        self.state.pending.insert(
            id,
            Timing {
                presentation_time,
                duration,
            },
        );
        self.submitted += 1;
        let mut packet = sys::CUVIDSOURCEDATAPACKET {
            flags: sys::tcu_ulong::from(sys::CUVID_PKT_TIMESTAMP),
            payload_size: bytes.len() as sys::tcu_ulong,
            payload: bytes.as_ptr(),
            timestamp: id,
        };
        let parsed = self.parse(&mut packet);
        // 先收割再报错：失败前已解出的帧仍然交给调用方，不静默丢帧。
        let harvested = self.harvest(completed);
        parsed?;
        harvested
    }

    pub(super) fn finish(&mut self, completed: &mut Vec<QueuedDecodedFrame>) -> Status {
        if let Some(failed) = self.failed() {
            return Err(failed);
        }
        if self.finished {
            return Ok(());
        }
        self.eos = true;
        let mut packet = sys::CUVIDSOURCEDATAPACKET {
            flags: sys::tcu_ulong::from(sys::CUVID_PKT_ENDOFSTREAM),
            ..Default::default()
        };
        let parsed = self.parse(&mut packet);
        let harvested = self.harvest(completed);
        parsed?;
        harvested?;
        // 少一帧意味着码流或解码器出了问题。静默少一帧会让后续时间戳整体错位。
        if self.produced != self.submitted || !self.state.pending.is_empty() {
            return Err(self.fail(format!(
                "NVDEC 到达 EOS 时帧数不符：提交 {} 产出 {}",
                self.submitted, self.produced
            )));
        }
        self.finished = true;
        Ok(())
    }
}

impl Drop for Decoder {
    fn drop(&mut self) {
        if let Some(cuvid) = &self.context.api().cuvid {
            if let Ok(_guard) = self.context.enter() {
                // SAFETY: parser 有效且只销毁一次；销毁后不再有回调。
                let _ = unsafe { cuvid.cuvidDestroyVideoParser(self.parser) };
                if !self.state.output_stream.is_null() {
                    self.context.destroy_stream(self.state.output_stream);
                }
            }
        }
    }
}
