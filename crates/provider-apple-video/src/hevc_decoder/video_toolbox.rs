// SPDX-License-Identifier: LicenseRef-Proprietary

//! Apple 平台上的 `VideoToolbox` 解码器。
//!
//! 输出回调在 `VideoToolbox` 的内部线程上运行，只做两件事：把帧（拷到主机或保留原生
//! buffer）放进互斥锁保护的队列；把失败记下来，带到下一次同步调用上。回调不能返回
//! 错误码，静默吞掉的话表现是"帧数少了"，而不是一个能查的失败。

use core::ffi::c_void;
use core::ptr;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, Mutex};

use pano_container_hevc::{parse_sps_configuration_fields, validate_access_unit};
use pano_contracts::{
    ChannelOrder, ColorRange, ColorSpec, ImageDescriptor, P010Buffer, Rect, SampleType,
};
use pano_core::profile::{Timeline, TimelineScope};
use pano_core::{Error, ErrorCode, MediaTime, Result, Status, clocks, domain};
use pano_sys_apple as sys;

use super::{DecodedFrame, HevcDecoderConfig, validate_decoder_config};
use crate::cf_support::{
    CfRef, NO_ERR, default_allocator, dictionary_set, from_cm_time, new_mutable_dictionary,
    os_status_error, pixel_buffer_attributes, sdk_constant, semi_planar_pixel_format, to_cm_time,
};
use crate::lock;
use crate::native::{NativePixelBuffer, PixelBufferLock};

/// 这台机器上有没有 `VideoToolbox`。
#[must_use]
pub fn video_toolbox_available() -> bool {
    true
}

fn dimensions_are_valid(width: u32, height: u32) -> bool {
    width != 0
        && height != 0
        && width % 2 == 0
        && height % 2 == 0
        && width <= 0x7FFF_FFFF
        && height <= 0x7FFF_FFFF
}

/// 把 `CVPixelBuffer` 的两个平面拷进自带存储的 P010 帧。
///
/// **在回调里就拷**，而不是像旧实现那样留住 `CVPixelBuffer` 之后再拷。主机这一路只交出
/// host 帧，留住那个 buffer 没有意义——而留住它就要管它的生存期，那是原生那一路的事。
/// 拷贝的字节与旧实现一致，只是时机不同。
pub(crate) fn copy_to_host(buffer: &NativePixelBuffer) -> Result<P010Buffer> {
    let is_p010 = buffer.is_p010();
    let is_nv12 = buffer.is_nv12();
    if !is_p010 && !is_nv12 {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::Unsupported,
            "解码输出不是双平面 P010 或 NV12",
        ));
    }
    let width = buffer.width() as u32;
    let height = buffer.height() as u32;
    let mut frame = P010Buffer::allocate(width, height)?;

    // 锁是承重的，不是形式：去掉它之后 `CVPixelBufferGetBaseAddressOfPlane` 返回空指针，
    // 整条路径当场失败。
    let locked = PixelBufferLock::new(buffer, true)
        .map_err(|status| os_status_error("锁定解码输出 CVPixelBuffer", status, ErrorCode::IoError))?;
    let luma = locked.base_address(0);
    let chroma = locked.base_address(1);
    if luma.is_null() || chroma.is_null() {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::IoError,
            "解码输出 CVPixelBuffer 的平面地址为空",
        ));
    }
    let luma_stride = locked.bytes_per_row(0);
    let chroma_stride = locked.bytes_per_row(1);
    let row_samples = width as usize;
    if is_p010 {
        let row_bytes = row_samples * size_of::<u16>();
        if luma_stride < row_bytes || chroma_stride < row_bytes {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::OutOfBounds,
                "P010 平面的行跨度小于行长",
            ));
        }
        for (y, row) in frame.luma.chunks_exact_mut(row_samples).enumerate() {
            let source = luma.wrapping_add(y * luma_stride);
            // SAFETY: 缓冲已锁定，亮度平面有 `height` 行、每行至少 `row_bytes` 字节，`y` 小于
            // `height`；目标行恰有 `row_bytes` 字节；两者属于不同的分配。
            unsafe { ptr::copy_nonoverlapping(source, row.as_mut_ptr().cast::<u8>(), row_bytes) };
        }
        for (y, row) in frame.chroma.chunks_exact_mut(row_samples).enumerate() {
            let source = chroma.wrapping_add(y * chroma_stride);
            // SAFETY: 同上；色度平面有 `height / 2` 行，与目标的行数一致。
            unsafe { ptr::copy_nonoverlapping(source, row.as_mut_ptr().cast::<u8>(), row_bytes) };
        }
    } else {
        // 8-bit NV12 提升到 10-bit 高位对齐 P010（byte << 8，精确等价于 code10 = byte << 2）：
        // 8-bit 16..235 → 10-bit 64..940，8-bit 128 → 10-bit 512，零色偏且与 host/preview 链无缝兼容。
        if luma_stride < row_samples || chroma_stride < row_samples {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::OutOfBounds,
                "NV12 平面的行跨度小于行长",
            ));
        }
        for (y, row) in frame.luma.chunks_exact_mut(row_samples).enumerate() {
            // SAFETY: 缓冲已锁定，第 y 行有至少 `row_samples` 字节可读。
            let src = unsafe { core::slice::from_raw_parts(luma.wrapping_add(y * luma_stride), row_samples) };
            for (dst, &byte) in row.iter_mut().zip(src) {
                *dst = u16::from(byte) << 8;
            }
        }
        for (y, row) in frame.chroma.chunks_exact_mut(row_samples).enumerate() {
            // SAFETY: 缓冲已锁定，色度平面第 y 行有至少 `row_samples` 字节可读。
            let src = unsafe {
                core::slice::from_raw_parts(chroma.wrapping_add(y * chroma_stride), row_samples)
            };
            for (dst, &byte) in row.iter_mut().zip(src) {
                *dst = u16::from(byte) << 8;
            }
        }
    }
    drop(locked);
    Ok(frame)
}

/// 回调与同步调用之间共享的队列。
#[derive(Default)]
struct CallbackState {
    queue: Vec<DecodedFrame>,
    /// 回调里第一次失败的原因。
    failure: Option<String>,
}

/// 回调的 refcon 指向的共享状态。
struct DecoderShared {
    transfer: Option<Mutex<crate::pixel_transfer::PixelTransfer>>,
    color: ColorSpec,
    retain_native: bool,
    state: Mutex<CallbackState>,
}

impl DecoderShared {
    fn fail(&self, reason: String) {
        let mut state = lock(&self.state);
        if state.failure.is_none() {
            state.failure = Some(reason);
        }
    }

    fn handle_output(
        &self,
        status: sys::OSStatus,
        flags: sys::VTDecodeInfoFlags,
        buffer: sys::CVImageBufferRef,
        pts: sys::CMTime,
        duration: sys::CMTime,
    ) {
        if status != NO_ERR {
            self.fail(format!("VideoToolbox 解码回调报错，OSStatus {status}"));
            return;
        }
        // SAFETY: `VideoToolbox` 保证 `buffer` 在回调期间有效（或为空）；这里另持有一份
        // 引用，之后的访问都经由它。
        let retained = unsafe { NativePixelBuffer::retain(buffer.cast()) };
        let Some(buffer) = retained.filter(|_| flags & sys::kVTDecodeInfo_FrameDropped == 0) else {
            self.fail("VideoToolbox 丢弃了解码帧".to_owned());
            return;
        };
        let buffer = if let Some(transfer) = &self.transfer {
            match lock(transfer).convert(&buffer) {
                Ok(converted) => converted,
                Err(error) => {
                    self.fail(error.message().to_owned());
                    return;
                }
            }
        } else {
            buffer
        };
        let mut frame = DecodedFrame {
            presentation_time: from_cm_time(pts, clocks::PRESENTATION),
            duration: from_cm_time(duration, clocks::PRESENTATION),
            ..DecodedFrame::default()
        };
        if self.retain_native {
            let packed = buffer.pixel_format() == sys::kCVPixelFormatType_ARGB2101010LEPacked;
            let (sample, bits_per_sample) = if packed {
                (SampleType::Unorm10A2, 10_u8)
            } else if buffer.is_p010() {
                (SampleType::Unorm16, 10_u8)
            } else if buffer.is_nv12() {
                (SampleType::Unorm8, 8_u8)
            } else {
                self.fail("Unsupported native decoder pixel format".to_owned());
                return;
            };
            let width = buffer.width() as u32;
            let height = buffer.height() as u32;
            let mut color = self.color;
            if packed {
                color.matrix = pano_contracts::ColorMatrix::Identity;
            }
            color.range = if packed || buffer.is_full_range() {
                ColorRange::Full
            } else {
                ColorRange::Limited
            };
            frame.descriptor = ImageDescriptor {
                width,
                height,
                sample,
                channels: if packed {
                    ChannelOrder::Bgra
                } else {
                    ChannelOrder::Yuv420SemiPlanar
                },
                bits_per_sample,
                has_alpha: packed,
                valid_region: Rect {
                    x: 0,
                    y: 0,
                    width,
                    height,
                },
                color,
                ..ImageDescriptor::default()
            };
            frame.native = Some(buffer);
        } else {
            frame.descriptor.color = self.color;
            match copy_to_host(&buffer) {
                Ok(host) => frame.host = Some(Arc::new(host)),
                Err(error) => {
                    self.fail(error.message().to_owned());
                    return;
                }
            }
        }
        lock(&self.state).queue.push(frame);
    }

    fn drain_to(&self, completed: &mut Vec<DecodedFrame>) -> Status {
        let mut state = lock(&self.state);
        if let Some(failure) = &state.failure {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::IoError,
                failure.clone(),
            ));
        }
        completed.append(&mut state.queue);
        Ok(())
    }
}

/// `VTDecompressionOutputCallback`。
///
/// # Safety
///
/// 只由 `VideoToolbox` 调用；`refcon` 是创建会话时传入的 `Arc<DecoderShared>` 指针。
unsafe extern "C" fn output_callback(
    refcon: *mut c_void,
    source: *mut c_void,
    status: sys::OSStatus,
    flags: sys::VTDecodeInfoFlags,
    buffer: sys::CVImageBufferRef,
    pts: sys::CMTime,
    duration: sys::CMTime,
) {
    // SAFETY: `refcon` 是 `Arc::as_ptr` 给出的指针；那份 `Arc` 由 `DecompressionSession`
    // 持有到会话 `Invalidate` 之后，而 `VideoToolbox` 保证失效之后不再回调。
    let shared = unsafe { &*refcon.cast_const().cast::<DecoderShared>() };
    // `source` 非空标记 `decode_skip_output`（`kVTDecodeFrame_DoNotOutputFrame`）：
    // 硬件已完成参考帧 DPB 更新，无需锁定 IOSurface 或分配 44MB 主机 P010 缓冲。
    if !source.is_null() && status == NO_ERR {
        return;
    }
    Timeline::event(
        "vt.decode.callback",
        from_cm_time(pts, clocks::PRESENTATION),
        refcon.addr(),
        i64::from(status),
        'I',
    );
    // 回调跨 C 边界，panic 不能穿出去；与 C++ 捕获异常一样记成一次失败。
    let handled = catch_unwind(AssertUnwindSafe(|| {
        shared.handle_output(status, flags, buffer, pts, duration);
    }));
    if handled.is_err() {
        shared.fail("VideoToolbox 解码回调抛出了异常".to_owned());
    }
}

/// 解码会话。析构时排空、等待、失效、释放，然后才放开回调要用的共享状态。
///
/// # Invariants
///
/// `raw` 非空，本对象持有它的 +1 引用；会话的回调 refcon 指向 `target`。
struct DecompressionSession {
    raw: sys::VTDecompressionSessionRef,
    /// 回调目标。字段在 `drop` 之后才析构，所以它比会话活得久。
    target: Arc<DecoderShared>,
}

impl Drop for DecompressionSession {
    fn drop(&mut self) {
        // SAFETY: 按不变量会话有效。
        unsafe { sys::VTDecompressionSessionFinishDelayedFrames(self.raw) };
        // SAFETY: 同上。等异步帧全部回调完，之后回调不会再访问 `target`。
        unsafe { sys::VTDecompressionSessionWaitForAsynchronousFrames(self.raw) };
        // SAFETY: 同上。
        unsafe { sys::VTDecompressionSessionInvalidate(self.raw) };
        // SAFETY: 按不变量本对象持有 +1 引用，这里归还。
        unsafe { sys::CFRelease(self.raw.cast_const().cast()) };
    }
}

/// HEVC Main10 解码器。
///
/// 字段按析构顺序排列：会话先失效，再释放格式描述。
pub struct HevcDecoder {
    session: DecompressionSession,
    format: CfRef<sys::CMFormatDescriptionRef>,
    nal_length_size: u8,
    hardware_accelerated: bool,
    finished: bool,
}

// SAFETY: 会话与格式描述都是线程安全的 CF 对象，`VideoToolbox` 允许在任意线程上调用
// 会话函数；共享状态由互斥锁保护。`&mut self` 方法保证调用串行，与 C++ 的约定一致。
unsafe impl Send for HevcDecoder {}

fn session_uses_hardware(session: sys::VTDecompressionSessionRef) -> bool {
    let mut flag: sys::CFBooleanRef = ptr::null();
    let allocator = default_allocator();
    let key = sdk_constant!(kVTDecompressionPropertyKey_UsingHardwareAcceleratedVideoDecoder);
    // SAFETY: 会话有效；输出参数指向本栈帧上的 `CFBooleanRef`；成功时得到 +1 引用。
    let status = unsafe {
        sys::VTSessionCopyProperty(
            session.cast_const().cast(),
            key,
            allocator,
            (&raw mut flag).cast(),
        )
    };
    // SAFETY: Copy 规则，`flag` 为空或是 +1 引用。
    let flag = unsafe { CfRef::from_create(flag) };
    match flag {
        // SAFETY: `flag` 是有效的 `CFBoolean`。
        Some(flag) if status == NO_ERR => unsafe { sys::CFBooleanGetValue(flag.get()) != 0 },
        _ => false,
    }
}

impl HevcDecoder {
    /// 创建解码器。
    ///
    /// # Errors
    ///
    /// 配置非法、参数集无法建成格式描述、尺寸非法、会话无法创建，或要求硬件而
    /// `VideoToolbox` 未确认使用硬件时返回错误。
    pub fn create(config: &HevcDecoderConfig) -> Result<Self> {
        validate_decoder_config(config)?;
        let sets = &config.parameter_sets;
        let pointers = [sets.vps.as_ptr(), sets.sps.as_ptr(), sets.pps.as_ptr()];
        let sizes = [sets.vps.len(), sets.sps.len(), sets.pps.len()];
        let mut raw_format: sys::CMFormatDescriptionRef = ptr::null();
        let allocator = default_allocator();
        // SAFETY: 三个指针与长度来自借用期内的 `Vec`；输出参数指向本栈帧。
        let status = unsafe {
            sys::CMVideoFormatDescriptionCreateFromHEVCParameterSets(
                allocator,
                pointers.len(),
                pointers.as_ptr(),
                sizes.as_ptr(),
                i32::from(sets.nal_length_size),
                ptr::null(),
                &raw mut raw_format,
            )
        };
        // SAFETY: Create 规则，`raw_format` 为空或是 +1 引用。
        let format = unsafe { CfRef::from_create(raw_format) };
        let Some(format) = format.filter(|_| status == NO_ERR) else {
            return Err(os_status_error(
                "从 VPS/SPS/PPS 创建 HEVC 格式描述",
                status,
                ErrorCode::InvalidFormat,
            ));
        };

        let Some(specification) = new_mutable_dictionary() else {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::IoError,
                "无法创建 VideoToolbox 解码器配置",
            ));
        };
        let enabled: sys::CFTypeRef = sdk_constant!(kCFBooleanTrue).cast();
        let enable_key =
            sdk_constant!(kVTVideoDecoderSpecification_EnableHardwareAcceleratedVideoDecoder);
        // SAFETY: 键与值都是 SDK 常量。
        unsafe { dictionary_set(&specification, enable_key, enabled) };
        if config.require_hardware {
            let require_key =
                sdk_constant!(kVTVideoDecoderSpecification_RequireHardwareAcceleratedVideoDecoder);
            // SAFETY: 键与值都是 SDK 常量。
            unsafe { dictionary_set(&specification, require_key, enabled) };
        }

        // SAFETY: 格式描述有效。
        let dimensions = unsafe { sys::CMVideoFormatDescriptionGetDimensions(format.get()) };
        let width = dimensions.width as u32;
        let height = dimensions.height as u32;
        if !dimensions_are_valid(width, height) {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidFormat,
                "HEVC SPS 给出的尺寸不是有效的偶数尺寸",
            ));
        }
        let sps_fields = parse_sps_configuration_fields(&sets.sps)?;
        let bits_per_sample = if sps_fields.bit_depth_luma_minus8 == 0 {
            8_u8
        } else {
            10_u8
        };
        let pixel_format = if config.packed_rgb10 {
            sys::kCVPixelFormatType_ARGB2101010LEPacked
        } else {
            semi_planar_pixel_format(bits_per_sample, config.color.range)
        };
        let Some(attributes) = pixel_buffer_attributes(width, height, pixel_format) else {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::IoError,
                "无法创建半平面解码器的 decode attributes",
            ));
        };

        let shared = Arc::new(DecoderShared {
            transfer: config
                .output_color
                .map(|target| {
                    crate::pixel_transfer::PixelTransfer::through_rgb_half(width, height, config.color, target)
                        .map(Mutex::new)
                })
                .transpose()?,
            color: config.output_color.unwrap_or(config.color),
            retain_native: config.retain_native,
            state: Mutex::new(CallbackState::default()),
        });
        let callback = sys::VTDecompressionOutputCallbackRecord {
            decompressionOutputCallback: Some(output_callback),
            decompressionOutputRefCon: Arc::as_ptr(&shared).cast_mut().cast(),
        };
        let mut raw_session: sys::VTDecompressionSessionRef = ptr::null_mut();
        // SAFETY: 格式描述、两个字典与回调记录都在调用期间有效；回调记录被会话拷贝；
        // refcon 指向的 `Arc` 在成功时转交给会话包装，失败时不会有回调。
        let status = unsafe {
            sys::VTDecompressionSessionCreate(
                allocator,
                format.get(),
                specification.get().cast_const(),
                attributes.get().cast_const(),
                &raw const callback,
                &raw mut raw_session,
            )
        };
        if status != NO_ERR || raw_session.is_null() {
            return Err(os_status_error(
                "创建 HEVC 硬件解码器",
                status,
                ErrorCode::Unsupported,
            ));
        }
        // INVARIANT: 会话非空，Create 规则给出 +1 引用；回调 refcon 指向 `shared`。
        let session = DecompressionSession {
            raw: raw_session,
            target: shared,
        };
        let hardware_accelerated = session_uses_hardware(session.raw);
        if config.require_hardware && !hardware_accelerated {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::Unsupported,
                "VideoToolbox 未确认使用硬件 HEVC 解码器",
            ));
        }
        Ok(Self {
            session,
            format,
            nal_length_size: sets.nal_length_size,
            hardware_accelerated,
            finished: false,
        })
    }

    /// 是否由硬件解码。
    #[must_use]
    pub fn hardware_accelerated(&self) -> bool {
        self.hardware_accelerated
    }

    /// 提交一个 **4 字节长度前缀**的 access unit（不是 Annex-B），并取走已经解完的帧。
    ///
    /// # Errors
    ///
    /// 解码器已结束、PTS 无效、access unit 边界非法、`VideoToolbox` 拒绝或丢弃样本，
    /// 或之前的回调失败时返回错误。
    pub fn decode(
        &mut self,
        access_unit: &[u8],
        presentation_time: MediaTime,
        decode_time: MediaTime,
        duration: MediaTime,
        completed: &mut Vec<DecodedFrame>,
    ) -> Status {
        self.decode_internal(
            access_unit,
            presentation_time,
            decode_time,
            duration,
            true,
            completed,
        )
    }

    /// 提交仅用于更新硬件 DPB 参考帧、无需拷出 `CVPixelBuffer` / `P010Buffer` 的样本（供 GOP 内精确 Seek 跳帧使用）。
    ///
    /// # Errors
    ///
    /// 解码器已结束、PTS 无效、access unit 边界非法、`VideoToolbox` 拒绝样本，或之前的回调失败时返回错误。
    pub fn decode_skip_output(
        &mut self,
        access_unit: &[u8],
        presentation_time: MediaTime,
        decode_time: MediaTime,
        duration: MediaTime,
        completed: &mut Vec<DecodedFrame>,
    ) -> Status {
        self.decode_internal(
            access_unit,
            presentation_time,
            decode_time,
            duration,
            false,
            completed,
        )
    }

    fn decode_internal(
        &mut self,
        access_unit: &[u8],
        presentation_time: MediaTime,
        decode_time: MediaTime,
        duration: MediaTime,
        emit_output: bool,
        completed: &mut Vec<DecodedFrame>,
    ) -> Status {
        if self.finished {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "解码器已经结束或未就绪",
            ));
        }
        if !presentation_time.valid() {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "解码样本必须提供有效的 PTS",
            ));
        }
        // NAL 边界由容器插件校验——同一份规则，不在这里重写一遍。
        validate_access_unit(access_unit, self.nal_length_size)?;

        let allocator = default_allocator();
        let mut raw_block: sys::CMBlockBufferRef = ptr::null_mut();
        // SAFETY: 不提供内存块，由默认分配器按长度分配；输出参数指向本栈帧。
        let status = unsafe {
            sys::CMBlockBufferCreateWithMemoryBlock(
                allocator,
                ptr::null_mut(),
                access_unit.len(),
                allocator,
                ptr::null(),
                0,
                access_unit.len(),
                0,
                &raw mut raw_block,
            )
        };
        // SAFETY: Create 规则。
        let block = unsafe { CfRef::from_create(raw_block) };
        let Some(block) = block.filter(|_| status == NO_ERR) else {
            return Err(os_status_error(
                "创建 HEVC CMBlockBuffer",
                status,
                ErrorCode::IoError,
            ));
        };
        // SAFETY: 源是借用期内的切片，目标块恰好分配了同样的长度。
        let status = unsafe {
            sys::CMBlockBufferReplaceDataBytes(
                access_unit.as_ptr().cast(),
                block.get(),
                0,
                access_unit.len(),
            )
        };
        if status != NO_ERR {
            return Err(os_status_error(
                "复制 HEVC access unit",
                status,
                ErrorCode::IoError,
            ));
        }

        let timing = sys::CMSampleTimingInfo {
            duration: to_cm_time(duration),
            presentationTimeStamp: to_cm_time(presentation_time),
            decodeTimeStamp: to_cm_time(decode_time),
        };
        let sample_size = access_unit.len();
        let mut raw_sample: sys::CMSampleBufferRef = ptr::null_mut();
        // SAFETY: 块与格式描述有效；时间与大小数组各一项，位于本栈帧；输出参数指向本栈帧。
        let status = unsafe {
            sys::CMSampleBufferCreateReady(
                allocator,
                block.get(),
                self.format.get(),
                1,
                1,
                &raw const timing,
                1,
                &raw const sample_size,
                &raw mut raw_sample,
            )
        };
        // SAFETY: Create 规则。
        let sample_buffer = unsafe { CfRef::from_create(raw_sample) };
        let Some(sample_buffer) = sample_buffer.filter(|_| status == NO_ERR) else {
            return Err(os_status_error(
                "创建 HEVC CMSampleBuffer",
                status,
                ErrorCode::IoError,
            ));
        };

        let decode_flags = if emit_output {
            sys::kVTDecodeFrame_EnableAsynchronousDecompression
        } else {
            sys::kVTDecodeFrame_EnableAsynchronousDecompression
                | sys::kVTDecodeFrame_DoNotOutputFrame
        };
        let source_refcon = if emit_output {
            ptr::null_mut()
        } else {
            ptr::without_provenance_mut(1)
        };

        let mut flags: sys::VTDecodeInfoFlags = 0;
        let mut submitted = TimelineScope::new(
            "vt.decode.call",
            presentation_time,
            Arc::as_ptr(&self.session.target).addr(),
        );
        // SAFETY: 会话与样本有效；输出参数指向本栈帧。
        let status = unsafe {
            sys::VTDecompressionSessionDecodeFrame(
                self.session.raw,
                sample_buffer.get(),
                decode_flags,
                source_refcon,
                &raw mut flags,
            )
        };
        submitted.finish();
        if status != NO_ERR {
            return Err(os_status_error(
                "提交 HEVC 解码样本",
                status,
                ErrorCode::IoError,
            ));
        }
        if emit_output && (flags & sys::kVTDecodeInfo_FrameDropped != 0) {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::IoError,
                "VideoToolbox 同步丢弃了解码帧",
            ));
        }
        self.session.target.drain_to(completed)
    }

    /// 取走已经解完的帧。
    ///
    /// # Errors
    ///
    /// 之前的回调失败时返回错误。
    pub fn drain(&mut self, completed: &mut Vec<DecodedFrame>) -> Status {
        self.session.target.drain_to(completed)
    }

    /// 排空当前 GOP 的延迟重排帧但不终止解码会话，以便跳过后续整段 GOP 后在下一 IDR 恢复。
    ///
    /// # Errors
    ///
    /// 排空或等待失败，或之前的回调失败时返回错误。
    pub fn flush_gop(&mut self, completed: &mut Vec<DecodedFrame>) -> Status {
        if !self.finished {
            // SAFETY: 会话有效。
            let status =
                unsafe { sys::VTDecompressionSessionFinishDelayedFrames(self.session.raw) };
            if status != NO_ERR {
                return Err(os_status_error(
                    "排空 GOP 延迟帧",
                    status,
                    ErrorCode::IoError,
                ));
            }
            // SAFETY: 会话有效。
            let status =
                unsafe { sys::VTDecompressionSessionWaitForAsynchronousFrames(self.session.raw) };
            if status != NO_ERR {
                return Err(os_status_error(
                    "等待 GOP 异步解码结束",
                    status,
                    ErrorCode::IoError,
                ));
            }
        }
        self.session.target.drain_to(completed)
    }

    /// 排空延迟帧、等待异步解码结束，并取走全部输出。重复调用只取输出。
    ///
    /// # Errors
    ///
    /// 排空或等待失败，或之前的回调失败时返回错误。
    pub fn finish(&mut self, completed: &mut Vec<DecodedFrame>) -> Status {
        if !self.finished {
            // SAFETY: 会话有效。
            let status =
                unsafe { sys::VTDecompressionSessionFinishDelayedFrames(self.session.raw) };
            if status != NO_ERR {
                return Err(os_status_error(
                    "结束 HEVC 解码",
                    status,
                    ErrorCode::IoError,
                ));
            }
            // SAFETY: 会话有效。
            let status =
                unsafe { sys::VTDecompressionSessionWaitForAsynchronousFrames(self.session.raw) };
            if status != NO_ERR {
                return Err(os_status_error(
                    "等待 HEVC 异步解码",
                    status,
                    ErrorCode::IoError,
                ));
            }
            self.finished = true;
        }
        self.session.target.drain_to(completed)
    }
}
