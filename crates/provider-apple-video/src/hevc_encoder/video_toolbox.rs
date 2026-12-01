// SPDX-License-Identifier: LicenseRef-Proprietary

//! Apple 平台上的 `VideoToolbox` 编码器。
//!
//! 输出回调在 `VideoToolbox` 的内部线程上运行：拷出样本、在同步帧上取 hvcC 与参数集、
//! 校验边界，然后放进互斥锁保护的队列；失败记下来带到下一次同步调用上。
//!
//! 原生输入的生产者资源登记在共享状态的表里，以一个递增的编号作为 `sourceFrameRefCon`
//! 交给 `VideoToolbox`。回调一进来就把它从表里取走，处理完之后（在锁外）释放——所以无论
//! 这一帧是编出来、被丢弃还是出错，生产者资源都恰好在它的回调结束时放开。

use core::ffi::c_void;
use core::ptr;
use std::collections::HashMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use pano_container_hevc::{
    Sample, extract_parameter_sets, parse_configuration_record, validate_access_unit,
};
use pano_contracts::ConstP010Image;
use pano_core::profile::{Timeline, TimelineScope};
use pano_core::{Error, ErrorCode, MediaTime, Result, Status, clocks, domain};
use pano_sys_apple as sys;

use super::{HevcEncoderConfig, validate_encoder_config};
use crate::cf_support::{
    CV_RETURN_SUCCESS, CfRef, NO_ERR, attach_color_spec, default_allocator, dictionary_set,
    from_cm_time, matrix_value, new_mutable_dictionary, number_f64, number_i64, os_status_error,
    primaries_value, sdk_constant, semi_planar_pixel_buffer_attributes, to_cm_time, transfer_value,
};
use crate::lock;
use crate::native::{NativeEncoderFrame, NativePixelBuffer, PixelBufferLock};

/// hvcC atom 长度的合理上限。
const MAXIMUM_HVCC_BYTES: sys::CFIndex = 16 * 1024 * 1024;

/// 这台机器上有没有 `VideoToolbox` 编码器。
#[must_use]
pub fn video_toolbox_encoder_available() -> bool {
    true
}

fn platform_error(code: ErrorCode, message: impl Into<String>) -> Error {
    Error::new(domain::PLATFORM, code, message)
}

/// 设置一条会话属性。`value` 为空表示这个取值没有对应的 `VideoToolbox` 常量。
///
/// # Safety
///
/// `session` 是有效的压缩会话；`value` 为空或是有效的 CF 对象。
unsafe fn set_session_property(
    session: sys::VTCompressionSessionRef,
    key: sys::CFStringRef,
    value: Option<sys::CFTypeRef>,
    stage: &str,
) -> Status {
    let Some(value) = value else {
        return Err(platform_error(
            ErrorCode::InvalidArgument,
            format!("{stage}：这个取值没有对应的 VideoToolbox 常量"),
        ));
    };
    // SAFETY: 调用方保证会话与值有效；键是 SDK 常量。
    let status = unsafe { sys::VTSessionSetProperty(session.cast_const().cast(), key, value) };
    if status != NO_ERR {
        return Err(os_status_error(stage, status, ErrorCode::IoError));
    }
    Ok(())
}

/// 设置一条整数属性。
///
/// # Safety
///
/// `session` 是有效的压缩会话。
unsafe fn set_session_int(
    session: sys::VTCompressionSessionRef,
    key: sys::CFStringRef,
    value: i64,
    stage: &str,
) -> Status {
    let Some(number) = number_i64(value) else {
        return Err(platform_error(
            ErrorCode::IoError,
            format!("{stage}：无法创建 CFNumber"),
        ));
    };
    // SAFETY: 调用方保证会话有效；`number` 是刚创建的有效对象。
    unsafe { set_session_property(session, key, Some(number.get().cast()), stage) }
}

/// 设置一条浮点属性。
///
/// # Safety
///
/// `session` 是有效的压缩会话。
unsafe fn set_session_double(
    session: sys::VTCompressionSessionRef,
    key: sys::CFStringRef,
    value: f64,
    stage: &str,
) -> Status {
    let Some(number) = number_f64(value) else {
        return Err(platform_error(
            ErrorCode::IoError,
            format!("{stage}：无法创建 CFNumber"),
        ));
    };
    // SAFETY: 调用方保证会话有效；`number` 是刚创建的有效对象。
    unsafe { set_session_property(session, key, Some(number.get().cast()), stage) }
}

fn cf_bool(value: bool) -> sys::CFTypeRef {
    if value {
        sdk_constant!(kCFBooleanTrue).cast()
    } else {
        sdk_constant!(kCFBooleanFalse).cast()
    }
}

/// 是否同步帧。
///
/// # Safety
///
/// `sample_buffer` 是在本调用期间有效的 `CMSampleBuffer`。
unsafe fn is_sync_sample(sample_buffer: sys::CMSampleBufferRef) -> bool {
    // SAFETY: 调用方保证样本有效；不创建附件数组，返回值不归调用方所有（Get 规则）。
    let attachments = unsafe { sys::CMSampleBufferGetSampleAttachmentsArray(sample_buffer, 0) };
    if attachments.is_null() {
        // 没有附件数组时 `VideoToolbox` 的约定是"这是同步帧"。
        return true;
    }
    // SAFETY: 附件数组有效，生存期跟随样本。
    let count = unsafe { sys::CFArrayGetCount(attachments) };
    if count == 0 {
        return true;
    }
    // SAFETY: 下标 0 小于 `count`。
    let entry: sys::CFDictionaryRef = unsafe { sys::CFArrayGetValueAtIndex(attachments, 0) }.cast();
    if entry.is_null() {
        return true;
    }
    let key = sdk_constant!(kCMSampleAttachmentKey_NotSync);
    let mut not_sync: *const c_void = ptr::null();
    // SAFETY: 字典有效；键是 SDK 常量；输出参数指向本栈帧。
    let present =
        unsafe { sys::CFDictionaryGetValueIfPresent(entry, key.cast(), &raw mut not_sync) };
    if present == 0 || not_sync.is_null() {
        return true;
    }
    // SAFETY: `kCMSampleAttachmentKey_NotSync` 的值是 `CFBoolean`。
    unsafe { sys::CFBooleanGetValue(not_sync.cast()) == 0 }
}

/// Read an encoder-provided HEVC sample-description atom.
///
/// **不从 VPS/SPS/PPS 重新组装**：那要猜 profile compatibility、constraint、level 与
/// temporal-layer 字段，猜错了要到播放端才发现。
///
/// # Safety
///
/// `format` 为空，或是在本调用期间有效的 `CMFormatDescription`。
unsafe fn description_atom(
    format: sys::CMFormatDescriptionRef,
    name: &std::ffi::CStr,
) -> Result<Option<Vec<u8>>> {
    if format.is_null() {
        return Err(platform_error(
            ErrorCode::InvalidArgument,
            "HEVC format description 为空",
        ));
    }
    let key = sdk_constant!(kCMFormatDescriptionExtension_SampleDescriptionExtensionAtoms);
    // SAFETY: 格式描述有效；返回值不归调用方所有（Get 规则）。
    let extension = unsafe { sys::CMFormatDescriptionGetExtension(format, key) };
    // SAFETY: 纯查询。
    let dictionary_type = unsafe { sys::CFDictionaryGetTypeID() };
    // SAFETY: 非空时 `extension` 是有效的 CF 对象。
    if extension.is_null() || unsafe { sys::CFGetTypeID(extension) } != dictionary_type {
        return Err(platform_error(
            ErrorCode::InvalidFormat,
            "HEVC format description 缺少 sample-description atoms",
        ));
    }
    let allocator = default_allocator();
    // SAFETY: C 字符串字面量以 NUL 结尾；返回 +1 引用或空。
    let raw_key = unsafe {
        sys::CFStringCreateWithCString(
            allocator,
            name.as_ptr(),
            sys::kCFStringEncodingUTF8 as sys::CFStringEncoding,
        )
    };
    // SAFETY: Create 规则。
    let Some(atom_key) = (unsafe { CfRef::from_create(raw_key) }) else {
        return Err(platform_error(ErrorCode::IoError, "无法创建 HEVC atom 键"));
    };
    // SAFETY: `extension` 已确认是字典；键有效；返回值不归调用方所有。
    let value = unsafe { sys::CFDictionaryGetValue(extension.cast(), atom_key.get().cast()) };
    // SAFETY: 纯查询。
    let data_type = unsafe { sys::CFDataGetTypeID() };
    if value.is_null() {
        return Ok(None);
    }
    // SAFETY: 非空时 `value` 是有效的 CF 对象。
    if unsafe { sys::CFGetTypeID(value) } != data_type {
        return Err(platform_error(
            ErrorCode::InvalidFormat,
            "HEVC sample-description atom 类型错误",
        ));
    }
    let data: sys::CFDataRef = value.cast();
    // SAFETY: `data` 已确认是 `CFData`。
    let size = unsafe { sys::CFDataGetLength(data) };
    if size <= 0 || size > MAXIMUM_HVCC_BYTES {
        return Err(platform_error(
            ErrorCode::InvalidFormat,
            "HEVC sample-description atom 长度不合理",
        ));
    }
    let mut bytes = vec![0_u8; size as usize];
    let range = sys::CFRange {
        location: 0,
        length: size,
    };
    // SAFETY: 目标恰有 `size` 字节，范围不超出 `data`。
    unsafe { sys::CFDataGetBytes(data, range, bytes.as_mut_ptr()) };
    Ok(Some(bytes))
}

/// 回调与同步调用之间共享的状态。
struct EncoderState {
    queue: Vec<Sample>,
    decode_clock: DecodeClock,
    /// 回调里第一次失败的原因。
    failure: Option<String>,
    next_native: usize,
    /// 已提交、回调尚未结束的原生输入。
    native_frames: HashMap<usize, NativeEncoderFrame>,
}

// VideoToolbox 在此 HEVC 路径上最多重排两帧，返回的 DTS 从首帧 PTS 开始。
// MP4 的解码时间需要提前两个显示时隙；保留实际时隙以支持非整数和可变帧率。
enum DecodeClock {
    Passthrough,
    Priming,
    Delayed([MediaTime; 2]),
}

impl DecodeClock {
    // 至少三帧才可能出现 B 帧。短片排空时可直接交出已有的 I/P 帧。
    fn prepare(&mut self, samples: &mut [Sample], finished: bool) -> Result<bool> {
        if matches!(self, Self::Priming) {
            if samples.len() < 3 {
                return Ok(finished);
            }
            let first = samples[0].decode_time;
            let pts = samples[0].presentation_time;
            let start = MediaTime::new_unchecked(pts.value(), pts.timescale(), clocks::DECODE);
            if first.compare(start)?.is_lt() {
                *self = Self::Passthrough;
            } else {
                let preroll = samples[2].decode_time.checked_sub(start)?;
                *self = Self::Delayed([
                    first.checked_sub(preroll)?,
                    samples[1].decode_time.checked_sub(preroll)?,
                ]);
            }
        }
        if let Self::Delayed(history) = self {
            for sample in samples {
                let [older, newer] = *history;
                *history = [newer, sample.decode_time];
                sample.decode_time = older;
            }
        }
        Ok(true)
    }
}

/// 回调的 refcon 指向的共享状态。
struct EncoderShared {
    allow_frame_reordering: bool,
    state: Mutex<EncoderState>,
    changed: Condvar,
}

impl EncoderShared {
    fn release_native(&self, reference: usize) -> Option<NativeEncoderFrame> {
        lock(&self.state).native_frames.remove(&reference)
    }

    fn fail(&self, reason: String) {
        let mut state = lock(&self.state);
        if state.failure.is_none() {
            state.failure = Some(reason);
        }
        drop(state);
        self.changed.notify_all();
    }

    /// # Safety
    ///
    /// `sample_buffer` 为空，或是在本调用期间有效的 `CMSampleBuffer`。
    unsafe fn handle_output(
        &self,
        status: sys::OSStatus,
        flags: sys::VTEncodeInfoFlags,
        sample_buffer: sys::CMSampleBufferRef,
    ) {
        if status != NO_ERR {
            self.fail(format!("VideoToolbox 编码回调报错，OSStatus {status}"));
            return;
        }
        let dropped = flags & sys::kVTEncodeInfo_FrameDropped != 0;
        let ready = !sample_buffer.is_null() && {
            // SAFETY: 调用方保证非空的样本在本调用期间有效。
            unsafe { sys::CMSampleBufferDataIsReady(sample_buffer) != 0 }
        };
        if dropped || !ready {
            self.fail("VideoToolbox 丢弃了编码帧".to_owned());
            return;
        }
        // SAFETY: 样本有效；返回值不归调用方所有，生存期跟随样本。
        let block = unsafe { sys::CMSampleBufferGetDataBuffer(sample_buffer) };
        if block.is_null() {
            self.fail("编码样本缺少 CMBlockBuffer".to_owned());
            return;
        }

        // SAFETY: 块有效。
        let length = unsafe { sys::CMBlockBufferGetDataLength(block) };
        let mut sample = Sample {
            data: vec![0; length],
            ..Sample::default()
        };
        // SAFETY: 目标恰有 `length` 字节，范围不超出块。
        let copied = unsafe {
            sys::CMBlockBufferCopyDataBytes(block, 0, length, sample.data.as_mut_ptr().cast())
        };
        if copied != NO_ERR {
            self.fail(format!("复制 HEVC 编码样本失败，OSStatus {copied}"));
            return;
        }
        // SAFETY: 样本有效。
        let pts = unsafe { sys::CMSampleBufferGetPresentationTimeStamp(sample_buffer) };
        // SAFETY: 样本有效。
        let dts = unsafe { sys::CMSampleBufferGetDecodeTimeStamp(sample_buffer) };
        // SAFETY: 样本有效。
        let duration = unsafe { sys::CMSampleBufferGetDuration(sample_buffer) };
        sample.presentation_time = from_cm_time(pts, clocks::PRESENTATION);
        sample.decode_time = from_cm_time(dts, clocks::DECODE);
        sample.duration = from_cm_time(duration, clocks::PRESENTATION);
        if !sample.presentation_time.valid()
            || !sample.duration.valid()
            || sample.duration.value() <= 0
        {
            self.fail("编码样本缺少有效的 PTS 或正的 duration".to_owned());
            return;
        }
        if !sample.decode_time.valid() {
            // 禁止帧重排时 `VideoToolbox` 常以 invalid 表示 DTS 与 PTS 相同。**允许重排时
            // 绝不补**——那时 invalid 意味着真的缺失，猜一个值会把整条流的顺序搞错。
            if self.allow_frame_reordering {
                self.fail("允许帧重排的编码样本缺少 DTS".to_owned());
                return;
            }
            sample.decode_time = MediaTime::new_unchecked(
                sample.presentation_time.value(),
                sample.presentation_time.timescale(),
                clocks::DECODE,
            );
        }
        // SAFETY: 样本有效。
        sample.keyframe = unsafe { is_sync_sample(sample_buffer) };
        if sample.keyframe {
            // SAFETY: 样本有效；返回值不归调用方所有，生存期跟随样本。
            let format = unsafe { sys::CMSampleBufferGetFormatDescription(sample_buffer) };
            // SAFETY: `format` 为空或有效。
            let configuration = unsafe { description_atom(format, c"hvcC") }.and_then(|atom| {
                let hvcc =
                    atom.ok_or_else(|| platform_error(ErrorCode::InvalidFormat, "HEVC 缺少 hvcC"))?;
                // SAFETY: format is retained by the current sample until the callback returns.
                let dolby = unsafe { description_atom(format, c"dvvC") }?;
                let record = parse_configuration_record(&hvcc)?;
                let sets = extract_parameter_sets(&record)?;
                Ok((hvcc, sets, dolby))
            });
            match configuration {
                Ok((hvcc, sets, dolby)) => {
                    sample.dolby_vision_configuration = dolby;
                    sample.parameter_sets = Some(sets);
                    sample.decoder_configuration_record = Some(hvcc);
                }
                Err(error) => {
                    self.fail(error.message().to_owned());
                    return;
                }
            }
        }
        // 边界校验用容器插件那一份，不在这里重写。
        if let Err(error) = validate_access_unit(&sample.data, 4) {
            self.fail(error.message().to_owned());
            return;
        }
        {
            let mut state = lock(&self.state);
            state.queue.push(sample);
        }
        self.changed.notify_all();
    }

    fn drain_to(&self, completed: &mut Vec<Sample>, finished: bool) -> Status {
        let mut state = lock(&self.state);
        if let Some(failure) = &state.failure {
            return Err(platform_error(ErrorCode::IoError, failure.clone()));
        }
        let EncoderState {
            decode_clock, queue, ..
        } = &mut *state;
        if decode_clock.prepare(queue, finished)? {
            completed.append(queue);
        }
        Ok(())
    }

    fn wait_for_output(&self, timeout: Duration) {
        let state = lock(&self.state);
        let ready = if matches!(state.decode_clock, DecodeClock::Priming) {
            state.queue.len() >= 3
        } else {
            !state.queue.is_empty()
        };
        if ready || state.failure.is_some() {
            return;
        }
        let _ = self.changed.wait_timeout(state, timeout);
    }
}

/// `VTCompressionOutputCallback`。
///
/// # Safety
///
/// 只由 `VideoToolbox` 调用；`refcon` 是创建会话时传入的 `Arc<EncoderShared>` 指针。
unsafe extern "C" fn output_callback(
    refcon: *mut c_void,
    source: *mut c_void,
    status: sys::OSStatus,
    flags: sys::VTEncodeInfoFlags,
    sample_buffer: sys::CMSampleBufferRef,
) {
    // SAFETY: `refcon` 是 `Arc::as_ptr` 给出的指针；那份 `Arc` 由 `CompressionSession`
    // 持有到会话 `Invalidate` 之后，而 `VideoToolbox` 保证失效之后不再回调。
    let shared = unsafe { &*refcon.cast_const().cast::<EncoderShared>() };
    let pts = if sample_buffer.is_null() {
        MediaTime::default()
    } else {
        // SAFETY: 非空的样本在回调期间有效。
        let pts = unsafe { sys::CMSampleBufferGetPresentationTimeStamp(sample_buffer) };
        from_cm_time(pts, clocks::PRESENTATION)
    };
    Timeline::event(
        "vt.encode.callback",
        pts,
        refcon.addr(),
        i64::from(status),
        'I',
    );
    // 无论结果如何，这一帧的生产者资源都在回调结束时放开。
    let hold = shared.release_native(source.addr());
    // 回调跨 C 边界，panic 不能穿出去；与 C++ 捕获异常一样记成一次失败。
    let handled = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: `VideoToolbox` 保证样本在回调期间有效（或为空）。
        unsafe { shared.handle_output(status, flags, sample_buffer) };
    }));
    if handled.is_err() {
        shared.fail("VideoToolbox 编码回调抛出了异常".to_owned());
    }
    drop(hold);
}

/// 压缩会话。析构时编完、失效、释放，然后才放开回调要用的共享状态。
///
/// # Invariants
///
/// `raw` 非空，本对象持有它的 +1 引用；会话的回调 refcon 指向 `target`。
struct CompressionSession {
    raw: sys::VTCompressionSessionRef,
    /// 回调目标。字段在 `drop` 之后才析构，所以它比会话活得久。
    target: Arc<EncoderShared>,
}

impl Drop for CompressionSession {
    fn drop(&mut self) {
        let invalid = sdk_constant!(kCMTimeInvalid);
        // SAFETY: 按不变量会话有效。编完全部在途帧，它们的回调在此之前全部结束。
        unsafe { sys::VTCompressionSessionCompleteFrames(self.raw, invalid) };
        // SAFETY: 同上。
        unsafe { sys::VTCompressionSessionInvalidate(self.raw) };
        // SAFETY: 按不变量本对象持有 +1 引用，这里归还。
        unsafe { sys::CFRelease(self.raw.cast_const().cast()) };
    }
}

/// HEVC Main10 编码器。
///
/// 字段按析构顺序排列：会话先失效，再释放输入池。
pub struct HevcEncoder {
    session: CompressionSession,
    input_pool: CfRef<sys::CVPixelBufferPoolRef>,
    config: HevcEncoderConfig,
    hardware_accelerated: bool,
    finished: AtomicBool,
}

// SAFETY: 会话与输入池是线程安全的 CF 对象，`VideoToolbox` 允许在任意线程上调用会话
// 函数；共享状态由互斥锁保护，`finished` 是原子量。
unsafe impl Send for HevcEncoder {}

// SAFETY: 同上；`&self` 上的并发调用只经由线程安全的 `VideoToolbox` 入口与互斥锁。
unsafe impl Sync for HevcEncoder {}

impl HevcEncoder {
    /// 创建编码器。
    ///
    /// # Errors
    ///
    /// 配置非法、会话无法创建、任何一条属性设置失败、prepare 失败、要求硬件而
    /// `VideoToolbox` 未确认使用硬件，或没有输入池时返回错误。
    pub fn create(config: &HevcEncoderConfig) -> Result<Self> {
        validate_encoder_config(config)?;
        let Some(specification) = new_mutable_dictionary() else {
            return Err(platform_error(
                ErrorCode::IoError,
                "无法创建 VideoToolbox 编码器配置",
            ));
        };
        let enabled = cf_bool(true);
        let enable_key =
            sdk_constant!(kVTVideoEncoderSpecification_EnableHardwareAcceleratedVideoEncoder);
        // SAFETY: 键与值都是 SDK 常量。
        unsafe { dictionary_set(&specification, enable_key, enabled) };
        if config.require_hardware {
            let require_key =
                sdk_constant!(kVTVideoEncoderSpecification_RequireHardwareAcceleratedVideoEncoder);
            // SAFETY: 键与值都是 SDK 常量。
            unsafe { dictionary_set(&specification, require_key, enabled) };
        }
        let Some(attributes) = semi_planar_pixel_buffer_attributes(
            config.width,
            config.height,
            config.bits_per_sample,
            config.color.range,
        ) else {
            return Err(platform_error(
                ErrorCode::IoError,
                "无法创建半平面编码器的 source attributes",
            ));
        };

        let shared = Arc::new(EncoderShared {
            allow_frame_reordering: config.allow_frame_reordering,
            state: Mutex::new(EncoderState {
                queue: Vec::new(),
                decode_clock: if config.allow_frame_reordering {
                    DecodeClock::Priming
                } else {
                    DecodeClock::Passthrough
                },
                failure: None,
                next_native: 1,
                native_frames: HashMap::new(),
            }),
            changed: Condvar::new(),
        });
        let allocator = default_allocator();
        let mut raw_session: sys::VTCompressionSessionRef = ptr::null_mut();
        // SAFETY: 两个字典在调用期间有效；回调是本模块的 C 函数；refcon 指向的 `Arc` 在
        // 成功时转交给会话包装，失败时不会有回调；输出参数指向本栈帧。
        let status = unsafe {
            sys::VTCompressionSessionCreate(
                allocator,
                config.width as i32,
                config.height as i32,
                sys::kCMVideoCodecType_HEVC,
                specification.get().cast_const(),
                attributes.get().cast_const(),
                ptr::null(),
                Some(output_callback),
                Arc::as_ptr(&shared).cast_mut().cast(),
                &raw mut raw_session,
            )
        };
        if status != NO_ERR || raw_session.is_null() {
            return Err(os_status_error(
                "创建 HEVC 硬件编码器",
                status,
                ErrorCode::Unsupported,
            ));
        }
        // INVARIANT: 会话非空，Create 规则给出 +1 引用；回调 refcon 指向 `shared`。
        let session = CompressionSession {
            raw: raw_session,
            target: shared,
        };
        let raw = session.raw;

        // 属性逐条设置，任何一条失败就整体失败——静默忽略一条属性的后果是码流的某个性质
        // 与配置不符，而那只有在下游解出来之后才看得见。
        //
        // **顺序与旧实现逐条一致，而且这不是洁癖**：按"同类归拢"排过一次，结果第 0 个样本
        // 的码流与旧实现不同（其余七个相同）。`VideoToolbox` 会在设置属性的过程中逐步确定
        // 码率控制的初始状态，顺序一变，第一帧的决策就变。
        let profile_key = sdk_constant!(kVTCompressionPropertyKey_ProfileLevel);
        let profile: sys::CFTypeRef = if config.bits_per_sample == 8 {
            sdk_constant!(kVTProfileLevel_HEVC_Main_AutoLevel).cast()
        } else {
            sdk_constant!(kVTProfileLevel_HEVC_Main10_AutoLevel).cast()
        };
        // SAFETY: `raw` 是由 `session` 持有的有效会话；键与值都是 SDK 常量。
        unsafe {
            set_session_property(raw, profile_key, Some(profile), "设置 HEVC profile")
        }?;
        let real_time_key = sdk_constant!(kVTCompressionPropertyKey_RealTime);
        let real_time = cf_bool(config.real_time);
        // SAFETY: 会话有效；键与值都是 SDK 常量。
        unsafe {
            set_session_property(raw, real_time_key, Some(real_time), "设置编码实时模式")
        }?;
        if config.prioritize_speed_over_quality {
            let speed_key =
                sdk_constant!(kVTCompressionPropertyKey_PrioritizeEncodingSpeedOverQuality);
            // SAFETY: 会话有效；键与值都是 SDK 常量。
            unsafe {
                set_session_property(raw, speed_key, Some(enabled), "设置编码速度优先模式")
            }?;
        }
        if let Some(quality) = config.quality {
            let quality_key = sdk_constant!(kVTCompressionPropertyKey_Quality);
            // SAFETY: 会话有效；键是 SDK 常量。
            unsafe { set_session_double(raw, quality_key, quality, "设置编码质量") }?;
        }
        let reordering_key = sdk_constant!(kVTCompressionPropertyKey_AllowFrameReordering);
        let reordering = cf_bool(config.allow_frame_reordering);
        // SAFETY: 会话有效；键与值都是 SDK 常量。
        unsafe {
            set_session_property(raw, reordering_key, Some(reordering), "设置编码帧重排")
        }?;
        let bitrate_key = sdk_constant!(kVTCompressionPropertyKey_AverageBitRate);
        let bitrate = i64::from(config.average_bitrate);
        // SAFETY: 会话有效；键是 SDK 常量。
        unsafe { set_session_int(raw, bitrate_key, bitrate, "设置平均码率") }?;
        let keyframe_key = sdk_constant!(kVTCompressionPropertyKey_MaxKeyFrameInterval);
        let keyframe_interval = i64::from(config.keyframe_interval);
        // SAFETY: 会话有效；键是 SDK 常量。
        unsafe { set_session_int(raw, keyframe_key, keyframe_interval, "设置关键帧间隔") }?;
        if config.use_frame_rate_hint {
            let frame_rate_key = sdk_constant!(kVTCompressionPropertyKey_ExpectedFrameRate);
            let frame_rate =
                f64::from(config.frame_rate_numerator) / f64::from(config.frame_rate_denominator);
            // SAFETY: 会话有效；键是 SDK 常量。
            unsafe { set_session_double(raw, frame_rate_key, frame_rate, "设置期望帧率") }?;
        }
        let primaries_key = sdk_constant!(kVTCompressionPropertyKey_ColorPrimaries);
        let primaries = primaries_value(config.color.primaries).map(<*const _>::cast);
        // SAFETY: 会话有效；键与值（若有）都是 SDK 常量。
        unsafe { set_session_property(raw, primaries_key, primaries, "设置色彩原色") }?;
        let transfer_key = sdk_constant!(kVTCompressionPropertyKey_TransferFunction);
        let transfer = transfer_value(config.color.transfer).map(<*const _>::cast);
        // SAFETY: 会话有效；键与值（若有）都是 SDK 常量。
        unsafe { set_session_property(raw, transfer_key, transfer, "设置传递函数") }?;
        let matrix_key = sdk_constant!(kVTCompressionPropertyKey_YCbCrMatrix);
        let matrix = matrix_value(config.color.matrix).map(<*const _>::cast);
        // SAFETY: 会话有效；键与值（若有）都是 SDK 常量。
        unsafe { set_session_property(raw, matrix_key, matrix, "设置 YCbCr 矩阵") }?;

        // SAFETY: 会话有效。
        let status = unsafe { sys::VTCompressionSessionPrepareToEncodeFrames(raw) };
        if status != NO_ERR {
            return Err(os_status_error(
                "准备 HEVC Main10 编码器",
                status,
                ErrorCode::Unsupported,
            ));
        }
        let mut using_hardware: sys::CFBooleanRef = ptr::null();
        let hardware_key =
            sdk_constant!(kVTCompressionPropertyKey_UsingHardwareAcceleratedVideoEncoder);
        // SAFETY: 会话有效；输出参数指向本栈帧；成功时得到 +1 引用。
        let status = unsafe {
            sys::VTSessionCopyProperty(
                raw.cast_const().cast(),
                hardware_key,
                allocator,
                (&raw mut using_hardware).cast(),
            )
        };
        // SAFETY: Copy 规则，`using_hardware` 为空或是 +1 引用。
        let using_hardware = unsafe { CfRef::from_create(using_hardware) };
        let hardware_accelerated = match using_hardware {
            // SAFETY: `flag` 是有效的 `CFBoolean`。
            Some(flag) if status == NO_ERR => unsafe { sys::CFBooleanGetValue(flag.get()) != 0 },
            _ => false,
        };
        if config.require_hardware && !hardware_accelerated {
            return Err(platform_error(
                ErrorCode::Unsupported,
                "VideoToolbox 未确认使用硬件 HEVC 编码器",
            ));
        }
        // SAFETY: 会话有效；返回值不归调用方所有（Get 规则）。
        let pool = unsafe { sys::VTCompressionSessionGetPixelBufferPool(raw) };
        // SAFETY: 非空时池有效；这里另持有一份引用。
        let Some(input_pool) = (unsafe { CfRef::retain(pool) }) else {
            return Err(platform_error(
                ErrorCode::Unsupported,
                "prepare 之后 VideoToolbox 没有给出 P010 pixel buffer pool",
            ));
        };
        Ok(Self {
            session,
            input_pool,
            config: *config,
            hardware_accelerated,
            finished: AtomicBool::new(false),
        })
    }

    /// 是否由硬件编码。
    #[must_use]
    pub fn hardware_accelerated(&self) -> bool {
        self.hardware_accelerated
    }

    fn ensure_running(&self) -> Status {
        if self.finished.load(Ordering::Acquire) {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "编码器已经结束或未就绪",
            ));
        }
        Ok(())
    }

    /// 提交一帧 host P010，并取走已经编完的样本。尺寸必须与配置一致。
    ///
    /// # Errors
    ///
    /// 编码器已结束、帧非法或尺寸不符、时间无效、输入池给出的布局非法、`VideoToolbox`
    /// 拒绝或丢弃这一帧，或之前的回调失败时返回错误。
    pub fn encode(
        &self,
        frame: &ConstP010Image<'_>,
        presentation_time: MediaTime,
        duration: MediaTime,
        completed: &mut Vec<Sample>,
    ) -> Status {
        self.ensure_running()?;
        frame.validate()?;
        if frame.width != self.config.width || frame.height != self.config.height {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "P010 尺寸与编码器配置不一致",
            ));
        }
        if !presentation_time.valid() || !duration.valid() || duration.value() <= 0 {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "编码需要有效的 PTS 与正的 duration",
            ));
        }

        let allocator = default_allocator();
        let mut raw: sys::CVPixelBufferRef = ptr::null_mut();
        // SAFETY: 池有效；输出参数指向本栈帧；成功时得到 +1 引用。
        let created = unsafe {
            sys::CVPixelBufferPoolCreatePixelBuffer(allocator, self.input_pool.get(), &raw mut raw)
        };
        // SAFETY: Create 规则，`raw` 为空或是 +1 引用。
        let pixel_buffer = unsafe { NativePixelBuffer::from_retained(raw.cast()) };
        let Some(pixel_buffer) = pixel_buffer.filter(|_| created == CV_RETURN_SUCCESS) else {
            return Err(os_status_error(
                "从编码器池取 P010 CVPixelBuffer",
                created,
                ErrorCode::IoError,
            ));
        };
        {
            let locked = PixelBufferLock::new(&pixel_buffer, false).map_err(|status| {
                os_status_error("锁定编码输入 CVPixelBuffer", status, ErrorCode::IoError)
            })?;
            let luma = locked.base_address(0);
            let chroma = locked.base_address(1);
            let luma_stride = locked.bytes_per_row(0);
            let chroma_stride = locked.bytes_per_row(1);
            let row_bytes = frame.width as usize * size_of::<u16>();
            if luma.is_null()
                || chroma.is_null()
                || luma_stride < row_bytes
                || chroma_stride < row_bytes
            {
                return Err(platform_error(
                    ErrorCode::InvalidFormat,
                    "编码器的 P010 池给出了非法的平面布局",
                ));
            }
            copy_plane(
                frame.luma.data,
                frame.luma.row_stride_bytes,
                luma,
                luma_stride,
                row_bytes,
                frame.height as usize,
            )?;
            copy_plane(
                frame.chroma.data,
                frame.chroma.row_stride_bytes,
                chroma,
                chroma_stride,
                row_bytes,
                (frame.height / 2) as usize,
            )?;
        }
        // SAFETY: 缓冲有效。
        unsafe { attach_color_spec(pixel_buffer.raw(), &self.config.color) };

        let pts = to_cm_time(presentation_time);
        let length = to_cm_time(duration);
        let mut flags: sys::VTEncodeInfoFlags = 0;
        // SAFETY: 会话与缓冲有效；输出参数指向本栈帧；`VideoToolbox` 自己保留缓冲。
        let status = unsafe {
            sys::VTCompressionSessionEncodeFrame(
                self.session.raw,
                pixel_buffer.raw(),
                pts,
                length,
                ptr::null(),
                ptr::null_mut(),
                &raw mut flags,
            )
        };
        if status != NO_ERR {
            return Err(os_status_error(
                "提交 HEVC Main10 编码帧",
                status,
                ErrorCode::IoError,
            ));
        }
        if flags & sys::kVTEncodeInfo_FrameDropped != 0 {
            return Err(platform_error(
                ErrorCode::IoError,
                "VideoToolbox 同步丢弃了编码帧",
            ));
        }
        self.session.target.drain_to(completed, false)
    }

    /// 仅向 `VideoToolbox` 提交原生输入帧，不顺带排空已完成样本队列。
    ///
    /// 专供独立提交线程使用，使消费侧可无竞争、严格按序地通过 [`Self::drain`] 实时取走回调样本。
    ///
    /// # Errors
    ///
    /// 编码器已结束、时间无效、缓冲格式/尺寸不匹配、`VideoToolbox` 拒绝或丢弃该帧时返回错误。
    pub fn submit_native(
        &self,
        frame: NativeEncoderFrame,
        presentation_time: MediaTime,
        duration: MediaTime,
    ) -> Status {
        if self.finished.load(Ordering::Acquire)
            || !presentation_time.valid()
            || !duration.valid()
            || duration.value() <= 0
        {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "Invalid native encoding state/frame/time",
            ));
        }
        let buffer = frame.buffer.raw();
        let format_matches = if self.config.bits_per_sample == 8 {
            frame.buffer.is_nv12()
        } else {
            frame.buffer.is_p010()
        };
        if !format_matches
            || frame.buffer.width() != self.config.width as usize
            || frame.buffer.height() != self.config.height as usize
        {
            return Err(platform_error(
                ErrorCode::IncompatibleSurface,
                "Native encoder requires matching P010 or NV12 surface",
            ));
        }
        // SAFETY: 缓冲由 `frame` 持有，有效。
        unsafe { attach_color_spec(buffer, &self.config.color) };
        let shared = &self.session.target;
        let id = {
            let mut state = lock(&shared.state);
            let id = state.next_native;
            state.next_native = id.wrapping_add(1).max(1);
            state.native_frames.insert(id, frame);
            id
        };
        let reference = ptr::without_provenance_mut::<c_void>(id);
        let pts = to_cm_time(presentation_time);
        let length = to_cm_time(duration);
        let mut flags: sys::VTEncodeInfoFlags = 0;
        let mut submitted = TimelineScope::new(
            "vt.encode.call",
            presentation_time,
            Arc::as_ptr(shared).addr(),
        );
        // SAFETY: 会话有效；缓冲由表里的 `frame` 持有，至少活到这一帧的回调结束；
        // `reference` 只是一个编号，回调不解引用它；输出参数指向本栈帧。
        let status = unsafe {
            sys::VTCompressionSessionEncodeFrame(
                self.session.raw,
                buffer,
                pts,
                length,
                ptr::null(),
                reference,
                &raw mut flags,
            )
        };
        submitted.finish();
        if status != NO_ERR {
            drop(shared.release_native(id));
            return Err(os_status_error(
                "Submit native HEVC frame",
                status,
                ErrorCode::IoError,
            ));
        }
        if flags & sys::kVTEncodeInfo_FrameDropped != 0 {
            drop(shared.release_native(id));
            return Err(platform_error(
                ErrorCode::IoError,
                "VideoToolbox dropped native frame",
            ));
        }
        Ok(())
    }

    /// 提交一帧原生输入，并取走已经编完的样本。
    ///
    /// `frame` 连同它的生产者资源被留到这一帧的编码回调完成（包括丢帧与出错的回调）。
    ///
    /// # Errors
    ///
    /// 编码器已结束、时间无效、缓冲格式/尺寸不匹配、`VideoToolbox` 拒绝或丢弃
    /// 这一帧，或之前的回调失败时返回错误。
    pub fn encode_native(
        &self,
        frame: NativeEncoderFrame,
        presentation_time: MediaTime,
        duration: MediaTime,
        completed: &mut Vec<Sample>,
    ) -> Status {
        self.submit_native(frame, presentation_time, duration)?;
        self.session.target.drain_to(completed, false)
    }

    /// 提交一帧 host NV12（8-bit 双平面），并取走已经编完的样本。尺寸必须与配置一致。
    ///
    /// # Errors
    ///
    /// 编码器已结束或非 8-bit、平面非法、时间无效、`VideoToolbox` 拒绝或丢弃这一帧时返回错误。
    #[expect(
        clippy::too_many_arguments,
        reason = "显式传入 NV12 双平面切片、行跨度与帧时间参数，避免额外封装结构体"
    )]
    pub fn encode_nv12(
        &self,
        luma_data: &[u8],
        luma_row_stride: usize,
        chroma_data: &[u8],
        chroma_row_stride: usize,
        presentation_time: MediaTime,
        duration: MediaTime,
        completed: &mut Vec<Sample>,
    ) -> Status {
        self.ensure_running()?;
        if self.config.bits_per_sample != 8 {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "当前编码器未配置为 8-bit NV12",
            ));
        }
        if !presentation_time.valid() || !duration.valid() || duration.value() <= 0 {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "编码需要有效的 PTS 与正的 duration",
            ));
        }
        let width = self.config.width as usize;
        let height = self.config.height as usize;
        let allocator = default_allocator();
        let mut raw: sys::CVPixelBufferRef = ptr::null_mut();
        // SAFETY: 池有效；输出参数指向本栈帧；成功时得到 +1 引用。
        let created = unsafe {
            sys::CVPixelBufferPoolCreatePixelBuffer(allocator, self.input_pool.get(), &raw mut raw)
        };
        // SAFETY: Create 规则。
        let pixel_buffer = unsafe { NativePixelBuffer::from_retained(raw.cast()) };
        let Some(pixel_buffer) = pixel_buffer.filter(|_| created == CV_RETURN_SUCCESS) else {
            return Err(os_status_error(
                "从编码器池取 NV12 CVPixelBuffer",
                created,
                ErrorCode::IoError,
            ));
        };
        {
            let locked = PixelBufferLock::new(&pixel_buffer, false).map_err(|status| {
                os_status_error("锁定 NV12 编码输入 CVPixelBuffer", status, ErrorCode::IoError)
            })?;
            let luma = locked.base_address(0);
            let chroma = locked.base_address(1);
            let dst_luma_stride = locked.bytes_per_row(0);
            let dst_chroma_stride = locked.bytes_per_row(1);
            if luma.is_null()
                || chroma.is_null()
                || dst_luma_stride < width
                || dst_chroma_stride < width
            {
                return Err(platform_error(
                    ErrorCode::InvalidFormat,
                    "编码器的 NV12 池给出了非法的平面布局",
                ));
            }
            copy_plane_bytes(luma_data, luma_row_stride, luma, dst_luma_stride, width, height)?;
            copy_plane_bytes(
                chroma_data,
                chroma_row_stride,
                chroma,
                dst_chroma_stride,
                width,
                height / 2,
            )?;
        }
        // SAFETY: 缓冲有效。
        unsafe { attach_color_spec(pixel_buffer.raw(), &self.config.color) };
        let pts = to_cm_time(presentation_time);
        let length = to_cm_time(duration);
        let mut flags: sys::VTEncodeInfoFlags = 0;
        // SAFETY: 会话与缓冲有效。
        let status = unsafe {
            sys::VTCompressionSessionEncodeFrame(
                self.session.raw,
                pixel_buffer.raw(),
                pts,
                length,
                ptr::null(),
                ptr::null_mut(),
                &raw mut flags,
            )
        };
        if status != NO_ERR {
            return Err(os_status_error(
                "提交 HEVC Main 8-bit 编码帧",
                status,
                ErrorCode::IoError,
            ));
        }
        if flags & sys::kVTEncodeInfo_FrameDropped != 0 {
            return Err(platform_error(
                ErrorCode::IoError,
                "VideoToolbox 同步丢弃了编码帧",
            ));
        }
        self.session.target.drain_to(completed, false)
    }

    /// 取走已经编完的样本。
    ///
    /// # Errors
    ///
    /// 之前的回调失败时返回错误。
    pub fn drain(&self, completed: &mut Vec<Sample>) -> Status {
        self.session.target.drain_to(completed, false)
    }

    /// 阻塞等待至少一个编码样本到达（或出错、或超时），用于消除背压轮询睡眠。
    pub fn wait_for_output(&self, timeout: Duration) {
        self.session.target.wait_for_output(timeout);
    }

    /// 编完全部已提交的帧并取走输出。重复调用只取输出。
    ///
    /// # Errors
    ///
    /// 结束编码失败，或之前的回调失败时返回错误。
    pub fn finish(&self, completed: &mut Vec<Sample>) -> Status {
        if !self.finished.load(Ordering::Acquire) {
            let invalid = sdk_constant!(kCMTimeInvalid);
            // SAFETY: 会话有效。
            let status =
                unsafe { sys::VTCompressionSessionCompleteFrames(self.session.raw, invalid) };
            if status != NO_ERR {
                return Err(os_status_error(
                    "结束 HEVC 编码",
                    status,
                    ErrorCode::IoError,
                ));
            }
            self.finished.store(true, Ordering::Release);
            // 在锁外析构生产者资源。
            let leftover = core::mem::take(&mut lock(&self.session.target.state).native_frames);
            drop(leftover);
        }
        self.session.target.drain_to(completed, true)
    }
}

fn copy_plane_bytes(
    source: &[u8],
    source_stride: usize,
    target: *mut u8,
    target_stride: usize,
    row_bytes: usize,
    rows: usize,
) -> Status {
    for row in 0..rows {
        let start = row * source_stride;
        let Some(line) = source.get(start..start + row_bytes) else {
            return Err(platform_error(
                ErrorCode::OutOfBounds,
                "NV12 平面范围不足以容纳全部行",
            ));
        };
        let destination = target.wrapping_add(row * target_stride);
        // SAFETY: 目标平面在锁定期内有效，第 `row` 行的 `row_bytes` 字节落在平面内；
        // 源恰有 `row_bytes` 字节；两者属于不同的分配。
        unsafe { ptr::copy_nonoverlapping(line.as_ptr(), destination, row_bytes) };
    }
    Ok(())
}

/// 把一个 host 平面逐行拷进锁定的 `CVPixelBuffer` 平面。
///
/// `target` 必须是锁定期内有效、至少 `rows` 行、每行 `target_stride` 字节（不小于
/// `row_bytes`）的平面；调用方已确认这些条件。
fn copy_plane(
    source: &[u16],
    source_stride: usize,
    target: *mut u8,
    target_stride: usize,
    row_bytes: usize,
    rows: usize,
) -> Status {
    // SAFETY: 把 `u16` 切片按字节重新解释：长度恰为 `size_of_val(source)`，`u8` 没有
    // 对齐要求，生存期与 `source` 相同。
    let bytes =
        unsafe { core::slice::from_raw_parts(source.as_ptr().cast::<u8>(), size_of_val(source)) };
    for row in 0..rows {
        let start = row * source_stride;
        let Some(line) = bytes.get(start..start + row_bytes) else {
            return Err(platform_error(
                ErrorCode::OutOfBounds,
                "P010 平面范围不足以容纳全部行",
            ));
        };
        let destination = target.wrapping_add(row * target_stride);
        // SAFETY: 目标平面在锁定期内有效，第 `row` 行的 `row_bytes` 字节落在平面内（见函数
        // 说明）；源恰有 `row_bytes` 字节；两者属于不同的分配。
        unsafe { ptr::copy_nonoverlapping(line.as_ptr(), destination, row_bytes) };
    }
    Ok(())
}

#[cfg(test)]
mod timing_tests {
    use super::*;

    fn sample(pts: i64, dts: i64) -> Sample {
        Sample {
            presentation_time: MediaTime::new_unchecked(pts, 30_000, clocks::PRESENTATION),
            decode_time: MediaTime::new_unchecked(dts, 30_000, clocks::DECODE),
            ..Sample::default()
        }
    }

    #[test]
    fn b_frames_use_previous_decode_slots_across_callback_batches() -> Status {
        let mut clock = DecodeClock::Priming;
        let mut first = [sample(100, 100), sample(5100, 1101), sample(2102, 2102)];
        assert!(!clock.prepare(&mut first[..2], false)?);
        assert!(clock.prepare(&mut first, false)?);
        assert_eq!(first.map(|s| s.decode_time.value()), [-1902, -901, 100]);

        let mut next = [sample(1101, 3300), sample(3300, 5100)];
        assert!(clock.prepare(&mut next, true)?);
        assert_eq!(next.map(|s| s.decode_time.value()), [1101, 2102]);
        Ok(())
    }

    #[test]
    fn short_or_already_shifted_streams_keep_decoder_timestamps() -> Status {
        let mut short = [sample(0, 0), sample(1, 1)];
        assert!(DecodeClock::Priming.prepare(&mut short, true)?);
        assert_eq!(short.map(|s| s.decode_time.value()), [0, 1]);
        let mut shifted = [sample(0, -2), sample(2, -1), sample(1, 0)];
        assert!(DecodeClock::Priming.prepare(&mut shifted, false)?);
        assert_eq!(shifted.map(|s| s.decode_time.value()), [-2, -1, 0]);
        Ok(())
    }
}
