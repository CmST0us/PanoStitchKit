// SPDX-License-Identifier: LicenseRef-Proprietary

//! 供 `apps/cutit`（Qt 6 QML + QRhi）静态链接的平台无关 C ABI。
//!
//! 所有结构体均为 `#[repr(C)]` POD 布局，与 `apps/cutit/src/cutit_ffi.h` 逐字段一致。

use std::ffi::{CStr, c_char, c_void};
use std::path::Path;
use std::sync::Arc;

use cutit_pal::{
    ExportJobSpec, HISTOGRAM_BINS, IMU_CURVE_POINTS, PanoStitchConfig, PanoSubjectRequest,
    PanoViewportCamera,
};

use crate::easing::eval_cubic_bezier;
use crate::engine::CutitEngine;
use crate::snapping::{SnapCandidate, SnapKind, find_nearest_snap};
use crate::srt::parse_subtitles;

/// 引擎异步通知回调类型。
pub type CutitNotifyFn = Option<extern "C" fn(*mut c_void)>;

/// 硬件能力快照（C ABI，只读）。
#[repr(C)]
pub struct CutitCapabilitiesC {
    /// GPU 后端枚举（0=CPU, 1=Metal, 2=CUDA, 3=Vulkan, 4=D3D12, 5=GLES）。
    pub gpu_api: u8,
    /// 视频加速枚举（0=SW, 1=VideoToolbox, 2=NVDEC/NVENC, 3=MF, 4=VAAPI, 5=MPP）。
    pub video_accel: u8,
    /// AI 加速枚举（0=CPU, 1=CoreML ANE, 2=TensorRT, 3=DirectML, 4=RKNN）。
    pub ai_accel: u8,
    /// 音频输出枚举（0=Null, 1=CoreAudio, 2=WASAPI, 3=PipeWire）。
    pub audio_api: u8,
    /// 是否支持零拷贝 GPU 互操作。
    pub zero_copy_gpu: u8,
    /// AI 80 类主体检测 + Re-ID 是否就绪。
    pub ai_tracking_ready: u8,
    /// 对齐填充。
    pub pad: [u8; 2],
    /// 平台名称。
    pub platform_name: [c_char; 64],
    /// GPU 设备名称。
    pub gpu_device_name: [c_char; 128],
    /// 紧凑硬件摘要徽章（如 `"Metal · VideoToolbox · ANE"`）。
    pub summary_badge: [c_char; 96],
}

/// 媒体探测元数据与缩略图/波形摘要（C ABI）。
#[repr(C)]
pub struct CutitMediaProbeC {
    /// 媒体类型（1=360° OSV, 2=StandardVideo, 3=Image, 4=Audio）。
    pub kind: u8,
    /// 是否含音频。
    pub has_audio: u8,
    /// 是否为 360° 全景素材。
    pub is_pano_360: u8,
    /// 是否含内参标定。
    pub has_calibration: u8,
    /// 是否含 IMU 轨迹。
    pub has_imu_track: u8,
    /// 对齐填充。
    pub pad: [u8; 3],
    /// 宽。
    pub width: u32,
    /// 高。
    pub height: u32,
    /// 总帧数。
    pub total_frames: u32,
    /// 帧率。
    pub fps: f32,
    /// 时长（秒）。
    pub duration_secs: f64,
    /// 文件大小（字节）。
    pub file_size_bytes: u64,
    /// IMU 帧数。
    pub imu_samples: u32,
    /// 默认偏航角。
    pub default_yaw_deg: f32,
    /// 默认俯仰角。
    pub default_pitch_deg: f32,
    /// 波形有效点数（0..=128）。
    pub waveform_count: u32,
    /// 音频波形峰值。
    pub waveform_peaks: [f32; 128],
    /// IMU 运动曲线。
    pub imu_curve: [f32; IMU_CURVE_POINTS],
    /// 展示名。
    pub display_name: [c_char; 128],
    /// 设备/编码器名。
    pub product_name: [c_char; 128],
    /// 分辨率文本。
    pub dimensions_text: [c_char; 64],
    /// 色彩空间。
    pub color_space: [c_char; 64],
    /// 位深。
    pub bit_depth: [c_char; 64],
    /// 错误文案。
    pub error_message: [c_char; 256],
}

/// 360° 实时播放快照（C ABI）。
#[repr(C)]
pub struct CutitPlaybackSnapshotC {
    /// 帧代次号。
    pub frame_generation: u64,
    /// 纹理宽。
    pub frame_width: u32,
    /// 纹理高。
    pub frame_height: u32,
    /// 帧语义（0=ERP, 1=Seam, 2=DualFisheye, 3=Flat2D）。
    pub source_kind: u32,
    /// 当前帧号。
    pub frame_index: u32,
    /// 总帧数。
    pub total_frames: u32,
    /// 原生帧率。
    pub content_fps: f32,
    /// 实测播放帧率。
    pub playback_fps: f32,
    /// 距上次上屏发布的精确秒数。
    pub frame_age_secs: f32,
    /// 是否播放中。
    pub is_playing: u8,
    /// 是否加载中。
    pub is_loading: u8,
    /// 是否有活动真实素材。
    pub has_real_source: u8,
    /// 对齐填充。
    pub pad: [u8; 5],
}

/// 360° 拼接与检视选项（C ABI）。
#[repr(C)]
pub struct CutitPanoStitchConfigC {
    /// 0=传统光流, 1=AI光流, 2=高精度。
    pub stitch_mode: i32,
    /// 防抖开关。
    pub stabilize: u8,
    /// 地平线锁定开关。
    pub horizon_correct: u8,
    /// 色散消除开关。
    pub achromatization: u8,
    /// 填充字节。
    pub pad: u8,
    /// 0=实时, 1=接缝, 2=双鱼眼, 3=视锥, 4=成片。
    pub inspect_mode: i32,
}

/// 烘焙关键帧（C ABI）。
#[repr(C)]
pub struct CutitKeyframeC {
    /// 视频帧号。
    pub frame: u32,
    /// 归一化时间位置 `0..1`。
    pub pos: f64,
    /// 偏航角。
    pub yaw_deg: f32,
    /// 俯仰角。
    pub pitch_deg: f32,
    /// 滚转角。
    pub roll_deg: f32,
    /// 视场角。
    pub fov_deg: f32,
}

/// AI 检测出的候选主体（C ABI）。
#[repr(C)]
pub struct CutitDetectedSubjectC {
    /// 左上 X。
    pub x: f32,
    /// 左上 Y。
    pub y: f32,
    /// 宽。
    pub width: f32,
    /// 高。
    pub height: f32,
    /// 置信度。
    pub confidence: f32,
    /// COCO 类别号。
    pub class_id: u8,
    /// 对齐填充。
    pub pad: [u8; 3],
    /// 中文类别名。
    pub label: [c_char; 32],
}

/// 主体跟踪启动请求（C ABI）。
#[repr(C)]
pub struct CutitSubjectRequestC {
    /// 锚点帧。
    pub anchor_frame: u32,
    /// 起始帧。
    pub start_frame: u32,
    /// 结束帧。
    pub end_frame: u32,
    /// 框左。
    pub box_u0: f32,
    /// 框上。
    pub box_v0: f32,
    /// 框右。
    pub box_u1: f32,
    /// 框下。
    pub box_v1: f32,
    /// 当前偏航。
    pub yaw_deg: f32,
    /// 当前俯仰。
    pub pitch_deg: f32,
    /// 当前滚转。
    pub roll_deg: f32,
    /// 当前视场。
    pub fov_deg: f32,
    /// 当前宽高比。
    pub aspect: f32,
    /// 当前渲染模式。
    pub render_mode: i32,
    /// 类别号（`-1` 自动）。
    pub target_class_id: i16,
    /// 对齐填充。
    pub pad: [u8; 2],
}

/// 主体跟踪状态摘要（C ABI）。
#[repr(C)]
pub struct CutitSubjectStateC {
    /// 0=空闲, 1=跟踪中, 2=就绪, 3=失败。
    pub status: u8,
    /// 是否启用了 AI Re-ID。
    pub used_ai_reid: u8,
    /// 语义类别号。
    pub target_class_id: i16,
    /// 跟踪进度。
    pub progress: f32,
    /// 修订号。
    pub revision: u64,
    /// 锚点帧。
    pub anchor_frame: u32,
    /// 已跟踪帧数。
    pub tracked_frames: u32,
    /// 总帧数。
    pub total_frames: u32,
    /// 锁定率。
    pub lock_ratio: f32,
    /// 语义标签。
    pub target_label: [c_char; 32],
}

/// 视口重投影后的实时跟踪框（C ABI）。
#[repr(C)]
pub struct CutitSubjectBoxC {
    /// 是否可见。
    pub visible: u8,
    /// 对齐填充。
    pub pad: [u8; 3],
    /// 左上 X。
    pub x: f32,
    /// 左上 Y。
    pub y: f32,
    /// 宽。
    pub width: f32,
    /// 高。
    pub height: f32,
    /// 锁定置信度。
    pub confidence: f32,
}

/// 统一导出请求（C ABI）。
#[repr(C)]
pub struct CutitExportRequestC {
    /// 输入路径。
    pub input_path: *const c_char,
    /// 输出路径。
    pub output_path: *const c_char,
    /// 资源包根目录。
    pub resource_root: *const c_char,
    /// 容器格式（`"mp4"` / `"mov"` / `"webm"`）。
    pub container_format: *const c_char,
    /// 视频编码器（`"h264"` / `"hevc"` / `"vp9"`）。
    pub video_codec: *const c_char,
    /// 编码策略（`"default"` / `"speed"` / `"realtime"`）。
    pub encoder_policy: *const c_char,
    /// 360° 关键帧序列化串。
    pub reframe_keyframes: *const c_char,
    /// 输出宽。
    pub output_width: u32,
    /// 输出高。
    pub output_height: u32,
    /// 输出帧率。
    pub fps: f32,
    /// 码率（bps）。
    pub bitrate_bps: u32,
    /// 最大帧数（0=全片）。
    pub max_frames: u32,
    /// 360° 静态偏航。
    pub reframe_yaw_deg: f32,
    /// 360° 静态俯仰。
    pub reframe_pitch_deg: f32,
    /// 360° 静态滚转。
    pub reframe_roll_deg: f32,
    /// 360° 静态视场。
    pub reframe_fov_deg: f32,
    /// 360° 投影模式。
    pub reframe_projection: u32,
    /// 常规裁剪起始秒。
    pub trim_start_secs: f64,
    /// 常规裁剪时长秒。
    pub trim_duration_secs: f64,
    /// 是否 360° 导出。
    pub is_pano_360: u8,
    /// 包含音频。
    pub include_audio: u8,
    /// 高精度拼接。
    pub high_precision: u8,
    /// AI 光流。
    pub ai_flow: u8,
    /// 防抖。
    pub stabilize: u8,
    /// 地平线锁定。
    pub horizon_correct: u8,
    /// 色散消除。
    pub achromatization: u8,
    /// 覆盖输出。
    pub overwrite: u8,
    /// 平面重取景。
    pub reframe: u8,
    /// 禁用 GOP 跳过。
    pub no_gop_skip: u8,
    /// 对齐填充。
    pub pad: [u8; 6],
}

/// 导出进度状态（C ABI）。
#[repr(C)]
pub struct CutitExportStateC {
    /// 正在导出。
    pub is_exporting: u8,
    /// 已结束。
    pub is_finished: u8,
    /// 出错。
    pub has_error: u8,
    /// 对齐填充。
    pub pad: u8,
    /// 进度比例 `0..1`。
    pub progress_ratio: f32,
    /// 当前帧。
    pub current_frame: u32,
    /// 总帧数。
    pub total_frames: u32,
    /// 实时帧率。
    pub fps: f32,
    /// 主状态文案。
    pub status: [c_char; 256],
    /// 详情文案。
    pub detail: [c_char; 256],
}

/// 解析出的单条字幕项（C ABI）。
#[repr(C)]
pub struct CutitSubtitleCueC {
    /// 开始秒。
    pub start_secs: f64,
    /// 结束秒。
    pub end_secs: f64,
    /// 文本内容。
    pub text: [c_char; 256],
}

fn write_c_buf<const N: usize>(dst: &mut [c_char; N], text: &str) {
    dst.fill(0);
    let bytes = text.as_bytes();
    let count = bytes.len().min(N.saturating_sub(1));
    for (i, &b) in bytes[..count].iter().enumerate() {
        dst[i] = b as c_char;
    }
}

fn write_c_slice(dst: &mut [c_char], text: &str) {
    if dst.is_empty() {
        return;
    }
    dst.fill(0);
    let bytes = text.as_bytes();
    let count = bytes.len().min(dst.len() - 1);
    for (i, &b) in bytes[..count].iter().enumerate() {
        dst[i] = b as c_char;
    }
}

unsafe fn read_c_str(ptr: *const c_char) -> String {
    if ptr.is_null() {
        return String::new();
    }
    // SAFETY: 调用方保证指针指向合法 NUL 结尾 C 字符串。
    unsafe { CStr::from_ptr(ptr) }
        .to_string_lossy()
        .into_owned()
}

fn fill_probe_c(probe: &cutit_pal::MediaProbe, out: &mut CutitMediaProbeC) {
    out.kind = probe.kind as u8;
    out.has_audio = u8::from(probe.has_audio);
    out.is_pano_360 = u8::from(probe.is_pano_360);
    out.has_calibration = u8::from(probe.has_calibration);
    out.has_imu_track = u8::from(probe.has_imu_track);
    out.pad = [0; 3];
    out.width = probe.width;
    out.height = probe.height;
    out.total_frames = probe.total_frames;
    out.fps = probe.fps;
    out.duration_secs = probe.duration_secs;
    out.file_size_bytes = probe.file_size_bytes;
    out.imu_samples = probe.imu_samples;
    out.default_yaw_deg = probe.default_yaw_deg;
    out.default_pitch_deg = probe.default_pitch_deg;
    let wf_n = probe.waveform.peaks.len().min(128);
    out.waveform_count = wf_n as u32;
    out.waveform_peaks.fill(0.0);
    out.waveform_peaks[..wf_n].copy_from_slice(&probe.waveform.peaks[..wf_n]);
    out.imu_curve = probe.imu_curve;
    write_c_buf(&mut out.display_name, &probe.display_name);
    write_c_buf(&mut out.product_name, &probe.product_name);
    write_c_buf(&mut out.dimensions_text, &probe.dimensions_text);
    write_c_buf(&mut out.color_space, &probe.color_space);
    write_c_buf(&mut out.bit_depth, &probe.bit_depth);
    out.error_message.fill(0);
}

/// 创建 CutIt 引擎实例。
#[unsafe(no_mangle)]
pub extern "C" fn cutit_create(
    notify_cb: CutitNotifyFn,
    user_data: *mut c_void,
) -> *mut CutitEngine {
    let ud = user_data as usize;
    let cb: Arc<dyn Fn() + Send + Sync> = Arc::new(move || {
        if let Some(f) = notify_cb {
            f(ud as *mut c_void);
        }
    });
    Box::into_raw(Box::new(CutitEngine::new(cb)))
}

/// 销毁 CutIt 引擎实例。
///
/// # Safety
/// `eng` 必须由 [`cutit_create`] 返回或为空，且不可重复释放。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cutit_destroy(eng: *mut CutitEngine) {
    if eng.is_null() {
        return;
    }
    // SAFETY: 指针来源于 `Box::into_raw`。
    drop(unsafe { Box::from_raw(eng) });
}

/// 读取当前平台硬件能力摘要（经 PAL 探测）。
///
/// # Safety
/// `eng` 与 `out_caps` 有效。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cutit_get_capabilities(
    eng: *const CutitEngine,
    out_caps: *mut CutitCapabilitiesC,
) {
    if eng.is_null() || out_caps.is_null() {
        return;
    }
    // SAFETY: 调用方保证 `eng` 有效。
    let engine = unsafe { &*eng };
    let caps = engine.capabilities();
    // SAFETY: 调用方保证 `out_caps` 可写。
    let out = unsafe { &mut *out_caps };
    out.gpu_api = caps.gpu_api as u8;
    out.video_accel = caps.video_accel as u8;
    out.ai_accel = caps.ai_accel as u8;
    out.audio_api = caps.audio_api as u8;
    out.zero_copy_gpu = u8::from(caps.zero_copy_gpu_interop);
    out.ai_tracking_ready = u8::from(engine.ai_tracking_available() || caps.ai_tracking_ready);
    out.pad = [0; 2];
    write_c_buf(&mut out.platform_name, &caps.platform_name);
    write_c_buf(&mut out.gpu_device_name, &caps.gpu_device_name);
    write_c_buf(&mut out.summary_badge, &caps.summary_badge);
}

/// 解析算法资源包路径。找到返回 1 并写入 `out_path`，否则返回 0。
///
/// # Safety
/// `eng` 有效；`configured` 可为空；`out_path` 若非空至少可写 `out_cap` 字节。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cutit_resolve_resources(
    eng: *const CutitEngine,
    configured: *const c_char,
    out_path: *mut c_char,
    out_cap: usize,
) -> i32 {
    if eng.is_null() {
        return 0;
    }
    // SAFETY: 调用方保证 `eng` 有效。
    let engine = unsafe { &*eng };
    // SAFETY: 调用方保证字符串指针有效或为空。
    let cfg = unsafe { read_c_str(configured) };
    if let Some(resolved) = engine.resolve_resources(&cfg) {
        if !out_path.is_null() && out_cap > 0 {
            // SAFETY: 调用方保证缓冲可写。
            let dst = unsafe { std::slice::from_raw_parts_mut(out_path, out_cap) };
            write_c_slice(dst, &resolved);
        }
        1
    } else {
        if !out_path.is_null() && out_cap > 0 {
            // SAFETY: 调用方保证缓冲可写。
            unsafe { *out_path = 0 };
        }
        0
    }
}

/// 设置算法资源包根目录。
///
/// # Safety
/// `eng` 有效，`root` 为有效 C 字符串或空。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cutit_set_resource_root(eng: *mut CutitEngine, root: *const c_char) {
    if eng.is_null() {
        return;
    }
    // SAFETY: 调用方保证 `eng` 有效。
    let engine = unsafe { &*eng };
    // SAFETY: 调用方保证字符串有效或为空。
    let r = unsafe { read_c_str(root) };
    engine.set_resource_root(r);
}

/// 探测任意媒体文件（360° OSV / 常规视频 / 图片 / 音频）的元数据、波形与首帧缩略图。成功返回 0，失败返回 -1。
///
/// # Safety
/// `eng` 与 `path` 有效；非空输出指针指向足够可写内存。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cutit_probe_media(
    eng: *const CutitEngine,
    path: *const c_char,
    out_probe: *mut CutitMediaProbeC,
    out_thumb_rgba: *mut u8,
    thumb_w: u32,
    thumb_h: u32,
    out_has_thumb: *mut u8,
) -> i32 {
    if eng.is_null() || path.is_null() {
        return -1;
    }
    // SAFETY: 调用方保证 `eng` 有效。
    let engine = unsafe { &*eng };
    // SAFETY: 调用方保证 `path` 有效。
    let path_str = unsafe { read_c_str(path) };
    let want_w = if out_thumb_rgba.is_null() { 0 } else { thumb_w };
    let want_h = if out_thumb_rgba.is_null() { 0 } else { thumb_h };

    match engine.probe_media(Path::new(&path_str), want_w, want_h) {
        Ok(probe) => {
            if !out_probe.is_null() {
                // SAFETY: 调用方保证 `out_probe` 可写。
                let out = unsafe { &mut *out_probe };
                fill_probe_c(&probe, out);
            }
            let copied = if !out_thumb_rgba.is_null()
                && probe.thumb_width == thumb_w
                && probe.thumb_height == thumb_h
                && probe.thumb_rgba.len() == (thumb_w as usize) * (thumb_h as usize) * 4
            {
                // SAFETY: 调用方保证 `out_thumb_rgba` 长度足够。
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(out_thumb_rgba, probe.thumb_rgba.len())
                };
                dst.copy_from_slice(&probe.thumb_rgba);
                1u8
            } else {
                0u8
            };
            if !out_has_thumb.is_null() {
                // SAFETY: 调用方保证可写。
                unsafe { *out_has_thumb = copied };
            }
            0
        }
        Err(err) => {
            if !out_probe.is_null() {
                // SAFETY: 调用方保证 `out_probe` 可写。
                let out = unsafe { &mut *out_probe };
                write_c_buf(&mut out.error_message, &err.to_string());
            }
            if !out_has_thumb.is_null() {
                // SAFETY: 调用方保证可写。
                unsafe { *out_has_thumb = 0 };
            }
            -1
        }
    }
}

/// 解码常规平面视频或图像在 `time_secs` 处的 RGBA8 帧，成功返回 1，失败返回 0。
///
/// # Safety
/// `eng`、`path` 有效，`dst_rgba` 至少有 `dst_capacity` 可写字节。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cutit_decode_media_frame_rgba(
    eng: *const CutitEngine,
    path: *const c_char,
    time_secs: f64,
    dst_rgba: *mut u8,
    dst_capacity: usize,
    out_w: *mut u32,
    out_h: *mut u32,
) -> u8 {
    if eng.is_null() || path.is_null() || dst_rgba.is_null() || dst_capacity == 0 {
        return 0;
    }
    // SAFETY: 调用方保证 `eng` 有效。
    let engine = unsafe { &*eng };
    // SAFETY: 调用方保证 `path` 有效。
    let path_str = unsafe { read_c_str(path) };
    let Ok(frame) = engine.decode_media_frame(Path::new(&path_str), time_secs) else {
        return 0;
    };
    if frame.rgba.len() > dst_capacity || frame.width == 0 || frame.height == 0 {
        return 0;
    }
    // SAFETY: 调用方保证 `dst_rgba` 至少可写 `dst_capacity` 字节。
    let dst = unsafe { std::slice::from_raw_parts_mut(dst_rgba, frame.rgba.len()) };
    dst.copy_from_slice(&frame.rgba);
    if !out_w.is_null() {
        // SAFETY: 调用方保证可写。
        unsafe { *out_w = frame.width };
    }
    if !out_h.is_null() {
        // SAFETY: 调用方保证可写。
        unsafe { *out_h = frame.height };
    }
    1
}

/// 激活一个 360° 全景素材进入实时硬件解码/拼接管线。成功返回 0，失败返回 -1。
///
/// # Safety
/// `eng` 与 `path` 有效；`out_probe` 可为空或指向有效结构体。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cutit_activate_pano_source(
    eng: *mut CutitEngine,
    path: *const c_char,
    out_probe: *mut CutitMediaProbeC,
) -> i32 {
    if eng.is_null() || path.is_null() {
        return -1;
    }
    // SAFETY: 调用方保证 `eng` 有效。
    let engine = unsafe { &*eng };
    // SAFETY: 调用方保证 `path` 有效。
    let path_str = unsafe { read_c_str(path) };
    match engine.activate_pano_source(Path::new(&path_str)) {
        Ok(probe) => {
            if !out_probe.is_null() {
                // SAFETY: 调用方保证 `out_probe` 可写。
                let out = unsafe { &mut *out_probe };
                fill_probe_c(&probe, out);
            }
            0
        }
        Err(err) => {
            if !out_probe.is_null() {
                // SAFETY: 调用方保证 `out_probe` 可写。
                let out = unsafe { &mut *out_probe };
                write_c_buf(&mut out.error_message, &err.to_string());
            }
            -1
        }
    }
}

/// 清空当前 360° 实时源。
///
/// # Safety
/// `eng` 有效。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cutit_clear_pano_source(eng: *mut CutitEngine) {
    if eng.is_null() {
        return;
    }
    // SAFETY: 调用方保证 `eng` 有效。
    unsafe { &*eng }.clear_pano_source();
}

/// 设置 360° 播放状态。
///
/// # Safety
/// `eng` 有效。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cutit_set_pano_playing(eng: *mut CutitEngine, playing: u8) {
    if eng.is_null() {
        return;
    }
    // SAFETY: 调用方保证 `eng` 有效。
    unsafe { &*eng }.set_pano_playing(playing != 0);
}

/// 切换 360° 播放/暂停。
///
/// # Safety
/// `eng` 有效。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cutit_toggle_pano_play(eng: *mut CutitEngine) {
    if eng.is_null() {
        return;
    }
    // SAFETY: 调用方保证 `eng` 有效。
    unsafe { &*eng }.toggle_pano_play();
}

/// 定位 360° 实时流至指定帧号。
///
/// # Safety
/// `eng` 有效。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cutit_seek_pano_frame(eng: *mut CutitEngine, frame_index: u32) {
    if eng.is_null() {
        return;
    }
    // SAFETY: 调用方保证 `eng` 有效。
    unsafe { &*eng }.seek_pano_frame(frame_index);
}

/// 更新 360° 拼接与防抖选项。
///
/// # Safety
/// `eng` 与 `cfg` 有效。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cutit_set_pano_stitch_config(
    eng: *mut CutitEngine,
    cfg: *const CutitPanoStitchConfigC,
) {
    if eng.is_null() || cfg.is_null() {
        return;
    }
    // SAFETY: 调用方保证 `eng` 有效。
    let engine = unsafe { &*eng };
    // SAFETY: 调用方保证 `cfg` 有效。
    let c = unsafe { &*cfg };
    engine.set_pano_stitch_config(PanoStitchConfig {
        stitch_mode: c.stitch_mode,
        stabilize: c.stabilize != 0,
        horizon_correct: c.horizon_correct != 0,
        achromatization: c.achromatization != 0,
        inspect_mode: c.inspect_mode,
    });
}

/// 读取最新 360° 播放与帧代次快照。
///
/// # Safety
/// `eng` 与 `out_snap` 有效。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cutit_get_playback_snapshot(
    eng: *const CutitEngine,
    out_snap: *mut CutitPlaybackSnapshotC,
) {
    if eng.is_null() || out_snap.is_null() {
        return;
    }
    // SAFETY: 调用方保证 `eng` 有效。
    let snap = unsafe { &*eng }.pano_snapshot();
    // SAFETY: 调用方保证 `out_snap` 可写。
    let out = unsafe { &mut *out_snap };
    out.frame_generation = snap.frame_generation;
    out.frame_width = snap.frame_width;
    out.frame_height = snap.frame_height;
    out.source_kind = snap.source_kind as u32;
    out.frame_index = snap.frame_index;
    out.total_frames = snap.total_frames;
    out.content_fps = snap.content_fps;
    out.playback_fps = snap.playback_fps;
    out.frame_age_secs = snap.frame_age_secs;
    out.is_playing = u8::from(snap.is_playing);
    out.is_loading = u8::from(snap.is_loading);
    out.has_real_source = u8::from(snap.has_real_source);
    out.pad = [0; 5];
}

/// 读取最新 64-bin RGB 直方图。
///
/// # Safety
/// `eng` 有效；`out_r`/`out_g`/`out_b` 各至少可写 64 个 `u32`。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cutit_get_histogram(
    eng: *const CutitEngine,
    out_r: *mut u32,
    out_g: *mut u32,
    out_b: *mut u32,
) {
    if eng.is_null() || out_r.is_null() || out_g.is_null() || out_b.is_null() {
        return;
    }
    // SAFETY: 调用方保证 `eng` 有效。
    let h = unsafe { &*eng }.pano_histogram();
    // SAFETY: 调用方保证可写。
    let r_dst = unsafe { std::slice::from_raw_parts_mut(out_r, HISTOGRAM_BINS) };
    r_dst.copy_from_slice(&h.r);
    // SAFETY: 调用方保证可写。
    let g_dst = unsafe { std::slice::from_raw_parts_mut(out_g, HISTOGRAM_BINS) };
    g_dst.copy_from_slice(&h.g);
    // SAFETY: 调用方保证可写。
    let b_dst = unsafe { std::slice::from_raw_parts_mut(out_b, HISTOGRAM_BINS) };
    b_dst.copy_from_slice(&h.b);
}

/// 读取最近一次错误信息。
///
/// # Safety
/// `eng` 有效，`out_buf` 至少可写 `out_cap` 字节。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cutit_get_last_error(
    eng: *const CutitEngine,
    out_buf: *mut c_char,
    out_cap: usize,
) {
    if eng.is_null() || out_buf.is_null() || out_cap == 0 {
        return;
    }
    // SAFETY: 调用方保证 `eng` 有效。
    let msg = unsafe { &*eng }.pano_last_error();
    // SAFETY: 调用方保证可写。
    let dst = unsafe { std::slice::from_raw_parts_mut(out_buf, out_cap) };
    write_c_slice(dst, &msg);
}

/// 若 360° 帧代次更新，拷贝 RGBA8 像素并写出元信息，返回新代次号；否则返回 0。
///
/// # Safety
/// `eng` 有效，`dst_rgba` 至少有 `dst_capacity` 可写字节。
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn cutit_copy_pano_frame_rgba(
    eng: *const CutitEngine,
    last_generation: u64,
    dst_rgba: *mut u8,
    dst_capacity: usize,
    out_w: *mut u32,
    out_h: *mut u32,
    out_source_kind: *mut u32,
    out_frame_index: *mut u32,
) -> u64 {
    if eng.is_null() || dst_rgba.is_null() || dst_capacity == 0 {
        return 0;
    }
    // SAFETY: 调用方保证 `eng` 有效。
    let engine = unsafe { &*eng };
    // SAFETY: 调用方保证缓冲可写。
    let dst = unsafe { std::slice::from_raw_parts_mut(dst_rgba, dst_capacity) };
    let Some((gen_id, w, h, kind, frame_index)) =
        engine.copy_pano_frame_if_newer(last_generation, dst)
    else {
        return 0;
    };
    if !out_w.is_null() {
        // SAFETY: 调用方保证可写。
        unsafe { *out_w = w };
    }
    if !out_h.is_null() {
        // SAFETY: 调用方保证可写。
        unsafe { *out_h = h };
    }
    if !out_source_kind.is_null() {
        // SAFETY: 调用方保证可写。
        unsafe { *out_source_kind = kind };
    }
    if !out_frame_index.is_null() {
        // SAFETY: 调用方保证可写。
        unsafe { *out_frame_index = frame_index };
    }
    gen_id
}

/// 启动 360° 视觉-IMU 移动速度分析。
///
/// # Safety
/// `eng` 有效。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cutit_start_velocity_analysis(eng: *mut CutitEngine) {
    if eng.is_null() {
        return;
    }
    // SAFETY: 调用方保证 `eng` 有效。
    unsafe { &*eng }.start_velocity_analysis();
}

/// 读取 360° 视觉-IMU 速度分析状态。
///
/// # Safety
/// `eng` 有效；非空输出指针可写。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cutit_get_velocity_state(
    eng: *const CutitEngine,
    out_status: *mut u8,
    out_progress: *mut f32,
    out_revision: *mut u64,
) {
    if eng.is_null() {
        return;
    }
    // SAFETY: 调用方保证 `eng` 有效。
    let st = unsafe { &*eng }.velocity_state();
    if !out_status.is_null() {
        // SAFETY: 调用方保证可写。
        unsafe { *out_status = st.status };
    }
    if !out_progress.is_null() {
        // SAFETY: 调用方保证可写。
        unsafe { *out_progress = st.progress };
    }
    if !out_revision.is_null() {
        // SAFETY: 调用方保证可写。
        unsafe { *out_revision = st.revision };
    }
}

/// 按整数帧号评估 360° 移动跟随方向。有效返回 1，否则 0。
///
/// # Safety
/// `eng` 有效；非空输出指针可写。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cutit_eval_imu_track_frame(
    eng: *const CutitEngine,
    frame_index: u32,
    smoothness: f32,
    follow_pitch: u8,
    reverse: u8,
    out_yaw_deg: *mut f32,
    out_pitch_deg: *mut f32,
) -> u8 {
    if eng.is_null() {
        return 0;
    }
    // SAFETY: 调用方保证 `eng` 有效。
    let Some((yaw, pitch)) = unsafe { &*eng }.eval_imu_track_frame(
        frame_index,
        smoothness,
        follow_pitch != 0,
        reverse != 0,
    ) else {
        return 0;
    };
    if !out_yaw_deg.is_null() {
        // SAFETY: 调用方保证可写。
        unsafe { *out_yaw_deg = yaw };
    }
    if !out_pitch_deg.is_null() {
        // SAFETY: 调用方保证可写。
        unsafe { *out_pitch_deg = pitch };
    }
    1
}

/// 按连续浮点帧位评估 360° 移动跟随方向（VSync 亚帧）。有效返回 1，否则 0。
///
/// # Safety
/// `eng` 有效；非空输出指针可写。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cutit_eval_imu_track_subframe(
    eng: *const CutitEngine,
    frame_pos: f64,
    smoothness: f32,
    follow_pitch: u8,
    reverse: u8,
    out_yaw_deg: *mut f32,
    out_pitch_deg: *mut f32,
) -> u8 {
    if eng.is_null() {
        return 0;
    }
    // SAFETY: 调用方保证 `eng` 有效。
    let Some((yaw, pitch)) = unsafe { &*eng }.eval_imu_track_subframe(
        frame_pos,
        smoothness,
        follow_pitch != 0,
        reverse != 0,
    ) else {
        return 0;
    };
    if !out_yaw_deg.is_null() {
        // SAFETY: 调用方保证可写。
        unsafe { *out_yaw_deg = yaw };
    }
    if !out_pitch_deg.is_null() {
        // SAFETY: 调用方保证可写。
        unsafe { *out_pitch_deg = pitch };
    }
    1
}

/// 获取 360° 移动跟随预览曲线样点。
///
/// # Safety
/// `eng` 有效，`out_curve_y` 至少可写 `count` 个 `f32`。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cutit_get_imu_track_curve(
    eng: *const CutitEngine,
    smoothness: f32,
    offset_yaw_deg: f32,
    reverse: u8,
    out_curve_y: *mut f32,
    count: u32,
) -> u32 {
    if eng.is_null() || out_curve_y.is_null() || count == 0 {
        return 0;
    }
    // SAFETY: 调用方保证 `eng` 有效。
    let pts =
        unsafe { &*eng }.imu_track_curve(smoothness, offset_yaw_deg, reverse != 0, count as usize);
    let n = pts.len().min(count as usize);
    if n == 0 {
        return 0;
    }
    // SAFETY: 调用方保证可写。
    let dst = unsafe { std::slice::from_raw_parts_mut(out_curve_y, n) };
    dst.copy_from_slice(&pts[..n]);
    n as u32
}

/// 烘焙 360° 移动跟随关键帧。
///
/// # Safety
/// `eng` 有效，`out_kfs` 至少可写 `max_count` 条。
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn cutit_bake_imu_keyframes(
    eng: *const CutitEngine,
    smoothness: f32,
    follow_pitch: u8,
    reverse: u8,
    offset_yaw_deg: f32,
    offset_pitch_deg: f32,
    roll_deg: f32,
    fov_deg: f32,
    max_error_deg: f32,
    max_count: u32,
    out_kfs: *mut CutitKeyframeC,
) -> u32 {
    if eng.is_null() || out_kfs.is_null() || max_count == 0 {
        return 0;
    }
    // SAFETY: 调用方保证 `eng` 有效。
    let kfs = unsafe { &*eng }.bake_imu_keyframes(
        smoothness,
        follow_pitch != 0,
        reverse != 0,
        offset_yaw_deg,
        offset_pitch_deg,
        roll_deg,
        fov_deg,
        max_error_deg,
        max_count as usize,
    );
    let n = kfs.len().min(max_count as usize);
    if n == 0 {
        return 0;
    }
    // SAFETY: 调用方保证可写。
    let dst = unsafe { std::slice::from_raw_parts_mut(out_kfs, n) };
    for (slot, kf) in dst.iter_mut().zip(kfs.iter()) {
        slot.frame = kf.frame;
        slot.pos = kf.pos;
        slot.yaw_deg = kf.yaw_deg;
        slot.pitch_deg = kf.pitch_deg;
        slot.roll_deg = kf.roll_deg;
        slot.fov_deg = kf.fov_deg;
    }
    n as u32
}

/// 格式化 360° 移动跟随导出关键帧串。
///
/// # Safety
/// `eng` 有效，`out_buf` 至少可写 `out_cap` 字节。
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn cutit_format_imu_keyframes(
    eng: *const CutitEngine,
    smoothness: f32,
    follow_pitch: u8,
    reverse: u8,
    offset_yaw_deg: f32,
    offset_pitch_deg: f32,
    roll_deg: f32,
    fov_deg: f32,
    out_buf: *mut c_char,
    out_cap: usize,
) -> i32 {
    if eng.is_null() || out_buf.is_null() || out_cap == 0 {
        return 0;
    }
    // SAFETY: 调用方保证 `eng` 有效。
    let spec = unsafe { &*eng }.format_imu_export_keyframes(
        smoothness,
        follow_pitch != 0,
        reverse != 0,
        offset_yaw_deg,
        offset_pitch_deg,
        roll_deg,
        fov_deg,
    );
    // SAFETY: 调用方保证可写。
    let dst = unsafe { std::slice::from_raw_parts_mut(out_buf, out_cap) };
    write_c_slice(dst, &spec);
    spec.len().min(out_cap.saturating_sub(1)) as i32
}

/// 在当前 360° 视口执行硬件 AI 全 80 类主体即时检测。
///
/// # Safety
/// `eng` 有效，`out_subjects` 至少可写 `max_count` 条。
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn cutit_detect_viewport_subjects(
    eng: *const CutitEngine,
    yaw_deg: f32,
    pitch_deg: f32,
    roll_deg: f32,
    fov_deg: f32,
    aspect: f32,
    render_mode: i32,
    conf_thresh: f32,
    out_subjects: *mut CutitDetectedSubjectC,
    max_count: u32,
) -> u32 {
    if eng.is_null() || out_subjects.is_null() || max_count == 0 {
        return 0;
    }
    let cam = PanoViewportCamera {
        yaw_deg,
        pitch_deg,
        roll_deg,
        fov_deg,
        aspect,
        render_mode,
    };
    // SAFETY: 调用方保证 `eng` 有效。
    let dets = unsafe { &*eng }.detect_viewport_subjects(cam, conf_thresh);
    let n = dets.len().min(max_count as usize);
    if n == 0 {
        return 0;
    }
    // SAFETY: 调用方保证可写。
    let dst = unsafe { std::slice::from_raw_parts_mut(out_subjects, n) };
    for (slot, d) in dst.iter_mut().zip(dets.iter()) {
        slot.x = d.x;
        slot.y = d.y;
        slot.width = d.width;
        slot.height = d.height;
        slot.confidence = d.confidence;
        slot.class_id = d.class_id;
        slot.pad = [0; 3];
        write_c_buf(&mut slot.label, &d.label);
    }
    n as u32
}

/// 启动 360° 双向球面主体跟踪。
///
/// # Safety
/// `eng` 与 `req` 有效。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cutit_start_subject_tracking(
    eng: *mut CutitEngine,
    req: *const CutitSubjectRequestC,
) -> u8 {
    if eng.is_null() || req.is_null() {
        return 0;
    }
    // SAFETY: 调用方保证 `eng` 有效。
    let engine = unsafe { &*eng };
    // SAFETY: 调用方保证 `req` 有效。
    let r = unsafe { &*req };
    u8::from(engine.start_subject_tracking(PanoSubjectRequest {
        anchor_frame: r.anchor_frame,
        start_frame: r.start_frame,
        end_frame: r.end_frame,
        box_u0: r.box_u0,
        box_v0: r.box_v0,
        box_u1: r.box_u1,
        box_v1: r.box_v1,
        camera: PanoViewportCamera {
            yaw_deg: r.yaw_deg,
            pitch_deg: r.pitch_deg,
            roll_deg: r.roll_deg,
            fov_deg: r.fov_deg,
            aspect: r.aspect,
            render_mode: r.render_mode,
        },
        target_class_id: r.target_class_id,
    }))
}

/// 停止进行中的主体跟踪。
///
/// # Safety
/// `eng` 有效。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cutit_stop_subject_tracking(eng: *mut CutitEngine) {
    if eng.is_null() {
        return;
    }
    // SAFETY: 调用方保证 `eng` 有效。
    unsafe { &*eng }.stop_subject_tracking();
}

/// 清除主体跟踪轨迹。
///
/// # Safety
/// `eng` 有效。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cutit_clear_subject_track(eng: *mut CutitEngine) {
    if eng.is_null() {
        return;
    }
    // SAFETY: 调用方保证 `eng` 有效。
    unsafe { &*eng }.clear_subject_track();
}

/// 读取主体跟踪状态。
///
/// # Safety
/// `eng` 与 `out_state` 有效。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cutit_get_subject_track_state(
    eng: *const CutitEngine,
    out_state: *mut CutitSubjectStateC,
) {
    if eng.is_null() || out_state.is_null() {
        return;
    }
    // SAFETY: 调用方保证 `eng` 有效。
    let st = unsafe { &*eng }.subject_track_state();
    // SAFETY: 调用方保证 `out_state` 可写。
    let out = unsafe { &mut *out_state };
    out.status = st.status;
    out.used_ai_reid = u8::from(st.used_ai_reid);
    out.target_class_id = st.target_class_id;
    out.progress = st.progress;
    out.revision = st.revision;
    out.anchor_frame = st.anchor_frame;
    out.tracked_frames = st.tracked_frames;
    out.total_frames = st.total_frames;
    out.lock_ratio = st.lock_ratio;
    write_c_buf(&mut out.target_label, &st.target_label);
}

/// 按连续浮点帧位评估主体跟随构图相机姿态。
///
/// # Safety
/// `eng` 有效；非空输出指针可写。
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn cutit_eval_subject_track_subframe(
    eng: *const CutitEngine,
    frame_pos: f64,
    smoothness: f32,
    framing_mode: u8,
    follow_pitch: u8,
    auto_zoom: u8,
    base_fov_deg: f32,
    aspect: f32,
    render_mode: i32,
    out_yaw_deg: *mut f32,
    out_pitch_deg: *mut f32,
    out_fov_deg: *mut f32,
) -> u8 {
    if eng.is_null() {
        return 0;
    }
    // SAFETY: 调用方保证 `eng` 有效。
    let Some((yaw, pitch, fov)) = unsafe { &*eng }.eval_subject_track_subframe(
        frame_pos,
        smoothness,
        framing_mode,
        follow_pitch != 0,
        auto_zoom != 0,
        base_fov_deg,
        aspect,
        render_mode,
    ) else {
        return 0;
    };
    if !out_yaw_deg.is_null() {
        // SAFETY: 调用方保证可写。
        unsafe { *out_yaw_deg = yaw };
    }
    if !out_pitch_deg.is_null() {
        // SAFETY: 调用方保证可写。
        unsafe { *out_pitch_deg = pitch };
    }
    if !out_fov_deg.is_null() {
        // SAFETY: 调用方保证可写。
        unsafe { *out_fov_deg = fov };
    }
    1
}

/// 将当前帧跟踪主体重投影回视口屏幕矩形。
///
/// # Safety
/// `eng` 与 `out_box` 有效。
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn cutit_project_subject_box(
    eng: *const CutitEngine,
    frame_pos: f64,
    smoothness: f32,
    yaw_deg: f32,
    pitch_deg: f32,
    roll_deg: f32,
    fov_deg: f32,
    aspect: f32,
    render_mode: i32,
    out_box: *mut CutitSubjectBoxC,
) -> u8 {
    if eng.is_null() || out_box.is_null() {
        return 0;
    }
    let cam = PanoViewportCamera {
        yaw_deg,
        pitch_deg,
        roll_deg,
        fov_deg,
        aspect,
        render_mode,
    };
    // SAFETY: 调用方保证 `eng` 有效。
    let maybe = unsafe { &*eng }.project_subject_box(frame_pos, smoothness, cam);
    // SAFETY: 调用方保证 `out_box` 可写。
    let out = unsafe { &mut *out_box };
    let Some(b) = maybe else {
        out.visible = 0;
        return 0;
    };
    out.visible = u8::from(b.visible);
    out.pad = [0; 3];
    out.x = b.x;
    out.y = b.y;
    out.width = b.width;
    out.height = b.height;
    out.confidence = b.confidence;
    out.visible
}

/// 获取主体跟踪时间轴预览曲线。
///
/// # Safety
/// `eng` 有效，`out_curve_y` 至少可写 `count` 个 `f32`。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cutit_get_subject_track_curve(
    eng: *const CutitEngine,
    smoothness: f32,
    offset_yaw_deg: f32,
    out_curve_y: *mut f32,
    count: u32,
) -> u32 {
    if eng.is_null() || out_curve_y.is_null() || count == 0 {
        return 0;
    }
    // SAFETY: 调用方保证 `eng` 有效。
    let pts = unsafe { &*eng }.subject_track_curve(smoothness, offset_yaw_deg, count as usize);
    let n = pts.len().min(count as usize);
    if n == 0 {
        return 0;
    }
    // SAFETY: 调用方保证可写。
    let dst = unsafe { std::slice::from_raw_parts_mut(out_curve_y, n) };
    dst.copy_from_slice(&pts[..n]);
    n as u32
}

/// 烘焙主体跟踪关键帧。
///
/// # Safety
/// `eng` 有效，`out_kfs` 至少可写 `max_count` 条。
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn cutit_bake_subject_keyframes(
    eng: *const CutitEngine,
    smoothness: f32,
    framing_mode: u8,
    follow_pitch: u8,
    auto_zoom: u8,
    offset_yaw_deg: f32,
    offset_pitch_deg: f32,
    roll_deg: f32,
    base_fov_deg: f32,
    aspect: f32,
    render_mode: i32,
    max_error_deg: f32,
    max_count: u32,
    out_kfs: *mut CutitKeyframeC,
) -> u32 {
    if eng.is_null() || out_kfs.is_null() || max_count == 0 {
        return 0;
    }
    // SAFETY: 调用方保证 `eng` 有效。
    let kfs = unsafe { &*eng }.bake_subject_keyframes(
        smoothness,
        framing_mode,
        follow_pitch != 0,
        auto_zoom != 0,
        offset_yaw_deg,
        offset_pitch_deg,
        roll_deg,
        base_fov_deg,
        aspect,
        render_mode,
        max_error_deg,
        max_count as usize,
    );
    let n = kfs.len().min(max_count as usize);
    if n == 0 {
        return 0;
    }
    // SAFETY: 调用方保证可写。
    let dst = unsafe { std::slice::from_raw_parts_mut(out_kfs, n) };
    for (slot, kf) in dst.iter_mut().zip(kfs.iter()) {
        slot.frame = kf.frame;
        slot.pos = kf.pos;
        slot.yaw_deg = kf.yaw_deg;
        slot.pitch_deg = kf.pitch_deg;
        slot.roll_deg = kf.roll_deg;
        slot.fov_deg = kf.fov_deg;
    }
    n as u32
}

/// 格式化主体跟踪导出关键帧串。
///
/// # Safety
/// `eng` 有效，`out_buf` 至少可写 `out_cap` 字节。
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn cutit_format_subject_keyframes(
    eng: *const CutitEngine,
    smoothness: f32,
    framing_mode: u8,
    follow_pitch: u8,
    auto_zoom: u8,
    offset_yaw_deg: f32,
    offset_pitch_deg: f32,
    roll_deg: f32,
    base_fov_deg: f32,
    aspect: f32,
    render_mode: i32,
    out_buf: *mut c_char,
    out_cap: usize,
) -> i32 {
    if eng.is_null() || out_buf.is_null() || out_cap == 0 {
        return 0;
    }
    // SAFETY: 调用方保证 `eng` 有效。
    let spec = unsafe { &*eng }.format_subject_export_keyframes(
        smoothness,
        framing_mode,
        follow_pitch != 0,
        auto_zoom != 0,
        offset_yaw_deg,
        offset_pitch_deg,
        roll_deg,
        base_fov_deg,
        aspect,
        render_mode,
    );
    // SAFETY: 调用方保证可写。
    let dst = unsafe { std::slice::from_raw_parts_mut(out_buf, out_cap) };
    write_c_slice(dst, &spec);
    spec.len().min(out_cap.saturating_sub(1)) as i32
}

/// 启动统一硬件导出任务。成功返回 0，失败返回 -1。
///
/// # Safety
/// `eng` 与 `req` 及其内嵌字符串指针有效。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cutit_start_export(
    eng: *mut CutitEngine,
    req: *const CutitExportRequestC,
) -> i32 {
    if eng.is_null() || req.is_null() {
        return -1;
    }
    // SAFETY: 调用方保证 `eng` 有效。
    let engine = unsafe { &*eng };
    // SAFETY: 调用方保证 `req` 有效。
    let r = unsafe { &*req };
    // SAFETY: 调用方保证字符串指针有效或为空。
    let input_path = unsafe { read_c_str(r.input_path) };
    // SAFETY: 调用方保证字符串指针有效或为空。
    let output_path = unsafe { read_c_str(r.output_path) };
    // SAFETY: 调用方保证字符串指针有效或为空。
    let resource_root = unsafe { read_c_str(r.resource_root) };
    // SAFETY: 调用方保证字符串指针有效或为空。
    let container_format = unsafe { read_c_str(r.container_format) };
    // SAFETY: 调用方保证字符串指针有效或为空。
    let video_codec = unsafe { read_c_str(r.video_codec) };
    // SAFETY: 调用方保证字符串指针有效或为空。
    let encoder_policy = unsafe { read_c_str(r.encoder_policy) };
    // SAFETY: 调用方保证字符串指针有效或为空。
    let reframe_keyframes = unsafe { read_c_str(r.reframe_keyframes) };

    let spec = ExportJobSpec {
        input_path: input_path.into(),
        output_path: output_path.into(),
        resource_root,
        is_pano_360: r.is_pano_360 != 0,
        container_format: if container_format.is_empty() {
            "mp4".to_string()
        } else {
            container_format
        },
        video_codec: if video_codec.is_empty() {
            "h264".to_string()
        } else {
            video_codec
        },
        output_width: r.output_width,
        output_height: r.output_height,
        fps: r.fps.clamp(12.0, 120.0),
        bitrate_bps: r.bitrate_bps,
        max_frames: r.max_frames,
        include_audio: r.include_audio != 0,
        high_precision: r.high_precision != 0,
        ai_flow: r.ai_flow != 0,
        stabilize: r.stabilize != 0,
        horizon_correct: r.horizon_correct != 0,
        achromatization: r.achromatization != 0,
        overwrite: r.overwrite != 0,
        reframe: r.reframe != 0,
        reframe_yaw_deg: r.reframe_yaw_deg,
        reframe_pitch_deg: r.reframe_pitch_deg,
        reframe_roll_deg: r.reframe_roll_deg,
        reframe_fov_deg: r.reframe_fov_deg,
        reframe_projection: r.reframe_projection,
        reframe_keyframes,
        no_gop_skip: r.no_gop_skip != 0,
        encoder_policy: if encoder_policy.is_empty() {
            "speed".to_string()
        } else {
            encoder_policy
        },
        trim_start_secs: r.trim_start_secs,
        trim_duration_secs: r.trim_duration_secs,
    };

    match engine.start_export(spec) {
        Ok(()) => 0,
        Err(_) => -1,
    }
}

/// 取消导出任务。
///
/// # Safety
/// `eng` 有效。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cutit_cancel_export(eng: *mut CutitEngine) {
    if eng.is_null() {
        return;
    }
    // SAFETY: 调用方保证 `eng` 有效。
    unsafe { &*eng }.cancel_export();
}

/// 读取最新导出进度。
///
/// # Safety
/// `eng` 与 `out_state` 有效。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cutit_get_export_state(
    eng: *const CutitEngine,
    out_state: *mut CutitExportStateC,
) {
    if eng.is_null() || out_state.is_null() {
        return;
    }
    // SAFETY: 调用方保证 `eng` 有效。
    let st = unsafe { &*eng }.export_progress();
    // SAFETY: 调用方保证 `out_state` 可写。
    let out = unsafe { &mut *out_state };
    out.is_exporting = u8::from(st.is_exporting);
    out.is_finished = u8::from(st.is_finished);
    out.has_error = u8::from(st.has_error);
    out.pad = 0;
    out.progress_ratio = st.progress_ratio;
    out.current_frame = st.current_frame;
    out.total_frames = st.total_frames;
    out.fps = st.fps;
    write_c_buf(&mut out.status, &st.status);
    write_c_buf(&mut out.detail, &st.detail);
}

/// 三次贝塞尔缓动求值（供 QML 曲线编辑器与关键帧插值共享同一数学内核）。
#[unsafe(no_mangle)]
pub extern "C" fn cutit_eval_cubic_bezier(x1: f64, y1: f64, x2: f64, y2: f64, t: f64) -> f64 {
    eval_cubic_bezier(x1, y1, x2, y2, t)
}

/// 解析 `.SRT` / `.ASS` 字幕文件，返回写入 `out_cues` 的字幕条数。
///
/// # Safety
/// `path` 为有效 C 字符串，`out_cues` 至少可写 `max_count` 条。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cutit_parse_subtitle_file(
    path: *const c_char,
    out_cues: *mut CutitSubtitleCueC,
    max_count: u32,
) -> u32 {
    if path.is_null() || out_cues.is_null() || max_count == 0 {
        return 0;
    }
    // SAFETY: 调用方保证 `path` 有效。
    let p = unsafe { read_c_str(path) };
    let Ok(content) = std::fs::read_to_string(&p) else {
        return 0;
    };
    let cues = parse_subtitles(&content);
    let n = cues.len().min(max_count as usize);
    if n == 0 {
        return 0;
    }
    // SAFETY: 调用方保证 `out_cues` 至少可写 `max_count` 条。
    let dst = unsafe { std::slice::from_raw_parts_mut(out_cues, n) };
    for (slot, cue) in dst.iter_mut().zip(cues.iter()) {
        slot.start_secs = cue.start_secs;
        slot.end_secs = cue.end_secs;
        write_c_buf(&mut slot.text, &cue.text);
    }
    n as u32
}

/// 计算时间轴双边磁吸对齐点。返回命中的吸附类型（0=未命中, 1=播放头, 2=片段边缘, 3=书签, 4=零点）。
///
/// # Safety
/// `candidate_times` 与 `candidate_kinds` 至少包含 `candidate_count` 个可读元素；非空输出指针可写。
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn cutit_snap_time(
    target_start_secs: f64,
    duration_secs: f64,
    candidate_times: *const f64,
    candidate_kinds: *const u8,
    candidate_count: u32,
    threshold_secs: f64,
    out_snapped_start: *mut f64,
    out_indicator_secs: *mut f64,
) -> u8 {
    let mut cands = Vec::with_capacity(candidate_count as usize);
    if !candidate_times.is_null() && !candidate_kinds.is_null() && candidate_count > 0 {
        // SAFETY: 调用方保证数组有效且长度至少 `candidate_count`。
        let ts = unsafe { std::slice::from_raw_parts(candidate_times, candidate_count as usize) };
        // SAFETY: 调用方保证数组有效且长度至少 `candidate_count`。
        let ks = unsafe { std::slice::from_raw_parts(candidate_kinds, candidate_count as usize) };
        for (&t, &k) in ts.iter().zip(ks.iter()) {
            let kind = match k {
                1 => SnapKind::Playhead,
                2 => SnapKind::ElementEdge,
                3 => SnapKind::Bookmark,
                4 => SnapKind::TimelineStart,
                _ => SnapKind::None,
            };
            cands.push(SnapCandidate { time_secs: t, kind });
        }
    }
    let res = find_nearest_snap(target_start_secs, duration_secs, &cands, threshold_secs);
    if !out_snapped_start.is_null() {
        // SAFETY: 调用方保证可写。
        unsafe { *out_snapped_start = res.snapped_time_secs };
    }
    if !out_indicator_secs.is_null() {
        // SAFETY: 调用方保证可写。
        unsafe { *out_indicator_secs = res.indicator_time_secs };
    }
    res.kind as u8
}
