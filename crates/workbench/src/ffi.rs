// SPDX-License-Identifier: LicenseRef-Proprietary

//! 供 Qt 6 C++ 壳层静态链接的零开销 C ABI 接口。
//!
//! 所有结构体均采用 `#[repr(C)]` POD 布局，与 `apps/workbench-qt/src/pano_ffi.h` 逐字段一致。

use std::ffi::{CStr, c_char, c_void};
use std::path::Path;

use crate::engine::{HISTOGRAM_BINS, IMU_CURVE_SAMPLES, StitchOptions, WorkbenchEngine};
use crate::export_task::{ExportTaskConfig, resolve_resource_directory};
use crate::imu_track::ImuSmoothConfig;
use pano_camera_dji::{ColorGrade, ColorPipeline, DisplayTarget, HdrStyle};
use pano_recipe_studio::display_preview::{HdrPreview, monitor_table};

fn color_output(mode: u32) -> Option<(Option<DisplayTarget>, bool, HdrStyle)> {
    let (base, style) = match mode {
        0..=6 => (mode, HdrStyle::Bright),
        7..=10 => (mode - 4, HdrStyle::Accurate),
        11..=14 => (mode - 8, HdrStyle::Professional),
        _ => return None,
    };
    let view = match base {
        0 | 2 => None,
        1 => Some(DisplayTarget::Rec709),
        3 => Some(DisplayTarget::Hlg),
        4 => Some(DisplayTarget::Pq1000),
        5 => Some(DisplayTarget::Pq2000),
        6 => Some(DisplayTarget::Pq4000),
        _ => return None,
    };
    Some((view, base == 2, style))
}

fn preview_input(recovery: u32, avata: bool, grade: ColorGrade) -> Option<ColorPipeline> {
    let (spec, input) = match recovery {
        0 => ("none", DisplayTarget::Rec709),
        1 => ("dlog-m", DisplayTarget::Rec709),
        2 | 5 => ("none", DisplayTarget::Hlg),
        3 | 6 => ("none", DisplayTarget::Pq1000),
        4 => ("dlog", DisplayTarget::Rec709),
        7 => ("dlog2", DisplayTarget::Rec709),
        8 => ("dlog-mavic3", DisplayTarget::Rec709),
        _ => return None,
    };
    ColorPipeline::resolve_for_clip(
        spec,
        None,
        avata,
        input.color(),
        grade,
        matches!(recovery, 5 | 6),
    )
    .ok()
}

/// 唤醒回调类型。
pub type PanoNotifyFn = Option<extern "C" fn(*mut c_void)>;

/// 播放与帧代次快照（C ABI）。
#[repr(C)]
pub struct PanoPlaybackSnapshot {
    pub frame_generation: u64,
    pub frame_width: u32,
    pub frame_height: u32,
    pub source_kind: u32,
    pub frame_index: u32,
    pub total_frames: u32,
    pub content_fps: f32,
    pub playback_fps: f32,
    pub frame_age_secs: f32,
    pub is_playing: u8,
    pub is_loading: u8,
    pub has_real_source: u8,
    pub gpu_backend: u8,
    pub _pad: [u8; 4],
}

/// 素材元信息与 IMU 曲线摘要（C ABI）。
#[repr(C)]
pub struct PanoMetadataC {
    pub product_name: [c_char; 128],
    pub dimensions: [c_char; 64],
    pub color_space: [c_char; 64],
    pub bit_depth: [c_char; 64],
    pub total_frames: u32,
    pub fps: f32,
    pub duration_secs: f64,
    pub imu_samples: u32,
    pub has_calibration: u8,
    pub has_imu_track: u8,
    pub avata: u8,
    pub software_sdr: u8,
    pub default_yaw_deg: f32,
    pub default_pitch_deg: f32,
    pub imu_curve: [f32; IMU_CURVE_SAMPLES],
    pub error_message: [c_char; 256],
}

/// IMU 移动跟随轨迹化简后的关键帧（C ABI）。
#[repr(C)]
pub struct PanoImuKeyframeC {
    pub frame: u32,
    pub pos: f64,
    pub yaw_deg: f32,
    pub pitch_deg: f32,
    pub roll_deg: f32,
    pub fov_deg: f32,
}

/// 拼接与检视选项（C ABI）。
#[repr(C)]
pub struct PanoStitchOptionsC {
    /// 0 = 传统光流, 1 = AI 光流, 2 = 高精度, 3 = 智能增强。
    pub stitch_mode: i32,
    pub stabilize: u8,
    pub horizon_correct: u8,
    pub achromatization: u8,
    /// 0 = 实时, 1 = 接缝, 2 = 双鱼眼, 3 = 视锥, 4 = 成片。
    pub inspect_mode: i32,
}

/// 导出任务请求（C ABI）。
#[repr(C)]
pub struct PanoExportRequestC {
    pub input_path: *const c_char,
    pub output_path: *const c_char,
    pub resource_root: *const c_char,
    pub output_width: u32,
    pub output_height: u32,
    pub bitrate_bps: u32,
    pub max_frames: u32,
    pub high_precision: u8,
    pub ai_flow: u8,
    pub stabilize: u8,
    pub horizon_correct: u8,
    pub achromatization: u8,
    pub overwrite: u8,
    pub reframe: u8,
    pub reframe_yaw_deg: f32,
    pub reframe_pitch_deg: f32,
    pub reframe_roll_deg: f32,
    pub reframe_fov_deg: f32,
    pub reframe_projection: u32,
    pub reframe_keyframes: *const c_char,
    pub no_gop_skip: u8,
    pub encoder_policy: *const c_char,
    pub dlog_lut: u8,
    pub denoise: u8,
}

/// 导出进度状态（C ABI）。
#[repr(C)]
pub struct PanoExportStateC {
    pub is_exporting: u8,
    pub is_finished: u8,
    pub has_error: u8,
    pub progress_ratio: f32,
    pub current_frame: u32,
    pub total_frames: u32,
    pub fps: f32,
    pub status: [c_char; 256],
    pub detail: [c_char; 256],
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
    // SAFETY: 调用方保证传入有效 NUL 结尾 C 字符串。
    unsafe { CStr::from_ptr(ptr) }
        .to_string_lossy()
        .into_owned()
}

/// 创建工作台引擎实例。
#[unsafe(no_mangle)]
pub extern "C" fn pano_wb_create(
    notify_cb: PanoNotifyFn,
    user_data: *mut c_void,
) -> *mut WorkbenchEngine {
    Box::into_raw(Box::new(WorkbenchEngine::new(notify_cb, user_data)))
}

/// 销毁工作台引擎实例。
///
/// # Safety
/// `wb` 必须为 [`pano_wb_create`] 返回的有效指针或空指针，且不可重复释放。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pano_wb_destroy(wb: *mut WorkbenchEngine) {
    if wb.is_null() {
        return;
    }
    // SAFETY: 指针来源于 `Box::into_raw`。
    drop(unsafe { Box::from_raw(wb) });
}

/// 探测指定 OSV/MP4 的真实元数据、IMU 曲线与首帧缩略图。成功返回 0，失败返回 -1。
///
/// # Safety
/// `path` 为有效 NUL 结尾字符串；非空的输出指针均指向足够大的可写内存。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pano_wb_probe_clip(
    path: *const c_char,
    out_meta: *mut PanoMetadataC,
    out_thumb_rgba: *mut u8,
    thumb_w: u32,
    thumb_h: u32,
    out_has_thumb: *mut u8,
) -> i32 {
    if path.is_null() {
        return -1;
    }
    // SAFETY: 调用方保证 `path` 有效。
    let path_str = unsafe { read_c_str(path) };
    let want_w = if out_thumb_rgba.is_null() { 0 } else { thumb_w };
    let want_h = if out_thumb_rgba.is_null() { 0 } else { thumb_h };

    match WorkbenchEngine::probe_clip(Path::new(&path_str), want_w, want_h) {
        Ok(probe) => {
            if !out_meta.is_null() {
                // SAFETY: 调用方保证 `out_meta` 可写。
                let out = unsafe { &mut *out_meta };
                write_c_buf(&mut out.product_name, &probe.product_name);
                write_c_buf(&mut out.dimensions, &probe.dimensions);
                write_c_buf(&mut out.color_space, &probe.color_space);
                write_c_buf(&mut out.bit_depth, &probe.bit_depth);
                out.total_frames = probe.total_frames;
                out.fps = probe.fps;
                out.duration_secs = probe.duration_secs;
                out.imu_samples = probe.imu_samples;
                out.avata = u8::from(probe.avata);
                out.software_sdr = u8::from(probe.software_sdr);
                out.has_calibration = u8::from(probe.has_calibration);
                out.has_imu_track = u8::from(probe.has_imu_track);
                out.default_yaw_deg = probe.default_yaw_deg;
                out.default_pitch_deg = probe.default_pitch_deg;
                out.imu_curve = probe.imu_curve;
                out.error_message.fill(0);
            }
            let copied_thumb = if !out_thumb_rgba.is_null()
                && probe.thumb_width == thumb_w
                && probe.thumb_height == thumb_h
                && probe.thumb_rgba.len() == (thumb_w as usize) * (thumb_h as usize) * 4
            {
                // SAFETY: 调用方保证 `out_thumb_rgba` 具有 `thumb_w * thumb_h * 4` 可写字节。
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(out_thumb_rgba, probe.thumb_rgba.len())
                };
                dst.copy_from_slice(&probe.thumb_rgba);
                1u8
            } else {
                0u8
            };
            if !out_has_thumb.is_null() {
                // SAFETY: 调用方保证指针可写。
                unsafe { *out_has_thumb = copied_thumb };
            }
            0
        }
        Err(err) => {
            if !out_meta.is_null() {
                // SAFETY: 调用方保证 `out_meta` 可写。
                let out = unsafe { &mut *out_meta };
                write_c_buf(&mut out.error_message, &err);
            }
            if !out_has_thumb.is_null() {
                // SAFETY: 调用方保证指针可写。
                unsafe { *out_has_thumb = 0 };
            }
            -1
        }
    }
}

/// 激活指定素材进入实时解码与预览管线。成功返回 0，失败返回 -1。
///
/// # Safety
/// `wb`、`path` 有效；`out_meta` 可为空或指向有效结构体。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pano_wb_activate_source(
    wb: *mut WorkbenchEngine,
    path: *const c_char,
    out_meta: *mut PanoMetadataC,
) -> i32 {
    if wb.is_null() || path.is_null() {
        return -1;
    }
    // SAFETY: 调用方保证指针有效。
    let engine = unsafe { &*wb };
    // SAFETY: 调用方保证 `path` 有效。
    let path_str = unsafe { read_c_str(path) };
    match engine.activate_source(Path::new(&path_str)) {
        Ok(probe) => {
            if !out_meta.is_null() {
                // SAFETY: 调用方保证 `out_meta` 可写。
                let out = unsafe { &mut *out_meta };
                write_c_buf(&mut out.product_name, &probe.product_name);
                write_c_buf(&mut out.dimensions, &probe.dimensions);
                write_c_buf(&mut out.color_space, &probe.color_space);
                write_c_buf(&mut out.bit_depth, &probe.bit_depth);
                out.total_frames = probe.total_frames;
                out.fps = probe.fps;
                out.duration_secs = probe.duration_secs;
                out.imu_samples = probe.imu_samples;
                out.avata = u8::from(probe.avata);
                out.software_sdr = u8::from(probe.software_sdr);
                out.has_calibration = u8::from(probe.has_calibration);
                out.has_imu_track = u8::from(probe.has_imu_track);
                out.default_yaw_deg = probe.default_yaw_deg;
                out.default_pitch_deg = probe.default_pitch_deg;
                out.imu_curve = probe.imu_curve;
                out.error_message.fill(0);
            }
            0
        }
        Err(err) => {
            if !out_meta.is_null() {
                // SAFETY: 调用方保证 `out_meta` 可写。
                let out = unsafe { &mut *out_meta };
                write_c_buf(&mut out.error_message, &err);
            }
            -1
        }
    }
}

/// 清空当前活动素材。
///
/// # Safety
/// `wb` 有效。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pano_wb_clear_source(wb: *mut WorkbenchEngine) {
    if wb.is_null() {
        return;
    }
    // SAFETY: 调用方保证 `wb` 有效。
    unsafe { &*wb }.clear_source();
}

/// 解析并校验算法资源目录；找到返回 1 并写入绝对路径，否则返回 0。
///
/// # Safety
/// `configured` 可为空；`out_path` 若非空至少可写 `out_cap` 字节。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pano_wb_resolve_resources(
    configured: *const c_char,
    out_path: *mut c_char,
    out_cap: usize,
) -> i32 {
    // SAFETY: 调用方保证字符串指针有效或为空。
    let cfg = unsafe { read_c_str(configured) };
    if let Some(resolved) = resolve_resource_directory(&cfg) {
        if !out_path.is_null() && out_cap > 0 {
            // SAFETY: 调用方保证 `out_path` 拥有 `out_cap` 可写字节。
            let dst = unsafe { std::slice::from_raw_parts_mut(out_path, out_cap) };
            write_c_slice(dst, &resolved);
        }
        1
    } else {
        if !out_path.is_null() && out_cap > 0 {
            // SAFETY: 调用方保证 `out_path` 拥有 `out_cap` 可写字节。
            unsafe { *out_path = 0 };
        }
        0
    }
}

/// 更新引擎使用的算法资源目录。
///
/// # Safety
/// `wb` 有效，`root` 为有效 C 字符串或空。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pano_wb_set_resource_root(wb: *mut WorkbenchEngine, root: *const c_char) {
    if wb.is_null() {
        return;
    }
    // SAFETY: 调用方保证指针有效。
    let engine = unsafe { &*wb };
    // SAFETY: 调用方保证字符串有效。
    let r = unsafe { read_c_str(root) };
    engine.set_resource_root(r);
}

/// 设置播放状态。
///
/// # Safety
/// `wb` 有效。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pano_wb_set_playing(wb: *mut WorkbenchEngine, playing: u8) {
    if wb.is_null() {
        return;
    }
    // SAFETY: 调用方保证 `wb` 有效。
    unsafe { &*wb }.set_playing(playing != 0);
}

/// 切换播放/暂停。
///
/// # Safety
/// `wb` 有效。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pano_wb_toggle_play(wb: *mut WorkbenchEngine) {
    if wb.is_null() {
        return;
    }
    // SAFETY: 调用方保证 `wb` 有效。
    unsafe { &*wb }.toggle_play();
}

/// 定位至指定帧号。
///
/// # Safety
/// `wb` 有效。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pano_wb_seek_frame(wb: *mut WorkbenchEngine, frame_index: u32) {
    if wb.is_null() {
        return;
    }
    // SAFETY: 调用方保证 `wb` 有效。
    unsafe { &*wb }.seek_frame(frame_index);
}

/// 更新拼接与检视选项。
///
/// # Safety
/// `wb` 与 `opts` 有效。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pano_wb_set_stitch_options(
    wb: *mut WorkbenchEngine,
    opts: *const PanoStitchOptionsC,
) {
    if wb.is_null() || opts.is_null() {
        return;
    }
    // SAFETY: 调用方保证指针有效。
    let engine = unsafe { &*wb };
    // SAFETY: 调用方保证指针有效。
    let o = unsafe { &*opts };
    engine.set_stitch_options(StitchOptions {
        stitch_mode: o.stitch_mode,
        stabilize: o.stabilize != 0,
        horizon_correct: o.horizon_correct != 0,
        achromatization: o.achromatization != 0,
        inspect_mode: o.inspect_mode,
    });
}

/// 读取最新播放与帧快照。
///
/// # Safety
/// `wb` 与 `out_snap` 有效。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pano_wb_get_snapshot(
    wb: *const WorkbenchEngine,
    out_snap: *mut PanoPlaybackSnapshot,
) {
    if wb.is_null() || out_snap.is_null() {
        return;
    }
    // SAFETY: 调用方保证指针有效。
    let snap = unsafe { &*wb }.snapshot();
    // SAFETY: 调用方保证指针可写。
    let out = unsafe { &mut *out_snap };
    out.frame_generation = snap.frame_generation;
    out.frame_width = snap.frame_width;
    out.frame_height = snap.frame_height;
    out.source_kind = snap.source_kind;
    out.frame_index = snap.frame_index;
    out.total_frames = snap.total_frames;
    out.content_fps = snap.content_fps;
    out.playback_fps = snap.playback_fps;
    out.frame_age_secs = snap.frame_age_secs;
    out.is_playing = u8::from(snap.is_playing);
    out.is_loading = u8::from(snap.is_loading);
    out.has_real_source = u8::from(snap.has_real_source);
    out.gpu_backend = snap.gpu_backend;
    out._pad = [0; 4];
}

/// 读取最新一帧的 64-bin RGB 直方图（0..=1000）。
///
/// # Safety
/// `wb` 有效；`out_r`/`out_g`/`out_b` 各至少有 64 个 `u32` 可写元素。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pano_wb_get_histogram(
    wb: *const WorkbenchEngine,
    out_r: *mut u32,
    out_g: *mut u32,
    out_b: *mut u32,
) {
    if wb.is_null() || out_r.is_null() || out_g.is_null() || out_b.is_null() {
        return;
    }
    // SAFETY: 调用方保证指针有效。
    let h = unsafe { &*wb }.histogram();
    // SAFETY: 调用方保证 `out_r` 至少有 `HISTOGRAM_BINS` 个可写元素。
    let r_dst = unsafe { std::slice::from_raw_parts_mut(out_r, HISTOGRAM_BINS) };
    r_dst.copy_from_slice(&h.r);
    // SAFETY: 调用方保证 `out_g` 至少有 `HISTOGRAM_BINS` 个可写元素。
    let g_dst = unsafe { std::slice::from_raw_parts_mut(out_g, HISTOGRAM_BINS) };
    g_dst.copy_from_slice(&h.g);
    // SAFETY: 调用方保证 `out_b` 至少有 `HISTOGRAM_BINS` 个可写元素。
    let b_dst = unsafe { std::slice::from_raw_parts_mut(out_b, HISTOGRAM_BINS) };
    b_dst.copy_from_slice(&h.b);
}

/// 读取最近一次错误信息。
///
/// # Safety
/// `wb` 有效，`out_buf` 至少可写 `out_cap` 字节。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pano_wb_get_error(
    wb: *const WorkbenchEngine,
    out_buf: *mut c_char,
    out_cap: usize,
) {
    if wb.is_null() || out_buf.is_null() || out_cap == 0 {
        return;
    }
    // SAFETY: 调用方保证指针有效。
    let msg = unsafe { &*wb }.last_error();
    // SAFETY: 调用方保证缓冲可写。
    let dst = unsafe { std::slice::from_raw_parts_mut(out_buf, out_cap) };
    write_c_slice(dst, &msg);
}

/// 若最新帧代次大于 `last_generation`，拷贝 RGBA8 像素并原子写出对应帧号，返回新代次号；否则返回 0。
///
/// # Safety
/// `wb` 有效，`dst_rgba` 至少有 `dst_capacity` 可写字节；非空输出指针可写。
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn pano_wb_copy_frame_rgba(
    wb: *const WorkbenchEngine,
    last_generation: u64,
    dst_rgba: *mut u8,
    dst_capacity: usize,
    out_w: *mut u32,
    out_h: *mut u32,
    out_source_kind: *mut u32,
    out_frame_index: *mut u32,
) -> u64 {
    if wb.is_null() || dst_rgba.is_null() || dst_capacity == 0 {
        return 0;
    }
    // SAFETY: 调用方保证指针有效。
    let engine = unsafe { &*wb };
    // SAFETY: 调用方保证缓冲可写。
    let dst = unsafe { std::slice::from_raw_parts_mut(dst_rgba, dst_capacity) };
    let Some((gen_id, w, h, kind, frame_index)) = engine.copy_frame_if_newer(last_generation, dst)
    else {
        return 0;
    };
    if !out_w.is_null() {
        // SAFETY: 调用方保证指针可写。
        unsafe { *out_w = w };
    }
    if !out_h.is_null() {
        // SAFETY: 调用方保证指针可写。
        unsafe { *out_h = h };
    }
    if !out_source_kind.is_null() {
        // SAFETY: 调用方保证指针可写。
        unsafe { *out_source_kind = kind };
    }
    if !out_frame_index.is_null() {
        // SAFETY: 调用方保证指针可写。
        unsafe { *out_frame_index = frame_index };
    }
    gen_id
}

/// 若最新帧代次大于 `last_generation`，拷贝 RGBA8 像素并原子写出对应帧号与精确发布年龄秒数，返回新代次号。
///
/// # Safety
/// `wb` 有效，`dst_rgba` 至少有 `dst_capacity` 可写字节；非空输出指针可写。
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn pano_wb_copy_frame_rgba_timed(
    wb: *const WorkbenchEngine,
    last_generation: u64,
    dst_rgba: *mut u8,
    dst_capacity: usize,
    out_w: *mut u32,
    out_h: *mut u32,
    out_source_kind: *mut u32,
    out_frame_index: *mut u32,
    out_frame_age_secs: *mut f32,
) -> u64 {
    if wb.is_null() || dst_rgba.is_null() || dst_capacity == 0 {
        return 0;
    }
    // SAFETY: 调用方保证指针有效。
    let engine = unsafe { &*wb };
    // SAFETY: 调用方保证缓冲可写。
    let dst = unsafe { std::slice::from_raw_parts_mut(dst_rgba, dst_capacity) };
    let Some((gen_id, w, h, kind, frame_index, age_secs)) =
        engine.copy_frame_if_newer_timed(last_generation, dst)
    else {
        return 0;
    };
    if !out_w.is_null() {
        // SAFETY: 调用方保证指针可写。
        unsafe { *out_w = w };
    }
    if !out_h.is_null() {
        // SAFETY: 调用方保证指针可写。
        unsafe { *out_h = h };
    }
    if !out_source_kind.is_null() {
        // SAFETY: 调用方保证指针可写。
        unsafe { *out_source_kind = kind };
    }
    if !out_frame_index.is_null() {
        // SAFETY: 调用方保证指针可写。
        unsafe { *out_frame_index = frame_index };
    }
    if !out_frame_age_secs.is_null() {
        // SAFETY: 调用方保证指针可写。
        unsafe { *out_frame_age_secs = age_secs };
    }
    gen_id
}

/// 启动后台硬件导出任务（支持完整 360° ERP 与 DirectReframe 关键帧直出）。
///
/// # Safety
/// `wb`、`req` 及其内嵌字符串指针有效。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pano_wb_start_export(
    wb: *mut WorkbenchEngine,
    req: *const PanoExportRequestC,
) -> i32 {
    if req.is_null() {
        return -1;
    }
    // SAFETY: 调用方保证 req 指向有效的旧版请求结构。
    let r = unsafe { &*req };
    let mode = if r.high_precision != 0 { 2 } else { i32::from(r.ai_flow != 0) };
    // SAFETY: 传递原始指针，生命周期与本次调用一致。
    unsafe { pano_wb_start_export_with_mode(wb, req, mode) }
}

/// 使用显式拼接模式启动导出。模式编号同 `PanoStitchOptionsC::stitch_mode`。
///
/// # Safety
/// `wb`、`req` 及其内嵌字符串指针有效。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pano_wb_start_export_with_mode(
    wb: *mut WorkbenchEngine, req: *const PanoExportRequestC, mode: i32,
) -> i32 {
    // SAFETY: Same lifetime and validity requirements as this entry point.
    unsafe { pano_wb_start_color_export(wb, req, mode, pano_camera_dji::ColorGrade::default(), 0) }
}

/// Start a graded export, preserving the ABI of older request structures.
///
/// # Safety
/// The request and embedded strings are valid for this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pano_wb_start_color_export(
    wb: *mut WorkbenchEngine,
    req: *const PanoExportRequestC,
    mode: i32,
    grade: pano_camera_dji::ColorGrade,
    output_mode: u32,
) -> i32 {
    let Some((output_display, hdr_enhance, hdr_style)) = color_output(output_mode) else {
        return -1;
    };
    if grade.validate().is_err() {
        return -1;
    }
    if wb.is_null() || req.is_null() || !(0..=3).contains(&mode) {
        return -1;
    }
    // SAFETY: 调用方保证指针有效。
    let engine = unsafe { &*wb };
    // SAFETY: 调用方保证指针有效。
    let r = unsafe { &*req };
    // SAFETY: 调用方保证字符串有效。
    let input_path = unsafe { read_c_str(r.input_path) };
    // SAFETY: 调用方保证字符串有效。
    let output_path = unsafe { read_c_str(r.output_path) };
    // SAFETY: 调用方保证字符串有效。
    let resource_root = unsafe { read_c_str(r.resource_root) };
    // SAFETY: 调用方保证字符串有效。
    let reframe_keyframes = unsafe { read_c_str(r.reframe_keyframes) };
    // SAFETY: 调用方保证字符串有效。
    let encoder_policy = unsafe { read_c_str(r.encoder_policy) };

    engine.start_export(ExportTaskConfig {
        input_path,
        output_path,
        resource_root,
        recipe_index: 0,
        high_precision: mode == 2,
        ai_flow: mode == 1,
        smart_stitch: mode == 3,
        horizon_correct: r.horizon_correct != 0,
        stabilize: r.stabilize != 0,
        achromatization: r.achromatization != 0,
        output_width: r.output_width as usize,
        output_height: r.output_height as usize,
        bitrate: r.bitrate_bps,
        max_frames: r.max_frames as usize,
        overwrite: r.overwrite != 0,
        reframe: r.reframe != 0,
        reframe_yaw_deg: r.reframe_yaw_deg,
        reframe_pitch_deg: r.reframe_pitch_deg,
        reframe_roll_deg: r.reframe_roll_deg,
        reframe_fov_deg: r.reframe_fov_deg,
        reframe_projection: r.reframe_projection,
        reframe_keyframes,
        no_gop_skip: r.no_gop_skip != 0,
        encoder_policy,
        lens_mode: "auto".to_string(),
        grade,
        output_display,
        hdr_enhance,
        hdr_style,
        color_lut: match r.dlog_lut {
            0 => "",
            4 => "dlog",
            7 => "dlog2",
            8 => "dlog-mavic3",
            _ => "dlog-m",
        }
        .to_string(),
        denoise: r.denoise,
    });
    0
}

/// Fill 33 horizontal blue slices. Return 0 for no table, 1 for trilinear, 2 for tetrahedral.
///
/// # Safety
/// `dst` has room for `count` floats. Each texel is RGBA32F.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pano_wb_color_table(
    recovery: u32,
    avata: bool,
    grade: pano_camera_dji::ColorGrade,
    output_mode: u32,
    dst: *mut f32,
    count: usize,
) -> u32 {
    const N: usize = 33;
    if dst.is_null() || count < N * N * N * 4 {
        return 0;
    }
    let Some(lut) = preview_table(recovery, avata, grade, output_mode) else {
        return 0;
    };
    // SAFETY: Caller supplies space for all entries and the length was checked above.
    let pixels = unsafe { core::slice::from_raw_parts_mut(dst, N * N * N * 4) };
    for b in 0..N {
        for g in 0..N {
            for r in 0..N {
                let i = 4 * ((g * N + b) * N + r);
                let [red, green, blue] = lut.sample([r, g, b].map(|v| v as f32 / (N - 1) as f32));
                pixels[i..i + 4].copy_from_slice(&[red, green, blue, 1.]);
            }
        }
    }
    if lut.tetrahedral { 2 } else { 1 }
}

fn preview_table(
    recovery: u32,
    avata: bool,
    grade: ColorGrade,
    output_mode: u32,
) -> Option<pano_camera_dji::CubeLut3D> {
    let (target, false, style) = color_output(output_mode)? else {
        return None;
    };
    let mut color = preview_input(recovery, avata, grade)?;
    if let Some(target) = target {
        color = color.to_display_with_style(target, style).ok()?;
    }
    monitor_table(color, target).ok()?
}

/// Pack the native 33³ or 64³ LUT into eight columns of blue slices.
///
/// # Safety
/// The Qt caller supplies a 512 × 512 RGBA32F atlas and a writable LUT size.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pano_wb_color_atlas(
    recovery: u32,
    avata: bool,
    grade: ColorGrade,
    output: u32,
    dst: *mut f32,
    count: usize,
    size: *mut u32,
) -> u32 {
    const WIDTH: usize = 8 * 64;
    const COUNT: usize = WIDTH * 8 * 64 * 4;
    if dst.is_null() || size.is_null() || count < COUNT {
        return 0;
    }
    let Some(lut) = preview_table(recovery, avata, grade, output) else {
        return 0;
    };
    let n = lut.size;
    if n > 64 {
        return 0;
    }
    // SAFETY: pointers and required length have been checked above.
    unsafe {
        *size = n as u32;
    }
    // SAFETY: dst covers COUNT floats by the caller contract.
    let pixels = unsafe { core::slice::from_raw_parts_mut(dst, COUNT) };
    for (b, slice) in lut.table.chunks_exact(n * n).enumerate() {
        for (g, row) in slice.chunks_exact(n).enumerate() {
            let offset = 4 * ((b / 8 * n + g) * WIDTH + b % 8 * n);
            for (dst, &[r, g, b]) in pixels[offset..offset + 4 * n].chunks_exact_mut(4).zip(row) {
                dst.copy_from_slice(&[r, g, b, 1.]);
            }
        }
    }
    if lut.tetrahedral { 2 } else { 1 }
}

/// Open a clip-local neural HDR monitor for the Qt render thread.
///
/// # Safety
/// `root` points to a NUL-terminated path.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pano_wb_hdr_monitor_new(
    root: *const c_char,
    recovery: u32,
    avata: bool,
    grade: ColorGrade,
    output_mode: u32,
) -> *mut HdrPreview {
    let Some((target, _, _)) = color_output(output_mode) else {
        return std::ptr::null_mut();
    };
    let Some(color) = preview_input(recovery, avata, grade) else {
        return std::ptr::null_mut();
    };
    // SAFETY: the Qt renderer keeps its UTF-8 path alive throughout the call.
    let root = unsafe { read_c_str(root) };
    HdrPreview::for_display(Path::new(&root), color, target)
        .map_or(std::ptr::null_mut(), |monitor| {
            Box::into_raw(Box::new(monitor))
        })
}

/// Render the SDR soft proof of a neural HDR frame.
///
/// # Safety
/// The handle is exclusively owned by the caller and `rgba` contains `count` writable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pano_wb_hdr_monitor_render(
    handle: *mut HdrPreview,
    w: u32,
    h: u32,
    frame: u64,
    rgba: *mut u8,
    count: usize,
) -> bool {
    if handle.is_null() || rgba.is_null() || count > isize::MAX as usize {
        return false;
    }
    // SAFETY: the renderer owns this session exclusively.
    let monitor = unsafe { &mut *handle };
    // SAFETY: the renderer supplies a live mutable frame of the indicated length.
    let pixels = unsafe { core::slice::from_raw_parts_mut(rgba, count) };
    monitor
        .render(w as usize, h as usize, frame, pixels)
        .is_ok()
}

/// Release a Qt HDR session on its owning render thread.
///
/// # Safety
/// The handle was returned by `pano_wb_hdr_monitor_new` and has not been released.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pano_wb_hdr_monitor_free(handle: *mut HdrPreview) {
    if !handle.is_null() {
        // SAFETY: ownership is returned exactly once by the renderer.
        drop(unsafe { Box::from_raw(handle) });
    }
}

/// 将任意章节分段（`_001.OSV`/`_002.OSV`）或伴生代理（`.LRF`）路径归一化为逻辑主素材路径。
///
/// # Safety
/// `path` 为有效 NUL 结尾字符串；`out_path` 至少可写 `out_cap` 字节。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pano_wb_canonical_clip_path(
    path: *const c_char,
    out_path: *mut c_char,
    out_cap: usize,
) -> i32 {
    if path.is_null() || out_path.is_null() || out_cap == 0 {
        return -1;
    }
    // SAFETY: 调用方保证 `path` 有效。
    let raw = unsafe { read_c_str(path) };
    let canonical = pano_container_osv::canonical_clip_identity(Path::new(&raw));
    // SAFETY: 调用方保证 `out_path` 至少有 `out_cap` 可写字节。
    let dst = unsafe { std::slice::from_raw_parts_mut(out_path, out_cap) };
    write_c_slice(dst, &canonical.to_string_lossy());
    0
}

/// 取消导出任务。
///
/// # Safety
/// `wb` 有效。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pano_wb_cancel_export(wb: *mut WorkbenchEngine) {
    if wb.is_null() {
        return;
    }
    // SAFETY: 调用方保证指针有效。
    unsafe { &*wb }.cancel_export();
}

/// 查询导出任务状态快照。
///
/// # Safety
/// `wb` 与 `out_state` 有效。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pano_wb_get_export_state(
    wb: *const WorkbenchEngine,
    out_state: *mut PanoExportStateC,
) {
    if wb.is_null() || out_state.is_null() {
        return;
    }
    // SAFETY: 调用方保证指针有效。
    let st = unsafe { &*wb }.export_state();
    // SAFETY: 调用方保证指针可写。
    let out = unsafe { &mut *out_state };
    out.is_exporting = u8::from(st.is_exporting);
    out.is_finished = u8::from(st.is_finished);
    out.has_error = u8::from(st.has_error);
    out.progress_ratio = st.progress_ratio;
    out.current_frame = st.current_frame;
    out.total_frames = st.total_frames;
    out.fps = st.fps;
    write_c_buf(&mut out.status, &st.status);
    write_c_buf(&mut out.detail, &st.detail);
}

/// 按**真实整数帧号**评估当前素材平滑后的移动速度方向 `(yaw_deg, pitch_deg)`，与预览/导出逐帧 1:1 同步。
/// 有效返回 1，无轨迹返回 0。
///
/// # Safety
/// `wb` 有效；非空输出指针可写。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pano_wb_eval_imu_track_frame(
    wb: *const WorkbenchEngine,
    frame_index: u32,
    smoothness: f32,
    follow_pitch: u8,
    reverse: u8,
    out_yaw_deg: *mut f32,
    out_pitch_deg: *mut f32,
) -> u8 {
    if wb.is_null() {
        return 0;
    }
    // SAFETY: 调用方保证 `wb` 有效。
    let engine = unsafe { &*wb };
    let Some((yaw, pitch)) =
        engine.eval_imu_track_at_frame(frame_index, smoothness, follow_pitch != 0, reverse != 0)
    else {
        return 0;
    };
    if !out_yaw_deg.is_null() {
        // SAFETY: 调用方保证输出指针可写。
        unsafe { *out_yaw_deg = yaw };
    }
    if !out_pitch_deg.is_null() {
        // SAFETY: 调用方保证输出指针可写。
        unsafe { *out_pitch_deg = pitch };
    }
    1
}

/// 按**连续浮点帧坐标 `frame_pos`** C1 评估平滑后的移动速度方向 `(yaw_deg, pitch_deg)`，
/// 供 60Hz/120Hz GPU 视口在相邻 30fps 视频帧之间做原生 VSync 丝滑相机旋转插值。
///
/// # Safety
/// `wb` 有效；非空输出指针可写。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pano_wb_eval_imu_track_subframe(
    wb: *const WorkbenchEngine,
    frame_pos: f64,
    smoothness: f32,
    follow_pitch: u8,
    reverse: u8,
    out_yaw_deg: *mut f32,
    out_pitch_deg: *mut f32,
) -> u8 {
    if wb.is_null() {
        return 0;
    }
    // SAFETY: 调用方保证 `wb` 有效。
    let engine = unsafe { &*wb };
    let Some((yaw, pitch)) =
        engine.eval_imu_track_at_subframe(frame_pos, smoothness, follow_pitch != 0, reverse != 0)
    else {
        return 0;
    };
    if !out_yaw_deg.is_null() {
        // SAFETY: 调用方保证输出指针可写。
        unsafe { *out_yaw_deg = yaw };
    }
    if !out_pitch_deg.is_null() {
        // SAFETY: 调用方保证输出指针可写。
        unsafe { *out_pitch_deg = pitch };
    }
    1
}

/// 异步启动当前素材的 360° EIS 消旋视觉 FOE + IMU 真实速度方向分析（幂等）。
///
/// # Safety
/// `wb` 有效。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pano_wb_start_velocity_analysis(wb: *mut WorkbenchEngine) {
    if wb.is_null() {
        return;
    }
    // SAFETY: 调用方保证 `wb` 有效。
    unsafe { &*wb }.start_velocity_analysis();
}

/// 查询当前素材的视觉-IMU 速度方向分析状态、进度与轨迹修订号。
///
/// # Safety
/// `wb` 有效；非空输出指针可写。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pano_wb_get_velocity_analysis_state(
    wb: *const WorkbenchEngine,
    out_status: *mut u8,
    out_progress: *mut f32,
    out_revision: *mut u64,
) {
    if wb.is_null() {
        return;
    }
    // SAFETY: 调用方保证 `wb` 有效。
    let st = unsafe { &*wb }.velocity_analysis_state();
    if !out_status.is_null() {
        // SAFETY: 调用方保证指针可写。
        unsafe { *out_status = st.status };
    }
    if !out_progress.is_null() {
        // SAFETY: 调用方保证指针可写。
        unsafe { *out_progress = st.progress };
    }
    if !out_revision.is_null() {
        // SAFETY: 调用方保证指针可写。
        unsafe { *out_revision = st.track_revision };
    }
}

/// 按归一化时间轴位置评估当前素材平滑后的 IMU 移动方向 `(yaw_deg, pitch_deg)`。
/// 有效返回 1，无 IMU 轨迹返回 0。
///
/// # Safety
/// `wb` 有效；非空输出指针可写。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pano_wb_eval_imu_track(
    wb: *const WorkbenchEngine,
    normalized_pos: f64,
    smoothness: f32,
    follow_pitch: u8,
    reverse: u8,
    out_yaw_deg: *mut f32,
    out_pitch_deg: *mut f32,
) -> u8 {
    if wb.is_null() {
        return 0;
    }
    // SAFETY: 调用方保证 `wb` 有效。
    let engine = unsafe { &*wb };
    let Some((yaw, pitch)) =
        engine.eval_imu_track(normalized_pos, smoothness, follow_pitch != 0, reverse != 0)
    else {
        return 0;
    };
    if !out_yaw_deg.is_null() {
        // SAFETY: 调用方保证输出指针可写。
        unsafe { *out_yaw_deg = yaw };
    }
    if !out_pitch_deg.is_null() {
        // SAFETY: 调用方保证输出指针可写。
        unsafe { *out_pitch_deg = pitch };
    }
    1
}

/// 生成供时间轴 GPU 曲线展示的 IMU 移动方向样点，返回实际写入点数。
///
/// # Safety
/// `wb` 有效；`out_curve_y` 至少可写 `count` 个 `f32`。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pano_wb_get_imu_track_curve(
    wb: *const WorkbenchEngine,
    smoothness: f32,
    offset_yaw_deg: f32,
    reverse: u8,
    out_curve_y: *mut f32,
    count: u32,
) -> u32 {
    if wb.is_null() || out_curve_y.is_null() || count == 0 {
        return 0;
    }
    // SAFETY: 调用方保证 `wb` 有效。
    let engine = unsafe { &*wb };
    let pts = engine.imu_track_curve(smoothness, offset_yaw_deg, reverse != 0, count as usize);
    let n = pts.len().min(count as usize);
    if n == 0 {
        return 0;
    }
    // SAFETY: 调用方保证 `out_curve_y` 至少有 `count` 个可写元素。
    let dst = unsafe { std::slice::from_raw_parts_mut(out_curve_y, n) };
    dst.copy_from_slice(&pts[..n]);
    n as u32
}

/// 将当前 IMU 移动方向轨迹化简为可编辑关键帧，返回写入条数。
///
/// # Safety
/// `wb` 有效；`out_kfs` 至少可写 `max_count` 条 `PanoImuKeyframeC`。
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn pano_wb_bake_imu_keyframes(
    wb: *const WorkbenchEngine,
    smoothness: f32,
    follow_pitch: u8,
    reverse: u8,
    offset_yaw_deg: f32,
    offset_pitch_deg: f32,
    roll_deg: f32,
    fov_deg: f32,
    max_error_deg: f32,
    max_count: u32,
    out_kfs: *mut PanoImuKeyframeC,
) -> u32 {
    if wb.is_null() || out_kfs.is_null() || max_count == 0 {
        return 0;
    }
    // SAFETY: 调用方保证 `wb` 有效。
    let engine = unsafe { &*wb };
    let kfs = engine.bake_imu_keyframes(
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
    // SAFETY: 调用方保证 `out_kfs` 至少有 `max_count` 个可写元素。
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

/// 序列化当前 IMU 移动方向轨迹为 `pano-export --reframe-keyframes` 字符串，返回写入字节数（不含 NUL），无轨迹返回 0。
///
/// # Safety
/// `wb` 有效；`out_buf` 至少可写 `out_cap` 字节。
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn pano_wb_format_imu_keyframes(
    wb: *const WorkbenchEngine,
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
    if wb.is_null() || out_buf.is_null() || out_cap == 0 {
        return 0;
    }
    // SAFETY: 调用方保证 `wb` 有效。
    let engine = unsafe { &*wb };
    let spec = engine.format_imu_export_keyframes(
        smoothness,
        follow_pitch != 0,
        reverse != 0,
        offset_yaw_deg,
        offset_pitch_deg,
        roll_deg,
        fov_deg,
    );
    // SAFETY: 调用方保证 `out_buf` 至少有 `out_cap` 可写字节。
    let dst = unsafe { std::slice::from_raw_parts_mut(out_buf, out_cap) };
    write_c_slice(dst, &spec);
    spec.len().min(out_cap.saturating_sub(1)) as i32
}

/// 按真实整数帧号与独立三轴平滑度评估 `(yaw_deg, pitch_deg, roll_deg)`。有效返回 1，无轨迹返回 0。
///
/// # Safety
/// `wb` 有效；非空输出指针可写。
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn pano_wb_eval_imu_track_frame_3axis(
    wb: *const WorkbenchEngine,
    frame_index: u32,
    yaw_smoothness: f32,
    pitch_smoothness: f32,
    roll_smoothness: f32,
    follow_pitch: u8,
    follow_roll: u8,
    reverse: u8,
    out_yaw_deg: *mut f32,
    out_pitch_deg: *mut f32,
    out_roll_deg: *mut f32,
) -> u8 {
    if wb.is_null() {
        return 0;
    }
    // SAFETY: 调用方保证 `wb` 有效。
    let engine = unsafe { &*wb };
    let cfg = ImuSmoothConfig {
        yaw_smoothness,
        pitch_smoothness,
        roll_smoothness,
    };
    let Some((yaw, pitch, roll)) = engine.eval_imu_track_3axis_at_frame(
        frame_index,
        cfg,
        follow_pitch != 0,
        follow_roll != 0,
        reverse != 0,
    ) else {
        return 0;
    };
    if !out_yaw_deg.is_null() {
        // SAFETY: 调用方保证输出指针可写。
        unsafe { *out_yaw_deg = yaw };
    }
    if !out_pitch_deg.is_null() {
        // SAFETY: 调用方保证输出指针可写。
        unsafe { *out_pitch_deg = pitch };
    }
    if !out_roll_deg.is_null() {
        // SAFETY: 调用方保证输出指针可写。
        unsafe { *out_roll_deg = roll };
    }
    1
}

/// 按连续浮点帧坐标 `frame_pos` 与独立三轴平滑度 C1 评估 `(yaw_deg, pitch_deg, roll_deg)`。
///
/// # Safety
/// `wb` 有效；非空输出指针可写。
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn pano_wb_eval_imu_track_subframe_3axis(
    wb: *const WorkbenchEngine,
    frame_pos: f64,
    yaw_smoothness: f32,
    pitch_smoothness: f32,
    roll_smoothness: f32,
    follow_pitch: u8,
    follow_roll: u8,
    reverse: u8,
    out_yaw_deg: *mut f32,
    out_pitch_deg: *mut f32,
    out_roll_deg: *mut f32,
) -> u8 {
    if wb.is_null() {
        return 0;
    }
    // SAFETY: 调用方保证 `wb` 有效。
    let engine = unsafe { &*wb };
    let cfg = ImuSmoothConfig {
        yaw_smoothness,
        pitch_smoothness,
        roll_smoothness,
    };
    let Some((yaw, pitch, roll)) = engine.eval_imu_track_3axis_at_subframe(
        frame_pos,
        cfg,
        follow_pitch != 0,
        follow_roll != 0,
        reverse != 0,
    ) else {
        return 0;
    };
    if !out_yaw_deg.is_null() {
        // SAFETY: 调用方保证输出指针可写。
        unsafe { *out_yaw_deg = yaw };
    }
    if !out_pitch_deg.is_null() {
        // SAFETY: 调用方保证输出指针可写。
        unsafe { *out_pitch_deg = pitch };
    }
    if !out_roll_deg.is_null() {
        // SAFETY: 调用方保证输出指针可写。
        unsafe { *out_roll_deg = roll };
    }
    1
}

/// 按独立三轴平滑度将移动方向轨迹化简为可编辑关键帧，返回写入条数。
///
/// # Safety
/// `wb` 有效；`out_kfs` 至少可写 `max_count` 条 `PanoImuKeyframeC`。
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn pano_wb_bake_imu_keyframes_3axis(
    wb: *const WorkbenchEngine,
    yaw_smoothness: f32,
    pitch_smoothness: f32,
    roll_smoothness: f32,
    follow_pitch: u8,
    follow_roll: u8,
    reverse: u8,
    offset_yaw_deg: f32,
    offset_pitch_deg: f32,
    offset_roll_deg: f32,
    fov_deg: f32,
    max_error_deg: f32,
    max_count: u32,
    out_kfs: *mut PanoImuKeyframeC,
) -> u32 {
    if wb.is_null() || out_kfs.is_null() || max_count == 0 {
        return 0;
    }
    // SAFETY: 调用方保证 `wb` 有效。
    let engine = unsafe { &*wb };
    let cfg = ImuSmoothConfig {
        yaw_smoothness,
        pitch_smoothness,
        roll_smoothness,
    };
    let kfs = engine.bake_imu_keyframes_3axis(
        cfg,
        follow_pitch != 0,
        follow_roll != 0,
        reverse != 0,
        offset_yaw_deg,
        offset_pitch_deg,
        offset_roll_deg,
        fov_deg,
        max_error_deg,
        max_count as usize,
    );
    let n = kfs.len().min(max_count as usize);
    if n == 0 {
        return 0;
    }
    // SAFETY: 调用方保证 `out_kfs` 至少有 `max_count` 个可写元素。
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

/// 按独立三轴平滑度序列化当前移动跟随轨迹为 `pano-export --reframe-keyframes` 规格串。
///
/// 返回完整规格串所需的字节长度（不含结尾 NUL；无轨迹返回 0）：
/// - 若 `out_buf` 为空或 `out_cap == 0`，仅返回完整字节长度供调用方按需精确分配缓冲；
/// - 若 `out_buf` 非空且 `out_cap > 0`，向 `out_buf` 写入最多 `out_cap - 1` 字节并补 NUL。
///
/// # Safety
/// `wb` 有效；当 `out_buf` 非空且 `out_cap > 0` 时，`out_buf` 至少可写 `out_cap` 字节。
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn pano_wb_format_imu_keyframes_3axis(
    wb: *const WorkbenchEngine,
    yaw_smoothness: f32,
    pitch_smoothness: f32,
    roll_smoothness: f32,
    follow_pitch: u8,
    follow_roll: u8,
    reverse: u8,
    offset_yaw_deg: f32,
    offset_pitch_deg: f32,
    offset_roll_deg: f32,
    fov_deg: f32,
    out_buf: *mut c_char,
    out_cap: usize,
) -> i32 {
    if wb.is_null() {
        return 0;
    }
    // SAFETY: 调用方保证 `wb` 有效。
    let engine = unsafe { &*wb };
    let cfg = ImuSmoothConfig {
        yaw_smoothness,
        pitch_smoothness,
        roll_smoothness,
    };
    let spec = engine.format_imu_export_keyframes_3axis(
        cfg,
        follow_pitch != 0,
        follow_roll != 0,
        reverse != 0,
        offset_yaw_deg,
        offset_pitch_deg,
        offset_roll_deg,
        fov_deg,
    );
    if !out_buf.is_null() && out_cap > 0 {
        // SAFETY: 调用方保证 `out_buf` 至少有 `out_cap` 可写字节。
        let dst = unsafe { std::slice::from_raw_parts_mut(out_buf, out_cap) };
        write_c_slice(dst, &spec);
    }
    spec.len().min(i32::MAX as usize) as i32
}

/// 视口框选主体跟踪请求（C ABI）。
#[repr(C)]
pub struct PanoSubjectTrackRequestC {
    pub anchor_frame: u32,
    pub start_frame: u32,
    pub end_frame: u32,
    pub box_u0: f32,
    pub box_v0: f32,
    pub box_u1: f32,
    pub box_v1: f32,
    pub yaw_deg: f32,
    pub pitch_deg: f32,
    pub roll_deg: f32,
    pub fov_deg: f32,
    pub aspect: f32,
    pub render_mode: i32,
    pub eyez: f32,
    /// 可选 COCO 类别编号（`-1` 自动识别/通用目标，`0..=79` 已知 COCO 类别）。
    pub target_class_id: i16,
    pub _pad_cls: [u8; 2],
}

/// 主体跟踪状态与统计摘要（C ABI）。
#[repr(C)]
pub struct PanoSubjectTrackStateC {
    pub status: u8,
    pub used_coreml_reid: u8,
    pub target_class_id: i16,
    pub progress: f32,
    pub revision: u64,
    pub anchor_frame: u32,
    pub tracked_frames: u32,
    pub total_frames: u32,
    pub lock_ratio: f32,
    pub target_label: [c_char; 32],
}

/// 视口屏幕空间重投影后的主体跟踪框（C ABI）。
#[repr(C)]
pub struct PanoSubjectBoxC {
    pub visible: u8,
    pub _pad: [u8; 3],
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
    pub confidence: f32,
}

/// CoreML 实时检测到的视口候选主体（C ABI）。
#[repr(C)]
pub struct PanoDetectedSubjectC {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
    pub confidence: f32,
    pub class_id: u8,
    pub _pad: [u8; 3],
    pub label: [c_char; 32],
}

/// 检查 CoreML 全类别检测 + Re-ID 模型是否可用。可用返回 1，否则返回 0。
///
/// # Safety
/// `wb` 有效。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pano_wb_coreml_tracking_available(wb: *const WorkbenchEngine) -> u8 {
    if wb.is_null() {
        return 0;
    }
    // SAFETY: 调用方保证 `wb` 有效。
    u8::from(unsafe { &*wb }.coreml_tracking_available())
}

/// 在当前预览帧视口上即时执行 CoreML 80 类主体检测，返回写入 `out_subjects` 的候选数量。
///
/// # Safety
/// `wb` 有效；`out_subjects` 至少可写 `max_count` 条 `PanoDetectedSubjectC`。
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn pano_wb_detect_viewport_subjects(
    wb: *const WorkbenchEngine,
    yaw_deg: f32,
    pitch_deg: f32,
    roll_deg: f32,
    fov_deg: f32,
    aspect: f32,
    render_mode: i32,
    eyez: f32,
    conf_thresh: f32,
    out_subjects: *mut PanoDetectedSubjectC,
    max_count: u32,
) -> u32 {
    if wb.is_null() || out_subjects.is_null() || max_count == 0 {
        return 0;
    }
    // SAFETY: 调用方保证 `wb` 有效。
    let engine = unsafe { &*wb };
    let cam = crate::subject_track::ViewportCamera {
        yaw_deg,
        pitch_deg,
        roll_deg,
        fov_deg,
        aspect,
        render_mode,
        eyez,
    };
    let dets = engine.detect_viewport_subjects(cam, conf_thresh);
    let n = dets.len().min(max_count as usize);
    if n == 0 {
        return 0;
    }
    // SAFETY: 调用方保证 `out_subjects` 至少有 `max_count` 个可写元素。
    let dst = unsafe { std::slice::from_raw_parts_mut(out_subjects, n) };
    for (slot, d) in dst.iter_mut().zip(dets.iter()) {
        slot.x = d.x;
        slot.y = d.y;
        slot.width = d.width;
        slot.height = d.height;
        slot.confidence = d.confidence;
        slot.class_id = d.class_id;
        slot._pad = [0; 3];
        write_c_buf(
            &mut slot.label,
            crate::coreml_track::coco_label_zh(d.class_id),
        );
    }
    n as u32
}

/// 从视口框选矩形启动后台双向 360° 球面主体跟踪。成功启动返回 1，无效参数返回 0。
///
/// # Safety
/// `wb` 与 `req` 有效。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pano_wb_start_subject_tracking(
    wb: *mut WorkbenchEngine,
    req: *const PanoSubjectTrackRequestC,
) -> u8 {
    if wb.is_null() || req.is_null() {
        return 0;
    }
    // SAFETY: 调用方保证指针有效。
    let engine = unsafe { &*wb };
    // SAFETY: 调用方保证 `req` 有效。
    let r = unsafe { &*req };
    let request = crate::subject_track::SubjectTrackRequest {
        anchor_frame: r.anchor_frame,
        start_frame: r.start_frame,
        end_frame: r.end_frame,
        box_u0: r.box_u0,
        box_v0: r.box_v0,
        box_u1: r.box_u1,
        box_v1: r.box_v1,
        camera: crate::subject_track::ViewportCamera {
            yaw_deg: r.yaw_deg,
            pitch_deg: r.pitch_deg,
            roll_deg: r.roll_deg,
            fov_deg: r.fov_deg,
            aspect: r.aspect,
            render_mode: r.render_mode,
            eyez: r.eyez,
        },
        target_class_id: r.target_class_id,
    };
    u8::from(engine.start_subject_tracking(request))
}

/// 停止当前进行中的主体跟踪（保留已完成区段的轨迹）。
///
/// # Safety
/// `wb` 有效。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pano_wb_stop_subject_tracking(wb: *mut WorkbenchEngine) {
    if wb.is_null() {
        return;
    }
    // SAFETY: 调用方保证 `wb` 有效。
    unsafe { &*wb }.stop_subject_tracking();
}

/// 清空当前活动素材的主体跟踪轨迹。
///
/// # Safety
/// `wb` 有效。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pano_wb_clear_subject_track(wb: *mut WorkbenchEngine) {
    if wb.is_null() {
        return;
    }
    // SAFETY: 调用方保证 `wb` 有效。
    unsafe { &*wb }.clear_subject_track();
}

/// 查询当前主体跟踪状态、进度、锁定率与修订号。
///
/// # Safety
/// `wb` 与 `out_state` 有效。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pano_wb_get_subject_track_state(
    wb: *const WorkbenchEngine,
    out_state: *mut PanoSubjectTrackStateC,
) {
    if wb.is_null() || out_state.is_null() {
        return;
    }
    // SAFETY: 调用方保证指针有效。
    let st = unsafe { &*wb }.subject_track_state();
    // SAFETY: 调用方保证 `out_state` 可写。
    let out = unsafe { &mut *out_state };
    out.status = st.status;
    out.used_coreml_reid = u8::from(st.used_coreml_reid);
    out.target_class_id = st.target_class_id;
    out.progress = st.progress;
    out.revision = st.revision;
    out.anchor_frame = st.anchor_frame;
    out.tracked_frames = st.tracked_frames;
    out.total_frames = st.total_frames;
    out.lock_ratio = st.lock_ratio;
    let label = if (0..80).contains(&st.target_class_id) {
        crate::coreml_track::coco_label_zh(st.target_class_id as u8)
    } else {
        ""
    };
    write_c_buf(&mut out.target_label, label);
}

/// 按连续浮点帧位评估主体跟随构图相机姿态 `(base_yaw, base_pitch, target_fov)`。
/// 有效返回 1，无主体轨迹返回 0。
///
/// # Safety
/// `wb` 有效；非空输出指针可写。
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn pano_wb_eval_subject_track_subframe(
    wb: *const WorkbenchEngine,
    frame_pos: f64,
    smoothness: f32,
    framing_mode: u8,
    follow_pitch: u8,
    auto_zoom: u8,
    base_fov_deg: f32,
    aspect: f32,
    render_mode: i32,
    eyez_mode: f32,
    out_yaw_deg: *mut f32,
    out_pitch_deg: *mut f32,
    out_fov_deg: *mut f32,
) -> u8 {
    if wb.is_null() {
        return 0;
    }
    // SAFETY: 调用方保证 `wb` 有效。
    let engine = unsafe { &*wb };
    let Some((yaw, pitch, fov)) = engine.eval_subject_track_subframe(
        frame_pos,
        smoothness,
        crate::subject_track::SubjectFramingMode::from_u8(framing_mode),
        follow_pitch != 0,
        auto_zoom != 0,
        base_fov_deg,
        aspect,
        render_mode,
        eyez_mode,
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

/// 将当前帧跟踪主体重投影回视口屏幕空间矩形，供 QML 绘制实时角标跟踪框。
///
/// # Safety
/// `wb` 与 `out_box` 有效。
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn pano_wb_project_subject_box(
    wb: *const WorkbenchEngine,
    frame_pos: f64,
    smoothness: f32,
    yaw_deg: f32,
    pitch_deg: f32,
    roll_deg: f32,
    fov_deg: f32,
    aspect: f32,
    render_mode: i32,
    eyez: f32,
    out_box: *mut PanoSubjectBoxC,
) -> u8 {
    if wb.is_null() || out_box.is_null() {
        return 0;
    }
    // SAFETY: 调用方保证 `wb` 有效。
    let engine = unsafe { &*wb };
    let cam = crate::subject_track::ViewportCamera {
        yaw_deg,
        pitch_deg,
        roll_deg,
        fov_deg,
        aspect,
        render_mode,
        eyez,
    };
    let Some(b) = engine.project_subject_box(frame_pos, smoothness, cam) else {
        // SAFETY: 调用方保证可写。
        let out = unsafe { &mut *out_box };
        out.visible = 0;
        return 0;
    };
    // SAFETY: 调用方保证可写。
    let out = unsafe { &mut *out_box };
    out.visible = u8::from(b.visible);
    out._pad = [0; 3];
    out.x = b.x;
    out.y = b.y;
    out.width = b.width;
    out.height = b.height;
    out.confidence = b.confidence;
    out.visible
}

/// 生成供时间轴 GPU 曲线展示的主体跟踪偏航样点，返回实际写入点数。
///
/// # Safety
/// `wb` 有效；`out_curve_y` 至少可写 `count` 个 `f32`。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pano_wb_get_subject_track_curve(
    wb: *const WorkbenchEngine,
    smoothness: f32,
    offset_yaw_deg: f32,
    out_curve_y: *mut f32,
    count: u32,
) -> u32 {
    if wb.is_null() || out_curve_y.is_null() || count == 0 {
        return 0;
    }
    // SAFETY: 调用方保证 `wb` 有效。
    let engine = unsafe { &*wb };
    let pts = engine.subject_track_curve(smoothness, offset_yaw_deg, count as usize);
    let n = pts.len().min(count as usize);
    if n == 0 {
        return 0;
    }
    // SAFETY: 调用方保证可写。
    let dst = unsafe { std::slice::from_raw_parts_mut(out_curve_y, n) };
    dst.copy_from_slice(&pts[..n]);
    n as u32
}

/// 将当前主体跟踪构图轨迹化简为可编辑关键帧，返回写入条数。
///
/// # Safety
/// `wb` 有效；`out_kfs` 至少可写 `max_count` 条 `PanoImuKeyframeC`。
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn pano_wb_bake_subject_keyframes(
    wb: *const WorkbenchEngine,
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
    eyez_mode: f32,
    max_error_deg: f32,
    max_count: u32,
    out_kfs: *mut PanoImuKeyframeC,
) -> u32 {
    if wb.is_null() || out_kfs.is_null() || max_count == 0 {
        return 0;
    }
    // SAFETY: 调用方保证 `wb` 有效。
    let engine = unsafe { &*wb };
    let kfs = engine.bake_subject_keyframes(
        smoothness,
        crate::subject_track::SubjectFramingMode::from_u8(framing_mode),
        follow_pitch != 0,
        auto_zoom != 0,
        offset_yaw_deg,
        offset_pitch_deg,
        roll_deg,
        base_fov_deg,
        aspect,
        render_mode,
        eyez_mode,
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

/// 序列化当前主体跟踪构图轨迹为 `pano-export --reframe-keyframes` 字符串，返回写入字节数（不含 NUL）。
///
/// # Safety
/// `wb` 有效；`out_buf` 至少可写 `out_cap` 字节。
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn pano_wb_format_subject_keyframes(
    wb: *const WorkbenchEngine,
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
    eyez_mode: f32,
    out_buf: *mut c_char,
    out_cap: usize,
) -> i32 {
    if wb.is_null() || out_buf.is_null() || out_cap == 0 {
        return 0;
    }
    // SAFETY: 调用方保证 `wb` 有效。
    let engine = unsafe { &*wb };
    let spec = engine.format_subject_export_keyframes(
        smoothness,
        crate::subject_track::SubjectFramingMode::from_u8(framing_mode),
        follow_pitch != 0,
        auto_zoom != 0,
        offset_yaw_deg,
        offset_pitch_deg,
        roll_deg,
        base_fov_deg,
        aspect,
        render_mode,
        eyez_mode,
    );
    // SAFETY: 调用方保证可写。
    let dst = unsafe { std::slice::from_raw_parts_mut(out_buf, out_cap) };
    write_c_slice(dst, &spec);
    spec.len().min(out_cap.saturating_sub(1)) as i32
}
