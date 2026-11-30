// SPDX-License-Identifier: LicenseRef-Proprietary

//! 真实全景工作台核心引擎：OSV 硬件流式双目解码、实时 2:1 等距/接缝/双鱼眼/成片预览、
//! IMU 姿态角速度曲线提取、实时 RGB 直方图计算、缩略图生成与生产硬件导出调度。

use std::collections::HashMap;
use std::ffi::c_void;
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Child, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, Sender, TryRecvError, channel, sync_channel};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use pano_assembly::viewport::{HEIGHT as STITCHED_H, WIDTH as STITCHED_W};
use pano_assembly::{
    make_oq101_frame_attitudes, make_oq101_geometry_sources, studio_eye_roles_swapped,
};
use pano_camera_dji::{
    ClipMetadata, ColorGrade, ColorPipeline, FactoryLensCalibration, PanoramaCalibration,
    VideoMetadata, read_video_metadata,
};
use pano_container_osv::{
    Camera, DemuxedPacket, Demuxer, SingleVideoStreamReader, TimeBase, p010_to_rgba8_scaled,
    resolve_companion_media,
};
use pano_contracts::GlobalRotation3;
use pano_core::math::Quaternion;
use pano_recipe_studio::eis_rotation::compose_eis_and_horizontal_rotation;
use pano_recipe_studio::eis_runtime::compose_studio_view_matrix;
use pano_recipe_studio::global_rotation::osmo360_global_rotation;
use pano_recipe_studio::oq101_configuration::Oq101Configuration;

use crate::coreml_track::{CoreMlTrackingEngine, DetectedObject, coreml_tracking_available};
use crate::export_task::{
    ExportTaskConfig, ExportTaskHandle, ProgressUpdate, pipeline_command,
    resolve_resource_directory, start_export_task,
};
use crate::extractor::{
    DecodedFramePair, DualEyeDecoder, VideoFrameExtractor, probe_color_info_with_metadata,
};
use crate::imu_track::{
    ImuHeadingTrack, ImuKeyframePoint, ImuSmoothConfig, SmoothedImuTrack, TrackSourceKind,
    front_lens_angles_from_global, primary_imu_frames,
};
use crate::preview::{PreviewEngine, PreviewMode, PreviewRenderOptions};
use crate::subject_track::{
    ProjectedSubjectBox, SUBJECT_STATUS_FAILED, SUBJECT_STATUS_IDLE, SUBJECT_STATUS_READY,
    SUBJECT_STATUS_TRACKING, SmoothedSubjectTrack, SubjectFramingMode, SubjectTrackData,
    SubjectTrackRequest, SubjectTrackState, ViewportCamera, analyze_subject_track,
};
use crate::velocity_track::analyze_clip_velocity;

/// 实时预览等距纹理尺寸（2560×1280 2.5K 2:1，4× 于旧 1280×640，供 GPU 视口做 Catmull-Rom 双三次重投影）。
const PREVIEW_WIDTH: u32 = 2560;
const PREVIEW_HEIGHT: u32 = 1280;

/// 时间轴 IMU 曲线采样点数。
pub const IMU_CURVE_SAMPLES: usize = 96;

/// 实时 RGB 直方图分箱数。
pub const HISTOGRAM_BINS: usize = 64;

/// 帧像素语义。
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameSourceKind {
    /// 2:1 等距柱状全景（供 GPU 做透视/鱼眼/小行星/等距投影）。
    Equirectangular = 0,
    /// 2:1 接缝检视全景。
    SeamInspect = 1,
    /// 并排原始双鱼眼画面。
    DualFisheye = 2,
}

/// 拼接与检视配置。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StitchOptions {
    /// 0 = 传统光流, 1 = AI 光流, 2 = 高精度。
    pub stitch_mode: i32,
    pub stabilize: bool,
    pub horizon_correct: bool,
    pub achromatization: bool,
    /// 0 = 实时预览, 1 = 接缝检视, 2 = 双鱼眼, 3 = 视锥(等距+ROI), 4 = 成片(生产管线流)。
    pub inspect_mode: i32,
}

impl Default for StitchOptions {
    fn default() -> Self {
        Self {
            stitch_mode: 2,
            stabilize: true,
            horizon_correct: true,
            achromatization: true,
            inspect_mode: 0,
        }
    }
}

/// 探测单个素材后的真实元信息与曲线摘要。
#[derive(Debug, Clone)]
pub struct ClipProbeResult {
    pub avata: bool,
    pub software_sdr: bool,
    pub product_name: String,
    pub dimensions: String,
    pub color_space: String,
    pub bit_depth: String,
    pub total_frames: u32,
    pub fps: f32,
    pub duration_secs: f64,
    pub imu_samples: u32,
    pub has_calibration: bool,
    pub has_imu_track: bool,
    pub default_yaw_deg: f32,
    pub default_pitch_deg: f32,
    pub imu_curve: [f32; IMU_CURVE_SAMPLES],
    pub thumb_width: u32,
    pub thumb_height: u32,
    pub thumb_rgba: Vec<u8>,
}

/// 共享最新视频帧槽位（`published_ns` 与像素/帧号同锁原子读写，杜绝跨锁年龄撕裂引发的亚帧跳变）。
pub struct FrameBufferSlot {
    pub generation: u64,
    pub frame_index: u32,
    pub published_ns: u64,
    pub width: u32,
    pub height: u32,
    pub source_kind: FrameSourceKind,
    pub rgba: Vec<u8>,
}

/// 实时 RGB 直方图快照（归一化到 0..=1000 整数）。
#[derive(Clone, Copy)]
pub struct HistogramSnapshot {
    pub r: [u32; HISTOGRAM_BINS],
    pub g: [u32; HISTOGRAM_BINS],
    pub b: [u32; HISTOGRAM_BINS],
}

impl Default for HistogramSnapshot {
    fn default() -> Self {
        Self {
            r: [0; HISTOGRAM_BINS],
            g: [0; HISTOGRAM_BINS],
            b: [0; HISTOGRAM_BINS],
        }
    }
}

/// 播放与帧代次快照。
#[derive(Debug, Clone, Copy)]
pub struct PlaybackSnapshot {
    pub frame_generation: u64,
    pub frame_width: u32,
    pub frame_height: u32,
    pub source_kind: u32,
    pub frame_index: u32,
    pub total_frames: u32,
    pub content_fps: f32,
    pub playback_fps: f32,
    pub frame_age_secs: f32,
    pub is_playing: bool,
    pub is_loading: bool,
    pub has_real_source: bool,
    pub gpu_backend: u8,
}

/// 导出进度共享状态。
#[derive(Debug, Clone)]
pub struct ExportStateSnapshot {
    pub is_exporting: bool,
    pub is_finished: bool,
    pub has_error: bool,
    pub progress_ratio: f32,
    pub current_frame: u32,
    pub total_frames: u32,
    pub fps: f32,
    pub status: String,
    pub detail: String,
}

impl Default for ExportStateSnapshot {
    fn default() -> Self {
        Self {
            is_exporting: false,
            is_finished: false,
            has_error: false,
            progress_ratio: 0.0,
            current_frame: 0,
            total_frames: 0,
            fps: 0.0,
            status: "就绪".to_string(),
            detail: String::new(),
        }
    }
}

enum WorkerCommand {
    LoadSource {
        path: PathBuf,
        preview_path: PathBuf,
        metadata: Box<VideoMetadata>,
        total_frames: u32,
        fps: f32,
    },
    ClearSource,
    SetResourceRoot(String),
    SetPlaying(bool),
    TogglePlay,
    Seek(u32),
    SetOptions(StitchOptions),
    Shutdown,
}

#[derive(Clone, Copy)]
struct NotifyCallback {
    func: Option<extern "C" fn(*mut c_void)>,
    user_data: usize,
}

impl NotifyCallback {
    fn fire(self) {
        if let Some(f) = self.func {
            f(self.user_data as *mut c_void);
        }
    }
}

/// 生产级成片预览流（复用 `pano-export --preview-viewport`）。
struct StitchedViewportStream {
    child: Child,
    frames: Receiver<std::io::Result<Vec<u8>>>,
    error: Arc<Mutex<String>>,
    next_frame: u32,
}

impl Drop for StitchedViewportStream {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl StitchedViewportStream {
    fn open(path: &Path, resource_root: &str, opts: StitchOptions) -> Result<Self, String> {
        let resolved = resolve_resource_directory(resource_root)
            .ok_or_else(|| "未找到算法资源目录".to_string())?;
        let cfg = ExportTaskConfig {
            input_path: path.to_string_lossy().into_owned(),
            output_path: "-".to_string(),
            resource_root: resolved.clone(),
            high_precision: opts.stitch_mode == 2,
            ai_flow: opts.stitch_mode == 1,
            smart_stitch: opts.stitch_mode == 3,
            horizon_correct: opts.horizon_correct,
            stabilize: opts.stabilize,
            achromatization: opts.achromatization,
            reframe: false,
            ..Default::default()
        };
        let mut child = pipeline_command(&cfg, &resolved, "-")
            .arg("--preview-source")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("无法启动成片预览：{e}"))?;
        let mut stdout = child.stdout.take().ok_or("缺少 stdout 管道")?;
        let stderr = child.stderr.take().ok_or("缺少 stderr 管道")?;
        let error = Arc::new(Mutex::new(String::new()));
        let err_clone = Arc::clone(&error);
        thread::spawn(move || {
            for line in BufReader::new(stderr).lines().map_while(Result::ok) {
                if !line.trim().is_empty() {
                    *err_clone.lock().unwrap_or_else(|e| e.into_inner()) = line;
                }
            }
        });
        let (tx, frames) = sync_channel(1);
        thread::spawn(move || {
            loop {
                let mut pixels = vec![0u8; STITCHED_W * STITCHED_H * 4];
                match stdout.read(&mut pixels[..1]) {
                    Ok(0) => break,
                    Err(e) => {
                        let _ = tx.send(Err(e));
                        break;
                    }
                    Ok(_) => {}
                }
                let res = stdout.read_exact(&mut pixels[1..]).map(|()| pixels);
                let failed = res.is_err();
                if tx.send(res).is_err() || failed {
                    break;
                }
            }
        });
        Ok(Self {
            child,
            frames,
            error,
            next_frame: 0,
        })
    }
}

/// 后台视觉-IMU 速度方向分析状态。
///
/// 状态码约定（与 `pano_ffi.h` 一致）：
/// - `0` = 尚未分析（当前使用瞬时 IMU 航向）
/// - `1` = 正在后台分析 360° 球面 FOE 速度方向
/// - `2` = 已升级：视觉 FOE + 刚性机位逐帧 IMU 融合
/// - `3` = 已升级：视觉 FOE 主导（自由手持，与手腕转动解耦）
/// - `4` = 已完成：素材无显著平移，保留纯 IMU 航向
#[derive(Debug, Clone, Copy, Default)]
pub struct VelocityAnalysisState {
    pub status: u8,
    pub progress: f32,
    pub track_revision: u64,
}

#[derive(Default)]
struct ImuTrackCache {
    active_path: Option<PathBuf>,
    active_metadata: Option<Arc<VideoMetadata>>,
    raw: Option<ImuHeadingTrack>,
    smooth_bits: [u32; 3],
    smoothed: Option<SmoothedImuTrack>,
    /// 已完成的视觉-IMU 速度分析结果按路径缓存，切回素材瞬时生效不重复解码。
    analyzed_cache: HashMap<PathBuf, (ImuHeadingTrack, u8)>,
    analysis_state: VelocityAnalysisState,
    analysis_cancel: Option<Arc<AtomicBool>>,
}

impl ImuTrackCache {
    fn cancel_running(&mut self) {
        if let Some(flag) = self.analysis_cancel.take() {
            flag.store(true, Ordering::Relaxed);
        }
    }

    fn set_active(
        &mut self,
        path: Option<PathBuf>,
        metadata: Option<Arc<VideoMetadata>>,
        imu_track: Option<ImuHeadingTrack>,
    ) {
        self.cancel_running();
        self.active_path = path.clone();
        self.active_metadata = metadata;
        self.smoothed = None;
        self.smooth_bits = [0; 3];

        if let Some(p) = &path {
            if let Some((cached_track, cached_status)) = self.analyzed_cache.get(p).cloned() {
                self.raw = Some(cached_track);
                self.analysis_state.status = cached_status;
                self.analysis_state.progress = 1.0;
                self.analysis_state.track_revision =
                    self.analysis_state.track_revision.wrapping_add(1);
                return;
            }
        }
        self.raw = imu_track;
        self.analysis_state.status = 0;
        self.analysis_state.progress = 0.0;
        self.analysis_state.track_revision = self.analysis_state.track_revision.wrapping_add(1);
    }

    fn apply_analyzed(&mut self, path: &Path, track: ImuHeadingTrack, status: u8) {
        if self.analyzed_cache.len() >= 16 && !self.analyzed_cache.contains_key(path) {
            if let Some(first_key) = self.analyzed_cache.keys().next().cloned() {
                self.analyzed_cache.remove(&first_key);
            }
        }
        self.analyzed_cache
            .insert(path.to_path_buf(), (track.clone(), status));
        if self.active_path.as_deref() == Some(path) {
            self.raw = Some(track);
            self.smoothed = None;
            self.smooth_bits = [0; 3];
            self.analysis_state.status = status;
            self.analysis_state.progress = 1.0;
            self.analysis_state.track_revision = self.analysis_state.track_revision.wrapping_add(1);
            self.analysis_cancel = None;
        }
    }

    fn with_smoothed_axes<R>(
        &mut self,
        cfg: ImuSmoothConfig,
        f: impl FnOnce(&SmoothedImuTrack) -> R,
    ) -> Option<R> {
        let raw = self.raw.as_ref()?;
        let bits = cfg.to_bits_key();
        if self.smoothed.is_none() || self.smooth_bits != bits {
            self.smoothed = Some(raw.smoothed_axes(cfg));
            self.smooth_bits = bits;
        }
        self.smoothed.as_ref().map(f)
    }

    fn with_smoothed<R>(
        &mut self,
        smoothness: f32,
        f: impl FnOnce(&SmoothedImuTrack) -> R,
    ) -> Option<R> {
        self.with_smoothed_axes(ImuSmoothConfig::uniform(smoothness), f)
    }

    /// 仅依赖偏航平滑度读取预览曲线：若当前三轴缓存的 `yaw_smoothness` 已匹配则直接复用，
    /// 避免在 `Pitch`/`Roll` 独立平滑与 `Yaw` 不同时反复击穿三轴平滑缓存。
    fn with_yaw_curve<R>(
        &mut self,
        yaw_smoothness: f32,
        f: impl FnOnce(&SmoothedImuTrack) -> R,
    ) -> Option<R> {
        let raw = self.raw.as_ref()?;
        let y_clamped = yaw_smoothness.clamp(0.0, 100.0);
        let y_bits = y_clamped.to_bits();
        if let Some(ref sm) = self.smoothed {
            if self.smooth_bits[0] == y_bits {
                return Some(f(sm));
            }
        }
        let cfg = ImuSmoothConfig {
            yaw_smoothness: y_clamped,
            pitch_smoothness: f32::from_bits(self.smooth_bits[1]).clamp(0.0, 100.0),
            roll_smoothness: f32::from_bits(self.smooth_bits[2]).clamp(0.0, 100.0),
        };
        let bits = cfg.to_bits_key();
        self.smoothed = Some(raw.smoothed_axes(cfg));
        self.smooth_bits = bits;
        self.smoothed.as_ref().map(f)
    }
}

#[derive(Default)]
struct SubjectTrackCache {
    active_path: Option<PathBuf>,
    active_metadata: Option<Arc<VideoMetadata>>,
    total_frames: u32,
    fps: f32,
    raw: Option<SubjectTrackData>,
    smoothness_bits: u32,
    smoothed: Option<SmoothedSubjectTrack>,
    state: SubjectTrackState,
    cancel: Option<Arc<AtomicBool>>,
    run_id: u64,
}

impl SubjectTrackCache {
    fn cancel_running(&mut self) {
        if let Some(flag) = self.cancel.take() {
            flag.store(true, Ordering::Relaxed);
        }
    }

    fn set_active(
        &mut self,
        path: Option<PathBuf>,
        metadata: Option<Arc<VideoMetadata>>,
        total_frames: u32,
        fps: f32,
    ) {
        self.cancel_running();
        self.run_id = self.run_id.wrapping_add(1);
        self.active_path = path;
        self.active_metadata = metadata;
        self.total_frames = total_frames;
        self.fps = fps.clamp(1.0, 240.0);
        self.raw = None;
        self.smoothed = None;
        self.smoothness_bits = 0;
        self.state = SubjectTrackState {
            status: SUBJECT_STATUS_IDLE,
            used_coreml_reid: false,
            target_class_id: -1,
            progress: 0.0,
            revision: self.state.revision.wrapping_add(1),
            anchor_frame: 0,
            tracked_frames: 0,
            total_frames,
            lock_ratio: 0.0,
        };
    }

    fn with_smoothed<R>(
        &mut self,
        smoothness: f32,
        f: impl FnOnce(&SmoothedSubjectTrack) -> R,
    ) -> Option<R> {
        let raw = self.raw.as_ref()?;
        let clamped = smoothness.clamp(0.0, 100.0);
        let bits = clamped.to_bits();
        if self.smoothed.is_none() || self.smoothness_bits != bits {
            self.smoothed = Some(raw.smoothed(clamped));
            self.smoothness_bits = bits;
        }
        self.smoothed.as_ref().map(f)
    }
}

/// 工作台核心引擎。
pub struct WorkbenchEngine {
    sender: Sender<WorkerCommand>,
    epoch: Instant,
    frame_slot: Arc<Mutex<FrameBufferSlot>>,
    frame_gen: Arc<AtomicU64>,
    seek_gen: Arc<AtomicU64>,
    frame_published_ns: Arc<AtomicU64>,
    histogram: Arc<Mutex<HistogramSnapshot>>,
    state: Arc<Mutex<PlaybackSnapshot>>,
    last_error: Arc<Mutex<String>>,
    imu_track: Arc<Mutex<ImuTrackCache>>,
    subject_track: Arc<Mutex<SubjectTrackCache>>,
    resource_root: Arc<Mutex<String>>,
    coreml_detector: Arc<Mutex<Option<CoreMlTrackingEngine>>>,
    export_state: Arc<Mutex<ExportStateSnapshot>>,
    active_export: Mutex<Option<ExportTaskHandle>>,
    notify: NotifyCallback,
    worker: Option<JoinHandle<()>>,
}

impl WorkbenchEngine {
    /// 创建引擎（初始无素材、无假数据）并启动后台解码线程。
    pub fn new(notify_fn: Option<extern "C" fn(*mut c_void)>, user_data: *mut c_void) -> Self {
        let notify = NotifyCallback {
            func: notify_fn,
            user_data: user_data as usize,
        };
        let epoch = Instant::now();
        let frame_slot = Arc::new(Mutex::new(FrameBufferSlot {
            generation: 0,
            frame_index: 0,
            published_ns: 0,
            width: 0,
            height: 0,
            source_kind: FrameSourceKind::Equirectangular,
            rgba: Vec::new(),
        }));
        let frame_gen = Arc::new(AtomicU64::new(0));
        let seek_gen = Arc::new(AtomicU64::new(0));
        let frame_published_ns = Arc::new(AtomicU64::new(0));
        let histogram = Arc::new(Mutex::new(HistogramSnapshot::default()));
        let last_error = Arc::new(Mutex::new(String::new()));
        let gpu_backend = detect_gpu_backend();
        let state = Arc::new(Mutex::new(PlaybackSnapshot {
            frame_generation: 0,
            frame_width: 0,
            frame_height: 0,
            source_kind: 0,
            frame_index: 0,
            total_frames: 0,
            content_fps: 30.0,
            playback_fps: 0.0,
            frame_age_secs: 0.0,
            is_playing: false,
            is_loading: false,
            has_real_source: false,
            gpu_backend,
        }));
        let export_state = Arc::new(Mutex::new(ExportStateSnapshot::default()));

        let (tx, rx) = channel::<WorkerCommand>();
        let slot_w = Arc::clone(&frame_slot);
        let gen_w = Arc::clone(&frame_gen);
        let seek_gen_w = Arc::clone(&seek_gen);
        let pub_ns_w = Arc::clone(&frame_published_ns);
        let hist_w = Arc::clone(&histogram);
        let state_w = Arc::clone(&state);
        let err_w = Arc::clone(&last_error);
        let worker = thread::Builder::new()
            .name("pano-qt-engine".into())
            .spawn(move || {
                run_worker_loop(
                    rx, epoch, slot_w, gen_w, seek_gen_w, pub_ns_w, hist_w, state_w, err_w, notify,
                );
            })
            .ok();

        Self {
            sender: tx,
            epoch,
            frame_slot,
            frame_gen,
            seek_gen,
            frame_published_ns,
            histogram,
            state,
            last_error,
            imu_track: Arc::new(Mutex::new(ImuTrackCache::default())),
            subject_track: Arc::new(Mutex::new(SubjectTrackCache::default())),
            resource_root: Arc::new(Mutex::new(String::new())),
            coreml_detector: Arc::new(Mutex::new(None)),
            export_state,
            active_export: Mutex::new(None),
            notify,
            worker,
        }
    }

    /// 内部探测实现：一次读取完成元信息、IMU 航向轨迹与缩略图提取。
    ///
    /// 同时兼容：
    /// 1. 双目鱼眼 `.OSV`（含循环录影多分段 `_001/_002` 自动合并）；
    /// 2. `.LRF` 伴生代理（自动关联同目录 `.OSV` 元数据与全分辨率导出；无 `.OSV` 时启用 `lrf_self`）；
    /// 3. `16K` 超高清延时摄影（存在伴生 `.LRF` 时自动使用 `.LRF` 流畅预览）；
    /// 4. 外部已拼接的 2:1 等距柱状全景 `.MP4` / `.MOV`（`sv3d` / `GSpherical` / `GPano` / 2:1 直通）。
    fn probe_clip_internal(
        path: &Path,
        thumb_w: u32,
        thumb_h: u32,
    ) -> Result<(ClipProbeResult, VideoMetadata, Option<ImuHeadingTrack>, PathBuf), String> {
        let initial_companion = resolve_companion_media(path, None);
        let export_path_str = initial_companion.export_path.to_string_lossy();

        if let Ok(demuxer) = Demuxer::open(&export_path_str) {
            let dinfo = demuxer.info().clone();
            let software_sdr = dinfo.camera_streams[0].codec_tag_fourcc == "hev1";
            let eye_w = dinfo.camera_streams[0].width;
            let eye_h = dinfo.camera_streams[0].height;
            let companion = resolve_companion_media(path, Some(eye_w));

            let mut metadata = match read_video_metadata(&companion.metadata_path) {
                Ok(m) => m,
                Err(_) if companion.is_lrf_standalone => synthesize_lrf_self_metadata(eye_w, eye_h),
                Err(e) => return Err(format!("无法解析全景元数据：{e}")),
            };
            let _ = metadata.select_calibration_slot(metadata.recommended_calibration_slot());

            let stream_fps = {
                let r = dinfo.camera_streams[0].average_frame_rate;
                if r.valid() {
                    r.numerator as f32 / r.denominator as f32
                } else {
                    let r2 = dinfo.camera_streams[0].r_frame_rate;
                    if r2.valid() {
                        r2.numerator as f32 / r2.denominator as f32
                    } else {
                        metadata.clip.sensor_frame_rate.unwrap_or(29.97)
                    }
                }
            };
            let fps = metadata
                .clip
                .sensor_frame_rate
                .unwrap_or(stream_fps)
                .clamp(1.0, 240.0);

            let primary_imu = primary_imu_frames(&metadata);
            let primary_imu_len = primary_imu.len();

            let duration_secs = dinfo
                .duration_microseconds
                .filter(|&us| us > 0)
                .map(|us| us as f64 / 1_000_000.0)
                .unwrap_or_else(|| {
                    let samples = primary_imu_len.max(1);
                    samples as f64 / f64::from(stream_fps.clamp(1.0, 240.0))
                });

            let est_video_frames =
                (duration_secs * f64::from(stream_fps.clamp(1.0, 240.0))).round() as u32;
            let total_frames = if primary_imu_len >= 2 {
                (primary_imu_len as u32).max(1)
            } else {
                est_video_frames.max(1)
            };

            let (color_space, bit_depth) =
                probe_color_info_with_metadata(&companion.export_path, Some(&metadata));
            let dimensions = format!("{eye_w}×{eye_h}");
            let product_name = if !metadata.clip.product_name.is_empty() {
                metadata.clip.product_name.clone()
            } else if metadata.product_schema == "wab530" {
                "DJI Avata 360".to_string()
            } else if metadata.product_schema == "oq102" {
                "DJI Osmo 360 II".to_string()
            } else {
                "DJI Osmo 360".to_string()
            };

            let imu_curve = extract_imu_motion_curve(&metadata);
            let imu_track = ImuHeadingTrack::extract(&metadata, total_frames, fps);
            let has_imu_track = imu_track.is_some();
            let (default_yaw_deg, default_pitch_deg) = compute_front_lens_default_view(&metadata);

            let effective_preview_path = if companion.preview_path != companion.export_path
                && (Demuxer::open(&companion.preview_path.to_string_lossy()).is_ok()
                    || SingleVideoStreamReader::open(&companion.preview_path.to_string_lossy())
                        .is_ok())
            {
                companion.preview_path.clone()
            } else {
                companion.export_path.clone()
            };

            let swap_eyes = studio_eye_roles_swapped(&metadata.product_schema);
            let mut thumb_rgba = Vec::new();
            let (mut tw, mut th) = (0u32, 0u32);
            if thumb_w > 0 && thumb_h > 0 {
                if let Ok(Some(pair)) = VideoFrameExtractor::extract_sample_frame_with_swap(
                    &effective_preview_path,
                    0,
                    swap_eyes,
                ) {
                    let mut pe = PreviewEngine::new(thumb_w, thumb_h);
                    pe.set_decoded_frame(Some(pair));
                    (tw, th) = pe.render_preview_rgba_into(
                        Some(&metadata),
                        0.0,
                        PreviewMode::Equirectangular,
                        0,
                        PreviewRenderOptions::default(),
                        &mut thumb_rgba,
                    );
                } else if let Ok(mut single) =
                    SingleVideoStreamReader::open(&effective_preview_path.to_string_lossy())
                    && let Ok(Some(frame)) = single.read_next_video_frame()
                {
                    p010_to_rgba8_scaled(
                        &frame.p010,
                        frame.color,
                        thumb_w,
                        thumb_h,
                        &mut thumb_rgba,
                    );
                    tw = thumb_w;
                    th = thumb_h;
                }
                if !thumb_rgba.is_empty()
                    && let Ok(color) = ColorPipeline::resolve_for_camera(
                        "auto",
                        metadata.color_mode(),
                        metadata.is_avata_360(),
                        dinfo.camera_streams[0].color,
                        ColorGrade::default(),
                        software_sdr,
                        &metadata.clip.product_name,
                    )
                    && let Some(lut) = color.lut
                {
                    lut.apply_rgba8_in_place(&mut thumb_rgba);
                }
            }

            let probe = ClipProbeResult {
                software_sdr,
                avata: metadata.is_avata_360(),
                product_name,
                dimensions,
                color_space,
                bit_depth,
                total_frames,
                fps,
                duration_secs,
                imu_samples: primary_imu_len as u32,
                has_calibration: metadata.calibration.is_some(),
                has_imu_track,
                default_yaw_deg,
                default_pitch_deg,
                imu_curve,
                thumb_width: tw,
                thumb_height: th,
                thumb_rgba,
            };
            return Ok((probe, metadata, imu_track, effective_preview_path));
        }

        // 回退路径：单轨 2:1 等距柱状全景 `.MP4`/`.MOV`（含 `sv3d`/`GSpherical`/`GPano`）或单轨 `.LRF` 独立代理。
        let path_str = path.to_string_lossy();
        let mut single = SingleVideoStreamReader::open(&path_str)
            .map_err(|e| format!("无法作为双目 OSV 或 2:1 全景视频打开：{e}"))?;
        let sinfo = single.info().clone();
        if !sinfo.is_equirectangular_2_to_1
            && sinfo.spherical.is_none()
            && !initial_companion.is_lrf_standalone
        {
            return Err(format!(
                "单轨视频 {}×{} 既不是 2:1 等距柱状全景，也不含球面投影元数据 (sv3d/GPano)",
                sinfo.width, sinfo.height
            ));
        }

        let mut metadata =
            read_video_metadata(&initial_companion.metadata_path).unwrap_or_default();
        let avata = metadata.is_avata_360();
        let software_sdr = sinfo.codec_tag_fourcc == "hev1";
        metadata.product_schema = "erp_single".to_string();

        let stream_fps = if sinfo.average_frame_rate.valid() {
            sinfo.average_frame_rate.numerator as f32 / sinfo.average_frame_rate.denominator as f32
        } else if sinfo.r_frame_rate.valid() {
            sinfo.r_frame_rate.numerator as f32 / sinfo.r_frame_rate.denominator as f32
        } else {
            metadata.clip.sensor_frame_rate.unwrap_or(29.97)
        };
        let fps = stream_fps.clamp(1.0, 240.0);
        let duration_secs = sinfo
            .duration_microseconds
            .filter(|&us| us > 0)
            .map_or(1.0 / f64::from(fps), |us| us as f64 / 1_000_000.0);
        let primary_imu_len = primary_imu_frames(&metadata).len();
        let total_frames = ((duration_secs * f64::from(fps)).round() as u32).max(1);

        let (color_space, bit_depth) = probe_color_info_with_metadata(path, Some(&metadata));
        let dimensions = format!("{}×{}", sinfo.width, sinfo.height);
        let product_name = if !metadata.clip.product_name.is_empty() {
            metadata.clip.product_name.clone()
        } else if initial_companion.is_lrf_standalone {
            "DJI 独立预览代理 (LRF)".to_string()
        } else {
            "360° 全景视频 (ERP)".to_string()
        };

        let imu_curve = extract_imu_motion_curve(&metadata);
        let imu_track = ImuHeadingTrack::extract(&metadata, total_frames, fps);
        let has_imu_track = imu_track.is_some();

        let mut thumb_rgba = Vec::new();
        let (mut tw, mut th) = (0u32, 0u32);
        if thumb_w > 0 && thumb_h > 0 {
            single.retain_video_only();
            if let Ok(Some(frame)) = single.read_next_video_frame() {
                p010_to_rgba8_scaled(&frame.p010, frame.color, thumb_w, thumb_h, &mut thumb_rgba);
                if let Ok(color) = ColorPipeline::resolve_for_camera(
                    "auto",
                    metadata.color_mode(),
                    avata,
                    frame.color,
                    ColorGrade::default(),
                    software_sdr,
                    &metadata.clip.product_name,
                ) && let Some(lut) = color.lut
                {
                    lut.apply_rgba8_in_place(&mut thumb_rgba);
                }
                tw = thumb_w;
                th = thumb_h;
            }
        }

        let probe = ClipProbeResult {
            software_sdr,
            avata,
            product_name,
            dimensions,
            color_space,
            bit_depth,
            total_frames,
            fps,
            duration_secs,
            imu_samples: primary_imu_len as u32,
            has_calibration: false,
            has_imu_track,
            default_yaw_deg: 0.0,
            default_pitch_deg: 0.0,
            imu_curve,
            thumb_width: tw,
            thumb_height: th,
            thumb_rgba,
        };
        Ok((probe, metadata, imu_track, path.to_path_buf()))
    }

    /// 探测任意 OSV/LRF/MP4/MOV 素材的真实元数据、IMU 曲线与首帧 2:1 缩略图。
    pub fn probe_clip(path: &Path, thumb_w: u32, thumb_h: u32) -> Result<ClipProbeResult, String> {
        Self::probe_clip_internal(path, thumb_w, thumb_h).map(|(probe, _, _, _)| probe)
    }

    /// 激活指定素材进入实时解码与预览管线。
    pub fn activate_source(&self, path: &Path) -> Result<ClipProbeResult, String> {
        let (probe, metadata, imu_track, preview_path) = Self::probe_clip_internal(path, 0, 0)?;
        let shared_meta = Arc::new(metadata.clone());
        self.imu_track
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .set_active(
                Some(path.to_path_buf()),
                Some(Arc::clone(&shared_meta)),
                imu_track,
            );
        self.subject_track
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .set_active(
                Some(preview_path.clone()),
                Some(shared_meta),
                probe.total_frames,
                probe.fps,
            );
        let _ = self.sender.send(WorkerCommand::LoadSource {
            path: path.to_path_buf(),
            preview_path,
            metadata: Box::new(metadata),
            total_frames: probe.total_frames,
            fps: probe.fps,
        });
        Ok(probe)
    }

    /// 清空当前活动素材。
    pub fn clear_source(&self) {
        self.imu_track
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .set_active(None, None, None);
        self.subject_track
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .set_active(None, None, 0, 30.0);
        let _ = self.sender.send(WorkerCommand::ClearSource);
    }

    /// 异步启动当前活动素材的 360° EIS 消旋球面 FOE 速度方向分析（幂等、可随时取消）。
    pub fn start_velocity_analysis(&self) {
        let (path, meta, base_track, cancel) = {
            let mut guard = self.imu_track.lock().unwrap_or_else(|e| e.into_inner());
            if guard.analysis_state.status != 0 {
                // 已在分析中或已分析完成（含命中缓存），不重复启动。
                return;
            }
            let (Some(path), Some(meta), Some(raw)) = (
                guard.active_path.clone(),
                guard.active_metadata.clone(),
                guard.raw.clone(),
            ) else {
                return;
            };
            if meta.calibration.is_none() {
                guard.analysis_state.status = 4;
                guard.analysis_state.progress = 1.0;
                return;
            }
            let cancel = Arc::new(AtomicBool::new(false));
            guard.analysis_cancel = Some(Arc::clone(&cancel));
            guard.analysis_state.status = 1;
            guard.analysis_state.progress = 0.01;
            (path, meta, raw, cancel)
        };
        self.notify.fire();

        let cache_arc = Arc::clone(&self.imu_track);
        let notify = self.notify;
        let _ = thread::Builder::new()
            .name("pano-velocity-foe".into())
            .spawn(move || {
                let mut last_reported = -1.0_f32;
                let result =
                    analyze_clip_velocity(&path, &meta, &base_track, &cancel, |progress| {
                        if (progress - last_reported).abs() >= 0.04 || progress >= 0.99 {
                            last_reported = progress;
                            let mut g = cache_arc.lock().unwrap_or_else(|e| e.into_inner());
                            if g.active_path.as_deref() == Some(path.as_path())
                                && g.analysis_state.status == 1
                            {
                                g.analysis_state.progress = progress.clamp(0.0, 1.0);
                            }
                            drop(g);
                            notify.fire();
                        }
                    });
                if cancel.load(Ordering::Relaxed) {
                    return;
                }
                {
                    let mut g = cache_arc.lock().unwrap_or_else(|e| e.into_inner());
                    match result {
                        Some(res) => {
                            let status = match res.source {
                                TrackSourceKind::VisualImuRigid => 2,
                                TrackSourceKind::VisualFoe => 3,
                                TrackSourceKind::ImuAttitude => 4,
                            };
                            g.apply_analyzed(&path, res.track, status);
                        }
                        None => {
                            g.apply_analyzed(&path, base_track, 4);
                        }
                    }
                }
                notify.fire();
            });
    }

    /// 读取当前活动素材的视觉-IMU 速度方向分析状态与进度。
    pub fn velocity_analysis_state(&self) -> VelocityAnalysisState {
        self.imu_track
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .analysis_state
    }

    /// 当前活动素材是否已提取有效移动方向轨迹。
    pub fn has_imu_track(&self) -> bool {
        self.imu_track
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .raw
            .is_some()
    }

    /// 按真实整数帧号与独立三轴平滑度采样 `(yaw_deg, pitch_deg, roll_deg)`。
    pub fn eval_imu_track_3axis_at_frame(
        &self,
        frame_index: u32,
        smooth_cfg: ImuSmoothConfig,
        follow_pitch: bool,
        follow_roll: bool,
        reverse: bool,
    ) -> Option<(f32, f32, f32)> {
        self.imu_track
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .with_smoothed_axes(smooth_cfg, |t| {
                t.sample_3axis_at_frame(frame_index, follow_pitch, follow_roll, reverse)
            })
    }

    /// 按**真实整数帧号 `frame_index`** 采样平滑后的移动速度方向 `(yaw_deg, pitch_deg)`，
    /// 与 `preview.rs` 和 `pano-export` 1:1 帧锁对齐。
    pub fn eval_imu_track_at_frame(
        &self,
        frame_index: u32,
        smoothness: f32,
        follow_pitch: bool,
        reverse: bool,
    ) -> Option<(f32, f32)> {
        self.imu_track
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .with_smoothed(smoothness, |t| {
                t.sample_at_frame(frame_index, follow_pitch, reverse)
            })
    }

    /// 按连续浮点帧坐标与独立三轴平滑度采样 `(yaw_deg, pitch_deg, roll_deg)`。
    pub fn eval_imu_track_3axis_at_subframe(
        &self,
        frame_pos: f64,
        smooth_cfg: ImuSmoothConfig,
        follow_pitch: bool,
        follow_roll: bool,
        reverse: bool,
    ) -> Option<(f32, f32, f32)> {
        self.imu_track
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .with_smoothed_axes(smooth_cfg, |t| {
                t.sample_3axis_at_subframe(frame_pos, follow_pitch, follow_roll, reverse)
            })
    }

    /// 按**连续浮点帧坐标 `frame_pos`** C1 采样平滑后的移动速度方向 `(yaw_deg, pitch_deg)`，
    /// 供 60Hz/120Hz GPU 视口在相邻 30fps 纹理帧之间做 VSync 丝滑相机旋转插值。
    pub fn eval_imu_track_at_subframe(
        &self,
        frame_pos: f64,
        smoothness: f32,
        follow_pitch: bool,
        reverse: bool,
    ) -> Option<(f32, f32)> {
        self.imu_track
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .with_smoothed(smoothness, |t| {
                t.sample_at_subframe(frame_pos, follow_pitch, reverse)
            })
    }

    /// 按归一化时间轴位置 `pos ∈ [0, 1]` 实时采样平滑后的移动方向 `(yaw_deg, pitch_deg)`。
    pub fn eval_imu_track(
        &self,
        normalized_pos: f64,
        smoothness: f32,
        follow_pitch: bool,
        reverse: bool,
    ) -> Option<(f32, f32)> {
        self.imu_track
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .with_smoothed(smoothness, |t| {
                t.sample_at_normalized(normalized_pos, follow_pitch, reverse)
            })
    }

    /// 生成供时间轴 GPU 曲线展示的 IMU 移动航向轨迹样点（使用偏航平滑度）。
    pub fn imu_track_curve_axes(
        &self,
        smooth_cfg: ImuSmoothConfig,
        offset_yaw: f32,
        reverse: bool,
        sample_count: usize,
    ) -> Vec<f32> {
        self.imu_track
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .with_smoothed_axes(smooth_cfg, |t| {
                t.preview_curve(sample_count, offset_yaw, reverse)
            })
            .unwrap_or_default()
    }

    /// 生成供时间轴 GPU 曲线展示的 IMU 移动航向轨迹样点。
    pub fn imu_track_curve(
        &self,
        smoothness: f32,
        offset_yaw: f32,
        reverse: bool,
        sample_count: usize,
    ) -> Vec<f32> {
        self.imu_track
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .with_yaw_curve(smoothness, |t| {
                t.preview_curve(sample_count, offset_yaw, reverse)
            })
            .unwrap_or_default()
    }

    /// 按独立三轴平滑度将移动航向轨迹化简为可编辑关键帧集合。
    #[allow(clippy::too_many_arguments)]
    pub fn bake_imu_keyframes_3axis(
        &self,
        smooth_cfg: ImuSmoothConfig,
        follow_pitch: bool,
        follow_roll: bool,
        reverse: bool,
        offset_yaw: f32,
        offset_pitch: f32,
        offset_roll: f32,
        fov: f32,
        max_error_deg: f32,
        max_count: usize,
    ) -> Vec<ImuKeyframePoint> {
        self.imu_track
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .with_smoothed_axes(smooth_cfg, |t| {
                t.simplify_keyframes_3axis(
                    follow_pitch,
                    follow_roll,
                    reverse,
                    offset_yaw,
                    offset_pitch,
                    offset_roll,
                    fov,
                    max_error_deg,
                    max_count,
                )
            })
            .unwrap_or_default()
    }

    /// 将当前 IMU 移动航向轨迹化简为可编辑关键帧集合。
    #[allow(clippy::too_many_arguments)]
    pub fn bake_imu_keyframes(
        &self,
        smoothness: f32,
        follow_pitch: bool,
        reverse: bool,
        offset_yaw: f32,
        offset_pitch: f32,
        roll: f32,
        fov: f32,
        max_error_deg: f32,
        max_count: usize,
    ) -> Vec<ImuKeyframePoint> {
        self.bake_imu_keyframes_3axis(
            ImuSmoothConfig::uniform(smoothness),
            follow_pitch,
            false,
            reverse,
            offset_yaw,
            offset_pitch,
            roll,
            fov,
            max_error_deg,
            max_count,
        )
    }

    /// 按独立三轴平滑度生成供 `pano-export --reframe-keyframes` 使用的高精度线性关键帧串。
    #[allow(clippy::too_many_arguments)]
    pub fn format_imu_export_keyframes_3axis(
        &self,
        smooth_cfg: ImuSmoothConfig,
        follow_pitch: bool,
        follow_roll: bool,
        reverse: bool,
        offset_yaw: f32,
        offset_pitch: f32,
        offset_roll: f32,
        fov: f32,
    ) -> String {
        self.imu_track
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .with_smoothed_axes(smooth_cfg, |t| {
                t.format_export_keyframes_3axis(
                    follow_pitch,
                    follow_roll,
                    reverse,
                    offset_yaw,
                    offset_pitch,
                    offset_roll,
                    fov,
                )
            })
            .unwrap_or_default()
    }

    /// 生成供 `pano-export --reframe-keyframes` 使用的高精度 IMU 航向关键帧串。
    #[allow(clippy::too_many_arguments)]
    pub fn format_imu_export_keyframes(
        &self,
        smoothness: f32,
        follow_pitch: bool,
        reverse: bool,
        offset_yaw: f32,
        offset_pitch: f32,
        roll: f32,
        fov: f32,
    ) -> String {
        self.format_imu_export_keyframes_3axis(
            ImuSmoothConfig::uniform(smoothness),
            follow_pitch,
            false,
            reverse,
            offset_yaw,
            offset_pitch,
            roll,
            fov,
        )
    }

    /// 启动后台双向 360° 球面任意主体跟踪（自动中断上一轮未完成跟踪）。
    pub fn start_subject_tracking(&self, req: SubjectTrackRequest) -> bool {
        if (req.box_u1 - req.box_u0).abs() < 0.015 || (req.box_v1 - req.box_v0).abs() < 0.015 {
            return false;
        }
        let (path, meta, total_frames, fps, cancel, run_id) = {
            let mut guard = self.subject_track.lock().unwrap_or_else(|e| e.into_inner());
            let (Some(path), Some(meta)) =
                (guard.active_path.clone(), guard.active_metadata.clone())
            else {
                return false;
            };
            if meta.calibration.is_none() {
                guard.state.status = SUBJECT_STATUS_FAILED;
                guard.state.progress = 0.0;
                guard.state.revision = guard.state.revision.wrapping_add(1);
                return false;
            }
            guard.cancel_running();
            guard.run_id = guard.run_id.wrapping_add(1);
            let run_id = guard.run_id;
            let cancel = Arc::new(AtomicBool::new(false));
            guard.cancel = Some(Arc::clone(&cancel));
            guard.raw = None;
            guard.smoothed = None;
            guard.smoothness_bits = 0;
            guard.state = SubjectTrackState {
                status: SUBJECT_STATUS_TRACKING,
                used_coreml_reid: false,
                target_class_id: req.target_class_id,
                progress: 0.01,
                revision: guard.state.revision.wrapping_add(1),
                anchor_frame: req.anchor_frame.min(guard.total_frames.saturating_sub(1)),
                tracked_frames: 0,
                total_frames: guard.total_frames,
                lock_ratio: 0.0,
            };
            (path, meta, guard.total_frames, guard.fps, cancel, run_id)
        };
        self.notify.fire();

        let resource_root = self
            .resource_root
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let cache_arc = Arc::clone(&self.subject_track);
        let notify = self.notify;
        let _ = thread::Builder::new()
            .name("pano-subject-track".into())
            .spawn(move || {
                let mut last_reported = -1.0_f32;
                let final_track = analyze_subject_track(
                    &path,
                    &meta,
                    total_frames,
                    fps,
                    req,
                    &resource_root,
                    &cancel,
                    |progress, partial| {
                        let has_partial = partial.is_some();
                        if !has_partial
                            && (progress - last_reported).abs() < 0.03
                            && progress < 0.99
                        {
                            return;
                        }
                        last_reported = progress;
                        let mut g = cache_arc.lock().unwrap_or_else(|e| e.into_inner());
                        if g.run_id != run_id {
                            return;
                        }
                        g.state.progress = progress.clamp(0.0, 1.0);
                        if let Some(track) = partial {
                            g.state.tracked_frames = track.tracked_frames;
                            g.state.lock_ratio = track.lock_ratio;
                            g.state.anchor_frame = track.anchor_frame;
                            g.state.target_class_id = track.target_class_id;
                            g.state.used_coreml_reid = track.used_coreml_reid;
                            g.raw = Some(track);
                            g.smoothed = None;
                            g.smoothness_bits = 0;
                            g.state.revision = g.state.revision.wrapping_add(1);
                        }
                        drop(g);
                        notify.fire();
                    },
                );

                let mut g = cache_arc.lock().unwrap_or_else(|e| e.into_inner());
                if g.run_id != run_id {
                    return;
                }
                g.cancel = None;
                match final_track {
                    Some(track) => {
                        g.state.status = SUBJECT_STATUS_READY;
                        g.state.progress = 1.0;
                        g.state.tracked_frames = track.tracked_frames;
                        g.state.lock_ratio = track.lock_ratio;
                        g.state.anchor_frame = track.anchor_frame;
                        g.state.target_class_id = track.target_class_id;
                        g.state.used_coreml_reid = track.used_coreml_reid;
                        g.raw = Some(track);
                        g.smoothed = None;
                        g.smoothness_bits = 0;
                        g.state.revision = g.state.revision.wrapping_add(1);
                    }
                    None => {
                        g.state.status = if g.raw.is_some() {
                            SUBJECT_STATUS_READY
                        } else {
                            SUBJECT_STATUS_FAILED
                        };
                        g.state.progress = if g.raw.is_some() { 1.0 } else { 0.0 };
                        g.state.revision = g.state.revision.wrapping_add(1);
                    }
                }
                drop(g);
                notify.fire();
            });
        true
    }

    /// 停止进行中的主体跟踪（保留已完成区段轨迹供立即预览）。
    pub fn stop_subject_tracking(&self) {
        {
            let mut g = self.subject_track.lock().unwrap_or_else(|e| e.into_inner());
            g.cancel_running();
            if g.state.status == SUBJECT_STATUS_TRACKING {
                g.state.status = if g.raw.is_some() {
                    SUBJECT_STATUS_READY
                } else {
                    SUBJECT_STATUS_IDLE
                };
                g.state.progress = if g.raw.is_some() { 1.0 } else { 0.0 };
                g.state.revision = g.state.revision.wrapping_add(1);
            }
        }
        self.notify.fire();
    }

    /// 清除当前素材的主体跟踪轨迹。
    pub fn clear_subject_track(&self) {
        {
            let mut g = self.subject_track.lock().unwrap_or_else(|e| e.into_inner());
            g.cancel_running();
            g.run_id = g.run_id.wrapping_add(1);
            g.raw = None;
            g.smoothed = None;
            g.smoothness_bits = 0;
            g.state.status = SUBJECT_STATUS_IDLE;
            g.state.used_coreml_reid = false;
            g.state.target_class_id = -1;
            g.state.progress = 0.0;
            g.state.tracked_frames = 0;
            g.state.lock_ratio = 0.0;
            g.state.revision = g.state.revision.wrapping_add(1);
        }
        self.notify.fire();
    }

    /// 查询当前主体跟踪状态与进度。
    pub fn subject_track_state(&self) -> SubjectTrackState {
        self.subject_track
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .state
    }

    /// 按连续浮点帧位评估主体跟随构图相机姿态 `(base_yaw, base_pitch, target_fov)`。
    #[allow(clippy::too_many_arguments)]
    pub fn eval_subject_track_subframe(
        &self,
        frame_pos: f64,
        smoothness: f32,
        framing: SubjectFramingMode,
        follow_pitch: bool,
        auto_zoom: bool,
        base_fov_deg: f32,
        aspect: f32,
        render_mode: i32,
        eyez_mode: f32,
    ) -> Option<(f32, f32, f32)> {
        self.subject_track
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .with_smoothed(smoothness, |t| {
                t.eval_camera_subframe(
                    frame_pos,
                    framing,
                    follow_pitch,
                    auto_zoom,
                    base_fov_deg,
                    aspect,
                    render_mode,
                    eyez_mode,
                )
            })
    }

    /// 将当前帧跟踪主体重投影回视口屏幕矩形。
    pub fn project_subject_box(
        &self,
        frame_pos: f64,
        smoothness: f32,
        cam: ViewportCamera,
    ) -> Option<ProjectedSubjectBox> {
        self.subject_track
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .with_smoothed(smoothness, |t| t.project_box_at(frame_pos, cam))
    }

    /// 生成供时间轴 GPU 曲线展示的主体跟踪偏航曲线样点。
    pub fn subject_track_curve(
        &self,
        smoothness: f32,
        offset_yaw: f32,
        sample_count: usize,
    ) -> Vec<f32> {
        self.subject_track
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .with_smoothed(smoothness, |t| t.preview_curve(sample_count, offset_yaw))
            .unwrap_or_default()
    }

    /// 将当前主体跟踪构图轨迹化简为可编辑关键帧。
    #[allow(clippy::too_many_arguments)]
    pub fn bake_subject_keyframes(
        &self,
        smoothness: f32,
        framing: SubjectFramingMode,
        follow_pitch: bool,
        auto_zoom: bool,
        offset_yaw: f32,
        offset_pitch: f32,
        roll: f32,
        base_fov: f32,
        aspect: f32,
        render_mode: i32,
        eyez_mode: f32,
        max_error_deg: f32,
        max_count: usize,
    ) -> Vec<ImuKeyframePoint> {
        self.subject_track
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .with_smoothed(smoothness, |t| {
                t.simplify_keyframes(
                    framing,
                    follow_pitch,
                    auto_zoom,
                    offset_yaw,
                    offset_pitch,
                    roll,
                    base_fov,
                    aspect,
                    render_mode,
                    eyez_mode,
                    max_error_deg,
                    max_count,
                )
            })
            .unwrap_or_default()
    }

    /// 生成供 `pano-export --reframe-keyframes` 使用的主体跟随关键帧串。
    #[allow(clippy::too_many_arguments)]
    pub fn format_subject_export_keyframes(
        &self,
        smoothness: f32,
        framing: SubjectFramingMode,
        follow_pitch: bool,
        auto_zoom: bool,
        offset_yaw: f32,
        offset_pitch: f32,
        roll: f32,
        base_fov: f32,
        aspect: f32,
        render_mode: i32,
        eyez_mode: f32,
    ) -> String {
        self.subject_track
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .with_smoothed(smoothness, |t| {
                t.format_reframe_keyframes(
                    framing,
                    follow_pitch,
                    auto_zoom,
                    offset_yaw,
                    offset_pitch,
                    roll,
                    base_fov,
                    aspect,
                    render_mode,
                    eyez_mode,
                )
            })
            .unwrap_or_default()
    }

    /// 检查当前设备与模型目录是否具备 CoreML 80 类检测 + 1728-D Re-ID 加速能力。
    pub fn coreml_tracking_available(&self) -> bool {
        let root = self
            .resource_root
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        coreml_tracking_available(&root)
    }

    /// 在当前最新预览帧的视口视角下运行 CoreML 全 80 类主体即时检测（`< 5ms`）。
    pub fn detect_viewport_subjects(
        &self,
        cam: ViewportCamera,
        conf_thresh: f32,
    ) -> Vec<DetectedObject> {
        let (w, h, rgba) = {
            let guard = self.frame_slot.lock().unwrap_or_else(|e| e.into_inner());
            if guard.rgba.is_empty()
                || guard.width < 8
                || guard.height < 8
                || guard.source_kind == FrameSourceKind::DualFisheye
            {
                return Vec::new();
            }
            (guard.width, guard.height, guard.rgba.clone())
        };
        let root = self
            .resource_root
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let mut det_guard = self
            .coreml_detector
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if det_guard.is_none() {
            *det_guard = CoreMlTrackingEngine::load(&root);
        }
        let Some(engine) = det_guard.as_mut() else {
            return Vec::new();
        };
        engine.detect_in_viewport_erp(&rgba, w, h, cam, conf_thresh.clamp(0.15, 0.90))
    }

    /// 设置算法资源包根目录（用于成片预览、导出与 CoreML 模型检索）。
    pub fn set_resource_root(&self, root: String) {
        *self.resource_root.lock().unwrap_or_else(|e| e.into_inner()) = root.clone();
        let _ = self.sender.send(WorkerCommand::SetResourceRoot(root));
    }

    /// 设置播放状态。
    pub fn set_playing(&self, playing: bool) {
        let _ = self.sender.send(WorkerCommand::SetPlaying(playing));
    }

    /// 切换播放/暂停。
    pub fn toggle_play(&self) {
        let _ = self.sender.send(WorkerCommand::TogglePlay);
    }

    /// 跳转帧号（无锁递增 `seek_gen`，使后台进行中的旧 GOP 追帧可立即中断让位于最新鼠标拖动位置）。
    pub fn seek_frame(&self, frame_index: u32) {
        self.seek_gen.fetch_add(1, Ordering::Release);
        let _ = self.sender.send(WorkerCommand::Seek(frame_index));
    }

    /// 更新拼接与检视模式。
    pub fn set_stitch_options(&self, opts: StitchOptions) {
        let _ = self.sender.send(WorkerCommand::SetOptions(opts));
    }

    /// 读取播放状态快照（无锁附带当前帧自上屏发布以来的精确秒数 `frame_age_secs`）。
    pub fn snapshot(&self) -> PlaybackSnapshot {
        let mut snap = *self.state.lock().unwrap_or_else(|e| e.into_inner());
        let pub_ns = self.frame_published_ns.load(Ordering::Acquire);
        if pub_ns > 0 && snap.frame_generation > 0 {
            let now_ns = self.epoch.elapsed().as_nanos() as u64;
            snap.frame_age_secs = (now_ns.saturating_sub(pub_ns) as f64 * 1e-9) as f32;
        } else {
            snap.frame_age_secs = 0.0;
        }
        snap
    }

    /// 读取最新 RGB 直方图。
    pub fn histogram(&self) -> HistogramSnapshot {
        *self.histogram.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// 读取最新错误信息。
    pub fn last_error(&self) -> String {
        self.last_error
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// 若存在更新的帧代次，拷贝 RGBA8 像素并在同一把锁内原子返回 `(代次号, 宽, 高, 帧语义, 真实帧号, 帧发布年龄秒数)`。
    pub fn copy_frame_if_newer_timed(
        &self,
        last_generation: u64,
        dst: &mut [u8],
    ) -> Option<(u64, u32, u32, u32, u32, f32)> {
        let current_gen = self.frame_gen.load(Ordering::Acquire);
        if current_gen == 0 || current_gen == last_generation {
            return None;
        }
        let guard = self.frame_slot.lock().unwrap_or_else(|e| e.into_inner());
        if guard.generation == last_generation
            || guard.rgba.is_empty()
            || dst.len() < guard.rgba.len()
        {
            return None;
        }
        dst[..guard.rgba.len()].copy_from_slice(&guard.rgba);
        let now_ns = self.epoch.elapsed().as_nanos() as u64;
        let age_secs = if guard.published_ns > 0 {
            (now_ns.saturating_sub(guard.published_ns) as f64 * 1e-9) as f32
        } else {
            0.0
        };
        Some((
            guard.generation,
            guard.width,
            guard.height,
            guard.source_kind as u32,
            guard.frame_index,
            age_secs,
        ))
    }

    /// 若存在更新的帧代次，拷贝 RGBA8 像素并原子返回 `(代次号, 宽, 高, 帧语义, 真实帧号)`。
    pub fn copy_frame_if_newer(
        &self,
        last_generation: u64,
        dst: &mut [u8],
    ) -> Option<(u64, u32, u32, u32, u32)> {
        self.copy_frame_if_newer_timed(last_generation, dst)
            .map(|(g, w, h, k, idx, _)| (g, w, h, k, idx))
    }

    /// 启动真实生产导出任务。
    pub fn start_export(&self, config: ExportTaskConfig) {
        self.cancel_export();
        {
            let mut st = self.export_state.lock().unwrap_or_else(|e| e.into_inner());
            *st = ExportStateSnapshot {
                is_exporting: true,
                is_finished: false,
                has_error: false,
                progress_ratio: 0.0,
                current_frame: 0,
                total_frames: config.max_frames as u32,
                fps: 0.0,
                status: "启动导出…".to_string(),
                detail: String::new(),
            };
        }
        self.notify.fire();

        let state_arc = Arc::clone(&self.export_state);
        let notify = self.notify;
        let handle = start_export_task(config, move |update: ProgressUpdate| {
            {
                let mut st = state_arc.lock().unwrap_or_else(|e| e.into_inner());
                st.current_frame = update.current_frame as u32;
                st.total_frames = update.total_frames as u32;
                st.progress_ratio = update.progress_ratio.clamp(0.0, 1.0);
                st.fps = update.fps;
                st.status = update.status;
                if !update.detail.is_empty() {
                    st.detail = update.detail;
                }
                st.is_finished = update.is_finished;
                st.is_exporting = !update.is_finished;
                st.has_error = update.error_message.is_some();
            }
            notify.fire();
        });
        *self.active_export.lock().unwrap_or_else(|e| e.into_inner()) = Some(handle);
    }

    /// 取消当前导出任务。
    pub fn cancel_export(&self) {
        if let Some(handle) = self
            .active_export
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            handle.cancel();
            drop(handle);
        }
        let mut st = self.export_state.lock().unwrap_or_else(|e| e.into_inner());
        if st.is_exporting {
            st.is_exporting = false;
            st.is_finished = true;
            st.status = "已取消".to_string();
        }
    }

    /// 查询当前导出状态。
    pub fn export_state(&self) -> ExportStateSnapshot {
        self.export_state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }
}

impl Drop for WorkbenchEngine {
    fn drop(&mut self) {
        self.imu_track
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .cancel_running();
        self.subject_track
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .cancel_running();
        self.cancel_export();
        let _ = self.sender.send(WorkerCommand::Shutdown);
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

/// 运行时探测真实 GPU 硬件后端。
fn detect_gpu_backend() -> u8 {
    #[cfg(target_vendor = "apple")]
    {
        if pano_provider_metal::probe_device().is_some() {
            1 // Metal
        } else {
            0
        }
    }
    #[cfg(not(target_vendor = "apple"))]
    {
        if pano_provider_nvidia::nvdec_available() {
            2 // CUDA
        } else {
            0
        }
    }
}

/// 计算素材打开时的默认视角：无论相机拍摄摆放姿态如何（斜装、平放、倒装），
/// 均先经 `osmo360_global_rotation` 变换到地平线水平的世界坐标系，默认俯仰严格锁定在
/// 水平地平线（`pitch = 0°`），偏航对准前置主镜头在世界水平面上的投影方向（当主镜头近垂直
/// 朝向天顶/天底时回退到机身副轴在世界水平面上的投影），保证预览左右平移始终沿世界地平线进行、无滚转耦合。
fn default_horizon_view_from_global(rot: &GlobalRotation3) -> (f32, f32) {
    let (yaw, _pitch, yaw_reliable) = front_lens_angles_from_global(rot);
    if yaw_reliable {
        return (yaw, 0.0);
    }
    // 相机近垂直平放（主镜头朝天顶/天底）：投影机身 +Y / +X 轴到世界水平面以获得确定偏航。
    let m = rot.values;
    // r_cyl = (0, 1, 0) -> d_cam = B^T * M^T * (0, 1, 0) = (m[4], m[5], -m[3])
    let (dx1, dz1) = (m[4], -m[3]);
    if dx1.hypot(dz1) > 1e-3 {
        return (dx1.atan2(dz1).to_degrees(), 0.0);
    }
    // r_cyl = (1, 0, 0) -> d_cam = B^T * M^T * (1, 0, 0) = (m[1], m[2], -m[0])
    let (dx2, dz2) = (m[1], -m[0]);
    if dx2.hypot(dz2) > 1e-3 {
        return (dx2.atan2(dz2).to_degrees(), 0.0);
    }
    (0.0, 0.0)
}

fn compute_front_lens_default_view(metadata: &VideoMetadata) -> (f32, f32) {
    let config = Oq101Configuration {
        input_width: 3840,
        input_height: 3840,
        mesh_width: 64,
        mesh_height: 64,
        ..Oq101Configuration::default()
    };
    let Ok(sources) = make_oq101_geometry_sources(metadata, &config) else {
        return (0.0, 0.0);
    };
    let Ok(attitudes) = make_oq101_frame_attitudes(metadata, &sources, 0) else {
        return (0.0, 0.0);
    };
    let Ok(eis) =
        compose_eis_and_horizontal_rotation(&attitudes.global_attitude, &sources.setup.fine_tuning)
    else {
        return (0.0, 0.0);
    };
    let studio_view = compose_studio_view_matrix(&sources.setup.direction, &eis);
    let identity = GlobalRotation3 {
        values: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
    };
    let Ok(rot) = osmo360_global_rotation(&studio_view, &identity) else {
        return (0.0, 0.0);
    };
    default_horizon_view_from_global(&rot)
}

/// 从真实 `VideoMetadata.imu_frames` 提取归一化角速度波动曲线（96 采样点，0.0=静止 .. 1.0=剧烈转动）。
fn extract_imu_motion_curve(metadata: &VideoMetadata) -> [f32; IMU_CURVE_SAMPLES] {
    let mut curve = [0.0f32; IMU_CURVE_SAMPLES];
    let frames = primary_imu_frames(metadata);
    if frames.len() < 2 {
        return curve;
    }

    let mut quats = Vec::with_capacity(frames.len());
    for f in frames {
        if let Some(att) = f.preferred_attitude() {
            if let Some(q) = att.imu_to_world.first() {
                quats.push(*q);
            }
        }
    }
    if quats.len() < 2 {
        return curve;
    }

    let mut deltas: Vec<f32> = Vec::with_capacity(quats.len() - 1);
    let mut max_delta = 1e-4_f32;
    for pair in quats.windows(2) {
        let a = pair[0];
        let b = pair[1];
        let dot = (a.w * b.w + a.x * b.x + a.y * b.y + a.z * b.z)
            .abs()
            .clamp(0.0, 1.0);
        let angle = (2.0 * dot.acos()) as f32;
        if angle.is_finite() {
            max_delta = max_delta.max(angle);
            deltas.push(angle);
        } else {
            deltas.push(0.0);
        }
    }

    let n = deltas.len();
    for (bin, slot) in curve.iter_mut().enumerate() {
        let start = bin * n / IMU_CURVE_SAMPLES;
        let end = (((bin + 1) * n) / IMU_CURVE_SAMPLES).max(start + 1).min(n);
        let sum: f32 = deltas[start..end].iter().sum();
        let mean = sum / (end - start) as f32;
        *slot = (mean / max_delta).clamp(0.0, 1.0);
    }
    curve
}

/// 计算当前帧的真实 64-bin RGB 直方图（2560×1280 下采样步长 16，单帧 <0.1ms）。
fn compute_histogram(rgba: &[u8]) -> HistogramSnapshot {
    let mut r_cnt = [0u32; HISTOGRAM_BINS];
    let mut g_cnt = [0u32; HISTOGRAM_BINS];
    let mut b_cnt = [0u32; HISTOGRAM_BINS];
    let step = if rgba.len() >= 1024 { 16 * 4 } else { 4 };
    let mut i = 0;
    while i + 3 < rgba.len() {
        r_cnt[(rgba[i] as usize) >> 2] += 1;
        g_cnt[(rgba[i + 1] as usize) >> 2] += 1;
        b_cnt[(rgba[i + 2] as usize) >> 2] += 1;
        i += step;
    }
    let peak = r_cnt
        .iter()
        .chain(g_cnt.iter())
        .chain(b_cnt.iter())
        .copied()
        .max()
        .unwrap_or(1)
        .max(1);
    let mut out = HistogramSnapshot::default();
    for k in 0..HISTOGRAM_BINS {
        out.r[k] = (u64::from(r_cnt[k]) * 1000 / u64::from(peak)) as u32;
        out.g[k] = (u64::from(g_cnt[k]) * 1000 / u64::from(peak)) as u32;
        out.b[k] = (u64::from(b_cnt[k]) * 1000 / u64::from(peak)) as u32;
    }
    out
}

/// 为无内嵌 `djmd` 元数据的独立双目 `.LRF`（`lrf_self` 模式）合成标准 190° 等距鱼眼标定。
fn synthesize_lrf_self_metadata(width: u32, height: u32) -> VideoMetadata {
    let w16 = width.min(u32::from(u16::MAX)) as u16;
    let h16 = height.min(u32::from(u16::MAX)) as u16;
    let make_lens = |yaw: f64| FactoryLensCalibration {
        fx: f64::from(width) * 0.305,
        fy: f64::from(height) * 0.305,
        cx: f64::from(width) * 0.5,
        cy: f64::from(height) * 0.5,
        xi: 0.0,
        radial: [0.0; 10],
        radial_count: 5,
        tangential: [0.0; 2],
        tangential_count: 2,
        yaw,
        pitch: 0.0,
        roll: 0.0,
        image_width: w16,
        image_height: h16,
        camera_extrinsic: Quaternion::new(0.0, 0.0, 0.0, 1.0),
        camera_imu_extrinsic: Quaternion::new(0.0, 0.0, 0.0, 1.0),
        calibration_temperature: 25,
        ..FactoryLensCalibration::default()
    };
    VideoMetadata {
        product_schema: "oq101".to_string(),
        clip: ClipMetadata {
            product_name: "DJI 预览代理 (LRF)".to_string(),
            sensor_width: Some(width),
            sensor_height: Some(height),
            ..ClipMetadata::default()
        },
        calibration: Some(PanoramaCalibration {
            master: make_lens(0.0),
            slave: make_lens(180.0),
            ..PanoramaCalibration::default()
        }),
        ..VideoMetadata::default()
    }
}

/// 单轨 2:1 等距柱状全景 `.MP4`/`.MOV` 与单轨 `.LRF` 的流式解码与随机跳转会话。
struct SingleErpSession {
    path: PathBuf,
    reader: Option<SingleVideoStreamReader>,
    time_base: TimeBase,
    stream_fps_f64: f64,
    first_pts_secs: Option<f64>,
}

impl SingleErpSession {
    fn new(path: PathBuf) -> Self {
        let mut s = Self {
            path,
            reader: None,
            time_base: TimeBase {
                numerator: 1,
                denominator: 30_000,
            },
            stream_fps_f64: 30_000.0 / 1001.0,
            first_pts_secs: None,
        };
        s.reset();
        s
    }

    fn reset(&mut self) {
        self.reader = None;
        let Ok(mut reader) = SingleVideoStreamReader::open(&self.path.to_string_lossy()) else {
            return;
        };
        reader.retain_video_only();
        let info = reader.info();
        self.time_base = info.time_base;
        self.stream_fps_f64 = if info.average_frame_rate.valid() {
            f64::from(info.average_frame_rate.numerator)
                / f64::from(info.average_frame_rate.denominator)
        } else if info.r_frame_rate.valid() {
            f64::from(info.r_frame_rate.numerator) / f64::from(info.r_frame_rate.denominator)
        } else {
            30_000.0 / 1001.0
        }
        .clamp(1.0, 240.0);
        self.reader = Some(reader);
    }

    fn stamp_index(&mut self, pts_s: f64) -> usize {
        let base_s = *self.first_pts_secs.get_or_insert(pts_s);
        let idx = ((pts_s - base_s).max(0.0) * self.stream_fps_f64).round() as usize;
        if let Some(r) = self.reader.as_mut() {
            r.set_decoded_count(idx + 1);
        }
        idx
    }

    fn next_rgba(&mut self, dst_w: u32, dst_h: u32, out_rgba: &mut Vec<u8>) -> Option<usize> {
        let reader = self.reader.as_mut()?;
        match reader.read_next_video_frame() {
            Ok(Some(frame)) => {
                let idx = self.stamp_index(frame.presentation_time.approximate_seconds());
                p010_to_rgba8_scaled(&frame.p010, frame.color, dst_w, dst_h, out_rgba);
                Some(idx)
            }
            _ => {
                if reader.seek_before_pts(0).is_ok() {
                    reader.set_decoded_count(0);
                } else {
                    self.reset();
                }
                None
            }
        }
    }

    fn seek_to_interruptible(
        &mut self,
        target: usize,
        dst_w: u32,
        dst_h: u32,
        out_rgba: &mut Vec<u8>,
        is_interrupted: impl Fn() -> bool,
    ) -> Option<usize> {
        if self.reader.is_none() {
            self.reset();
        }
        if self.first_pts_secs.is_none() && target == 0 {
            return self.next_rgba(dst_w, dst_h, out_rgba);
        }
        if self.first_pts_secs.is_none() {
            let _ = self.next_rgba(dst_w, dst_h, out_rgba);
        }
        let current = self.reader.as_ref().map_or(0, SingleVideoStreamReader::decoded_count);
        let base_s = self.first_pts_secs.unwrap_or(0.0);

        if !(target >= current && target <= current.saturating_add(10)) {
            let num = f64::from(self.time_base.numerator.max(1));
            let den = f64::from(self.time_base.denominator.max(1));
            let target_secs = if target == 0 {
                0.0
            } else {
                (base_s + (target as f64 + 0.1) / self.stream_fps_f64).max(0.0)
            };
            let ticks = if target == 0 {
                0
            } else {
                ((target_secs * den) / num).floor() as i64
            };
            if let Some(r) = self.reader.as_mut() {
                if r.seek_before_pts(ticks).is_err() {
                    self.reset();
                } else {
                    r.set_decoded_count(0);
                }
            }
        }

        let mut last_frame = None;
        loop {
            let Some(r) = self.reader.as_mut() else {
                break;
            };
            let Ok(Some(frame)) = r.read_next_video_frame() else {
                break;
            };
            let idx = self.stamp_index(frame.presentation_time.approximate_seconds());
            let reached = idx >= target;
            last_frame = Some((idx, frame));
            if reached || is_interrupted() {
                break;
            }
        }
        let (idx, frame) = last_frame?;
        p010_to_rgba8_scaled(&frame.p010, frame.color, dst_w, dst_h, out_rgba);
        Some(idx)
    }
}

pub(crate) struct DecodeSession {
    path: PathBuf,
    swap_eyes: bool,
    demuxer: Option<Demuxer>,
    decoder: Option<DualEyeDecoder>,
    seek_stream_index: i32,
    time_base: TimeBase,
    stream_fps_f64: f64,
    first_pts_secs: Option<f64>,
    await_keyframe: [bool; 2],
}

impl DecodeSession {
    pub(crate) fn new(path: PathBuf, swap_eyes: bool) -> Self {
        let mut s = Self {
            path,
            swap_eyes,
            demuxer: None,
            decoder: None,
            seek_stream_index: 0,
            time_base: TimeBase {
                numerator: 1,
                denominator: 30_000,
            },
            stream_fps_f64: 30_000.0 / 1001.0,
            first_pts_secs: None,
            await_keyframe: [true, true],
        };
        s.reset();
        s
    }

    fn reset(&mut self) {
        self.demuxer = None;
        self.decoder = None;
        self.await_keyframe = [true, true];
        let path_str = self.path.to_string_lossy();
        let Ok(mut demuxer) = Demuxer::open(&path_str) else {
            return;
        };
        let s0_idx = demuxer.info().camera_streams[0].stream_index;
        let s1_idx = demuxer.info().camera_streams[1].stream_index;
        let tb = demuxer.info().camera_streams[0].time_base;
        let fps_f64 = {
            let r = demuxer.info().camera_streams[0].average_frame_rate;
            if r.valid() {
                r.numerator as f64 / r.denominator as f64
            } else {
                let r2 = demuxer.info().camera_streams[0].r_frame_rate;
                if r2.valid() {
                    r2.numerator as f64 / r2.denominator as f64
                } else {
                    30_000.0 / 1001.0
                }
            }
        }
        .clamp(1.0, 240.0);

        let decoder = {
            let info = demuxer.info();
            DualEyeDecoder::new_with_swap_and_native(
                &info.camera_streams[1],
                &info.camera_streams[0],
                self.swap_eyes,
                cfg!(target_vendor = "apple"),
            )
        };
        let Some(decoder) = decoder else {
            return;
        };
        // 丢弃音频 / djmd / dbgi / 缩略图等非视频轨数据包读取，消除解复用无谓拷贝开销。
        demuxer.retain_streams(&[s0_idx, s1_idx]);

        self.seek_stream_index = s0_idx.min(s1_idx);
        self.time_base = tb;
        self.stream_fps_f64 = fps_f64;
        self.decoder = Some(decoder);
        self.demuxer = Some(demuxer);
    }

    fn pair_count(&self) -> usize {
        self.decoder.as_ref().map_or(0, DualEyeDecoder::pair_count)
    }

    fn stamp_pair(&mut self, mut pair: DecodedFramePair) -> DecodedFramePair {
        let pts_s = pair.presentation_time.approximate_seconds();
        let base_s = *self.first_pts_secs.get_or_insert(pts_s);
        let exact_idx = ((pts_s - base_s).max(0.0) * self.stream_fps_f64).round() as usize;
        pair.frame_index = exact_idx;
        if let Some(dec) = self.decoder.as_mut() {
            dec.set_pair_count(exact_idx + 1);
        }
        pair
    }

    pub(crate) fn next_frame_pair(&mut self) -> Option<DecodedFramePair> {
        self.next_frame_pair_internal(None, false)
    }

    fn next_frame_pair_internal(
        &mut self,
        min_output_pts_secs: Option<f64>,
        flush_on_keyframe: bool,
    ) -> Option<DecodedFramePair> {
        let mut pushed_keyframe = [false; 2];
        loop {
            let popped = self.decoder.as_mut().and_then(DualEyeDecoder::next_pair);
            if let Some(pair) = popped {
                return Some(self.stamp_pair(pair));
            }
            self.decoder.as_ref()?;
            if flush_on_keyframe && pushed_keyframe[0] && pushed_keyframe[1] {
                if let Some(decoder) = self.decoder.as_mut() {
                    decoder.flush_all();
                    if let Some(pair) = decoder.next_pair() {
                        return Some(self.stamp_pair(pair));
                    }
                }
                pushed_keyframe = [false, false];
            }
            let read = self.demuxer.as_mut()?.read_packet();
            match read {
                Ok(Some(DemuxedPacket::Camera(pkt))) => {
                    let eye = match pkt.camera {
                        Camera::Camera00Master => 0usize,
                        Camera::Camera01Slave => 1usize,
                    };
                    if self.await_keyframe[eye] {
                        if !pkt.sample.keyframe {
                            continue;
                        }
                        self.await_keyframe[eye] = false;
                    }
                    let emit = match min_output_pts_secs {
                        Some(min_pts) => {
                            pkt.sample.keyframe
                                || pkt.sample.presentation_time.approximate_seconds() >= min_pts
                        }
                        None => true,
                    };
                    if let Some(decoder) = self.decoder.as_mut() {
                        if emit {
                            decoder.push(&pkt);
                            if pkt.sample.keyframe {
                                pushed_keyframe[eye] = true;
                            }
                        } else {
                            decoder.push_skip_output(&pkt);
                        }
                    }
                }
                Ok(Some(_)) => {}
                _ => {
                    if let Some(decoder) = self.decoder.as_mut() {
                        decoder.flush_all();
                        if let Some(pair) = decoder.next_pair() {
                            return Some(self.stamp_pair(pair));
                        }
                    }
                    if self
                        .demuxer
                        .as_mut()
                        .is_some_and(|d| d.seek_before_pts(self.seek_stream_index, 0).is_ok())
                    {
                        if let Some(decoder) = self.decoder.as_mut() {
                            decoder.reset_for_seek(0);
                        }
                        self.await_keyframe = [true, true];
                    } else {
                        self.reset();
                    }
                    return None;
                }
            }
        }
    }

    /// O(1) 容器索引级 `av_seek_frame` + 持久 `VTDecompressionSession` 复用 + `DoNotOutputFrame` 硬件零拷贝跳帧。
    pub(crate) fn seek_to_interruptible(
        &mut self,
        target: usize,
        is_interrupted: impl Fn() -> bool,
    ) -> Option<DecodedFramePair> {
        if self.demuxer.is_none() || self.decoder.is_none() {
            self.reset();
        }
        if self.first_pts_secs.is_none() && target == 0 {
            return self.next_frame_pair();
        }
        if self.first_pts_secs.is_none() {
            let _ = self.next_frame_pair();
        }

        let current = self.pair_count();
        if target >= current && target <= current.saturating_add(12) {
            let base_s = self.first_pts_secs.unwrap_or(0.0);
            let min_pts = base_s + (target as f64 - 0.35) / self.stream_fps_f64;
            let mut last = None;
            while self.pair_count() <= target {
                match self.next_frame_pair_internal(Some(min_pts), false) {
                    Some(pair) => {
                        let reached = pair.frame_index >= target;
                        last = Some(pair);
                        if reached || is_interrupted() {
                            break;
                        }
                    }
                    None => break,
                }
            }
            return last;
        }

        let base_s = self.first_pts_secs.unwrap_or(0.0);
        let num = f64::from(self.time_base.numerator.max(1));
        let den = f64::from(self.time_base.denominator.max(1));

        for backstep in 0..2usize {
            let back_secs = if backstep == 0 { 0.0 } else { 2.05 };
            let target_secs = if target == 0 {
                0.0
            } else {
                (base_s + (target as f64 + 0.15) / self.stream_fps_f64 - back_secs).max(0.0)
            };
            let target_ticks = if target == 0 {
                0
            } else {
                ((target_secs * den) / num).floor() as i64
            };

            let seek_ok = self.demuxer.as_mut().is_some_and(|d| {
                d.seek_before_pts(self.seek_stream_index, target_ticks)
                    .is_ok()
            });
            if !seek_ok {
                self.reset();
                break;
            }
            if let Some(dec) = self.decoder.as_mut() {
                dec.reset_for_seek(0);
            }
            self.await_keyframe = [true, true];

            if is_interrupted() {
                return self.next_frame_pair_internal(None, true);
            }

            let min_pts = base_s + (target as f64 - 0.35) / self.stream_fps_f64;
            let Some(first_pair) = self.next_frame_pair_internal(Some(min_pts), false) else {
                break;
            };
            if first_pair.frame_index > target && backstep == 0 && target > 0 {
                continue;
            }
            if first_pair.frame_index >= target || is_interrupted() {
                return Some(first_pair);
            }

            let mut last = Some(first_pair);
            while let Some(pair) = self.next_frame_pair_internal(Some(min_pts), false) {
                let reached = pair.frame_index >= target;
                last = Some(pair);
                if reached || is_interrupted() {
                    break;
                }
            }
            return last;
        }

        let min_pts = base_s + (target as f64 - 0.35) / self.stream_fps_f64;
        let mut last = None;
        while self.pair_count() <= target {
            match self.next_frame_pair_internal(Some(min_pts), false) {
                Some(pair) => {
                    let reached = pair.frame_index >= target;
                    last = Some(pair);
                    if reached || is_interrupted() {
                        break;
                    }
                }
                None => break,
            }
        }
        last
    }

    pub(crate) fn seek_to(&mut self, target: usize) -> Option<DecodedFramePair> {
        self.seek_to_interruptible(target, || false)
    }
}

#[allow(clippy::too_many_arguments)]
fn publish_frame(
    epoch: Instant,
    slot: &Arc<Mutex<FrameBufferSlot>>,
    gen_atomic: &Arc<AtomicU64>,
    published_ns: &Arc<AtomicU64>,
    histogram: &Arc<Mutex<HistogramSnapshot>>,
    state: &Arc<Mutex<PlaybackSnapshot>>,
    notify: NotifyCallback,
    width: u32,
    height: u32,
    source_kind: FrameSourceKind,
    rgba: &mut Vec<u8>,
    video_frame_index: u32,
    playhead_frame_index: u32,
    is_loading: bool,
) {
    let hist = compute_histogram(rgba);
    let now_ns = (epoch.elapsed().as_nanos() as u64).max(1);
    let next_gen = {
        let mut guard = slot.lock().unwrap_or_else(|e| e.into_inner());
        let g = gen_atomic.fetch_add(1, Ordering::AcqRel) + 1;
        guard.generation = g;
        guard.frame_index = video_frame_index;
        guard.published_ns = now_ns;
        guard.width = width;
        guard.height = height;
        guard.source_kind = source_kind;
        std::mem::swap(&mut guard.rgba, rgba);
        g
    };
    {
        let mut st = state.lock().unwrap_or_else(|e| e.into_inner());
        published_ns.store(now_ns, Ordering::Release);
        st.frame_generation = next_gen;
        st.frame_width = width;
        st.frame_height = height;
        st.source_kind = source_kind as u32;
        st.frame_index = playhead_frame_index;
        st.is_loading = is_loading;
    }
    *histogram.lock().unwrap_or_else(|e| e.into_inner()) = hist;
    notify.fire();
}

#[allow(clippy::too_many_arguments)]
fn run_worker_loop(
    rx: Receiver<WorkerCommand>,
    epoch: Instant,
    frame_slot: Arc<Mutex<FrameBufferSlot>>,
    frame_gen: Arc<AtomicU64>,
    seek_gen: Arc<AtomicU64>,
    frame_published_ns: Arc<AtomicU64>,
    histogram: Arc<Mutex<HistogramSnapshot>>,
    state: Arc<Mutex<PlaybackSnapshot>>,
    last_error: Arc<Mutex<String>>,
    notify: NotifyCallback,
) {
    let mut preview = PreviewEngine::new(PREVIEW_WIDTH, PREVIEW_HEIGHT);
    let mut session: Option<DecodeSession> = None;
    let mut erp_session: Option<SingleErpSession> = None;
    let mut stitched_stream: Option<StitchedViewportStream> = None;
    let mut stitched_target: Option<u32> = None;
    let mut current_path: Option<PathBuf> = None;
    let mut current_preview_path: Option<PathBuf> = None;
    let mut metadata: Option<VideoMetadata> = None;
    let mut resource_root = String::new();
    let mut opts = StitchOptions::default();

    let mut is_playing = false;
    let mut current_frame: u32 = 0;
    let mut current_video_frame: u32 = 0;
    let mut total_frames: u32 = 0;
    let mut frame_period = Duration::from_secs_f32(1.0 / 30.0);
    let mut last_tick = Instant::now();
    let mut next_frame_at = Instant::now();
    let mut rgba_work = Vec::with_capacity((PREVIEW_WIDTH * PREVIEW_HEIGHT * 4) as usize);
    let mut rgba_prefetch = Vec::with_capacity((PREVIEW_WIDTH * PREVIEW_HEIGHT * 4) as usize);
    let mut prefetched_meta: Option<(u32, u32, FrameSourceKind, u32)> = None;

    let render_fast_into = |preview: &mut PreviewEngine,
                            meta: Option<&VideoMetadata>,
                            opts: StitchOptions,
                            frame_idx: u32,
                            out_rgba: &mut Vec<u8>| {
        let (mode, kind) = match opts.inspect_mode {
            1 => (PreviewMode::SeamBlend, FrameSourceKind::SeamInspect),
            2 => (PreviewMode::DualFisheye, FrameSourceKind::DualFisheye),
            _ => (
                PreviewMode::Equirectangular,
                FrameSourceKind::Equirectangular,
            ),
        };
        let render_opts = PreviewRenderOptions {
            high_precision: opts.stitch_mode == 2,
            horizon_correct: opts.horizon_correct,
            stabilize: opts.stabilize,
            achromatization: opts.achromatization,
            pitch_deg: 0.0,
            fov_deg: 90.0,
            undistort_slave: false,
            undistort: true,
        };
        preview.set_stitch_mode(opts.stitch_mode);
        let (w, h) = preview.render_preview_rgba_into(
            meta,
            0.0,
            mode,
            frame_idx as usize,
            render_opts,
            out_rgba,
        );
        if let Some(error) = preview.take_render_error() {
            *last_error.lock().unwrap_or_else(|e| e.into_inner()) = error;
        }
        (w, h, kind)
    };

    loop {
        let active_stitched = opts.inspect_mode == 4 && stitched_stream.is_some();
        let cmd = if is_playing || active_stitched {
            rx.try_recv().ok()
        } else {
            rx.recv_timeout(Duration::from_millis(50)).ok()
        };

        if let Some(cmd) = cmd {
            match cmd {
                WorkerCommand::Shutdown => break,
                WorkerCommand::SetResourceRoot(r) => {
                    preview.set_resource_root(&r);
                    resource_root = r;
                }
                WorkerCommand::ClearSource => {
                    is_playing = false;
                    prefetched_meta = None;
                    session = None;
                    erp_session = None;
                    stitched_stream = None;
                    stitched_target = None;
                    current_path = None;
                    current_preview_path = None;
                    metadata = None;
                    preview.set_decoded_frame(None);
                    current_frame = 0;
                    current_video_frame = 0;
                    total_frames = 0;
                    frame_gen.store(0, Ordering::Release);
                    frame_published_ns.store(0, Ordering::Release);
                    {
                        let mut slot = frame_slot.lock().unwrap_or_else(|e| e.into_inner());
                        slot.generation = 0;
                        slot.frame_index = 0;
                        slot.published_ns = 0;
                        slot.width = 0;
                        slot.height = 0;
                        slot.rgba.clear();
                    }
                    *histogram.lock().unwrap_or_else(|e| e.into_inner()) =
                        HistogramSnapshot::default();
                    {
                        let mut st = state.lock().unwrap_or_else(|e| e.into_inner());
                        st.has_real_source = false;
                        st.is_playing = false;
                        st.is_loading = false;
                        st.frame_generation = 0;
                        st.frame_width = 0;
                        st.frame_height = 0;
                        st.frame_index = 0;
                        st.total_frames = 0;
                    }
                    notify.fire();
                }
                WorkerCommand::SetPlaying(p) => {
                    is_playing = p && current_path.is_some();
                    let now = Instant::now();
                    last_tick = now;
                    next_frame_at = now + frame_period;
                    frame_published_ns.store(epoch.elapsed().as_nanos() as u64, Ordering::Release);
                    state.lock().unwrap_or_else(|e| e.into_inner()).is_playing = is_playing;
                    notify.fire();
                }
                WorkerCommand::TogglePlay => {
                    is_playing = !is_playing && current_path.is_some();
                    let now = Instant::now();
                    last_tick = now;
                    next_frame_at = now + frame_period;
                    frame_published_ns.store(epoch.elapsed().as_nanos() as u64, Ordering::Release);
                    state.lock().unwrap_or_else(|e| e.into_inner()).is_playing = is_playing;
                    notify.fire();
                }
                WorkerCommand::LoadSource {
                    path,
                    preview_path,
                    metadata: meta,
                    total_frames: tf,
                    fps,
                } => {
                    is_playing = false;
                    prefetched_meta = None;
                    session = None;
                    erp_session = None;
                    stitched_stream = None;
                    stitched_target = None;
                    total_frames = tf.max(1);
                    let content_fps = fps.clamp(1.0, 240.0);
                    frame_period = Duration::from_secs_f32(1.0 / content_fps);
                    current_frame = 0;
                    current_video_frame = 0;
                    current_path = Some(path.clone());
                    current_preview_path = Some(preview_path.clone());
                    let is_single_erp = meta.product_schema == "erp_single"
                        || Demuxer::open(&preview_path.to_string_lossy()).is_err();
                    metadata = Some(*meta);
                    last_error.lock().unwrap_or_else(|e| e.into_inner()).clear();
                    {
                        let mut st = state.lock().unwrap_or_else(|e| e.into_inner());
                        st.is_playing = false;
                        st.is_loading = true;
                        st.has_real_source = true;
                        st.total_frames = total_frames;
                        st.content_fps = content_fps;
                        st.frame_index = 0;
                    }
                    notify.fire();

                    if is_single_erp {
                        let mut erp = SingleErpSession::new(preview_path);
                        let _ = erp.seek_to_interruptible(
                            0,
                            PREVIEW_WIDTH,
                            PREVIEW_HEIGHT,
                            &mut rgba_work,
                            || false,
                        );
                        erp_session = Some(erp);
                        publish_frame(
                            epoch,
                            &frame_slot,
                            &frame_gen,
                            &frame_published_ns,
                            &histogram,
                            &state,
                            notify,
                            PREVIEW_WIDTH,
                            PREVIEW_HEIGHT,
                            FrameSourceKind::Equirectangular,
                            &mut rgba_work,
                            0,
                            0,
                            false,
                        );
                    } else if opts.inspect_mode == 4 {
                        match StitchedViewportStream::open(&path, &resource_root, opts) {
                            Ok(stream) => {
                                stitched_stream = Some(stream);
                                stitched_target = Some(0);
                            }
                            Err(e) => {
                                *last_error.lock().unwrap_or_else(|e2| e2.into_inner()) = e;
                                state.lock().unwrap_or_else(|e2| e2.into_inner()).is_loading =
                                    false;
                                notify.fire();
                            }
                        }
                    } else {
                        let swap_eyes = metadata
                            .as_ref()
                            .is_some_and(|m| studio_eye_roles_swapped(&m.product_schema));
                        let mut sess = DecodeSession::new(preview_path, swap_eyes);
                        let first = sess.seek_to(0);
                        preview.set_decoded_frame(first);
                        session = Some(sess);
                        let (w, h, kind) = render_fast_into(
                            &mut preview,
                            metadata.as_ref(),
                            opts,
                            0,
                            &mut rgba_work,
                        );
                        publish_frame(
                            epoch,
                            &frame_slot,
                            &frame_gen,
                            &frame_published_ns,
                            &histogram,
                            &state,
                            notify,
                            w,
                            h,
                            kind,
                            &mut rgba_work,
                            0,
                            0,
                            false,
                        );
                    }
                }
                WorkerCommand::Seek(mut target) => {
                    while let Ok(next_cmd) = rx.try_recv() {
                        match next_cmd {
                            WorkerCommand::Seek(t) => target = t,
                            WorkerCommand::SetOptions(o) => opts = o,
                            WorkerCommand::SetPlaying(p) => is_playing = p,
                            WorkerCommand::Shutdown => return,
                            _ => break,
                        }
                    }
                    if current_path.is_none() {
                        continue;
                    }
                    prefetched_meta = None;
                    current_frame = target.min(total_frames.saturating_sub(1));
                    next_frame_at = Instant::now() + frame_period;

                    if let Some(erp) = erp_session.as_mut() {
                        let my_seek_gen = seek_gen.load(Ordering::Acquire);
                        let mut video_frame = current_frame;
                        if let Some(idx) = erp.seek_to_interruptible(
                            current_frame as usize,
                            PREVIEW_WIDTH,
                            PREVIEW_HEIGHT,
                            &mut rgba_work,
                            || seek_gen.load(Ordering::Relaxed) != my_seek_gen,
                        ) {
                            video_frame = (idx as u32).min(total_frames.saturating_sub(1));
                        }
                        current_video_frame = video_frame;
                        let was_interrupted = seek_gen.load(Ordering::Relaxed) != my_seek_gen;
                        let playhead_idx = if was_interrupted {
                            current_frame
                        } else {
                            video_frame
                        };
                        publish_frame(
                            epoch,
                            &frame_slot,
                            &frame_gen,
                            &frame_published_ns,
                            &histogram,
                            &state,
                            notify,
                            PREVIEW_WIDTH,
                            PREVIEW_HEIGHT,
                            FrameSourceKind::Equirectangular,
                            &mut rgba_work,
                            video_frame,
                            playhead_idx,
                            false,
                        );
                        last_tick = Instant::now();
                        next_frame_at = last_tick + frame_period;
                    } else if opts.inspect_mode == 4 {
                        state.lock().unwrap_or_else(|e| e.into_inner()).is_loading = true;
                        notify.fire();
                        if let Some(path) = &current_path {
                            let need_reopen = stitched_stream
                                .as_ref()
                                .is_none_or(|s| current_frame < s.next_frame);
                            if need_reopen {
                                stitched_stream = None;
                                match StitchedViewportStream::open(path, &resource_root, opts) {
                                    Ok(s) => stitched_stream = Some(s),
                                    Err(e) => {
                                        *last_error.lock().unwrap_or_else(|e2| e2.into_inner()) = e;
                                        state
                                            .lock()
                                            .unwrap_or_else(|e2| e2.into_inner())
                                            .is_loading = false;
                                        notify.fire();
                                    }
                                }
                            }
                            stitched_target = Some(current_frame);
                        }
                    } else {
                        let my_seek_gen = seek_gen.load(Ordering::Acquire);
                        let mut video_frame = current_frame;
                        if let Some(sess) = session.as_mut() {
                            if let Some(pair) = sess
                                .seek_to_interruptible(current_frame as usize, || {
                                    seek_gen.load(Ordering::Relaxed) != my_seek_gen
                                })
                            {
                                video_frame =
                                    (pair.frame_index as u32).min(total_frames.saturating_sub(1));
                                preview.set_decoded_frame(Some(pair));
                            }
                        }
                        current_video_frame = video_frame;
                        let was_interrupted = seek_gen.load(Ordering::Relaxed) != my_seek_gen;
                        let playhead_idx = if was_interrupted {
                            current_frame
                        } else {
                            video_frame
                        };
                        let (w, h, kind) = render_fast_into(
                            &mut preview,
                            metadata.as_ref(),
                            opts,
                            video_frame,
                            &mut rgba_work,
                        );
                        publish_frame(
                            epoch,
                            &frame_slot,
                            &frame_gen,
                            &frame_published_ns,
                            &histogram,
                            &state,
                            notify,
                            w,
                            h,
                            kind,
                            &mut rgba_work,
                            video_frame,
                            playhead_idx,
                            false,
                        );
                        last_tick = Instant::now();
                        next_frame_at = last_tick + frame_period;
                    }
                }
                WorkerCommand::SetOptions(new_opts) => {
                    let changed = opts != new_opts;
                    opts = new_opts;
                    if !changed || current_path.is_none() {
                        continue;
                    }
                    prefetched_meta = None;
                    last_error.lock().unwrap_or_else(|e| e.into_inner()).clear();
                    if let Some(erp) = erp_session.as_mut() {
                        let my_seek_gen = seek_gen.load(Ordering::Acquire);
                        let mut video_frame = current_frame;
                        if let Some(idx) = erp.seek_to_interruptible(
                            current_frame as usize,
                            PREVIEW_WIDTH,
                            PREVIEW_HEIGHT,
                            &mut rgba_work,
                            || seek_gen.load(Ordering::Relaxed) != my_seek_gen,
                        ) {
                            video_frame = (idx as u32).min(total_frames.saturating_sub(1));
                        }
                        current_video_frame = video_frame;
                        let was_interrupted = seek_gen.load(Ordering::Relaxed) != my_seek_gen;
                        let playhead_idx = if was_interrupted {
                            current_frame
                        } else {
                            video_frame
                        };
                        publish_frame(
                            epoch,
                            &frame_slot,
                            &frame_gen,
                            &frame_published_ns,
                            &histogram,
                            &state,
                            notify,
                            PREVIEW_WIDTH,
                            PREVIEW_HEIGHT,
                            FrameSourceKind::Equirectangular,
                            &mut rgba_work,
                            video_frame,
                            playhead_idx,
                            false,
                        );
                        last_tick = Instant::now();
                        next_frame_at = last_tick + frame_period;
                    } else if opts.inspect_mode == 4 {
                        stitched_stream = None;
                        state.lock().unwrap_or_else(|e| e.into_inner()).is_loading = true;
                        notify.fire();
                        if let Some(path) = &current_path {
                            match StitchedViewportStream::open(path, &resource_root, opts) {
                                Ok(s) => {
                                    stitched_stream = Some(s);
                                    stitched_target = Some(current_frame);
                                }
                                Err(e) => {
                                    *last_error.lock().unwrap_or_else(|e2| e2.into_inner()) = e;
                                    state.lock().unwrap_or_else(|e2| e2.into_inner()).is_loading =
                                        false;
                                    notify.fire();
                                }
                            }
                        }
                    } else {
                        stitched_stream = None;
                        stitched_target = None;
                        if session.is_none() {
                            if let Some(path) =
                                current_preview_path.as_ref().or(current_path.as_ref())
                            {
                                let swap_eyes = metadata.as_ref().is_some_and(|m| {
                                    studio_eye_roles_swapped(&m.product_schema)
                                });
                                let mut sess = DecodeSession::new(path.clone(), swap_eyes);
                                if let Some(pair) = sess.seek_to(current_frame as usize) {
                                    current_video_frame = (pair.frame_index as u32)
                                        .min(total_frames.saturating_sub(1));
                                    preview.set_decoded_frame(Some(pair));
                                }
                                session = Some(sess);
                            }
                        }
                        let (w, h, kind) = render_fast_into(
                            &mut preview,
                            metadata.as_ref(),
                            opts,
                            current_video_frame,
                            &mut rgba_work,
                        );
                        publish_frame(
                            epoch,
                            &frame_slot,
                            &frame_gen,
                            &frame_published_ns,
                            &histogram,
                            &state,
                            notify,
                            w,
                            h,
                            kind,
                            &mut rgba_work,
                            current_video_frame,
                            current_frame,
                            false,
                        );
                    }
                }
            }
            continue;
        }

        // 生产成片流拉帧（inspect_mode == 4）
        if opts.inspect_mode == 4 {
            if let Some(stream) = stitched_stream.as_mut() {
                let want_frame = stitched_target.is_some()
                    || (is_playing && last_tick.elapsed() >= frame_period);
                if want_frame {
                    match stream.frames.try_recv() {
                        Ok(Ok(mut pixels)) => {
                            let idx = stream.next_frame;
                            stream.next_frame += 1;
                            if stitched_target.is_some_and(|t| idx < t) {
                                continue;
                            }
                            stitched_target = None;
                            current_frame = idx;
                            current_video_frame = idx;
                            let dt = last_tick.elapsed().as_secs_f32().max(0.001);
                            last_tick = Instant::now();
                            state.lock().unwrap_or_else(|e| e.into_inner()).playback_fps = 1.0 / dt;
                            publish_frame(
                                epoch,
                                &frame_slot,
                                &frame_gen,
                                &frame_published_ns,
                                &histogram,
                                &state,
                                notify,
                                STITCHED_W as u32,
                                STITCHED_H as u32,
                                FrameSourceKind::Equirectangular,
                                &mut pixels,
                                idx,
                                idx,
                                false,
                            );
                        }
                        Ok(Err(e)) => {
                            *last_error.lock().unwrap_or_else(|e2| e2.into_inner()) =
                                format!("成片预览失败：{e}");
                            stitched_stream = None;
                            stitched_target = None;
                            is_playing = false;
                            let mut st = state.lock().unwrap_or_else(|e2| e2.into_inner());
                            st.is_playing = false;
                            st.is_loading = false;
                            notify.fire();
                        }
                        Err(TryRecvError::Empty) => {
                            thread::sleep(Duration::from_millis(4));
                        }
                        Err(TryRecvError::Disconnected) => {
                            let err = stream
                                .error
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .clone();
                            if !err.is_empty() {
                                *last_error.lock().unwrap_or_else(|e| e.into_inner()) = err;
                            }
                            stitched_stream = None;
                            stitched_target = None;
                            is_playing = false;
                            let mut st = state.lock().unwrap_or_else(|e| e.into_inner());
                            st.is_playing = false;
                            st.is_loading = false;
                            notify.fire();
                        }
                    }
                } else {
                    thread::sleep(Duration::from_millis(6));
                }
            }
            continue;
        }

        // 实时硬解流式播放（inspect_mode 0..=3）：
        // 先利用等待窗口提前完成下一帧硬解与全景重映射（预渲染流水线），
        // 再在精确节拍 `next_frame_at`（亚毫秒级精度）上屏发布，彻底消除 18~30ms 渲染耗时抖动跨 VSync 边界引发的 50ms/16ms 抽顿。
        if is_playing && current_path.is_some() {
            if prefetched_meta.is_none() {
                if let Some(erp) = erp_session.as_mut() {
                    let next_idx = erp
                        .next_rgba(PREVIEW_WIDTH, PREVIEW_HEIGHT, &mut rgba_prefetch)
                        .or_else(|| erp.next_rgba(PREVIEW_WIDTH, PREVIEW_HEIGHT, &mut rgba_prefetch));
                    if let Some(idx) = next_idx {
                        let clamped = (idx as u32).min(total_frames.saturating_sub(1));
                        prefetched_meta = Some((
                            PREVIEW_WIDTH,
                            PREVIEW_HEIGHT,
                            FrameSourceKind::Equirectangular,
                            clamped,
                        ));
                    }
                } else if let Some(sess) = session.as_mut() {
                    let pair = sess.next_frame_pair().or_else(|| sess.next_frame_pair());
                    if let Some(pair) = pair {
                        let idx = (pair.frame_index as u32).min(total_frames.saturating_sub(1));
                        preview.set_decoded_frame(Some(pair));
                        let (w, h, kind) = render_fast_into(
                            &mut preview,
                            metadata.as_ref(),
                            opts,
                            idx,
                            &mut rgba_prefetch,
                        );
                        prefetched_meta = Some((w, h, kind, idx));
                    }
                }
            }

            let now = Instant::now();
            if now < next_frame_at {
                let rem = next_frame_at - now;
                if rem > Duration::from_micros(1800) {
                    thread::sleep(
                        (rem - Duration::from_micros(1200)).min(Duration::from_millis(4)),
                    );
                    continue;
                }
                while Instant::now() < next_frame_at {
                    std::hint::spin_loop();
                }
            }

            let publish_now = Instant::now();
            let dt = last_tick.elapsed().as_secs_f32().max(0.001);
            last_tick = publish_now;
            next_frame_at =
                if publish_now.saturating_duration_since(next_frame_at) > frame_period * 2 {
                    publish_now + frame_period
                } else {
                    next_frame_at + frame_period
                };

            if let Some((w, h, kind, idx)) = prefetched_meta.take() {
                current_frame = idx;
                current_video_frame = idx;
                state.lock().unwrap_or_else(|e| e.into_inner()).playback_fps = 1.0 / dt;
                publish_frame(
                    epoch,
                    &frame_slot,
                    &frame_gen,
                    &frame_published_ns,
                    &histogram,
                    &state,
                    notify,
                    w,
                    h,
                    kind,
                    &mut rgba_prefetch,
                    idx,
                    idx,
                    false,
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn engine_starts_empty_without_demo_frames() {
        let engine = WorkbenchEngine::new(None, std::ptr::null_mut());
        let snap = engine.snapshot();
        assert!(!snap.has_real_source);
        assert_eq!(snap.frame_generation, 0);
        assert_eq!(snap.total_frames, 0);
        assert!(!snap.is_playing);
        assert!(engine.last_error().is_empty());
    }

    #[test]
    fn histogram_normalizes_peak_to_1000() {
        let mut rgba = vec![0u8; 64 * 4];
        for px in rgba.chunks_exact_mut(4) {
            px[0] = 252; // bin 63
            px[1] = 128; // bin 32
            px[2] = 0; // bin 0
            px[3] = 255;
        }
        let h = compute_histogram(&rgba);
        assert_eq!(h.r[63], 1000);
        assert_eq!(h.g[32], 1000);
        assert_eq!(h.b[0], 1000);
        assert_eq!(h.r[0], 0);
    }

    #[test]
    fn probe_missing_file_returns_error() {
        let err = WorkbenchEngine::probe_clip(Path::new("/nonexistent/missing.osv"), 160, 80)
            .expect_err("missing file should fail");
        assert!(!err.is_empty());
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    #[ignore = "需要通过 PANO_BENCH_OSV 提供双目 OSV"]
    fn smart_stitch_preview_with_real_osv() -> std::result::Result<(), Box<dyn std::error::Error>> {
        let path = PathBuf::from(std::env::var("PANO_BENCH_OSV")?);
        let metadata = read_video_metadata(&path)?;
        let mut decoder =
            DecodeSession::new(path, studio_eye_roles_swapped(&metadata.product_schema));
        let pair = decoder.seek_to(0).ok_or("未解出双目首帧")?;
        let mut preview = PreviewEngine::new(960, 480);
        preview.set_decoded_frame(Some(pair));
        preview.set_stitch_mode(3);
        let mut output = Vec::new();
        let mut uncompensated = Vec::new();
        for compensate in [false, true] {
            let options = PreviewRenderOptions {
                achromatization: compensate,
                ..Default::default()
            };
            preview.render_preview_rgba_into(
                Some(&metadata),
                0.0,
                PreviewMode::Equirectangular,
                0,
                options,
                &mut output,
            );
            assert_eq!(preview.take_render_error(), None);
            assert!(output.chunks_exact(4).any(|p| p[0] > 16));
            if compensate {
                assert!(output != uncompensated);
            } else {
                uncompensated.clone_from(&output);
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires local 8K30 OSV clip via PANO_BENCH_OSV"]
    fn real_osv_seek_and_2560_render_benchmark() {
        let Ok(osv_path) = std::env::var("PANO_BENCH_OSV") else {
            return;
        };
        let path = Path::new(&osv_path);
        if !path.exists() {
            return;
        }
        let Ok(metadata) = read_video_metadata(path) else {
            return;
        };
        let swap = studio_eye_roles_swapped(&metadata.product_schema);
        let mut sess = DecodeSession::new(path.to_path_buf(), swap);

        let t0 = Instant::now();
        let Some(p0) = sess.seek_to(0) else {
            panic!("failed to decode frame 0");
        };
        eprintln!(
            "[bench] seek(0) got frame={} in {:.2} ms",
            p0.frame_index,
            t0.elapsed().as_secs_f64() * 1000.0
        );
        assert_eq!(p0.frame_index, 0);

        for target in [1500usize, 3570, 450, 4200, 1505] {
            let ts = Instant::now();
            let Some(pair) = sess.seek_to(target) else {
                panic!("seek({target}) returned None");
            };
            let ms = ts.elapsed().as_secs_f64() * 1000.0;
            eprintln!(
                "[bench] exact seek({target}) -> got frame={} in {ms:.2} ms",
                pair.frame_index
            );
            assert_eq!(pair.frame_index, target);
        }

        // 模拟鼠标高速拖动（每帧立即中断，仅解目标前最近关键帧对）
        let mut drag_total_ms = 0.0;
        let drag_targets = [300usize, 900, 1800, 2700, 3600, 1200];
        for &target in &drag_targets {
            let ts = Instant::now();
            let Some(pair) = sess.seek_to_interruptible(target, || true) else {
                panic!("drag seek({target}) returned None");
            };
            let ms = ts.elapsed().as_secs_f64() * 1000.0;
            drag_total_ms += ms;
            eprintln!(
                "[bench] drag_scrub({target}) -> keyframe={} in {ms:.2} ms",
                pair.frame_index
            );
            assert!(pair.frame_index <= target);
        }
        eprintln!(
            "[bench] drag_scrub mean = {:.2} ms ({:.1} seeks/s)",
            drag_total_ms / drag_targets.len() as f64,
            1000.0 / (drag_total_ms / drag_targets.len() as f64)
        );

        // 实测 2560×1280 全链路连续播放帧耗时（含双目硬解 + 1920×1920 降采样 + EIS + 寄存器 CPST + 2560×1280 重映射）
        let mut pe = PreviewEngine::new(PREVIEW_WIDTH, PREVIEW_HEIGHT);
        let mut rgba = Vec::with_capacity((PREVIEW_WIDTH * PREVIEW_HEIGHT * 4) as usize);
        let _ = sess.seek_to(1500);
        // 预热前 3 帧（触发 Core ML ANE / Metal 管线稳态时钟与首帧 CPST）
        for _ in 0..3 {
            if let Some(warm) = sess.next_frame_pair() {
                let idx = warm.frame_index;
                pe.set_decoded_frame(Some(warm));
                let _ = pe.render_preview_rgba_into(
                    Some(&metadata),
                    0.0,
                    PreviewMode::Equirectangular,
                    idx,
                    PreviewRenderOptions::default(),
                    &mut rgba,
                );
            }
        }

        let n_frames = 30usize;
        let mut dec_ms = 0.0;
        let mut prep_ms = 0.0;
        let mut rend_ms = 0.0;
        for _ in 0..n_frames {
            let td = Instant::now();
            let Some(pair) = sess.next_frame_pair() else {
                break;
            };
            dec_ms += td.elapsed().as_secs_f64() * 1000.0;
            let idx = pair.frame_index;

            let tp = Instant::now();
            pe.set_decoded_frame(Some(pair));
            prep_ms += tp.elapsed().as_secs_f64() * 1000.0;

            let tr = Instant::now();
            let (w, h) = pe.render_preview_rgba_into(
                Some(&metadata),
                0.0,
                PreviewMode::Equirectangular,
                idx,
                PreviewRenderOptions::default(),
                &mut rgba,
            );
            rend_ms += tr.elapsed().as_secs_f64() * 1000.0;
            assert_eq!((w, h), (2560, 1280));
        }
        let total_mean = (dec_ms + prep_ms + rend_ms) / n_frames as f64;
        eprintln!(
            "[bench] 2560x1280 steady playback ({n_frames} frames): decode={:.2}ms + downsample={:.2}ms + stitch_cpst={:.2}ms = {:.2}ms/frame ({:.1} fps capacity)",
            dec_ms / n_frames as f64,
            prep_ms / n_frames as f64,
            rend_ms / n_frames as f64,
            total_mean,
            1000.0 / total_mean
        );
        assert!(
            total_mean < 30.0,
            "expected <30ms per 2560x1280 frame, got {total_mean:.2}ms"
        );

        // 验证三档真实拼接模式（传统光流 / AI 光流 / 高精度）以及透视 / 接缝 / 双鱼眼（原生 CVPixelBuffer 按需物化）均可正常出图
        if let Some(sample) = sess.seek_to(1500) {
            let idx = sample.frame_index;
            pe.set_decoded_frame(Some(sample));
            for mode_id in [0i32, 1, 2] {
                pe.set_stitch_mode(mode_id);
                let mut buf = Vec::new();
                let t = Instant::now();
                let (w, h) = pe.render_preview_rgba_into(
                    Some(&metadata),
                    0.0,
                    PreviewMode::Equirectangular,
                    idx,
                    PreviewRenderOptions {
                        high_precision: mode_id == 2,
                        ..PreviewRenderOptions::default()
                    },
                    &mut buf,
                );
                assert_eq!((w, h), (2560, 1280));
                let non_black = buf
                    .chunks_exact(4)
                    .filter(|p| p[0] > 8 || p[1] > 8 || p[2] > 8)
                    .count();
                assert!(
                    non_black > (2560 * 1280) / 2,
                    "stitch_mode={mode_id} rendered mostly black ({non_black})"
                );
                eprintln!(
                    "[bench] stitch_mode={mode_id} single frame: {:.2} ms (non_black={non_black})",
                    t.elapsed().as_secs_f64() * 1000.0
                );
            }
            pe.set_stitch_mode(2);
            for pmode in [
                PreviewMode::SeamBlend,
                PreviewMode::Perspective,
                PreviewMode::DualFisheye,
                PreviewMode::Undistort,
            ] {
                let mut buf = Vec::new();
                let (w, h) = pe.render_preview_rgba_into(
                    Some(&metadata),
                    15.0,
                    pmode,
                    idx,
                    PreviewRenderOptions {
                        pitch_deg: 5.0,
                        ..PreviewRenderOptions::default()
                    },
                    &mut buf,
                );
                assert_eq!((w, h), (2560, 1280));
                let non_black = buf
                    .chunks_exact(4)
                    .filter(|p| p[0] > 8 || p[1] > 8 || p[2] > 8)
                    .count();
                assert!(
                    non_black > (2560 * 1280) / 4,
                    "preview mode {pmode:?} rendered mostly black ({non_black})"
                );
            }
        }
    }

    #[test]
    fn front_lens_angles_point_directly_at_master_pole() {
        use pano_contracts::{ReframeCamera, sphere_direction_to_cylinder_uv};

        // 覆盖标准前向、侧向 90°、反向 180° 与大倾角等多种机身全局旋转矩阵。
        let cases: [[f32; 9]; 4] = [
            // Ry(-pi/2): 常规直立，前置主目朝 ERP 中心 yaw=0°
            [0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0],
            // 侧转 90°: 前置主目朝 yaw=+90°
            [0.0, 0.0, -1.0, 1.0, 0.0, 0.0, 0.0, -1.0, 0.0],
            // 反向 180°: 前置主目朝 yaw=±180°
            [0.0, 0.0, 1.0, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0],
            // 单位矩阵（无全局旋转）: 前置主目在天顶 pitch=+90°
            [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        ];
        for values in cases {
            let global = GlobalRotation3 { values };
            let (yaw_deg, pitch_deg, _) = front_lens_angles_from_global(&global);
            let cam = ReframeCamera {
                yaw_deg,
                pitch_deg,
                roll_deg: 0.0,
                ..ReframeCamera::default()
            };
            let m = cam
                .compose_reframe_matrix(&global)
                .expect("valid reframe matrix");
            let r = [m[2], m[5], m[8]]; // M_reframe * [0, 0, 1]
            let uv = sphere_direction_to_cylinder_uv(r).expect("valid cylinder uv");
            assert!(
                (uv[1] - 1.0).abs() < 1e-3,
                "expected master pole v_cyl=1.0, got {} (yaw={yaw_deg}, pitch={pitch_deg})",
                uv[1]
            );
        }
    }

    #[test]
    fn default_horizon_view_stays_level_for_tilted_and_flat_mounts() {
        // 60° 斜装与 90° 平放（主镜头朝天顶）均必须落到世界地平线（pitch = 0°）
        let t = 60.0_f32.to_radians();
        let (s, c) = t.sin_cos();
        let cases: [[f32; 9]; 3] = [
            // 标准直立
            [0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0],
            // 斜装 60°（大倾角）
            [c, 0.0, -s, 0.0, 1.0, 0.0, s, 0.0, c],
            // 90° 平放（主镜头直指天顶，yaw_reliable == false）
            [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        ];
        for values in cases {
            let (yaw, pitch) = default_horizon_view_from_global(&GlobalRotation3 { values });
            assert!(yaw.is_finite(), "expected finite yaw, got {yaw}");
            assert_eq!(pitch, 0.0, "default view must stay on world horizon");
        }
    }
}
