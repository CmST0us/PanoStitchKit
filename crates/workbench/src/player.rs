// SPDX-License-Identifier: LicenseRef-Proprietary

//! 全景素材拼接工作台实时播放调度引擎。
//!
//! 支持双目码流硬件流式解码、等距柱状全景多核实时重投影、360° 无缝视角平移、
//! 关键帧定位检索、循环播放与自适应帧率时钟同步。
//!
//! 播放以“PTS 对齐的解码帧对”驱动（而非固定 tick）：每 tick 解出一帧对，帧号取自
//! 帧对计数，按内容帧率节拍；seek 会重定位流式会话，使画面与帧号一致。

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use pano_camera_dji::VideoMetadata;

use crate::extractor::DecodedFramePair;
use crate::preview::{PreviewEngine, PreviewMode, PreviewRenderOptions};
use crate::ui::AppWindow;

#[cfg(target_vendor = "apple")]
use pano_container_osv::{DemuxedPacket, Demuxer};

#[cfg(target_vendor = "apple")]
use crate::extractor::DualEyeDecoder;

/// 播放器指令
#[derive(Debug)]
pub enum PlayerCommand {
    /// 开始播放
    #[allow(dead_code)]
    Play,
    /// 暂停播放
    #[allow(dead_code)]
    Pause,
    /// 切换播放 / 暂停
    Toggle,
    /// 跳转定位至指定帧
    Seek(usize),
    /// 更新视口偏航角 (Yaw, 角度制)
    SetYaw(f32),
    /// 切换视口检视模式
    SetMode(i32),
    /// 更新左边栏拼接管线选项
    SetOptions(PreviewRenderOptions),
    /// 装载新素材源
    LoadSource {
        path: PathBuf,
        metadata: VideoMetadata,
    },
    /// 清除素材源
    ClearSource,
    /// 退出播放线程
    Shutdown,
}

/// 播放控制器句柄
pub struct PlayerHandle {
    sender: Sender<PlayerCommand>,
    is_playing_flag: Arc<AtomicBool>,
    _thread: Option<JoinHandle<()>>,
}

impl PlayerHandle {
    /// 发送指令
    pub fn send(&self, cmd: PlayerCommand) {
        let _ = self.sender.send(cmd);
    }

    /// 获取当前是否处于播放中状态
    pub fn is_playing(&self) -> bool {
        self.is_playing_flag.load(Ordering::Relaxed)
    }

    /// 切换播放状态
    pub fn toggle(&self) {
        self.send(PlayerCommand::Toggle);
    }

    /// 定位到指定帧
    pub fn seek(&self, frame_idx: usize) {
        self.send(PlayerCommand::Seek(frame_idx));
    }

    /// 更新当前航向视角偏航角
    pub fn set_yaw(&self, yaw_deg: f32) {
        self.send(PlayerCommand::SetYaw(yaw_deg));
    }

    /// 更新当前检视模式
    pub fn set_mode(&self, mode_idx: i32) {
        self.send(PlayerCommand::SetMode(mode_idx));
    }

    /// 更新左边栏拼接管线选项
    pub fn set_options(&self, options: PreviewRenderOptions) {
        self.send(PlayerCommand::SetOptions(options));
    }

    /// 装载素材并就绪
    pub fn load_source(&self, path: PathBuf, metadata: VideoMetadata) {
        self.send(PlayerCommand::LoadSource { path, metadata });
    }

    /// 清空素材
    pub fn clear_source(&self) {
        self.send(PlayerCommand::ClearSource);
    }
}

impl Drop for PlayerHandle {
    fn drop(&mut self) {
        let _ = self.sender.send(PlayerCommand::Shutdown);
    }
}

/// 流式双目硬件解码会话 (macOS)。
///
/// 包装 [`DualEyeDecoder`]（PTS 对齐配对）+ 解复用器；`next_frame_pair` 每次产出一帧对，
/// EOF 自动循环重置；`seek_to` 重定位解码位置，使播放/seek 共用同一会话位置。
#[cfg(target_vendor = "apple")]
struct VideoPlaybackSession {
    path: PathBuf,
    demuxer: Option<Demuxer>,
    decoder: Option<DualEyeDecoder>,
}

#[cfg(target_vendor = "apple")]
impl VideoPlaybackSession {
    fn new(path: PathBuf) -> Self {
        let mut session = Self {
            path,
            demuxer: None,
            decoder: None,
        };
        session.reset();
        session
    }

    fn reset(&mut self) {
        self.demuxer = None;
        self.decoder = None;

        let path_str = self.path.to_string_lossy();
        let Ok(demuxer) = Demuxer::open(&path_str) else {
            return;
        };
        let info = demuxer.info();
        let Some(decoder) = DualEyeDecoder::new(&info.camera_streams[1], &info.camera_streams[0])
        else {
            return;
        };
        self.decoder = Some(decoder);
        self.demuxer = Some(demuxer);
    }

    /// 当前已产出的帧对数（= 下一帧对帧号）。
    fn pair_count(&self) -> usize {
        self.decoder.as_ref().map_or(0, DualEyeDecoder::pair_count)
    }

    /// 解出下一个 PTS 对齐双目帧对；EOF 自动循环重置并返回 `None`（下一 tick 从头推进）。
    fn next_frame_pair(&mut self) -> Option<DecodedFramePair> {
        loop {
            // 先尝试从已解码队列取配对。
            if let Some(decoder) = self.decoder.as_mut() {
                if let Some(pair) = decoder.next_pair() {
                    return Some(pair);
                }
            } else {
                return None;
            }

            // 读下一包喂入解码器。
            let read = self.demuxer.as_mut()?.read_packet();
            match read {
                Ok(Some(DemuxedPacket::Camera(cam_pkt))) => {
                    if let Some(decoder) = self.decoder.as_mut() {
                        decoder.push(&cam_pkt);
                    }
                }
                Ok(Some(_)) => { /* 非相机包（音频/数据），继续读 */ }
                _ => {
                    // EOF 或读取错误：循环重置，本 tick 不产帧。
                    self.reset();
                    return None;
                }
            }
        }
    }

    /// 重定位到第 `target` 帧并返回该帧对。
    ///
    /// 前进则从当前位置继续解码（增量，拖动友好）；后退则重置从头解码。解码到目标帧
    /// 为止（decode-and-discard），使会话位置与帧号一致——播放中 seek 不再被旧位置覆盖。
    fn seek_to(&mut self, target: usize) -> Option<DecodedFramePair> {
        if target < self.pair_count() {
            self.reset();
        }
        let mut last = None;
        while self.pair_count() <= target {
            match self.next_frame_pair() {
                Some(pair) => last = Some(pair),
                None => break, // EOF
            }
        }
        last
    }
}

/// 启动全景实时预览播放服务
pub fn start_playback_engine(
    app_weak: slint::Weak<AppWindow>,
    preview_engine: Arc<Mutex<PreviewEngine>>,
) -> PlayerHandle {
    let (tx, rx) = channel::<PlayerCommand>();
    let is_playing_flag = Arc::new(AtomicBool::new(false));
    let is_playing_clone = Arc::clone(&is_playing_flag);

    let thread = thread::Builder::new()
        .name("pano-playback-worker".into())
        .spawn(move || {
            run_playback_loop(app_weak, preview_engine, rx, is_playing_clone);
        })
        .ok();

    PlayerHandle {
        sender: tx,
        is_playing_flag,
        _thread: thread,
    }
}

/// 点亮/熄灭“正在解算全景检视帧”加载遮罩。
fn set_loading(app_weak: &slint::Weak<AppWindow>, loading: bool) {
    let app = app_weak.clone();
    let _ = slint::invoke_from_event_loop(move || {
        if let Some(ui) = app.upgrade() {
            ui.set_is_preview_loading(loading);
        }
    });
}

fn run_playback_loop(
    app_weak: slint::Weak<AppWindow>,
    preview_engine: Arc<Mutex<PreviewEngine>>,
    rx: Receiver<PlayerCommand>,
    is_playing_flag: Arc<AtomicBool>,
) {
    let mut is_playing = false;
    let mut current_frame: usize = 0;
    let mut max_frames: usize = 100;
    let mut yaw_deg: f32 = 0.0;
    let mut mode_idx: i32 = 3; // 默认全景播放器透视视角（与 UI preview_mode 默认一致）
    let mut options = PreviewRenderOptions::default();

    let mut current_path: Option<PathBuf> = None;
    let mut current_meta: Option<VideoMetadata> = None;

    #[cfg(target_vendor = "apple")]
    let mut session: Option<VideoPlaybackSession> = None;

    // 按内容帧率节拍（LoadSource 时由 sensor_frame_rate 更新）。
    let mut target_frame_duration = Duration::from_millis(33);
    let mut last_frame_time = Instant::now();
    let mut fps_accum: f32 = 30.0;

    loop {
        // 1. 处理传入指令：未播放时阻塞等待，播放时非阻塞检查。
        let timeout = if is_playing {
            Duration::from_millis(0)
        } else {
            Duration::from_millis(100)
        };

        let cmd = if is_playing {
            rx.try_recv().ok()
        } else {
            rx.recv_timeout(timeout).ok()
        };

        if let Some(cmd) = cmd {
            match cmd {
                PlayerCommand::Play => {
                    is_playing = true;
                    is_playing_flag.store(true, Ordering::Relaxed);
                    let app = app_weak.clone();
                    let _ = slint::invoke_from_event_loop(move || {
                        if let Some(ui) = app.upgrade() {
                            ui.set_is_playing(true);
                        }
                    });
                }
                PlayerCommand::Pause => {
                    is_playing = false;
                    is_playing_flag.store(false, Ordering::Relaxed);
                    let app = app_weak.clone();
                    let _ = slint::invoke_from_event_loop(move || {
                        if let Some(ui) = app.upgrade() {
                            ui.set_is_playing(false);
                        }
                    });
                }
                PlayerCommand::Toggle => {
                    is_playing = !is_playing;
                    is_playing_flag.store(is_playing, Ordering::Relaxed);
                    let app = app_weak.clone();
                    let playing = is_playing;
                    let _ = slint::invoke_from_event_loop(move || {
                        if let Some(ui) = app.upgrade() {
                            ui.set_is_playing(playing);
                        }
                    });
                }
                PlayerCommand::Seek(target) => {
                    current_frame = target.min(max_frames);
                    set_loading(&app_weak, true);
                    // 重定位流式会话到目标帧，使后续播放从该帧继续（画面与帧号一致）。
                    // 会话尚未建立时回退到提取器顺序解码。
                    #[cfg(target_vendor = "apple")]
                    {
                        let pair = if let Some(sess) = session.as_mut() {
                            sess.seek_to(current_frame)
                        } else if let Some(path) = &current_path {
                            crate::extractor::VideoFrameExtractor::extract_sample_frame(
                                path,
                                current_frame,
                            )
                            .ok()
                            .flatten()
                        } else {
                            None
                        };
                        if let Ok(mut engine) = preview_engine.lock() {
                            engine.set_decoded_frame(pair);
                        }
                    }
                    #[cfg(not(target_vendor = "apple"))]
                    if let Some(path) = &current_path {
                        let pair =
                            crate::extractor::VideoFrameExtractor::extract_sample_frame(
                                path,
                                current_frame,
                            )
                            .ok()
                            .flatten();
                        if let Ok(mut engine) = preview_engine.lock() {
                            engine.set_decoded_frame(pair);
                        }
                    }

                    render_and_push(
                        &app_weak,
                        &preview_engine,
                        current_meta.as_ref(),
                        yaw_deg,
                        mode_idx,
                        current_frame,
                        30.0,
                        options,
                    );
                }
                // 暂停时即时渲染由 UI 线程负责（on_request_render_preview /
                // on_update_pipeline_options），这里只更新状态，避免重复渲染与引擎锁争用。
                PlayerCommand::SetYaw(yaw) => {
                    yaw_deg = yaw;
                }
                PlayerCommand::SetMode(m) => {
                    mode_idx = m;
                }
                PlayerCommand::SetOptions(opt) => {
                    options = opt;
                }
                PlayerCommand::LoadSource { path, metadata } => {
                    // 帧号范围用真实视频帧数（每视频帧恰有一条 IMU 帧），而非元数据样本总数
                    // （djmd+xtmd 两轨合计，约 2x），否则时间轴上半区是死区。
                    max_frames = metadata.imu_frames.len().saturating_sub(1).max(1);
                    let fps = f64::from(metadata.clip.sensor_frame_rate.unwrap_or(29.97));
                    target_frame_duration = Duration::from_secs_f64(1.0 / fps.max(1.0));
                    current_frame = 0;
                    current_meta = Some(metadata);
                    set_loading(&app_weak, true);
                    #[cfg(target_vendor = "apple")]
                    {
                        let mut sess = VideoPlaybackSession::new(path.clone());
                        let first = sess.seek_to(0);
                        session = Some(sess);
                        if let Ok(mut engine) = preview_engine.lock() {
                            engine.set_decoded_frame(first);
                        }
                    }
                    #[cfg(not(target_vendor = "apple"))]
                    {
                        let first =
                            crate::extractor::VideoFrameExtractor::extract_sample_frame(&path, 0)
                                .ok()
                                .flatten();
                        if let Ok(mut engine) = preview_engine.lock() {
                            engine.set_decoded_frame(first);
                        }
                    }
                    current_path = Some(path);

                    render_and_push(
                        &app_weak,
                        &preview_engine,
                        current_meta.as_ref(),
                        yaw_deg,
                        mode_idx,
                        current_frame,
                        30.0,
                        options,
                    );
                }
                PlayerCommand::ClearSource => {
                    current_path = None;
                    current_meta = None;
                    max_frames = 100;
                    #[cfg(target_vendor = "apple")]
                    {
                        session = None;
                    }
                    if let Ok(mut engine) = preview_engine.lock() {
                        engine.set_decoded_frame(None);
                    }
                    render_and_push(
                        &app_weak,
                        &preview_engine,
                        None,
                        yaw_deg,
                        mode_idx,
                        0,
                        30.0,
                        options,
                    );
                }
                PlayerCommand::Shutdown => break,
            }
        }

        // 2. 播放推进：以解码帧对驱动，帧号取自帧对计数，按内容帧率节拍。
        if is_playing {
            let frame_start = Instant::now();

            #[cfg(target_vendor = "apple")]
            if let Some(sess) = session.as_mut() {
                if let Some(pair) = sess.next_frame_pair() {
                    current_frame = pair.frame_index;
                    if let Ok(mut engine) = preview_engine.lock() {
                        engine.set_decoded_frame(Some(pair));
                    }
                }
                // EOF 循环：next_frame_pair 返回 None 且已重置，下一 tick 从帧 0 推进。
            } else {
                current_frame = (current_frame + 1) % (max_frames + 1);
            }
            #[cfg(not(target_vendor = "apple"))]
            {
                current_frame += 1;
                if current_frame > max_frames {
                    current_frame = 0;
                }
            }

            // 测量实际瞬时 FPS。
            let elapsed_since_last = last_frame_time.elapsed().as_secs_f32();
            last_frame_time = Instant::now();
            let instant_fps = if elapsed_since_last > 0.001 {
                1.0 / elapsed_since_last
            } else {
                30.0
            };
            fps_accum = fps_accum * 0.9 + instant_fps.clamp(1.0, 120.0) * 0.1;

            render_and_push(
                &app_weak,
                &preview_engine,
                current_meta.as_ref(),
                yaw_deg,
                mode_idx,
                current_frame,
                fps_accum,
                options,
            );

            // 按内容帧率精准节拍。
            let compute_time = frame_start.elapsed();
            if let Some(sleep_dur) = target_frame_duration.checked_sub(compute_time) {
                thread::sleep(sleep_dur);
            }
        }
    }
}

fn render_and_push(
    app_weak: &slint::Weak<AppWindow>,
    preview_engine: &Arc<Mutex<PreviewEngine>>,
    metadata: Option<&VideoMetadata>,
    yaw_deg: f32,
    mode_idx: i32,
    frame_idx: usize,
    measured_fps: f32,
    options: PreviewRenderOptions,
) {
    let mode = PreviewMode::from_index(mode_idx);
    let mut guard = match preview_engine.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };

    let buffer = guard.render_preview_buffer(metadata, yaw_deg, mode, frame_idx, options);
    drop(guard);

    let app = app_weak.clone();
    let frame_i32 = frame_idx as i32;
    let fps_round = (measured_fps * 10.0).round() / 10.0;

    let _ = slint::invoke_from_event_loop(move || {
        if let Some(ui) = app.upgrade() {
            let img = slint::Image::from_rgb8(buffer);
            ui.set_preview_image(img);
            ui.set_preview_frame_index(frame_i32);
            ui.set_playback_fps(fps_round);
            // 帧已落地，熄灭加载遮罩。
            ui.set_is_preview_loading(false);
        }
    });
}