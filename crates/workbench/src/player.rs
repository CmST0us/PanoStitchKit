// SPDX-License-Identifier: LicenseRef-Proprietary

//! 全景素材拼接工作台实时播放调度引擎。
//!
//! 支持双目码流硬件流式解码、等距柱状全景多核实时重投影、360° 无缝视角平移、
//! 关键帧定位检索、循环播放与自适应帧率时钟同步。

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use pano_camera_dji::VideoMetadata;
use pano_contracts::P010Buffer;
use pano_core::MediaTime;

use crate::extractor::DecodedFramePair;
use crate::preview::{PreviewEngine, PreviewMode, PreviewRenderOptions};
use crate::ui::AppWindow;

#[cfg(target_vendor = "apple")]
use pano_container_osv::{Camera, DemuxedPacket, Demuxer};
#[cfg(target_vendor = "apple")]
use pano_provider_apple_video::{DecodedFrame, HevcDecoder, HevcDecoderConfig};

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
    #[allow(dead_code)]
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
    #[allow(dead_code)]
    pub fn clear_source(&self) {
        self.send(PlayerCommand::ClearSource);
    }
}

impl Drop for PlayerHandle {
    fn drop(&mut self) {
        let _ = self.sender.send(PlayerCommand::Shutdown);
    }
}

/// 流式双目硬件解码会话 (macOS)
#[cfg(target_vendor = "apple")]
struct VideoPlaybackSession {
    path: PathBuf,
    demuxer: Option<Demuxer>,
    master_decoder: Option<HevcDecoder>,
    slave_decoder: Option<HevcDecoder>,
    master_completed: Vec<DecodedFrame>,
    slave_completed: Vec<DecodedFrame>,
    latest_master: Option<Arc<P010Buffer>>,
    latest_slave: Option<Arc<P010Buffer>>,
    latest_pts: MediaTime,
}

#[cfg(target_vendor = "apple")]
impl VideoPlaybackSession {
    fn new(path: PathBuf) -> Self {
        let mut session = Self {
            path,
            demuxer: None,
            master_decoder: None,
            slave_decoder: None,
            master_completed: Vec::new(),
            slave_completed: Vec::new(),
            latest_master: None,
            latest_slave: None,
            latest_pts: MediaTime::default(),
        };
        session.reset();
        session
    }

    fn reset(&mut self) {
        self.demuxer = None;
        self.master_decoder = None;
        self.slave_decoder = None;
        self.latest_master = None;
        self.latest_slave = None;

        let path_str = self.path.to_string_lossy();
        let Ok(demuxer) = Demuxer::open(&path_str) else {
            return;
        };

        let streams = demuxer.info().camera_streams.clone();
        if streams.len() < 2 {
            return;
        }

        let slave_stream = &streams[0];
        let master_stream = &streams[1];

        let slave_config = HevcDecoderConfig {
            parameter_sets: slave_stream.parameter_sets.clone(),
            color: slave_stream.color,
            require_hardware: false,
            retain_native: false,
        };

        let master_config = HevcDecoderConfig {
            parameter_sets: master_stream.parameter_sets.clone(),
            color: master_stream.color,
            require_hardware: false,
            retain_native: false,
        };

        self.slave_decoder = HevcDecoder::create(&slave_config).ok();
        self.master_decoder = HevcDecoder::create(&master_config).ok();
        self.demuxer = Some(demuxer);
    }

    /// 读取并解出下一个双目帧对，到达文件末尾时自动循环重置
    fn next_frame_pair(&mut self) -> Option<DecodedFramePair> {
        let mut retry_count = 0;
        loop {
            let Some(demuxer) = self.demuxer.as_mut() else {
                return None;
            };

            let read_res = demuxer.read_packet();
            match read_res {
                Ok(Some(packet)) => {
                    if let DemuxedPacket::Camera(cam_pkt) = packet {
                        match cam_pkt.camera {
                            Camera::Camera00Master => {
                                if let Some(dec) = self.master_decoder.as_mut() {
                                    let _ = dec.decode(
                                        &cam_pkt.sample.data,
                                        cam_pkt.sample.presentation_time,
                                        cam_pkt.sample.decode_time,
                                        cam_pkt.sample.duration,
                                        &mut self.master_completed,
                                    );
                                    while let Some(f) = self.master_completed.pop() {
                                        if let Some(host) = f.host {
                                            self.latest_master = Some(host);
                                            self.latest_pts = f.presentation_time;
                                        }
                                    }
                                }
                            }
                            Camera::Camera01Slave => {
                                if let Some(dec) = self.slave_decoder.as_mut() {
                                    let _ = dec.decode(
                                        &cam_pkt.sample.data,
                                        cam_pkt.sample.presentation_time,
                                        cam_pkt.sample.decode_time,
                                        cam_pkt.sample.duration,
                                        &mut self.slave_completed,
                                    );
                                    while let Some(f) = self.slave_completed.pop() {
                                        if let Some(host) = f.host {
                                            self.latest_slave = Some(host);
                                        }
                                    }
                                }
                            }
                        }

                        if let (Some(m), Some(s)) =
                            (self.latest_master.as_ref(), self.latest_slave.as_ref())
                        {
                            return Some(DecodedFramePair {
                                master: Arc::clone(m),
                                slave: Arc::clone(s),
                                presentation_time: self.latest_pts,
                                frame_index: 0,
                            });
                        }
                    }
                }
                _ => {
                    // EOF 或读取错误，自动循环重置
                    retry_count += 1;
                    if retry_count > 1 {
                        return None;
                    }
                    self.reset();
                }
            }
        }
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
    let mut mode_idx: i32 = 0;
    let mut options = PreviewRenderOptions::default();

    let mut current_path: Option<PathBuf> = None;
    let mut current_meta: Option<VideoMetadata> = None;

    #[cfg(target_vendor = "apple")]
    let mut session: Option<VideoPlaybackSession> = None;

    let target_frame_duration = Duration::from_millis(33); // 约 30 FPS (33.3ms)
    let mut last_frame_time = Instant::now();
    let mut fps_accum: f32 = 30.0;

    loop {
        // 1. 处理传入指令
        // 当未播放时阻塞等待，正在播放时非阻塞检查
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
                    #[cfg(target_vendor = "apple")]
                    if let Some(path) = &current_path {
                        if let Ok(Some(pair)) =
                            crate::extractor::VideoFrameExtractor::extract_sample_frame(
                                path,
                                current_frame,
                            )
                        {
                            if let Ok(mut engine) = preview_engine.lock() {
                                engine.set_decoded_frame(Some(pair));
                            }
                        }
                    }

                    // 触发单帧刷新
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
                PlayerCommand::SetYaw(yaw) => {
                    yaw_deg = yaw;
                    if !is_playing {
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
                }
                PlayerCommand::SetMode(m) => {
                    mode_idx = m;
                    if !is_playing {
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
                }
                PlayerCommand::SetOptions(opt) => {
                    options = opt;
                    if !is_playing {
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
                }
                PlayerCommand::LoadSource { path, metadata } => {
                    max_frames = metadata.sample_count.saturating_sub(1).max(1);
                    current_frame = 0;
                    current_meta = Some(metadata);
                    #[cfg(target_vendor = "apple")]
                    {
                        if let Ok(Some(pair)) =
                            crate::extractor::VideoFrameExtractor::extract_sample_frame(&path, 0)
                        {
                            if let Ok(mut engine) = preview_engine.lock() {
                                engine.set_decoded_frame(Some(pair));
                            }
                        }
                        session = Some(VideoPlaybackSession::new(path.clone()));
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

        // 2. 如果正在播放，执行当前帧渲染推进
        if is_playing {
            let frame_start = Instant::now();

            // 若有真实解码会话，持续解码真实视频帧
            #[cfg(target_vendor = "apple")]
            if let Some(sess) = session.as_mut() {
                if let Some(pair) = sess.next_frame_pair() {
                    if let Ok(mut engine) = preview_engine.lock() {
                        engine.set_decoded_frame(Some(pair));
                    }
                }
            }

            // 推进帧序号 (到达结尾自动循环)
            current_frame += 1;
            if current_frame > max_frames {
                current_frame = 0;
                #[cfg(target_vendor = "apple")]
                if let Some(sess) = session.as_mut() {
                    sess.reset();
                }
            }

            // 测量实际瞬时 FPS
            let elapsed_since_last = last_frame_time.elapsed().as_secs_f32();
            last_frame_time = Instant::now();
            let instant_fps = if elapsed_since_last > 0.001 {
                1.0 / elapsed_since_last
            } else {
                30.0
            };
            fps_accum = fps_accum * 0.9 + instant_fps.clamp(1.0, 120.0) * 0.1;

            // 渲染并推送到 Slint UI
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

            // 精准时钟节拍控制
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
        }
    });
}
