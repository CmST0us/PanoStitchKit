// SPDX-License-Identifier: LicenseRef-Proprietary

//! 平台抽象层核心 trait 定义。
//!
//! 所有硬件加速路径（Metal / VideoToolbox / CoreML / CoreAudio / CUDA / Vulkan / D3D12 /
//! WASAPI / PipeWire）都必须且只能通过这些 trait 向 `cutit-engine` 暴露能力。

use std::path::Path;
use std::sync::Arc;

use crate::types::{
    DecodedFrame, ExportJobSpec, ExportProgress, MediaProbe, PalResult, PanoDetectedSubject,
    PanoHistogram, PanoKeyframe, PanoPlaybackSnapshot, PanoStitchConfig, PanoSubjectBox,
    PanoSubjectRequest, PanoSubjectState, PanoVelocityState, PanoViewportCamera,
    PlatformCapabilities, WaveformPeaks,
};

/// 引擎状态更新回调（平台无关，替代裸函数指针渗透至业务层）。
pub type PalNotifyCallback = Arc<dyn Fn() + Send + Sync>;

/// 标准平面视频硬件/通用流式解码会话。
pub trait StandardVideoSession: Send {
    /// 返回视频原生宽度。
    fn width(&self) -> u32;
    /// 返回视频原生高度。
    fn height(&self) -> u32;
    /// 返回帧率。
    fn fps(&self) -> f32;
    /// 返回总时长（秒）。
    fn duration_secs(&self) -> f64;
    /// 按时间点（秒）解码最近一帧 RGBA8（内置 LRU 帧缓存以加速往复拖动）。
    fn decode_at_secs(&mut self, time_secs: f64) -> PalResult<DecodedFrame>;
}

/// 标准平面媒体（MP4/MOV/图像/音频）探测、解码与波形提取后端。
pub trait StandardMediaBackend: Send + Sync {
    /// 探测任意媒体文件（支持 `.OSV` / `.MP4` / `.MOV` / `.PNG` / `.JPG` / `.WAV` / `.MP3` 等）。
    fn probe_media(&self, path: &Path, thumb_w: u32, thumb_h: u32) -> PalResult<MediaProbe>;
    /// 打开一个标准视频解码会话。
    fn open_video_session(&self, path: &Path) -> PalResult<Box<dyn StandardVideoSession>>;
    /// 解码一张静态图片为 RGBA8 帧。
    fn decode_image(&self, path: &Path) -> PalResult<DecodedFrame>;
    /// 提取音频峰值波形摘要（`bins` 推荐 `96..=256`）。
    fn extract_waveform(&self, path: &Path, bins: usize) -> PalResult<WaveformPeaks>;
    /// 解码音频为 48kHz 立体声交错 f32 PCM（供实时音频播放混音）。
    fn decode_audio_pcm_48k_stereo(&self, path: &Path) -> PalResult<Vec<f32>>;
}

/// 360° 全景硬件解码、实时拼接、视觉-IMU 移动跟随与 AI 主体跟踪后端。
#[allow(clippy::too_many_arguments)]
pub trait PanoBackend: Send + Sync {
    /// 校验并返回算法资源包根目录。
    fn resolve_resources(&self, configured: &str) -> Option<String>;
    /// 设置当前算法资源包根目录。
    fn set_resource_root(&self, root: String);
    /// 激活一个 360° OSV 素材进入硬件解码与实时预览流。
    fn activate_source(&self, path: &Path) -> PalResult<MediaProbe>;
    /// 清空当前活动的 360° 素材。
    fn clear_source(&self);
    /// 设置播放状态。
    fn set_playing(&self, playing: bool);
    /// 切换播放/暂停。
    fn toggle_play(&self);
    /// 精准跳转到指定帧号。
    fn seek_frame(&self, frame_index: u32);
    /// 更新拼接、防抖与检视模式。
    fn set_stitch_config(&self, cfg: PanoStitchConfig);
    /// 读取最新播放与帧代次快照。
    fn snapshot(&self) -> PanoPlaybackSnapshot;
    /// 读取最新 64-bin RGB 直方图。
    fn histogram(&self) -> PanoHistogram;
    /// 读取最近一次错误信息。
    fn last_error(&self) -> String;
    /// 若存在更新的帧代次，拷贝 RGBA8 并返回 `(generation, w, h, source_kind, frame_index)`。
    fn copy_frame_if_newer(
        &self,
        last_generation: u64,
        dst: &mut [u8],
    ) -> Option<(u64, u32, u32, u32, u32)>;

    /// 启动 360° 视觉-IMU 移动速度方向分析。
    fn start_velocity_analysis(&self);
    /// 查询速度分析状态。
    fn velocity_state(&self) -> PanoVelocityState;
    /// 按整数帧号评估移动跟随方向 `(yaw, pitch)`。
    fn eval_imu_track_frame(
        &self,
        frame_index: u32,
        smoothness: f32,
        follow_pitch: bool,
        reverse: bool,
    ) -> Option<(f32, f32)>;
    /// 按连续浮点帧位 C1 评估移动跟随方向 `(yaw, pitch)`。
    fn eval_imu_track_subframe(
        &self,
        frame_pos: f64,
        smoothness: f32,
        follow_pitch: bool,
        reverse: bool,
    ) -> Option<(f32, f32)>;
    /// 获取时间轴移动跟随预览曲线。
    fn imu_track_curve(
        &self,
        smoothness: f32,
        offset_yaw_deg: f32,
        reverse: bool,
        sample_count: usize,
    ) -> Vec<f32>;
    /// 烘焙移动跟随关键帧。
    fn bake_imu_keyframes(
        &self,
        smoothness: f32,
        follow_pitch: bool,
        reverse: bool,
        offset_yaw_deg: f32,
        offset_pitch_deg: f32,
        roll_deg: f32,
        fov_deg: f32,
        max_error_deg: f32,
        max_count: usize,
    ) -> Vec<PanoKeyframe>;
    /// 格式化移动跟随导出关键帧串。
    fn format_imu_export_keyframes(
        &self,
        smoothness: f32,
        follow_pitch: bool,
        reverse: bool,
        offset_yaw_deg: f32,
        offset_pitch_deg: f32,
        roll_deg: f32,
        fov_deg: f32,
    ) -> String;

    /// 当前设备是否具备硬件 AI 80 类检测 + Re-ID 加速能力。
    fn ai_tracking_available(&self) -> bool;
    /// 在当前预览视口上实时检测全部 80 类主体。
    fn detect_viewport_subjects(
        &self,
        cam: PanoViewportCamera,
        conf_thresh: f32,
    ) -> Vec<PanoDetectedSubject>;
    /// 启动后台双向 360° 球面主体跟踪。
    fn start_subject_tracking(&self, req: PanoSubjectRequest) -> bool;
    /// 停止进行中的主体跟踪（保留已完成轨迹段）。
    fn stop_subject_tracking(&self);
    /// 清除主体跟踪轨迹。
    fn clear_subject_track(&self);
    /// 查询主体跟踪状态。
    fn subject_track_state(&self) -> PanoSubjectState;
    /// 按连续浮点帧位评估主体跟随构图相机姿态 `(yaw, pitch, fov)`。
    fn eval_subject_track_subframe(
        &self,
        frame_pos: f64,
        smoothness: f32,
        framing_mode: u8,
        follow_pitch: bool,
        auto_zoom: bool,
        base_fov_deg: f32,
        aspect: f32,
        render_mode: i32,
    ) -> Option<(f32, f32, f32)>;
    /// 将当前帧跟踪主体重投影回视口屏幕矩形。
    fn project_subject_box(
        &self,
        frame_pos: f64,
        smoothness: f32,
        cam: PanoViewportCamera,
    ) -> Option<PanoSubjectBox>;
    /// 获取时间轴主体跟踪预览曲线。
    fn subject_track_curve(
        &self,
        smoothness: f32,
        offset_yaw_deg: f32,
        sample_count: usize,
    ) -> Vec<f32>;
    /// 烘焙主体跟踪关键帧。
    fn bake_subject_keyframes(
        &self,
        smoothness: f32,
        framing_mode: u8,
        follow_pitch: bool,
        auto_zoom: bool,
        offset_yaw_deg: f32,
        offset_pitch_deg: f32,
        roll_deg: f32,
        base_fov_deg: f32,
        aspect: f32,
        render_mode: i32,
        max_error_deg: f32,
        max_count: usize,
    ) -> Vec<PanoKeyframe>;
    /// 格式化主体跟踪导出关键帧串。
    fn format_subject_export_keyframes(
        &self,
        smoothness: f32,
        framing_mode: u8,
        follow_pitch: bool,
        auto_zoom: bool,
        offset_yaw_deg: f32,
        offset_pitch_deg: f32,
        roll_deg: f32,
        base_fov_deg: f32,
        aspect: f32,
        render_mode: i32,
    ) -> String;
}

/// 硬件音频实时输出后端（macOS CoreAudio / Windows WASAPI / Linux PipeWire）。
pub trait AudioOutputBackend: Send + Sync {
    /// 启动或恢复音频设备流（48kHz 立体声交错 f32）。
    fn start(&self) -> PalResult<()>;
    /// 暂停并清空待播缓冲。
    fn stop(&self);
    /// 写入交错立体声 48kHz f32 PCM 数据。
    fn push_stereo_f32(&self, interleaved: &[f32]);
    /// 设置全局输出增益 `0.0..=2.0`。
    fn set_volume(&self, gain: f32);
    /// 设备是否处于活跃输出状态。
    fn is_running(&self) -> bool;
}

/// 统一硬件导出后端（同时覆盖 360° 硬件直出与平面多轨硬件编码）。
pub trait ExportBackend: Send + Sync {
    /// 启动异步导出任务。
    fn start_export(&self, spec: ExportJobSpec, on_update: PalNotifyCallback) -> PalResult<()>;
    /// 取消当前导出任务。
    fn cancel_export(&self);
    /// 查询最新导出进度状态。
    fn export_progress(&self) -> ExportProgress;
}

/// 顶层平台运行时聚合工厂（上层 `cutit-engine` 持有的唯一平台抽象入口）。
pub trait PlatformRuntime: Send + Sync {
    /// 返回硬件能力清单。
    fn capabilities(&self) -> PlatformCapabilities;
    /// 获取标准平面媒体探测与解码后端。
    fn media(&self) -> &dyn StandardMediaBackend;
    /// 创建一个绑定唤醒回调的 360° 全景会话后端。
    fn create_pano_backend(&self, notify: PalNotifyCallback) -> Box<dyn PanoBackend>;
    /// 获取实时音频输出后端。
    fn audio(&self) -> &dyn AudioOutputBackend;
    /// 创建统一硬件导出后端。
    fn create_export_backend(&self) -> Box<dyn ExportBackend>;
}
