// SPDX-License-Identifier: LicenseRef-Proprietary

//! CutIt 核心引擎协调器（100% 平台无关，全部硬件交互经由 `cutit-pal` trait 完成）。

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use cutit_pal::{
    DecodedFrame, ExportBackend, ExportJobSpec, ExportProgress, MediaKind, MediaProbe, PalResult,
    PanoBackend, PanoDetectedSubject, PanoHistogram, PanoKeyframe, PanoPlaybackSnapshot,
    PanoStitchConfig, PanoSubjectBox, PanoSubjectRequest, PanoSubjectState, PanoVelocityState,
    PanoViewportCamera, PlatformCapabilities, PlatformRuntime, StandardVideoSession, WaveformPeaks,
    create_platform_runtime,
};

enum CachedMediaSlot {
    Image(DecodedFrame),
    Video(Box<dyn StandardVideoSession>),
}

/// CutIt 核心引擎：聚合平台抽象运行时、360° 全景实时会话、多轨标准媒体缓存与统一硬件导出器。
pub struct CutitEngine {
    runtime: Box<dyn PlatformRuntime>,
    pano: Box<dyn PanoBackend>,
    exporter: Box<dyn ExportBackend>,
    notify: Arc<dyn Fn() + Send + Sync>,
    media_cache: Mutex<HashMap<PathBuf, CachedMediaSlot>>,
}

impl CutitEngine {
    /// 创建 CutIt 核心引擎并自动装配当前平台最优硬件后端。
    #[must_use]
    pub fn new(notify: Arc<dyn Fn() + Send + Sync>) -> Self {
        let runtime = create_platform_runtime();
        let pano = runtime.create_pano_backend(Arc::clone(&notify));
        let exporter = runtime.create_export_backend();
        Self {
            runtime,
            pano,
            exporter,
            notify,
            media_cache: Mutex::new(HashMap::new()),
        }
    }

    /// 获取当前平台硬件能力清单（如 `"Metal · VideoToolbox · ANE"`）。
    #[must_use]
    pub fn capabilities(&self) -> PlatformCapabilities {
        self.runtime.capabilities()
    }

    /// 探测任意媒体文件（360° OSV / 常规视频 / 图片 / 音频）的元数据、缩略图与波形。
    pub fn probe_media(&self, path: &Path, thumb_w: u32, thumb_h: u32) -> PalResult<MediaProbe> {
        self.runtime.media().probe_media(path, thumb_w, thumb_h)
    }

    /// 解码或从缓存读取指定标准平面视频/图像在 `time_secs` 处的 RGBA8 帧（供 GPU 多轨合成器上传）。
    pub fn decode_media_frame(&self, path: &Path, time_secs: f64) -> PalResult<DecodedFrame> {
        let key = path.to_path_buf();
        let mut cache = self
            .media_cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(slot) = cache.get_mut(&key) {
            return match slot {
                CachedMediaSlot::Image(f) => Ok(f.clone()),
                CachedMediaSlot::Video(sess) => sess.decode_at_secs(time_secs),
            };
        }
        // 避免持有锁进行磁盘探测与首帧解码
        drop(cache);

        let probe = self.runtime.media().probe_media(path, 0, 0)?;
        let (slot, frame) = if probe.kind == MediaKind::Image {
            let f = self.runtime.media().decode_image(path)?;
            (CachedMediaSlot::Image(f.clone()), f)
        } else {
            let mut sess = self.runtime.media().open_video_session(path)?;
            let f = sess.decode_at_secs(time_secs)?;
            (CachedMediaSlot::Video(sess), f)
        };

        let mut cache = self
            .media_cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if cache.len() >= 12 {
            if let Some(first) = cache.keys().next().cloned() {
                let _ = cache.remove(&first);
            }
        }
        let _ = cache.insert(key, slot);
        Ok(frame)
    }

    /// 提取音频峰值波形。
    pub fn extract_waveform(&self, path: &Path, bins: usize) -> PalResult<WaveformPeaks> {
        self.runtime.media().extract_waveform(path, bins)
    }

    /// 解析算法资源包目录。
    #[must_use]
    pub fn resolve_resources(&self, configured: &str) -> Option<String> {
        self.pano.resolve_resources(configured)
    }

    /// 设置算法资源包根目录。
    pub fn set_resource_root(&self, root: String) {
        self.pano.set_resource_root(root);
    }

    /// 激活一个 360° OSV 源进入硬件解码与实时拼接管线。
    pub fn activate_pano_source(&self, path: &Path) -> PalResult<MediaProbe> {
        self.pano.activate_source(path)
    }

    /// 清空当前 360° 实时源。
    pub fn clear_pano_source(&self) {
        self.pano.clear_source();
    }

    /// 设置 360° 播放状态。
    pub fn set_pano_playing(&self, playing: bool) {
        self.pano.set_playing(playing);
    }

    /// 切换 360° 播放/暂停。
    pub fn toggle_pano_play(&self) {
        self.pano.toggle_play();
    }

    /// 定位 360° 实时流至指定帧号。
    pub fn seek_pano_frame(&self, frame_index: u32) {
        self.pano.seek_frame(frame_index);
    }

    /// 更新 360° 拼接与防抖选项。
    pub fn set_pano_stitch_config(&self, cfg: PanoStitchConfig) {
        self.pano.set_stitch_config(cfg);
    }

    /// 读取 360° 播放状态快照。
    #[must_use]
    pub fn pano_snapshot(&self) -> PanoPlaybackSnapshot {
        self.pano.snapshot()
    }

    /// 读取实时 64-bin RGB 直方图。
    #[must_use]
    pub fn pano_histogram(&self) -> PanoHistogram {
        self.pano.histogram()
    }

    /// 读取最近一次引擎错误。
    #[must_use]
    pub fn pano_last_error(&self) -> String {
        self.pano.last_error()
    }

    /// 若存在更新的 360° 帧代次则拷贝 RGBA8。
    pub fn copy_pano_frame_if_newer(
        &self,
        last_generation: u64,
        dst: &mut [u8],
    ) -> Option<(u64, u32, u32, u32, u32)> {
        self.pano.copy_frame_if_newer(last_generation, dst)
    }

    /// 启动 360° 视觉-IMU 移动速度分析。
    pub fn start_velocity_analysis(&self) {
        self.pano.start_velocity_analysis();
    }

    /// 查询 360° 视觉-IMU 速度分析状态。
    #[must_use]
    pub fn velocity_state(&self) -> PanoVelocityState {
        self.pano.velocity_state()
    }

    /// 按整数帧评估移动跟随方向。
    #[must_use]
    pub fn eval_imu_track_frame(
        &self,
        frame_index: u32,
        smoothness: f32,
        follow_pitch: bool,
        reverse: bool,
    ) -> Option<(f32, f32)> {
        self.pano
            .eval_imu_track_frame(frame_index, smoothness, follow_pitch, reverse)
    }

    /// 按连续浮点帧位评估移动跟随方向（60Hz/120Hz VSync 亚帧）。
    #[must_use]
    pub fn eval_imu_track_subframe(
        &self,
        frame_pos: f64,
        smoothness: f32,
        follow_pitch: bool,
        reverse: bool,
    ) -> Option<(f32, f32)> {
        self.pano
            .eval_imu_track_subframe(frame_pos, smoothness, follow_pitch, reverse)
    }

    /// 获取移动跟随时间轴曲线样点。
    #[must_use]
    pub fn imu_track_curve(
        &self,
        smoothness: f32,
        offset_yaw_deg: f32,
        reverse: bool,
        sample_count: usize,
    ) -> Vec<f32> {
        self.pano
            .imu_track_curve(smoothness, offset_yaw_deg, reverse, sample_count)
    }

    /// 烘焙移动跟随关键帧。
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn bake_imu_keyframes(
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
    ) -> Vec<PanoKeyframe> {
        self.pano.bake_imu_keyframes(
            smoothness,
            follow_pitch,
            reverse,
            offset_yaw_deg,
            offset_pitch_deg,
            roll_deg,
            fov_deg,
            max_error_deg,
            max_count,
        )
    }

    /// 格式化移动跟随导出关键帧串。
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn format_imu_export_keyframes(
        &self,
        smoothness: f32,
        follow_pitch: bool,
        reverse: bool,
        offset_yaw_deg: f32,
        offset_pitch_deg: f32,
        roll_deg: f32,
        fov_deg: f32,
    ) -> String {
        self.pano.format_imu_export_keyframes(
            smoothness,
            follow_pitch,
            reverse,
            offset_yaw_deg,
            offset_pitch_deg,
            roll_deg,
            fov_deg,
        )
    }

    /// 查询硬件 AI 80 类主体检测 + Re-ID 是否就绪。
    #[must_use]
    pub fn ai_tracking_available(&self) -> bool {
        self.pano.ai_tracking_available()
    }

    /// 在当前 360° 视口上即时检测全部 80 类主体。
    #[must_use]
    pub fn detect_viewport_subjects(
        &self,
        cam: PanoViewportCamera,
        conf_thresh: f32,
    ) -> Vec<PanoDetectedSubject> {
        self.pano.detect_viewport_subjects(cam, conf_thresh)
    }

    /// 启动后台双向 360° 球面主体跟踪。
    #[must_use]
    pub fn start_subject_tracking(&self, req: PanoSubjectRequest) -> bool {
        self.pano.start_subject_tracking(req)
    }

    /// 停止进行中的主体跟踪。
    pub fn stop_subject_tracking(&self) {
        self.pano.stop_subject_tracking();
    }

    /// 清除主体跟踪轨迹。
    pub fn clear_subject_track(&self) {
        self.pano.clear_subject_track();
    }

    /// 查询主体跟踪状态。
    #[must_use]
    pub fn subject_track_state(&self) -> PanoSubjectState {
        self.pano.subject_track_state()
    }

    /// 按连续浮点帧位评估主体跟随构图相机姿态。
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn eval_subject_track_subframe(
        &self,
        frame_pos: f64,
        smoothness: f32,
        framing_mode: u8,
        follow_pitch: bool,
        auto_zoom: bool,
        base_fov_deg: f32,
        aspect: f32,
        render_mode: i32,
    ) -> Option<(f32, f32, f32)> {
        self.pano.eval_subject_track_subframe(
            frame_pos,
            smoothness,
            framing_mode,
            follow_pitch,
            auto_zoom,
            base_fov_deg,
            aspect,
            render_mode,
        )
    }

    /// 将当前帧跟踪主体重投影至视口屏幕矩形。
    #[must_use]
    pub fn project_subject_box(
        &self,
        frame_pos: f64,
        smoothness: f32,
        cam: PanoViewportCamera,
    ) -> Option<PanoSubjectBox> {
        self.pano.project_subject_box(frame_pos, smoothness, cam)
    }

    /// 获取主体跟踪时间轴曲线样点。
    #[must_use]
    pub fn subject_track_curve(
        &self,
        smoothness: f32,
        offset_yaw_deg: f32,
        sample_count: usize,
    ) -> Vec<f32> {
        self.pano
            .subject_track_curve(smoothness, offset_yaw_deg, sample_count)
    }

    /// 烘焙主体跟踪关键帧。
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn bake_subject_keyframes(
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
    ) -> Vec<PanoKeyframe> {
        self.pano.bake_subject_keyframes(
            smoothness,
            framing_mode,
            follow_pitch,
            auto_zoom,
            offset_yaw_deg,
            offset_pitch_deg,
            roll_deg,
            base_fov_deg,
            aspect,
            render_mode,
            max_error_deg,
            max_count,
        )
    }

    /// 格式化主体跟踪导出关键帧串。
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn format_subject_export_keyframes(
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
    ) -> String {
        self.pano.format_subject_export_keyframes(
            smoothness,
            framing_mode,
            follow_pitch,
            auto_zoom,
            offset_yaw_deg,
            offset_pitch_deg,
            roll_deg,
            base_fov_deg,
            aspect,
            render_mode,
        )
    }

    /// 启动硬件加速导出任务（360° 硬件直出或平面硬件编码）。
    pub fn start_export(&self, spec: ExportJobSpec) -> PalResult<()> {
        self.exporter.start_export(spec, Arc::clone(&self.notify))
    }

    /// 取消当前导出任务。
    pub fn cancel_export(&self) {
        self.exporter.cancel_export();
    }

    /// 查询最新导出进度。
    #[must_use]
    pub fn export_progress(&self) -> ExportProgress {
        self.exporter.export_progress()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn engine_boots_cleanly_through_pal_only() {
        let engine = CutitEngine::new(Arc::new(|| {}));
        let caps = engine.capabilities();
        assert_ne!(caps.summary_badge, "");
        assert!(!engine.pano_snapshot().has_real_source);
    }
}
