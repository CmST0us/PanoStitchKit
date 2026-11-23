// SPDX-License-Identifier: LicenseRef-Proprietary

//! 360° 全景硬件后端适配桥：将 `pano-workbench` 内部实现封装于 [`PanoBackend`] trait 之后，
//! 确保上层 `cutit-engine` 仅面对纯平台无关接口。

use std::ffi::c_void;
use std::path::Path;

use pano_workbench::coreml_track::coco_label_zh;
use pano_workbench::engine::{FrameSourceKind as WbSourceKind, StitchOptions, WorkbenchEngine};
use pano_workbench::export_task::resolve_resource_directory;
use pano_workbench::subject_track::{SubjectFramingMode, SubjectTrackRequest, ViewportCamera};

use crate::media_common::extract_waveform_ffmpeg;
use crate::traits::{PalNotifyCallback, PanoBackend};
use crate::types::{
    FrameSourceKind, MediaKind, MediaProbe, PalError, PalResult, PanoDetectedSubject,
    PanoHistogram, PanoKeyframe, PanoPlaybackSnapshot, PanoStitchConfig, PanoSubjectBox,
    PanoSubjectRequest, PanoSubjectState, PanoVelocityState, PanoViewportCamera, WaveformPeaks,
};

struct NotifyBox {
    cb: PalNotifyCallback,
}

extern "C" fn notify_trampoline(user_data: *mut c_void) {
    if user_data.is_null() {
        return;
    }
    // SAFETY: `user_data` 由 `Box::into_raw` 创建，并在 `WorkbenchPanoBackend::drop` 中于
    // `WorkbenchEngine` 停止后台线程后才释放，因此回调期间始终有效且不可变借用安全。
    let holder = unsafe { &*(user_data as *const NotifyBox) };
    (holder.cb)();
}

/// 基于 `pano-workbench` 的 360° 硬件后端实现（由平台运行时实例化）。
pub(crate) struct WorkbenchPanoBackend {
    engine: Option<WorkbenchEngine>,
    notify_raw: *mut NotifyBox,
}

// SAFETY: `WorkbenchEngine` 为 `Send + Sync`；`notify_raw` 指向只读 `Arc<dyn Fn() + Send + Sync>`，
// 仅在 `Drop` 中于 `WorkbenchEngine` 销毁并 join 后台线程后释放。
unsafe impl Send for WorkbenchPanoBackend {}
// SAFETY: 同上，多线程共享 `&WorkbenchPanoBackend` 仅通过内部锁安全访问。
unsafe impl Sync for WorkbenchPanoBackend {}

impl Drop for WorkbenchPanoBackend {
    fn drop(&mut self) {
        // 先销毁引擎以确保其后台线程退出、不再触发 trampoline，再释放 notify_raw。
        self.engine = None;
        if !self.notify_raw.is_null() {
            // SAFETY: `notify_raw` 源自 `Box::into_raw` 且此时无其他引用。
            drop(unsafe { Box::from_raw(self.notify_raw) });
            self.notify_raw = std::ptr::null_mut();
        }
    }
}

impl WorkbenchPanoBackend {
    #[must_use]
    pub(crate) fn new(notify: PalNotifyCallback) -> Self {
        let boxed = Box::new(NotifyBox { cb: notify });
        let raw = Box::into_raw(boxed);
        let engine = WorkbenchEngine::new(Some(notify_trampoline), raw.cast::<c_void>());
        Self {
            engine: Some(engine),
            notify_raw: raw,
        }
    }

    fn engine(&self) -> Option<&WorkbenchEngine> {
        self.engine.as_ref()
    }
}

fn to_wb_cam(cam: PanoViewportCamera) -> ViewportCamera {
    ViewportCamera {
        yaw_deg: cam.yaw_deg,
        pitch_deg: cam.pitch_deg,
        roll_deg: cam.roll_deg,
        fov_deg: cam.fov_deg,
        aspect: cam.aspect,
        render_mode: cam.render_mode,
    }
}

impl PanoBackend for WorkbenchPanoBackend {
    fn resolve_resources(&self, configured: &str) -> Option<String> {
        resolve_resource_directory(configured)
    }

    fn set_resource_root(&self, root: String) {
        if let Some(e) = self.engine() {
            e.set_resource_root(root);
        }
    }

    fn activate_source(&self, path: &Path) -> PalResult<MediaProbe> {
        let e = self
            .engine()
            .ok_or_else(|| PalError::Runtime("360° 引擎未初始化".to_string()))?;
        let probe = e.activate_source(path).map_err(PalError::Runtime)?;
        let file_size_bytes = std::fs::metadata(path).map_or(0, |m| m.len());
        let display_name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("360.OSV")
            .to_string();
        let waveform =
            extract_waveform_ffmpeg(path, 96).unwrap_or_else(|_| WaveformPeaks::default());
        let has_audio = !waveform.peaks.is_empty();
        Ok(MediaProbe {
            kind: MediaKind::Pano360Osv,
            path: path.to_path_buf(),
            display_name,
            product_name: probe.product_name,
            width: 3840,
            height: 3840,
            dimensions_text: probe.dimensions,
            color_space: probe.color_space,
            bit_depth: probe.bit_depth,
            total_frames: probe.total_frames,
            fps: probe.fps,
            duration_secs: probe.duration_secs,
            file_size_bytes,
            has_audio,
            is_pano_360: true,
            has_calibration: probe.has_calibration,
            has_imu_track: probe.has_imu_track,
            imu_samples: probe.imu_samples,
            default_yaw_deg: probe.default_yaw_deg,
            default_pitch_deg: probe.default_pitch_deg,
            imu_curve: probe.imu_curve,
            thumb_width: probe.thumb_width,
            thumb_height: probe.thumb_height,
            thumb_rgba: probe.thumb_rgba,
            waveform,
        })
    }

    fn clear_source(&self) {
        if let Some(e) = self.engine() {
            e.clear_source();
        }
    }

    fn set_playing(&self, playing: bool) {
        if let Some(e) = self.engine() {
            e.set_playing(playing);
        }
    }

    fn toggle_play(&self) {
        if let Some(e) = self.engine() {
            e.toggle_play();
        }
    }

    fn seek_frame(&self, frame_index: u32) {
        if let Some(e) = self.engine() {
            e.seek_frame(frame_index);
        }
    }

    fn set_stitch_config(&self, cfg: PanoStitchConfig) {
        if let Some(e) = self.engine() {
            e.set_stitch_options(StitchOptions {
                stitch_mode: cfg.stitch_mode,
                stabilize: cfg.stabilize,
                horizon_correct: cfg.horizon_correct,
                achromatization: cfg.achromatization,
                inspect_mode: cfg.inspect_mode,
            });
        }
    }

    fn snapshot(&self) -> PanoPlaybackSnapshot {
        let Some(e) = self.engine() else {
            return PanoPlaybackSnapshot::default();
        };
        let s = e.snapshot();
        let source_kind = match s.source_kind {
            x if x == WbSourceKind::SeamInspect as u32 => FrameSourceKind::SeamInspect,
            x if x == WbSourceKind::DualFisheye as u32 => FrameSourceKind::DualFisheye,
            _ => FrameSourceKind::Equirectangular,
        };
        PanoPlaybackSnapshot {
            frame_generation: s.frame_generation,
            frame_width: s.frame_width,
            frame_height: s.frame_height,
            source_kind,
            frame_index: s.frame_index,
            total_frames: s.total_frames,
            content_fps: s.content_fps,
            playback_fps: s.playback_fps,
            frame_age_secs: s.frame_age_secs,
            is_playing: s.is_playing,
            is_loading: s.is_loading,
            has_real_source: s.has_real_source,
        }
    }

    fn histogram(&self) -> PanoHistogram {
        let Some(e) = self.engine() else {
            return PanoHistogram::default();
        };
        let h = e.histogram();
        PanoHistogram {
            r: h.r,
            g: h.g,
            b: h.b,
        }
    }

    fn last_error(&self) -> String {
        self.engine()
            .map_or_else(String::new, WorkbenchEngine::last_error)
    }

    fn copy_frame_if_newer(
        &self,
        last_generation: u64,
        dst: &mut [u8],
    ) -> Option<(u64, u32, u32, u32, u32)> {
        self.engine()?.copy_frame_if_newer(last_generation, dst)
    }

    fn start_velocity_analysis(&self) {
        if let Some(e) = self.engine() {
            e.start_velocity_analysis();
        }
    }

    fn velocity_state(&self) -> PanoVelocityState {
        let Some(e) = self.engine() else {
            return PanoVelocityState::default();
        };
        let v = e.velocity_analysis_state();
        PanoVelocityState {
            status: v.status,
            progress: v.progress,
            revision: v.track_revision,
        }
    }

    fn eval_imu_track_frame(
        &self,
        frame_index: u32,
        smoothness: f32,
        follow_pitch: bool,
        reverse: bool,
    ) -> Option<(f32, f32)> {
        self.engine()?
            .eval_imu_track_at_frame(frame_index, smoothness, follow_pitch, reverse)
    }

    fn eval_imu_track_subframe(
        &self,
        frame_pos: f64,
        smoothness: f32,
        follow_pitch: bool,
        reverse: bool,
    ) -> Option<(f32, f32)> {
        self.engine()?
            .eval_imu_track_at_subframe(frame_pos, smoothness, follow_pitch, reverse)
    }

    fn imu_track_curve(
        &self,
        smoothness: f32,
        offset_yaw_deg: f32,
        reverse: bool,
        sample_count: usize,
    ) -> Vec<f32> {
        self.engine().map_or_else(Vec::new, |e| {
            e.imu_track_curve(smoothness, offset_yaw_deg, reverse, sample_count)
        })
    }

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
    ) -> Vec<PanoKeyframe> {
        self.engine().map_or_else(Vec::new, |e| {
            e.bake_imu_keyframes(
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
            .into_iter()
            .map(|k| PanoKeyframe {
                frame: k.frame,
                pos: k.pos,
                yaw_deg: k.yaw_deg,
                pitch_deg: k.pitch_deg,
                roll_deg: k.roll_deg,
                fov_deg: k.fov_deg,
            })
            .collect()
        })
    }

    fn format_imu_export_keyframes(
        &self,
        smoothness: f32,
        follow_pitch: bool,
        reverse: bool,
        offset_yaw_deg: f32,
        offset_pitch_deg: f32,
        roll_deg: f32,
        fov_deg: f32,
    ) -> String {
        self.engine().map_or_else(String::new, |e| {
            e.format_imu_export_keyframes(
                smoothness,
                follow_pitch,
                reverse,
                offset_yaw_deg,
                offset_pitch_deg,
                roll_deg,
                fov_deg,
            )
        })
    }

    fn ai_tracking_available(&self) -> bool {
        self.engine()
            .is_some_and(WorkbenchEngine::coreml_tracking_available)
    }

    fn detect_viewport_subjects(
        &self,
        cam: PanoViewportCamera,
        conf_thresh: f32,
    ) -> Vec<PanoDetectedSubject> {
        let Some(e) = self.engine() else {
            return Vec::new();
        };
        e.detect_viewport_subjects(to_wb_cam(cam), conf_thresh)
            .into_iter()
            .map(|d| PanoDetectedSubject {
                x: d.x,
                y: d.y,
                width: d.width,
                height: d.height,
                confidence: d.confidence,
                class_id: d.class_id,
                label: coco_label_zh(d.class_id).to_string(),
            })
            .collect()
    }

    fn start_subject_tracking(&self, req: PanoSubjectRequest) -> bool {
        let Some(e) = self.engine() else {
            return false;
        };
        e.start_subject_tracking(SubjectTrackRequest {
            anchor_frame: req.anchor_frame,
            start_frame: req.start_frame,
            end_frame: req.end_frame,
            box_u0: req.box_u0,
            box_v0: req.box_v0,
            box_u1: req.box_u1,
            box_v1: req.box_v1,
            camera: to_wb_cam(req.camera),
            target_class_id: req.target_class_id,
        })
    }

    fn stop_subject_tracking(&self) {
        if let Some(e) = self.engine() {
            e.stop_subject_tracking();
        }
    }

    fn clear_subject_track(&self) {
        if let Some(e) = self.engine() {
            e.clear_subject_track();
        }
    }

    fn subject_track_state(&self) -> PanoSubjectState {
        let Some(e) = self.engine() else {
            return PanoSubjectState::default();
        };
        let st = e.subject_track_state();
        let target_label = if (0..80).contains(&st.target_class_id) {
            coco_label_zh(st.target_class_id as u8).to_string()
        } else {
            String::new()
        };
        PanoSubjectState {
            status: st.status,
            used_ai_reid: st.used_coreml_reid,
            target_class_id: st.target_class_id,
            target_label,
            progress: st.progress,
            revision: st.revision,
            anchor_frame: st.anchor_frame,
            tracked_frames: st.tracked_frames,
            total_frames: st.total_frames,
            lock_ratio: st.lock_ratio,
        }
    }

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
    ) -> Option<(f32, f32, f32)> {
        self.engine()?.eval_subject_track_subframe(
            frame_pos,
            smoothness,
            SubjectFramingMode::from_u8(framing_mode),
            follow_pitch,
            auto_zoom,
            base_fov_deg,
            aspect,
            render_mode,
        )
    }

    fn project_subject_box(
        &self,
        frame_pos: f64,
        smoothness: f32,
        cam: PanoViewportCamera,
    ) -> Option<PanoSubjectBox> {
        let b = self
            .engine()?
            .project_subject_box(frame_pos, smoothness, to_wb_cam(cam))?;
        Some(PanoSubjectBox {
            visible: b.visible,
            x: b.x,
            y: b.y,
            width: b.width,
            height: b.height,
            confidence: b.confidence,
        })
    }

    fn subject_track_curve(
        &self,
        smoothness: f32,
        offset_yaw_deg: f32,
        sample_count: usize,
    ) -> Vec<f32> {
        self.engine().map_or_else(Vec::new, |e| {
            e.subject_track_curve(smoothness, offset_yaw_deg, sample_count)
        })
    }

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
    ) -> Vec<PanoKeyframe> {
        self.engine().map_or_else(Vec::new, |e| {
            e.bake_subject_keyframes(
                smoothness,
                SubjectFramingMode::from_u8(framing_mode),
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
            .into_iter()
            .map(|k| PanoKeyframe {
                frame: k.frame,
                pos: k.pos,
                yaw_deg: k.yaw_deg,
                pitch_deg: k.pitch_deg,
                roll_deg: k.roll_deg,
                fov_deg: k.fov_deg,
            })
            .collect()
        })
    }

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
    ) -> String {
        self.engine().map_or_else(String::new, |e| {
            e.format_subject_export_keyframes(
                smoothness,
                SubjectFramingMode::from_u8(framing_mode),
                follow_pitch,
                auto_zoom,
                offset_yaw_deg,
                offset_pitch_deg,
                roll_deg,
                base_fov_deg,
                aspect,
                render_mode,
            )
        })
    }
}
