// SPDX-License-Identifier: LicenseRef-Proprietary

//! 基于 IMU 姿态与视觉 FOE 速度融合的移动方向时间取景轨迹提取、零相位平滑与关键帧化简。
//!
//! 坐标系约定与 `pano_contracts::ReframeCamera`、`crates/workbench/src/preview.rs` 及
//! `apps/workbench-qt/shaders/pano.frag` 严格一致：
//! - 轨迹严格按**真实视频帧号 `frame_index` 1:1 索引**（与 `preview.rs` / `pano-export` 对齐，
//!   消除容器时长与 IMU 帧数不等导致的相位漂移）；
//! - 双 `djmd` 元数据轨自动按首轨去重，避免两轨拼接导致总帧数翻倍与 2× 倍速漂移；
//! - 初始瞬时提供基于 DJI EIS 世界系的机身航向轨迹，并在后台由 `velocity_track` 的
//!   EIS 消旋 360° 球面 FOE 视觉速度估计无缝升级为真实 3D 平移速度方向。

use pano_assembly::{
    Oq101GeometrySources, make_oq101_geometry_sources, precompute_oq101_global_rotations,
};
use pano_camera_dji::{ImuFrame, TimedAttitude, VideoMetadata};
use pano_contracts::GlobalRotation3;
use pano_core::math::Quaternion;
use pano_recipe_studio1211::eis_rotation::{
    EisFineTuningParameters, build_eis_default_direction, compose_eis_and_horizontal_rotation,
};
use pano_recipe_studio1211::eis_runtime::{compose_studio_view_matrix, sample_oq101_eis_attitude};
use pano_recipe_studio1211::global_rotation::osmo360_global_rotation;
use pano_recipe_studio1211::oq101_configuration::Oq101Configuration;

/// 移动跟随轨迹的数据来源。
#[repr(u8)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum TrackSourceKind {
    /// 仅基于 IMU 姿态（加载初期或素材无显著平移时的诚实回退）。
    #[default]
    ImuAttitude = 0,
    /// 视觉 3D FOE 速度方向 + 刚性机位逐帧 IMU 融合（0° 偏角 + 30/60fps 转向响应）。
    VisualImuRigid = 1,
    /// 视觉 3D FOE 速度方向主导（自拍杆自由旋转手持，与手腕转动解耦）。
    VisualFoe = 2,
}

/// 取主元数据轨道的连续 IMU 帧切片，防止双 `djmd` 轨道同时含姿态时被拼接为 2× 长度。
///
/// `find_samples` 按轨道顺序读出所有样本（轨道 A 全部在前，轨道 B 在后），因此取首条轨道的
/// 连续前缀与 `preview.rs` / `pano-export` 按 `0..N` 帧号访问的索引逐帧 1:1 对齐。
#[must_use]
pub fn primary_imu_frames(metadata: &VideoMetadata) -> &[ImuFrame] {
    let frames = &metadata.imu_frames;
    let Some(first) = frames.first() else {
        return frames;
    };
    let primary_track = first.metadata_track;
    let len = frames
        .iter()
        .take_while(|f| f.metadata_track == primary_track)
        .count();
    &frames[..len]
}

/// 角度归一化到 `[-180, 180]`。
#[must_use]
pub fn wrap_angle_180(deg: f32) -> f32 {
    let mut a = (deg + 540.0).rem_euclid(360.0) - 180.0;
    if !a.is_finite() {
        a = 0.0;
    }
    a
}

/// 两个角度（度）之间的最短有符号角差，落在 `[-180, 180]`。
#[must_use]
pub fn shortest_delta_deg(from_deg: f32, to_deg: f32) -> f32 {
    let mut d = (to_deg - from_deg).rem_euclid(360.0);
    if d > 180.0 {
        d -= 360.0;
    }
    d
}

/// 由 DJI EIS 全局旋转矩阵反解前置主镜头（Master 光轴 `r_cyl = (0, 0, -1)`）在
/// 取景相机坐标系下的 `(yaw_deg, pitch_deg, yaw_reliable)`。
///
/// 推导：`r_cyl = M_global · B · d_cam = (0, 0, -1)`，其中 `B = CAMERA_TO_ERP_BASIS`，
/// 则 `d_cam = Bᵀ · M_globalᵀ · (0, 0, -1) = (-M[2,1], -M[2,2], M[2,0])`。
#[must_use]
pub fn front_lens_angles_from_global(rot: &GlobalRotation3) -> (f32, f32, bool) {
    let m = rot.values;
    let dx = -m[7];
    let dy = -m[8];
    let dz = m[6];
    let horiz = dx.hypot(dz);
    let yaw_reliable = horiz > 1e-3;
    let yaw_deg = if horiz > 1e-5 {
        dx.atan2(dz).to_degrees()
    } else {
        0.0
    };
    let pitch_deg = (-dy).clamp(-1.0, 1.0).asin().to_degrees();
    (yaw_deg, pitch_deg, yaw_reliable)
}

/// 由 DJI EIS 全局旋转矩阵反解机身前进方向（与 Master 相对 180°，即 `r_cyl = (0, 0, +1)`）
/// 在取景相机坐标系下的 `(yaw_deg, pitch_deg, yaw_reliable)`。
///
/// 推导：`d_cam = Bᵀ · M_globalᵀ · (0, 0, +1) = (+M[2,1], +M[2,2], -M[2,0])`。
/// 相比 `front_lens_angles_from_global` 在 3D 空间内严格反向 180°（偏航差 180° 且俯仰取反）。
#[must_use]
pub fn movement_heading_from_global(rot: &GlobalRotation3) -> (f32, f32, bool) {
    let m = rot.values;
    let dx = m[7];
    let dy = m[8];
    let dz = -m[6];
    let horiz = dx.hypot(dz);
    let yaw_reliable = horiz > 1e-3;
    let yaw_deg = if horiz > 1e-5 {
        dx.atan2(dz).to_degrees()
    } else {
        0.0
    };
    let pitch_deg = (-dy).clamp(-1.0, 1.0).asin().to_degrees();
    (yaw_deg, pitch_deg, yaw_reliable)
}

/// 原始未平滑的逐帧移动方向轨迹（偏航已做跨 `±180°` 连续展开，下标与视频帧号 1:1 对齐）。
#[derive(Debug, Clone)]
pub struct ImuHeadingTrack {
    raw_yaw_unwrapped: Vec<f32>,
    raw_pitch_deg: Vec<f32>,
    fps: f32,
    total_frames: u32,
    source: TrackSourceKind,
}

/// 经零相位滤波后的移动方向轨迹。
#[derive(Debug, Clone)]
pub struct SmoothedImuTrack {
    yaw_unwrapped: Vec<f32>,
    pitch_deg: Vec<f32>,
    total_frames: u32,
    source: TrackSourceKind,
}

/// 化简后的单条取景关键帧。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImuKeyframePoint {
    pub frame: u32,
    pub pos: f64,
    pub yaw_deg: f32,
    pub pitch_deg: f32,
    pub roll_deg: f32,
    pub fov_deg: f32,
}

impl ImuHeadingTrack {
    /// 直接从已知的原始 `(yaw, pitch, yaw_reliable)` 序列构建轨迹（供测试与内部复用）。
    #[must_use]
    pub fn from_raw_angles(
        samples: &[(f32, f32, bool)],
        total_frames: u32,
        fps: f32,
    ) -> Option<Self> {
        if samples.len() < 2 {
            return None;
        }
        let mut raw_yaw_unwrapped = Vec::with_capacity(samples.len());
        let mut raw_pitch_deg = Vec::with_capacity(samples.len());

        let first_valid_yaw = samples
            .iter()
            .find(|s| s.2 && s.0.is_finite())
            .map_or(0.0, |s| wrap_angle_180(s.0));
        let mut last_raw_yaw = first_valid_yaw;
        let mut acc_yaw = first_valid_yaw;

        for &(yaw, pitch, reliable) in samples {
            if reliable && yaw.is_finite() {
                let wrapped = wrap_angle_180(yaw);
                acc_yaw += shortest_delta_deg(last_raw_yaw, wrapped);
                last_raw_yaw = wrapped;
            }
            raw_yaw_unwrapped.push(acc_yaw);
            raw_pitch_deg.push(if pitch.is_finite() {
                pitch.clamp(-90.0, 90.0)
            } else {
                0.0
            });
        }

        Some(Self {
            raw_yaw_unwrapped,
            raw_pitch_deg,
            fps: fps.clamp(1.0, 240.0),
            total_frames: total_frames.max(samples.len() as u32).max(2),
            source: TrackSourceKind::ImuAttitude,
        })
    }

    /// 从已展开的连续偏航与俯仰序列直接构造（供视觉-IMU 速度融合升级使用）。
    #[must_use]
    pub fn from_unwrapped(
        raw_yaw_unwrapped: Vec<f32>,
        raw_pitch_deg: Vec<f32>,
        total_frames: u32,
        fps: f32,
        source: TrackSourceKind,
    ) -> Self {
        let len = raw_yaw_unwrapped.len().min(raw_pitch_deg.len());
        Self {
            raw_yaw_unwrapped: raw_yaw_unwrapped[..len].to_vec(),
            raw_pitch_deg: raw_pitch_deg[..len].to_vec(),
            fps: fps.clamp(1.0, 240.0),
            total_frames: total_frames.max(len as u32).max(2),
            source,
        }
    }

    /// 从真实 DJI `VideoMetadata` 提取逐帧 IMU 机身航向轨迹（作为初始瞬时轨与无平移回退轨）。
    ///
    /// 优先走与 `pano-export` / `preview.rs` 完全一致的 OQ101/OQ102 EIS 全局旋转链；
    /// 对双 `djmd` 轨自动按主轨去重，避免帧号错位与 2× 漂移。
    #[must_use]
    pub fn extract(metadata: &VideoMetadata, total_frames: u32, fps: f32) -> Option<Self> {
        let primary = primary_imu_frames(metadata);
        if primary.len() < 2 {
            return None;
        }

        let config = Oq101Configuration {
            input_width: 3840,
            input_height: 3840,
            mesh_width: 64,
            mesh_height: 64,
            ..Oq101Configuration::default()
        };

        if let Ok(sources) = make_oq101_geometry_sources(metadata, &config) {
            let identity = GlobalRotation3::default();
            if let Ok(rotations) =
                precompute_oq101_global_rotations(metadata, &sources, primary.len(), &identity)
            {
                let angles: Vec<(f32, f32, bool)> =
                    rotations.iter().map(movement_heading_from_global).collect();
                if let Some(track) = Self::from_raw_angles(&angles, total_frames, fps) {
                    return Some(track);
                }
            }
            // 单帧曝光/姿态残缺时的逐帧容错提取，保持与 EIS 相同坐标系。
            if let Some(track) = extract_eis_resilient(primary, &sources, total_frames, fps) {
                return Some(track);
            }
        }

        // 无出厂标定时的重力水平对齐 IMU 四元数回退路径（不再泄漏首帧倾斜角）。
        extract_quaternion_fallback(primary, total_frames, fps)
    }

    /// 首帧默认视角 `(default_yaw_deg, default_pitch_deg)`。
    #[must_use]
    pub fn default_view(&self) -> (f32, f32) {
        (wrap_angle_180(self.raw_yaw_unwrapped[0]), 0.0)
    }

    /// 原始连续展开偏航数组（逐帧）。
    #[must_use]
    pub fn raw_yaw_unwrapped(&self) -> &[f32] {
        &self.raw_yaw_unwrapped
    }

    /// 原始俯仰数组（逐帧，度）。
    #[must_use]
    pub fn raw_pitch_deg(&self) -> &[f32] {
        &self.raw_pitch_deg
    }

    /// 轨迹来源类型。
    #[must_use]
    pub fn source(&self) -> TrackSourceKind {
        self.source
    }

    /// 帧率。
    #[must_use]
    pub fn fps(&self) -> f32 {
        self.fps
    }

    /// 关联视频总帧数。
    #[must_use]
    pub fn total_frames(&self) -> u32 {
        self.total_frames
    }

    /// 原始采样帧数。
    #[must_use]
    pub fn len(&self) -> usize {
        self.raw_yaw_unwrapped.len()
    }

    /// 是否为空。
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.raw_yaw_unwrapped.is_empty()
    }

    /// 按 `smoothness`（`0..=100`）执行零相位双向低通滤波，滤除脚步/手部高频抖动且无转向滞后。
    #[must_use]
    pub fn smoothed(&self, smoothness: f32) -> SmoothedImuTrack {
        let yaw_unwrapped = smooth_zero_phase(&self.raw_yaw_unwrapped, self.fps, smoothness);
        let pitch_deg = smooth_zero_phase(&self.raw_pitch_deg, self.fps, smoothness)
            .into_iter()
            .map(|p| p.clamp(-90.0, 90.0))
            .collect();
        SmoothedImuTrack {
            yaw_unwrapped,
            pitch_deg,
            total_frames: self.total_frames,
            source: self.source,
        }
    }
}

/// 连续展开序列上的 C1 Catmull-Rom 三次样条采样（整数帧处严格等于原样点，跨帧角速度连续无折角）。
#[inline]
fn sample_catmull_rom(arr: &[f32], frame_pos: f64) -> f32 {
    let n = arr.len();
    if n == 0 {
        return 0.0;
    }
    if n == 1 {
        return arr[0];
    }
    let f = frame_pos.clamp(0.0, (n - 1) as f64);
    let i1 = (f.floor() as usize).min(n - 1);
    let t = (f - i1 as f64) as f32;
    if t <= 1e-6 || i1 + 1 >= n {
        return arr[i1];
    }
    let p0 = f64::from(arr[i1.saturating_sub(1)]);
    let p1 = f64::from(arr[i1]);
    let p2 = f64::from(arr[(i1 + 1).min(n - 1)]);
    let p3 = f64::from(arr[(i1 + 2).min(n - 1)]);
    let tf = f64::from(t);
    let t2 = tf * tf;
    let t3 = t2 * tf;
    let val = 0.5
        * ((2.0 * p1)
            + (-p0 + p2) * tf
            + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
            + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3);
    val as f32
}

impl SmoothedImuTrack {
    /// 轨迹来源类型。
    #[must_use]
    pub fn source(&self) -> TrackSourceKind {
        self.source
    }

    /// 按**真实整数帧号 `frame_index`** O(1) 采样基础 `(yaw_deg, pitch_deg)`，
    /// 与 `preview.rs` 和 `pano-export` 逐帧 1:1 锁定（零归一化时间轴相位漂移）。
    ///
    /// 关闭 `follow_pitch` 时基线俯仰严格锁定水平 `0.0°`（不再卡在首帧倾斜角）；
    /// `reverse = true` 时在 3D 方向上翻转 180°（偏航 `+180°`、俯仰取反）。
    #[must_use]
    pub fn sample_at_frame(
        &self,
        frame_index: u32,
        follow_pitch: bool,
        reverse: bool,
    ) -> (f32, f32) {
        let n = self.yaw_unwrapped.len();
        if n == 0 {
            return (0.0, 0.0);
        }
        let idx = (frame_index as usize).min(n - 1);
        let raw_yaw = self.yaw_unwrapped[idx];
        let raw_pitch = if follow_pitch {
            self.pitch_deg[idx]
        } else {
            0.0
        };
        if reverse {
            (wrap_angle_180(raw_yaw + 180.0), -raw_pitch)
        } else {
            (wrap_angle_180(raw_yaw), raw_pitch)
        }
    }

    /// 按**连续浮点帧坐标 `frame_pos`** C1 平滑采样 `(yaw_deg, pitch_deg)`，
    /// 供 60Hz/120Hz GPU 视口在相邻 30fps 视频帧之间做原生 VSync 丝滑相机旋转插值。
    #[must_use]
    pub fn sample_at_subframe(
        &self,
        frame_pos: f64,
        follow_pitch: bool,
        reverse: bool,
    ) -> (f32, f32) {
        let n = self.yaw_unwrapped.len();
        if n == 0 {
            return (0.0, 0.0);
        }
        let raw_yaw = sample_catmull_rom(&self.yaw_unwrapped, frame_pos);
        let raw_pitch = if follow_pitch {
            sample_catmull_rom(&self.pitch_deg, frame_pos).clamp(-90.0, 90.0)
        } else {
            0.0
        };
        if reverse {
            (wrap_angle_180(raw_yaw + 180.0), -raw_pitch)
        } else {
            (wrap_angle_180(raw_yaw), raw_pitch)
        }
    }

    /// 按归一化时间轴位置 `pos ∈ [0, 1]` 采样（基于 `total_frames` 映射回连续帧坐标并 C1 插值）。
    #[must_use]
    pub fn sample_at_normalized(&self, pos: f64, follow_pitch: bool, reverse: bool) -> (f32, f32) {
        let n = self.yaw_unwrapped.len();
        if n == 0 {
            return (0.0, 0.0);
        }
        let last_video = self.total_frames.saturating_sub(1).max(1) as f64;
        let f = (pos.clamp(0.0, 1.0) * last_video).min((n - 1) as f64);
        self.sample_at_subframe(f, follow_pitch, reverse)
    }

    /// 生成供时间轴 GPU 曲线渲染用的归一化纵向坐标（`[0.14, 0.86]`，连续无跨 `±180°` 跳变）。
    #[must_use]
    pub fn preview_curve(&self, sample_count: usize, offset_yaw: f32, reverse: bool) -> Vec<f32> {
        let n = self.yaw_unwrapped.len();
        if n == 0 || sample_count == 0 {
            return Vec::new();
        }
        let rev_shift = if reverse { 180.0 } else { 0.0 };
        let mut min_y = f32::INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for &y in &self.yaw_unwrapped {
            let v = y + rev_shift + offset_yaw;
            min_y = min_y.min(v);
            max_y = max_y.max(v);
        }
        let mid = 0.5 * (min_y + max_y);
        let half_span = (0.5 * (max_y - min_y)).max(45.0);
        let last_video = self.total_frames.saturating_sub(1).max(1) as f64;

        let mut out = Vec::with_capacity(sample_count);
        for k in 0..sample_count {
            let pos = if sample_count <= 1 {
                0.0
            } else {
                k as f64 / (sample_count - 1) as f64
            };
            let f = (pos * last_video).min((n - 1) as f64);
            let i0 = (f.floor() as usize).min(n - 1);
            let i1 = (i0 + 1).min(n - 1);
            let t = (f - i0 as f64) as f32;
            let y = self.yaw_unwrapped[i0]
                + (self.yaw_unwrapped[i1] - self.yaw_unwrapped[i0]) * t
                + rev_shift
                + offset_yaw;
            let ny = (0.50 - ((y - mid) / half_span) * 0.34).clamp(0.14, 0.86);
            out.push(ny);
        }
        out
    }

    /// 使用与 `ReframeInterpolation::Smooth` 对齐的余弦误差度量做自适应 Ramer-Douglas-Peucker 化简。
    ///
    /// 保证：
    /// - 关键帧号严格等于原始轨迹真实帧号 `idx`（与 `precompute_oq101_global_rotations[frame]` 1:1 对齐）；
    /// - 任意相邻两关键帧偏航跨度 `<= 120°`，杜绝 `lerp_angle_deg` 反向绕行；
    /// - 关键帧数不超过 `max_keyframes`（超限时自动放宽角误差容忍度）。
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn simplify_keyframes(
        &self,
        follow_pitch: bool,
        reverse: bool,
        offset_yaw: f32,
        offset_pitch: f32,
        roll: f32,
        fov: f32,
        max_error_deg: f32,
        max_keyframes: usize,
    ) -> Vec<ImuKeyframePoint> {
        let n = self.yaw_unwrapped.len();
        if n == 0 {
            return Vec::new();
        }
        let target_max = max_keyframes.max(2);
        let total_frames = self.total_frames.max(n as u32).max(2);
        let rev_yaw = if reverse { 180.0_f32 } else { 0.0_f32 };
        let pitch_sign = if reverse { -1.0_f32 } else { 1.0_f32 };

        let pitches: Vec<f32> = if follow_pitch {
            self.pitch_deg.iter().map(|&p| p * pitch_sign).collect()
        } else {
            vec![0.0_f32; n]
        };

        let mut tol = max_error_deg.max(0.1);
        let mut chosen_indices = Vec::new();
        for _ in 0..14 {
            chosen_indices.clear();
            chosen_indices.push(0);
            if n > 1 {
                rdp_linear_subdivide(
                    &self.yaw_unwrapped,
                    &pitches,
                    0,
                    n - 1,
                    tol,
                    &mut chosen_indices,
                );
                chosen_indices.push(n - 1);
            }
            if chosen_indices.len() <= target_max {
                break;
            }
            tol *= 1.45;
        }

        if chosen_indices.len() > target_max {
            let mut decimated = Vec::with_capacity(target_max);
            let last_idx = chosen_indices.len() - 1;
            for k in 0..target_max {
                let pick = (k * last_idx) / (target_max - 1);
                let idx = chosen_indices[pick];
                if decimated.last().copied() != Some(idx) {
                    decimated.push(idx);
                }
            }
            chosen_indices = decimated;
        }

        let last_video_frame = total_frames.saturating_sub(1);
        let mut points: Vec<ImuKeyframePoint> = Vec::with_capacity(chosen_indices.len());
        let wrapped_roll = wrap_angle_180(roll);
        let safe_fov = fov.clamp(5.0, 175.0);

        for (k, &idx) in chosen_indices.iter().enumerate() {
            // 严格使用真实帧号 idx（不按 total_frames 线性拉伸），与 pano-export 逐帧一致。
            let mut frame = if k == 0 {
                0
            } else {
                (idx as u32).min(last_video_frame)
            };

            if let Some(prev) = points.last() {
                if frame <= prev.frame {
                    if k + 1 == chosen_indices.len() && points.len() >= 2 {
                        points.pop();
                        if let Some(p2) = points.last() {
                            if frame <= p2.frame {
                                frame = p2.frame + 1;
                            }
                        }
                    } else {
                        continue;
                    }
                }
            }

            let yaw = wrap_angle_180(self.yaw_unwrapped[idx] + rev_yaw + offset_yaw);
            let pitch = wrap_angle_180(pitches[idx] + offset_pitch);
            points.push(ImuKeyframePoint {
                frame,
                pos: if last_video_frame == 0 {
                    0.0
                } else {
                    (f64::from(frame) / f64::from(last_video_frame)).clamp(0.0, 1.0)
                },
                yaw_deg: yaw,
                pitch_deg: pitch,
                roll_deg: wrapped_roll,
                fov_deg: safe_fov,
            });
        }

        points
    }

    /// 序列化为 `pano-export --reframe-keyframes` 规格字符串（`linear;frame:yaw:pitch:roll:fov;...`）。
    ///
    /// 采用线性插值 + `0.08°` 紧容差 RDP 折线逼近，彻底消除 `ReframeInterpolation::Smooth`
    /// 在连续转向中间关键帧处角速度归零再加速造成的周期性“一顿一抽”。
    #[must_use]
    pub fn format_export_keyframes(
        &self,
        follow_pitch: bool,
        reverse: bool,
        offset_yaw: f32,
        offset_pitch: f32,
        roll: f32,
        fov: f32,
    ) -> String {
        let pts = self.simplify_keyframes(
            follow_pitch,
            reverse,
            offset_yaw,
            offset_pitch,
            roll,
            fov,
            0.08,
            900,
        );
        if pts.len() < 2 {
            return String::new();
        }
        let mut out = String::with_capacity(pts.len() * 32 + 8);
        out.push_str("linear;");
        for (i, p) in pts.iter().enumerate() {
            if i > 0 {
                out.push(';');
            }
            use std::fmt::Write as _;
            let _ = write!(
                out,
                "{}:{:.2}:{:.2}:{:.2}:{:.2}",
                p.frame, p.yaw_deg, p.pitch_deg, p.roll_deg, p.fov_deg
            );
        }
        out
    }
}

/// 递归线性误差 RDP 划分（不包含端点 `start`、`end` 本身）。
///
/// 与 `ReframeInterpolation::Linear` 及时间轴线性关键帧严格对齐，保持匀速/加速转向斜率连续无停顿。
fn rdp_linear_subdivide(
    yaw: &[f32],
    pitch: &[f32],
    start: usize,
    end: usize,
    tol: f32,
    out_interior: &mut Vec<usize>,
) {
    if end <= start + 1 {
        return;
    }
    let y0 = yaw[start];
    let y1 = yaw[end];
    let p0 = pitch[start];
    let p1 = pitch[end];
    let dy = y1 - y0;
    let dp = p1 - p0;
    let span_f = (end - start) as f32;

    // 偏航跨度超过 120° 强制二分，保证 `ReframeTrack::camera_at` 最短弧插值不反转。
    if dy.abs() > 120.0 {
        let mid = start + (end - start) / 2;
        rdp_linear_subdivide(yaw, pitch, start, mid, tol, out_interior);
        out_interior.push(mid);
        rdp_linear_subdivide(yaw, pitch, mid, end, tol, out_interior);
        return;
    }

    let mut max_err = -1.0_f32;
    let mut best_idx = start;
    for i in (start + 1)..end {
        let t = (i - start) as f32 / span_f;
        let pred_y = y0 + dy * t;
        let pred_p = p0 + dp * t;
        let err = (yaw[i] - pred_y).hypot(pitch[i] - pred_p);
        if err > max_err {
            max_err = err;
            best_idx = i;
        }
    }

    if max_err > tol && best_idx > start && best_idx < end {
        rdp_linear_subdivide(yaw, pitch, start, best_idx, tol, out_interior);
        out_interior.push(best_idx);
        rdp_linear_subdivide(yaw, pitch, best_idx, end, tol, out_interior);
    }
}

/// 4 阶零相位双向指数低通滤波（2 次前向+反向对称扫描，点对称线性延拓边界消除端点滞后）。
///
/// `smoothness ∈ [0, 100]` 经二次映射到标准差时间窗 `sigma_secs = 2.3 * (s/100)^2`
/// （默认 60% 时 `σ ≈ 0.83s`，彻底压平 0.8–2Hz 步行步态/手持摆臂回抽与脉冲加速，同时保持转弯零相位响应）。
#[must_use]
pub fn smooth_zero_phase(input: &[f32], fps: f32, smoothness: f32) -> Vec<f32> {
    let n = input.len();
    if n <= 2 || smoothness <= 0.5 {
        return input.to_vec();
    }
    let s = f64::from(smoothness.clamp(0.0, 100.0)) / 100.0;
    let sigma_secs = 2.3 * s * s;
    let sigma_frames = sigma_secs * f64::from(fps.clamp(1.0, 240.0));
    if sigma_frames < 0.25 {
        return input.to_vec();
    }

    let alpha = 2.0 / (1.0 + (1.0 + sigma_frames * sigma_frames).sqrt());
    let one_minus_alpha = 1.0 - alpha;

    // 点对称（奇延拓）边界填充：同时无偏保持常值与匀速转向斜率。
    let pad = ((3.0 * sigma_frames).ceil() as usize).clamp(1, n - 1);
    let total = n + pad * 2;
    let mut buf = vec![0.0_f64; total];
    let first = f64::from(input[0]);
    let last = f64::from(input[n - 1]);

    for k in 0..pad {
        let src = pad - k;
        buf[k] = 2.0 * first - f64::from(input[src]);
    }
    for i in 0..n {
        buf[pad + i] = f64::from(input[i]);
    }
    for k in 0..pad {
        let src = n - 2 - k;
        buf[pad + n + k] = 2.0 * last - f64::from(input[src]);
    }

    for _ in 0..2 {
        let mut acc = buf[0];
        for v in &mut buf {
            acc = alpha * (*v) + one_minus_alpha * acc;
            *v = acc;
        }
        let mut acc = buf[total - 1];
        for v in buf.iter_mut().rev() {
            acc = alpha * (*v) + one_minus_alpha * acc;
            *v = acc;
        }
    }

    buf[pad..pad + n].iter().map(|&v| v as f32).collect()
}

fn neighbour_attitude(frames: &[ImuFrame], index: usize, delta: isize) -> Option<&TimedAttitude> {
    let target = (index as isize).checked_add(delta)?;
    if target < 0 || target as usize >= frames.len() {
        return None;
    }
    frames[target as usize].preferred_attitude()
}

fn extract_eis_resilient(
    frames: &[ImuFrame],
    sources: &Oq101GeometrySources,
    total_frames: u32,
    fps: f32,
) -> Option<ImuHeadingTrack> {
    let identity = GlobalRotation3::default();
    let mut samples = Vec::with_capacity(frames.len());
    let mut last_valid = (0.0_f32, 0.0_f32, false);
    let mut valid_count = 0usize;

    for (frame_index, frame) in frames.iter().enumerate() {
        let computed = (|| -> Option<(f32, f32, bool)> {
            let current = frame.preferred_attitude()?;
            if current.imu_to_world.is_empty() {
                return None;
            }
            let previous_frame = neighbour_attitude(frames, frame_index, -1);
            let previous = if let Some(mp) = &frame.multi_previous {
                if !mp.imu_to_world.is_empty() {
                    &mp.imu_to_world
                } else if let Some(pf) = previous_frame {
                    &pf.imu_to_world
                } else {
                    &current.imu_to_world
                }
            } else if let Some(pf) = previous_frame {
                &pf.imu_to_world
            } else {
                &current.imu_to_world
            };
            let mut global_facts = sources.global_facts;
            global_facts.vsync_position = frame.vsync_position.unwrap_or(0).min(7);
            if frame.exposure_time.len() >= 2
                && frame.exposure_time[0] >= 0
                && frame.exposure_time[1] > 0
            {
                global_facts.exposure_numerator = frame.exposure_time[0];
                global_facts.exposure_denominator = frame.exposure_time[1];
            } else {
                global_facts.exposure_numerator = 1;
                global_facts.exposure_denominator = 1000;
            }
            let global_att =
                sample_oq101_eis_attitude(&global_facts, &current.imu_to_world, previous).ok()?;
            let eis = compose_eis_and_horizontal_rotation(&global_att, &sources.setup.fine_tuning)
                .ok()?;
            let studio_view = compose_studio_view_matrix(&sources.setup.direction, &eis);
            if !studio_view.row_major.iter().all(|v| v.is_finite()) {
                return None;
            }
            let rot = osmo360_global_rotation(&studio_view, &identity).ok()?;
            Some(movement_heading_from_global(&rot))
        })();

        if let Some(angles) = computed {
            last_valid = angles;
            valid_count += 1;
            samples.push(angles);
        } else {
            samples.push(last_valid);
        }
    }

    if valid_count < 2 {
        return None;
    }
    ImuHeadingTrack::from_raw_angles(&samples, total_frames, fps)
}

/// 无工厂标定时的重力水平对齐回退路径：
/// 严格复用 `build_eis_default_direction` + `compose_eis_and_horizontal_rotation`（单位标定基），
/// 保证在世界重力水平系内提取航向，不将首帧俯仰/横滚泄漏到后续偏航角中。
fn extract_quaternion_fallback(
    frames: &[ImuFrame],
    total_frames: u32,
    fps: f32,
) -> Option<ImuHeadingTrack> {
    let mut quats: Vec<Option<Quaternion>> = Vec::with_capacity(frames.len());
    let mut anchor: Option<Vec<Quaternion>> = None;
    for frame in frames {
        let att = frame.preferred_attitude();
        let q = att.and_then(|a| a.imu_to_world.first().copied());
        if anchor.is_none() {
            if let Some(a) = att {
                if !a.imu_to_world.is_empty() {
                    anchor = Some(a.imu_to_world.clone());
                }
            }
        }
        quats.push(q);
    }
    let anchor_group = anchor?;
    let direction = build_eis_default_direction(&anchor_group, false).ok()?;
    let fine_tuning = EisFineTuningParameters::default();
    let identity = GlobalRotation3::default();

    let mut samples = Vec::with_capacity(quats.len());
    let mut last_valid = (0.0_f32, 0.0_f32, false);
    let mut valid_count = 0usize;

    for q_opt in quats {
        let computed = q_opt.and_then(|q| {
            let eis = compose_eis_and_horizontal_rotation(&q, &fine_tuning).ok()?;
            let studio_view = compose_studio_view_matrix(&direction, &eis);
            if !studio_view.row_major.iter().all(|v| v.is_finite()) {
                return None;
            }
            let rot = osmo360_global_rotation(&studio_view, &identity).ok()?;
            Some(movement_heading_from_global(&rot))
        });
        if let Some(angles) = computed {
            last_valid = angles;
            valid_count += 1;
            samples.push(angles);
        } else {
            samples.push(last_valid);
        }
    }

    if valid_count < 2 {
        return None;
    }
    ImuHeadingTrack::from_raw_angles(&samples, total_frames, fps)
}

#[cfg(test)]
mod tests {
    use super::*;
    use pano_contracts::{
        ReframeCamera, ReframeInterpolation, ReframeKeyframe, ReframeProjection, ReframeTrack,
    };
    use pano_recipe_studio1211::eis_rotation::oq101_eis_fine_tuning;
    use pano_recipe_studio1211::pano_mesh::{DualLensCalibration, LensCalibration};
    use std::f32::consts::PI;

    fn parse_keyframes_for_test(spec: &str) -> ReframeTrack {
        let (interp, body) = if let Some(rest) = spec.trim().strip_prefix("linear;") {
            (ReframeInterpolation::Linear, rest)
        } else {
            (ReframeInterpolation::Smooth, spec.trim())
        };
        let kfs: Vec<ReframeKeyframe> = body
            .split(';')
            .filter(|s| !s.trim().is_empty())
            .map(|entry| {
                let p: Vec<&str> = entry.split(':').collect();
                assert_eq!(p.len(), 5, "malformed keyframe entry: {entry}");
                ReframeKeyframe {
                    frame: p[0].parse().unwrap(),
                    camera: ReframeCamera {
                        yaw_deg: p[1].parse().unwrap(),
                        pitch_deg: p[2].parse().unwrap(),
                        roll_deg: p[3].parse().unwrap(),
                        fov_deg: p[4].parse().unwrap(),
                        projection: ReframeProjection::Perspective,
                    },
                }
            })
            .collect();
        ReframeTrack::from_keyframes(kfs, interp)
            .expect("serialized IMU keyframes must form a valid ReframeTrack")
    }

    #[test]
    fn end_to_end_real_eis_chain_matches_preview_and_reframe_under_3d_rotation() {
        // 用真实 Osmo 360 典型双目外参（master pitch=+90°, slave pitch=-90°）端到端驱动
        // oq101_eis_fine_tuning -> build_eis_default_direction -> compose_eis_and_horizontal_rotation
        // -> compose_studio_view_matrix -> osmo360_global_rotation -> preview.rs(ORIENT_B1*M*ORIENT_B2)
        // 并验证绕世界垂直轴旋转 +45° 时：
        // 1) movement_heading_from_global 精确跟随 +45°（无符号反转）；
        // 2) ReframeCamera 采样柱面 v_cyl == 0.0（Slave 极点）；
        // 3) preview.rs 方向矩阵把该取景射线映射到原生 remap (0, -1, 0) 极点（1:1 一致）。
        let calib = DualLensCalibration {
            master: LensCalibration {
                fx: 1000.0,
                fy: 1000.0,
                pitch: 90.0,
                yaw: 0.0,
                roll: 0.0,
                calibration_temperature: 30,
                camera_imu_extrinsic: Quaternion::IDENTITY,
                ..LensCalibration::default()
            },
            slave: LensCalibration {
                fx: 1000.0,
                fy: 1000.0,
                pitch: -90.0,
                yaw: 0.0,
                roll: 0.0,
                calibration_temperature: 30,
                camera_imu_extrinsic: Quaternion::IDENTITY,
                ..LensCalibration::default()
            },
        };
        let fine = oq101_eis_fine_tuning(&calib).unwrap();
        let q0 = Quaternion::IDENTITY;
        let dir = build_eis_default_direction(&[q0], false).unwrap();
        let identity = GlobalRotation3::default();

        let eval_rot = |q: Quaternion| -> GlobalRotation3 {
            let eis = compose_eis_and_horizontal_rotation(&q, &fine).unwrap();
            let sv = compose_studio_view_matrix(&dir, &eis);
            osmo360_global_rotation(&sv, &identity).unwrap()
        };

        let r0 = eval_rot(q0);
        let (y0, p0, _) = movement_heading_from_global(&r0);
        assert!(p0.abs() < 1e-3);

        // 绕 Gimbal Z（世界垂直轴）旋转 +45°
        let half = (45.0_f64.to_radians()) * 0.5;
        let q45 = Quaternion::new(0.0, 0.0, half.sin(), half.cos());
        let r45 = eval_rot(q45);
        let (y45, p45, _) = movement_heading_from_global(&r45);
        let dy = shortest_delta_deg(y0, y45);
        assert!(
            (dy - 45.0).abs() < 1e-2,
            "expected +45° yaw shift, got {dy}° (y0={y0}°, y45={y45}°)"
        );
        assert!(p45.abs() < 1e-2);

        // 核对 preview.rs 的 ORIENT_B1 * M_global * ORIENT_B2 与 ReframeCamera 指向同一极点。
        let a45 = crate::preview::apply_orientation_basis(&r45.values);
        let (sy, cy) = f64::from(y45).to_radians().sin_cos();
        let ray_out = [sy, 0.0, cy];
        let ray_in = [
            a45[0][0] * ray_out[0] + a45[0][1] * ray_out[1] + a45[0][2] * ray_out[2],
            a45[1][0] * ray_out[0] + a45[1][1] * ray_out[1] + a45[1][2] * ray_out[2],
            a45[2][0] * ray_out[0] + a45[2][1] * ray_out[1] + a45[2][2] * ray_out[2],
        ];
        assert!(
            (ray_in[1] - (-1.0)).abs() < 1e-3,
            "preview.rs orientation must map movement_heading ray to slave pole (0,-1,0), got {ray_in:?}"
        );
    }

    #[test]
    fn primary_imu_frames_deduplicates_dual_djmd_tracks() {
        let mut meta = VideoMetadata::default();
        for i in 0..5 {
            meta.imu_frames.push(ImuFrame {
                frame_sequence: i,
                metadata_track: 0,
                ..ImuFrame::default()
            });
        }
        for i in 0..5 {
            meta.imu_frames.push(ImuFrame {
                frame_sequence: i,
                metadata_track: 1,
                ..ImuFrame::default()
            });
        }
        let primary = primary_imu_frames(&meta);
        assert_eq!(primary.len(), 5);
        assert!(primary.iter().all(|f| f.metadata_track == 0));
    }

    #[test]
    fn sample_at_frame_avoids_drift_when_total_frames_exceeds_imu_len() {
        // 模拟 100 帧 IMU 样本，但容器总帧数因音频尾长被估为 120 帧：
        // sample_at_frame(50) 必须精准命中第 50 帧（50°），绝不漂移到 50/119*99 ≈ 41.6°。
        let samples: Vec<(f32, f32, bool)> = (0..100).map(|i| (i as f32, 0.0, true)).collect();
        let track = ImuHeadingTrack::from_raw_angles(&samples, 120, 30.0).unwrap();
        let smoothed = track.smoothed(0.0);
        let (y50, _) = smoothed.sample_at_frame(50, false, false);
        assert!((y50 - 50.0).abs() < 1e-3, "expected 50°, got {y50}°");

        // 导出关键帧号也应精确落在原始帧号（<= 99），与 pano-export 逐帧一致。
        let spec = smoothed.format_export_keyframes(false, false, 0.0, 0.0, 0.0, 86.0);
        let reframe = parse_keyframes_for_test(&spec);
        let cam50 = reframe.camera_at(50);
        assert!(
            shortest_delta_deg(50.0, cam50.yaw_deg).abs() < 1.0,
            "exported frame 50 expected ~50°, got {}°",
            cam50.yaw_deg
        );
    }

    #[test]
    fn yaw_unwrap_handles_full_multi_revolution_turn() {
        let n = 181usize;
        let samples: Vec<(f32, f32, bool)> = (0..n)
            .map(|i| {
                let true_yaw = (i as f32) * 3.0;
                (wrap_angle_180(true_yaw), 0.0, true)
            })
            .collect();
        let track = ImuHeadingTrack::from_raw_angles(&samples, n as u32, 30.0).unwrap();
        let smoothed = track.smoothed(40.0);

        for i in 0..n {
            let expected = wrap_angle_180((i as f32) * 3.0);
            let (actual, _) = smoothed.sample_at_frame(i as u32, false, false);
            let err = shortest_delta_deg(expected, actual).abs();
            assert!(
                err < 0.25,
                "frame {i}: expected {expected}°, got {actual}° (err={err}°)"
            );
        }

        let spec = smoothed.format_export_keyframes(false, false, 0.0, 0.0, 0.0, 86.0);
        assert!(!spec.is_empty());
        let reframe_track = parse_keyframes_for_test(&spec);
        for i in 0..n {
            let expected = wrap_angle_180((i as f32) * 3.0);
            let cam = reframe_track.camera_at(i as u64);
            let err = shortest_delta_deg(expected, cam.yaw_deg).abs();
            assert!(
                err < 2.0,
                "exported track frame {i}: expected {expected}°, got {}° (err={err}°)",
                cam.yaw_deg
            );
        }
    }

    #[test]
    fn zero_phase_smoothing_suppresses_jitter_without_turn_lag() {
        let n = 300usize;
        let mut raw = Vec::with_capacity(n);
        for i in 0..n {
            let base = if i < 120 {
                0.0_f32
            } else if i < 180 {
                let u = (i - 120) as f32 / 60.0;
                90.0 * 0.5 * (1.0 - (PI * u).cos())
            } else {
                90.0_f32
            };
            let jitter = 6.0 * ((i as f32) * 1.9).sin();
            raw.push((base + jitter, 0.0, true));
        }
        let track = ImuHeadingTrack::from_raw_angles(&raw, n as u32, 30.0).unwrap();
        let smoothed = track.smoothed(60.0);

        // 在远离转弯提前量（frame 120 开始转弯，σ ≈ 0.83s）的直线段检验高频抖动压制效果。
        let straight_peak = (15..55)
            .map(|i| smoothed.sample_at_frame(i as u32, false, false).0.abs())
            .fold(0.0_f32, f32::max);
        assert!(
            straight_peak < 0.5,
            "expected high-frequency jitter damped below 0.5°, got {straight_peak}°"
        );

        let (mid_yaw, _) = smoothed.sample_at_frame(150, false, false);
        assert!(
            (mid_yaw - 45.0).abs() < 1.5,
            "expected zero-phase midpoint near 45°, got {mid_yaw}°"
        );
    }

    #[test]
    fn offset_and_follow_pitch_propagate_to_exported_keyframes() {
        let n = 91usize;
        let samples: Vec<(f32, f32, bool)> = (0..n)
            .map(|i| {
                let u = i as f32 / (n - 1) as f32;
                let yaw = 120.0 * u;
                let pitch = 25.0 * (PI * u).sin();
                (yaw, pitch, true)
            })
            .collect();
        let track = ImuHeadingTrack::from_raw_angles(&samples, n as u32, 30.0).unwrap();
        let smoothed = track.smoothed(30.0);

        let spec = smoothed.format_export_keyframes(true, false, 30.0, -10.0, 5.0, 92.0);
        let reframe_track = parse_keyframes_for_test(&spec);

        let mid = reframe_track.camera_at(45);
        let (base_y, base_p) = smoothed.sample_at_frame(45, true, false);
        assert!(shortest_delta_deg(wrap_angle_180(base_y + 30.0), mid.yaw_deg).abs() < 1.0);
        assert!((mid.pitch_deg - (base_p - 10.0)).abs() < 1.0);
        assert!((mid.roll_deg - 5.0).abs() < 0.05);
        assert!((mid.fov_deg - 92.0).abs() < 0.05);

        // 关闭俯仰跟随时，俯仰严格锁定水平 0° + 偏移 (-10°)。
        let spec_level = smoothed.format_export_keyframes(false, false, 30.0, -10.0, 0.0, 86.0);
        let track_level = parse_keyframes_for_test(&spec_level);
        assert!((track_level.camera_at(45).pitch_deg - (-10.0)).abs() < 0.1);

        let (rev_y, rev_p) = smoothed.sample_at_frame(45, true, true);
        assert!(shortest_delta_deg(wrap_angle_180(base_y + 180.0), rev_y).abs() < 0.1);
        assert!((rev_p - (-base_p)).abs() < 0.1);
    }

    #[test]
    fn movement_heading_is_exact_180_opposite_of_front_lens() {
        let global = GlobalRotation3 {
            values: [
                0.0,
                0.0,
                -1.0,
                0.0,
                1.0,
                0.0,
                0.866_025_4,
                -0.353_553_4,
                0.353_553_4,
            ],
        };
        let (fy, fp, _) = front_lens_angles_from_global(&global);
        let (my, mp, _) = movement_heading_from_global(&global);
        assert!((shortest_delta_deg(fy, my).abs() - 180.0).abs() < 1e-3);
        assert!((mp + fp).abs() < 1e-3);
    }

    #[test]
    fn pole_frames_preserve_previous_yaw_without_glitch() {
        let samples = vec![
            (40.0, 10.0, true),
            (42.0, 45.0, true),
            (0.0, 90.0, false),
            (45.0, 30.0, true),
        ];
        let track = ImuHeadingTrack::from_raw_angles(&samples, 4, 30.0).unwrap();
        let smoothed = track.smoothed(0.0);
        let (y2, p2) = smoothed.sample_at_frame(2, true, false);
        assert!((y2 - 42.0).abs() < 1e-3);
        assert!((p2 - 90.0).abs() < 1e-3);
    }

    #[test]
    fn fallback_quaternion_extractor_stays_level_on_tilted_anchor() {
        // 即使第 0 帧机身俯仰倾斜 35°，无标定回退路径绕世界重力轴转 +60° 仍应精确产生 +60° 偏航。
        let tilt = (35.0_f64.to_radians()) * 0.5;
        let q_tilt = Quaternion::new(tilt.sin(), 0.0, 0.0, tilt.cos());
        let yaw = (60.0_f64.to_radians()) * 0.5;
        let q_yaw = Quaternion::new(0.0, 0.0, yaw.sin(), yaw.cos());
        let q1 = q_yaw.multiplied(q_tilt);

        let frames = vec![
            ImuFrame {
                multi_current: Some(TimedAttitude {
                    imu_to_world: vec![q_tilt],
                    ..TimedAttitude::default()
                }),
                ..ImuFrame::default()
            },
            ImuFrame {
                multi_current: Some(TimedAttitude {
                    imu_to_world: vec![q1],
                    ..TimedAttitude::default()
                }),
                ..ImuFrame::default()
            },
        ];
        let track = extract_quaternion_fallback(&frames, 2, 30.0).unwrap();
        let smoothed = track.smoothed(0.0);
        let (y0, _) = smoothed.sample_at_frame(0, false, false);
        let (y1, _) = smoothed.sample_at_frame(1, false, false);
        let dy = shortest_delta_deg(y0, y1);
        assert!(
            (dy - 60.0).abs() < 0.5,
            "tilted fallback expected +60° yaw shift, got {dy}°"
        );
    }

    #[test]
    fn subframe_catmull_rom_and_linear_export_have_uniform_turn_velocity() {
        // 模拟类似 0:50 / 1:59 的跨 ±180° 高速连续右转（30fps 下 1.2°/帧 = 36°/s）。
        let n = 180usize;
        let samples: Vec<(f32, f32, bool)> = (0..n)
            .map(|i| {
                let raw_yaw = 140.0 + (i as f32) * 1.2;
                (wrap_angle_180(raw_yaw), -4.0, true)
            })
            .collect();
        let track = ImuHeadingTrack::from_raw_angles(&samples, n as u32, 30.0).unwrap();
        let smoothed = track.smoothed(60.0);

        // 1) 60Hz 半帧采样（步长 0.5 帧）在跨 +180° -> -180° 处必须严格等速单调，无折角或抽动。
        let mut prev_sub = smoothed.sample_at_subframe(20.0, true, false).0;
        for step_idx in 41..=280 {
            let f_pos = f64::from(step_idx) * 0.5;
            let (y, p) = smoothed.sample_at_subframe(f_pos, true, false);
            let dy = shortest_delta_deg(prev_sub, y);
            assert!(
                (dy - 0.60).abs() < 0.02,
                "subframe 0.5 step at f={f_pos} expected ~0.60°, got {dy}°"
            );
            assert!((p - (-4.0)).abs() < 0.05);
            prev_sub = y;
        }
        // 整数帧处与 sample_at_frame 严格一致。
        for f in [0u32, 33, 34, 90, 179] {
            let (yf, pf) = smoothed.sample_at_frame(f, true, false);
            let (ys, ps) = smoothed.sample_at_subframe(f64::from(f), true, false);
            assert!(shortest_delta_deg(yf, ys).abs() < 1e-4);
            assert!((pf - ps).abs() < 1e-4);
        }

        // 2) 导出关键帧串必须以 linear; 驱动线性插值，消除中间关键帧余弦归零造成的“一顿一抽”。
        let spec = smoothed.format_export_keyframes(true, false, 0.0, 0.0, 0.0, 86.0);
        assert!(spec.starts_with("linear;"));
        let exported = parse_keyframes_for_test(&spec);
        let mut prev_exp = exported.camera_at(20).yaw_deg;
        for f in 21..160u64 {
            let cam = exported.camera_at(f);
            let dy = shortest_delta_deg(prev_exp, cam.yaw_deg);
            assert!(
                (dy - 1.20).abs() < 0.06,
                "exported frame {f} expected steady ~1.20°/frame, got {dy}°"
            );
            prev_exp = cam.yaw_deg;
        }
    }
}
