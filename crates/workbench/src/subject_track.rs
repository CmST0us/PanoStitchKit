// SPDX-License-Identifier: LicenseRef-Proprietary

//! 360° 球面任意主体框选跟踪与跟随构图引擎。
//!
//! 核心算法与几何架构：
//! 1. **视口射线精确反投影 / 重投影**：与 `apps/workbench-qt/shaders/pano.frag` 及
//!    `pano_contracts::ReframeCamera` 逐项一致，支持广角/线性（透视）、超广（等距）、
//!    小行星（球极）及 360° 等距柱状四类视口上的任意框选，映射到 EIS 消旋 3D 球面方向
//!    `p_0 ∈ S²` 与精确球面角尺寸 `(ang_w, ang_h)`。
//! 2. **切平面无畸变 8K 原生采样（Gnomonic Tangent Crop）**：跟踪全程不依赖低分辨率等距缩略图，
//!    直接以预测球面方向 `p_t` 构建局部正交切平面 `(e1, e2)`，从 `3840×3840` 原生双目 P010
//!    按 `A_t`（EIS 旋转）+ `PanoramaRemap` 精确采样 `64×64` 局部直线图像，彻底消除极区拉伸、
//!    `±180°` 经度接缝撕裂，且单帧仅采样 4096 像素（`< 0.15 ms`）。
//! 3. **双模型 Staple 跟踪器（11 通道 HOG + Opponent-Lab 判别相关滤波 DCF + 16³ 前景/背景颜色直方图）**：
//!    - 8 通道梯度方向直方图（光照/阴影不变）+ 3 通道拮抗色度通道，经 2D Radix-2 FFT 频域相关；
//!    - 永久保留用户首帧锚点滤波器 `Anchor`（35% 权重）+ 在线自适应滤波器 `Online`（65% 权重），
//!      同时抵御长程漂移与主体转身/姿态变化；
//!    - 积分图加速的 `16×16×16` 颜色前景似然图提供非刚性形变与 360° 转身鲁棒性；
//!    - 3 尺度角尺寸金字塔（`0.96× / 1.00× / 1.04×`）+ PSR 峰旁瓣比置信度门控 + 遮挡冻结更新与多偏移重捕获。
//! 4. **双向跟踪 + 零相位 Whittaker 样条 + 三分法构图求解**：
//!    从任意锚点帧 `t_0` 先向后、再按 GOP 分块向前跟踪全片，经 Huber-IRLS 置信度加权零相位
//!    Whittaker 样条平滑（自动无缝桥接遮挡段），并在 `SO(3)` 空间闭式求解居中 / 左三分 / 右三分构图相机姿态。

use std::f32::consts::{PI, TAU};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use pano_assembly::{
    make_oq101_geometry_sources, precompute_oq101_global_rotations, studio1211_eye_roles_swapped,
    to_recipe_lens,
};
use pano_camera_dji::VideoMetadata;
use pano_container_osv::{Camera, DemuxedPacket, Demuxer};
use pano_contracts::{ColorMatrix, ColorRange, ColorSpec, GlobalRotation3, P010Buffer};
use pano_recipe_studio1211::oq101_configuration::Oq101Configuration;
use pano_recipe_studio1211::pano_mesh::DualLensCalibration;
use pano_recipe_studio1211::panorama_remap::{
    MASTER_VALID, PanoramaRemap, RemapOptions, SLAVE_VALID, build_panorama_remap,
};
use pano_recipe_studio1211::view_hold::ViewHoldOptions;

use crate::coreml_track::{CoreMlTrackingEngine, ReIdGallery};
use crate::extractor::{DecodedFramePair, DualEyeDecoder};
use crate::imu_track::{ImuKeyframePoint, primary_imu_frames, shortest_delta_deg, wrap_angle_180};
use crate::preview::apply_orientation_basis;
use crate::velocity_track::{dir_to_yaw_pitch_deg, solve_robust_whittaker, yaw_pitch_deg_to_dir};

/// 局部切平面搜索窗像素尺寸（64×64 像素，下采样为 32×32 特征网格）。
const PATCH_PIXELS: usize = 64;
/// 相关滤波特征网格边长（2 的幂，用于 Radix-2 2D FFT）。
const GRID_N: usize = 32;
const GRID_AREA: usize = GRID_N * GRID_N;
/// 特征通道数：8 方向 HOG + 3 拮抗色度通道。
const FEAT_CHANNELS: usize = 11;
/// 搜索窗相对目标角宽高的扩张倍数。
const SEARCH_SCALE: f32 = 2.6;
/// 颜色直方图每通道量化箱数（16³ = 4096）。
const HIST_BINS: usize = 16;
const HIST_TOTAL: usize = HIST_BINS * HIST_BINS * HIST_BINS;

/// 跟踪器运行状态码（与 `pano_ffi.h` 约定一致）。
pub const SUBJECT_STATUS_IDLE: u8 = 0;
pub const SUBJECT_STATUS_TRACKING: u8 = 1;
pub const SUBJECT_STATUS_READY: u8 = 2;
pub const SUBJECT_STATUS_FAILED: u8 = 3;

/// 跟随构图预设。
#[repr(u8)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum SubjectFramingMode {
    /// 居中构图 `(0.50, 0.50)`。
    #[default]
    Center = 0,
    /// 左三分线构图 `(0.34, 0.46)`（主体居左，右侧留呼吸空间）。
    LeftThird = 1,
    /// 右三分线构图 `(0.66, 0.46)`（主体居右，左侧留呼吸空间）。
    RightThird = 2,
}

impl SubjectFramingMode {
    #[must_use]
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::LeftThird,
            2 => Self::RightThird,
            _ => Self::Center,
        }
    }

    /// 返回目标在输出视口中的归一化屏幕坐标 `(u, v) ∈ [0, 1]²`。
    #[must_use]
    pub fn target_uv(self) -> (f32, f32) {
        match self {
            Self::Center => (0.50, 0.50),
            Self::LeftThird => (0.34, 0.46),
            Self::RightThird => (0.66, 0.46),
        }
    }
}

/// 视口相机参数（与 `pano.frag` 逐字段对齐）。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ViewportCamera {
    pub yaw_deg: f32,
    pub pitch_deg: f32,
    pub roll_deg: f32,
    pub fov_deg: f32,
    pub aspect: f32,
    /// `0=Perspective/GeneralPerspective, 1=Equidistant, 2=Stereographic, 3=Equirectangular`
    pub render_mode: i32,
    /// 球面偏置透视防拉伸系数 `eyez ∈ [0.0, 1.0]`（当 `render_mode == 0` 时生效）。
    pub eyez: f32,
}

impl Default for ViewportCamera {
    fn default() -> Self {
        Self {
            yaw_deg: 0.0,
            pitch_deg: 0.0,
            roll_deg: 0.0,
            fov_deg: 86.0,
            aspect: 16.0 / 9.0,
            render_mode: 0,
            eyez: 0.0,
        }
    }
}

/// 根据 `eyez_mode` 求取实际 `eyez ∈ [0.0, 1.0]`：
/// - `<= -1.5`（`-2.0`）：线性去畸变模式，调用 [`pano_contracts::optimal_linear_eyez`]；
/// - `< 0.0`（`-1.0`）：广角/超广模式，调用 [`pano_contracts::optimal_eyez`]；
/// - `>= 0.0`：显式预设值（如小行星 `1.0` 或纯针孔 `0.0`）。
#[inline]
#[must_use]
pub fn resolve_eyez_for_mode(fov_deg: f32, aspect: f32, eyez_mode: f32) -> f32 {
    if eyez_mode <= -1.5 {
        pano_contracts::optimal_linear_eyez(fov_deg, aspect)
    } else if eyez_mode < 0.0 {
        pano_contracts::optimal_eyez(fov_deg, aspect)
    } else {
        eyez_mode.clamp(0.0, 1.0)
    }
}

/// 视口屏幕空间中的归一化主体框（`[0, 1]`）。
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ProjectedSubjectBox {
    pub visible: bool,
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
    pub confidence: f32,
}

/// 用户框选主体启动跟踪的请求参数。
#[derive(Debug, Clone, Copy)]
pub struct SubjectTrackRequest {
    pub anchor_frame: u32,
    pub start_frame: u32,
    pub end_frame: u32,
    pub box_u0: f32,
    pub box_v0: f32,
    pub box_u1: f32,
    pub box_v1: f32,
    pub camera: ViewportCamera,
    /// 可选 COCO 80 类编号（`-1` = 自动推断/通用自定义目标，`0..=79` = 已知类别）。
    pub target_class_id: i16,
}

/// 单帧球面主体观测结果。
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SubjectObservation {
    pub frame: usize,
    pub yaw_deg: f32,
    pub pitch_deg: f32,
    pub ang_w_rad: f32,
    pub ang_h_rad: f32,
    pub confidence: f32,
}

/// 后台跟踪进度与结果摘要状态。
#[derive(Debug, Clone, Copy)]
pub struct SubjectTrackState {
    pub status: u8,
    pub used_coreml_reid: bool,
    pub target_class_id: i16,
    pub progress: f32,
    pub revision: u64,
    pub anchor_frame: u32,
    pub tracked_frames: u32,
    pub total_frames: u32,
    pub lock_ratio: f32,
}

impl Default for SubjectTrackState {
    fn default() -> Self {
        Self {
            status: SUBJECT_STATUS_IDLE,
            used_coreml_reid: false,
            target_class_id: -1,
            progress: 0.0,
            revision: 0,
            anchor_frame: 0,
            tracked_frames: 0,
            total_frames: 0,
            lock_ratio: 0.0,
        }
    }
}

/// 原始球面主体跟踪轨迹（按视频帧号 `0..total_frames` 索引，已做置信度加权 Whittaker 样条插补）。
#[derive(Debug, Clone)]
pub struct SubjectTrackData {
    pub anchor_frame: u32,
    pub total_frames: u32,
    pub fps: f32,
    pub anchor_ang_w: f32,
    pub anchor_ang_h: f32,
    pub anchor_pitch_deg: f32,
    pub raw_yaw_unwrapped: Vec<f32>,
    pub raw_pitch_deg: Vec<f32>,
    pub raw_ang_w: Vec<f32>,
    pub raw_ang_h: Vec<f32>,
    pub confidence: Vec<f32>,
    pub tracked_frames: u32,
    pub lock_ratio: f32,
    pub target_class_id: i16,
    pub used_coreml_reid: bool,
}

/// 平滑后的主体跟踪轨迹（支持 60Hz/120Hz VSync 亚帧 C1 插值与构图求解）。
#[derive(Debug, Clone)]
pub struct SmoothedSubjectTrack {
    pub anchor_frame: u32,
    pub total_frames: u32,
    pub anchor_ang_w: f32,
    pub anchor_ang_h: f32,
    pub anchor_pitch_deg: f32,
    pub yaw_unwrapped: Vec<f32>,
    pub pitch_deg: Vec<f32>,
    pub ang_w: Vec<f32>,
    pub ang_h: Vec<f32>,
    pub confidence: Vec<f32>,
}

// ============================================================================
// 基础 3D 向量与相机投影数学（与 apps/workbench-qt/shaders/pano.frag 逐字对齐）
// ============================================================================

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn normalize3(a: [f32; 3]) -> Option<[f32; 3]> {
    let n = dot3(a, a).sqrt();
    if !n.is_finite() || n <= 1e-8 {
        return None;
    }
    Some([a[0] / n, a[1] / n, a[2] / n])
}

/// 相机本地射线（`+X` 右、`+Y` 下、`+Z` 前）经 `R_yaw * R_pitch * R_roll` 转至稳定世界系。
#[inline]
fn cam_ray_to_world(d_cam: [f32; 3], yaw_deg: f32, pitch_deg: f32, roll_deg: f32) -> [f32; 3] {
    let (sr, cr) = roll_deg.to_radians().sin_cos();
    let d1 = [
        cr * d_cam[0] - sr * d_cam[1],
        sr * d_cam[0] + cr * d_cam[1],
        d_cam[2],
    ];

    let (sp, cp) = pitch_deg.to_radians().sin_cos();
    let d2 = [d1[0], cp * d1[1] - sp * d1[2], sp * d1[1] + cp * d1[2]];

    let (sy, cy) = yaw_deg.to_radians().sin_cos();
    [cy * d2[0] + sy * d2[2], d2[1], -sy * d2[0] + cy * d2[2]]
}

/// 稳定世界系射线经 `R_rollᵀ * R_pitchᵀ * R_yawᵀ` 转至相机本地系。
#[inline]
fn world_ray_to_cam(d_world: [f32; 3], yaw_deg: f32, pitch_deg: f32, roll_deg: f32) -> [f32; 3] {
    let (sy, cy) = yaw_deg.to_radians().sin_cos();
    let e2 = [
        cy * d_world[0] - sy * d_world[2],
        d_world[1],
        sy * d_world[0] + cy * d_world[2],
    ];

    let (sp, cp) = pitch_deg.to_radians().sin_cos();
    let e1 = [e2[0], cp * e2[1] + sp * e2[2], -sp * e2[1] + cp * e2[2]];

    let (sr, cr) = roll_deg.to_radians().sin_cos();
    [cr * e1[0] + sr * e1[1], -sr * e1[0] + cr * e1[1], e1[2]]
}

/// 视口屏幕坐标 `(u, v) ∈ [0, 1]²` → 相机本地单位射线（仅适用于 `render_mode ∈ {0, 1, 2}`）。
#[must_use]
pub fn unproject_cam_ray(
    u: f32,
    v: f32,
    fov_deg: f32,
    aspect: f32,
    render_mode: i32,
    eyez: f32,
) -> [f32; 3] {
    let half_fov = fov_deg.clamp(10.0, 175.0).to_radians() * 0.5;
    let asp = aspect.max(0.2);
    let ndc_x = u * 2.0 - 1.0;
    let ndc_y = v * 2.0 - 1.0;

    match render_mode {
        1 => {
            // Equidistant fisheye
            let px = ndc_x * asp;
            let py = ndc_y;
            let r = px.hypot(py);
            let theta = r * half_fov;
            if r > 1e-6 {
                let (st, ct) = theta.sin_cos();
                [st * px / r, st * py / r, ct]
            } else {
                [0.0, 0.0, 1.0]
            }
        }
        2 => {
            // Stereographic / Tiny Planet
            let scale = (half_fov * 0.5).tan();
            let px = ndc_x * asp * scale;
            let py = ndc_y * scale;
            let r2 = px * px + py * py;
            let denom = 1.0 + r2;
            [2.0 * px / denom, 2.0 * py / denom, (1.0 - r2) / denom]
        }
        _ => {
            // General Perspective (eyez == 0 为纯直线针孔透视，eyez > 0 为球面偏置防拉伸透视)
            let ez = eyez.clamp(0.0, 1.0);
            if ez <= 1e-6 {
                let tan_y = half_fov.min(78.0_f32.to_radians()).tan();
                return normalize3([ndc_x * tan_y * asp, ndc_y * tan_y, 1.0])
                    .unwrap_or([0.0, 0.0, 1.0]);
            }
            let (sh, ch) = half_fov.sin_cos();
            let scale_y = sh / (ch + ez).max(1e-5);
            let px = ndc_x * asp * scale_y;
            let py = ndc_y * scale_y;
            let r2 = px * px + py * py;
            let disc = (1.0 + r2 * (1.0 - ez * ez)).max(0.0);
            let s = (ez + disc.sqrt()) / (1.0 + r2);
            normalize3([s * px, s * py, s - ez]).unwrap_or([0.0, 0.0, 1.0])
        }
    }
}

/// 视口屏幕坐标 `(u, v) ∈ [0, 1]²` → EIS 稳定世界系 3D 单位射线（与 `pano.frag` 精确对齐）。
#[must_use]
pub fn unproject_viewport_uv(u: f32, v: f32, cam: ViewportCamera) -> [f32; 3] {
    if cam.render_mode == 3 || cam.render_mode == 4 {
        let lon = (u - 0.5) * TAU;
        let lat = (0.5 - v.clamp(0.0005, 0.9995)) * PI;
        let (slon, clon) = lon.sin_cos();
        let (slat, clat) = lat.sin_cos();
        return [slon * clat, -slat, clon * clat];
    }
    let d_cam = unproject_cam_ray(u, v, cam.fov_deg, cam.aspect, cam.render_mode, cam.eyez);
    cam_ray_to_world(d_cam, cam.yaw_deg, cam.pitch_deg, cam.roll_deg)
}

/// EIS 稳定世界系 3D 单位射线 → 视口屏幕坐标 `(u, v) ∈ [0, 1]²`（不可见或背面返回 `None`）。
#[must_use]
pub fn project_sphere_to_viewport_uv(d_world: [f32; 3], cam: ViewportCamera) -> Option<(f32, f32)> {
    let d = normalize3(d_world)?;
    if cam.render_mode == 3 || cam.render_mode == 4 {
        let lon = d[0].atan2(d[2]);
        let lat = (-d[1]).clamp(-1.0, 1.0).asin();
        let u = (lon / TAU + 0.5).rem_euclid(1.0);
        let v = (0.5 - lat / PI).clamp(0.0, 1.0);
        return Some((u, v));
    }

    let d_cam = world_ray_to_cam(d, cam.yaw_deg, cam.pitch_deg, cam.roll_deg);
    let half_fov = cam.fov_deg.clamp(10.0, 175.0).to_radians() * 0.5;
    let asp = cam.aspect.max(0.2);

    let (ndc_x, ndc_y) = match cam.render_mode {
        1 => {
            // Equidistant
            let theta = d_cam[2].clamp(-1.0, 1.0).acos();
            if theta > PI * 0.98 {
                return None;
            }
            let r = theta / half_fov.max(1e-5);
            let xy = d_cam[0].hypot(d_cam[1]);
            if xy > 1e-6 {
                ((r * d_cam[0] / xy) / asp, r * d_cam[1] / xy)
            } else {
                (0.0, 0.0)
            }
        }
        2 => {
            // Stereographic
            let denom = 1.0 + d_cam[2];
            if denom <= 1e-3 {
                return None;
            }
            let scale = (half_fov * 0.5).tan().max(1e-5);
            let px = d_cam[0] / denom;
            let py = d_cam[1] / denom;
            (px / (asp * scale), py / scale)
        }
        _ => {
            // General Perspective
            let ez = cam.eyez.clamp(0.0, 1.0);
            if ez <= 1e-6 {
                if d_cam[2] <= 0.04 {
                    return None;
                }
                let tan_y = half_fov.min(78.0_f32.to_radians()).tan().max(1e-5);
                (
                    (d_cam[0] / d_cam[2]) / (tan_y * asp),
                    (d_cam[1] / d_cam[2]) / tan_y,
                )
            } else {
                let denom = d_cam[2] + ez;
                if denom <= 0.02 {
                    return None;
                }
                let (sh, ch) = half_fov.sin_cos();
                let scale_y = (sh / (ch + ez).max(1e-5)).max(1e-5);
                (
                    d_cam[0] / (denom * scale_y * asp),
                    d_cam[1] / (denom * scale_y),
                )
            }
        }
    };

    let u = 0.5 * (ndc_x + 1.0);
    let v = 0.5 * (ndc_y + 1.0);
    if !u.is_finite() || !v.is_finite() {
        return None;
    }
    Some((u, v))
}

/// 在 `SO(3)` 空间闭式求解构图相机姿态 `(cam_yaw_deg, cam_pitch_deg)`，
/// 使球面主体方向 `(subj_yaw_deg, subj_pitch_deg)` 精确落在指定构图位置（居中 / 左三分 / 右三分）。
#[must_use]
pub fn solve_framing_camera_angles(
    subj_yaw_deg: f32,
    subj_pitch_deg: f32,
    framing: SubjectFramingMode,
    fov_deg: f32,
    aspect: f32,
    render_mode: i32,
    eyez: f32,
) -> (f32, f32) {
    if framing == SubjectFramingMode::Center || render_mode >= 3 {
        return (
            wrap_angle_180(subj_yaw_deg),
            subj_pitch_deg.clamp(-89.0, 89.0),
        );
    }

    let (u_t, v_t) = framing.target_uv();
    let d_cam = unproject_cam_ray(u_t, v_t, fov_deg, aspect, render_mode, eyez);
    let p = yaw_pitch_deg_to_dir(subj_yaw_deg, subj_pitch_deg);

    // 解 R_pitch(theta) * d_cam 的 y 分量等于 p[1]：
    // p[1] = cos(theta)*d_y - sin(theta)*d_z = r_yz * sin(phi_0 - theta)
    let r_yz = d_cam[1].hypot(d_cam[2]).max(1e-6);
    let sin_arg = (p[1] / r_yz).clamp(-0.9999, 0.9999);
    let theta = d_cam[1].atan2(d_cam[2]) - sin_arg.asin();
    let (st, ct) = theta.sin_cos();
    let d2_x = d_cam[0];
    let d2_z = d_cam[1] * st + d_cam[2] * ct;

    let cam_yaw = if p[0].hypot(p[2]) > 1e-4 && d2_x.hypot(d2_z) > 1e-4 {
        (p[0].atan2(p[2]) - d2_x.atan2(d2_z)).to_degrees()
    } else {
        subj_yaw_deg
    };
    let cam_pitch = theta.to_degrees().clamp(-89.0, 89.0);
    (wrap_angle_180(cam_yaw), cam_pitch)
}

/// 将球面主体 `(yaw, pitch, ang_w, ang_h)` 重投影回当前视口屏幕框。
#[must_use]
pub fn project_subject_to_box(
    subj_yaw_deg: f32,
    subj_pitch_deg: f32,
    ang_w_rad: f32,
    ang_h_rad: f32,
    confidence: f32,
    cam: ViewportCamera,
) -> ProjectedSubjectBox {
    let center_dir = yaw_pitch_deg_to_dir(subj_yaw_deg, subj_pitch_deg);
    let Some((cu, cv)) = project_sphere_to_viewport_uv(center_dir, cam) else {
        return ProjectedSubjectBox::default();
    };
    if !(-0.25..=1.25).contains(&cu) || !(-0.25..=1.25).contains(&cv) {
        return ProjectedSubjectBox::default();
    }

    let (e1, e2) = build_tangent_basis(center_dir);
    let hw = (ang_w_rad * 0.5).clamp(0.015, 0.95).tan();
    let hh = (ang_h_rad * 0.5).clamp(0.015, 0.95).tan();
    let corners = [
        normalize3([
            center_dir[0] - hw * e1[0] - hh * e2[0],
            center_dir[1] - hw * e1[1] - hh * e2[1],
            center_dir[2] - hw * e1[2] - hh * e2[2],
        ]),
        normalize3([
            center_dir[0] + hw * e1[0] - hh * e2[0],
            center_dir[1] + hw * e1[1] - hh * e2[1],
            center_dir[2] + hw * e1[2] - hh * e2[2],
        ]),
        normalize3([
            center_dir[0] - hw * e1[0] + hh * e2[0],
            center_dir[1] - hw * e1[1] + hh * e2[1],
            center_dir[2] - hw * e1[2] + hh * e2[2],
        ]),
        normalize3([
            center_dir[0] + hw * e1[0] + hh * e2[0],
            center_dir[1] + hw * e1[1] + hh * e2[1],
            center_dir[2] + hw * e1[2] + hh * e2[2],
        ]),
    ];

    let mut min_u = f32::INFINITY;
    let mut max_u = f32::NEG_INFINITY;
    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    let mut valid_cnt = 0usize;

    for c_opt in corners {
        let Some(c_dir) = c_opt else { continue };
        if let Some((mut u, v)) = project_sphere_to_viewport_uv(c_dir, cam) {
            // 等距模式跨 u = 0/1 接缝时对齐到中心 cu 附近
            if cam.render_mode == 3 || cam.render_mode == 4 {
                if u - cu > 0.5 {
                    u -= 1.0;
                } else if cu - u > 0.5 {
                    u += 1.0;
                }
            }
            min_u = min_u.min(u);
            max_u = max_u.max(u);
            min_v = min_v.min(v);
            max_v = max_v.max(v);
            valid_cnt += 1;
        }
    }

    let (bw, bh) = if valid_cnt >= 2 && max_u > min_u && max_v > min_v {
        (
            (max_u - min_u).clamp(0.03, 0.92),
            (max_v - min_v).clamp(0.03, 0.92),
        )
    } else {
        let fov_rad = cam.fov_deg.clamp(15.0, 165.0).to_radians();
        let est_h = (ang_h_rad / fov_rad).clamp(0.05, 0.85);
        let est_w = (ang_w_rad / (fov_rad * cam.aspect.max(0.2))).clamp(0.05, 0.85);
        (est_w, est_h)
    };

    let x0 = (cu - bw * 0.5).clamp(0.0, 1.0 - bw);
    let y0 = (cv - bh * 0.5).clamp(0.0, 1.0 - bh);
    ProjectedSubjectBox {
        visible: true,
        x: x0,
        y: y0,
        width: bw,
        height: bh,
        confidence: confidence.clamp(0.0, 1.0),
    }
}

/// 从用户视口框选矩形解算初始球面主体方向与精确球面角宽高 `(dir, ang_w_rad, ang_h_rad)`。
#[must_use]
pub fn box_uv_to_spherical_target(
    u0: f32,
    v0: f32,
    u1: f32,
    v1: f32,
    cam: ViewportCamera,
) -> ([f32; 3], f32, f32) {
    let lx = u0.min(u1).clamp(0.0, 1.0);
    let rx = u0.max(u1).clamp(0.0, 1.0);
    let ty = v0.min(v1).clamp(0.0, 1.0);
    let by = v0.max(v1).clamp(0.0, 1.0);
    let cu = 0.5 * (lx + rx);
    let cv = 0.5 * (ty + by);

    let center = unproject_viewport_uv(cu, cv, cam);
    let left_r = unproject_viewport_uv(lx, cv, cam);
    let right_r = unproject_viewport_uv(rx, cv, cam);
    let top_r = unproject_viewport_uv(cu, ty, cam);
    let bot_r = unproject_viewport_uv(cu, by, cam);

    let ang_w = (dot3(left_r, center).clamp(-1.0, 1.0).acos()
        + dot3(right_r, center).clamp(-1.0, 1.0).acos())
    .clamp(0.06, 1.45);
    let ang_h = (dot3(top_r, center).clamp(-1.0, 1.0).acos()
        + dot3(bot_r, center).clamp(-1.0, 1.0).acos())
    .clamp(0.06, 1.45);

    (center, ang_w, ang_h)
}

/// 为球面单位方向 `p` 构造局部右手正交切平面基 `(e1=右/东, e2=下/南)`。
#[inline]
pub(crate) fn build_tangent_basis(p: [f32; 3]) -> ([f32; 3], [f32; 3]) {
    // 常规情况用世界重力下方向 (0, +1, 0) 定义切平面竖轴，保证跟踪窗与地平线水平对齐；
    // 靠近正天顶/天底（|p_y| > 0.96）时自动切向世界 +Z 避免奇异。
    let ref_down = if p[1].abs() < 0.96 {
        [0.0_f32, 1.0, 0.0]
    } else {
        [0.0_f32, 0.0, 1.0]
    };
    let e1 = normalize3(cross3(ref_down, p)).unwrap_or([1.0, 0.0, 0.0]);
    let e2 = normalize3(cross3(p, e1)).unwrap_or([0.0, 1.0, 0.0]);
    (e1, e2)
}

// ============================================================================
// 轻量化 Radix-2 2D FFT（N = 32，纯 Rust 零依赖）
// ============================================================================

#[derive(Clone, Copy, Default)]
struct C32 {
    re: f32,
    im: f32,
}

impl C32 {
    #[inline(always)]
    fn new(re: f32, im: f32) -> Self {
        Self { re, im }
    }
    #[inline(always)]
    fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        Self {
            re: self.re * rhs.re - self.im * rhs.im,
            im: self.re * rhs.im + self.im * rhs.re,
        }
    }
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        Self {
            re: self.re + rhs.re,
            im: self.im + rhs.im,
        }
    }
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        Self {
            re: self.re - rhs.re,
            im: self.im - rhs.im,
        }
    }
    #[inline(always)]
    fn norm_sq(self) -> f32 {
        self.re * self.re + self.im * self.im
    }
}

/// 长度为 32 的原地一维基-2 Cooley-Tukey FFT。
fn fft_1d_32(buf: &mut [C32; GRID_N], inverse: bool) {
    // 5-bit 位反转置换
    for i in 0..GRID_N {
        let j = (i as u8).reverse_bits() >> 3;
        let ju = j as usize;
        if i < ju {
            buf.swap(i, ju);
        }
    }
    let sign = if inverse { 1.0_f32 } else { -1.0_f32 };
    let mut len = 2usize;
    while len <= GRID_N {
        let half = len >> 1;
        let ang = sign * TAU / (len as f32);
        let (w_step_im, w_step_re) = ang.sin_cos();
        let mut start = 0usize;
        while start < GRID_N {
            let mut w_re = 1.0_f32;
            let mut w_im = 0.0_f32;
            for k in 0..half {
                let u = buf[start + k];
                let t = buf[start + k + half].mul(C32::new(w_re, w_im));
                buf[start + k] = u.add(t);
                buf[start + k + half] = u.sub(t);
                let next_re = w_re * w_step_re - w_im * w_step_im;
                let next_im = w_re * w_step_im + w_im * w_step_re;
                w_re = next_re;
                w_im = next_im;
            }
            start += len;
        }
        len <<= 1;
    }
    if inverse {
        let inv_n = 1.0_f32 / (GRID_N as f32);
        for c in buf.iter_mut() {
            c.re *= inv_n;
            c.im *= inv_n;
        }
    }
}

/// `32×32` 实数输入二维正 FFT。
fn fft2_real(input: &[f32; GRID_AREA], out: &mut [C32; GRID_AREA]) {
    let mut line = [C32::default(); GRID_N];
    for y in 0..GRID_N {
        let row = y * GRID_N;
        for x in 0..GRID_N {
            line[x] = C32::new(input[row + x], 0.0);
        }
        fft_1d_32(&mut line, false);
        out[row..row + GRID_N].copy_from_slice(&line);
    }
    for x in 0..GRID_N {
        for y in 0..GRID_N {
            line[y] = out[y * GRID_N + x];
        }
        fft_1d_32(&mut line, false);
        for y in 0..GRID_N {
            out[y * GRID_N + x] = line[y];
        }
    }
}

/// `32×32` 二维逆 FFT，返回实部响应图。
fn ifft2_to_real(input: &[C32; GRID_AREA], out: &mut [f32; GRID_AREA]) {
    let mut tmp = *input;
    let mut line = [C32::default(); GRID_N];
    for y in 0..GRID_N {
        let row = y * GRID_N;
        line.copy_from_slice(&tmp[row..row + GRID_N]);
        fft_1d_32(&mut line, true);
        tmp[row..row + GRID_N].copy_from_slice(&line);
    }
    for x in 0..GRID_N {
        for y in 0..GRID_N {
            line[y] = tmp[y * GRID_N + x];
        }
        fft_1d_32(&mut line, true);
        for y in 0..GRID_N {
            out[y * GRID_N + x] = line[y].re;
        }
    }
}

// ============================================================================
// 双模型 Staple 球面主体跟踪器（11ch HOG+Lab DCF + 16³ 颜色直方图 + 3 尺度）
// ============================================================================

/// 帧像素源抽象：同时支持「原生 8K P010 双目直采」（前向跟踪，全分辨率无损）与
/// 「1024×512 等距 RGB8 缓存帧」（后向分块 GOP 跟踪，低内存零重复解码），以及单测合成球面。
pub trait SphericalImageSource {
    /// 采样指定 EIS 稳定世界系 3D 单位射线处的线性化 sRGB `[0..255]`。
    fn sample_rgb(&self, world_dir: [f32; 3]) -> [f32; 3];
}

/// 64×64 切平面局部图像（RGB8）。
struct TangentPatch {
    rgb: [[f32; 3]; PATCH_PIXELS * PATCH_PIXELS],
}

impl TangentPatch {
    fn sample_from<S: SphericalImageSource>(
        src: &S,
        center: [f32; 3],
        search_w_rad: f32,
        search_h_rad: f32,
    ) -> Self {
        let (e1, e2) = build_tangent_basis(center);
        let half_tan_x = (search_w_rad * 0.5).clamp(0.08, 1.32).tan();
        let half_tan_y = (search_h_rad * 0.5).clamp(0.08, 1.32).tan();
        let mut rgb = [[0.0_f32; 3]; PATCH_PIXELS * PATCH_PIXELS];
        let inv_n = 1.0_f32 / (PATCH_PIXELS as f32);

        for y in 0..PATCH_PIXELS {
            let ny = ((y as f32 + 0.5) * inv_n * 2.0 - 1.0) * half_tan_y;
            let row = y * PATCH_PIXELS;
            for x in 0..PATCH_PIXELS {
                let nx = ((x as f32 + 0.5) * inv_n * 2.0 - 1.0) * half_tan_x;
                let dir = normalize3([
                    center[0] + nx * e1[0] + ny * e2[0],
                    center[1] + nx * e1[1] + ny * e2[1],
                    center[2] + nx * e1[2] + ny * e2[2],
                ])
                .unwrap_or(center);
                rgb[row + x] = src.sample_rgb(dir);
            }
        }
        Self { rgb }
    }
}

/// 360° 球面任意主体跟踪器状态机（双模型 Anchor + Online DCF + Staple 颜色模型）。
pub struct SphericalSubjectTracker {
    center: [f32; 3],
    vel: [f32; 3],
    ang_w: f32,
    ang_h: f32,
    init_ang_w: f32,
    init_ang_h: f32,
    hann: [f32; GRID_AREA],
    gauss_fft: [C32; GRID_AREA],
    anchor_num: Box<[[C32; GRID_AREA]; FEAT_CHANNELS]>,
    anchor_den: Box<[f32; GRID_AREA]>,
    online_num: Box<[[C32; GRID_AREA]; FEAT_CHANNELS]>,
    online_den: Box<[f32; GRID_AREA]>,
    fg_hist: Box<[f32; HIST_TOTAL]>,
    bg_hist: Box<[f32; HIST_TOTAL]>,
    p_obj: Box<[f32; HIST_TOTAL]>,
    lost_streak: u32,
}

impl SphericalSubjectTracker {
    /// 在锚点帧使用初始球面方向 `center` 与角尺寸 `(ang_w, ang_h)` 初始化跟踪器。
    pub fn initialize<S: SphericalImageSource>(
        src: &S,
        center: [f32; 3],
        ang_w: f32,
        ang_h: f32,
    ) -> Self {
        let center = normalize3(center).unwrap_or([0.0, 0.0, 1.0]);
        let ang_w = ang_w.clamp(0.06, 1.45);
        let ang_h = ang_h.clamp(0.06, 1.45);

        // 1. 预计算 2D Hann 窗
        let mut hann = [0.0_f32; GRID_AREA];
        for y in 0..GRID_N {
            let wy = 0.5 * (1.0 - (TAU * (y as f32) / ((GRID_N - 1) as f32)).cos());
            for x in 0..GRID_N {
                let wx = 0.5 * (1.0 - (TAU * (x as f32) / ((GRID_N - 1) as f32)).cos());
                hann[y * GRID_N + x] = wx * wy;
            }
        }

        // 2. 预计算周期高斯理想响应的 2D FFT（峰值在 (0, 0)）
        let sigma = 1.85_f32;
        let inv_2s2 = 0.5 / (sigma * sigma);
        let mut gauss = [0.0_f32; GRID_AREA];
        for y in 0..GRID_N {
            let dy = if y <= GRID_N / 2 {
                y as f32
            } else {
                y as f32 - GRID_N as f32
            };
            for x in 0..GRID_N {
                let dx = if x <= GRID_N / 2 {
                    x as f32
                } else {
                    x as f32 - GRID_N as f32
                };
                gauss[y * GRID_N + x] = (-(dx * dx + dy * dy) * inv_2s2).exp();
            }
        }
        let mut gauss_fft = [C32::default(); GRID_AREA];
        fft2_real(&gauss, &mut gauss_fft);

        let mut tracker = Self {
            center,
            vel: [0.0, 0.0, 0.0],
            ang_w,
            ang_h,
            init_ang_w: ang_w,
            init_ang_h: ang_h,
            hann,
            gauss_fft,
            anchor_num: Box::new([[C32::default(); GRID_AREA]; FEAT_CHANNELS]),
            anchor_den: Box::new([0.0_f32; GRID_AREA]),
            online_num: Box::new([[C32::default(); GRID_AREA]; FEAT_CHANNELS]),
            online_den: Box::new([0.0_f32; GRID_AREA]),
            fg_hist: Box::new([0.0_f32; HIST_TOTAL]),
            bg_hist: Box::new([0.0_f32; HIST_TOTAL]),
            p_obj: Box::new([0.5_f32; HIST_TOTAL]),
            lost_streak: 0,
        };

        let (sw, sh) = tracker.search_window_angles(ang_w, ang_h);
        let patch = TangentPatch::sample_from(src, center, sw, sh);
        let feats_fft = tracker.extract_features_fft(&patch);
        tracker.init_filter_from_fft(&feats_fft);
        tracker.update_color_model(&patch, 1.0);
        tracker
    }

    #[inline]
    fn search_window_angles(&self, aw: f32, ah: f32) -> (f32, f32) {
        let sw = (aw * SEARCH_SCALE).clamp(0.36, 1.75);
        let sh = (ah * SEARCH_SCALE).clamp(0.36, 1.75);
        (sw, sh)
    }

    #[inline]
    fn color_bin(rgb: [f32; 3]) -> usize {
        let r = ((rgb[0].clamp(0.0, 255.0) as usize) >> 4).min(15);
        let g = ((rgb[1].clamp(0.0, 255.0) as usize) >> 4).min(15);
        let b = ((rgb[2].clamp(0.0, 255.0) as usize) >> 4).min(15);
        (r << 8) | (g << 4) | b
    }

    /// 提取 `32×32 × 11` 通道（8-bin 归一化梯度方向 HOG + 3 通道拮抗色度）并做 2D FFT。
    fn extract_features_fft(&self, patch: &TangentPatch) -> Box<[[C32; GRID_AREA]; FEAT_CHANNELS]> {
        let mut cells = Box::new([[0.0_f32; GRID_AREA]; FEAT_CHANNELS]);

        // 计算 64×64 灰度图与色度图
        let mut luma = [0.0_f32; PATCH_PIXELS * PATCH_PIXELS];
        for (i, &px) in patch.rgb.iter().enumerate() {
            luma[i] = (0.299 * px[0] + 0.587 * px[1] + 0.114 * px[2]) * (1.0 / 255.0);
        }

        // 每 2×2 像素聚合成一个 32×32 单元
        for cy in 0..GRID_N {
            for cx in 0..GRID_N {
                let c_idx = cy * GRID_N + cx;
                let mut hog = [0.0_f32; 8];
                let mut sum_l = 0.0_f32;
                let mut sum_rg = 0.0_f32;
                let mut sum_yb = 0.0_f32;

                for dy in 0..2usize {
                    let py = cy * 2 + dy;
                    let ym = py.saturating_sub(1);
                    let yp = (py + 1).min(PATCH_PIXELS - 1);
                    for dx in 0..2usize {
                        let px = cx * 2 + dx;
                        let xm = px.saturating_sub(1);
                        let xp = (px + 1).min(PATCH_PIXELS - 1);

                        let gx = luma[py * PATCH_PIXELS + xp] - luma[py * PATCH_PIXELS + xm];
                        let gy = luma[yp * PATCH_PIXELS + px] - luma[ym * PATCH_PIXELS + px];
                        let mag = gx.hypot(gy);
                        if mag > 1e-5 {
                            let mut ang = gy.atan2(gx);
                            if ang < 0.0 {
                                ang += PI;
                            }
                            let fbin = (ang / PI) * 8.0;
                            let b0 = (fbin.floor() as usize) & 7;
                            let b1 = (b0 + 1) & 7;
                            let frac = fbin - fbin.floor();
                            hog[b0] += mag * (1.0 - frac);
                            hog[b1] += mag * frac;
                        }

                        let rgb = patch.rgb[py * PATCH_PIXELS + px];
                        let r = rgb[0] * (1.0 / 255.0);
                        let g = rgb[1] * (1.0 / 255.0);
                        let b = rgb[2] * (1.0 / 255.0);
                        sum_l += (0.299 * r + 0.587 * g + 0.114 * b) - 0.5;
                        sum_rg += (r - g) * 0.707;
                        sum_yb += (0.5 * (r + g) - b) * 0.816;
                    }
                }

                // L2-Hys 单元归一化：对曝光变化与阴影完全鲁棒
                let hog_norm = (hog.iter().map(|v| v * v).sum::<f32>() + 1e-4).sqrt();
                let inv_h = hog_norm.recip();
                let w = self.hann[c_idx];
                for k in 0..8 {
                    cells[k][c_idx] = (hog[k] * inv_h).min(0.45) * w;
                }
                cells[8][c_idx] = (sum_l * 0.25) * w * 0.55;
                cells[9][c_idx] = (sum_rg * 0.25) * w * 0.85;
                cells[10][c_idx] = (sum_yb * 0.25) * w * 0.85;
            }
        }

        let mut out = Box::new([[C32::default(); GRID_AREA]; FEAT_CHANNELS]);
        for c in 0..FEAT_CHANNELS {
            fft2_real(&cells[c], &mut out[c]);
        }
        out
    }

    fn init_filter_from_fft(&mut self, feats: &[[C32; GRID_AREA]; FEAT_CHANNELS]) {
        for i in 0..GRID_AREA {
            let mut energy = 0.0_f32;
            for c in 0..FEAT_CHANNELS {
                let f = feats[c][i];
                energy += f.norm_sq();
                // H_c = G * conj(F_train) / (sum |F|^2 + lambda)
                let num = self.gauss_fft[i].mul(f.conj());
                self.anchor_num[c][i] = num;
                self.online_num[c][i] = num;
            }
            self.anchor_den[i] = energy;
            self.online_den[i] = energy;
        }
    }

    fn update_online_filter(&mut self, feats: &[[C32; GRID_AREA]; FEAT_CHANNELS], lr: f32) {
        let keep = 1.0 - lr;
        for i in 0..GRID_AREA {
            let mut energy = 0.0_f32;
            for c in 0..FEAT_CHANNELS {
                let f = feats[c][i];
                energy += f.norm_sq();
                let new_num = self.gauss_fft[i].mul(f.conj());
                let cur = self.online_num[c][i];
                self.online_num[c][i] = C32::new(
                    keep * cur.re + lr * new_num.re,
                    keep * cur.im + lr * new_num.im,
                );
            }
            self.online_den[i] = keep * self.online_den[i] + lr * energy;
        }
    }

    fn update_color_model(&mut self, patch: &TangentPatch, lr: f32) {
        // 目标位于中心 1/2.6 ≈ 38.5%（像素 [20..44)），背景为外环 [4..60) \ [16..48)
        let mut fg = [0.0_f32; HIST_TOTAL];
        let mut bg = [0.0_f32; HIST_TOTAL];
        let mut fg_cnt = 0.0_f32;
        let mut bg_cnt = 0.0_f32;

        for y in 4..(PATCH_PIXELS - 4) {
            let in_fg_y = (20..44).contains(&y);
            let in_margin_y = (16..48).contains(&y);
            let row = y * PATCH_PIXELS;
            for x in 4..(PATCH_PIXELS - 4) {
                let in_fg_x = (20..44).contains(&x);
                let in_margin_x = (16..48).contains(&x);
                let bin = Self::color_bin(patch.rgb[row + x]);
                if in_fg_x && in_fg_y {
                    fg[bin] += 1.0;
                    fg_cnt += 1.0;
                } else if !(in_margin_x && in_margin_y) {
                    bg[bin] += 1.0;
                    bg_cnt += 1.0;
                }
            }
        }
        let inv_fg = fg_cnt.max(1.0).recip();
        let inv_bg = bg_cnt.max(1.0).recip();
        let keep = 1.0 - lr;
        for b in 0..HIST_TOTAL {
            self.fg_hist[b] = keep * self.fg_hist[b] + lr * (fg[b] * inv_fg);
            self.bg_hist[b] = keep * self.bg_hist[b] + lr * (bg[b] * inv_bg);
            let pf = self.fg_hist[b];
            let pb = self.bg_hist[b];
            self.p_obj[b] = (pf + 2e-4) / (pf + pb + 4e-4);
        }
    }

    /// 评估单个候选中心与角尺度下的双模型 DCF 响应图（同时输出响应图、峰值与 PSR）。
    fn eval_dcf_response(
        &self,
        feats: &[[C32; GRID_AREA]; FEAT_CHANNELS],
        anchor_weight: f32,
    ) -> ([f32; GRID_AREA], f32, f32, usize, usize) {
        const LAMBDA: f32 = 0.015;
        let online_weight = 1.0 - anchor_weight;
        let mut resp_fft = [C32::default(); GRID_AREA];

        for i in 0..GRID_AREA {
            let mut sum_on = C32::default();
            let mut sum_an = C32::default();
            for c in 0..FEAT_CHANNELS {
                let f = feats[c][i];
                sum_on = sum_on.add(self.online_num[c][i].mul(f));
                sum_an = sum_an.add(self.anchor_num[c][i].mul(f));
            }
            let inv_on = (self.online_den[i] + LAMBDA).recip();
            let inv_an = (self.anchor_den[i] + LAMBDA).recip();
            resp_fft[i] = C32::new(
                online_weight * sum_on.re * inv_on + anchor_weight * sum_an.re * inv_an,
                online_weight * sum_on.im * inv_on + anchor_weight * sum_an.im * inv_an,
            );
        }

        let mut resp = [0.0_f32; GRID_AREA];
        ifft2_to_real(&resp_fft, &mut resp);

        let mut best_val = f32::NEG_INFINITY;
        let mut best_x = 0usize;
        let mut best_y = 0usize;
        for y in 0..GRID_N {
            for x in 0..GRID_N {
                let v = resp[y * GRID_N + x];
                if v > best_val {
                    best_val = v;
                    best_x = x;
                    best_y = y;
                }
            }
        }

        // 计算峰旁瓣比 PSR（剔除峰值周围 5×5 邻域）
        let mut sum = 0.0_f64;
        let mut sum_sq = 0.0_f64;
        let mut cnt = 0usize;
        for y in 0..GRID_N {
            let dy = (y as i32 - best_y as i32).abs();
            let dy = dy.min(GRID_N as i32 - dy);
            for x in 0..GRID_N {
                let dx = (x as i32 - best_x as i32).abs();
                let dx = dx.min(GRID_N as i32 - dx);
                if dx <= 2 && dy <= 2 {
                    continue;
                }
                let v = f64::from(resp[y * GRID_N + x]);
                sum += v;
                sum_sq += v * v;
                cnt += 1;
            }
        }
        let mean = sum / (cnt.max(1) as f64);
        let var = (sum_sq / (cnt.max(1) as f64) - mean * mean).max(1e-8);
        let psr = ((f64::from(best_val) - mean) / var.sqrt()) as f32;
        (resp, best_val, psr, best_x, best_y)
    }

    /// 用积分图在 `O(1)`/位置上计算 Staple 颜色前景得分图（与 FFT 位移约定对齐）。
    fn eval_color_score_map(&self, patch: &TangentPatch) -> [f32; GRID_AREA] {
        // 先聚合成 32×32 像素前景概率图并建积分图 (33×33)
        let mut sat = [[0.0_f32; GRID_N + 1]; GRID_N + 1];
        for cy in 0..GRID_N {
            let mut row_acc = 0.0_f32;
            for cx in 0..GRID_N {
                let mut p = 0.0_f32;
                for dy in 0..2 {
                    let r = (cy * 2 + dy) * PATCH_PIXELS;
                    for dx in 0..2 {
                        p += self.p_obj[Self::color_bin(patch.rgb[r + cx * 2 + dx])];
                    }
                }
                row_acc += p * 0.25;
                sat[cy + 1][cx + 1] = sat[cy][cx + 1] + row_acc;
            }
        }

        // 目标尺寸约占 12×12 网格单元（半宽 half_box = 6）
        let half_box = 6i32;
        let box_area = ((half_box * 2) * (half_box * 2)) as f32;
        let mut scores = [0.5_f32; GRID_AREA];
        let center_c = (GRID_N / 2) as i32;

        for y in 0..GRID_N {
            let sy = if y <= GRID_N / 2 {
                y as i32
            } else {
                y as i32 - GRID_N as i32
            };
            let cy = center_c + sy;
            let y0 = (cy - half_box).clamp(0, GRID_N as i32) as usize;
            let y1 = (cy + half_box).clamp(0, GRID_N as i32) as usize;
            for x in 0..GRID_N {
                let sx = if x <= GRID_N / 2 {
                    x as i32
                } else {
                    x as i32 - GRID_N as i32
                };
                let cx = center_c + sx;
                let x0 = (cx - half_box).clamp(0, GRID_N as i32) as usize;
                let x1 = (cx + half_box).clamp(0, GRID_N as i32) as usize;
                let area = ((x1 - x0) * (y1 - y0)) as f32;
                if area >= box_area * 0.5 {
                    let s = sat[y1][x1] - sat[y0][x1] - sat[y1][x0] + sat[y0][x0];
                    scores[y * GRID_N + x] = s / area;
                }
            }
        }
        scores
    }

    /// 把局部网格偏移 `(dx_cells, dy_cells)` 投影回球面新单位方向。
    fn shift_center_on_sphere(
        center: [f32; 3],
        search_w_rad: f32,
        search_h_rad: f32,
        dx_cells: f32,
        dy_cells: f32,
    ) -> [f32; 3] {
        let (e1, e2) = build_tangent_basis(center);
        let half_tan_x = (search_w_rad * 0.5).clamp(0.08, 1.32).tan();
        let half_tan_y = (search_h_rad * 0.5).clamp(0.08, 1.32).tan();
        let nx = (dx_cells / (GRID_N as f32 * 0.5)) * half_tan_x;
        let ny = (dy_cells / (GRID_N as f32 * 0.5)) * half_tan_y;
        normalize3([
            center[0] + nx * e1[0] + ny * e2[0],
            center[1] + nx * e1[1] + ny * e2[1],
            center[2] + nx * e1[2] + ny * e2[2],
        ])
        .unwrap_or(center)
    }

    /// 在下一帧上执行定位、3 尺度微调、遮挡重捕获与在线模型更新，返回球面观测结果。
    pub fn track_step<S: SphericalImageSource>(
        &mut self,
        src: &S,
        frame: usize,
    ) -> SubjectObservation {
        // 1. 阻尼恒角速度预测（遮挡连续期间自动衰减速度防止飞出视野）
        let damp = if self.lost_streak == 0 { 0.65 } else { 0.35 };
        let pred_center = normalize3([
            self.center[0] + self.vel[0] * damp,
            self.center[1] + self.vel[1] * damp,
            self.center[2] + self.vel[2] * damp,
        ])
        .unwrap_or(self.center);

        let (sw, sh) = self.search_window_angles(self.ang_w, self.ang_h);
        let patch = TangentPatch::sample_from(src, pred_center, sw, sh);
        let feats = self.extract_features_fft(&patch);
        let (dcf_map, dcf_peak, mut psr, _, _) = self.eval_dcf_response(&feats, 0.35);
        let color_map = self.eval_color_score_map(&patch);

        // 融合 DCF 响应与 Staple 颜色前景得分，并在合法平移半径 [-11, +11] 内寻找最优峰值
        let mut combined = [0.0_f32; GRID_AREA];
        let mut best_score = f32::NEG_INFINITY;
        let mut best_x = 0usize;
        let mut best_y = 0usize;
        let inv_peak = dcf_peak.abs().max(0.08).recip();

        for y in 0..GRID_N {
            let sy = if y <= GRID_N / 2 {
                y as i32
            } else {
                y as i32 - GRID_N as i32
            };
            for x in 0..GRID_N {
                let sx = if x <= GRID_N / 2 {
                    x as i32
                } else {
                    x as i32 - GRID_N as i32
                };
                let idx = y * GRID_N + x;
                let dcf_n = dcf_map[idx] * inv_peak;
                let col_n = (color_map[idx] - 0.5) * 1.1;
                let sc = 0.78 * dcf_n + 0.22 * col_n;
                combined[idx] = sc;
                if sx.abs() <= 11 && sy.abs() <= 11 && sc > best_score {
                    best_score = sc;
                    best_x = x;
                    best_y = y;
                }
            }
        }

        // 亚像素二次抛物线插值精化
        let sub_offset = |p: usize, is_x: bool| -> f32 {
            let pm = (p + GRID_N - 1) & (GRID_N - 1);
            let pp = (p + 1) & (GRID_N - 1);
            let (vm, v0, vp) = if is_x {
                (
                    combined[best_y * GRID_N + pm],
                    combined[best_y * GRID_N + p],
                    combined[best_y * GRID_N + pp],
                )
            } else {
                (
                    combined[pm * GRID_N + best_x],
                    combined[p * GRID_N + best_x],
                    combined[pp * GRID_N + best_x],
                )
            };
            let denom = vm - 2.0 * v0 + vp;
            if denom.abs() > 1e-6 {
                (0.5 * (vm - vp) / denom).clamp(-0.5, 0.5)
            } else {
                0.0
            }
        };

        let mut dx_cells = if best_x <= GRID_N / 2 {
            best_x as f32
        } else {
            best_x as f32 - GRID_N as f32
        } + sub_offset(best_x, true);
        let mut dy_cells = if best_y <= GRID_N / 2 {
            best_y as f32
        } else {
            best_y as f32 - GRID_N as f32
        } + sub_offset(best_y, false);

        let mut best_center = Self::shift_center_on_sphere(pred_center, sw, sh, dx_cells, dy_cells);
        let mut color_at_peak = color_map[best_y * GRID_N + best_x];

        // 2. 低置信度或连续失锁时启动 3×3 广域多偏移重捕获（以永久锚点模型为主导防错锁背景）
        if psr < 4.2 || (self.lost_streak > 0 && psr < 5.2) {
            let (e1, e2) = build_tangent_basis(pred_center);
            let step_x = (sw * 0.45).clamp(0.18, 0.72);
            let step_y = (sh * 0.45).clamp(0.18, 0.72);
            let mut redet_best_psr = psr;
            let mut redet_best_dir = best_center;
            let mut redet_best_color = color_at_peak;

            for oy in -1..=1i32 {
                for ox in -1..=1i32 {
                    if ox == 0 && oy == 0 {
                        continue;
                    }
                    let probe = normalize3([
                        pred_center[0]
                            + (ox as f32 * step_x) * e1[0]
                            + (oy as f32 * step_y) * e2[0],
                        pred_center[1]
                            + (ox as f32 * step_x) * e1[1]
                            + (oy as f32 * step_y) * e2[1],
                        pred_center[2]
                            + (ox as f32 * step_x) * e1[2]
                            + (oy as f32 * step_y) * e2[2],
                    ])
                    .unwrap_or(pred_center);
                    let p_patch = TangentPatch::sample_from(src, probe, sw, sh);
                    let p_feats = self.extract_features_fft(&p_patch);
                    let (_, _, p_psr, px, py) = self.eval_dcf_response(&p_feats, 0.65);
                    if p_psr > redet_best_psr && p_psr >= 5.2 {
                        let c_map = self.eval_color_score_map(&p_patch);
                        let p_col = c_map[py * GRID_N + px];
                        if p_col >= 0.42 {
                            let sx = if px <= GRID_N / 2 {
                                px as f32
                            } else {
                                px as f32 - GRID_N as f32
                            };
                            let sy = if py <= GRID_N / 2 {
                                py as f32
                            } else {
                                py as f32 - GRID_N as f32
                            };
                            redet_best_psr = p_psr;
                            redet_best_color = p_col;
                            redet_best_dir = Self::shift_center_on_sphere(probe, sw, sh, sx, sy);
                            dx_cells = 0.0;
                            dy_cells = 0.0;
                        }
                    }
                }
            }
            if redet_best_psr > psr + 0.8 {
                psr = redet_best_psr;
                best_center = redet_best_dir;
                color_at_peak = redet_best_color;
            }
        }

        // 3. 置信度门控与 3 尺度微调
        let locked = psr >= 4.0 && color_at_peak >= 0.34;
        let confidence = if !locked {
            self.lost_streak = self.lost_streak.saturating_add(1);
            // 遮挡失锁时按阻尼预测滑行并冻结模板更新，不污染外观模型
            self.center = pred_center;
            self.vel = [self.vel[0] * 0.72, self.vel[1] * 0.72, self.vel[2] * 0.72];
            0.0
        } else {
            let prev = self.center;
            let raw_vel = [
                best_center[0] - prev[0],
                best_center[1] - prev[1],
                best_center[2] - prev[2],
            ];
            let step_rad = dot3(prev, best_center).clamp(-1.0, 1.0).acos();
            if self.lost_streak == 0 && step_rad < 0.45 {
                self.vel = [
                    0.55 * self.vel[0] + 0.45 * raw_vel[0],
                    0.55 * self.vel[1] + 0.45 * raw_vel[1],
                    0.55 * self.vel[2] + 0.45 * raw_vel[2],
                ];
            } else {
                self.vel = [0.0, 0.0, 0.0];
            }
            self.center = best_center;
            self.lost_streak = 0;

            // 仅在高置信度时做 3 尺度（0.96× / 1.00× / 1.04×）响应对比与模板更新
            if psr >= 5.8 {
                let mut best_scale = 1.0_f32;
                let (sw0, sh0) = self.search_window_angles(self.ang_w, self.ang_h);
                let center_patch = TangentPatch::sample_from(src, self.center, sw0, sh0);
                let center_feats = self.extract_features_fft(&center_patch);
                let (r0, _, _, _, _) = self.eval_dcf_response(&center_feats, 0.35);
                let mut best_s_resp = r0[0] * 1.008; // 轻微优先保持尺度，防呼吸抖动

                for s_cand in [0.955_f32, 1.045_f32] {
                    let cand_w = (self.ang_w * s_cand)
                        .clamp(self.init_ang_w * 0.35, (self.init_ang_w * 2.8).min(1.45));
                    let cand_h = (self.ang_h * s_cand)
                        .clamp(self.init_ang_h * 0.35, (self.init_ang_h * 2.8).min(1.45));
                    let (sws, shs) = self.search_window_angles(cand_w, cand_h);
                    let sp = TangentPatch::sample_from(src, self.center, sws, shs);
                    let sf = self.extract_features_fft(&sp);
                    let (rs, _, _, _, _) = self.eval_dcf_response(&sf, 0.35);
                    if rs[0] > best_s_resp {
                        best_s_resp = rs[0];
                        best_scale = s_cand;
                    }
                }
                if (best_scale - 1.0).abs() > 1e-3 {
                    let blend_s = 1.0 + (best_scale - 1.0) * 0.25;
                    self.ang_w = (self.ang_w * blend_s)
                        .clamp(self.init_ang_w * 0.35, (self.init_ang_w * 2.8).min(1.45));
                    self.ang_h = (self.ang_h * blend_s)
                        .clamp(self.init_ang_h * 0.35, (self.init_ang_h * 2.8).min(1.45));
                }

                // 高置信锁定且未剧烈跳变时保守更新在线模型（永久锚点 35% 不受影响）
                if psr >= 6.5 && dx_cells.hypot(dy_cells) < 7.0 {
                    self.update_online_filter(&center_feats, 0.045);
                    self.update_color_model(&center_patch, 0.035);
                }
            }

            ((psr - 3.5) / 8.0).clamp(0.15, 1.0)
        };

        let (yaw_deg, pitch_deg) = dir_to_yaw_pitch_deg(self.center);
        SubjectObservation {
            frame,
            yaw_deg,
            pitch_deg,
            ang_w_rad: self.ang_w,
            ang_h_rad: self.ang_h,
            confidence,
        }
    }

    /// 用 CoreML 全类别检测 + Re-ID 校验结果平滑回拉目标位置与尺度，并保守重锚在线 DCF/颜色模型（永久锚点不变）。
    fn reanchor_from_detection<S: SphericalImageSource>(
        &mut self,
        src: &S,
        det_dir: [f32; 3],
        det_ang_w: f32,
        det_ang_h: f32,
        pos_blend: f32,
        model_lr: f32,
    ) {
        let prev = self.center;
        let b = pos_blend.clamp(0.0, 1.0);
        let blended = normalize3([
            prev[0] * (1.0 - b) + det_dir[0] * b,
            prev[1] * (1.0 - b) + det_dir[1] * b,
            prev[2] * (1.0 - b) + det_dir[2] * b,
        ])
        .unwrap_or(det_dir);

        let step_rad = dot3(prev, blended).clamp(-1.0, 1.0).acos();
        if self.lost_streak == 0 && step_rad < 0.45 {
            let rv = [
                blended[0] - prev[0],
                blended[1] - prev[1],
                blended[2] - prev[2],
            ];
            self.vel = [
                0.55 * self.vel[0] + 0.45 * rv[0],
                0.55 * self.vel[1] + 0.45 * rv[1],
                0.55 * self.vel[2] + 0.45 * rv[2],
            ];
        } else {
            self.vel = [0.0, 0.0, 0.0];
        }

        self.center = blended;
        let sz_blend = if self.lost_streak > 0 { 0.65 } else { 0.35 };
        let tgt_w = det_ang_w.clamp(self.init_ang_w * 0.30, (self.init_ang_w * 3.0).min(1.45));
        let tgt_h = det_ang_h.clamp(self.init_ang_h * 0.30, (self.init_ang_h * 3.0).min(1.45));
        self.ang_w = self.ang_w * (1.0 - sz_blend) + tgt_w * sz_blend;
        self.ang_h = self.ang_h * (1.0 - sz_blend) + tgt_h * sz_blend;
        self.lost_streak = 0;

        if model_lr > 1e-3 {
            let (sw, sh) = self.search_window_angles(self.ang_w, self.ang_h);
            let patch = TangentPatch::sample_from(src, self.center, sw, sh);
            let feats = self.extract_features_fft(&patch);
            self.update_online_filter(&feats, model_lr);
            self.update_color_model(&patch, model_lr * 0.85);
        }
    }

    /// CoreML 全类别检测 + 1728-D Re-ID + Staple DCF 混合球面跟踪步进：
    /// - 常规帧以 `<0.5ms` 切平面 Staple DCF 逐帧锁紧；
    /// - 周期性（每 6 步）做 1728-D Re-ID 身份校验，防止同类交错或缓慢漂移；
    /// - 每 12 步或 DCF 置信度偏低/遮挡失锁时调用 YOLO11n + Re-ID 精确拉回边界框，
    ///   连续失锁 >= 3 步时展开全 360°（4×112° 重叠水平环带）神经 Re-ID 重捕获。
    pub fn track_step_hybrid<S: SphericalImageSource>(
        &mut self,
        src: &S,
        frame: usize,
        step_idx: usize,
        coreml: Option<&mut CoreMlTrackingEngine>,
        gallery: Option<&mut ReIdGallery>,
        target_class: Option<u8>,
    ) -> SubjectObservation {
        let mut obs = self.track_step(src, frame);
        let (Some(ml), Some(gal)) = (coreml, gallery) else {
            return obs;
        };

        let periodic_reid = step_idx > 0 && step_idx.is_multiple_of(6);
        let periodic_det = step_idx > 0 && step_idx.is_multiple_of(12);
        let mut drifted = false;

        // 1. 周期性 Re-ID 身份核验（仅 ~1.2ms），检出隐性背景漂移或错锁他人
        if periodic_reid && self.lost_streak == 0 && obs.confidence >= 0.45 {
            if let Some(dcf_emb) =
                ml.extract_reid_from_sphere(src, self.center, self.ang_w, self.ang_h)
            {
                let sim = gal.similarity(&dcf_emb);
                if sim >= 0.62 {
                    gal.try_add_diverse(dcf_emb);
                    obs.confidence = obs.confidence.max(sim.clamp(0.60, 1.0));
                } else if sim < 0.40 {
                    drifted = true;
                }
            }
        }

        // 2. 失锁、低置信度、发现漂移或周期检测帧 -> CoreML 80类检测 + Re-ID 重定位 / 精修框
        let need_det = drifted || self.lost_streak > 0 || obs.confidence < 0.46 || periodic_det;
        if need_det {
            let full_360 = drifted || (self.lost_streak >= 3 && self.lost_streak % 2 == 1);
            if let Some((det, emb, score)) = ml.match_target_on_sphere(
                src,
                self.center,
                self.ang_w,
                self.ang_h,
                target_class,
                gal,
                full_360,
            ) {
                let was_lost = self.lost_streak > 0 || drifted;
                let pos_blend = if was_lost { 1.0 } else { 0.65 };
                let model_lr = if was_lost { 0.28 } else { 0.10 };
                self.reanchor_from_detection(
                    src,
                    det.dir,
                    det.ang_w_rad,
                    det.ang_h_rad,
                    pos_blend,
                    model_lr,
                );
                gal.try_add_diverse(emb);
                let (yaw_deg, pitch_deg) = dir_to_yaw_pitch_deg(self.center);
                obs.yaw_deg = yaw_deg;
                obs.pitch_deg = pitch_deg;
                obs.ang_w_rad = self.ang_w;
                obs.ang_h_rad = self.ang_h;
                obs.confidence = score.clamp(0.55, 1.0);
            } else if drifted {
                // Re-ID 判定已漂移且全 360° 均未找到目标 -> 明确标为遮挡，避免跟随错误背景
                self.lost_streak = self.lost_streak.saturating_add(1);
                obs.confidence = 0.0;
            }
        }

        obs
    }
}

// ============================================================================
// 原生 8K 双目 P010 与后向分块 ERP RGB8 两种球面像素源
// ============================================================================

struct DualP010SphereSource<'a> {
    remap: &'a PanoramaRemap,
    master: &'a P010Buffer,
    slave: &'a P010Buffer,
    orientation: [[f32; 3]; 3],
    bt2020: bool,
    full_range: bool,
}

impl DualP010SphereSource<'_> {
    #[inline]
    fn sample_p010_rgb(&self, buf: &P010Buffer, x: f32, y: f32) -> [f32; 3] {
        let w = buf.width as usize;
        let h = buf.height as usize;
        if w == 0 || h == 0 || buf.luma.is_empty() || buf.chroma.is_empty() {
            return [0.0, 0.0, 0.0];
        }
        let cx = x.clamp(0.0, (w - 1) as f32);
        let cy = y.clamp(0.0, (h - 1) as f32);
        let x0 = cx.floor() as usize;
        let y0 = cy.floor() as usize;
        let x1 = (x0 + 1).min(w - 1);
        let y1 = (y0 + 1).min(h - 1);
        let tx = cx - x0 as f32;
        let ty = cy - y0 as f32;

        let r0 = y0 * w;
        let r1 = y1 * w;
        let y00 = f32::from(buf.luma[r0 + x0] >> 6);
        let y10 = f32::from(buf.luma[r0 + x1] >> 6);
        let y01 = f32::from(buf.luma[r1 + x0] >> 6);
        let y11 = f32::from(buf.luma[r1 + x1] >> 6);
        let y_code = (y00 + (y10 - y00) * tx) * (1.0 - ty) + (y01 + (y11 - y01) * tx) * ty;

        let ch_y = (y0 >> 1).min((h / 2).saturating_sub(1));
        let ch_x = (x0 & !1).min(w.saturating_sub(2));
        let ch_idx = ch_y * w + ch_x;
        let cb_code = f32::from(buf.chroma[ch_idx] >> 6);
        let cr_code = f32::from(buf.chroma[ch_idx + 1] >> 6);

        let yv = if self.full_range {
            y_code / 1023.0
        } else {
            ((y_code - 64.0) / 876.0).clamp(0.0, 1.0)
        };
        let inv_c = if self.full_range {
            1.0 / 1023.0
        } else {
            1.0 / 896.0
        };
        let cb = (cb_code - 512.0) * inv_c;
        let cr = (cr_code - 512.0) * inv_c;
        let (kr, cbg, crg, kb) = if self.bt2020 {
            (1.4746_f32, 0.164_553_f32, 0.571_353_f32, 1.8814_f32)
        } else {
            (1.5748_f32, 0.187_324_f32, 0.468_124_f32, 1.8556_f32)
        };
        [
            (yv + kr * cr).clamp(0.0, 1.0) * 255.0,
            (yv - cbg * cb - crg * cr).clamp(0.0, 1.0) * 255.0,
            (yv + kb * cb).clamp(0.0, 1.0) * 255.0,
        ]
    }
}

impl SphericalImageSource for DualP010SphereSource<'_> {
    #[inline]
    fn sample_rgb(&self, world_dir: [f32; 3]) -> [f32; 3] {
        let a = &self.orientation;
        let rx = a[0][0] * world_dir[0] + a[0][1] * world_dir[1] + a[0][2] * world_dir[2];
        let ry = a[1][0] * world_dir[0] + a[1][1] * world_dir[1] + a[1][2] * world_dir[2];
        let rz = a[2][0] * world_dir[0] + a[2][1] * world_dir[1] + a[2][2] * world_dir[2];

        let lon = rx.atan2(rz);
        let lat = ry.clamp(-1.0, 1.0).asin();
        let u = (lon / TAU + 0.5).rem_euclid(1.0);
        let v = (lat / PI + 0.5).clamp(0.0, 1.0);

        let rw = self.remap.output_width;
        let rh = self.remap.output_height;
        let xi = ((u * rw as f32 - 0.5).round() as i32).rem_euclid(rw as i32) as usize;
        let yi = ((v * rh as f32 - 0.5).round() as i32).clamp(0, rh as i32 - 1) as usize;
        let pt = self.remap.points[yi * rw + xi];

        let mv = (pt.valid & MASTER_VALID) != 0;
        let sv = (pt.valid & SLAVE_VALID) != 0;
        if mv && sv {
            let mw = pt.master_weight;
            let sw = 1.0 - mw;
            let m = self.sample_p010_rgb(self.master, pt.master_x, pt.master_y);
            let s = self.sample_p010_rgb(self.slave, pt.slave_x, pt.slave_y);
            [
                m[0] * mw + s[0] * sw,
                m[1] * mw + s[1] * sw,
                m[2] * mw + s[2] * sw,
            ]
        } else if mv {
            self.sample_p010_rgb(self.master, pt.master_x, pt.master_y)
        } else if sv {
            self.sample_p010_rgb(self.slave, pt.slave_x, pt.slave_y)
        } else {
            [0.0, 0.0, 0.0]
        }
    }
}

/// 缓存好的低内存 2:1 等距柱状 RGB8 球面源（供后向 GOP 分块跟踪与单测复用）。
pub struct ErpRgbSphereSource {
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
}

impl ErpRgbSphereSource {
    /// 从 `DualP010SphereSource` 快速渲染一张 `width × height` 的稳定 RGB8 全景缓存帧。
    fn render_from_p010(src: &DualP010SphereSource<'_>, width: usize, height: usize) -> Self {
        let mut rgb = vec![0u8; width * height * 3];
        let wf = width as f32;
        let hf = height as f32;
        for y in 0..height {
            let lat = -0.5 * PI + (y as f32 + 0.5) / hf * PI;
            let (slat, clat) = lat.sin_cos();
            let row = y * width * 3;
            for x in 0..width {
                let lon = (x as f32 + 0.5) / wf * TAU - PI;
                let (slon, clon) = lon.sin_cos();
                let px = src.sample_rgb([clat * slon, slat, clat * clon]);
                let off = row + x * 3;
                rgb[off] = px[0].clamp(0.0, 255.0) as u8;
                rgb[off + 1] = px[1].clamp(0.0, 255.0) as u8;
                rgb[off + 2] = px[2].clamp(0.0, 255.0) as u8;
            }
        }
        Self { width, height, rgb }
    }
}

impl SphericalImageSource for ErpRgbSphereSource {
    #[inline]
    fn sample_rgb(&self, world_dir: [f32; 3]) -> [f32; 3] {
        let lon = world_dir[0].atan2(world_dir[2]);
        let lat = world_dir[1].clamp(-1.0, 1.0).asin();
        let u = (lon / TAU + 0.5).rem_euclid(1.0);
        let v = (lat / PI + 0.5).clamp(0.0, 1.0);

        let fx = u * self.width as f32 - 0.5;
        let fy = v * self.height as f32 - 0.5;
        let x0 = fx.floor() as i32;
        let y0 = fy.floor() as i32;
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;

        let wi = self.width as i32;
        let hi = self.height as i32;
        let ix0 = x0.rem_euclid(wi) as usize;
        let ix1 = (x0 + 1).rem_euclid(wi) as usize;
        let iy0 = y0.clamp(0, hi - 1) as usize;
        let iy1 = (y0 + 1).clamp(0, hi - 1) as usize;

        let i00 = (iy0 * self.width + ix0) * 3;
        let i10 = (iy0 * self.width + ix1) * 3;
        let i01 = (iy1 * self.width + ix0) * 3;
        let i11 = (iy1 * self.width + ix1) * 3;

        let mut out = [0.0_f32; 3];
        for c in 0..3 {
            let p00 = f32::from(self.rgb[i00 + c]);
            let p10 = f32::from(self.rgb[i10 + c]);
            let p01 = f32::from(self.rgb[i01 + c]);
            let p11 = f32::from(self.rgb[i11 + c]);
            let top = p00 + (p10 - p00) * tx;
            let bot = p01 + (p11 - p01) * tx;
            out[c] = top + (bot - top) * ty;
        }
        out
    }
}

// ============================================================================
// 轨迹构建、零相位 Whittaker 平滑、亚帧 C1 插值与关键帧烘焙
// ============================================================================

/// 连续展开序列的 C1 Catmull-Rom 亚帧插值。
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
    (0.5 * ((2.0 * p1)
        + (-p0 + p2) * tf
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3)) as f32
}

/// 将稀疏的球面主体观测序列拟合为全长 `total_frames` 的连续主体轨迹（自动桥接遮挡段与未跟踪边界）。
#[must_use]
pub fn build_subject_track_from_observations(
    observations: &[SubjectObservation],
    anchor_frame: u32,
    total_frames: u32,
    fps: f32,
    anchor_ang_w: f32,
    anchor_ang_h: f32,
) -> Option<SubjectTrackData> {
    let n = (total_frames as usize).max(2);
    if observations.is_empty() {
        return None;
    }

    let mut sorted = observations.to_vec();
    sorted.sort_by_key(|o| o.frame);
    sorted.dedup_by_key(|o| o.frame);

    let mut locked_count = 0usize;
    let mut conf_arr = vec![0.0_f32; n];
    let mut yaw_y = vec![0.0_f64; n];
    let mut pitch_y = vec![0.0_f64; n];
    let mut aw_y = vec![f64::from(anchor_ang_w); n];
    let mut ah_y = vec![f64::from(anchor_ang_h); n];
    let mut w_arr = vec![0.0_f64; n];
    let mut protected = vec![false; n];

    // 从锚点帧向两侧连续展开偏航角，确保跨越 ±180° 经线零跳变
    let anchor_idx = (anchor_frame as usize).min(n - 1);
    let anchor_pos = sorted
        .iter()
        .position(|o| o.frame >= anchor_idx)
        .unwrap_or(sorted.len() - 1);
    let anchor_obs = sorted[anchor_pos];
    let anchor_yaw = wrap_angle_180(anchor_obs.yaw_deg);
    let anchor_pitch = anchor_obs.pitch_deg.clamp(-88.0, 88.0);

    let mut unwrapped_obs = vec![0.0_f32; sorted.len()];
    unwrapped_obs[anchor_pos] = anchor_yaw;
    let mut prev_y = anchor_yaw;
    for i in (anchor_pos + 1)..sorted.len() {
        let cur = wrap_angle_180(sorted[i].yaw_deg);
        prev_y += shortest_delta_deg(wrap_angle_180(prev_y), cur);
        unwrapped_obs[i] = prev_y;
    }
    let mut prev_b = anchor_yaw;
    for i in (0..anchor_pos).rev() {
        let cur = wrap_angle_180(sorted[i].yaw_deg);
        prev_b += shortest_delta_deg(wrap_angle_180(prev_b), cur);
        unwrapped_obs[i] = prev_b;
    }

    let mut first_obs = n - 1;
    let mut last_obs = 0usize;
    for (idx, obs) in sorted.iter().enumerate() {
        let fi = obs.frame.min(n - 1);
        conf_arr[fi] = obs.confidence.clamp(0.0, 1.0);
        if obs.confidence > 0.05 {
            locked_count += 1;
            let w = f64::from(obs.confidence.max(0.15));
            yaw_y[fi] = f64::from(unwrapped_obs[idx]);
            pitch_y[fi] = f64::from(obs.pitch_deg.clamp(-88.0, 88.0));
            aw_y[fi] = f64::from(obs.ang_w_rad.clamp(0.05, 1.45));
            ah_y[fi] = f64::from(obs.ang_h_rad.clamp(0.05, 1.45));
            w_arr[fi] = if fi == anchor_idx { w * 3.0 } else { w };
            if fi == anchor_idx {
                protected[fi] = true;
            }
            first_obs = first_obs.min(fi);
            last_obs = last_obs.max(fi);
        }
    }

    if first_obs > last_obs {
        // 极端兜底：仅保留锚点观测
        yaw_y[anchor_idx] = f64::from(anchor_yaw);
        pitch_y[anchor_idx] = f64::from(anchor_pitch);
        w_arr[anchor_idx] = 1.0;
        protected[anchor_idx] = true;
        first_obs = anchor_idx;
        last_obs = anchor_idx;
        conf_arr[anchor_idx] = 1.0;
    }

    // 轻度基础样条插补，把稀疏步长采样（如 10Hz）与遮挡空洞补齐成逐帧平滑原轨
    let mean_gap = if locked_count >= 2 {
        (last_obs.saturating_sub(first_obs) as f64 / (locked_count - 1) as f64).max(1.0)
    } else {
        1.0
    };
    let w_density = (0.8 / mean_gap).clamp(0.02, 1.0);
    let tau = ((f64::from(fps.clamp(1.0, 240.0)) * 0.25).max(mean_gap * 1.4)) / f64::from(TAU);
    let lam2 = (w_density * tau.powi(4)).max(0.2);
    let lam1 = (0.35 * w_density * tau.powi(2)).max(0.05);
    let lam1_margin = (lam1 * 8.0).max(20.0);

    let yaw_full = solve_robust_whittaker(
        &yaw_y,
        &w_arr,
        &protected,
        lam1,
        lam1_margin,
        lam2,
        first_obs,
        last_obs,
        10.0,
        2,
    );
    let pitch_full = solve_robust_whittaker(
        &pitch_y,
        &w_arr,
        &protected,
        lam1,
        lam1_margin,
        lam2,
        first_obs,
        last_obs,
        8.0,
        2,
    );
    let aw_full = solve_robust_whittaker(
        &aw_y,
        &w_arr,
        &protected,
        lam1 * 2.0,
        lam1_margin * 2.0,
        lam2 * 6.0,
        first_obs,
        last_obs,
        0.25,
        2,
    );
    let ah_full = solve_robust_whittaker(
        &ah_y,
        &w_arr,
        &protected,
        lam1 * 2.0,
        lam1_margin * 2.0,
        lam2 * 6.0,
        first_obs,
        last_obs,
        0.25,
        2,
    );

    // 置信度也在观测点之间线性填充，便于视口框平滑切换“锁定 / 预测”颜色
    let mut conf_full = vec![0.0_f32; n];
    for w_pair in sorted.windows(2) {
        let f0 = w_pair[0].frame.min(n - 1);
        let f1 = w_pair[1].frame.min(n - 1);
        let c0 = w_pair[0].confidence;
        let c1 = w_pair[1].confidence;
        if f1 > f0 {
            for f in f0..=f1 {
                let t = (f - f0) as f32 / (f1 - f0) as f32;
                conf_full[f] = c0 + (c1 - c0) * t;
            }
        }
    }
    if sorted.len() == 1 {
        conf_full[sorted[0].frame.min(n - 1)] = sorted[0].confidence;
    }

    let lock_ratio = (locked_count as f32 / sorted.len().max(1) as f32).clamp(0.0, 1.0);
    Some(SubjectTrackData {
        anchor_frame,
        total_frames: n as u32,
        fps: fps.clamp(1.0, 240.0),
        anchor_ang_w,
        anchor_ang_h,
        anchor_pitch_deg: anchor_pitch,
        raw_yaw_unwrapped: yaw_full.into_iter().map(|v| v as f32).collect(),
        raw_pitch_deg: pitch_full
            .into_iter()
            .map(|v| (v as f32).clamp(-88.0, 88.0))
            .collect(),
        raw_ang_w: aw_full
            .into_iter()
            .map(|v| (v as f32).clamp(0.05, 1.45))
            .collect(),
        raw_ang_h: ah_full
            .into_iter()
            .map(|v| (v as f32).clamp(0.05, 1.45))
            .collect(),
        confidence: conf_full,
        tracked_frames: sorted.len() as u32,
        lock_ratio,
        target_class_id: -1,
        used_coreml_reid: false,
    })
}

/// 零相位双向低通滤波（与 `imu_track` 同款，零相位滞后）。
fn smooth_zero_phase_seq(data: &[f32], fps: f32, smoothness: f32) -> Vec<f32> {
    let n = data.len();
    if n < 2 || smoothness <= 0.5 {
        return data.to_vec();
    }
    let s = (smoothness / 100.0).clamp(0.0, 1.0);
    let tau_sec = 0.03 + 1.15 * s * s;
    let dt = 1.0 / fps.clamp(1.0, 240.0);
    let alpha = (dt / (tau_sec + dt)).clamp(0.008, 1.0);

    let mut buf = data.to_vec();
    for _ in 0..2 {
        for i in 1..n {
            buf[i] = buf[i - 1] + alpha * (buf[i] - buf[i - 1]);
        }
        for i in (0..n - 1).rev() {
            buf[i] = buf[i + 1] + alpha * (buf[i] - buf[i + 1]);
        }
    }
    buf
}

impl SubjectTrackData {
    /// 按用户平滑度 `0..=100` 生成零相位平滑轨迹。
    #[must_use]
    pub fn smoothed(&self, smoothness: f32) -> SmoothedSubjectTrack {
        let yaw_unwrapped = smooth_zero_phase_seq(&self.raw_yaw_unwrapped, self.fps, smoothness);
        let pitch_deg = smooth_zero_phase_seq(&self.raw_pitch_deg, self.fps, smoothness)
            .into_iter()
            .map(|p| p.clamp(-88.0, 88.0))
            .collect();
        let size_smooth = smoothness.max(45.0);
        let ang_w = smooth_zero_phase_seq(&self.raw_ang_w, self.fps, size_smooth);
        let ang_h = smooth_zero_phase_seq(&self.raw_ang_h, self.fps, size_smooth);

        SmoothedSubjectTrack {
            anchor_frame: self.anchor_frame,
            total_frames: self.total_frames,
            anchor_ang_w: self.anchor_ang_w,
            anchor_ang_h: self.anchor_ang_h,
            anchor_pitch_deg: self.anchor_pitch_deg,
            yaw_unwrapped,
            pitch_deg,
            ang_w,
            ang_h,
            confidence: self.confidence.clone(),
        }
    }
}

impl SmoothedSubjectTrack {
    /// 按连续浮点帧号采样主体球面方向 `(yaw_deg, pitch_deg, ang_w, ang_h, confidence)`。
    #[must_use]
    pub fn sample_subject_subframe(&self, frame_pos: f64) -> (f32, f32, f32, f32, f32) {
        let n = self.yaw_unwrapped.len();
        if n == 0 {
            return (0.0, 0.0, 0.25, 0.25, 0.0);
        }
        let yaw = wrap_angle_180(sample_catmull_rom(&self.yaw_unwrapped, frame_pos));
        let pitch = sample_catmull_rom(&self.pitch_deg, frame_pos).clamp(-88.0, 88.0);
        let aw = sample_catmull_rom(&self.ang_w, frame_pos).clamp(0.05, 1.45);
        let ah = sample_catmull_rom(&self.ang_h, frame_pos).clamp(0.05, 1.45);
        let idx = (frame_pos.round() as usize).min(n - 1);
        let conf = self.confidence.get(idx).copied().unwrap_or(0.0);
        (yaw, pitch, aw, ah, conf)
    }

    /// 评估指定连续浮点帧位处的「构图相机基础姿态」`(base_yaw_deg, base_pitch_deg, target_fov_deg)`。
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn eval_camera_subframe(
        &self,
        frame_pos: f64,
        framing: SubjectFramingMode,
        follow_pitch: bool,
        auto_zoom: bool,
        base_fov_deg: f32,
        aspect: f32,
        render_mode: i32,
        eyez_mode: f32,
    ) -> (f32, f32, f32) {
        let (subj_yaw, subj_pitch, aw, ah, _) = self.sample_subject_subframe(frame_pos);
        let use_pitch = if follow_pitch {
            subj_pitch
        } else {
            self.anchor_pitch_deg
        };

        let target_fov = if auto_zoom {
            let anchor_sz = self.anchor_ang_w.hypot(self.anchor_ang_h).max(0.06);
            let cur_sz = aw.hypot(ah).max(0.06);
            let ratio = (cur_sz / anchor_sz).clamp(0.50, 1.65);
            (base_fov_deg * ratio).clamp(32.0, 120.0)
        } else {
            base_fov_deg.clamp(15.0, 175.0)
        };
        let eyez = resolve_eyez_for_mode(target_fov, aspect, eyez_mode);

        let (cam_yaw, cam_pitch) = solve_framing_camera_angles(
            subj_yaw,
            use_pitch,
            framing,
            target_fov,
            aspect,
            render_mode,
            eyez,
        );
        (cam_yaw, cam_pitch, target_fov)
    }

    /// 评估当前帧下，主体框在视口上的实时屏幕投影坐标。
    #[must_use]
    pub fn project_box_at(&self, frame_pos: f64, cam: ViewportCamera) -> ProjectedSubjectBox {
        let (subj_yaw, subj_pitch, aw, ah, conf) = self.sample_subject_subframe(frame_pos);
        project_subject_to_box(subj_yaw, subj_pitch, aw, ah, conf, cam)
    }

    /// 生成供时间轴曲线渲染用的归一化纵向坐标（`[0.14, 0.86]`）。
    #[must_use]
    pub fn preview_curve(&self, sample_count: usize, offset_yaw: f32) -> Vec<f32> {
        let n = self.yaw_unwrapped.len();
        if n == 0 || sample_count == 0 {
            return Vec::new();
        }
        let mut min_y = f32::INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for &y in &self.yaw_unwrapped {
            let v = y + offset_yaw;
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
            let yaw = sample_catmull_rom(&self.yaw_unwrapped, f) + offset_yaw;
            let norm = (0.5 - ((yaw - mid) / half_span) * 0.34).clamp(0.14, 0.86);
            out.push(norm);
        }
        out
    }

    /// 用 Douglas-Peucker 误差上界化简成可编辑关键帧或导出 `--reframe-keyframes`。
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn simplify_keyframes(
        &self,
        framing: SubjectFramingMode,
        follow_pitch: bool,
        auto_zoom: bool,
        offset_yaw_deg: f32,
        offset_pitch_deg: f32,
        roll_deg: f32,
        base_fov_deg: f32,
        aspect: f32,
        render_mode: i32,
        eyez_mode: f32,
        max_error_deg: f32,
        max_count: usize,
    ) -> Vec<ImuKeyframePoint> {
        let n = self.yaw_unwrapped.len();
        if n == 0 || max_count == 0 {
            return Vec::new();
        }
        let mut cyaw_u = Vec::with_capacity(n);
        let mut cpitch = Vec::with_capacity(n);
        let mut cfov = Vec::with_capacity(n);
        let mut prev_yaw = 0.0_f32;
        for i in 0..n {
            let (by, bp, fov) = self.eval_camera_subframe(
                i as f64,
                framing,
                follow_pitch,
                auto_zoom,
                base_fov_deg,
                aspect,
                render_mode,
                eyez_mode,
            );
            let y_w = wrap_angle_180(by + offset_yaw_deg);
            let y_cont = if i == 0 {
                y_w
            } else {
                prev_yaw + shortest_delta_deg(wrap_angle_180(prev_yaw), y_w)
            };
            prev_yaw = y_cont;
            cyaw_u.push(y_cont);
            cpitch.push(wrap_angle_180(bp + offset_pitch_deg).clamp(-89.0, 89.0));
            cfov.push(fov);
        }

        let mut keep = vec![0usize, n - 1];
        if n > 2 && max_count >= 2 {
            let tol = max_error_deg.max(0.2);
            loop {
                if keep.len() >= max_count {
                    break;
                }
                let mut worst_err = 0.0_f32;
                let mut worst_idx = None;
                let mut insert_pos = 0usize;
                for seg in 0..keep.len() - 1 {
                    let a = keep[seg];
                    let b = keep[seg + 1];
                    if b <= a + 1 {
                        continue;
                    }
                    let inv_span = 1.0 / (b - a) as f32;
                    for i in (a + 1)..b {
                        let t = (i - a) as f32 * inv_span;
                        let iy = cyaw_u[a] + (cyaw_u[b] - cyaw_u[a]) * t;
                        let ip = cpitch[a] + (cpitch[b] - cpitch[a]) * t;
                        let ifov = cfov[a] + (cfov[b] - cfov[a]) * t;
                        let err = (cyaw_u[i] - iy)
                            .abs()
                            .max((cpitch[i] - ip).abs())
                            .max((cfov[i] - ifov).abs() * 0.6);
                        if err > worst_err {
                            worst_err = err;
                            worst_idx = Some(i);
                            insert_pos = seg + 1;
                        }
                    }
                }
                if worst_err <= tol {
                    break;
                }
                let Some(idx) = worst_idx else { break };
                keep.insert(insert_pos, idx);
            }
        }
        keep.dedup();

        let last_video = self.total_frames.saturating_sub(1).max(1) as f64;
        let roll_w = wrap_angle_180(roll_deg);
        keep.into_iter()
            .map(|idx| ImuKeyframePoint {
                frame: idx as u32,
                pos: (idx as f64 / last_video).clamp(0.0, 1.0),
                yaw_deg: wrap_angle_180(cyaw_u[idx]),
                pitch_deg: cpitch[idx],
                roll_deg: roll_w,
                fov_deg: cfov[idx],
            })
            .collect()
    }

    /// 序列化为 `pano-export --reframe-keyframes` 所需的 `frame:yaw:pitch:roll:fov:eyez;...` 格式。
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn format_reframe_keyframes(
        &self,
        framing: SubjectFramingMode,
        follow_pitch: bool,
        auto_zoom: bool,
        offset_yaw_deg: f32,
        offset_pitch_deg: f32,
        roll_deg: f32,
        base_fov_deg: f32,
        aspect: f32,
        render_mode: i32,
        eyez_mode: f32,
    ) -> String {
        let kfs = self.simplify_keyframes(
            framing,
            follow_pitch,
            auto_zoom,
            offset_yaw_deg,
            offset_pitch_deg,
            roll_deg,
            base_fov_deg,
            aspect,
            render_mode,
            eyez_mode,
            0.35,
            240,
        );
        if kfs.len() < 2 {
            return String::new();
        }
        let mut out = String::with_capacity(kfs.len() * 42);
        for (i, kf) in kfs.iter().enumerate() {
            if i > 0 {
                out.push(';');
            }
            let ez = match render_mode {
                1 => 0.0,
                2 => 1.0,
                _ => resolve_eyez_for_mode(kf.fov_deg, aspect, eyez_mode),
            };
            use std::fmt::Write as _;
            let _ = write!(
                out,
                "{}:{:.2}:{:.2}:{:.2}:{:.2}:{:.4}",
                kf.frame, kf.yaw_deg, kf.pitch_deg, kf.roll_deg, kf.fov_deg, ez
            );
        }
        out
    }
}

// ============================================================================
// 真实 OSV 双向视频主体跟踪管线（O(1) Seek + Hardware Skip + 实时增量回传）
// ============================================================================

/// 解码辅助：定位并解码指定帧号范围 `[from_frame ..= to_frame]`，按 `stride` 输出采样帧，
/// 其余中间帧使用 `push_skip_output` 零拷贝跳过 `IOSurface` 拷贝。
#[allow(clippy::too_many_arguments)]
fn decode_range_sampled(
    demuxer: &mut Demuxer,
    decoder: &mut DualEyeDecoder,
    seek_stream_index: i32,
    tb_num: f64,
    tb_den: f64,
    first_pts_secs: f64,
    fps_f64: f64,
    from_frame: usize,
    to_frame: usize,
    stride: usize,
    cancel: &Arc<AtomicBool>,
    mut on_frame: impl FnMut(usize, DecodedFramePair) -> bool,
) {
    if from_frame > to_frame {
        return;
    }
    let stride = stride.max(1);
    let target_secs = if from_frame == 0 {
        0.0
    } else {
        (first_pts_secs + (from_frame as f64 - 0.15) / fps_f64).max(0.0)
    };
    let target_ticks = if from_frame == 0 {
        0
    } else {
        ((target_secs * tb_den) / tb_num).floor() as i64
    };
    let _ = demuxer.seek_before_pts(seek_stream_index, target_ticks);
    decoder.reset_for_seek(0);

    let mut await_kf = [true, true];
    let mut next_want = from_frame;
    let mut eof_flushed = false;

    loop {
        if cancel.load(Ordering::Relaxed) {
            break;
        }
        while let Some(mut pair) = decoder.next_pair() {
            let idx = ((pair.presentation_time.approximate_seconds() - first_pts_secs) * fps_f64)
                .round()
                .max(0.0) as usize;
            pair.frame_index = idx;
            if idx < from_frame {
                continue;
            }
            if idx > to_frame {
                return;
            }
            if idx >= next_want || idx == from_frame || idx == to_frame {
                next_want = idx.saturating_add(stride).min(to_frame);
                let keep_going = on_frame(idx, pair);
                if !keep_going || idx >= to_frame {
                    return;
                }
            }
        }
        if eof_flushed {
            break;
        }
        match demuxer.read_packet() {
            Ok(Some(DemuxedPacket::Camera(pkt))) => {
                let eye = match pkt.camera {
                    Camera::Camera00Master => 0usize,
                    Camera::Camera01Slave => 1usize,
                };
                if await_kf[eye] {
                    if !pkt.sample.keyframe {
                        continue;
                    }
                    await_kf[eye] = false;
                }
                let pkt_s = pkt.sample.presentation_time.approximate_seconds();
                let est_idx = ((pkt_s - first_pts_secs) * fps_f64).round().max(0.0) as usize;
                // 目标区间内按 stride 采样输出；区间之前与步长间隔帧仅做硬件 DPB 参考帧更新，零主机拷出。
                let in_range = est_idx >= from_frame && est_idx <= to_frame;
                let want_emit = in_range
                    && (est_idx == from_frame
                        || est_idx == to_frame
                        || (est_idx - from_frame).is_multiple_of(stride));
                if want_emit {
                    decoder.push(&pkt);
                } else {
                    decoder.push_skip_output(&pkt);
                }
                if est_idx > to_frame + 12 {
                    decoder.flush_all();
                    eof_flushed = true;
                }
            }
            Ok(Some(_)) => {}
            _ => {
                decoder.flush_all();
                eof_flushed = true;
            }
        }
    }
}

/// 探测第 0 帧的基准 PTS（秒），保证 `frame_index` 与播放引擎 1:1 对齐。
fn probe_first_pts(demuxer: &mut Demuxer, decoder: &mut DualEyeDecoder) -> f64 {
    let mut await_kf = [true, true];
    let mut packets = 0usize;
    while packets < 240 {
        if let Some(pair) = decoder.next_pair() {
            return pair.presentation_time.approximate_seconds();
        }
        match demuxer.read_packet() {
            Ok(Some(DemuxedPacket::Camera(pkt))) => {
                let eye = match pkt.camera {
                    Camera::Camera00Master => 0usize,
                    Camera::Camera01Slave => 1usize,
                };
                if await_kf[eye] {
                    if !pkt.sample.keyframe {
                        continue;
                    }
                    await_kf[eye] = false;
                }
                decoder.push(&pkt);
                packets += 1;
            }
            Ok(Some(_)) => {}
            _ => {
                decoder.flush_all();
                break;
            }
        }
    }
    decoder
        .next_pair()
        .map_or(0.0, |p| p.presentation_time.approximate_seconds())
}

/// 在真实 `.osv` 素材上从任意锚点帧执行双向 360° 球面主体跟踪（自动融合 CoreML 全类别检测 + 1728-D Re-ID）。
///
/// - 前向阶段（`anchor ..= end_frame`）：直接从原生 `3840×3840` P010 采样 64×64 切平面图像，零 ERP 整帧渲染；
/// - 后向阶段（`start_frame .. anchor`）：按 60 帧 GOP 分块解码为紧凑 `768×384` RGB8 缓存（峰值 `< 20 MB`），
///   由右向左连续跟踪，避免逐帧回跳；
/// - 若存在编译好的 CoreML 模型，自动加载 Apple Neural Engine 80 类检测 + 1728-D Re-ID 引擎进行周期身份防漂移校验与
///   遮挡后全 360° 球面重捕获；否则无感降级为纯外观 Staple DCF 跟踪；
/// - 期间周期性调用 `on_update(progress, partial_track)` 实时回传增量结果，支持随时取消并保留已跟踪区段。
#[allow(clippy::too_many_arguments)]
pub fn analyze_subject_track(
    path: &Path,
    metadata: &VideoMetadata,
    total_frames: u32,
    fps: f32,
    req: SubjectTrackRequest,
    resource_root: &str,
    cancel: &Arc<AtomicBool>,
    mut on_update: impl FnMut(f32, Option<SubjectTrackData>),
) -> Option<SubjectTrackData> {
    if cancel.load(Ordering::Relaxed) {
        return None;
    }
    let calib = metadata.calibration.as_ref()?;
    let n_total = (total_frames as usize).max(2);
    let anchor = (req.anchor_frame as usize).min(n_total - 1);
    let start_f = (req.start_frame as usize).min(anchor);
    let end_f = (req.end_frame as usize).clamp(anchor, n_total - 1);
    let span_total = end_f.saturating_sub(start_f).max(1);

    // 预计算逐帧 EIS 旋转矩阵（无 IMU 时回退单位矩阵，保证非标定素材同样可跟踪）
    let orientations: Vec<[[f32; 3]; 3]> = {
        let primary = primary_imu_frames(metadata);
        let config = Oq101Configuration {
            input_width: 3840,
            input_height: 3840,
            mesh_width: 64,
            mesh_height: 64,
            ..Oq101Configuration::default()
        };
        if primary.len() >= 2 {
            if let Ok(sources) = make_oq101_geometry_sources(metadata, &config) {
                let identity = GlobalRotation3::default();
                if let Ok(rots) =
                    precompute_oq101_global_rotations(metadata, &sources, primary.len(), &identity)
                {
                    rots.iter()
                        .map(|r| {
                            let m64 = apply_orientation_basis(&r.values);
                            m64.map(|row| row.map(|v| v as f32))
                        })
                        .collect()
                } else {
                    vec![[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]]
                }
            } else {
                vec![[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]]
            }
        } else {
            vec![[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]]
        }
    };
    let orient_at = |fi: usize| -> [[f32; 3]; 3] { orientations[fi.min(orientations.len() - 1)] };

    let path_str = path.to_string_lossy();
    let mut demuxer = Demuxer::open(&path_str).ok()?;
    let info = demuxer.info().clone();
    let s0_idx = info.camera_streams[0].stream_index;
    let s1_idx = info.camera_streams[1].stream_index;
    let _ = demuxer.retain_streams(&[s0_idx, s1_idx]);
    let tb = info.camera_streams[0].time_base;
    let tb_num = f64::from(tb.numerator.max(1));
    let tb_den = f64::from(tb.denominator.max(1));
    let fps_f64 = {
        let r = info.camera_streams[0].average_frame_rate;
        if r.valid() {
            r.numerator as f64 / r.denominator as f64
        } else {
            f64::from(fps.clamp(1.0, 240.0))
        }
    }
    .clamp(1.0, 240.0);

    let swap_eyes = studio1211_eye_roles_swapped(&metadata.product_schema);
    let mut decoder =
        DualEyeDecoder::new_with_swap(&info.camera_streams[1], &info.camera_streams[0], swap_eyes)?;
    let first_pts_secs = probe_first_pts(&mut demuxer, &mut decoder);

    let master_w = info.camera_streams[1].width as usize;
    let master_h = info.camera_streams[1].height as usize;
    let slave_w = info.camera_streams[0].width as usize;
    let slave_h = info.camera_streams[0].height as usize;
    let dual_calib = DualLensCalibration {
        master: to_recipe_lens(&calib.master),
        slave: to_recipe_lens(&calib.slave),
    };
    // 1024×512 remap（构建 < 15ms，供原生 8K P010 切平面采样，角精度 0.35°）
    let remap = build_panorama_remap(
        &dual_calib,
        master_w,
        master_h,
        slave_w,
        slave_h,
        &RemapOptions {
            output_width: 1024,
            output_height: 512,
            ..RemapOptions::default()
        },
        &ViewHoldOptions::default(),
    )
    .ok()?;

    // 1. 解析用户框选的初始球面中心与角尺寸
    let (init_dir, init_ang_w, init_ang_h) =
        box_uv_to_spherical_target(req.box_u0, req.box_v0, req.box_u1, req.box_v1, req.camera);
    let (init_yaw, init_pitch) = dir_to_yaw_pitch_deg(init_dir);

    // 根据跟踪区间长度自适应步长（短片 30Hz/15Hz，长片 10Hz，兼顾响应速度与高精度）
    let stride = if span_total <= 240 {
        1usize
    } else if span_total <= 900 {
        2usize
    } else {
        3usize
    };

    let mut observations: Vec<SubjectObservation> = Vec::with_capacity(span_total / stride + 16);
    observations.push(SubjectObservation {
        frame: anchor,
        yaw_deg: init_yaw,
        pitch_deg: init_pitch,
        ang_w_rad: init_ang_w,
        ang_h_rad: init_ang_h,
        confidence: 1.0,
    });

    // 懒加载本跟踪任务专属的 CoreML 全类别检测 + 1728-D Re-ID 实例（不与 UI 实时检测争锁）
    let mut coreml = CoreMlTrackingEngine::load(resource_root);
    let mut target_class: Option<u8> = if (0..80).contains(&req.target_class_id) {
        Some(req.target_class_id as u8)
    } else {
        None
    };
    let mut fwd_gallery: Option<ReIdGallery> = None;
    let mut bwd_gallery: Option<ReIdGallery> = None;
    let mut used_coreml_reid = false;

    // 先回传锚点瞬时轨迹，让视口立即锁定初始框
    if let Some(mut init_track) = build_subject_track_from_observations(
        &observations,
        anchor as u32,
        n_total as u32,
        fps,
        init_ang_w,
        init_ang_h,
    ) {
        init_track.target_class_id = target_class.map_or(-1, i16::from);
        init_track.used_coreml_reid = coreml.is_some();
        on_update(0.03, Some(init_track));
    }

    // 2. 在锚点帧提取原生 8K 模板与 1728-D Re-ID 锚点特征，初始化前向 & 后向两个独立跟踪器实例
    let mut fwd_tracker: Option<SphericalSubjectTracker> = None;
    let mut bwd_tracker: Option<SphericalSubjectTracker> = None;
    let mut tracked_span = 0usize;
    let mut fwd_step = 0usize;
    let mut last_publish_obs = observations.len();

    let color_flags = |spec: ColorSpec| {
        (
            matches!(spec.matrix, ColorMatrix::Bt2020Ncl),
            matches!(spec.range, ColorRange::Full),
        )
    };

    // 3. 前向跟踪：anchor ..= end_f（单次 O(1) seek + 顺序解码 + 原生 8K 切平面直采）
    decode_range_sampled(
        &mut demuxer,
        &mut decoder,
        s0_idx,
        tb_num,
        tb_den,
        first_pts_secs,
        fps_f64,
        anchor,
        end_f,
        stride,
        cancel,
        |fi, pair| {
            let (bt2020, full_range) = color_flags(pair.color);
            let sphere = DualP010SphereSource {
                remap: &remap,
                master: &pair.master,
                slave: &pair.slave,
                orientation: orient_at(fi),
                bt2020,
                full_range,
            };
            if fwd_tracker.is_none() {
                let t =
                    SphericalSubjectTracker::initialize(&sphere, init_dir, init_ang_w, init_ang_h);
                bwd_tracker = Some(SphericalSubjectTracker::initialize(
                    &sphere, init_dir, init_ang_w, init_ang_h,
                ));
                if let Some(ml) = coreml.as_mut() {
                    if let Some(anchor_emb) =
                        ml.extract_reid_from_sphere(&sphere, init_dir, init_ang_w, init_ang_h)
                    {
                        let gal = ReIdGallery::new(anchor_emb);
                        bwd_gallery = Some(gal.clone());
                        fwd_gallery = Some(gal);
                        used_coreml_reid = true;
                    }
                    // 若用户为手动拉框且未指定类别，在锚点帧原生 8K 切平面上自动尝试匹配 COCO 语义类别
                    if target_class.is_none() {
                        let probe_fov =
                            (init_ang_w.max(init_ang_h).to_degrees() * 3.2).clamp(72.0, 110.0);
                        let dets = ml.detect_on_sphere_view(&sphere, init_dir, probe_fov, 0.28);
                        let init_sz = init_ang_w.hypot(init_ang_h).max(0.06);
                        let max_ang = (init_sz * 0.45).clamp(0.08, 0.35);
                        let mut best_score = 0.0_f32;
                        let mut inferred = None;
                        for d in dets {
                            let dist = dot3(d.dir, init_dir).clamp(-1.0, 1.0).acos();
                            if dist > max_ang {
                                continue;
                            }
                            let dsz = d.ang_w_rad.hypot(d.ang_h_rad).max(0.06);
                            let sz_ratio = (dsz / init_sz).min(init_sz / dsz);
                            if sz_ratio < 0.42 {
                                continue;
                            }
                            let sc = d.confidence * sz_ratio * (1.0 - dist / max_ang);
                            if sc > best_score {
                                best_score = sc;
                                inferred = Some(d.class_id);
                            }
                        }
                        target_class = inferred;
                    }
                }
                fwd_tracker = Some(t);
                return true;
            }
            if let Some(t) = fwd_tracker.as_mut() {
                fwd_step += 1;
                let obs = t.track_step_hybrid(
                    &sphere,
                    fi,
                    fwd_step,
                    coreml.as_mut(),
                    fwd_gallery.as_mut(),
                    target_class,
                );
                observations.push(obs);
                tracked_span = fi.saturating_sub(anchor);
                let progress = (0.04 + 0.92 * (tracked_span as f32 / span_total as f32)).min(0.96);
                if observations.len() >= last_publish_obs + 14 {
                    last_publish_obs = observations.len();
                    let partial = build_subject_track_from_observations(
                        &observations,
                        anchor as u32,
                        n_total as u32,
                        fps,
                        init_ang_w,
                        init_ang_h,
                    )
                    .map(|mut tr| {
                        tr.target_class_id = target_class.map_or(-1, i16::from);
                        tr.used_coreml_reid = used_coreml_reid;
                        tr
                    });
                    on_update(progress, partial);
                } else {
                    on_update(progress, None);
                }
            }
            !cancel.load(Ordering::Relaxed)
        },
    );

    // 4. 后向跟踪：start_f .. anchor（按 60 帧 GOP 分块从右向左推进，峰值内存 < 20MB）
    if !cancel.load(Ordering::Relaxed) && anchor > start_f {
        if let Some(mut bwd) = bwd_tracker {
            let chunk_frames = 60usize;
            let mut chunk_end = anchor.saturating_sub(1);
            let fwd_covered = end_f.saturating_sub(anchor);
            let mut bwd_step = 0usize;

            while !cancel.load(Ordering::Relaxed) {
                let chunk_start = chunk_end.saturating_sub(chunk_frames - 1).max(start_f);
                let mut cached: Vec<(usize, ErpRgbSphereSource)> = Vec::new();

                decode_range_sampled(
                    &mut demuxer,
                    &mut decoder,
                    s0_idx,
                    tb_num,
                    tb_den,
                    first_pts_secs,
                    fps_f64,
                    chunk_start,
                    chunk_end,
                    stride,
                    cancel,
                    |fi, pair| {
                        let (bt2020, full_range) = color_flags(pair.color);
                        let sphere = DualP010SphereSource {
                            remap: &remap,
                            master: &pair.master,
                            slave: &pair.slave,
                            orientation: orient_at(fi),
                            bt2020,
                            full_range,
                        };
                        let erp = ErpRgbSphereSource::render_from_p010(&sphere, 768, 384);
                        cached.push((fi, erp));
                        !cancel.load(Ordering::Relaxed)
                    },
                );

                for (fi, erp) in cached.into_iter().rev() {
                    if cancel.load(Ordering::Relaxed) {
                        break;
                    }
                    bwd_step += 1;
                    let obs = bwd.track_step_hybrid(
                        &erp,
                        fi,
                        bwd_step,
                        coreml.as_mut(),
                        bwd_gallery.as_mut(),
                        target_class,
                    );
                    observations.push(obs);
                }

                let bwd_covered = anchor.saturating_sub(chunk_start);
                let progress = (0.04
                    + 0.92 * ((fwd_covered + bwd_covered) as f32 / span_total as f32))
                    .min(0.98);
                let partial = build_subject_track_from_observations(
                    &observations,
                    anchor as u32,
                    n_total as u32,
                    fps,
                    init_ang_w,
                    init_ang_h,
                )
                .map(|mut tr| {
                    tr.target_class_id = target_class.map_or(-1, i16::from);
                    tr.used_coreml_reid = used_coreml_reid;
                    tr
                });
                on_update(progress, partial);

                if chunk_start <= start_f {
                    break;
                }
                chunk_end = chunk_start.saturating_sub(1);
            }
        }
    }

    // 即使提前取消，只要已跟踪有效帧也返回已完成的轨迹段供用户预览或烘焙
    let final_track = build_subject_track_from_observations(
        &observations,
        anchor as u32,
        n_total as u32,
        fps,
        init_ang_w,
        init_ang_h,
    )
    .map(|mut tr| {
        tr.target_class_id = target_class.map_or(-1, i16::from);
        tr.used_coreml_reid = used_coreml_reid;
        tr
    });
    if final_track.is_some() {
        on_update(1.0, final_track.clone());
    }
    final_track
}

#[cfg(test)]
mod tests {
    use super::*;
    use pano_camera_dji::read_video_metadata;
    use std::time::Instant;

    #[test]
    fn viewport_projection_roundtrip_all_modes() {
        let cameras = [
            ViewportCamera {
                yaw_deg: 37.5,
                pitch_deg: -18.0,
                roll_deg: 11.0,
                fov_deg: 86.0,
                aspect: 16.0 / 9.0,
                render_mode: 0,
                eyez: 0.0,
            },
            ViewportCamera {
                yaw_deg: -54.0,
                pitch_deg: 14.0,
                roll_deg: -6.0,
                fov_deg: 122.0,
                aspect: 16.0 / 9.0,
                render_mode: 0,
                eyez: 0.88,
            },
            ViewportCamera {
                yaw_deg: -125.0,
                pitch_deg: 24.0,
                roll_deg: -8.0,
                fov_deg: 115.0,
                aspect: 16.0 / 9.0,
                render_mode: 1,
                eyez: 0.0,
            },
            ViewportCamera {
                yaw_deg: 168.0,
                pitch_deg: -58.0,
                roll_deg: 0.0,
                fov_deg: 134.0,
                aspect: 1.0,
                render_mode: 2,
                eyez: 1.0,
            },
            ViewportCamera {
                yaw_deg: 0.0,
                pitch_deg: 0.0,
                roll_deg: 0.0,
                fov_deg: 90.0,
                aspect: 2.0,
                render_mode: 3,
                eyez: 0.0,
            },
        ];

        for cam in cameras {
            for &u in &[0.2_f32, 0.34, 0.5, 0.66, 0.82] {
                for &v in &[0.22_f32, 0.46, 0.5, 0.78] {
                    let ray = unproject_viewport_uv(u, v, cam);
                    let (pu, pv) =
                        project_sphere_to_viewport_uv(ray, cam).expect("projected point visible");
                    assert!(
                        (pu - u).abs() < 1e-3 && (pv - v).abs() < 1e-3,
                        "mode={} eyez={} ({u},{v}) -> ({pu},{pv})",
                        cam.render_mode,
                        cam.eyez
                    );
                }
            }
        }
    }

    #[test]
    fn composition_framing_places_subject_at_rule_of_thirds() {
        for framing in [
            SubjectFramingMode::Center,
            SubjectFramingMode::LeftThird,
            SubjectFramingMode::RightThird,
        ] {
            let (want_u, want_v) = framing.target_uv();
            for &(sy, sp) in &[
                (0.0_f32, 0.0_f32),
                (172.0, 22.0),
                (-165.0, -35.0),
                (48.0, 44.0),
            ] {
                for &(mode, fov, eyez) in &[
                    (0i32, 86.0_f32, 0.0_f32),
                    (0i32, 118.0_f32, 0.88_f32),
                    (1i32, 115.0_f32, 0.0_f32),
                ] {
                    let aspect = 16.0 / 9.0;
                    let (cy, cp) =
                        solve_framing_camera_angles(sy, sp, framing, fov, aspect, mode, eyez);
                    let cam = ViewportCamera {
                        yaw_deg: cy,
                        pitch_deg: cp,
                        roll_deg: 0.0,
                        fov_deg: fov,
                        aspect,
                        render_mode: mode,
                        eyez,
                    };
                    let subj_dir = yaw_pitch_deg_to_dir(sy, sp);
                    let (pu, pv) =
                        project_sphere_to_viewport_uv(subj_dir, cam).expect("subject in view");
                    assert!(
                        (pu - want_u).abs() < 0.008 && (pv - want_v).abs() < 0.008,
                        "framing={framing:?} mode={mode} subj=({sy},{sp}) -> ({pu:.4},{pv:.4}) vs ({want_u},{want_v})"
                    );
                }
            }
        }
    }

    /// 合成带纹理的 360° 球面场景：背景有条纹与棋盘格，前景是一个跨 ±180° 经线移动、缩放并短暂遮挡的多色结构主体。
    struct SyntheticSphereScene {
        subj_dir: [f32; 3],
        subj_ang_w: f32,
        subj_ang_h: f32,
        occluded: bool,
    }

    impl SphericalImageSource for SyntheticSphereScene {
        fn sample_rgb(&self, d: [f32; 3]) -> [f32; 3] {
            // 背景：柔和渐变天空 + 低对比度网格地面
            let lon = d[0].atan2(d[2]);
            let lat = (-d[1]).clamp(-1.0, 1.0).asin();
            let mut bg = if lat > 0.0 {
                [70.0 + 35.0 * (lon * 2.0).sin(), 110.0, 155.0]
            } else {
                let grid = ((lon * 6.0).sin() * (lat * 6.0).sin()).signum() * 14.0;
                [85.0 + grid, 92.0 + grid, 78.0 + grid]
            };

            if self.occluded {
                // 模拟深色前景柱子遮挡主体区域
                let ang = dot3(d, self.subj_dir).clamp(-1.0, 1.0).acos();
                if ang < self.subj_ang_w * 0.9 {
                    return [35.0, 38.0, 42.0];
                }
            }

            let (e1, e2) = build_tangent_basis(self.subj_dir);
            let dz = dot3(d, self.subj_dir);
            if dz > 0.1 {
                let tx = (dot3(d, e1) / dz) / (self.subj_ang_w * 0.5).tan();
                let ty = (dot3(d, e2) / dz) / (self.subj_ang_h * 0.5).tan();
                if tx.abs() <= 1.0 && ty.abs() <= 1.0 {
                    // 高辨识度多色结构主体（上橙红夹克、中白条纹、下深蓝、高对比十字轮廓）
                    let stripe: f32 = if (ty * 4.0).sin() > 0.0 { 40.0 } else { -25.0 };
                    bg = if ty < -0.15 {
                        [235.0, (95.0 + stripe).clamp(20.0, 220.0), 45.0]
                    } else if ty < 0.25 {
                        [245.0, 235.0, (60.0 + tx * 35.0).clamp(10.0, 220.0)]
                    } else {
                        [(45.0 + tx * 25.0).clamp(10.0, 200.0), 195.0, 240.0]
                    };
                    if tx.abs() < 0.16 {
                        bg = [25.0, 25.0, 30.0];
                    }
                }
            }
            bg
        }
    }

    #[test]
    fn spherical_dcf_tracker_follows_subject_across_180_meridian_scale_and_occlusion() {
        let total_steps = 45usize;
        let gt = |t: usize| -> (f32, f32, f32, f32, bool) {
            let frac = t as f32 / (total_steps - 1) as f32;
            // 从 +155° 跨越 ±180° 经线连续移动到 -140°（总跨度 65°），同时俯仰起伏与尺度放大 1.35×
            let yaw = wrap_angle_180(155.0 + frac * 65.0);
            let pitch = -8.0 + 18.0 * (frac * PI).sin();
            let scale = 1.0 + 0.35 * frac;
            let occluded = (20..=23).contains(&t);
            (yaw, pitch, 0.24 * scale, 0.32 * scale, occluded)
        };

        let (y0, p0, w0, h0, _) = gt(0);
        let init_scene = SyntheticSphereScene {
            subj_dir: yaw_pitch_deg_to_dir(y0, p0),
            subj_ang_w: w0,
            subj_ang_h: h0,
            occluded: false,
        };
        let mut tracker =
            SphericalSubjectTracker::initialize(&init_scene, init_scene.subj_dir, w0, h0);
        let mut obs_list = vec![SubjectObservation {
            frame: 0,
            yaw_deg: y0,
            pitch_deg: p0,
            ang_w_rad: w0,
            ang_h_rad: h0,
            confidence: 1.0,
        }];

        let mut max_err_visible = 0.0_f32;
        let mut saw_occlusion_drop = false;
        for t in 1..total_steps {
            let (yt, pt, wt, ht, occ) = gt(t);
            let scene = SyntheticSphereScene {
                subj_dir: yaw_pitch_deg_to_dir(yt, pt),
                subj_ang_w: wt,
                subj_ang_h: ht,
                occluded: occ,
            };
            let obs = tracker.track_step(&scene, t);
            obs_list.push(obs);
            if occ {
                if obs.confidence < 0.2 {
                    saw_occlusion_drop = true;
                }
            } else if t >= 26 || t < 20 {
                let err_yaw = shortest_delta_deg(obs.yaw_deg, yt).abs();
                let err_pitch = (obs.pitch_deg - pt).abs();
                let err = err_yaw.hypot(err_pitch);
                max_err_visible = max_err_visible.max(err);
            }
        }
        assert!(
            saw_occlusion_drop,
            "expected PSR confidence drop during full occlusion"
        );
        assert!(
            max_err_visible < 3.5,
            "expected <3.5° tracking error across ±180° meridian & post-occlusion relock, got {max_err_visible:.2}°"
        );

        let track =
            build_subject_track_from_observations(&obs_list, 0, total_steps as u32, 30.0, w0, h0)
                .expect("build subject track");
        let smooth = track.smoothed(50.0);
        let kfs = smooth.simplify_keyframes(
            SubjectFramingMode::LeftThird,
            true,
            true,
            0.0,
            0.0,
            0.0,
            86.0,
            16.0 / 9.0,
            0,
            -1.0,
            1.5,
            24,
        );
        assert!(kfs.len() >= 3);
        let formatted = smooth.format_reframe_keyframes(
            SubjectFramingMode::LeftThird,
            true,
            true,
            0.0,
            0.0,
            0.0,
            86.0,
            16.0 / 9.0,
            0,
            -1.0,
        );
        assert!(formatted.contains(';'));
    }

    #[test]
    #[ignore = "requires local 8K30 OSV clip via PANO_BENCH_OSV"]
    fn real_osv_bidirectional_subject_tracking_benchmark() {
        let Ok(osv_path) = std::env::var("PANO_BENCH_OSV") else {
            return;
        };
        let path = Path::new(&osv_path);
        if !path.exists() {
            return;
        }
        let metadata = read_video_metadata(path).expect("read metadata");
        let cancel = Arc::new(AtomicBool::new(false));
        let req = SubjectTrackRequest {
            anchor_frame: 120,
            start_frame: 0,
            end_frame: 300,
            box_u0: 0.40,
            box_v0: 0.35,
            box_u1: 0.60,
            box_v1: 0.65,
            camera: ViewportCamera::default(),
            target_class_id: -1,
        };
        let t0 = Instant::now();
        let track = analyze_subject_track(path, &metadata, 301, 29.97, req, "", &cancel, |_, _| {})
            .expect("subject track succeeded");
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let cls_lbl = if (0..80).contains(&track.target_class_id) {
            crate::coreml_track::coco_label_zh(track.target_class_id as u8)
        } else {
            "自定义主体"
        };
        eprintln!(
            "[subject_bench] 301 frames (bwd 120 + fwd 180) tracked in {elapsed_ms:.1} ms ({:.1} eff fps), obs={}, lock_ratio={:.1}%, coreml_reid={}, class={}({})",
            301.0 / (elapsed_ms / 1000.0),
            track.tracked_frames,
            track.lock_ratio * 100.0,
            track.used_coreml_reid,
            cls_lbl,
            track.target_class_id
        );
        assert!(track.tracked_frames >= 80);
        assert!(track.lock_ratio > 0.5);
        if crate::coreml_track::coreml_tracking_available("") {
            assert!(
                track.used_coreml_reid,
                "expected CoreML 80-class + Re-ID acceleration to activate on Apple Silicon"
            );
        }
    }
}
