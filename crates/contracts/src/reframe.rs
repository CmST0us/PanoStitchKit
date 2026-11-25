// SPDX-License-Identifier: LicenseRef-Proprietary

//! 取景（Reframe）虚拟相机模型、关键帧轨迹与全轨视锥可见性规划器。
//!
//! 从第一性原理出发，将「拼接 → 取景 → 导出」反转为「以最终取景像素为源头的按需拉取」：
//! 1. 将 EIS 全局旋转 `M_global`、球面基变换 `B` 与虚拟相机姿态 `R_view` 合并为单个 3×3 矩阵
//!    `M_reframe`，一步把取景像素射线映射到未旋转柱面坐标 `(u_cyl, v_cyl)`；
//! 2. 导出前预先分析整条时间轴的视锥落点，将每一帧分级为单目直出（`SingleEye`）、
//!    接缝预热（`WarmupSeam`）或局部跨接缝（`PartialSeam`），并推导 GOP 级解码掩码。
//!
//! 本模块位于契约层，只依赖 `pano-core`，不含任何 GPU 句柄、线程或容器实现。

use core::f32::consts::{FRAC_PI_2, PI, TAU};

use pano_core::{Error, ErrorCode, Result, Status, domain};

use crate::global_rotation::{GlobalRotation3, finite_non_degenerate_rotation};

/// 虚拟取景相机的投影模型。数值直接对应 GPU 着色器常量，不可随意重排。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum ReframeProjection {
    /// 广义透视投影（General Perspective / 球面偏置针孔相机，`eyez = 0` 为纯直线透视，`eyez = 1` 退化为共形球极投影）。
    #[default]
    Perspective = 0,
    /// 等距鱼眼投影（Equidistant，角度随像面半径线性增长）。
    Equidistant = 1,
    /// 球极平面投影（Stereographic / 小行星视角，局部共形零拉伸）。
    Stereographic = 2,
    /// 自适应防拉伸广角透视（对齐 DJI Studio 动态 `eyez` 曲线：窄视场保持直线透视，大视场平滑过渡至共形球面透视，消除边缘拉扯）。
    Natural = 3,
    /// 直线优先去畸变透视（对齐 DJI Studio `dewarping` / 线性模式：微球心后移抑制广角边缘拉伸，同时将直线弯曲控制在人眼感知阈值内）。
    Linear = 4,
}

impl ReframeProjection {
    /// 从稳定整型编码解码投影模型。
    #[must_use]
    pub const fn from_u32(value: u32) -> Option<Self> {
        match value {
            0 => Some(Self::Perspective),
            1 => Some(Self::Equidistant),
            2 => Some(Self::Stereographic),
            3 => Some(Self::Natural),
            4 => Some(Self::Linear),
            _ => None,
        }
    }

    /// 投影名称（用于诊断与 CLI）。
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Perspective => "perspective",
            Self::Equidistant => "equidistant",
            Self::Stereographic => "stereographic",
            Self::Natural => "natural",
            Self::Linear => "linear",
        }
    }
}

/// 根据垂直视场角 `fov_deg` 与输出画面宽高比 `aspect = width / height`，求取「边缘拉伸」与「直线桶形弯曲」的帕累托最优球心后移量 `eyez ∈ [0.0, 0.82]`。
///
/// 几何与视觉感知推导：
/// 1. 球面偏置广义透视下，偏轴角 `θ` 处的径向/切向局部各向异性拉伸比为
///    `α(θ, e) = (1 + e·cosθ) / (cosθ + e)`，离轴大圆直线的像面弦高弯曲率正比于 `e·sinφ·tan(ψ/2) / (cosφ + e)`；
/// 2. 以宽高比无关的球极对角参考半角 `θ_p = 2·atan(tan(fov_y/4) · 0.88 · √(1 + aspect²))` 统一横屏 `16:9`、方画幅 `1:1` 与竖屏 `9:16`：
///    - 窄视场（`θ_p <= 22°`，如竖屏中焦/特写）：各向异性拉伸低于人眼感知阈值（`< 1.08×`），保持 `eyez = 0.0` 纯直线零弯曲；
///    - 标准广角（`16:9 @ 86°`，`θ_p ≈ 70.5°`）：`eyez ≈ 0.555`（边角拉伸由 `2.08×` 压至自然阈值 `1.32×`，同时直线弯曲较球极投影降低近一半）；
///    - 竖屏广角（`9:16 @ 86°`，`θ_p ≈ 43.4°`）：自动收敛至 `eyez ≈ 0.358`，避免套用横屏强矫正导致竖直墙柱过度外鼓（弯曲仅 `1.6%`）；
///    - 超广角（`16:9 @ 115°`，`θ_p ≈ 89.1°`）：`eyez ≈ 0.610`（边角拉伸由 `3.23×` 降至 `1.52×`，同时避免 `eyez → 1.0` 退化成鱼眼/小行星圆碗感）；
///    - 极限大视场（`> 125°`）：平滑抬升至 `<= 0.82` 以远离透视赤道奇点，保留 `1.00` 专供小行星（`Stereographic`）。
#[must_use]
pub fn optimal_eyez(fov_deg: f32, aspect: f32) -> f32 {
    if !fov_deg.is_finite() || !aspect.is_finite() {
        return 0.0;
    }
    let fov_clamped = fov_deg.clamp(5.0, 179.0);
    let asp = aspect.clamp(0.25, 4.0);
    let half_y = fov_clamped.to_radians() * 0.5;
    let diag = 1.0_f32.hypot(asp);
    let theta_p_deg = (2.0 * ((half_y * 0.5).tan() * 0.88 * diag).atan()).to_degrees();
    if theta_p_deg <= 22.0 {
        return 0.0;
    }
    let u = (theta_p_deg - 22.0) / 19.0;
    let u2 = u * u;
    let base = 0.64 * u2 / (1.0 + u2);
    let extra_t = ((theta_p_deg - 78.0) / 36.0).clamp(0.0, 1.0);
    (base + 0.18 * extra_t * extra_t).clamp(0.0, 0.82)
}

/// 按默认 `16:9` 横屏画幅计算自适应防拉伸球心后移系数 `eyez`（已知宽高比时优先调用 [`optimal_eyez`]）。
#[must_use]
pub fn auto_eyez_for_fov(fov_deg: f32) -> f32 {
    optimal_eyez(fov_deg, 16.0 / 9.0)
}

/// 直线优先（`线性` / `Dewarping`）模式的球心微偏置系数 `eyez ∈ [0.0, 0.38]`。
///
/// 纯数学针孔透视（`eyez = 0`）在水平视场角超过 `~80°` 时，径向放大率按 `sec²θ` 急剧膨胀，
/// 会导致边缘物体被显著拉长（对角半角 `54°` 即产生 `1.7×` 拉伸与 `2.2×` 面积膨胀）。
/// 对齐 DJI Studio `dewarping`（`eyez ≈ 0.20`）的光学折中：
/// - 窄视场（`θ_p <= 24°`）保持 `eyez = 0.0` 严格针孔透视；
/// - 标准线性视场（`16:9 @ 54°`，水平视场 `≈ 87°` / 等效 `22mm` 镜头）：`eyez ≈ 0.219`，
///   直线弦高弯曲仅 `~1.1%`（低于人眼游标弯曲感知阈值 `~1.5%`，建筑墙线与地平线视觉完全笔直），
///   同时将边角各向异性拉伸压至 `<= 1.23×`；
/// - 线性上限视场（`<= 78°`，等效 `14mm` 超广角定焦极限）：边角拉伸始终 `<= 1.41×`（超出拉伸较纯针孔砍半），保持直线优先观感。
#[must_use]
pub fn optimal_linear_eyez(fov_deg: f32, aspect: f32) -> f32 {
    if !fov_deg.is_finite() || !aspect.is_finite() {
        return 0.0;
    }
    let fov_clamped = fov_deg.clamp(5.0, 160.0);
    let asp = aspect.clamp(0.25, 4.0);
    let half_y = fov_clamped.to_radians() * 0.5;
    let diag = 1.0_f32.hypot(asp);
    let theta_p_deg = (2.0 * ((half_y * 0.5).tan() * 0.88 * diag).atan()).to_degrees();
    if theta_p_deg <= 24.0 {
        return 0.0;
    }
    let u = (theta_p_deg - 24.0) / 21.0;
    let u2 = u * u;
    (0.38 * u2 / (0.85 + u2)).clamp(0.0, 0.38)
}

/// 单帧虚拟取景相机参数。
///
/// 相机本地坐标系采用右手系：前向 `+Z`、右向 `+X`、下向 `+Y`（与图像行序一致）。
/// 欧拉角顺序为 `R_view = R_yaw · R_pitch · R_roll`：
/// - `yaw_deg` 绕 `+Y` 轴水平环顾（正值向右转）；
/// - `pitch_deg` 绕 `+X` 轴俯仰（正值抬头）；
/// - `roll_deg` 绕 `+Z` 轴滚转（正值顺时针旋转画面）。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReframeCamera {
    /// 水平偏航角（度）。
    pub yaw_deg: f32,
    /// 垂直俯仰角（度），建议 `[-90, 90]`。
    pub pitch_deg: f32,
    /// 滚转角（度）。
    pub roll_deg: f32,
    /// 垂直视场角（度）。纯直线透视下落在 `[5, 160]`；防拉伸透视落在 `[5, 175]`；鱼眼与小行星可到 `[5, 320]`。
    pub fov_deg: f32,
    /// 投影模型。
    pub projection: ReframeProjection,
    /// 球面偏置透视后移量 `eyez ∈ [0.0, 1.0]`（仅在 `Perspective` 下读取；`0.0` 为纯直线针孔透视，`1.0` 为共形球极透视）。
    pub eyez: f32,
}

impl Default for ReframeCamera {
    fn default() -> Self {
        Self {
            yaw_deg: 0.0,
            pitch_deg: 0.0,
            roll_deg: 0.0,
            fov_deg: 90.0,
            projection: ReframeProjection::Perspective,
            eyez: 0.0,
        }
    }
}

/// 从取景相机本地系（`+Z` 前、`+X` 右、`+Y` 下）到 DJI `GlobalRotation` 输出球面系
/// （中心 `(-1, 0, 0)`、右 `(0, +1, 0)`、下 `(0, 0, +1)`）的右手正交基变换 `B`。
const CAMERA_TO_ERP_BASIS: [f32; 9] = [0.0, 0.0, -1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];

fn invalid_reframe(message: impl Into<String>) -> Error {
    Error::new(domain::CONTRACTS, ErrorCode::InvalidArgument, message)
}

fn mat3_mul(a: &[f32; 9], b: &[f32; 9]) -> [f32; 9] {
    let mut out = [0.0_f32; 9];
    for row in 0..3 {
        for col in 0..3 {
            out[row * 3 + col] =
                a[row * 3] * b[col] + a[row * 3 + 1] * b[3 + col] + a[row * 3 + 2] * b[6 + col];
        }
    }
    out
}

fn mat3_vec(m: &[f32; 9], v: [f32; 3]) -> [f32; 3] {
    [
        m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
        m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
        m[6] * v[0] + m[7] * v[1] + m[8] * v[2],
    ]
}

fn mat3_transpose_vec(m: &[f32; 9], v: [f32; 3]) -> [f32; 3] {
    [
        m[0] * v[0] + m[3] * v[1] + m[6] * v[2],
        m[1] * v[0] + m[4] * v[1] + m[7] * v[2],
        m[2] * v[0] + m[5] * v[1] + m[8] * v[2],
    ]
}

fn normalize3(v: [f32; 3]) -> Option<[f32; 3]> {
    let len_sq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    if !len_sq.is_finite() || len_sq <= 0.0 {
        return None;
    }
    let inv = len_sq.sqrt().recip();
    Some([v[0] * inv, v[1] * inv, v[2] * inv])
}

impl ReframeCamera {
    /// 按给定画面宽高比 `aspect = width / height` 返回当前相机实际生效的球心偏置后移系数 `eyez ∈ [0.0, 1.0]`。
    #[must_use]
    pub fn effective_eyez_for_aspect(&self, aspect: f32) -> f32 {
        match self.projection {
            ReframeProjection::Perspective => self.eyez.clamp(0.0, 1.0),
            ReframeProjection::Equidistant => 0.0,
            ReframeProjection::Stereographic => 1.0,
            ReframeProjection::Natural => optimal_eyez(self.fov_deg, aspect),
            ReframeProjection::Linear => optimal_linear_eyez(self.fov_deg, aspect),
        }
    }

    /// 按默认 `16:9` 画幅返回当前相机实际生效的球心偏置后移系数 `eyez ∈ [0.0, 1.0]`。
    #[must_use]
    pub fn effective_eyez(&self) -> f32 {
        self.effective_eyez_for_aspect(16.0 / 9.0)
    }

    /// 校验相机角度与视场角合法性。
    ///
    /// # Errors
    ///
    /// 任一字段非有限或 `fov_deg` 超出该投影模型合法区间时返回 [`ErrorCode::InvalidArgument`]。
    pub fn validate(&self) -> Status {
        if !self.yaw_deg.is_finite()
            || !self.pitch_deg.is_finite()
            || !self.roll_deg.is_finite()
            || !self.fov_deg.is_finite()
            || !self.eyez.is_finite()
        {
            return Err(invalid_reframe("取景相机参数包含非有限值"));
        }
        if !(0.0_f32..=1.0_f32).contains(&self.eyez) {
            return Err(invalid_reframe(format!(
                "取景防拉伸球心后移系数 eyez ({:.3}) 必须落在 [0, 1] 区间内",
                self.eyez
            )));
        }
        let max_fov = match self.projection {
            ReframeProjection::Perspective if self.eyez <= 1e-4 => 160.0_f32,
            ReframeProjection::Linear => 160.0_f32,
            ReframeProjection::Perspective | ReframeProjection::Natural => 175.0_f32,
            ReframeProjection::Equidistant | ReframeProjection::Stereographic => 320.0_f32,
        };
        if !(5.0_f32..=max_fov).contains(&self.fov_deg) {
            return Err(invalid_reframe(format!(
                "取景垂直视场角 {:.2}° 超出 {} 投影允许范围 [5, {max_fov}]",
                self.fov_deg,
                self.projection.name()
            )));
        }
        Ok(())
    }

    /// 计算行主序虚拟相机旋转矩阵 `R_view = R_yaw · R_pitch · R_roll`。
    #[must_use]
    pub fn view_rotation(&self) -> [f32; 9] {
        let (sy, cy) = self.yaw_deg.to_radians().sin_cos();
        let (sp, cp) = self.pitch_deg.to_radians().sin_cos();
        let (sr, cr) = self.roll_deg.to_radians().sin_cos();
        let r_yaw = [cy, 0.0, sy, 0.0, 1.0, 0.0, -sy, 0.0, cy];
        let r_pitch = [1.0, 0.0, 0.0, 0.0, cp, -sp, 0.0, sp, cp];
        let r_roll = [cr, -sr, 0.0, sr, cr, 0.0, 0.0, 0.0, 1.0];
        mat3_mul(&mat3_mul(&r_yaw, &r_pitch), &r_roll)
    }

    /// 合成单步取景矩阵 `M_reframe = M_global · B · R_view`（行主序）。
    ///
    /// 对任意相机本地单位射线 `d_cam`，`normalize(M_reframe · d_cam)` 即为未旋转柱面球面方向，
    /// 与 `GlobalRotation` 着色器的输入/输出球面约定完全一致。
    ///
    /// # Errors
    ///
    /// 相机参数非法或全局旋转矩阵退化时返回 [`ErrorCode::InvalidArgument`]。
    pub fn compose_reframe_matrix(&self, global: &GlobalRotation3) -> Result<[f32; 9]> {
        self.validate()?;
        if !finite_non_degenerate_rotation(&global.values) {
            return Err(invalid_reframe("全局旋转矩阵包含非有限值或已经退化"));
        }
        let view = self.view_rotation();
        let in_erp = mat3_mul(&CAMERA_TO_ERP_BASIS, &view);
        Ok(mat3_mul(&global.values, &in_erp))
    }

    /// 给定像面归一化坐标 `ndc_x, ndc_y ∈ [-1, 1]` 与宽高比 `aspect = width / height`，
    /// 生成相机本地单位射线 `d_cam`。
    #[must_use]
    pub fn camera_ray(&self, ndc_x: f32, ndc_y: f32, aspect: f32) -> [f32; 3] {
        let half_fov = self.fov_deg.to_radians() * 0.5;
        match self.projection {
            ReframeProjection::Perspective
            | ReframeProjection::Natural
            | ReframeProjection::Linear => {
                let ez = self.effective_eyez_for_aspect(aspect);
                if ez <= 1e-6 {
                    let tan_y = half_fov.tan();
                    let x = ndc_x * tan_y * aspect;
                    let y = ndc_y * tan_y;
                    return normalize3([x, y, 1.0]).unwrap_or([0.0, 0.0, 1.0]);
                }
                let (sh, ch) = half_fov.sin_cos();
                let scale_y = sh / (ch + ez).max(1e-5);
                let px = ndc_x * aspect * scale_y;
                let py = ndc_y * scale_y;
                let r_sq = px * px + py * py;
                let disc = (1.0 + r_sq * (1.0 - ez * ez)).max(0.0);
                let s = (ez + disc.sqrt()) / (1.0 + r_sq);
                normalize3([s * px, s * py, s - ez]).unwrap_or([0.0, 0.0, 1.0])
            }
            ReframeProjection::Equidistant => {
                let px = ndc_x * aspect;
                let py = ndc_y;
                let r = px.hypot(py);
                let theta = r * half_fov;
                let (s, c) = theta.sin_cos();
                if r > 1e-7 {
                    [s * px / r, s * py / r, c]
                } else {
                    [0.0, 0.0, 1.0]
                }
            }
            ReframeProjection::Stereographic => {
                let scale = (half_fov * 0.5).tan();
                let px = ndc_x * aspect * scale;
                let py = ndc_y * scale;
                let r_sq = px * px + py * py;
                let denom = 1.0 + r_sq;
                [2.0 * px / denom, 2.0 * py / denom, (1.0 - r_sq) / denom]
            }
        }
    }

    /// 反向检测：判断某条相机本地单位射线是否落入当前像面 `[-1, 1]²` 视锥内。
    #[must_use]
    pub fn contains_camera_ray(&self, d_cam: [f32; 3], aspect: f32) -> bool {
        let half_fov = self.fov_deg.to_radians() * 0.5;
        match self.projection {
            ReframeProjection::Perspective
            | ReframeProjection::Natural
            | ReframeProjection::Linear => {
                let ez = self.effective_eyez_for_aspect(aspect);
                let denom = d_cam[2] + ez;
                if denom <= 1e-5 {
                    return false;
                }
                let scale_y = if ez <= 1e-6 {
                    half_fov.tan().max(1e-6)
                } else {
                    let (sh, ch) = half_fov.sin_cos();
                    (sh / (ch + ez).max(1e-5)).max(1e-6)
                };
                let ndc_x = d_cam[0] / (denom * scale_y * aspect);
                let ndc_y = d_cam[1] / (denom * scale_y);
                ndc_x.abs() <= 1.0 && ndc_y.abs() <= 1.0
            }
            ReframeProjection::Equidistant => {
                let theta = d_cam[2].clamp(-1.0, 1.0).acos();
                let r = theta / half_fov.max(1e-6);
                let sin_t = d_cam[0].hypot(d_cam[1]);
                let (px, py) = if sin_t > 1e-7 {
                    (r * d_cam[0] / sin_t, r * d_cam[1] / sin_t)
                } else {
                    (0.0, 0.0)
                };
                (px / aspect).abs() <= 1.0 && py.abs() <= 1.0
            }
            ReframeProjection::Stereographic => {
                if d_cam[2] <= -0.999_999 {
                    return false;
                }
                let scale = (half_fov * 0.5).tan().max(1e-6);
                let px = d_cam[0] / (1.0 + d_cam[2]);
                let py = d_cam[1] / (1.0 + d_cam[2]);
                (px / (scale * aspect)).abs() <= 1.0 && (py / scale).abs() <= 1.0
            }
        }
    }
}

/// 将未旋转柱面球面单位方向转换为 `Cylinder` 纹理坐标 `(u_cyl, v_cyl) ∈ [0, 1]²`。
///
/// 常量与求值语义与 `global_rotation.glsl` 严格对齐：`u_cyl` 对应经度、`v_cyl` 对应纬度
/// （`0` 为 slave 极点、`0.5` 为接缝赤道、`1` 为 master 极点）。
#[must_use]
pub fn sphere_direction_to_cylinder_uv(rotated: [f32; 3]) -> Option<[f32; 2]> {
    let r = normalize3(rotated)?;
    let pi = f32::from_bits(0x4049_0fda);
    let two_pi = f32::from_bits(0x40c9_0fda);
    let angle = r[1].atan2(r[0]);
    let shifted = angle + pi;
    let wrapped = if shifted < 0.0 {
        angle + f32::from_bits(0x4116_cbe4)
    } else if shifted > two_pi {
        angle - pi
    } else {
        shifted
    };
    let u = wrapped * f32::from_bits(0x3e22_f984);
    let v = r[2].clamp(-1.0, 1.0).acos() * f32::from_bits(0x3ea2_f984);
    if !u.is_finite() || !v.is_finite() {
        return None;
    }
    Some([u.clamp(0.0, 1.0), v.clamp(0.0, 1.0)])
}

/// 关键帧插值曲线。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ReframeInterpolation {
    /// 线性插值。
    Linear,
    /// 余弦缓入缓出（Smoothstep / Ease-In-Out），运镜启停自然。
    #[default]
    Smooth,
}

/// 单条取景关键帧。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReframeKeyframe {
    /// 会话内帧序号（从 0 起递增）。
    pub frame: u64,
    /// 该帧的虚拟取景相机姿态与视场角。
    pub camera: ReframeCamera,
}

/// 取景关键帧轨道：给定帧号，产出当前帧的虚拟相机参数。
#[derive(Clone, Debug, PartialEq)]
pub struct ReframeTrack {
    keyframes: Vec<ReframeKeyframe>,
    interpolation: ReframeInterpolation,
}

fn lerp_angle_deg(a: f32, b: f32, t: f32) -> f32 {
    let mut delta = (b - a).rem_euclid(360.0);
    if delta > 180.0 {
        delta -= 360.0;
    }
    a + delta * t
}

impl ReframeTrack {
    /// 构造固定机位（无运镜）的取景轨道。
    ///
    /// # Errors
    ///
    /// 相机参数非法时返回 [`ErrorCode::InvalidArgument`]。
    pub fn constant(camera: ReframeCamera) -> Result<Self> {
        camera.validate()?;
        Ok(Self {
            keyframes: vec![ReframeKeyframe { frame: 0, camera }],
            interpolation: ReframeInterpolation::Linear,
        })
    }

    /// 由按帧号严格递增的关键帧列表构造取景轨道。
    ///
    /// # Errors
    ///
    /// 列表为空、帧号未严格递增或任一相机参数非法时返回 [`ErrorCode::InvalidArgument`]。
    pub fn from_keyframes(
        keyframes: Vec<ReframeKeyframe>,
        interpolation: ReframeInterpolation,
    ) -> Result<Self> {
        if keyframes.is_empty() {
            return Err(invalid_reframe("取景关键帧列表不能为空"));
        }
        let mut previous: Option<u64> = None;
        for kf in &keyframes {
            kf.camera.validate()?;
            if let Some(prev) = previous
                && kf.frame <= prev
            {
                return Err(invalid_reframe("取景关键帧帧号必须严格递增"));
            }
            previous = Some(kf.frame);
        }
        Ok(Self {
            keyframes,
            interpolation,
        })
    }

    /// 轨道内的关键帧切片。
    #[must_use]
    pub fn keyframes(&self) -> &[ReframeKeyframe] {
        &self.keyframes
    }

    /// 采样指定帧号的虚拟相机姿态。超出首尾关键帧时夹紧到端点。
    #[must_use]
    pub fn camera_at(&self, frame: u64) -> ReframeCamera {
        let Some(first) = self.keyframes.first() else {
            return ReframeCamera::default();
        };
        if frame <= first.frame || self.keyframes.len() == 1 {
            return first.camera;
        }
        if let Some(last) = self.keyframes.last()
            && frame >= last.frame
        {
            return last.camera;
        }
        let idx = self
            .keyframes
            .partition_point(|kf| kf.frame <= frame)
            .saturating_sub(1);
        let a = &self.keyframes[idx];
        let b = &self.keyframes[(idx + 1).min(self.keyframes.len() - 1)];
        if a.frame == b.frame {
            return a.camera;
        }
        let raw_t = (frame - a.frame) as f32 / (b.frame - a.frame) as f32;
        let t = match self.interpolation {
            ReframeInterpolation::Linear => raw_t,
            ReframeInterpolation::Smooth => 0.5 * (1.0 - (PI * raw_t).cos()),
        };
        let (projection, eyez) = if a.camera.projection == b.camera.projection {
            (
                a.camera.projection,
                (a.camera.eyez + (b.camera.eyez - a.camera.eyez) * t).clamp(0.0, 1.0),
            )
        } else if a.camera.projection != ReframeProjection::Equidistant
            && b.camera.projection != ReframeProjection::Equidistant
        {
            let ez_a = a.camera.effective_eyez();
            let ez_b = b.camera.effective_eyez();
            (
                ReframeProjection::Perspective,
                (ez_a + (ez_b - ez_a) * t).clamp(0.0, 1.0),
            )
        } else if t < 0.5 {
            (a.camera.projection, a.camera.eyez)
        } else {
            (b.camera.projection, b.camera.eyez)
        };
        ReframeCamera {
            yaw_deg: lerp_angle_deg(a.camera.yaw_deg, b.camera.yaw_deg, t),
            pitch_deg: a.camera.pitch_deg + (b.camera.pitch_deg - a.camera.pitch_deg) * t,
            roll_deg: lerp_angle_deg(a.camera.roll_deg, b.camera.roll_deg, t),
            fov_deg: a.camera.fov_deg + (b.camera.fov_deg - a.camera.fov_deg) * t,
            projection,
            eyez,
        }
    }
}

/// 物理镜头角色。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum EyeRole {
    /// 主目（Camera00 / 柱面 `v > upper` 半球）。
    Master,
    /// 副目（Camera01 / 柱面 `v < lower` 半球）。
    Slave,
}

/// 本帧或本 GOP 所需解码/访问的镜头集合。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum RequiredEyes {
    /// 仅需要主目。
    MasterOnly,
    /// 仅需要副目。
    SlaveOnly,
    /// 双目都需要。
    #[default]
    Both,
}

impl RequiredEyes {
    /// 从单颗镜头构造。
    #[must_use]
    pub const fn from_eye(eye: EyeRole) -> Self {
        match eye {
            EyeRole::Master => Self::MasterOnly,
            EyeRole::Slave => Self::SlaveOnly,
        }
    }

    /// 合并两个需求集合。
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        match (self, other) {
            (Self::MasterOnly, Self::MasterOnly) => Self::MasterOnly,
            (Self::SlaveOnly, Self::SlaveOnly) => Self::SlaveOnly,
            _ => Self::Both,
        }
    }

    /// 是否需要主目。
    #[must_use]
    pub const fn needs_master(self) -> bool {
        matches!(self, Self::MasterOnly | Self::Both)
    }

    /// 是否需要副目。
    #[must_use]
    pub const fn needs_slave(self) -> bool {
        matches!(self, Self::SlaveOnly | Self::Both)
    }
}

/// 接缝环上一段连续经度弧 `[u_start, u_start + u_span)`（在 `S¹ = [0, 1)` 上取模，支持跨 0/1）。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SeamArc {
    /// 起始归一化经度 `[0, 1)`。
    pub u_start: f32,
    /// 弧长 `(0, 1]`。`>= 0.999` 表示整圈。
    pub u_span: f32,
}

/// 接缝带上的局部列处理窗口（支持环绕取模与整帧像素跳过）。
///
/// - `skip == true`：本帧不显示接缝（如 `WarmupSeam` / `SingleEye`），可跳过高分辨像素写出，
///   同时保持上游时序状态与分析正常推进；
/// - `skip == false && col_count == 0`：处理整宽 `[0, width)`；
/// - `skip == false && col_count > 0`：仅处理 `(col_begin + k) % width`（`0 <= k < col_count`）。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SeamColumnRoi {
    /// 起始列（像素，`[0, width)`）。
    pub col_begin: u32,
    /// 连续列数（0 表示整宽）。
    pub col_count: u32,
    /// 是否跳过高分辨像素写出。
    pub skip: bool,
}

impl SeamColumnRoi {
    /// 整宽处理。
    #[must_use]
    pub const fn full() -> Self {
        Self {
            col_begin: 0,
            col_count: 0,
            skip: false,
        }
    }

    /// 跳过高分辨像素写出（预热或单目帧）。
    #[must_use]
    pub const fn skip() -> Self {
        Self {
            col_begin: 0,
            col_count: 0,
            skip: true,
        }
    }

    /// 是否需要跳过高分辨像素写出。
    #[must_use]
    pub const fn is_skip(self) -> bool {
        self.skip
    }

    /// 打包为单个 `u64` 供无锁原子传递（最高位为 `skip`，高 31 位为 `col_begin`，低 32 位为 `col_count`）。
    #[must_use]
    pub const fn pack(self) -> u64 {
        let skip_bit = if self.skip { 1_u64 << 63 } else { 0 };
        let begin_bits = ((self.col_begin as u64) & 0x7fff_ffff) << 32;
        skip_bit | begin_bits | (self.col_count as u64)
    }

    /// 从 [`Self::pack`] 产出的 `u64` 解包。
    #[must_use]
    pub const fn unpack(bits: u64) -> Self {
        Self {
            col_begin: ((bits >> 32) & 0x7fff_ffff) as u32,
            col_count: (bits & 0xffff_ffff) as u32,
            skip: (bits >> 63) != 0,
        }
    }
}

impl Default for SeamArc {
    fn default() -> Self {
        Self::full()
    }
}

impl SeamArc {
    /// 覆盖整圈 360° 的弧。
    #[must_use]
    pub const fn full() -> Self {
        Self {
            u_start: 0.0,
            u_span: 1.0,
        }
    }

    /// 是否覆盖整圈。
    #[must_use]
    pub fn is_full(&self) -> bool {
        self.u_span >= 0.999
    }

    /// 将弧按目标宽度 `width` 与双侧安全余量 `halo`（像素）转为环绕列窗口 [`SeamColumnRoi`]。
    #[must_use]
    pub fn to_column_roi(&self, width: u32, halo: u32) -> SeamColumnRoi {
        if width == 0 || self.is_full() {
            return SeamColumnRoi::full();
        }
        let wf = width as f32;
        let start = ((self.u_start.rem_euclid(1.0) * wf).floor() as u32) % width;
        let span = (self.u_span.clamp(0.0, 1.0) * wf).ceil().max(1.0) as u32;
        let padded_span = span.saturating_add(halo.saturating_mul(2));
        if padded_span >= width {
            return SeamColumnRoi::full();
        }
        let padded_start = (start + width - (halo % width)) % width;
        SeamColumnRoi {
            col_begin: padded_start,
            col_count: padded_span,
            skip: false,
        }
    }

    /// 将弧展开为 1 段或 2 段（跨 `u = 0/1` 时）连续列区间 `[x_begin, x_end)`。
    /// 第二段为空时为 `(0, 0)`。
    #[must_use]
    pub fn column_ranges(&self, width: u32) -> [(u32, u32); 2] {
        if width == 0 {
            return [(0, 0), (0, 0)];
        }
        if self.is_full() {
            return [(0, width), (0, 0)];
        }
        let wf = width as f32;
        let start = (self.u_start.rem_euclid(1.0) * wf).floor() as u32;
        let span_cols = (self.u_span.clamp(0.0, 1.0) * wf).ceil().max(1.0) as u32;
        let end = start.saturating_add(span_cols);
        if end <= width {
            [(start, end), (0, 0)]
        } else {
            let wrap_end = (end - width).min(start);
            [(start, width), (0, wrap_end)]
        }
    }
}

/// 单帧按需拼接执行指令（由 [`FrustumVisibilityPlanner`] 生成）。
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FrameStitchDirective {
    /// 视锥完全落在单颗镜头有效视场内：跳过 `PanoRect`、光流、动态接缝与 Blend。
    SingleEye {
        /// 本帧实际渲染使用的镜头。
        eye: EyeRole,
        /// 颜色补偿淡入淡出权重（`0.0` 表示完全跳过 CPST）。
        cpst_weight: f32,
    },
    /// 预热帧：画面仍纯单目直出，但提前唤醒接缝/光流/补偿管线以填充时域滑窗。
    WarmupSeam {
        /// 本帧画面显示使用的单镜头。
        display_eye: EyeRole,
        /// 颜色补偿淡入权重。
        cpst_weight: f32,
        /// 即将进入视锥的接缝弧段。
        arc: SeamArc,
    },
    /// 视锥穿过接缝带：需要渲染并合成接缝（仅局部弧段 `arc` 落入视锥）。
    PartialSeam {
        /// 落入视锥的最小接缝经度弧段。
        arc: SeamArc,
        /// 颜色补偿权重（通常为 `1.0`）。
        cpst_weight: f32,
    },
}

impl FrameStitchDirective {
    /// 本帧是否需要运行上游接缝管线（`PanoRect` + 光流 + 合成/补偿）。
    #[must_use]
    pub const fn needs_seam_pipeline(&self) -> bool {
        !matches!(self, Self::SingleEye { .. })
    }

    /// 本帧最终取景画面是否实际采样 `seam` 纹理。
    #[must_use]
    pub const fn displays_seam(&self) -> bool {
        matches!(self, Self::PartialSeam { .. })
    }

    /// 本帧高分辨接缝补偿/融合需要写出的局部列窗口（`SingleEye`/`WarmupSeam` 返回跳过）。
    #[must_use]
    pub fn seam_column_roi(&self, width: u32, halo: u32) -> SeamColumnRoi {
        match self {
            Self::SingleEye { .. } | Self::WarmupSeam { .. } => SeamColumnRoi::skip(),
            Self::PartialSeam { arc, .. } => arc.to_column_roi(width, halo),
        }
    }

    /// 本帧所需解码/读取的物理镜头集合。
    #[must_use]
    pub const fn required_eyes(&self) -> RequiredEyes {
        match *self {
            Self::SingleEye { eye, .. } => RequiredEyes::from_eye(eye),
            Self::WarmupSeam { .. } | Self::PartialSeam { .. } => RequiredEyes::Both,
        }
    }

    /// 本帧逐列颜色补偿（CPST）权重。
    #[must_use]
    pub const fn cpst_weight(&self) -> f32 {
        match *self {
            Self::SingleEye { cpst_weight, .. }
            | Self::WarmupSeam { cpst_weight, .. }
            | Self::PartialSeam { cpst_weight, .. } => cpst_weight,
        }
    }

    /// 若本帧涉及接缝（预热或显示），返回接缝经度弧段。
    #[must_use]
    pub const fn seam_arc(&self) -> Option<SeamArc> {
        match *self {
            Self::SingleEye { .. } => None,
            Self::WarmupSeam { arc, .. } | Self::PartialSeam { arc, .. } => Some(arc),
        }
    }
}

/// 视锥可见性规划参数。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VisibilityPlanOptions {
    /// 取景输出宽（像素）。
    pub output_width: u32,
    /// 取景输出高（像素）。
    pub output_height: u32,
    /// 接缝带占柱面高度的比例（通常为 `0.2`）。
    pub stitch_width: f32,
    /// CPST 过渡带相对柱面高度的最大比例。
    pub ext_alpha_ratio: f32,
    /// 纬度安全边距（覆盖卷帘网格畸变与边缘双线性采样半径）。
    pub seam_margin_v: f32,
    /// 经度弧段左右安全边距（归一化 `u`）。
    pub arc_halo_u: f32,
    /// 从单镜头切入接缝前的时域光流预热帧数（覆盖 3 帧滑窗与动态接缝历史）。
    pub warmup_frames: usize,
    /// 进出接缝时的颜色补偿平滑过渡帧数。
    pub cpst_ramp_frames: usize,
}

impl Default for VisibilityPlanOptions {
    fn default() -> Self {
        Self {
            output_width: 1920,
            output_height: 1080,
            stitch_width: 0.2,
            ext_alpha_ratio: 0.08,
            seam_margin_v: 0.015,
            arc_halo_u: 0.02,
            warmup_frames: 4,
            cpst_ramp_frames: 15,
        }
    }
}

/// 单帧原始几何可见性结果（未施加跨帧预热前）。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RawFrameVisibility {
    /// 视锥覆盖的最小柱面 `v`。
    pub v_min: f32,
    /// 视锥覆盖的最大柱面 `v`。
    pub v_max: f32,
    /// 若相交，为最小覆盖接缝弧段；否则为 `None`。
    pub seam_arc: Option<SeamArc>,
    /// 当 `seam_arc` 为 `None` 时指示完全落入哪颗镜头。
    pub dominant_eye: EyeRole,
    /// 视锥是否落入 CPST 过渡带。
    pub touches_cpst_zone: bool,
}

/// 全轨可见性统计报告（供 CLI / 工作台展示加速比与跳帧分布）。
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct VisibilitySummary {
    /// 总帧数。
    pub total_frames: usize,
    /// 纯主目单镜头直出帧数。
    pub single_eye_master_frames: usize,
    /// 纯副目单镜头直出帧数。
    pub single_eye_slave_frames: usize,
    /// 时域预热帧数。
    pub warmup_frames: usize,
    /// 局部跨接缝帧数。
    pub partial_seam_frames: usize,
    /// 覆盖整圈接缝帧数（含在 `partial_seam_frames` 中）。
    pub full_seam_frames: usize,
    /// 跨接缝帧的平均接缝弧段占比 `(0, 1]`。
    pub average_seam_arc_fraction: f32,
}

/// GOP 级解码需求条目。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GopDecodeEntry {
    /// GOP 起始帧序号（含）。
    pub start_frame: usize,
    /// GOP 结束帧序号（不含）。
    pub end_frame: usize,
    /// 本 GOP 所需解码的镜头集合。
    pub required_eyes: RequiredEyes,
}

/// 全轨视锥可见性规划器。
pub struct FrustumVisibilityPlanner;

impl FrustumVisibilityPlanner {
    /// 对单帧执行 17×17 网格 + 两极解析反投影求交，判定视锥与接缝带的位置关系。
    #[must_use]
    pub fn analyze_frame(
        m_reframe: &[f32; 9],
        camera: &ReframeCamera,
        options: &VisibilityPlanOptions,
    ) -> RawFrameVisibility {
        const SAMPLES: usize = 17;
        let aspect = if options.output_height > 0 {
            options.output_width as f32 / options.output_height as f32
        } else {
            16.0 / 9.0
        };
        let lower = 0.5 - options.stitch_width * 0.5;
        let upper = 0.5 + options.stitch_width * 0.5;
        let seam_lo = (lower - options.seam_margin_v).max(0.0);
        let seam_hi = (upper + options.seam_margin_v).min(1.0);

        let mut v_min = 1.0_f32;
        let mut v_max = 0.0_f32;
        let mut seam_us: Vec<f32> = Vec::new();
        let mut crosses_lower = false;
        let mut crosses_upper = false;

        for iy in 0..SAMPLES {
            let ndc_y = (iy as f32 / (SAMPLES - 1) as f32) * 2.0 - 1.0;
            for ix in 0..SAMPLES {
                let ndc_x = (ix as f32 / (SAMPLES - 1) as f32) * 2.0 - 1.0;
                let d_cam = camera.camera_ray(ndc_x, ndc_y, aspect);
                let rotated = mat3_vec(m_reframe, d_cam);
                let Some([u, v]) = sphere_direction_to_cylinder_uv(rotated) else {
                    continue;
                };
                v_min = v_min.min(v);
                v_max = v_max.max(v);
                if v <= seam_lo {
                    crosses_lower = true;
                }
                if v >= seam_hi {
                    crosses_upper = true;
                }
                if v >= seam_lo && v <= seam_hi {
                    seam_us.push(u);
                }
            }
        }

        // 解析检测南北两极 `(0, 0, ±1)` 是否落在视锥内部：防止网格点恰好跨过极点漏检。
        for (pole_z, pole_v) in [(1.0_f32, 0.0_f32), (-1.0_f32, 1.0_f32)] {
            let d_cam = mat3_transpose_vec(m_reframe, [0.0, 0.0, pole_z]);
            if let Some(unit) = normalize3(d_cam)
                && camera.contains_camera_ray(unit, aspect)
            {
                v_min = v_min.min(pole_v);
                v_max = v_max.max(pole_v);
            }
        }

        let touches_seam = !seam_us.is_empty() || (crosses_lower && crosses_upper);
        let seam_arc = if touches_seam {
            if seam_us.len() < 2 {
                Some(SeamArc::full())
            } else {
                Some(minimal_circular_arc(&mut seam_us, options.arc_halo_u))
            }
        } else {
            None
        };

        let dominant_eye = if f32::midpoint(v_min, v_max) < 0.5 {
            EyeRole::Slave
        } else {
            EyeRole::Master
        };
        let cpst_lo = (lower - options.ext_alpha_ratio - options.seam_margin_v).max(0.0);
        let cpst_hi = (upper + options.ext_alpha_ratio + options.seam_margin_v).min(1.0);
        let touches_cpst_zone = v_max >= cpst_lo && v_min <= cpst_hi;

        RawFrameVisibility {
            v_min,
            v_max,
            seam_arc,
            dominant_eye,
            touches_cpst_zone,
        }
    }

    /// 针对整段视频的全局旋转序列与取景轨道，生成每帧按需拼接指令（含前瞻预热与 CPST 淡入淡出）。
    ///
    /// # Errors
    ///
    /// 任一帧的全局旋转矩阵非法或输出尺寸为零时返回 [`ErrorCode::InvalidArgument`]。
    pub fn plan_timeline(
        global_rotations: &[GlobalRotation3],
        track: &ReframeTrack,
        options: &VisibilityPlanOptions,
    ) -> Result<Vec<FrameStitchDirective>> {
        if options.output_width == 0 || options.output_height == 0 {
            return Err(invalid_reframe("取景输出尺寸不能为零"));
        }
        let n = global_rotations.len();
        let mut raw = Vec::with_capacity(n);
        for (i, global) in global_rotations.iter().enumerate() {
            let camera = track.camera_at(i as u64);
            let m_reframe = camera.compose_reframe_matrix(global)?;
            raw.push(Self::analyze_frame(&m_reframe, &camera, options));
        }

        // Pass 1：计算每帧距离最近跨接缝帧的步数，用于前瞻预热与平滑 CPST 权重。
        let mut dist_to_next_seam = vec![usize::MAX; n];
        let mut dist_from_prev_seam = vec![usize::MAX; n];
        for i in 0..n {
            if raw[i].seam_arc.is_some() {
                dist_from_prev_seam[i] = 0;
            } else if i > 0 && dist_from_prev_seam[i - 1] != usize::MAX {
                dist_from_prev_seam[i] = dist_from_prev_seam[i - 1] + 1;
            }
        }
        for i in (0..n).rev() {
            if raw[i].seam_arc.is_some() {
                dist_to_next_seam[i] = 0;
            } else if i + 1 < n && dist_to_next_seam[i + 1] != usize::MAX {
                dist_to_next_seam[i] = dist_to_next_seam[i + 1] + 1;
            }
        }

        // Pass 2：合成每帧最终指令。
        let mut directives = Vec::with_capacity(n);
        for i in 0..n {
            let r = raw[i];
            if let Some(arc) = r.seam_arc {
                directives.push(FrameStitchDirective::PartialSeam {
                    arc,
                    cpst_weight: 1.0,
                });
                continue;
            }

            let d_next = dist_to_next_seam[i];
            let d_prev = dist_from_prev_seam[i];
            let d_min = d_next.min(d_prev);
            let cpst_weight = if r.touches_cpst_zone
                && options.cpst_ramp_frames > 0
                && d_min <= options.cpst_ramp_frames
            {
                let t = 1.0 - (d_min as f32 / (options.cpst_ramp_frames + 1) as f32);
                t * t * (3.0 - 2.0 * t)
            } else {
                0.0
            };

            if options.warmup_frames > 0 && d_next <= options.warmup_frames {
                let upcoming_arc = raw
                    .get(i + d_next)
                    .and_then(|v| v.seam_arc)
                    .unwrap_or_else(SeamArc::full);
                directives.push(FrameStitchDirective::WarmupSeam {
                    display_eye: r.dominant_eye,
                    cpst_weight,
                    arc: upcoming_arc,
                });
            } else {
                directives.push(FrameStitchDirective::SingleEye {
                    eye: r.dominant_eye,
                    cpst_weight,
                });
            }
        }

        Ok(directives)
    }

    /// 汇总全轨可见性统计。
    #[must_use]
    pub fn summarize(directives: &[FrameStitchDirective]) -> VisibilitySummary {
        let mut s = VisibilitySummary {
            total_frames: directives.len(),
            ..VisibilitySummary::default()
        };
        let mut arc_sum = 0.0_f64;
        for d in directives {
            match *d {
                FrameStitchDirective::SingleEye {
                    eye: EyeRole::Master,
                    ..
                } => s.single_eye_master_frames += 1,
                FrameStitchDirective::SingleEye {
                    eye: EyeRole::Slave,
                    ..
                } => s.single_eye_slave_frames += 1,
                FrameStitchDirective::WarmupSeam { .. } => s.warmup_frames += 1,
                FrameStitchDirective::PartialSeam { arc, .. } => {
                    s.partial_seam_frames += 1;
                    if arc.is_full() {
                        s.full_seam_frames += 1;
                    }
                    arc_sum += f64::from(arc.u_span);
                }
            }
        }
        if s.partial_seam_frames > 0 {
            s.average_seam_arc_fraction = (arc_sum / s.partial_seam_frames as f64) as f32;
        }
        s
    }

    /// 将逐帧指令按 GOP 关键帧边界聚合成 GOP 级镜头解码计划。
    #[must_use]
    pub fn plan_gop_decode_mask(
        directives: &[FrameStitchDirective],
        gop_starts: &[usize],
    ) -> Vec<GopDecodeEntry> {
        if directives.is_empty() {
            return Vec::new();
        }
        let mut boundaries: Vec<usize> = gop_starts
            .iter()
            .copied()
            .filter(|&idx| idx < directives.len())
            .collect();
        if boundaries.first() != Some(&0) {
            boundaries.insert(0, 0);
        }
        boundaries.sort_unstable();
        boundaries.dedup();

        let mut entries = Vec::with_capacity(boundaries.len());
        for (i, &start) in boundaries.iter().enumerate() {
            let end = boundaries.get(i + 1).copied().unwrap_or(directives.len());
            if start >= end {
                continue;
            }
            let mut req = directives[start].required_eyes();
            for d in &directives[start + 1..end] {
                req = req.union(d.required_eyes());
            }
            entries.push(GopDecodeEntry {
                start_frame: start,
                end_frame: end,
                required_eyes: req,
            });
        }
        entries
    }
}

/// 在圆周 `S¹ = [0, 1)` 上求覆盖所有采样点 `us` 的最小连续弧段，并在两端各加 `halo`。
fn minimal_circular_arc(us: &mut [f32], halo: f32) -> SeamArc {
    us.sort_by(f32::total_cmp);
    let n = us.len();
    let mut max_gap = -1.0_f32;
    let mut max_gap_after = 0usize;
    for i in 0..n {
        let next = if i + 1 < n { us[i + 1] } else { us[0] + 1.0 };
        let gap = next - us[i];
        if gap > max_gap {
            max_gap = gap;
            max_gap_after = i;
        }
    }
    let raw_start = if max_gap_after + 1 < n {
        us[max_gap_after + 1]
    } else {
        us[0]
    };
    let raw_span = (1.0 - max_gap).clamp(0.0, 1.0);
    let expanded_span = (raw_span + 2.0 * halo).min(1.0);
    if expanded_span >= 0.78 {
        return SeamArc::full();
    }
    let start = (raw_start - halo).rem_euclid(1.0);
    SeamArc {
        u_start: start,
        u_span: expanded_span,
    }
}

/// 保留常量导出用于辅助计算（与 `global_rotation` 对齐验证）。
#[must_use]
pub const fn half_pi() -> f32 {
    FRAC_PI_2
}

/// 保留常量导出用于角度换算。
#[must_use]
pub const fn full_turn() -> f32 {
    TAU
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seam_column_roi_pack_and_wrap_around() {
        let roi = SeamColumnRoi {
            col_begin: 7600,
            col_count: 240,
            skip: false,
        };
        assert_eq!(SeamColumnRoi::unpack(roi.pack()), roi);
        let skip = SeamColumnRoi::skip();
        assert_eq!(SeamColumnRoi::unpack(skip.pack()), skip);
        assert!(skip.is_skip());

        // 跨越 u=0/1 边界时应正确环绕起点并保留安全余量。
        let arc = SeamArc {
            u_start: 0.99,
            u_span: 0.05,
        };
        let wrapped = arc.to_column_roi(7680, 16);
        assert!(!wrapped.is_skip());
        assert_eq!(wrapped.col_begin, ((0.99_f32 * 7680.0).floor() as u32) - 16);
        assert_eq!(wrapped.col_count, ((0.05_f32 * 7680.0).ceil() as u32) + 32);

        // WarmupSeam 与 SingleEye 跳过高分辨像素写出。
        assert!(
            FrameStitchDirective::WarmupSeam {
                display_eye: EyeRole::Master,
                cpst_weight: 0.0,
                arc,
            }
            .seam_column_roi(7680, 16)
            .is_skip()
        );
        assert!(
            FrameStitchDirective::SingleEye {
                eye: EyeRole::Master,
                cpst_weight: 0.0,
            }
            .seam_column_roi(7680, 16)
            .is_skip()
        );
    }

    #[test]
    fn center_ray_maps_to_equator_center_with_identity_global() {
        let camera = ReframeCamera::default();
        let m = camera
            .compose_reframe_matrix(&GlobalRotation3::default())
            .ok();
        assert!(m.is_some());
        if let Some(m) = m {
            let d = camera.camera_ray(0.0, 0.0, 16.0 / 9.0);
            let r = mat3_vec(&m, d);
            // 中心射线 (-1, 0, 0) -> atan2(0, -1) = pi -> shifted = 2pi -> u = 1.0 or 0.0, v = 0.5
            let uv = sphere_direction_to_cylinder_uv(r);
            assert!(uv.is_some());
            if let Some([_u, v]) = uv {
                assert!((v - 0.5).abs() < 1e-4, "expected equator v=0.5, got {v}");
            }
        }
    }

    #[test]
    fn looking_straight_at_slave_or_master_pole_is_single_eye() {
        let options = VisibilityPlanOptions::default();
        // Pitch +90° looks toward -Y_cam -> (0, 0, -1) in ERP -> v_cyl = 1.0 (Master pole).
        let master_cam = ReframeCamera {
            pitch_deg: 90.0,
            fov_deg: 75.0,
            ..ReframeCamera::default()
        };
        let m_master = master_cam
            .compose_reframe_matrix(&GlobalRotation3::default())
            .ok();
        assert!(m_master.is_some());
        if let Some(m) = m_master {
            let vis = FrustumVisibilityPlanner::analyze_frame(&m, &master_cam, &options);
            assert!(vis.seam_arc.is_none());
            assert_eq!(vis.dominant_eye, EyeRole::Master);
        }

        // Pitch -90° looks toward +Y_cam -> (0, 0, +1) in ERP -> v_cyl = 0.0 (Slave pole).
        let slave_cam = ReframeCamera {
            pitch_deg: -90.0,
            fov_deg: 75.0,
            ..ReframeCamera::default()
        };
        let m_slave = slave_cam
            .compose_reframe_matrix(&GlobalRotation3::default())
            .ok();
        assert!(m_slave.is_some());
        if let Some(m) = m_slave {
            let vis = FrustumVisibilityPlanner::analyze_frame(&m, &slave_cam, &options);
            assert!(vis.seam_arc.is_none());
            assert_eq!(vis.dominant_eye, EyeRole::Slave);
        }
    }

    #[test]
    fn pan_from_pole_across_equator_generates_warmup_and_partial_seam() {
        let track = ReframeTrack::from_keyframes(
            vec![
                ReframeKeyframe {
                    frame: 0,
                    camera: ReframeCamera {
                        pitch_deg: 85.0,
                        fov_deg: 60.0,
                        ..ReframeCamera::default()
                    },
                },
                ReframeKeyframe {
                    frame: 30,
                    camera: ReframeCamera {
                        pitch_deg: 0.0,
                        fov_deg: 60.0,
                        ..ReframeCamera::default()
                    },
                },
            ],
            ReframeInterpolation::Linear,
        )
        .ok();
        assert!(track.is_some());
        if let Some(track) = track {
            let globals = vec![GlobalRotation3::default(); 31];
            let options = VisibilityPlanOptions {
                warmup_frames: 4,
                cpst_ramp_frames: 10,
                ..VisibilityPlanOptions::default()
            };
            let plan = FrustumVisibilityPlanner::plan_timeline(&globals, &track, &options).ok();
            assert!(plan.is_some());
            if let Some(plan) = plan {
                let summary = FrustumVisibilityPlanner::summarize(&plan);
                assert!(summary.single_eye_master_frames > 0);
                assert!(summary.warmup_frames > 0);
                assert!(summary.partial_seam_frames > 0);
                assert!(summary.average_seam_arc_fraction < 0.6);
            }
        }
    }

    #[test]
    fn natural_and_general_perspective_eliminate_corner_stretch_and_roundtrip() {
        let aspect = 16.0_f32 / 9.0_f32;

        // 1) eyez = 1.0 的广义透视应与 Stereographic 在任意像素上严格等价 (< 1e-6)
        let gen_stereo = ReframeCamera {
            fov_deg: 134.0,
            projection: ReframeProjection::Perspective,
            eyez: 1.0,
            ..ReframeCamera::default()
        };
        let pure_stereo = ReframeCamera {
            fov_deg: 134.0,
            projection: ReframeProjection::Stereographic,
            ..ReframeCamera::default()
        };
        for &ny in &[-1.0_f32, -0.45, 0.0, 0.65, 1.0] {
            for &nx in &[-1.0_f32, -0.5, 0.0, 0.7, 1.0] {
                let a = gen_stereo.camera_ray(nx, ny, aspect);
                let b = pure_stereo.camera_ray(nx, ny, aspect);
                let diff =
                    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt();
                assert!(diff < 1e-6, "eyez=1.0 vs stereographic diff={diff}");
            }
        }

        // 2) Natural 与显式 eyez 的正向/反向视锥边界精确吻合，且上下边缘中心保持真实垂直视场角
        for cam in [
            ReframeCamera {
                fov_deg: 86.0,
                projection: ReframeProjection::Natural,
                ..ReframeCamera::default()
            },
            ReframeCamera {
                fov_deg: 118.0,
                projection: ReframeProjection::Natural,
                ..ReframeCamera::default()
            },
            ReframeCamera {
                fov_deg: 142.0,
                projection: ReframeProjection::Perspective,
                eyez: 0.72,
                ..ReframeCamera::default()
            },
        ] {
            assert!(cam.validate().is_ok());
            let top = cam.camera_ray(0.0, -1.0, aspect);
            let top_deg = top[2].clamp(-1.0, 1.0).acos().to_degrees() * 2.0;
            assert!(
                (top_deg - cam.fov_deg).abs() < 1e-3,
                "vertical FOV drifted: expected {}, got {top_deg}",
                cam.fov_deg
            );
            assert!(cam.contains_camera_ray(cam.camera_ray(0.998, -0.998, aspect), aspect));
            assert!(!cam.contains_camera_ray(cam.camera_ray(1.015, 0.0, aspect), aspect));
            assert!(!cam.contains_camera_ray(cam.camera_ray(0.0, 1.015, aspect), aspect));
        }

        // 3) 畸变与边缘拉伸帕累托平衡验证（涵盖 16:9 横屏、1:1 方画幅与 9:16 竖屏）：
        //    既显著抑制大视场四角拉伸，又严格限制离轴建筑直线的桶形弯曲（拒绝退化为鱼眼圆碗）
        let corner_anisotropy = |cam: &ReframeCamera, asp: f32| -> f32 {
            let eps = 1e-3_f32;
            let cx = 0.88_f32;
            let cy = 0.88_f32;
            let dx0 = cam.camera_ray(cx - eps, cy, asp);
            let dx1 = cam.camera_ray(cx + eps, cy, asp);
            let dy0 = cam.camera_ray(cx, cy - eps, asp);
            let dy1 = cam.camera_ray(cx, cy + eps, asp);
            let jx = [
                (dx1[0] - dx0[0]) / (2.0 * eps * asp),
                (dx1[1] - dx0[1]) / (2.0 * eps * asp),
                (dx1[2] - dx0[2]) / (2.0 * eps * asp),
            ];
            let jy = [
                (dy1[0] - dy0[0]) / (2.0 * eps),
                (dy1[1] - dy0[1]) / (2.0 * eps),
                (dy1[2] - dy0[2]) / (2.0 * eps),
            ];
            let g_xx = jx[0] * jx[0] + jx[1] * jx[1] + jx[2] * jx[2];
            let g_yy = jy[0] * jy[0] + jy[1] * jy[1] + jy[2] * jy[2];
            let g_xy = jx[0] * jy[0] + jx[1] * jy[1] + jx[2] * jy[2];
            let tr = g_xx + g_yy;
            let disc = ((g_xx - g_yy).powi(2) + 4.0 * g_xy * g_xy).sqrt();
            let s_max = (0.5 * (tr + disc)).sqrt();
            let s_min = (0.5 * (tr - disc)).max(1e-12).sqrt();
            s_max / s_min
        };

        let line_bow_ratio = |cam: &ReframeCamera, asp: f32| -> f32 {
            let ez = cam.effective_eyez_for_aspect(asp);
            let (sh, ch) = (cam.fov_deg.to_radians() * 0.5).sin_cos();
            let sy = if ez <= 1e-6 {
                (cam.fov_deg.to_radians() * 0.5).tan()
            } else {
                sh / (ch + ez)
            };
            let dl = cam.camera_ray(-0.85, 0.72, asp);
            let dr = cam.camera_ray(0.85, 0.72, asp);
            let dm = normalize3([dl[0] + dr[0], dl[1] + dr[1], dl[2] + dr[2]]).unwrap();
            let ny_mid = dm[1] / ((dm[2] + ez) * sy);
            (ny_mid - 0.72).abs() / (1.70 * asp)
        };

        for (fov, max_aniso, max_bow) in [
            (86.0_f32, 1.32_f32, 0.075_f32),
            (115.0_f32, 1.48_f32, 0.175_f32),
        ] {
            let rect_cam = ReframeCamera {
                fov_deg: fov,
                projection: ReframeProjection::Perspective,
                eyez: 0.0,
                ..ReframeCamera::default()
            };
            let nat_cam = ReframeCamera {
                fov_deg: fov,
                projection: ReframeProjection::Natural,
                ..ReframeCamera::default()
            };
            let stereo_cam = ReframeCamera {
                fov_deg: fov,
                projection: ReframeProjection::Stereographic,
                ..ReframeCamera::default()
            };
            let aniso_rect = corner_anisotropy(&rect_cam, aspect);
            let aniso_nat = corner_anisotropy(&nat_cam, aspect);
            let bow_nat = line_bow_ratio(&nat_cam, aspect);
            let bow_stereo = line_bow_ratio(&stereo_cam, aspect);
            assert!(
                aniso_nat < max_aniso && aniso_nat < aniso_rect * 0.68,
                "fov={fov}° expected Natural corner anisotropy < {max_aniso}, got nat={aniso_nat:.3} vs rect={aniso_rect:.3}"
            );
            assert!(
                bow_nat < max_bow && bow_nat < bow_stereo * 0.70,
                "fov={fov}° expected Natural line bow < {max_bow} and < 70% of stereographic, got nat={bow_nat:.4} vs stereo={bow_stereo:.4}"
            );
        }

        // 竖屏 9:16 在 86° 下对角张角更窄，optimal_eyez 自动收敛以保护竖直建筑直线
        let ez_16_9 = optimal_eyez(86.0, 16.0 / 9.0);
        let ez_1_1 = optimal_eyez(86.0, 1.0);
        let ez_9_16 = optimal_eyez(86.0, 9.0 / 16.0);
        assert!(ez_9_16 < ez_1_1 && ez_1_1 < ez_16_9);
        assert_eq!(optimal_eyez(35.0, 9.0 / 16.0), 0.0);

        // 4) 线性模式（ReframeProjection::Linear）验证：
        //    默认 54° (16:9 ≈ 22mm 镜头) 边角拉伸 < 1.25× 且直线弯曲 < 1.2%（视觉笔直无边缘拉扯）；
        //    拉大至 68°/86° 时仍严格比 Natural 更直，同时显著消除纯针孔 eyez=0 的边缘拉扯
        let lin_54 = ReframeCamera {
            fov_deg: 54.0,
            projection: ReframeProjection::Linear,
            ..ReframeCamera::default()
        };
        assert!(lin_54.validate().is_ok());
        let ez_lin_54 = lin_54.effective_eyez_for_aspect(aspect);
        assert!(
            (0.18..=0.24).contains(&ez_lin_54),
            "expected Linear@54° eyez near DJI 0.20, got {ez_lin_54:.3}"
        );
        let aniso_lin_54 = corner_anisotropy(&lin_54, aspect);
        let bow_lin_54 = line_bow_ratio(&lin_54, aspect);
        assert!(
            aniso_lin_54 < 1.25 && bow_lin_54 < 0.012,
            "Linear@54° expected stretch < 1.25 and bow < 1.2%, got stretch={aniso_lin_54:.3}, bow={bow_lin_54:.4}"
        );

        let lin_78 = ReframeCamera {
            fov_deg: 78.0,
            projection: ReframeProjection::Linear,
            ..ReframeCamera::default()
        };
        let rect_78 = ReframeCamera {
            fov_deg: 78.0,
            projection: ReframeProjection::Perspective,
            eyez: 0.0,
            ..ReframeCamera::default()
        };
        let nat_78 = ReframeCamera {
            fov_deg: 78.0,
            projection: ReframeProjection::Natural,
            ..ReframeCamera::default()
        };
        let aniso_lin_78 = corner_anisotropy(&lin_78, aspect);
        let aniso_rect_78 = corner_anisotropy(&rect_78, aspect);
        assert!(
            aniso_lin_78 < 1.42 && (aniso_lin_78 - 1.0) < (aniso_rect_78 - 1.0) * 0.55,
            "Linear@78° expected stretch < 1.42 and excess stretch cut by ~half, got lin={aniso_lin_78:.3} vs rect={aniso_rect_78:.3}"
        );
        assert!(line_bow_ratio(&lin_78, aspect) < line_bow_ratio(&nat_78, aspect) * 0.65);
    }
}
