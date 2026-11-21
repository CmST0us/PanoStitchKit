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
    /// 矩形透视投影（Rectilinear / Pinhole）。
    #[default]
    Perspective = 0,
    /// 等距鱼眼投影（Equidistant，角度随像面半径线性增长）。
    Equidistant = 1,
    /// 球极平面投影（Stereographic / 小行星视角）。
    Stereographic = 2,
}

impl ReframeProjection {
    /// 从稳定整型编码解码投影模型。
    #[must_use]
    pub const fn from_u32(value: u32) -> Option<Self> {
        match value {
            0 => Some(Self::Perspective),
            1 => Some(Self::Equidistant),
            2 => Some(Self::Stereographic),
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
        }
    }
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
    /// 垂直视场角（度）。透视投影下必须落在 `(5, 160)`；鱼眼与小行星可到 `(5, 320)`。
    pub fov_deg: f32,
    /// 投影模型。
    pub projection: ReframeProjection,
}

impl Default for ReframeCamera {
    fn default() -> Self {
        Self {
            yaw_deg: 0.0,
            pitch_deg: 0.0,
            roll_deg: 0.0,
            fov_deg: 90.0,
            projection: ReframeProjection::Perspective,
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
        {
            return Err(invalid_reframe("取景相机参数包含非有限值"));
        }
        let max_fov = match self.projection {
            ReframeProjection::Perspective => 160.0_f32,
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
            ReframeProjection::Perspective => {
                let tan_y = half_fov.tan();
                let x = ndc_x * tan_y * aspect;
                let y = ndc_y * tan_y;
                normalize3([x, y, 1.0]).unwrap_or([0.0, 0.0, 1.0])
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
            ReframeProjection::Perspective => {
                if d_cam[2] <= 1e-6 {
                    return false;
                }
                let tan_y = half_fov.tan();
                let ndc_x = d_cam[0] / (d_cam[2] * tan_y * aspect);
                let ndc_y = d_cam[1] / (d_cam[2] * tan_y);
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
        ReframeCamera {
            yaw_deg: lerp_angle_deg(a.camera.yaw_deg, b.camera.yaw_deg, t),
            pitch_deg: a.camera.pitch_deg + (b.camera.pitch_deg - a.camera.pitch_deg) * t,
            roll_deg: lerp_angle_deg(a.camera.roll_deg, b.camera.roll_deg, t),
            fov_deg: a.camera.fov_deg + (b.camera.fov_deg - a.camera.fov_deg) * t,
            projection: a.camera.projection,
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
}
