// SPDX-License-Identifier: LicenseRef-Proprietary

//! 基于 EIS 消旋 360° 球面光流（Focus of Expansion）与 IMU 姿态融合的真实 3D 移动速度方向估计。
//!
//! 物理第一性原理：
//! - DJI `.osv` 的 `djmd` 元数据只包含融合姿态四元数（`imu_to_world`），不含线速度或 GPS 速度，
//!   仅跟踪固定机身光轴无法区分“机身朝向”与“真实平移速度方向”（如自拍杆斜握、手腕转动、侧装机位）。
//! - 在 DJI EIS 世界稳定（`M_global(t)` 消旋）后的 360° 等距柱状球面上，相机三维旋转角速度
//!   `ω ≈ 0`，帧间球面光流严格服从纯平移扩张模型：
//!   `f(p) = -(1 / d(p)) * (v - (v · p) p)`。
//! - 所有静止环境像素（地面、道路、建筑、树木）均从前进扩张中心 `+v̂`（FOE）向外辐射、
//!   向后方收缩中心 `-v̂`（FOC）汇聚；与相机共同平移的自拍杆/手持者以及无穷远天空光流为 0，
//!   天然不污染估计。通过 2 点极小 RANSAC（对极共面约束 `(p × f) · v̂ = 0` + 正深度手性符号
//!   `f · v̂ < 0`）与 IRLS 球面精化，可直接解出无 180° 二义性的真实三维速度单位向量 `v̂(t)`。
//! - 最终根据视觉速度方向与机身 IMU 航向的圆方差自动选择融合策略：
//!   1. 刚性/稳定机位（车载、骑行、头盔、稳定握持）：用加权 Whittaker 样条标定缓变安装偏角
//!      `δ(t)` 并与逐帧 IMU 融合，兼具 0° 方向精度与逐帧 30/60fps 转向响应；
//!   2. 非刚性手持（行进中自由转动自拍杆）：与机身旋转解耦，直接沿视觉速度锚点做零相位
//!      置信度加权 Whittaker 平滑，自动无跳变跨过静止停顿段；
//!   3. 纯静止/无平移素材：诚实保留纯 IMU 航向轨迹。

use std::collections::VecDeque;
use std::f32::consts::PI;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use pano_assembly::{
    make_oq101_geometry_sources, precompute_oq101_global_rotations, studio1211_eye_roles_swapped,
    to_recipe_lens,
};
use pano_camera_dji::VideoMetadata;
use pano_container_osv::{Camera, DemuxedPacket, Demuxer};
use pano_contracts::{GlobalRotation3, P010Buffer};
use pano_recipe_studio1211::oq101_configuration::Oq101Configuration;
use pano_recipe_studio1211::pano_mesh::DualLensCalibration;
use pano_recipe_studio1211::panorama_remap::{
    MASTER_VALID, PanoramaRemap, RemapOptions, SLAVE_VALID, build_panorama_remap,
};
use pano_recipe_studio1211::view_hold::ViewHoldOptions;
use rayon::prelude::*;

use crate::extractor::DualEyeDecoder;
use crate::imu_track::{
    ImuHeadingTrack, TrackSourceKind, primary_imu_frames, shortest_delta_deg, wrap_angle_180,
};
use crate::preview::apply_orientation_basis;

/// 球面 FOE 估计使用的低分辨率 EIS 消旋灰度全景尺寸（2:1）。
pub const FLOW_ERP_WIDTH: usize = 256;
pub const FLOW_ERP_HEIGHT: usize = 128;

/// 单对 EIS 消旋 360° 帧的球面平移速度方向观测。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VelocityObservation {
    /// 对应帧号（取帧对中点）。
    pub frame: usize,
    /// 归一化 3D 速度单位方向（相机/稳定全景坐标系：`+X` 右、`-Y` 上、`+Z` 前）。
    pub dir: [f32; 3],
    /// 水平速度偏航角（度，`[-180, 180]`）。
    pub yaw_deg: f32,
    /// 垂直速度俯仰角（度，`[-90, 90]`）。
    pub pitch_deg: f32,
    /// 综合置信度 `0.0..=1.0`。
    pub confidence: f32,
    /// 内点中位球面光流幅值（弧度）。
    pub median_flow_rad: f32,
    /// 内点占比 `0.0..=1.0`。
    pub inlier_ratio: f32,
}

/// 后台视觉-IMU 速度方向分析结果。
#[derive(Debug, Clone)]
pub struct VelocityAnalysisResult {
    pub track: ImuHeadingTrack,
    pub source: TrackSourceKind,
    pub observations: Vec<VelocityObservation>,
}

/// 球面切平面单点跟踪特征。
#[derive(Debug, Clone, Copy)]
struct SphericalFlowSample {
    /// 球面中点单位射线 `m`（严格与 `flow` 正交）。
    mid: [f32; 3],
    /// 切平面位移向量 `p_b - p_a`（弧度尺度）。
    flow: [f32; 3],
    /// 位移模长 `||flow||`。
    mag: f32,
    /// 匹配相关性 ZNCC。
    zncc: f32,
}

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
fn norm3(a: [f32; 3]) -> f32 {
    dot3(a, a).sqrt()
}

#[inline]
fn normalize3(a: [f32; 3]) -> Option<[f32; 3]> {
    let n = norm3(a);
    if !n.is_finite() || n <= 1e-8 {
        return None;
    }
    Some([a[0] / n, a[1] / n, a[2] / n])
}

/// 稳定全景坐标系单位射线 → `(yaw_deg, pitch_deg)`（与 `pano.frag` / `ReframeCamera` 严格一致）。
#[inline]
pub fn dir_to_yaw_pitch_deg(dir: [f32; 3]) -> (f32, f32) {
    let yaw = dir[0].atan2(dir[2]).to_degrees();
    let pitch = (-dir[1]).clamp(-1.0, 1.0).asin().to_degrees();
    (wrap_angle_180(yaw), pitch)
}

/// `(yaw_deg, pitch_deg)` → 稳定全景坐标系单位射线。
#[inline]
pub fn yaw_pitch_deg_to_dir(yaw_deg: f32, pitch_deg: f32) -> [f32; 3] {
    let (sy, cy) = yaw_deg.to_radians().sin_cos();
    let (sp, cp) = pitch_deg.to_radians().sin_cos();
    [sy * cp, -sp, cy * cp]
}

/// 稳定全景坐标系单位射线 → 等距柱状归一化坐标 `(u, v)`（与 `preview.rs::ray_to_uv` 严格一致）。
#[inline]
fn dir_to_erp_uv(d: [f32; 3]) -> (f32, f32) {
    let lon = d[0].atan2(d[2]); // [-pi, pi]
    let lat_down = d[1].clamp(-1.0, 1.0).asin(); // [-pi/2 (up), +pi/2 (down)]
    let u = (lon + PI) / (2.0 * PI);
    let v = (lat_down + 0.5 * PI) / PI;
    (u.rem_euclid(1.0), v.clamp(0.0, 1.0))
}

/// 灰度 2:1 等距图像双线性采样（经度环形环绕、纬度夹紧）。
#[inline]
fn sample_erp_gray_bilinear(img: &[u8], width: usize, height: usize, u: f32, v: f32) -> f32 {
    let fx = u.rem_euclid(1.0) * width as f32 - 0.5;
    let fy = v.clamp(0.0, 1.0) * height as f32 - 0.5;
    let x0 = fx.floor() as i32;
    let y0 = fy.floor() as i32;
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;

    let w_i = width as i32;
    let h_i = height as i32;
    let ix0 = x0.rem_euclid(w_i) as usize;
    let ix1 = (x0 + 1).rem_euclid(w_i) as usize;
    let iy0 = y0.clamp(0, h_i - 1) as usize;
    let iy1 = (y0 + 1).clamp(0, h_i - 1) as usize;

    let r0 = iy0 * width;
    let r1 = iy1 * width;
    let p00 = f32::from(img[r0 + ix0]);
    let p10 = f32::from(img[r0 + ix1]);
    let p01 = f32::from(img[r1 + ix0]);
    let p11 = f32::from(img[r1 + ix1]);

    let top = p00 + (p10 - p00) * tx;
    let bot = p01 + (p11 - p01) * tx;
    top + (bot - top) * ty
}

/// 生成覆盖 `lat ∈ [-70°, +58°]` 的均匀球面 Fibonacci 采样方向及其切平面正交基 `(p, e1, e2)`。
fn build_spherical_probe_grid() -> Vec<([f32; 3], [f32; 3], [f32; 3])> {
    const TOTAL_SPHERE: usize = 260;
    const GOLDEN_ANGLE: f32 = 2.399_963_2; // pi * (3 - sqrt(5))
    let mut probes = Vec::with_capacity(220);

    for i in 0..TOTAL_SPHERE {
        // y_down ∈ [-1 (zenith), +1 (nadir)]
        // 避开正天顶（纯天空）和正天底（自拍杆/云台底座），保留丰富的地面与四周环境视差。
        let t = (i as f32 + 0.5) / TOTAL_SPHERE as f32;
        let y_down = -0.85 + t * 1.78; // lat_up ∈ [-68°, +58°]
        if y_down.abs() > 0.94 {
            continue;
        }
        let r_horiz = (1.0 - y_down * y_down).max(0.0).sqrt();
        let lon = (i as f32 * GOLDEN_ANGLE).rem_euclid(2.0 * PI) - PI;
        let (sl, cl) = lon.sin_cos();
        let p = [r_horiz * sl, y_down, r_horiz * cl];
        let e1 = [cl, 0.0, -sl]; // East (+lon)
        let e2 = cross3(p, e1); // South (+v)
        let Some(e2) = normalize3(e2) else {
            continue;
        };
        probes.push((p, e1, e2));
    }
    probes
}

/// 沿切平面偏移 `(alpha, beta)` 后把基准正交基平行传输到新点 `q`。
#[inline]
fn shifted_tangent_frame(
    p: [f32; 3],
    e1: [f32; 3],
    e2: [f32; 3],
    alpha: f32,
    beta: f32,
) -> Option<([f32; 3], [f32; 3], [f32; 3])> {
    let q = normalize3([
        p[0] + alpha * e1[0] + beta * e2[0],
        p[1] + alpha * e1[1] + beta * e2[1],
        p[2] + alpha * e1[2] + beta * e2[2],
    ])?;
    // Gram-Schmidt 将 e1 正交化到 q 的切平面，保持局部方向无扭曲。
    let d1 = dot3(e1, q);
    let q1 = normalize3([e1[0] - d1 * q[0], e1[1] - d1 * q[1], e1[2] - d1 * q[2]])?;
    let q2 = normalize3(cross3(q, q1))?;
    Some((q, q1, q2))
}

/// 在单个球面探针上做两阶段（粗搜索 ZNCC + 逆组合 Lucas-Kanade 亚像素精化）切平面光流跟踪。
fn track_spherical_probe(
    img_a: &[u8],
    img_b: &[u8],
    width: usize,
    height: usize,
    p: [f32; 3],
    e1: [f32; 3],
    e2: [f32; 3],
) -> Option<SphericalFlowSample> {
    const PATCH_R: i32 = 4; // 9×9 patch
    const PATCH_W: usize = (PATCH_R * 2 + 1) as usize;
    const PATCH_N: usize = PATCH_W * PATCH_W;
    const STEP_RAD: f32 = 0.022; // ~1.26°/px，覆盖 ~10°×10°

    // 1. 提取参考帧 A 的 9×9 切平面 patch。
    let mut patch_a = [0.0_f32; PATCH_N];
    let mut sum_a = 0.0_f32;
    let mut idx = 0usize;
    for dy in -PATCH_R..=PATCH_R {
        let b = dy as f32 * STEP_RAD;
        for dx in -PATCH_R..=PATCH_R {
            let a = dx as f32 * STEP_RAD;
            let ray = normalize3([
                p[0] + a * e1[0] + b * e2[0],
                p[1] + a * e1[1] + b * e2[1],
                p[2] + a * e1[2] + b * e2[2],
            ])?;
            let (u, v) = dir_to_erp_uv(ray);
            let val = sample_erp_gray_bilinear(img_a, width, height, u, v);
            patch_a[idx] = val;
            sum_a += val;
            idx += 1;
        }
    }
    let mean_a = sum_a / PATCH_N as f32;
    let mut var_a = 0.0_f32;
    let mut norm_a = [0.0_f32; PATCH_N];
    for i in 0..PATCH_N {
        let d = patch_a[i] - mean_a;
        norm_a[i] = d;
        var_a += d * d;
    }
    // 剔除平坦低纹理区域（纯天空/白墙）。
    if var_a < (PATCH_N as f32) * 28.0 {
        return None;
    }
    let inv_std_a = var_a.sqrt().recip();

    // 2. 计算内部 7×7 的结构张量，剔除 1D 孔径模糊纯边缘（避免沿直线滑动的假光流）。
    let mut gxx = 0.0_f32;
    let mut gxy = 0.0_f32;
    let mut gyy = 0.0_f32;
    let mut gx_arr = [0.0_f32; PATCH_N];
    let mut gy_arr = [0.0_f32; PATCH_N];
    for py in 1..(PATCH_W - 1) {
        for px in 1..(PATCH_W - 1) {
            let i = py * PATCH_W + px;
            // 梯度按弧度求导（乘以 1 / (2 * STEP_RAD)）
            let gx = (norm_a[i + 1] - norm_a[i - 1]) * (0.5 / STEP_RAD);
            let gy = (norm_a[i + PATCH_W] - norm_a[i - PATCH_W]) * (0.5 / STEP_RAD);
            gx_arr[i] = gx;
            gy_arr[i] = gy;
            gxx += gx * gx;
            gxy += gx * gy;
            gyy += gy * gy;
        }
    }
    let trace = gxx + gyy;
    let det = gxx * gyy - gxy * gxy;
    if trace <= 1e-3 || det <= 0.0 {
        return None;
    }
    let disc = ((gxx - gyy) * (gxx - gyy) + 4.0 * gxy * gxy)
        .max(0.0)
        .sqrt();
    let lam_max = 0.5 * (trace + disc);
    let lam_min = 0.5 * (trace - disc);
    // 换算到像素梯度等价特征值：乘 STEP_RAD^2
    let lam_min_px = lam_min * STEP_RAD * STEP_RAD;
    if lam_min_px < 400.0 || lam_max > lam_min * 24.0 {
        return None;
    }
    let inv_det = 1.0 / det;

    // 3. 粗搜索：使用 5×5 步长 2 的模板在 ±12°（±0.21 rad）范围内找 ZNCC 最优初值。
    const COARSE_STEPS: i32 = 6;
    const COARSE_RAD: f32 = 0.035; // 6 * 0.035 = 0.21 rad (~12°)
    let mut best_alpha = 0.0_f32;
    let mut best_beta = 0.0_f32;
    let mut best_coarse_zncc = -1.0_f32;

    // 预提取 5×5 零均值模板（对应 9×9 的偶数行列 0,2,4,6,8）。
    let mut tmpl_c = [0.0_f32; 25];
    let mut tmpl_c_sum = 0.0_f32;
    for sy in 0..5usize {
        for sx in 0..5usize {
            let v = patch_a[(sy * 2) * PATCH_W + (sx * 2)];
            tmpl_c[sy * 5 + sx] = v;
            tmpl_c_sum += v;
        }
    }
    let tmpl_c_mean = tmpl_c_sum / 25.0;
    let mut tmpl_c_ss = 0.0_f32;
    for v in &mut tmpl_c {
        *v -= tmpl_c_mean;
        tmpl_c_ss += (*v) * (*v);
    }
    if tmpl_c_ss < 25.0 * 20.0 {
        return None;
    }
    let inv_tmpl_c = tmpl_c_ss.sqrt().recip();

    for cy in -COARSE_STEPS..=COARSE_STEPS {
        let beta = cy as f32 * COARSE_RAD;
        for cx in -COARSE_STEPS..=COARSE_STEPS {
            let alpha = cx as f32 * COARSE_RAD;
            let Some((q, q1, q2)) = shifted_tangent_frame(p, e1, e2, alpha, beta) else {
                continue;
            };
            let mut vals = [0.0_f32; 25];
            let mut s = 0.0_f32;
            let mut k = 0usize;
            for sy in -2..=2_i32 {
                let b = (sy * 2) as f32 * STEP_RAD;
                for sx in -2..=2_i32 {
                    let a = (sx * 2) as f32 * STEP_RAD;
                    let rx = q[0] + a * q1[0] + b * q2[0];
                    let ry = q[1] + a * q1[1] + b * q2[1];
                    let rz = q[2] + a * q1[2] + b * q2[2];
                    let inv = (rx * rx + ry * ry + rz * rz).sqrt().recip();
                    let (u, v) = dir_to_erp_uv([rx * inv, ry * inv, rz * inv]);
                    let val = sample_erp_gray_bilinear(img_b, width, height, u, v);
                    vals[k] = val;
                    s += val;
                    k += 1;
                }
            }
            let mean_b = s / 25.0;
            let mut ss_b = 0.0_f32;
            let mut cross = 0.0_f32;
            for i in 0..25 {
                let db = vals[i] - mean_b;
                ss_b += db * db;
                cross += tmpl_c[i] * db;
            }
            if ss_b < 25.0 * 16.0 {
                continue;
            }
            let zncc = cross * inv_tmpl_c * ss_b.sqrt().recip();
            if zncc > best_coarse_zncc {
                best_coarse_zncc = zncc;
                best_alpha = alpha;
                best_beta = beta;
            }
        }
    }
    if best_coarse_zncc < 0.62 {
        return None;
    }

    // 4. 亚像素逆组合 Lucas-Kanade 迭代精化（完整 9×9 patch）。
    let mut alpha = best_alpha;
    let mut beta = best_beta;
    let mut final_zncc = -1.0_f32;
    let mut patch_b = [0.0_f32; PATCH_N];

    for iter in 0..8 {
        let (q, q1, q2) = shifted_tangent_frame(p, e1, e2, alpha, beta)?;
        let mut sum_b = 0.0_f32;
        let mut k = 0usize;
        for dy in -PATCH_R..=PATCH_R {
            let b = dy as f32 * STEP_RAD;
            for dx in -PATCH_R..=PATCH_R {
                let a = dx as f32 * STEP_RAD;
                let rx = q[0] + a * q1[0] + b * q2[0];
                let ry = q[1] + a * q1[1] + b * q2[1];
                let rz = q[2] + a * q1[2] + b * q2[2];
                let inv = (rx * rx + ry * ry + rz * rz).sqrt().recip();
                let (u, v) = dir_to_erp_uv([rx * inv, ry * inv, rz * inv]);
                let val = sample_erp_gray_bilinear(img_b, width, height, u, v);
                patch_b[k] = val;
                sum_b += val;
                k += 1;
            }
        }
        let mean_b = sum_b / PATCH_N as f32;
        let mut var_b = 0.0_f32;
        let mut cross = 0.0_f32;
        for i in 0..PATCH_N {
            let db = patch_b[i] - mean_b;
            var_b += db * db;
            cross += norm_a[i] * db;
        }
        if var_b < (PATCH_N as f32) * 16.0 {
            return None;
        }
        let std_ratio = (var_a / var_b).sqrt();
        final_zncc = cross * inv_std_a * var_b.sqrt().recip();

        if iter == 7 {
            break;
        }

        // 零均值+方差归一残差：抵抗自动曝光/白平衡闪烁。
        let mut bx = 0.0_f32;
        let mut by = 0.0_f32;
        for py in 1..(PATCH_W - 1) {
            for px in 1..(PATCH_W - 1) {
                let i = py * PATCH_W + px;
                let res = (patch_b[i] - mean_b) * std_ratio - norm_a[i];
                bx += gx_arr[i] * res;
                by += gy_arr[i] * res;
            }
        }
        // 逆组合步长：I_b(p + u + du) ≈ I_a(p) ⇒ du = -H⁻¹ Jᵀ (I_b - I_a)
        let da = -(gyy * bx - gxy * by) * inv_det;
        let db = -(-gxy * bx + gxx * by) * inv_det;
        if !da.is_finite() || !db.is_finite() {
            return None;
        }
        // 单步限幅防止发散。
        let step = da.hypot(db);
        let scale = if step > 0.04 { 0.04 / step } else { 1.0 };
        alpha += da * scale;
        beta += db * scale;
        if alpha.hypot(beta) > 0.32 {
            return None;
        }
        if step < 1.5e-4 {
            break;
        }
    }

    if final_zncc < 0.78 {
        return None;
    }

    let p_b = normalize3([
        p[0] + alpha * e1[0] + beta * e2[0],
        p[1] + alpha * e1[1] + beta * e2[1],
        p[2] + alpha * e1[2] + beta * e2[2],
    ])?;
    let mid = normalize3([p[0] + p_b[0], p[1] + p_b[1], p[2] + p_b[2]])?;
    let flow = [p_b[0] - p[0], p_b[1] - p[1], p_b[2] - p[2]];
    let mag = norm3(flow);
    if !mag.is_finite() {
        return None;
    }
    Some(SphericalFlowSample {
        mid,
        flow,
        mag,
        zncc: final_zncc,
    })
}

/// 给定候选平移方向 `v_hat`，计算点 `p` 处理论纯平移扩张的单位切向量 `g_hat(p, v_hat)`。
#[inline]
fn predicted_expansion_dir(p: [f32; 3], v_hat: [f32; 3]) -> Option<[f32; 3]> {
    let pv = dot3(v_hat, p);
    // 理论公式：f(p) ∝ -(v_hat - (v_hat·p) p)
    normalize3([
        pv * p[0] - v_hat[0],
        pv * p[1] - v_hat[1],
        pv * p[2] - v_hat[2],
    ])
}

/// 3×3 实对称矩阵的 Jacobi 特征分解：返回最小特征值对应的单位特征向量。
fn smallest_eigenvector_sym3(mut a: [[f64; 3]; 3]) -> [f32; 3] {
    let mut v = [[1.0_f64, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..14 {
        for (p, q) in [(0usize, 1usize), (0, 2), (1, 2)] {
            let apq = a[p][q];
            if apq.abs() < 1e-15 {
                continue;
            }
            let app = a[p][p];
            let aqq = a[q][q];
            let tau = (aqq - app) / (2.0 * apq);
            let t = if tau >= 0.0 {
                1.0 / (tau + (1.0 + tau * tau).sqrt())
            } else {
                -1.0 / (-tau + (1.0 + tau * tau).sqrt())
            };
            let c = (1.0 + t * t).sqrt().recip();
            let s = t * c;

            a[p][p] = app - t * apq;
            a[q][q] = aqq + t * apq;
            a[p][q] = 0.0;
            a[q][p] = 0.0;
            let r = 3 - p - q;
            let arp = a[r][p];
            let arq = a[r][q];
            a[r][p] = c * arp - s * arq;
            a[p][r] = a[r][p];
            a[r][q] = s * arp + c * arq;
            a[q][r] = a[r][q];

            for row in &mut v {
                let vp = row[p];
                let vq = row[q];
                row[p] = c * vp - s * vq;
                row[q] = s * vp + c * vq;
            }
        }
    }
    let mut min_col = 0usize;
    if a[1][1] < a[min_col][min_col] {
        min_col = 1;
    }
    if a[2][2] < a[min_col][min_col] {
        min_col = 2;
    }
    let vec = [
        v[0][min_col] as f32,
        v[1][min_col] as f32,
        v[2][min_col] as f32,
    ];
    normalize3(vec).unwrap_or([0.0, 0.0, 1.0])
}

/// 求解最小二乘纯旋转角速度 `ω*` 并返回其与光流场的加权方向一致性（用于排除纯旋转假平移）。
fn pure_rotation_agreement(samples: &[SphericalFlowSample]) -> f32 {
    // 最小化 Σ w_k || ω × m_k - f_k ||²
    // 对称正定方程：(Σ w_k (I - m_k m_kᵀ)) ω = Σ w_k (m_k × f_k)
    let mut lhs = [[0.0_f64; 3]; 3];
    let mut rhs = [0.0_f64; 3];
    for s in samples {
        let w = f64::from(s.mag.min(0.06) * s.zncc * s.zncc);
        let m = [
            f64::from(s.mid[0]),
            f64::from(s.mid[1]),
            f64::from(s.mid[2]),
        ];
        let f = [
            f64::from(s.flow[0]),
            f64::from(s.flow[1]),
            f64::from(s.flow[2]),
        ];
        for r in 0..3 {
            for c in 0..3 {
                lhs[r][c] += w * ((if r == c { 1.0 } else { 0.0 }) - m[r] * m[c]);
            }
        }
        rhs[0] += w * (m[1] * f[2] - m[2] * f[1]);
        rhs[1] += w * (m[2] * f[0] - m[0] * f[2]);
        rhs[2] += w * (m[0] * f[1] - m[1] * f[0]);
    }
    // 3×3 Cramer / 伴随矩阵求解
    let det = lhs[0][0] * (lhs[1][1] * lhs[2][2] - lhs[1][2] * lhs[2][1])
        - lhs[0][1] * (lhs[1][0] * lhs[2][2] - lhs[1][2] * lhs[2][0])
        + lhs[0][2] * (lhs[1][0] * lhs[2][1] - lhs[1][1] * lhs[2][0]);
    if !det.is_finite() || det.abs() < 1e-12 {
        return 0.0;
    }
    let inv = [
        [
            (lhs[1][1] * lhs[2][2] - lhs[1][2] * lhs[2][1]) / det,
            (lhs[0][2] * lhs[2][1] - lhs[0][1] * lhs[2][2]) / det,
            (lhs[0][1] * lhs[1][2] - lhs[0][2] * lhs[1][1]) / det,
        ],
        [
            (lhs[1][2] * lhs[2][0] - lhs[1][0] * lhs[2][2]) / det,
            (lhs[0][0] * lhs[2][2] - lhs[0][2] * lhs[2][0]) / det,
            (lhs[0][2] * lhs[1][0] - lhs[0][0] * lhs[1][2]) / det,
        ],
        [
            (lhs[1][0] * lhs[2][1] - lhs[1][1] * lhs[2][0]) / det,
            (lhs[0][1] * lhs[2][0] - lhs[0][0] * lhs[2][1]) / det,
            (lhs[0][0] * lhs[1][1] - lhs[0][1] * lhs[1][0]) / det,
        ],
    ];
    let omega = [
        (inv[0][0] * rhs[0] + inv[0][1] * rhs[1] + inv[0][2] * rhs[2]) as f32,
        (inv[1][0] * rhs[0] + inv[1][1] * rhs[1] + inv[1][2] * rhs[2]) as f32,
        (inv[2][0] * rhs[0] + inv[2][1] * rhs[1] + inv[2][2] * rhs[2]) as f32,
    ];
    if norm3(omega) < 1e-6 {
        return 0.0;
    }

    let mut w_sum = 0.0_f32;
    let mut cos_sum = 0.0_f32;
    for s in samples {
        let Some(f_hat) = normalize3(s.flow) else {
            continue;
        };
        let Some(r_hat) = normalize3(cross3(omega, s.mid)) else {
            continue;
        };
        let w = s.mag.min(0.06) * s.zncc * s.zncc;
        w_sum += w;
        cos_sum += w * dot3(f_hat, r_hat);
    }
    if w_sum > 1e-6 { cos_sum / w_sum } else { 0.0 }
}

/// 从一对 EIS 消旋 2:1 灰度全景图中直接求解 3D 平移速度方向（Focus of Expansion）。
///
/// 静止帧、纯旋转残差帧或缺乏有效纹理帧返回 `None`。
#[must_use]
pub fn estimate_spherical_foe(
    img_a: &[u8],
    img_b: &[u8],
    width: usize,
    height: usize,
    frame_mid: usize,
) -> Option<VelocityObservation> {
    if width < 32 || height < 16 || img_a.len() < width * height || img_b.len() < width * height {
        return None;
    }

    let probes = build_spherical_probe_grid();
    let tracked: Vec<SphericalFlowSample> = probes
        .par_iter()
        .filter_map(|&(p, e1, e2)| track_spherical_probe(img_a, img_b, width, height, p, e1, e2))
        .collect();

    // 仅保留超过亚像素噪声底（0.004 rad ≈ 0.23°）的有效运动点。
    let moving: Vec<SphericalFlowSample> = tracked
        .into_iter()
        .filter(|s| s.mag >= 0.004 && s.mag <= 0.30)
        .collect();

    if moving.len() < 8 {
        return None;
    }

    // 预计算每个点的对极法向量 n_k = normalize(m_k × f_k) 与单位光流 f_hat_k。
    let mut normals: Vec<[f32; 3]> = Vec::with_capacity(moving.len());
    let mut f_hats: Vec<[f32; 3]> = Vec::with_capacity(moving.len());
    let mut weights: Vec<f32> = Vec::with_capacity(moving.len());
    for s in &moving {
        let Some(n) = normalize3(cross3(s.mid, s.flow)) else {
            continue;
        };
        let Some(fh) = normalize3(s.flow) else {
            continue;
        };
        normals.push(n);
        f_hats.push(fh);
        weights.push(s.mag.min(0.06) * s.zncc * s.zncc);
    }
    let m_cnt = normals.len();
    if m_cnt < 8 {
        return None;
    }

    // 评估纯平移方向候选 v_hat 的鲁棒得分（严格含正深度手性检查）。
    const INLIER_TAU: f32 = 0.384; // 22°
    let score_candidate = |v_hat: [f32; 3]| -> f32 {
        let mut total = 0.0_f32;
        for i in 0..m_cnt {
            let Some(g_hat) = predicted_expansion_dir(moving[i].mid, v_hat) else {
                continue;
            };
            let c = dot3(f_hats[i], g_hat).clamp(-1.0, 1.0);
            if c <= 0.0 {
                continue;
            }
            let ang = c.acos();
            if ang < INLIER_TAU {
                let r = ang / INLIER_TAU;
                total += weights[i] * (1.0 - r * r);
            }
        }
        total
    };

    // 2 点极小 RANSAC（确定性 LCG，100% 可复现）。
    let mut best_v = [0.0_f32, 0.0, 1.0];
    let mut best_score = -1.0_f32;
    let mut rng: u64 = 0x9e37_79b9_7f4a_7c15 ^ (m_cnt as u64);
    let mut next_u64 = || -> u64 {
        rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        rng
    };

    let trials = (m_cnt * (m_cnt - 1) / 2).min(180);
    for _ in 0..trials {
        let i = (next_u64() as usize) % m_cnt;
        let mut j = (next_u64() as usize) % (m_cnt - 1);
        if j >= i {
            j += 1;
        }
        let Some(cand) = normalize3(cross3(normals[i], normals[j])) else {
            continue;
        };
        for sign in [1.0_f32, -1.0_f32] {
            let v = [cand[0] * sign, cand[1] * sign, cand[2] * sign];
            let sc = score_candidate(v);
            if sc > best_score {
                best_score = sc;
                best_v = v;
            }
        }
    }
    if best_score <= 0.0 {
        return None;
    }

    // 8 轮 Huber 加权 IRLS 精化（最小特征向量解 + 严格正深度符号锁定）。
    let mut v_hat = best_v;
    for _ in 0..8 {
        let mut mat = [[0.0_f64; 3]; 3];
        let mut used = 0usize;
        for i in 0..m_cnt {
            let Some(g_hat) = predicted_expansion_dir(moving[i].mid, v_hat) else {
                continue;
            };
            let c = dot3(f_hats[i], g_hat).clamp(-1.0, 1.0);
            if c <= 0.5 {
                continue;
            }
            let ang = c.acos();
            if ang > INLIER_TAU * 1.25 {
                continue;
            }
            let epi = dot3(normals[i], v_hat).abs();
            let huber = if epi <= 0.08 { 1.0 } else { 0.08 / epi };
            let w = f64::from(weights[i] * huber);
            let n = [
                f64::from(normals[i][0]),
                f64::from(normals[i][1]),
                f64::from(normals[i][2]),
            ];
            for r in 0..3 {
                for col in 0..3 {
                    mat[r][col] += w * n[r] * n[col];
                }
            }
            used += 1;
        }
        if used < 5 {
            break;
        }
        let mut refined = smallest_eigenvector_sym3(mat);
        // 用加权正深度扩张一致性确定绝对正负号（零 180° 二义性）。
        let mut pos_vote = 0.0_f32;
        for i in 0..m_cnt {
            if let Some(g_hat) = predicted_expansion_dir(moving[i].mid, refined) {
                pos_vote += weights[i] * dot3(f_hats[i], g_hat);
            }
        }
        if pos_vote < 0.0 {
            refined = [-refined[0], -refined[1], -refined[2]];
        }
        v_hat = refined;
    }

    // 质量与纯旋转门控。
    let mut inlier_mags = Vec::with_capacity(m_cnt);
    let mut w_all = 0.0_f32;
    let mut cos_trans_sum = 0.0_f32;
    let mut inlier_cos_sum = 0.0_f32;
    for i in 0..m_cnt {
        let Some(g_hat) = predicted_expansion_dir(moving[i].mid, v_hat) else {
            continue;
        };
        let c = dot3(f_hats[i], g_hat).clamp(-1.0, 1.0);
        w_all += weights[i];
        cos_trans_sum += weights[i] * c;
        if c >= INLIER_TAU.cos() {
            inlier_mags.push(moving[i].mag);
            inlier_cos_sum += c;
        }
    }
    let inlier_count = inlier_mags.len();
    let min_inliers = if m_cnt < 16 { 7 } else { 10 };
    let inlier_ratio = inlier_count as f32 / m_cnt as f32;
    if inlier_count < min_inliers || inlier_ratio < 0.42 || w_all <= 1e-6 {
        return None;
    }

    let mean_cos_trans = cos_trans_sum / w_all;
    let mean_inlier_cos = inlier_cos_sum / inlier_count as f32;
    let mean_cos_rot = pure_rotation_agreement(&moving);
    if mean_inlier_cos < 0.90 || mean_cos_trans < 0.55 || mean_cos_trans <= mean_cos_rot + 0.08 {
        return None;
    }

    inlier_mags.sort_by(f32::total_cmp);
    let median_flow_rad = inlier_mags[inlier_mags.len() / 2];
    if median_flow_rad < 0.005 {
        return None;
    }

    // 置信度：综合流场幅值、内点比例、内点数量与相对纯旋转的优势边际。
    let flow_factor = ((median_flow_rad - 0.004) / 0.022).clamp(0.15, 1.0);
    let ratio_factor = ((inlier_ratio - 0.35) / 0.45).clamp(0.15, 1.0);
    let count_factor = (inlier_count as f32 / 28.0).clamp(0.25, 1.0);
    let margin_factor = ((mean_cos_trans - mean_cos_rot - 0.05) / 0.35).clamp(0.2, 1.0);
    let confidence = (flow_factor * ratio_factor * count_factor * margin_factor).clamp(0.05, 1.0);

    let (yaw_deg, pitch_deg) = dir_to_yaw_pitch_deg(v_hat);
    Some(VelocityObservation {
        frame: frame_mid,
        dir: v_hat,
        yaw_deg,
        pitch_deg,
        confidence,
        median_flow_rad,
        inlier_ratio,
    })
}

/// 精确 O(N) 对称五对角加权 Whittaker / Tikhonov 零相位平滑求解器：
///
/// 最小化 `Σ w_i (x_i - y_i)² + λ₁ Σ (x_{i+1} - x_i)² + λ₂ Σ (x_{i+1} - 2x_i + x_{i-1})²`。
/// - 在有观测（`w_i > 0`）处紧贴数据，在静止/无观测缺口（`w_i = 0`）处自然生成平滑 C² 桥接；
/// - 严格零相位，端点自然边界不产生转向滞后。
#[must_use]
pub fn solve_weighted_whittaker(y: &[f64], w: &[f64], lambda1: f64, lambda2: f64) -> Vec<f64> {
    solve_weighted_whittaker_ex(
        y,
        w,
        lambda1,
        lambda1,
        lambda2,
        0,
        y.len().saturating_sub(1),
    )
}

/// 扩展版五对角加权 Whittaker 平滑器：在首尾无观测外延区间 `[0, first_obs)` 与 `[last_obs, n)`
/// 使用更强的一阶零斜率平直正则 `lambda1_margin`，彻底消除自由端点翘起或沿转弯斜率线性飞走，
/// 同时保持观测区间内部 `[first_obs, last_obs]` 的低 `lambda1`（转弯零收缩偏置）。
fn solve_weighted_whittaker_ex(
    y: &[f64],
    w: &[f64],
    lambda1: f64,
    lambda1_margin: f64,
    lambda2: f64,
    first_obs: usize,
    last_obs: usize,
) -> Vec<f64> {
    let n = y.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![y[0]];
    }
    let w_sum: f64 = w
        .iter()
        .copied()
        .filter(|v| v.is_finite() && *v > 0.0)
        .sum();
    if w_sum <= 1e-12 {
        return y.to_vec();
    }

    let l1_in = lambda1.max(1e-6);
    let l1_out = lambda1_margin.max(l1_in);
    let l2 = lambda2.max(0.0);

    let mut d0 = vec![0.0_f64; n];
    let mut d1 = vec![0.0_f64; n.saturating_sub(1)];
    let mut d2 = vec![0.0_f64; n.saturating_sub(2)];
    let mut rhs = vec![0.0_f64; n];

    for i in 0..n {
        let wi = if w[i].is_finite() && w[i] > 0.0 {
            w[i]
        } else {
            0.0
        };
        d0[i] = wi;
        rhs[i] = wi * y[i];
    }
    for i in 0..(n - 1) {
        let l1 = if i < first_obs || i >= last_obs {
            l1_out
        } else {
            l1_in
        };
        d0[i] += l1;
        d0[i + 1] += l1;
        d1[i] -= l1;
    }
    let k_start = first_obs.max(1);
    let k_end = last_obs.min(n - 1);
    if n >= 3 && l2 > 0.0 && k_start < k_end {
        for k in k_start..k_end {
            d0[k - 1] += l2;
            d0[k] += 4.0 * l2;
            d0[k + 1] += l2;
            d1[k - 1] -= 2.0 * l2;
            d1[k] -= 2.0 * l2;
            d2[k - 1] += l2;
        }
    }

    // 精确五对角 LDLᵀ 分解。
    let mut diag = vec![0.0_f64; n];
    let mut u1 = vec![0.0_f64; n.saturating_sub(1)];
    let mut u2 = vec![0.0_f64; n.saturating_sub(2)];

    for i in 0..n {
        let mut pivot = d0[i];
        if i >= 1 {
            pivot -= u1[i - 1] * u1[i - 1] * diag[i - 1];
        }
        if i >= 2 {
            pivot -= u2[i - 2] * u2[i - 2] * diag[i - 2];
        }
        diag[i] = pivot.max(1e-12);
        if i + 1 < n {
            let mut v = d1[i];
            if i >= 1 {
                v -= u1[i - 1] * u2[i - 1] * diag[i - 1];
            }
            u1[i] = v / diag[i];
        }
        if i + 2 < n {
            u2[i] = d2[i] / diag[i];
        }
    }

    // 前代 L z = rhs
    let mut z = vec![0.0_f64; n];
    for i in 0..n {
        let mut v = rhs[i];
        if i >= 1 {
            v -= u1[i - 1] * z[i - 1];
        }
        if i >= 2 {
            v -= u2[i - 2] * z[i - 2];
        }
        z[i] = v;
    }

    // 回代 Lᵀ x = D⁻¹ z
    let mut x = vec![0.0_f64; n];
    for i in (0..n).rev() {
        let mut v = z[i] / diag[i];
        if i + 1 < n {
            v -= u1[i] * x[i + 1];
        }
        if i + 2 < n {
            v -= u2[i] * x[i + 2];
        }
        x[i] = v;
    }
    x
}

/// Huber-IRLS 鲁棒加权 Whittaker 样条：对孤立大残差观测自动降权，避免单帧干扰拉扯偏航抽搐。
///
/// `protected` 标记的静止边界保持锚点不参与野值降权；首尾无观测区自动施加零斜率平直正则，
/// 彻底避免自由端点翘起或沿转弯斜率线性飞走。
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_robust_whittaker(
    y: &[f64],
    base_w: &[f64],
    protected: &[bool],
    lam1: f64,
    lam1_margin: f64,
    lam2: f64,
    first_obs: usize,
    last_obs: usize,
    huber_deg: f64,
    iters: usize,
) -> Vec<f64> {
    let mut w = base_w.to_vec();
    let mut x = solve_weighted_whittaker_ex(y, &w, lam1, lam1_margin, lam2, first_obs, last_obs);
    for _ in 0..iters {
        let mut changed = false;
        for i in 0..y.len() {
            if base_w[i] > 0.0 && !protected.get(i).copied().unwrap_or(false) {
                let res = (y[i] - x[i]).abs();
                let factor = if res <= huber_deg {
                    1.0
                } else {
                    (huber_deg / res).max(0.05)
                };
                let nw = base_w[i] * factor;
                if (nw - w[i]).abs() > 1e-6 {
                    w[i] = nw;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
        x = solve_weighted_whittaker_ex(y, &w, lam1, lam1_margin, lam2, first_obs, last_obs);
    }
    x
}

/// 剔除时间上孤立的异常 FOE 观测（例如单帧迎面驶过的大型前景车辆/行人遮挡占满画面）。
fn filter_temporal_outliers(obs: &[VelocityObservation]) -> Vec<VelocityObservation> {
    if obs.len() < 3 {
        return obs.to_vec();
    }
    let mut kept = Vec::with_capacity(obs.len());
    for i in 0..obs.len() {
        let cur = obs[i];
        let mut neighbors = Vec::with_capacity(4);
        for offset in [-2_isize, -1, 1, 2] {
            let j = i as isize + offset;
            if j >= 0 && (j as usize) < obs.len() {
                neighbors.push(obs[j as usize]);
            }
        }
        let mut avg = [0.0_f32; 3];
        let mut nb_w_sum = 0.0_f32;
        for nb in &neighbors {
            avg[0] += nb.dir[0] * nb.confidence;
            avg[1] += nb.dir[1] * nb.confidence;
            avg[2] += nb.dir[2] * nb.confidence;
            nb_w_sum += nb.confidence;
        }
        let avg_norm = norm3(avg);
        if avg_norm > 1e-6 && nb_w_sum > 1e-6 {
            let avg_hat = [avg[0] / avg_norm, avg[1] / avg_norm, avg[2] / avg_norm];
            let nb_coherence = (avg_norm / nb_w_sum).clamp(0.0, 1.0);
            let cos_ang = dot3(cur.dir, avg_hat).clamp(-1.0, 1.0);
            // 1) 极端跳变 > 75°（cos < 0.25）直接剔除；
            // 2) 当两侧邻域高度一致（coherence > 0.88，即非急转弯拐点）而当前单点偏离 > 35°（cos < 0.82）时剔除。
            if (cos_ang < 0.25 && cur.confidence < 0.90)
                || (neighbors.len() >= 2 && nb_coherence > 0.88 && cos_ang < 0.82)
            {
                continue;
            }
        }
        kept.push(cur);
    }
    if kept.len() >= 2 { kept } else { obs.to_vec() }
}

/// 在真正较长的无观测首尾静止段（而非常规采样半步长）施加均匀柔和边界保持锚点，
/// 彻底避免二阶样条沿转弯末端斜率线性飞走，同时不放大首尾单帧观测噪声。
fn anchor_stationary_boundaries(
    y: &mut [f64],
    w: &mut [f64],
    fps: f32,
    mean_gap: f64,
    w_density: f64,
) -> Vec<bool> {
    let n = y.len();
    let mut protected = vec![false; n];
    if n < 2 {
        return protected;
    }
    let Some(first) = w.iter().position(|&v| v > 0.0) else {
        return protected;
    };
    let Some(last) = w.iter().rposition(|&v| v > 0.0) else {
        return protected;
    };
    let min_stationary_gap = (mean_gap * 1.25).max(f64::from(fps) * 0.5).round() as usize;
    let hold_w = (w_density * 0.65).max(0.015);
    let max_cushion = ((f64::from(fps) * 0.35).round() as usize).max(2);

    if first > min_stationary_gap {
        // 首段真实静止：留出平滑过渡缓冲后，将静止段柔顺锚定在起步方向。
        let val = y[first];
        let cushion = (first / 3).min(max_cushion);
        let end = first.saturating_sub(cushion);
        for i in 0..end {
            y[i] = val;
            w[i] = hold_w;
            protected[i] = true;
        }
    }
    let tail_gap = n.saturating_sub(1).saturating_sub(last);
    if tail_gap > min_stationary_gap {
        // 尾段真实静止：留出平滑圆角缓冲后，将静止段柔顺锚定在停止方向。
        let val = y[last];
        let cushion = (tail_gap / 3).min(max_cushion);
        let start = (last + 1 + cushion).min(n - 1);
        for i in start..n {
            y[i] = val;
            w[i] = hold_w;
            protected[i] = true;
        }
    }
    protected
}

/// 将稀疏的 3D 视觉 FOE 速度观测与逐帧 IMU 姿态轨迹做自适应传感器融合。
///
/// - 刚性/稳定机位（机头与速度方向夹角圆一致度 `R >= 0.92`）：标定缓变安装偏角 `δ(t)` + 逐帧 IMU，
///   获得 0° 方向误差 + 30/60fps 锐利转向响应；
/// - 自由旋转手持（如行进中任意转动自拍杆，`R < 0.92`）：与手腕 IMU 解耦，直接沿视觉速度锚点
///   构建零相位加权 Whittaker 速度轨迹；
/// - 无足够平移观测：诚实保留纯 IMU 轨迹。
#[must_use]
pub fn fuse_visual_and_imu(
    imu_track: &ImuHeadingTrack,
    raw_observations: &[VelocityObservation],
) -> VelocityAnalysisResult {
    let n = imu_track.len();
    let fps = imu_track.fps();
    let total_frames = imu_track.total_frames();
    if n < 2 || raw_observations.is_empty() {
        return VelocityAnalysisResult {
            track: imu_track.clone(),
            source: TrackSourceKind::ImuAttitude,
            observations: Vec::new(),
        };
    }

    let obs = filter_temporal_outliers(raw_observations);
    let conf_sum: f32 = obs.iter().map(|o| o.confidence).sum();
    if obs.len() < 2 || conf_sum < 0.55 {
        return VelocityAnalysisResult {
            track: imu_track.clone(),
            source: TrackSourceKind::ImuAttitude,
            observations: obs,
        };
    }

    let imu_yaw = imu_track.raw_yaw_unwrapped();
    let mut sum_cos = 0.0_f64;
    let mut sum_sin = 0.0_f64;
    let mut sum_w = 0.0_f64;
    let mut deltas = Vec::with_capacity(obs.len());
    for o in &obs {
        let fi = o.frame.min(n - 1);
        let d_deg = shortest_delta_deg(wrap_angle_180(imu_yaw[fi]), o.yaw_deg);
        let d_rad = f64::from(d_deg).to_radians();
        let w = f64::from(o.confidence);
        sum_cos += w * d_rad.cos();
        sum_sin += w * d_rad.sin();
        sum_w += w;
        deltas.push((fi, d_deg, w));
    }
    let resultant = (sum_cos.hypot(sum_sin) / sum_w.max(1e-6)).clamp(0.0, 1.0);
    let mean_delta_deg = sum_sin.atan2(sum_cos).to_degrees() as f32;

    // 按实际观测稀疏密度（平均帧间距 mean_gap 与每帧等效权重密度 w_density）精确标定
    // 二阶 Whittaker 截止周期 T_c（频域传递函数 |H(ω)| = 1 / (1 + (ω·τ_rad)^4)，τ_rad = T_c / 2π），
    // 确保稀疏 1Hz 观测与密集 3Hz 观测都获得精确一致的平滑截止尺度，绝不逐点过拟合抽搐也不过度僵硬。
    let first_frame = obs.first().map_or(0, |o| o.frame.min(n - 1));
    let last_frame = obs.last().map_or(first_frame, |o| o.frame.min(n - 1));
    let obs_span = last_frame.saturating_sub(first_frame).max(1) as f64;
    let mean_gap = (obs_span / obs.len().saturating_sub(1).max(1) as f64).max(1.0);
    let w_obs_avg = (sum_w / obs.len() as f64).clamp(0.1, 1.0);
    let w_density = (w_obs_avg / mean_gap).clamp(1e-3, 1.0);
    let two_pi = std::f64::consts::TAU;

    // 俯仰角始终基于真实 3D 速度仰角（爬坡/下坡），而不是机身上仰/低头倾角。
    let mut pitch_y = vec![0.0_f64; n];
    let mut pitch_w = vec![0.0_f64; n];
    for o in &obs {
        let fi = o.frame.min(n - 1);
        let w = f64::from(o.confidence);
        pitch_y[fi] += w * f64::from(o.pitch_deg.clamp(-75.0, 75.0));
        pitch_w[fi] += w;
    }
    for i in 0..n {
        if pitch_w[i] > 0.0 {
            pitch_y[i] /= pitch_w[i];
        }
    }
    let pitch_prot =
        anchor_stationary_boundaries(&mut pitch_y, &mut pitch_w, fps, mean_gap, w_density);
    let tc_pitch = (f64::from(fps) * 2.0).max(mean_gap * 3.5);
    let tau_pitch = tc_pitch / two_pi;
    let lam2_pitch = w_density * tau_pitch.powi(4);
    let lam1_pitch = (0.35 * w_density * tau_pitch.powi(2)).max(0.1);
    let lam1_pitch_margin = (lam1_pitch * 4.0).max(25.0);
    let fused_pitch_f64 = solve_robust_whittaker(
        &pitch_y,
        &pitch_w,
        &pitch_prot,
        lam1_pitch,
        lam1_pitch_margin,
        lam2_pitch,
        first_frame,
        last_frame,
        6.0,
        3,
    );
    let fused_pitch: Vec<f32> = fused_pitch_f64
        .into_iter()
        .map(|v| (v as f32).clamp(-85.0, 85.0))
        .collect();

    if resultant >= 0.92 {
        // 刚性/稳定机位：平滑安装偏角 δ(t) 并叠加到逐帧 IMU 偏航上。
        let mut off_y = vec![0.0_f64; n];
        let mut off_w = vec![0.0_f64; n];
        let mut prev_unwrapped = mean_delta_deg;
        for (fi, d_deg, w) in deltas {
            let cont = prev_unwrapped + shortest_delta_deg(wrap_angle_180(prev_unwrapped), d_deg);
            prev_unwrapped = cont;
            off_y[fi] += w * f64::from(cont);
            off_w[fi] += w;
        }
        for i in 0..n {
            if off_w[i] > 0.0 {
                off_y[i] /= off_w[i];
            }
        }
        let off_prot =
            anchor_stationary_boundaries(&mut off_y, &mut off_w, fps, mean_gap, w_density);
        // 安装偏角随时间极慢变化，施加强平滑（~6s 截止周期 + Huber-IRLS 抗野值）。
        let tc_off = (f64::from(fps) * 6.0).max(mean_gap * 5.0);
        let tau_off = tc_off / two_pi;
        let lam2_off = w_density * tau_off.powi(4);
        let lam1_off = (0.5 * w_density * tau_off.powi(2)).max(0.2);
        let lam1_off_margin = (lam1_off * 4.0).max(35.0);
        let smooth_off = solve_robust_whittaker(
            &off_y,
            &off_w,
            &off_prot,
            lam1_off,
            lam1_off_margin,
            lam2_off,
            first_frame,
            last_frame,
            6.0,
            3,
        );
        let fused_yaw: Vec<f32> = (0..n).map(|i| imu_yaw[i] + smooth_off[i] as f32).collect();

        let track = ImuHeadingTrack::from_unwrapped(
            fused_yaw,
            fused_pitch,
            total_frames,
            fps,
            TrackSourceKind::VisualImuRigid,
        );
        return VelocityAnalysisResult {
            track,
            source: TrackSourceKind::VisualImuRigid,
            observations: obs,
        };
    }

    // 非刚性手持（机身转动与平移方向解耦）：沿视觉 FOE 速度锚点展开并做 Huber-IRLS 加权 Whittaker 样条。
    let mut yaw_y = vec![0.0_f64; n];
    let mut yaw_w = vec![0.0_f64; n];
    let mut prev_yaw = wrap_angle_180(obs[0].yaw_deg);
    for o in &obs {
        let fi = o.frame.min(n - 1);
        let cont = prev_yaw + shortest_delta_deg(wrap_angle_180(prev_yaw), o.yaw_deg);
        prev_yaw = cont;
        let w = f64::from(o.confidence);
        yaw_y[fi] += w * f64::from(cont);
        yaw_w[fi] += w;
    }
    for i in 0..n {
        if yaw_w[i] > 0.0 {
            yaw_y[i] /= yaw_w[i];
        }
    }
    let yaw_prot = anchor_stationary_boundaries(&mut yaw_y, &mut yaw_w, fps, mean_gap, w_density);
    let tc_vis = (f64::from(fps) * 2.5).max(mean_gap * 5.0);
    let tau_vis = tc_vis / two_pi;
    let lam2_vis = w_density * tau_vis.powi(4);
    let lam1_vis = (0.75 * w_density * tau_vis.powi(2)).max(0.1);
    let lam1_vis_margin = (lam1_vis * 4.0).max(25.0);
    let fused_yaw_f64 = solve_robust_whittaker(
        &yaw_y,
        &yaw_w,
        &yaw_prot,
        lam1_vis,
        lam1_vis_margin,
        lam2_vis,
        first_frame,
        last_frame,
        8.0,
        3,
    );
    let fused_yaw: Vec<f32> = fused_yaw_f64.into_iter().map(|v| v as f32).collect();

    let track = ImuHeadingTrack::from_unwrapped(
        fused_yaw,
        fused_pitch,
        total_frames,
        fps,
        TrackSourceKind::VisualFoe,
    );
    VelocityAnalysisResult {
        track,
        source: TrackSourceKind::VisualFoe,
        observations: obs,
    }
}

/// 渲染低分辨率（256×128）EIS 消旋 8-bit 灰度全景（仅采样 P010 luma 平面，单帧 <0.3ms）。
fn render_stabilized_gray_erp(
    remap: &PanoramaRemap,
    master: &P010Buffer,
    slave: &P010Buffer,
    orientation: &[[f64; 3]; 3],
    out: &mut [u8],
) {
    let w = remap.output_width;
    let h = remap.output_height;
    let wf = w as f64;
    let hf = h as f64;
    let pi = std::f64::consts::PI;

    let sample_luma = |buf: &P010Buffer, x: f32, y: f32| -> f32 {
        let bw = buf.width as usize;
        let bh = buf.height as usize;
        if bw == 0 || bh == 0 || buf.luma.is_empty() {
            return 0.0;
        }
        let cx = f64::from(x).clamp(0.0, (bw - 1) as f64);
        let cy = f64::from(y).clamp(0.0, (bh - 1) as f64);
        let x0 = cx.floor() as usize;
        let y0 = cy.floor() as usize;
        let x1 = (x0 + 1).min(bw - 1);
        let y1 = (y0 + 1).min(bh - 1);
        let tx = (cx - x0 as f64) as f32;
        let ty = (cy - y0 as f64) as f32;
        let r0 = y0 * bw;
        let r1 = y1 * bw;
        // P010 左对齐高 10 位 → 缩放到 [0, 255]
        let p00 = f32::from(buf.luma[r0 + x0] >> 8);
        let p10 = f32::from(buf.luma[r0 + x1] >> 8);
        let p01 = f32::from(buf.luma[r1 + x0] >> 8);
        let p11 = f32::from(buf.luma[r1 + x1] >> 8);
        let top = p00 + (p10 - p00) * tx;
        let bot = p01 + (p11 - p01) * tx;
        top + (bot - top) * ty
    };

    out.par_chunks_exact_mut(w)
        .enumerate()
        .for_each(|(y, row)| {
            let lat = -0.5 * pi + (y as f64 + 0.5) / hf * pi;
            let (slat, clat) = lat.sin_cos();
            for (x, dst) in row.iter_mut().enumerate() {
                let lon = (x as f64 + 0.5) / wf * (2.0 * pi) - pi;
                let (slon, clon) = lon.sin_cos();
                let r_out = [clat * slon, slat, clat * clon];
                let r_in = [
                    orientation[0][0] * r_out[0]
                        + orientation[0][1] * r_out[1]
                        + orientation[0][2] * r_out[2],
                    orientation[1][0] * r_out[0]
                        + orientation[1][1] * r_out[1]
                        + orientation[1][2] * r_out[2],
                    orientation[2][0] * r_out[0]
                        + orientation[2][1] * r_out[1]
                        + orientation[2][2] * r_out[2],
                ];
                let lat_in = r_in[1].clamp(-1.0, 1.0).asin();
                let lon_in = r_in[0].atan2(r_in[2]);
                let u = ((lon_in + pi) / (2.0 * pi)).rem_euclid(1.0);
                let v = ((lat_in + 0.5 * pi) / pi).clamp(0.0, 1.0);
                let xi = ((u * wf - 0.5).round() as i32).rem_euclid(w as i32) as usize;
                let yi = ((v * hf - 0.5).round() as i32).clamp(0, h as i32 - 1) as usize;

                let pt = &remap.points[yi * w + xi];
                let mv = (pt.valid & MASTER_VALID) != 0;
                let sv = (pt.valid & SLAVE_VALID) != 0;
                let val = if mv && sv {
                    let mw = pt.master_weight;
                    sample_luma(master, pt.master_x, pt.master_y) * mw
                        + sample_luma(slave, pt.slave_x, pt.slave_y) * (1.0 - mw)
                } else if mv {
                    sample_luma(master, pt.master_x, pt.master_y)
                } else if sv {
                    sample_luma(slave, pt.slave_x, pt.slave_y)
                } else {
                    0.0
                };
                *dst = val.clamp(0.0, 255.0) as u8;
            }
        });
}

/// 对真实 `.osv` 素材执行 GOP 跳跃式快速视觉-IMU 速度方向分析。
///
/// - 仅在采样 GOP 解码短帧对（跳过 80%+ 非采样帧硬件解码），1 分钟素材约 0.5–1.5s 完成；
/// - 自动适配 `oq102` 双目角色交换；
/// - 随时响应 `cancel` 标志中断，并通过 `on_progress` 回调上报 `0.0..=1.0` 进度。
pub fn analyze_clip_velocity(
    path: &Path,
    metadata: &VideoMetadata,
    imu_track: &ImuHeadingTrack,
    cancel: &Arc<AtomicBool>,
    mut on_progress: impl FnMut(f32),
) -> Option<VelocityAnalysisResult> {
    if cancel.load(Ordering::Relaxed) {
        return None;
    }
    let calib = metadata.calibration.as_ref()?;
    let primary_imu = primary_imu_frames(metadata);
    if primary_imu.len() < 6 {
        return None;
    }

    let config = Oq101Configuration {
        input_width: 3840,
        input_height: 3840,
        mesh_width: 64,
        mesh_height: 64,
        ..Oq101Configuration::default()
    };
    let sources = make_oq101_geometry_sources(metadata, &config).ok()?;
    let identity = GlobalRotation3::default();
    let rotations =
        precompute_oq101_global_rotations(metadata, &sources, primary_imu.len(), &identity).ok()?;
    if rotations.len() < 6 {
        return None;
    }
    let orientations: Vec<[[f64; 3]; 3]> = rotations
        .iter()
        .map(|r| apply_orientation_basis(&r.values))
        .collect();

    let path_str = path.to_string_lossy();
    let mut demuxer = Demuxer::open(&path_str).ok()?;
    let info = demuxer.info().clone();
    let swap_eyes = studio1211_eye_roles_swapped(&metadata.product_schema);
    let mut decoder =
        DualEyeDecoder::new_with_swap(&info.camera_streams[1], &info.camera_streams[0], swap_eyes)?;

    let master_w = info.camera_streams[1].width as usize;
    let master_h = info.camera_streams[1].height as usize;
    let slave_w = info.camera_streams[0].width as usize;
    let slave_h = info.camera_streams[0].height as usize;
    let dual_calib = DualLensCalibration {
        master: to_recipe_lens(&calib.master),
        slave: to_recipe_lens(&calib.slave),
    };
    let remap = build_panorama_remap(
        &dual_calib,
        master_w,
        master_h,
        slave_w,
        slave_h,
        &RemapOptions {
            output_width: FLOW_ERP_WIDTH,
            output_height: FLOW_ERP_HEIGHT,
            ..RemapOptions::default()
        },
        &ViewHoldOptions::default(),
    )
    .ok()?;

    let fps = imu_track.fps().clamp(1.0, 240.0);
    let total_frames = rotations.len();
    let pair_gap = ((fps * 0.14).round() as usize).clamp(2, 6);
    let max_pair_gap = pair_gap + 4;
    // 每个采样 GOP 仅解前 burst_len 帧（留 B 帧重排余量），其余帧直接跳过。
    let burst_len = pair_gap + 5;
    // 连续流式采样步长（约每 0.35s 一对，总计约 80 对上限），中短素材获得 ~3Hz 密集锚点。
    let seq_stride = ((total_frames / 80).max((fps * 0.35).round() as usize)).max(pair_gap + 2);

    let mut observations: Vec<VelocityObservation> = Vec::new();
    let mut gray_a = vec![0u8; FLOW_ERP_WIDTH * FLOW_ERP_HEIGHT];
    let mut gray_b = vec![0u8; FLOW_ERP_WIDTH * FLOW_ERP_HEIGHT];

    let mut first_pts_secs: Option<f64> = None;
    let mut gop_idx = [0usize; 2];
    let mut in_gop = [0usize; 2];
    let mut gop_flushed = [false; 2];
    let mut detected_gop_len: Option<usize> = None;
    let mut gop_stride: usize = 1;
    let mut use_gop_skip = false;
    let mut burst_frames: VecDeque<(usize, crate::extractor::DecodedFramePair)> = VecDeque::new();
    let mut last_sampled_frame: Option<usize> = None;
    let mut last_progress_frame = 0usize;

    let mut process_burst = |frames: &mut VecDeque<(usize, crate::extractor::DecodedFramePair)>,
                             obs_out: &mut Vec<VelocityObservation>| {
        if frames.len() < 2 {
            frames.clear();
            return;
        }
        let Some((fa, pair_a)) = frames.front() else {
            return;
        };
        // 严格限制基线在 [2, pair_gap + 4] 帧内，并择优选最接近 pair_gap 的配对帧，
        // 彻底杜绝跨 GOP 残帧错配（基线 > 1s 超出 ±12° 光流搜索窗产生野值跳变）。
        let Some((fb, pair_b)) = frames
            .iter()
            .skip(1)
            .filter(|(f, _)| *f >= *fa + 2 && *f <= *fa + max_pair_gap)
            .min_by_key(|(f, _)| f.abs_diff(*fa + pair_gap))
        else {
            frames.clear();
            return;
        };
        let ia = (*fa).min(orientations.len() - 1);
        let ib = (*fb).min(orientations.len() - 1);
        render_stabilized_gray_erp(
            &remap,
            &pair_a.master,
            &pair_a.slave,
            &orientations[ia],
            &mut gray_a,
        );
        render_stabilized_gray_erp(
            &remap,
            &pair_b.master,
            &pair_b.slave,
            &orientations[ib],
            &mut gray_b,
        );
        let mid = (ia + ib) / 2;
        if let Some(o) =
            estimate_spherical_foe(&gray_a, &gray_b, FLOW_ERP_WIDTH, FLOW_ERP_HEIGHT, mid)
        {
            obs_out.push(o);
        }
        frames.clear();
    };

    on_progress(0.02);

    while let Ok(Some(pkt)) = demuxer.read_packet() {
        if cancel.load(Ordering::Relaxed) {
            return None;
        }
        let DemuxedPacket::Camera(cam_pkt) = pkt else {
            continue;
        };
        let eye = match cam_pkt.camera {
            Camera::Camera00Master => 0usize,
            Camera::Camera01Slave => 1usize,
        };

        if cam_pkt.sample.keyframe && in_gop[eye] > 0 {
            if eye == 0 && detected_gop_len.is_none() {
                let glen = in_gop[0];
                detected_gop_len = Some(glen);
                // 常见闭合短 GOP（<= 75 帧）且长素材（> 25 秒）时启用 GOP 跳跃加速；
                // 25 秒内中短素材走连续硬解以获得更高密度的 ~3Hz 视觉 FOE 采样。
                if glen >= burst_len && glen <= 75 && total_frames > (fps * 25.0) as usize {
                    let est_gops = (total_frames / glen.max(1)).max(1);
                    gop_stride = (est_gops / 60).max(1);
                    use_gop_skip = true;
                }
            }
            if eye == 0 && !burst_frames.is_empty() {
                process_burst(&mut burst_frames, &mut observations);
            }
            gop_idx[eye] += 1;
            in_gop[eye] = 0;
            gop_flushed[eye] = false;
        }

        let cur_in_gop = in_gop[eye];
        in_gop[eye] += 1;

        let should_decode = if !use_gop_skip {
            true
        } else {
            let selected_gop = gop_idx[eye].is_multiple_of(gop_stride);
            selected_gop && cur_in_gop < burst_len
        };

        if should_decode {
            decoder.push(&cam_pkt);
        } else if use_gop_skip
            && gop_idx[eye].is_multiple_of(gop_stride)
            && !gop_flushed[eye]
            && cur_in_gop == burst_len
        {
            decoder.flush_eye_gop(cam_pkt.camera);
            gop_flushed[eye] = true;
        }

        while let Some(pair) = decoder.next_pair() {
            let pts_s = pair.presentation_time.approximate_seconds();
            let base = *first_pts_secs.get_or_insert(pts_s);
            let frame_idx =
                (((pts_s - base) * f64::from(fps)).round().max(0.0) as usize).min(total_frames - 1);

            if frame_idx >= last_progress_frame + 12 {
                last_progress_frame = frame_idx;
                on_progress((frame_idx as f32 / total_frames as f32).clamp(0.02, 0.96));
            }

            if use_gop_skip {
                if let Some(&(fa, _)) = burst_frames.front() {
                    if frame_idx > fa + max_pair_gap {
                        process_burst(&mut burst_frames, &mut observations);
                    }
                }
                burst_frames.push_back((frame_idx, pair));
            } else {
                // 连续模式：每隔 seq_stride 帧采集一个长度为 pair_gap 的帧对。
                let start_new = last_sampled_frame
                    .is_none_or(|prev| frame_idx >= prev.saturating_add(seq_stride));
                if burst_frames.is_empty() {
                    if start_new {
                        burst_frames.push_back((frame_idx, pair));
                    }
                } else if let Some(&(fa, _)) = burst_frames.front() {
                    if frame_idx > fa + max_pair_gap {
                        burst_frames.clear();
                        if start_new {
                            burst_frames.push_back((frame_idx, pair));
                        }
                    } else if frame_idx >= fa + pair_gap {
                        burst_frames.push_back((frame_idx, pair));
                        last_sampled_frame = Some(fa);
                        process_burst(&mut burst_frames, &mut observations);
                    }
                }
            }
        }

        if use_gop_skip && gop_flushed[0] && gop_flushed[1] {
            if !burst_frames.is_empty() {
                process_burst(&mut burst_frames, &mut observations);
            }
            decoder.clear_queues();
        }
    }

    decoder.flush_all();
    while let Some(pair) = decoder.next_pair() {
        let pts_s = pair.presentation_time.approximate_seconds();
        let base = *first_pts_secs.get_or_insert(pts_s);
        let frame_idx =
            (((pts_s - base) * f64::from(fps)).round().max(0.0) as usize).min(total_frames - 1);
        burst_frames.push_back((frame_idx, pair));
    }
    if !burst_frames.is_empty() {
        process_burst(&mut burst_frames, &mut observations);
    }

    if cancel.load(Ordering::Relaxed) {
        return None;
    }

    observations.sort_by_key(|o| o.frame);
    let result = fuse_visual_and_imu(imu_track, &observations);
    on_progress(1.0);
    Some(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 在真实 3D 圆柱+地面+多深度随机纹理场景中渲染 EIS 消旋 2:1 灰度全景，
    /// 用于端到端对抗测试球面 FOE 速度方向恢复精度与正深度符号（无 180° 二义性）。
    fn render_synthetic_3d_scene_erp(cam_pos: [f32; 3], width: usize, height: usize) -> Vec<u8> {
        let mut img = vec![0u8; width * height];
        for y in 0..height {
            let lat = -0.5 * PI + (y as f32 + 0.5) / height as f32 * PI;
            let (slat, clat) = lat.sin_cos();
            for x in 0..width {
                let lon = (x as f32 + 0.5) / width as f32 * (2.0 * PI) - PI;
                let (slon, clon) = lon.sin_cos();
                // 相机/世界稳定系：+X 右、-Y 上、+Z 前
                let d = [clat * slon, slat, clat * clon];
                // 求射线与「半径 8m 圆柱墙 + y=+2m 地面 + y=-6m 顶棚」的最近交点（多深度！）
                let mut t = 1e6_f32;
                let horiz = d[0].hypot(d[2]);
                if horiz > 1e-4 {
                    // 解 (px + t*dx)^2 + (pz + t*dz)^2 = R^2 (R = 8.0)
                    let a = d[0] * d[0] + d[2] * d[2];
                    let b = 2.0 * (cam_pos[0] * d[0] + cam_pos[2] * d[2]);
                    let c = cam_pos[0] * cam_pos[0] + cam_pos[2] * cam_pos[2] - 64.0;
                    let disc = (b * b - 4.0 * a * c).max(0.0).sqrt();
                    let t_cyl = (-b + disc) / (2.0 * a);
                    if t_cyl > 0.1 {
                        t = t.min(t_cyl);
                    }
                }
                if d[1] > 1e-4 {
                    let t_ground = (2.0 - cam_pos[1]) / d[1];
                    if t_ground > 0.1 {
                        t = t.min(t_ground);
                    }
                }
                if d[1] < -1e-4 {
                    let t_ceil = (-6.0 - cam_pos[1]) / d[1];
                    if t_ceil > 0.1 {
                        t = t.min(t_ceil);
                    }
                }
                let p = [
                    cam_pos[0] + t * d[0],
                    cam_pos[1] + t * d[1],
                    cam_pos[2] + t * d[2],
                ];
                // 多频非周期 3D 纹理（模拟真实街道/建筑/地面丰富 2D 纹理，绝无纯 1D 周期歧义）。
                let v1 = (p[0] * 1.9 + (p[2] * 1.3).sin() * 1.7).sin();
                let v2 = (p[2] * 2.3 + (p[1] * 2.1).cos() * 1.5).cos();
                let v3 = ((p[0] * 3.7 - p[1] * 2.9).sin()) * ((p[2] * 3.1 + p[0] * 1.1).cos());
                let v4 = (p[1] * 4.3 + p[0] * 2.5 + p[2] * 1.7).sin();
                let luma = 128.0 + 40.0 * v1 + 35.0 * v2 + 30.0 * v3 + 20.0 * v4;
                img[y * width + x] = luma.clamp(10.0, 245.0) as u8;
            }
        }
        img
    }

    /// 渲染仅发生纯 3D 旋转（零平移）的 2:1 灰度全景，用于验证纯旋转拒判门控。
    fn render_pure_rotated_erp(src: &[u8], width: usize, height: usize, yaw_deg: f32) -> Vec<u8> {
        let mut out = vec![0u8; width * height];
        let (sy, cy) = yaw_deg.to_radians().sin_cos();
        for y in 0..height {
            let lat = -0.5 * PI + (y as f32 + 0.5) / height as f32 * PI;
            let (slat, clat) = lat.sin_cos();
            for x in 0..width {
                let lon = (x as f32 + 0.5) / width as f32 * (2.0 * PI) - PI;
                let (slon, clon) = lon.sin_cos();
                let d = [clat * slon, slat, clat * clon];
                let r = [cy * d[0] + sy * d[2], d[1], -sy * d[0] + cy * d[2]];
                let (u, v) = dir_to_erp_uv(r);
                out[y * width + x] = sample_erp_gray_bilinear(src, width, height, u, v) as u8;
            }
        }
        out
    }

    #[test]
    fn spherical_foe_recovers_true_3d_velocity_across_all_directions_without_180_ambiguity() {
        let cases = [
            (0.0_f32, 0.0_f32),
            (37.0, 0.0),
            (-125.0, 0.0),
            (180.0, 0.0),
            (62.0, 14.0),
            (-48.0, -12.0),
        ];
        let img_a = render_synthetic_3d_scene_erp([0.0, 0.0, 0.0], FLOW_ERP_WIDTH, FLOW_ERP_HEIGHT);

        for (true_yaw, true_pitch) in cases {
            let dir = yaw_pitch_deg_to_dir(true_yaw, true_pitch);
            // 相机沿真实速度方向平移 0.45 米（相当于 3 m/s 经过 0.15s）。
            let pos_b = [dir[0] * 0.45, dir[1] * 0.45, dir[2] * 0.45];
            let img_b = render_synthetic_3d_scene_erp(pos_b, FLOW_ERP_WIDTH, FLOW_ERP_HEIGHT);

            let obs = estimate_spherical_foe(&img_a, &img_b, FLOW_ERP_WIDTH, FLOW_ERP_HEIGHT, 10)
                .unwrap_or_else(|| {
                    panic!("FOE failed on true velocity ({true_yaw}°, {true_pitch}°)")
                });
            let ang_err = dot3(obs.dir, dir).clamp(-1.0, 1.0).acos().to_degrees();
            assert!(
                ang_err < 3.0,
                "true=({true_yaw}°, {true_pitch}°), est=({:.2}°, {:.2}°), 3D err={ang_err:.2}°",
                obs.yaw_deg,
                obs.pitch_deg
            );
            assert!(obs.confidence > 0.3, "low confidence {}", obs.confidence);
        }
    }

    #[test]
    fn spherical_foe_rejects_pure_rotation_without_translation() {
        let img_a = render_synthetic_3d_scene_erp([0.0, 0.0, 0.0], FLOW_ERP_WIDTH, FLOW_ERP_HEIGHT);
        let img_b = render_pure_rotated_erp(&img_a, FLOW_ERP_WIDTH, FLOW_ERP_HEIGHT, 4.0);
        let obs = estimate_spherical_foe(&img_a, &img_b, FLOW_ERP_WIDTH, FLOW_ERP_HEIGHT, 5);
        assert!(obs.is_none(), "pure rotation must be rejected, got {obs:?}");
    }

    #[test]
    fn rigid_mount_fusion_calibrates_sideways_mount_offset_and_keeps_60fps_turns() {
        // 模拟骑行：相机侧装在车把上（IMU 光轴相对车头偏 +93°），第 2 秒平滑右转 90°。
        let n = 180usize;
        let mount_offset = 93.0_f32;
        let mut imu_samples = Vec::with_capacity(n);
        let mut true_vel_yaw = Vec::with_capacity(n);
        for i in 0..n {
            let v_yaw = if i < 60 {
                -20.0
            } else if i < 120 {
                let u = (i - 60) as f32 / 60.0;
                -20.0 + 90.0 * 0.5 * (1.0 - (PI * u).cos())
            } else {
                70.0
            };
            true_vel_yaw.push(v_yaw);
            // IMU 机身光轴比真实前进方向固定偏 -93°
            imu_samples.push((wrap_angle_180(v_yaw - mount_offset), 0.0, true));
        }
        let imu_track = ImuHeadingTrack::from_raw_angles(&imu_samples, n as u32, 30.0).unwrap();

        // 每 15 帧提供一次稀疏视觉 FOE 观测（含 ±1.5° 噪声）。
        let mut obs = Vec::new();
        for f in (10..n).step_by(15) {
            let noise = if f % 30 == 10 { 1.2 } else { -1.2 };
            let y = wrap_angle_180(true_vel_yaw[f] + noise);
            obs.push(VelocityObservation {
                frame: f,
                dir: yaw_pitch_deg_to_dir(y, 0.0),
                yaw_deg: y,
                pitch_deg: 0.0,
                confidence: 0.85,
                median_flow_rad: 0.03,
                inlier_ratio: 0.85,
            });
        }

        let fused = fuse_visual_and_imu(&imu_track, &obs);
        assert_eq!(fused.source, TrackSourceKind::VisualImuRigid);
        let smoothed = fused.track.smoothed(0.0);
        for f in 0..n {
            let (est_y, _) = smoothed.sample_at_frame(f as u32, false, false);
            let err = shortest_delta_deg(true_vel_yaw[f], est_y).abs();
            assert!(
                err < 2.0,
                "frame {f}: true={:.1}°, est={:.1}°, err={err:.2}°",
                true_vel_yaw[f],
                est_y
            );
        }
    }

    #[test]
    fn decoupled_handheld_fusion_ignores_selfie_stick_spin_while_walking_straight() {
        // 模拟手持自拍杆沿 -42° 直线行走，但手腕来回旋转 ±130°。
        let n = 180usize;
        let true_vel = -42.0_f32;
        let imu_samples: Vec<(f32, f32, bool)> = (0..n)
            .map(|i| {
                let wrist_spin = 130.0 * ((i as f32 / n as f32) * 4.0 * PI).sin();
                (wrap_angle_180(true_vel + wrist_spin), 0.0, true)
            })
            .collect();
        let imu_track = ImuHeadingTrack::from_raw_angles(&imu_samples, n as u32, 30.0).unwrap();

        let obs: Vec<VelocityObservation> = (10..n)
            .step_by(15)
            .map(|f| VelocityObservation {
                frame: f,
                dir: yaw_pitch_deg_to_dir(true_vel, 0.0),
                yaw_deg: true_vel,
                pitch_deg: 0.0,
                confidence: 0.9,
                median_flow_rad: 0.025,
                inlier_ratio: 0.82,
            })
            .collect();

        let fused = fuse_visual_and_imu(&imu_track, &obs);
        assert_eq!(fused.source, TrackSourceKind::VisualFoe);
        let smoothed = fused.track.smoothed(30.0);
        for f in 0..n {
            let (est_y, _) = smoothed.sample_at_frame(f as u32, false, false);
            let err = shortest_delta_deg(true_vel, est_y).abs();
            assert!(
                err < 1.5,
                "frame {f}: expected {true_vel}°, got {est_y}° (err={err}°)"
            );
        }
    }

    #[test]
    fn weighted_whittaker_bridges_stationary_pause_smoothly() {
        // 0..=35 朝 0° 行走，36..79 静止（无观测 w=0），80..=115 朝 60° 行走；
        // 对称缺口中点位于 (35 + 80) / 2 = 57.5。
        let n = 120usize;
        let mut y = vec![0.0_f64; n];
        let mut w = vec![0.0_f64; n];
        for i in (0..=35).step_by(5) {
            y[i] = 0.0;
            w[i] = 1.0;
        }
        for i in (80..=115).step_by(5) {
            y[i] = 60.0;
            w[i] = 1.0;
        }
        let x = solve_weighted_whittaker(&y, &w, 25.0, 200.0);
        assert!(x[15].abs() < 1.5, "pre-stop drift: {}", x[15]);
        let mid = 0.5 * (x[57] + x[58]);
        assert!((mid - 30.0).abs() < 1.5, "midpoint bridge: {mid}");
        assert!((x[105] - 60.0).abs() < 1.5, "post-stop drift: {}", x[105]);
        for i in 35..80 {
            assert!(x[i] >= -2.0 && x[i] <= 62.0, "overshoot at {i}: {}", x[i]);
        }
    }

    #[test]
    fn stationary_tail_after_turn_holds_heading_without_linear_runaway() {
        // 0..60 边走边右转 0°→60°，随后 60..150 完全静止（无视觉观测）：
        // 静止尾段必须稳定保持在 ~60°，绝不可沿转弯斜率继续线性漂移飞走。
        let n = 150usize;
        let imu_samples: Vec<(f32, f32, bool)> = (0..n)
            .map(|i| {
                // 模拟非刚性手持：机身持续乱转，强制进入 VisualFoe 分支。
                let spin = ((i as f32) * 0.25).sin() * 110.0;
                (wrap_angle_180(spin), 0.0, true)
            })
            .collect();
        let imu_track = ImuHeadingTrack::from_raw_angles(&imu_samples, n as u32, 30.0).unwrap();
        let obs: Vec<VelocityObservation> = (0..=60)
            .step_by(6)
            .map(|f| {
                let y = f as f32; // 0° .. 60°
                VelocityObservation {
                    frame: f,
                    dir: yaw_pitch_deg_to_dir(y, 0.0),
                    yaw_deg: y,
                    pitch_deg: 0.0,
                    confidence: 0.9,
                    median_flow_rad: 0.025,
                    inlier_ratio: 0.85,
                }
            })
            .collect();

        let fused = fuse_visual_and_imu(&imu_track, &obs);
        assert_eq!(fused.source, TrackSourceKind::VisualFoe);
        let smoothed = fused.track.smoothed(0.0);
        let (end_yaw, _) = smoothed.sample_at_frame(149, false, false);
        assert!(
            shortest_delta_deg(60.0, end_yaw).abs() < 6.0,
            "stationary tail drifted away from 60°: got {end_yaw}°"
        );
    }

    #[test]
    fn sparse_noisy_foe_with_outlier_spike_produces_smooth_no_twitch_yaw() {
        // 对抗测试：模拟 12 秒 30fps 非刚性手持，每秒仅 1 次稀疏 FOE 观测（间距 30 帧），
        // 叠加 ±8° 交替观测抖动，并在中间插入一次 +48° 孤立野值跳变（如迎面驶过卡车）：
        // 密度归一化 Huber-IRLS Whittaker 样条必须完全压平 1Hz 抽搐并免疫孤立野值。
        let n = 360usize;
        let imu_samples: Vec<(f32, f32, bool)> = (0..n)
            .map(|i| {
                let spin = ((i as f32) * 0.17).sin() * 120.0;
                (wrap_angle_180(spin), 0.0, true)
            })
            .collect();
        let imu_track = ImuHeadingTrack::from_raw_angles(&imu_samples, n as u32, 30.0).unwrap();

        let mut obs = Vec::new();
        for k in 0..12usize {
            let f = k * 30 + 10;
            let alt_noise = if k % 2 == 0 { 8.0_f32 } else { -8.0_f32 };
            let y = wrap_angle_180(15.0 + alt_noise);
            obs.push(VelocityObservation {
                frame: f,
                dir: yaw_pitch_deg_to_dir(y, 0.0),
                yaw_deg: y,
                pitch_deg: 0.0,
                confidence: 0.85,
                median_flow_rad: 0.025,
                inlier_ratio: 0.80,
            });
            if k == 5 {
                // 在第 5–6 秒之间注入一帧 +48° 极端野值观测。
                let spike_y = wrap_angle_180(15.0 + 48.0);
                obs.push(VelocityObservation {
                    frame: f + 15,
                    dir: yaw_pitch_deg_to_dir(spike_y, 0.0),
                    yaw_deg: spike_y,
                    pitch_deg: 0.0,
                    confidence: 0.85,
                    median_flow_rad: 0.025,
                    inlier_ratio: 0.80,
                });
            }
        }

        let fused = fuse_visual_and_imu(&imu_track, &obs);
        assert_eq!(fused.source, TrackSourceKind::VisualFoe);
        let smoothed = fused.track.smoothed(60.0);

        let mut max_err = 0.0_f32;
        let mut max_err_frame = 0usize;
        let mut max_interior_err = 0.0_f32;
        let mut max_interior_frame = 0usize;
        let mut max_step = 0.0_f32;
        let mut max_step_frame = 0usize;
        let mut prev = smoothed.sample_at_frame(0, false, false).0;
        for f in 0..n {
            let (cur, _) = smoothed.sample_at_frame(f as u32, false, false);
            let err = shortest_delta_deg(15.0, cur).abs();
            if err > max_err {
                max_err = err;
                max_err_frame = f;
            }
            if (45..(n - 45)).contains(&f) && err > max_interior_err {
                max_interior_err = err;
                max_interior_frame = f;
            }
            if f > 0 {
                let step = shortest_delta_deg(prev, cur).abs();
                if step > max_step {
                    max_step = step;
                    max_step_frame = f;
                }
            }
            prev = cur;
        }
        assert!(
            max_interior_err < 2.0,
            "interior sparse noisy FOE + 48° outlier caused yaw excursion {max_interior_err:.2}° at frame {max_interior_frame} (expected < 2.0°)"
        );
        assert!(
            max_err < 4.5,
            "endpoint sparse noisy FOE caused yaw excursion {max_err:.2}° at frame {max_err_frame} (expected < 4.5°)"
        );
        assert!(
            max_step < 0.20,
            "frame-to-frame yaw twitch {max_step:.3}°/frame at frame {max_step_frame} (expected < 0.20°/frame)"
        );
    }
}
