// SPDX-License-Identifier: LicenseRef-Proprietary

//! 从 DJI 视频元数据驱动 OQ101 的每帧几何与姿态采样。
//!
//! 将相机元数据（IMU 姿态、曝光时间、vsync 相位、温度轴）转换为配方层所需的几何事实，
//! 并提供逐帧姿态源驱动绑定中的网格生成与时间轴插值。

use std::sync::{Arc, Mutex};

use pano_camera_dji::{FactoryLensCalibration, TemperatureTimeline, TimedAttitude, VideoMetadata};
use pano_contracts::GlobalRotation3;
use pano_core::math::Quaternion;
use pano_core::{Error, ErrorCode, Result, domain};
use pano_platform::BackendDeviceId;
use pano_recipe_studio::{
    eis::{oq101_pano_rolling_options, oq102_pano_rolling_options},
    eis_rotation::{
        EisRotation3d, build_eis_default_direction, compose_eis_and_horizontal_rotation,
        oq101_eis_fine_tuning, oq102_eis_fine_tuning,
    },
    eis_runtime::{EisSamplingFacts, compose_studio_view_matrix, sample_oq101_eis_attitude},
    global_rotation::osmo360_global_rotation,
    oq101_bindings::{Oq101AttitudeSource, Oq101BindingResources},
    oq101_configuration::Oq101Configuration,
    oq101_geometry::{Oq101FrameAttitudes, Oq101GeometryDriver, Oq101GeometrySetup},
    pano_mesh::{
        DualLensCalibration, EisCameraLensType, EisCpuMeshOptions, EisPanoRollingIndexOptions,
        EisSensorTemperature, LensCalibration, eis_dual_camera_parameters,
    },
    slice_sampling::{
        AttitudeBuffers, RollingSliceProfile, SliceSamplingInputs, combine_attitude_buffers,
        pano_rolling_slice_profile, sample_slice_attitudes,
    },
};

use crate::machine::Machine;

fn missing_error(message: impl Into<String>) -> Error {
    Error::new(domain::RUNTIME, ErrorCode::InvalidFormat, message)
}

/// 根据出厂标定的 `lens_model`（`DewarpParams` 字段 24）与 `xi` 解析 EIS 相机镜头投影模型。
///
/// 对齐 DJI Studio `MetaCollector::getInnateMeta` → `InnateMeta.camLensType`：
/// - `5`（或未写模型号但 `xi != 0`）：统一球面中心模型 [`EisCameraLensType::UnifiedCentral5`]（2~4 项径向系数）；
/// - `8`（默认）：f-theta 多项式模型 [`EisCameraLensType::FTheta8`]（5+ 项径向系数）。
#[must_use]
pub fn resolve_camera_lens_type(
    calib: &pano_camera_dji::PanoramaCalibration,
) -> EisCameraLensType {
    if (calib.lens_model - 5.0).abs() < 0.5 {
        EisCameraLensType::UnifiedCentral5
    } else if (calib.lens_model - 8.0).abs() < 0.5 {
        EisCameraLensType::FTheta8
    } else if calib.master.xi.abs() > 1.0e-6 || calib.slave.xi.abs() > 1.0e-6 {
        EisCameraLensType::UnifiedCentral5
    } else {
        EisCameraLensType::FTheta8
    }
}

/// 把相机插件解出的出厂标定搬成配方层的镜头标定（逐字段，不做任何近似）。
///
/// 组合层与工作台预览共用这一份转换，避免两处各写一遍导致几何漂移。
#[must_use]
pub fn to_recipe_lens(lens: &FactoryLensCalibration) -> LensCalibration {
    LensCalibration {
        fx: lens.fx,
        fy: lens.fy,
        cx: lens.cx,
        cy: lens.cy,
        xi: lens.xi,
        radial: lens.radial,
        radial_count: lens.radial_count,
        tangential: lens.tangential,
        tangential_count: lens.tangential_count,
        yaw: lens.yaw,
        pitch: lens.pitch,
        roll: lens.roll,
        image_width: lens.image_width,
        image_height: lens.image_height,
        calibration_temperature: lens.calibration_temperature,
        temperature_compensation_k: lens.temperature_compensation_k,
        temperature_compensation_k_order: lens.temperature_compensation_k_order,
        temperature_compensation_k_order_count: lens.temperature_compensation_k_order_count,
        camera_imu_calibration_enabled: lens.camera_imu_calibration_enabled,
        camera_imu_extrinsic: lens.camera_imu_extrinsic,
    }
}

/// 判断片段元数据是否具备完整的逐帧 IMU 与 EIS 卷帘时序。
///
/// 延时摄影（Timelapse）、缺少 IMU 或缺失 LRO/ITD 的素材返回 `false`，组合层可回退到
/// 基于出厂双目鱼眼标定的静态几何（`derolling_level = 2`）。
#[must_use]
pub fn has_full_eis_timing(metadata: &VideoMetadata) -> bool {
    let clip = &metadata.clip;
    let valid_rate = matches!(clip.imu_sampling_rate, Some(rate) if (1..=1_000_000).contains(&rate));
    let valid_lro = matches!(clip.lro_value, Some(lro) if lro > 0);
    let valid_itd = metadata
        .eis_itd_value
        .is_some_and(|itd| i32::try_from(i64::from(itd) * 125).is_ok());
    let is_53_0_0 =
        clip.product_proto_version == "53.0.0" || metadata.product_schema == "wab530";
    let valid_fps =
        !is_53_0_0 || clip.sensor_frame_rate.is_some_and(|r| r.is_finite() && r > 0.0);
    let has_anchor = metadata
        .imu_frames
        .first()
        .and_then(|f| f.preferred_attitude())
        .is_some_and(|a| !a.imu_to_world.is_empty());
    valid_rate && valid_lro && valid_itd && valid_fps && has_anchor
}

fn require_base_metadata(metadata: &VideoMetadata) -> Result<()> {
    if !matches!(
        metadata.product_schema.as_str(),
        "oq101" | "oqb101" | "oq102" | "wab530" | "assemble"
    ) {
        return Err(
            missing_error("这一层只认 oq101、oqb101、assemble、oq102 与 wab530")
                .with("schema", &metadata.product_schema),
        );
    }
    if metadata.calibration.is_none() {
        return Err(missing_error("缺工厂标定"));
    }
    Ok(())
}

/// 返回主元数据轨（第一条 `djmd` 轨）的有效逐帧 IMU 姿态长度，避免双 `djmd` 轨素材把总帧数翻倍。
#[must_use]
pub fn primary_imu_len(metadata: &VideoMetadata) -> usize {
    let Some(first) = metadata.imu_frames.first() else {
        return 0;
    };
    let primary_track = first.metadata_track;
    metadata
        .imu_frames
        .iter()
        .take_while(|f| f.metadata_track == primary_track)
        .count()
}

fn neighbour(
    metadata: &VideoMetadata,
    primary_len: usize,
    index: usize,
    delta: isize,
) -> Option<&TimedAttitude> {
    let target = (index as isize).checked_add(delta)?;
    if target < 0 || target as usize >= primary_len {
        return None;
    }
    metadata.imu_frames[target as usize].preferred_attitude()
}

#[inline]
fn normalize_vec3(v: [f64; 3]) -> Option<[f64; 3]> {
    let len_sq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    if !len_sq.is_finite() || len_sq <= 1.0e-24 {
        return None;
    }
    let inv = len_sq.sqrt().recip();
    Some([v[0] * inv, v[1] * inv, v[2] * inv])
}

#[inline]
fn dot_vec3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross_vec3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn normalize_quat(q: &Quaternion) -> Option<Quaternion> {
    let len_sq = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
    if !len_sq.is_finite() || len_sq <= 1.0e-24 {
        return None;
    }
    let inv = len_sq.sqrt().recip();
    Some(Quaternion::new(
        q.x * inv,
        q.y * inv,
        q.z * inv,
        q.w * inv,
    ))
}

#[inline]
fn hamilton_mul_norm(a: &Quaternion, b: &Quaternion) -> Quaternion {
    let prod = Quaternion::new(
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
    );
    normalize_quat(&prod).unwrap_or(*a)
}

/// 由 `imu_to_world` 四元数提取世界竖直轴 `[0, 0, 1]` 在机身 IMU 系下的单位向量 `g_body = R_ham(q)ᵀ · [0, 0, 1]`。
#[inline]
fn world_vertical_in_body(q: &Quaternion) -> Option<[f64; 3]> {
    let qn = normalize_quat(q)?;
    normalize_vec3([
        2.0 * (qn.x * qn.z - qn.w * qn.y),
        2.0 * (qn.y * qn.z + qn.w * qn.x),
        1.0 - 2.0 * (qn.x * qn.x + qn.y * qn.y),
    ])
}

/// 构造使 `R_ham(δq) · from = to` 且绕 `from` 零扭转的最小转角单位四元数。
#[inline]
fn minimal_rotation_quat(from: [f64; 3], to: [f64; 3]) -> Quaternion {
    let d = dot_vec3(from, to).clamp(-1.0, 1.0);
    if d <= -0.999_999 {
        let ortho = if from[0].abs() < 0.9 {
            [1.0, 0.0, 0.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        if let Some(axis) = normalize_vec3(cross_vec3(from, ortho)) {
            return Quaternion::new(axis[0], axis[1], axis[2], 0.0);
        }
        return Quaternion::new(0.0, 0.0, 0.0, 1.0);
    }
    let c = cross_vec3(from, to);
    normalize_quat(&Quaternion::new(c[0], c[1], c[2], 1.0 + d))
        .unwrap_or_else(|| Quaternion::new(0.0, 0.0, 0.0, 1.0))
}

/// 求解对称正定变系数三对角 MAP / Rauch-Tung-Striebel 平滑系统：
/// `min_x ∑ w_i (x_i - y_i)² + ∑_{i=1}^{n-1} λ_i (x_i - x_{i-1})²`。
fn solve_tv_tridiagonal(values: &[f64], inv_obs_var: &[f64], inv_proc_var: &[f64]) -> Vec<f64> {
    let n = values.len();
    if n <= 1 {
        return values.to_vec();
    }
    let mut c_prime = vec![0.0_f64; n];
    let mut d_prime = vec![0.0_f64; n];

    let b0 = inv_obs_var[0] + inv_proc_var[1];
    if b0 <= 1.0e-18 {
        return values.to_vec();
    }
    c_prime[0] = -inv_proc_var[1] / b0;
    d_prime[0] = (inv_obs_var[0] * values[0]) / b0;

    for i in 1..n {
        let a_i = -inv_proc_var[i];
        let lam_next = if i + 1 < n { inv_proc_var[i + 1] } else { 0.0 };
        let b_i = inv_obs_var[i] + inv_proc_var[i] + lam_next;
        let c_i = -lam_next;
        let denom = b_i - a_i * c_prime[i - 1];
        if denom.abs() <= 1.0e-18 {
            return values.to_vec();
        }
        c_prime[i] = c_i / denom;
        d_prime[i] = (inv_obs_var[i] * values[i] - a_i * d_prime[i - 1]) / denom;
    }

    let mut out = vec![0.0_f64; n];
    out[n - 1] = d_prime[n - 1];
    for i in (0..n - 1).rev() {
        out[i] = d_prime[i] - c_prime[i] * out[i + 1];
    }
    out
}

/// 基于物理动力学与连续状态空间（Rauch-Tung-Striebel / 自校准 Cauchy IRLS）的 AHRS 重力漂移估计器：
///
/// 不依赖任何全局硬编码门限（无固定角速度分位点门限、无固定机身姿态散布角度门限），逐帧自适应工作：
/// 1. **二阶差分结构共振提取**：利用 `Δ²ω / √6` 精确消去常值角速度与平滑角加速度（免疫手持快速甩镜），
///    结合物理力臂与重力加速度换算无量纲高频震动过载 `γ = L · α_struct / g₀`；
/// 2. **机内 AHRS 整流误差因果状态方程**：以有界饱和曲线建模 MEMS 加速度计非线性整流注入与恢复记忆 `ε_obs[i]`；
/// 3. **连续运动学过程方差 + 自校准 Cauchy IRLS**：平顺/手持状态过程方差自然放开（零滞后、亚毫度级透明），
///    高频震动区自动收紧至坡度级慢变，并对超出物理 AHRS 最大漂移速率的真实大幅转动（如中途取下相机手持运镜）实时放行。
fn compute_vibration_gravity_drift_corrections(
    metadata: &VideoMetadata,
    primary_len: usize,
    imu_sampling_rate: u32,
    sensor_fps: Option<f32>,
) -> Vec<Quaternion> {
    const G0_M_S2: f64 = 9.80665;
    const EFFECTIVE_MOUNT_LEVER_M: f64 = 0.05;
    const GAMMA_RECT_SCALE: f64 = 0.17;
    const AHRS_DRIFT_CEILING_RAD: f64 = 0.65;
    const EPS_NUM_RAD: f64 = 1.0e-5;
    const NEGLIGIBLE_CORR_RAD: f64 = 1.0e-4;

    if primary_len < 4 || imu_sampling_rate < 100 {
        return Vec::new();
    }
    let fps = f64::from(sensor_fps.unwrap_or(29.97).clamp(10.0, 240.0));
    let dt = 1.0 / fps;
    let rate = f64::from(imu_sampling_rate);
    let bw_norm = (1000.0 / rate.max(100.0)).sqrt();

    let mut g_raw = Vec::with_capacity(primary_len);
    let mut gamma = Vec::with_capacity(primary_len);

    for frame in &metadata.imu_frames[..primary_len] {
        let Some(att) = frame.preferred_attitude() else {
            return Vec::new();
        };
        let Some(last_q) = att.imu_to_world.last() else {
            return Vec::new();
        };
        let Some(g) = world_vertical_in_body(last_q) else {
            return Vec::new();
        };
        g_raw.push(g);

        let quats = &att.imu_to_world;
        if quats.len() >= 5 {
            let mut omegas = Vec::with_capacity(quats.len() - 1);
            for pair in quats.windows(2) {
                let (Some(qa), Some(qb)) = (normalize_quat(&pair[0]), normalize_quat(&pair[1]))
                else {
                    continue;
                };
                let mut dqx = qa.w * qb.x - qa.x * qb.w - qa.y * qb.z + qa.z * qb.y;
                let mut dqy = qa.w * qb.y + qa.x * qb.z - qa.y * qb.w - qa.z * qb.x;
                let mut dqz = qa.w * qb.z - qa.x * qb.y + qa.y * qb.x - qa.z * qb.w;
                let dqw = qa.w * qb.w + qa.x * qb.x + qa.y * qb.y + qa.z * qb.z;
                if dqw < 0.0 {
                    dqx = -dqx;
                    dqy = -dqy;
                    dqz = -dqz;
                }
                let scale = 2.0 * rate;
                omegas.push([dqx * scale, dqy * scale, dqz * scale]);
            }
            if omegas.len() >= 3 {
                let mut d2_sum = 0.0_f64;
                for win in omegas.windows(3) {
                    let ddx = win[2][0] - 2.0 * win[1][0] + win[0][0];
                    let ddy = win[2][1] - 2.0 * win[1][1] + win[0][1];
                    let ddz = win[2][2] - 2.0 * win[1][2] + win[0][2];
                    d2_sum += (ddx * ddx + ddy * ddy + ddz * ddz) / 6.0;
                }
                let omega_hf = (d2_sum / ((omegas.len() - 2) as f64)).sqrt();
                let alpha_struct = omega_hf * rate * bw_norm;
                gamma.push((EFFECTIVE_MOUNT_LEVER_M * alpha_struct) / G0_M_S2);
            } else {
                gamma.push(0.0);
            }
        } else {
            gamma.push(0.0);
        }
    }

    let steady_err = |g_load: f64| -> f64 {
        let r2 = (g_load / GAMMA_RECT_SCALE) * (g_load / GAMMA_RECT_SCALE);
        let r4 = r2 * r2;
        AHRS_DRIFT_CEILING_RAD * (r4 / (1.0 + r4))
    };

    // 若全片无任何结构高频震动能量，观测方差恒处于数值底噪，解析解恒等于 g_lp（零旋转）。
    if gamma.iter().all(|&g| steady_err(g) <= EPS_NUM_RAD) {
        return Vec::new();
    }

    // 1. 零相位双向低通（τ_hf = 0.45s）：完整保留 > 0.35 Hz 陀螺仪高频增稳层
    let alpha_lp = 1.0 - (-dt / 0.45).exp();
    let mut fwd = vec![[0.0_f64; 3]; primary_len];
    fwd[0] = g_raw[0];
    for i in 1..primary_len {
        for c in 0..3 {
            fwd[i][c] = fwd[i - 1][c] + alpha_lp * (g_raw[i][c] - fwd[i - 1][c]);
        }
    }
    let mut bwd = vec![[0.0_f64; 3]; primary_len];
    bwd[primary_len - 1] = fwd[primary_len - 1];
    for i in (0..primary_len - 1).rev() {
        for c in 0..3 {
            bwd[i][c] = bwd[i + 1][c] + alpha_lp * (fwd[i][c] - bwd[i + 1][c]);
        }
    }
    let mut g_lp = Vec::with_capacity(primary_len);
    for (i, v) in bwd.iter().enumerate() {
        g_lp.push(normalize_vec3(*v).unwrap_or(g_raw[i]));
    }

    let win_r = ((0.60 * fps).round() as usize).max(1);
    let mut g_rate = vec![0.0_f64; primary_len];
    for (i, g_cur) in g_lp.iter().enumerate().skip(1) {
        let i0 = i.saturating_sub(win_r);
        let chord_dt = ((i - i0) as f64) * dt;
        g_rate[i] = dot_vec3(*g_cur, g_lp[i0]).clamp(-1.0, 1.0).acos() / chord_dt;
    }

    // 短时零相位震动饱和度 sat_short ∈ [0, 1]
    let a_short = 1.0 - (-dt / 0.60).exp();
    let mut s_fwd = vec![0.0_f64; primary_len];
    s_fwd[0] = steady_err(gamma[0]) / AHRS_DRIFT_CEILING_RAD;
    for i in 1..primary_len {
        let inst = steady_err(gamma[i]) / AHRS_DRIFT_CEILING_RAD;
        s_fwd[i] = s_fwd[i - 1] + a_short * (inst - s_fwd[i - 1]);
    }
    let mut sat_short = vec![0.0_f64; primary_len];
    sat_short[primary_len - 1] = s_fwd[primary_len - 1];
    for i in (0..primary_len - 1).rev() {
        sat_short[i] = sat_short[i + 1] + a_short * (s_fwd[i] - sat_short[i + 1]);
    }

    // 2. 机内 AHRS 震动整流误差因果状态方程（τ_rise = 4.5s, τ_rec = 6.5s + 平顺主动转动可观性加速收敛）
    let a_rise = 1.0 - (-dt / 4.5).exp();
    let tau_rec = 6.5_f64;
    let init_w = ((0.50 * fps).round() as usize).clamp(1, primary_len);
    let mut init_slice = gamma[..init_w].to_vec();
    init_slice.sort_by(f64::total_cmp);
    let g0_med = init_slice[init_w / 2];

    let mut eps = vec![0.0_f64; primary_len];
    eps[0] = EPS_NUM_RAD.hypot(0.010 * steady_err(g0_med));
    let mut prev_cur = 0.010 * steady_err(g0_med);
    for i in 1..primary_len {
        let drive = steady_err(gamma[i]);
        let cur = if drive >= prev_cur {
            prev_cur + a_rise * (drive - prev_cur)
        } else {
            let rot_excess =
                (g_rate[i] - 14.0_f64.to_radians()).max(0.0) / 20.0_f64.to_radians();
            let calm_rot_boost =
                1.0 + 8.0 * (1.0 - 4.0 * sat_short[i]).max(0.0) * rot_excess.min(2.0);
            let a_eff = 1.0 - (-dt * calm_rot_boost / tau_rec).exp();
            prev_cur + a_eff * (drive - prev_cur)
        };
        prev_cur = cur;
        eps[i] = EPS_NUM_RAD.hypot(cur);
    }

    // 3. 连续几何插值过程方差 + 3 轮自校准 Cauchy IRLS 状态平滑
    let inv_obs_var: Vec<f64> = eps.iter().map(|&e| 1.0 / (e * e)).collect();
    let mut inv_proc_var = vec![0.0_f64; primary_len];
    let rate_calm = 25.0_f64.to_radians();
    let rate_rigid = 0.08_f64.to_radians();
    let ratio_rigid_calm = rate_rigid / rate_calm;
    for i in 1..primary_len {
        let sat_mem = (eps[i] / 0.10).min(1.0);
        let sat = sat_short[i].max(sat_mem);
        let base_rate = rate_calm * ratio_rigid_calm.powf(sat);
        let drift_speed_cap = 14.0_f64.to_radians() * sat;
        let excess_real_rate = (g_rate[i] - drift_speed_cap).max(0.0);
        let proc_rate = base_rate.hypot(excess_real_rate * 3.5);
        let sigma_proc = proc_rate * dt;
        inv_proc_var[i] = 1.0 / (sigma_proc * sigma_proc);
    }

    let min_eps = eps.iter().copied().fold(f64::INFINITY, f64::min);
    let irls_gate = (2.5 * min_eps).max(0.005);
    let gx: Vec<f64> = g_lp.iter().map(|g| g[0]).collect();
    let gy: Vec<f64> = g_lp.iter().map(|g| g[1]).collect();
    let gz: Vec<f64> = g_lp.iter().map(|g| g[2]).collect();
    let mut cur_inv_obs = inv_obs_var.clone();
    let mut g_est = g_lp.clone();

    for _ in 0..3 {
        let bx = solve_tv_tridiagonal(&gx, &cur_inv_obs, &inv_proc_var);
        let by = solve_tv_tridiagonal(&gy, &cur_inv_obs, &inv_proc_var);
        let bz = solve_tv_tridiagonal(&gz, &cur_inv_obs, &inv_proc_var);
        for (i, slot) in g_est.iter_mut().enumerate() {
            *slot = normalize_vec3([bx[i], by[i], bz[i]]).unwrap_or(g_lp[i]);
            if eps[i] > irls_gate {
                let res = dot_vec3(*slot, g_lp[i]).clamp(-1.0, 1.0).acos();
                let scale = (0.25 * eps[i]).max(0.02);
                let u = res / scale;
                cur_inv_obs[i] = inv_obs_var[i] / (1.0 + u * u);
            }
        }
    }

    let max_corr_rad = g_est
        .iter()
        .zip(&g_lp)
        .map(|(&est, &obs)| dot_vec3(est, obs).clamp(-1.0, 1.0).acos())
        .fold(0.0_f64, f64::max);
    if max_corr_rad < NEGLIGIBLE_CORR_RAD {
        return Vec::new();
    }

    g_est
        .iter()
        .zip(&g_lp)
        .map(|(&est, &obs)| minimal_rotation_quat(est, obs))
        .collect()
}

/// 片段级几何配置与时序基础数据。
#[derive(Clone, Debug)]
pub struct Oq101GeometrySources {
    /// 几何驱动安装参数。
    pub setup: Oq101GeometrySetup,
    /// 片段级切片采样输入参数。
    pub slice_inputs: SliceSamplingInputs,
    /// 全局采样事实。
    pub global_facts: EisSamplingFacts,
    /// 卷帘切片剖面。
    pub profile: RollingSliceProfile,
    /// 主相机温度时间轴。
    pub master_temperature: TemperatureTimeline,
    /// 从相机温度时间轴。
    pub slave_temperature: TemperatureTimeline,
    /// 是否运行在无 IMU / 缺 EIS 时序的静态标定回退模式（如延时摄影素材）。
    pub static_fallback: bool,
    /// 主元数据轨的有效逐帧姿态长度。
    pub primary_imu_len: usize,
    /// 刚性机位高频震动重力漂移补偿四元数表（普通/手持素材为空切片，保持原始位级精度）。
    pub gravity_drift_corrections: Vec<Quaternion>,
}

/// 校验标定与时序，并将元数据转换为 OQ101 几何驱动所需的片段级事实。
///
/// 支持 `oq101`、`oqb101`、`oq102` 及任意 Osmo 360 分辨率（8K/6K/5.7K/4K）：
/// - 网格归一化使用出厂标定自身的像素坐标系 (`calib.image_width × image_height`)，从而使
///   归一化 UV 在缩放/binning 视频流上自动对齐；
/// - 缺少 IMU 或 EIS 时序时自动回退到静态标定几何 (`requested_derolling_level = 2`)。
///
/// # Errors
///
/// 当产品 schema 不受支持、缺少出厂标定或标定参数非法时返回错误。
pub fn make_oq101_geometry_sources(
    metadata: &VideoMetadata,
    configuration: &Oq101Configuration,
) -> Result<Oq101GeometrySources> {
    require_base_metadata(metadata)?;

    let calib_raw = metadata
        .calibration
        .as_ref()
        .ok_or_else(|| missing_error("缺工厂标定"))?;

    let calibration = DualLensCalibration {
        master: to_recipe_lens(&calib_raw.master),
        slave: to_recipe_lens(&calib_raw.slave),
    };

    let cameras = eis_dual_camera_parameters(&calibration)?;
    let rolling = if metadata.product_schema == "oq102" {
        oq102_pano_rolling_options(&calibration)?
    } else {
        oq101_pano_rolling_options(&calibration)?
    };
    let fine_tuning = if metadata.product_schema == "oq102" {
        oq102_eis_fine_tuning(&calibration)?
    } else {
        oq101_eis_fine_tuning(&calibration)?
    };

    let is_53_0_0 =
        metadata.clip.product_proto_version == "53.0.0" || metadata.product_schema == "wab530";
    let static_fallback = !has_full_eis_timing(metadata);
    let imu_rate = metadata.clip.imu_sampling_rate.unwrap_or(0);
    let primary_len = primary_imu_len(metadata);
    let gravity_drift_corrections = if static_fallback || !configuration.vibration_compensation {
        Vec::new()
    } else {
        compute_vibration_gravity_drift_corrections(
            metadata,
            primary_len,
            imu_rate,
            metadata.clip.sensor_frame_rate,
        )
    };
    let direction = if static_fallback {
        EisRotation3d::default()
    } else {
        let anchor = metadata
            .imu_frames
            .first()
            .and_then(|f| f.preferred_attitude())
            .ok_or_else(|| missing_error("第 0 帧没有姿态，方向矩阵无从建立"))?;
        if anchor.imu_to_world.is_empty() {
            return Err(missing_error("第 0 帧姿态列表为空"));
        }
        if let Some(corr0) = gravity_drift_corrections.first() {
            let last_q = anchor.imu_to_world[anchor.imu_to_world.len() - 1];
            let corrected_anchor = [hamilton_mul_norm(&last_q, corr0)];
            build_eis_default_direction(&corrected_anchor, is_53_0_0)?
        } else {
            build_eis_default_direction(&anchor.imu_to_world, is_53_0_0)?
        }
    };

    let profile = pano_rolling_slice_profile(0, 0);

    // 标定内参 (fx/fy/cx/cy) 定义在出厂标定的像素坐标系中；使用标定宽高归一化 UV，
    // 使 4K (1920)/6K (3000)/5.7K (2880) 等缩放模式与 8K (3840) 一样精确投影。
    let mesh_sensor_w = if calib_raw.master.image_width >= 2 {
        usize::from(calib_raw.master.image_width)
    } else {
        configuration.input_width
    };
    let mesh_sensor_h = if calib_raw.master.image_height >= 2 {
        usize::from(calib_raw.master.image_height)
    } else {
        configuration.input_height
    };

    let camera_lens_type = resolve_camera_lens_type(calib_raw);
    let pano_lens_type = metadata.effective_pano_lens_type();
    let setup = Oq101GeometrySetup {
        mesh_options: EisCpuMeshOptions {
            grid_width: configuration.mesh_width,
            grid_height: configuration.mesh_height,
            sensor_width: mesh_sensor_w,
            sensor_height: mesh_sensor_h,
            camera_lens_type,
            pano_lens_type,
        },
        master: cameras.master,
        slave: cameras.slave,
        rolling_rotations: rolling,
        rolling_indices: EisPanoRollingIndexOptions::default(),
        fine_tuning,
        direction,
        temperature_compensation_enabled: calib_raw.master.temperature_compensation_enabled
            && calib_raw.slave.temperature_compensation_enabled,
        requested_derolling_level: if static_fallback { 2 } else { 0 },
        video_mode: 0,
    };

    let itd = metadata.eis_itd_value.unwrap_or(0);
    let lro = metadata.clip.lro_value.unwrap_or(0);
    let sensor_h = metadata
        .clip
        .sensor_height
        .filter(|&h| h >= 2)
        .unwrap_or(configuration.input_height as u32);

    let slice_inputs = SliceSamplingInputs {
        imu_sampling_rate: imu_rate,
        itd_value: itd,
        lro_value: lro,
        sensor_height: sensor_h,
        sensor_frame_rate: metadata.clip.sensor_frame_rate,
        special_product: is_53_0_0,
        vsync_position: 0,
        exposure_numerator: 0,
        exposure_denominator: 1,
    };

    let global_facts = EisSamplingFacts {
        imu_sampling_rate: imu_rate,
        itd_value: itd,
        lro_value: lro,
        sensor_height: sensor_h,
        vsync_position: 0,
        exposure_numerator: 0,
        exposure_denominator: 1,
    };

    let slave_timeline =
        TemperatureTimeline::build(&metadata.exposure_frames, &metadata.temperature_frames, 0)?;
    let master_timeline =
        TemperatureTimeline::build(&metadata.exposure_frames, &metadata.temperature_frames, 1)?;

    Ok(Oq101GeometrySources {
        setup,
        slice_inputs,
        global_facts,
        profile,
        master_temperature: master_timeline,
        slave_temperature: slave_timeline,
        static_fallback,
        primary_imu_len: primary_len,
        gravity_drift_corrections,
    })
}

/// 采样并生成特定帧的姿态集合。
///
/// 静态回退模式下返回单位四元数姿态；当视频尾帧略多于 IMU 帧时自动钳制到末帧 IMU，
/// 缺失曝光或超界 vsync 相位回退到安全默认值，保证整片导出不因尾部单帧元数据缺失而中断。
///
/// # Errors
///
/// 当非回退模式下该帧姿态列表为空或姿态数据损坏时返回错误。
pub fn make_oq101_frame_attitudes(
    metadata: &VideoMetadata,
    sources: &Oq101GeometrySources,
    frame_index: usize,
) -> Result<Oq101FrameAttitudes> {
    let index = frame_index as i64;
    let master_temp = EisSensorTemperature {
        valid: sources.master_temperature.valid(),
        value: sources.master_temperature.at_index(index),
    };
    let slave_temp = EisSensorTemperature {
        valid: sources.slave_temperature.valid(),
        value: sources.slave_temperature.at_index(index),
    };

    let avail_len = sources
        .primary_imu_len
        .min(metadata.imu_frames.len())
        .max(usize::from(!metadata.imu_frames.is_empty()));
    if sources.static_fallback || avail_len == 0 {
        let identity = Quaternion::new(0.0, 0.0, 0.0, 1.0);
        return Ok(Oq101FrameAttitudes {
            frame_index: frame_index as i32,
            slice_attitudes: vec![identity; sources.setup.rolling_indices.slice_count],
            global_attitude: identity,
            master_temperature: master_temp,
            slave_temperature: slave_temp,
            direction_lock_last_frame_index: 0,
        });
    }

    let effective_idx = frame_index.min(avail_len - 1);
    let frame = &metadata.imu_frames[effective_idx];
    let current = frame.preferred_attitude().ok_or_else(|| {
        missing_error("这一帧没有姿态").with("frame_index", effective_idx.to_string())
    })?;

    if current.imu_to_world.is_empty() {
        return Err(
            missing_error("这一帧姿态列表为空").with("frame_index", effective_idx.to_string())
        );
    }
    let (exp_num, exp_den) = if frame.exposure_time.len() >= 2
        && frame.exposure_time[0] >= 0
        && frame.exposure_time[1] > 0
    {
        (frame.exposure_time[0], frame.exposure_time[1])
    } else {
        (0, 1)
    };

    let previous_frame = neighbour(metadata, avail_len, effective_idx, -1);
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

    let empty_next = Vec::new();
    let next = if sources.profile.include_next_attitudes {
        if let Some(mn) = &frame.multi_next {
            &mn.imu_to_world
        } else {
            &empty_next
        }
    } else {
        &empty_next
    };

    let buffers = AttitudeBuffers {
        previous,
        current: &current.imu_to_world,
        next,
    };
    let combined = combine_attitude_buffers(&buffers, sources.slice_inputs.imu_sampling_rate)?;

    let mut slice_inputs = sources.slice_inputs;
    slice_inputs.vsync_position = frame.vsync_position.unwrap_or(0).min(7);
    slice_inputs.exposure_numerator = i64::from(exp_num);
    slice_inputs.exposure_denominator = i64::from(exp_den);

    let slices = sample_slice_attitudes(&slice_inputs, &sources.profile.timing, &combined)?;

    let mut global_facts = sources.global_facts;
    global_facts.vsync_position = slice_inputs.vsync_position;
    global_facts.exposure_numerator = exp_num;
    global_facts.exposure_denominator = exp_den;

    let raw_global = sample_oq101_eis_attitude(&global_facts, &current.imu_to_world, previous)?;
    let global = if let Some(corr) = sources.gravity_drift_corrections.get(effective_idx) {
        hamilton_mul_norm(&raw_global, corr)
    } else {
        raw_global
    };

    Ok(Oq101FrameAttitudes {
        frame_index: frame_index as i32,
        slice_attitudes: slices,
        global_attitude: global,
        master_temperature: master_temp,
        slave_temperature: slave_temp,
        direction_lock_last_frame_index: 0,
    })
}

/// 基于视频元数据的姿态提供源。
pub struct Oq101MetadataAttitudes {
    metadata: VideoMetadata,
    sources: Oq101GeometrySources,
}

impl Oq101MetadataAttitudes {
    /// 构造姿态提供源。
    #[must_use]
    pub fn new(metadata: VideoMetadata, sources: Oq101GeometrySources) -> Self {
        Self { metadata, sources }
    }
}

impl Oq101AttitudeSource for Oq101MetadataAttitudes {
    fn attitudes_for(&mut self, sequence: u64) -> Result<Oq101FrameAttitudes> {
        make_oq101_frame_attitudes(&self.metadata, &self.sources, sequence as usize)
    }
}

/// 轻量预计算整条片段（或前 `frame_limit` 帧）的全局旋转矩阵序列，不计算 rolling 网格。
///
/// `DirectReframe` 的 [`FrustumVisibilityPlanner`](pano_contracts::FrustumVisibilityPlanner)
/// 在导出启动前仅需每帧 `GlobalRotation3` 即可在毫秒级完成整条时间轴的视锥可见性分析与
/// GOP 解码跳过规划，无需提前生成每帧的 `240×120` 网格。
///
/// # Errors
///
/// 某帧缺少姿态或 `studio_view` 含非有限值时返回错误。
pub fn precompute_oq101_global_rotations(
    metadata: &VideoMetadata,
    sources: &Oq101GeometrySources,
    frame_limit: usize,
    user_rotation: &GlobalRotation3,
) -> Result<Vec<GlobalRotation3>> {
    let avail_len = sources
        .primary_imu_len
        .min(metadata.imu_frames.len())
        .max(usize::from(!metadata.imu_frames.is_empty()));
    if sources.static_fallback || avail_len == 0 {
        return Ok(vec![*user_rotation; frame_limit]);
    }
    let total = if frame_limit == 0 {
        avail_len
    } else {
        frame_limit
    };
    let mut rotations = Vec::with_capacity(total);
    for frame_index in 0..total {
        let effective_idx = frame_index.min(avail_len - 1);
        let frame = &metadata.imu_frames[effective_idx];
        let current = frame.preferred_attitude().ok_or_else(|| {
            missing_error("这一帧没有姿态").with("frame_index", effective_idx.to_string())
        })?;
        if current.imu_to_world.is_empty() {
            return Err(
                missing_error("这一帧姿态列表为空").with("frame_index", effective_idx.to_string())
            );
        }
        let (exp_num, exp_den) = if frame.exposure_time.len() >= 2
            && frame.exposure_time[0] >= 0
            && frame.exposure_time[1] > 0
        {
            (frame.exposure_time[0], frame.exposure_time[1])
        } else {
            (0, 1)
        };
        let previous_frame = neighbour(metadata, avail_len, effective_idx, -1);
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
        global_facts.exposure_numerator = exp_num;
        global_facts.exposure_denominator = exp_den;

        let raw_global =
            sample_oq101_eis_attitude(&global_facts, &current.imu_to_world, previous)?;
        let global_attitude = if let Some(corr) = sources.gravity_drift_corrections.get(effective_idx)
        {
            hamilton_mul_norm(&raw_global, corr)
        } else {
            raw_global
        };
        let eis =
            compose_eis_and_horizontal_rotation(&global_attitude, &sources.setup.fine_tuning)?;
        let studio_view = compose_studio_view_matrix(&sources.setup.direction, &eis);
        if !studio_view.row_major.iter().all(|v| v.is_finite()) {
            return Err(missing_error("预计算 Studio 视图矩阵含非有限值")
                .with("frame_index", effective_idx.to_string()));
        }
        let rotation = osmo360_global_rotation(&studio_view, user_rotation)?;
        rotations.push(rotation);
    }
    Ok(rotations)
}

/// 将视频元数据驱动挂接到 OQ101 绑定资源中。
///
/// # Errors
///
/// 当时序校验失败、几何驱动初始化失败或无法向指定设备上传时返回错误。
pub fn attach_oq101_geometry(
    machine: &Machine,
    device: BackendDeviceId,
    metadata: &VideoMetadata,
    configuration: &Oq101Configuration,
    resources: &mut Oq101BindingResources,
) -> Result<()> {
    let sources = make_oq101_geometry_sources(metadata, configuration)?;
    let driver = Oq101GeometryDriver::create(sources.setup.clone())?;
    let uploader = machine.uploader_for(device)?;

    resources.geometry = Some(Arc::new(Mutex::new(driver)));
    resources.attitudes = Some(Arc::new(Mutex::new(Oq101MetadataAttitudes::new(
        metadata.clone(),
        sources,
    ))));
    resources.geometry_uploader = Some(Arc::new(uploader));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use pano_camera_dji::{ClipMetadata, ImuFrame, PanoramaCalibration};

    fn synthetic_lens(width: u16, height: u16, yaw: f64) -> FactoryLensCalibration {
        FactoryLensCalibration {
            fx: f64::from(width) * 0.3,
            fy: f64::from(height) * 0.3,
            cx: f64::from(width) * 0.5,
            cy: f64::from(height) * 0.5,
            xi: 0.0,
            radial: [0.0; 10],
            radial_count: 8,
            tangential: [0.0; 2],
            tangential_count: 2,
            yaw,
            pitch: 0.0,
            roll: 0.0,
            image_width: width,
            image_height: height,
            camera_extrinsic: Quaternion::new(0.0, 0.0, 0.0, 1.0),
            camera_imu_extrinsic: Quaternion::new(0.0, 0.0, 0.0, 1.0),
            camera_imu_calibration_enabled: false,
            calibration_temperature: 25,
            temperature_compensation_k: 0.0,
            temperature_compensation_enabled: false,
            ..FactoryLensCalibration::default()
        }
    }

    fn synthetic_metadata(schema: &str, with_imu: bool) -> VideoMetadata {
        let mut meta = VideoMetadata {
            product_schema: schema.to_owned(),
            clip: ClipMetadata {
                product_name: "Osmo 360".to_owned(),
                sensor_width: Some(3840),
                sensor_height: Some(3840),
                imu_sampling_rate: with_imu.then_some(1000),
                lro_value: with_imu.then_some(4321),
                ..ClipMetadata::default()
            },
            eis_itd_value: with_imu.then_some(275),
            calibration: Some(PanoramaCalibration {
                master: synthetic_lens(3840, 3840, 0.0),
                slave: synthetic_lens(3840, 3840, 180.0),
                ..PanoramaCalibration::default()
            }),
            ..VideoMetadata::default()
        };
        if with_imu {
            let attitude = TimedAttitude {
                timestamp: 0,
                vsync: 0,
                offset: 0.0,
                imu_to_world: vec![Quaternion::new(0.0, 0.0, 0.0, 1.0); 35],
            };
            meta.imu_frames.push(ImuFrame {
                attitude_after_fusion: Some(attitude),
                // 故意省略 exposure_time 以验证缺失曝光回退。
                exposure_time: Vec::new(),
                vsync_position: Some(9),
                ..ImuFrame::default()
            });
        }
        meta
    }

    #[test]
    fn calibration_decouples_from_binned_video_and_supports_oqb101_and_timelapse() -> Result<()> {
        let cfg_4k = Oq101Configuration {
            input_width: 1920,
            input_height: 1920,
            mesh_width: 16,
            mesh_height: 8,
            ..Oq101Configuration::default()
        };

        // 1. 无 IMU 延时摄影素材回退到静态标定几何
        let timelapse = synthetic_metadata("oqb101", false);
        assert!(!has_full_eis_timing(&timelapse));
        let sources = make_oq101_geometry_sources(&timelapse, &cfg_4k)?;
        assert!(sources.static_fallback);
        assert_eq!(sources.setup.requested_derolling_level, 2);
        // 网格归一化保留出厂标定的 3840×3840 像素坐标系，而不是编码视频的 1920×1920。
        assert_eq!(sources.setup.mesh_options.sensor_width, 3840);
        assert_eq!(sources.setup.mesh_options.sensor_height, 3840);

        let att = make_oq101_frame_attitudes(&timelapse, &sources, 5)?;
        assert_eq!(att.frame_index, 5);
        assert_eq!(att.slice_attitudes.len(), sources.setup.rolling_indices.slice_count);

        let rots = precompute_oq101_global_rotations(
            &timelapse,
            &sources,
            10,
            &GlobalRotation3::default(),
        )?;
        assert_eq!(rots.len(), 10);

        // 2. 正常 IMU 素材尾部越界钳制 + 缺失曝光回退 + vsync 钳制
        let short_imu = synthetic_metadata("oq101", true);
        assert!(has_full_eis_timing(&short_imu));
        let sources_imu = make_oq101_geometry_sources(&short_imu, &cfg_4k)?;
        assert!(!sources_imu.static_fallback);
        let tail_att = make_oq101_frame_attitudes(&short_imu, &sources_imu, 3)?;
        assert_eq!(tail_att.frame_index, 3);
        let tail_rots = precompute_oq101_global_rotations(
            &short_imu,
            &sources_imu,
            4,
            &GlobalRotation3::default(),
        )?;
        assert_eq!(tail_rots.len(), 4);

        // 3. UnifiedCentral5 (lens_model = 5, 仅 4 项径向系数且 xi != 0) 正确路由至 UnifiedCentral5
        let mut uc5 = synthetic_metadata("oq101", false);
        if let Some(cal) = uc5.calibration.as_mut() {
            cal.lens_model = 5.0;
            cal.master.xi = 1.65;
            cal.master.radial_count = 4;
            cal.slave.xi = 1.65;
            cal.slave.radial_count = 4;
        }
        let sources_uc5 = make_oq101_geometry_sources(&uc5, &cfg_4k)?;
        assert_eq!(
            sources_uc5.setup.mesh_options.camera_lens_type,
            EisCameraLensType::UnifiedCentral5
        );
        let _driver = Oq101GeometryDriver::create(sources_uc5.setup)?;

        // 4. 固件缺失配件专属槽位时自动启用 pano_lens_type (1/2/3) 射线折射表；若存在专属槽位则保持 0
        let mut guard_fallback = synthetic_metadata("oq101", false);
        let mut set = pano_camera_dji::PanoramaCalibrationSet::default();
        if let Some(cal) = guard_fallback.calibration.clone() {
            set.insert(pano_camera_dji::CalibrationSlot::NativeRefine, cal);
        }
        guard_fallback.calibration_set = Some(set);
        let _ = guard_fallback.select_calibration_slot(pano_camera_dji::CalibrationSlot::LensGuards);
        let sources_guard = make_oq101_geometry_sources(&guard_fallback, &cfg_4k)?;
        assert_eq!(sources_guard.setup.mesh_options.pano_lens_type, 1);

        let _ = guard_fallback
            .select_calibration_slot(pano_camera_dji::CalibrationSlot::WaterProofUnderWater);
        let sources_uw = make_oq101_geometry_sources(&guard_fallback, &cfg_4k)?;
        assert_eq!(sources_uw.setup.mesh_options.pano_lens_type, 3);
        let _driver_uw = Oq101GeometryDriver::create(sources_uw.setup)?;
        Ok(())
    }

    fn axis_angle_quat(ax: f64, ay: f64, az: f64, angle_rad: f64) -> Quaternion {
        let half = 0.5 * angle_rad;
        let (s, c) = half.sin_cos();
        Quaternion::new(ax * s, ay * s, az * s, c)
    }

    #[test]
    fn continuous_rts_gravity_estimator_handles_bursts_mixed_pickup_and_whip_pans() -> Result<()> {
        let cfg = Oq101Configuration {
            input_width: 3840,
            input_height: 3840,
            mesh_width: 16,
            mesh_height: 8,
            vibration_compensation: true,
            ..Oq101Configuration::default()
        };
        let q_mount = axis_angle_quat(1.0, 0.0, 0.0, 76.0_f64.to_radians());

        // 1. 短时颠簸石板路突发（全片 85% 平顺，仅中间 15% 高频颠簸产生 20° 漂移：无 p75 分位点硬门限也能精准修复）
        let mut burst_clip = synthetic_metadata("oq101", false);
        burst_clip.clip.imu_sampling_rate = Some(1000);
        burst_clip.clip.lro_value = Some(4321);
        burst_clip.clip.sensor_frame_rate = Some(30.0);
        burst_clip.eis_itd_value = Some(275);
        let n_burst = 1200usize;
        let mut drift = 0.0_f64;
        for f in 0..n_burst {
            let t = (f as f64) / 30.0;
            let cobble = (16.0..=22.0).contains(&t);
            let target_drift = if cobble { 20.0 } else { 0.0 };
            let tau = if cobble { 3.5 } else { 7.0 };
            drift += (1.0 / (30.0 * tau)) * (target_drift - drift);
            let q_drift = axis_angle_quat(1.0, 0.0, 0.0, -drift.to_radians());
            let buzz_rad = if cobble { 0.00012 } else { 0.000_000_6 };
            let mut samples = Vec::with_capacity(33);
            for k in 0..33usize {
                let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
                let q_buzz = axis_angle_quat(0.6, 0.8, 0.0, sign * buzz_rad);
                samples.push(hamilton_mul_norm(&q_drift, &hamilton_mul_norm(&q_mount, &q_buzz)));
            }
            burst_clip.imu_frames.push(ImuFrame {
                attitude_after_fusion: Some(TimedAttitude {
                    timestamp: (f as u32) * 33_333,
                    vsync: f as u32,
                    offset: 0.0,
                    imu_to_world: samples,
                }),
                exposure_time: vec![1, 1000],
                vsync_position: Some(0),
                ..ImuFrame::default()
            });
        }
        let studio_sources = make_oq101_geometry_sources(
            &burst_clip,
            &Oq101Configuration {
                vibration_compensation: false,
                ..cfg
            },
        )?;
        assert!(studio_sources.gravity_drift_corrections.is_empty());
        let burst_sources = make_oq101_geometry_sources(&burst_clip, &cfg)?;
        let burst_rots = precompute_oq101_global_rotations(
            &burst_clip,
            &burst_sources,
            n_burst,
            &GlobalRotation3::default(),
        )?;
        let up0 = normalize_vec3([
            f64::from(burst_rots[0].values[1]),
            f64::from(burst_rots[0].values[4]),
            f64::from(burst_rots[0].values[7]),
        ])
        .unwrap();
        let up_peak = normalize_vec3([
            f64::from(burst_rots[640].values[1]),
            f64::from(burst_rots[640].values[4]),
            f64::from(burst_rots[640].values[7]),
        ])
        .unwrap();
        let burst_err_deg = dot_vec3(up0, up_peak).clamp(-1.0, 1.0).acos().to_degrees();
        assert!(
            burst_err_deg < 1.5,
            "short cobblestone burst residual should be < 1.5 deg, got {burst_err_deg:.3} deg"
        );

        // 2. 混合工况（前 25s 颠簸骑行产生 24° 漂移 + 后段停车取下相机大幅手持俯仰 80°：无 32° 散布角硬门限也能兼顾）
        let mut mixed = synthetic_metadata("oq101", false);
        mixed.clip.imu_sampling_rate = Some(1000);
        mixed.clip.lro_value = Some(4321);
        mixed.clip.sensor_frame_rate = Some(30.0);
        mixed.eis_itd_value = Some(275);
        let n_mixed = 1200usize;
        let mut drift_m = 0.0_f64;
        for f in 0..n_mixed {
            let t = (f as f64) / 30.0;
            let (true_pitch, cobble) = if t < 25.0 {
                (76.0, t >= 1.5)
            } else {
                let u = ((t - 26.0) / 2.5).clamp(0.0, 1.0);
                (76.0 - 80.0 * u * u * (3.0 - 2.0 * u), false)
            };
            let target_drift = if cobble { 24.0 } else { 0.0 };
            let tau = if cobble { 4.5 } else { 5.0 };
            drift_m += (1.0 / (30.0 * tau)) * (target_drift - drift_m);
            let q_pose = axis_angle_quat(1.0, 0.0, 0.0, (true_pitch - drift_m).to_radians());
            let buzz_rad = if cobble { 0.00012 } else { 0.000_000_6 };
            let mut samples = Vec::with_capacity(33);
            for k in 0..33usize {
                let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
                let q_buzz = axis_angle_quat(0.6, 0.8, 0.0, sign * buzz_rad);
                samples.push(hamilton_mul_norm(&q_pose, &q_buzz));
            }
            mixed.imu_frames.push(ImuFrame {
                attitude_after_fusion: Some(TimedAttitude {
                    timestamp: (f as u32) * 33_333,
                    vsync: f as u32,
                    offset: 0.0,
                    imu_to_world: samples,
                }),
                exposure_time: vec![1, 1000],
                vsync_position: Some(0),
                ..ImuFrame::default()
            });
        }
        let mixed_sources = make_oq101_geometry_sources(&mixed, &cfg)?;
        let mixed_rots = precompute_oq101_global_rotations(
            &mixed,
            &mixed_sources,
            n_mixed,
            &GlobalRotation3::default(),
        )?;
        let up_m0 = normalize_vec3([
            f64::from(mixed_rots[0].values[1]),
            f64::from(mixed_rots[0].values[4]),
            f64::from(mixed_rots[0].values[7]),
        ])
        .unwrap();
        let up_ride = normalize_vec3([
            f64::from(mixed_rots[600].values[1]),
            f64::from(mixed_rots[600].values[4]),
            f64::from(mixed_rots[600].values[7]),
        ])
        .unwrap();
        let ride_err_deg = dot_vec3(up_m0, up_ride).clamp(-1.0, 1.0).acos().to_degrees();
        assert!(
            ride_err_deg < 1.5,
            "mixed clip riding section residual should be < 1.5 deg, got {ride_err_deg:.3} deg"
        );
        // 尾段已取下相机完成 80° 真实俯仰，校正量趋近单位旋转（跟手不锁死）
        let tail_corr = mixed_sources.gravity_drift_corrections[n_mixed - 1];
        let tail_corr_deg = 2.0 * tail_corr.w.abs().clamp(0.0, 1.0).acos().to_degrees();
        assert!(
            tail_corr_deg < 2.0,
            "handheld pickup tail should track real pose freely (< 2.0 deg), got {tail_corr_deg:.3} deg"
        );

        // 3. 剧烈手持甩镜（400°/s 连续大幅三维摆动）：二阶结构差分完全免疫，返回空表零扰动
        let mut whip = synthetic_metadata("oq101", false);
        whip.clip.imu_sampling_rate = Some(1000);
        whip.clip.lro_value = Some(4321);
        whip.clip.sensor_frame_rate = Some(30.0);
        whip.eis_itd_value = Some(275);
        for f in 0..180usize {
            let mut samples = Vec::with_capacity(33);
            for k in 0..33usize {
                let tk = (f as f64) / 30.0 + (k as f64) * 0.001;
                let yaw = (70.0 * (2.0 * std::f64::consts::PI * 1.8 * tk).cos()).to_radians();
                let pitch = (45.0 * (2.0 * std::f64::consts::PI * 1.2 * tk).sin()).to_radians();
                samples.push(hamilton_mul_norm(
                    &axis_angle_quat(0.0, 0.0, 1.0, yaw),
                    &axis_angle_quat(1.0, 0.0, 0.0, pitch),
                ));
            }
            whip.imu_frames.push(ImuFrame {
                attitude_after_fusion: Some(TimedAttitude {
                    timestamp: (f as u32) * 33_333,
                    vsync: f as u32,
                    offset: 0.0,
                    imu_to_world: samples,
                }),
                exposure_time: vec![1, 1000],
                vsync_position: Some(0),
                ..ImuFrame::default()
            });
        }
        let whip_sources = make_oq101_geometry_sources(&whip, &cfg)?;
        assert!(whip_sources.gravity_drift_corrections.is_empty());
        Ok(())
    }
}
