// SPDX-License-Identifier: LicenseRef-Proprietary

//! studio1211 配方的投影与反投影。
//!
//! 三个函数分别对应三个坐标空间之间的转换：
//!
//! ```text
//! 相机射线      → 原始鱼眼像素   project_f_theta
//! 校正鱼眼像素  → 单位相机射线   back_project_equidistant
//! 等距柱状像素  → 单位射线       equirectangular_ray
//! ```
//!
//! 像素坐标使用像素中心约定：像素 (0,0) 的中心位于 (0.5, 0.5)。差半个像素在 7680 宽的
//! 全景上就是接缝对不齐。
//!
//! C++ 源文件没有关闭浮点收缩，本模块允许最低有效位级别的差异；运算顺序仍与 C++ 一致。

use core::f64::consts::PI;

use pano_core::math::{Vector2, Vector3};
use pano_core::{Error, ErrorCode, Result, domain};

/// 参考实现只消费前五项径向系数，尽管标定记录能装十项。
const USED_RADIAL_COEFFICIENTS: usize = 5;

fn invalid_argument(what: &str) -> Error {
    Error::new(domain::CONTRACTS, ErrorCode::InvalidArgument, what)
}

/// f-theta 多项式标定。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FThetaCalibration {
    /// 焦距 x。
    pub focal_length_x: f64,
    /// 焦距 y。
    pub focal_length_y: f64,
    /// 主点 x。
    pub principal_point_x: f64,
    /// 主点 y。
    pub principal_point_y: f64,
    /// 径向系数。
    ///
    /// 标定记录可容纳十项，但本投影**只使用前五项**——这是参考实现的行为，不是可以
    /// 顺手放宽的限制：多算一项会改变几何。
    pub radial: Vec<f64>,
    /// 切向系数（只用前两项）。
    pub tangential: Vec<f64>,
}

/// 相机射线 → 原始鱼眼像素。`scale` 用于在降采样的图像上投影（C++ 默认值 `1.0`）。
///
/// # Errors
///
/// 焦距或缩放不是有限正数、射线含非有限分量，或沿光轴的射线指向后半球时返回
/// [`ErrorCode::InvalidArgument`]。
#[expect(
    clippy::neg_cmp_op_on_partial_ord,
    reason = "NaN 必须落进拒绝分支，与 C++ 的 !(x > y) 一致"
)]
pub fn project_f_theta(
    calibration: &FThetaCalibration,
    camera_ray: Vector3,
    scale: f64,
) -> Result<Vector2> {
    if !(calibration.focal_length_x > 0.0)
        || !(calibration.focal_length_y > 0.0)
        || !(scale > 0.0)
        || !calibration.focal_length_x.is_finite()
        || !calibration.focal_length_y.is_finite()
        || !scale.is_finite()
    {
        return Err(invalid_argument("f-theta 焦距与缩放必须为有限正数"));
    }
    if !camera_ray.x.is_finite() || !camera_ray.y.is_finite() || !camera_ray.z.is_finite() {
        return Err(invalid_argument("相机射线含非有限分量"));
    }

    let radial_ray = camera_ray.x.hypot(camera_ray.y);
    if !(radial_ray > 1.0e-15) {
        // 射线与光轴重合：投影落在主点。此时必须指向前半球，否则"正后方"会被当成
        // "正前方"投到同一个像素上。
        if camera_ray.z <= 0.0 {
            return Err(invalid_argument("光轴方向的射线必须指向前半球"));
        }
        return Ok(Vector2 {
            x: calibration.principal_point_x / scale,
            y: calibration.principal_point_y / scale,
        });
    }

    let theta = radial_ray.atan2(camera_ray.z);
    let theta_squared = theta * theta;
    // theta 的三次方。
    let mut theta_power = theta * theta_squared;
    let mut rho = theta;
    for &coefficient in calibration.radial.iter().take(USED_RADIAL_COEFFICIENTS) {
        rho += coefficient * theta_power;
        theta_power *= theta_squared;
    }

    let mx = rho * camera_ray.x / radial_ray;
    let my = rho * camera_ray.y / radial_ray;
    let rho_squared = rho * rho;
    let p0 = calibration.tangential.first().copied().unwrap_or(0.0);
    let p1 = calibration.tangential.get(1).copied().unwrap_or(0.0);
    let xd = mx + 2.0 * p0 * mx * my + p1 * (rho_squared + 2.0 * mx * mx);
    let yd = my + p0 * (rho_squared + 2.0 * my * my) + 2.0 * p1 * mx * my;

    Ok(Vector2 {
        x: (calibration.focal_length_x * xd + calibration.principal_point_x) / scale,
        y: (calibration.focal_length_y * yd + calibration.principal_point_y) / scale,
    })
}

/// 校正后的等距鱼眼相机。
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EquidistantRectifiedCamera {
    /// 焦距。
    pub focal: f64,
    /// 主点 x。
    pub principal_point_x: f64,
    /// 主点 y。
    pub principal_point_y: f64,
}

/// 校正后的等距鱼眼像素 → 单位相机射线。
///
/// # Errors
///
/// 焦距不是有限正数或像素含非有限分量时返回 [`ErrorCode::InvalidArgument`]。
#[expect(
    clippy::neg_cmp_op_on_partial_ord,
    reason = "NaN 必须落进拒绝分支，与 C++ 的 !(x > y) 一致"
)]
pub fn back_project_equidistant(
    camera: &EquidistantRectifiedCamera,
    pixel: Vector2,
) -> Result<Vector3> {
    if !(camera.focal > 0.0)
        || !camera.focal.is_finite()
        || !pixel.x.is_finite()
        || !pixel.y.is_finite()
    {
        return Err(invalid_argument("校正焦距必须为正，且输入必须有限"));
    }

    let dx = pixel.x - camera.principal_point_x;
    let dy = pixel.y - camera.principal_point_y;
    let radius = dx.hypot(dy);
    if !(radius > 1.0e-9) {
        return Ok(Vector3::new(0.0, 0.0, 1.0));
    }

    let theta = radius / camera.focal;
    let sine = theta.sin();
    Ok(Vector3::new(
        sine * dx / radius,
        sine * dy / radius,
        theta.cos(),
    ))
}

/// 等距柱状像素中心 → 单位射线。
///
/// 经度范围 `[-π, π)`；纬度自顶部 `-π/2` 增加到底部 `+π/2`。
///
/// # Errors
///
/// 尺寸为零或坐标超出图像范围时返回 [`ErrorCode::OutOfBounds`]，上下文带 `x`、`y`、
/// `size`。
pub fn equirectangular_ray(x: u32, y: u32, width: u32, height: u32) -> Result<Vector3> {
    if width == 0 || height == 0 || x >= width || y >= height {
        return Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::OutOfBounds,
            "等距柱状坐标超出图像范围",
        )
        .with("x", x)
        .with("y", y)
        .with("size", format!("{width}x{height}")));
    }

    // 像素中心约定：+0.5。
    let longitude = (f64::from(x) + 0.5) / f64::from(width) * (2.0 * PI) - PI;
    let latitude = -PI * 0.5 + (f64::from(y) + 0.5) / f64::from(height) * PI;
    let latitude_cosine = latitude.cos();
    Ok(Vector3::new(
        latitude_cosine * longitude.sin(),
        latitude.sin(),
        latitude_cosine * longitude.cos(),
    ))
}
