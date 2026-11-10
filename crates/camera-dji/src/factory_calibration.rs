// SPDX-License-Identifier: LicenseRef-Proprietary

//! djmd 里内置的出厂标定（`PanoDewarpParams`）。
//!
//! 这是每台设备**自己的**镜头参数，写在流里随片段走。它决定去畸变与两路的相对
//! 姿态；读错一项，成片上是接缝处对不齐或整幅畸变。
//!
//! 两处兼容性不是可以简化掉的历史包袱，而是真实素材的现状：
//!
//! - 径向系数分两段：k1..k4 在字段 5..8，k5..k9 在 15..19。中间项可以缺省为零，
//!   但计数必须覆盖**最后一个实际出现的**项——按"连续非零"截断会丢掉高阶项。
//! - 相机外参有新旧两种写法：旧的 packed wxyz 数组（字段 21）与新的嵌套 message
//!   （字段 28）。新的优先。两者的分量顺序都是 wxyz，而本 SDK 对外统一 xyzw。

use pano_core::math::Quaternion;
use pano_core::wire::{
    Field, WireType, decode_fields, first_field, packed_f32, present_f32, proto3_f32,
};
use pano_core::{Error, ErrorCode, Result, domain};

use crate::fields;
use crate::quaternion::normalized_dji_compatible;

fn malformed(message: impl Into<String>) -> Error {
    Error::new(domain::CONTRACTS, ErrorCode::InvalidFormat, message)
}

/// 一路镜头的出厂标定。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FactoryLensCalibration {
    /// x 方向焦距。
    pub fx: f64,
    /// y 方向焦距。
    pub fy: f64,
    /// 主点 x。
    pub cx: f64,
    /// 主点 y。
    pub cy: f64,
    /// 统一球面模型的镜面偏移。只有 f-theta 多项式模型用得上。
    pub xi: f64,
    /// 径向系数，前 `radial_count` 项有效。
    pub radial: [f64; 10],
    /// 径向系数个数：覆盖最后一个实际出现的项。
    pub radial_count: u8,
    /// 切向系数，前 `tangential_count` 项有效。
    pub tangential: [f64; 2],
    /// 切向系数个数。
    pub tangential_count: u8,
    /// 标定图像宽。
    pub image_width: u16,
    /// 标定图像高。
    pub image_height: u16,
    /// 偏航。
    pub yaw: f64,
    /// 俯仰。
    pub pitch: f64,
    /// 横滚。
    pub roll: f64,
    /// 相机外参。
    pub camera_extrinsic: Quaternion,
    /// 相机相对 IMU 的外参。
    pub camera_imu_extrinsic: Quaternion,
    /// 遮挡轮廓采样点 x（旧代码按结构体偏移叫 `coefficients_168`）。
    pub occlusion_x: [f64; 14],
    /// 遮挡轮廓采样点 y（旧代码按结构体偏移叫 `coefficients_1d8`）。
    pub occlusion_y: [f64; 14],
    /// 是否启用相机-IMU 标定。
    pub camera_imu_calibration_enabled: bool,
    /// 是否启用温度补偿。
    pub temperature_compensation_enabled: bool,
    /// 温度补偿系数。
    pub temperature_compensation_k: f64,
    /// 标定时的机身温度，摄氏度。超出 i16 时保持 0 而不是截断——一个被截断的温度
    /// 比没有温度更糟，它看起来是有效值。
    pub calibration_temperature: i16,
}

/// 两路的出厂标定。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PanoramaCalibration {
    /// master 路。
    pub master: FactoryLensCalibration,
    /// slave 路。
    pub slave: FactoryLensCalibration,
    /// 镜头模型编号，从 master 的字段 24 读出。
    pub lens_model: f32,
}

/// k1..k4 在 5..8，k5..k9 在 15..19。这个断档是 schema 演进留下的，不是笔误。
const RADIAL_FIELDS: [u32; 9] = [5, 6, 7, 8, 15, 16, 17, 18, 19];

/// 显式 presence：字段不存在就是不存在。
fn read_present_float(fields: &[Field<'_>], number: u32) -> Option<f64> {
    present_f32(fields, number).map(f64::from)
}

/// proto3 隐式 presence：字段不存在读成 0。
fn read_implicit_float(fields: &[Field<'_>], number: u32, label: &str) -> Result<f64> {
    proto3_f32(fields, number)
        .map(f64::from)
        .map_err(|_| malformed(format!("出厂标定的 {label} 非有限")))
}

/// 图像尺寸以 float 传输，但必须是整数：非整数说明这不是尺寸字段，或者流被破坏了。
/// 1e-3 的容差覆盖 float 表示误差。
fn to_image_dimension(value: f64, label: &str) -> Result<u16> {
    let rounded = value.round();
    if !value.is_finite()
        || rounded <= 0.0
        || rounded > f64::from(u16::MAX)
        || (value - rounded).abs() > 1.0e-3
    {
        return Err(malformed(format!("出厂标定的 {label} 无效")));
    }
    Ok(rounded as u16)
}

/// 嵌套的四元数 message。分量按 wxyz 编号，本 SDK 对外统一 xyzw。
fn read_quaternion_message(bytes: Option<&[u8]>, label: &str) -> Result<Option<Quaternion>> {
    let Some(bytes) = bytes else {
        return Ok(None);
    };
    let decoded = decode_fields(bytes)?;
    let mut parts = [0.0_f64; 4];
    for (part, number) in parts.iter_mut().zip(1..=4) {
        *part = read_implicit_float(&decoded, number, label)?;
    }
    let quaternion = Quaternion::new(parts[1], parts[2], parts[3], parts[0]);
    if quaternion.norm() <= 1.0e-12 {
        return Err(malformed(format!("出厂标定的 {label} 是零四元数")));
    }
    Ok(Some(normalized_dji_compatible(quaternion)))
}

/// 把 packed float 读进 `destination`，返回读到的个数。
fn read_packed_into(
    field: Option<&Field<'_>>,
    destination: &mut [f64],
    label: &str,
) -> Result<usize> {
    let values = packed_f32(field).map_err(|_| malformed(format!("出厂标定的 {label} 无效")))?;
    if values.len() > destination.len() {
        return Err(malformed(format!("出厂标定的 {label} 过长")));
    }
    for (target, value) in destination.iter_mut().zip(&values) {
        *target = f64::from(*value);
    }
    Ok(values.len())
}

/// 解一路的 `DewarpParams`。
///
/// # Errors
///
/// 线格式损坏、内参非有限、焦距非正、尺寸非整数、系数过长或外参为零四元数时返回
/// [`ErrorCode::InvalidFormat`]。
pub fn parse_dewarp_params(data: &[u8]) -> Result<FactoryLensCalibration> {
    let fields = decode_fields(data)?;
    let mut out = FactoryLensCalibration {
        fx: read_implicit_float(&fields, 1, "fx/fy/cx/cy")?,
        fy: read_implicit_float(&fields, 2, "fx/fy/cx/cy")?,
        cx: read_implicit_float(&fields, 3, "fx/fy/cx/cy")?,
        cy: read_implicit_float(&fields, 4, "fx/fy/cx/cy")?,
        ..FactoryLensCalibration::default()
    };
    if out.fx <= 0.0 || out.fy <= 0.0 {
        return Err(malformed("出厂标定的焦距必须为正数"));
    }

    // 计数覆盖最后一个实际出现的项，中间缺省的读作零。
    for (index, (target, number)) in out.radial.iter_mut().zip(RADIAL_FIELDS).enumerate() {
        if let Some(value) = read_present_float(&fields, number) {
            *target = value;
            out.radial_count = (index + 1) as u8;
        }
    }
    if let Some(xi) = read_present_float(&fields, 9) {
        out.xi = xi;
    }

    let width = read_implicit_float(&fields, 10, "传感器宽高")?;
    let height = read_implicit_float(&fields, 11, "传感器宽高")?;
    out.image_width = to_image_dimension(width, "width")?;
    out.image_height = to_image_dimension(height, "height")?;

    out.yaw = read_implicit_float(&fields, 12, "yaw")?;
    out.pitch = read_implicit_float(&fields, 13, "pitch")?;
    out.roll = read_implicit_float(&fields, 14, "roll")?;

    // 切向系数：新 schema 是 tangent_coeff（27），旧的是 p 数组（20）。
    let tangent = first_field(&fields, 27, Some(WireType::LengthDelimited))
        .or_else(|| first_field(&fields, 20, Some(WireType::LengthDelimited)));
    let tangential_count = read_packed_into(tangent, &mut out.tangential, "tangent_coeff/p")?;
    out.tangential_count = tangential_count as u8;

    read_packed_into(
        first_field(&fields, 22, Some(WireType::LengthDelimited)),
        &mut out.occlusion_x,
        "occlusion_pt_x",
    )?;
    read_packed_into(
        first_field(&fields, 23, Some(WireType::LengthDelimited)),
        &mut out.occlusion_y,
        "occlusion_pt_y",
    )?;

    // 旧版 packed wxyz 相机外参。新 schema 的 cam_extri_q 会覆盖它。
    let legacy = packed_f32(first_field(&fields, 21, Some(WireType::LengthDelimited)))?;
    if !legacy.is_empty() {
        let [w, x, y, z] = legacy.as_slice() else {
            return Err(malformed("出厂标定的 q 不是四元数"));
        };
        out.camera_extrinsic = normalized_dji_compatible(Quaternion::new(
            f64::from(*x),
            f64::from(*y),
            f64::from(*z),
            f64::from(*w),
        ));
    }

    if let Some(extrinsic) = read_quaternion_message(fields::bytes(&fields, 28), "cam_extri_q")? {
        out.camera_extrinsic = extrinsic;
    }
    if let Some(extrinsic) = read_quaternion_message(fields::bytes(&fields, 26), "cam_imu_extri_q")?
    {
        out.camera_imu_extrinsic = extrinsic;
    }

    if let Some(enabled) = fields::varint(&fields, 29) {
        out.camera_imu_calibration_enabled = enabled != 0;
    }
    if let Some(enabled) = fields::varint(&fields, 30) {
        out.temperature_compensation_enabled = enabled != 0;
    }
    if let Some(k) = read_present_float(&fields, 31) {
        out.temperature_compensation_k = k;
    }

    if let Some(temperature) = read_present_float(&fields, 25) {
        let rounded = temperature.round();
        // 超出范围时保持 0：一个被截断的温度比没有温度更糟，它看起来是有效值。
        if (f64::from(i16::MIN)..=f64::from(i16::MAX)).contains(&rounded) {
            out.calibration_temperature = rounded as i16;
        }
    }
    Ok(out)
}

/// 从 `ProductMeta` 里取出 `native_refine` 的两路标定。
///
/// 返回 `None` 表示这份流里没有标定，那是合法的——不是每个机型、每个片段都带内置
/// 标定。`PanoDewarpParams` 有 24 组标定（镜头保护罩、水下等），本项目只用
/// `native_refine` 这一组。
///
/// # Errors
///
/// 结构存在但内容不合法时返回 [`ErrorCode::InvalidFormat`]。
pub fn parse_panorama_calibration(
    product_meta: &[u8],
    schema: &str,
) -> Result<Option<PanoramaCalibration>> {
    if schema != "oq101" && schema != "oqb101" && schema != "oq102" {
        return Ok(None);
    }
    let product = decode_fields(product_meta)?;
    let Some(stream) = fields::bytes(&product, 2) else {
        return Ok(None);
    };
    let stream_fields = decode_fields(stream)?;

    // oq101 的 2.0.x 把 pano_dewarp_params 放在 StreamMeta 字段 6；旧的 oqb101
    // descriptor 用字段 5。先按当前 schema 读，再退回另一个。
    let (preferred, fallback) = if schema == "oq101" { (6, 5) } else { (5, 6) };
    let Some(pano) = fields::bytes(&stream_fields, preferred)
        .or_else(|| fields::bytes(&stream_fields, fallback))
    else {
        return Ok(None);
    };

    let pano_fields = decode_fields(pano)?;
    // 结构存在但缺一路是真的坏了：单路标定拼不出全景。
    let (Some(slave), Some(master)) = (
        fields::bytes(&pano_fields, 1),
        fields::bytes(&pano_fields, 2),
    ) else {
        return Err(malformed(
            "PanoDewarpParams 缺少 native_refine 的 master/slave",
        ));
    };

    let master_lens = parse_dewarp_params(master)?;
    let slave_lens = parse_dewarp_params(slave)?;
    let master_fields = decode_fields(master)?;
    let lens_model =
        proto3_f32(&master_fields, 24).map_err(|_| malformed("出厂标定的镜头模型编号非有限"))?;
    Ok(Some(PanoramaCalibration {
        master: master_lens,
        slave: slave_lens,
        lens_model,
    }))
}
