// SPDX-License-Identifier: LicenseRef-Proprietary

//! djmd 里内置的出厂标定（`PanoDewarpParams` 全 12 组 / 24 路槽位）。
//!
//! 这是每台设备**自己的**镜头参数，写在流里随片段走。它决定去畸变与两路的相对
//! 姿态；读错一项，成片上是接缝处对不齐或整幅畸变。
//!
//! 关键兼容性事实：
//!
//! - `PanoDewarpParams` 包含 **12 对双目槽位（字段 1..=24）**：裸机精修、远距、保护镜、
//!   潜水壳水上/水下、原始裸机，以及 `0.7m / 0.9m / 1.1m / 1.25m / 1.4m / 1.6m` 六档拼接距离。
//! - 径向系数分两段：k1..k4 在字段 5..8，k5..k9 在 15..19。中间项可以缺省为零，
//!   但计数必须覆盖**最后一个实际出现的**项——按"连续非零"截断会丢掉高阶项。
//! - 相机外参有新旧两种写法：旧的 packed wxyz 数组（字段 21）与新的嵌套 message
//!   （字段 28）。新的优先。两者的分量顺序都是 wxyz，而本 SDK 对外统一 xyzw。
//! - 温度补偿同时兼容标量系数 `temp_compen_k`（字段 31）与高阶多项式数组
//!   `temp_compen_k_order`（字段 35，兼容 packed 与逐项 fixed32 两种线格式）。

use pano_core::math::Quaternion;
use pano_core::wire::{
    Field, FieldValue, decode_fields, first_field, packed_f32, present_f32, proto3_f32, read_f32,
};
use pano_core::{Error, ErrorCode, Result, domain};

use crate::fields;
use crate::quaternion::normalized_dji_compatible;

fn malformed(message: impl Into<String>) -> Error {
    Error::new(domain::CONTRACTS, ErrorCode::InvalidFormat, message)
}

/// `PanoDewarpParams` 中的 12 组双目光学标定槽位（对应 protobuf 字段 `(1,2)`..`(23,24)`）。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum CalibrationSlot {
    /// 裸机精修默认标定（字段 1=slave, 2=master）。
    #[default]
    NativeRefine = 0,
    /// 裸机远距标定（字段 3=slave, 4=master）。
    NativeRefineFar = 1,
    /// 透明镜头保护镜标定（字段 5=slave, 6=master）。
    LensGuards = 2,
    /// 隐形潜水壳水上标定（字段 7=slave, 8=master）。
    WaterProofAboveWater = 3,
    /// 隐形潜水壳水下标定（字段 9=slave, 10=master）。
    WaterProofUnderWater = 4,
    /// 出厂原始未精修标定（字段 11=slave, 12=master）。
    Native = 5,
    /// 0.7 米拼接距离标定（字段 13=slave, 14=master）。
    Distance0_7m = 6,
    /// 0.9 米拼接距离标定（字段 15=slave, 16=master）。
    Distance0_9m = 7,
    /// 1.1 米拼接距离标定（字段 17=slave, 18=master）。
    Distance1_1m = 8,
    /// 1.25 米拼接距离标定（字段 19=slave, 20=master）。
    Distance1_25m = 9,
    /// 1.4 米拼接距离标定（字段 21=slave, 22=master）。
    Distance1_4m = 10,
    /// 1.6 米拼接距离标定（字段 23=slave, 24=master）。
    Distance1_6m = 11,
}

impl CalibrationSlot {
    /// 全部 12 组槽位，按 wire 字段对升序排列。
    pub const ALL: [Self; 12] = [
        Self::NativeRefine,
        Self::NativeRefineFar,
        Self::LensGuards,
        Self::WaterProofAboveWater,
        Self::WaterProofUnderWater,
        Self::Native,
        Self::Distance0_7m,
        Self::Distance0_9m,
        Self::Distance1_1m,
        Self::Distance1_25m,
        Self::Distance1_4m,
        Self::Distance1_6m,
    ];

    /// 返回该槽位在 `PanoDewarpParams` 中的 `(slave_field, master_field)` 字段号。
    #[must_use]
    pub const fn field_pair(self) -> (u32, u32) {
        let base = (self as u32) * 2 + 1;
        (base, base + 1)
    }

    /// 稳定的英文 JSON / CLI 键名。
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NativeRefine => "native_refine",
            Self::NativeRefineFar => "native_refine_far",
            Self::LensGuards => "lens_guards",
            Self::WaterProofAboveWater => "water_proof_above_water",
            Self::WaterProofUnderWater => "water_proof_under_water",
            Self::Native => "native",
            Self::Distance0_7m => "0.7m",
            Self::Distance0_9m => "0.9m",
            Self::Distance1_1m => "1.1m",
            Self::Distance1_25m => "1.25m",
            Self::Distance1_4m => "1.4m",
            Self::Distance1_6m => "1.6m",
        }
    }

    /// 面向 UI 展示的中文说明。
    #[must_use]
    pub const fn display_label(self) -> &'static str {
        match self {
            Self::NativeRefine => "裸机标准",
            Self::NativeRefineFar => "远距拼接",
            Self::LensGuards => "镜头保护镜",
            Self::WaterProofAboveWater => "潜水壳(水上)",
            Self::WaterProofUnderWater => "潜水壳(水下)",
            Self::Native => "原始出厂",
            Self::Distance0_7m => "0.7m 近距",
            Self::Distance0_9m => "0.9m 距离",
            Self::Distance1_1m => "1.1m 距离",
            Self::Distance1_25m => "1.25m 距离",
            Self::Distance1_4m => "1.4m 距离",
            Self::Distance1_6m => "1.6m 距离",
        }
    }

    /// 从 CLI / 配置字符串解析槽位。
    #[must_use]
    pub fn from_cli_str(text: &str) -> Option<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "default" | "native_refine" | "native-refine" => Some(Self::NativeRefine),
            "far" | "native_refine_far" | "native-refine-far" => Some(Self::NativeRefineFar),
            "lens-protector" | "lens_protector" | "lens-guards" | "lens_guards" => {
                Some(Self::LensGuards)
            }
            "above-water" | "above_water" | "water_proof_above_water" => {
                Some(Self::WaterProofAboveWater)
            }
            "underwater" | "under_water" | "water_proof_under_water" => {
                Some(Self::WaterProofUnderWater)
            }
            "native" => Some(Self::Native),
            "0.7m" | "0.7" | "07" => Some(Self::Distance0_7m),
            "0.9m" | "0.9" | "09" => Some(Self::Distance0_9m),
            "1.1m" | "1.1" | "11" => Some(Self::Distance1_1m),
            "1.25m" | "1.25" | "12_5" | "12.5" => Some(Self::Distance1_25m),
            "1.4m" | "1.4" | "14" => Some(Self::Distance1_4m),
            "1.6m" | "1.6" | "16" => Some(Self::Distance1_6m),
            _ => None,
        }
    }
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
    /// 标量温度补偿系数（`DewarpParams.temp_compen_k`，字段 31）。
    pub temperature_compensation_k: f64,
    /// 高阶多项式温度补偿系数（`DewarpParams.temp_compen_k_order`，字段 35，前 `temperature_compensation_k_order_count` 项有效）。
    pub temperature_compensation_k_order: [f32; 8],
    /// 高阶温度补偿多项式有效项数。
    pub temperature_compensation_k_order_count: u8,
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

/// 一个片段内置的全部多槽位 `PanoDewarpParams` 标定集合。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PanoramaCalibrationSet {
    slots: [Option<PanoramaCalibration>; 12],
}

impl PanoramaCalibrationSet {
    /// 读取指定槽位的标定（不存在时返回 `None`，不做回退）。
    #[must_use]
    pub fn get(&self, slot: CalibrationSlot) -> Option<&PanoramaCalibration> {
        self.slots[slot as usize].as_ref()
    }

    /// 写入某个槽位的标定。
    pub fn insert(&mut self, slot: CalibrationSlot, calibration: PanoramaCalibration) {
        self.slots[slot as usize] = Some(calibration);
    }

    /// 是否没有任何有效标定槽位。
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.slots.iter().all(Option::is_none)
    }

    /// 返回所有已填充的标定槽位列表。
    #[must_use]
    pub fn available_slots(&self) -> Vec<CalibrationSlot> {
        CalibrationSlot::ALL
            .into_iter()
            .filter(|&s| self.get(s).is_some())
            .collect()
    }

    /// 按请求槽位选取标定；若固件未写入该槽位，按 DJI Studio 兼容顺序回退到最接近的可用槽位。
    #[must_use]
    pub fn resolve_or_fallback(
        &self,
        preferred: CalibrationSlot,
    ) -> Option<(CalibrationSlot, &PanoramaCalibration)> {
        if let Some(calib) = self.get(preferred) {
            return Some((preferred, calib));
        }
        let fallbacks: &[CalibrationSlot] = match preferred {
            CalibrationSlot::Distance0_7m
            | CalibrationSlot::Distance0_9m
            | CalibrationSlot::Distance1_1m
            | CalibrationSlot::Distance1_25m
            | CalibrationSlot::Distance1_4m
            | CalibrationSlot::Distance1_6m => &[
                CalibrationSlot::NativeRefineFar,
                CalibrationSlot::NativeRefine,
                CalibrationSlot::Native,
            ],
            CalibrationSlot::WaterProofAboveWater => &[
                CalibrationSlot::NativeRefine,
                CalibrationSlot::WaterProofUnderWater,
                CalibrationSlot::Native,
            ],
            CalibrationSlot::WaterProofUnderWater => &[
                CalibrationSlot::WaterProofAboveWater,
                CalibrationSlot::NativeRefine,
                CalibrationSlot::Native,
            ],
            _ => &[CalibrationSlot::NativeRefine, CalibrationSlot::Native],
        };
        for &candidate in fallbacks {
            if let Some(calib) = self.get(candidate) {
                return Some((candidate, calib));
            }
        }
        CalibrationSlot::ALL
            .into_iter()
            .find_map(|s| self.get(s).map(|c| (s, c)))
    }

    /// 对集合内所有缺失径向系数的镜头应用旧版 `ClipMeta.distortion_coefficients` 迁移补丁。
    pub fn apply_legacy_distortion_fallback(&mut self, coefficients: &[f32]) {
        if coefficients.is_empty() {
            return;
        }
        for calib in self.slots.iter_mut().flatten() {
            for lens in [&mut calib.master, &mut calib.slave] {
                if lens.radial_count == 0 && lens.radial[0] == 0.0 && lens.radial[1] == 0.0 {
                    let count = coefficients.len().min(lens.radial.len());
                    for (dst, &src) in lens.radial[..count].iter_mut().zip(&coefficients[..count]) {
                        *dst = f64::from(src);
                    }
                    lens.radial_count = count as u8;
                }
            }
        }
    }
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

/// 同时兼容 packed float（`LengthDelimited`）与非 packed 重复 float（`Fixed32`）读取数组。
fn read_repeated_f32(fields: &[Field<'_>], number: u32, label: &str) -> Result<Vec<f32>> {
    let mut out = Vec::new();
    for f in fields.iter().filter(|f| f.number == number) {
        match f.value {
            FieldValue::LengthDelimited(_) => {
                let vals =
                    packed_f32(Some(f)).map_err(|_| malformed(format!("出厂标定的 {label} 无效")))?;
                out.extend_from_slice(&vals);
            }
            FieldValue::Fixed32(bytes) => {
                let v = read_f32(bytes);
                if !v.is_finite() {
                    return Err(malformed(format!("出厂标定的 {label} 含非有限值")));
                }
                out.push(v);
            }
            FieldValue::Varint(_) | FieldValue::Fixed64(_) => {
                return Err(malformed(format!("出厂标定的 {label} 线类型无效")));
            }
        }
    }
    Ok(out)
}

fn read_repeated_f64_into(
    fields: &[Field<'_>],
    number: u32,
    destination: &mut [f64],
    label: &str,
) -> Result<usize> {
    let values = read_repeated_f32(fields, number, label)?;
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
    let tangent_field = if first_field(&fields, 27, None).is_some() {
        27
    } else {
        20
    };
    let tangential_count =
        read_repeated_f64_into(&fields, tangent_field, &mut out.tangential, "tangent_coeff/p")?;
    out.tangential_count = tangential_count as u8;

    // 对齐 DJI Studio `getDewarpParamsFromProto @ 0x00fa6428`：
    // 早期固件按 OpenCV `[k1, k2, p1, p2]` 布局把切向系数写在字段 7/8（`k3/k4`）且 `p` 为空/全零；
    // 当切向系数为全零且 `k3/k4` 非零时，将 `k3, k4` 迁移至 `tangential[0..2]` 并清零原槽位。
    if out.tangential[0] == 0.0
        && out.tangential[1] == 0.0
        && (out.radial[2] != 0.0 || out.radial[3] != 0.0)
    {
        out.tangential[0] = out.radial[2];
        out.tangential[1] = out.radial[3];
        out.tangential_count = 2;
        out.radial[2] = 0.0;
        out.radial[3] = 0.0;
    }

    read_repeated_f64_into(&fields, 22, &mut out.occlusion_x, "occlusion_pt_x")?;
    read_repeated_f64_into(&fields, 23, &mut out.occlusion_y, "occlusion_pt_y")?;

    // 旧版 packed wxyz 相机外参。新 schema 的 cam_extri_q 会覆盖它。
    let legacy = read_repeated_f32(&fields, 21, "q")?;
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

    let k_order = read_repeated_f32(&fields, 35, "temp_compen_k_order")?;
    if k_order.len() > out.temperature_compensation_k_order.len() {
        return Err(malformed("出厂标定的 temp_compen_k_order 阶数过长"));
    }
    for (dst, &val) in out
        .temperature_compensation_k_order
        .iter_mut()
        .zip(&k_order)
    {
        *dst = val;
    }
    out.temperature_compensation_k_order_count = k_order.len() as u8;

    if let Some(temperature) = read_present_float(&fields, 25) {
        let rounded = temperature.round();
        // 超出范围时保持 0：一个被截断的温度比没有温度更糟，它看起来是有效值。
        if (f64::from(i16::MIN)..=f64::from(i16::MAX)).contains(&rounded) {
            out.calibration_temperature = rounded as i16;
        }
    }
    Ok(out)
}

fn supports_pano_calibration_schema(schema: &str) -> bool {
    matches!(
        schema,
        "oq101" | "oqb101" | "oq102" | "wab530" | "assemble"
    )
}

fn locate_pano_dewarp_bytes<'a>(stream_fields: &[Field<'a>], schema: &str) -> Option<&'a [u8]> {
    // oq101/oqb101/assemble 把 pano_dewarp_params 放在 StreamMeta 字段 6；
    // wab530 与旧版/oq102 descriptor 用字段 5。先按当前 schema 偏好读，再回退到备选字段。
    let (preferred, fallback) = if matches!(schema, "oq101" | "oqb101" | "assemble") {
        (6, 5)
    } else {
        (5, 6)
    };
    fields::bytes(stream_fields, preferred).or_else(|| fields::bytes(stream_fields, fallback))
}

fn parse_stereo_pair(slave: &[u8], master: &[u8]) -> Result<PanoramaCalibration> {
    let master_lens = parse_dewarp_params(master)?;
    let slave_lens = parse_dewarp_params(slave)?;
    let master_fields = decode_fields(master)?;
    let lens_model =
        proto3_f32(&master_fields, 24).map_err(|_| malformed("出厂标定的镜头模型编号非有限"))?;
    Ok(PanoramaCalibration {
        master: master_lens,
        slave: slave_lens,
        lens_model,
    })
}

/// 从 `ProductMeta` 中解析 `PanoDewarpParams` 的全部 12 对（24 路）出厂标定集合。
///
/// - `native_refine`（字段 1/2）若缺任意单路仍严格报错；
/// - 其余可选配件/距离槽位（字段 3..=24）成对出现且合法时收录进集合，缺失时跳过。
///
/// # Errors
///
/// 线格式损坏、`PanoDewarpParams` 没有任何完整双目对或标定数值非法时返回
/// [`ErrorCode::InvalidFormat`]。
pub fn parse_panorama_calibration_set(
    product_meta: &[u8],
    schema: &str,
) -> Result<Option<PanoramaCalibrationSet>> {
    if !supports_pano_calibration_schema(schema) {
        return Ok(None);
    }
    let product = decode_fields(product_meta)?;
    let Some(stream) = fields::bytes(&product, 2) else {
        return Ok(None);
    };
    let stream_fields = decode_fields(stream)?;
    let Some(pano) = locate_pano_dewarp_bytes(&stream_fields, schema) else {
        return Ok(None);
    };

    let pano_fields = decode_fields(pano)?;
    let mut set = PanoramaCalibrationSet::default();
    for slot in CalibrationSlot::ALL {
        let (slave_num, master_num) = slot.field_pair();
        match (
            fields::bytes(&pano_fields, slave_num),
            fields::bytes(&pano_fields, master_num),
        ) {
            (Some(slave), Some(master)) => {
                // 主槽位 native_refine 损坏必须当场报错；可选距离/配件槽位若固件写空占位（如 fx=0）
                // 则跳过该附加槽位而不阻断主槽位拼接。
                match parse_stereo_pair(slave, master) {
                    Ok(pair) => set.insert(slot, pair),
                    Err(err) if slot == CalibrationSlot::NativeRefine => return Err(err),
                    Err(_) => {}
                }
            }
            (None, None) => {}
            _ if slot == CalibrationSlot::NativeRefine => {
                return Err(malformed(
                    "PanoDewarpParams 缺少 native_refine 的 master/slave",
                ));
            }
            _ => {}
        }
    }

    if set.is_empty() {
        return Err(malformed(
            "PanoDewarpParams 缺少 native_refine 的 master/slave",
        ));
    }
    Ok(Some(set))
}

/// 从 `ProductMeta` 里取出默认（`native_refine`）的两路标定。
///
/// 完整 12 组配件与距离标定请使用 [`parse_panorama_calibration_set`]。
///
/// # Errors
///
/// 结构存在但内容不合法时返回 [`ErrorCode::InvalidFormat`]。
pub fn parse_panorama_calibration(
    product_meta: &[u8],
    schema: &str,
) -> Result<Option<PanoramaCalibration>> {
    let Some(set) = parse_panorama_calibration_set(product_meta, schema)? else {
        return Ok(None);
    };
    let Some((_, chosen)) = set.resolve_or_fallback(CalibrationSlot::NativeRefine) else {
        return Err(malformed(
            "PanoDewarpParams 缺少 native_refine 的 master/slave",
        ));
    };
    Ok(Some(chosen.clone()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push_varint(out: &mut Vec<u8>, mut v: u64) {
        while v >= 0x80 {
            out.push(((v as u8) & 0x7f) | 0x80);
            v >>= 7;
        }
        out.push(v as u8);
    }

    fn push_f32(out: &mut Vec<u8>, field: u32, val: f32) {
        push_varint(out, u64::from((field << 3) | 5));
        out.extend_from_slice(&val.to_le_bytes());
    }

    fn push_bytes(out: &mut Vec<u8>, field: u32, payload: &[u8]) {
        push_varint(out, u64::from((field << 3) | 2));
        push_varint(out, payload.len() as u64);
        out.extend_from_slice(payload);
    }

    fn build_dewarp(fx: f32, width: f32, yaw: f32, k_order: &[f32]) -> Vec<u8> {
        let mut buf = Vec::new();
        push_f32(&mut buf, 1, fx);
        push_f32(&mut buf, 2, fx);
        push_f32(&mut buf, 3, width * 0.5);
        push_f32(&mut buf, 4, width * 0.5);
        push_f32(&mut buf, 10, width);
        push_f32(&mut buf, 11, width);
        push_f32(&mut buf, 12, yaw);
        push_f32(&mut buf, 24, 8.0);
        push_f32(&mut buf, 25, 32.0);
        if !k_order.is_empty() {
            let mut packed = Vec::with_capacity(k_order.len() * 4);
            for &k in k_order {
                packed.extend_from_slice(&k.to_le_bytes());
            }
            push_bytes(&mut buf, 35, &packed);
        }
        buf
    }

    #[test]
    fn parses_multi_slot_pano_dewarp_and_polynomial_temp_compen() -> Result<()> {
        let slave_std = build_dewarp(1100.0, 3840.0, 180.0, &[1.0e-4, -2.0e-6, 3.0e-8]);
        let master_std = build_dewarp(1102.0, 3840.0, 0.0, &[1.2e-4, -1.5e-6]);
        let slave_guard = build_dewarp(1085.0, 3840.0, 180.0, &[]);
        let master_guard = build_dewarp(1087.0, 3840.0, 0.0, &[]);
        let slave_07 = build_dewarp(1112.0, 3840.0, 180.0, &[]);
        let master_07 = build_dewarp(1114.0, 3840.0, 0.0, &[]);

        let mut pano = Vec::new();
        push_bytes(&mut pano, 1, &slave_std);
        push_bytes(&mut pano, 2, &master_std);
        push_bytes(&mut pano, 5, &slave_guard);
        push_bytes(&mut pano, 6, &master_guard);
        push_bytes(&mut pano, 13, &slave_07);
        push_bytes(&mut pano, 14, &master_07);

        // wab530 uses field 5 in StreamMeta for pano_dewarp_params
        let mut stream = Vec::new();
        push_bytes(&mut stream, 5, &pano);
        let mut product = Vec::new();
        push_bytes(&mut product, 2, &stream);

        let set = parse_panorama_calibration_set(&product, "wab530")?.expect("set present");
        assert_eq!(
            set.available_slots(),
            vec![
                CalibrationSlot::NativeRefine,
                CalibrationSlot::LensGuards,
                CalibrationSlot::Distance0_7m
            ]
        );
        let std_cal = set.get(CalibrationSlot::NativeRefine).expect("std");
        assert_eq!(std_cal.slave.temperature_compensation_k_order_count, 3);
        assert!((std_cal.slave.temperature_compensation_k_order[2] - 3.0e-8).abs() < 1e-12);
        let guard_cal = set.get(CalibrationSlot::LensGuards).expect("guard");
        assert!((guard_cal.master.fx - 1087.0).abs() < 1e-4);
        // Missing 1.6m falls back cleanly to NativeRefine
        let (resolved_slot, fallback_cal) = set
            .resolve_or_fallback(CalibrationSlot::Distance1_6m)
            .expect("fallback");
        assert_eq!(resolved_slot, CalibrationSlot::NativeRefine);
        assert!((fallback_cal.master.fx - 1102.0).abs() < 1e-4);

        // Legacy OpenCV [k1, k2, p1, p2] in fields 5..8 with empty p(20)/tangent_coeff(27)
        let mut legacy = build_dewarp(1050.0, 3840.0, 0.0, &[]);
        push_f32(&mut legacy, 5, 0.07);
        push_f32(&mut legacy, 6, -0.015);
        push_f32(&mut legacy, 7, 0.0004);
        push_f32(&mut legacy, 8, -0.0006);
        let parsed_legacy = parse_dewarp_params(&legacy)?;
        assert!((parsed_legacy.tangential[0] - 0.0004).abs() < 1e-7);
        assert!((parsed_legacy.tangential[1] + 0.0006).abs() < 1e-7);
        assert_eq!(parsed_legacy.radial[2], 0.0);
        assert_eq!(parsed_legacy.radial[3], 0.0);
        Ok(())
    }
}
