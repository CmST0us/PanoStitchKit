// SPDX-License-Identifier: LicenseRef-Proprietary

//! djmd 样本里的片段常量、流级光学/色彩元数据与逐帧记录。
//!
//! 一个 `ProductMeta` 样本同时携带四类东西：
//! 1. 整段不变的片段常量（`ClipMeta`：IMU 采样率、读出时间、传感器分辨率、`yltm_enable`、旧版畸变系数）；
//! 2. 流级拍摄状态（`StreamMeta`：色彩模式 `ColorMode`、外参配件模式 `ExtriLensMode`、阴影标定 `ShadingCalibModeNum`、视频流类型 `VideoStreamType`）；
//! 3. 逐帧的 IMU 姿态（含 `wab530` 无人机 `FlightPoseNavi` 导航姿态回退）；
//! 4. 逐帧的曝光、传感器温度与水下置信度 / 气压计入水状态。

use pano_core::math::Quaternion;
use pano_core::wire::{Field, FieldValue, WireType, decode_fields, first_field, packed_f32, read_f32};
use pano_core::{Error, ErrorCode, Result, Status, domain};

use crate::fields;
use crate::metadata_schema::{AttitudeKind, MetadataSchema};

/// 曝光时间向量的上限。参考实现取 64；超出说明这不是曝光字段。
const MAXIMUM_EXPOSURE_ELEMENTS: usize = 64;

fn malformed(message: impl Into<String>) -> Error {
    Error::new(domain::CONTRACTS, ErrorCode::InvalidFormat, message)
}

/// 机内记录的镜头配件外参模式（`dvtm_library.proto` 的 `ExtriLensMode.ExtriLensModeType`）。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ExtriLensMode {
    /// 裸机标准精修（`0 = EXTRI_LENS_MODE_NATIVE_REFINE`）。
    #[default]
    NativeRefine,
    /// 透明镜头保护镜（`1 = EXTRI_LENS_MODE_LENS_GUARDS`）。
    LensGuards,
    /// 隐形潜水壳水下模式（`2 = EXTRI_LENS_MODE_WATER_PROOF_UNDER_WATER`）。
    WaterProofUnderWater,
    /// 未来固件新增的未收录枚举值。
    Other(u32),
}

impl ExtriLensMode {
    /// 从 protobuf varint 解码。
    #[must_use]
    pub const fn from_raw(value: u32) -> Self {
        match value {
            0 => Self::NativeRefine,
            1 => Self::LensGuards,
            2 => Self::WaterProofUnderWater,
            other => Self::Other(other),
        }
    }

    /// 稳定的字符串表示。
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NativeRefine => "native_refine",
            Self::LensGuards => "lens_guards",
            Self::WaterProofUnderWater => "water_proof_under_water",
            Self::Other(_) => "other",
        }
    }
}

/// 机内记录的色彩科学模式（`dvtm_library.proto` 的 `ColorMode.ColorModeType`）。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ColorMode {
    /// 标准直出（`0 = COLOR_MODE_DEFAULT`）。
    #[default]
    Default,
    /// D-Cinelike（`1 = COLOR_MODE_CAM_MLGLIKE`）。
    DCinelike,
    /// D-Log（`2 = COLOR_MODE_CAM_MLG`）。
    DLog,
    /// HLG HDR（`9 = COLOR_MODE_HLG`）。
    Hlg,
    /// D-Log M 10-bit（`19 = COLOR_MODE_CAM_MLG_M`）。
    DLogM,
    /// D-Log 2（`22 = COLOR_MODE_CAM_MLG2`）。
    DLog2,
    /// 其他胶片模拟/特殊色彩枚举值。
    Other(u32),
}

impl ColorMode {
    /// 从 protobuf varint 解码。
    #[must_use]
    pub const fn from_raw(value: u32) -> Self {
        match value {
            0 => Self::Default,
            1 => Self::DCinelike,
            2 => Self::DLog,
            9 => Self::Hlg,
            19 => Self::DLogM,
            22 => Self::DLog2,
            other => Self::Other(other),
        }
    }

    /// 面向 UI / JSON 的可读名称。
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Default => "Normal",
            Self::DCinelike => "D-Cinelike",
            Self::DLog => "D-Log",
            Self::Hlg => "HLG",
            Self::DLogM => "D-Log M",
            Self::DLog2 => "D-Log 2",
            Self::Other(_) => "Custom",
        }
    }

    /// 是否属于需要 Log → Rec.709 还原曲线的 Log 家族模式。
    #[must_use]
    pub const fn is_log_family(self) -> bool {
        matches!(self, Self::DLogM | Self::DLog | Self::DLog2 | Self::DCinelike)
    }
}

/// 机内记录的视频流拍摄类型（`VideoStreamMeta.VideoStreamType`）。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum VideoStreamType {
    /// 普通录像（`0`）。
    #[default]
    Normal,
    /// 延时录像（`1`）。
    Delay,
    /// 慢动作（`2`）。
    SlowMotion,
    /// 一键短片（`3`）。
    QuickMovie,
    /// 静止延时摄影 Timelapse（`4`）。
    Timelapse,
    /// 轨迹延时 Motionlapse（`5`）。
    Motionlapse,
    /// 运动延时 Hyperlapse（`6`）。
    Hyperlapse,
    /// HDR 视频（`7`）。
    Hdr,
    /// 循环录影 Loop Record（`8`）。
    LoopRecord,
    /// 超强增亮夜拍 Low Light（`9`）。
    LowLight,
    /// 其他未知流类型。
    Other(u32),
}

impl VideoStreamType {
    /// 从 protobuf varint 解码。
    #[must_use]
    pub const fn from_raw(value: u32) -> Self {
        match value {
            0 => Self::Normal,
            1 => Self::Delay,
            2 => Self::SlowMotion,
            3 => Self::QuickMovie,
            4 => Self::Timelapse,
            5 => Self::Motionlapse,
            6 => Self::Hyperlapse,
            7 => Self::Hdr,
            8 => Self::LoopRecord,
            9 => Self::LowLight,
            other => Self::Other(other),
        }
    }

    /// 稳定的字符串名称。
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Normal => "normal",
            Self::Delay => "delay",
            Self::SlowMotion => "slow_motion",
            Self::QuickMovie => "quick_movie",
            Self::Timelapse => "timelapse",
            Self::Motionlapse => "motionlapse",
            Self::Hyperlapse => "hyperlapse",
            Self::Hdr => "hdr",
            Self::LoopRecord => "loop_record",
            Self::LowLight => "low_light",
            Self::Other(_) => "other",
        }
    }
}

/// 流级（`StreamMeta`）解析结果。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StreamMetadata {
    /// 机内色彩模式（Normal / D-Log M / HLG 等）。
    pub color_mode: Option<ColorMode>,
    /// 机内镜头配件外参模式（裸机 / 保护镜 / 潜水壳）。
    pub extri_lens_mode: Option<ExtriLensMode>,
    /// 阴影标定模式号（`(num & !2) == 8` 表示已完成 LSC 暗角阴影标定）。
    pub shading_calib_mode_num: Option<u32>,
    /// 视频流录制模式（普通 / `Timelapse` / `LoopRecord` 等）。
    pub video_stream_type: Option<VideoStreamType>,
    /// `VideoStreamMeta` 中声明的流像素宽高。
    pub stream_resolution: Option<(u32, u32)>,
}

/// 一组带时间的姿态。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TimedAttitude {
    /// 时间戳。
    pub timestamp: u32,
    /// 持续递增的 IMU 计数，与 [`ImuFrame::vsync_position`] 的 0..7 相位不是同一个
    /// 字段。
    pub vsync: u32,
    /// 偏移。
    pub offset: f32,
    /// IMU 到世界系的姿态，按出现顺序。
    pub imu_to_world: Vec<Quaternion>,
}

/// 一帧的 IMU、曝光与温度记录。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ImuFrame {
    /// 帧序号。
    pub frame_sequence: u64,
    /// 帧时间戳（微秒）。
    pub frame_timestamp: u64,
    /// stream 标识。
    pub stream_id: u32,
    /// 设备时间戳。
    pub device_timestamp: Option<u64>,
    /// 设备频率。
    pub device_frequency: Option<f32>,
    /// `ImuVsyncPos` 外层 message 的 presence。内部是 0..7 的相位，proto3 省略零值；
    /// message 在而内部缺失时这里仍保存显式 0。
    pub vsync_position: Option<u32>,
    /// `ExposureTime.exposure_time`。元素 0、1 是秒制曝光时间的有理数。
    pub exposure_time: Vec<i32>,
    /// 曝光 message 是否出现。
    pub exposure_time_present: bool,
    /// 帧头是否出现。
    pub frame_header_present: bool,
    /// `FrameMetaOfCamera.sensor_temperature`。保留 message presence：空的 `SensorTemperature`
    /// 消息表示 0 度。
    pub sensor_temperature: Option<f32>,
    /// 当前帧感光度 ISO（来自 `FrameMetaOfCamera` 字段 `3`）。
    pub iso: Option<f32>,
    /// 当前帧 ADRC 动态范围增益（来自 `AecAe` 内层字段 `6` 或 `AecEagle.GacGainInfo` 回退）。
    pub adrc_gain: Option<f32>,
    /// 当前帧的水下置信度（0..=100）。
    pub underwater_confidence: Option<u32>,
    /// 气压计入水检测标志（`Barometer.is_in_water`）。
    pub is_in_water: Option<bool>,
    /// 传感器有效物理尺寸（微米，`SensorActiveSize`）。
    pub sensor_active_physical_size_um: Option<(u32, u32)>,
    /// 较旧的 schema 把单个 `DeviceAttitude` 放在 IMU 字段 2；WAB530 放在字段 4。
    pub attitude_after_fusion: Option<TimedAttitude>,
    /// OQB101/WAB530 的当前组。
    pub multi_current: Option<TimedAttitude>,
    /// OQB101/WAB530 的前一组。
    pub multi_previous: Option<TimedAttitude>,
    /// OQB101/WAB530 的后一组。
    pub multi_next: Option<TimedAttitude>,
    /// 来自容器里的哪条元数据轨道。
    pub metadata_track: usize,
    /// 该轨道内的样本序号。
    pub metadata_sample: usize,
}

impl ImuFrame {
    /// 本帧的姿态：优先 `multi_current`，其次 `attitude_after_fusion`。
    ///
    /// 前一/后一组是给插值用的邻居，不在候选里；把它们列进来会在本帧没有姿态时
    /// 悄悄返回邻帧的姿态。
    #[must_use]
    pub fn preferred_attitude(&self) -> Option<&TimedAttitude> {
        self.multi_current
            .as_ref()
            .or(self.attitude_after_fusion.as_ref())
    }
}

/// 一帧的传感器温度。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SensorTemperatureFrame {
    /// 帧序号。
    pub frame_sequence: u64,
    /// 帧时间戳（微秒）。
    pub frame_timestamp: u64,
    /// stream 标识。
    pub stream_id: u32,
    /// 元数据轨道。
    pub metadata_track: usize,
    /// 轨道内样本序号。
    pub metadata_sample: usize,
    /// 温度，摄氏度。
    pub value: f32,
}

/// 一帧的曝光记录。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ExposureFrame {
    /// 帧序号。
    pub frame_sequence: u64,
    /// 帧时间戳（微秒）。
    pub frame_timestamp: u64,
    /// stream 标识。
    pub stream_id: u32,
    /// 元数据轨道。
    pub metadata_track: usize,
    /// 轨道内样本序号。
    pub metadata_sample: usize,
    /// 曝光时间向量。
    pub exposure_time: Vec<i32>,
}

/// 一帧的降噪曝光增益元数据（ISO 与 ADRC Gain）。
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CameraExposureMetaFrame {
    /// 帧序号。
    pub frame_sequence: u64,
    /// 帧时间戳（微秒）。
    pub frame_timestamp: u64,
    /// stream 标识。
    pub stream_id: u32,
    /// 元数据轨道。
    pub metadata_track: usize,
    /// 轨道内样本序号。
    pub metadata_sample: usize,
    /// 感光度 ISO。
    pub iso: Option<f32>,
    /// ADRC 动态范围增益。
    pub adrc_gain: Option<f32>,
}

/// 整段不变的常量。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ClipMetadata {
    /// proto 文件名。
    pub proto_file_name: String,
    /// 库 proto 版本。
    pub library_proto_version: String,
    /// 产品 proto 版本。
    pub product_proto_version: String,
    /// 产品名。
    pub product_name: String,
    /// IMU 采样率。
    pub imu_sampling_rate: Option<u32>,
    /// 传感器帧率。
    pub sensor_frame_rate: Option<f32>,
    /// 整帧读出耗时。
    pub readout_time: Option<u64>,
    /// 读出方向的原始编码。
    pub sensor_direction: Option<i32>,
    /// wire 上的 ITD 原值。
    pub itd_value: Option<i32>,
    /// LRO。
    pub lro_value: Option<u32>,
    /// 传感器宽（像素）。
    pub sensor_width: Option<u32>,
    /// 传感器高（像素）。
    pub sensor_height: Option<u32>,
    /// 传感器有效物理尺寸（微米，来自 `FrameMetaOfCamera.sensor_active_size`）。
    pub sensor_active_physical_size_um: Option<(u32, u32)>,
    /// 局部色调映射开关（`ClipMeta.yltm_enable`）。
    pub yltm_enable: Option<bool>,
    /// 旧版 `ClipMeta.distortion_coefficients`（当 `DewarpParams` 径向系数缺失时供迁移回退）。
    pub legacy_distortion_coefficients: Vec<f32>,
}

/// 一个样本解出的全部内容。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SampleContents {
    /// 片段常量。
    pub clip: ClipMetadata,
    /// 流级元数据。
    pub stream: StreamMetadata,
    /// 至少有一组姿态的帧。
    pub imu_frames: Vec<ImuFrame>,
    /// 温度记录。
    pub temperature_frames: Vec<SensorTemperatureFrame>,
    /// 曝光记录。
    pub exposure_frames: Vec<ExposureFrame>,
    /// 逐帧 ISO / ADRC 曝光增益记录（供导出降噪使用）。
    pub camera_exposure_frames: Vec<CameraExposureMetaFrame>,
    /// 该样本内观察到的最大水下置信度。
    pub max_underwater_confidence: Option<u32>,
    /// 该样本内气压计是否报告入水。
    pub in_water_detected: bool,
}

/// varint 的低 32 位按有符号解释。ITD 等字段在 wire 上是 uint64，但语义是 int32——
/// 直接截断会把负值读成一个巨大的正数。
fn low_signed32(value: u64) -> i32 {
    value as u32 as i32
}

/// 外层 message 有 presence，内层标量按 proto3 隐式 presence 读成 0。
/// 返回 `None` 表示外层不存在。
fn nested_varint(parent: &[Field<'_>], number: u32) -> Result<Option<u64>> {
    let Some(nested) = fields::bytes(parent, number) else {
        return Ok(None);
    };
    let decoded = decode_fields(nested)?;
    Ok(Some(fields::varint(&decoded, 1).unwrap_or(0)))
}

/// 浮点的嵌套读法与整数不同：内层缺失或非有限时**不算存在**，因为 0 帧率和
/// "没有帧率"是两件事。
fn nested_float(parent: &[Field<'_>], number: u32) -> Result<Option<f32>> {
    let Some(nested) = fields::bytes(parent, number) else {
        return Ok(None);
    };
    let decoded = decode_fields(nested)?;
    Ok(fields::fixed32(&decoded, 1).filter(|value| value.is_finite()))
}

fn assign_clip_string(
    header: &[Field<'_>],
    number: u32,
    label: &str,
    destination: &mut String,
) -> Status {
    let Some(bytes) = fields::bytes(header, number) else {
        return Ok(());
    };
    let value = String::from_utf8_lossy(bytes).into_owned();
    if !destination.is_empty() && *destination != value {
        return Err(malformed(format!("样本声明了冲突的{label}")));
    }
    *destination = value;
    Ok(())
}

/// 空 wrapper 给出的 0 是占位，不能覆盖已观察到的非零值；后来的非零值应当替换
/// 早先的占位 0。
fn merge_scalar<V: Copy + PartialEq + Default>(
    destination: &mut Option<V>,
    candidate: V,
    label: &str,
) -> Status {
    match *destination {
        Some(current) if current != V::default() => {
            if candidate == V::default() || candidate == current {
                Ok(())
            } else {
                Err(malformed(format!("样本声明了冲突的{label}")))
            }
        }
        _ => {
            *destination = Some(candidate);
            Ok(())
        }
    }
}

/// 四元数按 wxyz 编号，本 SDK 对外统一 xyzw。
///
/// 非有限或零范数**静默忽略**而不是报错：一帧姿态坏掉不该让整个片段失败，后面的
/// 择优会自然跳过它。这里也不归一化，与参考实现一致。
fn parse_quaternion(data: &[u8]) -> Result<Option<Quaternion>> {
    let decoded = decode_fields(data)?;
    let mut parts = [0.0_f32; 4];
    let mut any = false;
    for (part, number) in parts.iter_mut().zip(1..=4) {
        if let Some(value) = fields::fixed32(&decoded, number) {
            *part = value;
            any = true;
        }
    }
    if !any {
        return Ok(None);
    }
    let quaternion = Quaternion::new(
        f64::from(parts[1]),
        f64::from(parts[2]),
        f64::from(parts[3]),
        f64::from(parts[0]),
    );
    if !quaternion.x.is_finite()
        || !quaternion.y.is_finite()
        || !quaternion.z.is_finite()
        || !quaternion.w.is_finite()
        || quaternion.norm() <= 1.0e-12
    {
        return Ok(None);
    }
    Ok(Some(quaternion))
}

fn parse_device_attitude(data: &[u8]) -> Result<Option<TimedAttitude>> {
    let decoded = decode_fields(data)?;
    let mut candidate = TimedAttitude::default();
    if let Some(timestamp) = fields::varint(&decoded, 1) {
        candidate.timestamp = timestamp as u32;
    }
    if let Some(vsync) = fields::varint(&decoded, 2) {
        candidate.vsync = vsync as u32;
    }
    if let Some(offset) = fields::fixed32(&decoded, 4) {
        // 非有限偏移让整条姿态作废，而不是当作 0 用下去。
        if !offset.is_finite() {
            return Ok(None);
        }
        candidate.offset = offset;
    }
    for bytes in fields::all_bytes(&decoded, 3) {
        if let Some(quaternion) = parse_quaternion(bytes)? {
            candidate.imu_to_world.push(quaternion);
        }
    }
    // 没有任何姿态四元数的记录不保留：它只有时间戳，用不上。
    if candidate.imu_to_world.is_empty() {
        return Ok(None);
    }
    Ok(Some(candidate))
}

fn parse_multi_attitude(data: &[u8], output: &mut ImuFrame) -> Status {
    let decoded = decode_fields(data)?;
    let destinations = [
        &mut output.multi_current,
        &mut output.multi_previous,
        &mut output.multi_next,
    ];
    for (destination, number) in destinations.into_iter().zip(1..=3) {
        let Some(bytes) = fields::bytes(&decoded, number) else {
            continue;
        };
        *destination = parse_device_attitude(bytes)?;
    }
    Ok(())
}

fn parse_frame_header(frame: &[Field<'_>], output: &mut ImuFrame) -> Status {
    let Some(bytes) = fields::bytes(frame, 1) else {
        return Ok(());
    };
    output.frame_header_present = true;
    let header = decode_fields(bytes)?;
    if let Some(sequence) = fields::varint(&header, 1) {
        output.frame_sequence = sequence;
    }
    if let Some(timestamp) = fields::varint(&header, 2) {
        output.frame_timestamp = timestamp;
    }
    if let Some(stream) = fields::varint(&header, 3) {
        output.stream_id = stream as u32;
    }
    Ok(())
}

fn append_exposure(value: u64, output: &mut Vec<i32>) -> Status {
    if output.len() >= MAXIMUM_EXPOSURE_ELEMENTS {
        return Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::OutOfBounds,
            "曝光时间向量长度不合理",
        ));
    }
    output.push(low_signed32(value));
    Ok(())
}

/// 曝光时间既可能逐个写成 varint，也可能 packed。两种都要认。
fn parse_exposure_time(data: &[u8], output: &mut Vec<i32>) -> Status {
    let decoded = decode_fields(data)?;
    for field in decoded.iter().filter(|field| field.number == 1) {
        match field.value {
            FieldValue::Varint(value) => append_exposure(value, output)?,
            FieldValue::LengthDelimited(bytes) => {
                // packed varint 不能交给 decode_fields——那会把每个值当成字段键去解。
                // 这里按裸 varint 序列手工走一遍。
                let mut offset = 0_usize;
                while offset < bytes.len() {
                    let mut value = 0_u64;
                    let mut shift = 0_u32;
                    let mut complete = false;
                    while shift < 70 {
                        let Some(&byte) = bytes.get(offset) else {
                            break;
                        };
                        offset += 1;
                        if shift == 63 && (byte & 0xfe) != 0 {
                            break;
                        }
                        value |= u64::from(byte & 0x7f) << shift;
                        if byte & 0x80 == 0 {
                            complete = true;
                            break;
                        }
                        shift += 7;
                    }
                    if !complete {
                        return Err(malformed("packed 曝光时间向量被截断"));
                    }
                    append_exposure(value, output)?;
                }
            }
            FieldValue::Fixed32(_) | FieldValue::Fixed64(_) => {}
        }
    }
    Ok(())
}

fn camera_temperature_field(schema_name: &str) -> u32 {
    match schema_name {
        "oq101" | "oqb101" | "assemble" => 16,
        "wab530" | "wab520" | "wab521" => 12,
        "wab140" | "wab234" | "wab341" | "wmb261" => 37,
        _ => 0,
    }
}

fn camera_underwater_confidence_field(schema_name: &str) -> u32 {
    match schema_name {
        "oq101" | "oqb101" | "acb203" | "acb204" | "assemble" => 8,
        "wab530" => 21,
        "acb202" => 31,
        _ => 0,
    }
}

fn camera_active_size_field(schema_name: &str) -> u32 {
    match schema_name {
        "wab530" | "wab520" | "wab521" => 13,
        "wab140" | "wab234" | "wab341" | "wmb261" => 38,
        _ => 0,
    }
}

fn camera_aec_ae_field(schema_name: &str) -> u32 {
    match schema_name {
        "oq101" | "oqb101" | "oq102" | "" => 15,
        "wab530" => 27,
        "assemble" => 26,
        _ => 0,
    }
}

fn camera_aec_eagle_field(schema_name: &str) -> u32 {
    match schema_name {
        "wab530" => 19,
        "assemble" => 28,
        _ => 0,
    }
}

fn parse_frame_camera(
    frame: &[Field<'_>],
    exposure_field: u32,
    schema_name: &str,
    output: &mut ImuFrame,
) -> Status {
    let Some(camera) = fields::bytes(frame, 2) else {
        return Ok(());
    };
    let camera_fields = decode_fields(camera)?;

    if let Some(iso_val) = nested_float(&camera_fields, 3)? {
        if iso_val > 0.0 {
            output.iso = Some(iso_val);
        }
    }

    let aec_field = camera_aec_ae_field(schema_name);
    if aec_field != 0 {
        if let Some(aec_bytes) = fields::bytes(&camera_fields, aec_field) {
            let aec_fields = decode_fields(aec_bytes)?;
            if let Some(gain) =
                fields::fixed32(&aec_fields, 6).filter(|v| v.is_finite() && *v > 0.0)
            {
                output.adrc_gain = Some(gain);
            }
        }
    }
    if output.adrc_gain.is_none() {
        let eagle_field = camera_aec_eagle_field(schema_name);
        if eagle_field != 0 {
            if let Some(eagle_bytes) = fields::bytes(&camera_fields, eagle_field) {
                let eagle_fields = decode_fields(eagle_bytes)?;
                if let Some(gac_bytes) = fields::bytes(&eagle_fields, 3) {
                    let gac_fields = decode_fields(gac_bytes)?;
                    if let Some(gain) =
                        fields::fixed32(&gac_fields, 5).filter(|v| v.is_finite() && *v > 0.0)
                    {
                        output.adrc_gain = Some(gain);
                    }
                }
            }
        }
    }

    let temp_field = camera_temperature_field(schema_name);
    if temp_field != 0 {
        if let Some(temperature) = fields::bytes(&camera_fields, temp_field) {
            let nested = decode_fields(temperature)?;
            // 空的 SensorTemperature 消息表示 0 度，不是"没有温度"。
            output.sensor_temperature = Some(fields::fixed32(&nested, 1).unwrap_or(0.0));
        }
    }

    let uw_field = camera_underwater_confidence_field(schema_name);
    if uw_field != 0 {
        if let Some(conf) = nested_varint(&camera_fields, uw_field)? {
            output.underwater_confidence = Some(conf as u32);
        }
    }

    if schema_name == "acb204" {
        if let Some(baro) = fields::bytes(&camera_fields, 13) {
            let baro_fields = decode_fields(baro)?;
            output.is_in_water = Some(fields::varint(&baro_fields, 1).unwrap_or(0) != 0);
        }
    }

    let active_field = camera_active_size_field(schema_name);
    if active_field != 0 {
        if let Some(active) = fields::bytes(&camera_fields, active_field) {
            let active_fields = decode_fields(active)?;
            if let (Some(w), Some(h)) = (
                fields::varint(&active_fields, 1),
                fields::varint(&active_fields, 2),
            ) {
                if w > 0 && h > 0 {
                    output.sensor_active_physical_size_um = Some((w as u32, h as u32));
                }
            }
        }
    }

    if exposure_field == 0 {
        return Ok(());
    }
    let Some(exposure) = fields::bytes(&camera_fields, exposure_field) else {
        return Ok(());
    };
    output.exposure_time.clear();
    output.exposure_time_present = true;
    parse_exposure_time(exposure, &mut output.exposure_time)
}

/// IMU 消息的字段布局。
#[derive(Clone, Copy)]
struct ImuLayout {
    primary_field: u32,
    primary_kind: AttitudeKind,
    single_field: u32,
    vsync_field: u32,
}

fn parse_imu_message(data: &[u8], layout: ImuLayout, output: &mut ImuFrame) -> Status {
    let decoded = decode_fields(data)?;

    if let Some(device) = fields::bytes(&decoded, 1) {
        let header = decode_fields(device)?;
        if let Some(frequency) = fields::fixed32(&header, 5) {
            if frequency.is_finite() {
                output.device_frequency = Some(frequency);
            }
        }
        if let Some(timestamp) = fields::varint(&header, 6) {
            output.device_timestamp = Some(timestamp);
        }
    }

    if layout.primary_kind != AttitudeKind::None {
        if let Some(primary) = fields::bytes(&decoded, layout.primary_field) {
            if layout.primary_kind == AttitudeKind::Single {
                output.attitude_after_fusion = parse_device_attitude(primary)?;
            } else {
                parse_multi_attitude(primary, output)?;
            }
        }
    }
    if layout.single_field != 0 {
        if let Some(single) = fields::bytes(&decoded, layout.single_field) {
            output.attitude_after_fusion = parse_device_attitude(single)?;
        }
    }
    if layout.vsync_field != 0 {
        if let Some(vsync) = fields::bytes(&decoded, layout.vsync_field) {
            // 外层 ImuVsyncPos 保留 presence；内部相位是 proto3 隐式 uint32，相位 0
            // 不写入 wire，但 message 在时语义仍是 0。
            output.vsync_position = Some(0);
            let nested = decode_fields(vsync)?;
            if let Some(position) = fields::varint(&nested, 1) {
                output.vsync_position = Some(position as u32);
            }
        }
    }
    Ok(())
}

/// WAB530（DJI Avata 360）在缺少 `FrameMetaOfIMU` 时的无人机 `FlightPoseNavi` 导航四元数回退。
fn parse_wab530_drone_pose_fallback(frame: &[Field<'_>], output: &mut ImuFrame) -> Status {
    let Some(drone_bytes) = fields::bytes(frame, 4) else {
        return Ok(());
    };
    let drone_fields = decode_fields(drone_bytes)?;
    let Some(pose_bytes) = fields::bytes(&drone_fields, 14) else {
        return Ok(());
    };
    let pose_fields = decode_fields(pose_bytes)?;
    let Some(quat_bytes) = fields::bytes(&pose_fields, 4) else {
        return Ok(());
    };
    if let Some(q) = parse_quaternion(quat_bytes)? {
        output.attitude_after_fusion = Some(TimedAttitude {
            timestamp: output.frame_timestamp as u32,
            vsync: 0,
            offset: 0.0,
            imu_to_world: vec![q],
        });
    }
    Ok(())
}

fn parse_frame_known(data: &[u8], schema: &MetadataSchema, output: &mut ImuFrame) -> Status {
    let frame = decode_fields(data)?;
    parse_frame_header(&frame, output)?;
    parse_frame_camera(&frame, schema.camera_exposure_field, schema.name, output)?;
    if let Some(imu) = fields::bytes(&frame, schema.imu_frame_field) {
        parse_imu_message(
            imu,
            ImuLayout {
                primary_field: schema.primary_attitude_field,
                primary_kind: schema.primary_kind,
                single_field: schema.single_attitude_field,
                vsync_field: schema.vsync_field,
            },
            output,
        )?;
    }
    if schema.name == "wab530" && attitude_score(output) == 0 {
        parse_wab530_drone_pose_fallback(&frame, output)?;
    }
    Ok(())
}

/// 推断布局的候选：(IMU 字段, 主姿态组织方式, 单姿态字段, vsync 字段)。
const CANDIDATES: [(u32, AttitudeKind, u32, u32); 6] = [
    (3, AttitudeKind::Multi, 4, 3),
    (3, AttitudeKind::Multi, 0, 3),
    (3, AttitudeKind::Single, 0, 3),
    (3, AttitudeKind::Single, 0, 0),
    (5, AttitudeKind::Single, 0, 3),
    (5, AttitudeKind::Single, 0, 0),
];

/// schema 未知时的布局推断。
fn parse_frame_inferred(data: &[u8], output: &mut ImuFrame) -> Status {
    let frame = decode_fields(data)?;

    // 与参考实现一致：从默认帧开始，推断路径的输出不继承调用方预先填好的
    // metadata_track / metadata_sample。
    let mut base = ImuFrame::default();
    parse_frame_header(&frame, &mut base)?;
    // 曝光字段先试 4，没有再试 10：两种布局都出现过。
    parse_frame_camera(&frame, 4, "", &mut base)?;
    if base.exposure_time.is_empty() {
        parse_frame_camera(&frame, 10, "", &mut base)?;
    }

    let mut best_score = 0_usize;
    *output = base.clone();
    for (imu_field, kind, single_field, vsync_field) in CANDIDATES {
        let Some(imu) = fields::bytes(&frame, imu_field) else {
            continue;
        };
        let mut attempt = base.clone();
        parse_imu_message(
            imu,
            ImuLayout {
                primary_field: 2,
                primary_kind: kind,
                single_field,
                vsync_field,
            },
            &mut attempt,
        )?;
        let score = attitude_score(&attempt);
        if score > best_score {
            best_score = score;
            *output = attempt;
        }
    }
    Ok(())
}

fn parse_legacy_distortion(clip: &[Field<'_>]) -> Result<Vec<f32>> {
    let Some(box_bytes) = fields::bytes(clip, 3) else {
        return Ok(Vec::new());
    };
    let inner = decode_fields(box_bytes)?;
    let mut out = Vec::new();
    for f in inner.iter().filter(|f| f.number == 1) {
        match f.value {
            FieldValue::LengthDelimited(_) => {
                if let Ok(vals) = packed_f32(Some(f)) {
                    out.extend_from_slice(&vals);
                }
            }
            FieldValue::Fixed32(b) => {
                let v = read_f32(b);
                if v.is_finite() {
                    out.push(v);
                }
            }
            FieldValue::Varint(_) | FieldValue::Fixed64(_) => {}
        }
    }
    Ok(out)
}

fn parse_clip(data: &[u8], schema: Option<&MetadataSchema>, output: &mut ClipMetadata) -> Status {
    let clip = decode_fields(data)?;

    if let Some(header_bytes) = fields::bytes(&clip, 1) {
        let header = decode_fields(header_bytes)?;
        assign_clip_string(&header, 1, "proto 文件名", &mut output.proto_file_name)?;
        assign_clip_string(
            &header,
            2,
            "库 proto 版本",
            &mut output.library_proto_version,
        )?;
        assign_clip_string(
            &header,
            3,
            "产品 proto 版本",
            &mut output.product_proto_version,
        )?;
        assign_clip_string(&header, 10, "产品名", &mut output.product_name)?;
    }
    // 没有 schema 就只能读到 header 里的字符串：其余字段的编号未知。
    let Some(schema) = schema else {
        return Ok(());
    };

    if output.legacy_distortion_coefficients.is_empty() {
        let coeffs = parse_legacy_distortion(&clip)?;
        if !coeffs.is_empty() {
            output.legacy_distortion_coefficients = coeffs;
        }
    }

    if let Some(readout) = nested_varint(&clip, 4)? {
        merge_scalar(&mut output.readout_time, readout, "读出时间")?;
    }
    if let Some(direction) = nested_varint(&clip, 5)? {
        merge_scalar(
            &mut output.sensor_direction,
            low_signed32(direction),
            "读出方向",
        )?;
    }
    if schema.clip_sampling_field != 0 {
        if let Some(sampling) = nested_varint(&clip, schema.clip_sampling_field)? {
            merge_scalar(&mut output.imu_sampling_rate, sampling as u32, "IMU 采样率")?;
        }
    }
    if schema.clip_sensor_fps_field != 0 {
        // 帧率**不**走 merge_scalar：它是浮点，且后来的值直接覆盖。
        if let Some(fps) = nested_float(&clip, schema.clip_sensor_fps_field)? {
            if fps > 0.0 {
                output.sensor_frame_rate = Some(fps);
            }
        }
    }
    if schema.clip_itd_field != 0 {
        if let Some(itd) = nested_varint(&clip, schema.clip_itd_field)? {
            merge_scalar(&mut output.itd_value, low_signed32(itd), "ITD")?;
        }
    }
    if schema.clip_lro_field != 0 {
        if let Some(lro) = nested_varint(&clip, schema.clip_lro_field)? {
            merge_scalar(&mut output.lro_value, lro as u32, "LRO")?;
        }
    }
    if schema.clip_sensor_resolution_field != 0 {
        if let Some(sensor) = fields::bytes(&clip, schema.clip_sensor_resolution_field) {
            let resolution = decode_fields(sensor)?;
            // 分辨率直接覆盖，不走冲突检查：参考实现如此。
            if let Some(width) = fields::varint(&resolution, 1) {
                output.sensor_width = Some(width as u32);
            }
            if let Some(height) = fields::varint(&resolution, 2) {
                output.sensor_height = Some(height as u32);
            }
        }
    }

    let yltm_field = match schema.name {
        "oq101" | "oqb101" => 17,
        "wab530" | "oq102" => 15,
        _ => 0,
    };
    if yltm_field != 0 {
        if let Some(yltm) = nested_varint(&clip, yltm_field)? {
            output.yltm_enable = Some(yltm != 0);
        }
    }
    Ok(())
}

fn parse_stream(
    data: &[u8],
    schema: Option<&MetadataSchema>,
    output: &mut StreamMetadata,
) -> Status {
    let stream = decode_fields(data)?;

    // VideoStreamMeta 在所有已知 dvtm schema 中均位于 StreamMeta 字段 3。
    if let Some(vs_bytes) = fields::bytes(&stream, 3) {
        let vs = decode_fields(vs_bytes)?;
        if let (Some(w), Some(h)) = (fields::varint(&vs, 1), fields::varint(&vs, 2)) {
            if w > 0 && h > 0 {
                output.stream_resolution = Some((w as u32, h as u32));
            }
        }
        if let Some(vst) = fields::varint(&vs, 7) {
            output.video_stream_type = Some(VideoStreamType::from_raw(vst as u32));
        } else if first_field(&stream, 3, Some(WireType::LengthDelimited)).is_some()
            && output.video_stream_type.is_none()
        {
            output.video_stream_type = Some(VideoStreamType::Normal);
        }
    }

    let schema_name = schema.map_or("", |s| s.name);
    // ColorMode 布局按机型分三组：
    // 1) wab530 / wab520 / wab521（及带 StreamMetaOfCamera 子消息的 oq102）：StreamMeta.2.4
    // 2) wab140 / wab234 / wab341 / wmb261：StreamMeta.2.3
    // 3) oq101 / oqb101 / acb203 / acb204 / hgb212 / assemble：StreamMeta.4
    match schema_name {
        "wab530" | "wab520" | "wab521" => {
            if let Some(cam_stream) = fields::bytes(&stream, 2) {
                let cs = decode_fields(cam_stream)?;
                if let Some(cm) = nested_varint(&cs, 4)? {
                    output.color_mode = Some(ColorMode::from_raw(cm as u32));
                }
            }
        }
        "wab140" | "wab234" | "wab341" | "wmb261" => {
            if let Some(cam_stream) = fields::bytes(&stream, 2) {
                let cs = decode_fields(cam_stream)?;
                if let Some(cm) = nested_varint(&cs, 3)? {
                    output.color_mode = Some(ColorMode::from_raw(cm as u32));
                }
            }
        }
        "oq102" => {
            if let Some(cam_stream) = fields::bytes(&stream, 2) {
                let cs = decode_fields(cam_stream)?;
                if let Some(cm) = nested_varint(&cs, 4)? {
                    output.color_mode = Some(ColorMode::from_raw(cm as u32));
                }
            } else if fields::bytes(&stream, 6).is_some() {
                if let Some(cm) = nested_varint(&stream, 4)? {
                    output.color_mode = Some(ColorMode::from_raw(cm as u32));
                }
            }
        }
        "oq101" | "oqb101" | "acb203" | "acb204" | "hgb212" | "assemble" => {
            if let Some(cm) = nested_varint(&stream, 4)? {
                output.color_mode = Some(ColorMode::from_raw(cm as u32));
            }
        }
        _ => {}
    }

    // ExtriLensMode 与 ShadingCalibModeNum 紧随 pano_dewarp_params 之后：
    // - 当 pano_dewarp_params 在字段 6（oq101/oqb101/assemble）时：extri_lens_mode=7, shading_calib_mode_num=8；
    // - 当 pano_dewarp_params 在字段 5（wab530/oq102）时：extri_lens_mode=6。
    if matches!(
        schema_name,
        "oq101" | "oqb101" | "oq102" | "wab530" | "assemble"
    ) {
        if fields::bytes(&stream, 6).is_some() && matches!(schema_name, "oq101" | "oqb101" | "assemble") {
            if let Some(mode) = nested_varint(&stream, 7)? {
                output.extri_lens_mode = Some(ExtriLensMode::from_raw(mode as u32));
            }
            if let Some(shading) = nested_varint(&stream, 8)? {
                output.shading_calib_mode_num = Some(shading as u32);
            }
        } else if fields::bytes(&stream, 5).is_some() {
            if let Some(mode) = nested_varint(&stream, 6)? {
                output.extri_lens_mode = Some(ExtriLensMode::from_raw(mode as u32));
            }
            if matches!(schema_name, "oq101" | "oqb101") {
                if let Some(shading) = nested_varint(&stream, 7)? {
                    output.shading_calib_mode_num = Some(shading as u32);
                }
            }
        }
    }
    Ok(())
}

/// 姿态的丰富程度。用来在推断布局时择优，也用来决定这一帧值不值得保留：得分为零
/// 的帧没有任何姿态，留着只会占位置。
#[must_use]
pub fn attitude_score(frame: &ImuFrame) -> usize {
    [
        &frame.attitude_after_fusion,
        &frame.multi_current,
        &frame.multi_previous,
        &frame.multi_next,
    ]
    .into_iter()
    .flatten()
    // 每存在一组记 1000，再加上它的四元数个数：先比"有几组"，同样多时才比"每组多密"。
    .map(|attitude| 1000 + attitude.imu_to_world.len())
    .sum()
}

/// 把一个样本的流级元数据合并进累积结果。
pub fn merge_stream_metadata(destination: &mut StreamMetadata, candidate: &StreamMetadata) {
    if let Some(cm) = candidate.color_mode {
        if destination.color_mode.is_none()
            || (destination.color_mode == Some(ColorMode::Default) && cm != ColorMode::Default)
        {
            destination.color_mode = Some(cm);
        }
    }
    if let Some(extri) = candidate.extri_lens_mode {
        if destination.extri_lens_mode.is_none()
            || (destination.extri_lens_mode == Some(ExtriLensMode::NativeRefine)
                && extri != ExtriLensMode::NativeRefine)
        {
            destination.extri_lens_mode = Some(extri);
        }
    }
    if let Some(shading) = candidate.shading_calib_mode_num {
        if destination.shading_calib_mode_num.is_none_or(|cur| cur == 0) {
            destination.shading_calib_mode_num = Some(shading);
        }
    }
    if let Some(vst) = candidate.video_stream_type {
        if destination.video_stream_type.is_none()
            || (destination.video_stream_type == Some(VideoStreamType::Normal)
                && vst != VideoStreamType::Normal)
        {
            destination.video_stream_type = Some(vst);
        }
    }
    if candidate.stream_resolution.is_some() && destination.stream_resolution.is_none() {
        destination.stream_resolution = candidate.stream_resolution;
    }
}

/// 把一个样本的片段常量并进累积结果。
///
/// # Errors
///
/// 字符串或标量常量冲突时返回 [`ErrorCode::InvalidFormat`]。
pub fn merge_clip_metadata(destination: &mut ClipMetadata, candidate: &ClipMetadata) -> Status {
    let strings = [
        (
            "proto 文件名",
            &mut destination.proto_file_name,
            &candidate.proto_file_name,
        ),
        (
            "库 proto 版本",
            &mut destination.library_proto_version,
            &candidate.library_proto_version,
        ),
        (
            "产品 proto 版本",
            &mut destination.product_proto_version,
            &candidate.product_proto_version,
        ),
        (
            "产品名",
            &mut destination.product_name,
            &candidate.product_name,
        ),
    ];
    for (label, target, source) in strings {
        if source.is_empty() {
            continue;
        }
        if !target.is_empty() && target != source {
            return Err(malformed(format!("样本声明了冲突的{label}")));
        }
        target.clone_from(source);
    }

    if let Some(value) = candidate.readout_time {
        merge_scalar(&mut destination.readout_time, value, "读出时间")?;
    }
    if let Some(value) = candidate.sensor_direction {
        merge_scalar(
            &mut destination.sensor_direction,
            value,
            "读出方向",
        )?;
    }
    if let Some(value) = candidate.imu_sampling_rate {
        merge_scalar(&mut destination.imu_sampling_rate, value, "IMU 采样率")?;
    }
    if let Some(value) = candidate.itd_value {
        merge_scalar(&mut destination.itd_value, value, "ITD")?;
    }
    if let Some(value) = candidate.lro_value {
        merge_scalar(&mut destination.lro_value, value, "LRO")?;
    }
    // 帧率与分辨率直接覆盖，与解析时一致。
    if candidate.sensor_frame_rate.is_some() {
        destination.sensor_frame_rate = candidate.sensor_frame_rate;
    }
    if candidate.sensor_width.is_some() {
        destination.sensor_width = candidate.sensor_width;
    }
    if candidate.sensor_height.is_some() {
        destination.sensor_height = candidate.sensor_height;
    }
    if candidate.sensor_active_physical_size_um.is_some()
        && destination.sensor_active_physical_size_um.is_none()
    {
        destination.sensor_active_physical_size_um = candidate.sensor_active_physical_size_um;
    }
    if let Some(yltm) = candidate.yltm_enable {
        if destination.yltm_enable.is_none() || yltm {
            destination.yltm_enable = Some(yltm);
        }
    }
    if destination.legacy_distortion_coefficients.is_empty()
        && !candidate.legacy_distortion_coefficients.is_empty()
    {
        destination
            .legacy_distortion_coefficients
            .clone_from(&candidate.legacy_distortion_coefficients);
    }
    Ok(())
}

/// 解一个 `ProductMeta` 样本。`schema` 为 `None` 时按结构推断 IMU 布局。
///
/// # Errors
///
/// 线格式损坏、片段常量冲突时返回 [`ErrorCode::InvalidFormat`]；曝光向量过长时
/// 返回 [`ErrorCode::OutOfBounds`]。
pub fn parse_product_sample(
    sample: &[u8],
    schema: Option<&MetadataSchema>,
    track: usize,
    sample_index: usize,
) -> Result<SampleContents> {
    let product = decode_fields(sample)?;
    let mut out = SampleContents::default();
    for clip in fields::all_bytes(&product, 1) {
        parse_clip(clip, schema, &mut out.clip)?;
    }
    for stream in fields::all_bytes(&product, 2) {
        let mut sm = StreamMetadata::default();
        parse_stream(stream, schema, &mut sm)?;
        merge_stream_metadata(&mut out.stream, &sm);
    }

    for payload in fields::all_bytes(&product, 3) {
        let mut frame = ImuFrame {
            metadata_track: track,
            metadata_sample: sample_index,
            ..ImuFrame::default()
        };
        match schema {
            Some(schema) => parse_frame_known(payload, schema, &mut frame)?,
            None => parse_frame_inferred(payload, &mut frame)?,
        }

        if let Some(active_um) = frame.sensor_active_physical_size_um {
            if out.clip.sensor_active_physical_size_um.is_none() {
                out.clip.sensor_active_physical_size_um = Some(active_um);
            }
        }
        if let Some(conf) = frame.underwater_confidence {
            out.max_underwater_confidence =
                Some(out.max_underwater_confidence.map_or(conf, |prev| prev.max(conf)));
        }
        if frame.is_in_water == Some(true) {
            out.in_water_detected = true;
        }

        if let Some(value) = frame.sensor_temperature {
            out.temperature_frames.push(SensorTemperatureFrame {
                frame_sequence: frame.frame_sequence,
                frame_timestamp: frame.frame_timestamp,
                stream_id: frame.stream_id,
                metadata_track: track,
                metadata_sample: sample_index,
                value,
            });
        }
        // 曝光记录要求帧头也在：没有帧头就无法把它挂到时间轴上。
        if frame.frame_header_present && frame.exposure_time_present {
            out.exposure_frames.push(ExposureFrame {
                frame_sequence: frame.frame_sequence,
                frame_timestamp: frame.frame_timestamp,
                stream_id: frame.stream_id,
                metadata_track: track,
                metadata_sample: sample_index,
                exposure_time: frame.exposure_time.clone(),
            });
        }
        if frame.frame_header_present && (frame.iso.is_some() || frame.adrc_gain.is_some()) {
            out.camera_exposure_frames.push(CameraExposureMetaFrame {
                frame_sequence: frame.frame_sequence,
                frame_timestamp: frame.frame_timestamp,
                stream_id: frame.stream_id,
                metadata_track: track,
                metadata_sample: sample_index,
                iso: frame.iso,
                adrc_gain: frame.adrc_gain,
            });
        }
        // 没有任何姿态的帧不保留。
        if attitude_score(&frame) != 0 {
            out.imu_frames.push(frame);
        }
    }
    Ok(out)
}
