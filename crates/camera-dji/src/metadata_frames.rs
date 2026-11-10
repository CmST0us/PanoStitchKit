// SPDX-License-Identifier: LicenseRef-Proprietary

//! djmd 样本里的片段常量与逐帧记录。
//!
//! 一个 `ProductMeta` 样本同时携带三类东西：整段不变的常量（IMU 采样率、读出时间、
//! 传感器分辨率）、逐帧的 IMU 姿态、以及逐帧的曝光与温度。它们在同一棵消息树里，
//! 所以一次遍历取出。
//!
//! 两处 presence 语义贯穿全文件，弄反了会静默改变结果：
//!
//! - **外层 message 有 presence，内层 proto3 标量没有。** 外层在就说明这一项有效；
//!   内层缺失时按生成代码 getter 的语义读成 0，而不是判成"这一项缺失"。相位 0 与
//!   "没有相位"是两件事。
//! - **片段常量会在多个样本里重复。** 空 wrapper 给出的 0 是占位，不能覆盖已经观察
//!   到的非零值；反过来后来的非零值应当替换早先的占位 0。两个不同的非零值才是
//!   容器冲突。
//!
//! schema 未知时按结构推断 IMU 布局：试几种候选，取姿态最多的那一种。这不是猜——
//! 推断结果只影响能读出多少姿态，读错字段号会得到零个。

use pano_core::math::Quaternion;
use pano_core::wire::{Field, FieldValue, decode_fields};
use pano_core::{Error, ErrorCode, Result, Status, domain};

use crate::fields;
use crate::metadata_schema::{AttitudeKind, MetadataSchema};

/// 曝光时间向量的上限。参考实现取 64；超出说明这不是曝光字段。
const MAXIMUM_EXPOSURE_ELEMENTS: usize = 64;

fn malformed(message: impl Into<String>) -> Error {
    Error::new(domain::CONTRACTS, ErrorCode::InvalidFormat, message)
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
    /// OQ101/OQB101 的 `FrameMetaOfCamera.sensor_temperature`（字段 16）。保留
    /// message presence：空的 `SensorTemperature` 消息表示 0 度。
    pub sensor_temperature: Option<f32>,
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
    /// 传感器宽。
    pub sensor_width: Option<u32>,
    /// 传感器高。
    pub sensor_height: Option<u32>,
}

/// 一个样本解出的全部内容。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SampleContents {
    /// 片段常量。
    pub clip: ClipMetadata,
    /// 至少有一组姿态的帧。
    pub imu_frames: Vec<ImuFrame>,
    /// 温度记录。
    pub temperature_frames: Vec<SensorTemperatureFrame>,
    /// 曝光记录。
    pub exposure_frames: Vec<ExposureFrame>,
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

fn parse_frame_exposure(
    frame: &[Field<'_>],
    exposure_field: u32,
    read_sensor_temperature: bool,
    output: &mut ImuFrame,
) -> Status {
    if exposure_field == 0 {
        return Ok(());
    }
    let Some(camera) = fields::bytes(frame, 2) else {
        return Ok(());
    };
    let camera_fields = decode_fields(camera)?;

    if read_sensor_temperature {
        if let Some(temperature) = fields::bytes(&camera_fields, 16) {
            let nested = decode_fields(temperature)?;
            // 空的 SensorTemperature 消息表示 0 度，不是"没有温度"。
            output.sensor_temperature = Some(fields::fixed32(&nested, 1).unwrap_or(0.0));
        }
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

fn parse_frame_known(data: &[u8], schema: &MetadataSchema, output: &mut ImuFrame) -> Status {
    let frame = decode_fields(data)?;
    parse_frame_header(&frame, output)?;
    // 只有 OQ101/OQB101 在相机消息里带传感器温度。
    let sensor_temperature = schema.name == "oq101" || schema.name == "oqb101";
    parse_frame_exposure(
        &frame,
        schema.camera_exposure_field,
        sensor_temperature,
        output,
    )?;
    let Some(imu) = fields::bytes(&frame, schema.imu_frame_field) else {
        return Ok(());
    };
    parse_imu_message(
        imu,
        ImuLayout {
            primary_field: schema.primary_attitude_field,
            primary_kind: schema.primary_kind,
            single_field: schema.single_attitude_field,
            vsync_field: schema.vsync_field,
        },
        output,
    )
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
///
/// 候选按"更具体在前"排列，但选的是**得分最高**的那个，不是第一个能解出东西的——
/// 读错字段号通常解出零个姿态，得分自然落后。
fn parse_frame_inferred(data: &[u8], output: &mut ImuFrame) -> Status {
    let frame = decode_fields(data)?;

    // 与参考实现一致：从默认帧开始，推断路径的输出不继承调用方预先填好的
    // metadata_track / metadata_sample。
    let mut base = ImuFrame::default();
    parse_frame_header(&frame, &mut base)?;
    // 曝光字段先试 4，没有再试 10：两种布局都出现过。
    parse_frame_exposure(&frame, 4, false, &mut base)?;
    if base.exposure_time.is_empty() {
        parse_frame_exposure(&frame, 10, false, &mut base)?;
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
        merge_scalar(&mut destination.sensor_direction, value, "读出方向")?;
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
        // 没有任何姿态的帧不保留。
        if attitude_score(&frame) != 0 {
            out.imu_frames.push(frame);
        }
    }
    Ok(out)
}
