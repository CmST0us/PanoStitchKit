// SPDX-License-Identifier: LicenseRef-Proprietary

//! djmd 元数据的机型 schema。
//!
//! DJI 的每个产品用同一套 protobuf 线格式，但**字段号的含义按机型不同**：OQ102 的
//! clip 计时字段从 10..14 挪到了 8..12，WAB341 的 IMU 帧在字段 5 而不是 3。字段号
//! 是唯一能区分它们的东西——线格式本身不携带名字。
//!
//! schema 名从 clip header 里的 proto 文件名认出来。这是 DJI 自己写进流里的，比任何
//! 启发式都可靠——但它是**外部数据**，认不出来时返回空，不猜。

use pano_core::Result;
use pano_core::wire::decode_fields;

use crate::fields;

/// 姿态在流里的组织方式。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum AttitudeKind {
    /// 没有姿态字段。
    #[default]
    None,
    /// 单个姿态消息。
    Single,
    /// 每帧多条候选姿态，按可信度择一。
    Multi,
}

/// 一个机型的字段号布局。0 表示这个机型没有该字段。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MetadataSchema {
    /// schema 名。
    pub name: &'static str,
    /// 帧消息里 IMU 子消息的字段号。
    pub imu_frame_field: u32,
    /// IMU 消息里主姿态的字段号。
    pub primary_attitude_field: u32,
    /// 主姿态的组织方式。
    pub primary_kind: AttitudeKind,
    /// IMU 消息里单个姿态的字段号。
    pub single_attitude_field: u32,
    /// IMU 消息里 `ImuVsyncPos` 的字段号。
    pub vsync_field: u32,
    /// 相机消息里曝光时间的字段号。
    pub camera_exposure_field: u32,
    /// clip 里 IMU 采样率的字段号。
    pub clip_sampling_field: u32,
    /// clip 里传感器帧率的字段号。
    pub clip_sensor_fps_field: u32,
    /// clip 里 ITD 的字段号。
    pub clip_itd_field: u32,
    /// clip 里 LRO 的字段号。
    pub clip_lro_field: u32,
    /// clip 里传感器分辨率的字段号。
    pub clip_sensor_resolution_field: u32,
}

impl MetadataSchema {
    #[expect(
        clippy::too_many_arguments,
        reason = "与 C++ 表格逐列对应的 const 构造，便于逐行核对"
    )]
    const fn new(
        name: &'static str,
        imu: u32,
        primary: u32,
        kind: AttitudeKind,
        single: u32,
        vsync: u32,
        exposure: u32,
        sampling: u32,
        fps: u32,
        itd: u32,
        lro: u32,
        resolution: u32,
    ) -> Self {
        Self {
            name,
            imu_frame_field: imu,
            primary_attitude_field: primary,
            primary_kind: kind,
            single_attitude_field: single,
            vsync_field: vsync,
            camera_exposure_field: exposure,
            clip_sampling_field: sampling,
            clip_sensor_fps_field: fps,
            clip_itd_field: itd,
            clip_lro_field: lro,
            clip_sensor_resolution_field: resolution,
        }
    }
}

/// 顺序即匹配优先级：子串包含匹配，所以更长的名字必须排在它的前缀之前。目前表里
/// 没有互为前缀的名字，但新增时要守住这条。
const NAMES: [&str; 15] = [
    "acb202", "acb203", "acb204", "hgb212", "oq101", "oqb101", "oq102", "wab140", "wab234",
    "wab341", "wab520", "wab521", "wab530", "wmb261", "assemble",
];

const SCHEMAS: [MetadataSchema; 10] = [
    MetadataSchema::new(
        "acb203",
        3,
        2,
        AttitudeKind::Single,
        0,
        0,
        4,
        10,
        11,
        0,
        0,
        0,
    ),
    MetadataSchema::new(
        "acb204",
        3,
        2,
        AttitudeKind::Single,
        0,
        3,
        4,
        10,
        11,
        12,
        13,
        0,
    ),
    // Osmo 360 的 2.0.x ProductMeta 把文件名从 dvtm_oqb101.proto 改成了
    // dvtm_oq101.proto，但 clip/frame 的 wire 字段仍与 OQB101 相同。这条布局已用
    // DJI Studio 1.1.45 读过的真实双 djmd 轨素材逐字段核对。
    MetadataSchema::new(
        "oq101",
        3,
        2,
        AttitudeKind::Multi,
        0,
        3,
        4,
        10,
        11,
        12,
        13,
        14,
    ),
    MetadataSchema::new(
        "oqb101",
        3,
        2,
        AttitudeKind::Multi,
        0,
        3,
        4,
        10,
        11,
        12,
        13,
        14,
    ),
    // OQ102 2.1.6：clip 计时字段整体挪到 8..12；逐帧的 IMU 与曝光仍是普通双鱼眼布局。
    MetadataSchema::new(
        "oq102",
        3,
        2,
        AttitudeKind::Multi,
        0,
        3,
        4,
        8,
        9,
        10,
        11,
        12,
    ),
    MetadataSchema::new(
        "wab341",
        5,
        2,
        AttitudeKind::Single,
        0,
        3,
        10,
        0,
        0,
        0,
        0,
        0,
    ),
    MetadataSchema::new(
        "wab520",
        3,
        2,
        AttitudeKind::Single,
        0,
        0,
        4,
        10,
        11,
        12,
        13,
        0,
    ),
    MetadataSchema::new(
        "wab521",
        3,
        2,
        AttitudeKind::Single,
        0,
        0,
        4,
        10,
        11,
        12,
        13,
        0,
    ),
    MetadataSchema::new(
        "wab530",
        3,
        2,
        AttitudeKind::Multi,
        4,
        3,
        4,
        8,
        9,
        10,
        11,
        12,
    ),
    MetadataSchema::new(
        "assemble",
        5,
        2,
        AttitudeKind::Single,
        0,
        3,
        4,
        10,
        11,
        12,
        13,
        15,
    ),
];

/// 已知的 schema 名，按匹配优先级排列。
#[must_use]
pub fn known_schema_names() -> &'static [&'static str] {
    &NAMES
}

/// 从 proto 文件名认 schema。ASCII 大小写不敏感，认不出来返回空串。
///
/// 文件名来自流里的原始字节，不要求是 UTF-8。
#[must_use]
pub fn schema_from_proto_filename(filename: impl AsRef<[u8]>) -> String {
    let normalized = filename.as_ref().to_ascii_lowercase();
    NAMES
        .iter()
        .find(|name| {
            let needle = name.as_bytes();
            normalized
                .windows(needle.len())
                .any(|window| window == needle)
        })
        .map(|name| (*name).to_owned())
        .unwrap_or_default()
}

/// 找到该机型的字段布局；没有该机型时返回 `None`。
///
/// 有 schema 名不等于有布局——名字认得出、布局没收录是正常状态，那意味着这台设备
/// 的元数据本项目还读不了，而不是数据坏了。
#[must_use]
pub fn schema_for(name: &str) -> Option<&'static MetadataSchema> {
    SCHEMAS.iter().find(|schema| schema.name == name)
}

/// 从 `ProductMeta` 的字节流里认 schema。
///
/// 路径是 `ProductMeta.clip[*].header.protoFilename`。找不到时返回空串而不是报错：
/// 没有 header 的流是合法的（比如只带 IMU 的补充轨道），只是认不出机型。
///
/// # Errors
///
/// 线格式损坏时返回 [`pano_core::ErrorCode::InvalidFormat`] 或
/// [`pano_core::ErrorCode::Unsupported`]。
pub fn discover_schema(product_meta: &[u8]) -> Result<String> {
    let product = decode_fields(product_meta)?;
    // ProductMeta.clip 是字段 1，可重复。
    for clip_bytes in fields::all_bytes(&product, 1) {
        let clip = decode_fields(clip_bytes)?;
        let Some(header_bytes) = fields::bytes(&clip, 1) else {
            continue;
        };
        let header = decode_fields(header_bytes)?;
        let Some(filename) = fields::bytes(&header, 1) else {
            continue;
        };
        let candidate = schema_from_proto_filename(filename);
        // 第一个认得出的就采用，与参考实现一致。
        if !candidate.is_empty() {
            return Ok(candidate);
        }
    }
    Ok(String::new())
}
