// SPDX-License-Identifier: LicenseRef-Proprietary

//! 从一个 MP4/OSV 文件里读出 DJI 的全部元数据。
//!
//! 这是组装层：容器层找样本，线格式切字段，schema 认机型，前面几个模块各自解自己
//! 那部分。这里只负责把它们串起来，并处理**跨样本**才能确定的事——机型必须先认出来
//! 才能按正确的字段号解帧，而机型写在样本里。因此要走两遍：第一遍只认机型，第二遍
//! 才解内容。

use std::fs::File;
use std::io::{Seek, SeekFrom};
use std::path::Path;

use pano_container_isobmff::{
    FileSource, MemorySource, RandomAccessSource, find_samples, fourcc, read_sample,
};
use pano_core::profile::{Timeline, TimelineScope};
use pano_core::{Error, ErrorCode, Result, domain};

use crate::factory_calibration::{PanoramaCalibration, parse_panorama_calibration};
use crate::metadata_frames::{
    ClipMetadata, ExposureFrame, ImuFrame, SensorTemperatureFrame, merge_clip_metadata,
    parse_product_sample,
};
use crate::metadata_schema::{discover_schema, schema_for};

/// djmd 是主元数据轨，xtmd 是扩展轨。最多取两条——参考实现如此，多出来的是同一份
/// 数据的另一种封装。
const ACCEPTED_ENTRY_TYPES: [u32; 2] = [
    fourcc(b'd', b'j', b'm', b'd'),
    fourcc(b'x', b't', b'm', b'd'),
];
const MAXIMUM_METADATA_TRACKS: usize = 2;

fn malformed(message: impl Into<String>) -> Error {
    Error::new(domain::CONTRACTS, ErrorCode::InvalidFormat, message)
}

/// 一个文件的全部 DJI 元数据。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct VideoMetadata {
    /// 机型 schema 名。为空表示片段缺少 header，帧布局由结构推断。
    pub product_schema: String,
    /// 片段常量。
    pub clip: ClipMetadata,
    /// 出厂标定。
    pub calibration: Option<PanoramaCalibration>,
    /// master `DewarpParams` 字段 24，保留为原始 float。
    pub calibration_lens_model: Option<f32>,
    /// 被接受的元数据轨道数。
    pub track_count: usize,
    /// 容器里的轨道序号，按解析选中的顺序。
    pub track_indices: Vec<usize>,
    /// 样本总数。
    pub sample_count: usize,
    /// 至少有一组姿态的帧。
    pub imu_frames: Vec<ImuFrame>,
    /// 温度记录。
    pub temperature_frames: Vec<SensorTemperatureFrame>,
    /// 曝光记录。
    pub exposure_frames: Vec<ExposureFrame>,
    /// 部分机型（已确认 oq101/oq102）在进入增稳前会按传感器高度改写 ITD 的符号和值。
    /// wire 上的原值留在 `clip.itd_value` 供审计，实际采样必须用这一个——把 wire 值
    /// 直接当参数会让整条时间轴反向。
    pub eis_itd_value: Option<i32>,
}

fn parse_source<S: RandomAccessSource + ?Sized>(source: &S) -> Result<VideoMetadata> {
    if source.size() < 8 {
        return Err(malformed("文件太短，不可能是 ISO BMFF"));
    }
    let mut index_phase = TimelineScope::new("metadata.index", Timeline::current(), 0);
    let samples = find_samples(source, &ACCEPTED_ENTRY_TYPES, MAXIMUM_METADATA_TRACKS)?;
    index_phase.finish();

    let mut payload_phase = TimelineScope::new("metadata.payloads", Timeline::current(), 0);
    let mut out = VideoMetadata {
        track_count: samples.track_count,
        sample_count: samples.samples.len(),
        ..VideoMetadata::default()
    };
    for reference in &samples.samples {
        if out.track_indices.last() != Some(&reference.track) {
            out.track_indices.push(reference.track);
        }
    }

    // 第一遍：只认机型。帧的字段号取决于它，所以必须先定下来。
    let mut payloads = Vec::with_capacity(samples.samples.len());
    for reference in &samples.samples {
        let bytes = read_sample(source, reference)?;
        let name = discover_schema(&bytes)?;
        payloads.push(bytes);
        if name.is_empty() {
            continue;
        }
        // 两条轨道声明不同机型说明容器被拼接过，整份文件不可信。
        if !out.product_schema.is_empty() && out.product_schema != name {
            return Err(malformed("元数据轨道声明了互相冲突的机型"));
        }
        out.product_schema = name;
    }
    payload_phase.finish();

    let _parse_phase = TimelineScope::new("metadata.parse", Timeline::current(), 0);
    // 第二遍：按机型解内容。schema 为 None 时帧解析走结构推断。
    let schema = schema_for(&out.product_schema);
    for (payload, reference) in payloads.iter().zip(&samples.samples) {
        if out.calibration.is_none() {
            if let Some(calibration) = parse_panorama_calibration(payload, &out.product_schema)? {
                out.calibration_lens_model = Some(calibration.lens_model);
                out.calibration = Some(calibration);
            }
        }

        let sample = parse_product_sample(payload, schema, reference.track, reference.sample)?;
        merge_clip_metadata(&mut out.clip, &sample.clip)?;
        out.imu_frames.extend(sample.imu_frames);
        out.temperature_frames.extend(sample.temperature_frames);
        out.exposure_frames.extend(sample.exposure_frames);
    }

    // oq101/oqb101/oq102 的 ProductMeta ITD 在 wire 上常为负值（实机 8K 素材为 -275），
    // 增稳构造时按传感器高度映射真正参与采样的正值；其余分辨率优先采用 wire 绝对值，
    // 缺失时按高/低分辨率档位回退，避免 6K（3000）/ 5.7K（2880）等合法素材被拒绝。
    if matches!(out.product_schema.as_str(), "oq101" | "oqb101" | "oq102") {
        let wire_abs = out
            .clip
            .itd_value
            .filter(|&value| value != 0)
            .map(i32::wrapping_abs);
        out.eis_itd_value = match out.clip.sensor_height {
            Some(3840) => Some(275),
            Some(1920) => Some(267),
            Some(height) if height > 0 => wire_abs.or(Some(if height >= 2400 { 275 } else { 267 })),
            _ => wire_abs,
        };
    }
    Ok(out)
}

/// 从内存中的整份文件读元数据。
///
/// # Errors
///
/// 输入为空返回 [`ErrorCode::InvalidArgument`]；容器或元数据损坏、机型冲突返回
/// [`ErrorCode::InvalidFormat`]；没有元数据轨道返回 [`ErrorCode::Unsupported`]。
pub fn parse_video_metadata(data: &[u8]) -> Result<VideoMetadata> {
    if data.is_empty() {
        return Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::InvalidArgument,
            "元数据输入为空",
        ));
    }
    parse_source(&MemorySource::new(data))
}

/// 从文件读元数据。
///
/// # Errors
///
/// 打开或定位失败返回 [`ErrorCode::IoError`]；其余同 [`parse_video_metadata`]。
pub fn read_video_metadata(path: impl AsRef<Path>) -> Result<VideoMetadata> {
    let path = path.as_ref();
    let mut file = File::open(path).map_err(|_| {
        Error::new(
            domain::CONTRACTS,
            ErrorCode::IoError,
            format!("无法打开视频：{}", path.display()),
        )
    })?;
    let size = file
        .seek(SeekFrom::End(0))
        .and_then(|size| file.seek(SeekFrom::Start(0)).map(|_| size))
        .map_err(|_| {
            Error::new(
                domain::CONTRACTS,
                ErrorCode::IoError,
                format!("无法确定视频大小：{}", path.display()),
            )
        })?;
    parse_source(&FileSource::new(file, size))
}
