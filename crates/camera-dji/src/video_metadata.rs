// SPDX-License-Identifier: LicenseRef-Proprietary

//! 从一个或多个连续分段 MP4/OSV 文件里读出 DJI 的全部元数据。
//!
//! 这是组装层：容器层找样本，线格式切字段，schema 认机型，前面几个模块各自解自己
//! 那部分。这里负责把它们串起来，并处理**跨样本**才能确定的兼容性逻辑：
//! - 全部 12 组 `PanoDewarpParams` 标定槽位的解析与根据 `ExtriLensMode` / 水下状态自动选型；
//! - `ClipMeta.sensor_res` 缺失时按 `DewarpParams` / `VideoStreamMeta` 尺寸回退；
//! - 旧版 `ClipMeta.distortion_coefficients` 向空径向系数槽位迁移；
//! - `oq101/oqb101/oq102` 与 `wab530`（DJI Avata 360）各自的 `eis_itd_value` 单位语义；
//! - 循环录影 / 多分段章节（`_001.OSV`, `_002.OSV`）元数据时间轴无缝拼接。

use std::fs::File;
use std::io::{Seek, SeekFrom};
use std::path::{Path, PathBuf};

use pano_container_isobmff::{
    FileSource, MemorySource, RandomAccessSource, find_samples, fourcc, read_sample,
};
use pano_core::profile::{Timeline, TimelineScope};
use pano_core::{Error, ErrorCode, Result, domain};

use crate::factory_calibration::{
    CalibrationSlot, PanoramaCalibration, PanoramaCalibrationSet, parse_panorama_calibration_set,
};
use crate::metadata_frames::{
    CameraExposureMetaFrame, ClipMetadata, ColorMode, ExposureFrame, ExtriLensMode, ImuFrame,
    SensorTemperatureFrame, StreamMetadata, VideoStreamType, merge_clip_metadata,
    merge_stream_metadata, parse_product_sample,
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
    /// 流级拍摄模式（色彩模式、外参配件模式、LSC 标定、视频流类型）。
    pub stream: StreamMetadata,
    /// 当前激活的双目光学标定（默认根据 `ExtriLensMode` 与入水状态自动选定）。
    pub calibration: Option<PanoramaCalibration>,
    /// 上层或自动策略请求的光学标定槽位（用于判断固件缺失专用配件槽位时是否回退启用 `pano_lens_type` 折射表）。
    pub requested_calibration_slot: Option<CalibrationSlot>,
    /// 当前实际激活的光学标定槽位。
    pub active_calibration_slot: Option<CalibrationSlot>,
    /// `PanoDewarpParams` 中包含的全部 12 组可选标定集合。
    pub calibration_set: Option<PanoramaCalibrationSet>,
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
    /// 逐帧 ISO / ADRC 曝光增益记录（供导出降噪使用）。
    pub camera_exposure_frames: Vec<CameraExposureMetaFrame>,
    /// 增稳采样使用的 ITD 值（`oq101/oq102` 为按传感器高度映射的正值，`wab530` 为原始有符号 `1/32000s` 单位）。
    pub eis_itd_value: Option<i32>,
    /// 全片观察到的最大水下置信度（0..=100）。
    pub max_underwater_confidence: Option<u32>,
    /// 气压计或水下检测是否确认入水。
    pub in_water_detected: bool,
}

impl VideoMetadata {
    /// Detect the Avata 360 family, including single-track derivatives with preserved camera names.
    #[must_use]
    pub fn is_avata_360(&self) -> bool {
        self.product_schema == "wab530"
            || self
                .clip
                .product_name
                .to_ascii_lowercase()
                .contains("avata 360")
    }

    /// 机内记录的色彩模式快捷读取。
    #[must_use]
    pub fn color_mode(&self) -> Option<ColorMode> {
        self.stream.color_mode
    }

    /// 机内记录的镜头配件模式快捷读取。
    #[must_use]
    pub fn extri_lens_mode(&self) -> Option<ExtriLensMode> {
        self.stream.extri_lens_mode
    }

    /// 视频流录制类型（`Normal` / `Timelapse` / `LoopRecord` 等）。
    #[must_use]
    pub fn video_stream_type(&self) -> Option<VideoStreamType> {
        self.stream.video_stream_type
    }

    /// 阴影标定（Lens Shading Calibration）是否有效：对齐 DJI Studio `MetaCollector::judgeLscCalib`
    /// 规则 `(shading_calib_mode_num & !2) == 8`（即模式 `8` 或 `10`）。
    #[must_use]
    pub fn lsc_calibrated(&self) -> bool {
        self.stream
            .shading_calib_mode_num
            .is_some_and(|n| (n & !2) == 8)
    }

    /// 根据机内 `ExtriLensMode`、水下置信度、气压计与 `library_proto_version` 推导推荐的光学标定槽位。
    ///
    /// 对齐 DJI Studio `MetaAsyncWorker::buildMetaHelperOut0`：
    /// - 保护镜 / 潜水壳模式优先请求对应配件槽位；
    /// - 裸机模式下，`oq101/oqb101` 若 `library_proto_version < 02.01.07` 采用 `NativeRefine`，
    ///   否则（`>= 02.01.07` 或新机型）优先采用 `1.1m` 标准拼接距离（缺槽位时自动按 `1.1m -> Far -> NativeRefine` 回退）。
    #[must_use]
    pub fn recommended_calibration_slot(&self) -> CalibrationSlot {
        match self.stream.extri_lens_mode {
            Some(ExtriLensMode::LensGuards) => CalibrationSlot::LensGuards,
            Some(ExtriLensMode::WaterProofUnderWater) => {
                if !self.in_water_detected
                    && self.max_underwater_confidence == Some(0)
                    && self
                        .calibration_set
                        .as_ref()
                        .and_then(|s| s.get(CalibrationSlot::WaterProofAboveWater))
                        .is_some()
                {
                    CalibrationSlot::WaterProofAboveWater
                } else {
                    CalibrationSlot::WaterProofUnderWater
                }
            }
            _ => {
                if self.in_water_detected
                    || self.max_underwater_confidence.is_some_and(|c| c >= 60)
                {
                    CalibrationSlot::WaterProofUnderWater
                } else if self.uses_legacy_pre_020107_bare_slot() {
                    CalibrationSlot::NativeRefine
                } else {
                    CalibrationSlot::Distance1_1m
                }
            }
        }
    }

    fn uses_legacy_pre_020107_bare_slot(&self) -> bool {
        if !matches!(self.product_schema.as_str(), "oq101" | "oqb101") {
            return false;
        }
        let ver = self.clip.library_proto_version.trim();
        if ver.is_empty() {
            return false;
        }
        let mut parts = [0u32; 3];
        let mut count = 0usize;
        for seg in ver.split('.') {
            if count >= 3 {
                break;
            }
            let Ok(num) = seg.trim().parse::<u32>() else {
                return false;
            };
            parts[count] = num;
            count += 1;
        }
        count > 0 && (parts[0], parts[1], parts[2]) < (2, 1, 7)
    }

    /// 返回 EIS 网格构建所需的配件折射表编号（`pano_lens_type`：`0`=无附加表，`1`=保护镜，`2`=潜水壳水上，`3`=潜水壳水下）。
    ///
    /// 对齐 DJI Studio `CreateLegacyPanoContext` 与 `MetaAsyncWorker`：
    /// - 当固件在 `PanoDewarpParams` 中已提供该配件专属标定槽位时返回 `0`（避免双重折射修正）；
    /// - 当固件未填配件专属槽位（如量产 Osmo 360 字段 `5..10` `fx=0` 回退至 `NativeRefine`）时，返回 `1/2/3` 启用对应射线折射表。
    #[must_use]
    pub fn effective_pano_lens_type(&self) -> i32 {
        let Some(req) = self.requested_calibration_slot else {
            return 0;
        };
        if self.active_calibration_slot == Some(req) {
            return 0;
        }
        match req {
            CalibrationSlot::LensGuards => 1,
            CalibrationSlot::WaterProofAboveWater => 2,
            CalibrationSlot::WaterProofUnderWater => 3,
            _ => 0,
        }
    }

    /// 切换当前激活的光学标定槽位（若该槽位未在固件写入则自动回退），返回实际生效的槽位。
    pub fn select_calibration_slot(&mut self, requested: CalibrationSlot) -> Option<CalibrationSlot> {
        self.requested_calibration_slot = Some(requested);
        let set = self.calibration_set.as_ref()?;
        let (resolved_slot, calib) = set.resolve_or_fallback(requested)?;
        let cloned = calib.clone();
        self.calibration_lens_model = Some(cloned.lens_model);
        self.calibration = Some(cloned);
        self.active_calibration_slot = Some(resolved_slot);
        Some(resolved_slot)
    }

    /// 返回切换为指定光学标定槽位后的副本与实际生效槽位。
    #[must_use]
    pub fn with_calibration_slot(&self, requested: CalibrationSlot) -> (Option<CalibrationSlot>, Self) {
        let mut copy = self.clone();
        let actual = copy.select_calibration_slot(requested);
        (actual, copy)
    }

    /// 按帧序号读取该帧记录的 `(ISO, ADRC Gain)`（优先主视频流记录，超出末尾时取末帧回退）。
    #[must_use]
    pub fn frame_iso_and_adrc(&self, frame_index: usize) -> (Option<f32>, Option<f32>) {
        if !self.camera_exposure_frames.is_empty() {
            let seq = frame_index as u64;
            if let Some(hit) = self
                .camera_exposure_frames
                .get(frame_index)
                .filter(|f| f.frame_sequence == seq)
            {
                return (hit.iso, hit.adrc_gain);
            }
            if let Ok(idx) = self
                .camera_exposure_frames
                .binary_search_by_key(&seq, |f| f.frame_sequence)
            {
                let hit = &self.camera_exposure_frames[idx];
                return (hit.iso, hit.adrc_gain);
            }
            let clamped =
                &self.camera_exposure_frames[frame_index.min(self.camera_exposure_frames.len() - 1)];
            return (clamped.iso, clamped.adrc_gain);
        }
        if let Some(imu) = self.imu_frames.get(frame_index).or_else(|| self.imu_frames.last()) {
            return (imu.iso, imu.adrc_gain);
        }
        (None, None)
    }
}

fn finalize_metadata(out: &mut VideoMetadata) {
    // 1. 旧版畸变系数回退迁移（对齐 DJI Studio MetaCollector）
    if !out.clip.legacy_distortion_coefficients.is_empty() {
        if let Some(set) = out.calibration_set.as_mut() {
            set.apply_legacy_distortion_fallback(&out.clip.legacy_distortion_coefficients);
        }
    }

    // 2. 按机内配件与水下检测状态自动激活对应光学标定槽位
    let preferred_slot = out.recommended_calibration_slot();
    let _ = out.select_calibration_slot(preferred_slot);

    // 3. 传感器像素分辨率缺失时的两级回退：优先 VideoStreamMeta 分辨率，其次出厂标定尺寸
    if out.clip.sensor_width.is_none() || out.clip.sensor_height.is_none() {
        if let Some((sw, sh)) = out.stream.stream_resolution {
            if out.clip.sensor_width.is_none() {
                out.clip.sensor_width = Some(sw);
            }
            if out.clip.sensor_height.is_none() {
                out.clip.sensor_height = Some(sh);
            }
        } else if let Some(cal) = out.calibration.as_ref() {
            if cal.master.image_width >= 2 && cal.master.image_height >= 2 {
                if out.clip.sensor_width.is_none() {
                    out.clip.sensor_width = Some(u32::from(cal.master.image_width));
                }
                if out.clip.sensor_height.is_none() {
                    out.clip.sensor_height = Some(u32::from(cal.master.image_height));
                }
            }
        }
    }

    // 4. 按产品家族计算增稳采样 ITD：
    // - oq101/oqb101/oq102/assemble：wire 常为负值（如 -275），增稳采样使用 125µs 刻度的正值；
    // - wab530（53.0.0 / DJI Avata 360）：`slice_sampling` 的 `special_product` 分支内部执行
    //   `-itd_value - correction`（单位 1/32000s），因此必须原样保留有符号 `clip.itd_value`。
    match out.product_schema.as_str() {
        "oq101" | "oqb101" | "oq102" | "assemble" => {
            let wire_abs = out
                .clip
                .itd_value
                .filter(|&value| value != 0)
                .map(i32::wrapping_abs);
            out.eis_itd_value = match out.clip.sensor_height {
                Some(3840) => Some(275),
                Some(1920) => Some(267),
                Some(height) if height > 0 => {
                    wire_abs.or(Some(if height >= 2400 { 275 } else { 267 }))
                }
                _ => wire_abs,
            };
        }
        "wab530" => {
            out.eis_itd_value = out.clip.itd_value;
        }
        _ => {}
    }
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
        if out.calibration_set.is_none() {
            if let Some(set) = parse_panorama_calibration_set(payload, &out.product_schema)? {
                out.calibration_set = Some(set);
            }
        }

        let sample = parse_product_sample(payload, schema, reference.track, reference.sample)?;
        merge_clip_metadata(&mut out.clip, &sample.clip)?;
        merge_stream_metadata(&mut out.stream, &sample.stream);
        if let Some(conf) = sample.max_underwater_confidence {
            out.max_underwater_confidence =
                Some(out.max_underwater_confidence.map_or(conf, |prev| prev.max(conf)));
        }
        if sample.in_water_detected {
            out.in_water_detected = true;
        }
        out.imu_frames.extend(sample.imu_frames);
        out.temperature_frames.extend(sample.temperature_frames);
        out.exposure_frames.extend(sample.exposure_frames);
        out.camera_exposure_frames
            .extend(sample.camera_exposure_frames);
    }

    finalize_metadata(&mut out);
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

fn read_single_file_metadata(path: &Path) -> Result<VideoMetadata> {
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

/// 读取并无缝串联多个分段章节文件（如循环录影 `_001.OSV`, `_002.OSV`）的 DJI 视频元数据。
///
/// 第 0 段提供出厂标定与基础头部；后续分段的 `imu_frames`、`temperature_frames` 与
/// `exposure_frames` 按各自轨道归属与单调帧序号/时间戳顺延拼接。
///
/// # Errors
///
/// `paths` 为空返回 [`ErrorCode::InvalidArgument`]；分段间机型冲突或读取失败返回对应错误。
pub fn read_video_metadata_segments<P: AsRef<Path>>(paths: &[P]) -> Result<VideoMetadata> {
    let Some((first, rest)) = paths.split_first() else {
        return Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::InvalidArgument,
            "分段元数据路径列表不能为空",
        ));
    };
    let mut combined = read_single_file_metadata(first.as_ref())?;
    if rest.is_empty() {
        return Ok(combined);
    }

    let step_us: u64 = combined
        .clip
        .sensor_frame_rate
        .filter(|&fps| fps > 0.5)
        .map_or(33_367, |fps| (1_000_000.0 / f64::from(fps)).round() as u64);

    for seg_path in rest {
        let seg = read_single_file_metadata(seg_path.as_ref())?;
        if !combined.product_schema.is_empty()
            && !seg.product_schema.is_empty()
            && combined.product_schema != seg.product_schema
        {
            return Err(malformed("循环录影分段间声明了冲突的产品机型"));
        }
        merge_stream_metadata(&mut combined.stream, &seg.stream);
        if let Some(conf) = seg.max_underwater_confidence {
            combined.max_underwater_confidence = Some(
                combined
                    .max_underwater_confidence
                    .map_or(conf, |p| p.max(conf)),
            );
        }
        if seg.in_water_detected {
            combined.in_water_detected = true;
        }
        combined.sample_count += seg.sample_count;

        let seq_base = combined
            .imu_frames
            .last()
            .map_or(0, |f| f.frame_sequence.saturating_add(1));
        let ts_base = combined
            .imu_frames
            .last()
            .map_or(0, |f| f.frame_timestamp.saturating_add(step_us));
        let seg_first_ts = seg.imu_frames.first().map_or(0, |f| f.frame_timestamp);

        for mut f in seg.imu_frames {
            if f.frame_sequence < seq_base {
                f.frame_sequence = seq_base.saturating_add(f.frame_sequence);
            }
            if f.frame_timestamp <= ts_base {
                f.frame_timestamp = ts_base.saturating_add(f.frame_timestamp.saturating_sub(seg_first_ts));
            }
            combined.imu_frames.push(f);
        }
        for mut t in seg.temperature_frames {
            if t.frame_sequence < seq_base {
                t.frame_sequence = seq_base.saturating_add(t.frame_sequence);
            }
            if t.frame_timestamp <= ts_base {
                t.frame_timestamp = ts_base.saturating_add(t.frame_timestamp.saturating_sub(seg_first_ts));
            }
            combined.temperature_frames.push(t);
        }
        for mut e in seg.exposure_frames {
            if e.frame_sequence < seq_base {
                e.frame_sequence = seq_base.saturating_add(e.frame_sequence);
            }
            if e.frame_timestamp <= ts_base {
                e.frame_timestamp = ts_base.saturating_add(e.frame_timestamp.saturating_sub(seg_first_ts));
            }
            combined.exposure_frames.push(e);
        }
        for mut ce in seg.camera_exposure_frames {
            if ce.frame_sequence < seq_base {
                ce.frame_sequence = seq_base.saturating_add(ce.frame_sequence);
            }
            if ce.frame_timestamp <= ts_base {
                ce.frame_timestamp =
                    ts_base.saturating_add(ce.frame_timestamp.saturating_sub(seg_first_ts));
            }
            combined.camera_exposure_frames.push(ce);
        }
    }
    finalize_metadata(&mut combined);
    Ok(combined)
}

/// 识别同目录下的 DJI 分段/循环录影连续章节文件（如 `DJI_20250801120000_0001_D_001.OSV`、`..._002.OSV`）。
///
/// 若当前文件不属于多分段命名，或同目录仅存在单段文件，则返回仅包含 `path` 自身的单元素向量。
#[must_use]
pub fn discover_chapter_segments(path: &Path) -> Vec<PathBuf> {
    let single = || vec![path.to_path_buf()];
    let Some(parent) = path.parent() else {
        return single();
    };
    let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
        return single();
    };
    let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
        return single();
    };
    let Some((group_key, this_chapter)) = parse_dji_chapter_stem(stem) else {
        return single();
    };
    let dir_to_read = if parent.as_os_str().is_empty() {
        Path::new(".")
    } else {
        parent
    };
    let Ok(entries) = std::fs::read_dir(dir_to_read) else {
        return single();
    };

    let mut chapters: Vec<(u32, PathBuf)> = Vec::new();
    for entry in entries.flatten() {
        let p = entry.path();
        if !p.is_file() {
            continue;
        }
        let Some(p_ext) = p.extension().and_then(|e| e.to_str()) else {
            continue;
        };
        if !p_ext.eq_ignore_ascii_case(ext) {
            continue;
        }
        let Some(p_stem) = p.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };
        if let Some((k, ch)) = parse_dji_chapter_stem(p_stem) {
            if k == group_key {
                chapters.push((ch, p));
            }
        }
    }
    if chapters.len() <= 1 {
        return single();
    }
    chapters.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    chapters.dedup_by_key(|item| item.0);

    // 提取包含 `this_chapter` 的最长连续章节区间（防止中间缺段时把不相邻的章节强拼在一起）。
    let Some(pos) = chapters.iter().position(|(ch, _)| *ch == this_chapter) else {
        return single();
    };
    let mut start = pos;
    while start > 0 && chapters[start - 1].0 + 1 == chapters[start].0 {
        start -= 1;
    }
    let mut end = pos;
    while end + 1 < chapters.len() && chapters[end].0 + 1 == chapters[end + 1].0 {
        end += 1;
    }
    if start == end {
        return single();
    }
    chapters[start..=end].iter().map(|(_, p)| p.clone()).collect()
}

/// 解析 DJI 分段章节文件名主干，返回 `(会话分组键, 章节号)`。
///
/// 兼容两种实机分段命名：
/// 1. `DJI_YYYYMMDDHHMMSS_XXXX_D_NNN` / `CAM_YYYYMMDDHHMMSS_XXXX_D_NNN`（跨段时时间戳可能递增，但 `XXXX_D` 录制序号不变）；
/// 2. `<任意前缀>_NNN`（`NNN` 为 3 位十进制章节号 `001..=999`，且前一段含 `_D` 或 `_S` 标记）。
fn parse_dji_chapter_stem(stem: &str) -> Option<(String, u32)> {
    let parts: Vec<&str> = stem.split('_').collect();
    if parts.len() >= 5 {
        let prefix = parts[0];
        let ts = parts[1];
        let clip_no = parts[2];
        let tag = parts[3];
        let chap_str = parts[4];
        if (prefix.eq_ignore_ascii_case("DJI") || prefix.eq_ignore_ascii_case("CAM"))
            && ts.len() == 14
            && ts.bytes().all(|b| b.is_ascii_digit())
            && clip_no.len() == 4
            && clip_no.bytes().all(|b| b.is_ascii_digit())
            && chap_str.len() == 3
            && chap_str.bytes().all(|b| b.is_ascii_digit())
            && parts.len() == 5
        {
            let chap: u32 = chap_str.parse().ok()?;
            if chap >= 1 {
                let key = format!(
                    "{}_{}_{}",
                    prefix.to_ascii_uppercase(),
                    clip_no,
                    tag.to_ascii_uppercase()
                );
                return Some((key, chap));
            }
        }
    }
    let (head, tail) = stem.rsplit_once('_')?;
    if tail.len() == 3
        && tail.bytes().all(|b| b.is_ascii_digit())
        && (head.ends_with("_D") || head.ends_with("_d") || head.ends_with("_S") || head.ends_with("_s"))
    {
        let chap: u32 = tail.parse().ok()?;
        if chap >= 1 {
            return Some((head.to_ascii_uppercase(), chap));
        }
    }
    None
}

/// 从文件读元数据（若同目录存在连续循环录影章节则自动串联整组元数据）。
///
/// # Errors
///
/// 打开或定位失败返回 [`ErrorCode::IoError`]；其余同 [`parse_video_metadata`]。
pub fn read_video_metadata(path: impl AsRef<Path>) -> Result<VideoMetadata> {
    let path = path.as_ref();
    let segments = discover_chapter_segments(path);
    read_video_metadata_segments(&segments)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_dji_loop_chapter_naming_even_when_timestamp_increments() {
        let a = parse_dji_chapter_stem("DJI_20260801120000_0007_D_001");
        let b = parse_dji_chapter_stem("DJI_20260801120500_0007_D_002");
        let other = parse_dji_chapter_stem("DJI_20260801121000_0008_D_001");
        let normal = parse_dji_chapter_stem("DJI_20260801120000_0007_D");
        assert_eq!(a, Some(("DJI_0007_D".to_string(), 1)));
        assert_eq!(b, Some(("DJI_0007_D".to_string(), 2)));
        assert_eq!(other, Some(("DJI_0008_D".to_string(), 1)));
        assert_eq!(normal, None);
    }

    #[test]
    fn lsc_calibration_bitmask_matches_dji_studio_rule() {
        let mut meta = VideoMetadata::default();
        assert!(!meta.lsc_calibrated());
        meta.stream.shading_calib_mode_num = Some(8);
        assert!(meta.lsc_calibrated());
        meta.stream.shading_calib_mode_num = Some(10);
        assert!(meta.lsc_calibrated());
        meta.stream.shading_calib_mode_num = Some(2);
        assert!(!meta.lsc_calibrated());
    }
}
