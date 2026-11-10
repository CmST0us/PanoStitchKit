// SPDX-License-Identifier: LicenseRef-Proprietary

//! ISO/IEC 14496-15 的 `HEVCDecoderConfigurationRecord`（hvcC），以及
//! length-prefixed access unit 的边界校验。
//!
//! 这里没有任何平台依赖：不用 `FFmpeg`，不用 `VideoToolbox`，也不碰任何框架。
//! hvcC 是**容器与码流之间的描述**，谁来解码、谁来封装都不影响它的字节布局，
//! 所以它属于容器插件而不是某个编解码后端。
//!
//! 解析是**严格**的：错误的 reserved bits、截断、尾随字节、过大的 record、
//! NAL type 与所在 array 不一致，全部拒绝。宽松解析在这里没有价值——hvcC
//! 出错意味着上游的封装或编码器出错，静默接受只会把问题推到播放端。

use pano_core::{Error, ErrorCode, Result, Status, domain};

/// 一帧同步帧上的三个参数集。
///
/// VPS/SPS/PPS 是 HEVC 的概念，与具体编解码后端无关。放在这里，编解码
/// provider 引用它，而不是反过来让容器去依赖某个平台的编解码模块。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParameterSets {
    /// VPS NAL，不含起始码与长度前缀。
    pub vps: Vec<u8>,
    /// SPS NAL，不含起始码与长度前缀。
    pub sps: Vec<u8>,
    /// PPS NAL，不含起始码与长度前缀。
    pub pps: Vec<u8>,
    /// 样本内 NAL 长度字段的字节数。
    pub nal_length_size: u8,
}

impl Default for ParameterSets {
    fn default() -> Self {
        Self {
            vps: Vec::new(),
            sps: Vec::new(),
            pps: Vec::new(),
            nal_length_size: 4,
        }
    }
}

/// hvcC 中的一个 NAL array。NAL 数据不含 Annex-B start code，也不含 sample 内的
/// 长度字段。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct NalArray {
    /// `array_completeness`。
    pub array_completeness: bool,
    /// 本 array 内所有 NAL 的 `nal_unit_type`。
    pub nal_unit_type: u8,
    /// NAL 列表，顺序与 record 一致。
    pub nal_units: Vec<Vec<u8>>,
}

/// 不依赖任何平台的 hvcC 表示。
///
/// 字段均保留原始 record 语义；builder 会重新生成规范要求的 reserved bits。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecoderConfigurationRecord {
    /// `general_profile_space`（2 位）。
    pub profile_space: u8,
    /// `general_tier_flag`。
    pub tier_flag: bool,
    /// `general_profile_idc`（5 位）。
    pub profile_idc: u8,
    /// `general_profile_compatibility_flags`。
    pub profile_compatibility_flags: u32,
    /// `general_constraint_indicator_flags`（48 位）。
    pub constraint_indicator_flags: [u8; 6],
    /// `general_level_idc`。
    pub level_idc: u8,
    /// `min_spatial_segmentation_idc`（12 位）。
    pub min_spatial_segmentation_idc: u16,
    /// `parallelismType`（2 位）。
    pub parallelism_type: u8,
    /// `chroma_format_idc`（2 位）。
    pub chroma_format_idc: u8,
    /// `bit_depth_luma_minus8`（3 位）。
    pub bit_depth_luma_minus8: u8,
    /// `bit_depth_chroma_minus8`（3 位）。
    pub bit_depth_chroma_minus8: u8,
    /// `avgFrameRate`。
    pub average_frame_rate: u16,
    /// `constantFrameRate`（2 位）。
    pub constant_frame_rate: u8,
    /// `numTemporalLayers`（3 位）。
    pub num_temporal_layers: u8,
    /// `temporalIdNested`。
    pub temporal_id_nested: bool,
    /// `lengthSizeMinusOne + 1`。
    pub nal_length_size: u8,
    /// NAL arrays，顺序与 record 一致。
    pub arrays: Vec<NalArray>,
}

impl Default for DecoderConfigurationRecord {
    fn default() -> Self {
        Self {
            profile_space: 0,
            tier_flag: false,
            profile_idc: 0,
            profile_compatibility_flags: 0,
            constraint_indicator_flags: [0; 6],
            level_idc: 0,
            min_spatial_segmentation_idc: 0,
            parallelism_type: 0,
            chroma_format_idc: 0,
            bit_depth_luma_minus8: 0,
            bit_depth_chroma_minus8: 0,
            average_frame_rate: 0,
            constant_frame_rate: 0,
            num_temporal_layers: 0,
            temporal_id_nested: false,
            nal_length_size: 4,
            arrays: Vec::new(),
        }
    }
}

const HVCC_FIXED_HEADER_SIZE: usize = 23;
const MAXIMUM_HVCC_SIZE: usize = 1024 * 1024;
const MAXIMUM_NAL_ARRAYS: usize = 64;
const MAXIMUM_NAL_UNITS: usize = 4096;

fn error(code: ErrorCode, message: &str) -> Error {
    Error::new(domain::CONTRACTS, code, message)
}

/// 大端字节读取器。所有读取越界返回 `None`，不移动游标。
struct ByteReader<'a> {
    data: &'a [u8],
    offset: usize,
}

impl<'a> ByteReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, offset: 0 }
    }

    fn take(&mut self, count: usize) -> Option<&'a [u8]> {
        let end = self.offset.checked_add(count)?;
        let bytes = self.data.get(self.offset..end)?;
        self.offset = end;
        Some(bytes)
    }

    fn read_u8(&mut self) -> Option<u8> {
        self.take(1)?.first().copied()
    }

    fn read_u16(&mut self) -> Option<u16> {
        let bytes: [u8; 2] = self.take(2)?.try_into().ok()?;
        Some(u16::from_be_bytes(bytes))
    }

    fn read_u32(&mut self) -> Option<u32> {
        let bytes: [u8; 4] = self.take(4)?.try_into().ok()?;
        Some(u32::from_be_bytes(bytes))
    }

    fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.offset)
    }
}

fn append_u16(bytes: &mut Vec<u8>, value: u16) {
    bytes.extend_from_slice(&value.to_be_bytes());
}

fn valid_nal_length_size(value: u8) -> bool {
    value == 1 || value == 2 || value == 4
}

/// NAL 第一个字节 bit1..bit6 的 `nal_unit_type`；空 NAL 返回 `None`。
fn header_type(nal: &[u8]) -> Option<u8> {
    nal.first().map(|byte| (byte >> 1) & 0x3f)
}

fn validate_record_fields(record: &DecoderConfigurationRecord) -> Status {
    if record.profile_space > 3
        || record.profile_idc > 31
        || record.min_spatial_segmentation_idc > 0x0fff
        || record.parallelism_type > 3
        || record.chroma_format_idc > 3
        || record.bit_depth_luma_minus8 > 7
        || record.bit_depth_chroma_minus8 > 7
        || record.constant_frame_rate > 3
        || record.num_temporal_layers > 7
    {
        return Err(error(
            ErrorCode::InvalidArgument,
            "hvcC header 字段超过规定 bit width",
        ));
    }
    if !valid_nal_length_size(record.nal_length_size) {
        return Err(error(
            ErrorCode::Unsupported,
            "hvcC NAL length size 只支持 1、2、4",
        ));
    }
    if record.arrays.len() > MAXIMUM_NAL_ARRAYS || record.arrays.len() > usize::from(u8::MAX) {
        return Err(error(ErrorCode::OutOfBounds, "hvcC NAL array 数量过多"));
    }

    let mut total_nal_units = 0_usize;
    for array in &record.arrays {
        if array.nal_unit_type > 63 || array.nal_units.len() > 65535 {
            return Err(error(
                ErrorCode::OutOfBounds,
                "hvcC NAL array type 或数量越界",
            ));
        }
        total_nal_units += array.nal_units.len();
        if total_nal_units > MAXIMUM_NAL_UNITS {
            return Err(error(ErrorCode::OutOfBounds, "hvcC NAL 总数超过安全上限"));
        }
        for nal in &array.nal_units {
            if nal.len() < 2 || nal.len() > 65535 {
                return Err(error(
                    ErrorCode::InvalidArgument,
                    "hvcC NAL 长度不在 2..65535",
                ));
            }
            if header_type(nal) != Some(array.nal_unit_type) {
                return Err(error(
                    ErrorCode::InvalidFormat,
                    "hvcC NAL type 与所在 array type 不一致",
                ));
            }
        }
    }
    Ok(())
}

/// 读一个字节并要求 `mask` 指定的 reserved bits 全为 1。
fn reserved_ones(reader: &mut ByteReader<'_>, mask: u8, message: &str) -> Result<u8> {
    match reader.read_u8() {
        Some(byte) if byte & mask == mask => Ok(byte),
        _ => Err(error(ErrorCode::InvalidFormat, message)),
    }
}

/// 严格解析完整 hvcC（atom payload，不含 atom header）。
///
/// # Errors
///
/// 截断、reserved bits 错误、尾随字节、NAL type 与所在 array 不一致时返回
/// [`ErrorCode::InvalidFormat`]；record 或 NAL 数超过安全上限时返回
/// [`ErrorCode::OutOfBounds`]；版本不是 1 或使用 3 字节 NAL 长度时返回
/// [`ErrorCode::Unsupported`]。
pub fn parse_configuration_record(data: &[u8]) -> Result<DecoderConfigurationRecord> {
    if data.len() < HVCC_FIXED_HEADER_SIZE {
        return Err(error(
            ErrorCode::InvalidFormat,
            "hvcC 为空或固定 header 被截断",
        ));
    }
    if data.len() > MAXIMUM_HVCC_SIZE {
        return Err(error(ErrorCode::OutOfBounds, "hvcC 超过 1 MiB 安全上限"));
    }

    let mut reader = ByteReader::new(data);
    let mut record = DecoderConfigurationRecord::default();
    if reader.read_u8() != Some(1) {
        return Err(error(
            ErrorCode::Unsupported,
            "hvcC configurationVersion 必须为 1",
        ));
    }
    let Some(byte) = reader.read_u8() else {
        return Err(error(ErrorCode::InvalidFormat, "hvcC profile 被截断"));
    };
    record.profile_space = byte >> 6;
    record.tier_flag = byte & 0x20 != 0;
    record.profile_idc = byte & 0x1f;
    let Some(flags) = reader.read_u32() else {
        return Err(error(
            ErrorCode::InvalidFormat,
            "hvcC compatibility flags 被截断",
        ));
    };
    record.profile_compatibility_flags = flags;
    for value in &mut record.constraint_indicator_flags {
        let Some(byte) = reader.read_u8() else {
            return Err(error(
                ErrorCode::InvalidFormat,
                "hvcC constraint flags 被截断",
            ));
        };
        *value = byte;
    }
    let Some(level) = reader.read_u8() else {
        return Err(error(ErrorCode::InvalidFormat, "hvcC level 被截断"));
    };
    record.level_idc = level;

    let word = match reader.read_u16() {
        Some(word) if word & 0xf000 == 0xf000 => word,
        _ => {
            return Err(error(
                ErrorCode::InvalidFormat,
                "hvcC min_spatial reserved bits 非 1 或被截断",
            ));
        }
    };
    record.min_spatial_segmentation_idc = word & 0x0fff;
    let byte = reserved_ones(
        &mut reader,
        0xfc,
        "hvcC parallelism reserved bits 非 1 或被截断",
    )?;
    record.parallelism_type = byte & 0x03;
    let byte = reserved_ones(&mut reader, 0xfc, "hvcC chroma reserved bits 非 1 或被截断")?;
    record.chroma_format_idc = byte & 0x03;
    let byte = reserved_ones(
        &mut reader,
        0xf8,
        "hvcC luma depth reserved bits 非 1 或被截断",
    )?;
    record.bit_depth_luma_minus8 = byte & 0x07;
    let byte = reserved_ones(
        &mut reader,
        0xf8,
        "hvcC chroma depth reserved bits 非 1 或被截断",
    )?;
    record.bit_depth_chroma_minus8 = byte & 0x07;
    let (Some(average_frame_rate), Some(byte)) = (reader.read_u16(), reader.read_u8()) else {
        return Err(error(
            ErrorCode::InvalidFormat,
            "hvcC frame-rate/temporal header 被截断",
        ));
    };
    record.average_frame_rate = average_frame_rate;
    record.constant_frame_rate = byte >> 6;
    record.num_temporal_layers = (byte >> 3) & 7;
    record.temporal_id_nested = byte & 4 != 0;
    record.nal_length_size = (byte & 3) + 1;
    if !valid_nal_length_size(record.nal_length_size) {
        return Err(error(
            ErrorCode::Unsupported,
            "hvcC 使用不支持的 3-byte NAL length",
        ));
    }

    let Some(array_count) = reader.read_u8() else {
        return Err(error(ErrorCode::InvalidFormat, "hvcC numOfArrays 被截断"));
    };
    if usize::from(array_count) > MAXIMUM_NAL_ARRAYS {
        return Err(error(
            ErrorCode::OutOfBounds,
            "hvcC NAL array 数量超过安全上限",
        ));
    }
    record.arrays.reserve(usize::from(array_count));

    let mut total_nal_units = 0_usize;
    for _ in 0..array_count {
        let byte = match reader.read_u8() {
            Some(byte) if byte & 0x40 == 0 => byte,
            _ => {
                return Err(error(
                    ErrorCode::InvalidFormat,
                    "hvcC array header 被截断或 reserved bit 非 0",
                ));
            }
        };
        let mut array = NalArray {
            array_completeness: byte & 0x80 != 0,
            nal_unit_type: byte & 0x3f,
            nal_units: Vec::new(),
        };

        let Some(nal_count) = reader.read_u16() else {
            return Err(error(ErrorCode::InvalidFormat, "hvcC numNalus 被截断"));
        };
        total_nal_units += usize::from(nal_count);
        if total_nal_units > MAXIMUM_NAL_UNITS {
            return Err(error(ErrorCode::OutOfBounds, "hvcC NAL 总数超过安全上限"));
        }
        array.nal_units.reserve(usize::from(nal_count));
        for _ in 0..nal_count {
            let nal = match reader.read_u16() {
                Some(nal_size) if nal_size >= 2 => reader.take(usize::from(nal_size)),
                _ => None,
            };
            let Some(nal) = nal else {
                return Err(error(
                    ErrorCode::InvalidFormat,
                    "hvcC NAL 长度非法或 payload 被截断",
                ));
            };
            if header_type(nal) != Some(array.nal_unit_type) {
                return Err(error(
                    ErrorCode::InvalidFormat,
                    "hvcC NAL type 与所在 array type 不一致",
                ));
            }
            array.nal_units.push(nal.to_vec());
        }
        record.arrays.push(array);
    }
    if reader.remaining() != 0 {
        return Err(error(
            ErrorCode::InvalidFormat,
            "hvcC arrays 后存在尾随字节",
        ));
    }
    Ok(record)
}

/// 生成完整 hvcC。数组顺序与每个数组内的 NAL 顺序保持不变。
///
/// # Errors
///
/// 字段超过规定位宽或 NAL 长度非法时返回 [`ErrorCode::InvalidArgument`]；
/// NAL type 与所在 array 不一致时返回 [`ErrorCode::InvalidFormat`]；NAL 长度
/// 字段不是 1、2、4 时返回 [`ErrorCode::Unsupported`]；数量或总长度超过安全
/// 上限时返回 [`ErrorCode::OutOfBounds`]。
pub fn build_configuration_record(record: &DecoderConfigurationRecord) -> Result<Vec<u8>> {
    validate_record_fields(record)?;

    let mut output_size = HVCC_FIXED_HEADER_SIZE;
    for array in &record.arrays {
        if output_size > MAXIMUM_HVCC_SIZE - 3 {
            return Err(error(ErrorCode::OutOfBounds, "hvcC builder size 溢出"));
        }
        output_size += 3;
        for nal in &array.nal_units {
            // validate_record_fields 已保证 nal.len() <= 65535，这里的减法不会下溢。
            let limit = (MAXIMUM_HVCC_SIZE - 2).saturating_sub(nal.len());
            if output_size > limit {
                return Err(error(
                    ErrorCode::OutOfBounds,
                    "hvcC builder 超过 1 MiB 安全上限",
                ));
            }
            output_size += 2 + nal.len();
        }
    }

    let mut bytes = Vec::with_capacity(output_size);
    bytes.push(1);
    bytes.push(
        (record.profile_space << 6)
            | (if record.tier_flag { 0x20 } else { 0 })
            | record.profile_idc,
    );
    bytes.extend_from_slice(&record.profile_compatibility_flags.to_be_bytes());
    bytes.extend_from_slice(&record.constraint_indicator_flags);
    bytes.push(record.level_idc);
    append_u16(&mut bytes, 0xf000 | record.min_spatial_segmentation_idc);
    bytes.push(0xfc | record.parallelism_type);
    bytes.push(0xfc | record.chroma_format_idc);
    bytes.push(0xf8 | record.bit_depth_luma_minus8);
    bytes.push(0xf8 | record.bit_depth_chroma_minus8);
    append_u16(&mut bytes, record.average_frame_rate);
    bytes.push(
        (record.constant_frame_rate << 6)
            | (record.num_temporal_layers << 3)
            | (if record.temporal_id_nested { 4 } else { 0 })
            | (record.nal_length_size - 1),
    );
    bytes.push(record.arrays.len() as u8);

    for array in &record.arrays {
        bytes.push((if array.array_completeness { 0x80 } else { 0 }) | array.nal_unit_type);
        append_u16(&mut bytes, array.nal_units.len() as u16);
        for nal in &array.nal_units {
            append_u16(&mut bytes, nal.len() as u16);
            bytes.extend_from_slice(nal);
        }
    }
    Ok(bytes)
}

/// 从完整 arrays 中抽取第一个 VPS/SPS/PPS。
///
/// `nal_length_size` 原样写入 [`ParameterSets`]，调用方可进一步要求等于 4。
///
/// # Errors
///
/// 三种参数集缺任何一种时返回 [`ErrorCode::InvalidFormat`]。
pub fn extract_parameter_sets(record: &DecoderConfigurationRecord) -> Result<ParameterSets> {
    let mut result = ParameterSets {
        nal_length_size: record.nal_length_size,
        ..ParameterSets::default()
    };
    for array in &record.arrays {
        let Some(first) = array.nal_units.first() else {
            continue;
        };
        if array.nal_unit_type == 32 && result.vps.is_empty() {
            result.vps.clone_from(first);
        } else if array.nal_unit_type == 33 && result.sps.is_empty() {
            result.sps.clone_from(first);
        } else if array.nal_unit_type == 34 && result.pps.is_empty() {
            result.pps.clone_from(first);
        }
    }
    if result.vps.is_empty() || result.sps.is_empty() || result.pps.is_empty() {
        return Err(error(
            ErrorCode::InvalidFormat,
            "hvcC 缺少 VPS/SPS/PPS 中的一种或多种",
        ));
    }
    Ok(result)
}

/// 校验一个 length-prefixed HEVC access unit 的所有 NAL 边界。
///
/// 不解析 slice，不调用软件解码器。支持 hvcC 允许的 1、2、4 字节长度字段。
///
/// # Errors
///
/// 长度字段宽度不受支持时返回 [`ErrorCode::Unsupported`]；access unit 为空时
/// 返回 [`ErrorCode::InvalidArgument`]；长度字段截断、越界或小于 NAL header 时
/// 返回 [`ErrorCode::InvalidFormat`]。
pub fn validate_access_unit(data: &[u8], nal_length_size: u8) -> Status {
    if !valid_nal_length_size(nal_length_size) {
        return Err(error(
            ErrorCode::Unsupported,
            "HEVC NAL length size 只支持 1、2、4",
        ));
    }
    if data.is_empty() {
        return Err(error(
            ErrorCode::InvalidArgument,
            "HEVC access unit 不能为空",
        ));
    }

    let length_size = usize::from(nal_length_size);
    let mut offset = 0_usize;
    while offset < data.len() {
        let Some(field) = data.get(offset..offset + length_size) else {
            return Err(error(ErrorCode::InvalidFormat, "HEVC NAL 长度字段被截断"));
        };
        let nal_size = field
            .iter()
            .fold(0_u32, |value, &byte| (value << 8) | u32::from(byte));
        offset += length_size;
        let nal_size = nal_size as usize;
        if nal_size < 2 || nal_size > data.len() - offset {
            return Err(error(
                ErrorCode::InvalidFormat,
                "HEVC NAL 长度越界或小于 NAL header",
            ));
        }
        offset += nal_size;
    }
    Ok(())
}
