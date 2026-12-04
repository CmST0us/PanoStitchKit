// SPDX-License-Identifier: LicenseRef-Proprietary

//! HEVC 的**比特流**层：Annex-B ↔ length-prefixed 的换装，以及从 SPS NAL 里读出
//! hvcC 需要的那几个字段。
//!
//! 与 [`crate::configuration`] 分工：那边是 hvcC **record** 的字节布局（ISO/IEC
//! 14496-15），这边是 NAL 与 RBSP 本身（ITU-T H.265）。两者都不依赖任何平台
//! ——编码器输出 Annex-B，容器要 length-prefixed，解码器要参数集，三方都用这里
//! 这一份，没有谁去依赖另一方。
//!
//! # RBSP 与 emulation prevention
//!
//! SPS 的语法元素在 **RBSP** 上，不是在 NAL 的原始字节上：形如 `00 00 03` 的
//! 三字节序列里那个 `0x03` 是防伪造起始码插入的，解析前必须去掉。不去掉时前面
//! 几个字段照样能读出看似合理的值，错误要到后面某个 Exp-Golomb 才暴露——甚至
//! 可能一直不暴露，只是位深读错。

use pano_core::{Error, ErrorCode, MediaTime, Result, domain};

use crate::configuration::{DecoderConfigurationRecord, NalArray, ParameterSets};

/// VPS 的 `nal_unit_type`。
pub const NAL_VPS: u8 = 32;
/// SPS 的 `nal_unit_type`。
pub const NAL_SPS: u8 = 33;
/// PPS 的 `nal_unit_type`。
pub const NAL_PPS: u8 = 34;

/// `nal_unit_type` 在第一个字节的 bit1..bit6。
///
/// 空 NAL 返回 `0xff`（不是任何合法类型），让调用方的相等比较自然失败。
#[must_use]
pub fn nal_unit_type(nal: &[u8]) -> u8 {
    nal.first().map_or(0xff, |byte| (byte >> 1) & 0x3f)
}

/// IRAP（`BLA_W_LP..CRA_NUT`）是可随机访问的同步帧。
#[must_use]
pub const fn is_irap_nal_type(kind: u8) -> bool {
    kind >= 16 && kind <= 23
}

/// RBSP 位读取器：构造时去掉 emulation prevention 的 0x03，之后按位读。
///
/// 越界不返回错误，而是置溢出标记并返回 0——解析路径上每一步都判错会把语法
/// 流程淹掉，而这里真正要回答的只有一个问题："读到需要的字段之前，数据够不够。"
/// 读完统一查一次 [`RbspBitReader::overflow`]。
struct RbspBitReader {
    bytes: Vec<u8>,
    position: usize,
    overflow: bool,
}

impl RbspBitReader {
    fn new(data: &[u8]) -> Self {
        let mut bytes = Vec::with_capacity(data.len());
        let mut zeros = 0_usize;
        for &value in data {
            if zeros >= 2 && value == 0x03 {
                zeros = 0;
                continue;
            }
            bytes.push(value);
            zeros = if value == 0x00 { zeros + 1 } else { 0 };
        }
        Self {
            bytes,
            position: 0,
            overflow: false,
        }
    }

    /// 读 `count`（≤ 32）位；越界置溢出标记并返回 0。
    fn read(&mut self, count: u32) -> u32 {
        let mut value = 0_u32;
        for _ in 0..count {
            let Some(&byte) = self.bytes.get(self.position >> 3) else {
                self.overflow = true;
                return 0;
            };
            let shift = 7 - (self.position & 7) as u32;
            value = (value << 1) | (u32::from(byte >> shift) & 0x01);
            self.position += 1;
        }
        value
    }

    /// 无符号 Exp-Golomb。前导零个数设上限：损坏的码流否则会让这里空转很久。
    fn read_unsigned_exp_golomb(&mut self) -> u32 {
        let mut leading_zeros = 0_u32;
        while !self.overflow && self.read(1) == 0 {
            leading_zeros += 1;
            if leading_zeros > 31 {
                self.overflow = true;
                return 0;
            }
        }
        if self.overflow || leading_zeros == 0 {
            return 0;
        }
        ((1_u32 << leading_zeros) - 1).wrapping_add(self.read(leading_zeros))
    }

    fn skip(&mut self, count: u32) {
        for _ in 0..count {
            self.read(1);
        }
    }

    fn overflow(&self) -> bool {
        self.overflow
    }
}

/// 按 3/4 字节起始码切分 Annex-B。
///
/// 返回的 NAL 不含起始码，**也不做** emulation prevention 还原——那是解析
/// RBSP 时的事，原样保留才能再封回容器。
#[must_use]
pub fn split_annex_b_nal_units(data: &[u8]) -> Vec<Vec<u8>> {
    annex_b_nal_units(data).map(<[u8]>::to_vec).collect()
}

/// Borrow NAL payloads from an Annex-B access unit while its backing packet is locked.
pub fn annex_b_nal_units(data: &[u8]) -> impl Iterator<Item = &[u8]> {
    // A four-byte start code ends with the same three bytes. The extra zero
    // belongs to the padding stripped from the preceding payload.
    let mut starts = memchr::memmem::find_iter(data, b"\0\0\x01").peekable();
    std::iter::from_fn(move || {
        loop {
            let begin = starts.next()? + 3;
            let end = starts.peek().copied().unwrap_or(data.len());
            let payload = &data[begin..end];
            if let Some(last) = payload.iter().rposition(|&byte| byte != 0) {
                return Some(&payload[..=last]);
            }
        }
    })
}

/// 拼成 4 字节大端长度前缀的 access unit。
///
/// 参数集 NAL **不会**被隐式剔除：留不留由调用方决定，隐式剔除会让某些流失去
/// 带内参数集而无法独立解码。
///
/// # Errors
///
/// 没有 NAL 或含空 NAL 时返回 [`ErrorCode::InvalidArgument`]；单个 NAL 超过
/// 4 字节长度字段的表示范围或总长度溢出时返回 [`ErrorCode::OutOfBounds`]。
pub fn build_length_prefixed_access_unit<N: AsRef<[u8]>>(nal_units: &[N]) -> Result<Vec<u8>> {
    if nal_units.is_empty() {
        return Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::InvalidArgument,
            "Annex-B access unit 不包含任何 NAL",
        ));
    }
    let mut total = 0_usize;
    for nal in nal_units {
        let nal = nal.as_ref();
        if nal.is_empty() {
            return Err(Error::new(
                domain::CONTRACTS,
                ErrorCode::InvalidArgument,
                "Annex-B access unit 含空 NAL",
            ));
        }
        if u32::try_from(nal.len()).is_err() {
            return Err(Error::new(
                domain::CONTRACTS,
                ErrorCode::OutOfBounds,
                "单个 NAL 超过 4 字节长度字段的表示范围",
            ));
        }
        let Some(next) = nal
            .len()
            .checked_add(4)
            .and_then(|length| total.checked_add(length))
        else {
            return Err(Error::new(
                domain::CONTRACTS,
                ErrorCode::OutOfBounds,
                "length-prefixed access unit 长度溢出",
            ));
        };
        total = next;
    }
    let mut output = Vec::with_capacity(total);
    for nal in nal_units {
        let nal = nal.as_ref();
        output.extend_from_slice(&(nal.len() as u32).to_be_bytes());
        output.extend_from_slice(nal);
    }
    Ok(output)
}

/// 从 SPS RBSP 解析出的 `profile_tier_level` 与色度/位深。
///
/// **只解析到 `bit_depth_chroma_minus8` 为止**，后面的可选语法一概不碰——再往后
/// 就要跟随 scaling list、短期参考图片集等一大堆条件分支，而 hvcC 与解码器配置
/// 并不需要它们。停在这里是有意的，不是没写完。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpsConfigurationFields {
    /// `general_profile_space`。
    pub profile_space: u8,
    /// `general_tier_flag`。
    pub tier_flag: bool,
    /// `general_profile_idc`。
    pub profile_idc: u8,
    /// `general_profile_compatibility_flags`。
    pub profile_compatibility_flags: u32,
    /// 紧随 compatibility flags 的 48 位，即 hvcC 的 constraint indicator 字节。
    pub constraint_indicator_flags: [u8; 6],
    /// `general_level_idc`。
    pub level_idc: u8,
    /// `chroma_format_idc`。
    pub chroma_format_idc: u8,
    /// `bit_depth_luma_minus8`。
    pub bit_depth_luma_minus8: u8,
    /// `bit_depth_chroma_minus8`。
    pub bit_depth_chroma_minus8: u8,
    /// `sps_max_sub_layers_minus1 + 1`。
    pub num_temporal_layers: u8,
    /// `sps_temporal_id_nesting_flag`。
    pub temporal_id_nested: bool,
}

impl Default for SpsConfigurationFields {
    fn default() -> Self {
        Self {
            profile_space: 0,
            tier_flag: false,
            profile_idc: 0,
            profile_compatibility_flags: 0,
            constraint_indicator_flags: [0; 6],
            level_idc: 0,
            chroma_format_idc: 0,
            bit_depth_luma_minus8: 0,
            bit_depth_chroma_minus8: 0,
            num_temporal_layers: 1,
            temporal_id_nested: false,
        }
    }
}

/// 从 SPS NAL（含 2 字节 NAL header）解析 [`SpsConfigurationFields`]。
///
/// # Errors
///
/// NAL 过短、类型不是 33、数据在位深字段之前耗尽、或色度格式与位深超出 HEVC
/// 允许范围时返回 [`ErrorCode::InvalidFormat`]。
pub fn parse_sps_configuration_fields(sps_nal: &[u8]) -> Result<SpsConfigurationFields> {
    let rbsp = match sps_nal.get(2..) {
        Some(rbsp) if sps_nal.len() >= 4 && nal_unit_type(sps_nal) == NAL_SPS => rbsp,
        _ => {
            return Err(Error::new(
                domain::CONTRACTS,
                ErrorCode::InvalidFormat,
                "SPS NAL 缺失或 nal_unit_type 不是 33",
            ));
        }
    };
    // 跳过 2 字节 NAL header 之后才是 RBSP。
    let mut reader = RbspBitReader::new(rbsp);
    let mut fields = SpsConfigurationFields::default();

    reader.read(4); // sps_video_parameter_set_id
    let max_sub_layers_minus1 = reader.read(3);
    fields.num_temporal_layers = (max_sub_layers_minus1 + 1) as u8;
    fields.temporal_id_nested = reader.read(1) != 0;

    // profile_tier_level(profilePresentFlag = 1, maxSubLayersMinus1)
    fields.profile_space = reader.read(2) as u8;
    fields.tier_flag = reader.read(1) != 0;
    fields.profile_idc = reader.read(5) as u8;
    fields.profile_compatibility_flags = reader.read(32);
    // 紧随其后的 48 位就是 hvcC 的 6 个 constraint indicator 字节。
    for value in &mut fields.constraint_indicator_flags {
        *value = reader.read(8) as u8;
    }
    fields.level_idc = reader.read(8) as u8;

    // max_sub_layers_minus1 只有 3 位，最多 7 项。
    let mut sub_layer_profile_present = [false; 8];
    let mut sub_layer_level_present = [false; 8];
    let sub_layers = max_sub_layers_minus1 as usize;
    for (profile, level) in sub_layer_profile_present
        .iter_mut()
        .zip(sub_layer_level_present.iter_mut())
        .take(sub_layers)
    {
        *profile = reader.read(1) != 0;
        *level = reader.read(1) != 0;
    }
    if max_sub_layers_minus1 > 0 {
        // 规范要求把 present flag 数组补齐到 8 项，多出来的是 reserved。
        for _ in max_sub_layers_minus1..8 {
            reader.read(2); // reserved_zero_2bits
        }
    }
    for (&profile, &level) in sub_layer_profile_present
        .iter()
        .zip(sub_layer_level_present.iter())
        .take(sub_layers)
    {
        if profile {
            reader.skip(88); // 与 general_ 部分同构，共 88 位
        }
        if level {
            reader.read(8);
        }
    }

    reader.read_unsigned_exp_golomb(); // sps_seq_parameter_set_id
    let chroma_format_idc = reader.read_unsigned_exp_golomb();
    fields.chroma_format_idc = chroma_format_idc as u8;
    if chroma_format_idc == 3 {
        reader.read(1); // separate_colour_plane_flag
    }
    reader.read_unsigned_exp_golomb(); // pic_width_in_luma_samples
    reader.read_unsigned_exp_golomb(); // pic_height_in_luma_samples
    if reader.read(1) != 0 {
        // conformance_window_flag
        reader.read_unsigned_exp_golomb();
        reader.read_unsigned_exp_golomb();
        reader.read_unsigned_exp_golomb();
        reader.read_unsigned_exp_golomb();
    }
    fields.bit_depth_luma_minus8 = reader.read_unsigned_exp_golomb() as u8;
    fields.bit_depth_chroma_minus8 = reader.read_unsigned_exp_golomb() as u8;

    if reader.overflow() {
        return Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::InvalidFormat,
            "SPS 在解析到位深字段之前就已耗尽",
        ));
    }
    if fields.chroma_format_idc > 3
        || fields.bit_depth_luma_minus8 > 8
        || fields.bit_depth_chroma_minus8 > 8
    {
        return Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::InvalidFormat,
            "SPS 的色度格式或位深超出 HEVC 允许范围",
        ));
    }
    Ok(fields)
}

/// 一个编码后的 HEVC 样本。
///
/// 它不是某个容器的概念：解复用器产它、MP4 muxer 消费它、编码器产它、解码器
/// 消费它——四个用户跨三层，所以放在这里。
///
/// 数据**始终**是 4 字节长度前缀的 access unit，不是 Annex-B。两者的字节不同，
/// 混用不会报错，只会让解码器把长度字段当成 NAL 内容读。
#[derive(Clone, Debug, Default)]
pub struct Sample {
    /// 4 字节长度前缀的 access unit。
    pub data: Vec<u8>,
    /// 显示时间（presentation 时钟）。
    pub presentation_time: MediaTime,
    /// 解码时间（decode 时钟）。
    pub decode_time: MediaTime,
    /// 时长。
    pub duration: MediaTime,
    /// 是否为同步帧。
    pub keyframe: bool,
    /// 同步帧上携带该路的 VPS/SPS/PPS。
    pub parameter_sets: Option<ParameterSets>,
    /// 同步帧上携带完整的 hvcC（atom payload，不含 atom header）。
    ///
    /// 用 `Option` 而不是空 `Vec` 表示"没有"：非同步帧是**根本没有** hvcC，
    /// 与"有一个长度为零的 hvcC"不是一回事，后者是坏数据。
    pub decoder_configuration_record: Option<Vec<u8>>,
    /// Optional Dolby Vision configuration atom supplied by the encoder on sync frames.
    pub dolby_vision_configuration: Option<Vec<u8>>,
}

/// 用 VPS/SPS/PPS 组装 hvcC。
///
/// `array_completeness` 固定为 `true`：这三个参数集就是编码器为整条流生成的
/// 全部集合。
///
/// # Errors
///
/// VPS 或 PPS 的 NAL 类型不符，或 SPS 无法解析时返回
/// [`ErrorCode::InvalidFormat`]。
pub fn build_configuration_from_parameter_sets(
    vps: &[u8],
    sps: &[u8],
    pps: &[u8],
) -> Result<DecoderConfigurationRecord> {
    if nal_unit_type(vps) != NAL_VPS {
        return Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::InvalidFormat,
            "VPS NAL 的 nal_unit_type 不是 32",
        ));
    }
    if nal_unit_type(pps) != NAL_PPS {
        return Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::InvalidFormat,
            "PPS NAL 的 nal_unit_type 不是 34",
        ));
    }
    let fields = parse_sps_configuration_fields(sps)?;

    let array = |nal_unit_type: u8, nal: &[u8]| NalArray {
        array_completeness: true,
        nal_unit_type,
        nal_units: vec![nal.to_vec()],
    };
    Ok(DecoderConfigurationRecord {
        profile_space: fields.profile_space,
        tier_flag: fields.tier_flag,
        profile_idc: fields.profile_idc,
        profile_compatibility_flags: fields.profile_compatibility_flags,
        constraint_indicator_flags: fields.constraint_indicator_flags,
        level_idc: fields.level_idc,
        chroma_format_idc: fields.chroma_format_idc,
        bit_depth_luma_minus8: fields.bit_depth_luma_minus8,
        bit_depth_chroma_minus8: fields.bit_depth_chroma_minus8,
        num_temporal_layers: fields.num_temporal_layers,
        temporal_id_nested: fields.temporal_id_nested,
        nal_length_size: 4,
        // min_spatial_segmentation_idc / parallelism_type / average_frame_rate 要解析
        // VUI 与 PPS 才能确定；hvcC 允许用 0 表示"未指明"。保持保守值，不猜。
        min_spatial_segmentation_idc: 0,
        parallelism_type: 0,
        average_frame_rate: 0,
        constant_frame_rate: 0,
        arrays: vec![
            array(NAL_VPS, vps),
            array(NAL_SPS, sps),
            array(NAL_PPS, pps),
        ],
    })
}

#[cfg(test)]
mod annex_b_tests {
    use super::*;

    #[test]
    fn borrows_mixed_prefixes_and_preserves_emulation_prevention() {
        let data = b"junk\0\0\x01\0\0\0\x01\x26\0\0\x03\x01\0\0\0\0\x01\x4e\xff\0\0";
        let nals: Vec<_> = annex_b_nal_units(data).collect();
        assert_eq!(nals, [&data[11..16], &data[21..23]]);
        assert_eq!(nals[0].as_ptr(), data[11..].as_ptr());
        assert_eq!(split_annex_b_nal_units(data), nals);
        assert_eq!(annex_b_nal_units(b"no prefix").count(), 0);
        assert_eq!(annex_b_nal_units(b"\0\0\x01\0\0\0").count(), 0);
    }
}
