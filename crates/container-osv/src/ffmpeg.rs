// SPDX-License-Identifier: LicenseRef-Proprietary

//! 基于 libavformat demux API 的实现。
//!
//! 只读容器层：`AVFormatContext`、`AVStream`、`AVCodecParameters` 与 `AVPacket`。
//! **从不**查找、打开或调用任何 decoder，也故意不调用
//! `avformat_find_stream_info`——它会为探测信息尝试打开软件 decoder，而 MOV 的
//! sample entry 已经给出了所需的 codec parameters 与 hvcC。

use core::ffi::{CStr, c_int};
use core::ptr::{self, NonNull};
use std::ffi::CString;

use pano_container_hevc::{
    DecoderConfigurationRecord, extract_parameter_sets, parse_configuration_record,
    validate_access_unit,
};
use pano_contracts::{ColorMatrix, ColorPrimaries, ColorRange, ColorSpec, TransferFunction};
use pano_core::{ClockId, Error, ErrorCode, MediaTime, Result, clocks, domain};
use pano_sys_ffmpeg as ff;

use crate::{
    Camera, CameraStreamInfo, CameraVideoPacket, DemuxInfo, DemuxedPacket, MediaKind, OpaquePacket,
    OpaqueStreamInfo, PacketSideData, PacketTiming, PixelRange, Rational, TimeBase, VideoSample,
};

const MAXIMUM_EXTRADATA_SIZE: usize = 16 * 1024 * 1024;
const MAXIMUM_PACKET_SIZE: usize = 512 * 1024 * 1024;
const MAXIMUM_PACKET_SIDE_DATA_SIZE: usize = 64 * 1024 * 1024;
const MAXIMUM_SIDE_DATA_ELEMENTS: c_int = 1024;

fn error(code: ErrorCode, message: impl Into<String>) -> Error {
    Error::new(domain::CONTRACTS, code, message)
}

/// `av_strerror` 的文字说明；查不到时退回 `FFmpeg error <n>`。
fn ffmpeg_status(operation: &str, code: c_int) -> Error {
    let mut text = [0_u8; ff::AV_ERROR_MAX_STRING_SIZE as usize];
    // SAFETY: `text` 是长度为 `text.len()` 的可写缓冲，av_strerror 最多写入这么多
    // 字节并以 NUL 结尾；调用期间缓冲一直有效。
    let found = unsafe { ff::av_strerror(code, text.as_mut_ptr().cast(), text.len()) };
    let detail = if found < 0 {
        format!("FFmpeg error {code}")
    } else {
        CStr::from_bytes_until_nul(&text).map_or_else(
            |_| format!("FFmpeg error {code}"),
            |value| value.to_string_lossy().into_owned(),
        )
    };
    error(
        ErrorCode::IoError,
        format!("{operation} 失败：{detail} ({code})"),
    )
}

const fn mktag(a: u8, b: u8, c: u8, d: u8) -> u32 {
    (a as u32) | ((b as u32) << 8) | ((c as u32) << 16) | ((d as u32) << 24)
}

fn is_iso_bmff_name(name: &str) -> bool {
    name.contains("mov") || name.contains("mp4")
}

fn media_type(value: ff::AVMediaType) -> MediaKind {
    match value {
        ff::AVMEDIA_TYPE_VIDEO => MediaKind::Video,
        ff::AVMEDIA_TYPE_AUDIO => MediaKind::Audio,
        ff::AVMEDIA_TYPE_DATA => MediaKind::Data,
        ff::AVMEDIA_TYPE_SUBTITLE => MediaKind::Subtitle,
        ff::AVMEDIA_TYPE_ATTACHMENT => MediaKind::Attachment,
        _ => MediaKind::Unknown,
    }
}

fn fourcc(tag: u32) -> String {
    (0..4)
        .map(|index| {
            let value = ((tag >> (index * 8)) & 0xff) as u8;
            if (0x20..=0x7e).contains(&value) {
                char::from(value)
            } else {
                '.'
            }
        })
        .collect()
}

fn codec_name(codec_id: ff::AVCodecID, codec_tag: u32) -> String {
    match codec_id {
        ff::AV_CODEC_ID_HEVC => "hevc".to_owned(),
        ff::AV_CODEC_ID_H264 => "h264".to_owned(),
        ff::AV_CODEC_ID_AAC => "aac".to_owned(),
        ff::AV_CODEC_ID_PCM_S16LE => "pcm_s16le".to_owned(),
        ff::AV_CODEC_ID_PCM_S16BE => "pcm_s16be".to_owned(),
        ff::AV_CODEC_ID_PCM_S24LE => "pcm_s24le".to_owned(),
        ff::AV_CODEC_ID_PCM_S24BE => "pcm_s24be".to_owned(),
        ff::AV_CODEC_ID_PCM_S32LE => "pcm_s32le".to_owned(),
        ff::AV_CODEC_ID_PCM_S32BE => "pcm_s32be".to_owned(),
        ff::AV_CODEC_ID_PCM_F32LE => "pcm_f32le".to_owned(),
        ff::AV_CODEC_ID_OPUS => "opus".to_owned(),
        ff::AV_CODEC_ID_FLAC => "flac".to_owned(),
        ff::AV_CODEC_ID_MJPEG => "mjpeg".to_owned(),
        ff::AV_CODEC_ID_MOV_TEXT => "mov_text".to_owned(),
        ff::AV_CODEC_ID_NONE => {
            if codec_tag != 0 {
                fourcc(codec_tag)
            } else {
                "none".to_owned()
            }
        }
        other => format!("codec_id:{}", other as c_int),
    }
}

fn time_base(value: ff::AVRational) -> Result<TimeBase> {
    if value.num <= 0 || value.den <= 0 {
        return Err(error(
            ErrorCode::InvalidFormat,
            "stream timeBase 必须为正数",
        ));
    }
    Ok(Rational::new(value.num, value.den))
}

fn positive_rational(value: ff::AVRational) -> Option<Rational> {
    (value.num > 0 && value.den > 0).then(|| Rational::new(value.num, value.den))
}

fn resolve_frame_rates(stream: &ff::AVStream) -> (Rational, Rational) {
    let real = positive_rational(stream.r_frame_rate);
    let avg = positive_rational(stream.avg_frame_rate);
    match (real, avg) {
        (Some(r), Some(a)) => (r, a),
        (Some(r), None) => (r, r),
        (None, Some(a)) => (a, a),
        (None, None) => (Rational::new(30, 1), Rational::new(30, 1)),
    }
}

fn equal_time_base(left: TimeBase, right: TimeBase) -> bool {
    i64::from(left.numerator) * i64::from(right.denominator)
        == i64::from(right.numerator) * i64::from(left.denominator)
}

/// 帧率允许微小舍入差异（<= 1%），兼容两路末尾 1 tick 差异或 VFR/延时摄影平均帧率。
fn compatible_frame_rate(left: Rational, right: Rational) -> bool {
    if equal_time_base(left, right) {
        return true;
    }
    let lhs = f64::from(left.numerator) / f64::from(left.denominator);
    let rhs = f64::from(right.numerator) / f64::from(right.denominator);
    let max_rate = lhs.max(rhs);
    max_rate > 0.0 && (lhs - rhs).abs() / max_rate <= 0.01
}

/// 只比 primaries / transfer / matrix 三项：range 由 `pixel_range` 单独表达，
/// 两路必须一致这件事按 `pixel_range` 检查。
fn equal_color_info(left: ColorSpec, right: ColorSpec) -> bool {
    left.primaries == right.primaries
        && left.transfer == right.transfer
        && left.matrix == right.matrix
}

fn pixel_range(range: ff::AVColorRange) -> Result<PixelRange> {
    match range {
        ff::AVCOL_RANGE_MPEG | ff::AVCOL_RANGE_UNSPECIFIED => Ok(PixelRange::VideoRange),
        ff::AVCOL_RANGE_JPEG => Ok(PixelRange::FullRange),
        _ => Err(error(
            ErrorCode::Unsupported,
            "camera color_range 必须为 video/MPEG、full/JPEG 或 unspecified",
        )),
    }
}

fn color_primaries(primaries: ff::AVColorPrimaries) -> Result<ColorPrimaries> {
    match primaries {
        ff::AVCOL_PRI_BT709
        | ff::AVCOL_PRI_UNSPECIFIED
        | ff::AVCOL_PRI_SMPTE170M
        | ff::AVCOL_PRI_BT470BG => Ok(ColorPrimaries::Bt709),
        ff::AVCOL_PRI_BT2020 => Ok(ColorPrimaries::Bt2020),
        ff::AVCOL_PRI_SMPTE432 => Ok(ColorPrimaries::P3),
        _ => Err(error(
            ErrorCode::Unsupported,
            "camera color_primaries 不受支持",
        )),
    }
}

fn transfer_function(transfer: ff::AVColorTransferCharacteristic) -> Result<TransferFunction> {
    match transfer {
        ff::AVCOL_TRC_BT709
        | ff::AVCOL_TRC_UNSPECIFIED
        | ff::AVCOL_TRC_SMPTE170M
        | ff::AVCOL_TRC_BT2020_10
        | ff::AVCOL_TRC_BT2020_12 => Ok(TransferFunction::Bt709),
        ff::AVCOL_TRC_SMPTE2084 => Ok(TransferFunction::Pq),
        ff::AVCOL_TRC_ARIB_STD_B67 => Ok(TransferFunction::Hlg),
        ff::AVCOL_TRC_IEC61966_2_1 => Ok(TransferFunction::SRgb),
        _ => Err(error(
            ErrorCode::Unsupported,
            "camera color_transfer 不受支持",
        )),
    }
}

fn ycbcr_matrix(matrix: ff::AVColorSpace, primaries: ColorPrimaries) -> Result<ColorMatrix> {
    match matrix {
        ff::AVCOL_SPC_BT709 => Ok(ColorMatrix::Bt709),
        ff::AVCOL_SPC_BT2020_NCL | ff::AVCOL_SPC_BT2020_CL => Ok(ColorMatrix::Bt2020Ncl),
        ff::AVCOL_SPC_SMPTE170M | ff::AVCOL_SPC_BT470BG => Ok(ColorMatrix::Bt601),
        ff::AVCOL_SPC_UNSPECIFIED => Ok(if primaries == ColorPrimaries::Bt2020 {
            ColorMatrix::Bt2020Ncl
        } else {
            ColorMatrix::Bt709
        }),
        _ => Err(error(
            ErrorCode::Unsupported,
            "camera color_space 不受支持",
        )),
    }
}

const fn gcd(mut a: i32, mut b: i32) -> i32 {
    while b != 0 {
        let rest = a % b;
        a = b;
        b = rest;
    }
    a.abs()
}

/// 把容器 tick 换算成带时钟标签的 [`MediaTime`]。
///
/// 先用 gcd 约掉 `time_base`，再乘 tick。顺序不能反——先乘后约会在长片上更早
/// 溢出 i64。没有时间戳时返回默认的 [`MediaTime`]（timescale 为 0，即无效）。
fn codec_time(ticks: Option<i64>, time_base: TimeBase, clock: ClockId) -> Result<MediaTime> {
    let Some(ticks) = ticks else {
        return Ok(MediaTime::default());
    };
    let divisor = gcd(time_base.numerator, time_base.denominator);
    let numerator = i64::from(time_base.numerator / divisor);
    let denominator = time_base.denominator / divisor;
    if ticks > i64::MAX / numerator {
        return Err(error(
            ErrorCode::OutOfBounds,
            "packet 时间戳乘 timeBase 后溢出 int64",
        ));
    }
    if ticks < i64::MIN / numerator {
        return Err(error(
            ErrorCode::OutOfBounds,
            "packet 负时间戳乘 timeBase 后溢出 int64",
        ));
    }
    MediaTime::new(ticks * numerator, denominator, clock)
}

fn packet_timing(packet: &ff::AVPacket, time_base: TimeBase) -> Result<PacketTiming> {
    if packet.duration < 0 {
        return Err(error(
            ErrorCode::InvalidFormat,
            "packet duration 不能为负数",
        ));
    }
    Ok(PacketTiming {
        time_base,
        presentation_ticks: (packet.pts != ff::AV_NOPTS_VALUE).then_some(packet.pts),
        decode_ticks: (packet.dts != ff::AV_NOPTS_VALUE).then_some(packet.dts),
        duration_ticks: packet.duration,
    })
}

/// 校验并拷贝一段 `FFmpeg` 持有的字节。
///
/// # Safety
///
/// `data` 非空时必须指向至少 `size` 个可读字节，且在调用期间有效。
unsafe fn copy_bytes(data: *const u8, size: usize, maximum: usize, label: &str) -> Result<Vec<u8>> {
    if size > maximum {
        return Err(error(
            ErrorCode::OutOfBounds,
            format!("{label} 超过安全上限"),
        ));
    }
    if size != 0 && data.is_null() {
        return Err(error(
            ErrorCode::InvalidFormat,
            format!("{label} 指针为空但长度非零"),
        ));
    }
    if size == 0 {
        return Ok(Vec::new());
    }
    // SAFETY: 上面已排除空指针；调用方保证 `data` 指向至少 `size` 个有效字节。
    let bytes = unsafe { core::slice::from_raw_parts(data, size) };
    Ok(bytes.to_vec())
}

fn copy_side_data(packet: &ff::AVPacket) -> Result<Vec<PacketSideData>> {
    let count = packet.side_data_elems;
    if !(0..=MAXIMUM_SIDE_DATA_ELEMENTS).contains(&count)
        || (count != 0 && packet.side_data.is_null())
    {
        return Err(error(ErrorCode::OutOfBounds, "packet side-data 数量越界"));
    }
    if count == 0 {
        return Ok(Vec::new());
    }
    // SAFETY: av_read_frame 填好的 packet 的 side_data 指向 side_data_elems 个元素，
    // 指针已确认非空、数量已确认在 1..=1024；packet 在本函数返回前不会被 unref。
    let entries = unsafe { core::slice::from_raw_parts(packet.side_data, count as usize) };
    let mut result = Vec::with_capacity(entries.len());
    let mut total_size = 0_usize;
    for source in entries {
        if source.size > MAXIMUM_PACKET_SIDE_DATA_SIZE - total_size {
            return Err(error(
                ErrorCode::OutOfBounds,
                "packet side-data 总大小超过安全上限",
            ));
        }
        total_size += source.size;
        // SAFETY: FFmpeg 保证每个 side-data 元素的 data 指向 size 个字节，且随
        // packet 存活。
        let data = unsafe {
            copy_bytes(
                source.data,
                source.size,
                MAXIMUM_PACKET_SIDE_DATA_SIZE,
                "packet side-data",
            )
        }?;
        result.push(PacketSideData {
            kind: source.type_ as i32,
            data,
        });
    }
    Ok(result)
}

fn is_hevc_sample_entry(codec_tag: u32) -> bool {
    codec_tag == mktag(b'h', b'v', b'c', b'1') || codec_tag == mktag(b'h', b'e', b'v', b'1')
}

fn profile_compatible(configuration: &DecoderConfigurationRecord, profile_idc: u8) -> bool {
    let compatibility = (configuration.profile_compatibility_flags
        & (1_u32 << (31 - u32::from(profile_idc))))
        != 0;
    configuration.profile_idc == profile_idc || compatibility
}

fn supported_hevc_420_configuration(configuration: &DecoderConfigurationRecord) -> bool {
    if configuration.chroma_format_idc != 1 || configuration.nal_length_size != 4 {
        return false;
    }
    let is_10bit = configuration.bit_depth_luma_minus8 == 2
        && configuration.bit_depth_chroma_minus8 == 2
        && profile_compatible(configuration, 2);
    let is_8bit = configuration.bit_depth_luma_minus8 == 0
        && configuration.bit_depth_chroma_minus8 == 0
        && (profile_compatible(configuration, 1) || profile_compatible(configuration, 2));
    is_10bit || is_8bit
}

fn codec_parameters(stream: &ff::AVStream) -> Option<&ff::AVCodecParameters> {
    // SAFETY: codecpar 由 libavformat 分配并归 stream 所有，生命周期不短于 stream；
    // 空指针由 `as_ref` 映射为 None。
    unsafe { stream.codecpar.as_ref() }
}

fn parse_camera_stream(stream: &ff::AVStream, camera_order: u32) -> Result<CameraStreamInfo> {
    let parameters = codec_parameters(stream)
        .filter(|parameters| {
            parameters.codec_type == ff::AVMEDIA_TYPE_VIDEO
                && parameters.codec_id == ff::AV_CODEC_ID_HEVC
        })
        .ok_or_else(|| error(ErrorCode::InvalidFormat, "camera stream 不是 HEVC video"))?;
    if !is_hevc_sample_entry(parameters.codec_tag) {
        return Err(error(
            ErrorCode::Unsupported,
            "camera HEVC sample entry 必须是 hvc1 或 hev1",
        ));
    }
    if parameters.width <= 0
        || parameters.height <= 0
        || parameters.width % 2 != 0
        || parameters.height % 2 != 0
    {
        return Err(error(
            ErrorCode::InvalidFormat,
            "camera HEVC 尺寸必须为正偶数",
        ));
    }
    if parameters.extradata_size <= 0
        || parameters.extradata.is_null()
        || parameters.extradata_size as usize > MAXIMUM_EXTRADATA_SIZE
    {
        return Err(error(
            ErrorCode::InvalidFormat,
            "camera stream 缺少有效 hvcC extradata",
        ));
    }

    // SAFETY: extradata 非空、长度为正且不超过上限；它由 libavformat 分配，
    // 至少有 extradata_size 个字节，随 codecpar 存活。
    let hvcc = unsafe {
        copy_bytes(
            parameters.extradata,
            parameters.extradata_size as usize,
            MAXIMUM_EXTRADATA_SIZE,
            "camera hvcC",
        )
    }?;
    let configuration = parse_configuration_record(&hvcc)?;
    if !supported_hevc_420_configuration(&configuration) {
        return Err(error(
            ErrorCode::Unsupported,
            "camera hvcC 必须为 HEVC Main 8-bit 或 Main10 10-bit 4:2:0（4 字节 NAL 长度）",
        ));
    }
    let parameter_sets = extract_parameter_sets(&configuration)?;
    let stream_time_base = time_base(stream.time_base)?;
    let (real_frame_rate, average_frame_rate) = resolve_frame_rates(stream);
    let range = pixel_range(parameters.color_range)?;
    let primaries = color_primaries(parameters.color_primaries)?;
    let transfer = transfer_function(parameters.color_trc)?;
    let matrix = ycbcr_matrix(parameters.color_space, primaries)?;

    Ok(CameraStreamInfo {
        camera: if camera_order == 0 {
            Camera::Camera01Slave
        } else {
            Camera::Camera00Master
        },
        stream_index: stream.index,
        camera_order,
        width: parameters.width as u32,
        height: parameters.height as u32,
        time_base: stream_time_base,
        r_frame_rate: real_frame_rate,
        average_frame_rate,
        pixel_range: range,
        color: ColorSpec {
            primaries,
            transfer,
            matrix,
            range: match range {
                PixelRange::VideoRange => ColorRange::Limited,
                PixelRange::FullRange => ColorRange::Full,
            },
        },
        codec_tag: parameters.codec_tag,
        codec_tag_fourcc: fourcc(parameters.codec_tag),
        hvcc,
        decoder_configuration: configuration,
        parameter_sets,
    })
}

/// 从 ISO/IEC 14496-3 `AudioSpecificConfig` 提取真实声道数。
///
/// ISO BMFF 的 `mp4a` sample entry 按标准常写死 `channelcount = 2`，而多声道 AAC
/// （包括 Osmo 360 四声道空间音频 / Quad PCE）的真实声道数在 `esds` 的 `AudioSpecificConfig` 里。
fn aac_channel_count_from_asc(asc: &[u8]) -> Option<u32> {
    struct BitReader<'a> {
        bytes: &'a [u8],
        bit_pos: usize,
    }
    impl BitReader<'_> {
        fn read(&mut self, bits: usize) -> Option<u32> {
            if bits == 0 || bits > 32 || self.bit_pos + bits > self.bytes.len() * 8 {
                return None;
            }
            let mut val = 0_u32;
            for _ in 0..bits {
                let byte = self.bytes[self.bit_pos / 8];
                let shift = 7 - (self.bit_pos % 8);
                val = (val << 1) | u32::from((byte >> shift) & 1);
                self.bit_pos += 1;
            }
            Some(val)
        }
    }

    let mut r = BitReader {
        bytes: asc,
        bit_pos: 0,
    };
    let mut aot = r.read(5)?;
    if aot == 31 {
        aot = 32 + r.read(6)?;
    }
    let freq_idx = r.read(4)?;
    if freq_idx == 15 {
        let _ = r.read(24)?;
    }
    let chan_cfg = r.read(4)?;
    match chan_cfg {
        1..=6 => return Some(chan_cfg),
        7 => return Some(8),
        0 => {}
        _ => return None,
    }
    // 仅对标准 GA AAC 对象类型解析随后的 GASpecificConfig + program_config_element。
    if !matches!(aot, 1..=4 | 6 | 7 | 17 | 19..=23) {
        return None;
    }
    let _frame_length_flag = r.read(1)?;
    if r.read(1)? != 0 {
        let _core_coder_delay = r.read(14)?;
    }
    let _extension_flag = r.read(1)?;
    // program_config_element (ISO/IEC 14496-3 Table 4.2)
    let _elem_tag = r.read(4)?;
    let _obj_type = r.read(2)?;
    let _sf_idx = r.read(4)?;
    let num_front = r.read(4)?;
    let num_side = r.read(4)?;
    let num_back = r.read(4)?;
    let num_lfe = r.read(2)?;
    let _num_assoc = r.read(3)?;
    let _num_cc = r.read(4)?;
    if r.read(1)? != 0 {
        let _ = r.read(4)?;
    }
    if r.read(1)? != 0 {
        let _ = r.read(4)?;
    }
    if r.read(1)? != 0 {
        let _ = r.read(3)?;
    }
    let mut channels = num_lfe;
    for _ in 0..(num_front + num_side + num_back) {
        let is_cpe = r.read(1)?;
        let _tag = r.read(4)?;
        channels += if is_cpe != 0 { 2 } else { 1 };
    }
    (channels > 0).then_some(channels)
}

fn parse_opaque_stream(stream: &ff::AVStream) -> Result<OpaqueStreamInfo> {
    let parameters = codec_parameters(stream)
        .ok_or_else(|| error(ErrorCode::InvalidFormat, "AVStream 缺少 codec parameters"))?;
    let stream_time_base = time_base(stream.time_base)?;
    if parameters.extradata_size < 0
        || parameters.extradata_size as usize > MAXIMUM_EXTRADATA_SIZE
        || (parameters.extradata_size != 0 && parameters.extradata.is_null())
    {
        return Err(error(
            ErrorCode::InvalidFormat,
            "opaque stream extradata 非法或过大",
        ));
    }
    // SAFETY: 长度非负且不超过上限；长度非零时指针非空，由 libavformat 分配并随
    // codecpar 存活。
    let codec_extradata = unsafe {
        copy_bytes(
            parameters.extradata,
            parameters.extradata_size as usize,
            MAXIMUM_EXTRADATA_SIZE,
            "opaque stream extradata",
        )
    }?;
    let positive = |value: c_int| if value > 0 { value as u32 } else { 0 };
    let codec = codec_name(parameters.codec_id, parameters.codec_tag);
    let mut channel_count = positive(parameters.ch_layout.nb_channels);
    if codec == "aac"
        && let Some(asc_channels) = aac_channel_count_from_asc(&codec_extradata)
    {
        channel_count = asc_channels;
    }
    Ok(OpaqueStreamInfo {
        stream_index: stream.index,
        media_kind: media_type(parameters.codec_type),
        codec_name: codec,
        codec_tag: parameters.codec_tag,
        codec_tag_fourcc: fourcc(parameters.codec_tag),
        time_base: stream_time_base,
        codec_extradata,
        width: positive(parameters.width),
        height: positive(parameters.height),
        sample_rate: positive(parameters.sample_rate),
        channel_count,
    })
}

/// 输入侧 `AVFormatContext` 的所有者。
///
/// # Invariants
///
/// `ptr` 来自成功的 `avformat_open_input`，由本对象独占，[`Drop`] 时用
/// `avformat_close_input` 关闭。
struct InputContext {
    ptr: NonNull<ff::AVFormatContext>,
}

impl InputContext {
    fn get(&self) -> &ff::AVFormatContext {
        // SAFETY: 按类型不变量，`ptr` 指向一个由本对象独占、尚未关闭的上下文；
        // 返回的引用借用 self，因此不会比上下文活得久。
        unsafe { self.ptr.as_ref() }
    }

    fn streams(&self) -> &[*mut ff::AVStream] {
        let context = self.get();
        if context.streams.is_null() || context.nb_streams == 0 {
            return &[];
        }
        // SAFETY: libavformat 保证 streams 指向 nb_streams 个元素的数组，数组归
        // 上下文所有；返回的切片借用 self，因此不会比上下文活得久。
        unsafe { core::slice::from_raw_parts(context.streams, context.nb_streams as usize) }
    }

    fn stream(&self, index: usize) -> Option<&ff::AVStream> {
        let pointer = *self.streams().get(index)?;
        // SAFETY: 数组元素要么为空（as_ref 给出 None），要么指向归上下文所有的
        // AVStream；返回的引用借用 self。
        unsafe { pointer.as_ref() }
    }

    fn format_name(&self) -> Option<String> {
        // SAFETY: iformat 由 avformat_open_input 设置，指向静态的 demuxer 描述；
        // 空指针由 `as_ref` 映射为 None。
        let format = unsafe { self.get().iformat.as_ref() }?;
        if format.name.is_null() {
            return None;
        }
        // SAFETY: name 非空，指向 demuxer 描述里以 NUL 结尾的静态字符串。
        let name = unsafe { CStr::from_ptr(format.name) };
        Some(name.to_string_lossy().into_owned())
    }
}

impl Drop for InputContext {
    fn drop(&mut self) {
        let mut raw = self.ptr.as_ptr();
        // SAFETY: 按类型不变量，raw 是由本对象独占的已打开上下文；这里是唯一一次
        // 关闭，之后 self 不再被使用。
        unsafe { ff::avformat_close_input(&raw mut raw) };
    }
}

/// `AVPacket` 的所有者。
///
/// # Invariants
///
/// `ptr` 来自 `av_packet_alloc`，由本对象独占，[`Drop`] 时用 `av_packet_free`
/// 释放（同时释放它引用的 payload）。
struct OwnedPacket {
    ptr: NonNull<ff::AVPacket>,
}

impl OwnedPacket {
    fn new() -> Option<Self> {
        // SAFETY: av_packet_alloc 没有前置条件；返回空指针表示分配失败。
        let raw = unsafe { ff::av_packet_alloc() };
        // INVARIANT: 非空指针来自 av_packet_alloc，此后只由本对象持有。
        NonNull::new(raw).map(|ptr| Self { ptr })
    }

    fn get(&self) -> &ff::AVPacket {
        // SAFETY: 按类型不变量，`ptr` 指向本对象独占的有效 packet；引用借用 self。
        unsafe { self.ptr.as_ref() }
    }

    fn unref(&mut self) {
        // SAFETY: `ptr` 指向有效 packet；av_packet_unref 对空 packet 也是安全的。
        unsafe { ff::av_packet_unref(self.ptr.as_ptr()) };
    }
}

impl Drop for OwnedPacket {
    fn drop(&mut self) {
        let mut raw = self.ptr.as_ptr();
        // SAFETY: 按类型不变量，raw 由本对象独占；这里是唯一一次释放。
        unsafe { ff::av_packet_free(&raw mut raw) };
    }
}

/// 本构建是否带有 OSV 解复用能力。
#[must_use]
pub fn available() -> bool {
    true
}

/// OSV 解复用器。
///
/// packet 顺序与 `av_read_frame` / 容器顺序完全一致；同一实例由调用方串行读取。
pub struct Demuxer {
    // 字段顺序即析构顺序：先释放 packet，再关闭上下文，与参考实现一致。
    packet: OwnedPacket,
    format: InputContext,
    info: DemuxInfo,
    camera_slot_by_stream: Vec<Option<usize>>,
    eof: bool,
    timing_source: Option<std::fs::File>,
    segments: Vec<std::path::PathBuf>,
    segment_start_us: Vec<i64>,
    current_segment: usize,
    retained_streams: Option<Vec<i32>>,
    stream_pts_offset_ticks: Vec<i64>,
    stream_dts_offset_ticks: Vec<i64>,
    stream_next_pts_ticks: Vec<Option<i64>>,
    stream_next_dts_ticks: Vec<Option<i64>>,
    segment_pts_rebased: Vec<bool>,
}

// SAFETY: Demuxer 独占它的 AVFormatContext 与 AVPacket，二者不绑定创建线程；
// 所有访问都经过 &mut self 或 &self 的只读字段，因此整体移交给另一个线程是安全的。
unsafe impl Send for Demuxer {}

impl core::fmt::Debug for Demuxer {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Demuxer")
            .field("info", &self.info)
            .field("eof", &self.eof)
            .finish_non_exhaustive()
    }
}

impl Demuxer {
    /// Verify that all chosen tracks have monotonic presentation timestamps.
    #[must_use]
    pub fn audio_pts_ordered(&self, indices: &[i32]) -> bool {
        if self.segments.len() > 1 {
            return false;
        }
        let Some(file) = &self.timing_source else {
            return false;
        };
        let Ok(meta) = file.metadata() else {
            return false;
        };
        let source = pano_container_isobmff::FileSource::new(file, meta.len());
        let Ok(ids) = pano_container_isobmff::ordered_audio_tracks(&source) else {
            return false;
        };
        indices.iter().all(|&i| {
            self.format
                .stream(i as usize)
                .is_some_and(|s| ids.contains(&(s.id as u32)))
        })
    }

    /// Discard unneeded tracks for the remainder of this demux session.
    pub fn retain_streams(&mut self, indices: &[i32]) {
        self.retained_streams = Some(indices.to_vec());
        Self::apply_retain_streams(&self.format, indices);
    }

    fn apply_retain_streams(format: &InputContext, indices: &[i32]) {
        for (index, &stream) in format.streams().iter().enumerate() {
            if !stream.is_null() && !indices.contains(&(index as i32)) {
                // SAFETY: the demuxer exclusively owns every stream until close.
                unsafe { (*stream).discard = ff::AVDISCARD_ALL };
            }
        }
    }

    /// 打开本地 OSV 文件（若属于 DJI 循环/超长分段章节，自动串联同目录连续章节）。
    ///
    /// # Errors
    ///
    /// 路径为空返回 [`ErrorCode::InvalidArgument`]；URL、非 ISO BMFF 容器或不受支持
    /// 的 hvcC / 颜色标签返回 [`ErrorCode::Unsupported`]；打开失败返回
    /// [`ErrorCode::IoError`]；stream 结构不符合 OSV 约定返回
    /// [`ErrorCode::InvalidFormat`]。
    pub fn open(path: &str) -> Result<Self> {
        if path.is_empty() {
            return Err(error(ErrorCode::InvalidArgument, "OSV 路径不能为空"));
        }
        if path.contains("://") {
            return Err(error(
                ErrorCode::Unsupported,
                "OSV demux 第一版只允许本地文件路径",
            ));
        }
        let discovered = crate::media_paths::discover_chapter_segments(std::path::Path::new(path));
        if discovered.len() > 1 {
            return Self::open_segments(&discovered);
        }
        Self::open_single(path)
    }

    /// 显式按章节顺序打开并无缝串联多个 OSV 分段文件。
    ///
    /// # Errors
    ///
    /// 分段列表为空返回 [`ErrorCode::InvalidArgument`]；任一分段打开失败或分段间双目尺寸/位深
    /// 不一致返回相应错误。
    pub fn open_segments(paths: &[std::path::PathBuf]) -> Result<Self> {
        let Some((first_path, rest_paths)) = paths.split_first() else {
            return Err(error(ErrorCode::InvalidArgument, "OSV 分段列表不能为空"));
        };
        let mut primary = Self::open_single(&first_path.to_string_lossy())?;
        if rest_paths.is_empty() {
            return Ok(primary);
        }

        let mut start_us = Vec::with_capacity(paths.len());
        let mut accum_us: i64 = 0;
        let mut all_durations_known = primary.info.duration_microseconds.is_some();
        start_us.push(0);
        accum_us = accum_us.saturating_add(primary.info.duration_microseconds.unwrap_or(0));

        let ref_cam = &primary.info.camera_streams[0];
        for seg_path in rest_paths {
            let seg = Self::open_single(&seg_path.to_string_lossy())?;
            let seg_cam = &seg.info.camera_streams[0];
            if seg_cam.width != ref_cam.width
                || seg_cam.height != ref_cam.height
                || seg_cam.bit_depth() != ref_cam.bit_depth()
                || !equal_time_base(seg_cam.time_base, ref_cam.time_base)
            {
                return Err(error(
                    ErrorCode::InvalidFormat,
                    "多分段 OSV 章节之间的分辨率、位深或时间基不一致",
                ));
            }
            start_us.push(accum_us);
            if let Some(d) = seg.info.duration_microseconds {
                accum_us = accum_us.saturating_add(d);
            } else {
                all_durations_known = false;
            }
        }

        if all_durations_known {
            primary.info.duration_microseconds = Some(accum_us);
        }
        primary.segments = paths.to_vec();
        primary.segment_start_us = start_us;
        primary.current_segment = 0;
        Ok(primary)
    }

    fn open_single(path: &str) -> Result<Self> {
        if path.is_empty() {
            return Err(error(ErrorCode::InvalidArgument, "OSV 路径不能为空"));
        }
        if path.contains("://") {
            return Err(error(
                ErrorCode::Unsupported,
                "OSV demux 第一版只允许本地文件路径",
            ));
        }
        // Keep the timing index on the exact inode opened by FFmpeg, even if a file
        // chooser replaces the path during a long export. Other layouts use the EOF scan.
        #[cfg(target_os = "linux")]
        let timing_source = std::path::Path::new(path)
            .is_file()
            .then(|| std::fs::File::open(path).ok())
            .flatten()
            .filter(|file| {
                use std::os::fd::AsRawFd;
                file.metadata().is_ok_and(|m| m.is_file())
                    && std::path::Path::new(&format!("/proc/self/fd/{}", file.as_raw_fd())).exists()
            });
        #[cfg(not(target_os = "linux"))]
        let timing_source: Option<std::fs::File> = None;
        #[cfg(target_os = "linux")]
        let pinned = timing_source.as_ref().map(|file| {
            use std::os::fd::AsRawFd;
            format!("/proc/self/fd/{}", file.as_raw_fd())
        });
        #[cfg(target_os = "linux")]
        let path = pinned.as_deref().unwrap_or(path);
        let c_path = CString::new(path)
            .map_err(|_| error(ErrorCode::InvalidArgument, "OSV 路径不能包含 NUL 字符"))?;

        let mut raw: *mut ff::AVFormatContext = ptr::null_mut();
        // SAFETY: raw 是可写的出参；c_path 是以 NUL 结尾、在调用期间有效的字符串；
        // fmt 与 options 传空表示自动探测、无选项。失败时 FFmpeg 释放并清空 *ps。
        let result = unsafe {
            ff::avformat_open_input(&raw mut raw, c_path.as_ptr(), ptr::null(), ptr::null_mut())
        };
        // INVARIANT: 非空的 raw 来自 avformat_open_input，从此由 InputContext 独占。
        let format = NonNull::new(raw).map(|ptr| InputContext { ptr });
        let format = match format {
            Some(format) if result >= 0 => format,
            _ => return Err(ffmpeg_status("打开 OSV", result)),
        };

        let Some(container_name) = format.format_name().filter(|name| is_iso_bmff_name(name))
        else {
            return Err(error(
                ErrorCode::Unsupported,
                "OSV 必须是 ISO BMFF/MOV 家族容器",
            ));
        };
        let stream_count = format.get().nb_streams;
        if stream_count == 0 || i32::try_from(stream_count).is_err() {
            return Err(error(ErrorCode::InvalidFormat, "OSV stream 数量为空或越界"));
        }
        let duration = format.get().duration;
        let duration_microseconds =
            (duration != ff::AV_NOPTS_VALUE && duration >= 0).then_some(duration);

        let mut candidate_hevc: Vec<(usize, CameraStreamInfo)> = Vec::with_capacity(2);
        let mut first_hevc_error: Option<Error> = None;
        let mut opaque_streams = Vec::new();
        for index in 0..stream_count as usize {
            let stream = format
                .stream(index)
                .filter(|stream| codec_parameters(stream).is_some())
                .ok_or_else(|| error(ErrorCode::InvalidFormat, "OSV 含空 AVStream/codecpar"))?;
            let is_camera = codec_parameters(stream).is_some_and(|parameters| {
                parameters.codec_type == ff::AVMEDIA_TYPE_VIDEO
                    && parameters.codec_id == ff::AV_CODEC_ID_HEVC
            });
            if is_camera {
                match parse_camera_stream(stream, candidate_hevc.len() as u32) {
                    Ok(parsed) => candidate_hevc.push((index, parsed)),
                    Err(err) => {
                        if first_hevc_error.is_none() {
                            first_hevc_error = Some(err);
                        }
                        opaque_streams.push(parse_opaque_stream(stream)?);
                    }
                }
            } else {
                opaque_streams.push(parse_opaque_stream(stream)?);
            }
        }
        let (mut first, mut second) = match candidate_hevc.len().cmp(&2) {
            core::cmp::Ordering::Equal => {
                let Ok([(_, first), (_, second)]) =
                    <[(usize, CameraStreamInfo); 2]>::try_from(candidate_hevc)
                else {
                    return Err(error(ErrorCode::InternalError, "双路 HEVC 解包失败"));
                };
                (first, second)
            }
            core::cmp::Ordering::Greater => {
                // 容器包含额外预览/LRF HEVC 轨时，选出分辨率最大（优先方形鱼眼）的成对主轨，
                // 其余 HEVC 轨降级为 opaque，避免误拒合法素材。
                let mut best_pair: Option<(usize, usize, u64, bool)> = None;
                for i in 0..candidate_hevc.len() {
                    for j in (i + 1)..candidate_hevc.len() {
                        let a = &candidate_hevc[i].1;
                        let b = &candidate_hevc[j].1;
                        if a.width != b.width
                            || a.height != b.height
                            || a.bit_depth() != b.bit_depth()
                        {
                            continue;
                        }
                        let area = u64::from(a.width) * u64::from(a.height);
                        let square = a.width == a.height;
                        let better = match best_pair {
                            None => true,
                            Some((_, _, best_area, best_square)) => {
                                (square, area) > (best_square, best_area)
                            }
                        };
                        if better {
                            best_pair = Some((i, j, area, square));
                        }
                    }
                }
                let Some((best_i, best_j, _, _)) = best_pair else {
                    return Err(error(
                        ErrorCode::InvalidFormat,
                        "OSV 包含多路 HEVC 但未找到尺寸一致的双目主轨",
                    ));
                };
                let mut chosen: Vec<CameraStreamInfo> = Vec::with_capacity(2);
                for (pos, (stream_idx, info)) in candidate_hevc.into_iter().enumerate() {
                    if pos == best_i || pos == best_j {
                        chosen.push(info);
                    } else if let Some(stream) = format.stream(stream_idx) {
                        opaque_streams.push(parse_opaque_stream(stream)?);
                    }
                }
                opaque_streams.sort_by_key(|s| s.stream_index);
                let Ok([first, second]) = <[CameraStreamInfo; 2]>::try_from(chosen) else {
                    return Err(error(ErrorCode::InternalError, "多路 HEVC 主轨选对失败"));
                };
                (first, second)
            }
            core::cmp::Ordering::Less => {
                if let Some(err) = first_hevc_error {
                    return Err(err);
                }
                return Err(error(
                    ErrorCode::InvalidFormat,
                    "OSV 必须至少包含两路兼容的 HEVC (8-bit Main 或 10-bit Main10) camera stream",
                ));
            }
        };
        first.camera = Camera::Camera01Slave;
        first.camera_order = 0;
        second.camera = Camera::Camera00Master;
        second.camera_order = 1;
        if first.width != second.width
            || first.height != second.height
            || first.bit_depth() != second.bit_depth()
            || !equal_time_base(first.time_base, second.time_base)
            || !compatible_frame_rate(first.r_frame_rate, second.r_frame_rate)
            || !compatible_frame_rate(first.average_frame_rate, second.average_frame_rate)
            || first.pixel_range != second.pixel_range
            || !equal_color_info(first.color, second.color)
        {
            return Err(error(
                ErrorCode::InvalidFormat,
                "两路 camera stream 的尺寸、位深、时间、range 或色彩标签不一致",
            ));
        }

        let mut camera_slot_by_stream = vec![None; stream_count as usize];
        for (slot, camera) in [&first, &second].into_iter().enumerate() {
            let entry = usize::try_from(camera.stream_index)
                .ok()
                .and_then(|index| camera_slot_by_stream.get_mut(index))
                .ok_or_else(|| error(ErrorCode::InvalidFormat, "camera stream index 越界"))?;
            *entry = Some(slot);
        }

        let stream_slots = stream_count as usize;
        let packet = OwnedPacket::new()
            .ok_or_else(|| error(ErrorCode::IoError, "无法分配 FFmpeg AVPacket"))?;
        Ok(Self {
            packet,
            format,
            info: DemuxInfo {
                container_name,
                duration_microseconds,
                camera_streams: [first, second],
                opaque_streams,
            },
            camera_slot_by_stream,
            eof: false,
            timing_source,
            segments: Vec::new(),
            segment_start_us: Vec::new(),
            current_segment: 0,
            retained_streams: None,
            stream_pts_offset_ticks: vec![0; stream_slots],
            stream_dts_offset_ticks: vec![0; stream_slots],
            stream_next_pts_ticks: vec![None; stream_slots],
            stream_next_dts_ticks: vec![None; stream_slots],
            segment_pts_rebased: vec![true; stream_slots],
        })
    }

    /// 容器描述。
    #[must_use]
    pub fn info(&self) -> &DemuxInfo {
        &self.info
    }

    fn switch_to_segment(&mut self, seg_idx: usize) -> Result<()> {
        let seg_path = self
            .segments
            .get(seg_idx)
            .ok_or_else(|| error(ErrorCode::OutOfBounds, "目标分段索引越界"))?
            .clone();
        let next = Self::open_single(&seg_path.to_string_lossy())?;
        if let Some(retained) = &self.retained_streams {
            Self::apply_retain_streams(&next.format, retained);
        }
        self.format = next.format;
        self.camera_slot_by_stream = next.camera_slot_by_stream;
        self.current_segment = seg_idx;
        let slots = self.camera_slot_by_stream.len();
        self.stream_pts_offset_ticks.resize(slots, 0);
        self.stream_dts_offset_ticks.resize(slots, 0);
        self.stream_next_pts_ticks.resize(slots, None);
        self.stream_next_dts_ticks.resize(slots, None);
        self.segment_pts_rebased = vec![seg_idx == 0; slots];
        self.eof = false;
        Ok(())
    }

    /// 按容器索引 O(1) 定位到指定 `stream_index` 目标时间戳 `timestamp_ticks` 处或其前的最近同步关键帧。
    ///
    /// # Errors
    ///
    /// `stream_index` 越界返回 [`ErrorCode::InvalidArgument`]；底层容器定位失败返回 [`ErrorCode::IoError`]。
    pub fn seek_before_pts(&mut self, stream_index: i32, timestamp_ticks: i64) -> Result<()> {
        if stream_index < 0 || stream_index as usize >= self.camera_slot_by_stream.len() {
            return Err(error(
                ErrorCode::InvalidArgument,
                "seek stream_index 超出容器流范围",
            ));
        }
        self.packet.unref();

        if self.segments.len() > 1 && self.segment_start_us.len() == self.segments.len() {
            let stream = self
                .format
                .stream(stream_index as usize)
                .ok_or_else(|| error(ErrorCode::InvalidArgument, "seek stream 不存在"))?;
            let tb = time_base(stream.time_base)?;
            let target_us = i64::try_from(
                (i128::from(timestamp_ticks.max(0))
                    * i128::from(tb.numerator)
                    * 1_000_000_i128)
                    / i128::from(tb.denominator.max(1)),
            )
            .unwrap_or(0);
            let mut target_seg = 0usize;
            for (idx, &seg_us) in self.segment_start_us.iter().enumerate() {
                if target_us >= seg_us {
                    target_seg = idx;
                } else {
                    break;
                }
            }
            if target_seg != self.current_segment {
                self.switch_to_segment(target_seg)?;
            }
            let seg_base_us = self.segment_start_us[target_seg];
            for idx in 0..self.camera_slot_by_stream.len() {
                if let Some(st) = self.format.stream(idx)
                    && let Ok(st_tb) = time_base(st.time_base)
                {
                    let off = i64::try_from(
                        (i128::from(seg_base_us) * i128::from(st_tb.denominator))
                            / (i128::from(st_tb.numerator.max(1)) * 1_000_000_i128),
                    )
                    .unwrap_or(0);
                    self.stream_pts_offset_ticks[idx] = off;
                    self.stream_dts_offset_ticks[idx] = off;
                    self.stream_next_pts_ticks[idx] = None;
                    self.stream_next_dts_ticks[idx] = None;
                    self.segment_pts_rebased[idx] = true;
                }
            }
            let local_ticks = timestamp_ticks
                .saturating_sub(self.stream_pts_offset_ticks[stream_index as usize])
                .max(0);
            // SAFETY: `self.format.ptr` 由本对象独占且处于已打开状态；`AVSEEK_FLAG_BACKWARD` 仅修改解复用读取游标。
            let rc = unsafe {
                ff::av_seek_frame(
                    self.format.ptr.as_ptr(),
                    stream_index,
                    local_ticks,
                    ff::AVSEEK_FLAG_BACKWARD as c_int,
                )
            };
            if rc < 0 {
                return Err(ffmpeg_status("定位 OSV 分段关键帧", rc));
            }
            self.eof = false;
            return Ok(());
        }

        // SAFETY: `self.format.ptr` 由本对象独占且处于已打开状态；`AVSEEK_FLAG_BACKWARD` 仅修改解复用读取游标。
        let rc = unsafe {
            ff::av_seek_frame(
                self.format.ptr.as_ptr(),
                stream_index,
                timestamp_ticks,
                ff::AVSEEK_FLAG_BACKWARD as c_int,
            )
        };
        if rc < 0 {
            return Err(ffmpeg_status("定位 OSV 关键帧", rc));
        }
        self.eof = false;
        Ok(())
    }

    /// 读下一个 packet。成功且为 `None` 表示 EOF。
    ///
    /// # Errors
    ///
    /// 读取失败返回 [`ErrorCode::IoError`]；packet 结构、时长或 access unit 非法返回
    /// [`ErrorCode::InvalidFormat`]；时间戳换算溢出返回 [`ErrorCode::OutOfBounds`]。
    pub fn read_packet(&mut self) -> Result<Option<DemuxedPacket>> {
        if self.eof {
            return Ok(None);
        }
        loop {
            self.packet.unref();
            // SAFETY: 两个指针都由 self 独占且有效；packet 刚被 unref，可以接收新数据。
            let result =
                unsafe { ff::av_read_frame(self.format.ptr.as_ptr(), self.packet.ptr.as_ptr()) };
            if result == ff::AVERROR_EOF {
                if self.current_segment + 1 < self.segments.len() {
                    let prev_high_pts = self.stream_next_pts_ticks.clone();
                    let prev_high_dts = self.stream_next_dts_ticks.clone();
                    self.switch_to_segment(self.current_segment + 1)?;
                    for s in 0..self.stream_pts_offset_ticks.len() {
                        if let Some(Some(hp)) = prev_high_pts.get(s) {
                            self.stream_pts_offset_ticks[s] = *hp;
                        }
                        if let Some(Some(hd)) = prev_high_dts.get(s) {
                            self.stream_dts_offset_ticks[s] = *hd;
                        }
                    }
                    continue;
                }
                self.eof = true;
                return Ok(None);
            }
            if result < 0 {
                return Err(ffmpeg_status("读取 OSV packet", result));
            }
            // 拷出全部内容后立即归还 payload 引用，成功与失败路径都一样。
            let converted = self.convert_current_packet();
            self.packet.unref();
            return converted.map(Some);
        }
    }

    fn convert_current_packet(&mut self) -> Result<DemuxedPacket> {
        let packet = self.packet.get();
        let invalid = || error(ErrorCode::InvalidFormat, "OSV packet stream/size/data 非法");
        let stream_index = usize::try_from(packet.stream_index).map_err(|_| invalid())?;
        let slot = *self
            .camera_slot_by_stream
            .get(stream_index)
            .ok_or_else(invalid)?;
        let size = usize::try_from(packet.size).map_err(|_| invalid())?;
        if size > MAXIMUM_PACKET_SIZE || (size != 0 && packet.data.is_null()) {
            return Err(invalid());
        }

        let stream = self.format.stream(stream_index).ok_or_else(invalid)?;
        let stream_time_base = time_base(stream.time_base)?;
        let mut timing = packet_timing(packet, stream_time_base)?;
        if !self.segments.is_empty() {
            if !self
                .segment_pts_rebased
                .get(stream_index)
                .copied()
                .unwrap_or(true)
            {
                let first_pts = timing.presentation_ticks.unwrap_or(0);
                let first_dts = timing.decode_ticks.unwrap_or(first_pts);
                if let Some(off_p) = self.stream_pts_offset_ticks.get_mut(stream_index) {
                    *off_p = off_p.saturating_sub(first_pts);
                }
                if let Some(off_d) = self.stream_dts_offset_ticks.get_mut(stream_index) {
                    *off_d = off_d.saturating_sub(first_dts);
                }
                if let Some(rb) = self.segment_pts_rebased.get_mut(stream_index) {
                    *rb = true;
                }
            }
            let pts_off = self
                .stream_pts_offset_ticks
                .get(stream_index)
                .copied()
                .unwrap_or(0);
            let dts_off = self
                .stream_dts_offset_ticks
                .get(stream_index)
                .copied()
                .unwrap_or(0);
            let dur_step = timing.duration_ticks.max(1);
            if let Some(p) = timing.presentation_ticks.as_mut() {
                *p = p.saturating_add(pts_off);
                if let Some(slot_hp) = self.stream_next_pts_ticks.get_mut(stream_index) {
                    let next = p.saturating_add(dur_step);
                    *slot_hp = Some(slot_hp.map_or(next, |prev| prev.max(next)));
                }
            }
            if let Some(d) = timing.decode_ticks.as_mut() {
                let shifted = d.saturating_add(dts_off);
                let monotonic = self
                    .stream_next_dts_ticks
                    .get(stream_index)
                    .and_then(|v| *v)
                    .map_or(shifted, |min_next| shifted.max(min_next));
                *d = monotonic;
                if let Some(slot_hd) = self.stream_next_dts_ticks.get_mut(stream_index) {
                    *slot_hd = Some(monotonic.saturating_add(1));
                }
            }
        }
        let side_data = copy_side_data(packet)?;
        // SAFETY: av_read_frame 成功后 data 指向 size 个字节（size 为 0 时不读）；
        // packet 在拷贝完成前不会被 unref。
        let payload = unsafe { copy_bytes(packet.data, size, MAXIMUM_PACKET_SIZE, "OSV packet") }?;
        let keyframe = packet.flags & ff::AV_PKT_FLAG_KEY as c_int != 0;

        let Some(slot) = slot else {
            return Ok(DemuxedPacket::Opaque(OpaquePacket {
                stream_index: packet.stream_index,
                original_timing: timing,
                data: payload,
                side_data,
                keyframe,
                corrupt: packet.flags & ff::AV_PKT_FLAG_CORRUPT as c_int != 0,
                discard: packet.flags & ff::AV_PKT_FLAG_DISCARD as c_int != 0,
            }));
        };
        let camera = self.info.camera_streams.get(slot).ok_or_else(invalid)?;
        validate_access_unit(&payload, camera.parameter_sets.nal_length_size)?;
        // 三个时间分属不同时钟：PTS 在 presentation 上，DTS 在 decode 上，
        // duration 是 presentation 上的间隔。
        let presentation_time = codec_time(
            timing.presentation_ticks,
            timing.time_base,
            clocks::PRESENTATION,
        )?;
        let decode_time = codec_time(timing.decode_ticks, timing.time_base, clocks::DECODE)?;
        let duration = codec_time(
            Some(timing.duration_ticks),
            timing.time_base,
            clocks::PRESENTATION,
        )?;

        Ok(DemuxedPacket::Camera(CameraVideoPacket {
            camera: camera.camera,
            stream_index: packet.stream_index,
            original_timing: timing,
            side_data,
            sample: VideoSample {
                data: payload,
                presentation_time,
                decode_time,
                duration,
                keyframe,
                parameter_sets: keyframe.then(|| camera.parameter_sets.clone()),
                decoder_configuration_record: keyframe.then(|| camera.hvcc.clone()),
                dolby_vision_configuration: None,
            },
        }))
    }
}

#[cfg(test)]
mod compat_tests {
    use super::*;
    use std::path::PathBuf;
    use std::process::Command;

    struct TempFile(PathBuf);
    impl Drop for TempFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    fn ffmpeg_available() -> bool {
        Command::new("ffmpeg")
            .arg("-version")
            .output()
            .is_ok_and(|o| o.status.success())
    }

    #[test]
    fn demuxes_8bit_main_with_extra_preview_hevc_and_4ch_aac() -> Result<()> {
        if !ffmpeg_available() {
            return Ok(());
        }
        let path = std::env::temp_dir().join(format!(
            "pano_compat_8bit_3hevc_{}.mp4",
            std::process::id()
        ));
        let _guard = TempFile(path.clone());
        let status = Command::new("ffmpeg")
            .args([
                "-y",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=320x320:rate=30:duration=0.1",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=320x320:rate=30:duration=0.1",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=160x160:rate=30:duration=0.1",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:sample_rate=48000:duration=0.1",
                "-filter_complex",
                "[3:a]pan=quad|c0=c0|c1=c0|c2=c0|c3=c0[a4]",
                "-map",
                "0:v",
                "-map",
                "1:v",
                "-map",
                "2:v",
                "-map",
                "[a4]",
                "-c:v",
                "libx265",
                "-tag:v",
                "hvc1",
                "-pix_fmt",
                "yuv420p",
                "-color_primaries",
                "bt709",
                "-color_trc",
                "bt709",
                "-colorspace",
                "bt709",
                "-color_range",
                "tv",
                "-x265-params",
                "log-level=error",
                "-c:a",
                "aac",
            ])
            .arg(&path)
            .status();
        let Ok(st) = status else {
            return Ok(());
        };
        if !st.success() {
            return Ok(());
        }
        let demuxer = Demuxer::open(&path.to_string_lossy())?;
        let info = demuxer.info();
        assert_eq!(info.camera_streams[0].width, 320);
        assert_eq!(info.camera_streams[0].height, 320);
        assert_eq!(info.camera_streams[0].bit_depth(), 8);
        assert_eq!(info.camera_streams[1].width, 320);
        assert_eq!(info.camera_streams[1].bit_depth(), 8);
        // 第 3 路低分辨率预览 HEVC 应降级进入 opaque_streams，同时保留 4 声道 AAC。
        assert!(info
            .opaque_streams
            .iter()
            .any(|s| s.media_kind == MediaKind::Video && s.width == 160));
        assert!(info
            .opaque_streams
            .iter()
            .any(|s| s.media_kind == MediaKind::Audio && s.codec_name == "aac" && s.channel_count == 4));
        Ok(())
    }

    #[test]
    fn demuxes_10bit_bt2020_hlg_full_range_and_lpcm_audio() -> Result<()> {
        if !ffmpeg_available() {
            return Ok(());
        }
        let path = std::env::temp_dir().join(format!(
            "pano_compat_10bit_hlg_{}.mp4",
            std::process::id()
        ));
        let _guard = TempFile(path.clone());
        let status = Command::new("ffmpeg")
            .args([
                "-y",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=320x320:rate=30:duration=0.1",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=320x320:rate=30:duration=0.1",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:sample_rate=48000:duration=0.1",
                "-filter_complex",
                "[0:v]setparams=color_primaries=bt2020:color_trc=arib-std-b67:colorspace=bt2020nc:range=full[v0];[1:v]setparams=color_primaries=bt2020:color_trc=arib-std-b67:colorspace=bt2020nc:range=full[v1]",
                "-map",
                "[v0]",
                "-map",
                "[v1]",
                "-map",
                "2:a",
                "-c:v",
                "libx265",
                "-tag:v",
                "hvc1",
                "-pix_fmt",
                "yuv420p10le",
                "-movflags",
                "+write_colr",
                "-color_primaries",
                "bt2020",
                "-color_trc",
                "arib-std-b67",
                "-colorspace",
                "bt2020nc",
                "-color_range",
                "pc",
                "-x265-params",
                "log-level=error:colorprim=bt2020:transfer=arib-std-b67:colormatrix=bt2020nc:range=full",
                "-strict",
                "-2",
                "-c:a",
                "pcm_s16le",
            ])
            .arg(&path)
            .status();
        let Ok(st) = status else {
            return Ok(());
        };
        if !st.success() {
            return Ok(());
        }
        let demuxer = Demuxer::open(&path.to_string_lossy())?;
        let info = demuxer.info();
        assert_eq!(info.camera_streams[0].bit_depth(), 10);
        assert_eq!(info.camera_streams[0].color.primaries, ColorPrimaries::Bt2020);
        assert_eq!(info.camera_streams[0].color.transfer, TransferFunction::Hlg);
        assert_eq!(info.camera_streams[0].color.matrix, ColorMatrix::Bt2020Ncl);
        assert_eq!(info.camera_streams[0].color.range, ColorRange::Full);
        assert_eq!(info.camera_streams[0].pixel_range, PixelRange::FullRange);
        assert!(info
            .opaque_streams
            .iter()
            .any(|s| s.media_kind == MediaKind::Audio && s.codec_name == "pcm_s16le"));
        Ok(())
    }
}
