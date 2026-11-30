// SPDX-License-Identifier: LicenseRef-Proprietary

//! 基于 libavformat mux API 的实现。
//!
//! 只用 `AVFormatContext`、`AVStream`、`AVCodecParameters` 与 `AVPacket` 的基础
//! ABI；**绝不**查找、打开或调用任何 encoder/decoder。
//!
//! 时间戳换算在 `i128` 上做：`value × denominator` 在长片上会溢出 `i64`，而换算
//! 必须精确，不能取整。

use core::ffi::{CStr, c_int};
use core::ptr::{self, NonNull};
use std::ffi::{CString, OsString};
use std::fs::{self, OpenOptions};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use pano_container_hevc::{
    DecoderConfigurationRecord, ParameterSets, extract_parameter_sets, parse_configuration_record,
    validate_access_unit,
};
use pano_container_osv::{MediaKind, OpaquePacket, OpaqueStreamInfo, PixelRange, TimeBase};
use pano_contracts::{ColorMatrix, ColorPrimaries, ColorRange, TransferFunction};
use pano_core::{Error, ErrorCode, MediaTime, Result, Status, domain};
use pano_sys_ffmpeg as ff;

#[path = "async_output.rs"]
mod async_output;
use async_output::AsyncOutput;

use crate::{MuxerConfig, Rational, StreamFormat, VideoSample};

const MAXIMUM_SAMPLE_SIZE: usize = 512 * 1024 * 1024;
const MAXIMUM_AUDIO_PREFIX_BYTES: usize = 8 * 1024 * 1024;
const MAXIMUM_AUDIO_PREFIX_PACKETS: usize = 4096;
const MAXIMUM_AUDIO_PACKET_SIZE: usize = 1024 * 1024;
const MAXIMUM_AUDIO_TRACKS: usize = 8;
const AAC_SAMPLE_RATES: [u32; 13] = [
    96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000, 7350,
];
const SKIP_SAMPLES_SIZE: usize = 10;

fn error(code: ErrorCode, message: impl Into<String>) -> Error {
    Error::new(domain::CONTRACTS, code, message)
}

const fn mktag(a: u8, b: u8, c: u8, d: u8) -> u32 {
    (a as u32) | ((b as u32) << 8) | ((c as u32) << 16) | ((d as u32) << 24)
}

const HVC1: u32 = mktag(b'h', b'v', b'c', b'1');
const MP4A: u32 = mktag(b'm', b'p', b'4', b'a');

const fn gcd(mut a: i32, mut b: i32) -> i32 {
    while b != 0 {
        let rest = a % b;
        a = b;
        b = rest;
    }
    a.abs()
}

const MAXIMUM_AUDIO_EXTRADATA_BYTES: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AudioCodecKind {
    Aac,
    PcmS16Le,
    PcmS16Be,
    PcmS24Le,
    PcmS24Be,
    PcmS32Le,
    PcmS32Be,
    PcmF32Le,
}

fn resolve_audio_codec(codec_name: &str) -> Option<AudioCodecKind> {
    match codec_name {
        "aac" => Some(AudioCodecKind::Aac),
        "pcm_s16le" => Some(AudioCodecKind::PcmS16Le),
        "pcm_s16be" => Some(AudioCodecKind::PcmS16Be),
        "pcm_s24le" => Some(AudioCodecKind::PcmS24Le),
        "pcm_s24be" => Some(AudioCodecKind::PcmS24Be),
        "pcm_s32le" => Some(AudioCodecKind::PcmS32Le),
        "pcm_s32be" => Some(AudioCodecKind::PcmS32Be),
        "pcm_f32le" => Some(AudioCodecKind::PcmF32Le),
        _ => None,
    }
}

fn validate_one_audio_stream(stream: &OpaqueStreamInfo) -> Result<AudioCodecKind> {
    if stream.stream_index < 0
        || stream.media_kind != MediaKind::Audio
        || !stream.time_base.valid()
        || !(1..=8).contains(&stream.channel_count)
    {
        return Err(error(
            ErrorCode::Unsupported,
            "MP4 音轨需要合法的流号、time_base 与 1..=8 声道",
        ));
    }
    let Some(kind) = resolve_audio_codec(&stream.codec_name) else {
        return Err(error(
            ErrorCode::Unsupported,
            format!("MP4 音轨不支持编解码器：{}", stream.codec_name),
        ));
    };
    match kind {
        AudioCodecKind::Aac => {
            if !(2..=MAXIMUM_AUDIO_EXTRADATA_BYTES).contains(&stream.codec_extradata.len())
                || !(8000..=96000).contains(&stream.sample_rate)
            {
                return Err(error(
                    ErrorCode::Unsupported,
                    "MP4 AAC 音轨需要 8..96 kHz 采样率与 2..64 字节 AudioSpecificConfig",
                ));
            }
            let high = stream.codec_extradata[0];
            let low = stream.codec_extradata[1];
            let asc = (u32::from(high) << 8) | u32::from(low);
            let aot = asc >> 11;
            if !matches!(aot, 2 | 5 | 29) {
                return Err(error(
                    ErrorCode::Unsupported,
                    "MP4 AAC 音轨仅支持 AAC-LC / HE-AAC AudioSpecificConfig",
                ));
            }
            let rate_index = ((asc >> 7) & 15) as usize;
            if rate_index != 15 {
                let rate_matches = AAC_SAMPLE_RATES
                    .get(rate_index)
                    .is_some_and(|rate| *rate == stream.sample_rate);
                if !rate_matches {
                    return Err(error(
                        ErrorCode::Unsupported,
                        "AAC AudioSpecificConfig 采样率与流信息不一致",
                    ));
                }
            }
            let chan_cfg = (asc >> 3) & 15;
            // chan_cfg == 0 表示后续带 Program Config Element（常见于 4 声道空间音频/Ambisonics）；
            // chan_cfg == 1..=6 对应 1..6 声道，7 对应 8 声道。
            let expected_channels = match chan_cfg {
                0 => stream.channel_count,
                1..=6 => chan_cfg,
                7 => 8,
                _ => 0,
            };
            if expected_channels != stream.channel_count {
                return Err(error(
                    ErrorCode::Unsupported,
                    "AAC AudioSpecificConfig 声道配置与流声道数不一致",
                ));
            }
        }
        AudioCodecKind::PcmS16Le
        | AudioCodecKind::PcmS16Be
        | AudioCodecKind::PcmS24Le
        | AudioCodecKind::PcmS24Be
        | AudioCodecKind::PcmS32Le
        | AudioCodecKind::PcmS32Be
        | AudioCodecKind::PcmF32Le => {
            if !(8000..=192_000).contains(&stream.sample_rate)
                || stream.codec_extradata.len() > MAXIMUM_AUDIO_EXTRADATA_BYTES
            {
                return Err(error(
                    ErrorCode::Unsupported,
                    "MP4 LPCM 音轨采样率必须在 8..192 kHz",
                ));
            }
        }
    }
    Ok(kind)
}

/// 音轨是否受本 MP4 封装器支持直通（支持 1..8 声道 AAC-LC/HE-AAC 含 4ch 空间音频及 LPCM）。
#[must_use]
pub fn is_supported_audio_stream(stream: &OpaqueStreamInfo) -> bool {
    validate_one_audio_stream(stream).is_ok()
}

fn validate_audio_streams(streams: &[OpaqueStreamInfo]) -> Status {
    if streams.len() > MAXIMUM_AUDIO_TRACKS {
        return Err(error(ErrorCode::OutOfBounds, "MP4 最多接受 8 路直通音轨"));
    }
    for (position, stream) in streams.iter().enumerate() {
        validate_one_audio_stream(stream)?;
        if streams
            .iter()
            .take(position)
            .any(|earlier| earlier.stream_index == stream.stream_index)
        {
            return Err(error(
                ErrorCode::InvalidArgument,
                "直通音轨原 stream_index 重复",
            ));
        }
    }
    Ok(())
}

fn scale_i128_rounded(numerator: i128, denominator: i128) -> i128 {
    if numerator % denominator == 0 {
        numerator / denominator
    } else if numerator >= 0 {
        (numerator + denominator / 2) / denominator
    } else {
        (numerator - denominator / 2) / denominator
    }
}

fn audio_ticks(value: i64, source: TimeBase, rate: u32) -> Result<i64> {
    if !source.valid() || value == ff::AV_NOPTS_VALUE {
        return Err(error(
            ErrorCode::InvalidArgument,
            "音轨时间戳或 time_base 无效",
        ));
    }
    let scaled = i128::from(value) * i128::from(source.numerator) * i128::from(rate);
    let denominator = i128::from(source.denominator);
    let ticks = scale_i128_rounded(scaled, denominator);
    if ticks <= i128::from(i64::MIN) || ticks > i128::from(i64::MAX) {
        return Err(error(
            ErrorCode::OutOfBounds,
            "音轨时间戳换算为 sample ticks 后溢出 int64",
        ));
    }
    Ok(ticks as i64)
}

fn path_entry_exists(path: &str) -> bool {
    // lstat 语义：悬空符号链接也算已存在。
    fs::symlink_metadata(path).is_ok()
}

/// 与 `strerror` 等价的系统错误描述，去掉标准库追加的 `(os error N)`。
fn errno_status(operation: &str, failure: &io::Error) -> Error {
    let code = failure.raw_os_error().unwrap_or(0);
    let text = failure.to_string();
    let suffix = format!(" (os error {code})");
    let text = text.strip_suffix(suffix.as_str()).unwrap_or(&text);
    error(
        ErrorCode::IoError,
        format!("{operation} 失败（errno {code}）：{text}"),
    )
}

/// mkstemp 风格的 6 字符后缀。只要求同目录内不碰撞，碰撞时由 `create_new` 重试。
fn random_suffix(state: &mut u64) -> String {
    const ALPHABET: &[u8; 62] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
    (0..6)
        .map(|_| {
            // splitmix64。
            *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut mixed = *state;
            mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            mixed ^= mixed >> 31;
            char::from(ALPHABET[(mixed % 62) as usize])
        })
        .collect()
}

fn create_temporary_output(output_path: &str) -> Result<(PathBuf, fs::File)> {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let target = Path::new(output_path);
    // `Path::file_name` 会忽略末尾的 `/`；带 `/` 结尾的路径没有普通文件名。
    let filename = if output_path.ends_with('/') {
        None
    } else {
        target.file_name()
    };
    let Some(filename) = filename.filter(|name| *name != "." && *name != "..") else {
        return Err(error(
            ErrorCode::InvalidArgument,
            "MP4 输出路径必须包含普通文件名",
        ));
    };
    let parent = match target.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.to_path_buf(),
        _ => PathBuf::from("."),
    };
    let mut prefix = OsString::from(".");
    prefix.push(filename);
    prefix.push(".panostitchkit-");

    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_nanos() as u64);
    let mut state = nanos
        ^ (u64::from(std::process::id()) << 32)
        ^ COUNTER
            .fetch_add(1, Ordering::Relaxed)
            .wrapping_mul(0x2545_f491_4f6c_dd1d);
    let mut last_error = io::Error::from(io::ErrorKind::AlreadyExists);
    for _ in 0..128 {
        let mut name = prefix.clone();
        name.push(random_suffix(&mut state));
        let candidate = parent.join(name);
        let mut options = OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        match options.open(&candidate) {
            Ok(file) => return Ok((candidate, file)),
            Err(failure) if failure.kind() == io::ErrorKind::AlreadyExists => {
                last_error = failure;
            }
            Err(failure) => {
                return Err(errno_status("在目标目录创建 MP4 临时文件", &failure));
            }
        }
    }
    Err(errno_status("在目标目录创建 MP4 临时文件", &last_error))
}

fn ffmpeg_status(operation: &str, code: c_int) -> Error {
    let mut text = [0_u8; ff::AV_ERROR_MAX_STRING_SIZE as usize];
    // SAFETY: `text` 是长度为 `text.len()` 的可写缓冲，av_strerror 最多写入这么多
    // 字节并以 NUL 结尾；调用期间缓冲一直有效。
    unsafe { ff::av_strerror(code, text.as_mut_ptr().cast(), text.len()) };
    let detail = CStr::from_bytes_until_nul(&text)
        .map(|value| value.to_string_lossy().into_owned())
        .unwrap_or_default();
    error(
        ErrorCode::IoError,
        format!("{operation} 失败（FFmpeg {code}）：{detail}"),
    )
}

fn ffmpeg_color_primaries(primaries: ColorPrimaries) -> ff::AVColorPrimaries {
    match primaries {
        ColorPrimaries::Bt709 | ColorPrimaries::Unspecified => ff::AVCOL_PRI_BT709,
        ColorPrimaries::Bt2020 => ff::AVCOL_PRI_BT2020,
        ColorPrimaries::P3 => ff::AVCOL_PRI_SMPTE432,
    }
}

fn ffmpeg_color_trc(transfer: TransferFunction) -> ff::AVColorTransferCharacteristic {
    match transfer {
        TransferFunction::Bt709 | TransferFunction::Unspecified => ff::AVCOL_TRC_BT709,
        TransferFunction::Pq => ff::AVCOL_TRC_SMPTE2084,
        TransferFunction::Hlg => ff::AVCOL_TRC_ARIB_STD_B67,
        TransferFunction::SRgb => ff::AVCOL_TRC_IEC61966_2_1,
        TransferFunction::Linear => ff::AVCOL_TRC_LINEAR,
    }
}

fn ffmpeg_color_space(matrix: ColorMatrix, primaries: ColorPrimaries) -> Result<ff::AVColorSpace> {
    match matrix {
        ColorMatrix::Bt709 => Ok(ff::AVCOL_SPC_BT709),
        ColorMatrix::Bt2020Ncl => Ok(ff::AVCOL_SPC_BT2020_NCL),
        ColorMatrix::Bt601 => Ok(ff::AVCOL_SPC_SMPTE170M),
        ColorMatrix::Unspecified => Ok(if primaries == ColorPrimaries::Bt2020 {
            ff::AVCOL_SPC_BT2020_NCL
        } else {
            ff::AVCOL_SPC_BT709
        }),
        ColorMatrix::Identity => Err(error(
            ErrorCode::Unsupported,
            "MP4 YCbCr 封装不支持 RGB Identity 矩阵",
        )),
    }
}

fn ffmpeg_color_range(range: PixelRange) -> ff::AVColorRange {
    match range {
        PixelRange::VideoRange => ff::AVCOL_RANGE_MPEG,
        PixelRange::FullRange => ff::AVCOL_RANGE_JPEG,
    }
}

fn profile_compatible(configuration: &DecoderConfigurationRecord, profile: u8) -> bool {
    let compatibility =
        (configuration.profile_compatibility_flags & (1_u32 << (31 - u32::from(profile)))) != 0;
    configuration.profile_idc == profile || compatibility
}

fn reduce_rational(value: Rational) -> Rational {
    let divisor = gcd(value.numerator, value.denominator);
    if divisor <= 1 {
        value
    } else {
        Rational::new(value.numerator / divisor, value.denominator / divisor)
    }
}

fn validate_config(config: &MuxerConfig) -> Status {
    if config.output_path.is_empty() {
        return Err(error(ErrorCode::InvalidArgument, "MP4 输出路径不能为空"));
    }
    if config.output_path.contains("://") {
        return Err(error(
            ErrorCode::Unsupported,
            "MP4 mux 第一版只允许本地文件路径",
        ));
    }
    if !config.overwrite_existing && path_entry_exists(&config.output_path) {
        return Err(error(
            ErrorCode::InvalidArgument,
            "MP4 输出路径已存在；必须显式允许原子覆盖",
        ));
    }
    let int_max = c_int::MAX as u32;
    if config.width == 0
        || config.height == 0
        || config.width % 2 != 0
        || config.height % 2 != 0
        || config.width > int_max
        || config.height > int_max
    {
        return Err(error(
            ErrorCode::InvalidArgument,
            "MP4 视频宽高必须为 int 范围内的非零偶数",
        ));
    }
    if !config.time_base.valid() || !config.frame_rate.valid() {
        return Err(error(
            ErrorCode::InvalidArgument,
            "MP4 time_base/frameRate 必须为正有理数",
        ));
    }
    // 校验色彩学各分量均可映射到标准 MP4 nclx/colr 标签（支持 BT.709 / BT.2020 / P3 /
    // HLG / PQ / sRGB / Limited / Full）。
    let _ = ffmpeg_color_primaries(config.color.primaries);
    let _ = ffmpeg_color_trc(config.color.transfer);
    let _ = ffmpeg_color_space(config.color.matrix, config.color.primaries)?;
    if matches!(
        (config.color.range, config.pixel_range),
        (ColorRange::Full, PixelRange::VideoRange) | (ColorRange::Limited, PixelRange::FullRange)
    ) {
        return Err(error(
            ErrorCode::InvalidArgument,
            "MP4 配置中的 color.range 与 pixel_range 冲突",
        ));
    }
    Ok(())
}

/// 把带时钟标签的样本时间换算到轨道时基（可整除时无损精确，非整除时就近取整）。
fn exact_ticks(time: MediaTime, time_base: Rational, label: &str) -> Result<i64> {
    if time.timescale() <= 0 {
        return Err(error(ErrorCode::InvalidArgument, format!("{label} 缺失")));
    }
    let numerator = i128::from(time.value()) * i128::from(time_base.denominator);
    let denominator = i128::from(time.timescale()) * i128::from(time_base.numerator);
    if denominator <= 0 {
        return Err(error(
            ErrorCode::InvalidArgument,
            format!("{label} 无法换算到配置的 MP4 time_base"),
        ));
    }
    let ticks = scale_i128_rounded(numerator, denominator);
    i64::try_from(ticks)
        .map_err(|_| error(ErrorCode::OutOfBounds, format!("{label} 换算后超过 int64")))
}

fn access_unit_has_irap(data: &[u8]) -> Result<bool> {
    validate_access_unit(data, 4)?;
    let mut found_irap = false;
    let mut offset = 0_usize;
    // 上面已校验每个长度字段都落在 access unit 内；这里仍按受检访问遍历。
    while let Some(length) = data.get(offset..offset.saturating_add(4)) {
        let nal_size = u32::from_be_bytes([length[0], length[1], length[2], length[3]]) as usize;
        offset += 4;
        let Some(header) = data.get(offset) else {
            break;
        };
        let nal_type = (header >> 1) & 0x3f;
        if (16..=23).contains(&nal_type) {
            found_irap = true;
        }
        offset = offset.saturating_add(nal_size);
    }
    Ok(found_irap)
}

fn validate_decoder_configuration(
    bytes: &[u8],
    format: StreamFormat,
) -> Result<DecoderConfigurationRecord> {
    let main8 = format == StreamFormat::Main8Yuv420;
    let depth = if main8 { 0 } else { 2 };
    let parsed = parse_configuration_record(bytes)?;
    if !profile_compatible(&parsed, if main8 { 1 } else { 2 })
        || parsed.chroma_format_idc != 1
        || parsed.bit_depth_luma_minus8 != depth
        || parsed.bit_depth_chroma_minus8 != depth
        || parsed.nal_length_size != 4
    {
        return Err(error(
            ErrorCode::Unsupported,
            "MP4 hvcC profile/bit depth must match the selected 4:2:0 stream format with 4-byte NAL lengths",
        ));
    }
    extract_parameter_sets(&parsed)?;
    Ok(parsed)
}

/// 输出侧 `AVFormatContext` 的所有者。
///
/// # Invariants
///
/// `ptr` 来自成功的 `avformat_alloc_output_context2`，由本对象独占；[`Drop`] 时
/// 先排空并回收自定义 AVIO 与写线程，再用 `avformat_free_context` 释放上下文
/// （连同它拥有的 stream、codecpar 与 extradata）。
struct OutputContext {
    ptr: NonNull<ff::AVFormatContext>,
    io: Option<AsyncOutput>,
}

impl OutputContext {
    fn get(&self) -> &ff::AVFormatContext {
        // SAFETY: 按类型不变量，`ptr` 指向由本对象独占的有效上下文；引用借用 self。
        unsafe { self.ptr.as_ref() }
    }

    fn get_mut(&mut self) -> &mut ff::AVFormatContext {
        // SAFETY: 按类型不变量，`ptr` 有效且由本对象独占；`&mut self` 保证没有别的
        // 引用同时存在。
        unsafe { self.ptr.as_mut() }
    }

    fn stream_pointer(&self, index: usize) -> Option<*mut ff::AVStream> {
        let context = self.get();
        if context.streams.is_null() || index >= context.nb_streams as usize {
            return None;
        }
        // SAFETY: streams 指向 nb_streams 个元素的数组，index 已确认在范围内，
        // 偏移结果仍在该数组内。
        let slot = unsafe { context.streams.add(index) };
        // SAFETY: slot 指向数组内一个已初始化的元素。
        Some(unsafe { *slot })
    }

    fn stream(&self, index: usize) -> Option<&ff::AVStream> {
        let pointer = self.stream_pointer(index)?;
        // SAFETY: 元素要么为空（得到 None），要么指向归上下文所有的 AVStream；
        // 返回的引用借用 self。
        unsafe { pointer.as_ref() }
    }

    fn stream_mut(&mut self, index: usize) -> Option<&mut ff::AVStream> {
        let pointer = self.stream_pointer(index)?;
        // SAFETY: 同上；`&mut self` 保证没有别的引用指向这个 stream。
        unsafe { pointer.as_mut() }
    }

    /// 新建一个 stream，返回它在上下文中的 index。
    fn add_stream(&mut self) -> Option<usize> {
        // SAFETY: 上下文有效；codec 传空表示不关联任何 encoder。新 stream 归上下文
        // 所有，由 avformat_free_context 释放。
        let stream = unsafe { ff::avformat_new_stream(self.ptr.as_ptr(), ptr::null()) };
        // SAFETY: 非空时指向刚创建、归上下文所有的 stream。
        let stream = unsafe { stream.as_ref() }?;
        usize::try_from(stream.index).ok()
    }

    /// 关闭 `pb`。已关闭时返回 0。
    fn close_io(&mut self) -> c_int {
        let Some(io) = self.io.take() else { return 0 };
        self.get_mut().pb = ptr::null_mut();
        io.close()
    }
}

impl Drop for OutputContext {
    fn drop(&mut self) {
        self.close_io();
        // SAFETY: 按类型不变量，上下文由本对象独占；pb 已关闭，这里是唯一一次释放。
        unsafe { ff::avformat_free_context(self.ptr.as_ptr()) };
    }
}

fn codec_parameters_mut(stream: &mut ff::AVStream) -> Option<&mut ff::AVCodecParameters> {
    // SAFETY: codecpar 由 avformat_new_stream 分配并归 stream 所有；空指针得到 None。
    // 返回的引用借用 `stream`，因此独占。
    unsafe { stream.codecpar.as_mut() }
}

fn codec_parameters(stream: &ff::AVStream) -> Option<&ff::AVCodecParameters> {
    // SAFETY: 同上，只读借用。
    unsafe { stream.codecpar.as_ref() }
}

/// 把 `bytes` 拷进新分配、带 padding 的 extradata，所有权交给 `parameters`。
///
/// 调用前 `parameters.extradata` 必须为空（新建的 stream 即如此）。
fn set_extradata(parameters: &mut ff::AVCodecParameters, bytes: &[u8]) -> bool {
    let Ok(size) = c_int::try_from(bytes.len()) else {
        return false;
    };
    // SAFETY: av_mallocz 没有前置条件；返回空指针表示分配失败。
    let raw = unsafe { ff::av_mallocz(bytes.len() + ff::AV_INPUT_BUFFER_PADDING_SIZE as usize) }
        .cast::<u8>();
    if raw.is_null() {
        return false;
    }
    // SAFETY: raw 是刚分配的、至少 bytes.len() 字节的可写缓冲，与 bytes 不重叠。
    unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), raw, bytes.len()) };
    // 所有权交给 codecpar：avformat_free_context 用 av_free 释放它。
    parameters.extradata = raw;
    parameters.extradata_size = size;
    true
}

/// `AVPacket` 的所有者。
///
/// # Invariants
///
/// `ptr` 来自 `av_packet_alloc`，由本对象独占，[`Drop`] 时用 `av_packet_free` 释放。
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

    fn get_mut(&mut self) -> &mut ff::AVPacket {
        // SAFETY: 按类型不变量，`ptr` 有效且由本对象独占；`&mut self` 保证独占。
        unsafe { self.ptr.as_mut() }
    }

    /// 分配 payload 并拷入 `data`。失败时返回 `FFmpeg` 错误码。
    fn fill_payload(&mut self, data: &[u8]) -> core::result::Result<(), c_int> {
        let size = c_int::try_from(data.len()).map_err(|_| -22)?;
        // SAFETY: packet 有效且是空白状态；size 非负。
        let result = unsafe { ff::av_new_packet(self.ptr.as_ptr(), size) };
        if result < 0 {
            return Err(result);
        }
        let destination = self.get_mut().data;
        if !data.is_empty() {
            // SAFETY: av_new_packet 成功后 data 指向至少 size 字节的可写缓冲，与
            // 调用方切片不重叠。
            unsafe { ptr::copy_nonoverlapping(data.as_ptr(), destination, data.len()) };
        }
        Ok(())
    }

    /// 追加一块 side data。
    fn add_side_data(&mut self, kind: ff::AVPacketSideDataType, data: &[u8]) -> bool {
        // SAFETY: packet 有效；FFmpeg 分配 data.len() 字节并归 packet 所有。
        let destination =
            unsafe { ff::av_packet_new_side_data(self.ptr.as_ptr(), kind, data.len()) };
        if destination.is_null() {
            return false;
        }
        // SAFETY: destination 是刚分配的 data.len() 字节可写缓冲，与 data 不重叠。
        unsafe { ptr::copy_nonoverlapping(data.as_ptr(), destination, data.len()) };
        true
    }
}

impl Drop for OwnedPacket {
    fn drop(&mut self) {
        let mut raw = self.ptr.as_ptr();
        // SAFETY: 按类型不变量，raw 由本对象独占；这里是唯一一次释放。
        unsafe { ff::av_packet_free(&raw mut raw) };
    }
}

#[derive(Debug)]
struct AudioTrack {
    config: OpaqueStreamInfo,
    stream: Option<usize>,
    last_dts: Option<i64>,
    count: usize,
}

/// 本构建是否带有 MP4 封装能力。
#[must_use]
pub fn available() -> bool {
    true
}

/// HEVC + 可选 AAC 直通的 MP4 封装器。
///
/// 同一实例的所有方法由调用方串行调用。任何一步失败都会中止输出：删除临时文件，
/// 之后的调用都返回第一次失败的错误。
pub struct HevcMuxer {
    config: MuxerConfig,
    output: Option<OutputContext>,
    video_stream: usize,
    audio: Vec<AudioTrack>,
    audio_prefix: Vec<OpaquePacket>,
    audio_prefix_bytes: usize,
    decoder_configuration: Vec<u8>,
    parameter_sets: ParameterSets,
    last_dts: Option<i64>,
    sample_count: usize,
    temporary_path: Option<PathBuf>,
    header_written: bool,
    is_finished: bool,
    failure: Option<Error>,
}

// SAFETY: HevcMuxer 独占它的 AVFormatContext（以及其中的 stream 与 AVIOContext），
// 这些对象不绑定创建线程；所有访问都经过 &mut self，因此整体移交给另一个线程是
// 安全的。
unsafe impl Send for HevcMuxer {}

impl core::fmt::Debug for HevcMuxer {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("HevcMuxer")
            .field("config", &self.config)
            .field("sample_count", &self.sample_count)
            .field("audio", &self.audio)
            .field("header_written", &self.header_written)
            .field("is_finished", &self.is_finished)
            .field("failure", &self.failure)
            .finish_non_exhaustive()
    }
}

impl Drop for HevcMuxer {
    fn drop(&mut self) {
        self.cleanup();
    }
}

/// Transfer a libavutil allocation to the stream's side-data array.
fn add_hdr_data<T>(
    par: &mut ff::AVCodecParameters,
    kind: ff::AVPacketSideDataType,
    alloc: unsafe extern "C" fn(*mut usize) -> *mut T,
    fill: impl FnOnce(&mut T),
) -> Status {
    let mut size = 0;
    // SAFETY: allocator returns initialized storage for T and fills the byte length.
    let p = unsafe { alloc(&mut size) };
    let mut p = NonNull::new(p).ok_or_else(|| error(ErrorCode::IoError, "无法分配 HDR 元数据"))?;
    // SAFETY: this function owns the allocation until it transfers it to FFmpeg.
    fill(unsafe { p.as_mut() });
    // SAFETY: FFmpeg takes ownership of the allocation only when this call succeeds.
    let added = unsafe {
        ff::av_packet_side_data_add(
            &raw mut par.coded_side_data,
            &raw mut par.nb_coded_side_data,
            kind,
            p.as_ptr().cast(),
            size,
            0,
        )
    };
    if added.is_null() {
        // SAFETY: the allocation still belongs to us on failure.
        unsafe { ff::av_free(p.as_ptr().cast()) };
        return Err(error(ErrorCode::IoError, "无法写入 HDR 元数据"));
    }
    Ok(())
}

fn set_hdr_metadata(
    par: &mut ff::AVCodecParameters,
    config: &MuxerConfig,
    dolby: Option<&[u8]>,
) -> Status {
    if let Some(record) = dolby {
        if record.len() < 5 {
            return Err(error(ErrorCode::InvalidFormat, "Dolby Vision 配置过短"));
        }
        add_hdr_data(par, ff::AV_PKT_DATA_DOVI_CONF, ff::av_dovi_alloc, |m| {
            m.dv_version_major = record[0];
            m.dv_version_minor = record[1];
            m.dv_profile = record[2] >> 1;
            m.dv_level = ((record[2] & 1) << 5) | (record[3] >> 3);
            m.rpu_present_flag = (record[3] >> 2) & 1;
            m.el_present_flag = (record[3] >> 1) & 1;
            m.bl_present_flag = record[3] & 1;
            m.dv_bl_signal_compatibility_id = record[4] >> 4;
        })?;
    }
    if config.studio_hdr_metadata {
        match config.color.transfer {
            TransferFunction::Pq => add_hdr_data(
                par,
                ff::AV_PKT_DATA_CONTENT_LIGHT_LEVEL,
                ff::av_content_light_metadata_alloc,
                |m| {
                    m.MaxCLL = 1600;
                    m.MaxFALL = 400;
                },
            )?,
            TransferFunction::Hlg if ff::PANO_AMBIENT_SIDE_DATA >= 0 => add_hdr_data(
                par,
                ff::PANO_AMBIENT_SIDE_DATA as _,
                ff::av_ambient_viewing_environment_alloc,
                |m| {
                    m.ambient_illuminance = ff::AVRational { num: 314, den: 1 };
                    m.ambient_light_x = ff::AVRational {
                        num: 15635,
                        den: 50000,
                    };
                    m.ambient_light_y = ff::AVRational {
                        num: 16450,
                        den: 50000,
                    };
                },
            )?,
            _ => {}
        }
    }
    Ok(())
}

impl HevcMuxer {
    /// 创建只有视频轨的封装器。只验证配置与目标存在性，**不提前创建文件**。
    ///
    /// # Errors
    ///
    /// 配置非法、目标已存在且不允许覆盖时返回 [`ErrorCode::InvalidArgument`]；URL 或
    /// 非 limited-range BT.709 返回 [`ErrorCode::Unsupported`]。
    pub fn create(config: &MuxerConfig) -> Result<Self> {
        Self::create_with_audio(config, &[])
    }

    /// 创建带至多 8 路 AAC-LC mono/stereo 直通音轨（2 字节 `AudioSpecificConfig`、
    /// 1024 sample 帧）的封装器。原 `stream_index` 必须唯一。
    ///
    /// # Errors
    ///
    /// 同 [`HevcMuxer::create`]；音轨不符合约定返回 [`ErrorCode::Unsupported`]，
    /// 超过 8 路返回 [`ErrorCode::OutOfBounds`]，`stream_index` 重复返回
    /// [`ErrorCode::InvalidArgument`]。
    pub fn create_with_audio(
        config: &MuxerConfig,
        audio_streams: &[OpaqueStreamInfo],
    ) -> Result<Self> {
        validate_config(config)?;
        validate_audio_streams(audio_streams)?;
        let mut normalized = config.clone();
        normalized.time_base = reduce_rational(normalized.time_base);
        normalized.frame_rate = reduce_rational(normalized.frame_rate);
        Ok(Self {
            config: normalized,
            output: None,
            video_stream: 0,
            audio: audio_streams
                .iter()
                .map(|stream| AudioTrack {
                    config: stream.clone(),
                    stream: None,
                    last_dts: None,
                    count: 0,
                })
                .collect(),
            audio_prefix: Vec::new(),
            audio_prefix_bytes: 0,
            decoder_configuration: Vec::new(),
            parameter_sets: ParameterSets::default(),
            last_dts: None,
            sample_count: 0,
            temporary_path: None,
            header_written: false,
            is_finished: false,
            failure: None,
        })
    }

    /// 已写入的视频样本数。
    #[must_use]
    pub fn sample_count(&self) -> usize {
        self.sample_count
    }

    /// 已接受的音频 packet 数（含尚在前缀缓存里的）。
    #[must_use]
    pub fn audio_sample_count(&self) -> usize {
        self.audio.iter().map(|track| track.count).sum()
    }

    /// 是否已成功提交。
    #[must_use]
    pub fn finished(&self) -> bool {
        self.is_finished
    }

    /// 记录第一次失败并清理。返回第一次失败的错误。
    fn abort(&mut self, failure: Error) -> Error {
        let first = self.failure.get_or_insert(failure).clone();
        self.cleanup();
        first
    }

    fn cleanup(&mut self) {
        self.audio_prefix.clear();
        self.audio_prefix_bytes = 0;
        for track in &mut self.audio {
            track.stream = None;
        }
        // 先关 pb、释放上下文，再删临时文件。
        self.output = None;
        if let Some(path) = self.temporary_path.take() {
            // 清理失败不改变已经记录的错误。
            let _ = fs::remove_file(path);
        }
    }

    fn commit_output(&mut self) -> Status {
        let Some(temporary) = self.temporary_path.as_ref() else {
            return Err(error(ErrorCode::IoError, "MP4 临时输出路径为空，无法提交"));
        };
        if self.config.overwrite_existing {
            fs::rename(temporary, &self.config.output_path)
                .map_err(|failure| errno_status("原子替换 MP4 输出", &failure))?;
            self.temporary_path = None;
            return Ok(());
        }
        // 临时文件位于目标目录，因此 link+unlink 不跨文件系统。link 在目标已存在
        // 时以 EEXIST 失败，提供没有检查/打开竞态的 no-replace 提交语义。
        fs::hard_link(temporary, &self.config.output_path)
            .map_err(|failure| errno_status("原子提交未覆盖 MP4 输出", &failure))?;
        if fs::remove_file(temporary).is_ok() {
            self.temporary_path = None;
        }
        Ok(())
    }

    fn output_mut(&mut self) -> Result<&mut OutputContext> {
        self.output
            .as_mut()
            .ok_or_else(|| error(ErrorCode::InternalError, "MP4 output context 不存在"))
    }

    fn initialize_output(
        &mut self,
        parsed: &DecoderConfigurationRecord,
        dolby: Option<&[u8]>,
    ) -> Status {
        let (temporary, file) = create_temporary_output(&self.config.output_path)?;
        self.temporary_path = Some(temporary);
        let output_name = CString::new(self.config.output_path.as_str())
            .map_err(|_| error(ErrorCode::InvalidArgument, "MP4 输出路径不能包含 NUL 字符"))?;
        let mut raw: *mut ff::AVFormatContext = ptr::null_mut();
        // SAFETY: raw 是可写出参；格式名与文件名都是在调用期间有效的 C 字符串；
        // oformat 传空表示按格式名选择 muxer。
        let result = unsafe {
            ff::avformat_alloc_output_context2(
                &raw mut raw,
                ptr::null(),
                c"mp4".as_ptr(),
                output_name.as_ptr(),
            )
        };
        // INVARIANT: 非空的 raw 来自 avformat_alloc_output_context2，从此由
        // OutputContext 独占。
        let output = NonNull::new(raw).map(|ptr| OutputContext { ptr, io: None });
        let output = match output {
            Some(output) if result >= 0 => output,
            _ => return Err(ffmpeg_status("创建 MP4 output context", result)),
        };
        self.output = Some(output);

        let main8 = self.config.stream_format == StreamFormat::Main8Yuv420;
        let config = self.config.clone();
        let has_audio = !self.audio.is_empty();
        let output = self.output_mut()?;
        // SAFETY: oformat 由 avformat_alloc_output_context2 设置，指向静态 muxer 描述；
        // 空指针得到 None。
        let plain_file = unsafe { output.get().oformat.as_ref() }
            .is_some_and(|format| format.flags & ff::AVFMT_NOFILE as c_int == 0);
        if !plain_file {
            return Err(error(
                ErrorCode::Unsupported,
                "FFmpeg 没有返回普通文件型 MP4 muxer",
            ));
        }
        output.get_mut().avoid_negative_ts = ff::AVFMT_AVOID_NEG_TS_DISABLED as c_int;

        let stream_error = || error(ErrorCode::IoError, "无法创建 MP4 HEVC stream");
        // FFmpeg's MP4 muxer requires unofficial extensions enabled for a genuine dvvC record.
        if dolby.is_some() {
            output.get_mut().strict_std_compliance = ff::FF_COMPLIANCE_UNOFFICIAL;
        }
        let video_stream = output.add_stream().ok_or_else(stream_error)?;
        let stream = output.stream_mut(video_stream).ok_or_else(stream_error)?;
        let time_base = ff::AVRational {
            num: config.time_base.numerator,
            den: config.time_base.denominator,
        };
        let frame_rate = ff::AVRational {
            num: config.frame_rate.numerator,
            den: config.frame_rate.denominator,
        };
        stream.time_base = time_base;
        stream.r_frame_rate = frame_rate;
        stream.avg_frame_rate = frame_rate;
        stream.sample_aspect_ratio = ff::AVRational { num: 1, den: 1 };
        let parameters = codec_parameters_mut(stream).ok_or_else(stream_error)?;
        parameters.codec_type = ff::AVMEDIA_TYPE_VIDEO;
        parameters.codec_id = ff::AV_CODEC_ID_HEVC;
        parameters.codec_tag = HVC1;
        parameters.format = if main8 {
            ff::AV_PIX_FMT_NV12
        } else {
            ff::AV_PIX_FMT_P010LE
        };
        parameters.profile = if main8 {
            ff::AV_PROFILE_HEVC_MAIN as c_int
        } else {
            ff::AV_PROFILE_HEVC_MAIN_10 as c_int
        };
        parameters.level = c_int::from(parsed.level_idc);
        parameters.width = config.width as c_int;
        parameters.height = config.height as c_int;
        parameters.sample_aspect_ratio = ff::AVRational { num: 1, den: 1 };
        parameters.framerate = frame_rate;
        parameters.field_order = ff::AV_FIELD_PROGRESSIVE;
        parameters.bits_per_raw_sample = if main8 { 8 } else { 10 };
        parameters.color_range = ffmpeg_color_range(config.pixel_range);
        parameters.color_primaries = ffmpeg_color_primaries(config.color.primaries);
        parameters.color_trc = ffmpeg_color_trc(config.color.transfer);
        parameters.color_space = ffmpeg_color_space(config.color.matrix, config.color.primaries)?;
        parameters.chroma_location = ff::AVCHROMA_LOC_LEFT;
        set_hdr_metadata(parameters, &config, dolby)?;

        let decoder_configuration = &self.decoder_configuration;
        if decoder_configuration.len()
            > c_int::MAX as usize - ff::AV_INPUT_BUFFER_PADDING_SIZE as usize
        {
            return Err(error(
                ErrorCode::OutOfBounds,
                "MP4 hvcC 超过 FFmpeg int 范围",
            ));
        }
        let output = self
            .output
            .as_mut()
            .ok_or_else(|| error(ErrorCode::InternalError, "MP4 output context 不存在"))?;
        let parameters = output
            .stream_mut(video_stream)
            .and_then(codec_parameters_mut)
            .ok_or_else(stream_error)?;
        if !set_extradata(parameters, decoder_configuration) {
            return Err(error(ErrorCode::IoError, "无法分配 MP4 hvcC extradata"));
        }
        self.video_stream = video_stream;

        if has_audio {
            self.output_mut()?.get_mut().max_interleave_delta = i64::from(ff::AV_TIME_BASE);
        }
        for track in &mut self.audio {
            let audio_kind = validate_one_audio_stream(&track.config)?;
            let output = self
                .output
                .as_mut()
                .ok_or_else(|| error(ErrorCode::InternalError, "MP4 output context 不存在"))?;
            let audio_error = || error(ErrorCode::IoError, "无法创建 MP4 音轨");
            let index = output.add_stream().ok_or_else(audio_error)?;
            let stream = output.stream_mut(index).ok_or_else(audio_error)?;
            let sample_rate = track.config.sample_rate as c_int;
            stream.time_base = ff::AVRational {
                num: 1,
                den: sample_rate,
            };
            let parameters = codec_parameters_mut(stream).ok_or_else(audio_error)?;
            parameters.codec_type = ff::AVMEDIA_TYPE_AUDIO;
            parameters.sample_rate = sample_rate;
            match audio_kind {
                AudioCodecKind::Aac => {
                    parameters.codec_id = ff::AV_CODEC_ID_AAC;
                    parameters.codec_tag = MP4A;
                    parameters.profile = ff::AV_PROFILE_AAC_LOW as c_int;
                    parameters.frame_size = 1024;
                }
                AudioCodecKind::PcmS16Le => {
                    parameters.codec_id = ff::AV_CODEC_ID_PCM_S16LE;
                    parameters.codec_tag = 0;
                    parameters.bits_per_coded_sample = 16;
                }
                AudioCodecKind::PcmS16Be => {
                    parameters.codec_id = ff::AV_CODEC_ID_PCM_S16BE;
                    parameters.codec_tag = 0;
                    parameters.bits_per_coded_sample = 16;
                }
                AudioCodecKind::PcmS24Le => {
                    parameters.codec_id = ff::AV_CODEC_ID_PCM_S24LE;
                    parameters.codec_tag = 0;
                    parameters.bits_per_coded_sample = 24;
                }
                AudioCodecKind::PcmS24Be => {
                    parameters.codec_id = ff::AV_CODEC_ID_PCM_S24BE;
                    parameters.codec_tag = 0;
                    parameters.bits_per_coded_sample = 24;
                }
                AudioCodecKind::PcmS32Le => {
                    parameters.codec_id = ff::AV_CODEC_ID_PCM_S32LE;
                    parameters.codec_tag = 0;
                    parameters.bits_per_coded_sample = 32;
                }
                AudioCodecKind::PcmS32Be => {
                    parameters.codec_id = ff::AV_CODEC_ID_PCM_S32BE;
                    parameters.codec_tag = 0;
                    parameters.bits_per_coded_sample = 32;
                }
                AudioCodecKind::PcmF32Le => {
                    parameters.codec_id = ff::AV_CODEC_ID_PCM_F32LE;
                    parameters.codec_tag = 0;
                    parameters.bits_per_coded_sample = 32;
                }
            }
            // SAFETY: ch_layout 属于新建 stream 的 codecpar，处于未初始化的默认状态；
            // 声道数已校验为 1..=8。
            unsafe {
                ff::av_channel_layout_default(
                    &raw mut parameters.ch_layout,
                    track.config.channel_count as c_int,
                );
            };
            if !track.config.codec_extradata.is_empty()
                && !set_extradata(parameters, &track.config.codec_extradata)
            {
                return Err(error(ErrorCode::IoError, "无法分配音轨 extradata"));
            }
            track.stream = Some(index);
        }

        let output = self.output_mut()?;
        let io = AsyncOutput::new(file)
            .map_err(|e| error(ErrorCode::IoError, format!("打开 MP4 写线程失败：{e}")))?;
        output.get_mut().pb = io.as_ptr();
        output.get_mut().flags |= ff::AVFMT_FLAG_CUSTOM_IO as c_int;
        output.io = Some(io);
        // SAFETY: 上下文有效、stream 已配置、pb 已打开；options 传空。
        let result = unsafe { ff::avformat_write_header(output.ptr.as_ptr(), ptr::null_mut()) };
        if result < 0 {
            return Err(ffmpeg_status("写 MP4 header", result));
        }
        self.header_written = true;

        let output = self.output_mut()?;
        let video_ok = output.stream(video_stream).is_some_and(|stream| {
            stream.time_base.num == time_base.num
                && stream.time_base.den == time_base.den
                && codec_parameters(stream).is_some_and(|parameters| parameters.codec_tag == HVC1)
        });
        if !video_ok {
            return Err(error(
                ErrorCode::Unsupported,
                "MP4 muxer 改写了显式 time_base 或 hvc1 sample entry",
            ));
        }
        let output = self
            .output
            .as_ref()
            .ok_or_else(|| error(ErrorCode::InternalError, "MP4 output context 不存在"))?;
        for track in &self.audio {
            let rewritten = track
                .stream
                .and_then(|index| output.stream(index))
                .is_none_or(|stream| {
                    stream.time_base.num != 1
                        || stream.time_base.den != track.config.sample_rate as c_int
                });
            if rewritten {
                return Err(error(ErrorCode::Unsupported, "MP4 改写 AAC time_base"));
            }
        }
        Ok(())
    }

    fn write_audio(&mut self, source: &OpaquePacket) -> Status {
        let track = self
            .audio
            .iter()
            .find(|track| track.config.stream_index == source.stream_index)
            .ok_or_else(|| error(ErrorCode::InternalError, "AAC packet 没有对应的音轨"))?;
        let output = self
            .output
            .as_mut()
            .ok_or_else(|| error(ErrorCode::InternalError, "MP4 output context 不存在"))?;
        let (stream_index, time_base) = track
            .stream
            .and_then(|index| output.stream(index))
            .map(|stream| (stream.index, stream.time_base))
            .ok_or_else(|| error(ErrorCode::InternalError, "AAC stream 不存在"))?;
        let timing = &source.original_timing;
        let decode_ticks = timing
            .decode_ticks
            .or(timing.presentation_ticks)
            .ok_or_else(|| error(ErrorCode::InvalidArgument, "音轨时间戳或 time_base 无效"))?;
        let ticks = audio_ticks(decode_ticks, timing.time_base, track.config.sample_rate)?;
        let duration = if timing.duration_ticks > 0 {
            audio_ticks(
                timing.duration_ticks,
                timing.time_base,
                track.config.sample_rate,
            )?
        } else if track.config.codec_name == "aac" {
            1024
        } else {
            1
        };

        let mut packet =
            OwnedPacket::new().ok_or_else(|| error(ErrorCode::IoError, "无法分配音轨 packet"))?;
        packet
            .fill_payload(&source.data)
            .map_err(|code| ffmpeg_status("分配音轨 payload", code))?;
        let fields = packet.get_mut();
        fields.stream_index = stream_index;
        fields.time_base = time_base;
        fields.pts = ticks;
        fields.dts = ticks;
        fields.duration = duration;
        fields.pos = -1;
        let mut flags = 0;
        if source.keyframe {
            flags |= ff::AV_PKT_FLAG_KEY as c_int;
        }
        if source.corrupt {
            flags |= ff::AV_PKT_FLAG_CORRUPT as c_int;
        }
        if source.discard {
            flags |= ff::AV_PKT_FLAG_DISCARD as c_int;
        }
        fields.flags = flags;
        for side in &source.side_data {
            if side.kind == ff::AV_PKT_DATA_SKIP_SAMPLES as i32
                && side.data.len() == SKIP_SAMPLES_SIZE
                && !packet.add_side_data(ff::AV_PKT_DATA_SKIP_SAMPLES, &side.data)
            {
                return Err(error(ErrorCode::IoError, "无法分配音轨 side data"));
            }
        }
        // SAFETY: 上下文与 packet 都有效；header 已写出。FFmpeg 接管 packet 的引用并
        // 把它重置为空白，packet 本身仍由 OwnedPacket 释放。
        let result =
            unsafe { ff::av_interleaved_write_frame(output.ptr.as_ptr(), packet.ptr.as_ptr()) };
        if result < 0 {
            return Err(ffmpeg_status("写 MP4 AAC packet", result));
        }
        Ok(())
    }

    /// 写一个 AAC packet。音频可以先于首个视频样本到达：前缀缓存上限 4096 packet /
    /// 8 MiB，超限报错并中止输出——无界缓存会在上游出错时把内存吃光。
    ///
    /// # Errors
    ///
    /// 已经 finish 返回 [`ErrorCode::InvalidArgument`]；之前失败过返回那次的错误；
    /// packet 不属于声明的音轨、时间戳非法或非递增返回
    /// [`ErrorCode::InvalidArgument`]；side data 不受支持返回
    /// [`ErrorCode::Unsupported`]；缓存超限返回 [`ErrorCode::OutOfBounds`]；写入失败
    /// 返回 [`ErrorCode::IoError`]。除第一种外都会中止输出。
    pub fn write_audio_packet(&mut self, packet: &OpaquePacket) -> Status {
        if self.is_finished {
            return Err(error(
                ErrorCode::InvalidArgument,
                "MP4 muxer 为空或已经 finish",
            ));
        }
        if let Some(failure) = &self.failure {
            return Err(failure.clone());
        }
        self.write_audio_packet_inner(packet)
            .map_err(|failure| self.abort(failure))
    }

    fn write_audio_packet_inner(&mut self, packet: &OpaquePacket) -> Status {
        let time = &packet.original_timing;
        let track_position = self
            .audio
            .iter()
            .position(|track| track.config.stream_index == packet.stream_index);
        let decode = time.decode_ticks.or(time.presentation_ticks);
        let presentation = time.presentation_ticks.or(time.decode_ticks);
        let (Some(position), Some(presentation), Some(decode)) =
            (track_position, presentation, decode)
        else {
            return Err(invalid_audio_packet());
        };
        if presentation != decode
            || packet.data.is_empty()
            || packet.data.len() > MAXIMUM_AUDIO_PACKET_SIZE
        {
            return Err(invalid_audio_packet());
        }
        let (sample_rate, codec_name, last_dts) = self
            .audio
            .get(position)
            .map(|track| {
                (
                    track.config.sample_rate,
                    track.config.codec_name.clone(),
                    track.last_dts,
                )
            })
            .ok_or_else(invalid_audio_packet)?;
        let dts = audio_ticks(decode, time.time_base, sample_rate)?;
        let duration = if time.duration_ticks > 0 {
            audio_ticks(time.duration_ticks, time.time_base, sample_rate)?
        } else if codec_name == "aac" {
            1024
        } else {
            1
        };
        if duration <= 0 || dts > i64::MAX - duration || last_dts.is_some_and(|last| dts <= last) {
            return Err(error(
                ErrorCode::InvalidArgument,
                "音轨 DTS 非递增或结束时间溢出",
            ));
        }
        if self.header_written {
            self.write_audio(packet)?;
        } else {
            let bytes = packet.data.len()
                + packet
                    .side_data
                    .iter()
                    .filter(|side| {
                        side.kind == ff::AV_PKT_DATA_SKIP_SAMPLES as i32
                            && side.data.len() == SKIP_SAMPLES_SIZE
                    })
                    .count()
                    * SKIP_SAMPLES_SIZE;
            if self.audio_prefix.len() >= MAXIMUM_AUDIO_PREFIX_PACKETS
                || bytes > MAXIMUM_AUDIO_PREFIX_BYTES - self.audio_prefix_bytes
            {
                return Err(error(
                    ErrorCode::OutOfBounds,
                    "首视频样本前音频缓存超过 4096 packets / 8 MiB",
                ));
            }
            self.audio_prefix.push(packet.clone());
            self.audio_prefix_bytes += bytes;
        }
        if let Some(track) = self.audio.get_mut(position) {
            track.last_dts = Some(dts);
            track.count += 1;
        }
        Ok(())
    }

    /// 写一个 HEVC 样本。
    ///
    /// # Errors
    ///
    /// 之前失败过返回那次的错误；已经 finish 返回 [`ErrorCode::InvalidArgument`]；
    /// access unit 为空或过大返回 [`ErrorCode::OutOfBounds`]；关键帧标志、参数集或
    /// hvcC 与约定不符返回 [`ErrorCode::InvalidFormat`] 或 [`ErrorCode::Unsupported`]；
    /// 时间无法精确换算或 DTS 非递增返回 [`ErrorCode::InvalidArgument`]；写入失败
    /// 返回 [`ErrorCode::IoError`]。除前两种外都会中止输出。
    pub fn write_sample(&mut self, sample: &VideoSample) -> Status {
        if let Some(failure) = &self.failure {
            return Err(failure.clone());
        }
        if self.is_finished {
            return Err(error(ErrorCode::InvalidArgument, "MP4 muxer 已经 finish"));
        }
        self.write_sample_inner(sample)
            .map_err(|failure| self.abort(failure))
    }

    fn write_sample_inner(&mut self, sample: &VideoSample) -> Status {
        if sample.data.is_empty()
            || sample.data.len() > MAXIMUM_SAMPLE_SIZE
            || sample.data.len() > c_int::MAX as usize
        {
            return Err(error(
                ErrorCode::OutOfBounds,
                "HEVC access unit 为空、超过 512 MiB 或超过 FFmpeg int 范围",
            ));
        }
        let has_irap = access_unit_has_irap(&sample.data)?;
        if sample.keyframe != has_irap {
            return Err(error(
                ErrorCode::InvalidFormat,
                "HEVC keyframe 标志与 access unit 的 IRAP NAL 不一致",
            ));
        }
        if !sample.keyframe
            && (sample.parameter_sets.is_some() || sample.decoder_configuration_record.is_some())
        {
            return Err(error(
                ErrorCode::InvalidFormat,
                "非同步样本不应携带 VPS/SPS/PPS 或 hvcC 配置",
            ));
        }

        let time_base = self.config.time_base;
        let pts = exact_ticks(sample.presentation_time, time_base, "PTS")?;
        let dts = exact_ticks(sample.decode_time, time_base, "DTS")?;
        let duration = exact_ticks(sample.duration, time_base, "duration")?;
        if duration <= 0 {
            return Err(error(
                ErrorCode::InvalidArgument,
                "MP4 sample duration 必须大于零",
            ));
        }
        if self.last_dts.is_some_and(|last| dts <= last) {
            return Err(error(
                ErrorCode::InvalidArgument,
                "MP4 sample DTS 必须按 stream time_base 严格递增",
            ));
        }

        if self.sample_count == 0 {
            let Some(record) = sample
                .decoder_configuration_record
                .as_ref()
                .filter(|_| sample.keyframe)
            else {
                return Err(error(
                    ErrorCode::InvalidFormat,
                    "MP4 首样本必须是携带完整 hvcC 的同步帧",
                ));
            };
            let parsed = validate_decoder_configuration(record, self.config.stream_format)?;
            let parameter_sets = extract_parameter_sets(&parsed)?;
            if sample
                .parameter_sets
                .as_ref()
                .is_some_and(|sets| *sets != parameter_sets)
            {
                return Err(error(
                    ErrorCode::InvalidFormat,
                    "首同步样本的 VPS/SPS/PPS 与完整 hvcC 不一致",
                ));
            }
            self.decoder_configuration.clone_from(record);
            self.parameter_sets = parameter_sets;
            self.initialize_output(&parsed, sample.dolby_vision_configuration.as_deref())?;
        } else {
            if let Some(record) = &sample.decoder_configuration_record {
                validate_decoder_configuration(record, self.config.stream_format)?;
                if *record != self.decoder_configuration {
                    return Err(error(
                        ErrorCode::InvalidFormat,
                        "视频中途出现不同的 hvcC 配置",
                    ));
                }
            }
            if sample
                .parameter_sets
                .as_ref()
                .is_some_and(|sets| *sets != self.parameter_sets)
            {
                return Err(error(
                    ErrorCode::InvalidFormat,
                    "视频中途出现不同的 VPS/SPS/PPS",
                ));
            }
        }

        let interleaved = !self.audio.is_empty();
        let video_stream = self.video_stream;
        let output = self.output_mut()?;
        let (stream_index, stream_time_base) = output
            .stream(video_stream)
            .map(|stream| (stream.index, stream.time_base))
            .ok_or_else(|| error(ErrorCode::InternalError, "MP4 HEVC stream 不存在"))?;
        let mut packet =
            OwnedPacket::new().ok_or_else(|| error(ErrorCode::IoError, "无法分配 MP4 AVPacket"))?;
        packet
            .fill_payload(&sample.data)
            .map_err(|code| ffmpeg_status("分配 MP4 packet payload", code))?;
        let fields = packet.get_mut();
        fields.stream_index = stream_index;
        fields.pts = pts;
        fields.dts = dts;
        fields.duration = duration;
        fields.time_base = stream_time_base;
        fields.pos = -1;
        if sample.keyframe {
            fields.flags |= ff::AV_PKT_FLAG_KEY as c_int;
        }
        let result = if interleaved {
            // SAFETY: 上下文与 packet 都有效且 header 已写出；FFmpeg 接管 packet 的
            // 引用，packet 本身仍由 OwnedPacket 释放。
            unsafe { ff::av_interleaved_write_frame(output.ptr.as_ptr(), packet.ptr.as_ptr()) }
        } else {
            // SAFETY: 同上；av_write_frame 不接管引用，packet 由 OwnedPacket 释放。
            unsafe { ff::av_write_frame(output.ptr.as_ptr(), packet.ptr.as_ptr()) }
        };
        drop(packet);
        if result < 0 {
            return Err(ffmpeg_status("写 MP4 HEVC packet", result));
        }
        self.last_dts = Some(dts);
        self.sample_count += 1;
        let prefix = core::mem::take(&mut self.audio_prefix);
        self.audio_prefix_bytes = 0;
        for audio in &prefix {
            self.write_audio(audio)?;
        }
        Ok(())
    }

    /// 写 trailer、关闭临时文件并原子提交。成功后可重复调用。
    ///
    /// # Errors
    ///
    /// 之前失败过返回那次的错误；没有写入任何样本或声明的音轨没有 packet 返回
    /// [`ErrorCode::InvalidArgument`]；写 trailer、关闭或提交失败返回
    /// [`ErrorCode::IoError`]。除第一种外都会中止输出。
    pub fn finish(&mut self) -> Status {
        if let Some(failure) = &self.failure {
            return Err(failure.clone());
        }
        if self.is_finished {
            return Ok(());
        }
        self.finish_inner().map_err(|failure| self.abort(failure))
    }

    fn finish_inner(&mut self) -> Status {
        if !self.header_written || self.sample_count == 0 || self.output.is_none() {
            return Err(error(ErrorCode::InvalidArgument, "空 MP4 不能 finish"));
        }
        if self.audio.iter().any(|track| track.count == 0) {
            return Err(error(
                ErrorCode::InvalidArgument,
                "声明的 AAC 音轨没有 packet",
            ));
        }
        let output = self.output_mut()?;
        // SAFETY: 上下文有效且 header 已写出。
        let trailer = unsafe { ff::av_write_trailer(output.ptr.as_ptr()) };
        if trailer < 0 {
            return Err(ffmpeg_status("写 MP4 trailer", trailer));
        }
        let close_result = output.close_io();
        self.output = None;
        for track in &mut self.audio {
            track.stream = None;
        }
        if close_result < 0 {
            return Err(ffmpeg_status("关闭 MP4 输出文件", close_result));
        }
        self.commit_output()?;
        self.is_finished = true;
        Ok(())
    }
}

fn invalid_audio_packet() -> Error {
    error(
        ErrorCode::InvalidArgument,
        "AAC packet stream/timing/payload 无效（payload 上限 1 MiB，PTS 必须等于 DTS）",
    )
}

#[cfg(test)]
mod audio_compat_tests {
    use super::*;

    fn audio_stream(codec: &str, sample_rate: u32, channels: u32, extra: Vec<u8>) -> OpaqueStreamInfo {
        OpaqueStreamInfo {
            stream_index: 2,
            media_kind: MediaKind::Audio,
            codec_name: codec.to_owned(),
            codec_tag: 0,
            codec_tag_fourcc: String::new(),
            time_base: TimeBase::new(1, i32::try_from(sample_rate).unwrap_or(48_000)),
            codec_extradata: extra,
            width: 0,
            height: 0,
            sample_rate,
            channel_count: channels,
        }
    }

    #[test]
    fn supports_dji_multichannel_aac_and_lpcm_and_filters_unsupported() {
        // 48 kHz 立体声 AAC-LC (2-byte ASC)
        let stereo_aac = audio_stream("aac", 48_000, 2, vec![0x11, 0x90]);
        assert!(is_supported_audio_stream(&stereo_aac));

        // 48 kHz 4 声道空间音频 AAC（含 PCE，chan_cfg=0 + 扩展字节）
        let spatial_4ch_aac = audio_stream("aac", 48_000, 4, vec![0x11, 0x80, 0x04, 0xC8, 0x00]);
        assert!(is_supported_audio_stream(&spatial_4ch_aac));

        // 48 kHz 2 声道 24-bit LPCM
        let pcm24 = audio_stream("pcm_s24le", 48_000, 2, Vec::new());
        assert!(is_supported_audio_stream(&pcm24));

        // 48 kHz 4 声道 32-bit float LPCM
        let pcm_f32 = audio_stream("pcm_f32le", 48_000, 4, Vec::new());
        assert!(is_supported_audio_stream(&pcm_f32));

        // 不支持的编解码器或越界声道数应被过滤掉
        let opus = audio_stream("opus", 48_000, 2, Vec::new());
        assert!(!is_supported_audio_stream(&opus));
        let bad_channels = audio_stream("aac", 48_000, 9, vec![0x11, 0x90]);
        assert!(!is_supported_audio_stream(&bad_channels));
    }

    #[test]
    fn rational_reduction_and_rounded_timestamp_scaling() {
        let r = reduce_rational(Rational::new(30_000, 1000));
        assert_eq!(r, Rational::new(30, 1));
        let ntsc = reduce_rational(Rational::new(90_000, 3003));
        assert_eq!(ntsc, Rational::new(30_000, 1001));
        assert_eq!(scale_i128_rounded(1024 * 90_000, 48_000), 1920);
        assert_eq!(scale_i128_rounded(3, 2), 2);
        assert_eq!(scale_i128_rounded(-3, 2), -2);
    }
}
