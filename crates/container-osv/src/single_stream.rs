// SPDX-License-Identifier: LicenseRef-Proprietary

//! 单轨视频容器（2:1 等距柱状全景 `.MP4`/`.MOV` 与单轨 `.LRF` 代理）解复用与解码。
//!
//! 双目鱼眼 `.OSV` 由 [`crate::Demuxer`] 原样提取两路 HEVC access unit 交由硬件拼接管线；
//! 而外部已拼接的 2:1 ERP `.MP4`/`.MOV`（含 `sv3d`/`GSpherical`/`GPano` 球面元数据）以及单流 `.LRF`
//! 代理文件只有**单路**视频流（可能为 HEVC 8/10-bit 或 H.264/AVC）。本模块提供基于
//! `libavformat` + `libavcodec` 的安全读取与 `P010Buffer` / `RGBA8` 转换，供工作台实时
//! 360° 交互回放与 `pano-export` 取景重编码共用。

use core::ffi::{CStr, c_int};
use core::ptr::{self, NonNull};
use std::collections::VecDeque;
use std::ffi::CString;
use std::fs::File;
use std::path::Path;

use pano_container_isobmff::{FileSource, SphericalMetadata, detect_spherical_metadata};
use pano_contracts::{
    ColorMatrix, ColorPrimaries, ColorRange, ColorSpec, P010Buffer, TransferFunction,
};
use pano_core::{Error, ErrorCode, MediaTime, Result, clocks, domain};
use pano_sys_ffmpeg as ff;

use crate::{
    MediaKind, OpaquePacket, OpaqueStreamInfo, PacketSideData, PacketTiming, PixelRange, Rational,
    TimeBase,
};

const MAXIMUM_EXTRADATA_SIZE: usize = 1024 * 1024;
const MAXIMUM_PACKET_SIZE: usize = 128 * 1024 * 1024;

fn error(code: ErrorCode, message: impl Into<String>) -> Error {
    Error::new(domain::CONTRACTS, code, message)
}

fn ffmpeg_error(action: &str, status: c_int) -> Error {
    let mut buf = [0u8; ff::AV_ERROR_MAX_STRING_SIZE as usize];
    // SAFETY: `buf` 是栈上固定长度可写字节数组，长度与 `AV_ERROR_MAX_STRING_SIZE` 一致。
    let _ = unsafe { ff::av_strerror(status, buf.as_mut_ptr().cast(), buf.len()) };
    let nul = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    let detail = String::from_utf8_lossy(&buf[..nul]);
    error(ErrorCode::IoError, format!("{action}失败：{detail} (rc={status})"))
}

/// 单轨全景/代理视频流元信息。
#[derive(Clone, Debug, PartialEq)]
pub struct SingleVideoStreamInfo {
    /// 容器格式名（如 `mov,mp4,m4a,3gp,3g2,mj2`）。
    pub container_name: String,
    /// 容器总时长（微秒）。
    pub duration_microseconds: Option<i64>,
    /// 主视频轨 `AVStream` 索引。
    pub stream_index: i32,
    /// 视频编码器名（如 `"hevc"`、`"h264"`）。
    pub codec_name: String,
    /// 视频宽（像素）。
    pub width: u32,
    /// 视频高（像素）。
    pub height: u32,
    /// 有效亮度位深（8 或 10）。
    pub bit_depth: u8,
    /// 视频轨时间基。
    pub time_base: TimeBase,
    /// `r_frame_rate`。
    pub r_frame_rate: Rational,
    /// `avg_frame_rate`。
    pub average_frame_rate: Rational,
    /// 量化范围。
    pub pixel_range: PixelRange,
    /// 色彩学描述。
    pub color: ColorSpec,
    /// 容器内检测到的标准球面投影元数据（`sv3d` / `GSpherical` / `GPano`）。
    pub spherical: Option<SphericalMetadata>,
    /// 是否满足标准 2:1 等距柱状全景宽高比（允许 ±4 像素对齐误差）。
    pub is_equirectangular_2_to_1: bool,
    /// 同容器内的音轨列表（供重编码时原样直通封装）。
    pub audio_streams: Vec<OpaqueStreamInfo>,
}

/// 解出的单帧视频画面（统一表示为高 10 位对齐的 [`P010Buffer`]）。
#[derive(Clone, Debug)]
pub struct DecodedSingleFrame {
    /// 宽（像素）。
    pub width: u32,
    /// 高（像素）。
    pub height: u32,
    /// 显示时间戳。
    pub presentation_time: MediaTime,
    /// 帧持续时长。
    pub duration: MediaTime,
    /// 递增帧序号（0 起）。
    pub frame_index: usize,
    /// 色彩学描述。
    pub color: ColorSpec,
    /// 4:2:0 半平面亮度与色度缓冲。
    pub p010: P010Buffer,
}

/// 单轨容器解复用/解码事件（保持音视频交织顺序）。
#[derive(Clone, Debug)]
pub enum SingleStreamEvent {
    /// 解出的一帧视频。
    Video(DecodedSingleFrame),
    /// 原样透传的一包音频。
    Audio(OpaquePacket),
}

struct FormatOwner {
    ptr: NonNull<ff::AVFormatContext>,
}

impl Drop for FormatOwner {
    fn drop(&mut self) {
        let mut raw = self.ptr.as_ptr();
        // SAFETY: `raw` 由 `avformat_open_input` 分配且由本结构独占，仅释放一次。
        unsafe { ff::avformat_close_input(&raw mut raw) };
    }
}

struct CodecOwner {
    ptr: NonNull<ff::AVCodecContext>,
}

impl Drop for CodecOwner {
    fn drop(&mut self) {
        let mut raw = self.ptr.as_ptr();
        // SAFETY: `raw` 由 `avcodec_alloc_context3` 分配且由本结构独占，仅释放一次。
        unsafe { ff::avcodec_free_context(&raw mut raw) };
    }
}

struct PacketOwner {
    ptr: NonNull<ff::AVPacket>,
}

impl PacketOwner {
    fn new() -> Option<Self> {
        // SAFETY: `av_packet_alloc` 无前置条件。
        let raw = unsafe { ff::av_packet_alloc() };
        NonNull::new(raw).map(|ptr| Self { ptr })
    }

    fn unref(&mut self) {
        // SAFETY: `self.ptr` 指向本对象独占的有效 `AVPacket`。
        unsafe { ff::av_packet_unref(self.ptr.as_ptr()) };
    }
}

impl Drop for PacketOwner {
    fn drop(&mut self) {
        let mut raw = self.ptr.as_ptr();
        // SAFETY: `raw` 由 `av_packet_alloc` 分配且由本结构独占，仅释放一次。
        unsafe { ff::av_packet_free(&raw mut raw) };
    }
}

struct FrameOwner {
    ptr: NonNull<ff::AVFrame>,
}

impl FrameOwner {
    fn new() -> Option<Self> {
        // SAFETY: `av_frame_alloc` 无前置条件。
        let raw = unsafe { ff::av_frame_alloc() };
        NonNull::new(raw).map(|ptr| Self { ptr })
    }
}

impl Drop for FrameOwner {
    fn drop(&mut self) {
        let mut raw = self.ptr.as_ptr();
        // SAFETY: `raw` 由 `av_frame_alloc` 分配且由本结构独占，仅释放一次。
        unsafe { ff::av_frame_free(&raw mut raw) };
    }
}

/// 单轨视频解复用与解码读取器。
pub struct SingleVideoStreamReader {
    packet: PacketOwner,
    frame: FrameOwner,
    codec: CodecOwner,
    format: FormatOwner,
    info: SingleVideoStreamInfo,
    pending_events: VecDeque<SingleStreamEvent>,
    demux_eof: bool,
    flushed_decoder: bool,
    decoded_count: usize,
}

// SAFETY: 内部持有的 `AVFormatContext`、`AVCodecContext`、`AVPacket`、`AVFrame` 均由本实例独占，
// 不共享给其他线程，且仅通过 `&mut self` 串行调用。
unsafe impl Send for SingleVideoStreamReader {}

impl core::fmt::Debug for SingleVideoStreamReader {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("SingleVideoStreamReader")
            .field("info", &self.info)
            .field("decoded_count", &self.decoded_count)
            .finish_non_exhaustive()
    }
}

impl SingleVideoStreamReader {
    /// 打开本地单轨视频容器（`.MP4` / `.MOV` / `.LRF`）并初始化视频解码器。
    ///
    /// # Errors
    ///
    /// 当文件无法打开、不含可解码视频流或解码器初始化失败时返回错误。
    pub fn open(path: &str) -> Result<Self> {
        if path.is_empty() || path.contains("://") {
            return Err(error(
                ErrorCode::InvalidArgument,
                "单轨视频路径必须是非空本地文件路径",
            ));
        }
        let c_path = CString::new(path)
            .map_err(|_| error(ErrorCode::InvalidArgument, "视频路径不能包含 NUL 字符"))?;

        let mut raw_fmt: *mut ff::AVFormatContext = ptr::null_mut();
        // SAFETY: `raw_fmt` 为有效出参，`c_path` 以 NUL 结尾。
        let rc = unsafe {
            ff::avformat_open_input(&raw mut raw_fmt, c_path.as_ptr(), ptr::null(), ptr::null_mut())
        };
        let Some(ptr_fmt) = NonNull::new(raw_fmt) else {
            return Err(ffmpeg_error("打开视频容器", rc));
        };
        let format = FormatOwner { ptr: ptr_fmt };
        if rc < 0 {
            return Err(ffmpeg_error("打开视频容器", rc));
        }
        // SAFETY: `format.ptr` 刚刚打开且独占有效，探测流参数以填充宽高与像素格式。
        let find_rc = unsafe { ff::avformat_find_stream_info(format.ptr.as_ptr(), ptr::null_mut()) };
        if find_rc < 0 {
            return Err(ffmpeg_error("读取流信息", find_rc));
        }

        // SAFETY: `format.ptr` 指向有效 `AVFormatContext`。
        let fmt_ref = unsafe { format.ptr.as_ref() };
        let container_name = extract_format_name(fmt_ref).unwrap_or_default();
        let nb_streams = fmt_ref.nb_streams as usize;
        if nb_streams == 0 || fmt_ref.streams.is_null() {
            return Err(error(ErrorCode::InvalidFormat, "视频容器不含任何 stream"));
        }
        // SAFETY: `streams` 非空且含 `nb_streams` 个流指针。
        let streams = unsafe { core::slice::from_raw_parts(fmt_ref.streams, nb_streams) };

        let mut best_video: Option<(usize, u64)> = None;
        let mut audio_streams = Vec::new();
        for (idx, &st_ptr) in streams.iter().enumerate() {
            if st_ptr.is_null() {
                continue;
            }
            // SAFETY: `st_ptr` 非空且归属于 `format`。
            let st = unsafe { &*st_ptr };
            if st.codecpar.is_null() {
                continue;
            }
            // SAFETY: `st.codecpar` 非空且归属于 `st`。
            let par = unsafe { &*st.codecpar };
            if par.codec_type == ff::AVMEDIA_TYPE_VIDEO && par.width >= 64 && par.height >= 64 {
                // 跳过封面附图（AV_DISPOSITION_ATTACHED_PIC = 0x0400）。
                if (st.disposition & 0x0400) != 0 {
                    continue;
                }
                let area = (par.width as u64) * (par.height as u64);
                if best_video.is_none_or(|(_, best_area)| area > best_area) {
                    best_video = Some((idx, area));
                }
            } else if par.codec_type == ff::AVMEDIA_TYPE_AUDIO
                && let Ok(audio_info) = parse_audio_opaque_stream(st, par)
            {
                audio_streams.push(audio_info);
            }
        }

        let Some((video_idx, _)) = best_video else {
            return Err(error(ErrorCode::InvalidFormat, "容器中未找到可解码的主视频流"));
        };
        // SAFETY: `video_idx < nb_streams` 且已在上方验证非空。
        let video_st = unsafe { &*streams[video_idx] };
        // SAFETY: `video_st.codecpar` 已在上方验证非空。
        let video_par = unsafe { &*video_st.codecpar };

        // SAFETY: `video_par.codec_id` 为有效枚举值。
        let decoder_ptr = unsafe { ff::avcodec_find_decoder(video_par.codec_id) };
        if decoder_ptr.is_null() {
            return Err(error(
                ErrorCode::Unsupported,
                format!("FFmpeg 未内置该视频编码解码器 (codec_id={})", video_par.codec_id),
            ));
        }
        // SAFETY: `decoder_ptr` 非空。
        let raw_codec = unsafe { ff::avcodec_alloc_context3(decoder_ptr) };
        let Some(ptr_codec) = NonNull::new(raw_codec) else {
            return Err(error(ErrorCode::InsufficientMemory, "无法分配视频解码器上下文"));
        };
        let mut codec = CodecOwner { ptr: ptr_codec };
        // SAFETY: `codec.ptr` 与 `video_st.codecpar` 均非空有效。
        let par_rc =
            unsafe { ff::avcodec_parameters_to_context(codec.ptr.as_ptr(), video_st.codecpar) };
        if par_rc < 0 {
            return Err(ffmpeg_error("拷贝视频解码参数", par_rc));
        }
        {
            // 开启帧级多线程软解加速（如 4K/8K HEVC/H.264 预览或重编码）。
            // SAFETY: `codec.ptr` 由本结构独占且尚未 `avcodec_open2`。
            let ctx_mut = unsafe { codec.ptr.as_mut() };
            ctx_mut.thread_count = 0;
        }
        // SAFETY: `codec.ptr` 与 `decoder_ptr` 有效。
        let open_rc = unsafe { ff::avcodec_open2(codec.ptr.as_ptr(), decoder_ptr, ptr::null_mut()) };
        if open_rc < 0 {
            return Err(ffmpeg_error("打开视频解码器", open_rc));
        }

        let time_base = to_time_base(video_st.time_base)?;
        let r_frame_rate = to_rational(video_st.r_frame_rate);
        let average_frame_rate = to_rational(video_st.avg_frame_rate);
        let (color, pixel_range) = extract_color_spec(video_par);
        let bit_depth = infer_bit_depth(video_par);
        let codec_name = extract_codec_name(decoder_ptr, video_par.codec_id);
        let width = video_par.width as u32;
        let height = video_par.height as u32;
        let duration_microseconds =
            (fmt_ref.duration != ff::AV_NOPTS_VALUE && fmt_ref.duration > 0)
                .then_some(fmt_ref.duration);

        let spherical = File::open(Path::new(path)).ok().and_then(|f| {
            let len = f.metadata().ok()?.len();
            let source = FileSource::new(&f, len);
            let meta = detect_spherical_metadata(&source);
            meta.is_spherical.then_some(meta)
        });
        let is_equirectangular_2_to_1 = width >= 320
            && height >= 160
            && width.abs_diff(height.saturating_mul(2)) <= 4;

        let packet = PacketOwner::new()
            .ok_or_else(|| error(ErrorCode::InsufficientMemory, "无法分配 AVPacket"))?;
        let frame = FrameOwner::new()
            .ok_or_else(|| error(ErrorCode::InsufficientMemory, "无法分配 AVFrame"))?;

        Ok(Self {
            packet,
            frame,
            codec,
            format,
            info: SingleVideoStreamInfo {
                container_name,
                duration_microseconds,
                stream_index: video_st.index,
                codec_name,
                width,
                height,
                bit_depth,
                time_base,
                r_frame_rate,
                average_frame_rate,
                pixel_range,
                color,
                spherical,
                is_equirectangular_2_to_1,
                audio_streams,
            },
            pending_events: VecDeque::new(),
            demux_eof: false,
            flushed_decoder: false,
            decoded_count: 0,
        })
    }

    /// 返回流元信息。
    #[must_use]
    pub fn info(&self) -> &SingleVideoStreamInfo {
        &self.info
    }

    /// 丢弃所有非主视频轨数据包（供实时预览省去音轨与附加轨读取开销）。
    pub fn retain_video_only(&mut self) {
        let video_index = self.info.stream_index;
        // SAFETY: `self.format.ptr` 由本结构独占。
        let fmt_ref = unsafe { self.format.ptr.as_ref() };
        if fmt_ref.streams.is_null() || fmt_ref.nb_streams == 0 {
            return;
        }
        // SAFETY: `streams` 含 `nb_streams` 个有效元素。
        let streams =
            unsafe { core::slice::from_raw_parts(fmt_ref.streams, fmt_ref.nb_streams as usize) };
        for &st_ptr in streams {
            if !st_ptr.is_null() {
                // SAFETY: `st_ptr` 归属于独占的 `self.format`。
                let st = unsafe { &mut *st_ptr };
                if st.index != video_index {
                    st.discard = ff::AVDISCARD_ALL;
                }
            }
        }
    }

    /// 按主视频轨 `time_base` 定位到 `timestamp_ticks` 处或其前的最近关键帧，并清空解码器缓存。
    ///
    /// # Errors
    ///
    /// 当底层容器定位失败时返回错误。
    pub fn seek_before_pts(&mut self, timestamp_ticks: i64) -> Result<()> {
        self.packet.unref();
        // SAFETY: `self.format.ptr` 由本结构独占且有效。
        let rc = unsafe {
            ff::av_seek_frame(
                self.format.ptr.as_ptr(),
                self.info.stream_index,
                timestamp_ticks.max(0),
                ff::AVSEEK_FLAG_BACKWARD as c_int,
            )
        };
        if rc < 0 {
            return Err(ffmpeg_error("单轨视频关键帧定位", rc));
        }
        // SAFETY: `self.codec.ptr` 由本结构独占且已打开。
        unsafe { ff::avcodec_flush_buffers(self.codec.ptr.as_ptr()) };
        self.pending_events.clear();
        self.demux_eof = false;
        self.flushed_decoder = false;
        Ok(())
    }

    /// 设置下一帧解码序号（供随机定位后对齐帧计数）。
    pub fn set_decoded_count(&mut self, next_index: usize) {
        self.decoded_count = next_index;
    }

    /// 已解出的累计视频帧数。
    #[must_use]
    pub fn decoded_count(&self) -> usize {
        self.decoded_count
    }

    fn drain_decoded_frames(&mut self) -> Result<()> {
        loop {
            // SAFETY: `self.codec.ptr` 已打开且 `self.frame.ptr` 为有效独占 `AVFrame`。
            let rc =
                unsafe { ff::avcodec_receive_frame(self.codec.ptr.as_ptr(), self.frame.ptr.as_ptr()) };
            if rc < 0 {
                break;
            }
            // SAFETY: `avcodec_receive_frame` 返回 `>= 0` 保证 `self.frame.ptr` 内含完整已解帧。
            let raw_frame = unsafe { self.frame.ptr.as_ref() };
            let converted = avframe_to_decoded_frame(
                raw_frame,
                self.info.time_base,
                self.info.average_frame_rate,
                self.info.color,
                self.decoded_count,
            )?;
            self.decoded_count += 1;
            self.pending_events
                .push_back(SingleStreamEvent::Video(converted));
        }
        Ok(())
    }

    /// 按容器交织顺序读取下一个视频帧或音轨包；到达末尾返回 `Ok(None)`。
    ///
    /// # Errors
    ///
    /// 当解复用或像素转换遇到不可恢复格式错误时返回错误。
    pub fn read_next_event(&mut self) -> Result<Option<SingleStreamEvent>> {
        loop {
            if let Some(ev) = self.pending_events.pop_front() {
                return Ok(Some(ev));
            }
            if self.demux_eof {
                if !self.flushed_decoder {
                    self.flushed_decoder = true;
                    // SAFETY: 送入空包通知解码器冲刷尾部重排帧。
                    let _ = unsafe { ff::avcodec_send_packet(self.codec.ptr.as_ptr(), ptr::null()) };
                    self.drain_decoded_frames()?;
                    if let Some(ev) = self.pending_events.pop_front() {
                        return Ok(Some(ev));
                    }
                }
                return Ok(None);
            }

            self.packet.unref();
            // SAFETY: `self.format.ptr` 与 `self.packet.ptr` 均由本结构独占。
            let rc = unsafe {
                ff::av_read_frame(self.format.ptr.as_ptr(), self.packet.ptr.as_ptr())
            };
            if rc == ff::AVERROR_EOF {
                self.demux_eof = true;
                continue;
            }
            if rc < 0 {
                return Err(ffmpeg_error("读取单轨视频包", rc));
            }

            // SAFETY: `av_read_frame` 成功保证 `self.packet.ptr` 有效。
            let pkt = unsafe { self.packet.ptr.as_ref() };
            let stream_index = pkt.stream_index;
            if stream_index == self.info.stream_index {
                // SAFETY: `self.codec.ptr` 已打开，`self.packet.ptr` 有效。
                let send_rc = unsafe {
                    ff::avcodec_send_packet(self.codec.ptr.as_ptr(), self.packet.ptr.as_ptr())
                };
                self.packet.unref();
                if send_rc >= 0 {
                    self.drain_decoded_frames()?;
                }
            } else if let Some(audio_meta) = self
                .info
                .audio_streams
                .iter()
                .find(|s| s.stream_index == stream_index)
            {
                let tb = audio_meta.time_base;
                let opaque = copy_opaque_packet(pkt, tb)?;
                self.packet.unref();
                return Ok(Some(SingleStreamEvent::Audio(opaque)));
            } else {
                self.packet.unref();
            }
        }
    }

    /// 读取下一帧已解码视频画面（忽略音轨包）；到达末尾返回 `Ok(None)`。
    ///
    /// # Errors
    ///
    /// 同 [`Self::read_next_event`]。
    pub fn read_next_video_frame(&mut self) -> Result<Option<DecodedSingleFrame>> {
        while let Some(ev) = self.read_next_event()? {
            if let SingleStreamEvent::Video(frame) = ev {
                return Ok(Some(frame));
            }
        }
        Ok(None)
    }
}

fn extract_format_name(fmt: &ff::AVFormatContext) -> Option<String> {
    if fmt.iformat.is_null() {
        return None;
    }
    // SAFETY: `fmt.iformat` 非空，指向静态 `AVInputFormat` 描述。
    let ifmt = unsafe { &*fmt.iformat };
    if ifmt.name.is_null() {
        return None;
    }
    // SAFETY: `ifmt.name` 为静态 NUL 结尾 C 字符串。
    let cstr = unsafe { CStr::from_ptr(ifmt.name) };
    Some(cstr.to_string_lossy().into_owned())
}

fn extract_codec_name(decoder: *const ff::AVCodec, codec_id: ff::AVCodecID) -> String {
    if !decoder.is_null() {
        // SAFETY: `decoder` 非空，指向静态 `AVCodec` 描述。
        let dec = unsafe { &*decoder };
        if !dec.name.is_null() {
            // SAFETY: `dec.name` 为静态 NUL 结尾 C 字符串。
            let cstr = unsafe { CStr::from_ptr(dec.name) };
            return cstr.to_string_lossy().into_owned();
        }
    }
    format!("codec_id:{codec_id}")
}

fn to_rational(r: ff::AVRational) -> Rational {
    if r.num > 0 && r.den > 0 {
        Rational::new(r.num, r.den)
    } else {
        Rational::default()
    }
}

fn to_time_base(r: ff::AVRational) -> Result<TimeBase> {
    let tb = to_rational(r);
    if !tb.valid() {
        return Err(error(ErrorCode::InvalidFormat, "stream time_base 非正"));
    }
    Ok(tb)
}

fn infer_bit_depth(par: &ff::AVCodecParameters) -> u8 {
    if par.bits_per_raw_sample >= 10
        || par.format == ff::AV_PIX_FMT_YUV420P10LE
        || par.format == ff::AV_PIX_FMT_P010LE
        || par.format == ff::AV_PIX_FMT_YUV422P10LE
        || par.profile == ff::AV_PROFILE_HEVC_MAIN_10 as c_int
    {
        10
    } else {
        8
    }
}

fn extract_color_spec(par: &ff::AVCodecParameters) -> (ColorSpec, PixelRange) {
    let primaries = match par.color_primaries {
        p if p == ff::AVCOL_PRI_BT2020 => ColorPrimaries::Bt2020,
        p if p == ff::AVCOL_PRI_SMPTE432 || p == ff::AVCOL_PRI_SMPTE431 => ColorPrimaries::P3,
        _ => ColorPrimaries::Bt709,
    };
    let transfer = match par.color_trc {
        t if t == ff::AVCOL_TRC_ARIB_STD_B67 => TransferFunction::Hlg,
        t if t == ff::AVCOL_TRC_SMPTE2084 => TransferFunction::Pq,
        t if t == ff::AVCOL_TRC_IEC61966_2_1 => TransferFunction::SRgb,
        _ => TransferFunction::Bt709,
    };
    let matrix = match par.color_space {
        m if m == ff::AVCOL_SPC_BT2020_NCL || m == ff::AVCOL_SPC_BT2020_CL => {
            ColorMatrix::Bt2020Ncl
        }
        _ => ColorMatrix::Bt709,
    };
    let is_full = par.color_range == ff::AVCOL_RANGE_JPEG
        || par.format == ff::AV_PIX_FMT_YUVJ420P
        || par.format == ff::AV_PIX_FMT_YUVJ422P
        || par.format == ff::AV_PIX_FMT_YUVJ444P;
    let range = if is_full {
        ColorRange::Full
    } else {
        ColorRange::Limited
    };
    let pixel_range = if is_full {
        PixelRange::FullRange
    } else {
        PixelRange::VideoRange
    };
    (
        ColorSpec {
            primaries,
            transfer,
            matrix,
            range,
        },
        pixel_range,
    )
}

fn fourcc_string(tag: u32) -> String {
    tag.to_le_bytes()
        .into_iter()
        .map(|b| {
            if (0x20..=0x7e).contains(&b) {
                b as char
            } else {
                '.'
            }
        })
        .collect()
}

fn parse_audio_opaque_stream(
    stream: &ff::AVStream,
    par: &ff::AVCodecParameters,
) -> Result<OpaqueStreamInfo> {
    let tb = to_time_base(stream.time_base)?;
    let extra_len = if par.extradata_size > 0 && !par.extradata.is_null() {
        (par.extradata_size as usize).min(MAXIMUM_EXTRADATA_SIZE)
    } else {
        0
    };
    let codec_extradata = if extra_len > 0 {
        // SAFETY: `par.extradata` 非空且至少含 `extra_len` 字节。
        unsafe { core::slice::from_raw_parts(par.extradata, extra_len) }.to_vec()
    } else {
        Vec::new()
    };
    let codec_name = match par.codec_id {
        id if id == ff::AV_CODEC_ID_AAC => "aac".to_owned(),
        id if id == ff::AV_CODEC_ID_PCM_S16LE => "pcm_s16le".to_owned(),
        id if id == ff::AV_CODEC_ID_PCM_S16BE => "pcm_s16be".to_owned(),
        id if id == ff::AV_CODEC_ID_PCM_S24LE => "pcm_s24le".to_owned(),
        id if id == ff::AV_CODEC_ID_PCM_F32LE => "pcm_f32le".to_owned(),
        other => format!("codec_id:{other}"),
    };
    Ok(OpaqueStreamInfo {
        stream_index: stream.index,
        media_kind: MediaKind::Audio,
        codec_name,
        codec_tag: par.codec_tag,
        codec_tag_fourcc: fourcc_string(par.codec_tag),
        time_base: tb,
        codec_extradata,
        width: 0,
        height: 0,
        sample_rate: par.sample_rate.max(0) as u32,
        channel_count: par.ch_layout.nb_channels.max(0) as u32,
    })
}

fn copy_opaque_packet(pkt: &ff::AVPacket, tb: TimeBase) -> Result<OpaquePacket> {
    let size = usize::try_from(pkt.size)
        .map_err(|_| error(ErrorCode::InvalidFormat, "音频 packet size 非法"))?;
    if size > MAXIMUM_PACKET_SIZE || (size > 0 && pkt.data.is_null()) {
        return Err(error(ErrorCode::InvalidFormat, "音频 packet data 非法"));
    }
    let data = if size > 0 {
        // SAFETY: `pkt.data` 非空且有效覆盖 `size` 字节。
        unsafe { core::slice::from_raw_parts(pkt.data, size) }.to_vec()
    } else {
        Vec::new()
    };
    let mut side_data = Vec::new();
    if pkt.side_data_elems > 0 && !pkt.side_data.is_null() {
        let count = pkt.side_data_elems as usize;
        // SAFETY: `pkt.side_data` 含 `count` 个元素。
        let items = unsafe { core::slice::from_raw_parts(pkt.side_data, count) };
        for sd in items {
            if sd.size > 0 && !sd.data.is_null() && sd.size <= MAXIMUM_EXTRADATA_SIZE {
                // SAFETY: `sd.data` 非空且至少含 `sd.size` 字节。
                let bytes = unsafe { core::slice::from_raw_parts(sd.data, sd.size) };
                side_data.push(PacketSideData {
                    kind: sd.type_ as i32,
                    data: bytes.to_vec(),
                });
            }
        }
    }
    Ok(OpaquePacket {
        stream_index: pkt.stream_index,
        original_timing: PacketTiming {
            time_base: tb,
            presentation_ticks: (pkt.pts != ff::AV_NOPTS_VALUE).then_some(pkt.pts),
            decode_ticks: (pkt.dts != ff::AV_NOPTS_VALUE).then_some(pkt.dts),
            duration_ticks: pkt.duration.max(0),
        },
        data,
        side_data,
        keyframe: (pkt.flags & ff::AV_PKT_FLAG_KEY as c_int) != 0,
        corrupt: (pkt.flags & ff::AV_PKT_FLAG_CORRUPT as c_int) != 0,
        discard: (pkt.flags & ff::AV_PKT_FLAG_DISCARD as c_int) != 0,
    })
}

fn ticks_to_media_time(ticks: i64, tb: TimeBase, clock: pano_core::ClockId) -> Result<MediaTime> {
    let num = i128::from(ticks).saturating_mul(i128::from(tb.numerator));
    let den = i128::from(tb.denominator.max(1));
    if tb.numerator == 1 {
        return MediaTime::new(ticks, tb.denominator, clock);
    }
    let us = (num * 1_000_000) / den;
    let clamped = i64::try_from(us).unwrap_or(0);
    MediaTime::new(clamped, 1_000_000, clock)
}

fn avframe_to_decoded_frame(
    f: &ff::AVFrame,
    tb: TimeBase,
    avg_fps: Rational,
    color: ColorSpec,
    frame_index: usize,
) -> Result<DecodedSingleFrame> {
    if f.width < 2 || f.height < 2 {
        return Err(error(ErrorCode::InvalidFormat, "解码视频帧宽高不足 2×2"));
    }
    let w = (f.width as usize) & !1;
    let h = (f.height as usize) & !1;
    let p010 = avframe_to_p010(f, w, h)?;

    let raw_pts = if f.best_effort_timestamp != ff::AV_NOPTS_VALUE {
        f.best_effort_timestamp
    } else if f.pts != ff::AV_NOPTS_VALUE {
        f.pts
    } else if avg_fps.valid() {
        let secs = (frame_index as f64) * f64::from(avg_fps.denominator) / f64::from(avg_fps.numerator);
        ((secs * f64::from(tb.denominator)) / f64::from(tb.numerator)).round() as i64
    } else {
        frame_index as i64
    };
    let presentation_time = ticks_to_media_time(raw_pts, tb, clocks::PRESENTATION)?;
    let dur_ticks = if f.duration > 0 {
        f.duration
    } else if avg_fps.valid() {
        let ticks = (i128::from(tb.denominator) * i128::from(avg_fps.denominator))
            / (i128::from(tb.numerator.max(1)) * i128::from(avg_fps.numerator.max(1)));
        i64::try_from(ticks.max(1)).unwrap_or(1)
    } else {
        1
    };
    let duration = ticks_to_media_time(dur_ticks, tb, clocks::PRESENTATION)?;

    Ok(DecodedSingleFrame {
        width: w as u32,
        height: h as u32,
        presentation_time,
        duration,
        frame_index,
        color,
        p010,
    })
}

fn slice_plane<'a>(ptr: *mut u8, stride: c_int, rows: usize, min_row_bytes: usize) -> Result<&'a [u8]> {
    if ptr.is_null() || stride <= 0 || rows == 0 {
        return Err(error(ErrorCode::InvalidFormat, "视频帧平面指针或行距非法"));
    }
    let stride_u = stride as usize;
    if stride_u < min_row_bytes {
        return Err(error(ErrorCode::InvalidFormat, "视频帧平面行跨度小于有效宽度"));
    }
    let total = stride_u
        .checked_mul(rows - 1)
        .and_then(|v| v.checked_add(min_row_bytes))
        .ok_or_else(|| error(ErrorCode::OutOfBounds, "视频帧平面字节范围溢出"))?;
    // SAFETY: 调用方传入来自有效 `AVFrame` 的非空平面指针，总跨度由上方精确核算。
    Ok(unsafe { core::slice::from_raw_parts(ptr.cast_const(), total) })
}

fn avframe_to_p010(f: &ff::AVFrame, w: usize, h: usize) -> Result<P010Buffer> {
    let cw = w / 2;
    let ch = h / 2;
    let mut luma = vec![0u16; w * h];
    let mut chroma = vec![0u16; w * ch];

    match f.format {
        fmt if fmt == ff::AV_PIX_FMT_YUV420P || fmt == ff::AV_PIX_FMT_YUVJ420P => {
            let y_s = f.linesize[0] as usize;
            let u_s = f.linesize[1] as usize;
            let v_s = f.linesize[2] as usize;
            let y_plane = slice_plane(f.data[0], f.linesize[0], h, w)?;
            let u_plane = slice_plane(f.data[1], f.linesize[1], ch, cw)?;
            let v_plane = slice_plane(f.data[2], f.linesize[2], ch, cw)?;
            for row in 0..h {
                let src = &y_plane[row * y_s..row * y_s + w];
                let dst = &mut luma[row * w..(row + 1) * w];
                for (d, &s) in dst.iter_mut().zip(src.iter()) {
                    *d = u16::from(s) << 8;
                }
            }
            for row in 0..ch {
                let u_src = &u_plane[row * u_s..row * u_s + cw];
                let v_src = &v_plane[row * v_s..row * v_s + cw];
                let dst = &mut chroma[row * w..(row + 1) * w];
                for col in 0..cw {
                    dst[col * 2] = u16::from(u_src[col]) << 8;
                    dst[col * 2 + 1] = u16::from(v_src[col]) << 8;
                }
            }
        }
        fmt if fmt == ff::AV_PIX_FMT_YUV420P10LE => {
            let y_s = f.linesize[0] as usize;
            let u_s = f.linesize[1] as usize;
            let v_s = f.linesize[2] as usize;
            let y_plane = slice_plane(f.data[0], f.linesize[0], h, w * 2)?;
            let u_plane = slice_plane(f.data[1], f.linesize[1], ch, cw * 2)?;
            let v_plane = slice_plane(f.data[2], f.linesize[2], ch, cw * 2)?;
            for row in 0..h {
                let src = &y_plane[row * y_s..row * y_s + w * 2];
                let dst = &mut luma[row * w..(row + 1) * w];
                for (d, b) in dst.iter_mut().zip(src.chunks_exact(2)) {
                    *d = u16::from_le_bytes([b[0], b[1]]) << 6;
                }
            }
            for row in 0..ch {
                let u_src = &u_plane[row * u_s..row * u_s + cw * 2];
                let v_src = &v_plane[row * v_s..row * v_s + cw * 2];
                let dst = &mut chroma[row * w..(row + 1) * w];
                for col in 0..cw {
                    let u_val = u16::from_le_bytes([u_src[col * 2], u_src[col * 2 + 1]]) << 6;
                    let v_val = u16::from_le_bytes([v_src[col * 2], v_src[col * 2 + 1]]) << 6;
                    dst[col * 2] = u_val;
                    dst[col * 2 + 1] = v_val;
                }
            }
        }
        fmt if fmt == ff::AV_PIX_FMT_NV12 => {
            let y_s = f.linesize[0] as usize;
            let uv_s = f.linesize[1] as usize;
            let y_plane = slice_plane(f.data[0], f.linesize[0], h, w)?;
            let uv_plane = slice_plane(f.data[1], f.linesize[1], ch, w)?;
            for row in 0..h {
                let src = &y_plane[row * y_s..row * y_s + w];
                let dst = &mut luma[row * w..(row + 1) * w];
                for (d, &s) in dst.iter_mut().zip(src.iter()) {
                    *d = u16::from(s) << 8;
                }
            }
            for row in 0..ch {
                let src = &uv_plane[row * uv_s..row * uv_s + w];
                let dst = &mut chroma[row * w..(row + 1) * w];
                for (d, &s) in dst.iter_mut().zip(src.iter()) {
                    *d = u16::from(s) << 8;
                }
            }
        }
        fmt if fmt == ff::AV_PIX_FMT_P010LE => {
            let y_s = f.linesize[0] as usize;
            let uv_s = f.linesize[1] as usize;
            let y_plane = slice_plane(f.data[0], f.linesize[0], h, w * 2)?;
            let uv_plane = slice_plane(f.data[1], f.linesize[1], ch, w * 2)?;
            for row in 0..h {
                let src = &y_plane[row * y_s..row * y_s + w * 2];
                let dst = &mut luma[row * w..(row + 1) * w];
                for (d, b) in dst.iter_mut().zip(src.chunks_exact(2)) {
                    *d = u16::from_le_bytes([b[0], b[1]]);
                }
            }
            for row in 0..ch {
                let src = &uv_plane[row * uv_s..row * uv_s + w * 2];
                let dst = &mut chroma[row * w..(row + 1) * w];
                for (d, b) in dst.iter_mut().zip(src.chunks_exact(2)) {
                    *d = u16::from_le_bytes([b[0], b[1]]);
                }
            }
        }
        fmt if fmt == ff::AV_PIX_FMT_YUV422P || fmt == ff::AV_PIX_FMT_YUVJ422P => {
            let y_s = f.linesize[0] as usize;
            let u_s = f.linesize[1] as usize;
            let v_s = f.linesize[2] as usize;
            let y_plane = slice_plane(f.data[0], f.linesize[0], h, w)?;
            let u_plane = slice_plane(f.data[1], f.linesize[1], h, cw)?;
            let v_plane = slice_plane(f.data[2], f.linesize[2], h, cw)?;
            for row in 0..h {
                let src = &y_plane[row * y_s..row * y_s + w];
                let dst = &mut luma[row * w..(row + 1) * w];
                for (d, &s) in dst.iter_mut().zip(src.iter()) {
                    *d = u16::from(s) << 8;
                }
            }
            for row in 0..ch {
                let r0 = row * 2;
                let r1 = (r0 + 1).min(h - 1);
                let u0 = &u_plane[r0 * u_s..r0 * u_s + cw];
                let u1 = &u_plane[r1 * u_s..r1 * u_s + cw];
                let v0 = &v_plane[r0 * v_s..r0 * v_s + cw];
                let v1 = &v_plane[r1 * v_s..r1 * v_s + cw];
                let dst = &mut chroma[row * w..(row + 1) * w];
                for col in 0..cw {
                    let u_avg = u16::midpoint(u16::from(u0[col]), u16::from(u1[col]));
                    let v_avg = u16::midpoint(u16::from(v0[col]), u16::from(v1[col]));
                    dst[col * 2] = u_avg << 8;
                    dst[col * 2 + 1] = v_avg << 8;
                }
            }
        }
        fmt if fmt == ff::AV_PIX_FMT_YUV422P10LE => {
            let y_s = f.linesize[0] as usize;
            let u_s = f.linesize[1] as usize;
            let v_s = f.linesize[2] as usize;
            let y_plane = slice_plane(f.data[0], f.linesize[0], h, w * 2)?;
            let u_plane = slice_plane(f.data[1], f.linesize[1], h, cw * 2)?;
            let v_plane = slice_plane(f.data[2], f.linesize[2], h, cw * 2)?;
            for row in 0..h {
                let src = &y_plane[row * y_s..row * y_s + w * 2];
                let dst = &mut luma[row * w..(row + 1) * w];
                for (d, b) in dst.iter_mut().zip(src.chunks_exact(2)) {
                    *d = u16::from_le_bytes([b[0], b[1]]) << 6;
                }
            }
            for row in 0..ch {
                let r0 = row * 2;
                let u_src = &u_plane[r0 * u_s..r0 * u_s + cw * 2];
                let v_src = &v_plane[r0 * v_s..r0 * v_s + cw * 2];
                let dst = &mut chroma[row * w..(row + 1) * w];
                for col in 0..cw {
                    dst[col * 2] = u16::from_le_bytes([u_src[col * 2], u_src[col * 2 + 1]]) << 6;
                    dst[col * 2 + 1] =
                        u16::from_le_bytes([v_src[col * 2], v_src[col * 2 + 1]]) << 6;
                }
            }
        }
        other => {
            return Err(error(
                ErrorCode::Unsupported,
                format!("暂不支持该单轨视频像素格式 (AVPixelFormat={other})"),
            ));
        }
    }

    Ok(P010Buffer {
        width: w as u32,
        height: h as u32,
        luma,
        chroma,
    })
}

/// 将 [`P010Buffer`] 按指定色彩学双线性缩放转换为紧凑 `RGBA8` 像素缓冲。
pub fn p010_to_rgba8_scaled(
    p010: &P010Buffer,
    color: ColorSpec,
    dst_w: u32,
    dst_h: u32,
    out_rgba: &mut Vec<u8>,
) {
    let sw = p010.width as usize;
    let sh = p010.height as usize;
    let dw = dst_w as usize;
    let dh = dst_h as usize;
    out_rgba.resize(dw * dh * 4, 0);
    if sw < 2 || sh < 2 || dw == 0 || dh == 0 {
        return;
    }
    let csh = sh / 2;
    let csw = sw / 2;
    let full_range = color.range == ColorRange::Full;
    let bt2020 = color.matrix == ColorMatrix::Bt2020Ncl;

    let (kr, kb) = if bt2020 {
        (0.2627_f32, 0.0593_f32)
    } else {
        (0.2126_f32, 0.0722_f32)
    };
    let kg = 1.0 - kr - kb;
    let cb_to_b = 2.0 * (1.0 - kb);
    let cr_to_r = 2.0 * (1.0 - kr);
    let cb_to_g = -2.0 * kb * (1.0 - kb) / kg;
    let cr_to_g = -2.0 * kr * (1.0 - kr) / kg;

    for dy in 0..dh {
        let fy = ((dy as f32 + 0.5) * (sh as f32) / (dh as f32) - 0.5).clamp(0.0, (sh - 1) as f32);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let ty = fy - y0 as f32;

        let cy = (((dy as f32 + 0.5) * (csh as f32) / (dh as f32)) - 0.5)
            .clamp(0.0, (csh.saturating_sub(1)) as f32);
        let cy0 = cy.floor() as usize;
        let cy1 = (cy0 + 1).min(csh.saturating_sub(1));
        let cty = cy - cy0 as f32;

        let dst_row = &mut out_rgba[dy * dw * 4..(dy + 1) * dw * 4];
        for dx in 0..dw {
            let fx =
                ((dx as f32 + 0.5) * (sw as f32) / (dw as f32) - 0.5).clamp(0.0, (sw - 1) as f32);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let tx = fx - x0 as f32;

            let l00 = f32::from(p010.luma[y0 * sw + x0] >> 6);
            let l10 = f32::from(p010.luma[y0 * sw + x1] >> 6);
            let l01 = f32::from(p010.luma[y1 * sw + x0] >> 6);
            let l11 = f32::from(p010.luma[y1 * sw + x1] >> 6);
            let y_10 = (l00 + (l10 - l00) * tx) * (1.0 - ty) + (l01 + (l11 - l01) * tx) * ty;

            let cx = (((dx as f32 + 0.5) * (csw as f32) / (dw as f32)) - 0.5)
                .clamp(0.0, (csw.saturating_sub(1)) as f32);
            let cx0 = cx.floor() as usize;
            let cx1 = (cx0 + 1).min(csw.saturating_sub(1));
            let ctx = cx - cx0 as f32;

            let cb00 = f32::from(p010.chroma[cy0 * sw + cx0 * 2] >> 6);
            let cb10 = f32::from(p010.chroma[cy0 * sw + cx1 * 2] >> 6);
            let cb01 = f32::from(p010.chroma[cy1 * sw + cx0 * 2] >> 6);
            let cb11 = f32::from(p010.chroma[cy1 * sw + cx1 * 2] >> 6);
            let cb_10 =
                (cb00 + (cb10 - cb00) * ctx) * (1.0 - cty) + (cb01 + (cb11 - cb01) * ctx) * cty;

            let cr00 = f32::from(p010.chroma[cy0 * sw + cx0 * 2 + 1] >> 6);
            let cr10 = f32::from(p010.chroma[cy0 * sw + cx1 * 2 + 1] >> 6);
            let cr01 = f32::from(p010.chroma[cy1 * sw + cx0 * 2 + 1] >> 6);
            let cr11 = f32::from(p010.chroma[cy1 * sw + cx1 * 2 + 1] >> 6);
            let cr_10 =
                (cr00 + (cr10 - cr00) * ctx) * (1.0 - cty) + (cr01 + (cr11 - cr01) * ctx) * cty;

            let (y_norm, cb_norm, cr_norm) = if full_range {
                (
                    y_10 / 1023.0,
                    (cb_10 - 512.0) / 1023.0,
                    (cr_10 - 512.0) / 1023.0,
                )
            } else {
                (
                    (y_10 - 64.0) / 876.0,
                    (cb_10 - 512.0) / 896.0,
                    (cr_10 - 512.0) / 896.0,
                )
            };

            let r = (y_norm + cr_to_r * cr_norm).clamp(0.0, 1.0);
            let g = (y_norm + cb_to_g * cb_norm + cr_to_g * cr_norm).clamp(0.0, 1.0);
            let b = (y_norm + cb_to_b * cb_norm).clamp(0.0, 1.0);

            let out_px = &mut dst_row[dx * 4..dx * 4 + 4];
            out_px[0] = (r * 255.0 + 0.5) as u8;
            out_px[1] = (g * 255.0 + 0.5) as u8;
            out_px[2] = (b * 255.0 + 0.5) as u8;
            out_px[3] = 255;
        }
    }
}
