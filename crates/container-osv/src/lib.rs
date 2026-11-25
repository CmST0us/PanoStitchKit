// SPDX-License-Identifier: LicenseRef-Proprietary

//! DJI OQ101 的 OSV 容器解复用。
//!
//! OSV 是 ISO BMFF / MOV 家族的容器，里面**恰好**两路 HEVC（Camera01/slave 在前、
//! Camera00/master 在后），其余全部 stream——AAC、djmd 元数据、dbgi、预览 MJPEG
//! ——一律作为 opaque passthrough 原样交出。本层不解析也不转码那些 payload。
//!
//! 打开是 **fail-closed** 的：两路 hvcC 都必须是 4:2:0 10-bit Main10、4 字节 NAL
//! 长度字段，而且尺寸与 `time_base` 相同。不满足就失败，不猜、不降级——猜错的代价
//! 是整片颜色或时间轴错掉，而那要等到导出完成才看得出来。
//!
//! ## 时间
//!
//! 容器里的原始 tick 与 `time_base` 保留在 [`PacketTiming`] 里；**样本时间**用
//! [`pano_core::MediaTime`]，它带时钟标签，PTS 与 DTS 不会被混用。
//! `AV_NOPTS_VALUE` 映射为 `None`，不映射成 0。
//!
//! ## 构建配置
//!
//! 有 `ffmpeg` feature 时用 libavformat 的 demux API；没有时 [`available`] 返回
//! `false`、[`Demuxer::open`] 返回明确的 unsupported。两者导出同一套 API，上层
//! 不需要按构建配置改代码。只调用 libavformat 的 demux API 与 `AVPacket` / codec
//! parameters 的基础 ABI；**绝不**查找、打开或调用任何 decoder。

#[cfg(feature = "ffmpeg")]
mod ffmpeg;
pub mod media_paths;
#[cfg(feature = "ffmpeg")]
pub mod single_stream;
#[cfg(not(feature = "ffmpeg"))]
mod unavailable;

#[cfg(feature = "ffmpeg")]
pub use ffmpeg::{Demuxer, available};
pub use media_paths::{
    CompanionMediaPaths, canonical_clip_identity, discover_chapter_segments,
    find_sibling_with_extension, resolve_companion_media,
};
#[cfg(feature = "ffmpeg")]
pub use single_stream::{
    DecodedSingleFrame, SingleStreamEvent, SingleVideoStreamInfo, SingleVideoStreamReader,
    p010_to_rgba8_scaled,
};
#[cfg(not(feature = "ffmpeg"))]
pub use unavailable::{Demuxer, available};

use pano_container_hevc::{DecoderConfigurationRecord, ParameterSets};
use pano_contracts::ColorSpec;

/// 有理数。分子分母都为正才有效。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Rational {
    /// 分子。
    pub numerator: i32,
    /// 分母。
    pub denominator: i32,
}

impl Rational {
    /// 以分子分母构造。
    #[must_use]
    pub const fn new(numerator: i32, denominator: i32) -> Self {
        Self {
            numerator,
            denominator,
        }
    }

    /// 分子分母都为正。
    #[must_use]
    pub const fn valid(&self) -> bool {
        self.numerator > 0 && self.denominator > 0
    }

    /// 约分至最简分数（非正值原样返回）。
    #[must_use]
    pub const fn reduced(self) -> Self {
        if !self.valid() {
            return self;
        }
        let mut a = self.numerator;
        let mut b = self.denominator;
        while b != 0 {
            let r = a % b;
            a = b;
            b = r;
        }
        let g = a.abs();
        if g <= 1 {
            self
        } else {
            Self {
                numerator: self.numerator / g,
                denominator: self.denominator / g,
            }
        }
    }
}

/// 容器 stream 的时间基。
pub type TimeBase = Rational;

/// 容器里的原始 tick。`AV_NOPTS_VALUE` 是 `None`，不是 0——0 是一个合法的时间戳。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PacketTiming {
    /// 所属 stream 的时间基。
    pub time_base: TimeBase,
    /// 显示时间戳。
    pub presentation_ticks: Option<i64>,
    /// 解码时间戳。
    pub decode_ticks: Option<i64>,
    /// 时长，非负。
    pub duration_ticks: i64,
}

/// 两路主 HEVC 的槽位。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Camera {
    /// OSV 的固定双路顺序：第一路 HEVC 是 Camera01/slave。
    #[default]
    Camera01Slave,
    /// 第二路 HEVC 是 Camera00/master。
    Camera00Master,
}

/// stream 的媒体类别。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum MediaKind {
    /// 视频。
    Video,
    /// 音频。
    Audio,
    /// 数据。
    Data,
    /// 字幕。
    Subtitle,
    /// 附件。
    Attachment,
    /// 未知。
    #[default]
    Unknown,
}

/// P010 的取值范围。OSV 只出现这两种。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum PixelRange {
    /// video range。
    #[default]
    VideoRange,
    /// full range。
    FullRange,
}

/// 一路主 HEVC 的描述。
#[derive(Clone, Debug, PartialEq)]
pub struct CameraStreamInfo {
    /// 槽位。
    pub camera: Camera,
    /// 原 `AVStream` index。
    pub stream_index: i32,
    /// 在两路 HEVC 中的序号（0 或 1）。
    pub camera_order: u32,
    /// 宽。
    pub width: u32,
    /// 高。
    pub height: u32,
    /// stream 时间基。
    pub time_base: TimeBase,
    /// `r_frame_rate`。
    pub r_frame_rate: Rational,
    /// `avg_frame_rate`。
    pub average_frame_rate: Rational,
    /// 取值范围。
    pub pixel_range: PixelRange,
    /// 颜色学：primaries / transfer / matrix / range 四项分开声明。
    pub color: ColorSpec,
    /// 样本条目的 codec tag。
    pub codec_tag: u32,
    /// codec tag 的可打印形式，不可打印字节写成 `.`。
    pub codec_tag_fourcc: String,
    /// 原始 hvcC 字节，用于原样回写 container。
    pub hvcc: Vec<u8>,
    /// hvcC 的严格解析结果，用于重建解码器。
    pub decoder_configuration: DecoderConfigurationRecord,
    /// hvcC 中的 VPS/SPS/PPS。
    pub parameter_sets: ParameterSets,
}

impl CameraStreamInfo {
    /// 有效亮度位深（8 = HEVC Main 8-bit, 10 = HEVC Main10 10-bit）。
    #[must_use]
    pub const fn bit_depth(&self) -> u8 {
        self.decoder_configuration.bit_depth_luma_minus8 + 8
    }
}

/// 两路主 HEVC 之外的 stream。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OpaqueStreamInfo {
    /// 原 `AVStream` index。
    pub stream_index: i32,
    /// 媒体类别。
    pub media_kind: MediaKind,
    /// codec 名称；未知 codec 写成 `codec_id:<n>`。
    pub codec_name: String,
    /// codec tag。
    pub codec_tag: u32,
    /// codec tag 的可打印形式。
    pub codec_tag_fourcc: String,
    /// stream 时间基。
    pub time_base: TimeBase,
    /// codec extradata 原样拷贝。
    pub codec_extradata: Vec<u8>,
    /// 宽，未知为 0。
    pub width: u32,
    /// 高，未知为 0。
    pub height: u32,
    /// 采样率，未知为 0。
    pub sample_rate: u32,
    /// 声道数，未知为 0。
    pub channel_count: u32,
}

/// 打开后得到的容器描述。
#[derive(Clone, Debug, PartialEq)]
pub struct DemuxInfo {
    /// libavformat 的 demuxer 名称。
    pub container_name: String,
    /// 容器时长（微秒），未知为 `None`。
    pub duration_microseconds: Option<i64>,
    /// 严格按原 stream 顺序：`[0]` = Camera01/slave，`[1]` = Camera00/master。
    pub camera_streams: [CameraStreamInfo; 2],
    /// 按原 `AVStream` index 升序。
    pub opaque_streams: Vec<OpaqueStreamInfo>,
}

/// packet 的 side data。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PacketSideData {
    /// `FFmpeg` `AVPacketSideDataType` 的整数值，payload 不解释，供后续 mux 原样
    /// 回写。**这个整数只在同一个 `FFmpeg` ABI 世代内有意义**——跨世代回写会把
    /// 某种 side data 当成另一种。
    pub kind: i32,
    /// payload。
    pub data: Vec<u8>,
}

/// 一个 HEVC 样本。解复用器产它、MP4 muxer 消费它，定义在 HEVC 容器层。
pub type VideoSample = pano_container_hevc::Sample;

/// 一路主 HEVC 的 packet。
#[derive(Clone, Debug, Default)]
pub struct CameraVideoPacket {
    /// 槽位。
    pub camera: Camera,
    /// 原 `AVStream` index。
    pub stream_index: i32,
    /// 容器里的原始 tick。
    pub original_timing: PacketTiming,
    /// side data。
    pub side_data: Vec<PacketSideData>,
    /// 样本。同步帧上携带该路的参数集与 hvcC。
    pub sample: VideoSample,
}

/// 其余 stream 的 packet，payload 原样交出。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OpaquePacket {
    /// 原 `AVStream` index。
    pub stream_index: i32,
    /// 容器里的原始 tick。
    pub original_timing: PacketTiming,
    /// payload。
    pub data: Vec<u8>,
    /// side data。
    pub side_data: Vec<PacketSideData>,
    /// `AV_PKT_FLAG_KEY`。
    pub keyframe: bool,
    /// `AV_PKT_FLAG_CORRUPT`。
    pub corrupt: bool,
    /// `AV_PKT_FLAG_DISCARD`。
    pub discard: bool,
}

/// 解复用出的一个 packet。
#[derive(Clone, Debug)]
pub enum DemuxedPacket {
    /// 两路主 HEVC 之一。
    Camera(CameraVideoPacket),
    /// 其余 stream。
    Opaque(OpaquePacket),
}
