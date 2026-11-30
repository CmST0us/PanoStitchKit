// SPDX-License-Identifier: LicenseRef-Proprietary

//! 把 HEVC 样本与可选的 AAC 音轨封装成普通 MP4。
//!
//! 只写**本地普通 MP4 文件**：不接受 URL，也不写 fragmented MP4。数据始终先写进
//! 目标目录内的唯一临时文件，[`HevcMuxer::finish`] 成功后才原子提交；失败清理只
//! 删除那个临时文件，绝不删除或截断 `output_path` 当前指向的对象。
//!
//! ## 这一层不做什么
//!
//! 不编码、不解码、不转码、不做 Annex-B 转换、不做位深转换、不给时间戳取整。
//! 音频是**原样复用**——payload 一个字节都不碰。容器层一旦开始"顺手转换"，输出
//! 就不再是输入的封装，而排查时很难分清是编码器还是封装器改的。
//!
//! ## 严格性
//!
//! 首个样本必须是同步帧并携带完整 hvcC。后续样本若再带 hvcC，必须与首帧完全一致
//! ——中途换参数集意味着上游换了编码器状态，静默接受会产出一个播放器解不开的文件。
//! PTS/DTS/duration 必须能**精确**换算到轨道时基，DTS 必须单调。
//!
//! ## 构建配置
//!
//! 有 `ffmpeg` feature 时用 libavformat 的 mux API；没有时 [`available`] 返回
//! `false`、[`HevcMuxer::create`] 返回明确的 unsupported。**绝不**查找、打开或调用
//! 任何 encoder/decoder。

#[cfg(feature = "ffmpeg")]
mod ffmpeg;
#[cfg(not(feature = "ffmpeg"))]
mod unavailable;

#[cfg(feature = "ffmpeg")]
pub use ffmpeg::{HevcMuxer, available, is_supported_audio_stream};
#[cfg(not(feature = "ffmpeg"))]
pub use unavailable::{HevcMuxer, available, is_supported_audio_stream};

pub use pano_container_osv::{PixelRange, Rational};

use pano_contracts::ColorSpec;

/// HEVC 码流格式。不做自动位深转换：hvcC 必须与这个选择相符。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum StreamFormat {
    /// Main10，4:2:0，10 bit。
    #[default]
    Main10Yuv420,
    /// Main，4:2:0，8 bit。
    Main8Yuv420,
}

/// 封装配置。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MuxerConfig {
    /// 本地输出路径。
    pub output_path: String,
    /// `false`：原子提交时若目标已存在则失败，**包括**创建之后才出现的竞态目标。
    /// `true`：以 rename 原子替换目标目录项；不跟随目标符号链接。
    pub overwrite_existing: bool,
    /// 宽，非零偶数。
    pub width: u32,
    /// 高，非零偶数。
    pub height: u32,
    /// 视频轨时间基，最简分数。
    pub time_base: Rational,
    /// 帧率，最简分数。
    pub frame_rate: Rational,
    /// 取值范围。封装器不关心像素布局，只把 range 写进容器。
    pub pixel_range: PixelRange,
    /// Output primaries, transfer, matrix and range.
    pub color: ColorSpec,
    /// 码流格式。
    pub stream_format: StreamFormat,
    /// Include the static viewing metadata of the selected Studio HDR project.
    pub studio_hdr_metadata: bool,
}

impl Default for MuxerConfig {
    fn default() -> Self {
        Self {
            output_path: String::new(),
            overwrite_existing: false,
            width: 0,
            height: 0,
            time_base: Rational::new(1, 30000),
            frame_rate: Rational::new(30000, 1001),
            pixel_range: PixelRange::VideoRange,
            color: ColorSpec::default(),
            stream_format: StreamFormat::Main10Yuv420,
            studio_hdr_metadata: false,
        }
    }
}

/// 一个待封装的 HEVC 样本：4 字节长度前缀的 access unit，不是 Annex-B。
///
/// 与解复用器产出的样本是同一个类型，`decoder_configuration_record` 是 hvcC atom
/// 的 payload，不含 atom header。
pub type VideoSample = pano_container_hevc::Sample;
