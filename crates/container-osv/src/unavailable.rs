// SPDX-License-Identifier: LicenseRef-Proprietary

//! 构建时没有 `FFmpeg` 时的实现。
//!
//! 它不是"空壳"：[`available`] 诚实地返回 `false`，[`Demuxer::open`] 返回一个明确
//! 的 unsupported 错误。让"这个构建没有 OSV 解复用能力"成为一个可以查询、可以
//! 返回的结果，而不是链接期缺符号。

use core::convert::Infallible;

use pano_core::{Error, ErrorCode, Result, domain};

use crate::{DemuxInfo, DemuxedPacket};

fn unavailable_error() -> Error {
    Error::new(
        domain::CONTRACTS,
        ErrorCode::Unsupported,
        "OSV 解复用需要构建时可用的 FFmpeg libavformat/libavcodec/libavutil",
    )
}

/// 本构建是否带有 OSV 解复用能力。
#[must_use]
pub fn available() -> bool {
    false
}

/// OSV 解复用器。本构建没有 `FFmpeg`，因此不存在实例。
#[derive(Debug)]
pub struct Demuxer {
    never: Infallible,
}

impl Demuxer {
    /// A disabled demuxer cannot verify track order.
    #[must_use]
    pub fn audio_pts_ordered(&self, _indices: &[i32]) -> bool {
        false
    }

    /// No streams are available without the demux backend.
    pub fn retain_streams(&mut self, _indices: &[i32]) {}

    /// 打开本地 OSV 文件。
    ///
    /// # Errors
    ///
    /// 本构建总是返回 [`ErrorCode::Unsupported`]。
    pub fn open(_path: &str) -> Result<Self> {
        Err(unavailable_error())
    }

    /// 打开多分段 OSV 章节文件序列。
    ///
    /// # Errors
    ///
    /// 本构建总是返回 [`ErrorCode::Unsupported`]。
    pub fn open_segments(_paths: &[std::path::PathBuf]) -> Result<Self> {
        Err(unavailable_error())
    }

    /// 容器描述。
    #[must_use]
    pub fn info(&self) -> &DemuxInfo {
        match self.never {}
    }

    /// 按容器索引定位到目标时间戳前的最近同步关键帧。
    ///
    /// # Errors
    ///
    /// 本构建总是返回 [`ErrorCode::Unsupported`]。
    pub fn seek_before_pts(&mut self, _stream_index: i32, _timestamp_ticks: i64) -> Result<()> {
        match self.never {}
    }

    /// 读下一个 packet。
    ///
    /// # Errors
    ///
    /// 本构建总是返回 [`ErrorCode::Unsupported`]。
    pub fn read_packet(&mut self) -> Result<Option<DemuxedPacket>> {
        match self.never {}
    }
}
