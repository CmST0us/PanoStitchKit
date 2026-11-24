// SPDX-License-Identifier: LicenseRef-Proprietary

//! 构建时没有 `FFmpeg` 时的实现。
//!
//! [`available`] 诚实返回 `false`，[`HevcMuxer::create`] 返回明确的 unsupported——
//! 让"这个构建不能封装 MP4"成为可以查询、可以返回的结果，而不是链接期缺符号。

use core::convert::Infallible;

use pano_container_osv::{OpaquePacket, OpaqueStreamInfo};
use pano_core::{Error, ErrorCode, Result, Status, domain};

use crate::{MuxerConfig, VideoSample};

fn unavailable_error() -> Error {
    Error::new(
        domain::CONTRACTS,
        ErrorCode::Unsupported,
        "MP4 封装需要构建时可用的 FFmpeg libavformat/libavcodec/libavutil",
    )
}

/// 本构建是否带有 MP4 封装能力。
#[must_use]
pub fn available() -> bool {
    false
}

/// 音轨是否受本 MP4 封装器支持直通。
#[must_use]
pub fn is_supported_audio_stream(_stream: &OpaqueStreamInfo) -> bool {
    false
}

/// HEVC + AAC 的 MP4 封装器。本构建没有 `FFmpeg`，因此不存在实例。
#[derive(Debug)]
pub struct HevcMuxer {
    never: Infallible,
}

impl HevcMuxer {
    /// 创建只有视频轨的封装器。
    ///
    /// # Errors
    ///
    /// 本构建总是返回 [`ErrorCode::Unsupported`]。
    pub fn create(_config: &MuxerConfig) -> Result<Self> {
        Err(unavailable_error())
    }

    /// 创建带 AAC 直通音轨的封装器。
    ///
    /// # Errors
    ///
    /// 本构建总是返回 [`ErrorCode::Unsupported`]。
    pub fn create_with_audio(
        _config: &MuxerConfig,
        _audio_streams: &[OpaqueStreamInfo],
    ) -> Result<Self> {
        Err(unavailable_error())
    }

    /// 写一个 HEVC 样本。
    ///
    /// # Errors
    ///
    /// 本构建总是返回 [`ErrorCode::Unsupported`]。
    pub fn write_sample(&mut self, _sample: &VideoSample) -> Status {
        match self.never {}
    }

    /// 写一个 AAC packet。
    ///
    /// # Errors
    ///
    /// 本构建总是返回 [`ErrorCode::Unsupported`]。
    pub fn write_audio_packet(&mut self, _packet: &OpaquePacket) -> Status {
        match self.never {}
    }

    /// 写 trailer 并提交。
    ///
    /// # Errors
    ///
    /// 本构建总是返回 [`ErrorCode::Unsupported`]。
    pub fn finish(&mut self) -> Status {
        match self.never {}
    }

    /// 已写入的视频样本数。
    #[must_use]
    pub fn sample_count(&self) -> usize {
        match self.never {}
    }

    /// 已接受的音频 packet 数。
    #[must_use]
    pub fn audio_sample_count(&self) -> usize {
        match self.never {}
    }

    /// 是否已成功提交。
    #[must_use]
    pub fn finished(&self) -> bool {
        match self.never {}
    }
}
