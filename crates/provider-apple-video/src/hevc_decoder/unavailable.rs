// SPDX-License-Identifier: LicenseRef-Proprietary

//! 非 Apple 平台的那一份。仍做与设备无关的配置校验，再报告不可用。

use pano_core::{Error, ErrorCode, MediaTime, Result, Status, domain};

use super::{DecodedFrame, HevcDecoderConfig, validate_decoder_config};

fn unavailable() -> Error {
    Error::new(
        domain::PLATFORM,
        ErrorCode::Unsupported,
        "这个平台没有 VideoToolbox",
    )
}

/// 这台机器上有没有 `VideoToolbox`。
#[must_use]
pub fn video_toolbox_available() -> bool {
    false
}

/// HEVC Main10 解码器。这个平台上无法创建。
#[derive(Debug)]
pub struct HevcDecoder {
    _unavailable: (),
}

impl HevcDecoder {
    /// 先校验配置，再如实报告不可用。
    ///
    /// # Errors
    ///
    /// 配置非法时返回校验错误；否则返回 [`ErrorCode::Unsupported`]。
    pub fn create(config: &HevcDecoderConfig) -> Result<Self> {
        validate_decoder_config(config)?;
        Err(unavailable())
    }

    /// 是否由硬件解码。
    #[must_use]
    pub fn hardware_accelerated(&self) -> bool {
        false
    }

    /// 提交一个 4 字节长度前缀的 access unit。
    ///
    /// # Errors
    ///
    /// 总是返回 [`ErrorCode::Unsupported`]。
    pub fn decode(
        &mut self,
        _access_unit: &[u8],
        _presentation_time: MediaTime,
        _decode_time: MediaTime,
        _duration: MediaTime,
        _completed: &mut Vec<DecodedFrame>,
    ) -> Status {
        Err(unavailable())
    }

    /// 提交仅用于更新硬件 DPB 参考帧、无需拷出图像平面的样本（供快速精确 Seek 跳帧使用）。
    ///
    /// # Errors
    ///
    /// 总是返回 [`ErrorCode::Unsupported`]。
    pub fn decode_skip_output(
        &mut self,
        _access_unit: &[u8],
        _presentation_time: MediaTime,
        _decode_time: MediaTime,
        _duration: MediaTime,
        _completed: &mut Vec<DecodedFrame>,
    ) -> Status {
        Err(unavailable())
    }

    /// 取走已经解完的帧。
    ///
    /// # Errors
    ///
    /// 总是返回 [`ErrorCode::Unsupported`]。
    pub fn drain(&mut self, _completed: &mut Vec<DecodedFrame>) -> Status {
        Err(unavailable())
    }

    /// 排空当前 GOP 的延迟帧。
    ///
    /// # Errors
    ///
    /// 总是返回 [`ErrorCode::Unsupported`]。
    pub fn flush_gop(&mut self, _completed: &mut Vec<DecodedFrame>) -> Status {
        Err(unavailable())
    }

    /// 排空延迟帧并取走全部输出。
    ///
    /// # Errors
    ///
    /// 总是返回 [`ErrorCode::Unsupported`]。
    pub fn finish(&mut self, _completed: &mut Vec<DecodedFrame>) -> Status {
        Err(unavailable())
    }
}
