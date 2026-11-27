// SPDX-License-Identifier: LicenseRef-Proprietary

//! 非 Apple 平台的那一份。仍做与设备无关的配置校验，再报告不可用。

use pano_container_hevc::Sample;
use pano_contracts::ConstP010Image;
use pano_core::{Error, ErrorCode, MediaTime, Result, Status, domain};

use super::{HevcEncoderConfig, validate_encoder_config};
use crate::native::NativeEncoderFrame;

fn unavailable() -> Error {
    Error::new(
        domain::PLATFORM,
        ErrorCode::Unsupported,
        "这个平台没有 VideoToolbox",
    )
}

/// 这台机器上有没有 `VideoToolbox` 编码器。
#[must_use]
pub fn video_toolbox_encoder_available() -> bool {
    false
}

/// HEVC Main10 编码器。这个平台上无法创建。
#[derive(Debug)]
pub struct HevcEncoder {
    _unavailable: (),
}

impl HevcEncoder {
    /// 先校验配置，再如实报告不可用。
    ///
    /// # Errors
    ///
    /// 配置非法时返回校验错误；否则返回 [`ErrorCode::Unsupported`]。
    pub fn create(config: &HevcEncoderConfig) -> Result<Self> {
        validate_encoder_config(config)?;
        Err(unavailable())
    }

    /// 是否由硬件编码。
    #[must_use]
    pub fn hardware_accelerated(&self) -> bool {
        false
    }

    /// 提交一帧 host P010。
    ///
    /// # Errors
    ///
    /// 总是返回 [`ErrorCode::Unsupported`]。
    pub fn encode(
        &self,
        _frame: &ConstP010Image<'_>,
        _presentation_time: MediaTime,
        _duration: MediaTime,
        _completed: &mut Vec<Sample>,
    ) -> Status {
        Err(unavailable())
    }

    /// 提交一帧 host NV12。
    ///
    /// # Errors
    ///
    /// 总是返回 [`ErrorCode::Unsupported`]。
    #[expect(clippy::too_many_arguments, reason = "与 Apple 实现签名保持一致")]
    pub fn encode_nv12(
        &self,
        _luma_data: &[u8],
        _luma_row_stride: usize,
        _chroma_data: &[u8],
        _chroma_row_stride: usize,
        _presentation_time: MediaTime,
        _duration: MediaTime,
        _completed: &mut Vec<Sample>,
    ) -> Status {
        Err(unavailable())
    }

    /// 仅提交一帧原生输入。
    ///
    /// # Errors
    ///
    /// 总是返回 [`ErrorCode::Unsupported`]。
    pub fn submit_native(
        &self,
        frame: NativeEncoderFrame,
        _presentation_time: MediaTime,
        _duration: MediaTime,
    ) -> Status {
        drop(frame);
        Err(Error::new(
            domain::PLATFORM,
            ErrorCode::Unsupported,
            "VideoToolbox unavailable",
        ))
    }

    /// 提交一帧原生输入。
    ///
    /// # Errors
    ///
    /// 总是返回 [`ErrorCode::Unsupported`]。
    pub fn encode_native(
        &self,
        frame: NativeEncoderFrame,
        _presentation_time: MediaTime,
        _duration: MediaTime,
        _completed: &mut Vec<Sample>,
    ) -> Status {
        // 与 Apple 那一份一样，未被接收的输入在返回前释放。
        drop(frame);
        Err(Error::new(
            domain::PLATFORM,
            ErrorCode::Unsupported,
            "VideoToolbox unavailable",
        ))
    }

    /// 取走已经编完的样本。
    ///
    /// # Errors
    ///
    /// 总是返回 [`ErrorCode::Unsupported`]。
    pub fn drain(&self, _completed: &mut Vec<Sample>) -> Status {
        Err(unavailable())
    }

    /// 非 Apple 平台占位。
    pub fn wait_for_output(&self, _timeout: core::time::Duration) {}

    /// 编完全部已提交的帧并取走输出。
    ///
    /// # Errors
    ///
    /// 总是返回 [`ErrorCode::Unsupported`]。
    pub fn finish(&self, _completed: &mut Vec<Sample>) -> Status {
        Err(unavailable())
    }
}
