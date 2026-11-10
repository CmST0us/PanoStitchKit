// SPDX-License-Identifier: LicenseRef-Proprietary

//! 构建时没有 `librockchip_mpp` 的那一份。
//!
//! 与设备无关的配置校验已在 [`crate::HevcEncoder::create`] 里做过——一组尺寸/帧率/GOP
//! 合不合法，答案不该因为换了台机器而不同。这里只报告不可用。
//!
//! [`Encoder`] 没有任何值：`create` 永远失败，所以不存在一个会在第一帧才崩掉的对象。

use pano_core::{Error, ErrorCode, MediaTime, Result, domain};

use super::{EncodeInput, EncodedAccessUnit, HevcEncoderConfig};

pub(super) fn mpp_encoder_available() -> bool {
    false
}

/// 不可能存在的编码器。
pub(super) enum Encoder {}

impl Encoder {
    pub(super) fn create(_config: &HevcEncoderConfig) -> Result<Self> {
        Err(Error::new(
            domain::PLATFORM,
            ErrorCode::Unsupported,
            "构建时没有 MPP",
        ))
    }

    pub(super) fn config(&self) -> &HevcEncoderConfig {
        match *self {}
    }

    pub(super) fn row_stride(&self) -> u32 {
        match *self {}
    }

    pub(super) fn storage_height(&self) -> u32 {
        match *self {}
    }

    pub(super) fn done(&self) -> bool {
        match *self {}
    }

    pub(super) fn encode(
        &mut self,
        _input: &EncodeInput<'_>,
        _presentation_time: MediaTime,
        _duration: MediaTime,
        _last: bool,
    ) -> Result<EncodedAccessUnit> {
        match *self {}
    }
}
