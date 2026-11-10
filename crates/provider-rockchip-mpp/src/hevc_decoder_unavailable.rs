// SPDX-License-Identifier: LicenseRef-Proprietary

//! 构建时没有 `librockchip_mpp` 的那一份。
//!
//! 与设备无关的配置校验已在 [`crate::HevcDecoder::create`] 里做过——一份参数集是不是
//! 4:2:0 Main10，答案不该因为换了台机器而不同。这里只报告不可用。
//!
//! [`Decoder`] 没有任何值：`create` 永远失败，所以不存在一个会在第一帧才崩掉的对象。

use pano_core::{Error, ErrorCode, MediaTime, Result, Status, domain};

use super::{DecodedFrame, HevcDecoderConfig};

pub(super) fn mpp_available() -> bool {
    false
}

/// 不可能存在的解码器。
pub(super) enum Decoder {}

impl Decoder {
    pub(super) fn create(_config: &HevcDecoderConfig) -> Result<Self> {
        Err(Error::new(
            domain::PLATFORM,
            ErrorCode::Unsupported,
            "构建时没有 MPP",
        ))
    }

    pub(super) fn decode(
        &mut self,
        _access_unit: &[u8],
        _presentation_time: MediaTime,
        _duration: MediaTime,
        _keyframe: bool,
        _completed: &mut Vec<DecodedFrame>,
    ) -> Status {
        match *self {}
    }

    pub(super) fn drain(&mut self, _completed: &mut Vec<DecodedFrame>) -> Status {
        match *self {}
    }

    pub(super) fn finish(&mut self, _completed: &mut Vec<DecodedFrame>) -> Status {
        match *self {}
    }
}
