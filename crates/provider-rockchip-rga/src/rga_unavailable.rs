// SPDX-License-Identifier: LicenseRef-Proprietary

//! 构建时没有 librga 的那一份。
//!
//! 与设备无关的校验已在 [`crate::rga::convert_dmabuf`] 里做过，这里只报告不可用。

use pano_core::{Error, ErrorCode, Status, domain};
use pano_interop_dmabuf::Image;

use super::RgaSupport;

pub(super) fn query_rga_support() -> RgaSupport {
    RgaSupport::default()
}

pub(super) fn convert_dmabuf(_source: &Image, _destination: &Image) -> Status {
    Err(Error::new(
        domain::PLATFORM,
        ErrorCode::Unsupported,
        "构建时没有 RGA",
    ))
}
