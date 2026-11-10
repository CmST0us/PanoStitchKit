// SPDX-License-Identifier: LicenseRef-Proprietary

//! 没有 RKNN 运行时的平台上的自定义算子。
//!
//! 调用方（板子上的 `HighPrecision` 链）在 macOS 上同样会被编译，而"这台机器上注册
//! 不了"是一个可以返回的结果。

use pano_core::{Error, ErrorCode, Status, domain};

pub(super) fn register_grid_sample_custom_op(_context_handle: u64) -> Status {
    Err(Error::new(
        domain::PLATFORM,
        ErrorCode::Unsupported,
        "这台机器上没有 RKNN 运行时，注册不了自定义算子",
    ))
}

pub(super) fn grid_sample_custom_op_invocations() -> usize {
    0
}
