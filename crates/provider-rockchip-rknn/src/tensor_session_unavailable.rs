// SPDX-License-Identifier: LicenseRef-Proprietary

//! 没有 librknnrt 的平台上的张量会话。
//!
//! 按名字取张量的会话与链在这条路上也要有诚实的答案：`open` 返回 unsupported。清单的
//! 解析与链的主机侧逻辑**不在这里**：它们到处都编。

use pano_core::{Error, ErrorCode, Result, Status, domain};

use super::RknnTensorInfo;

/// 构建时是否链接了 RKNN 运行时。
pub(super) const LINKED: bool = false;

/// 不可能存在的设备侧会话。
pub(super) enum Device {}

impl Device {
    pub(super) fn open(
        _model: Vec<u8>,
    ) -> Result<(Self, Vec<RknnTensorInfo>, Vec<RknnTensorInfo>)> {
        Err(Error::new(
            domain::PLATFORM,
            ErrorCode::Unsupported,
            "这台机器上没有 RKNN 运行时",
        ))
    }

    pub(super) fn run(&mut self, _inputs: &mut [Vec<f32>], _outputs: &mut [Vec<f32>]) -> Status {
        match *self {}
    }
}
