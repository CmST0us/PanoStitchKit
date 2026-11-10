// SPDX-License-Identifier: LicenseRef-Proprietary

//! 没有 librknnrt 的平台上的推理会话。
//!
//! **它不是空壳**：它的契约是"如实报告不可用"。`rknn_available()` 返回 false、
//! `create()` 返回 unsupported——调用方据此走别的路，而不是拿到一个会在第一帧崩掉的
//! 对象。这一份能在 macOS 上编译，正是为了让"没有 NPU 时会发生什么"有一条每次 CI 都走
//! 的路径，而不是只有插上板子才知道。

use pano_core::{Error, ErrorCode, Result, domain};

use super::RknnModelShape;

/// 构建时是否链接了 RKNN 运行时。
pub(super) const LINKED: bool = false;

pub(super) fn rknn_available() -> bool {
    false
}

/// 不可能存在的会话。
pub(super) enum Session {}

impl Session {
    pub(super) fn open(_model: Vec<u8>) -> Result<(Self, RknnModelShape, &'static str)> {
        Err(Error::new(
            domain::PLATFORM,
            ErrorCode::Unsupported,
            "这台机器上没有 RKNN 运行时",
        ))
    }

    pub(super) fn input_nhwc(&self, _slot: usize) -> bool {
        match *self {}
    }

    pub(super) fn input_elements(&self) -> usize {
        match *self {}
    }

    pub(super) fn input_buffer(&mut self, _slot: usize) -> &mut [f32] {
        match *self {}
    }

    pub(super) fn run(&mut self) -> Result<()> {
        match *self {}
    }

    pub(super) fn output(&self, _slot: usize) -> &[u16] {
        match *self {}
    }
}
