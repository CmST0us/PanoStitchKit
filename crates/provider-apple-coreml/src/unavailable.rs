// SPDX-License-Identifier: LicenseRef-Proprietary

//! 没有 Core ML 的平台上的这一份。
//!
//! **它不是空壳**：它的契约是"如实报告不可用"。`open()` 返回 unsupported，调用方据此
//! 走别的路，而不是拿到一个会在第一次预测时崩掉的对象。它在非 Apple 平台上编译，正是
//! 为了让"没有 Core ML 时会发生什么"有一条每次 CI 都走的路径。

use pano_core::{Error, ErrorCode, Result, domain};

use crate::{CoreMlModelRequest, CoreMlOutputReader, CoreMlResourceDecoder};

/// 没有任何资源。
#[derive(Debug)]
pub(crate) struct State;

fn unavailable() -> Error {
    Error::new(
        domain::PLATFORM,
        ErrorCode::Unsupported,
        "这个平台上没有 Core ML",
    )
}

pub(crate) fn available() -> bool {
    false
}

pub(crate) fn open(
    _request: &CoreMlModelRequest,
    _decoder: &CoreMlResourceDecoder,
) -> Result<State> {
    Err(unavailable())
}

pub(crate) fn predict(
    _state: &State,
    _inputs: &[&[f32]],
    _reader: Option<&CoreMlOutputReader>,
) -> Result<Vec<Vec<f32>>> {
    Err(unavailable())
}

pub(crate) fn prediction_count(_state: &State) -> usize {
    0
}
