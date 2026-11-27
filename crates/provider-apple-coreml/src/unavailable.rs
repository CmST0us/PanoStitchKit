// SPDX-License-Identifier: LicenseRef-Proprietary

//! 没有 Core ML 的平台上的这一份。
//!
//! **它不是空壳**：它的契约是"如实报告不可用"。`open()` 返回 unsupported，调用方据此
//! 走别的路，而不是拿到一个会在第一次预测时崩掉的对象。它在非 Apple 平台上编译，正是
//! 为了让"没有 Core ML 时会发生什么"有一条每次 CI 都走的路径。

use std::path::Path;

use pano_core::{Error, ErrorCode, Result, domain};

use crate::{
    CoreMlComputeUnits, CoreMlModelRequest, CoreMlOutputReader, CoreMlResourceDecoder, CoreMlTensor,
};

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

pub(crate) fn open_compiled_dir(
    _model_dir: &Path,
    _inputs: &[CoreMlTensor],
    _outputs: &[CoreMlTensor],
    _units: CoreMlComputeUnits,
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

pub(crate) fn predict_f16(
    _state: &State,
    _inputs: &[&[u16]],
    _outputs: &mut [&mut [u16]],
) -> Result<()> {
    Err(unavailable())
}

pub(crate) fn prediction_count(_state: &State) -> usize {
    0
}
