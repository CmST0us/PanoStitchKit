// SPDX-License-Identifier: LicenseRef-Proprietary
#![allow(
    missing_docs,
    unreachable_pub,
    clippy::all,
    clippy::pedantic,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    clippy::todo,
    clippy::unimplemented,
    clippy::mem_forget
)]

//! PanoStitchKit 工作台核心库与 C FFI 接口。
//!
//! 供 `apps/workbench-qt`（Qt 6 QML + QRhi 桌面客户端）静态链接调用，同时保留
//! `extractor` / `preview` / `export_task` 模块供离线校验与基准例程复用。

pub mod coreml_track;
pub mod engine;
pub mod export_task;
pub mod extractor;
pub mod ffi;
pub mod imu_track;
pub mod preview;
pub(crate) mod studio_preview;
pub mod subject_track;
pub mod velocity_track;
