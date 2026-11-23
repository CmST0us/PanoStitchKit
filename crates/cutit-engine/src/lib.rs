// SPDX-License-Identifier: LicenseRef-Proprietary
#![allow(
    clippy::doc_markdown,
    clippy::struct_excessive_bools,
    clippy::fn_params_excessive_bools,
    clippy::missing_errors_doc
)]

//! CutIt 平台无关非编（NLE）+ 360° 全景核心引擎。
//!
//! 本 crate 严禁引用任何平台专用硬件 API（Metal / VideoToolbox / CoreML / CoreAudio /
//! CUDA / Vulkan / Direct3D 12），所有硬件能力一律通过 `cutit-pal` trait 注入。

pub mod easing;
pub mod engine;
pub mod ffi;
pub mod snapping;
pub mod srt;

pub use easing::{CubicBezier, EasingPreset, eval_cubic_bezier};
pub use engine::CutitEngine;
pub use snapping::{SnapCandidate, SnapKind, SnapResult, find_nearest_snap};
pub use srt::{SubtitleCue, format_srt, parse_subtitles};
