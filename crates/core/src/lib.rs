// SPDX-License-Identifier: LicenseRef-Proprietary

//! `PanoStitchKit` 的平台中立基础类型。
//!
//! 不依赖文件系统、相机厂商、媒体库、GPU 或插件注册表。

pub mod cpu_affinity;
pub mod digest;
pub mod error;
pub mod half;
pub mod ident;
pub mod math;
pub mod profile;
pub mod time;
pub mod wire;

pub use error::{Error, ErrorCode, ErrorContext, ErrorDomain, Result, Status, domain, make_error};
pub use ident::{CameraId, ClipId, Epoch, FrameId, Identifier, PlanId, SessionId, StageId};
pub use time::{ClockId, MediaTime, Rounding, TimeRange, clocks};
