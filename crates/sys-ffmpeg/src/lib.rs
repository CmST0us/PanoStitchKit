// SPDX-License-Identifier: LicenseRef-Proprietary

//! bindgen 生成的 `FFmpeg` 绑定。
//!
//! 只包含 OSV 解复用与 MP4 封装实际调用的 libavformat / libavcodec / libavutil
//! 函数、类型与常量；**不**包含任何编解码器的查找、打开或调用接口。所有函数都是
//! `unsafe` 的原始绑定，安全封装在容器 crate 中完成。
//!
//! C 枚举生成为同名常量（如 `AV_CODEC_ID_HEVC`）与对应的整数类型别名，与 C 源码
//! 的写法一一对应。
//!
//! 关闭 `ffmpeg` feature 时本 crate 为空，[`AVAILABLE`] 为 `false`。

#![no_std]

/// 本次构建是否带有 `FFmpeg` 绑定。
pub const AVAILABLE: bool = cfg!(feature = "ffmpeg");

#[cfg(feature = "ffmpeg")]
mod bindings {
    #![allow(
        non_camel_case_types,
        non_snake_case,
        non_upper_case_globals,
        missing_docs,
        unreachable_pub,
        clippy::all,
        clippy::pedantic,
        clippy::undocumented_unsafe_blocks
    )]

    include!(concat!(env!("OUT_DIR"), "/bindings.rs"));
}

#[cfg(feature = "ffmpeg")]
pub use bindings::*;

/// `AVERROR_EOF`：读到流末尾。C 中是函数式宏，经 wrapper.h 求值后以原名导出。
#[cfg(feature = "ffmpeg")]
pub const AVERROR_EOF: core::ffi::c_int = bindings::PANO_AVERROR_EOF;

/// `AV_NOPTS_VALUE`：未定义的时间戳。C 中是带类型转换的宏，经 wrapper.h 求值后以原名导出。
#[cfg(feature = "ffmpeg")]
pub const AV_NOPTS_VALUE: i64 = bindings::PANO_AV_NOPTS_VALUE;
