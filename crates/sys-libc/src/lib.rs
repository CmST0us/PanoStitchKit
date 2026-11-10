// SPDX-License-Identifier: LicenseRef-Proprietary

//! bindgen 生成的 C 运行库绑定。
//!
//! 只包含 SDK 实际调用的函数、类型与常量。所有函数都是 `unsafe` 的原始绑定，
//! 安全封装在调用方 crate 中完成。

#![no_std]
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
