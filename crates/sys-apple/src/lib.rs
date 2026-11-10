// SPDX-License-Identifier: LicenseRef-Proprietary

//! bindgen 生成的 Apple 平台绑定。
//!
//! 只包含 SDK 实际调用的函数、类型与常量，按 feature 分组（见 `Cargo.toml`）。所有
//! 函数都是 `unsafe` 的原始绑定，安全封装在调用方 crate 中完成。非 Apple 目标上本
//! crate 为空。
//!
//! 加载方式与 C++ 实现一致：
//!
//! - `libobjc`、`Foundation`、`Core ML`、`CoreFoundation`、`CoreVideo`、`CoreMedia`、
//!   `VideoToolbox` 在链接期链接；`libdispatch` 随 `libSystem` 提供。
//! - Metal.framework 在运行时按 [`METAL_FRAMEWORK_PATH`] 加载（`metal` feature 下的
//!   [`MetalLibrary`]）；Metal provider 在此之前按 [`FOUNDATION_FRAMEWORK_PATH`]
//!   加载 Foundation。
//!
//! `objc_msgSend` 按 `objc/message.h` 的默认声明生成为无参数、无返回值的函数；调用
//! 方必须先把它转换成与目标方法一致的函数指针类型再调用。

#![no_std]
#![cfg(target_vendor = "apple")]
#![allow(
    non_camel_case_types,
    non_snake_case,
    non_upper_case_globals,
    missing_docs,
    unreachable_pub,
    clippy::all,
    clippy::pedantic,
    clippy::undocumented_unsafe_blocks,
    clippy::missing_safety_doc
)]

include!(concat!(env!("OUT_DIR"), "/bindings.rs"));

/// Foundation.framework 的可执行文件路径，Metal provider 用 `dlopen` 加载它。
pub const FOUNDATION_FRAMEWORK_PATH: &str =
    "/System/Library/Frameworks/Foundation.framework/Versions/C/Foundation";

/// Metal.framework 的可执行文件路径，供 `metal` feature 下的 `MetalLibrary` 使用。
pub const METAL_FRAMEWORK_PATH: &str =
    "/System/Library/Frameworks/Metal.framework/Versions/A/Metal";

// bindgen 生成的动态加载器引用 `::std` 与 `::libloading`。
#[cfg(feature = "metal")]
extern crate std;

/// Metal.framework 的运行时加载器。
///
/// C++ 以 `RTLD_NOW | RTLD_LOCAL` 打开该框架；要保持一致，用
/// `libloading::os::unix::Library::open` 打开后交给 [`MetalLibrary::from_library`]。
/// `MTLCreateSystemDefaultDevice` 返回 +1 引用计数的 `id<MTLDevice>`。
#[cfg(feature = "metal")]
#[allow(unsafe_op_in_unsafe_fn)]
mod metal {
    include!(concat!(env!("OUT_DIR"), "/metal.rs"));
}

#[cfg(feature = "metal")]
pub use metal::MetalLibrary;
