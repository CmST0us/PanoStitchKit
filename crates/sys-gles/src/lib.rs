// SPDX-License-Identifier: LicenseRef-Proprietary

//! bindgen 生成的 EGL / OpenGL ES 3.1 / GBM 绑定。
//!
//! 只包含 SDK 实际调用的入口、类型与常量。所有函数都是 `unsafe` 的原始绑定，安全封装在
//! `pano-provider-gles` 中完成。
//!
//! 加载方式与 C++ 实现一致：所有库都在运行时打开，**从不参与链接**，所以本 crate 在
//! 所有平台上都能编译——包括根本没有 EGL 的 macOS。
//!
//! - [`EglLibrary`]：`libEGL`（先试 [`EGL_LIBRARY_NAMES`] 的第一项）。
//! - [`GlesLibrary`]：`libGLESv2`（[`GLES_LIBRARY_NAMES`]）。
//! - [`GbmLibrary`]：`libgbm`（[`GBM_LIBRARY_NAME`]），只有专有 Mali 的无头路径需要。
//!
//! C++ 以 `RTLD_NOW | RTLD_LOCAL` 打开这些库；要保持一致，用
//! `libloading::os::unix::Library::open` 打开后交给各结构体的 `from_library`。三者都要求
//! 全部入口解析成功，缺一个就整体失败。
//!
//! 扩展入口（fence、DMA-BUF 导入、平台 display、`glGetStringi`、当前绑定查询）不在加载
//! 器里：它们经 `eglGetProcAddress` 取得，取不到表示"这台机器不支持"。取到的
//! [`__eglMustCastToProperFunctionPointerType`] 必须先转换成对应的 `PFN...PROC` 类型
//! 才能调用。

#![allow(
    non_camel_case_types,
    non_snake_case,
    non_upper_case_globals,
    missing_docs,
    unreachable_pub,
    clippy::all,
    clippy::pedantic,
    clippy::undocumented_unsafe_blocks,
    clippy::missing_safety_doc,
    clippy::multiple_unsafe_ops_per_block
)]

pub use libloading;

include!(concat!(env!("OUT_DIR"), "/types.rs"));

#[allow(unsafe_op_in_unsafe_fn)]
mod egl {
    use super::*;
    include!(concat!(env!("OUT_DIR"), "/egl.rs"));
}

#[allow(unsafe_op_in_unsafe_fn)]
mod gles {
    use super::*;
    include!(concat!(env!("OUT_DIR"), "/gles.rs"));
}

#[allow(unsafe_op_in_unsafe_fn)]
mod gbm {
    include!(concat!(env!("OUT_DIR"), "/gbm.rs"));
}

pub use egl::EglLibrary;
pub use gbm::{GbmLibrary, gbm_device};
pub use gles::GlesLibrary;

/// `libEGL` 的候选名。先试带版本号的 SONAME，再试开发包的软链：只装了运行期包的系统
/// 上没有不带版本的那条链接，所以顺序不能反。
pub const EGL_LIBRARY_NAMES: [&str; 2] = ["libEGL.so.1", "libEGL.so"];

/// `libGLESv2` 的候选名，顺序理由同 [`EGL_LIBRARY_NAMES`]。
pub const GLES_LIBRARY_NAMES: [&str; 2] = ["libGLESv2.so.2", "libGLESv2.so"];

/// `libgbm` 的 SONAME。
pub const GBM_LIBRARY_NAME: &str = "libgbm.so.1";
