// SPDX-License-Identifier: LicenseRef-Proprietary

//! bindgen 生成的 Rockchip MPP、RGA 与 RKNN 绑定。
//!
//! 只包含 C++ 实现实际调用的函数、类型与常量。绑定在所有平台上生成，但只有
//! Linux aarch64 会链接 `third_party/rockchip/linux-aarch64` 中的运行库（见
//! [`LINKED`]）。调用方 crate 必须把对这些函数的调用放在
//! `#[cfg(all(target_os = "linux", target_arch = "aarch64"))]` 之后，其余平台编译
//! "如实报告不可用"的实现，与 C++ 的 `*_unavailable.cpp` 对应。
//!
//! `mpp_buffer.h`、`im2d_buffer.h`、`im2d_common.h` 中的便利宏不会被 bindgen
//! 展开，调用方直接使用宏展开后的符号：例如 `mpp_buffer_get` 对应
//! `mpp_buffer_get_with_tag(group, buffer, size, NULL, caller)`，
//! `wrapbuffer_fd` 对应 `wrapbuffer_fd_t`，`imStrError` 对应 `imStrError_t`。

#![no_std]

/// 本目标是否链接了 Rockchip 运行库。
pub const LINKED: bool = cfg!(all(target_os = "linux", target_arch = "aarch64"));

/// Rockchip MPP（`librockchip_mpp.so.1`）：HEVC 硬件编解码。
#[allow(
    non_camel_case_types,
    non_snake_case,
    non_upper_case_globals,
    missing_docs,
    unreachable_pub,
    clippy::all,
    clippy::pedantic,
    clippy::undocumented_unsafe_blocks,
    clippy::multiple_unsafe_ops_per_block
)]
pub mod mpp {
    include!(concat!(env!("OUT_DIR"), "/mpp.rs"));
}

/// Rockchip RGA（`librga.so.2`）：DMA-BUF 之间的格式转换与缩放。
#[allow(
    non_camel_case_types,
    non_snake_case,
    non_upper_case_globals,
    missing_docs,
    unreachable_pub,
    clippy::all,
    clippy::pedantic,
    clippy::undocumented_unsafe_blocks,
    clippy::multiple_unsafe_ops_per_block
)]
pub mod rga {
    include!(concat!(env!("OUT_DIR"), "/rga.rs"));
}

/// Rockchip RKNN（`librknnrt.so`）：NPU 推理与自定义算子注册。
#[allow(
    non_camel_case_types,
    non_snake_case,
    non_upper_case_globals,
    missing_docs,
    unreachable_pub,
    clippy::all,
    clippy::pedantic,
    clippy::undocumented_unsafe_blocks,
    clippy::multiple_unsafe_ops_per_block
)]
pub mod rknn {
    include!(concat!(env!("OUT_DIR"), "/rknn.rs"));
}
