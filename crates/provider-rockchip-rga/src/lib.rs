// SPDX-License-Identifier: LicenseRef-Proprietary

//! RGA provider：DMA-BUF 之间的格式转换与缩放。
//!
//! 与容器插件同一套模式：有 librga 就编真实实现，没有就编"诚实报告不可用"的那一份，
//! 两者产出同一个 crate、同一套 API。librga 只在 Linux ARM64 上链接（见
//! `pano-sys-rockchip`），因此真实实现只在
//! `cfg(all(target_os = "linux", target_arch = "aarch64"))` 下编译。
//!
//! 适配层（[`image_processing`]）与"有没有 librga"无关：它调 [`convert_dmabuf`]，而
//! 那两份实现都提供了。没有 RGA 时 `supports()` 如实说不——那本身就是这一层要验的
//! 契约之一。

pub mod image_processing;
pub mod rga;

pub use image_processing::{RgaImageProcessing, rga_actual_matrix, rga_matrix_agrees};
pub use rga::{RgaSupport, convert_dmabuf, query_rga_support};
