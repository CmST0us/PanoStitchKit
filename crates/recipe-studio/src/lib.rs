// SPDX-License-Identifier: LicenseRef-Proprietary

//! studio 配方：双鱼眼全景视频拼接的版本化数值复刻。
//!
//! 数值复刻属于版本化配方：这里保留经验证的运算顺序，新的过渡曲线属于新的配方版本，
//! 不能就地改写既有参考语义。
//!
//! 每个模块对应 C++ 的一个单元（头文件与 `.cpp`），以 C++ 文件名命名。C++ 私有头文件
//! （`*_internal`、`*_rounding`、`compensation_validation`、`optical_flow_image`）也各自
//! 成为一个模块；它们是配方内部的表示与工具，不属于稳定接口。
//!
//! ## 浮点收缩
//!
//! C++ 中浮点收缩设置逐文件跟随来源：关闭了收缩（`-ffp-contract=off` 或
//! `#pragma clang fp contract(off)`）的单元在这里逐位一致；其余单元允许最低有效位级别
//! 的差异。Rust 从不做隐式收缩，C++ 显式的 `fma` 写成 `mul_add`。
//!
//! ## 后端
//!
//! C++ 的 `_gles`、`_metal` 两个目标合并为 cargo feature `gles`、`metal`。

pub mod ab_sun_glare;
pub mod ai_compensation;
pub mod ai_compute;
pub mod ai_flow;
pub mod ai_images;
#[doc(hidden)]
pub mod ai_motion_rounding;
pub mod ai_stitch;
pub mod column_compensation_build;
pub mod compensate_pair;
pub mod compensation_alpha;
pub mod compensation_frame;
pub mod compensation_gains;
pub mod compensation_histogram;
pub mod compensation_pipeline;
pub mod compensation_postprocess;
pub mod compensation_statistics;
pub mod compensation_tables;
#[doc(hidden)]
pub mod compensation_validation;
pub mod coreml_inference;
pub mod direct_reframe;
pub mod display_preview;
pub mod dynamic_seam;
pub mod edge_compensation;
pub mod eis;
pub mod eis_rotation;
pub mod eis_runtime;
pub mod exposure;
pub mod exposure_field;
#[doc(hidden)]
pub mod exposure_rounding;
pub mod flow_stitch;
#[cfg(feature = "gles")]
mod gles_ai_compose;
#[cfg(all(feature="gles",feature="cuda",target_os="linux"))]
mod gles_exposure;
#[cfg(feature = "gles")]
pub mod gles_compensation_statistics;
#[cfg(feature = "gles")]
pub mod gles_compute;
#[cfg(feature = "gles")]
pub mod gles_inference;
pub mod global_rotation;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub mod hdr;
#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
#[path = "hdr_unavailable.rs"]
pub mod hdr;
pub mod heading_math;
pub mod host_compute;
pub mod host_inference;
#[cfg(feature = "metal")]
pub mod metal_ai_compute;
#[cfg(feature = "metal")]
pub mod metal_ai_images;
#[cfg(feature = "metal")]
pub mod metal_compensation;
#[cfg(feature = "metal")]
pub mod metal_compute;
pub mod multiband;
#[doc(hidden)]
pub mod multiband_internal;
pub mod multiband_weights;
pub mod nn_color;
pub mod optical_flow;
#[doc(hidden)]
pub mod optical_flow_image;
pub mod oq101_bindings;
pub mod oq101_configuration;
pub mod oq101_geometry;
pub mod oq101_graph;
pub mod pano_mesh;
pub mod pano_rect;
pub mod panorama_remap;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub mod phase3;
#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
#[path = "phase3/unavailable.rs"]
pub mod phase3;
pub mod projection;
pub mod quaternion_slerp;
pub mod resources;
pub mod seam;
pub mod slice_sampling;
pub mod stitch;
pub mod studio_dispatch;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod studio_model;
pub mod studio_stitch;
pub mod view_hold;
pub mod view_hold_builder;
pub mod warped_blend;
