// SPDX-License-Identifier: LicenseRef-Proprietary

//! GLES 的 kernel 包。
//!
//! 每个 kernel 只认**纹理**，不认 CPU 图像——上传与读回属于 [`crate::transfer`]。着色器
//! 源码属于 kernel 包（`shaders/*.glsl`，与 C++ 逐字一致），上下文与资源缓存是**传进来
//! 的**，不是 kernel 拥有的。
//!
//! 每个 kernel 有一条 `*_into` 入口，派发到调用方给的目标纹理（流水线用它），以及从缓存
//! 取目标、再到"上传 → 派发 → 读回"的便利入口（对照与单步调试用）。两条路走同一段编码
//! 逻辑，所以不会分叉。

pub mod ai_resample;
pub mod cylinder;
pub mod global_rotation;
pub mod p010_convert;
pub mod pano_rect;
pub mod rgba8;

pub use ai_resample::{
    ResampleFilter, ResampleOptions, ResampleSampling, ai_resample, encode_ai_resample,
    encode_ai_resample_into, resample_shader_source,
};
pub use cylinder::{
    CylinderBindings, CylinderCompensationScalars, CylinderOptions, cylinder, encode_cylinder,
    encode_cylinder_into,
};
pub use global_rotation::{encode_global_rotation, encode_global_rotation_into, global_rotation};
pub use p010_convert::{convert_p010, upload_p010};
pub use pano_rect::{
    PanoRectBindings, PanoRectGeometry, PanoRectInputs, PanoRectTargets, encode_pano_rect,
    encode_pano_rect_into, pano_rect,
};
pub use rgba8::encode_rgba8_into;
