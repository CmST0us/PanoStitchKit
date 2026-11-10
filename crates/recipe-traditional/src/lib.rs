// SPDX-License-Identifier: LicenseRef-Proprietary

//! Traditional（PISFlowAB）配方：传统光流拼接的数值复刻与加速实现。
//!
//! 它与 `studio1211`（AI 重叠）的区别不只是换了个估流器：融合方式、滤波、
//! warp 时的垂直位移限制都不同。所以它是另一条数值链、另一个配方，而不是同一条链上的一个开关。
//!
//! 传统链的接缝那一步复用 `pano-recipe-studio1211::flow_stitch` 中的 `stitch_flow_seams`。

pub mod compute;

#[cfg(feature = "gles")]
pub mod gles_blend;

#[cfg(feature = "metal")]
pub mod metal_blend;

pub use compute::{
    CYLINDER_STAGE, FLOW_SEAM_KERNEL, FLOW_SEAM_STAGE, FlowSeamKernelParameters, PANO_RECT_STAGE,
    TraditionalHostCompute, build_traditional_stage_graph,
};

#[cfg(feature = "gles")]
pub use gles_blend::make_gles_flow_seam_blending;

#[cfg(feature = "metal")]
pub use metal_blend::{make_metal_flow_seam_blending, stitch_metal_flow_seams};
