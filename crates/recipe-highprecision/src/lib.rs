// SPDX-License-Identifier: LicenseRef-Proprietary

//! `HighPrecision` 配方（C++ 的 `pano_recipe_highprecision`）。
//!
//! 与 `pano-recipe-studio1211`（ordinary）是**两个独立的配方**：共用 `pano-core`、
//! `pano-contracts`、`pano-runtime` 与 `pano-provider-host`，但各自拥有独立的 kernel、
//! 数值链与模型契约。

pub mod compute;
pub mod flow_resample;
pub mod inference;
pub mod metal_post;
pub mod metal_prepare;
pub mod models;
pub mod post_process;
pub mod prepare;
pub mod temporal;
pub mod tensor;

pub use compute::{
    HighPrecisionHostCompute, PREPARE_KERNEL, PREPARE_STAGE, PrepareKernelParameters,
    build_stage_graph,
};
pub use flow_resample::rewrite_large_flow_resamples;
pub use inference::{
    BLEND_MODEL, BLEND_STAGE, COMPENSATED_BLEND_MODEL, CompensatedBlend, HighPrecisionInference,
    HighPrecisionInferenceConfig, WARP_MODEL, WARP_STAGE, build_high_precision_stage_graph,
};
pub use metal_post::{ImageConsumer, ImageProducer, MetalPost};
pub use metal_prepare::{MetalPrepare, PendingPack};
pub use models::{
    BackboneModel, FlowModel, ImageTensorViews, ImageTensors, MODEL_CHANNELS, MODEL_ELEMENTS,
    MODEL_HEIGHT, MODEL_WIDTH, PostGeometry, PostModels, WarpOutput, post_geometries,
};
pub use post_process::{
    BlendRequest, MASK_00_CLEAR_FROM_ROW, MASK_01_CLEAR_ROWS, POST_LOW_HEIGHT, POST_LOW_WIDTH,
    SEAM_COLUMNS, WarpRequest, WarpResult, blend_kernel_taps, blend_post_process, blend_row_ramp,
    repair_kernel_taps, warp_post_process,
};
pub use prepare::{PreparedImage, downsample_pyramid, prepare_image, resize_area};
pub use temporal::{
    Features, FlowHistory, FlowInputViews, FlowInputs, Flows, flow_input_views, prepare_flow_inputs,
};
pub use tensor::{pack_tensor, unpack_tensor};
