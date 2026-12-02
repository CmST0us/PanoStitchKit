// SPDX-License-Identifier: LicenseRef-Proprietary

//! 机器与配方组合根（C++ 的 `assembly` 模块）。
//!
//! 将这台机器上**真实存在**的硬件后端（CPU、GPU、DMA-BUF、编解码器等）探测组装为可用的
//! 执行环境，并将高层拼接配方（`studio`、`traditional`、`highprecision`）与端到端
//! 容器流搬运连接起来。

pub mod apple_video_bridge;
pub mod clip_transport;
pub mod color_lut;
pub mod denoise;
pub mod dis_flow;
pub mod hdr;
pub mod high_precision;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub mod high_precision_gpu;
pub mod machine;
#[cfg(target_os = "linux")]
pub mod p010_input;
#[cfg(target_os = "linux")]
pub mod p010_output;
pub mod phase3;
pub mod rga_output;
pub mod studio;
pub mod studio_bindings;
pub mod studio_geometry;
pub mod traditional;
pub mod viewport;

pub use apple_video_bridge::register_apple_metal_video;
pub use clip_transport::{ClipTransportOptions, ClipTransportReport, GopEyePlan, transport_clip};
pub use color_lut::{
    ColorLutCompute, ColorLutStageBinding, K_COLOR_LUT_HOST_PROVIDER, K_COLOR_LUT_KERNEL,
    K_COLOR_LUT_METAL_PROVIDER, K_COLOR_LUT_STAGE, LutPackEncodeBinding, MetalColorLutCompute,
    insert_color_lut_stage, register_color_lut,
};
pub use denoise::{
    DENOISE_PARAM_BYTES, DenoiseFrameSchedule, DenoisePackEncodeBinding, DenoiseStageBinding,
    HostDenoiseCompute, HostVideoDenoiser, K_DENOISE_HOST_PROVIDER, K_DENOISE_KERNEL,
    K_DENOISE_METAL_PROVIDER, K_DENOISE_STAGE, MetalDenoiseCompute, insert_denoise_stage,
    register_denoise, register_denoise_with_lut,
};
pub use dis_flow::DisOpticalFlow;
pub use high_precision::{
    HighPrecisionAssets, HighPrecisionAttachment, K_HIGH_PRECISION_BLEND_STAGE,
    K_HIGH_PRECISION_COMPENSATE_STAGE, K_HIGH_PRECISION_MODELS, K_HIGH_PRECISION_WARP_STAGE,
    attach_high_precision_compensation, build_high_precision_chain_graph,
    high_precision_attachments, high_precision_attachments_for_session,
    high_precision_attachments_with_reframe, high_precision_compensation_exchange,
    register_high_precision,
};
pub use machine::{
    BackendReport, DMA_BUF_DEVICE, GPU_DEVICE, GpuHandles, HOST_DEVICE, Machine, MachineOptions,
};
pub use studio::{
    K_STUDIO_CORE_ML_MODEL, K_STUDIO_GPU_KERNELS, K_STUDIO_HOST_AI,
    K_STUDIO_HOST_KERNELS, K_STUDIO_HOST_MODEL, K_STUDIO_METAL_AI,
    K_STUDIO_NPU_MODEL, K_STUDIO_PAIR_COMPENSATION, StudioAssets, register_studio, register_studio_with_seam_size,
    studio_eye_roles_swapped,
};
pub use studio_bindings::{
    LensMode, attach_oq101_compensation, load_pano_rect_masks_for_schema_and_mode,
    upload_oq101_clip_resources, upload_oq101_clip_resources_with_lens_mode,
    upload_oq101_frame_resources,
};
pub use studio_geometry::{
    Oq101GeometrySources, Oq101MetadataAttitudes, attach_oq101_geometry, has_full_eis_timing,
    make_oq101_frame_attitudes, make_oq101_geometry_sources, precompute_oq101_global_rotations,
    primary_imu_len, resolve_camera_lens_type, to_recipe_lens,
};
pub use traditional::{
    K_TRADITIONAL_FLOW_STAGE, K_TRADITIONAL_HOST_FLOW, TraditionalAttachment,
    build_traditional_chain_graph, register_traditional, traditional_attachments,
    traditional_attachments_with_reframe,
};

#[cfg(target_os = "linux")]
pub use pano_recipe_traditional::gles_blend::native::KERNEL as TRADITIONAL_TEXTURE_KERNEL;
