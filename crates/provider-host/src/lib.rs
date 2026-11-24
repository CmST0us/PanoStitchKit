// SPDX-License-Identifier: LicenseRef-Proprietary

//! Host provider：不依赖任何加速硬件的可移植实现。
//!
//! 它是每个已发布配方的功能基线：平台 provider 加速合法阶段，缺能力时这里必须仍然能跑出
//! 完整正确的结果。
//!
//! ## 数值等价
//!
//! 浮点求值顺序、中间类型与整数舍入逐字跟随 C++。C++ 里显式的 `std::fma` 写成
//! `mul_add`；Rust 从不做隐式浮点收缩，所以 C++ 中关闭了收缩的源文件（`color_statistics`、
//! `compensation_correct`、`compensation_prepare`、`edge_light`、`seam_blend`、
//! `flow_resample`）在这里逐位一致，其余文件允许最低有效位级别的差异。
//!
//! ## 行并行
//!
//! [`parallel_for::parallel_for_rows`] 在常驻 worker 池上做动态分块；区间互不重叠，结果与
//! 串行逐位相同。

pub mod color_statistics;
pub mod compensation_correct;
pub mod compensation_prepare;
pub mod device_services;
pub mod domain_interop;
pub mod edge_light;
mod edge_mask_tables;
pub mod flow_field;
pub mod flow_resample;
pub mod flow_temporal;
pub mod gaussian_blur;
pub mod global_rotation;
pub mod grid_sample;
mod half_rounding;
pub mod histogram_statistics;
pub mod image16;
pub mod image_view;
pub mod metal_compatible_math;
pub mod nv12_bt709;
pub mod ordinary_fixed16;
pub mod p010_bt709;
pub mod parallel_for;
pub mod photometric;
mod pixel_quantize;
pub mod resource_access;
pub mod resource_pool;
pub mod rgba16_warp;
pub mod seam_blend;
pub mod sun_glare;
pub mod worker_pool;

pub use color_statistics::{ColorColumnGeometry, ColorStatistics, collect_color_statistics};
pub use compensation_correct::correct_compensation;
pub use compensation_prepare::{CompensationPreparedImages, prepare_compensation_images};
pub use device_services::{HostAllocator, HostDeviceServices, HostExecutor};
pub use domain_interop::HostDomainInterop;
pub use edge_light::{
    EDGE_INFO_STRIDE, EdgeFrameInput, EdgeLightStatistics, EdgeMaskStatistics, HalfRounding,
    collect_edge_frame_input, collect_edge_light, collect_edge_mask,
};
pub use flow_field::{FlowBuffer, FlowSpan};
pub use flow_resample::{
    calculate_warp_thresholds, pack_model_input, resize_flow, resize_flow_align_corners,
};
pub use flow_temporal::{
    FLOW_EDGE_KERNEL, FLOW_EDGE_WIDTH, FusedTemporalFilter, finish_fused_flow, wrap_flow_edges,
};
pub use gaussian_blur::blur_gaussian15;
pub use global_rotation::{render_global_rotation_rgba16, render_global_rotation_rgba16_float};
pub use grid_sample::{
    GridSampleOptions, GridSamplePadding, grid_sample_bilinear, grid_sample_bilinear_batch,
};
pub use histogram_statistics::{HistogramStatistics, collect_histogram_statistics};
pub use image_view::{
    ImageBuffer, ImageSpan, channel_index, publish_reordered, reorder_red_blue, view_as_span,
};
pub use metal_compatible_math::{
    metal_fast_reciprocal, metal_integer_reciprocal, sample_metal_bilinear,
};
pub use nv12_bt709::{Nv12Image, convert_rgba16_float_to_nv12};
pub use ordinary_fixed16::{
    Elementwise, Fixed16Geometry, InterpolationAxis, conv_fixed16, elementwise_half,
    first_conv_fixed16, fixed16_product, fixed16_to_half, interpolation_axis_for,
    second_conv_fixed16, third_conv_fixed16, upsample_fixed16,
};
pub use p010_bt709::{
    ConstRgba16FloatImage, Rgba16FloatImage, convert_p010_to_rgba16_float,
    convert_p010_to_rgba16_float_with_parameters, convert_rgba16_float_to_p010,
    convert_rgba16_float_to_p010_with_parameters,
};
pub use parallel_for::{SharedMut, parallel_for_each_row_mut, parallel_for_rows};
pub use photometric::{AiCompensation, CompensationDevice};
pub use resource_access::HostResourceAccess;
pub use resource_pool::{HOST_ACCESS, HostBytes, HostResourcePool, PlaneLayout};
pub use rgba16_warp::{
    FlowWarpOptions, update_warped_mask_boundaries_rgba16, warp_ai_proxy_rgba16,
    warp_flow_aligned_pair_rgba16,
};
pub use seam_blend::{
    SeamBlendProfile, WarpedMaskBoundaries, blend_compensated_seam, blend_seam,
    studio1211_compensated_seam_blend, studio1211_seam_blend,
};
pub use sun_glare::{SunGlareOptions, SunGlarePass, SunGlareResult, apply_sun_glare};
pub use worker_pool::HostWorkerPool;
