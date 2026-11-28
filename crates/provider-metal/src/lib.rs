// SPDX-License-Identifier: LicenseRef-Proprietary

//! Apple Metal provider（C++ 的 `pano_provider_metal`）。
//!
//! 只在 Apple 平台上真正工作，但**在所有平台都能编译**：Metal 与 Foundation 在运行时
//! dlopen，消息经 Objective-C 运行时发送，不链接任何 Metal 头文件或框架。这让"系统上
//! 没有 Metal"成为一个可以返回的结果，而不是链接期的失败——非 Apple 平台上
//! [`MetalContext::initialize`] 与每一个编码入口都如实返回 unsupported。
//!
//! # 组成
//!
//! - [`context`]：设备、命令队列、默认着色器库、按名注册的 AIR 库与管线缓存。
//! - [`render_pass`]、[`compute_pass`]：渲染通道描述符、提交并等待、一次 compute 派发。
//! - [`command_batch`]：把至多四级编码串进同一个命令缓冲，并以 `Completion` 发布。
//! - [`resource_cache`]：按槽位名复用的中间纹理与缓冲。
//! - [`resource_pool`]：按租约发放的 Metal 资源域（纹理、P010 双平面、shared 缓冲）。
//! - [`resource_access`]、[`domain_interop`]、[`device_services`]：契约层接口的 Metal 实现。
//! - [`native_frame`]、[`transfer`]：GPU 私有纹理池与 host 之间的搬运。
//! - [`discovery`]：设备探测。
//! - [`kernels`]：`PanoRect`、Cylinder、P010 转换与全局旋转。
//!
//! # Metal 对象的表示
//!
//! 与 C++ 一样，Metal 对象在接口上以无类型指针 [`MetalObject`] 传递。凡是接受调用方给出
//! 的 Metal 对象并向它发送消息的函数都是 `unsafe fn`：provider 无法核实一个指针确实是
//! 某种 Metal 对象，这件事只能由调用方保证。
//!
//! # 同步
//!
//! 与 C++ 一致，不使用 Objective-C block：命令缓冲的完成由 `waitUntilCompleted` 阻塞
//! 等待，或由 [`command_batch::MetalCommandBatch`] 轮询 `status` 得知。

pub mod command_batch;
pub mod compute_pass;
pub mod context;
pub mod denoise;
pub mod device_services;
pub mod discovery;
pub mod domain_interop;
pub mod kernels;
pub mod native_frame;
pub mod objc_runtime;
pub mod render_pass;
pub mod resource_access;
pub mod resource_cache;
pub mod resource_pool;
pub mod transfer;

pub use command_batch::MetalCommandBatch;
pub use compute_pass::{ComputeDispatch, encode_compute};
pub use context::{ContextState, MetalContext, RenderPipelineRequest};
pub use denoise::{
    DENOISE_LIBRARY_NAME, MetalAiDenoiseParams, MetalBasicDenoiseParams, MetalDenoiseLutParams,
    MetalDenoiseOutput, MetalLightDenoiseParams, MetalVideoDenoiser, SPATIAL_WARMUP_FRAMES,
    denoise_shader_source,
};
pub use device_services::{MetalAllocator, MetalDeviceServices, MetalExecutor};
pub use discovery::{DeviceProbe, probe_device};
pub use domain_interop::MetalDomainInterop;
pub use native_frame::{
    NativeFrame, NativePixelFormat, NativeTexturePool, NativeTransferCounters,
    read_back_native_frame, upload_native_frame,
};
pub use objc_runtime::{
    AutoreleasePool, MetalObject, MtlOrigin, MtlRegion, MtlSize, MtlViewport, region_2d,
};
pub use render_pass::{commit_and_wait, make_color_render_pass};
pub use resource_access::MetalResourceAccess;
pub use resource_cache::{
    MappedBuffer, MetalResourceCache, TextureDescriptor, borrow_shared_buffer,
};
pub use resource_pool::{
    ExternalTextures, LinearImage, METAL_DOMAIN, MetalResourcePool, P010Allocator,
};
pub use transfer::read_back_rgba16_float;
