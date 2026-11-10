// SPDX-License-Identifier: LicenseRef-Proprietary

//! OpenGL ES 3.1 provider（C++ 的 `pano_provider_gles`）。
//!
//! 只在有 GPU 栈的部署里真正可用，但**在所有平台都能编译**：EGL、GLES 与 GBM 全部在运行
//! 时打开（`pano-sys-gles` 的 libloading 加载器），不链接任何图形库。这让"这台机器上没有
//! GLES"成为一个可以返回的结果——没有 `dlopen` 或没有库时 [`GlesContext::initialize`]
//! 如实返回 unsupported，每一个依赖上下文的入口随之返回未就绪。
//!
//! # 组成
//!
//! - [`gl_api`]：入口表与它的安全封装、[`check_gl_error`]。
//! - [`gl_types`]：类型别名与常量（由 bindgen 从真实 Khronos 头文件生成）。
//! - [`context`]：无头 EGL display、ES 3.1 上下文、设备信息与 program 缓存。
//! - [`discovery`]：设备探测。
//! - [`resource_pool`]、[`resource_access`]、[`device_services`]、[`domain_interop`]：
//!   GLES 资源域的契约层实现。
//! - [`resource_cache`]、[`mesh_slot`]、[`transfer`]：kernel 共用的槽位缓存、网格 VAO
//!   与 host 搬运。
//! - [`dmabuf_import`]、[`external_sampling`]：DMA-BUF 零拷贝导入与外部纹理采样。
//! - [`fence`]：原生 fence 完成信号。
//! - [`kernels`]：RGBA8 量化、P010 转换、全局旋转、AI 重采样、`PanoRect`、CPST Cylinder。
//!
//! # 平台相关的部分
//!
//! - GBM 无头 display（专有 Mali）只在 Linux 上尝试（`context`）。
//! - 原生 fence 的 fd poll 只在 Linux 与 Apple 上实现（`fence`）。
//! - DMA-BUF 的保留分配依赖 `fstat` / `dup`，只在 Unix 上实现（`dmabuf_import`）。
//! - 动态加载只在 Unix 上实现（`gl_api`）；其他平台如实报告不可用。
//!
//! # 线程
//!
//! 与 C++ 一样，所有 GL 调用都要求调用线程上有上下文 current，provider 不替调用方
//! make-current（kernel 入口除外：它们先 [`GlesContext::make_current`]）。

pub mod context;
pub mod device_services;
pub mod discovery;
pub mod dmabuf_import;
pub mod domain_interop;
pub mod external_sampling;
pub mod fence;
pub mod gl_api;
pub mod gl_types;
pub mod kernels;
pub mod mesh_slot;
pub mod resource_access;
pub mod resource_cache;
pub mod resource_pool;
pub mod transfer;

pub use context::{ContextState, DeviceInfo, GlesContext, GlesContextHandle};
pub use device_services::{GlesAllocator, GlesDeviceServices, GlesExecutor};
pub use discovery::{DeviceProbe, probe_device};
pub use dmabuf_import::{
    DmaBufImportCache, DmaBufImportSupport, ImportOptions, ImportedTexture,
    query_dma_buf_import_support,
};
pub use domain_interop::GlesDomainInterop;
pub use external_sampling::{
    MASTER_SAMPLER_NAME, SLAVE_SAMPLER_NAME, bind_external_sampling, external_sampling_source,
    external_sampling_supported,
};
pub use fence::{fence_supported, publish_fence};
pub use gl_api::{CurrentBinding, GlApi, GlPlainData, ProcAddress, check_gl_error};
pub use mesh_slot::{GlesMeshSlot, MeshTopology};
pub use resource_access::GlesResourceAccess;
pub use resource_cache::{GlesResourceCache, TextureDescriptor, TextureLease};
pub use resource_pool::{GLES_DOMAIN, GlesResourcePool};
pub use transfer::{read_back_bgra8, read_back_rgba16_float, upload_bgra8, upload_rgba16_float};
