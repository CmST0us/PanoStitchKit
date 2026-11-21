// SPDX-License-Identifier: LicenseRef-Proprietary

//! 机器组合根：探测当前系统硬件并装配可用后端。
//!
//! 将当前机器上**真实存在**的硬件后端（CPU、Metal/GLES、DMA-BUF、RGA、VideoToolbox/MPP）
//! 装配为统一的设备目录（`DeviceCatalog`）、提供者注册表（`ProviderRegistry`）、
//! 跨域协商器（`Negotiator`）与资源服务集（`DeviceServicesSet`）。

use std::sync::Arc;

use pano_contracts::{ResourceAccess, VideoDecoderFactory, VideoEncoderFactory, domains};
use pano_core::{Error, ErrorCode, Result, domain};
use pano_interop_dmabuf::{
    AdoptedDmaBufTable, CompositeImageSource, DmaBufDeviceServices, DmaBufDomainInterop,
    DmaBufResourceAccess, DmaBufResourcePool, HeapKind, ImageSource,
};
use pano_interop_negotiator::Negotiator;
use pano_kit::session::Context;
use pano_platform::{
    BackendDeviceId, DeviceCatalog, DeviceDescriptor, DeviceServicesSet, DomainUploader,
    PhysicalDeviceId, ProviderRegistry,
};
use pano_provider_apple_video::AppleEncoderPolicy;
use pano_provider_gles::{
    GLES_DOMAIN, GlesContext, GlesDeviceServices, GlesDomainInterop, GlesResourceAccess,
    GlesResourcePool,
};
use pano_provider_host::{
    HostDeviceServices, HostDomainInterop, HostResourceAccess, HostResourcePool,
};
#[cfg(target_vendor = "apple")]
use pano_provider_metal::{
    METAL_DOMAIN, MetalContext, MetalDeviceServices, MetalDomainInterop, MetalResourceAccess,
    MetalResourcePool,
    kernels::{
        cylinder::cylinder_shader_source, direct_reframe::direct_reframe_shader_source,
        p010_convert::p010_shader_source, pano_rect::pano_rect_shader_source,
    },
};
#[cfg(not(target_vendor = "apple"))]
use pano_provider_metal::{MetalContext, MetalResourcePool};

#[cfg(target_vendor = "apple")]
use crate::apple_video_bridge::register_apple_metal_video;

/// 主机设备 ID。
pub const HOST_DEVICE: BackendDeviceId = BackendDeviceId::new(1);
/// GPU 设备 ID。
pub const GPU_DEVICE: BackendDeviceId = BackendDeviceId::new(2);
/// DMA-BUF 总线设备 ID。
pub const DMA_BUF_DEVICE: BackendDeviceId = BackendDeviceId::new(3);
/// NVIDIA CUDA 设备 ID。
pub const CUDA_DEVICE: BackendDeviceId = BackendDeviceId::new(4);

/// 单个后端硬件/特性的探测诊断报告项。
#[derive(Clone, Debug)]
pub struct BackendReport {
    /// 稳定标识符，如 `"gpu.metal"`、`"codec.videotoolbox"`。
    pub id: String,
    /// 该后端在当前机器上是否可用。
    pub available: bool,
    /// 可用时为设备名或版本信息；不可用时为具体原因。
    pub detail: String,
}

/// 机器探测与装配选项。
#[derive(Clone, Debug)]
#[allow(clippy::struct_excessive_bools)]
pub struct MachineOptions {
    /// 主机内存池预算（字节，0 表示不限）。
    pub host_budget_bytes: u64,
    /// 设备内存池预算（字节，0 表示不限）。
    pub device_budget_bytes: u64,
    /// 是否允许启用 GPU 加速后端（Metal 或 GLES）。
    pub enable_gpu: bool,
    /// 是否允许启用 Rockchip RGA 2D 加速器。
    pub enable_rga: bool,
    /// 是否允许启用 Linux DMA-BUF 零拷贝共享总线。
    pub enable_dma_buf: bool,
    /// 是否允许启用硬件视频编解码器（VideoToolbox 或 MPP）。
    pub enable_hardware_codec: bool,
    /// 是否允许启用 NVIDIA CUDA/NVDEC/NVENC 后端。
    pub enable_cuda: bool,
    /// Apple `VideoToolbox` 编码策略调优参数。
    pub apple_encoder_policy: AppleEncoderPolicy,
}

impl Default for MachineOptions {
    fn default() -> Self {
        Self {
            host_budget_bytes: 0,
            device_budget_bytes: 0,
            enable_gpu: true,
            enable_rga: true,
            enable_dma_buf: true,
            enable_hardware_codec: true,
            enable_cuda: true,
            apple_encoder_policy: AppleEncoderPolicy::default(),
        }
    }
}

/// GPU 上下文与资源池句柄。
pub struct GpuHandles {
    /// Apple Metal 上下文。
    pub metal: Option<MetalContext>,
    /// Apple Metal 资源池。
    pub metal_pool: Option<Arc<MetalResourcePool>>,
    /// OpenGL ES 上下文。
    pub gles: Option<GlesContext>,
    /// OpenGL ES 资源池。
    pub gles_pool: Option<Arc<GlesResourcePool>>,
    /// 是否正处于 Metal 后端。
    pub using_metal: bool,
    /// 是否正处于 GLES 后端。
    pub using_gles: bool,
}

/// 机器装配实体（组合根）。
pub struct Machine {
    #[cfg(target_os = "linux")]
    pub(crate) shared_gles: Option<pano_recipe_studio1211::gles_compute::SharedGlesContext>,
    options: MachineOptions,
    catalog: DeviceCatalog,
    registry: ProviderRegistry,
    services: DeviceServicesSet,
    negotiator: Negotiator,
    report: Vec<BackendReport>,

    host_pool: Option<Arc<HostResourcePool>>,
    host_access: Option<Arc<dyn ResourceAccess>>,
    gpu_access: Option<Arc<dyn ResourceAccess>>,
    dma_buf_pool: Option<Arc<DmaBufResourcePool>>,
    adoptions: Option<Arc<AdoptedDmaBufTable>>,
    dma_buf_source: Option<Arc<dyn ImageSource>>,
    gpu: Option<BackendDeviceId>,
    dma_buf: Option<BackendDeviceId>,
    gpu_handles: Option<GpuHandles>,
    cuda: Option<BackendDeviceId>,
    cuda_pool: Option<Arc<pano_provider_nvidia::CudaResourcePool>>,
    cuda_context: Option<Arc<pano_provider_nvidia::CudaContext>>,
}

impl Machine {
    /// 探测当前机器并装配硬件环境。
    ///
    /// # Errors
    ///
    /// 当主机域内存分配器初始化失败，或者选项与当前操作系统平台不相符时返回错误。
    #[allow(clippy::if_not_else)]
    pub fn probe(options: MachineOptions) -> Result<Self> {
        let tuned_apple_encoder = options.apple_encoder_policy.real_time
            != AppleEncoderPolicy::default().real_time
            || options.apple_encoder_policy.prioritize_speed_over_quality
            || options.apple_encoder_policy.quality.is_some();
        if tuned_apple_encoder && !options.enable_hardware_codec {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "编码器策略调优需要启用硬件编解码器后端",
            ));
        }

        #[cfg(not(target_vendor = "apple"))]
        if tuned_apple_encoder {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::Unsupported,
                "Apple 编码器策略仅在 Apple 平台支持",
            ));
        }

        let mut catalog = DeviceCatalog::new();
        let mut registry = ProviderRegistry::new();
        let mut services = DeviceServicesSet::new();
        let mut negotiator = Negotiator::new();
        let mut report = Vec::new();

        // 1. 主机域初始化
        let host_pool = HostResourcePool::create();
        let host_access: Arc<dyn ResourceAccess> =
            Arc::new(HostResourceAccess::new(host_pool.clone()));

        let host_desc = DeviceDescriptor {
            physical: PhysicalDeviceId::new(1),
            backend: HOST_DEVICE,
            name: "Host CPU".to_string(),
            domains: vec![domains::HOST],
            ..Default::default()
        };
        catalog.add(host_desc)?;

        services.add(
            HOST_DEVICE,
            Arc::new(HostDeviceServices::new(
                host_pool.clone(),
                options.host_budget_bytes,
            )),
            Some(host_access.clone()),
        )?;
        negotiator.add(Arc::new(HostDomainInterop))?;
        report.push(BackendReport {
            id: "host".to_string(),
            available: true,
            detail: "HostResourcePool".to_string(),
        });

        // 2. GPU 探测
        let mut gpu_handles: Option<GpuHandles> = None;
        let mut gpu_device_id: Option<BackendDeviceId> = None;
        let mut gpu_access: Option<Arc<dyn ResourceAccess>> = None;

        if !options.enable_gpu {
            report.push(BackendReport {
                id: "gpu".to_string(),
                available: false,
                detail: "调用方显式关闭".to_string(),
            });
        } else {
            #[cfg(target_vendor = "apple")]
            {
                let context = MetalContext::new();
                let combined = format!(
                    "{}\n{}\n{}\n{}",
                    pano_rect_shader_source(),
                    cylinder_shader_source(),
                    p010_shader_source(),
                    direct_reframe_shader_source(),
                );
                match context.initialize(&combined, false) {
                    Ok(()) => {
                        let pool = MetalResourcePool::create(&context)?;
                        let dev_name = context.device_name().clone();
                        report.push(BackendReport {
                            id: "gpu.metal".to_string(),
                            available: true,
                            detail: dev_name,
                        });

                        let mtl_access: Arc<dyn ResourceAccess> =
                            Arc::new(MetalResourceAccess::new(pool.clone(), host_access.clone()));
                        gpu_access = Some(mtl_access.clone());

                        let gpu_desc = DeviceDescriptor {
                            physical: PhysicalDeviceId::new(2),
                            backend: GPU_DEVICE,
                            name: "Metal".to_string(),
                            domains: vec![METAL_DOMAIN],
                            ..Default::default()
                        };
                        catalog.add(gpu_desc)?;

                        services.add(
                            GPU_DEVICE,
                            Arc::new(MetalDeviceServices::new(
                                pool.clone(),
                                options.device_budget_bytes,
                            )),
                            Some(mtl_access),
                        )?;
                        negotiator.add(Arc::new(MetalDomainInterop))?;
                        gpu_device_id = Some(GPU_DEVICE);

                        gpu_handles = Some(GpuHandles {
                            metal: Some(context),
                            metal_pool: Some(pool),
                            gles: None,
                            gles_pool: None,
                            using_metal: true,
                            using_gles: false,
                        });
                    }
                    Err(err) => {
                        report.push(BackendReport {
                            id: "gpu.metal".to_string(),
                            available: false,
                            detail: err.message().to_string(),
                        });
                    }
                }
            }

            #[cfg(not(target_vendor = "apple"))]
            {
                // Linux / GLES 探测
                let mut gles_context = GlesContext::new();
                match gles_context.initialize() {
                    Ok(()) => {
                        let pool = GlesResourcePool::create(gles_context.loaded_api()?)?;
                        let detail = gles_context.device_info().renderer.clone();
                        report.push(BackendReport {
                            id: "gpu.gles".to_string(),
                            available: true,
                            detail,
                        });

                        let gpu_desc = DeviceDescriptor {
                            physical: PhysicalDeviceId::new(2),
                            backend: GPU_DEVICE,
                            name: "OpenGL ES".to_string(),
                            domains: vec![GLES_DOMAIN],
                            ..Default::default()
                        };
                        catalog.add(gpu_desc)?;

                        let gles_access: Arc<dyn ResourceAccess> =
                            Arc::new(GlesResourceAccess::new(pool.clone(), host_access.clone()));
                        gpu_access = Some(gles_access.clone());
                        services.add(
                            GPU_DEVICE,
                            Arc::new(GlesDeviceServices::new(
                                gles_context.loaded_api()?,
                                pool.clone(),
                                options.device_budget_bytes,
                            )),
                            Some(gles_access),
                        )?;
                        negotiator.add(Arc::new(GlesDomainInterop::new(&gles_context)))?;
                        gpu_device_id = Some(GPU_DEVICE);

                        gpu_handles = Some(GpuHandles {
                            metal: None,
                            metal_pool: None,
                            gles: Some(gles_context),
                            gles_pool: Some(pool),
                            using_metal: false,
                            using_gles: true,
                        });
                    }
                    Err(err) => {
                        report.push(BackendReport {
                            id: "gpu.gles".to_string(),
                            available: false,
                            detail: err.message().to_string(),
                        });
                    }
                }
            }
        }

        // 3. DMA-BUF 总线探测
        #[cfg_attr(not(target_os = "linux"), allow(unused_mut))]
        let mut dma_buf_pool: Option<Arc<DmaBufResourcePool>> = None;
        #[cfg_attr(not(target_os = "linux"), allow(unused_mut))]
        let mut adoptions: Option<Arc<AdoptedDmaBufTable>> = None;
        #[cfg_attr(not(target_os = "linux"), allow(unused_mut))]
        let mut dma_buf_source: Option<Arc<dyn ImageSource>> = None;
        #[cfg_attr(not(target_os = "linux"), allow(unused_mut))]
        let mut dma_buf_device_id: Option<BackendDeviceId> = None;

        if !options.enable_dma_buf {
            report.push(BackendReport {
                id: "dmabuf".to_string(),
                available: false,
                detail: "调用方显式关闭".to_string(),
            });
        } else {
            #[cfg(target_os = "linux")]
            {
                // 桌面 Linux（如 NVIDIA）没有 /dev/dma_heap：如实报告不可用，而不是
                // 让一次分配在第一帧才失败。
                match DmaBufResourcePool::create(HeapKind::SystemUncached) {
                    Ok(pool) => {
                        let table = AdoptedDmaBufTable::create();
                        let source: Arc<dyn ImageSource> =
                            Arc::new(CompositeImageSource::new(vec![
                                pool.clone() as Arc<dyn ImageSource>,
                                table.clone() as Arc<dyn ImageSource>,
                            ]));

                        let bus_desc = DeviceDescriptor {
                            physical: PhysicalDeviceId::new(3),
                            backend: DMA_BUF_DEVICE,
                            name: "DMA-BUF".to_string(),
                            domains: vec![pano_interop_dmabuf::DMABUF_DOMAIN],
                            ..Default::default()
                        };
                        catalog.add(bus_desc)?;

                        services.add(
                            DMA_BUF_DEVICE,
                            Arc::new(DmaBufDeviceServices::new(pool.clone())),
                            Some(Arc::new(DmaBufResourceAccess::new(
                                pool.clone(),
                                host_access.clone(),
                            ))),
                        )?;
                        negotiator.add(Arc::new(DmaBufDomainInterop))?;

                        dma_buf_pool = Some(pool);
                        adoptions = Some(table);
                        dma_buf_source = Some(source);
                        dma_buf_device_id = Some(DMA_BUF_DEVICE);
                        report.push(BackendReport {
                            id: "dmabuf".to_string(),
                            available: true,
                            detail: "系统堆".to_string(),
                        });
                    }
                    Err(err) => {
                        report.push(BackendReport {
                            id: "dmabuf".to_string(),
                            available: false,
                            detail: err.message().to_string(),
                        });
                    }
                }
            }

            #[cfg(not(target_os = "linux"))]
            {
                report.push(BackendReport {
                    id: "dmabuf".to_string(),
                    available: false,
                    detail: "非 Linux 平台不提供 DMA-BUF".to_string(),
                });
            }
        }

        // 4. RGA 探测
        if !options.enable_rga {
            report.push(BackendReport {
                id: "rga".to_string(),
                available: false,
                detail: "调用方显式关闭".to_string(),
            });
        } else if dma_buf_pool.is_none() {
            report.push(BackendReport {
                id: "rga".to_string(),
                available: false,
                detail: "没有 DMA-BUF，RGA 无从取用".to_string(),
            });
        } else {
            report.push(BackendReport {
                id: "rga".to_string(),
                available: false,
                detail: "当前平台不具备硬件 RGA 设备".to_string(),
            });
        }

        // 5. 编解码器探测与登记
        if !options.enable_hardware_codec {
            report.push(BackendReport {
                id: "codec".to_string(),
                available: false,
                detail: "调用方显式关闭".to_string(),
            });
        } else {
            #[cfg(target_vendor = "apple")]
            {
                let decoder = Arc::new(pano_provider_apple_video::AppleVideoDecoderFactory::new(
                    host_pool.clone(),
                ));
                let encoder = Arc::new(pano_provider_apple_video::AppleVideoEncoderFactory::new(
                    host_access.clone(),
                    domains::HOST,
                    options.apple_encoder_policy,
                ));
                registry.add::<dyn VideoDecoderFactory>(
                    "apple.videotoolbox.decode",
                    HOST_DEVICE,
                    decoder,
                )?;
                registry.add::<dyn VideoEncoderFactory>(
                    "apple.videotoolbox.encode",
                    HOST_DEVICE,
                    encoder,
                )?;
                report.push(BackendReport {
                    id: "codec.videotoolbox".to_string(),
                    available: true,
                    detail: "VideoToolbox".to_string(),
                });

                if let Some(gpu) = &gpu_handles {
                    if gpu.using_metal {
                        if let (Some(ctx), Some(pool)) = (&gpu.metal, &gpu.metal_pool) {
                            let reg_res = register_apple_metal_video(
                                ctx,
                                pool,
                                &mut registry,
                                GPU_DEVICE,
                                options.apple_encoder_policy,
                            );
                            let avail = reg_res.is_ok();
                            let detail = match reg_res {
                                Ok(()) => "CVPixelBuffer shared Metal planes".to_string(),
                                Err(e) => e.message().to_string(),
                            };
                            report.push(BackendReport {
                                id: "codec.videotoolbox.metal".to_string(),
                                available: avail,
                                detail,
                            });
                        }
                    }
                }
            }

            #[cfg(not(target_vendor = "apple"))]
            {
                report.push(BackendReport {
                    id: "codec.mpp".to_string(),
                    available: false,
                    detail: "当前平台没有 MPP".to_string(),
                });
            }
        }

        // 6. NVIDIA CUDA / NVDEC / NVENC 探测与登记。
        //
        // 与编解码器开关分开：CUDA 资源域是独立的设备，NVDEC/NVENC 只是它的两个编解码
        // 能力。库全部运行时加载，没有驱动的机器在这里如实报告不可用。
        let mut cuda_device_id: Option<BackendDeviceId> = None;
        let mut codec_pool = None;
        let mut cuda_context: Option<Arc<pano_provider_nvidia::CudaContext>> = None;
        if !options.enable_cuda {
            report.push(BackendReport {
                id: "gpu.cuda".to_string(),
                available: false,
                detail: "调用方显式关闭".to_string(),
            });
        } else {
            match pano_provider_nvidia::CudaContext::initialize(0) {
                Ok(context) => {
                    let context = Arc::new(context);
                    let info = context.info().clone();
                    report.push(BackendReport {
                        id: "gpu.cuda".to_string(),
                        available: true,
                        detail: format!(
                            "{}（驱动 {}，SM {}{}）",
                            info.name, info.driver_version, info.compute_major, info.compute_minor
                        ),
                    });
                    let cuda_desc = DeviceDescriptor {
                        physical: PhysicalDeviceId::new(4),
                        backend: CUDA_DEVICE,
                        name: "NVIDIA CUDA".to_string(),
                        // 主机域在前：NVDEC 的解码输出与 NVENC 的编码输入都落在主机
                        // P010/NV12 上（与 VideoToolbox 同一形态），计划编译按设备的
                        // 第一个域给编解码 stage 定域。CUDA 域同时声明，供显式传输与
                        // 将来的 CUDA kernel 使用。
                        domains: vec![domains::HOST, pano_provider_nvidia::CUDA_DOMAIN],
                        ..Default::default()
                    };
                    catalog.add(cuda_desc)?;
                    let cuda_pool = pano_provider_nvidia::CudaResourcePool::create(context.clone());
                    codec_pool = Some(cuda_pool.clone());
                    let cuda_access: Arc<dyn ResourceAccess> =
                        Arc::new(pano_provider_nvidia::CudaResourceAccess::new(
                            cuda_pool.clone(),
                            host_pool.clone(),
                            Arc::new(HostResourceAccess::new(host_pool.clone())),
                        ));
                    services.add(
                        CUDA_DEVICE,
                        Arc::new(pano_provider_nvidia::CudaDeviceServices::new(
                            cuda_pool,
                            options.device_budget_bytes,
                        )),
                        Some(cuda_access),
                    )?;
                    negotiator.add(Arc::new(pano_provider_nvidia::CudaDomainInterop))?;
                    cuda_device_id = Some(CUDA_DEVICE);

                    if options.enable_hardware_codec {
                        let decoder = Arc::new(
                            pano_provider_nvidia::NvidiaVideoDecoderFactory::new(
                                Some(context.clone()),
                                Some(host_pool.clone()),
                            )
                            .with_device_pool(codec_pool.clone()),
                        );
                        let encoder = Arc::new(
                            pano_provider_nvidia::NvidiaVideoEncoderFactory::new(
                                Some(context.clone()),
                                Some(host_access.clone()),
                            )
                            .with_pool(codec_pool.clone()),
                        );
                        registry.add::<dyn VideoDecoderFactory>(
                            "nvidia.nvdec.decode",
                            CUDA_DEVICE,
                            decoder,
                        )?;
                        registry.add::<dyn VideoEncoderFactory>(
                            "nvidia.nvenc.encode",
                            CUDA_DEVICE,
                            encoder,
                        )?;
                        let dec_available = pano_provider_nvidia::nvdec_available();
                        report.push(BackendReport {
                            id: "codec.nvdec".to_string(),
                            available: dec_available,
                            detail: if dec_available {
                                "NVDEC HEVC Main10/Main".to_string()
                            } else {
                                context
                                    .api()
                                    .cuvid_error
                                    .clone()
                                    .unwrap_or_else(|| "HEVC 解码能力查询失败".to_string())
                            },
                        });
                        let enc_available = pano_provider_nvidia::nvenc_available();
                        let main10 =
                            enc_available && pano_provider_nvidia::nvenc_main10_available();
                        report.push(BackendReport {
                            id: "codec.nvenc".to_string(),
                            available: enc_available,
                            detail: if enc_available {
                                format!(
                                    "NVENC HEVC Main{}",
                                    if main10 { "10/Main" } else { "（仅 8 bit）" }
                                )
                            } else {
                                context
                                    .api()
                                    .nvenc_error
                                    .clone()
                                    .unwrap_or_else(|| "编码会话打开失败".to_string())
                            },
                        });
                    } else {
                        report.push(BackendReport {
                            id: "codec.nvdec".to_string(),
                            available: false,
                            detail: "调用方显式关闭硬件编解码".to_string(),
                        });
                        report.push(BackendReport {
                            id: "codec.nvenc".to_string(),
                            available: false,
                            detail: "调用方显式关闭硬件编解码".to_string(),
                        });
                    }
                    cuda_context = Some(context);
                }
                Err(err) => {
                    report.push(BackendReport {
                        id: "gpu.cuda".to_string(),
                        available: false,
                        detail: err.message().to_string(),
                    });
                }
            }
        }

        Ok(Self {
            options,
            catalog,
            registry,
            services,
            negotiator,
            report,
            host_pool: Some(host_pool),
            host_access: Some(host_access),
            gpu_access,
            dma_buf_pool,
            adoptions,
            dma_buf_source,
            gpu: gpu_device_id,
            dma_buf: dma_buf_device_id,
            #[cfg(target_os = "linux")]
            shared_gles: None,
            gpu_handles,
            cuda: cuda_device_id,
            cuda_pool: codec_pool,
            cuda_context,
        })
    }

    /// 获取设备目录。
    #[must_use]
    pub fn catalog(&self) -> &DeviceCatalog {
        &self.catalog
    }

    /// 获取可变提供者注册表，供配方层注册其专属 provider。
    pub fn registry(&mut self) -> &mut ProviderRegistry {
        &mut self.registry
    }

    /// 获取只读提供者注册表。
    #[must_use]
    pub fn registry_ref(&self) -> &ProviderRegistry {
        &self.registry
    }

    /// 获取设备服务集合。
    #[must_use]
    pub fn services(&self) -> &DeviceServicesSet {
        &self.services
    }

    /// 获取跨域协商器。
    pub fn interop(&mut self) -> &mut Negotiator {
        &mut self.negotiator
    }

    /// 获取后端探测诊断报告项列表。
    #[must_use]
    pub fn report(&self) -> &[BackendReport] {
        &self.report
    }

    /// 获取主机设备 ID。
    #[must_use]
    pub fn host_device(&self) -> BackendDeviceId {
        HOST_DEVICE
    }

    /// 获取 GPU 设备 ID（若可用）。
    #[must_use]
    pub fn gpu_device(&self) -> Option<BackendDeviceId> {
        self.gpu
    }

    /// 获取 DMA-BUF 设备 ID（若可用）。
    #[must_use]
    pub fn dma_buf_device(&self) -> Option<BackendDeviceId> {
        self.dma_buf
    }

    /// 获取 NVIDIA CUDA 设备 ID（若可用）。
    #[must_use]
    pub fn cuda_device(&self) -> Option<BackendDeviceId> {
        self.cuda
    }

    /// 获取 CUDA 上下文（若可用）。
    #[must_use]
    pub fn cuda_context(&self) -> Option<&Arc<pano_provider_nvidia::CudaContext>> {
        self.cuda_context.as_ref()
    }

    /// CUDA 图像租约池。
    pub fn cuda_pool(&self) -> Option<&Arc<pano_provider_nvidia::CudaResourcePool>> {
        self.cuda_pool.as_ref()
    }

    /// 获取主机资源访问接口。
    #[must_use]
    pub fn host_access(&self) -> Option<&Arc<dyn ResourceAccess>> {
        self.host_access.as_ref()
    }

    /// 获取 DMA-BUF 资源池（若可用）。
    #[must_use]
    pub fn dma_buf_pool(&self) -> Option<&Arc<DmaBufResourcePool>> {
        self.dma_buf_pool.as_ref()
    }

    /// 获取 DMA-BUF 图像源接口（若可用）。
    #[must_use]
    pub fn dma_buf_source(&self) -> Option<&Arc<dyn ImageSource>> {
        self.dma_buf_source.as_ref()
    }

    /// 获取构造配置选项。
    #[must_use]
    pub fn options(&self) -> &MachineOptions {
        &self.options
    }

    /// 获取主机内存池。
    #[must_use]
    pub fn host_pool(&self) -> Option<&Arc<HostResourcePool>> {
        self.host_pool.as_ref()
    }

    /// 获取 GPU 资源访问接口。
    #[must_use]
    pub fn gpu_access(&self) -> Option<&Arc<dyn ResourceAccess>> {
        self.gpu_access.as_ref()
    }

    /// 获取 DMA-BUF 采纳表。
    #[must_use]
    pub fn adoptions(&self) -> Option<&Arc<AdoptedDmaBufTable>> {
        self.adoptions.as_ref()
    }

    /// 获取 GPU 上下文与句柄的可变引用。
    pub fn gpu(&mut self) -> Option<&mut GpuHandles> {
        self.gpu_handles.as_mut()
    }

    /// 获取 GPU 上下文与句柄的只读引用。
    #[must_use]
    pub fn gpu_ref(&self) -> Option<&GpuHandles> {
        self.gpu_handles.as_ref()
    }

    /// 取走 GLES 上下文，交给配方层的共享上下文持有。
    ///
    /// 配方的 GLES kernel 与统计口共享**同一个** [`GlesContext`]（编译 program 需要
    /// `&mut`，所以它们共同持有一个互斥量）。机器不能同时留着所有权：两份上下文各自
    /// make-current 会互相顶掉对方的绑定。取走后 [`GpuHandles::gles`] 为空，而
    /// [`GpuHandles::using_gles`] 与 [`GpuHandles::gles_pool`] 不变——设备目录、资源池与
    /// 域适配器持有的是上下文的共享句柄，不受这次移动影响。
    ///
    /// 只在装配期调用一次；第二次返回 `None`。
    pub fn take_gles_context(&mut self) -> Option<GlesContext> {
        self.gpu_handles.as_mut()?.gles.take()
    }

    /// 基于当前探测状态构造会话上下文 `Context`。
    #[must_use]
    pub fn make_context(&self) -> Context<'_> {
        Context::new(
            &self.catalog,
            &self.registry,
            &self.negotiator,
            self.services.clone(),
        )
    }

    /// 构造面向指定目标设备的跨域上传器。
    ///
    /// # Errors
    ///
    /// 当主机到目标设备不存在可达的传输通路或服务未就绪时返回错误。
    pub fn uploader_for(&self, device: BackendDeviceId) -> Result<DomainUploader> {
        DomainUploader::create(&self.services, HOST_DEVICE, device)
    }

    /// 生成机器后端探测状态的人类可读描述字符串。
    #[must_use]
    pub fn describe(&self) -> String {
        let mut out = String::new();
        for entry in &self.report {
            out.push_str(&entry.id);
            out.push('=');
            out.push_str(if entry.available { "yes" } else { "no" });
            if !entry.detail.is_empty() {
                out.push_str(" (");
                out.push_str(&entry.detail);
                out.push(')');
            }
            out.push('\n');
        }
        out
    }

    /// 向机器报告中追加一条记录。
    pub fn note_backend(
        &mut self,
        id: impl Into<String>,
        available: bool,
        detail: impl Into<String>,
    ) {
        self.report.push(BackendReport {
            id: id.into(),
            available,
            detail: detail.into(),
        });
    }
}
