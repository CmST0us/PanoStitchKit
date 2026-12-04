// SPDX-License-Identifier: LicenseRef-Proprietary

//! studio（OQ101）配方装配根。
//!
//! 将 DJI Studio 的 OQ101 配方提供者（主机/GPU Kernel、模型推理、光度补偿等）
//! 登记到已经探测就绪的 [`Machine`] 实例上。

use std::sync::Arc;

use pano_contracts::{ComputeProviding, InferenceProviding, domains};
use pano_core::{Error, ErrorCode, Result, domain};
use pano_recipe_studio::{
    compensate_pair::StudioPairCompensation, host_compute::StudioHostCompute,
    host_inference::StudioHostInference,
};

use crate::machine::Machine;

/// 主机端计算 Kernel 提供者注册名。
pub const K_STUDIO_HOST_KERNELS: &str = "studio.host.kernels";
/// 主机端 AI 计算提供者注册名（每会话一个）。
pub const K_STUDIO_HOST_AI: &str = "studio.host.ai";
/// 主机端 AI 模型推理提供者注册名。
pub const K_STUDIO_HOST_MODEL: &str = "studio.host.model";
/// GPU 计算 Kernel 提供者注册名。
pub const K_STUDIO_GPU_KERNELS: &str = "studio.gpu.kernels";
/// Rockchip NPU 模型推理提供者注册名。
pub const K_STUDIO_NPU_MODEL: &str = "studio.npu.model";
/// Apple Core ML 模型推理提供者注册名。
pub const K_STUDIO_CORE_ML_MODEL: &str = "studio.coreml.model";
/// GLES 模型推理提供者注册名（每会话一个）。
pub const K_STUDIO_GPU_MODEL: &str = "studio.gpu.model";
/// 逐路光度补偿提供者注册名（每会话一个）。
pub const K_STUDIO_PAIR_COMPENSATION: &str = "studio.host.compensate_pair";
/// Metal 常驻大图 AI 计算提供者注册名。
pub const K_STUDIO_METAL_AI: &str = "studio.metal.ai";

/// Linux 上取一份共享的 GLES 上下文与它对应的资源池。
///
/// 配方的 GLES kernel 与补偿统计口共享**同一个**上下文（理由见
/// [`pano_recipe_studio::gles_compute::SharedGlesContext`]）。上下文的所有权从机器
/// 移到这个互斥量里，资源池仍然由机器持有——它拿的是入口表，不是上下文本身。
///
/// 软件光栅化（llvmpipe 等）在这里如实拒绝：它能跑出正确结果，但比 host provider 还慢，
/// 把它当加速后端注册会让"上了 GPU"这句话变成假的。
#[cfg(target_os = "linux")]
fn shared_gles(
    machine: &mut Machine,
) -> Option<(
    pano_recipe_studio::gles_compute::SharedGlesContext,
    Arc<pano_provider_gles::GlesResourcePool>,
)> {
    let gpu = machine.gpu_ref()?;
    // 软件后端排空队列时仍要使用已注册的上下文。
    if gpu.gles.as_ref()?.device_info().software_rasterizer {
        return None;
    }
    let pool = gpu.gles_pool.clone()?;
    let context = machine.take_gles_context()?;
    let shared = Arc::new(std::sync::Mutex::new(context));
    machine.shared_gles = Some(shared.clone());
    Some((shared, pool))
}

/// 检查给定产品 Schema 下的双眼几何角色是否互换。
///
/// 在 DJI 体系中，仅 `"oq102"`（Osmo 360 II）的几何角色是互换的（第一路为 slave，第二路为 master）。
#[must_use]
pub fn studio_eye_roles_swapped(product_schema: &str) -> bool {
    product_schema == "oq102"
}

/// OQ101 配方算法素材与运行期选项配置。
#[derive(Clone, Debug)]
#[allow(clippy::struct_excessive_bools)]
pub struct StudioAssets {
    /// 提取的 Studio 资源根目录路径。
    pub resource_root: String,
    /// Rockchip NPU 模型路径（`.rknn`）。
    pub rknn_model: String,
    /// Apple Core ML 编译后模型目录（`.mlmodelc`）。
    pub coreml_model_directory: String,
    /// 是否启用显式 AI-Flow 模式（false 则走传统 `PISFlowAB`）。
    pub enable_ai_flow: bool,
    /// 鱼眼传感器尺寸（如 3840）。
    pub fisheye_size: u32,
    /// 是否在 GPU 上执行光度补偿。
    pub gpu_compensation: bool,
    /// 是否在 GPU 上处理普通大图。
    pub gpu_ordinary_images: bool,
    /// 是否批处理 Metal 命令。
    pub batch_metal_commands: bool,
    /// 是否使普通图常驻 Metal 显存。
    pub resident_ordinary_images: bool,
    /// 在主机 P010 输入与 GLES 输出间直接转换（要求图指定主机输入设备）。
    pub gpu_p010_input: bool,
    /// 是否在 GPU 上计算补偿统计量。
    pub gpu_compensation_statistics: bool,
}

impl Default for StudioAssets {
    fn default() -> Self {
        Self {
            resource_root: String::new(),
            rknn_model: String::new(),
            coreml_model_directory: String::new(),
            enable_ai_flow: true,
            fisheye_size: 0,
            gpu_compensation: true,
            gpu_ordinary_images: true,
            batch_metal_commands: true,
            resident_ordinary_images: false,
            gpu_p010_input: false,
            gpu_compensation_statistics: true,
        }
    }
}

/// 向机器中登记 studio 配方的全部可用提供者。
///
/// # Errors
///
/// 当主机资源访问器不可用、提供者注册冲突或关键后端加载失败时返回错误。
pub fn register_studio(machine: &mut Machine, assets: &StudioAssets) -> Result<()> {
    register_studio_with_seam_size(machine, assets, None)
}

/// Register the Studio providers for a clip with a known seam size. On Apple this
/// allows the projection, AI stages and cylinder to share the same Metal allocations.
///
/// # Errors
/// Propagates resource-access and provider registration failures.
pub fn register_studio_with_seam_size(
    machine: &mut Machine,
    assets: &StudioAssets,
    seam_size: Option<(usize, usize)>,
) -> Result<()> {
    let host_access = machine.host_access().cloned().ok_or_else(|| {
        Error::new(
            domain::PLATFORM,
            ErrorCode::NotReady,
            "这台机器还没有主机访问器",
        )
    })?;

    let host_device = machine.host_device();

    // GLES 上下文要在第 2/3 节之前就取出来：AI 计算与逐路补偿都要注入**同一个**统计口，
    // 而那个口与 GPU kernel 共享上下文。等到第 4 节再取就晚了——那两个 provider 已经造好。
    #[cfg(target_os = "linux")]
    let gles = if assets.gpu_ordinary_images {
        shared_gles(machine)
    } else {
        None
    };

    #[cfg(target_os = "linux")]
    if let (Some((context, textures)), Some(pool), Some(device)) =
        (&gles, machine.cuda_pool().cloned(), machine.cuda_device())
    {
        match crate::p010_output::P010Output::create(
            context.clone(),
            textures.clone(),
            pool.clone(),
        ) {
            Ok(provider) => {
                machine.registry().add::<dyn ComputeProviding>(
                    crate::p010_output::KERNEL,
                    device,
                    Arc::new(provider),
                )?;
                machine.note_backend(crate::p010_output::KERNEL, true, "GLES → CUDA P010");
                if let Some(gpu) = machine.gpu_device() {
                    match crate::p010_input::P010Input::create(
                        context.clone(),
                        textures.clone(),
                        pool,
                    ) {
                        Ok(provider) => machine.registry().add::<dyn ComputeProviding>(
                            crate::p010_input::KERNEL,
                            gpu,
                            Arc::new(provider),
                        )?,
                        Err(error) => machine.note_backend(
                            crate::p010_input::KERNEL,
                            false,
                            &error.to_string(),
                        ),
                    }
                }
            }
            Err(error) => {
                machine.note_backend(crate::p010_output::KERNEL, false, &error.to_string())
            }
        }
    }
    #[cfg(target_os = "linux")]
    if !assets.enable_ai_flow
        && let (Some((ctx, pool)), Some(cuda), Some(device)) =
            (&gles, machine.cuda_pool(), machine.gpu_device())
    {
        use pano_recipe_traditional::gles_blend::native::{KERNEL, TextureFlow};
        let (ctx, pool, cuda) = (ctx.clone(), pool.clone(), cuda.context().clone());
        let factory = move || {
            TextureFlow::create(ctx.clone(), pool.clone(), cuda.clone())
                .ok()
                .map(|p| Arc::new(p) as Arc<dyn ComputeProviding>)
        };
        if factory().is_some() {
            machine
                .registry()
                .add_per_session(KERNEL, device, factory)?;
        }
    }
    // 1. 登记基础主机 Kernel 计算提供者
    machine.registry().add::<dyn ComputeProviding>(
        K_STUDIO_HOST_KERNELS,
        host_device,
        Arc::new(StudioHostCompute::new(
            host_access.clone(),
            domains::HOST,
        )),
    )?;

    #[cfg(target_vendor = "apple")]
    let ai_metal = seam_size
        .filter(|_| {
            cfg!(target_arch = "aarch64")
                && assets.enable_ai_flow
                && assets.resident_ordinary_images
                && assets.gpu_ordinary_images
        })
        .and_then(|(width, height)| {
            use pano_recipe_studio::ai_flow::{AI_FLOW_INPUT_HEIGHT, AI_FLOW_INPUT_WIDTH};

            let gpu = machine.gpu_ref().filter(|gpu| gpu.using_metal)?;
            let pool = gpu.metal_pool.as_ref()?;
            let device = machine.gpu_device()?;
            let access = machine.gpu_access()?.clone();
            pool.set_linear_image_limit(AI_FLOW_INPUT_WIDTH, AI_FLOW_INPUT_HEIGHT);
            pool.set_linear_bgra_image_limit(width, height);
            Some((device, access, pano_provider_metal::METAL_DOMAIN))
        });
    #[cfg(not(target_vendor = "apple"))]
    let _ = seam_size;
    // 2. 登记 AI Flow 提供者
    if assets.enable_ai_flow {
        // 统计前置口：GLES 那份的 σ=1.5 模糊是**平台事实**（GLSL 显式 5×5 核），与 host
        // 逐位对齐 MPS 的那份不是同一个滤波器。这台机器用 GLES 出图，就要用 GLES 那份。
        #[cfg(target_os = "linux")]
        let ai_statistics = match (&gles, assets.gpu_compensation_statistics) {
            (Some((context, _)), true) => {
                pano_recipe_studio::gles_compensation_statistics::create_gles_compensation_statistics(
                    Arc::clone(context),
                )
                .ok()
            }
            _ => None,
        };
        #[cfg(not(any(target_os = "linux", target_vendor = "apple")))]
        let ai_statistics: Option<
            pano_recipe_studio::ai_compensation::SharedAiCompensationStatistics,
        > = None;

        #[cfg(target_os = "linux")]
        let compose_context = gles
            .as_ref()
            .filter(|_| ai_statistics.is_some())
            .map(|(ctx, _)| ctx.clone());
        #[cfg(target_os = "linux")]
        if let (Some(stats), Some((context, pool)), Some(gpu)) =
            (&ai_statistics, &gles, machine.gpu_device())
        {
            use pano_recipe_studio::ai_compute::{
                AI_TEXTURE_COMPOSE_KERNEL, StudioAiCompute,
            };
            let (context, pool, stats, access) = (
                context.clone(),
                pool.clone(),
                stats.clone(),
                host_access.clone(),
            );
            let factory = move || {
                StudioAiCompute::new(
                    access.clone(),
                    domains::HOST,
                    false,
                    Some(stats.clone()),
                    None,
                )
                .with_texture_composition(&context, pool.clone())
                .ok()
                .map(|p| Arc::new(p) as Arc<dyn ComputeProviding>)
            };
            if factory().is_some() {
                machine
                    .registry()
                    .add_per_session(AI_TEXTURE_COMPOSE_KERNEL, gpu, factory)?;
            }
        }
        #[cfg(target_vendor = "apple")]
        let use_metal_preprocessing = assets.gpu_ordinary_images
            && machine.gpu_ref().is_some_and(|gpu| gpu.metal.is_some());
        #[cfg(target_vendor = "apple")]
        let use_metal_compensation = assets.gpu_compensation
            && (use_metal_preprocessing || assets.gpu_compensation_statistics)
            && machine.gpu_ref().is_some_and(|gpu| gpu.using_metal);
        #[cfg(target_vendor = "apple")]
        let gpu_statistics = assets.gpu_compensation_statistics;
        let host = (K_STUDIO_HOST_AI, host_device, host_access.clone(), domains::HOST);
        #[cfg(target_vendor = "apple")]
        let providers = std::iter::once(host).chain(
            ai_metal.clone().map(|(device, access, domain)| {
                (K_STUDIO_METAL_AI, device, access, domain)
            }),
        );
        #[cfg(not(target_vendor = "apple"))]
        let providers = std::iter::once(host);
        for (name, device, acc_ai, domain) in providers {
            #[cfg(target_os = "linux")]
            let (ai_statistics, compose_context) = (ai_statistics.clone(), compose_context.clone());
            #[cfg(not(any(target_os = "linux", target_vendor = "apple")))]
            let ai_statistics = ai_statistics.clone();
            machine.registry().add_per_session(name, device, move || {
                #[cfg(target_vendor = "apple")]
                let (images, ai_statistics) = {
                    use pano_recipe_studio::metal_compensation::MetalCompensation;
                    use pano_recipe_traditional::metal_blend::make_metal_ai_preprocessing_with_compensation;
                    // 同一光流会话的统计与融合同用一个 Metal 上下文和缓冲缓存。
                    let metal = use_metal_compensation
                        .then(|| MetalCompensation::create(false, gpu_statistics))
                        .and_then(Result::ok);
                    let statistics = metal
                        .as_ref()
                        .filter(|_| gpu_statistics)
                        .map(MetalCompensation::shared_statistics);
                    let images = use_metal_preprocessing
                        .then(|| make_metal_ai_preprocessing_with_compensation(metal))
                        .and_then(Result::ok);
                    (images, statistics)
                };
                #[cfg(not(target_vendor = "apple"))]
                let images = None;
                #[cfg_attr(not(target_os = "linux"), allow(unused_mut))]
                let mut provider = pano_recipe_studio::ai_compute::StudioAiCompute::new(
                    acc_ai.clone(),
                    domain,
                    false,
                    ai_statistics.clone(),
                    images,
                );
                #[cfg(target_os = "linux")]
                if let Some(context) = &compose_context {
                    provider.enable_gles_composition(context);
                }
                Some(Arc::new(provider) as Arc<dyn ComputeProviding>)
            })?;
        }

        machine.registry().add::<dyn InferenceProviding>(
            K_STUDIO_HOST_MODEL,
            host_device,
            Arc::new(StudioHostInference::new(
                host_access.clone(),
                domains::HOST,
            )),
        )?;
    }

    // 3. 登记逐路光度补偿提供者（每会话一个）
    // 逐像素校正可上 GPU：MetalCompensation 的 correct 核与 host 校正是同一 DJI fragment
    // shader 的逐字移植（设计逐位一致）。统计/求解仍留 host（逐位对齐 MPS），只改变校正的
    // 执行设备、直接写已映射输出平面，不新增产品阶段。gpu_compensation 此前是死标志。
    #[cfg_attr(not(target_vendor = "apple"), allow(unused_mut))]
    let mut correction_into: Option<
        pano_recipe_studio::compensate_pair::PairCorrectionInto,
    > = None;
    let mut gpu_statistics: Option<
        pano_recipe_studio::ai_compensation::SharedAiCompensationStatistics,
    > = None;
    #[cfg(target_vendor = "apple")]
    let mut metal_compensation_handle: Option<
        pano_recipe_studio::metal_compensation::MetalCompensation,
    > = None;
    #[cfg_attr(not(target_vendor = "apple"), allow(unused_mut))]
    let mut comp_device = host_device;
    #[cfg_attr(not(target_vendor = "apple"), allow(unused_mut))]
    let mut comp_access = host_access.clone();
    #[cfg_attr(not(target_vendor = "apple"), allow(unused_mut))]
    let mut comp_domain = domains::HOST;
    #[cfg(target_vendor = "apple")]
    if assets.gpu_compensation {
        let apple_gpu = machine.gpu_device().zip(machine.gpu_access().cloned()).zip(
            machine
                .gpu_ref()
                .filter(|gpu| gpu.using_metal)
                .and_then(|gpu| gpu.metal_pool.clone()),
        );
        if let Some(((gpu_dev, gpu_acc), pool)) = apple_gpu {
            // gpu_statistics=true：裁剪+缩放+模糊+直方图+边缘统计走 Metal（与 host 同为
            // C++ 逐字移植，fp contract off），求解器与跨帧历史仍留 host。同一句柄克隆
            // 既作统计前置口又作校正口，共享 GPU 状态。
            // 同时开启 shared MTLBuffer 线性 BGRA8 纹理支持，将补偿阶段直接放在 METAL_DOMAIN，
            // 消除 PanoRect → HighPrecision → Compensate → Blend → DirectReframe 间的整帧拷贝。
            if let Ok(metal) =
                pano_recipe_studio::metal_compensation::MetalCompensation::create(false, true)
            {
                let (w, h) = seam_size.unwrap_or_default();
                pool.set_linear_bgra_image_limit(15360.max(w), 1536.max(h));
                gpu_statistics = Some(metal.shared_statistics());
                metal_compensation_handle = Some(metal.clone());
                correction_into = Some(Arc::new(move |a, b, g, dst, strides| {
                    let (x, y) = dst.split_at_mut(1);
                    metal.correct_into(a, b, g, [&mut *x[0], &mut *y[0]], *strides)
                }));
                comp_device = gpu_dev;
                comp_access = gpu_acc;
                comp_domain = pano_provider_metal::METAL_DOMAIN;
            }
        }
    }
    // 逐路补偿走的是另一份统计会话（它自己分析 warp 后的一对上/下带），但**滤波器必须
    // 与上面那份是同一个**：同一个 GLES 上下文上的同一个前置口类型。
    #[cfg(target_os = "linux")]
    if let (Some((context, _)), true) = (&gles, assets.gpu_compensation_statistics) {
        if let Ok(statistics) =
            pano_recipe_studio::gles_compensation_statistics::create_gles_compensation_statistics(
                Arc::clone(context),
            )
        {
            gpu_statistics = Some(statistics);
        }
    }
    let statistics_detail = if gpu_statistics.is_some() {
        if cfg!(target_vendor = "apple") {
            "Metal（统计前置 + GPU 归约）"
        } else {
            "GLES（GLSL 5×5 显式核 + GPU 归约）"
        }
    } else {
        "主机（逐位对齐 MPS）"
    };

    machine
        .registry()
        .add_per_session(K_STUDIO_PAIR_COMPENSATION, comp_device, move || {
            #[cfg_attr(not(target_vendor = "apple"), allow(unused_mut))]
            let mut provider = StudioPairCompensation::new(
                comp_access.clone(),
                comp_domain,
                false,
                gpu_statistics.clone(),
                None,
                correction_into.clone(),
            );
            #[cfg(target_vendor = "apple")]
            if let Some(metal) = &metal_compensation_handle {
                provider = provider.with_metal_compensation(metal.clone());
            }
            Some(Arc::new(provider) as Arc<dyn ComputeProviding>)
        })?;
    machine.note_backend("recipe.compensation.statistics", true, statistics_detail);

    // 4. GPU Kernel 登记
    if let Some(gpu_dev) = machine.gpu_device() {
        #[cfg(target_vendor = "apple")]
        {
            if let Some(gpu) = machine.gpu() {
                if gpu.using_metal {
                    if let (Some(ctx), Some(pool)) = (&gpu.metal, &gpu.metal_pool) {
                        let ctx_clone = ctx.clone();
                        let pool_clone = pool.clone();
                        let batch = assets.batch_metal_commands;
                        machine.registry().add_per_session(
                            K_STUDIO_GPU_KERNELS,
                            gpu_dev,
                            move || {
                                Some(Arc::new(
                                    pano_recipe_studio::metal_compute::StudioMetalCompute::new(
                                        ctx_clone.clone(),
                                        pool_clone.clone(),
                                        batch,
                                    ),
                                ) as Arc<dyn ComputeProviding>)
                            },
                        )?;
                        machine.note_backend("recipe.gpu", true, "Metal kernel");
                    }
                }
            }
        }

        #[cfg(target_os = "linux")]
        {
            match &gles {
                Some((context, pool)) => {
                    let context = Arc::clone(context);
                    let pool = Arc::clone(pool);
                    let dma_buf = machine.dma_buf_source().cloned();
                    let host_input = assets.gpu_p010_input.then(|| host_access.clone());
                    let fisheye_size = assets.fisheye_size;
                    machine.registry().add_per_session(
                        K_STUDIO_GPU_KERNELS,
                        gpu_dev,
                        move || {
                            pano_recipe_studio::gles_compute::StudioGlesCompute::create(
                                Arc::clone(&context),
                                Arc::clone(&pool),
                                dma_buf.clone(),
                                fisheye_size,
                            )
                            .ok()
                            .map(|mut compute| {
                                if let Some(access) = &host_input {
                                    compute = compute.with_host_input(access.clone());
                                }
                                Arc::new(compute) as Arc<dyn ComputeProviding>
                            })
                        },
                    )?;
                    machine.note_backend(
                        "recipe.gpu",
                        true,
                        "GLES kernel（PanoRect / Cylinder / 全局旋转 / AI 前两步）",
                    );
                }
                None => {
                    machine.note_backend(
                        "recipe.gpu",
                        false,
                        "GLES 上下文不可用、是软件光栅化，或调用方要求普通图留在主机",
                    );
                }
            }
        }

        #[cfg(not(any(target_vendor = "apple", target_os = "linux")))]
        {
            let _ = gpu_dev;
            machine.note_backend("recipe.gpu", false, "当前平台未配置 GPU 加速 Kernel");
        }
    } else {
        machine.note_backend("recipe.gpu", false, "这台机器上没有可用的 GPU");
    }

    // 5. 模型推理登记
    #[cfg(target_vendor = "apple")]
    {
        if !assets.enable_ai_flow {
            machine.note_backend("recipe.inference", false, "普通 PISFlowAB 不使用模型");
        } else if assets.coreml_model_directory.is_empty() {
            machine.note_backend("recipe.inference", false, "没有给 Core ML 模型目录");
        } else {
            let (device, access, domain) =
                ai_metal.unwrap_or_else(|| (host_device, host_access.clone(), domains::HOST));
            match pano_recipe_studio::coreml_inference::StudioCoreMlInference::create(
                &assets.coreml_model_directory,
                access,
                domain,
            ) {
                Ok(inference) => {
                    machine.registry().add::<dyn InferenceProviding>(
                        K_STUDIO_CORE_ML_MODEL,
                        device,
                        Arc::new(inference),
                    )?;
                    machine.note_backend("recipe.inference", true, "Core ML");
                }
                Err(err) => {
                    machine.note_backend("recipe.inference", false, err.message().to_string());
                }
            }
        }
    }

    #[cfg(not(target_vendor = "apple"))]
    {
        if !assets.enable_ai_flow {
            machine.note_backend("recipe.inference", false, "普通 PISFlowAB 不使用模型");
        } else {
            #[cfg(target_os = "linux")]
            let mut registered = false;
            #[cfg(target_os = "linux")]
            if let Some((context, pool)) = &gles {
                // Probe the native image format once before binding the factory to a device.
                let native_device = context.lock().ok().and_then(|mut ctx| {
                    if !ctx.device_info().vendor.contains("NVIDIA") {
                        return None;
                    }
                    ctx.make_current().ok()?;
                    pano_recipe_studio::gles_inference::texture_io_program(&mut ctx).ok()?;
                    machine.gpu_device()
                });
                let pool = Arc::clone(pool);
                let context = Arc::clone(context);
                let access = host_access.clone();
                match machine.registry().add_per_session(
                    K_STUDIO_GPU_MODEL,
                    native_device.unwrap_or(host_device),
                    move || {
                        pano_recipe_studio::gles_inference::StudioGlesInference::create(
                            Arc::clone(&context),
                            Arc::clone(&access),
                            domains::HOST,
                        )
                        .and_then(|model| {
                            if native_device.is_some() {
                                model.with_texture_io(pool.clone())
                            } else {
                                Ok(model)
                            }
                        })
                        .ok()
                        .map(|inference| Arc::new(inference) as Arc<dyn InferenceProviding>)
                    },
                ) {
                    Ok(()) => {
                        registered = true;
                        machine.note_backend(
                            "recipe.inference",
                            true,
                            "GLES 计算着色器（PISFlowAi 固定图，产品权重）",
                        );
                    }
                    Err(err) => {
                        machine.note_backend("recipe.inference", false, err.message().to_string());
                    }
                }
            }
            #[cfg(target_os = "linux")]
            if !registered {
                machine.note_backend("recipe.inference", false, "GLES 推理不可用，回退主机复刻");
            }
            #[cfg(not(target_os = "linux"))]
            if assets.rknn_model.is_empty() {
                machine.note_backend("recipe.inference", false, "没有给 .rknn 模型");
            } else {
                machine.note_backend("recipe.inference", false, "RKNN 模型加载未在此平台实现");
            }
        }
    }

    // 6. 资源根记录
    if assets.resource_root.is_empty() {
        machine.note_backend("recipe.resources", false, "没有给算法资源根");
    } else {
        machine.note_backend("recipe.resources", true, assets.resource_root.clone());
    }

    Ok(())
}
