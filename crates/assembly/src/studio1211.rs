// SPDX-License-Identifier: LicenseRef-Proprietary

//! studio1211（OQ101）配方装配根。
//!
//! 将 DJI Studio 1.2.11 的 OQ101 配方提供者（主机/GPU Kernel、模型推理、光度补偿等）
//! 登记到已经探测就绪的 [`Machine`] 实例上。

use std::sync::Arc;

use pano_contracts::{ComputeProviding, InferenceProviding, domains};
use pano_core::{Error, ErrorCode, Result, domain};
use pano_recipe_studio1211::{
    compensate_pair::Studio1211PairCompensation, host_compute::Studio1211HostCompute,
    host_inference::Studio1211HostInference,
};

use crate::machine::Machine;

/// 主机端计算 Kernel 提供者注册名。
pub const K_STUDIO1211_HOST_KERNELS: &str = "studio1211.host.kernels";
/// 主机端 AI 计算提供者注册名（每会话一个）。
pub const K_STUDIO1211_HOST_AI: &str = "studio1211.host.ai";
/// 主机端 AI 模型推理提供者注册名。
pub const K_STUDIO1211_HOST_MODEL: &str = "studio1211.host.model";
/// GPU 计算 Kernel 提供者注册名。
pub const K_STUDIO1211_GPU_KERNELS: &str = "studio1211.gpu.kernels";
/// Rockchip NPU 模型推理提供者注册名。
pub const K_STUDIO1211_NPU_MODEL: &str = "studio1211.npu.model";
/// Apple Core ML 模型推理提供者注册名。
pub const K_STUDIO1211_CORE_ML_MODEL: &str = "studio1211.coreml.model";
/// GLES 模型推理提供者注册名（每会话一个）。
pub const K_STUDIO1211_GPU_MODEL: &str = "studio1211.gpu.model";
/// 逐路光度补偿提供者注册名（每会话一个）。
pub const K_STUDIO1211_PAIR_COMPENSATION: &str = "studio1211.host.compensate_pair";
/// Metal 常驻大图 AI 计算提供者注册名。
pub const K_STUDIO1211_METAL_AI: &str = "studio1211.metal.ai";

/// Linux 上取一份共享的 GLES 上下文与它对应的资源池。
///
/// 配方的 GLES kernel 与补偿统计口共享**同一个**上下文（理由见
/// [`pano_recipe_studio1211::gles_compute::SharedGlesContext`]）。上下文的所有权从机器
/// 移到这个互斥量里，资源池仍然由机器持有——它拿的是入口表，不是上下文本身。
///
/// 软件光栅化（llvmpipe 等）在这里如实拒绝：它能跑出正确结果，但比 host provider 还慢，
/// 把它当加速后端注册会让"上了 GPU"这句话变成假的。
#[cfg(target_os = "linux")]
fn shared_gles(
    machine: &mut Machine,
) -> Option<(
    pano_recipe_studio1211::gles_compute::SharedGlesContext,
    Arc<pano_provider_gles::GlesResourcePool>,
)> {
    let pool = machine.gpu_ref()?.gles_pool.clone()?;
    let context = machine.take_gles_context()?;
    if context.device_info().software_rasterizer {
        return None;
    }
    Some((Arc::new(std::sync::Mutex::new(context)), pool))
}

/// 检查给定产品 Schema 下的双眼几何角色是否互换。
///
/// 在 DJI 体系中，仅 `"oq102"`（Osmo 360 II）的几何角色是互换的（第一路为 slave，第二路为 master）。
#[must_use]
pub fn studio1211_eye_roles_swapped(product_schema: &str) -> bool {
    product_schema == "oq102"
}

/// OQ101 配方算法素材与运行期选项配置。
#[derive(Clone, Debug)]
#[allow(clippy::struct_excessive_bools)]
pub struct Studio1211Assets {
    /// 提取的 DJI 1.2.11 资源根目录路径。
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
    /// 是否在 GPU 上计算补偿统计量。
    pub gpu_compensation_statistics: bool,
}

impl Default for Studio1211Assets {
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
            gpu_compensation_statistics: true,
        }
    }
}

/// 向机器中登记 studio1211 配方的全部可用提供者。
///
/// # Errors
///
/// 当主机资源访问器不可用、提供者注册冲突或关键后端加载失败时返回错误。
pub fn register_studio1211(machine: &mut Machine, assets: &Studio1211Assets) -> Result<()> {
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

    // 1. 登记基础主机 Kernel 计算提供者
    machine.registry().add::<dyn ComputeProviding>(
        K_STUDIO1211_HOST_KERNELS,
        host_device,
        Arc::new(Studio1211HostCompute::new(
            host_access.clone(),
            domains::HOST,
        )),
    )?;

    // 2. 登记 AI Flow 提供者
    if assets.enable_ai_flow {
        // 统计前置口：GLES 那份的 σ=1.5 模糊是**平台事实**（GLSL 显式 5×5 核），与 host
        // 逐位对齐 MPS 的那份不是同一个滤波器。这台机器用 GLES 出图，就要用 GLES 那份。
        #[cfg(target_os = "linux")]
        let ai_statistics = match (&gles, assets.gpu_compensation_statistics) {
            (Some((context, _)), true) => {
                pano_recipe_studio1211::gles_compensation_statistics::create_gles_compensation_statistics(
                    Arc::clone(context),
                )
                .ok()
            }
            _ => None,
        };
        #[cfg(not(target_os = "linux"))]
        let ai_statistics: Option<
            pano_recipe_studio1211::ai_compensation::SharedAiCompensationStatistics,
        > = None;

        let acc_ai = host_access.clone();
        machine
            .registry()
            .add_per_session(K_STUDIO1211_HOST_AI, host_device, move || {
                Some(Arc::new(
                    pano_recipe_studio1211::ai_compute::Studio1211AiCompute::new(
                        acc_ai.clone(),
                        domains::HOST,
                        false,
                        ai_statistics.clone(),
                        None,
                    ),
                ) as Arc<dyn ComputeProviding>)
            })?;

        machine.registry().add::<dyn InferenceProviding>(
            K_STUDIO1211_HOST_MODEL,
            host_device,
            Arc::new(Studio1211HostInference::new(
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
        pano_recipe_studio1211::compensate_pair::PairCorrectionInto,
    > = None;
    let mut gpu_statistics: Option<
        pano_recipe_studio1211::ai_compensation::SharedAiCompensationStatistics,
    > = None;
    #[cfg(target_vendor = "apple")]
    if assets.gpu_compensation {
        if let Some(gpu) = machine.gpu() {
            if gpu.using_metal {
                // gpu_statistics=true：裁剪+缩放+模糊+直方图+边缘统计走 Metal（与 host 同为
                // C++ 逐字移植，fp contract off），求解器与跨帧历史仍留 host。同一句柄克隆
                // 既作统计前置口又作校正口，共享 GPU 状态。
                if let Ok(metal) =
                    pano_recipe_studio1211::metal_compensation::MetalCompensation::create(
                        false, true,
                    )
                {
                    gpu_statistics = Some(metal.shared_statistics());
                    correction_into = Some(Arc::new(move |a, b, g, dst, strides| {
                        let (x, y) = dst.split_at_mut(1);
                        metal.correct_into(a, b, g, [&mut *x[0], &mut *y[0]], *strides)
                    }));
                }
            }
        }
    }
    let acc_comp = host_access.clone();
    // 逐路补偿走的是另一份统计会话（它自己分析 warp 后的一对上/下带），但**滤波器必须
    // 与上面那份是同一个**：同一个 GLES 上下文上的同一个前置口类型。
    #[cfg(target_os = "linux")]
    if let (Some((context, _)), true) = (&gles, assets.gpu_compensation_statistics) {
        if let Ok(statistics) =
            pano_recipe_studio1211::gles_compensation_statistics::create_gles_compensation_statistics(
                Arc::clone(context),
            )
        {
            gpu_statistics = Some(statistics);
        }
    }
    #[cfg(target_os = "linux")]
    let statistics_on_gpu = gpu_statistics.is_some();
    #[cfg(not(target_os = "linux"))]
    let statistics_on_gpu = false;

    machine
        .registry()
        .add_per_session(K_STUDIO1211_PAIR_COMPENSATION, host_device, move || {
            Some(Arc::new(Studio1211PairCompensation::new(
                acc_comp.clone(),
                domains::HOST,
                false,
                gpu_statistics.clone(),
                None,
                correction_into.clone(),
            )) as Arc<dyn ComputeProviding>)
        })?;
    machine.note_backend(
        "recipe.compensation.statistics",
        true,
        if statistics_on_gpu {
            "GLES（GLSL 5×5 显式核 + GPU 归约）"
        } else {
            "主机（逐位对齐 MPS）"
        },
    );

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
                            K_STUDIO1211_GPU_KERNELS,
                            gpu_dev,
                            move || {
                                Some(Arc::new(
                                    pano_recipe_studio1211::metal_compute::Studio1211MetalCompute::new(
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
                    let fisheye_size = assets.fisheye_size;
                    machine.registry().add_per_session(
                        K_STUDIO1211_GPU_KERNELS,
                        gpu_dev,
                        move || {
                            pano_recipe_studio1211::gles_compute::Studio1211GlesCompute::create(
                                Arc::clone(&context),
                                Arc::clone(&pool),
                                dma_buf.clone(),
                                fisheye_size,
                            )
                            .ok()
                            .map(|compute| Arc::new(compute) as Arc<dyn ComputeProviding>)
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
            match pano_recipe_studio1211::coreml_inference::Studio1211CoreMlInference::create(
                &assets.coreml_model_directory,
                host_access.clone(),
                domains::HOST,
            ) {
                Ok(inference) => {
                    machine.registry().add::<dyn InferenceProviding>(
                        K_STUDIO1211_CORE_ML_MODEL,
                        host_device,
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
            // GLES 上跑的是**产品模型本体**：同一张固定图、同一份权重（见
            // `gles_inference` 的模块文档）。它收主机上的两条带、写主机上的两张流场，
            // 所以注册在**主机设备**上——上下游那两步都在主机域，注册到 GPU 设备会凭空
            // 多出四次全尺寸搬运。
            #[cfg(target_os = "linux")]
            let mut registered = false;
            #[cfg(target_os = "linux")]
            if let Some((context, _)) = &gles {
                let context = Arc::clone(context);
                let access = host_access.clone();
                match machine.registry().add_per_session(
                    K_STUDIO1211_GPU_MODEL,
                    host_device,
                    move || {
                        pano_recipe_studio1211::gles_inference::Studio1211GlesInference::create(
                            Arc::clone(&context),
                            Arc::clone(&access),
                            domains::HOST,
                        )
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
