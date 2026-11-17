// SPDX-License-Identifier: LicenseRef-Proprietary

//! `pano-export`: 将 OSV 片段导出为全景 MP4 的端到端生产入口。
//!
//! 支持三种核心模式：
//! 1. 默认：传统光流（PISFlowAB，对齐 DJI Studio 普通拼接）；
//! 2. `--ai-flow`：内部 AI 光流（PISFlowAi）；
//! 3. `--high-precision`：高精度 Core ML（Apple 平台神经网络模型拼接）。

#![allow(clippy::print_stdout, clippy::print_stderr)]

use std::env;
use std::io::{self, Write};
use std::path::Path;
use std::process::ExitCode;
use std::sync::Arc;

use pano_assembly::{
    ClipTransportOptions, HighPrecisionAssets, K_HIGH_PRECISION_BLEND_STAGE,
    K_STUDIO1211_HOST_MODEL, K_TRADITIONAL_FLOW_STAGE, Machine, MachineOptions, Studio1211Assets,
    attach_high_precision_compensation, attach_oq101_compensation, attach_oq101_geometry,
    build_high_precision_chain_graph, build_traditional_chain_graph, high_precision_attachments,
    high_precision_compensation_exchange, register_high_precision, register_studio1211,
    register_traditional, studio1211_eye_roles_swapped, traditional_attachments, transport_clip,
    upload_oq101_clip_resources,
};
use pano_camera_dji::read_video_metadata;
use pano_camera_dji::video_metadata::VideoMetadata;
use pano_container_mp4::{HevcMuxer, MuxerConfig, PixelRange, StreamFormat};
use pano_container_osv::{Demuxer, MediaKind, Rational};
use pano_contracts::{
    CameraDescriptor, CameraIntrinsics, CameraRig, CaptureDescriptor, ChannelOrder, ColorSpec,
    ImageDescriptor, InteropKind, LensModel, Rect, ResourceDomainId, SampleType, Transform,
    VideoDecoderRequest, VideoEncoderRequest, capabilities, domains,
};
use pano_core::{CameraId, ClipId, Epoch, Error, ErrorCode, Result, StageId, domain};
use pano_kit::composition::{Composition, OutputIntent, Projection, RecipeId};
use pano_kit::session::Asset;
use pano_platform::BackendDeviceId;
use pano_provider_apple_coreml::CoreMlComputeUnits;
use pano_provider_apple_video::AppleEncoderPolicy;
use pano_recipe_studio1211::oq101_bindings::{
    Oq101BindingOptions, Oq101Bindings, Oq101FrameParameters,
};
use pano_recipe_studio1211::oq101_configuration::{
    Oq101ComputeBackend, Oq101MetadataFacts, Oq101Requirements, Oq101StitchMode,
    resolve_oq101_configuration,
};
use pano_recipe_studio1211::oq101_graph::{
    OQ101_AI_COMPOSE_STAGE, OQ101_CYLINDER_STAGE, OQ101_PANO_RECT_STAGE, Oq101DecodeOutput,
    Oq101EncodeInput, Oq101GraphOptions, build_oq101_stage_graph,
};
use pano_runtime::{ExecutionPlan, ExecutionPolicy};

const K_MASTER: CameraId = CameraId::new(1);
const K_SLAVE: CameraId = CameraId::new(2);

#[allow(clippy::struct_excessive_bools)]
struct Options {
    input: String,
    output: String,
    resource_root: String,
    rknn_model: String,
    coreml_model: String,
    high_precision: bool,
    ai_flow: bool,
    cpu_ordinary_images: bool,
    host_ordinary_stages: bool,
    cpu_preparation: bool,
    cpu_model_io: bool,
    serial_model_preparation: bool,
    native_metal_post: bool,
    fuse_metal_post: bool,
    inference_prefetch: bool,
    gather_flow_resamples: bool,
    flow_compute_specified: bool,
    flow_units: CoreMlComputeUnits,
    unbatched_metal: bool,
    color_adjust: bool,
    global_rotation: bool,
    host_only: bool,
    no_cuda: bool,
    force_nv12: bool,
    serial: bool,
    cpu_compensation: bool,
    cpu_compensation_statistics: bool,
    require_hardware_encoder: bool,
    overwrite: bool,
    allow_host_transfer: bool,
    bitrate: u32,
    apple_encoder_policy: AppleEncoderPolicy,
    output_width: usize,
    output_height: usize,
    seam_width: usize,
    fisheye_size: usize,
    frame_pairs: usize,
    progress_every: usize,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            input: String::new(),
            output: String::new(),
            resource_root: String::new(),
            rknn_model: String::new(),
            coreml_model: String::new(),
            high_precision: false,
            ai_flow: false,
            cpu_ordinary_images: false,
            host_ordinary_stages: false,
            cpu_preparation: false,
            cpu_model_io: false,
            serial_model_preparation: false,
            native_metal_post: false,
            fuse_metal_post: false,
            inference_prefetch: false,
            gather_flow_resamples: false,
            flow_compute_specified: false,
            flow_units: CoreMlComputeUnits::All,
            unbatched_metal: false,
            color_adjust: true,
            global_rotation: true,
            host_only: false,
            no_cuda: false,
            force_nv12: false,
            serial: false,
            cpu_compensation: false,
            cpu_compensation_statistics: false,
            require_hardware_encoder: true,
            overwrite: false,
            allow_host_transfer: true,
            bitrate: 60_000_000,
            apple_encoder_policy: AppleEncoderPolicy::default(),
            output_width: 0,
            output_height: 0,
            seam_width: 0,
            fisheye_size: 0,
            frame_pairs: 0,
            progress_every: 0,
        }
    }
}

fn print_usage() {
    println!(
        "用法：pano-export <输入.osv> <输出.mp4> --resources <DIR> [选项]\n\n\
        选项：\n  \
        --resources DIR     已提取的算法资源根（遮罩、标定及可选模型）。必须提供。\n  \
        --rknn-model FILE    RK3588 上的 NPU 模型（.rknn）\n  \
        --coreml-model DIR   macOS 上的 Core ML 模型包（.mlmodelc）\n  \
        --ai-flow           显式使用内部 AI 光流链（PISFlowAi）\n  \
        --high-precision     走高精度链（Core ML 的三个模型包，仅在 Apple 平台可用）\n  \
        --no-color-adjust    不做逐列颜色补偿（默认启用）\n  \
        --no-global-rotation 不做 Cylinder 之后那一步全局旋转（诊断用）\n  \
        --host-only          不用 GPU，整条链跑在主机域上（诊断用）\n  \
        --no-cuda            不探测 NVIDIA CUDA/NVDEC/NVENC 后端\n  \
        --nv12               强制 8-bit NV12/Main 出口（诊断用，默认 Main10）\n  \
        --allow-software     允许软件编码器（默认要求硬件加速）\n  \
        --overwrite          覆盖已存在的输出文件\n  \
        --deny-host-transfer 不允许经由主机内存连接两个资源域\n  \
        --encoder-policy P   macOS 编码策略: default / speed / realtime / speed-realtime\n  \
        --bitrate BPS        平均码率，默认 60000000\n  \
        --output WxH         输出全景尺寸，默认由元数据推导\n  \
        --fisheye-size N     普通 GLES 模式：解码后把每眼缩放到 NxN 再拼接\n  \
        --seam-width N       AI 重叠带宽度（960/1920/3840/7680），0 = 沿用源\n  \
        --unbatched-metal    逐阶段提交旋转与 P010\n  \
        --flow-resample-gather 实验性 NNFlow 大批量采样改写\n  \
        --cpu-compensation-statistics 普通拼接仅统计扫描用 CPU\n  \
        --inference-prefetch 跨帧预处理与 NN 推理流水线\n  \
        --fuse-metal-post    合并 Metal 颜色校正与 Blend 提交\n  \
        --native-metal-post  实验性 Metal Warp/Blend\n  \
        --serial-model-preparation 等待 NNFlow 后再打包\n  \
        --flow-compute <all|gpu|ane|cpu> NNFlow 计算策略（默认 all）\n  \
        --cpu-model-io       使用主机模型张量转换\n  \
        --host-ordinary-stages 普通 AI 阶段放在 host 执行\n  \
        --cpu-ordinary-images 使用主机普通 NN 图像处理\n  \
        --cpu-preparation    使用主机高精度前处理\n  \
        --cpu-compensation   使用主机颜色补偿\n  \
        --serial             关闭有界解码流水线\n  \
        --frames N           只导出前 N 帧对（0 = 整片）\n  \
        --progress-every N   每 N 帧报一次进度到 stderr\n  \
        -h, --help           显示此帮助信息"
    );
}

fn parse_size(text: &str) -> Option<(usize, usize)> {
    let (w, h) = text.split_once('x')?;
    let width = w.parse::<usize>().ok()?;
    let height = h.parse::<usize>().ok()?;
    if width > 0 && height > 0 {
        Some((width, height))
    } else {
        None
    }
}

fn parse_options(args: &[String]) -> Result<Option<Options>> {
    let mut options = Options::default();
    let mut positional = Vec::new();
    let mut i = 1;
    while i < args.len() {
        let arg = &args[i];
        let mut next = || -> Result<String> {
            i += 1;
            if i < args.len() {
                Ok(args[i].clone())
            } else {
                Err(Error::new(
                    domain::RUNTIME,
                    ErrorCode::InvalidArgument,
                    format!("选项 {arg} 缺少参数"),
                ))
            }
        };

        match arg.as_str() {
            "--resources" => options.resource_root = next()?,
            "--rknn-model" => options.rknn_model = next()?,
            "--coreml-model" => options.coreml_model = next()?,
            "--ai-flow" => options.ai_flow = true,
            "--high-precision" => options.high_precision = true,
            "--no-color-adjust" => options.color_adjust = false,
            "--no-global-rotation" => options.global_rotation = false,
            "--host-only" => options.host_only = true,
            "--no-cuda" => options.no_cuda = true,
            "--nv12" => options.force_nv12 = true,
            "--allow-software" => options.require_hardware_encoder = false,
            "--overwrite" => options.overwrite = true,
            "--deny-host-transfer" => options.allow_host_transfer = false,
            "--encoder-policy" => {
                let p = next()?;
                match p.as_str() {
                    "default" => options.apple_encoder_policy = AppleEncoderPolicy::default(),
                    "speed" => {
                        options.apple_encoder_policy = AppleEncoderPolicy {
                            prioritize_speed_over_quality: true,
                            ..Default::default()
                        };
                    }
                    "realtime" => {
                        options.apple_encoder_policy = AppleEncoderPolicy {
                            real_time: true,
                            ..Default::default()
                        };
                    }
                    "speed-realtime" => {
                        options.apple_encoder_policy = AppleEncoderPolicy {
                            real_time: true,
                            prioritize_speed_over_quality: true,
                            ..Default::default()
                        };
                    }
                    _ => {
                        return Err(Error::new(
                            domain::RUNTIME,
                            ErrorCode::InvalidArgument,
                            format!("未知的编码器策略：{p}"),
                        ));
                    }
                }
            }
            "--bitrate" => {
                let b = next()?;
                options.bitrate = b.parse::<u32>().map_err(|_| {
                    Error::new(
                        domain::RUNTIME,
                        ErrorCode::InvalidArgument,
                        "无效的 bitrate 参数",
                    )
                })?;
            }
            "--output" => {
                let s = next()?;
                let (w, h) = parse_size(&s).ok_or_else(|| {
                    Error::new(
                        domain::RUNTIME,
                        ErrorCode::InvalidArgument,
                        "--output 格式应为 WxH",
                    )
                })?;
                options.output_width = w;
                options.output_height = h;
            }
            "--fisheye-size" => {
                let s = next()?;
                let sz = s.parse::<usize>().map_err(|_| {
                    Error::new(
                        domain::RUNTIME,
                        ErrorCode::InvalidArgument,
                        "无效的 fisheye-size 参数",
                    )
                })?;
                if !(256..=8192).contains(&sz) {
                    return Err(Error::new(
                        domain::RUNTIME,
                        ErrorCode::InvalidArgument,
                        "--fisheye-size 范围必须在 256 到 8192 之间",
                    ));
                }
                options.fisheye_size = sz;
            }
            "--seam-width" => {
                let s = next()?;
                options.seam_width = s.parse::<usize>().map_err(|_| {
                    Error::new(
                        domain::RUNTIME,
                        ErrorCode::InvalidArgument,
                        "无效的 seam-width 参数",
                    )
                })?;
            }
            "--unbatched-metal" => options.unbatched_metal = true,
            "--flow-resample-gather" => options.gather_flow_resamples = true,
            "--fuse-metal-post" => options.fuse_metal_post = true,
            "--inference-prefetch" => options.inference_prefetch = true,
            "--native-metal-post" => options.native_metal_post = true,
            "--serial-model-preparation" => options.serial_model_preparation = true,
            "--flow-compute" => {
                let m = next()?;
                options.flow_compute_specified = true;
                match m.as_str() {
                    "all" => options.flow_units = CoreMlComputeUnits::All,
                    "gpu" => options.flow_units = CoreMlComputeUnits::CpuAndGpu,
                    "ane" => options.flow_units = CoreMlComputeUnits::CpuAndNeuralEngine,
                    "cpu" => options.flow_units = CoreMlComputeUnits::CpuOnly,
                    _ => {
                        return Err(Error::new(
                            domain::RUNTIME,
                            ErrorCode::InvalidArgument,
                            "--flow-compute 仅接受 all、gpu、ane 或 cpu",
                        ));
                    }
                }
            }
            "--cpu-model-io" => options.cpu_model_io = true,
            "--host-ordinary-stages" => options.host_ordinary_stages = true,
            "--cpu-ordinary-images" => options.cpu_ordinary_images = true,
            "--cpu-preparation" => options.cpu_preparation = true,
            "--cpu-compensation" => options.cpu_compensation = true,
            "--cpu-compensation-statistics" => options.cpu_compensation_statistics = true,
            "--serial" => options.serial = true,
            "--frames" => {
                let s = next()?;
                options.frame_pairs = s.parse::<usize>().map_err(|_| {
                    Error::new(
                        domain::RUNTIME,
                        ErrorCode::InvalidArgument,
                        "无效的 frames 参数",
                    )
                })?;
            }
            "--progress-every" => {
                let s = next()?;
                options.progress_every = s.parse::<usize>().map_err(|_| {
                    Error::new(
                        domain::RUNTIME,
                        ErrorCode::InvalidArgument,
                        "无效的 progress-every 参数",
                    )
                })?;
            }
            "-h" | "--help" => {
                print_usage();
                return Ok(None);
            }
            other => {
                if let Some(stripped) = other.strip_prefix('-') {
                    if !stripped.is_empty() {
                        return Err(Error::new(
                            domain::RUNTIME,
                            ErrorCode::InvalidArgument,
                            format!("无法识别的命令行选项：{other}"),
                        ));
                    }
                }
                positional.push(other.to_string());
            }
        }
        i += 1;
    }

    if (options.native_metal_post || options.gather_flow_resamples) && !options.high_precision {
        return Err(Error::new(
            domain::KIT,
            ErrorCode::InvalidArgument,
            "实验性推理选项需要启用 --high-precision",
        ));
    }
    if options.fuse_metal_post
        && (!options.high_precision
            || !options.native_metal_post
            || !options.color_adjust
            || options.cpu_compensation
            || options.host_only)
    {
        return Err(Error::new(
            domain::KIT,
            ErrorCode::InvalidArgument,
            "--fuse-metal-post 需要 --high-precision --native-metal-post 并在 GPU 上执行光度补偿",
        ));
    }
    if options.inference_prefetch && options.serial {
        return Err(Error::new(
            domain::KIT,
            ErrorCode::InvalidArgument,
            "--inference-prefetch 需要启用解码流水线",
        ));
    }
    if options.flow_compute_specified && !options.high_precision {
        return Err(Error::new(
            domain::RUNTIME,
            ErrorCode::InvalidArgument,
            "--flow-compute 需要 --high-precision",
        ));
    }
    if options.ai_flow && options.high_precision {
        return Err(Error::new(
            domain::RUNTIME,
            ErrorCode::InvalidArgument,
            "--ai-flow 与 --high-precision 不能同时提供",
        ));
    }
    if (!options.rknn_model.is_empty() || !options.coreml_model.is_empty()) && !options.ai_flow {
        return Err(Error::new(
            domain::RUNTIME,
            ErrorCode::InvalidArgument,
            "普通 PISFlowAB 模式不使用外部模型；模型路径需要配合 --ai-flow 显式提供",
        ));
    }
    if options.seam_width != 0 && !options.ai_flow {
        return Err(Error::new(
            domain::RUNTIME,
            ErrorCode::InvalidArgument,
            "--seam-width 是 AI 重叠带性能选项，需要配合 --ai-flow 提供",
        ));
    }
    if (options.host_ordinary_stages || options.cpu_ordinary_images) && !options.ai_flow {
        return Err(Error::new(
            domain::RUNTIME,
            ErrorCode::InvalidArgument,
            "普通 AI 阶段的对比选项需要 --ai-flow",
        ));
    }
    if options.inference_prefetch && !options.ai_flow && !options.high_precision {
        return Err(Error::new(
            domain::RUNTIME,
            ErrorCode::InvalidArgument,
            "--inference-prefetch 仅适用于含模型的拼接链",
        ));
    }
    if positional.len() != 2 {
        return Err(Error::new(
            domain::RUNTIME,
            ErrorCode::InvalidArgument,
            "必须提供输入与输出两个文件路径",
        ));
    }
    if options.resource_root.is_empty() {
        return Err(Error::new(
            domain::RUNTIME,
            ErrorCode::InvalidArgument,
            "--resources 必须提供：算法资源根目录无默认搜索路径",
        ));
    }
    options.input.clone_from(&positional[0]);
    options.output.clone_from(&positional[1]);
    Ok(Some(options))
}

fn facts_of(metadata: &VideoMetadata) -> Oq101MetadataFacts {
    Oq101MetadataFacts {
        product_schema: metadata.product_schema.clone(),
        product_name: metadata.clip.product_name.clone(),
        sensor_width: metadata.clip.sensor_width.unwrap_or(0) as usize,
        sensor_height: metadata.clip.sensor_height.unwrap_or(0) as usize,
        has_calibration: metadata.calibration.is_some(),
        has_imu_frames: !metadata.imu_frames.is_empty(),
        has_eis_timing: metadata.clip.imu_sampling_rate.is_some()
            && metadata.clip.lro_value.is_some()
            && metadata.eis_itd_value.is_some(),
    }
}

fn semi_planar(width: usize, height: usize, bits: u8, color: ColorSpec) -> ImageDescriptor {
    ImageDescriptor {
        width: width as u32,
        height: height as u32,
        sample: if bits == 10 {
            SampleType::Unorm16
        } else {
            SampleType::Unorm8
        },
        channels: ChannelOrder::Yuv420SemiPlanar,
        bits_per_sample: bits,
        valid_region: Rect {
            x: 0,
            y: 0,
            width: width as u32,
            height: height as u32,
        },
        color,
        ..Default::default()
    }
}

fn make_camera(id: CameraId, side: usize) -> CameraDescriptor {
    CameraDescriptor {
        id,
        width: side as u32,
        height: side as u32,
        intrinsics: CameraIntrinsics {
            model: LensModel::FisheyeEquidistant,
            focal_length_x: side as f64 * 0.5,
            focal_length_y: side as f64 * 0.5,
            principal_point_x: side as f64 * 0.5,
            principal_point_y: side as f64 * 0.5,
            ..CameraIntrinsics::default()
        },
        camera_to_rig: Transform::identity(),
        ..CameraDescriptor::default()
    }
}

fn device_of_stage(plan: &ExecutionPlan, stage: StageId) -> Result<BackendDeviceId> {
    for s in plan.stages() {
        if s.stage == stage {
            return Ok(s.device);
        }
    }
    Err(Error::new(
        domain::RUNTIME,
        ErrorCode::OutOfBounds,
        format!("未在执行计划中找到 stage {} 对应的设备", stage.value()),
    ))
}

fn run(options: &Options) -> Result<()> {
    println!("打开输入文件：{}", options.input);
    let mut demuxer = Demuxer::open(&options.input)?;
    let metadata = read_video_metadata(Path::new(&options.input))?;

    // 资源根规范化为绝对路径：高精度 CoreML 用相对路径加载 `.mlmodelc` 会失败
    // （per-session 工厂造不出实例）。传统资源内部虽会 canonicalize，模型目录不会。
    let resource_root = std::fs::canonicalize(&options.resource_root).map_or_else(
        |_| options.resource_root.clone(),
        |p| p.to_string_lossy().into_owned(),
    );

    let slave_stream = demuxer.info().camera_streams[0].clone();
    let master_stream = demuxer.info().camera_streams[1].clone();

    let swap_eyes = studio1211_eye_roles_swapped(&metadata.product_schema);
    let facts = facts_of(&metadata);

    let stitch_mode = if options.high_precision {
        Oq101StitchMode::HighPrecision
    } else if options.ai_flow {
        Oq101StitchMode::AiFlow
    } else {
        Oq101StitchMode::TraditionalFlow
    };

    let requirements = Oq101Requirements {
        input_width: master_stream.width as usize,
        input_height: master_stream.height as usize,
        output_width: options.output_width,
        output_height: options.output_height,
        stitch_mode,
        // 计算后端是平台事实：Apple 上是 Metal，其余平台（RK3588 与桌面 NVIDIA）走
        // GLES。默认值 Metal 会让 seam-width / fisheye 的 GLES 限制在 Linux 上误拒。
        compute_backend: if cfg!(target_vendor = "apple") {
            Oq101ComputeBackend::Metal
        } else {
            Oq101ComputeBackend::OpenglEs
        },
        resource_root: resource_root.clone(),
        rknn_model: options.rknn_model.clone(),
        seam_width: options.seam_width,
        fisheye_size: options.fisheye_size,
        ..Oq101Requirements::default()
    };
    let resolution = resolve_oq101_configuration(&requirements, &facts)?;
    let configuration = resolution.configuration;

    println!(
        "解析配置：输入={}x{} 输出={}x{} seam={}x{}",
        configuration.input_width,
        configuration.input_height,
        configuration.output_width,
        configuration.output_height,
        configuration.seam_width,
        configuration.seam_height
    );

    // 探测硬件机器
    let machine_options = MachineOptions {
        enable_gpu: !options.host_only,
        enable_hardware_codec: options.require_hardware_encoder,
        enable_cuda: !options.no_cuda && !options.host_only,
        apple_encoder_policy: options.apple_encoder_policy,
        ..Default::default()
    };
    let mut machine = Machine::probe(machine_options)?;

    // 注册 studio1211 配方
    let assets = Studio1211Assets {
        resource_root: resource_root.clone(),
        rknn_model: options.rknn_model.clone(),
        coreml_model_directory: options.coreml_model.clone(),
        enable_ai_flow: options.ai_flow,
        fisheye_size: configuration.input_width as u32,
        gpu_compensation: !options.cpu_compensation && !options.host_only,
        gpu_ordinary_images: !options.cpu_ordinary_images && !options.host_only,
        batch_metal_commands: !options.unbatched_metal,
        resident_ordinary_images: true,
        gpu_compensation_statistics: !options.cpu_compensation_statistics && !options.host_only,
    };
    register_studio1211(&mut machine, &assets)?;

    if options.high_precision {
        let hp_assets = HighPrecisionAssets {
            model_root: if options.coreml_model.is_empty() {
                format!("{resource_root}/ml_fis.framework/Resources/model")
            } else {
                options.coreml_model.clone()
            },
            band_width: configuration.seam_width,
            band_height: configuration.seam_height,
            // Metal 前处理/张量 IO 是 Apple 平台事实；其余平台没有 Metal，走主机
            // 前处理与主机张量转换（模型本体仍按平台后端执行：Apple 走 Core ML，
            // Linux x86_64 走 CUDA 上的同一份 MIL 图）。
            metal_preparation: cfg!(target_vendor = "apple") && !options.cpu_preparation,
            metal_tensor_io: cfg!(target_vendor = "apple") && !options.cpu_model_io,
            flow_units: options.flow_units,
            overlap_model_preparation: cfg!(target_vendor = "apple")
                && !options.serial_model_preparation,
            native_metal_post: cfg!(target_vendor = "apple") && options.native_metal_post,
            gather_flow_resamples: options.gather_flow_resamples,
        };
        register_high_precision(&mut machine, &hp_assets)?;
    }

    let traditional_flow = !options.ai_flow && !options.high_precision;
    if traditional_flow {
        register_traditional(&mut machine)?;
    }

    for backend in machine.report() {
        println!(
            "  后端 {:<22} {}{}{}",
            backend.id,
            if backend.available { "有" } else { "无" },
            if backend.detail.is_empty() { "" } else { "：" },
            backend.detail
        );
    }

    // 探问编码器与解码器
    let mut graph_options = Oq101GraphOptions {
        transcode: true,
        color_adjust: options.color_adjust,
        global_rotation: options.global_rotation,
        ..Default::default()
    };

    let p010_desc = semi_planar(
        configuration.output_width,
        configuration.output_height,
        10,
        slave_stream.color,
    );
    let nv12_desc = semi_planar(
        configuration.output_width,
        configuration.output_height,
        8,
        slave_stream.color,
    );

    let mut check_encoder = |desc: &ImageDescriptor| -> bool {
        let probe = VideoEncoderRequest {
            codec: "hevc".to_string(),
            input: *desc,
            input_domain: domains::HOST,
            average_bitrate: options.bitrate,
            frame_rate_numerator: 30,
            frame_rate_denominator: 1,
            require_hardware: options.require_hardware_encoder,
            ..Default::default()
        };
        for reg in machine.registry().candidates(capabilities::VIDEO_ENCODING) {
            if let Ok(factory) = machine
                .registry()
                .acquire_named::<dyn pano_contracts::VideoEncoderFactory>(&reg.id)
            {
                if factory.supports(&probe) {
                    return true;
                }
            }
        }
        false
    };

    if !options.force_nv12 && check_encoder(&p010_desc) {
        graph_options.encode_input = Oq101EncodeInput::P010;
    } else if check_encoder(&nv12_desc) {
        graph_options.encode_input = Oq101EncodeInput::Nv12;
        println!("编码器不接受 P010 输入，出口降级为 NV12 (8-bit)");
    } else {
        return Err(Error::new(
            domain::RUNTIME,
            ErrorCode::Unsupported,
            "当前机器没有编码器接受 P010 或 NV12 格式",
        ));
    }

    let mut decode_domain = domains::HOST;
    let mut check_decoder_domain = |target_domain: ResourceDomainId| -> bool {
        let probe = VideoDecoderRequest {
            codec: "hevc".to_string(),
            configuration: slave_stream.hvcc.clone(),
            output_domain: target_domain,
        };
        for reg in machine.registry().candidates(capabilities::VIDEO_DECODING) {
            if let Ok(factory) = machine
                .registry()
                .acquire_named::<dyn pano_contracts::VideoDecoderFactory>(&reg.id)
            {
                if factory.supports(&probe) {
                    return true;
                }
            }
        }
        false
    };

    if check_decoder_domain(pano_provider_metal::METAL_DOMAIN) {
        decode_domain = pano_provider_metal::METAL_DOMAIN;
    } else if check_decoder_domain(pano_interop_dmabuf::DMABUF_DOMAIN) {
        decode_domain = pano_interop_dmabuf::DMABUF_DOMAIN;
    }

    graph_options.decode_domain = decode_domain;
    if decode_domain == pano_interop_dmabuf::DMABUF_DOMAIN {
        graph_options.decode_output = Oq101DecodeOutput::NativeDmaBuf;
        println!("解码走零拷贝 DMA-BUF 直接输入 PanoRect");
    }

    let graph = if options.high_precision {
        build_high_precision_chain_graph(&configuration, graph_options, options.fuse_metal_post)?
    } else if traditional_flow {
        build_traditional_chain_graph(&configuration, graph_options)?
    } else {
        build_oq101_stage_graph(&configuration, &graph_options)?
    };

    // 构建 Asset 与 Composition
    let _calib = metadata.calibration.as_ref().ok_or_else(|| {
        Error::new(
            domain::CONTRACTS,
            ErrorCode::InvalidArgument,
            "缺少出厂标定数据",
        )
    })?;
    let rig = CameraRig::new(
        vec![
            make_camera(K_MASTER, configuration.input_width),
            make_camera(K_SLAVE, configuration.input_width),
        ],
        Transform::identity(),
    )?;

    let capture = CaptureDescriptor {
        clip: ClipId::new(1),
        product_schema: metadata.product_schema.clone(),
        timescale: master_stream.time_base.denominator,
        frame_count: metadata.imu_frames.len() as u64,
        has_calibration: true,
        has_imu_samples: !metadata.imu_frames.is_empty(),
    };
    let asset = Asset::new(capture, rig);

    let output_format = semi_planar(
        configuration.output_width,
        configuration.output_height,
        if graph_options.encode_input == Oq101EncodeInput::P010 {
            10
        } else {
            8
        },
        slave_stream.color,
    );

    let composition = Composition {
        recipe: RecipeId {
            name: "studio1211".to_string(),
            major: 1,
            minor: 0,
        },
        output: OutputIntent {
            projection: Projection::Equirectangular,
            width: configuration.output_width as u32,
            height: configuration.output_height as u32,
            format: output_format,
        },
        execution: ExecutionPolicy {
            allow_host_transfer: options.allow_host_transfer,
            disabled_providers: if options.ai_flow
                && (!options.rknn_model.is_empty() || !assets.coreml_model_directory.is_empty())
            {
                vec![K_STUDIO1211_HOST_MODEL.to_string()]
            } else {
                Vec::new()
            },
            ..ExecutionPolicy::default()
        },
        ..Composition::default()
    };

    let mut context = machine.make_context();
    let prepared = context.prepare(&asset, &composition, &graph)?;

    println!("执行计划：");
    for stage in prepared.plan().stages() {
        println!(
            "  {:<28} {:<34} device={} domain={}{}",
            stage.name,
            stage.provider,
            stage.device.value(),
            stage.domain.name(),
            if stage.accelerated {
                ""
            } else {
                "（软件实现）"
            }
        );
    }

    let mut host_bytes = 0u64;
    for transfer in prepared.plan().transfers() {
        if transfer.kind == InteropKind::HostTransfer {
            host_bytes += transfer.bytes;
            println!(
                "  经主机的连接：stage {} → {}，每帧 {} 字节",
                transfer.from.value(),
                transfer.to.value(),
                transfer.bytes
            );
        }
    }
    if host_bytes > 0 {
        println!("  经主机搬运合计：每帧 {host_bytes} 字节");
    }

    let mut session = prepared.make_frame_session(Epoch::new(1))?;

    // 打开两路解码器与一路编码器
    for (eye_id, stream) in [(K_MASTER, &master_stream), (K_SLAVE, &slave_stream)] {
        let dec_request = VideoDecoderRequest {
            codec: "hevc".to_string(),
            configuration: stream.hvcc.clone(),
            output_domain: decode_domain,
        };
        session.open_decoder(eye_id, &dec_request)?;
    }

    let mut enc_domain = domains::HOST;
    for stage in prepared.plan().stages() {
        if stage.capability == capabilities::VIDEO_ENCODING {
            enc_domain = stage.domain;
        }
    }

    let enc_request = VideoEncoderRequest {
        codec: "hevc".to_string(),
        input: output_format,
        input_domain: enc_domain,
        average_bitrate: options.bitrate,
        frame_rate_numerator: master_stream.average_frame_rate.numerator as u32,
        frame_rate_denominator: master_stream.average_frame_rate.denominator as u32,
        require_hardware: options.require_hardware_encoder,
        ..Default::default()
    };
    session.open_encoder(&enc_request)?;

    // 绑定资源与几何
    let pano_rect_device = device_of_stage(prepared.plan(), OQ101_PANO_RECT_STAGE)?;
    let cylinder_device = device_of_stage(prepared.plan(), OQ101_CYLINDER_STAGE)?;

    let mut resources = upload_oq101_clip_resources(
        &machine,
        pano_rect_device,
        &resource_root,
        &metadata.product_schema,
        K_MASTER,
        K_SLAVE,
    )?;

    attach_oq101_geometry(
        &machine,
        pano_rect_device,
        &metadata,
        &configuration,
        &mut resources,
    )?;

    if options.color_adjust && !traditional_flow {
        if options.high_precision {
            attach_high_precision_compensation(
                &machine,
                cylinder_device,
                &session,
                &mut resources,
                options.fuse_metal_post,
            )?;
        } else {
            attach_oq101_compensation(&machine, cylinder_device, &session, &mut resources)?;
        }
    }

    let binding_options = Oq101BindingOptions {
        color_adjust: options.color_adjust && !traditional_flow,
        transcode: true,
        global_rotation: options.global_rotation,
        encode_input: graph_options.encode_input,
        decode_output: graph_options.decode_output,
        seam_stage: if options.high_precision {
            K_HIGH_PRECISION_BLEND_STAGE
        } else if traditional_flow {
            K_TRADITIONAL_FLOW_STAGE
        } else {
            OQ101_AI_COMPOSE_STAGE
        },
    };

    let bindings = Oq101Bindings::create(&configuration, resources, binding_options)?;

    let frame_param = Oq101FrameParameters {
        master_row_begin: 0,
        master_row_end: 1,
        slave_row_begin: 0,
        slave_row_end: 1,
        stitch_width: (configuration.seam_height as f32) / ((configuration.seam_width / 2) as f32),
        mesh_contains_intra_frame_stabilization: true,
        cpst_source_height: configuration.input_height as i32,
        ..Oq101FrameParameters::default()
    };
    bindings.set_frame_parameters(&frame_param)?;

    for attachment in bindings.attachments() {
        session.bind_stage(attachment.stage, attachment.binding.clone())?;
    }

    if traditional_flow {
        for attachment in traditional_attachments(options.color_adjust) {
            session.bind_stage(attachment.stage, attachment.binding)?;
        }
    }

    if options.high_precision {
        let exchange = if options.color_adjust {
            high_precision_compensation_exchange(&session)
        } else {
            None
        };
        if options.color_adjust && exchange.is_none() {
            return Err(Error::new(
                domain::RUNTIME,
                ErrorCode::NotReady,
                "会话中未找到 HighPrecision 逐路光度补偿接口",
            ));
        }
        for attachment in high_precision_attachments(exchange, options.fuse_metal_post) {
            session.bind_stage(attachment.stage, attachment.binding)?;
        }
    }

    // 解码流水线与推理预取不依赖 Metal：NVDEC 路径同样受益（解码线程与拼接重叠）。
    // 预取要求第一个推理 stage 支持隔离预备——HighPrecision 的 WARP 支持；
    // 普通 AI 链的第一个推理是模型 stage（不支持预备），跳过预取只开解码流水线。
    if !options.serial {
        if options.inference_prefetch && options.high_precision {
            session.enable_inference_prefetch()?;
        }
        session.enable_decode_pipeline()?;
    }

    // 配置 MP4 封装器
    let muxer_config = MuxerConfig {
        output_path: options.output.clone(),
        overwrite_existing: options.overwrite,
        width: configuration.output_width as u32,
        height: configuration.output_height as u32,
        time_base: Rational::new(
            master_stream.time_base.numerator,
            master_stream.time_base.denominator,
        ),
        frame_rate: Rational::new(
            master_stream.average_frame_rate.numerator,
            master_stream.average_frame_rate.denominator,
        ),
        pixel_range: PixelRange::VideoRange,
        color: slave_stream.color,
        stream_format: if graph_options.encode_input == Oq101EncodeInput::P010 {
            StreamFormat::Main10Yuv420
        } else {
            StreamFormat::Main8Yuv420
        },
    };

    let audio_streams: Vec<_> = demuxer
        .info()
        .opaque_streams
        .iter()
        .filter(|s| s.media_kind == MediaKind::Audio)
        .cloned()
        .collect();
    let audio_indices: Vec<i32> = audio_streams.iter().map(|s| s.stream_index).collect();
    let mut muxer = HevcMuxer::create_with_audio(&muxer_config, &audio_streams)?;

    let progress_cb = if options.progress_every > 0 {
        let every = options.progress_every;
        // 整片导出（未指定 --frames，frame_pairs=0）时用真实视频帧数作进度总数，
        // 与 capture.frame_count 同源（每视频帧恰有一条 IMU 帧）；否则进度恒为 X/0，
        // 工作台解析成 X/1、第一帧即 100%，长任务看起来像卡死。
        let total = if options.frame_pairs > 0 {
            options.frame_pairs
        } else {
            metadata.imu_frames.len()
        };
        Some(Arc::new(move |done: usize| {
            if done % every == 0 {
                eprintln!("frame={done}/{total}");
                let _ = io::stderr().flush();
            }
        }) as Arc<dyn Fn(usize) + Send + Sync>)
    } else {
        None
    };

    let transport_options = ClipTransportOptions {
        output_path: options.output.clone(),
        overwrite_existing: options.overwrite,
        width: configuration.output_width as u32,
        height: configuration.output_height as u32,
        color: Some(slave_stream.color),
        master_camera: if swap_eyes { K_SLAVE } else { K_MASTER },
        slave_camera: if swap_eyes { K_MASTER } else { K_SLAVE },
        max_stall_rounds: 0,
        max_frame_pairs: options.frame_pairs,
        progress: progress_cb,
    };

    println!("开始搬运与拼接流水线...");
    let report = transport_clip(
        &mut demuxer,
        &mut session,
        &mut muxer,
        &audio_indices,
        &transport_options,
    )?;

    muxer.finish()?;

    println!(
        "导出完成：视频包 {}、音频包 {}、丢弃的 opaque 包 {}、出样本 {}、背压等待轮数 {}",
        report.video_packets_in,
        report.audio_packets_in,
        report.dropped_opaque_packets,
        report.samples_out,
        report.stalls
    );

    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    let options = match parse_options(&args) {
        Ok(Some(opts)) => opts,
        Ok(None) => return ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{}", e.message());
            print_usage();
            return ExitCode::from(2);
        }
    };

    match run(&options) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            // 用完整的 Display：它带上 stage、frame 与 provider 附加的上下文键值。
            // 只打 message() 会把"哪一个算子、形状差在哪"全部丢掉。
            eprintln!("导出失败：{e}");
            ExitCode::from(1)
        }
    }
}
