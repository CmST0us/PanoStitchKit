// SPDX-License-Identifier: LicenseRef-Proprietary

//! `pano-export`: 将 OSV 片段导出为全景 MP4 的端到端生产入口。
//!
//! 支持三种核心模式：
//! 1. 默认：传统光流（PISFlowAB，对齐 DJI Studio 普通拼接）；
//! 2. `--ai-flow`：内部 AI 光流（PISFlowAi）；
//! 3. `--high-precision`：高精度神经网络拼接（Apple Core ML 或 Linux `x86_64` NVIDIA CUDA）。

#![allow(clippy::print_stdout, clippy::print_stderr)]

mod single_erp_export;

use std::env;
use std::io::{self, Write};
use std::path::Path;
use std::process::ExitCode;
use std::sync::Arc;

use pano_assembly::{
    ClipTransportOptions, ColorLutStageBinding, DenoiseFrameSchedule, DenoisePackEncodeBinding,
    DenoiseStageBinding, GopEyePlan, HighPrecisionAssets, K_COLOR_LUT_STAGE, K_DENOISE_STAGE,
    K_HIGH_PRECISION_BLEND_STAGE, K_STUDIO_HOST_MODEL, K_TRADITIONAL_FLOW_STAGE, LensMode,
    LutPackEncodeBinding, Machine, MachineOptions, StudioAssets,
    attach_high_precision_compensation, attach_oq101_compensation, attach_oq101_geometry,
    build_high_precision_chain_graph, build_traditional_chain_graph, has_full_eis_timing,
    high_precision_attachments_for_session, high_precision_compensation_exchange,
    insert_color_lut_stage, insert_denoise_stage, make_oq101_geometry_sources,
    precompute_oq101_global_rotations, primary_imu_len, register_color_lut,
    register_denoise_with_lut, register_studio_with_seam_size, register_traditional,
    studio_eye_roles_swapped, traditional_attachments_with_reframe, transport_clip,
    upload_oq101_clip_resources_with_lens_mode,
};
use pano_camera_dji::{
    ClipMetadata, ColorGrade, ColorPipeline, DenoiseEngineKind, DenoiseLevel, DisplayTarget,
    FactoryLensCalibration, HdrStyle, PanoramaCalibration, read_video_metadata,
};
use pano_camera_dji::video_metadata::VideoMetadata;
use pano_container_mp4::{
    HevcMuxer, MuxerConfig, PixelRange, StreamFormat, is_supported_audio_stream,
};
use pano_container_osv::{Demuxer, MediaKind, resolve_companion_media};
use pano_contracts::{
    CameraDescriptor, CameraIntrinsics, CameraRig, CaptureDescriptor, ChannelOrder, ColorRange,
    ColorSpec, GlobalRotation3, ImageDescriptor, InteropKind, LensModel, Rect, ReframeCamera,
    ReframeInterpolation, ReframeKeyframe, ReframeProjection, ReframeTrack, ResourceDomainId,
    SampleType, Transform, VideoDecoderRequest, VideoEncoderRequest, VisibilityPlanOptions,
    capabilities, domains,
};
use pano_core::{CameraId, ClipId, Epoch, Error, ErrorCode, Result, StageId, domain};
use pano_kit::composition::{Composition, OutputIntent, Projection, RecipeId};
use pano_kit::session::Asset;
use pano_platform::BackendDeviceId;
use pano_provider_apple_coreml::CoreMlComputeUnits;
use pano_provider_apple_video::AppleEncoderPolicy;
use pano_recipe_studio::direct_reframe::Oq101ReframeSchedule;
use pano_recipe_studio::oq101_bindings::{
    Oq101BindingOptions, Oq101Bindings, Oq101FrameParameters,
};
use pano_recipe_studio::oq101_configuration::{
    Oq101ComputeBackend, Oq101MetadataFacts, Oq101Requirements, Oq101StitchMode,
    resolve_oq101_configuration,
};
use pano_recipe_studio::oq101_graph::{
    OQ101_AI_COMPOSE_STAGE, OQ101_CYLINDER_STAGE, OQ101_DIRECT_REFRAME_STAGE,
    OQ101_NV12_ENCODE_STAGE, OQ101_P010_ENCODE_STAGE, OQ101_PANO_RECT_STAGE, Oq101DecodeOutput,
    Oq101EncodeInput, Oq101GraphOptions, Oq101ReframeOptions, build_oq101_stage_graph,
};
use pano_runtime::{ExecutionPlan, ExecutionPolicy};

const K_MASTER: CameraId = CameraId::new(1);
const K_SLAVE: CameraId = CameraId::new(2);

#[derive(Clone, Copy)]
enum EncoderPolicy {
    Default,
    Speed,
    Realtime,
    SpeedRealtime,
}

#[allow(clippy::struct_excessive_bools)]
struct Options {
    input: String,
    output: String,
    resource_root: String,
    rknn_model: String,
    coreml_model: String,
    high_precision: bool,
    ai_flow: bool,
    smart_stitch: bool,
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
    vibration_compensation: bool,
    host_only: bool,
    no_cuda: bool,
    gpu_p010_input: bool,
    force_nv12: bool,
    force_10bit: bool,
    serial: bool,
    cpu_compensation: bool,
    cpu_compensation_statistics: bool,
    require_hardware_encoder: bool,
    overwrite: bool,
    allow_host_transfer: bool,
    bitrate: u32,
    encoder_policy: EncoderPolicy,
    output_width: usize,
    output_height: usize,
    seam_width: usize,
    fisheye_size: usize,
    frame_pairs: usize,
    progress_every: usize,
    viewport: bool,
    source_viewport: bool,
    reframe: bool,
    reframe_yaw_deg: f32,
    reframe_pitch_deg: f32,
    reframe_roll_deg: f32,
    reframe_fov_deg: f32,
    reframe_projection: ReframeProjection,
    reframe_keyframes: String,
    no_gop_skip: bool,
    lens_mode: LensMode,
    color_lut: String,
    grade: ColorGrade,
    hdr_enhance: bool,
    output_display: Option<DisplayTarget>,
    hdr_style: HdrStyle,
    software_sdr: bool,
    decoder_output: Option<ColorSpec>,
    studio_log_rgb: bool,
    denoise: DenoiseLevel,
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
            smart_stitch: false,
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
            vibration_compensation: false,
            host_only: false,
            no_cuda: false,
            gpu_p010_input: false,
            force_nv12: false,
            force_10bit: false,
            serial: false,
            cpu_compensation: false,
            cpu_compensation_statistics: false,
            require_hardware_encoder: true,
            overwrite: false,
            allow_host_transfer: true,
            bitrate: 60_000_000,
            encoder_policy: EncoderPolicy::Default,
            output_width: 0,
            output_height: 0,
            seam_width: 0,
            fisheye_size: 0,
            frame_pairs: 0,
            progress_every: 0,
            viewport: false,
            source_viewport: false,
            reframe: false,
            reframe_yaw_deg: 0.0,
            reframe_pitch_deg: 0.0,
            reframe_roll_deg: 0.0,
            reframe_fov_deg: 90.0,
            reframe_projection: ReframeProjection::Natural,
            reframe_keyframes: String::new(),
            no_gop_skip: false,
            lens_mode: LensMode::Auto,
            color_lut: String::new(),
            grade: ColorGrade::default(),
            hdr_enhance: false,
            output_display: None,
            hdr_style: HdrStyle::default(),
            software_sdr: false,
            decoder_output: None,
            studio_log_rgb: false,
            denoise: DenoiseLevel::Off,
        }
    }
}

fn print_usage() {
    println!(
        "用法：pano-export <输入.osv> <输出.mp4> --resources <DIR> [选项]\n\n\
        选项：\n  \
        --resources DIR     已提取的算法资源根（遮罩、标定及可选模型）。\n  \
        --lens-mode MODE    镜头与拼接距离模式：auto / default / far / lens-protector /\n                      underwater / above-water / 0.7m / 0.9m / 1.1m / 1.25m / 1.4m / 1.6m\n  \
        --output-color SPACE   source / rec709 / hlg / pq1000 / pq2000 / pq4000（Studio 工程输出）\n  \
        --hdr-style STYLE    bright / accurate / professional（SDR 转 HDR，默认 bright）\n  \
        --hdr-enhance        Studio 场景自适应 SDR → BT.2020/PQ（Apple Silicon，10-bit）\n  \
        --grade EV,C,S,K    工作台调色（曝光、对比度%、饱和度%、色温 K）\n  \
        --color-lut SPEC    色彩恢复或 3D LUT：auto / none / dlog-m / dlog / dlog-mavic3 / dlog2 / hlg / pq / <路径.cube>\n  \
        --denoise LEVEL     视频空时域降噪：off / light（轻度） / basic（标准），默认 off\n  \
        --rknn-model FILE    RK3588 上的 NPU 模型（.rknn）\n  \
        --coreml-model DIR   macOS 上的 Core ML 模型包（.mlmodelc）\n  \
        --ai-flow           显式使用内部 AI 光流链（PISFlowAi）\n  \
        --smart-stitch       Studio 1.2.41 分层智能拼接（Apple Silicon）\n  \
        --high-precision     走高精度链（原版 Core ML 模型包，支持 Apple 和 Linux x86_64 NVIDIA）\n  \
        --reframe            启用 DirectReframe 取景直出与按需拼接（跳过整幅 8K ERP）\n  \
        --reframe-yaw DEG    虚拟相机偏航角（度，默认 0）\n  \
        --reframe-pitch DEG  虚拟相机俯仰角（度，默认 0）\n  \
        --reframe-roll DEG   虚拟相机滚转角（度，默认 0）\n  \
        --reframe-fov DEG    虚拟相机垂直视场角（度，默认 90）\n  \
        --reframe-projection <natural|linear|perspective|equidistant|stereographic> 取景投影（默认 natural 自动平衡畸变与防拉伸）\n  \
        --reframe-keyframes SPEC 关键帧轨道 frame:yaw:pitch:roll:fov[;...]\n  \
        --no-gop-skip        关闭 GOP 级单目解码跳过（诊断对比用）\n  \
        --no-color-adjust    不做逐列颜色补偿（默认启用）\n  \
        --no-global-rotation 不做 Cylinder 之后那一步全局旋转（诊断用）\n  \
        --vibration-compensation 对刚性机位启用额外的重力漂移校正\n  \
        --host-only          不用 GPU，整条链跑在主机域上（诊断用）\n  \
        --gpu-p010-input     Linux 普通/AI 实验路径：上传 P010 并在 GLES 转色（像素可能有差异）\n  \
        --no-cuda            不探测 NVIDIA CUDA/NVDEC/NVENC 后端\n  \
        --nv12               强制 8-bit NV12/Main 出口（默认跟随源位深）\n  \
        --10bit              强制 10-bit P010/Main10 出口（默认跟随源位深）\n  \
        --allow-software     允许软件编码器（默认要求硬件加速）\n  \
        --overwrite          覆盖已存在的输出文件\n  \
        --deny-host-transfer 不允许经由主机内存连接两个资源域\n  \
        --encoder-policy P   macOS 编码策略: default / speed / realtime / speed-realtime\n  \
        --bitrate BPS        平均码率，默认 60000000\n  \
        --output WxH         输出尺寸（全景默认由元数据推导；--reframe 默认 1920x1080）\n  \
        --fisheye-size N     普通 GLES 模式：解码后把每眼缩放到 NxN 再拼接\n  \
        --seam-width N       AI 重叠带宽度（960/1920/3840/7680），0 = 沿用源\n  \
        --unbatched-metal    逐阶段提交旋转与 P010\n  \
        --flow-resample-gather 实验性 NNFlow 大批量采样改写\n  \
        --cpu-compensation-statistics 普通拼接仅统计扫描用 CPU\n  \
        --inference-prefetch 跨帧预处理与 NN 推理流水线\n  \
        --fuse-metal-post    在 Metal 融合阶段计算 Cylinder 补偿表\n  \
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
        --preview-viewport   输出路径用 -，连续发送 960x480 RGBA8 预览到 stdout\n  \
        --progress-every N   每 N 帧报一次进度到 stderr\n  \
        -h, --help           显示此帮助信息"
    );
}

pub(crate) fn parse_reframe_keyframes(
    spec: &str,
    projection: ReframeProjection,
) -> Result<ReframeTrack> {
    let trimmed = spec.trim();
    let (interp, body) = if let Some(rest) = trimmed.strip_prefix("linear;") {
        (ReframeInterpolation::Linear, rest)
    } else {
        (ReframeInterpolation::Smooth, trimmed)
    };
    let mut keyframes = Vec::new();
    for entry in body.split(';').filter(|s| !s.trim().is_empty()) {
        let parts: Vec<&str> = entry.split(':').collect();
        if parts.len() != 5 && parts.len() != 6 {
            return Err(Error::new(
                domain::RUNTIME,
                ErrorCode::InvalidArgument,
                format!("无效的关键帧项 `{entry}`，应为 frame:yaw:pitch:roll:fov"),
            ));
        }
        let parse_f32 = |text: &str, label: &str| -> Result<f32> {
            text.trim().parse::<f32>().map_err(|_| {
                Error::new(
                    domain::RUNTIME,
                    ErrorCode::InvalidArgument,
                    format!("关键帧 `{entry}` 的 {label} 不是有效浮点数"),
                )
            })
        };
        let frame = parts[0].trim().parse::<u64>().map_err(|_| {
            Error::new(
                domain::RUNTIME,
                ErrorCode::InvalidArgument,
                format!("关键帧 `{entry}` 的帧号无效"),
            )
        })?;
        let (kf_proj, kf_eyez) = if parts.len() == 6 {
            let ez = parse_f32(parts[5], "eyez")?;
            let p = if projection == ReframeProjection::Equidistant {
                ReframeProjection::Equidistant
            } else {
                ReframeProjection::Perspective
            };
            (p, ez)
        } else {
            (projection, 0.0)
        };
        let camera = ReframeCamera {
            yaw_deg: parse_f32(parts[1], "yaw")?,
            pitch_deg: parse_f32(parts[2], "pitch")?,
            roll_deg: parse_f32(parts[3], "roll")?,
            fov_deg: parse_f32(parts[4], "fov")?,
            projection: kf_proj,
            eyez: kf_eyez,
        };
        keyframes.push(ReframeKeyframe { frame, camera });
    }
    ReframeTrack::from_keyframes(keyframes, interp)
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
            "--preview-viewport" => options.viewport = true,
            "--preview-source" => {
                options.viewport = true;
                options.source_viewport = true;
            }
            "--resources" => options.resource_root = next()?,
            "--lens-mode" => {
                let m = next()?;
                options.lens_mode = LensMode::parse_cli(&m).ok_or_else(|| {
                    Error::new(
                        domain::RUNTIME,
                        ErrorCode::InvalidArgument,
                        "--lens-mode 仅支持 auto / default / far / lens-protector / underwater / above-water / 0.7m..1.6m",
                    )
                })?;
            }
            "--output-color" => {
                options.output_display = match next()?.to_ascii_lowercase().as_str() {
                    "source" => None,
                    "rec709" => Some(DisplayTarget::Rec709),
                    "hlg" => Some(DisplayTarget::Hlg),
                    "pq1000" => Some(DisplayTarget::Pq1000),
                    "pq2000" => Some(DisplayTarget::Pq2000),
                    "pq" | "pq4000" => Some(DisplayTarget::Pq4000),
                    _ => {
                        return Err(Error::new(
                            domain::CONTRACTS,
                            ErrorCode::InvalidArgument,
                            "未知输出色彩空间",
                        ));
                    }
                };
            }
            "--hdr-style" => {
                options.hdr_style = match next()?.as_str() {
                    "bright" => HdrStyle::Bright,
                    "accurate" => HdrStyle::Accurate,
                    "professional" => HdrStyle::Professional,
                    _ => {
                        return Err(Error::new(
                            domain::CONTRACTS,
                            ErrorCode::InvalidArgument,
                            "未知 SDR 转 HDR 风格",
                        ));
                    }
                }
            }
            "--hdr-enhance" => options.hdr_enhance = true,
            "--grade" => {
                let values = next()?;
                let v: Vec<f32> = values
                    .split(',')
                    .map(str::parse)
                    .collect::<std::result::Result<_, _>>()
                    .map_err(|_| {
                        Error::new(
                            domain::RUNTIME,
                            ErrorCode::InvalidArgument,
                            "调色参数必须为四个数字",
                        )
                    })?;
                let [exposure, contrast, saturation, temperature] = v[..] else {
                    return Err(Error::new(
                        domain::RUNTIME,
                        ErrorCode::InvalidArgument,
                        "--grade 需要 EV,对比度%,饱和度%,色温K",
                    ));
                };
                options.grade = ColorGrade {
                    exposure,
                    contrast,
                    saturation,
                    temperature,
                };
                options.grade.validate()?;
            }
            "--color-lut" => {
                options.color_lut = next()?;
            }
            "--denoise" => {
                let d = next()?;
                options.denoise = DenoiseLevel::parse_cli(&d).ok_or_else(|| {
                    Error::new(
                        domain::RUNTIME,
                        ErrorCode::InvalidArgument,
                        "--denoise 仅支持 off / light / basic",
                    )
                })?;
            }
            "--rknn-model" => options.rknn_model = next()?,
            "--coreml-model" => options.coreml_model = next()?,
            "--smart-stitch" => options.smart_stitch = true,
            "--ai-flow" => options.ai_flow = true,
            "--high-precision" => options.high_precision = true,
            "--reframe" => options.reframe = true,
            "--reframe-yaw" => {
                options.reframe = true;
                let s = next()?;
                options.reframe_yaw_deg = s.parse::<f32>().map_err(|_| {
                    Error::new(
                        domain::RUNTIME,
                        ErrorCode::InvalidArgument,
                        "无效的 --reframe-yaw 参数",
                    )
                })?;
            }
            "--reframe-pitch" => {
                options.reframe = true;
                let s = next()?;
                options.reframe_pitch_deg = s.parse::<f32>().map_err(|_| {
                    Error::new(
                        domain::RUNTIME,
                        ErrorCode::InvalidArgument,
                        "无效的 --reframe-pitch 参数",
                    )
                })?;
            }
            "--reframe-roll" => {
                options.reframe = true;
                let s = next()?;
                options.reframe_roll_deg = s.parse::<f32>().map_err(|_| {
                    Error::new(
                        domain::RUNTIME,
                        ErrorCode::InvalidArgument,
                        "无效的 --reframe-roll 参数",
                    )
                })?;
            }
            "--reframe-fov" => {
                options.reframe = true;
                let s = next()?;
                let fov = s.parse::<f32>().map_err(|_| {
                    Error::new(
                        domain::RUNTIME,
                        ErrorCode::InvalidArgument,
                        "无效的 --reframe-fov 参数",
                    )
                })?;
                if !(1.0..=175.0).contains(&fov) {
                    return Err(Error::new(
                        domain::RUNTIME,
                        ErrorCode::InvalidArgument,
                        "--reframe-fov 必须在 1 到 175 度之间",
                    ));
                }
                options.reframe_fov_deg = fov;
            }
            "--reframe-projection" => {
                options.reframe = true;
                let p = next()?;
                options.reframe_projection = match p.as_str() {
                    "natural" | "auto" => ReframeProjection::Natural,
                    "linear" | "dewarp" => ReframeProjection::Linear,
                    "perspective" | "rectilinear" => ReframeProjection::Perspective,
                    "equidistant" | "fisheye" => ReframeProjection::Equidistant,
                    "stereographic" | "planet" => ReframeProjection::Stereographic,
                    _ => {
                        return Err(Error::new(
                            domain::RUNTIME,
                            ErrorCode::InvalidArgument,
                            "--reframe-projection 仅支持 natural、linear、perspective、equidistant 或 stereographic",
                        ));
                    }
                };
            }
            "--reframe-keyframes" => {
                options.reframe = true;
                options.reframe_keyframes = next()?;
            }
            "--no-gop-skip" => options.no_gop_skip = true,
            "--no-color-adjust" => options.color_adjust = false,
            "--no-global-rotation" => options.global_rotation = false,
            "--vibration-compensation" => options.vibration_compensation = true,
            "--host-only" => options.host_only = true,
            "--gpu-p010-input" => options.gpu_p010_input = true,
            "--no-cuda" => options.no_cuda = true,
            "--nv12" => {
                options.force_nv12 = true;
                options.force_10bit = false;
            }
            "--10bit" => {
                options.force_10bit = true;
                options.force_nv12 = false;
            }
            "--allow-software" => options.require_hardware_encoder = false,
            "--overwrite" => options.overwrite = true,
            "--deny-host-transfer" => options.allow_host_transfer = false,
            "--encoder-policy" => {
                let p = next()?;
                options.encoder_policy = match p.as_str() {
                    "default" => EncoderPolicy::Default,
                    "speed" => EncoderPolicy::Speed,
                    "realtime" => EncoderPolicy::Realtime,
                    "speed-realtime" => EncoderPolicy::SpeedRealtime,
                    _ => {
                        return Err(Error::new(
                            domain::RUNTIME,
                            ErrorCode::InvalidArgument,
                            format!("未知的编码器策略：{p}"),
                        ));
                    }
                };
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
    if [
        options.ai_flow,
        options.high_precision,
        options.smart_stitch,
    ]
    .into_iter()
    .filter(|mode| *mode)
    .count()
        > 1
    {
        return Err(Error::new(
            domain::RUNTIME,
            ErrorCode::InvalidArgument,
            "--ai-flow、--high-precision 和 --smart-stitch 只能选择一种",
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
    if options.viewport && positional[1] != "-" {
        return Err(Error::new(
            domain::RUNTIME,
            ErrorCode::InvalidArgument,
            "预览输出路径须为 -",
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
        allow_static_fallback: true,
    }
}

pub(crate) fn semi_planar(width: usize, height: usize, bits: u8, color: ColorSpec) -> ImageDescriptor {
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

fn is_hdr(color: ColorSpec) -> bool {
    matches!(
        color.transfer,
        pano_contracts::TransferFunction::Hlg | pano_contracts::TransferFunction::Pq
    )
}

fn preview_color(
    options: &Options,
    lut: Option<&pano_camera_dji::CubeLut3D>,
    signal: ColorSpec,
) -> Result<pano_recipe_studio::display_preview::PreviewColor> {
    use pano_recipe_studio::display_preview::PreviewColor;
    if options.source_viewport {
        return Ok(PreviewColor::Static(None));
    }
    PreviewColor::new(
        std::path::Path::new(&options.resource_root),
        lut,
        signal,
        options.output_display,
        options.hdr_enhance,
        options.software_sdr && options.output_display.is_none(),
    )
}

fn encoded_color(options: &Options, working: ColorSpec) -> Result<ColorSpec> {
    use pano_contracts::{ColorPrimaries, TransferFunction};
    if options.force_nv12 && is_hdr(working) {
        return Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::InvalidArgument,
            "HLG/PQ 导出需要 10-bit P010，请移除 --nv12",
        ));
    }
    if !options.hdr_enhance {
        return Ok(working);
    }
    if options.force_nv12
        || options.host_only
        || working.primaries != ColorPrimaries::Bt709
        || working.transfer != TransferFunction::Bt709
    {
        return Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::InvalidArgument,
            "HDR 增强需要 Rec.709 SDR 输入及 10-bit Metal 输出",
        ));
    }
    Ok(options
        .output_display
        .unwrap_or(DisplayTarget::Pq4000)
        .color())
}

fn resolve_color(
    options: &mut Options,
    meta: Option<&VideoMetadata>,
    source: ColorSpec,
    sample_entry: &str,
) -> Result<ColorPipeline> {
    if options.hdr_enhance && options.output_display.is_some() {
        return Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::InvalidArgument,
            "HDR 增强直接输出 PQ，请仅选择一种输出变换",
        ));
    }
    let spec = if options.color_lut.is_empty()
        && (options.output_display.is_some() || options.hdr_enhance)
        && meta.and_then(VideoMetadata::color_mode).is_some_and(|m| {
            matches!(
                m,
                pano_camera_dji::ColorMode::DLogM
                    | pano_camera_dji::ColorMode::DLog
                    | pano_camera_dji::ColorMode::DLog2
                    | pano_camera_dji::ColorMode::DCinelike
            )
        }) {
        "auto"
    } else {
        &options.color_lut
    };
    options.software_sdr = sample_entry == "hev1";
    let recovery = spec.trim().to_ascii_lowercase();
    let wants_pq_recovery = matches!(recovery.as_str(), "auto" | "pq")
        || (matches!(recovery.as_str(), "" | "off" | "none")
            && options.output_display == Some(DisplayTarget::Rec709));
    let native_pq = cfg!(target_os = "macos")
        && sample_entry == "hvc1"
        && source.transfer == pano_contracts::TransferFunction::Pq
        && source.matrix == pano_contracts::ColorMatrix::Bt2020Ncl
        && source.primaries == pano_contracts::ColorPrimaries::Bt2020
        && wants_pq_recovery
        && !options.source_viewport;
    options.decoder_output = native_pq.then(|| DisplayTarget::Rec709.color());
    let mode = meta.and_then(VideoMetadata::color_mode);
    let product = meta.map_or("", |m| m.clip.product_name.as_str());
    options.studio_log_rgb = sample_entry == "hvc1"
        && !options.source_viewport
        && DisplayTarget::from_signal(source).ok() == Some(DisplayTarget::Rec709)
        && source.matrix == pano_contracts::ColorMatrix::Bt709
        && pano_camera_dji::ColorTransferPreset::for_clip(spec, mode, source, product)
            .is_some_and(pano_camera_dji::ColorTransferPreset::uses_log_working_rgb);
    let pipeline = ColorPipeline::resolve_for_camera(
        if native_pq { "none" } else { spec },
        mode,
        meta.is_some_and(VideoMetadata::is_avata_360),
        options.decoder_output.unwrap_or(source),
        options.grade,
        options.software_sdr,
        product,
    )?;
    if let Some(target) = options.output_display {
        if options.hdr_style.needs_neural(pipeline.output, target) {
            options.hdr_enhance = true;
            return Ok(pipeline);
        }
        pipeline.to_display_with_style(target, options.hdr_style)
    } else {
        Ok(pipeline)
    }
}

fn synthesize_lrf_self_metadata(width: u32, height: u32) -> VideoMetadata {
    use pano_core::math::Quaternion;
    let w16 = width.min(u32::from(u16::MAX)) as u16;
    let h16 = height.min(u32::from(u16::MAX)) as u16;
    let make_lens = |yaw: f64| FactoryLensCalibration {
        fx: f64::from(width) * 0.305,
        fy: f64::from(height) * 0.305,
        cx: f64::from(width) * 0.5,
        cy: f64::from(height) * 0.5,
        xi: 0.0,
        radial: [0.0; 10],
        radial_count: 5,
        tangential: [0.0; 2],
        tangential_count: 2,
        yaw,
        pitch: 0.0,
        roll: 0.0,
        image_width: w16,
        image_height: h16,
        camera_extrinsic: Quaternion::new(0.0, 0.0, 0.0, 1.0),
        camera_imu_extrinsic: Quaternion::new(0.0, 0.0, 0.0, 1.0),
        calibration_temperature: 25,
        ..FactoryLensCalibration::default()
    };
    VideoMetadata {
        product_schema: "oq101".to_string(),
        clip: ClipMetadata {
            product_name: "Osmo 360".to_string(),
            sensor_width: Some(width),
            sensor_height: Some(height),
            ..ClipMetadata::default()
        },
        calibration: Some(PanoramaCalibration {
            master: make_lens(0.0),
            slave: make_lens(180.0),
            ..PanoramaCalibration::default()
        }),
        ..VideoMetadata::default()
    }
}

fn export_machine_options(options: &Options) -> MachineOptions {
    let apple_encoder_policy = AppleEncoderPolicy {
        prioritize_speed_over_quality: matches!(
            options.encoder_policy,
            EncoderPolicy::Speed | EncoderPolicy::SpeedRealtime
        ),
        studio_sdr10: cfg!(target_os = "macos")
            && matches!(
                options.encoder_policy,
                EncoderPolicy::Default | EncoderPolicy::Speed
            )
            && options.require_hardware_encoder
            && !options.viewport,
        ..Default::default()
    };
    MachineOptions {
        enable_gpu: !options.host_only,
        enable_hardware_codec: options.require_hardware_encoder,
        enable_cuda: !options.no_cuda && !options.host_only,
        apple_encoder_policy,
        ..Default::default()
    }
}

fn run(options: &mut Options) -> Result<()> {
    macro_rules! report {
        ($($arg:tt)*) => { if options.viewport { eprintln!($($arg)*); } else { println!($($arg)*); } }
    }
    report!("打开输入文件：{}", options.input);
    let companion = resolve_companion_media(Path::new(&options.input), None);
    let Ok(mut demuxer) = Demuxer::open(&options.input) else {
        if options.smart_stitch {
            report!("单视频轨导出跳过双目智能增强拼接");
        }
        let opt_meta = read_video_metadata(&companion.metadata_path).ok();
        return single_erp_export::run_single_stream_export(options, opt_meta.as_ref());
    };

    if options.resource_root.is_empty() {
        return Err(Error::new(
            domain::RUNTIME,
            ErrorCode::InvalidArgument,
            "双目鱼眼拼接需要提供 --resources <算法资源根目录>",
        ));
    }

    let eye_w = demuxer.info().camera_streams[0].width;
    let eye_h = demuxer.info().camera_streams[0].height;
    let metadata_source_path = companion.metadata_path.clone();
    let is_lrf_standalone = companion.is_lrf_standalone;

    let machine_options = export_machine_options(options);

    // Metadata parsing is independent of driver probing. Keep EGL on the render thread.
    let (mut metadata, mut machine) = std::thread::scope(|scope| -> Result<_> {
        let metadata = scope.spawn(move || match read_video_metadata(&metadata_source_path) {
            Ok(m) => Ok(m),
            Err(_) if is_lrf_standalone => Ok(synthesize_lrf_self_metadata(eye_w, eye_h)),
            Err(e) => Err(e),
        });
        let machine = Machine::probe(machine_options)?;
        let metadata = metadata.join().map_err(|_| {
            Error::new(
                domain::RUNTIME,
                ErrorCode::InternalError,
                "素材元数据线程异常退出",
            )
        })??;
        Ok((metadata, machine))
    })?;

    let target_slot = options.lens_mode.resolve_calibration_slot(&metadata);
    let applied_slot = metadata.select_calibration_slot(target_slot);
    let effective_mask_mode = options.lens_mode.effective_mask_mode(&metadata);
    if let Some(slot) = applied_slot {
        let color_label = metadata
            .color_mode()
            .map_or("Rec.709", |cm| cm.display_name());
        report!(
            "光学标定槽位：{}（遮罩模式：{}，色彩模式：{}）",
            slot.as_str(),
            effective_mask_mode.as_cli_str(),
            color_label
        );
    }

    // 资源根规范化为绝对路径：高精度 CoreML 用相对路径加载 `.mlmodelc` 会失败
    // （per-session 工厂造不出实例）。传统资源内部虽会 canonicalize，模型目录不会。
    let resource_root = std::fs::canonicalize(&options.resource_root).map_or_else(
        |_| options.resource_root.clone(),
        |p| p.to_string_lossy().into_owned(),
    );

    let slave_stream = demuxer.info().camera_streams[0].clone();
    let master_stream = demuxer.info().camera_streams[1].clone();

    let color = resolve_color(
        options,
        Some(&metadata),
        slave_stream.color,
        &slave_stream.codec_tag_fourcc,
    )?;
    let output_color = encoded_color(options, color.output)?;
    let active_lut = color.lut.map(Arc::new);

    let swap_eyes = studio_eye_roles_swapped(&metadata.product_schema);
    let facts = facts_of(&metadata);

    let stitch_mode = if options.smart_stitch {
        Oq101StitchMode::SmartStitch
    } else if options.high_precision {
        Oq101StitchMode::HighPrecision
    } else if options.ai_flow {
        Oq101StitchMode::AiFlow
    } else {
        Oq101StitchMode::TraditionalFlow
    };

    let requirements = Oq101Requirements {
        input_width: master_stream.width as usize,
        input_height: master_stream.height as usize,
        // 取景模式输出非 2:1 比例（如 16:9），配置解析阶段保留源全景默认尺寸以得出正确接缝几何。
        output_width: if options.reframe {
            0
        } else {
            options.output_width
        },
        output_height: if options.reframe {
            0
        } else {
            options.output_height
        },
        stitch_mode,
        vibration_compensation: options.vibration_compensation,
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

    let (effective_output_width, effective_output_height) = if options.reframe {
        let w = if options.output_width != 0 {
            options.output_width
        } else {
            1920
        };
        let h = if options.output_height != 0 {
            options.output_height
        } else {
            1080
        };
        if w % 2 != 0 || h % 2 != 0 {
            return Err(Error::new(
                domain::RUNTIME,
                ErrorCode::InvalidArgument,
                "DirectReframe 输出宽高必须为偶数",
            ));
        }
        (w, h)
    } else {
        (configuration.output_width, configuration.output_height)
    };

    report!(
        "解析配置：输入={}x{} 输出={}x{} seam={}x{}{}",
        configuration.input_width,
        configuration.input_height,
        effective_output_width,
        effective_output_height,
        configuration.seam_width,
        configuration.seam_height,
        if options.reframe {
            "（DirectReframe 模式）"
        } else {
            ""
        }
    );

    // 探测硬件机器
    // 注册 studio 配方
    let assets = StudioAssets {
        resource_root: resource_root.clone(),
        rknn_model: options.rknn_model.clone(),
        coreml_model_directory: if cfg!(target_os = "macos")
            && options.ai_flow
            && !options.host_only
            && options.coreml_model.is_empty()
        {
            pano_recipe_studio::resources::resolve_studio_ordinary_model(&resource_root)
                .unwrap_or_default()
        } else {
            options.coreml_model.clone()
        },
        enable_ai_flow: options.ai_flow,
        fisheye_size: configuration.input_width as u32,
        gpu_compensation: !options.cpu_compensation && !options.host_only,
        gpu_ordinary_images: !options.cpu_ordinary_images && !options.host_only,
        batch_metal_commands: !options.unbatched_metal,
        resident_ordinary_images: !options.host_ordinary_stages,
        gpu_p010_input: options.gpu_p010_input && !options.high_precision,
        gpu_compensation_statistics: !options.cpu_compensation_statistics && !options.host_only,
    };
    register_studio_with_seam_size(
        &mut machine,
        &assets,
        Some((configuration.seam_width, configuration.seam_height)),
    )?;
    let metal_lut_available = if let Some(lut) = &active_lut {
        register_color_lut(&mut machine, Arc::clone(lut), !options.host_only)?
    } else {
        false
    };

    let hp_assets = options.high_precision.then(|| HighPrecisionAssets {
        model_root: if options.coreml_model.is_empty() {
            format!("{resource_root}/ml_fis.framework/Resources/model")
        } else {
            options.coreml_model.clone()
        },
        band_width: configuration.seam_width,
        band_height: configuration.seam_height,
        // Metal 配置只对 Apple 生效。Linux 的 CUDA 纹理链在图装配时选择。
        metal_preparation: cfg!(target_vendor = "apple") && !options.cpu_preparation,
        metal_tensor_io: cfg!(target_vendor = "apple") && !options.cpu_model_io,
        flow_units: options.flow_units,
        overlap_model_preparation: cfg!(target_vendor = "apple")
            && !options.serial_model_preparation,
        native_metal_post: cfg!(target_vendor = "apple") && options.native_metal_post,
        gather_flow_resamples: options.gather_flow_resamples,
    });

    let traditional_flow = !options.ai_flow && !options.high_precision && !options.smart_stitch;
    let traditional_columns = cfg!(target_os = "macos")
        && traditional_flow
        && options.color_adjust
        && !options.reframe
        && !options.viewport
        && !options.host_only;
    if options.smart_stitch {
        pano_assembly::phase3::register(
            &mut machine,
            resource_root.clone().into(),
            options.color_adjust,
        )?;
    }
    if traditional_flow {
        register_traditional(&mut machine)?;
    }

    let has_eis = has_full_eis_timing(&metadata);
    let primary_imu_count = primary_imu_len(&metadata);
    let effective_global_rotation = options.global_rotation && has_eis;
    if !has_eis {
        report!("提示：素材缺少完整 IMU/EIS 时序，回退到静态出厂标定几何（跳过动态增稳）");
    }

    let source_bits = if options.decoder_output.is_some() {
        10
    } else {
        slave_stream.bit_depth()
    };
    let fps_reduced = master_stream.average_frame_rate.reduced();
    let (fps_num, fps_den) = if fps_reduced.numerator > 0 && fps_reduced.denominator > 0 {
        (fps_reduced.numerator as u32, fps_reduced.denominator as u32)
    } else {
        (30, 1)
    };

    // 探问编码器与解码器
    let mut graph_options = Oq101GraphOptions {
        transcode: true,
        color_adjust: options.color_adjust,
        global_rotation: effective_global_rotation,
        color: options.decoder_output.unwrap_or(slave_stream.color),
        output_color: Some(output_color),
        decode_bits_per_sample: source_bits,
        ..Default::default()
    };

    let p010_desc = semi_planar(
        effective_output_width,
        effective_output_height,
        10,
        output_color,
    );
    let nv12_desc = semi_planar(
        effective_output_width,
        effective_output_height,
        8,
        output_color,
    );

    let mut check_encoder = |desc: &ImageDescriptor, input_domain| -> bool {
        let probe = VideoEncoderRequest {
            codec: "hevc".to_string(),
            input: *desc,
            input_domain,
            average_bitrate: options.bitrate,
            frame_rate_numerator: fps_num,
            frame_rate_denominator: fps_den,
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

    let prefer_10bit = crate::is_hdr(output_color)
        || options.force_10bit
        || (!options.force_nv12 && source_bits >= 10);
    if options.viewport {
        graph_options.encode_input = if prefer_10bit {
            Oq101EncodeInput::P010
        } else {
            Oq101EncodeInput::Nv12
        };
    } else if prefer_10bit {
        if check_encoder(&p010_desc, domains::HOST) {
            graph_options.encode_input = Oq101EncodeInput::P010;
        } else if !crate::is_hdr(output_color) && check_encoder(&nv12_desc, domains::HOST) {
            graph_options.encode_input = Oq101EncodeInput::Nv12;
            report!("编码器不接受 P010 输入，出口降级为 NV12 (8-bit)");
        } else {
            return Err(Error::new(
                domain::RUNTIME,
                ErrorCode::Unsupported,
                "当前机器没有编码器接受 P010 或 NV12 格式",
            ));
        }
    } else if check_encoder(&nv12_desc, domains::HOST) {
        graph_options.encode_input = Oq101EncodeInput::Nv12;
    } else if check_encoder(&p010_desc, domains::HOST) {
        graph_options.encode_input = Oq101EncodeInput::P010;
        report!("编码器不接受 NV12 输入，出口升级为 P010 (10-bit)");
    } else {
        return Err(Error::new(
            domain::RUNTIME,
            ErrorCode::Unsupported,
            "当前机器没有编码器接受 NV12 或 P010 格式",
        ));
    }

    #[cfg(target_os = "linux")]
    let gpu_output = !options.viewport
        && graph_options.encode_input == Oq101EncodeInput::P010
        && check_encoder(&p010_desc, pano_assembly::p010_output::CUDA_DOMAIN)
        && machine
            .registry_ref()
            .registrations()
            .iter()
            .any(|provider| provider.id == pano_assembly::p010_output::KERNEL);
    let mut decode_domain = domains::HOST;
    let studio_rgb10_eyes = cfg!(target_os = "macos")
        && !options.host_only
        && !options.reframe
        && !options.viewport
        && options.decoder_output.is_none()
        && [&master_stream, &slave_stream]
            .iter()
            .all(|s| s.bit_depth() == 10 && s.color == DisplayTarget::Rec709.color());
    #[cfg(target_os = "linux")]
    let resident_input = !assets.gpu_p010_input
        && machine
            .registry_ref()
            .registrations()
            .iter()
            .any(|provider| provider.id == pano_assembly::p010_input::KERNEL);
    let mut check_decoder_domain = |target_domain: ResourceDomainId, hvcc: &[u8]| -> bool {
        let probe = VideoDecoderRequest {
            codec: "hevc".to_string(),
            configuration: hvcc.to_vec(),
            output_domain: target_domain,
            color: slave_stream.color,
            output_color: options.decoder_output,
            packed_rgb10: studio_rgb10_eyes && target_domain == pano_provider_metal::METAL_DOMAIN,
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

    if check_decoder_domain(pano_provider_metal::METAL_DOMAIN, &slave_stream.hvcc) {
        decode_domain = pano_provider_metal::METAL_DOMAIN;
    } else if check_decoder_domain(pano_interop_dmabuf::DMABUF_DOMAIN, &slave_stream.hvcc) {
        decode_domain = pano_interop_dmabuf::DMABUF_DOMAIN;
    }

    #[cfg(target_os = "linux")]
    if decode_domain == domains::HOST
        && resident_input
        && [&master_stream.hvcc, &slave_stream.hvcc]
            .iter()
            .all(|hvcc| check_decoder_domain(pano_assembly::p010_output::CUDA_DOMAIN, hvcc))
    {
        decode_domain = pano_assembly::p010_output::CUDA_DOMAIN;
    }
    graph_options.decode_domain = decode_domain;
    if studio_rgb10_eyes && decode_domain == pano_provider_metal::METAL_DOMAIN {
        graph_options.decode_output = Oq101DecodeOutput::NativeMetalRgb10;
    } else if decode_domain == pano_interop_dmabuf::DMABUF_DOMAIN {
        graph_options.decode_output = Oq101DecodeOutput::NativeDmaBuf;
        report!("解码走零拷贝 DMA-BUF 直接输入 PanoRect");
    } else if options.reframe
        && !options.host_only
        && decode_domain == pano_provider_metal::METAL_DOMAIN
    {
        graph_options.decode_output = Oq101DecodeOutput::NativeMetalP010;
        let fmt_label = if source_bits == 8 { "NV12" } else { "P010" };
        report!("DirectReframe 启用 Apple Metal 零拷贝原生 {fmt_label}（跳过 {fmt_label}→RGBA16Float 展开）");
    }

    let denoise_active = options.denoise != DenoiseLevel::Off && !options.viewport;
    let direct_p010_output = options.reframe
        && !options.hdr_enhance
        && active_lut.is_none()
        && !denoise_active
        && cfg!(target_vendor = "apple")
        && !options.host_only
        && !options.viewport
        && matches!(
            graph_options.encode_input,
            Oq101EncodeInput::P010 | Oq101EncodeInput::Nv12
        )
        && decode_domain == pano_provider_metal::METAL_DOMAIN;
    if options.reframe {
        graph_options.reframe = Some(Oq101ReframeOptions {
            output_width: effective_output_width,
            output_height: effective_output_height,
            direct_p010_output,
        });
    }

    let stitch_width_ratio = configuration.stitch_width_ratio();
    let reframe_schedule = if options.reframe {
        let track = if options.reframe_keyframes.is_empty() {
            ReframeTrack::constant(ReframeCamera {
                yaw_deg: options.reframe_yaw_deg,
                pitch_deg: options.reframe_pitch_deg,
                roll_deg: options.reframe_roll_deg,
                fov_deg: options.reframe_fov_deg,
                projection: options.reframe_projection,
                eyez: 0.0,
            })?
        } else {
            parse_reframe_keyframes(&options.reframe_keyframes, options.reframe_projection)?
        };
        let rotations = if effective_global_rotation {
            let sources = make_oq101_geometry_sources(&metadata, &configuration)?;
            precompute_oq101_global_rotations(
                &metadata,
                &sources,
                options.frame_pairs,
                &GlobalRotation3::default(),
            )?
        } else {
            let total = if options.frame_pairs > 0 {
                options.frame_pairs
            } else {
                primary_imu_count
            };
            vec![GlobalRotation3::default(); total]
        };
        let schedule = if rotations.is_empty() {
            Oq101ReframeSchedule::unscheduled(
                track,
                effective_output_width as u32,
                effective_output_height as u32,
            )?
        } else {
            let mut plan_options = VisibilityPlanOptions {
                output_width: effective_output_width as u32,
                output_height: effective_output_height as u32,
                stitch_width: stitch_width_ratio,
                warmup_frames: if options.high_precision { 3 } else { 2 },
                cpst_ramp_frames: 4,
                ..VisibilityPlanOptions::default()
            };
            if options.smart_stitch && options.color_adjust {
                // 只看到校色过渡区的视锥也需要双目推理；实际投影仍按原始 seam 宽度采样。
                let outer = pano_recipe_studio::oq101_configuration::phase3_transition_rows(
                    configuration.seam_height,
                );
                plan_options.seam_margin_v += outer as f32 / (configuration.seam_width / 2) as f32;
            }
            let s = Oq101ReframeSchedule::build(&rotations, track, &plan_options)?;
            let summary = s.summary();
            report!(
                "DirectReframe 视锥规划：总帧 {} | 单目直出 {}（主目 {} / 副目 {}）| 预热 {} | 跨接缝 {} | 平均接缝弧宽 {:.1}%",
                summary.total_frames,
                summary.single_eye_master_frames + summary.single_eye_slave_frames,
                summary.single_eye_master_frames,
                summary.single_eye_slave_frames,
                summary.warmup_frames,
                summary.partial_seam_frames,
                summary.average_seam_arc_fraction * 100.0
            );
            s
        };
        Some(schedule)
    } else {
        None
    };

    let mut graph = if options.smart_stitch {
        pano_assembly::phase3::graph(&configuration, graph_options)?
    } else if options.high_precision {
        build_high_precision_chain_graph(&configuration, graph_options, options.fuse_metal_post)?
    } else if traditional_columns {
        pano_assembly::traditional::graph_with_column_compensation(&configuration, graph_options)?
    } else if traditional_flow {
        build_traditional_chain_graph(&configuration, graph_options)?
    } else {
        build_oq101_stage_graph(&configuration, &graph_options)?
    };
    let metal_denoise_fuses_lut_and_yuv = denoise_active
        && !options.hdr_enhance
        && cfg!(target_vendor = "apple")
        && !options.host_only
        && !options.viewport
        && matches!(
            graph_options.encode_input,
            Oq101EncodeInput::P010 | Oq101EncodeInput::Nv12
        )
        && machine
            .gpu_ref()
            .is_some_and(|g| g.using_metal && g.metal.is_some() && g.metal_pool.is_some());

    let lut_fused_yuv =
        if active_lut.is_some() && !options.viewport && !metal_denoise_fuses_lut_and_yuv {
            let can_fuse_lut_yuv = metal_lut_available
                && !options.hdr_enhance
                && !options.host_only
                && matches!(
                    graph_options.encode_input,
                    Oq101EncodeInput::P010 | Oq101EncodeInput::Nv12
                );
            insert_color_lut_stage(&mut graph, can_fuse_lut_yuv)?
        } else {
            false
        };
    let denoise_fused_yuv = if denoise_active {
        let fps_f32 = (fps_num as f32) / (fps_den.max(1) as f32);
        let sched_frames = if options.frame_pairs > 0 {
            options.frame_pairs
        } else {
            primary_imu_count
                .max(metadata.camera_exposure_frames.len().min(primary_imu_count.max(1)))
                .max(1)
        };
        let iso_adrc: Vec<_> = (0..sched_frames)
            .map(|i| metadata.frame_iso_and_adrc(i))
            .collect();
        let fov_eyez: Vec<(f32, f32)> = if let Some(sched) = &reframe_schedule {
            (0..sched_frames)
                .map(|i| {
                    let cam = sched.camera_at(i as u64);
                    let ez = match cam.projection {
                        ReframeProjection::Linear => 0.15,
                        ReframeProjection::Perspective => cam.eyez.clamp(0.0, 1.0),
                        ReframeProjection::Equidistant | ReframeProjection::Natural => 0.85,
                        ReframeProjection::Stereographic => 1.0,
                    };
                    (cam.fov_deg, ez)
                })
                .collect()
        } else {
            Vec::new()
        };
        let ext_ft = DenoiseFrameSchedule::discover_external_dir(&resource_root);
        let dn_schedule = Arc::new(
            DenoiseFrameSchedule::new(
                options.denoise,
                &metadata.product_schema,
                fps_f32,
                effective_output_width as u32,
                iso_adrc,
                fov_eyez,
                (60.0, 1.0),
                ext_ft.as_deref(),
            )
            .with_source_width(configuration.output_width as u32),
        );
        let fused_lut_for_denoise = if metal_denoise_fuses_lut_and_yuv {
            active_lut.as_deref()
        } else {
            None
        };
        let engine_kind = register_denoise_with_lut(
            &mut machine,
            dn_schedule,
            !options.host_only,
            fused_lut_for_denoise,
        )?;
        let can_fuse_yuv = cfg!(target_vendor = "apple")
            && !options.hdr_enhance
            && !options.host_only
            && !options.viewport
            && (active_lut.is_none() || metal_denoise_fuses_lut_and_yuv);
        let fused = insert_denoise_stage(&mut graph, can_fuse_yuv)?;
        let engine_zh = match engine_kind {
            DenoiseEngineKind::AiNn => "AI 神经网络降噪 (CoreML+Metal)",
            DenoiseEngineKind::Traditional => "空时域降噪",
        };
        let suffix_zh = if fused && fused_lut_for_denoise.is_some() {
            " [异步融合 3D LUT + P010/NV12]"
        } else if fused {
            " [融合直出 P010/NV12]"
        } else {
            ""
        };
        report!(
            "启用导出视频{engine_zh}：{}（{}）{suffix_zh}",
            options.denoise.display_zh(),
            options.denoise.as_cli_str(),
        );
        fused
    } else {
        false
    };

    let hdr_bindings = if options.hdr_enhance && !options.viewport {
        pano_assembly::hdr::insert(
            &mut machine,
            &mut graph,
            Path::new(&resource_root),
            color.output,
            options.output_display,
        )?
    } else {
        Vec::new()
    };

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    let resident_hp = if let Some(assets) = hp_assets.as_ref().filter(|_| {
        options.color_adjust
            && !options.cpu_compensation
            && !options.cpu_compensation_statistics
            && !options.cpu_preparation
            && !options.cpu_model_io
            && !options.inference_prefetch
            && !options.gather_flow_resamples
            && !options.fuse_metal_post
    }) {
        pano_assembly::high_precision_gpu::register(&mut machine, assets)?;
        pano_assembly::high_precision_gpu::configure(&machine, &mut graph)?
    } else {
        false
    };
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    let resident_hp = false;
    if let Some(assets) = hp_assets.as_ref().filter(|_| !resident_hp) {
        pano_assembly::high_precision::register_high_precision_inference(&mut machine, assets)?;
    }

    for backend in machine.report() {
        report!(
            "  后端 {:<22} {}{}{}",
            backend.id,
            if backend.available { "有" } else { "无" },
            if backend.detail.is_empty() { "" } else { "：" },
            backend.detail
        );
    }

    #[cfg(target_os = "linux")]
    if !options.high_precision && (!traditional_flow || options.color_adjust) {
        let (stage_id, kernel) = if traditional_flow {
            (
                pano_assembly::K_TRADITIONAL_FLOW_STAGE,
                pano_assembly::TRADITIONAL_TEXTURE_KERNEL,
            )
        } else {
            (
                pano_recipe_studio::oq101_graph::OQ101_AI_COMPOSE_STAGE,
                pano_recipe_studio::ai_compute::AI_TEXTURE_COMPOSE_KERNEL,
            )
        };
        if let Some(stage) = graph.stages.iter_mut().find(|s| s.stage == stage_id)
            && let Some(probe) = stage.compute_probe.as_mut()
            && let Ok(provider) = machine
                .registry_ref()
                .acquire_named::<dyn pano_contracts::ComputeProviding>(kernel)
        {
            let mut native = probe.clone();
            native.kernel = kernel.into();
            native.output = stage.output;
            native.output_count = stage.output_count;
            if provider.supports(&native) {
                *probe = native;
            }
        }
    }
    if graph_options.decode_output == Oq101DecodeOutput::NativeMetalRgb10
        && output_color == DisplayTarget::Rec709.color()
        && let Some(stage) = graph
            .stages
            .iter_mut()
            .find(|s| s.stage == OQ101_P010_ENCODE_STAGE)
        && let Some(probe) = stage.compute_probe.as_mut()
        && let Some(pool) = machine.gpu_ref().and_then(|gpu| gpu.metal_pool.as_ref())
    {
        // The Apple codec bridge imports these render targets as RGBA-half IOSurfaces.
        // SAFETY: NativeMetalRgb10 is chosen only with the Apple Metal video bridge installed.
        unsafe {
            pool.set_native_rgba_video_size(stage.output.width, stage.output.height);
        }
        probe.kernel = pano_assembly::apple_video_bridge::NATIVE_P010_PACK.into();
    }
    #[cfg(target_os = "linux")]
    if decode_domain == pano_assembly::p010_output::CUDA_DOMAIN {
        let convert = graph
            .stages
            .iter_mut()
            .find(|s| s.stage == pano_recipe_studio::oq101_graph::OQ101_P010_DECODE_STAGE)
            .ok_or_else(|| {
                Error::new(
                    domain::RUNTIME,
                    ErrorCode::InternalError,
                    "缺少 P010 输入阶段",
                )
            })?;
        convert
            .compute_probe
            .as_mut()
            .ok_or_else(|| {
                Error::new(
                    domain::RUNTIME,
                    ErrorCode::InternalError,
                    "缺少 P010 输入计算请求",
                )
            })?
            .kernel = pano_assembly::p010_input::KERNEL.into();
        convert.input_device = machine.cuda_device();
        convert.input_domain = Some(decode_domain);
    }
    #[cfg(target_os = "linux")]
    if gpu_output {
        use pano_recipe_studio::oq101_graph::{OQ101_ENCODE_STAGE, OQ101_P010_ENCODE_STAGE};
        for stage in &mut graph.stages {
            if stage.stage == OQ101_P010_ENCODE_STAGE {
                stage
                    .compute_probe
                    .as_mut()
                    .ok_or_else(|| {
                        Error::new(
                            domain::RUNTIME,
                            ErrorCode::InternalError,
                            "P010 转换阶段缺少计算请求",
                        )
                    })?
                    .kernel = pano_assembly::p010_output::KERNEL.into();
                stage.input_device = machine.gpu_device();
            }
            if stage.stage == OQ101_P010_ENCODE_STAGE || stage.stage == OQ101_ENCODE_STAGE {
                stage.output_domain = Some(pano_assembly::p010_output::CUDA_DOMAIN);
            }
        }
    }
    if cfg!(target_os = "linux")
        && assets.gpu_p010_input
        && decode_domain == domains::HOST
        && let Some(stage) = graph.stages.iter_mut().find(|stage| {
            stage.stage == pano_recipe_studio::oq101_graph::OQ101_P010_DECODE_STAGE
        })
    {
        stage.input_device = Some(machine.host_device());
    }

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
        frame_count: primary_imu_count as u64,
        has_calibration: true,
        has_imu_samples: primary_imu_count > 0,
    };
    let asset = Asset::new(capture, rig);

    let output_format = semi_planar(
        effective_output_width,
        effective_output_height,
        if graph_options.encode_input == Oq101EncodeInput::P010 {
            10
        } else {
            8
        },
        output_color,
    );

    let composition = Composition {
        recipe: RecipeId {
            name: "studio".to_string(),
            major: 1,
            minor: 0,
        },
        output: OutputIntent {
            projection: if options.reframe {
                Projection::Reframe
            } else {
                Projection::Equirectangular
            },
            width: effective_output_width as u32,
            height: effective_output_height as u32,
            format: output_format,
        },
        execution: ExecutionPolicy {
            allow_host_transfer: options.allow_host_transfer,
            disabled_providers: if options.ai_flow
                && (!options.rknn_model.is_empty() || !assets.coreml_model_directory.is_empty())
            {
                vec![K_STUDIO_HOST_MODEL.to_string()]
            } else {
                Vec::new()
            },
            ..ExecutionPolicy::default()
        },
        ..Composition::default()
    };

    if options.viewport {
        // Retain the same decoder, stitch stages, compensation and global rotation.
        use pano_recipe_studio::oq101_graph::{
            OQ101_ENCODE_STAGE, OQ101_NV12_ENCODE_STAGE, OQ101_P010_ENCODE_STAGE,
        };
        graph.stages.retain(|s| {
            ![
                OQ101_P010_ENCODE_STAGE,
                OQ101_NV12_ENCODE_STAGE,
                OQ101_ENCODE_STAGE,
            ]
            .contains(&s.stage)
        });
    }
    let mut context = machine.make_context();
    let prepared = context.prepare(&asset, &composition, &graph)?;

    report!("执行计划：");
    for stage in prepared.plan().stages() {
        report!(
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
            report!(
                "  经主机的连接：stage {} → {}，每帧 {} 字节",
                transfer.from.value(),
                transfer.to.value(),
                transfer.bytes
            );
        }
    }
    if host_bytes > 0 {
        report!("  经主机搬运合计：每帧 {host_bytes} 字节");
    }

    let mut session = prepared.make_frame_session(Epoch::new(1))?;

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    if resident_hp {
        pano_assembly::high_precision_gpu::preload(&session)?;
    }

    // 打开两路解码器与一路编码器
    for (eye_id, stream) in [(K_MASTER, &master_stream), (K_SLAVE, &slave_stream)] {
        let dec_request = VideoDecoderRequest {
            codec: "hevc".to_string(),
            configuration: stream.hvcc.clone(),
            output_domain: decode_domain,
            color: stream.color,
            output_color: options.decoder_output,
            packed_rgb10: graph_options.decode_output == Oq101DecodeOutput::NativeMetalRgb10,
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
        frame_rate_numerator: fps_num,
        frame_rate_denominator: fps_den,
        require_hardware: options.require_hardware_encoder,
        ..Default::default()
    };
    if !options.viewport {
        session.open_encoder(&enc_request)?;
    }

    // 绑定资源与几何
    let pano_rect_device = device_of_stage(prepared.plan(), OQ101_PANO_RECT_STAGE)?;
    let terminal_stage = if options.reframe {
        OQ101_DIRECT_REFRAME_STAGE
    } else {
        OQ101_CYLINDER_STAGE
    };
    let cylinder_device = device_of_stage(prepared.plan(), terminal_stage)?;

    let mut resources = upload_oq101_clip_resources_with_lens_mode(
        &machine,
        pano_rect_device,
        &resource_root,
        &metadata.product_schema,
        effective_mask_mode,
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

    let phase3_exchange = if options.smart_stitch && options.color_adjust {
        Some(pano_assembly::phase3::exchange(&session)?)
    } else {
        None
    };
    let traditional_compensation = if traditional_columns {
        Some(pano_assembly::traditional::compensation_binding(
            &session,
            reframe_schedule.clone(),
            !options.cpu_compensation,
            !options.cpu_compensation_statistics,
        )?)
    } else {
        None
    };
    if options.color_adjust && (!traditional_flow || traditional_columns) {
        if let Some(tables) = phase3_exchange
            .as_ref()
            .or_else(|| traditional_compensation.as_ref().map(|(_, tables)| tables))
        {
            resources.compensation_exchange = Some(tables.clone());
            resources.compensation_uploader =
                Some(Arc::new(machine.uploader_for(cylinder_device)?));
        } else if resident_hp {
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            {
                resources.compensation_exchange =
                    Some(pano_assembly::high_precision_gpu::exchange(&session)?);
                resources.compensation_uploader =
                    Some(Arc::new(machine.uploader_for(cylinder_device)?));
                resources.compensation_tables.clear();
            }
        } else if options.high_precision {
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
        color_adjust: options.color_adjust && (!traditional_flow || traditional_columns),
        transcode: true,
        global_rotation: effective_global_rotation,
        encode_input: graph_options.encode_input,
        decode_output: graph_options.decode_output,
        seam_stage: if options.smart_stitch {
            pano_assembly::phase3::STAGE
        } else if options.high_precision {
            K_HIGH_PRECISION_BLEND_STAGE
        } else if traditional_flow {
            K_TRADITIONAL_FLOW_STAGE
        } else {
            OQ101_AI_COMPOSE_STAGE
        },
        reframe: reframe_schedule.clone(),
        direct_p010_output,
    };

    let bindings = Oq101Bindings::create(&configuration, resources, binding_options)?;

    let frame_param = Oq101FrameParameters {
        master_row_begin: 0,
        master_row_end: 1,
        slave_row_begin: 0,
        slave_row_end: 1,
        stitch_width: stitch_width_ratio,
        mesh_contains_intra_frame_stabilization: true,
        cpst_source_height: configuration.input_height as i32,
        ..Oq101FrameParameters::default()
    };
    bindings.set_frame_parameters(&frame_param)?;

    for attachment in bindings.attachments() {
        if (!options.viewport && !denoise_fused_yuv && !lut_fused_yuv)
            || prepared
                .plan()
                .stages()
                .iter()
                .any(|stage| stage.stage == attachment.stage)
        {
            session.bind_stage(attachment.stage, attachment.binding.clone())?;
        }
    }
    if denoise_active {
        session.bind_stage(K_DENOISE_STAGE, Arc::new(DenoiseStageBinding))?;
    }
    if active_lut.is_some() && !options.viewport && !metal_denoise_fuses_lut_and_yuv {
        session.bind_stage(K_COLOR_LUT_STAGE, Arc::new(ColorLutStageBinding))?;
        if !lut_fused_yuv {
            let pack_stage = if graph_options.encode_input == Oq101EncodeInput::P010 {
                OQ101_P010_ENCODE_STAGE
            } else {
                OQ101_NV12_ENCODE_STAGE
            };
            session.bind_stage(pack_stage, Arc::new(LutPackEncodeBinding))?;
        }
    } else if denoise_active && !denoise_fused_yuv {
        let pack_stage = if graph_options.encode_input == Oq101EncodeInput::P010 {
            OQ101_P010_ENCODE_STAGE
        } else {
            OQ101_NV12_ENCODE_STAGE
        };
        session.bind_stage(pack_stage, Arc::new(DenoisePackEncodeBinding))?;
    }

    for (stage, binding) in hdr_bindings {
        session.bind_stage(stage, binding)?;
    }
    if options.smart_stitch {
        session.bind_stage(
            pano_assembly::phase3::STAGE,
            Arc::new(pano_assembly::phase3::Binding {
                schedule: reframe_schedule.clone(),
                exchange: phase3_exchange,
            }),
        )?;
    }

    if let Some((binding, _)) = traditional_compensation {
        session.bind_stage(K_TRADITIONAL_FLOW_STAGE, Arc::new(binding))?;
    } else if traditional_flow {
        for attachment in
            traditional_attachments_with_reframe(options.color_adjust, reframe_schedule.clone())
        {
            session.bind_stage(attachment.stage, attachment.binding)?;
        }
    }

    if resident_hp {
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        pano_assembly::high_precision_gpu::bind(&mut session)?;
    } else if options.high_precision {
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
        for attachment in high_precision_attachments_for_session(
            &session,
            exchange,
            options.fuse_metal_post,
            reframe_schedule.clone(),
        ) {
            session.bind_stage(attachment.stage, attachment.binding)?;
        }
    }

    // 解码流水线与推理预取不依赖 Metal：NVDEC 路径同样受益（解码线程与拼接重叠）。
    // Core ML 光流的输入准备和模型推理只依赖当前帧，可与上一帧的时序合成重叠。
    // DirectReframe 下 `StageExecutor` 支持跳过预备边界并保持逐帧几何严格递增。
    if !options.serial {
        let coreml_flow = options.ai_flow
            && session.plan().stages().iter().any(|stage| {
                stage.provider == pano_assembly::K_STUDIO_CORE_ML_MODEL
            });
        if coreml_flow || (options.inference_prefetch && options.high_precision) {
            session.enable_inference_prefetch()?;
        }
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        if resident_hp && decode_domain == pano_assembly::p010_output::CUDA_DOMAIN {
            session.enable_compute_prefetch(pano_assembly::p010_input::KERNEL)?;
        }
        session.enable_decode_pipeline()?;
    }

    let gop_eye_plan = if options.reframe
        && !options.no_gop_skip
        && graph_options.decode_output == Oq101DecodeOutput::NativeMetalP010
        && let Some(schedule) = &reframe_schedule
    {
        let frames: Arc<[_]> = schedule
            .directives()
            .iter()
            .map(pano_contracts::FrameStitchDirective::required_eyes)
            .collect();
        Some(GopEyePlan {
            logical_master: K_MASTER,
            logical_slave: K_SLAVE,
            frames,
        })
    } else {
        None
    };

    let mut transport_options = ClipTransportOptions {
        output_path: options.output.clone(),
        overwrite_existing: options.overwrite,
        width: effective_output_width as u32,
        height: effective_output_height as u32,
        color: Some(output_color),
        master_camera: if swap_eyes { K_SLAVE } else { K_MASTER },
        slave_camera: if swap_eyes { K_MASTER } else { K_SLAVE },
        max_stall_rounds: 0,
        max_frame_pairs: options.frame_pairs,
        progress: None,
        gop_eye_plan,
    };

    if options.viewport {
        let mut viewport = pano_assembly::viewport::Viewport::default();
        let mut stream = io::stdout().lock();
        let mut preview = preview_color(options, active_lut.as_deref(), color.output)?;
        let mut graded = Vec::new();
        pano_assembly::clip_transport::preview_clip(
            &mut demuxer,
            &mut session,
            &transport_options,
            |frame| {
                let pixels = viewport.render(&machine, &frame.output)?;
                let output = if matches!(
                    preview,
                    pano_recipe_studio::display_preview::PreviewColor::Static(None)
                ) {
                    pixels
                } else {
                    graded.clear();
                    graded.extend_from_slice(pixels);
                    preview.render(
                        pano_assembly::viewport::WIDTH,
                        pano_assembly::viewport::HEIGHT,
                        frame.frame.sequence,
                        &mut graded,
                    )?;
                    &graded
                };
                stream.write_all(output).map_err(|e| {
                    Error::new(
                        domain::RUNTIME,
                        ErrorCode::IoError,
                        format!("预览输出中断：{e}"),
                    )
                })
            },
        )?;
        return Ok(());
    }

    // 配置 MP4 封装器（保持与源码流一致的色彩空间、量化范围与约分后的帧率/时基）
    let muxer_config = MuxerConfig {
        studio_hdr_metadata: options.hdr_enhance || options.output_display.is_some(),
        output_path: options.output.clone(),
        overwrite_existing: options.overwrite,
        width: effective_output_width as u32,
        height: effective_output_height as u32,
        time_base: master_stream.time_base.reduced(),
        frame_rate: master_stream.average_frame_rate.reduced(),
        pixel_range: if output_color.range == ColorRange::Full {
            PixelRange::FullRange
        } else {
            PixelRange::VideoRange
        },
        color: output_color,
        stream_format: if graph_options.encode_input == Oq101EncodeInput::P010 {
            StreamFormat::Main10Yuv420
        } else {
            StreamFormat::Main8Yuv420
        },
    };

    let mut audio_streams = Vec::new();
    for s in demuxer
        .info()
        .opaque_streams
        .iter()
        .filter(|s| s.media_kind == MediaKind::Audio)
    {
        if is_supported_audio_stream(s) {
            audio_streams.push(s.clone());
        } else {
            report!(
                "警告：跳过暂不支持直通的音轨 stream={} codec={} ({} ch, {} Hz)",
                s.stream_index,
                s.codec_name,
                s.channel_count,
                s.sample_rate
            );
        }
    }
    let audio_indices: Vec<i32> = audio_streams.iter().map(|s| s.stream_index).collect();
    let mut muxer = HevcMuxer::create_with_audio(&muxer_config, &audio_streams)?;

    let progress_cb = if options.progress_every > 0 {
        let every = options.progress_every;
        // 整片导出（未指定 --frames，frame_pairs=0）时优先对齐容器真实视频帧数与主轨 IMU 帧数
        // （避免双 djmd 轨道素材将 imu_frames.len() 翻倍为 2×）。
        let est_video_frames = demuxer
            .info()
            .duration_microseconds
            .filter(|&us| us > 0)
            .map_or(0, |us| {
                ((us as f64 / 1_000_000.0) * (f64::from(fps_num) / f64::from(fps_den))).round()
                    as usize
            });
        let total = if options.frame_pairs > 0 {
            options.frame_pairs
        } else if est_video_frames > 0
            && (primary_imu_count == 0 || est_video_frames.abs_diff(primary_imu_count) <= 180)
        {
            est_video_frames
        } else {
            primary_imu_count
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

    transport_options.progress = progress_cb;
    report!("开始搬运与拼接流水线...");
    let report = transport_clip(
        &mut demuxer,
        &mut session,
        &mut muxer,
        &audio_indices,
        &transport_options,
    )?;

    muxer.finish()?;

    report!(
        "导出完成：视频包 {}（GOP 跳过 {}）、音频包 {}、丢弃的 opaque 包 {}、出样本 {}、背压等待轮数 {}、阶段派发 {}（按需跳过 {}）",
        report.video_packets_in,
        report.skipped_video_packets,
        report.audio_packets_in,
        report.dropped_opaque_packets,
        report.samples_out,
        report.stalls,
        session.executor_dispatch_count(),
        session.executor_bypassed_count(),
    );

    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    let mut options = match parse_options(&args) {
        Ok(Some(opts)) => opts,
        Ok(None) => return ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{}", e.message());
            print_usage();
            return ExitCode::from(2);
        }
    };

    match run(&mut options) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            // 用完整的 Display：它带上 stage、frame 与 provider 附加的上下文键值。
            // 只打 message() 会把"哪一个算子、形状差在哪"全部丢掉。
            eprintln!("导出失败：{e}");
            ExitCode::from(1)
        }
    }
}
