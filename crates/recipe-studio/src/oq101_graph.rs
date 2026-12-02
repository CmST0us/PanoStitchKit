// SPDX-License-Identifier: LicenseRef-Proprietary

//! OQ101 Main10 这条配方向运行时声明的 **stage 图**。
//!
//! 配方在这里说的是「我需要什么能力、每一步产出什么图像」，**不说用哪个 provider、哪块
//! 设备**——那是 `PlanCompiler` 在合法候选里选的事。这条分界是整套架构的支点：策略（偏好、
//! 禁用、拒绝主机搬运）只有在"实现由编译器选"的前提下才谈得上。
//!
//! ## 三种能力，不是一种
//!
//! 投影与圆柱走 `ComputeProviding`（配方的 kernel），AI 重叠走 `InferenceProviding`。
//! **都不是 `ImageProcessing`**——那个协议描述的是固定功能 2D（resize / crop / copy /
//! rotate），它自己的注释就写着要把全景投影与任意 warp 如实拒掉。
//!
//! ## 六个图像 stage
//!
//! 一帧里还有一个逻辑步骤不在这里：**rolling 网格与 EIS 矩阵那一步不产图像**，它算的是后面
//! 几步要用的参数。
//!
//! 1. `PanoRect` —— 两眼投影到 seam 尺寸的 BGRA8，**一次出两张 MRT**（`output_count = 2`）；
//! 2. AI 降采样 —— 两张 seam → 两张 960×96 的模型输入；
//! 3. AI motion —— 两张模型输入 → 两张产品网格上的 motion 图；
//! 4. AI 推理 —— 两张模型输入 → 两张 480×48 的流场；
//! 5. AI 合成 —— seam + motion + 流场 → 拼好的 seam BGRA8；
//! 6. Cylinder + `GlobalRotation` —— 出最终的 `RGBA16Float` 全景。
//!
//! ## 2–5 曾经是一个 stage，而那编不出计划
//!
//! 它声明成「seam 尺寸 BGRA8 进、seam 尺寸 BGRA8 出」的推理，于是**没有探针可写**。拆开之后
//! 每一步都有真实的形状，而且**只有中间那一步需要推理能力**：一块只有 NPU 的设备能承担
//! 第 4 步而不必假装自己会做降采样。motion 单独一步是因为它的**尺寸与模型输入不同**。
//!
//! ## 尺寸全部来自已解析的配置
//!
//! 不在这里再算一遍几何：[`Oq101Configuration`] 是 `resolve_oq101_configuration()` 的产物，
//! 那一层已经把互相咬合的尺寸校验过。

use pano_contracts::{
    ChannelOrder, ColorMatrix, ColorPrimaries, ColorRange, ColorSpec, ComputeRequest,
    ImageDescriptor, InferenceRequest, Rect, ResourceDomainId, SampleType, TransferFunction,
    capabilities, domains,
};
use pano_core::{Error, ErrorCode, Result, StageId, domain};
use pano_runtime::{StageGraph, StageRequirement};

use crate::ai_compute::{
    AI_COMPOSE_KERNEL, AI_MOTION_KERNEL, AI_PREPARE_KERNEL, AiComposeKernelParameters,
    AiPrepareKernelParameters,
};
use crate::ai_flow::{
    AI_FLOW_INPUT_HEIGHT, AI_FLOW_INPUT_WIDTH, AI_FLOW_OUTPUT_HEIGHT, AI_FLOW_OUTPUT_WIDTH,
    ai_flow_computation_size,
};
use crate::direct_reframe::{
    DIRECT_REFRAME_P010_KERNEL, DIRECT_REFRAME_RGBA16F_KERNEL, DirectReframeKernelParameters,
    PANO_RECT_P010_KERNEL, PanoRectP010KernelParameters,
};
use crate::host_compute::{
    CYLINDER_CPST_KERNEL, CYLINDER_KERNEL, CylinderCpstKernelParameters, CylinderKernelParameters,
    GLOBAL_ROTATION_KERNEL, GlobalRotationKernelParameters, NV12_ENCODE_KERNEL,
    Nv12EncodeKernelParameters, P010_DECODE_KERNEL, P010_ENCODE_KERNEL, P010DecodeKernelParameters,
    P010EncodeKernelParameters, PANO_RECT_KERNEL, PanoRectKernelParameters,
};
use crate::host_inference::AI_OVERLAP_MODEL;
use crate::oq101_configuration::Oq101Configuration;

// 各 stage 的稳定标识。它们会出现在诊断与 ExecutionPlan 里，所以是契约的一部分，不要重排
// 或改名。

/// `PanoRect`。
pub const OQ101_PANO_RECT_STAGE: StageId = StageId::new(1);
/// AI 推理。这个号**留给了 AI 推理那一步**：它原先指的就是"模型跑在哪儿"，现在仍然是。
pub const OQ101_SEAM_STAGE: StageId = StageId::new(2);
/// Cylinder。
pub const OQ101_CYLINDER_STAGE: StageId = StageId::new(3);
/// AI 降采样。
pub const OQ101_AI_PREPARE_STAGE: StageId = StageId::new(4);
/// AI motion。
pub const OQ101_AI_MOTION_STAGE: StageId = StageId::new(5);
/// AI 合成。
pub const OQ101_AI_COMPOSE_STAGE: StageId = StageId::new(6);
/// 解码。**号排在六步之外**，而它在图里的位置是第一：会话看第一步与最后一步的能力决定
/// 调用方该交编码样本还是已解码的帧。
pub const OQ101_DECODE_STAGE: StageId = StageId::new(7);
/// 编码。位置是最后一步。
pub const OQ101_ENCODE_STAGE: StageId = StageId::new(8);
/// P010 → `RGBA16Float`。**只在转码那条图里出现**：硬件解码器交出的是 P010，而这条链的
/// 第一个 kernel 只收 `RGBA16Float`。
pub const OQ101_P010_DECODE_STAGE: StageId = StageId::new(9);
/// `RGBA16Float` → P010，编码之前。少了它，打开编码器会如实拒绝那份输入描述，而那句拒绝
/// 指向的是编码器、不是图的形态。
pub const OQ101_P010_ENCODE_STAGE: StageId = StageId::new(10);
/// 全景的后置全局旋转。旧实现在 Cylinder 之后还有这一步；缺了它不报错，画面只是朝向不对。
pub const OQ101_GLOBAL_ROTATION_STAGE: StageId = StageId::new(11);
/// `RGBA16Float` → NV12（RK3588 那条出口）。**与 P010 那一步是两个不同的 stage**：绑定按
/// `StageId` 挂，两者共用一个号会让"图里有哪一步"取决于一个布尔。
pub const OQ101_NV12_ENCODE_STAGE: StageId = StageId::new(12);
/// 取景直出 stage（替代 Cylinder + `GlobalRotation` [+ `P010Encode`]）。
pub const OQ101_DIRECT_REFRAME_STAGE: StageId = StageId::new(13);

/// 智能增强的分层接缝阶段。
pub const OQ101_PHASE3_STAGE: StageId = StageId::new(31);
/// 使用 Phase 3 两侧 RGB 增益的柱面投影。
pub const PHASE3_CYLINDER_KERNEL: &str = "studio.cylinder_phase3";

/// 转码那条图的**出口格式**。
///
/// 两条不是一条的降级：Apple 的硬件编码器收 P010、出 HEVC Main10；RK3588 的硬件编码器只出
/// 8 bit，所以那条产品路径的成片是 Main 8 bit。**输出格式是平台事实，不是配方的选择**。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Oq101EncodeInput {
    /// `RGBA16Float` → P010 → 编码器（Apple）。
    #[default]
    P010,
    /// `RGBA16Float` → NV12 → 编码器（RK3588）。
    Nv12,
}

/// 转码那条图的**入口**形态。
///
/// `HostP010`：图里有显式的 `studio.p010_decode` 转成 `RGBA16Float`；存储位置由
/// `decode_domain` 声明。
///
/// `NativeDmaBuf`：解码器把帧交到 DMA-BUF 域，`PanoRect` 直接把它绑成外部纹理采样，图里
/// **没有** P010 转换那一步。**这不是一个性能开关，两条路的数值不同**：外部纹理的
/// YUV→RGB 是驱动做的，host 那条走的是精确复刻的 BT.709 limited。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Oq101DecodeOutput {
    /// 显式 P010 转换。
    #[default]
    HostP010,
    /// 外部纹理零拷贝（Linux DMA-BUF）。
    NativeDmaBuf,
    /// Apple Metal 零拷贝 P010 双平面（跳过 `P010Decode`，直接喂给 `PanoRectP010` 与 `DirectReframe`）。
    NativeMetalP010,
    /// Apple 解码器直接交付 BGR10A2 双目纹理，供全景投影采样。
    NativeMetalRgb10,
}

/// 取景直出（DirectReframe）的图构建选项。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Oq101ReframeOptions {
    /// 取景输出宽（像素）。
    pub output_width: usize,
    /// 取景输出高（像素）。
    pub output_height: usize,
    /// 是否由 `DirectReframe` 直接写出 P010（省掉单独的 `RGBA16Float → P010` 阶段）。
    pub direct_p010_output: bool,
}

/// 图的开关。用结构体而不是位置参数：四个相邻的 bool 接错两个不会报错，只会换一条照样
/// 编得出来的计划。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "逐项对应 C++ 的 Oq101GraphOptions，每个开关各自独立"
)]
pub struct Oq101GraphOptions {
    /// 每个 stage 都标成必须由加速实现承担（严格硬件模式）。**不是性能偏好**：不满足时
    /// 编译必须失败，而不是悄悄退到 host。
    pub require_acceleration: bool,
    /// 最后一步换成 `studio.cylinder_cpst`：多七张逐列补偿表。它同时是"这一步能不能
    /// 落到 GPU 上"的开关（Metal 那条着色器只有这个变体）。
    pub color_adjust: bool,
    /// 在六步**前面**加一步解码、**后面**加一步编码。它选的是会话的形态。
    pub transcode: bool,
    /// Cylinder 之后加一步全局旋转。**默认为真**：它是产品链的一部分。给假只为那些只想看
    /// 柱面中间结果的对照用例。
    pub global_rotation: bool,
    /// 转码那条图的出口格式。只在 `transcode` 为真时有意义。
    pub encode_input: Oq101EncodeInput,
    /// 转码那条图的入口形态。只在 `transcode` 为真时有意义。
    pub decode_output: Oq101DecodeOutput,
    /// 中间那四步（降采样 / motion / 推理 / 合成）**不进图**：重叠带由别人产出。
    ///
    /// 这是 `HighPrecision` 那条链要的形状。**这个配方不认识谁来填这个洞**：它只表达
    /// "重叠带从外面来"，由组合根去接。为真时 Cylinder 的 `depends_on` 由组合根改写成指向
    /// 它插进去的那一步。
    pub external_seam: bool,
    /// 解码那一步的输出落在哪个域。**与 `VideoDecoderRequest::output_domain` 是同一个值**。
    /// `NativeDmaBuf` / `NativeMetalP010` 时必须给一个非主机域。
    pub decode_domain: ResourceDomainId,
    /// 取景直出选项。非 `None` 时用单 Pass `DirectReframe` 替换 `Cylinder + GlobalRotation`。
    pub reframe: Option<Oq101ReframeOptions>,
    /// 半平面 YUV 输入/输出的色彩空间与量化范围（默认 BT.709 Limited）。
    pub color: ColorSpec,
    /// Encoded output after color management. An absent override preserves the input.
    pub output_color: Option<ColorSpec>,
    /// 解码端有效位深（`10` 表示 P010，`8` 表示 NV12；默认 `10`）。
    pub decode_bits_per_sample: u8,
}

impl Default for Oq101GraphOptions {
    fn default() -> Self {
        Self {
            require_acceleration: false,
            color_adjust: false,
            transcode: false,
            global_rotation: true,
            encode_input: Oq101EncodeInput::P010,
            decode_output: Oq101DecodeOutput::HostP010,
            external_seam: false,
            decode_domain: domains::HOST,
            reframe: None,
            color: ColorSpec {
                primaries: ColorPrimaries::Bt709,
                transfer: TransferFunction::Bt709,
                matrix: ColorMatrix::Bt709,
                range: ColorRange::Limited,
            },
            output_color: None,
            decode_bits_per_sample: 10,
        }
    }
}

fn full_region(width: u32, height: u32) -> Rect {
    Rect {
        x: 0,
        y: 0,
        width,
        height,
    }
}

fn make_bgra8(width: usize, height: usize, source: ColorSpec) -> ImageDescriptor {
    let mut descriptor = ImageDescriptor {
        width: width as u32,
        height: height as u32,
        sample: SampleType::Unorm8,
        channels: ChannelOrder::Bgra,
        bits_per_sample: 8,
        has_alpha: true,
        ..ImageDescriptor::default()
    };
    descriptor.valid_region = full_region(descriptor.width, descriptor.height);
    descriptor.color.primaries = source.primaries;
    descriptor.color.transfer = source.transfer;
    descriptor.color.matrix = ColorMatrix::Identity;
    descriptor.color.range = ColorRange::Full;
    descriptor
}

fn make_rgba16_float(width: usize, height: usize, source: ColorSpec) -> ImageDescriptor {
    let mut descriptor = ImageDescriptor {
        width: width as u32,
        height: height as u32,
        sample: SampleType::Float16,
        channels: ChannelOrder::Rgba,
        bits_per_sample: 16,
        has_alpha: true,
        ..ImageDescriptor::default()
    };
    descriptor.valid_region = full_region(descriptor.width, descriptor.height);
    descriptor.color.primaries = source.primaries;
    descriptor.color.transfer = source.transfer;
    descriptor.color.matrix = ColorMatrix::Identity;
    descriptor.color.range = ColorRange::Full;
    descriptor
}

/// NV12：8 位半平面。与 [`make_p010`] 只差样本类型与有效位，写两个函数是因为**有效位不是
/// "参数"**：10 与 8 各自对应一条产品路径。
fn make_nv12(width: usize, height: usize, color: ColorSpec) -> ImageDescriptor {
    let mut descriptor = ImageDescriptor {
        width: width as u32,
        height: height as u32,
        sample: SampleType::Unorm8,
        channels: ChannelOrder::Yuv420SemiPlanar,
        bits_per_sample: 8,
        ..ImageDescriptor::default()
    };
    descriptor.valid_region = full_region(descriptor.width, descriptor.height);
    descriptor.color = color;
    descriptor
}

/// 硬件解码器交出来的那种面。`bits_per_sample` 是 **10**，不是 16：容器宽度由 `sample`
/// 说，这一项说的是有效位深。
fn make_p010(width: usize, height: usize, color: ColorSpec) -> ImageDescriptor {
    let mut descriptor = ImageDescriptor {
        width: width as u32,
        height: height as u32,
        sample: SampleType::Unorm16,
        channels: ChannelOrder::Yuv420SemiPlanar,
        bits_per_sample: 10,
        ..ImageDescriptor::default()
    };
    descriptor.valid_region = full_region(descriptor.width, descriptor.height);
    descriptor.color = color;
    descriptor
}

/// 模型的固定输入张量。**尺寸来自模型，不是配置**——这一步不缩放，降采样才是缩放的地方。
fn make_model_input() -> ImageDescriptor {
    let mut descriptor = ImageDescriptor {
        width: AI_FLOW_INPUT_WIDTH as u32,
        height: AI_FLOW_INPUT_HEIGHT as u32,
        sample: SampleType::Unorm8,
        channels: ChannelOrder::Rgba,
        bits_per_sample: 8,
        has_alpha: true,
        ..ImageDescriptor::default()
    };
    descriptor.valid_region = full_region(descriptor.width, descriptor.height);
    descriptor
}

fn make_rgba8(width: u32, height: u32) -> ImageDescriptor {
    let mut descriptor = make_model_input();
    descriptor.width = width;
    descriptor.height = height;
    descriptor.valid_region = full_region(width, height);
    descriptor
}

/// 流场：两分量 float32，在模型网格上。不为它另起一个面类型——它在资源域、租约、跨域协商
/// 上与图像没有任何区别。
fn make_flow_field() -> ImageDescriptor {
    let mut descriptor = ImageDescriptor {
        width: AI_FLOW_OUTPUT_WIDTH as u32,
        height: AI_FLOW_OUTPUT_HEIGHT as u32,
        sample: SampleType::Float32,
        channels: ChannelOrder::Rg,
        bits_per_sample: 32,
        ..ImageDescriptor::default()
    };
    descriptor.valid_region = full_region(descriptor.width, descriptor.height);
    descriptor
}

fn compute_probe(
    kernel: &str,
    image_inputs: usize,
    buffer_inputs: usize,
    parameter_bytes: usize,
) -> ComputeRequest {
    ComputeRequest {
        kernel: kernel.to_owned(),
        image_input_count: image_inputs,
        buffer_input_count: buffer_inputs,
        parameter_bytes,
        ..ComputeRequest::default()
    }
}

fn invalid(message: &str) -> Error {
    Error::new(domain::CONTRACTS, ErrorCode::InvalidArgument, message)
}

/// 位置参数的旧入口（C++ 的 `buildOq101StageGraph(configuration, requireAcceleration,
/// colorAdjust)` 重载）。
///
/// **保持原来的形状**（六步，不带全局旋转）：它的调用方都按六步写，默认给它加一步会静默
/// 改掉那些计划。想要那一步的用 [`build_oq101_stage_graph`]。
///
/// # Errors
///
/// 同 [`build_oq101_stage_graph`]。
pub fn build_oq101_stage_graph_positional(
    configuration: &Oq101Configuration,
    require_acceleration: bool,
    color_adjust: bool,
) -> Result<StageGraph> {
    let options = Oq101GraphOptions {
        require_acceleration,
        color_adjust,
        global_rotation: false,
        ..Oq101GraphOptions::default()
    };
    build_oq101_stage_graph(configuration, &options)
}

/// 按配置产出 stage 图。
///
/// # Errors
///
/// 配置尺寸为零、转码时缺单眼输入尺寸、零拷贝入口没有给非主机域时返回
/// [`ErrorCode::InvalidArgument`]；产品网格推导失败时透传其错误。
pub fn build_oq101_stage_graph(
    configuration: &Oq101Configuration,
    options: &Oq101GraphOptions,
) -> Result<StageGraph> {
    let require_acceleration = options.require_acceleration;
    if configuration.seam_width == 0
        || configuration.seam_height == 0
        || configuration.output_width == 0
        || configuration.output_height == 0
    {
        return Err(invalid("stage 图需要一份已解析的配置；尺寸不能为零"));
    }
    if options.transcode && (configuration.input_width == 0 || configuration.input_height == 0) {
        return Err(invalid(
            "转码那条图需要单眼输入尺寸——解码那一步交出的就是它",
        ));
    }

    let output_color = options.output_color.unwrap_or(options.color);
    let mut graph = StageGraph::default();

    if options.transcode {
        // 两个解码器各交出一张图，按单眼计入预算。
        if options.decode_output == Oq101DecodeOutput::NativeMetalRgb10
            && (options.decode_bits_per_sample != 10
                || options.reframe.is_some()
                || options.decode_domain != pano_contracts::ResourceDomainId::new("metal"))
        {
            return Err(invalid("BGR10A2 需要 10 位 Metal 全景解码"));
        }
        let decode_output_desc = if options.decode_output == Oq101DecodeOutput::NativeMetalRgb10 {
            ImageDescriptor {
                sample: SampleType::Unorm10A2,
                bits_per_sample: 10,
                ..make_bgra8(
                    configuration.input_width,
                    configuration.input_height,
                    options.color,
                )
            }
        } else if options.decode_bits_per_sample == 8 {
            make_nv12(
                configuration.input_width,
                configuration.input_height,
                options.color,
            )
        } else {
            make_p010(
                configuration.input_width,
                configuration.input_height,
                options.color,
            )
        };
        let mut decode = StageRequirement {
            stage: OQ101_DECODE_STAGE,
            name: "OQ101 decode".to_owned(),
            capability: capabilities::VIDEO_DECODING,
            output: decode_output_desc,
            output_count: 1,
            output_domain: Some(options.decode_domain),
            ..StageRequirement::default()
        };
        // **零拷贝那条入口没有转换这一步。** 插一步 host 转换会让那条路多走一次 8K 搬运，
        // 而且**换掉数值**。
        if options.decode_output != Oq101DecodeOutput::HostP010 {
            // 域必须显式给，而且不能是主机域：零拷贝那条的整个意义就是帧不落在主机上。
            if !options.decode_domain.valid() || options.decode_domain == domains::HOST {
                return Err(invalid("零拷贝那条入口要一个非主机的解码输出域"));
            }
            decode.output_domain = Some(options.decode_domain);
            graph.stages.push(decode);
        } else {
            // 一次两只眼：这一步的输出是"一对眼睛"。
            let convert = StageRequirement {
                stage: OQ101_P010_DECODE_STAGE,
                name: "OQ101 P010 → RGBA16Float".to_owned(),
                capability: capabilities::COMPUTE_PROVIDING,
                output: make_rgba16_float(
                    configuration.input_width,
                    configuration.input_height,
                    options.color,
                ),
                output_count: 2,
                compute_probe: Some(compute_probe(
                    P010_DECODE_KERNEL,
                    2,
                    0,
                    P010DecodeKernelParameters::BYTES,
                )),
                requires_acceleration: require_acceleration,
                ..StageRequirement::default()
            };
            graph.stages.push(decode);
            graph.stages.push(convert);
        }
    }

    // **不是 ImageProcessing。** 两张 MRT：upper=slave、lower=master；声明成一张会让预算少
    // 算一半。探针：两眼 + 两张遮罩；两块网格 texcoord 缓冲。
    let (pano_rect_kernel, pano_rect_param_bytes) =
        if options.decode_output == Oq101DecodeOutput::NativeMetalP010 {
            (PANO_RECT_P010_KERNEL, PanoRectP010KernelParameters::BYTES)
        } else if options.decode_output == Oq101DecodeOutput::NativeMetalRgb10 {
            (PANO_RECT_KERNEL, PanoRectKernelParameters::BAND_BYTES)
        } else {
            (PANO_RECT_KERNEL, PanoRectKernelParameters::BYTES)
        };
    graph.stages.push(StageRequirement {
        stage: OQ101_PANO_RECT_STAGE,
        name: "OQ101 PanoRect".to_owned(),
        capability: capabilities::COMPUTE_PROVIDING,
        output: make_bgra8(
            configuration.seam_width,
            configuration.seam_height,
            options.color,
        ),
        output_count: 2,
        compute_probe: Some(compute_probe(pano_rect_kernel, 4, 2, pano_rect_param_bytes)),
        requires_acceleration: require_acceleration,
        ..StageRequirement::default()
    });

    // 中间那四步由别人产出时整块跳过，见 `Oq101GraphOptions::external_seam`。
    if !options.external_seam {
        // 产品网格**只在这里算一次**，后面三步都用它。
        let (grid_width, grid_height) =
            ai_flow_computation_size(configuration.seam_width, configuration.seam_height)?;
        let grid_width = grid_width as u32;
        let grid_height = grid_height as u32;

        graph.stages.push(StageRequirement {
            stage: OQ101_AI_PREPARE_STAGE,
            name: "OQ101 AI 降采样".to_owned(),
            capability: capabilities::COMPUTE_PROVIDING,
            output: make_model_input(),
            output_count: 2,
            compute_probe: Some(compute_probe(
                AI_PREPARE_KERNEL,
                2,
                0,
                AiPrepareKernelParameters::BYTES,
            )),
            requires_acceleration: require_acceleration,
            ..StageRequirement::default()
        });

        // **没有参数字节**：目标尺寸就在输出描述里。
        graph.stages.push(StageRequirement {
            stage: OQ101_AI_MOTION_STAGE,
            name: "OQ101 AI motion 图".to_owned(),
            capability: capabilities::COMPUTE_PROVIDING,
            output: make_rgba8(grid_width, grid_height),
            output_count: 2,
            compute_probe: Some(compute_probe(AI_MOTION_KERNEL, 2, 0, 0)),
            requires_acceleration: require_acceleration,
            ..StageRequirement::default()
        });

        // 这一步要的是**推理**能力。一次推理出两张流场（正反两向）。
        graph.stages.push(StageRequirement {
            stage: OQ101_SEAM_STAGE,
            name: "OQ101 AI 重叠推理".to_owned(),
            capability: capabilities::INFERENCE_PROVIDING,
            output: make_flow_field(),
            output_count: 2,
            inference_probe: Some(InferenceRequest {
                model: AI_OVERLAP_MODEL.to_owned(),
                input: make_model_input(),
                input_count: 2,
                ..InferenceRequest::default()
            }),
            requires_acceleration: require_acceleration,
            ..StageRequirement::default()
        });

        // 两张 seam + 两张 motion + 两张流场。
        graph.stages.push(StageRequirement {
            stage: OQ101_AI_COMPOSE_STAGE,
            name: "OQ101 AI 合成".to_owned(),
            capability: capabilities::COMPUTE_PROVIDING,
            output: make_bgra8(
                configuration.seam_width,
                configuration.seam_height,
                options.color,
            ),
            compute_probe: Some(compute_probe(
                AI_COMPOSE_KERNEL,
                6,
                0,
                AiComposeKernelParameters::BYTES,
            )),
            requires_acceleration: require_acceleration,
            ..StageRequirement::default()
        });
    }

    if let Some(reframe) = options.reframe {
        if reframe.output_width == 0 || reframe.output_height == 0 {
            return Err(invalid("DirectReframe 输出尺寸不能为零"));
        }
        let image_inputs = if options.color_adjust { 10 } else { 3 };
        let ten_bit = options.encode_input == Oq101EncodeInput::P010;
        let (kernel, output) = if reframe.direct_p010_output {
            if reframe.output_width % 2 != 0 || reframe.output_height % 2 != 0 {
                return Err(invalid("DirectReframe 半平面 YUV 输出宽高必须为偶数"));
            }
            let out_desc = if ten_bit {
                make_p010(reframe.output_width, reframe.output_height, output_color)
            } else {
                make_nv12(reframe.output_width, reframe.output_height, output_color)
            };
            (DIRECT_REFRAME_P010_KERNEL, out_desc)
        } else {
            (
                DIRECT_REFRAME_RGBA16F_KERNEL,
                make_rgba16_float(reframe.output_width, reframe.output_height, options.color),
            )
        };
        graph.stages.push(StageRequirement {
            stage: OQ101_DIRECT_REFRAME_STAGE,
            name: if reframe.direct_p010_output {
                if ten_bit {
                    "OQ101 DirectReframe → P010".to_owned()
                } else {
                    "OQ101 DirectReframe → NV12".to_owned()
                }
            } else {
                "OQ101 DirectReframe".to_owned()
            },
            capability: capabilities::COMPUTE_PROVIDING,
            output,
            output_count: 1,
            compute_probe: Some(compute_probe(
                kernel,
                image_inputs,
                2,
                DirectReframeKernelParameters::BYTES,
            )),
            requires_acceleration: require_acceleration,
            ..StageRequirement::default()
        });

        if options.transcode {
            let encoded = if ten_bit {
                make_p010(reframe.output_width, reframe.output_height, output_color)
            } else {
                make_nv12(reframe.output_width, reframe.output_height, output_color)
            };
            if !reframe.direct_p010_output {
                let (stage, name, pack_kernel, bytes) = if ten_bit {
                    (
                        OQ101_P010_ENCODE_STAGE,
                        "OQ101 RGBA16Float → P010",
                        P010_ENCODE_KERNEL,
                        P010EncodeKernelParameters::BYTES,
                    )
                } else {
                    (
                        OQ101_NV12_ENCODE_STAGE,
                        "OQ101 RGBA16Float → NV12",
                        NV12_ENCODE_KERNEL,
                        Nv12EncodeKernelParameters::BYTES,
                    )
                };
                graph.stages.push(StageRequirement {
                    stage,
                    name: name.to_owned(),
                    capability: capabilities::COMPUTE_PROVIDING,
                    output: encoded,
                    output_count: 1,
                    compute_probe: Some(compute_probe(pack_kernel, 1, 0, bytes)),
                    requires_acceleration: require_acceleration,
                    ..StageRequirement::default()
                });
            }
            graph.stages.push(StageRequirement {
                stage: OQ101_ENCODE_STAGE,
                name: "OQ101 encode".to_owned(),
                capability: capabilities::VIDEO_ENCODING,
                output: encoded,
                output_count: 1,
                ..StageRequirement::default()
            });
        }
        return Ok(graph);
    }

    // **柱面渲在它自己的分辨率上（3840×2160），不是输出分辨率。** "几何等价"不蕴含"逐像素
    // 等价"：渲在输出分辨率上的柱面多一倍采样、少一次双线性放大，成片比产品更清晰，而那在
    // 对拍上就是整幅的宽带差异（真素材十帧 mse_y ≈ 300 → 改后 13.8–60）。关掉全局旋转时
    // 没有人再放大，柱面只能直接渲在输出尺寸上（诊断路径）。
    let cylinder_output = if options.global_rotation {
        make_rgba16_float(
            configuration.cylinder_width,
            configuration.cylinder_height,
            options.color,
        )
    } else {
        make_rgba16_float(
            configuration.output_width,
            configuration.output_height,
            options.color,
        )
    };
    // 两块缓冲：网格的 master / slave texcoord 表。两个变体都要。
    let cylinder_probe = Some(if options.color_adjust {
        // 三张图加**七张逐列补偿表**。Metal 那条着色器只有这一个变体。
        compute_probe(
            CYLINDER_CPST_KERNEL,
            10,
            2,
            CylinderCpstKernelParameters::BYTES,
        )
    } else {
        // 三张图：slave 原图、master 原图、AI 拼好的 seam。
        compute_probe(CYLINDER_KERNEL, 3, 2, CylinderKernelParameters::BYTES)
    });
    graph.stages.push(StageRequirement {
        stage: OQ101_CYLINDER_STAGE,
        name: "OQ101 Cylinder".to_owned(),
        capability: capabilities::COMPUTE_PROVIDING,
        output: cylinder_output,
        compute_probe: cylinder_probe,
        requires_acceleration: require_acceleration,
        ..StageRequirement::default()
    });

    if options.global_rotation {
        graph.stages.push(StageRequirement {
            stage: OQ101_GLOBAL_ROTATION_STAGE,
            name: "OQ101 global rotation".to_owned(),
            capability: capabilities::COMPUTE_PROVIDING,
            output: make_rgba16_float(
                configuration.output_width,
                configuration.output_height,
                options.color,
            ),
            output_count: 1,
            compute_probe: Some(compute_probe(
                GLOBAL_ROTATION_KERNEL,
                1,
                0,
                GlobalRotationKernelParameters::BYTES,
            )),
            requires_acceleration: require_acceleration,
            ..StageRequirement::default()
        });
    }

    if options.transcode {
        let ten_bit = options.encode_input == Oq101EncodeInput::P010;
        let encoded = if ten_bit {
            make_p010(
                configuration.output_width,
                configuration.output_height,
                output_color,
            )
        } else {
            make_nv12(
                configuration.output_width,
                configuration.output_height,
                output_color,
            )
        };
        let (stage, name, kernel, bytes) = if ten_bit {
            (
                OQ101_P010_ENCODE_STAGE,
                "OQ101 RGBA16Float → P010",
                P010_ENCODE_KERNEL,
                P010EncodeKernelParameters::BYTES,
            )
        } else {
            (
                OQ101_NV12_ENCODE_STAGE,
                "OQ101 RGBA16Float → NV12",
                NV12_ENCODE_KERNEL,
                Nv12EncodeKernelParameters::BYTES,
            )
        };
        graph.stages.push(StageRequirement {
            stage,
            name: name.to_owned(),
            capability: capabilities::COMPUTE_PROVIDING,
            output: encoded,
            output_count: 1,
            compute_probe: Some(compute_probe(kernel, 1, 0, bytes)),
            requires_acceleration: require_acceleration,
            ..StageRequirement::default()
        });

        // 编码吃的是上一步打包出来的那张半平面，**不是** Cylinder 那张 `RGBA16Float`。
        graph.stages.push(StageRequirement {
            stage: OQ101_ENCODE_STAGE,
            name: "OQ101 encode".to_owned(),
            capability: capabilities::VIDEO_ENCODING,
            output: encoded,
            output_count: 1,
            ..StageRequirement::default()
        });
    }

    Ok(graph)
}
