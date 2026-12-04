// SPDX-License-Identifier: LicenseRef-Proprietary

//! AI 路径的 `PISFlowAi` 光流。
//!
//! AI 路径先按 maxclip 限制反向候选，再按绝对值选择流场分量。时序融合后，网格经过
//! 横向与纵向两遍 5 点卷积，warp 时按逐列阈值限制垂直位移。
//!
//! 模型推理是**无运行时依赖的 CPU 实现**：不 dlopen 任何厂商库，权重作为提取出来的数据
//! 资产随仓库提供（`data/recipe-studio/ai_flow_model_*.bin`，首次使用时解码并校验
//! 长度）。本文件是逐位复刻，按机械变换搬运，原有逐处说明"为什么不能整理"的注释全部保留。
//!
//! 内部沿用与传统光流相同的 [`View`] / [`Flow`] / [`Image`] 表示，只在公开入口与
//! provider 的 [`ImageSpan`] / [`FlowSpan`] 转换一次。
//!
//! ## 数值
//!
//! C++ 源文件没有关闭浮点收缩，这里允许最低有效位级别的差异；求值顺序、`f32` 中间类型与
//! 整数舍入仍逐字跟随 C++。`std::min` / `std::max` 的 NaN 语义与 Rust 的 `f32::min` /
//! `f32::max` 不同，凡是 C++ 用它们的地方都走 [`cpp_min`] / [`cpp_max`]。
//!
//! ## 与 provider-host 的关系
//!
//! 边界接合与 [`pano_provider_host::wrap_flow_edges`] 数值完全相同，直接复用；其余看似
//! 重复的核**语义不同**，不能替换：
//!
//! - 传统形变阈值使用固定重叠行数，AI 按原始 core 宽度缩放最小重叠；
//! - 时序滤波与 `flow_temporal::FusedTemporalFilter` 都对 alpha 与历史加权使用融合乘加，
//!   这里的状态还记录两张图各自的格式；
//! - `flow_resample::resize_flow` 用实测整数倒数表定位采样点，这里是普通 `f32` 除法；
//! - `ordinary_fixed16` 是定点卷积，这里的模型是 `f32` 卷积。

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

use pano_contracts::{ChannelOrder, ImageDescriptor, SampleType};
use pano_core::half::{decode_binary16, encode_binary16};
use pano_core::profile::ProfileScope;
use pano_core::{Error, ErrorCode, Result, Status, domain};
use pano_provider_host::{
    FlowBuffer, FlowSpan, ImageBuffer, ImageSpan, SharedMut, parallel_for_each_row_mut,
    parallel_for_rows, wrap_flow_edges,
};

use crate::ai_motion_rounding::round_motion_sum;
use crate::optical_flow::{FlowWarpOptions, FlowWarpedPair};
use crate::optical_flow_image::{
    Flow, FlowView, Image, PixelFormat, View, channel_count, has_alpha, logical_channel_index,
};

/// 模型输入宽度（固定张量尺寸）。
pub const AI_FLOW_INPUT_WIDTH: usize = 960;
/// 模型输入高度。
pub const AI_FLOW_INPUT_HEIGHT: usize = 96;
/// 模型输出宽度。
pub const AI_FLOW_OUTPUT_WIDTH: usize = 480;
/// 模型输出高度。
pub const AI_FLOW_OUTPUT_HEIGHT: usize = 48;

/// 宿主后处理的产品常量：融合的 maxclip。
pub const AI_FLOW_FUSION_MAX_CLIP: i32 = 7;
/// 边界接合的宽度。
pub const AI_FLOW_EDGE_WIDTH: usize = 10;
/// 边界接合的核边长。
pub const AI_FLOW_EDGE_KERNEL: usize = 5;
/// 7680 像素宽的 AI core 对应的标称最小重叠行数。
pub const AI_FLOW_MINIMUM_OVERLAP: usize = 45;

const INPUT_WIDTH: usize = AI_FLOW_INPUT_WIDTH;
const INPUT_HEIGHT: usize = AI_FLOW_INPUT_HEIGHT;
const OUTPUT_WIDTH: usize = AI_FLOW_OUTPUT_WIDTH;
const OUTPUT_HEIGHT: usize = AI_FLOW_OUTPUT_HEIGHT;
#[expect(clippy::excessive_precision, reason = "常量与 C++ 源码逐字一致")]
const INPUT_SCALE: f32 = 0.007_842_999_882_996_082;
const VALID_ALPHA_THRESHOLD: u8 = 128;
#[expect(clippy::excessive_precision, reason = "常量与 C++ 源码逐字一致")]
const MOTION_SCALE: f32 = 0.637_499_988_079_071;
#[expect(clippy::excessive_precision, reason = "常量与 C++ 源码逐字一致")]
const THRESHOLD_EPSILON: f32 = 9.999_999_974_752_427e-7;
#[expect(clippy::excessive_precision, reason = "常量与 C++ 源码逐字一致")]
const BOX_WEIGHT: f32 = 0.039_999_999_105_930_33;
#[expect(clippy::excessive_precision, reason = "常量与 C++ 源码逐字一致")]
const TEMPORAL_CENTER_CAP: f32 = 0.800_000_011_920_929;
#[expect(clippy::excessive_precision, reason = "常量与 C++ 源码逐字一致")]
const TEMPORAL_MINIMUM_ALPHA: f32 = 0.100_000_001_490_116_12;

#[expect(
    clippy::excessive_precision,
    reason = "系数是精确的二进制小数，与 C++ 源码逐字一致"
)]
const GAUSSIAN_KERNEL: [[f32; 5]; 5] = [
    [
        0.014_419_555_664_062_5,
        0.028_091_430_664_062_5,
        0.035_064_697_265_625,
        0.028_091_430_664_062_5,
        0.014_419_555_664_062_5,
    ],
    [
        0.028_091_430_664_062_5,
        0.054_687_5,
        0.068_298_339_843_75,
        0.054_687_5,
        0.028_091_430_664_062_5,
    ],
    [
        0.035_064_697_265_625,
        0.068_298_339_843_75,
        0.085_327_148_437_5,
        0.068_298_339_843_75,
        0.035_064_697_265_625,
    ],
    [
        0.028_091_430_664_062_5,
        0.054_687_5,
        0.068_298_339_843_75,
        0.054_687_5,
        0.028_091_430_664_062_5,
    ],
    [
        0.014_419_555_664_062_5,
        0.028_091_430_664_062_5,
        0.035_064_697_265_625,
        0.028_091_430_664_062_5,
        0.014_419_555_664_062_5,
    ],
];

fn error(code: ErrorCode, message: impl Into<String>) -> Error {
    Error::new(domain::CONTRACTS, code, message)
}

/// C++ `std::min(a, b)`：`b < a ? b : a`。NaN 与带符号零的取舍与 `f32::min` 不同。
fn cpp_min(a: f32, b: f32) -> f32 {
    if b < a { b } else { a }
}

/// C++ `std::max(a, b)`：`a < b ? b : a`。
fn cpp_max(a: f32, b: f32) -> f32 {
    if a < b { b } else { a }
}

// ---------------------------------------------------------------------------
// 嵌入模型
// ---------------------------------------------------------------------------

const PARAMETER_COUNT: usize = 716_076;
const CONVOLUTION_COUNT: usize = 79;
const CONVOLUTION_RECORD_BYTES: usize = 88;

static PARAMETER_BYTES: &[u8] =
    include_bytes!("../../../data/recipe-studio/ai_flow_model_parameters.bin");
static CONVOLUTION_BYTES: &[u8] =
    include_bytes!("../../../data/recipe-studio/ai_flow_model_convs.bin");

/// 一条卷积记录。整数字段在解码时已校验为正（padding 非负），并换成 `usize`，与 C++ 的
/// `static_cast<std::size_t>` 一致。
#[derive(Clone, Copy, Debug)]
struct EmbeddedConv {
    operation: usize,
    weight_offset: usize,
    bias_offset: usize,
    input_count: usize,
    output_count: usize,
    kernel_x: usize,
    kernel_y: usize,
    pad_x: usize,
    pad_y: usize,
    stride_x: usize,
    stride_y: usize,
    dilate_x: usize,
    dilate_y: usize,
    group: usize,
    relu: bool,
    relu6: bool,
}

#[derive(Debug)]
struct EmbeddedModel {
    parameters: Vec<f32>,
    convolutions: Vec<EmbeddedConv>,
}

fn read_u64(record: &[u8], offset: usize) -> Option<usize> {
    let bytes: [u8; 8] = record.get(offset..offset + 8)?.try_into().ok()?;
    usize::try_from(u64::from_le_bytes(bytes)).ok()
}

fn read_i32(record: &[u8], offset: usize) -> Option<i32> {
    let bytes: [u8; 4] = record.get(offset..offset + 4)?.try_into().ok()?;
    Some(i32::from_le_bytes(bytes))
}

fn read_bool(record: &[u8], offset: usize) -> Option<bool> {
    match record.get(offset)? {
        0 => Some(false),
        1 => Some(true),
        _ => None,
    }
}

/// 解码并校验一条卷积记录。C++ 的表是编译期常量，越界由构造保证；这里把那些前提
/// 显式校验一遍，之后的推理可以直接按下标访问参数。
fn decode_convolution(record: &[u8]) -> Option<EmbeddedConv> {
    let positive = |offset: usize| {
        read_i32(record, offset)
            .filter(|value| *value > 0)
            .map(|value| value as usize)
    };
    let non_negative = |offset: usize| {
        read_i32(record, offset)
            .filter(|value| *value >= 0)
            .map(|value| value as usize)
    };
    let convolution = EmbeddedConv {
        operation: read_u64(record, 0)?,
        weight_offset: read_u64(record, 8)?,
        bias_offset: read_u64(record, 24)?,
        input_count: positive(40)?,
        output_count: positive(44)?,
        kernel_x: positive(48)?,
        kernel_y: positive(52)?,
        pad_x: non_negative(56)?,
        pad_y: non_negative(60)?,
        stride_x: positive(64)?,
        stride_y: positive(68)?,
        dilate_x: positive(72)?,
        dilate_y: positive(76)?,
        group: positive(80)?,
        relu: read_bool(record, 84)?,
        relu6: read_bool(record, 85)?,
    };
    let weight_count = read_u64(record, 16)?;
    let bias_count = read_u64(record, 32)?;
    if convolution.input_count % convolution.group != 0
        || convolution.output_count % convolution.group != 0
    {
        return None;
    }
    let required_weights = convolution
        .output_count
        .checked_mul(convolution.input_count / convolution.group)?
        .checked_mul(convolution.kernel_x)?
        .checked_mul(convolution.kernel_y)?;
    let weights_end = convolution.weight_offset.checked_add(weight_count)?;
    let bias_end = convolution.bias_offset.checked_add(bias_count)?;
    if weight_count < required_weights
        || bias_count < convolution.output_count
        || weights_end > PARAMETER_COUNT
        || bias_end > PARAMETER_COUNT
    {
        return None;
    }
    Some(convolution)
}

fn decode_model() -> Result<EmbeddedModel> {
    // C++ 用 static_assert 保证的两个数量，在这里对应加载时的长度校验。
    if PARAMETER_BYTES.len() != PARAMETER_COUNT * 4 {
        return Err(error(
            ErrorCode::InvalidFormat,
            "PISFlowAi 嵌入参数数量不匹配",
        ));
    }
    if CONVOLUTION_BYTES.len() != CONVOLUTION_COUNT * CONVOLUTION_RECORD_BYTES {
        return Err(error(
            ErrorCode::InvalidFormat,
            "恢复的 PISFlowAi 图必须包含 79 个卷积",
        ));
    }
    // 位型按小端取出再 `from_bits`，与 C++ 的 memcpy 位转换等价；`include_bytes!` 不保证
    // 对齐，所以不做指针强转。
    let parameters = PARAMETER_BYTES
        .chunks_exact(4)
        .map(|bytes| f32::from_bits(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])))
        .collect();
    let mut convolutions = Vec::with_capacity(CONVOLUTION_COUNT);
    for record in CONVOLUTION_BYTES.chunks_exact(CONVOLUTION_RECORD_BYTES) {
        let Some(convolution) = decode_convolution(record) else {
            return Err(error(
                ErrorCode::InvalidFormat,
                "PISFlowAi 嵌入卷积表的记录无效",
            ));
        };
        convolutions.push(convolution);
    }
    Ok(EmbeddedModel {
        parameters,
        convolutions,
    })
}

fn embedded_model() -> Result<&'static EmbeddedModel> {
    static MODEL: OnceLock<Result<EmbeddedModel>> = OnceLock::new();
    match MODEL.get_or_init(decode_model) {
        Ok(model) => Ok(model),
        Err(failure) => Err(failure.clone()),
    }
}

/// 嵌入模型里的一条卷积记录，供**同一张图的其他后端**读取。
///
/// 存在的理由：GLES 那条推理跑的是同一个固定图、同一份权重。让它自己再解一遍
/// `data/recipe-studio/ai_flow_model_*.bin` 就有两份解码逻辑，而两份对"记录第 84
/// 字节是 relu"的理解一旦分叉，两个后端会给出不同的结果且都不报错。
#[derive(Clone, Copy, Debug)]
pub struct AiFlowConvolution {
    /// 图里的算子号（与张量号一致）。
    pub operation: usize,
    /// 权重在参数表里的元素下标。
    pub weight_offset: usize,
    /// 偏置在参数表里的元素下标。
    pub bias_offset: usize,
    /// 输入通道数。
    pub input_count: usize,
    /// 输出通道数。
    pub output_count: usize,
    /// 核宽。
    pub kernel_x: usize,
    /// 核高。
    pub kernel_y: usize,
    /// 横向填充。
    pub pad_x: usize,
    /// 纵向填充。
    pub pad_y: usize,
    /// 横向步长。
    pub stride_x: usize,
    /// 纵向步长。
    pub stride_y: usize,
    /// 横向膨胀。
    pub dilate_x: usize,
    /// 纵向膨胀。
    pub dilate_y: usize,
    /// 分组数。
    pub group: usize,
    /// 是否接 `ReLU`。
    pub relu: bool,
    /// 是否接 `ReLU6`。
    pub relu6: bool,
}

/// 嵌入模型的只读视图：参数表与卷积表。
///
/// 权重**只有一份**（`data/recipe-studio/ai_flow_model_parameters.bin`），host 复刻与
/// GLES 推理都从这里取。见 [`AiFlowConvolution`]。
#[derive(Debug)]
pub struct AiFlowModelView {
    parameters: &'static [f32],
    convolutions: Vec<AiFlowConvolution>,
}

impl AiFlowModelView {
    /// 全部参数（权重与偏置共用这一张表，下标见每条卷积记录）。
    #[must_use]
    pub fn parameters(&self) -> &[f32] {
        self.parameters
    }

    /// 全部卷积记录，按表里的顺序。
    #[must_use]
    pub fn convolutions(&self) -> &[AiFlowConvolution] {
        &self.convolutions
    }

    /// 按算子号取一条卷积。取不到返回 `None`——调用方据此如实报错，而不是退回首项。
    #[must_use]
    pub fn convolution(&self, operation: usize) -> Option<&AiFlowConvolution> {
        self.convolutions
            .iter()
            .find(|convolution| convolution.operation == operation)
    }
}

/// 取嵌入模型的只读视图。**与 host 复刻用的是同一份解码结果**（同一个 `OnceLock`）。
///
/// # Errors
///
/// 数据资产长度或记录内容不合法时返回 [`ErrorCode::InvalidFormat`]。
pub fn ai_flow_model_view() -> Result<&'static AiFlowModelView> {
    static VIEW: OnceLock<Result<AiFlowModelView>> = OnceLock::new();
    match VIEW.get_or_init(|| {
        let model = embedded_model()?;
        Ok(AiFlowModelView {
            parameters: &model.parameters,
            convolutions: model
                .convolutions
                .iter()
                .map(|convolution| AiFlowConvolution {
                    operation: convolution.operation,
                    weight_offset: convolution.weight_offset,
                    bias_offset: convolution.bias_offset,
                    input_count: convolution.input_count,
                    output_count: convolution.output_count,
                    kernel_x: convolution.kernel_x,
                    kernel_y: convolution.kernel_y,
                    pad_x: convolution.pad_x,
                    pad_y: convolution.pad_y,
                    stride_x: convolution.stride_x,
                    stride_y: convolution.stride_y,
                    dilate_x: convolution.dilate_x,
                    dilate_y: convolution.dilate_y,
                    group: convolution.group,
                    relu: convolution.relu,
                    relu6: convolution.relu6,
                })
                .collect(),
        })
    }) {
        Ok(view) => Ok(view),
        Err(failure) => Err(failure.clone()),
    }
}

#[derive(Clone, Debug, Default)]
struct Tensor {
    channels: usize,
    height: usize,
    width: usize,
    values: Vec<f32>,
}

impl Tensor {
    fn new(channels: usize, height: usize, width: usize) -> Self {
        Self {
            channels,
            height,
            width,
            values: vec![0.0; channels * height * width],
        }
    }

    fn plane_size(&self) -> usize {
        self.height * self.width
    }

    fn at(&self, channel: usize, row: usize, column: usize) -> f32 {
        self.values[(channel * self.height + row) * self.width + column]
    }

    fn at_mut(&mut self, channel: usize, row: usize, column: usize) -> &mut f32 {
        &mut self.values[(channel * self.height + row) * self.width + column]
    }
}

fn activate(values: &mut [f32], model: &EmbeddedConv) {
    if model.relu6 {
        for value in values {
            *value = value.clamp(0.0, 6.0);
        }
    } else if model.relu {
        for value in values {
            *value = cpp_max(*value, 0.0);
        }
    }
}

impl EmbeddedModel {
    fn convolution_for_operation(&self, operation: usize) -> Result<&EmbeddedConv> {
        // C++ 找不到时退回首项只为满足 noexcept 返回约束；调用点都来自下面的固定图，
        // 这里如实报错而不是悄悄换一个卷积。
        self.convolutions
            .iter()
            .find(|convolution| convolution.operation == operation)
            .ok_or_else(|| {
                error(
                    ErrorCode::InternalError,
                    "PISFlowAi 固定图引用了不存在的卷积",
                )
            })
    }

    fn convolve_pointwise(
        &self,
        input: &Tensor,
        model: &EmbeddedConv,
        output_height: usize,
        output_width: usize,
    ) -> Tensor {
        let input_per_group = model.input_count / model.group;
        let output_per_group = model.output_count / model.group;
        let mut output = Tensor::new(model.output_count, output_height, output_width);
        let output_plane = output.plane_size();
        let input_plane = input.plane_size();
        let weights = &self.parameters[model.weight_offset..];
        let bias = &self.parameters[model.bias_offset..];

        for (output_channel, destination) in
            output.values.chunks_exact_mut(output_plane).enumerate()
        {
            destination.fill(bias[output_channel]);
            let group = output_channel / output_per_group;
            let input_begin = group * input_per_group;
            for local_input in 0..input_per_group {
                let weight = weights[output_channel * input_per_group + local_input];
                let source_begin = (input_begin + local_input) * input_plane;
                let source = &input.values[source_begin..source_begin + input_plane];
                if model.stride_x == 1
                    && model.stride_y == 1
                    && output_height == input.height
                    && output_width == input.width
                {
                    for (target, value) in destination.iter_mut().zip(source) {
                        *target += *value * weight;
                    }
                    continue;
                }
                for row in 0..output_height {
                    let source_row = row * model.stride_y;
                    for column in 0..output_width {
                        let source_column = column * model.stride_x;
                        destination[row * output_width + column] +=
                            source[source_row * input.width + source_column] * weight;
                    }
                }
            }
            activate(destination, model);
        }
        output
    }

    fn convolve_spatial(
        &self,
        input: &Tensor,
        model: &EmbeddedConv,
        output_height: usize,
        output_width: usize,
    ) -> Tensor {
        let input_per_group = model.input_count / model.group;
        let output_per_group = model.output_count / model.group;
        let kernel_height = model.kernel_y;
        let kernel_width = model.kernel_x;
        let weights = &self.parameters[model.weight_offset..];
        let bias = &self.parameters[model.bias_offset..];
        let input_height = input.height as i64;
        let input_width = input.width as i64;
        let mut output = Tensor::new(model.output_count, output_height, output_width);

        for (output_channel, &bias_value) in bias[..model.output_count].iter().enumerate() {
            let group = output_channel / output_per_group;
            let input_begin = group * input_per_group;
            for row in 0..output_height {
                for column in 0..output_width {
                    let mut sum = bias_value;
                    for local_input in 0..input_per_group {
                        let input_channel = input_begin + local_input;
                        for kernel_row in 0..kernel_height {
                            let source_row = row as i64 * model.stride_y as i64
                                + kernel_row as i64 * model.dilate_y as i64
                                - model.pad_y as i64;
                            if source_row < 0 || source_row >= input_height {
                                continue;
                            }
                            for kernel_column in 0..kernel_width {
                                let source_column = column as i64 * model.stride_x as i64
                                    + kernel_column as i64 * model.dilate_x as i64
                                    - model.pad_x as i64;
                                if source_column < 0 || source_column >= input_width {
                                    continue;
                                }
                                let weight_index = ((output_channel * input_per_group
                                    + local_input)
                                    * kernel_height
                                    + kernel_row)
                                    * kernel_width
                                    + kernel_column;
                                sum += input.at(
                                    input_channel,
                                    source_row as usize,
                                    source_column as usize,
                                ) * weights[weight_index];
                            }
                        }
                    }
                    if model.relu6 {
                        sum = sum.clamp(0.0, 6.0);
                    } else if model.relu {
                        sum = cpp_max(sum, 0.0);
                    }
                    *output.at_mut(output_channel, row, column) = sum;
                }
            }
        }
        output
    }

    fn convolve(&self, input: &Tensor, operation: usize) -> Result<Tensor> {
        let model = self.convolution_for_operation(operation)?;
        let shape_error = || {
            error(
                ErrorCode::InternalError,
                "PISFlowAi 固定图的张量形状与卷积不一致",
            )
        };
        // C++ 的固定图保证形状自洽；这里校验一次，之后的下标访问不会越界。
        if input.channels != model.input_count || input.height == 0 || input.width == 0 {
            return Err(shape_error());
        }
        let effective_height = model.dilate_y * (model.kernel_y - 1) + 1;
        let effective_width = model.dilate_x * (model.kernel_x - 1) + 1;
        let output_height = (input.height + 2 * model.pad_y)
            .checked_sub(effective_height)
            .ok_or_else(shape_error)?
            / model.stride_y
            + 1;
        let output_width = (input.width + 2 * model.pad_x)
            .checked_sub(effective_width)
            .ok_or_else(shape_error)?
            / model.stride_x
            + 1;
        if model.kernel_x == 1 && model.kernel_y == 1 && model.pad_x == 0 && model.pad_y == 0 {
            return Ok(self.convolve_pointwise(input, model, output_height, output_width));
        }
        Ok(self.convolve_spatial(input, model, output_height, output_width))
    }
}

fn add(first: &Tensor, second: &Tensor) -> Tensor {
    let mut output = Tensor::new(first.channels, first.height, first.width);
    for ((target, a), b) in output
        .values
        .iter_mut()
        .zip(&first.values)
        .zip(&second.values)
    {
        *target = *a + *b;
    }
    output
}

fn multiply(input: &Tensor, factor: f32) -> Tensor {
    let mut output = Tensor::new(input.channels, input.height, input.width);
    for (target, value) in output.values.iter_mut().zip(&input.values) {
        *target = *value * factor;
    }
    output
}

fn concatenate(first: &Tensor, second: &Tensor) -> Tensor {
    let mut output = Tensor::new(first.channels + second.channels, first.height, first.width);
    let (head, tail) = output.values.split_at_mut(first.values.len());
    head.copy_from_slice(&first.values);
    for (target, value) in tail.iter_mut().zip(&second.values) {
        *target = *value;
    }
    output
}

fn resize_align_corners(input: &Tensor, output_height: usize, output_width: usize) -> Tensor {
    let mut output = Tensor::new(input.channels, output_height, output_width);
    let scale_y = if output_height > 1 {
        (input.height - 1) as f32 / (output_height - 1) as f32
    } else {
        0.0
    };
    let scale_x = if output_width > 1 {
        (input.width - 1) as f32 / (output_width - 1) as f32
    } else {
        0.0
    };
    for row in 0..output_height {
        let source_y = cpp_min(row as f32 * scale_y, (input.height - 1) as f32);
        let y0 = (source_y as usize).min(input.height - 1);
        let y1 = (y0 + 1).min(input.height - 1);
        let ty = source_y - y0 as f32;
        for column in 0..output_width {
            let source_x = cpp_min(column as f32 * scale_x, (input.width - 1) as f32);
            let x0 = (source_x as usize).min(input.width - 1);
            let x1 = (x0 + 1).min(input.width - 1);
            let tx = source_x - x0 as f32;
            for channel in 0..input.channels {
                let top = input.at(channel, y0, x0)
                    + (input.at(channel, y0, x1) - input.at(channel, y0, x0)) * tx;
                let bottom = input.at(channel, y1, x0)
                    + (input.at(channel, y1, x1) - input.at(channel, y1, x0)) * tx;
                *output.at_mut(channel, row, column) = top + (bottom - top) * ty;
            }
        }
    }
    output
}

fn image_channel(image: &View<'_>, row: usize, column: usize, channel: usize) -> f32 {
    let channels = channel_count(image.format);
    let pixel = &image.data[row * image.row_stride + column * channels..];
    if has_alpha(image.format) && pixel[3] < VALID_ALPHA_THRESHOLD {
        return 0.0;
    }
    if image.format == ChannelOrder::R {
        return f32::from(pixel[0]);
    }
    f32::from(pixel[logical_channel_index(image.format, channel)])
}

fn make_model_input(first: &View<'_>, second: &View<'_>) -> Tensor {
    let mut output = Tensor::new(6, INPUT_HEIGHT, INPUT_WIDTH);
    for row in 0..INPUT_HEIGHT {
        for column in 0..INPUT_WIDTH {
            for channel in 0..3 {
                *output.at_mut(channel, row, column) =
                    image_channel(first, row, column, channel) * INPUT_SCALE - 1.0;
                *output.at_mut(channel + 3, row, column) =
                    image_channel(second, row, column, channel) * INPUT_SCALE - 1.0;
            }
        }
    }
    output
}

/// 固定图。张量编号与恢复出来的原图一致，便于对照；返回 `(output0, output1)`。
fn run_model_graph(model: &EmbeddedModel, input: Tensor) -> Result<(Tensor, Tensor)> {
    let mut t = vec![Tensor::default(); 114];
    t[8] = input;
    t[10] = model.convolve(&t[8], 10)?;
    t[11] = model.convolve(&t[10], 11)?;
    t[12] = model.convolve(&t[11], 12)?;
    t[13] = model.convolve(&t[12], 13)?;
    t[14] = model.convolve(&t[13], 14)?;
    t[15] = model.convolve(&t[14], 15)?;
    t[16] = model.convolve(&t[15], 16)?;
    t[17] = model.convolve(&t[16], 17)?;
    t[18] = model.convolve(&t[17], 18)?;
    t[19] = model.convolve(&t[18], 19)?;
    t[20] = model.convolve(&t[19], 20)?;
    t[21] = model.convolve(&t[20], 21)?;
    t[22] = add(&t[21], &t[18]);
    t[23] = model.convolve(&t[22], 23)?;
    t[24] = model.convolve(&t[23], 24)?;
    t[25] = model.convolve(&t[24], 25)?;
    t[26] = add(&t[25], &t[22]);
    t[27] = model.convolve(&t[26], 27)?;
    t[28] = model.convolve(&t[27], 28)?;
    t[29] = model.convolve(&t[28], 29)?;
    t[30] = add(&t[29], &t[26]);
    t[31] = model.convolve(&t[30], 31)?;
    t[32] = model.convolve(&t[31], 32)?;
    t[33] = model.convolve(&t[32], 33)?;
    t[34] = add(&t[33], &t[30]);
    t[35] = model.convolve(&t[34], 35)?;
    t[36] = model.convolve(&t[35], 36)?;
    t[37] = model.convolve(&t[36], 37)?;
    t[38] = add(&t[37], &t[34]);
    t[39] = model.convolve(&t[38], 39)?;
    t[40] = model.convolve(&t[39], 40)?;
    t[41] = model.convolve(&t[40], 41)?;
    t[42] = add(&t[41], &t[38]);
    t[43] = model.convolve(&t[42], 43)?;
    t[44] = model.convolve(&t[43], 44)?;
    t[45] = model.convolve(&t[44], 45)?;
    t[46] = add(&t[45], &t[42]);
    t[47] = model.convolve(&t[46], 47)?;
    t[48] = model.convolve(&t[47], 48)?;
    t[49] = model.convolve(&t[48], 49)?;

    // output1 分支。
    t[50] = model.convolve(&t[49], 50)?;
    t[51] = model.convolve(&t[50], 51)?;
    t[52] = model.convolve(&t[51], 52)?;
    t[53] = model.convolve(&t[52], 53)?;
    t[54] = model.convolve(&t[53], 54)?;
    t[56] = resize_align_corners(&t[54], 24, 240);
    t[57] = model.convolve(&t[56], 57)?;
    t[58] = model.convolve(&t[57], 58)?;
    t[59] = model.convolve(&t[14], 59)?;
    t[60] = model.convolve(&t[59], 60)?;
    t[61] = model.convolve(&t[60], 61)?;
    t[62] = model.convolve(&t[61], 62)?;
    t[63] = model.convolve(&t[62], 63)?;
    t[64] = model.convolve(&t[63], 64)?;
    t[65] = model.convolve(&t[64], 65)?;
    t[66] = concatenate(&t[58], &t[65]);
    t[67] = model.convolve(&t[66], 67)?;
    t[68] = model.convolve(&t[67], 68)?;
    t[69] = model.convolve(&t[68], 69)?;
    t[70] = add(&t[56], &t[69]);
    t[72] = multiply(&t[70], 2.0);
    t[73] = resize_align_corners(&t[72], 48, 480);
    t[74] = model.convolve(&t[73], 74)?;
    t[75] = model.convolve(&t[74], 75)?;
    t[76] = model.convolve(&t[12], 76)?;
    t[77] = model.convolve(&t[76], 77)?;
    t[78] = model.convolve(&t[77], 78)?;
    t[79] = model.convolve(&t[78], 79)?;
    t[80] = model.convolve(&t[79], 80)?;
    t[81] = concatenate(&t[75], &t[80]);
    t[82] = model.convolve(&t[81], 82)?;
    t[83] = model.convolve(&t[82], 83)?;
    t[84] = model.convolve(&t[83], 84)?;
    t[85] = add(&t[73], &t[84]);

    // output0 分支。
    t[87] = model.convolve(&t[49], 87)?;
    t[88] = model.convolve(&t[87], 88)?;
    t[89] = model.convolve(&t[88], 89)?;
    t[90] = model.convolve(&t[89], 90)?;
    t[91] = model.convolve(&t[90], 91)?;
    t[92] = resize_align_corners(&t[91], 24, 240);
    t[93] = model.convolve(&t[92], 93)?;
    t[94] = model.convolve(&t[93], 94)?;
    t[95] = model.convolve(&t[63], 95)?;
    t[96] = model.convolve(&t[95], 96)?;
    t[97] = concatenate(&t[94], &t[96]);
    t[98] = model.convolve(&t[97], 98)?;
    t[99] = model.convolve(&t[98], 99)?;
    t[100] = model.convolve(&t[99], 100)?;
    t[101] = add(&t[92], &t[100]);
    t[102] = multiply(&t[101], 2.0);
    t[103] = resize_align_corners(&t[102], 48, 480);
    t[104] = model.convolve(&t[103], 104)?;
    t[105] = model.convolve(&t[104], 105)?;
    t[106] = model.convolve(&t[78], 106)?;
    t[107] = model.convolve(&t[106], 107)?;
    t[108] = concatenate(&t[105], &t[107]);
    t[109] = model.convolve(&t[108], 109)?;
    t[110] = model.convolve(&t[109], 110)?;
    t[111] = model.convolve(&t[110], 111)?;
    t[112] = add(&t[103], &t[111]);

    let second = std::mem::take(&mut t[85]);
    let first = std::mem::take(&mut t[112]);
    Ok((first, second))
}

fn convert_flow(tensor: &Tensor) -> Flow {
    let row_stride = tensor.width * 2;
    let mut output = Flow {
        width: tensor.width,
        height: tensor.height,
        row_stride,
        values: vec![0.0; row_stride * tensor.height],
    };
    for row in 0..tensor.height {
        for column in 0..tensor.width {
            let offset = row * row_stride + column * 2;
            output.values[offset] = tensor.at(0, row, column);
            output.values[offset + 1] = tensor.at(1, row, column);
        }
    }
    output
}

fn validate_input(image: &View<'_>, name: &str) -> Status {
    image.validate()?;
    if image.width != INPUT_WIDTH || image.height != INPUT_HEIGHT {
        return Err(error(
            ErrorCode::InvalidArgument,
            format!("{name} 必须使用 PISFlowAi 固定的 960x96 尺寸"),
        ));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// 图像预处理
// ---------------------------------------------------------------------------

/// 舍入到 binary16 再扩回 `f32`。C++ 自带的 `floatToHalfBits` / `halfBitsToFloat` 与
/// `pano_core::half` 逐位相同（就近偶数、NaN 安静化为 `0x7e00`），直接复用。
fn half_round(value: f32) -> f32 {
    decode_binary16(encode_binary16(value))
}

fn quantize_unorm8(normalized: f32) -> u8 {
    // `std::lround`：就近、平局远离零，正是 `f32::round`。
    (normalized.clamp(0.0, 1.0) * 255.0).round() as u8
}

fn sample_image_linear(image: &View<'_>, source_x: f32, source_y: f32) -> [f32; 4] {
    let floor_x = source_x.floor();
    let floor_y = source_y.floor();
    let raw_x0 = floor_x as i64;
    let raw_y0 = floor_y as i64;
    let last_x = (image.width - 1) as i64;
    let last_y = (image.height - 1) as i64;
    let x0 = raw_x0.clamp(0, last_x) as usize;
    let x1 = (raw_x0 + 1).clamp(0, last_x) as usize;
    let y0 = raw_y0.clamp(0, last_y) as usize;
    let y1 = (raw_y0 + 1).clamp(0, last_y) as usize;
    let tx = source_x - floor_x;
    let ty = source_y - floor_y;
    let channels = channel_count(image.format);
    let alpha = has_alpha(image.format);
    let mut output = [0.0f32; 4];
    for (channel, target) in output.iter_mut().enumerate() {
        // 读的是**物理**分量号：输出也按源图的物理顺序写回，两边一致。
        let read = |x: usize, y: usize| -> f32 {
            let pixel = &image.data[y * image.row_stride + x * channels..];
            if channel == 3 {
                return if alpha { f32::from(pixel[3]) } else { 255.0 };
            }
            if image.format == ChannelOrder::R {
                return f32::from(pixel[0]);
            }
            f32::from(pixel[channel])
        };
        let top = read(x0, y0) + (read(x1, y0) - read(x0, y0)) * tx;
        let bottom = read(x0, y1) + (read(x1, y1) - read(x0, y1)) * tx;
        *target = top + (bottom - top) * ty;
    }
    output
}

fn convert_to_rgba8(source: &View<'_>) -> Result<Image> {
    let mut output = Image::allocate(source.width, source.height, ChannelOrder::Rgba)?;
    let row_bytes = source.width * 4;
    if source.format == ChannelOrder::Rgba {
        for y in 0..source.height {
            output.row_mut(y)[..row_bytes].copy_from_slice(&source.row(y)[..row_bytes]);
        }
        return Ok(output);
    }
    let source_channels = channel_count(source.format);
    let alpha = has_alpha(source.format);
    for y in 0..source.height {
        let input_row = source.row(y);
        let output_row = output.row_mut(y);
        for x in 0..source.width {
            let input = &input_row[x * source_channels..];
            let destination = &mut output_row[x * 4..x * 4 + 4];
            if source.format == ChannelOrder::R {
                destination[0] = input[0];
                destination[1] = input[0];
                destination[2] = input[0];
                destination[3] = 255;
            } else {
                destination[0] = input[logical_channel_index(source.format, 0)];
                destination[1] = input[logical_channel_index(source.format, 1)];
                destination[2] = input[logical_channel_index(source.format, 2)];
                destination[3] = if alpha { input[3] } else { 255 };
            }
        }
    }
    Ok(output)
}

fn copy_image_preserving_format(source: &View<'_>) -> Result<Image> {
    let mut output = Image::allocate(source.width, source.height, source.format)?;
    let packed_row = source.width * channel_count(source.format);
    for y in 0..source.height {
        output.row_mut(y)[..packed_row].copy_from_slice(&source.row(y)[..packed_row]);
    }
    Ok(output)
}

/// 第一张图底部 19 行、第二张图顶部 20 行的 alpha 清零。两张图必须同尺寸且是四通道。
fn clear_vertical_alpha_edges(first: &mut Image, second: &mut Image) {
    let height = first.height;
    for y in 0..height {
        let clear_first = height >= 20 && y > height - 20;
        let clear_second = y < 20;
        if !clear_first && !clear_second {
            continue;
        }
        for x in 0..first.width {
            if clear_first {
                first.pixels[y * first.row_stride + x * 4 + 3] = 0;
            }
            if clear_second {
                second.pixels[y * second.row_stride + x * 4 + 3] = 0;
            }
        }
    }
}

fn resize_rgba8_half(source: &View<'_>, width: usize, height: usize) -> Result<Image> {
    let mut output = Image::allocate(width, height, ChannelOrder::Rgba)?;
    let scale_x = source.width as f32 / width as f32;
    let scale_y = source.height as f32 / height as f32;
    let row_stride = output.row_stride;
    parallel_for_each_row_mut(&mut output.pixels, row_stride, height, |y, row| {
        let source_y = (y as f32 + 0.5) * scale_y - 0.5;
        for x in 0..width {
            let source_x = (x as f32 + 0.5) * scale_x - 0.5;
            let pixel = sample_image_linear(source, source_x, source_y);
            let destination = &mut row[x * 4..x * 4 + 4];
            for (target, value) in destination.iter_mut().zip(pixel) {
                // DualResampleImageTexture 的返回类型是 half4；先按 half 舍入，再写回
                // BGRA8/RGBA8 unorm render target。
                *target = quantize_unorm8(half_round(value * (1.0 / 255.0)));
            }
        }
    });
    Ok(output)
}

fn gaussian_resample_rgba8(source: &View<'_>, width: usize, height: usize) -> Result<Image> {
    let mut output = Image::allocate(width, height, ChannelOrder::Rgba)?;
    let scale_x = source.width as f32 / width as f32;
    let scale_y = source.height as f32 / height as f32;
    let row_stride = output.row_stride;
    parallel_for_each_row_mut(&mut output.pixels, row_stride, height, |y, row| {
        let center_y = (y as f32 + 0.5) * scale_y - 0.5;
        for x in 0..width {
            let center_x = (x as f32 + 0.5) * scale_x - 0.5;
            let mut rgb = [0.0f32; 3];
            for (kernel_row, kernel_y) in GAUSSIAN_KERNEL.iter().zip(-2i32..=2) {
                for (weight, kernel_x) in kernel_row.iter().zip(-2i32..=2) {
                    let sample = sample_image_linear(
                        source,
                        center_x + kernel_x as f32,
                        center_y + kernel_y as f32,
                    );
                    for (sum, value) in rgb.iter_mut().zip(sample) {
                        *sum += value * (1.0 / 255.0) * *weight;
                    }
                }
            }
            let center = sample_image_linear(source, center_x, center_y);
            let destination = &mut row[x * 4..x * 4 + 4];
            for (target, value) in destination.iter_mut().zip(rgb) {
                *target = quantize_unorm8(value);
            }
            // Gaussian AIR 在循环外重新读取中心像素并只复制 alpha。
            destination[3] = quantize_unorm8(center[3] * (1.0 / 255.0));
        }
    });
    Ok(output)
}

// ---------------------------------------------------------------------------
// 内部结果表示
// ---------------------------------------------------------------------------

struct WarpedPairInternal {
    upper: Image,
    lower: Image,
}

#[derive(Clone, Debug, Default)]
struct ModelOutputInternal {
    first_to_second: Flow,
    second_to_first: Flow,
}

/// 与公开的 [`AiFlowResult`] 同形，但用内部的 [`Flow`]。
#[derive(Debug)]
struct AiFlowResultInternal {
    source_width: usize,
    source_height: usize,
    model_output: ModelOutputInternal,
    first_to_second_grid: Flow,
    second_to_first_grid: Flow,
    alignment_grid: Flow,
    first_to_second: Flow,
    second_to_first: Flow,
    alignment: Flow,
    computation_width: usize,
    computation_height: usize,
    flow_scale_w: f32,
    flow_scale_h: f32,
    flow_thresholds: Vec<f32>,
    filtered_vertical_alpha_edges: bool,
}

struct PreparedInputsInternal {
    first_model: Image,
    second_model: Image,
    first_motion: Image,
    second_motion: Image,
}

fn prepare_pipeline(
    first: &View<'_>,
    second: &View<'_>,
    motion_width: usize,
    motion_height: usize,
    filter_vertical_alpha_edges: bool,
) -> Result<PreparedInputsInternal> {
    first.validate()?;
    second.validate()?;
    if first.width != second.width || first.height != second.height {
        return Err(error(
            ErrorCode::InvalidArgument,
            "PISFlowAi 预处理的两张输入必须具有相同尺寸",
        ));
    }
    if first.format != second.format {
        return Err(error(
            ErrorCode::InvalidFormat,
            "PISFlowAi 预处理的两张输入必须具有相同像素格式",
        ));
    }
    if motion_width == 0 || motion_height == 0 {
        return Err(error(
            ErrorCode::InvalidArgument,
            "PISFlowAi motion 纹理尺寸不能为空",
        ));
    }

    let mut first_filtered = convert_to_rgba8(first)?;
    let mut second_filtered = convert_to_rgba8(second)?;
    if filter_vertical_alpha_edges {
        clear_vertical_alpha_edges(&mut first_filtered, &mut second_filtered);
    }

    let mut first_level = first_filtered;
    let mut second_level = second_filtered;
    if first.height as f64 / INPUT_HEIGHT as f64 > 4.0 {
        loop {
            let next_width = first_level.width / 2;
            let next_height = first_level.height / 2;
            if next_width == 0 || next_height == 0 {
                return Err(error(
                    ErrorCode::Unsupported,
                    "PISFlowAi 二分预处理产生了空纹理",
                ));
            }
            let next_first = resize_rgba8_half(&first_level.view(), next_width, next_height)?;
            let next_second = resize_rgba8_half(&second_level.view(), next_width, next_height)?;
            first_level = next_first;
            second_level = next_second;
            if first_level.height as f64 / (INPUT_HEIGHT as f64) < 4.0 {
                break;
            }
        }
    }

    let first_model = gaussian_resample_rgba8(&first_level.view(), INPUT_WIDTH, INPUT_HEIGHT)?;
    let second_model = gaussian_resample_rgba8(&second_level.view(), INPUT_WIDTH, INPUT_HEIGHT)?;

    // motion 图**完全由 model 图决定**：同一个 5×5 Gaussian，换一个目标尺寸。这一点是
    // stage 能拆开的理由——它不需要原始 seam，只需要上一步的产物。
    let first_motion = gaussian_resample_rgba8(&first_model.view(), motion_width, motion_height)?;
    let second_motion = gaussian_resample_rgba8(&second_model.view(), motion_width, motion_height)?;
    Ok(PreparedInputsInternal {
        first_model,
        second_model,
        first_motion,
        second_motion,
    })
}

// ---------------------------------------------------------------------------
// 光流工具
// ---------------------------------------------------------------------------

fn resize_flow_to_input(source: &Flow, width: usize, height: usize) -> Flow {
    let row_stride = width * 2;
    let mut output = Flow {
        width,
        height,
        row_stride,
        values: vec![0.0; row_stride * height],
    };
    let coordinate_scale_x = source.width as f32 / width as f32;
    let coordinate_scale_y = source.height as f32 / height as f32;
    let displacement_scale_x = width as f32 / source.width as f32;
    let displacement_scale_y = height as f32 / source.height as f32;
    let last_x = (source.width - 1) as i64;
    let last_y = (source.height - 1) as i64;
    for y in 0..height {
        let raw_y = (y as f32 + 0.5) * coordinate_scale_y - 0.5;
        let floor_y = raw_y.floor();
        let iy0 = floor_y as i64;
        let y0 = iy0.clamp(0, last_y) as usize;
        let y1 = (iy0 + 1).clamp(0, last_y) as usize;
        let ty = raw_y - floor_y;
        for x in 0..width {
            let raw_x = (x as f32 + 0.5) * coordinate_scale_x - 0.5;
            let floor_x = raw_x.floor();
            let ix0 = floor_x as i64;
            let x0 = ix0.clamp(0, last_x) as usize;
            let x1 = (ix0 + 1).clamp(0, last_x) as usize;
            let tx = raw_x - floor_x;
            for channel in 0..2 {
                let at =
                    |sx: usize, sy: usize| source.values[sy * source.row_stride + sx * 2 + channel];
                let top = at(x0, y0) + (at(x1, y0) - at(x0, y0)) * tx;
                let bottom = at(x0, y1) + (at(x1, y1) - at(x0, y1)) * tx;
                let scale = if channel == 0 {
                    displacement_scale_x
                } else {
                    displacement_scale_y
                };
                output.values[y * row_stride + x * 2 + channel] =
                    (top + (bottom - top) * ty) * scale;
            }
        }
    }
    output
}

/// 取左上角 `width × height` 的产品网格。
///
/// C++ 不检查源是否够大（模型输出总是 480×48）；这里的模型输出可能来自外部，越界会
/// panic，所以如实拒绝。
fn crop_flow_grid(source: &Flow, width: usize, height: usize) -> Result<Flow> {
    if source.width < width || source.height < height {
        return Err(error(
            ErrorCode::InvalidArgument,
            "PISFlowAi 模型输出小于产品网格",
        ));
    }
    let row_stride = width * 2;
    let mut output = Flow {
        width,
        height,
        row_stride,
        values: vec![0.0; row_stride * height],
    };
    for y in 0..height {
        let begin = y * source.row_stride;
        output.values[y * row_stride..(y + 1) * row_stride]
            .copy_from_slice(&source.values[begin..begin + row_stride]);
    }
    Ok(output)
}

fn copy_flow(source: &FlowView<'_>) -> Flow {
    let row_stride = source.width * 2;
    let mut output = Flow {
        width: source.width,
        height: source.height,
        row_stride,
        values: vec![0.0; row_stride * source.height],
    };
    for y in 0..source.height {
        output.values[y * row_stride..(y + 1) * row_stride]
            .copy_from_slice(&source.row(y)[..row_stride]);
    }
    output
}

fn validate_flow_pair(first: &FlowView<'_>, second: &FlowView<'_>) -> Status {
    first.validate()?;
    second.validate()?;
    if first.width != second.width || first.height != second.height {
        return Err(error(
            ErrorCode::InvalidArgument,
            "PISFlowAi 两路方向流必须具有相同尺寸",
        ));
    }
    Ok(())
}

fn sample_flow_normalized(flow: &FlowView<'_>, u: f32, v: f32) -> [f32; 2] {
    let source_x = (u * flow.width as f32 - 0.5).clamp(0.0, (flow.width - 1) as f32);
    let source_y = (v * flow.height as f32 - 0.5).clamp(0.0, (flow.height - 1) as f32);
    let x0 = source_x.floor() as usize;
    let y0 = source_y.floor() as usize;
    let x1 = (x0 + 1).min(flow.width - 1);
    let y1 = (y0 + 1).min(flow.height - 1);
    let tx = source_x - x0 as f32;
    let ty = source_y - y0 as f32;
    let mut output = [0.0f32; 2];
    for (channel, target) in output.iter_mut().enumerate() {
        let at = |x: usize, y: usize| flow.data[y * flow.row_stride + x * 2 + channel];
        let top = at(x0, y0) + (at(x1, y0) - at(x0, y0)) * tx;
        let bottom = at(x0, y1) + (at(x1, y1) - at(x0, y1)) * tx;
        *target = top + (bottom - top) * ty;
    }
    output
}

fn sample_image_at_center(source: &View<'_>, center_x: f32, center_y: f32, destination: &mut [u8]) {
    let sampled = sample_image_linear(source, center_x - 0.5, center_y - 0.5);
    let channels = channel_count(source.format);
    // `std::lround`：就近、平局远离零。
    let quantize = |value: f32| value.clamp(0.0, 255.0).round() as u8;
    if source.format == ChannelOrder::R {
        destination[0] = quantize(sampled[0]);
        return;
    }
    for (target, value) in destination[..channels].iter_mut().zip(sampled) {
        *target = quantize(value);
    }
}

fn alpha_at(image: &View<'_>, x: usize, y: usize) -> f32 {
    if !has_alpha(image.format) {
        return 1.0;
    }
    f32::from(image.data[y * image.row_stride + x * 4 + 3]) * (1.0 / 255.0)
}

// ---------------------------------------------------------------------------
// 后处理核
// ---------------------------------------------------------------------------

fn fuse_ai_flows_from_views(
    first_to_second: &FlowView<'_>,
    second_to_first: &FlowView<'_>,
    maxclip: i32,
) -> Result<Flow> {
    let _profile = ProfileScope::new("ordinary.flow.fusion");
    validate_flow_pair(first_to_second, second_to_first)?;
    if maxclip < 0 {
        return Err(error(
            ErrorCode::InvalidArgument,
            "PISFlowAi fusionMaxFlow 的 maxclip 不能为负数",
        ));
    }

    let row_stride = first_to_second.width * 2;
    let mut output = Flow {
        width: first_to_second.width,
        height: first_to_second.height,
        row_stride,
        values: vec![0.0; row_stride * first_to_second.height],
    };
    let clip = maxclip as f32;
    for y in 0..output.height {
        for x in 0..output.width {
            for channel in 0..2 {
                let first = first_to_second.data[y * first_to_second.row_stride + x * 2 + channel];
                let second = second_to_first.data[y * second_to_first.row_stride + x * 2 + channel];
                if !first.is_finite() || !second.is_finite() {
                    return Err(error(
                        ErrorCode::InvalidArgument,
                        "PISFlowAi fusionMaxFlow 输入包含非有限值",
                    ));
                }

                let left_candidate = cpp_min(-first, clip);
                let left = if left_candidate.abs() > second.abs() {
                    left_candidate
                } else {
                    second
                };
                let right_candidate = cpp_max(-second, -clip);
                let right = if right_candidate.abs() > first.abs() {
                    right_candidate
                } else {
                    first
                };
                output.values[y * row_stride + x * 2 + channel] = 0.5 * (right - left);
            }
        }
    }
    Ok(output)
}

fn filter_ai_flow_box5x5_from_views(source: &FlowView<'_>) -> Result<Flow> {
    let _profile = ProfileScope::new("ordinary.flow.box5");
    source.validate()?;
    let row_stride = source.width * 2;
    let mut output = Flow {
        width: source.width,
        height: source.height,
        row_stride,
        values: vec![0.0; row_stride * source.height],
    };
    let mut horizontal = vec![0.0; row_stride * source.height];
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("fma") {
        // SAFETY: FMA and the OS support for the required vector registers were detected.
        unsafe { box5_fma(source, &mut horizontal, &mut output.values) };
        return Ok(output);
    }
    box5_rows(source, &mut horizontal, &mut output.values);
    Ok(output)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "fma")]
unsafe fn box5_fma(source: &FlowView<'_>, horizontal: &mut [f32], output: &mut [f32]) {
    box5_rows(source, horizontal, output);
}

// Inline the same arithmetic into the portable and hardware-FMA entry points.
#[cfg_attr(target_arch = "x86_64", inline(always))]
fn box5_rows(source: &FlowView<'_>, horizontal: &mut [f32], output: &mut [f32]) {
    // MPS separates its 0.04f kernel into two distinct binary32 factors.
    const HORIZONTAL_WEIGHT: f32 = 1.0 / 5.0;
    const VERTICAL_WEIGHT: f32 = BOX_WEIGHT / HORIZONTAL_WEIGHT;
    let row_stride = 2 * source.width;
    for (y, row) in horizontal.chunks_exact_mut(row_stride).enumerate() {
        let start = y * source.row_stride;
        let input = &source.data[start..start + row_stride];
        let border = |x: usize, pair: &mut [f32]| {
            for dx in -2..=2 {
                let sx = x.saturating_add_signed(dx).min(source.width - 1);
                pair[0] = HORIZONTAL_WEIGHT.mul_add(input[2 * sx], pair[0]);
                pair[1] = HORIZONTAL_WEIGHT.mul_add(input[2 * sx + 1], pair[1]);
            }
        };
        let left = source.width.min(2);
        let right = source.width.saturating_sub(2).max(left);
        for (x, pair) in row[..2 * left].chunks_exact_mut(2).enumerate() {
            border(x, pair);
        }
        if right > left {
            let interior = &mut row[2 * left..2 * right];
            for tap in 0..5 {
                for (sum, &sample) in interior.iter_mut().zip(&input[2 * tap..]) {
                    *sum = HORIZONTAL_WEIGHT.mul_add(sample, *sum);
                }
            }
        }
        for (i, pair) in row[2 * right..].chunks_exact_mut(2).enumerate() {
            border(right + i, pair);
        }
    }
    for (y, row) in output.chunks_exact_mut(row_stride).enumerate() {
        for dy in -2..=2 {
            let sy = y.saturating_add_signed(dy).min(source.height - 1);
            let input = &horizontal[sy * row_stride..(sy + 1) * row_stride];
            for (sum, &sample) in row.iter_mut().zip(input) {
                *sum = VERTICAL_WEIGHT.mul_add(sample, *sum);
            }
        }
    }
}

fn process_ai_flow_wrap_edges_from_views(source: &FlowView<'_>) -> Result<Flow> {
    let _profile = ProfileScope::new("ordinary.flow.wrap");
    source.validate()?;
    if source.width < AI_FLOW_EDGE_WIDTH {
        return Err(error(
            ErrorCode::Unsupported,
            "PISFlowAi edgeProcess 要求光流宽度至少为 10",
        ));
    }
    // 拼接 → 中心 10 列取均值 → 5×5 reflect-101 均值 → 写回两端：与 provider-host 的边界
    // 接合逐位相同（同一累加顺序、同一除数），前置校验在这里按本单元的错误信息先做。
    let processed = wrap_flow_edges(&FlowSpan {
        values: source.data,
        width: source.width,
        height: source.height,
        row_stride: source.row_stride,
    })?;
    Ok(Flow {
        width: processed.width,
        height: processed.height,
        row_stride: processed.row_stride,
        values: processed.values,
    })
}

fn calculate_ai_flow_thresholds_from_views(
    first: &View<'_>,
    second: &View<'_>,
) -> Result<Vec<f32>> {
    first.validate()?;
    second.validate()?;
    if first.width != second.width || first.height != second.height {
        return Err(error(
            ErrorCode::InvalidArgument,
            "PISFlowAi flow threshold 输入必须具有相同尺寸",
        ));
    }
    if first.format != second.format {
        return Err(error(
            ErrorCode::InvalidFormat,
            "PISFlowAi flow threshold 输入必须具有相同像素格式",
        ));
    }
    if first.width > i32::MAX as usize || first.height > i32::MAX as usize {
        return Err(error(
            ErrorCode::OutOfBounds,
            "PISFlowAi flow threshold 输入尺寸超过 int32",
        ));
    }

    let mut output = vec![0.0f32; first.width];
    let height = first.height as i32;
    let shared = SharedMut::new(&mut output);
    parallel_for_rows(first.width, |begin, end| {
        // SAFETY: 每次回调只写自己分到的列区间，`parallel_for_rows` 交出的区间互不重叠。
        let output = unsafe { shared.slice(begin, end) };
        for x in begin..end {
            let mut top = 0i32;
            for y in (0..height).rev() {
                if alpha_at(second, x, y as usize) < 0.5 {
                    top = y + 1;
                    break;
                }
            }

            let mut bottom = height - 1;
            for y in 0..height {
                if alpha_at(first, x, y as usize) < 0.5 {
                    bottom = if y == 0 { 0 } else { y - 1 };
                    break;
                }
            }

            output[x - begin] = threshold_from_bounds(bottom, top, first.width, height);
        }
    });
    Ok(output)
}

pub(crate) fn threshold_from_bounds(
    upper_last: i32,
    lower_first: i32,
    width: usize,
    height: i32,
) -> f32 {
    // calFlowThreAdaptiveShader scales the minimum overlap by core width.
    let minimum = (width as f32) * f32::from_bits(0x3bc0_0001);
    let overlap = (upper_last - lower_first) as f32;
    if overlap < minimum {
        return 0.0;
    }
    let half = (overlap - minimum) * 0.5;
    let h = height as f32 + THRESHOLD_EPSILON;
    let denominator = (half - upper_last as f32).mul_add(h.recip(), 1.0);
    let upper = half.mul_add(denominator.recip(), THRESHOLD_EPSILON);
    let lower = (h * half).mul_add((lower_first as f32 + half).recip(), THRESHOLD_EPSILON);
    cpp_min(cpp_min(upper, lower), height as f32)
}

/// 每个 RGBA8 字节对的归一化 half 差值的绝对值，`[a * 256 + b]`。
///
/// motion 输入是 RGBA8，差值只取决于两个字节，所以整张表只物化一次；不用架构内建函数，
/// 也不改浮点舍入模式。
fn byte_difference_table() -> &'static [f32] {
    static TABLE: OnceLock<Vec<f32>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut normalized = [0.0f32; 256];
        for (index, value) in normalized.iter_mut().enumerate() {
            *value = half_round(index as f32 * (1.0 / 255.0));
        }
        let mut table = vec![0.0f32; 256 * 256];
        for (a, row) in table.chunks_exact_mut(256).enumerate() {
            for (b, value) in row.iter_mut().enumerate() {
                *value = half_round(normalized[a] - normalized[b]).abs();
            }
        }
        table
    })
}

fn apply_ai_temporal_filter_from_views(
    first_motion: &View<'_>,
    second_motion: &View<'_>,
    current_fusion: &FlowView<'_>,
    temporal_state: &mut AiTemporalState,
) -> Result<Flow> {
    let _profile = ProfileScope::new("ordinary.flow.temporal");
    first_motion.validate()?;
    second_motion.validate()?;
    current_fusion.validate()?;
    if first_motion.width != second_motion.width
        || first_motion.height != second_motion.height
        || first_motion.width != current_fusion.width
        || first_motion.height != current_fusion.height
    {
        return Err(error(
            ErrorCode::InvalidArgument,
            "PISFlowAi motion 图与融合流必须具有相同尺寸",
        ));
    }
    if first_motion.format != second_motion.format {
        return Err(error(
            ErrorCode::InvalidFormat,
            "PISFlowAi 时序滤波的两张 motion 图必须具有相同像素格式",
        ));
    }
    let state = &mut temporal_state.state;
    if state.initialized
        && (state.width != current_fusion.width
            || state.height != current_fusion.height
            || state.first_format != first_motion.format
            || state.second_format != second_motion.format)
    {
        return Err(error(
            ErrorCode::InvalidArgument,
            "PISFlowAi 时序状态几何已改变；请先 reset",
        ));
    }

    let mut prepare_profile = ProfileScope::new("ordinary.flow.temporal.prepare");
    let current_first = convert_to_rgba8(first_motion)?;
    let current_second = convert_to_rgba8(second_motion)?;
    let mut output = copy_flow(current_fusion);

    prepare_profile.finish();
    if !state.initialized {
        state.initialized = true;
        state.width = current_fusion.width;
        state.height = current_fusion.height;
        state.first_format = first_motion.format;
        state.second_format = second_motion.format;
        state.previous_first_motion = current_first;
        state.previous_second_motion = current_second;
        state.previous_fusion = output.clone();
        return Ok(output);
    }

    let current_first_view = current_first.view();
    let current_second_view = current_second.view();
    let previous_first_view = state.previous_first_motion.view();
    let previous_second_view = state.previous_second_motion.view();
    let upper_quarter = current_fusion.height / 4;
    let lower_quarter = current_fusion.height - current_fusion.height.div_ceil(4);
    let byte_difference = byte_difference_table();
    let mut pixels_profile = ProfileScope::new("ordinary.flow.temporal.pixels");
    for y in 0..current_fusion.height {
        for x in 0..current_fusion.width {
            let rgb_distance = |current: &View<'_>, previous: &View<'_>| {
                let now = &current.data[y * current.row_stride + x * 4..];
                let old = &previous.data[y * previous.row_stride + x * 4..];
                let difference = [
                    byte_difference[usize::from(now[0]) * 256 + usize::from(old[0])],
                    byte_difference[usize::from(now[1]) * 256 + usize::from(old[1])],
                    byte_difference[usize::from(now[2]) * 256 + usize::from(old[2])],
                ];
                round_motion_sum(round_motion_sum(difference[0] + difference[1]) + difference[2])
            };
            let first_difference = rgb_distance(&current_first_view, &previous_first_view);
            let second_difference = rgb_distance(&current_second_view, &previous_second_view);
            let motion = cpp_min(
                1.0,
                cpp_max(first_difference, second_difference) * MOTION_SCALE,
            );
            let offset = y * current_fusion.row_stride + x * 2;
            let vertical = current_fusion.data[offset + 1];
            if !current_fusion.data[offset].is_finite() || !vertical.is_finite() {
                return Err(error(
                    ErrorCode::InvalidArgument,
                    "PISFlowAi 时序融合流包含非有限值",
                ));
            }
            let cap = if y < upper_quarter || y > lower_quarter {
                0.5
            } else {
                TEMPORAL_CENTER_CAP
            };
            let alpha = (-(motion * 4.0))
                .mul_add(vertical.abs(), 1.0)
                .clamp(TEMPORAL_MINIMUM_ALPHA, cap);
            let output_offset = y * output.row_stride + x * 2;
            let previous_offset = y * state.previous_fusion.row_stride + x * 2;
            for channel in 0..2 {
                let current = (1.0 - alpha) * current_fusion.data[offset + channel];
                output.values[output_offset + channel] = alpha.mul_add(
                    state.previous_fusion.values[previous_offset + channel],
                    current,
                );
            }
        }
    }

    pixels_profile.finish();
    let _history_profile = ProfileScope::new("ordinary.flow.temporal.history");
    state.previous_first_motion = current_first;
    state.previous_second_motion = current_second;
    state.previous_fusion = output.clone();
    Ok(output)
}

fn run_ai_flow_model_from_views(
    first: &View<'_>,
    second: &View<'_>,
) -> Result<ModelOutputInternal> {
    validate_input(first, "第一张模型输入图")?;
    validate_input(second, "第二张模型输入图")?;
    if first.format != second.format {
        return Err(error(
            ErrorCode::InvalidFormat,
            "PISFlowAi 模型的两张输入必须具有相同像素格式",
        ));
    }

    let model = embedded_model()?;
    let input = make_model_input(first, second);
    let (first_tensor, second_tensor) = run_model_graph(model, input)?;
    if first_tensor.channels != 2
        || first_tensor.width != OUTPUT_WIDTH
        || first_tensor.height != OUTPUT_HEIGHT
        || second_tensor.channels != 2
        || second_tensor.width != OUTPUT_WIDTH
        || second_tensor.height != OUTPUT_HEIGHT
    {
        return Err(error(
            ErrorCode::InvalidFormat,
            "PISFlowAi 固定图产生了意外的输出形状",
        ));
    }

    Ok(ModelOutputInternal {
        first_to_second: convert_flow(&first_tensor),
        second_to_first: convert_flow(&second_tensor),
    })
}

/// seam 的宽高比决定模型网格（也就是 motion 图）的尺寸。
///
/// 单独拿出来，是因为拆开之后**三个 stage 都要算它**：prepare 要它定 motion 尺寸、compose
/// 要它把方向流裁到网格上。各算各的就等于同一个事实有三份可以分叉的推导，而分叉的那一刻
/// 三边都"看起来对"。
fn computation_size_for_seam(seam_width: usize, seam_height: usize) -> Result<(usize, usize)> {
    if seam_width == 0 || seam_height == 0 {
        return Err(error(
            ErrorCode::InvalidArgument,
            "PISFlowAi seam 尺寸不能为零",
        ));
    }
    if seam_width > usize::MAX / OUTPUT_HEIGHT {
        return Err(error(
            ErrorCode::OutOfBounds,
            "PISFlowAi 产品网格宽度计算溢出",
        ));
    }
    let computation_height = OUTPUT_HEIGHT;
    let computation_width = seam_width * computation_height / seam_height;
    if computation_width == 0 || computation_width > OUTPUT_WIDTH {
        return Err(error(
            ErrorCode::Unsupported,
            "PISFlowAi seam 宽高比超出产品 480x48 模型网格",
        ));
    }
    Ok((computation_width, computation_height))
}

/// 两张 seam 输入的共同前置校验。prepare 与 compose 都要它——compose 不再经过 prepare，
/// 所以那些"两张必须同尺寸同格式"的条件在它那一侧同样要成立。
fn validate_seam_pair(
    first_seam: &View<'_>,
    second_seam: &View<'_>,
    filter_vertical_alpha_edges: bool,
) -> Status {
    first_seam.validate()?;
    second_seam.validate()?;
    if first_seam.width != second_seam.width || first_seam.height != second_seam.height {
        return Err(error(
            ErrorCode::InvalidArgument,
            "PISFlowAi 的两张 seam 输入必须具有相同尺寸",
        ));
    }
    if first_seam.format != second_seam.format {
        return Err(error(
            ErrorCode::InvalidFormat,
            "PISFlowAi 的两张 seam 输入必须具有相同像素格式",
        ));
    }
    if filter_vertical_alpha_edges
        && (!has_alpha(first_seam.format) || !has_alpha(second_seam.format))
    {
        return Err(error(
            ErrorCode::InvalidFormat,
            "FilterBgraShader 兼容入口要求两张 seam 输入均带四通道 alpha",
        ));
    }
    Ok(())
}

/// 模型之后的全部后处理：融合 → 时序 → 5×5 → 边界接合 → 放大 → 逐列阈值。
///
/// 它与推理之间**只隔着模型输出与两张 motion 图**，别的都由 seam 本身决定。这一点是拆分
/// 能成立的全部理由：中间那一步可以落到 NPU 上，前后两步留在哪个域由计划决定，而不是
/// 三步绑在一次函数调用里。
#[expect(clippy::too_many_arguments, reason = "与 C++ 的内部入口逐项对应")]
fn compose_ai_flow_from_geometry(
    width: usize,
    height: usize,
    first_motion: &View<'_>,
    second_motion: &View<'_>,
    model_output: ModelOutputInternal,
    options: AiFlowOptions,
    temporal_state: Option<&mut AiTemporalState>,
    thresholds: Vec<f32>,
) -> Result<AiFlowResultInternal> {
    let (computation_width, computation_height) = computation_size_for_seam(width, height)?;
    if thresholds.len() != width
        || thresholds
            .iter()
            .any(|value| !value.is_finite() || *value < 0.0)
    {
        return Err(error(ErrorCode::InvalidArgument, "Invalid flow thresholds"));
    }
    // Studio 在模型结果上直接执行 computeSeam、FusionMaxFlow、时序、5x5 与 edgeProcess；
    // 位移只在最终 warp 前按 seam 尺寸缩放。因此这里保留产品网格，不提前放大方向流。
    let first_to_second_grid = crop_flow_grid(
        &model_output.first_to_second,
        computation_width,
        computation_height,
    )?;
    let second_to_first_grid = crop_flow_grid(
        &model_output.second_to_first,
        computation_width,
        computation_height,
    )?;
    let mut first_to_second = Flow::default();
    let mut second_to_first = Flow::default();
    if options.materialize_diagnostic_flows {
        first_to_second = resize_flow_to_input(&first_to_second_grid, width, height);
        second_to_first = resize_flow_to_input(&second_to_first_grid, width, height);
    }
    let mut alignment_grid = fuse_ai_flows_from_views(
        &first_to_second_grid.view(),
        &second_to_first_grid.view(),
        AI_FLOW_FUSION_MAX_CLIP,
    )?;

    if let Some(state) = temporal_state {
        alignment_grid = apply_ai_temporal_filter_from_views(
            first_motion,
            second_motion,
            &alignment_grid.view(),
            state,
        )?;
    }
    if options.apply_product_filter {
        alignment_grid = filter_ai_flow_box5x5_from_views(&alignment_grid.view())?;
    }
    if options.apply_wrap_edge_process {
        alignment_grid = process_ai_flow_wrap_edges_from_views(&alignment_grid.view())?;
    }

    let flow_scale_w = width as f32 / computation_width as f32;
    let flow_scale_h = height as f32 / computation_height as f32;
    let alignment = if options.materialize_diagnostic_flows {
        resize_flow_to_input(&alignment_grid, width, height)
    } else {
        Flow::default()
    };

    Ok(AiFlowResultInternal {
        source_width: width,
        source_height: height,
        model_output,
        first_to_second_grid,
        second_to_first_grid,
        alignment_grid,
        first_to_second,
        second_to_first,
        alignment,
        computation_width,
        computation_height,
        flow_scale_w,
        flow_scale_h,
        flow_thresholds: thresholds,
        filtered_vertical_alpha_edges: options.filter_vertical_alpha_edges,
    })
}

fn compose_ai_flow_from_views(
    first_seam: &View<'_>,
    second_seam: &View<'_>,
    first_motion: &View<'_>,
    second_motion: &View<'_>,
    model_output: ModelOutputInternal,
    options: AiFlowOptions,
    temporal_state: Option<&mut AiTemporalState>,
) -> Result<AiFlowResultInternal> {
    validate_seam_pair(first_seam, second_seam, options.filter_vertical_alpha_edges)?;
    computation_size_for_seam(first_seam.width, first_seam.height)?;

    // motion 图必须正好在产品网格上，但**这条不写在这里**：时序滤波已经要求 motion 与
    // 融合流同尺寸，而融合流就在这个网格上——同一个条件，同一个网格。被后面的检查完全
    // 覆盖的检查不是"多一层保险"，是一段永远不会执行到 else 分支的代码。

    // 逐列阈值读的是**规范化并按开关处理过**的整张 seam，不是 motion 图。这一段与
    // prepare_pipeline 里那一段是同一件事，所以走同一条路径。阈值只读 alpha，RGBA/BGRA
    // 的 alpha 在同一字节位置，所以除非显式的边界过滤需要可写副本，否则直接读映射图。
    let thresholds = if options.filter_vertical_alpha_edges {
        let mut first_filtered = convert_to_rgba8(first_seam)?;
        let mut second_filtered = convert_to_rgba8(second_seam)?;
        clear_vertical_alpha_edges(&mut first_filtered, &mut second_filtered);
        calculate_ai_flow_thresholds_from_views(&first_filtered.view(), &second_filtered.view())?
    } else {
        calculate_ai_flow_thresholds_from_views(first_seam, second_seam)?
    };
    compose_ai_flow_from_geometry(
        first_seam.width,
        first_seam.height,
        first_motion,
        second_motion,
        model_output,
        options,
        temporal_state,
        thresholds,
    )
}

fn estimate_ai_flow_from_views(
    first_seam: &View<'_>,
    second_seam: &View<'_>,
    options: AiFlowOptions,
    temporal_state: Option<&mut AiTemporalState>,
) -> Result<AiFlowResultInternal> {
    // **这条便捷入口现在就是三步的组合。** 拆开之后如果它还各写一份，两条路立刻会分叉，
    // 而分叉处正好是最难对照的那些（裁到网格、放大、阈值读哪张图）。
    validate_seam_pair(first_seam, second_seam, options.filter_vertical_alpha_edges)?;
    let (computation_width, computation_height) =
        computation_size_for_seam(first_seam.width, first_seam.height)?;

    let pipeline = prepare_pipeline(
        first_seam,
        second_seam,
        computation_width,
        computation_height,
        options.filter_vertical_alpha_edges,
    )?;
    let model_output =
        run_ai_flow_model_from_views(&pipeline.first_model.view(), &pipeline.second_model.view())?;
    compose_ai_flow_from_views(
        first_seam,
        second_seam,
        &pipeline.first_motion.view(),
        &pipeline.second_motion.view(),
        model_output,
        options,
        temporal_state,
    )
}

fn warp_ai_flow_aligned_pair_from_views(
    upper: &View<'_>,
    lower: &View<'_>,
    alignment: &FlowView<'_>,
    flow_thresholds: &[f32],
    options: FlowWarpOptions,
) -> Result<WarpedPairInternal> {
    upper.validate()?;
    lower.validate()?;
    alignment.validate()?;
    if upper.width != lower.width || upper.height != lower.height || upper.format != lower.format {
        return Err(error(
            ErrorCode::InvalidArgument,
            "PISFlowAi warp 的两张输入必须具有相同尺寸和格式",
        ));
    }
    if flow_thresholds.len() < upper.width {
        return Err(error(
            ErrorCode::OutOfBounds,
            "PISFlowAi warp 的 flow threshold 列数不足",
        ));
    }
    if !options.scale_factor_w.is_finite()
        || !options.scale_factor_h.is_finite()
        || options.scale_factor_w <= 0.0
        || options.scale_factor_h <= 0.0
    {
        return Err(error(
            ErrorCode::InvalidArgument,
            "PISFlowAi warp 的光流缩放必须为有限正数",
        ));
    }

    let mut output = WarpedPairInternal {
        upper: Image::allocate(upper.width, upper.height, upper.format)?,
        lower: Image::allocate(lower.width, lower.height, lower.format)?,
    };
    let width = upper.width as f32;
    let height = upper.height as f32;
    let channels = channel_count(upper.format);
    let upper_stride = output.upper.row_stride;
    let lower_stride = output.lower.row_stride;
    let invalid_flow = AtomicBool::new(false);
    let upper_shared = SharedMut::new(&mut output.upper.pixels);
    let lower_shared = SharedMut::new(&mut output.lower.pixels);
    parallel_for_rows(upper.height, |begin, end| {
        // SAFETY: `parallel_for_rows` 交出的行区间互不重叠，这里只取本区间的行。
        let upper_rows = unsafe { upper_shared.slice(begin * upper_stride, end * upper_stride) };
        // SAFETY: 同上。
        let lower_rows = unsafe { lower_shared.slice(begin * lower_stride, end * lower_stride) };
        for y in begin..end {
            let t = (y as f32 + 0.5) / height;
            let one_minus_t = 1.0 - t;
            let local = y - begin;
            #[expect(
                clippy::needless_range_loop,
                reason = "x 同时决定采样坐标、阈值列与输出偏移"
            )]
            for x in 0..upper.width {
                let u = (x as f32 + 0.5) / width;
                let sampled_flow = sample_flow_normalized(alignment, u, t);
                let flow_x = sampled_flow[0] * options.scale_factor_w;
                let flow_y = sampled_flow[1] * options.scale_factor_h;
                let threshold = flow_thresholds[x];
                if !flow_x.is_finite()
                    || !flow_y.is_finite()
                    || !threshold.is_finite()
                    || threshold < 0.0
                {
                    invalid_flow.store(true, Ordering::Relaxed);
                    continue;
                }

                let upper_begin = local * upper_stride + x * channels;
                let upper_pixel = &mut upper_rows[upper_begin..upper_begin + channels];
                let lower_begin = local * lower_stride + x * channels;
                let lower_pixel = &mut lower_rows[lower_begin..lower_begin + channels];

                let upper_delta_y = cpp_min(-flow_y, threshold);
                let upper_center_y = (height + upper_delta_y) * t;
                if (0.0..=height).contains(&upper_center_y) {
                    let mut upper_center_x = width * u + (-flow_x) * t;
                    if upper_center_x > width {
                        upper_center_x += 1.0 - width;
                    }
                    sample_image_at_center(upper, upper_center_x, upper_center_y, upper_pixel);
                } else {
                    upper_pixel.fill(0);
                }

                let lower_delta_y = cpp_max(flow_y, -threshold);
                let lower_center_y = height * t + lower_delta_y * one_minus_t;
                if (0.0..=height).contains(&lower_center_y) {
                    let mut lower_center_x = width * u + flow_x * one_minus_t;
                    if lower_center_x > width {
                        lower_center_x += 1.0 - width;
                    }
                    sample_image_at_center(lower, lower_center_x, lower_center_y, lower_pixel);
                } else {
                    lower_pixel.fill(0);
                }
            }
        }
    });
    if invalid_flow.load(Ordering::Relaxed) {
        return Err(error(
            ErrorCode::InvalidArgument,
            "PISFlowAi warp 的光流或 threshold 包含非法值",
        ));
    }
    Ok(output)
}

fn warp_ai_result_aligned_pair_from_views(
    upper: &View<'_>,
    lower: &View<'_>,
    flow: &AiFlowResult,
) -> Result<WarpedPairInternal> {
    let has_product_grid = flow.alignment_grid.width != 0
        || flow.alignment_grid.height != 0
        || !flow.alignment_grid.values.is_empty();
    let alignment = if has_product_grid {
        to_flow_view(&flow.alignment_grid.span())
    } else {
        to_flow_view(&flow.alignment.span())
    };
    let mut warp_options = FlowWarpOptions {
        scale_factor_w: 1.0,
        scale_factor_h: 1.0,
    };
    if has_product_grid {
        if flow.computation_width != flow.alignment_grid.width
            || flow.computation_height != flow.alignment_grid.height
        {
            return Err(error(
                ErrorCode::InvalidArgument,
                "PISFlowAi 产品网格与记录的计算尺寸不一致",
            ));
        }
        warp_options.scale_factor_w = flow.flow_scale_w;
        warp_options.scale_factor_h = flow.flow_scale_h;
    }

    if flow.filtered_vertical_alpha_edges {
        if !has_alpha(upper.format)
            || !has_alpha(lower.format)
            || upper.format != lower.format
            || upper.width != lower.width
            || upper.height != lower.height
        {
            return Err(error(
                ErrorCode::InvalidFormat,
                "FilterBgraShader warp 要求同尺寸、同格式的四通道 alpha 输入",
            ));
        }
        let mut first = copy_image_preserving_format(upper)?;
        let mut second = copy_image_preserving_format(lower)?;
        clear_vertical_alpha_edges(&mut first, &mut second);
        return warp_ai_flow_aligned_pair_from_views(
            &first.view(),
            &second.view(),
            &alignment,
            &flow.flow_thresholds,
            warp_options,
        );
    }
    warp_ai_flow_aligned_pair_from_views(
        upper,
        lower,
        &alignment,
        &flow.flow_thresholds,
        warp_options,
    )
}

// ---------------------------------------------------------------------------
// 公开入口：在这里做一次 ImageSpan/View 与 Flow/FlowBuffer 的转换
// ---------------------------------------------------------------------------

fn to_flow_buffer(flow: Flow) -> FlowBuffer {
    FlowBuffer {
        values: flow.values,
        width: flow.width,
        height: flow.height,
        row_stride: flow.row_stride,
    }
}

fn to_flow_view<'a>(span: &FlowSpan<'a>) -> FlowView<'a> {
    FlowView {
        data: span.values,
        width: span.width,
        height: span.height,
        row_stride: span.row_stride,
    }
}

/// 拷一份进内部表示。`compose_ai_flow` 收的是**外部**的模型输出（可能来自 NPU，不是这个
/// 文件算出来的），所以它必须能从一份只读跨度重建内部缓冲。
///
/// C++ 直接按 `rowStride * height` 拷贝而不校验；切片不足时这里会越界，所以先校验布局。
fn to_flow(span: &FlowSpan<'_>) -> Result<Flow> {
    let view = to_flow_view(span);
    view.validate()?;
    let mut output = Flow {
        width: span.width,
        height: span.height,
        row_stride: span.row_stride,
        values: vec![0.0; span.row_stride * span.height],
    };
    let packed = span.width * 2;
    for y in 0..span.height {
        let begin = y * span.row_stride;
        output.values[begin..begin + packed].copy_from_slice(&span.row(y)[..packed]);
    }
    Ok(output)
}

fn to_image_buffer(image: Image) -> ImageBuffer {
    ImageBuffer {
        descriptor: ImageDescriptor {
            width: image.width as u32,
            height: image.height as u32,
            sample: SampleType::Unorm8,
            channels: image.format,
            has_alpha: has_alpha(image.format),
            ..ImageDescriptor::default()
        },
        row_stride: image.row_stride,
        pixels: image.pixels,
    }
}

fn to_view<'a>(span: &ImageSpan<'a>) -> Result<View<'a>> {
    span.validate()?;
    if span.descriptor.sample != SampleType::Unorm8 {
        return Err(error(ErrorCode::Unsupported, "AI 光流只实现了 8 bit 输入"));
    }
    Ok(View {
        data: span.data,
        width: span.descriptor.width as usize,
        height: span.descriptor.height as usize,
        row_stride: span.row_stride,
        format: span.descriptor.channels,
    })
}

/// 没有时序状态时 motion 不会被读，用一张空视图占位。
fn empty_view() -> View<'static> {
    View {
        data: &[],
        width: 0,
        height: 0,
        row_stride: 0,
        format: ChannelOrder::Rgba,
    }
}

fn to_public_result(value: AiFlowResultInternal) -> AiFlowResult {
    AiFlowResult {
        model_output: AiModelOutput {
            first_to_second: to_flow_buffer(value.model_output.first_to_second),
            second_to_first: to_flow_buffer(value.model_output.second_to_first),
        },
        first_to_second_grid: to_flow_buffer(value.first_to_second_grid),
        second_to_first_grid: to_flow_buffer(value.second_to_first_grid),
        alignment_grid: to_flow_buffer(value.alignment_grid),
        first_to_second: to_flow_buffer(value.first_to_second),
        second_to_first: to_flow_buffer(value.second_to_first),
        alignment: to_flow_buffer(value.alignment),
        computation_width: value.computation_width,
        computation_height: value.computation_height,
        flow_scale_w: value.flow_scale_w,
        flow_scale_h: value.flow_scale_h,
        flow_thresholds: value.flow_thresholds,
        filtered_vertical_alpha_edges: value.filtered_vertical_alpha_edges,
        source_width: value.source_width,
        source_height: value.source_height,
    }
}

fn to_public_pair(pair: WarpedPairInternal) -> FlowWarpedPair {
    FlowWarpedPair {
        upper: to_image_buffer(pair.upper),
        lower: to_image_buffer(pair.lower),
    }
}

/// 模型的两路方向流，固定在 480×48 的模型网格上。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AiModelOutput {
    /// 第一张图到第二张图的光流。
    pub first_to_second: FlowBuffer,
    /// 第二张图到第一张图的光流。
    pub second_to_first: FlowBuffer,
}

/// `nnDownsample` 产生的两套纹理：model 是固定 960×96 的模型输入；motion 是从 model 再经
/// 同一 5×5 Gaussian 得到的光流网格图，供帧间运动量计算使用。
///
/// 四张图统一规范化为物理 RGBA8：让 CPU 模型只处理一种明确布局。BGRA8 输入在这里不保留
/// 原物理通道顺序，但逻辑 R/G/B/A 的数值不变。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AiPreparedInputs {
    /// 第一张模型输入。
    pub first_model: ImageBuffer,
    /// 第二张模型输入。
    pub second_model: ImageBuffer,
    /// 第一张 motion 图。
    pub first_motion: ImageBuffer,
    /// 第二张 motion 图。
    pub second_motion: ImageBuffer,
}

/// 只有模型输入的那一半。
///
/// 拆出来是因为**它与 motion 图属于两个 stage**：motion 完全由 model 图决定（同一个 5×5
/// Gaussian、换一个目标尺寸），所以它不需要原始 seam，只需要上一步的产物。合在一起的话
/// 这一步的输出就有了两种尺寸，而 `StageRequirement` 的一个输出描述符 + 一个数量表达不了
/// 那件事。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AiPreparedModelInputs {
    /// 第一张模型输入。
    pub first_model: ImageBuffer,
    /// 第二张模型输入。
    pub second_model: ImageBuffer,
}

/// [`estimate_ai_flow`] 系列入口的开关。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "与 C++ 的 AiFlowOptions 逐项对应"
)]
pub struct AiFlowOptions {
    /// 是否执行 5×5 产品滤波。
    pub apply_product_filter: bool,
    /// 产品总会在 box filter 后执行边界接合。仅供数值研究关闭。
    pub apply_wrap_edge_process: bool,
    /// 默认关闭的 alpha 边界过滤：开启时第一张图底部 19 行、第二张图顶部 20 行的 alpha
    /// 被清零。
    pub filter_vertical_alpha_edges: bool,
    /// 全分辨率光流只是诊断副本；渲染使用网格。
    pub materialize_diagnostic_flows: bool,
}

impl Default for AiFlowOptions {
    fn default() -> Self {
        Self {
            apply_product_filter: true,
            apply_wrap_edge_process: true,
            filter_vertical_alpha_edges: false,
            materialize_diagnostic_flows: true,
        }
    }
}

/// 宿主结果。`model_output` 是固定的模型网格；`*_grid` 是产品网格；不带后缀的三张场只是
/// 按位移比例换算到输入 seam 尺寸的诊断副本。
#[derive(Clone, Debug, PartialEq)]
pub struct AiFlowResult {
    /// 模型输出。
    pub model_output: AiModelOutput,
    /// 产品网格上的第一到第二方向流。
    pub first_to_second_grid: FlowBuffer,
    /// 产品网格上的第二到第一方向流。
    pub second_to_first_grid: FlowBuffer,
    /// 产品网格上的对齐流。
    pub alignment_grid: FlowBuffer,
    /// 诊断：放大到 seam 尺寸的第一到第二方向流。
    pub first_to_second: FlowBuffer,
    /// 诊断：放大到 seam 尺寸的第二到第一方向流。
    pub second_to_first: FlowBuffer,
    /// 诊断：放大到 seam 尺寸的对齐流。
    pub alignment: FlowBuffer,
    /// 产品网格宽。
    pub computation_width: usize,
    /// 产品网格高。
    pub computation_height: usize,
    /// 网格位移到 seam 位移的水平缩放。
    pub flow_scale_w: f32,
    /// 网格位移到 seam 位移的垂直缩放。
    pub flow_scale_h: f32,
    /// 每个输入 X 列的垂直位移上限。
    pub flow_thresholds: Vec<f32>,
    /// 为真时，便捷 warp 会再次应用 alpha 边界过滤，确保推理、阈值与最终图像采样用的是
    /// 同一对输入。
    pub filtered_vertical_alpha_edges: bool,
    /// 输入 seam 宽。
    pub source_width: usize,
    /// 输入 seam 高。
    pub source_height: usize,
}

impl Default for AiFlowResult {
    fn default() -> Self {
        Self {
            model_output: AiModelOutput::default(),
            first_to_second_grid: FlowBuffer::default(),
            second_to_first_grid: FlowBuffer::default(),
            alignment_grid: FlowBuffer::default(),
            first_to_second: FlowBuffer::default(),
            second_to_first: FlowBuffer::default(),
            alignment: FlowBuffer::default(),
            computation_width: 0,
            computation_height: 0,
            flow_scale_w: 1.0,
            flow_scale_h: 1.0,
            flow_thresholds: Vec::new(),
            filtered_vertical_alpha_edges: false,
            source_width: 0,
            source_height: 0,
        }
    }
}

#[derive(Debug)]
struct TemporalInner {
    initialized: bool,
    width: usize,
    height: usize,
    first_format: PixelFormat,
    second_format: PixelFormat,
    previous_first_motion: Image,
    previous_second_motion: Image,
    previous_fusion: Flow,
}

impl Default for TemporalInner {
    fn default() -> Self {
        Self {
            initialized: false,
            width: 0,
            height: 0,
            first_format: ChannelOrder::Rgba,
            second_format: ChannelOrder::Rgba,
            previous_first_motion: Image::default(),
            previous_second_motion: Image::default(),
            previous_fusion: Flow::default(),
        }
    }
}

/// 可复用的时序状态。
///
/// 首帧只缓存两张 motion 图与融合流；后续帧按 RGB 变化与当前垂直流自适应融合。几何变化
/// 前必须 [`reset`](Self::reset)。不可复制：两份历史各自前进会让时序项悄悄分叉。
#[derive(Debug, Default)]
pub struct AiTemporalState {
    state: TemporalInner,
}

impl AiTemporalState {
    /// 没有历史的状态。
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// 清空历史。
    pub fn reset(&mut self) {
        self.state = TemporalInner::default();
    }

    /// 是否已经缓存过首帧。
    #[must_use]
    pub fn initialized(&self) -> bool {
        self.state.initialized
    }
}

/// 只准备模型输入，不保留 motion 图。
///
/// # Errors
///
/// 输入不是合法的 8 bit 图像、两张输入尺寸或格式不同、二分预处理产生空纹理时返回错误。
pub fn prepare_ai_flow_model_inputs(
    first: &ImageSpan<'_>,
    second: &ImageSpan<'_>,
    filter_vertical_alpha_edges: bool,
) -> Result<AiPreparedModelInputs> {
    let a = to_view(first)?;
    let b = to_view(second)?;
    // motion 尺寸在这里无关紧要，但 `prepare_pipeline` 仍然要一个合法值——传 1×1 是**最便宜
    // 的合法值**，算出来的两张 motion 图随即被丢掉。让它算一遍 1×1 比给 prepare_pipeline
    // 加一个"要不要算 motion"的开关便宜：那个开关会让同一段代码有两条路径，而两条路径
    // 迟早会分叉。
    let prepared = prepare_pipeline(&a, &b, 1, 1, filter_vertical_alpha_edges)?;
    Ok(AiPreparedModelInputs {
        first_model: to_image_buffer(prepared.first_model),
        second_model: to_image_buffer(prepared.second_model),
    })
}

/// model 图 → motion 图：同一个 5×5 Gaussian，换一个目标尺寸。
///
/// # Errors
///
/// 输入不是合法的 8 bit 图像或 motion 尺寸为零时返回错误。
pub fn resample_ai_flow_motion(
    model_input: &ImageSpan<'_>,
    motion_width: usize,
    motion_height: usize,
) -> Result<ImageBuffer> {
    let source = to_view(model_input)?;
    // C++ 只校验 ImageSpan；内部采样按 View 的分量数寻址，非 R/RGB/RGBA/BGRA 的格式在
    // 这里先拒绝，而不是读错字节。
    source.validate()?;
    if motion_width == 0 || motion_height == 0 {
        return Err(error(
            ErrorCode::InvalidArgument,
            "PISFlowAi motion 纹理尺寸不能为空",
        ));
    }
    let resampled = gaussian_resample_rgba8(&source, motion_width, motion_height)?;
    Ok(to_image_buffer(resampled))
}

/// 无运行时依赖的 CPU 推理。
///
/// 两张输入必须同为 960×96 且格式相同，支持 R8、RGB8、RGBA8 与 BGRA8。四通道输入 alpha
/// 小于 128 时对应 RGB 按有效性规则清零；其余输入按处处有效处理。
///
/// # Errors
///
/// 输入非法、尺寸不是 960×96、两张格式不同或嵌入模型数据损坏时返回错误。
pub fn run_ai_flow_model(first: &ImageSpan<'_>, second: &ImageSpan<'_>) -> Result<AiModelOutput> {
    let a = to_view(first)?;
    let b = to_view(second)?;
    let output = run_ai_flow_model_from_views(&a, &b)?;
    Ok(AiModelOutput {
        first_to_second: to_flow_buffer(output.first_to_second),
        second_to_first: to_flow_buffer(output.second_to_first),
    })
}

/// 降采样到模型输入。
///
/// 高度相对 96 大于四倍时先反复二分，末级用固定 sigma=1.5 的 5×5 核重采样；RGB 参与
/// Gaussian，alpha 只取中心线性样本——alpha 是有效性标记，模糊它会让边界上出现半有效的
/// 像素。
///
/// # Errors
///
/// 输入非法、两张尺寸或格式不同、motion 尺寸为零、二分预处理产生空纹理时返回错误。
pub fn prepare_ai_flow_inputs(
    first: &ImageSpan<'_>,
    second: &ImageSpan<'_>,
    motion_width: usize,
    motion_height: usize,
    filter_vertical_alpha_edges: bool,
) -> Result<AiPreparedInputs> {
    let a = to_view(first)?;
    let b = to_view(second)?;
    let prepared = prepare_pipeline(
        &a,
        &b,
        motion_width,
        motion_height,
        filter_vertical_alpha_edges,
    )?;
    Ok(AiPreparedInputs {
        first_model: to_image_buffer(prepared.first_model),
        second_model: to_image_buffer(prepared.second_model),
        first_motion: to_image_buffer(prepared.first_motion),
        second_motion: to_image_buffer(prepared.second_motion),
    })
}

/// 逐分量融合。
///
/// 先以 `maxclip` 限制相反方向的候选，再按绝对值选较强的那个：这**不等价**于
/// `(l2r - r2l) / 2`。产品值是 [`AI_FLOW_FUSION_MAX_CLIP`]。
///
/// # Errors
///
/// 两路光流布局非法或尺寸不同、`maxclip` 为负、输入含非有限值时返回错误。
pub fn fuse_ai_flows(
    first_to_second: &FlowSpan<'_>,
    second_to_first: &FlowSpan<'_>,
    maxclip: i32,
) -> Result<FlowBuffer> {
    let fused = fuse_ai_flows_from_views(
        &to_flow_view(first_to_second),
        &to_flow_view(second_to_first),
        maxclip,
    )?;
    Ok(to_flow_buffer(fused))
}

/// 5×5 卷积，每项 0.04，边界夹取。
///
/// 先按横向、再按纵向做融合乘加，每遍均保留单精度中间值。
///
/// # Errors
///
/// 光流布局非法时返回错误。
pub fn filter_ai_flow_box5x5(source: &FlowSpan<'_>) -> Result<FlowBuffer> {
    let filtered = filter_ai_flow_box5x5_from_views(&to_flow_view(source))?;
    Ok(to_flow_buffer(filtered))
}

/// 边界接合：拼接全景左右各 10 列，压平中心接缝带，再用 5×5 reflect-101 滤波并写回两端。
///
/// # Errors
///
/// 光流布局非法返回错误；宽度不足 10 返回 [`ErrorCode::Unsupported`]。
pub fn process_ai_flow_wrap_edges(source: &FlowSpan<'_>) -> Result<FlowBuffer> {
    let processed = process_ai_flow_wrap_edges_from_views(&to_flow_view(source))?;
    Ok(to_flow_buffer(processed))
}

/// 逐列的垂直位移上限。第一张图从顶端找无效像素，第二张从底端找。
///
/// # Errors
///
/// 输入非法、两张尺寸或格式不同、尺寸超过 `i32` 时返回错误。
pub fn calculate_ai_flow_thresholds(
    first: &ImageSpan<'_>,
    second: &ImageSpan<'_>,
) -> Result<Vec<f32>> {
    let a = to_view(first)?;
    let b = to_view(second)?;
    calculate_ai_flow_thresholds_from_views(&a, &b)
}

/// 对已融合但尚未做 box/edgeProcess 的流应用时序滤波。
///
/// # Errors
///
/// 输入非法、motion 图与融合流尺寸不同、两张 motion 格式不同、状态几何已改变（需先
/// reset）或融合流含非有限值时返回错误。
pub fn apply_ai_temporal_filter(
    first_motion: &ImageSpan<'_>,
    second_motion: &ImageSpan<'_>,
    current_fusion: &FlowSpan<'_>,
    temporal_state: &mut AiTemporalState,
) -> Result<FlowBuffer> {
    let a = to_view(first_motion)?;
    let b = to_view(second_motion)?;
    let filtered =
        apply_ai_temporal_filter_from_views(&a, &b, &to_flow_view(current_fusion), temporal_state)?;
    Ok(to_flow_buffer(filtered))
}

/// seam 的宽高比决定的产品网格尺寸 `(宽, 高)`，也就是 motion 图与方向流被裁到的那个网格。
///
/// 三步拆开之后 prepare 与 compose 都要它：prepare 用它定 motion 尺寸，compose 用它裁方向
/// 流。**各算各的就等于同一个事实有两份可以分叉的推导**，而分叉的那一刻两边都"看起来对"。
///
/// # Errors
///
/// 尺寸为零、宽度计算溢出或宽高比超出 480×48 网格时返回错误。
pub fn ai_flow_computation_size(seam_width: usize, seam_height: usize) -> Result<(usize, usize)> {
    computation_size_for_seam(seam_width, seam_height)
}

/// [`estimate_ai_flow`] 的后半段，阈值由调用方给出。
///
/// 设备路径只提供归约后的 alpha 阈值，不映射整张图。`first_motion` / `second_motion` 只在
/// `temporal_state` 非空时被读。
///
/// # Errors
///
/// 尺寸非法、阈值列数不等于 `width` 或含负值/非有限值、模型输出布局非法或小于产品网格、
/// 以及后处理各步的错误。
#[expect(clippy::too_many_arguments, reason = "与 C++ 公开接口逐项对应")]
pub fn compose_ai_flow_with_thresholds(
    width: usize,
    height: usize,
    first_motion: &ImageSpan<'_>,
    second_motion: &ImageSpan<'_>,
    model_output: &AiModelOutput,
    thresholds: Vec<f32>,
    options: AiFlowOptions,
    temporal_state: Option<&mut AiTemporalState>,
) -> Result<AiFlowResult> {
    let (a, b) = if temporal_state.is_some() {
        (to_view(first_motion)?, to_view(second_motion)?)
    } else {
        (empty_view(), empty_view())
    };
    let model = ModelOutputInternal {
        first_to_second: to_flow(&model_output.first_to_second.span())?,
        second_to_first: to_flow(&model_output.second_to_first.span())?,
    };
    let result = compose_ai_flow_from_geometry(
        width,
        height,
        &a,
        &b,
        model,
        options,
        temporal_state,
        thresholds,
    )?;
    Ok(to_public_result(result))
}

/// [`estimate_ai_flow`] 的后半段：拿到模型输出之后的全部后处理（融合 → 时序 → 5×5 →
/// 边界接合 → 放大 → 逐列阈值）。
///
/// 拆出来的理由不是整洁，是**中间那一步要能落到别的资源域上**：降采样、推理、后处理是三件
/// 不同的事，绑在一次函数调用里就只能一起跑在 CPU 上。现在 [`estimate_ai_flow`] 自己也是
/// 这三步的组合，所以两条路不会分叉。
///
/// `first_motion` / `second_motion` 只在 `temporal_state` 非空时被读；它们必须正好在
/// [`ai_flow_computation_size`] 给出的网格上，尺寸不符如实拒绝——重采样一下"凑合用"会让
/// 时序项作用在另一个网格上，而那不会报错。
///
/// # Errors
///
/// seam 输入非法、两张尺寸或格式不同、开启 alpha 边界过滤而输入不带 alpha、模型输出布局
/// 非法或小于产品网格，以及后处理各步的错误。
pub fn compose_ai_flow(
    first_seam: &ImageSpan<'_>,
    second_seam: &ImageSpan<'_>,
    first_motion: &ImageSpan<'_>,
    second_motion: &ImageSpan<'_>,
    model_output: &AiModelOutput,
    options: AiFlowOptions,
    temporal_state: Option<&mut AiTemporalState>,
) -> Result<AiFlowResult> {
    let a = to_view(first_seam)?;
    let b = to_view(second_seam)?;
    // motion 只在有时序状态时被读。没有状态时给一对空视图是合法的，所以这里不强制它们可
    // 转换——但一旦要用，下面那层会校验几何。
    let (first_motion_view, second_motion_view) = if temporal_state.is_some() {
        (to_view(first_motion)?, to_view(second_motion)?)
    } else {
        (empty_view(), empty_view())
    };
    let internal = ModelOutputInternal {
        first_to_second: to_flow(&model_output.first_to_second.span())?,
        second_to_first: to_flow(&model_output.second_to_first.span())?,
    };
    let result = compose_ai_flow_from_views(
        &a,
        &b,
        &first_motion_view,
        &second_motion_view,
        internal,
        options,
        temporal_state,
    )?;
    Ok(to_public_result(result))
}

/// 便捷入口：把两张同尺寸 seam 图缩放到模型输入，执行推理，再把结果恢复到原尺寸。
///
/// 已经准备好固定张量时应直接调用 [`run_ai_flow_model`]——重复缩放会引入额外舍入，也让
/// 数值对照更难做。
///
/// # Errors
///
/// 预处理、推理与后处理任一步失败时返回错误。
pub fn estimate_ai_flow(
    first_seam: &ImageSpan<'_>,
    second_seam: &ImageSpan<'_>,
    options: AiFlowOptions,
    temporal_state: Option<&mut AiTemporalState>,
) -> Result<AiFlowResult> {
    let a = to_view(first_seam)?;
    let b = to_view(second_seam)?;
    let result = estimate_ai_flow_from_views(&a, &b, options, temporal_state)?;
    Ok(to_public_result(result))
}

/// AI 专用 warp：按 `flow_thresholds` 分别限制上/下图的垂直位移，并保留像素中心、右边界
/// 单次环绕与 Y 越界透明的规则。
///
/// # Errors
///
/// 输入非法、两张尺寸或格式不同、阈值列数不足、缩放不是有限正数、光流或阈值含非法值时
/// 返回错误。
pub fn warp_ai_flow_aligned_pair(
    upper: &ImageSpan<'_>,
    lower: &ImageSpan<'_>,
    alignment: &FlowSpan<'_>,
    flow_thresholds: &[f32],
    options: FlowWarpOptions,
) -> Result<FlowWarpedPair> {
    let a = to_view(upper)?;
    let b = to_view(lower)?;
    let warped = warp_ai_flow_aligned_pair_from_views(
        &a,
        &b,
        &to_flow_view(alignment),
        flow_thresholds,
        options,
    )?;
    Ok(to_public_pair(warped))
}

/// 便捷重载：使用 [`estimate_ai_flow`] 结果中的对齐流与逐列阈值。
///
/// 有产品网格时用网格与记录的缩放，否则用诊断的全分辨率对齐流；结果记录了 alpha 边界过滤
/// 时对两张输入重新应用同一过滤。
///
/// # Errors
///
/// 产品网格与记录的计算尺寸不一致、过滤模式下输入不是同尺寸同格式的四通道图，以及
/// [`warp_ai_flow_aligned_pair`] 的各项错误。
pub fn warp_ai_result_aligned_pair(
    upper: &ImageSpan<'_>,
    lower: &ImageSpan<'_>,
    flow: &AiFlowResult,
) -> Result<FlowWarpedPair> {
    let a = to_view(upper)?;
    let b = to_view(lower)?;
    let warped = warp_ai_result_aligned_pair_from_views(&a, &b, flow)?;
    Ok(to_public_pair(warped))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn temporal_motion_and_history_use_fused_products() {
        let black = View {
            data: &[0, 0, 0, 255],
            width: 1,
            height: 1,
            row_stride: 4,
            format: PixelFormat::Rgba,
        };
        let red = View {
            data: &[9, 0, 0, 255],
            ..black
        };
        let history = FlowView {
            data: &[1.1, 0.0],
            width: 1,
            height: 1,
            row_stride: 2,
        };
        let current = FlowView {
            data: &[-1.1, 2.75],
            ..history
        };
        let mut state = AiTemporalState::new();
        apply_ai_temporal_filter_from_views(&black, &black, &history, &mut state).unwrap();
        let output =
            apply_ai_temporal_filter_from_views(&red, &black, &current, &mut state).unwrap();
        assert_eq!(output.values[0].to_bits(), 0x3f0e_265d);
    }

    #[test]
    fn box5_matches_scalar_taps_for_padded_rows_and_narrow_images() -> Result<()> {
        for width in 1..=19 {
            let height = 7;
            let stride = 2 * width + 3;
            let data: Vec<f32> = (0..height * stride)
                .map(|i| ((71 * i) % 129) as f32 * 0.17 - 7.5)
                .collect();
            let source = FlowView {
                data: &data,
                width,
                height,
                row_stride: stride,
            };
            let filtered = filter_ai_flow_box5x5_from_views(&source)?;
            for y in 0..height {
                for x in 0..width {
                    for c in 0..2 {
                        let mut expected = 0.0;
                        for dy in -2..=2 {
                            let sy = y.saturating_add_signed(dy).min(height - 1);
                            let mut row = 0.0;
                            for dx in -2..=2 {
                                let sx = x.saturating_add_signed(dx).min(width - 1);
                                row = 0.2_f32.mul_add(data[sy * stride + sx * 2 + c], row);
                            }
                            expected = (BOX_WEIGHT / 0.2).mul_add(row, expected);
                        }
                        assert_eq!(
                            filtered.values[(y * width + x) * 2 + c].to_bits(),
                            expected.to_bits()
                        );
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn box5_preserves_separable_rounding_for_opposing_impulses() {
        let mut input = FlowBuffer::zeroed(5, 5);
        // x 分量的脉冲分属两行，y 分量的脉冲在同一行。
        let pulse = 16_777_216.0;
        input.values[0] = pulse;
        input.values[10] = -pulse;
        input.values[1] = pulse;
        input.values[3] = -pulse;
        let output = filter_ai_flow_box5x5(&input.span()).unwrap();
        assert_eq!(output.span().at(2, 2, 0), 0.015_000_001);
        assert_eq!(output.span().at(2, 2, 1), 0.0);

        let input = FlowSpan {
            values: &[1.0, -1.0],
            width: 1,
            height: 1,
            row_stride: 2,
        };
        let output = filter_ai_flow_box5x5(&input).unwrap();
        let rounded = f32::from_bits(1.0f32.to_bits() - 1);
        assert_eq!(output.values, [rounded, -rounded]);
    }
}
