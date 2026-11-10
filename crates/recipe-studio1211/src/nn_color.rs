// SPDX-License-Identifier: LicenseRef-Proprietary

//! NN 颜色增益：Studio 嵌入的 `nn_color` 模型、它的预处理与三条融合路径。
//!
//! 类型定义在 [`crate::multiband`]（C++ 中它们与函数一起声明在 `multiband.hpp`）；这里
//! 是 `nn_color.cpp` 的实现。逐位复刻，按机械变换搬运。内部沿用与光流相同的
//! [`View`] / [`Image`](crate::optical_flow_image::Image) 表示，只在公开入口与 provider
//! 的 [`ImageSpan`] / [`ImageBuffer`](pano_provider_host::ImageBuffer) 转换一次——内部这
//! 几步互相调用时不该来回转换表示，全景尺寸的图每转一次就多一次拷贝。`*_from_views`
//! 是 C++ 私有头 `nn_color_internal.hpp` 的内部入口。
//!
//! 本单元没有关闭浮点收缩，允许最低有效位级别的差异。

use std::sync::OnceLock;

use pano_core::{Error, ErrorCode, Result, Status, domain};
use pano_provider_host::ImageSpan;

use crate::multiband::{
    DJI_NN_COLOR_COMPENSATION_HEIGHT_RATIO, DJI_NN_COLOR_INPUT_HEIGHT, DJI_NN_COLOR_INPUT_WIDTH,
    DJI_NN_COLOR_OUTPUT_HEIGHT, DJI_NN_COLOR_OUTPUT_WIDTH, DiffuseGainParams, GainTexture,
    MultiBandGainMaps, NnColorBlendPath, NnColorBlendResult, NnColorModelOutput, NnColorOptions,
    NnColorProcessorOutput,
};
use crate::multiband_internal::{
    blend_multi_band_with_gain_from_views, blend_novel_linear_with_gain_from_views,
    blend_seam_linear_with_gain_from_views, to_image_buffer, to_view,
};
use crate::optical_flow_image::{View, has_alpha, logical_channel_index};

const INPUT_WIDTH: usize = 768;
const INPUT_HEIGHT: usize = 29;
const CIRCULAR_PADDING: usize = 32;
const NETWORK_WIDTH: usize = 208;
const OUTPUT_WIDTH: usize = 192;
const OUTPUT_CROP: usize = 8;

const _: () = assert!(INPUT_WIDTH == DJI_NN_COLOR_INPUT_WIDTH);
const _: () = assert!(INPUT_HEIGHT == DJI_NN_COLOR_INPUT_HEIGHT);
const _: () = assert!(OUTPUT_WIDTH == DJI_NN_COLOR_OUTPUT_WIDTH);
const _: () = assert!(INPUT_HEIGHT == DJI_NN_COLOR_OUTPUT_HEIGHT);

fn error(code: ErrorCode, message: impl Into<String>) -> Error {
    Error::new(domain::CONTRACTS, code, message)
}

// ---------------------------------------------------------------------------
// 嵌入模型
// ---------------------------------------------------------------------------

const PARAMETER_COUNT: usize = 49_996;
const CONVOLUTION_COUNT: usize = 26;
const CONVOLUTION_RECORD_BYTES: usize = 64;

static PARAMETER_BYTES: &[u8] =
    include_bytes!("../../../data/recipe-studio1211/nn_color_model_parameters.bin");
static CONVOLUTION_BYTES: &[u8] =
    include_bytes!("../../../data/recipe-studio1211/nn_color_model_convs.bin");

/// 一条卷积记录。整数字段在解码时已校验（数量与核尺寸为正、padding 非负）。
#[derive(Clone, Copy, Debug)]
struct EmbeddedConv {
    weight_offset: usize,
    bias_offset: usize,
    input_count: usize,
    output_count: usize,
    kernel_x: usize,
    kernel_y: usize,
    pad_x: i64,
    pad_y: i64,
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

/// 解码并校验一条卷积记录。C++ 的表是编译期常量，越界由构造保证；这里把那些前提显式
/// 校验一遍，之后的推理可以直接按下标访问参数。
fn decode_convolution(record: &[u8]) -> Option<EmbeddedConv> {
    let positive = |offset: usize| {
        read_i32(record, offset)
            .filter(|value| *value > 0)
            .map(|value| value as usize)
    };
    let non_negative = |offset: usize| {
        read_i32(record, offset)
            .filter(|value| *value >= 0)
            .map(i64::from)
    };
    let convolution = EmbeddedConv {
        weight_offset: read_u64(record, 0)?,
        bias_offset: read_u64(record, 16)?,
        input_count: positive(32)?,
        output_count: positive(36)?,
        kernel_x: positive(40)?,
        kernel_y: positive(44)?,
        pad_x: non_negative(48)?,
        pad_y: non_negative(52)?,
        group: positive(56)?,
        relu: read_bool(record, 60)?,
        relu6: read_bool(record, 61)?,
    };
    let weight_count = read_u64(record, 8)?;
    let bias_count = read_u64(record, 24)?;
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
    // C++ 用 static_assert 保证卷积数量，参数数量由 `.inc` 的数组长度决定；这里对应
    // 加载时的长度校验。
    if PARAMETER_BYTES.len() != PARAMETER_COUNT * 4 {
        return Err(error(
            ErrorCode::InvalidFormat,
            "nn_color 嵌入参数数量不匹配",
        ));
    }
    if CONVOLUTION_BYTES.len() != CONVOLUTION_COUNT * CONVOLUTION_RECORD_BYTES {
        return Err(error(
            ErrorCode::InvalidFormat,
            "the recovered nn_color graph must contain 26 convolutions",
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
                "nn_color 嵌入卷积表的记录无效",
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

    fn at(&self, channel: usize, row: usize, column: usize) -> f32 {
        self.values[(channel * self.height + row) * self.width + column]
    }

    fn at_mut(&mut self, channel: usize, row: usize, column: usize) -> &mut f32 {
        &mut self.values[(channel * self.height + row) * self.width + column]
    }
}

/// `std::clamp` 的语义：先比下界再比上界，NaN 原样通过。
fn clamp_f32(value: f32, low: f32, high: f32) -> f32 {
    if value < low {
        low
    } else if high < value {
        high
    } else {
        value
    }
}

fn clamp_i64(value: i64, low: i64, high: i64) -> i64 {
    if value < low {
        low
    } else if high < value {
        high
    } else {
        value
    }
}

/// 两张 seam 条带按通道堆成 6 通道，并在水平方向做环形 padding。
fn padded_input(upper: &GainTexture, lower: &GainTexture) -> Tensor {
    let mut output = Tensor::new(6, INPUT_HEIGHT, INPUT_WIDTH + 2 * CIRCULAR_PADDING);
    for row in 0..INPUT_HEIGHT {
        for column in 0..output.width {
            let wrapped = (column + INPUT_WIDTH - CIRCULAR_PADDING) % INPUT_WIDTH;
            let upper_pixel = upper.pixels[row * INPUT_WIDTH + wrapped];
            let lower_pixel = lower.pixels[row * INPUT_WIDTH + wrapped];
            for channel in 0..3 {
                *output.at_mut(channel, row, column) = upper_pixel[channel];
                *output.at_mut(channel + 3, row, column) = lower_pixel[channel];
            }
        }
    }
    output
}

/// 半像素对齐的双线性缩放（ONNX `Resize` 的 `half_pixel` 模式），边缘夹取。
fn resize_half_pixel(input: &Tensor, output_height: usize, output_width: usize) -> Tensor {
    let mut output = Tensor::new(input.channels, output_height, output_width);
    let scale_y = input.height as f32 / output_height as f32;
    let scale_x = input.width as f32 / output_width as f32;
    let last_y = (input.height - 1) as i64;
    let last_x = (input.width - 1) as i64;
    for row in 0..output_height {
        let source_y = (row as f32 + 0.5) * scale_y - 0.5;
        let raw_y0 = source_y.floor() as i64;
        let raw_y1 = raw_y0 + 1;
        let y0 = clamp_i64(raw_y0, 0, last_y) as usize;
        let y1 = clamp_i64(raw_y1, 0, last_y) as usize;
        let ty = source_y - source_y.floor();
        for column in 0..output_width {
            let source_x = (column as f32 + 0.5) * scale_x - 0.5;
            let raw_x0 = source_x.floor() as i64;
            let raw_x1 = raw_x0 + 1;
            let x0 = clamp_i64(raw_x0, 0, last_x) as usize;
            let x1 = clamp_i64(raw_x1, 0, last_x) as usize;
            let tx = source_x - source_x.floor();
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

/// 步长 1、零填充的分组卷积，带可选的 `ReLU` / `ReLU6`。累加顺序与 C++ 逐项相同：偏置起
/// 步，按输入通道、核行、核列依次累加。
fn convolve(model: &EmbeddedModel, input: &Tensor, convolution_index: usize) -> Tensor {
    let convolution = &model.convolutions[convolution_index];
    let parameters = &model.parameters;
    let input_channels = convolution.input_count;
    let output_channels = convolution.output_count;
    let groups = convolution.group;
    let input_per_group = input_channels / groups;
    let output_per_group = output_channels / groups;
    let kernel_height = convolution.kernel_y;
    let kernel_width = convolution.kernel_x;
    let height = input.height as i64;
    let width = input.width as i64;
    let mut output = Tensor::new(output_channels, input.height, input.width);

    for output_channel in 0..output_channels {
        let group = output_channel / output_per_group;
        let input_begin = group * input_per_group;
        for row in 0..input.height {
            for column in 0..input.width {
                let mut sum = parameters[convolution.bias_offset + output_channel];
                for local_input in 0..input_per_group {
                    let input_channel = input_begin + local_input;
                    for kernel_row in 0..kernel_height {
                        let source_row = row as i64 + kernel_row as i64 - convolution.pad_y;
                        if source_row < 0 || source_row >= height {
                            continue;
                        }
                        for kernel_column in 0..kernel_width {
                            let source_column =
                                column as i64 + kernel_column as i64 - convolution.pad_x;
                            if source_column < 0 || source_column >= width {
                                continue;
                            }
                            let weight_index = ((output_channel * input_per_group + local_input)
                                * kernel_height
                                + kernel_row)
                                * kernel_width
                                + kernel_column;
                            sum += input.at(
                                input_channel,
                                source_row as usize,
                                source_column as usize,
                            ) * parameters[convolution.weight_offset + weight_index];
                        }
                    }
                }
                if convolution.relu6 {
                    sum = clamp_f32(sum, 0.0, 6.0);
                } else if convolution.relu {
                    // std::max(sum, 0.0F)：sum < 0 时取 0，NaN 原样保留。
                    if sum < 0.0 {
                        sum = 0.0;
                    }
                }
                *output.at_mut(output_channel, row, column) = sum;
            }
        }
    }
    output
}

fn add_in_place(destination: &mut Tensor, source: &Tensor) {
    for (value, addend) in destination.values.iter_mut().zip(&source.values) {
        *value += *addend;
    }
}

fn concatenate(first: &Tensor, second: &Tensor) -> Tensor {
    let mut output = Tensor::new(first.channels + second.channels, first.height, first.width);
    let split = first.values.len();
    output.values[..split].copy_from_slice(&first.values);
    output.values[split..].copy_from_slice(&second.values);
    output
}

/// 两路 logits 各过 sigmoid；第二个掩码是两者之积。
fn sigmoid_mask(logits: &Tensor) -> Tensor {
    let mut output = Tensor::new(2, logits.height, logits.width);
    for row in 0..logits.height {
        for column in 0..logits.width {
            let first = 1.0 / (1.0 + (-logits.at(0, row, column)).exp());
            let second = 1.0 / (1.0 + (-logits.at(1, row, column)).exp());
            *output.at_mut(0, row, column) = first;
            *output.at_mut(1, row, column) = first * second;
        }
    }
    output
}

fn convert_output(output: &Tensor) -> NnColorModelOutput {
    let mut upper_residual = GainTexture {
        width: OUTPUT_WIDTH,
        height: INPUT_HEIGHT,
        pixels: vec![[0.0; 4]; OUTPUT_WIDTH * INPUT_HEIGHT],
    };
    let mut lower_residual = upper_residual.clone();
    for row in 0..INPUT_HEIGHT {
        for column in 0..OUTPUT_WIDTH {
            let upper = &mut upper_residual.pixels[row * OUTPUT_WIDTH + column];
            let lower = &mut lower_residual.pixels[row * OUTPUT_WIDTH + column];
            for channel in 0..3 {
                upper[channel] = output.at(channel, row, column + OUTPUT_CROP).tanh();
                lower[channel] = output.at(channel + 3, row, column + OUTPUT_CROP).tanh();
            }
            upper[3] = 1.0;
            lower[3] = 1.0;
        }
    }
    NnColorModelOutput {
        upper_residual,
        lower_residual,
    }
}

fn validate_model_input(texture: &GainTexture, name: &str) -> Status {
    texture.validate()?;
    if texture.width != INPUT_WIDTH || texture.height != INPUT_HEIGHT {
        return Err(error(
            ErrorCode::InvalidArgument,
            format!("{name} NN-color seam must have the fixed 768x29 model shape"),
        ));
    }
    Ok(())
}

fn sample_rgba8_linear(source: &View<'_>, u: f32, v: f32) -> [f32; 4] {
    const INV_255: f32 = 1.0 / 255.0;
    let source_x = u * source.width as f32 - 0.5;
    let source_y = v * source.height as f32 - 0.5;
    let floor_x = source_x.floor();
    let floor_y = source_y.floor();
    let raw_x0 = floor_x as i64;
    let raw_y0 = floor_y as i64;
    let last_x = (source.width - 1) as i64;
    let last_y = (source.height - 1) as i64;
    let x0 = clamp_i64(raw_x0, 0, last_x) as usize;
    let x1 = clamp_i64(raw_x0 + 1, 0, last_x) as usize;
    let y0 = clamp_i64(raw_y0, 0, last_y) as usize;
    let y1 = clamp_i64(raw_y0 + 1, 0, last_y) as usize;
    let tx = source_x - floor_x;
    let ty = source_y - floor_y;
    let row0 = source.row(y0);
    let row1 = source.row(y1);
    let p00 = &row0[x0 * 4..];
    let p10 = &row0[x1 * 4..];
    let p01 = &row1[x0 * 4..];
    let p11 = &row1[x1 * 4..];
    let mut result = [0.0_f32; 4];
    for (logical_channel, value) in result.iter_mut().enumerate() {
        let physical = logical_channel_index(source.format, logical_channel);
        let top =
            f32::from(p00[physical]) + (f32::from(p10[physical]) - f32::from(p00[physical])) * tx;
        let bottom =
            f32::from(p01[physical]) + (f32::from(p11[physical]) - f32::from(p01[physical])) * tx;
        *value = (top + (bottom - top) * ty) * INV_255;
    }
    result
}

fn quantize_unorm8(value: f32) -> u8 {
    let scaled = clamp_f32(value, 0.0, 1.0) * 255.0;
    // Metal 的 UNorm 渲染写回采用就近偶数舍入。
    scaled.round_ties_even() as u8
}

fn copy_gain_row(source: &GainTexture, row: usize) -> GainTexture {
    let begin = row * source.width;
    GainTexture {
        width: source.width,
        height: 1,
        pixels: source.pixels[begin..begin + source.width].to_vec(),
    }
}

fn validate_nn_color_options(options: &NnColorOptions) -> Status {
    let diffuse = &options.diffuse;
    if diffuse.seam_height != INPUT_HEIGHT as i32 {
        return Err(error(
            ErrorCode::InvalidArgument,
            "DJI NN-color diffuse seamHeight must be the fixed value 29",
        ));
    }
    if diffuse.top_rows < 0
        || diffuse.bottom_rows < 0
        || diffuse.combined_height <= 0
        || diffuse.gain_mode != 0
        || !diffuse.fraction_at_end.is_finite()
        || !diffuse.chroma_ratio.is_finite()
    {
        return Err(error(
            ErrorCode::InvalidArgument,
            "DJI NN-color options require finite additive diffusion parameters",
        ));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// 公开入口
// ---------------------------------------------------------------------------

/// 复现 Studio 方法 4 的颜色补偿条带高度。
///
/// # Errors
///
/// 高度为 0、超出 `i32`，或缩放后不足一个偶数行时返回 [`ErrorCode::InvalidArgument`]。
pub fn nn_color_compensation_height(panorama_height: usize) -> Result<i32> {
    if panorama_height == 0 || panorama_height > i32::MAX as usize {
        return Err(error(
            ErrorCode::InvalidArgument,
            "DJI NN-color panorama height must fit a positive signed 32-bit integer",
        ));
    }

    // Studio 先做 binary32 乘法，再以 FCVTZS 截断并清除最低位。所有可接受输入均为
    // 正数，因此结果是不大于缩放高度的最大偶数。
    let scaled = panorama_height as f32 * DJI_NN_COLOR_COMPENSATION_HEIGHT_RATIO;
    let truncated = scaled as i32;
    let even_height = truncated & !1;
    if even_height <= 0 {
        return Err(error(
            ErrorCode::InvalidArgument,
            "DJI NN-color panorama is too short for a compensation strip",
        ));
    }
    Ok(even_height)
}

/// 复现 Studio 方法 4 的 `NNColorSeamProcessor` 初始化。
///
/// 三个融合路径共享返回的扩散布局，但裁剪不同：`seam_linear` 使用居中补偿条带，
/// `NovelLinear`/`MultiBand` 使用完整全景。
///
/// # Errors
///
/// 全景高度无效，或补偿高度超出 32 位扩散域时返回 [`ErrorCode::InvalidArgument`]。
pub fn nn_color_blend_options(
    panorama_height: usize,
    path: NnColorBlendPath,
) -> Result<NnColorOptions> {
    let apply_height = nn_color_compensation_height(panorama_height)?;
    let full_height = panorama_height as i32;
    if apply_height > i32::MAX / 3 {
        return Err(error(
            ErrorCode::InvalidArgument,
            "DJI NN-color compensation height overflows its 32-bit diffusion domain",
        ));
    }

    let half_outer = (full_height - apply_height) / 2;
    let denominator = 3 * apply_height;
    let fraction = half_outer as f32 / denominator.max(1) as f32;
    let top_rows = ((fraction * 87.0).round() as i32).max(1);

    let diffuse = DiffuseGainParams {
        seam_height: DJI_NN_COLOR_INPUT_HEIGHT as i32,
        top_rows,
        bottom_rows: 24,
        combined_height: DJI_NN_COLOR_INPUT_HEIGHT as i32 + top_rows + 24,
        fraction_at_end: fraction,
        chroma_ratio: 0.5,
        gain_mode: 0,
    };
    let (crop_y, crop_height) = match path {
        NnColorBlendPath::SeamLinear => (half_outer, apply_height),
        NnColorBlendPath::NovelLinear | NnColorBlendPath::Multiband => (0, full_height),
    };
    Ok(NnColorOptions {
        crop_y,
        crop_height,
        diffuse,
    })
}

/// 运行嵌入的 `nn_color` 模型。
///
/// # Errors
///
/// 任一输入不是 768×29 的有限值增益图时返回 [`ErrorCode::InvalidArgument`]；嵌入模型
/// 数据损坏时返回 [`ErrorCode::InvalidFormat`]。
pub fn run_nn_color_model(
    upper_seam: &GainTexture,
    lower_seam: &GainTexture,
) -> Result<NnColorModelOutput> {
    validate_model_input(upper_seam, "upper")?;
    validate_model_input(lower_seam, "lower")?;
    let model = embedded_model()?;
    let conv = |input: &Tensor, index: usize| convolve(model, input, index);

    let input = resize_half_pixel(
        &padded_input(upper_seam, lower_seam),
        INPUT_HEIGHT,
        NETWORK_WIDTH,
    );

    // WSC 分支（ONNX 中名称以"_1"结尾的节点）。
    let wsc0 = conv(&input, 0);
    let wsc1 = conv(&resize_half_pixel(&wsc0, 15, 104), 1);
    let mut wsc1_residual = conv(&conv(&conv(&wsc1, 2), 3), 4);
    add_in_place(&mut wsc1_residual, &wsc1);
    let wsc2 = conv(&resize_half_pixel(&wsc1_residual, 8, 52), 5);
    let mut wsc2_residual = conv(&conv(&conv(&wsc2, 6), 7), 8);
    add_in_place(&mut wsc2_residual, &wsc2);

    // 掩码分支及其首个解码器。
    let mask0 = conv(&input, 9);
    let mask1 = conv(&resize_half_pixel(&mask0, 15, 104), 10);
    let mut mask1_residual = conv(&conv(&conv(&mask1, 11), 12), 13);
    add_in_place(&mut mask1_residual, &mask1);
    let mask2 = conv(&resize_half_pixel(&mask1_residual, 8, 52), 14);
    let mut mask2_residual = conv(&conv(&conv(&mask2, 15), 16), 17);
    add_in_place(&mut mask2_residual, &mask2);
    let mut mask_decoded = conv(&resize_half_pixel(&mask2_residual, 15, 104), 18);
    mask_decoded = conv(&resize_half_pixel(&mask_decoded, 29, 208), 19);
    let logits = conv(&mask_decoded, 20);

    let projected_mask = conv(&resize_half_pixel(&sigmoid_mask(&logits), 8, 52), 21);
    let mut fused = conv(&concatenate(&wsc2_residual, &projected_mask), 22);
    fused = conv(&resize_half_pixel(&fused, 15, 104), 23);
    fused = conv(&resize_half_pixel(&fused, 29, 208), 24);
    Ok(convert_output(&conv(&fused, 25)))
}

/// [`nn_color_model_input`] 的内部入口。
///
/// # Errors
///
/// 视图非法、不带 alpha、尺寸超出 `i32`，或裁剪不是源图内部的非空条带时返回错误。
#[doc(hidden)]
pub fn nn_color_model_input_from_views(
    source: &View<'_>,
    crop_y: i32,
    crop_height: i32,
) -> Result<GainTexture> {
    const INV_255: f32 = 1.0 / 255.0;
    source.validate()?;
    if !has_alpha(source.format)
        || source.width > i32::MAX as usize
        || source.height > i32::MAX as usize
    {
        return Err(error(
            ErrorCode::InvalidArgument,
            "DJI NN-color 预处理要求带 alpha 的四通道图像，且尺寸可用 int32 表示",
        ));
    }
    let source_height = source.height as i32;
    let crop_height = if crop_height == 0 {
        source_height
    } else {
        crop_height
    };
    let crop_end = i64::from(crop_y) + i64::from(crop_height);
    if crop_y < 0 || crop_height <= 0 || crop_end > i64::from(source_height) {
        return Err(error(
            ErrorCode::InvalidArgument,
            "DJI NN-color 裁剪必须是源图像内部的非空条带",
        ));
    }

    let mut output = GainTexture {
        width: INPUT_WIDTH,
        height: INPUT_HEIGHT,
        pixels: vec![[0.0; 4]; INPUT_WIDTH * INPUT_HEIGHT],
    };
    let destination_width = INPUT_WIDTH as f32;
    let destination_height = INPUT_HEIGHT as f32;
    let source_height_f = source_height as f32;
    for row in 0..INPUT_HEIGHT {
        let row_center = row as f32 + 0.5;
        let v = (crop_height as f32 * row_center / destination_height + crop_y as f32)
            / source_height_f;
        for column in 0..INPUT_WIDTH {
            let u = (column as f32 + 0.5) / destination_width;
            let sampled = sample_rgba8_linear(source, u, v);
            let quantized = sampled.map(quantize_unorm8);
            let pixel = &mut output.pixels[row * INPUT_WIDTH + column];
            if quantized[3] >= 129 {
                pixel[0] = f32::from(quantized[0]) * INV_255;
                pixel[1] = f32::from(quantized[1]) * INV_255;
                pixel[2] = f32::from(quantized[2]) * INV_255;
            } else {
                pixel[0] = 0.0;
                pixel[1] = 0.0;
                pixel[2] = 0.0;
            }
            pixel[3] = f32::from(quantized[3]) / 255.0;
        }
    }
    Ok(output)
}

/// [`prepare_nn_color_gains`] 的内部入口。
///
/// # Errors
///
/// 选项无效、两张视图布局不同，或预处理与推理失败时返回错误。
#[doc(hidden)]
pub fn prepare_nn_color_gains_from_views(
    upper_warped: &View<'_>,
    lower_warped: &View<'_>,
    options: &NnColorOptions,
) -> Result<NnColorProcessorOutput> {
    validate_nn_color_options(options)?;
    if upper_warped.width != lower_warped.width
        || upper_warped.height != lower_warped.height
        || upper_warped.format != lower_warped.format
    {
        return Err(error(
            ErrorCode::InvalidArgument,
            "DJI NN-color 上、下 warp 图像必须具有完全相同的布局",
        ));
    }
    let upper_input =
        nn_color_model_input_from_views(upper_warped, options.crop_y, options.crop_height)?;
    let lower_input =
        nn_color_model_input_from_views(lower_warped, options.crop_y, options.crop_height)?;
    let raw = run_nn_color_model(&upper_input, &lower_input)?;

    let upper_edge = copy_gain_row(&raw.upper_residual, 0);
    let lower_edge = copy_gain_row(&raw.lower_residual, INPUT_HEIGHT - 1);
    Ok(NnColorProcessorOutput {
        gain_maps: MultiBandGainMaps {
            upper: raw.upper_residual,
            lower: raw.lower_residual,
            ..MultiBandGainMaps::default()
        },
        upper_edge,
        lower_edge,
        diffuse: options.diffuse,
    })
}

/// [`blend_nn_color_multi_band`] 的内部入口。
///
/// # Errors
///
/// 增益准备或融合失败时返回错误。
#[doc(hidden)]
pub fn blend_nn_color_multi_band_from_views(
    upper_warped: &View<'_>,
    lower_warped: &View<'_>,
    image_l_last_valid_row: &[i32],
    image_r_first_valid_row: &[i32],
    options: &NnColorOptions,
    band_step: i32,
) -> Result<NnColorBlendResult> {
    let color = prepare_nn_color_gains_from_views(upper_warped, lower_warped, options)?;
    let image = blend_multi_band_with_gain_from_views(
        upper_warped,
        lower_warped,
        image_l_last_valid_row,
        image_r_first_valid_row,
        &color.gain_maps,
        &color.diffuse,
        band_step,
    )?;
    Ok(NnColorBlendResult {
        image: to_image_buffer(image),
        color,
    })
}

/// [`blend_nn_color_novel_linear`] 的内部入口。
///
/// # Errors
///
/// 增益准备或融合失败时返回错误。
#[doc(hidden)]
pub fn blend_nn_color_novel_linear_from_views(
    upper_warped: &View<'_>,
    lower_warped: &View<'_>,
    image_l_last_valid_row: &[i32],
    image_r_first_valid_row: &[i32],
    options: &NnColorOptions,
) -> Result<NnColorBlendResult> {
    let color = prepare_nn_color_gains_from_views(upper_warped, lower_warped, options)?;
    let image = blend_novel_linear_with_gain_from_views(
        upper_warped,
        lower_warped,
        image_l_last_valid_row,
        image_r_first_valid_row,
        &color.gain_maps,
        &color.diffuse,
    )?;
    Ok(NnColorBlendResult {
        image: to_image_buffer(image),
        color,
    })
}

/// [`blend_nn_color_seam_linear`] 的内部入口。
///
/// # Errors
///
/// 增益准备或融合失败时返回错误。
#[doc(hidden)]
pub fn blend_nn_color_seam_linear_from_views(
    upper_warped: &View<'_>,
    lower_warped: &View<'_>,
    image_l_last_valid_row: &[i32],
    image_r_first_valid_row: &[i32],
    seam_y: &[i32],
    options: &NnColorOptions,
) -> Result<NnColorBlendResult> {
    let color = prepare_nn_color_gains_from_views(upper_warped, lower_warped, options)?;
    let image = blend_seam_linear_with_gain_from_views(
        upper_warped,
        lower_warped,
        image_l_last_valid_row,
        image_r_first_valid_row,
        seam_y,
        &color.gain_maps,
        &color.diffuse,
    )?;
    Ok(NnColorBlendResult {
        image: to_image_buffer(image),
        color,
    })
}

/// `crop_and_resize_bilinear` 后接 BGRA8 `TextureToCHWFloat` 的精确 CPU 等价实现：
/// 归一化半像素双线性采样、UNorm8 量化、RGB 通道顺序及 alpha>=129 有效性门控。
///
/// `crop_height == 0` 选择完整源图（C++ 的默认参数是 `crop_y = 0, crop_height = 0`）。
///
/// # Errors
///
/// 视图不是 8 bit、不带 alpha、尺寸超出 `i32`，或裁剪无效时返回错误。
pub fn nn_color_model_input(
    source: &ImageSpan<'_>,
    crop_y: i32,
    crop_height: i32,
) -> Result<GainTexture> {
    let view = to_view(source)?;
    nn_color_model_input_from_views(&view, crop_y, crop_height)
}

/// 预处理两张 warp 图并运行模型，得到学习增益图与边缘堆叠。
///
/// C++ 的默认参数 `options = {}` 对应 [`NnColorOptions::default`]。
///
/// # Errors
///
/// 视图、选项无效或推理失败时返回错误。
pub fn prepare_nn_color_gains(
    upper_warped: &ImageSpan<'_>,
    lower_warped: &ImageSpan<'_>,
    options: &NnColorOptions,
) -> Result<NnColorProcessorOutput> {
    let a = to_view(upper_warped)?;
    let b = to_view(lower_warped)?;
    prepare_nn_color_gains_from_views(&a, &b, options)
}

/// 产品 `MultiBand` 路径：全帧裁剪/缩放、嵌入 NN 推理、加法增益扩散以及与
/// `multibandBlendGainOptShader` 兼容的融合。
///
/// C++ 的默认参数是 `options = {}`、`band_step = 2`。
///
/// # Errors
///
/// 视图、边界、选项无效，或推理与融合失败时返回错误。
pub fn blend_nn_color_multi_band(
    upper_warped: &ImageSpan<'_>,
    lower_warped: &ImageSpan<'_>,
    image_l_last_valid_row: &[i32],
    image_r_first_valid_row: &[i32],
    options: &NnColorOptions,
    band_step: i32,
) -> Result<NnColorBlendResult> {
    let a = to_view(upper_warped)?;
    let b = to_view(lower_warped)?;
    blend_nn_color_multi_band_from_views(
        &a,
        &b,
        image_l_last_valid_row,
        image_r_first_valid_row,
        options,
        band_step,
    )
}

/// 产品 `NovelLinear` 路径：全帧预处理、嵌入 NN 推理与带增益的线性融合。
///
/// # Errors
///
/// 视图、边界、选项无效，或推理与融合失败时返回错误。
pub fn blend_nn_color_novel_linear(
    upper_warped: &ImageSpan<'_>,
    lower_warped: &ImageSpan<'_>,
    image_l_last_valid_row: &[i32],
    image_r_first_valid_row: &[i32],
    options: &NnColorOptions,
) -> Result<NnColorBlendResult> {
    let a = to_view(upper_warped)?;
    let b = to_view(lower_warped)?;
    blend_nn_color_novel_linear_from_views(
        &a,
        &b,
        image_l_last_valid_row,
        image_r_first_valid_row,
        options,
    )
}

/// `NNColorSeamProcessor::runAndBlend` 路径：中心补偿条带预处理、嵌入 NN 推理与沿
/// seam 的线性融合。
///
/// # Errors
///
/// 视图、边界、seam、选项无效，或推理与融合失败时返回错误。
pub fn blend_nn_color_seam_linear(
    upper_warped: &ImageSpan<'_>,
    lower_warped: &ImageSpan<'_>,
    image_l_last_valid_row: &[i32],
    image_r_first_valid_row: &[i32],
    seam_y: &[i32],
    options: &NnColorOptions,
) -> Result<NnColorBlendResult> {
    let a = to_view(upper_warped)?;
    let b = to_view(lower_warped)?;
    blend_nn_color_seam_linear_from_views(
        &a,
        &b,
        image_l_last_valid_row,
        image_r_first_valid_row,
        seam_y,
        options,
    )
}
