// SPDX-License-Identifier: LicenseRef-Proprietary

//! 普通模型的可移植定点核。
//!
//! 这是**功能基线**：平台 provider 可以加速这些阶段，但缺加速时这里必须仍然算出完整
//! 正确的结果。算术是从锁定的模型反推出来的，逐字保留：
//!
//! - 有限 binary16 输入；次正规数使用有效指数 -14，不重新规格化尾数；
//! - 定点和转 binary16 时就近舍入，平局远离零；
//! - 系数舍入到偶数，而水平/垂直方向的定点和平局远离零——两处规则不同。
//!
//! 行并行不影响结果：各行写入互不重叠的输出，因此并行与串行逐位相同。全部是整数运算，
//! 与浮点收缩无关。

use pano_core::{Error, ErrorCode, Result, domain};

use crate::parallel_for::{SharedMut, parallel_for_each_row_mut, parallel_for_rows};

/// 两个 binary16 位型的乘积，16 位小数的定点数。
#[must_use]
pub fn fixed16_product(a: u16, b: u16) -> i64 {
    let ea = u32::from((a >> 10) & 31);
    let eb = u32::from((b >> 10) & 31);
    let effective_a = if ea != 0 { ea } else { 1 };
    let effective_b = if eb != 0 { eb } else { 1 };
    if effective_a + effective_b < 14 {
        return 0;
    }
    let ma = u64::from(a & 1023) + if ea != 0 { 1024 } else { 0 };
    let mb = u64::from(b & 1023) + if eb != 0 { 1024 } else { 0 };
    let product = ma * mb;
    let shift = effective_a as i32 + effective_b as i32 - 34;
    let magnitude = if shift >= 0 {
        product << shift
    } else {
        (product + (1u64 << (-shift - 1))) >> (-shift)
    };
    if ((a ^ b) & 0x8000) != 0 {
        -(magnitude as i64)
    } else {
        magnitude as i64
    }
}

/// 16 位小数的定点和 → binary16，就近舍入，平局远离零。有界的内部核产生的和不会溢出
/// `i64`。
#[must_use]
pub fn fixed16_to_half(value: i64) -> u16 {
    let sign: u16 = if value < 0 { 0x8000 } else { 0 };
    let magnitude = value.unsigned_abs();
    if magnitude < 4 {
        return sign | (magnitude << 8) as u16;
    }
    let mut leading: u32 = 0;
    let mut bits = magnitude;
    loop {
        bits >>= 1;
        if bits == 0 {
            break;
        }
        leading += 1;
    }
    let mut significand = if leading > 10 {
        (magnitude + (1u64 << (leading - 11))) >> (leading - 10)
    } else {
        magnitude << (10 - leading)
    };
    if significand == 2048 {
        significand = 1024;
        leading += 1;
    }
    if leading >= 32 {
        return sign | 0x7c00;
    }
    sign | ((leading - 1) << 10) as u16 | (significand - 1024) as u16
}

/// binary32 → binary16，就近舍入，平局远离零。
fn half_away(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 255) as i32 - 127;
    if exponent < -25 {
        return sign;
    }
    if exponent > 15 {
        return sign | 0x7c00;
    }
    let significand = (bits & 0x007f_ffff) | 0x0080_0000;
    let shift = if exponent < -14 {
        (-exponent - 1) as u32
    } else {
        13
    };
    let rounded = (significand + (1u32 << (shift - 1))) >> shift;
    let magnitude = if exponent < -14 {
        rounded
    } else {
        (((exponent + 14) as u32) << 10).wrapping_add(rounded)
    };
    sign | magnitude as u16
}

/// 只用于有限、非负、单位区间内的插值系数：就近偶数。
fn coefficient_half(value: f32) -> u16 {
    let bits = value.to_bits();
    let exponent = ((bits >> 23) & 255) as i32 - 127;
    if value == 0.0 {
        return 0;
    }
    let significand = (bits & 0x007f_ffff) | 0x0080_0000;
    let shift = if exponent < -14 {
        (-exponent - 1) as u32
    } else {
        13
    };
    if shift > 24 {
        return 0;
    }
    let truncated = significand >> shift;
    let remainder = significand & ((1u32 << shift) - 1);
    let midpoint = 1u32 << (shift - 1);
    let rounded = truncated
        + u32::from(remainder > midpoint || (remainder == midpoint && (truncated & 1) != 0));
    let magnitude = if exponent < -14 {
        rounded
    } else {
        (((exponent + 14) as u32) << 10).wrapping_add(rounded)
    };
    magnitude as u16
}

/// 2 的整数次幂，`exponent` 在 f32 正常数范围内。
fn power_of_two(exponent: i32) -> f32 {
    f32::from_bits(((exponent + 127) as u32) << 23)
}

/// binary16 系数的精确值（`ldexp` 的等价写法）。
fn coefficient_value(bits: u16) -> f32 {
    let exponent = i32::from((bits >> 10) & 31);
    if exponent != 0 {
        f32::from(1024 + (bits & 1023)) * power_of_two(exponent - 25)
    } else {
        f32::from(bits & 1023) * power_of_two(-24)
    }
}

/// 稠密或 depthwise 卷积的几何。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Fixed16Geometry {
    /// 输入宽。
    pub width: usize,
    /// 输入高。
    pub height: usize,
    /// 输入通道数。
    pub channels: usize,
    /// 输出通道数。
    pub outputs: usize,
    /// 核边长（1、3、5）。
    pub kernel: usize,
    /// 步长（1、2）。
    pub stride: usize,
    /// 填充（0..=2）。
    pub padding: usize,
    /// 分组数：1 或等于通道数（depthwise）。
    pub groups: usize,
}

/// CPU 与 GLES 可分离上采样共用的轴设置。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct InterpolationAxis {
    /// 近邻下标。
    pub low: usize,
    /// 远邻下标。
    pub high: usize,
    /// 近邻权重（binary16 位型）。
    pub near_weight: u16,
    /// 远邻权重（binary16 位型）。
    pub far_weight: u16,
}

fn interpolation_axis(size: usize) -> Vec<InterpolationAxis> {
    let scale = ((size - 1) as f64 / (size * 2 - 1) as f64) as f32;
    (0..size * 2)
        .map(|i| {
            // 乘与减分开写，不做融合的坐标运算。
            let position = (i as f32 * scale).min((size - 1) as f32);
            let low = position as usize;
            let fraction = coefficient_half(position - low as f32);
            InterpolationAxis {
                low,
                high: (low + 1).min(size - 1),
                near_weight: coefficient_half(1.0 - coefficient_value(fraction)),
                far_weight: fraction,
            }
        })
        .collect()
}

/// 尺寸落在 [1, 8192] 之外时返回空。
#[must_use]
pub fn interpolation_axis_for(size: usize) -> Vec<InterpolationAxis> {
    if size == 0 || size > 8192 {
        return Vec::new();
    }
    interpolation_axis(size)
}

/// 逐元素操作。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Elementwise {
    /// 转换为 binary16。
    Cast,
    /// 加。
    Add,
    /// 减。
    Subtract,
    /// 乘。
    Multiply,
    /// `ReLU`。
    Relu,
    /// 通道拼接。
    Concatenate,
}

fn non_finite_half(value: u16) -> bool {
    (value & 0x7c00) == 0x7c00
}

/// 有限 `f32` 输入；二元操作的右操作数与左操作数等长或为标量。拼接是连续的 batch-one
/// NCHW 通道拼接。
///
/// # Errors
///
/// 形状不支持或输入非有限返回 [`ErrorCode::InvalidArgument`]；输出超出有限 half 范围
/// 返回 [`ErrorCode::InvalidFormat`]。
pub fn elementwise_half(input: &[f32], other: &[f32], operation: Elementwise) -> Result<Vec<u16>> {
    const LIMIT: usize = 64 * 1024 * 1024;
    let binary = matches!(
        operation,
        Elementwise::Add | Elementwise::Subtract | Elementwise::Multiply
    );
    let concat = operation == Elementwise::Concatenate;
    let unary = matches!(operation, Elementwise::Cast | Elementwise::Relu);
    if input.is_empty()
        || input.len() > LIMIT
        || other.len() > LIMIT
        || (binary && other.len() != 1 && other.len() != input.len())
        || (unary && !other.is_empty())
        || (concat && (other.is_empty() || input.len() > LIMIT - other.len()))
    {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::InvalidArgument,
            "Unsupported elementwise shape",
        ));
    }
    if input
        .iter()
        .chain(other.iter())
        .any(|value| !value.is_finite())
    {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::InvalidArgument,
            "Nonfinite elementwise input",
        ));
    }
    let total = input.len() + if concat { other.len() } else { 0 };
    let mut output = vec![0u16; total];
    let shared = SharedMut::new(&mut output);
    parallel_for_rows(total, |begin, end| {
        // SAFETY: `parallel_for_rows` 交出的区间互不重叠。
        let slice = unsafe { shared.slice(begin, end) };
        for (offset, target) in slice.iter_mut().enumerate() {
            let i = begin + offset;
            let mut value = if i < input.len() {
                input[i]
            } else {
                other[i - input.len()]
            };
            if binary {
                let rhs = other[if other.len() == 1 { 0 } else { i }];
                match operation {
                    Elementwise::Add => value += rhs,
                    Elementwise::Subtract => value -= rhs,
                    _ => value *= rhs,
                }
            } else if operation == Elementwise::Relu && value <= 0.0 {
                value = 0.0;
            }
            *target = half_away(value);
        }
    });
    if output.iter().any(|&value| non_finite_half(value)) {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::InvalidFormat,
            "Elementwise output exceeds finite half range",
        ));
    }
    Ok(output)
}

/// NCHW batch-one、align-corners 的 2 倍插值。
///
/// # Errors
///
/// 几何不支持或输入非有限返回 [`ErrorCode::InvalidArgument`]；中间或输出超出有限 half
/// 范围返回 [`ErrorCode::InvalidFormat`]。
pub fn upsample_fixed16(
    input: &[u16],
    width: usize,
    height: usize,
    channels: usize,
) -> Result<Vec<u16>> {
    const LIMIT: u64 = 64 * 1024 * 1024;
    if width == 0
        || height == 0
        || width > 8192
        || height > 8192
        || channels == 0
        || channels > 1024
        || width as u64 * height as u64 * channels as u64 > LIMIT / 4
        || input.len() != width * height * channels
    {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::InvalidArgument,
            "Unsupported fixed16 upsample geometry",
        ));
    }
    if input.iter().any(|&value| non_finite_half(value)) {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::InvalidArgument,
            "Nonfinite upsample input",
        ));
    }
    let xs = interpolation_axis(width);
    let ys = interpolation_axis(height);
    let ow = width * 2;
    let oh = height * 2;
    let mut horizontal = vec![0u16; channels * height * ow];
    let mut output = vec![0u16; channels * oh * ow];
    parallel_for_each_row_mut(&mut horizontal, ow, channels * height, |row, out| {
        for (x, axis) in xs.iter().enumerate() {
            out[x] = fixed16_to_half(
                fixed16_product(input[row * width + axis.low], axis.near_weight)
                    + fixed16_product(input[row * width + axis.high], axis.far_weight),
            );
        }
    });
    if horizontal.iter().any(|&value| non_finite_half(value)) {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::InvalidFormat,
            "Upsample intermediate exceeds finite half range",
        ));
    }
    let horizontal = &horizontal;
    parallel_for_each_row_mut(&mut output, ow, channels * oh, |row, out| {
        let c = row / oh;
        let axis = ys[row % oh];
        for (x, target) in out.iter_mut().enumerate() {
            *target = fixed16_to_half(
                fixed16_product(
                    horizontal[(c * height + axis.low) * ow + x],
                    axis.near_weight,
                ) + fixed16_product(
                    horizontal[(c * height + axis.high) * ow + x],
                    axis.far_weight,
                ),
            );
        }
    });
    if output.iter().any(|&value| non_finite_half(value)) {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::InvalidFormat,
            "Upsample output exceeds finite half range",
        ));
    }
    Ok(output)
}

/// 定点卷积。
///
/// # Errors
///
/// 几何或尺寸不支持、输入非有限返回 [`ErrorCode::InvalidArgument`]；输出超出有限 half
/// 范围返回 [`ErrorCode::InvalidFormat`]。
pub fn conv_fixed16(
    input: &[u16],
    weights: &[u16],
    bias: &[u16],
    geometry: &Fixed16Geometry,
) -> Result<Vec<u16>> {
    const MAX_VALUES: u64 = 64 * 1024 * 1024;
    let Fixed16Geometry {
        width,
        height,
        channels,
        outputs,
        kernel,
        stride,
        padding,
        groups,
    } = *geometry;
    if width == 0
        || height == 0
        || width > 16384
        || height > 16384
        || channels == 0
        || channels > 1024
        || outputs == 0
        || outputs > 1024
        || (kernel != 1 && kernel != 3 && kernel != 5)
        || (stride != 1 && stride != 2)
        || padding > 2
        || (groups != 1 && !(groups == channels && outputs == channels))
        || width + 2 * padding < kernel
        || height + 2 * padding < kernel
    {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::InvalidArgument,
            "Unsupported fixed16 convolution geometry",
        ));
    }
    let channels_per_group = channels / groups;
    let ow = (width + 2 * padding - kernel) / stride + 1;
    let oh = (height + 2 * padding - kernel) / stride + 1;
    let input_count = width as u64 * height as u64 * channels as u64;
    let output_count = ow as u64 * oh as u64 * outputs as u64;
    if input_count > MAX_VALUES
        || output_count > MAX_VALUES
        || input.len() as u64 != input_count
        || weights.len() != outputs * channels_per_group * kernel * kernel
        || bias.len() != outputs
    {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::InvalidArgument,
            "Fixed16 convolution shape or size limit differs",
        ));
    }
    if input
        .iter()
        .chain(weights.iter())
        .chain(bias.iter())
        .any(|&value| non_finite_half(value))
    {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::InvalidArgument,
            "Nonfinite prefix convolution input",
        ));
    }
    let mut output = vec![0u16; outputs * oh * ow];
    parallel_for_each_row_mut(&mut output, ow, outputs * oh, |row, out| {
        let oc = row / oh;
        let y = row % oh;
        let offset = fixed16_product(bias[oc], 0x3c00);
        for (x, target) in out.iter_mut().enumerate() {
            let mut sum = offset;
            for group_ic in 0..channels_per_group {
                for ky in 0..kernel {
                    let ic = if groups == 1 { group_ic } else { oc };
                    let iy = (y * stride + ky) as i64 - padding as i64;
                    if iy < 0 || iy >= height as i64 {
                        continue;
                    }
                    for kx in 0..kernel {
                        let ix = (x * stride + kx) as i64 - padding as i64;
                        if ix < 0 || ix >= width as i64 {
                            continue;
                        }
                        sum += fixed16_product(
                            input[(ic * height + iy as usize) * width + ix as usize],
                            weights[((oc * channels_per_group + group_ic) * kernel + ky) * kernel
                                + kx],
                        );
                    }
                }
            }
            *target = fixed16_to_half(sum);
        }
    });
    if output.iter().any(|&value| non_finite_half(value)) {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::InvalidFormat,
            "Prefix convolution output exceeds finite half range",
        ));
    }
    Ok(output)
}

fn negative_nonzero(value: u16) -> bool {
    (value & 0x8000) != 0 && (value & 0x7fff) != 0
}

/// 第一段卷积：960×96×6 → 32，3×3，步长 2。
///
/// # Errors
///
/// 输入不是归一化特征时返回 [`ErrorCode::InvalidArgument`]；其余同 [`conv_fixed16`]。
pub fn first_conv_fixed16(input: &[u16], weights: &[u16], bias: &[u16]) -> Result<Vec<u16>> {
    if input.iter().any(|&value| (value & 0x7fff) > 0x3c00) {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::InvalidArgument,
            "First convolution expects normalized features",
        ));
    }
    conv_fixed16(
        input,
        weights,
        bias,
        &Fixed16Geometry {
            width: 960,
            height: 96,
            channels: 6,
            outputs: 32,
            kernel: 3,
            stride: 2,
            padding: 1,
            groups: 1,
        },
    )
}

/// 第二段卷积：480×48×32 → 32，3×3。
///
/// # Errors
///
/// 输入含负值时返回 [`ErrorCode::InvalidArgument`]；其余同 [`conv_fixed16`]。
pub fn second_conv_fixed16(input: &[u16], weights: &[u16], bias: &[u16]) -> Result<Vec<u16>> {
    if input.iter().any(|&value| negative_nonzero(value)) {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::InvalidArgument,
            "Expected nonnegative ReLU features",
        ));
    }
    conv_fixed16(
        input,
        weights,
        bias,
        &Fixed16Geometry {
            width: 480,
            height: 48,
            channels: 32,
            outputs: 32,
            kernel: 3,
            stride: 1,
            padding: 1,
            groups: 1,
        },
    )
}

/// 第三段卷积：480×48×32 → 32，1×1。
///
/// # Errors
///
/// 同 [`second_conv_fixed16`]。
pub fn third_conv_fixed16(input: &[u16], weights: &[u16], bias: &[u16]) -> Result<Vec<u16>> {
    if input.iter().any(|&value| negative_nonzero(value)) {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::InvalidArgument,
            "Expected nonnegative ReLU features",
        ));
    }
    conv_fixed16(
        input,
        weights,
        bias,
        &Fixed16Geometry {
            width: 480,
            height: 48,
            channels: 32,
            outputs: 32,
            kernel: 1,
            stride: 1,
            padding: 0,
            groups: 1,
        },
    )
}
