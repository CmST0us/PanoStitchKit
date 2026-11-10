// SPDX-License-Identifier: LicenseRef-Proprietary

//! 全景后置全局旋转的**可移植 CPU 实现**。
//!
//! 它是 Metal 与 GLES 两个 kernel 包的功能基线。三条路径的输出**不保证逐位相同**——采样
//! 器与光栅化规则各自不同，各自与自己那侧的旧实现对照。
//!
//! 两个入口的数值约定不同：
//!
//! - `Rgba16`：条件 16UI 实验路径，按 u16 UNORM 读写，做 `/65535` 归一化与整数写回；越界
//!   像素输出 (0,0,0,65535)。
//! - `Rgba16Float`：ordinary Main10 的正式格式。纹理采样返回 half4，这里锁定的是
//!   **sampler 的 half 结果**。
//!
//! 共用的约定：output 尺寸为 0 时沿用输入；保留像素中心、Metal 的纵向光栅方向、以及非 2:1
//! 输出的纵向 aspect 修正；球面反算得到的 UV 必须落在 [0,1] 内，双线性四邻域**各自**
//! clamp，水平方向在采样阶段**不** wrap。

use pano_contracts::{
    GlobalRotation3, Rgba16Buffer, Rgba16FloatBuffer, Rgba16FloatSpan, Rgba16Span,
    finite_non_degenerate_rotation,
};
use pano_core::half::{decode_binary16, encode_binary16};
use pano_core::{Error, ErrorCode, Result, domain};

use crate::parallel_for::parallel_for_each_row_mut;

const PI: f32 = core::f32::consts::PI;
const TWO_PI: f32 = 2.0 * PI;
const UINT16_MAXIMUM: f32 = 65535.0;
const UINT16_NORMALIZATION: f32 = 1.0 / UINT16_MAXIMUM;

fn clamp_pixel_index(value: i64, limit: usize) -> usize {
    if value <= 0 {
        return 0;
    }
    (value as usize).min(limit - 1)
}

/// 版本锁定 Apple GPU 的 Metal 探针：线性采样权重先量化到 8 位小数。
fn apple_linear_sampler_weight(fraction: f32) -> f32 {
    (fraction * 256.0 + 0.5).floor() * (1.0 / 256.0)
}

fn apple_linear_sampler_mix(first: f32, second: f32, weight: f32) -> f32 {
    if weight <= 0.0 {
        return first;
    }
    if weight >= 1.0 {
        return second;
    }
    weight.mul_add(second - first, first)
}

fn quantize_unorm16(value: f32) -> u16 {
    (value * UINT16_MAXIMUM + 0.5).clamp(0.0, UINT16_MAXIMUM) as u16
}

/// 双线性邻域：四个元素下标（以 u16 计）与两个小数。
struct Neighbourhood {
    p00: usize,
    p10: usize,
    p01: usize,
    p11: usize,
    fraction_x: f32,
    fraction_y: f32,
}

fn neighbourhood(width: usize, height: usize, row_stride: usize, u: f32, v: f32) -> Neighbourhood {
    let pixel_x = u * width as f32 - 0.5;
    let pixel_y = v * height as f32 - 0.5;
    let base_x_float = pixel_x.floor();
    let base_y_float = pixel_y.floor();
    let base_x = base_x_float as i64;
    let base_y = base_y_float as i64;
    let x0 = clamp_pixel_index(base_x, width);
    let x1 = clamp_pixel_index(base_x + 1, width);
    let y0 = clamp_pixel_index(base_y, height);
    let y1 = clamp_pixel_index(base_y + 1, height);
    let stride = row_stride / size_of::<u16>();
    Neighbourhood {
        p00: y0 * stride + x0 * 4,
        p10: y0 * stride + x1 * 4,
        p01: y1 * stride + x0 * 4,
        p11: y1 * stride + x1 * 4,
        fraction_x: pixel_x - base_x_float,
        fraction_y: pixel_y - base_y_float,
    }
}

fn outside(u: f32, v: f32) -> bool {
    // Shader 对球面映射结果先做严格范围判断；这里不能把经度采样改成 wrap。
    u < 0.0 || u > 1.0 || v < 0.0 || v > 1.0 || !u.is_finite() || !v.is_finite()
}

#[expect(
    clippy::needless_range_loop,
    reason = "下标同时索引多张表，与 C++ 逐字对应"
)]
fn sample_bilinear16(input: &Rgba16Span<'_>, u: f32, v: f32, destination: &mut [u16]) {
    if outside(u, v) {
        destination[..4].copy_from_slice(&[0, 0, 0, u16::MAX]);
        return;
    }
    let n = neighbourhood(input.width, input.height, input.row_stride, u, v);
    for channel in 0..4 {
        let a = f32::from(input.data[n.p00 + channel]) * UINT16_NORMALIZATION;
        let b = f32::from(input.data[n.p10 + channel]) * UINT16_NORMALIZATION;
        let c = f32::from(input.data[n.p01 + channel]) * UINT16_NORMALIZATION;
        let d = f32::from(input.data[n.p11 + channel]) * UINT16_NORMALIZATION;
        let upper = a + (b - a) * n.fraction_x;
        let lower = c + (d - c) * n.fraction_x;
        destination[channel] = quantize_unorm16(upper + (lower - upper) * n.fraction_y);
    }
}

#[expect(
    clippy::needless_range_loop,
    reason = "下标同时索引多张表，与 C++ 逐字对应"
)]
fn sample_bilinear16_float(input: &Rgba16FloatSpan<'_>, u: f32, v: f32, destination: &mut [u16]) {
    if outside(u, v) {
        destination[0] = encode_binary16(0.0);
        destination[1] = encode_binary16(0.0);
        destination[2] = encode_binary16(0.0);
        destination[3] = encode_binary16(1.0);
        return;
    }
    let n = neighbourhood(input.width, input.height, input.row_stride, u, v);
    let fraction_x = apple_linear_sampler_weight(n.fraction_x);
    let fraction_y = apple_linear_sampler_weight(n.fraction_y);
    for channel in 0..4 {
        let a = decode_binary16(input.data[n.p00 + channel]);
        let b = decode_binary16(input.data[n.p10 + channel]);
        let c = decode_binary16(input.data[n.p01 + channel]);
        let d = decode_binary16(input.data[n.p11 + channel]);
        let upper = apple_linear_sampler_mix(a, b, fraction_x);
        let lower = apple_linear_sampler_mix(c, d, fraction_x);
        // 权重按 1/256 量化后，最终 half 位型使用 RNE。
        destination[channel] = encode_binary16(apple_linear_sampler_mix(upper, lower, fraction_y));
    }
}

/// 逐像素算出源 UV，交给 `write_pixel(x, u, v, row)`。
fn render_coordinates(
    output_width: usize,
    output_height: usize,
    output_stride: usize,
    matrix: &[f32; 9],
    output: &mut [u16],
    write_pixel: impl Fn(usize, f32, f32, &mut [u16]) + Sync,
) {
    // 经度只依赖列；两条路径共用完全相同的几何表。
    let mut longitude_cos = vec![0.0f32; output_width];
    let mut longitude_sin = vec![0.0f32; output_width];
    for x in 0..output_width {
        let u = (x as f32 + 0.5) / output_width as f32;
        let longitude = TWO_PI - u * TWO_PI;
        longitude_cos[x] = longitude.cos();
        longitude_sin[x] = longitude.sin();
    }
    let element = |row: usize, column: usize| matrix[row * 3 + column];

    parallel_for_each_row_mut(output, output_stride, output_height, |y, row| {
        // Metal 的整屏网格从 y=-1 到 y=+1，落到顶向下内存时 v 反向。
        let raster_v = 1.0 - (y as f32 + 0.5) / output_height as f32;
        let half_width = output_width as f32 * 0.5;
        let adjusted_v = (((half_width - output_height as f32) * 0.5)
            + output_height as f32 * raster_v)
            / half_width;
        let theta = adjusted_v * PI;
        let sin_theta = theta.sin();
        let direction_z = theta.cos();

        for x in 0..output_width {
            let direction_x = longitude_cos[x] * sin_theta;
            let direction_y = longitude_sin[x] * sin_theta;
            let mut rotated_x = element(0, 0) * direction_x
                + element(0, 1) * direction_y
                + element(0, 2) * direction_z;
            let mut rotated_y = element(1, 0) * direction_x
                + element(1, 1) * direction_y
                + element(1, 2) * direction_z;
            let mut rotated_z = element(2, 0) * direction_x
                + element(2, 1) * direction_y
                + element(2, 2) * direction_z;
            let length =
                (rotated_x * rotated_x + rotated_y * rotated_y + rotated_z * rotated_z).sqrt();
            rotated_x /= length;
            rotated_y /= length;
            rotated_z /= length;

            let angle = rotated_y.atan2(rotated_x);
            let shifted = angle + PI;
            let mut wrapped = shifted;
            if shifted < 0.0 {
                wrapped = angle + 3.0 * PI;
            } else if shifted > TWO_PI {
                wrapped = angle - PI;
            }
            let source_u = wrapped / TWO_PI;
            let source_v = rotated_z.clamp(-1.0, 1.0).acos() / PI;
            write_pixel(x, source_u, source_v, row);
        }
    });
}

fn resolve_output(
    input_width: usize,
    input_height: usize,
    output_width: usize,
    output_height: usize,
    label: &str,
) -> Result<(usize, usize)> {
    if input_width > u32::MAX as usize || input_height > u32::MAX as usize {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::OutOfBounds,
            format!("{label} 输入尺寸超出 DJI Metal texture2d 的 32 位范围"),
        ));
    }
    let width = if output_width == 0 {
        input_width
    } else {
        output_width
    };
    let height = if output_height == 0 {
        input_height
    } else {
        output_height
    };
    if width > u32::MAX as usize || height > u32::MAX as usize {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::OutOfBounds,
            format!("{label} 输出尺寸超出 DJI Metal viewport 的 32 位范围"),
        ));
    }
    Ok((width, height))
}

/// RGBA16（UNORM16）路径的全局旋转。`output_width`/`output_height` 为 0 时沿用输入。
///
/// # Errors
///
/// 输入非法或矩阵退化返回 [`ErrorCode::InvalidArgument`]；尺寸超出 32 位返回
/// [`ErrorCode::OutOfBounds`]。
pub fn render_global_rotation_rgba16(
    input: &Rgba16Span<'_>,
    rotation: &GlobalRotation3,
    output_width: usize,
    output_height: usize,
) -> Result<Rgba16Buffer> {
    input.validate()?;
    if !finite_non_degenerate_rotation(&rotation.values) {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::InvalidArgument,
            "DJI 后置渲染要求有限且非退化的 row-major 3x3 矩阵",
        ));
    }
    let (width, height) = resolve_output(
        input.width,
        input.height,
        output_width,
        output_height,
        "RGBA16",
    )?;
    let mut output = Rgba16Buffer::allocate(width, height)?;
    let stride = output.row_stride / size_of::<u16>();
    render_coordinates(
        width,
        height,
        stride,
        &rotation.values,
        &mut output.pixels,
        |x, u, v, row| sample_bilinear16(input, u, v, &mut row[x * 4..x * 4 + 4]),
    );
    Ok(output)
}

/// `RGBA16Float` 路径的全局旋转。
///
/// # Errors
///
/// 同 [`render_global_rotation_rgba16`]。
pub fn render_global_rotation_rgba16_float(
    input: &Rgba16FloatSpan<'_>,
    rotation: &GlobalRotation3,
    output_width: usize,
    output_height: usize,
) -> Result<Rgba16FloatBuffer> {
    input.validate()?;
    if !finite_non_degenerate_rotation(&rotation.values) {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::InvalidArgument,
            "DJI ordinary half 后置渲染要求有限且非退化的 row-major 3x3 矩阵",
        ));
    }
    let (width, height) = resolve_output(
        input.width,
        input.height,
        output_width,
        output_height,
        "RGBA16Float",
    )?;
    let mut output = Rgba16FloatBuffer::allocate(width, height)?;
    let stride = output.row_stride / size_of::<u16>();
    render_coordinates(
        width,
        height,
        stride,
        &rotation.values,
        &mut output.half_bits,
        |x, u, v, row| sample_bilinear16_float(input, u, v, &mut row[x * 4..x * 4 + 4]),
    );
    Ok(output)
}
