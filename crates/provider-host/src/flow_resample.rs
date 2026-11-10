// SPDX-License-Identifier: LicenseRef-Proprietary

//! AI 光流的重采样与模型输入打包。
//!
//! 两者都紧贴 Metal 的算术：采样位置用**实测的整数倒数表**算，不是 `1.0 / n`；半像素
//! 偏移显式写成 fma。这里差一个 ulp 就会在某些尺寸上选到相邻的源采样点。
//!
//! C++ 源文件关闭了浮点收缩（`#pragma clang fp contract(off)`），这里的算术逐位一致。

use pano_contracts::{ChannelOrder, SampleType};
use pano_core::{Error, ErrorCode, Result, Status, domain};

use crate::flow_field::{FlowBuffer, FlowSpan};
use crate::image_view::{ImageSpan, channel_index};
use crate::metal_compatible_math::{metal_fast_reciprocal, metal_integer_reciprocal};
use crate::parallel_for::{SharedMut, parallel_for_rows};

const MAXIMUM_SIDE: usize = 16384;
/// 模型输入的固定张量尺寸。
const MODEL_WIDTH: usize = 960;
const MODEL_HEIGHT: usize = 96;
/// 重叠不足这么多行的列没有可信的形变量。
const MINIMUM_OVERLAP: i32 = 45;

fn invalid(message: &str) -> Error {
    Error::new(domain::PLATFORM, ErrorCode::InvalidArgument, message)
}

fn require_finite(flow: &FlowSpan<'_>, message: &str) -> Status {
    for y in 0..flow.height {
        if flow.row(y)[..flow.width * 2]
            .iter()
            .any(|value| !value.is_finite())
        {
            return Err(invalid(message));
        }
    }
    Ok(())
}

/// 双线性重采样到 `width × height`，并把两个分量分别乘上 `scale_x` / `scale_y`。采样点
/// 落在源外时夹取到边界，而不是外推。
///
/// # Errors
///
/// 尺寸、缩放或输入非法时返回 [`ErrorCode::InvalidArgument`]。
pub fn resize_flow(
    flow: &FlowSpan<'_>,
    width: usize,
    height: usize,
    scale_x: f32,
    scale_y: f32,
) -> Result<FlowBuffer> {
    flow.validate()?;
    if width == 0
        || height == 0
        || width > MAXIMUM_SIDE
        || height > MAXIMUM_SIDE
        || flow.width > MAXIMUM_SIDE
        || flow.height > MAXIMUM_SIDE
        || !scale_x.is_finite()
        || !scale_y.is_finite()
    {
        return Err(invalid("光流重采样的尺寸或缩放无效"));
    }
    // 非有限输入会在双线性里传播成整片 NaN，之后分不清源头。
    require_finite(flow, "光流重采样的输入含非有限值")?;

    let mut out = FlowBuffer::zeroed(width, height);
    // 倒数用实测表，而且**在循环外**只取一次：Metal 的快速数学会把它提到循环外。
    let inverse_width = metal_integer_reciprocal(width);
    let inverse_height = metal_integer_reciprocal(height);
    let flow_width = flow.width as i32;
    let flow_height = flow.height as i32;

    for j in 0..height {
        for i in 0..width {
            let px = (i as f32 + 0.5).mul_add(flow.width as f32 * inverse_width, -0.5);
            let py = (j as f32 + 0.5).mul_add(flow.height as f32 * inverse_height, -0.5);
            let x = px.floor() as i32;
            let y = py.floor() as i32;

            for component in 0..2 {
                let value = if x < 0 || y < 0 || x >= flow_width || y >= flow_height {
                    flow.at(
                        x.clamp(0, flow_width - 1) as usize,
                        y.clamp(0, flow_height - 1) as usize,
                        component,
                    )
                } else {
                    let dx = px - x as f32;
                    let dy = py - y as f32;
                    let w00 = (1.0 - dx) * (1.0 - dy);
                    let w10 = (1.0 - dy) * dx;
                    let w01 = (1.0 - dx) * dy;
                    let w11 = dx * dy;
                    let x1 = (x + 1).min(flow_width - 1) as usize;
                    let y1 = (y + 1).min(flow_height - 1) as usize;
                    let x0 = x as usize;
                    let y0 = y as usize;
                    // 三次 fma 的顺序是契约：改成一次性求和会换一种舍入。
                    let mut value =
                        w10.mul_add(flow.at(x1, y0, component), w00 * flow.at(x0, y0, component));
                    value = w01.mul_add(flow.at(x0, y1, component), value);
                    w11.mul_add(flow.at(x1, y1, component), value)
                };
                out.values[j * out.row_stride + i * 2 + component] =
                    value * if component != 0 { scale_y } else { scale_x };
            }
        }
    }
    Ok(out)
}

/// **`align_corners`** 的双线性重采样。与 [`resize_flow`] 是**两种不同的变换**，不能互相
/// 替代：
///
/// - `resize_flow`（`half_pixel`）：`x_in = (x_out + 0.5) * W_in/W_out - 0.5`
/// - 这一个（`align_corners`）：`x_in = x_out * (W_in - 1)/(W_out - 1)`
///
/// 它不在产品路径上（模型导出时把那四步写成了常量矩阵乘），保留是为了复刻语义的另一条
/// 修法。`W_out == 1` 时源位置取 0（ONNX 的规定）。
///
/// # Errors
///
/// 尺寸或输入非法时返回 [`ErrorCode::InvalidArgument`]。
pub fn resize_flow_align_corners(
    flow: &FlowSpan<'_>,
    width: usize,
    height: usize,
) -> Result<FlowBuffer> {
    flow.validate()?;
    if width == 0
        || height == 0
        || width > MAXIMUM_SIDE
        || height > MAXIMUM_SIDE
        || flow.width > MAXIMUM_SIDE
        || flow.height > MAXIMUM_SIDE
    {
        return Err(invalid("align_corners 重采样的尺寸无效"));
    }
    require_finite(flow, "align_corners 重采样的输入含非有限值")?;

    let mut out = FlowBuffer::zeroed(width, height);
    // 除数是 W_out - 1，不是 W_out。`out_size <= 1` 的守卫是载重的：没有它 `0 * inf` 是 NaN。
    let ratio = |in_size: usize, out_size: usize| -> f64 {
        if out_size <= 1 {
            return 0.0;
        }
        (in_size - 1) as f64 / (out_size - 1) as f64
    };
    let ratio_x = ratio(flow.width, width);
    let ratio_y = ratio(flow.height, height);

    for j in 0..height {
        let py = j as f64 * ratio_y;
        let y0 = py as usize;
        let y1 = (y0 + 1).min(flow.height - 1);
        let dy = py - y0 as f64;
        for i in 0..width {
            let px = i as f64 * ratio_x;
            let x0 = px as usize;
            // 夹取只为内存安全，数值上永远用不到：最后一个输出下标的 dx 为 0。
            let x1 = (x0 + 1).min(flow.width - 1);
            let dx = px - x0 as f64;
            for component in 0..2 {
                let v00 = f64::from(flow.at(x0, y0, component));
                let v10 = f64::from(flow.at(x1, y0, component));
                let v01 = f64::from(flow.at(x0, y1, component));
                let v11 = f64::from(flow.at(x1, y1, component));
                let top = v00 + (v10 - v00) * dx;
                let bottom = v01 + (v11 - v01) * dx;
                out.values[(j * width + i) * 2 + component] = (top + (bottom - top) * dy) as f32;
            }
        }
    }
    Ok(out)
}

/// 打包成模型输入：3 个平面，每个 960×96，按 R/G/B 顺序。
///
/// alpha 不超过 127 的像素留 0。取值刻意写成 `(byte / 255) * 255` 而不是直接用 byte：
/// UNORM8 纹理读取先做一次带舍入的除法。
///
/// # Errors
///
/// 输入不是 960×96 的 8 bit 四通道图像时返回 [`ErrorCode::InvalidArgument`]。
pub fn pack_model_input(input: &ImageSpan<'_>) -> Result<Vec<f32>> {
    const PLANE: usize = MODEL_WIDTH * MODEL_HEIGHT;
    input.validate()?;
    let descriptor = input.descriptor;
    if descriptor.width as usize != MODEL_WIDTH
        || descriptor.height as usize != MODEL_HEIGHT
        || descriptor.sample != SampleType::Unorm8
        || (descriptor.channels != ChannelOrder::Rgba && descriptor.channels != ChannelOrder::Bgra)
    {
        return Err(invalid("模型输入必须是 960x96 的 8 bit 四通道图像"));
    }

    let mut out = vec![0.0f32; PLANE * 3];
    for y in 0..MODEL_HEIGHT {
        for x in 0..MODEL_WIDTH {
            let p = input.pixel(x, y);
            if p[3] <= 127 {
                continue;
            }
            for logical in 0..3 {
                let physical = channel_index(descriptor.channels, logical);
                out[logical * PLANE + y * MODEL_WIDTH + x] =
                    (f32::from(p[physical]) / 255.0) * 255.0;
            }
        }
    }
    Ok(out)
}

/// 逐列的形变阈值。列上重叠不足 45 行时给 0。
///
/// # Errors
///
/// 输入尺寸或像素格式无效时返回 [`ErrorCode::InvalidArgument`]。
pub fn calculate_warp_thresholds(
    first: &ImageSpan<'_>,
    second: &ImageSpan<'_>,
) -> Result<Vec<f32>> {
    first.validate()?;
    second.validate()?;
    let a = first.descriptor;
    let b = second.descriptor;
    if a.width != b.width
        || a.height != b.height
        || a.sample != b.sample
        || a.channels != b.channels
        || a.sample != SampleType::Unorm8
        || (a.channels != ChannelOrder::Rgba && a.channels != ChannelOrder::Bgra)
        || a.width as usize > MAXIMUM_SIDE
        || a.height as usize > MAXIMUM_SIDE
    {
        return Err(invalid("形变阈值的输入图像尺寸或像素格式无效"));
    }

    let width = a.width as usize;
    let height = a.height as i32;
    let mut output = vec![0.0f32; width];
    let shared = SharedMut::new(&mut output);

    parallel_for_rows(width, |begin, end| {
        // SAFETY: 每次回调只写自己分到的列区间，区间互不重叠。
        let output = unsafe { shared.slice(begin, end) };
        for x in begin..end {
            // 自下而上找第二路的最后一个透明行，自上而下找第一路的第一个透明行；两者之间
            // 就是这一列的重叠区。
            let mut bottom = 0;
            let mut top = height - 1;
            for y in (0..height).rev() {
                if second.pixel(x, y as usize)[3] < 128 {
                    bottom = y + 1;
                    break;
                }
            }
            for y in 0..height {
                if first.pixel(x, y as usize)[3] < 128 {
                    top = (y - 1).max(0);
                    break;
                }
            }
            if top - bottom < MINIMUM_OVERLAP {
                output[x - begin] = 0.0;
                continue;
            }
            let margin = ((top - bottom) as f32 - MINIMUM_OVERLAP as f32) * 0.5;
            // 1e-6 的偏置出现在三处，位置不同、作用也不同：这里防止 size 恰好抵消，后面
            // 两处是给结果的下界。
            let size = height as f32 + 1.0e-6;
            let denominator = (-(top as f32 - margin)).mul_add(metal_fast_reciprocal(size), 1.0);
            let first_bound = margin.mul_add(metal_fast_reciprocal(denominator), 1.0e-6);
            let second_bound =
                (size * margin).mul_add(metal_fast_reciprocal(bottom as f32 + margin), 1.0e-6);
            output[x - begin] = first_bound.min(second_bound).min(height as f32);
        }
    });
    Ok(output)
}
