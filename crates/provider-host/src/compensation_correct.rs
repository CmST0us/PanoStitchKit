// SPDX-License-Identifier: LicenseRef-Proprietary

//! 逐路光度补偿的 CPU 基线。
//!
//! 它和 `blend_compensated_seam` 不是同一个核，尽管色彩链看着一样：这里不做接缝混合，
//! 两路各自独立输出；而且三处关键算术**确实不同**——
//!
//! - 边缘作用高度：这里是 `h*0.5 + float(unsigned(w*0.019))`，先把水平项截成整数再相加；
//!   混合核用的是 `fma(w, 0.019, h*0.5)`。
//! - 第二路的边缘权重：这里按 u32 的回绕差值计算，行落在作用区之外时得到一个巨大的
//!   正数，clamp 之后是 0；混合核显式判负。
//! - alpha 抑制阈值：这里是 0.990234375（253.5/256），且**两种采样策略都抑制**；混合核
//!   是 0.99，且只有 device 1 抑制。
//!
//! 把它们"统一"会让其中一条路径与对应的着色器分叉。
//!
//! device 在这条路径上不改变结果，但仍然保留并校验：对应的 fragment shader 写的是
//! `ca.a < 0.990234375f && (device_type == 1 || device_type == 2)`，而调用方只接受 1 和 2。

use pano_contracts::{ChannelOrder, SampleType};
use pano_core::{Error, ErrorCode, Result, domain};

use crate::image_view::{ImageBuffer, ImageSpan, channel_index};
use crate::metal_compatible_math::metal_fast_reciprocal;
use crate::parallel_for::parallel_for_each_row_mut;
use crate::photometric::{
    AiCompensation, CompensationDevice, rgb_to_ycrcb, validate_compensation, ycrcb_to_rgb,
};
use crate::pixel_quantize::{NormalizedByte, quantize_unit};

const MAXIMUM_SIDE: u32 = 16384;
/// 253.5/256。alpha 实际按 byte/255 归一化，所以 252 被拒绝、253 被保留。
#[expect(clippy::excessive_precision, reason = "阈值与着色器源码逐字一致")]
const OPAQUE_THRESHOLD: f32 = 0.990_234_375;

fn invalid(message: &str) -> Error {
    Error::new(domain::PLATFORM, ErrorCode::InvalidArgument, message)
}

/// 对两路各自施加补偿，不混合。输入必须同尺寸、同格式、带 alpha。
///
/// alpha 低于抑制阈值的样本整像素跳过：输出保持初始的全零，包括 alpha。
///
/// # Errors
///
/// 输入非法或参数不一致返回 [`ErrorCode::InvalidArgument`]；格式不支持返回
/// [`ErrorCode::Unsupported`]；尺寸超限返回 [`ErrorCode::OutOfBounds`]。
pub fn correct_compensation(
    first: &ImageSpan<'_>,
    second: &ImageSpan<'_>,
    compensation: &AiCompensation,
    device: CompensationDevice,
) -> Result<[ImageBuffer; 2]> {
    first.validate()?;
    second.validate()?;
    let a = first.descriptor;
    let b = second.descriptor;
    if a.width != b.width || a.height != b.height {
        return Err(invalid("补偿的两路图像尺寸不一致"));
    }
    if a.sample != b.sample || a.channels != b.channels {
        return Err(invalid("补偿的两路图像像素格式不一致"));
    }
    if a.sample != SampleType::Unorm8
        || !a.has_alpha
        || !b.has_alpha
        || (a.channels != ChannelOrder::Rgba && a.channels != ChannelOrder::Bgra)
    {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::Unsupported,
            "补偿只实现了 8 bit 四通道带 alpha 的输入",
        ));
    }
    if a.width > MAXIMUM_SIDE || a.height > MAXIMUM_SIDE {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::OutOfBounds,
            "补偿的图像超出支持的最大边长",
        ));
    }
    // 枚举在 Rust 里只有两个取值，C++ 的取值校验在这里由类型保证。
    let _ = device;

    let width = a.width as usize;
    let height = a.height as usize;

    // 水平项先截成整数再与 h*0.5 相加。这个截断是着色器的写法，不是笔误。
    let mut effective = height as u32;
    if width as f32 * 0.038 < height as f32 {
        effective = (height as f32 * 0.5 + ((width as f32 * 0.019) as u32) as f32) as u32;
    }
    if effective == 0 {
        return Err(invalid("补偿的边缘作用高度为零"));
    }
    validate_compensation(compensation, width, height)?;

    let inverse_effective = metal_fast_reciprocal(effective as f32);
    let red_channel = channel_index(a.channels, 0);
    let blue_channel = channel_index(a.channels, 2);
    let normalized = NormalizedByte::new();
    let saturate = |value: f32| value.clamp(0.0, 1.0);

    let inputs = [first, second];
    let mut out: [ImageBuffer; 2] = [ImageBuffer::allocate(a)?, ImageBuffer::allocate(a)?];
    for (eye, image) in out.iter_mut().enumerate() {
        let input = inputs[eye];
        let stride = image.row_stride;
        let factors = &compensation.horizontal_factors[eye];
        let gains = &compensation.edge_gains[eye];
        let alphas = &compensation.vertical_alpha[eye];
        parallel_for_each_row_mut(&mut image.pixels, stride, height, |y, row| {
            // 第二路按 u32 回绕作差，与着色器一致：行落在作用区之外时差值是一个巨大的
            // 正数，转 float 再 clamp 得到 0。
            let weight = if eye != 0 {
                saturate(
                    (-(effective.wrapping_sub(height as u32).wrapping_add(y as u32) as f32))
                        .mul_add(inverse_effective, 1.0),
                )
            } else {
                saturate(y as f32 * inverse_effective)
            };
            let vertical_alpha = alphas[y];

            for x in 0..width {
                let src = input.pixel(x, y);
                let alpha = normalized.values[src[3] as usize];
                // 半透明样本整像素跳过，输出留全零——包括 alpha。
                if alpha < OPAQUE_THRESHOLD {
                    continue;
                }
                let mut color = rgb_to_ycrcb(
                    normalized.values[src[red_channel] as usize],
                    normalized.values[src[1] as usize],
                    normalized.values[src[blue_channel] as usize],
                );
                for k in 0..3 {
                    let adjusted =
                        ((factors[x * 4 + k] * 100.0) * color[k]).clamp(0.0, 100.0) * 0.01;
                    // Metal 的 mix 降解成两次 fma。
                    let mixed = adjusted.mul_add(
                        vertical_alpha,
                        (-color[k]).mul_add(vertical_alpha, color[k]),
                    );
                    color[k] = saturate(weight.mul_add(gains[x * 3 + k], mixed));
                }
                let [red, green, blue] = ycrcb_to_rgb(color);
                let dst = &mut row[x * 4..x * 4 + 4];
                dst[red_channel] = quantize_unit(red);
                dst[1] = quantize_unit(green);
                dst[blue_channel] = quantize_unit(blue);
                dst[3] = quantize_unit(alpha);
            }
        });
    }
    Ok(out)
}
