// SPDX-License-Identifier: LicenseRef-Proprietary

//! σ=1.5 高斯模糊的 CPU 基线，逐位对齐 MPS 的实现。
//!
//! 这不是"一个高斯模糊"，是**那一个**：MPS 用四抽头的线性采样近似十一抽头的核，抽头
//! 位置带小数偏移，中间结果落在 `RGBA16Float` 上并按截断写回。任何一处换成教科书写法都会
//! 让结果偏一到两个量化级——而这张模糊图是补偿统计量的输入。
//!
//! 竖直方向先于水平方向。中间缓冲上下各多一行 halo，因为水平抽头会读到相邻行的采样。

use pano_contracts::{ChannelOrder, SampleType};
use pano_core::half::{decode_binary16, encode_binary16};
use pano_core::{Error, ErrorCode, Result, domain};

use crate::image_view::{ImageBuffer, ImageSpan};
use crate::metal_compatible_math::sample_metal_bilinear;
use crate::parallel_for::parallel_for_each_row_mut;

const MAXIMUM_SIDE: u32 = 16384;

/// 十一抽头核的权重，是从 MPS 的实际输出反推出来的位型（C++ 里写成十六进制浮点字面量）。
const WEIGHTS: [f32; 6] = [
    f32::from_bits(0x3e85_b418),
    f32::from_bits(0x3e57_de27),
    f32::from_bits(0x3de3_18e2),
    f32::from_bits(0x3d1b_a315),
    f32::from_bits(0x3c0b_106f),
    f32::from_bits(0x3aa3_c24f),
];

/// 相邻两个抽头合成一次线性采样：位置按权重加权，权重相加。
const OFFSETS: [f32; 4] = [
    0.0,
    1.0 + WEIGHTS[2] / (WEIGHTS[1] + WEIGHTS[2]),
    3.0 + WEIGHTS[4] / (WEIGHTS[3] + WEIGHTS[4]),
    5.0,
];
const FACTORS: [f32; 4] = [
    WEIGHTS[0],
    WEIGHTS[1] + WEIGHTS[2],
    WEIGHTS[3] + WEIGHTS[4],
    WEIGHTS[5],
];

/// 对称抽头成对相加后再乘系数。累加显式写成 fma。
fn accumulate_taps(sample: impl Fn(f32) -> f32) -> f32 {
    let mut sum = sample(OFFSETS[0]) * FACTORS[0];
    for index in 1..4 {
        let pair = sample(OFFSETS[index]) + sample(-OFFSETS[index]);
        sum = pair.mul_add(FACTORS[index], sum);
    }
    sum
}

/// 用精确的 `f64` 缩放保留 float32 结果落在字节中点的哪一侧；中点平局显式取偶。
pub(crate) fn quantize_ties_even(value: f32) -> u8 {
    let scaled = f64::from(value) * 255.0;
    let mut base = scaled.floor();
    let fraction = scaled - base;
    if fraction > 0.5 || (fraction == 0.5 && base % 2.0 != 0.0) {
        base += 1.0;
    }
    base.clamp(0.0, 255.0) as u8
}

/// σ=1.5 高斯模糊。输入必须带 alpha；四个通道都被模糊，alpha 不作特殊处理——MPS 也不。
///
/// # Errors
///
/// 输入非法时透传；不是 8 bit 四通道带 alpha 返回 [`ErrorCode::Unsupported`]；超出最大
/// 边长返回 [`ErrorCode::OutOfBounds`]。
#[expect(
    clippy::manual_midpoint,
    reason = "求值次序与 C++ 逐字一致，`midpoint` 的实现会换一种舍入路径"
)]
pub fn blur_gaussian15(input: &ImageSpan<'_>) -> Result<ImageBuffer> {
    input.validate()?;
    let descriptor = input.descriptor;
    if descriptor.sample != SampleType::Unorm8
        || !descriptor.has_alpha
        || (descriptor.channels != ChannelOrder::Rgba && descriptor.channels != ChannelOrder::Bgra)
    {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::Unsupported,
            "σ=1.5 高斯只实现了 8 bit 四通道带 alpha 的输入",
        ));
    }
    if descriptor.width > MAXIMUM_SIDE || descriptor.height > MAXIMUM_SIDE {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::OutOfBounds,
            "输入图像超出支持的最大边长",
        ));
    }

    let width = descriptor.width as i32;
    let height = descriptor.height as i32;
    let row_len = width as usize * 4;
    let mut intermediate = vec![0.0f32; row_len * (height as usize + 2)];

    parallel_for_each_row_mut(&mut intermediate, row_len, height as usize + 2, |y, out| {
        for x in 0..width {
            for channel in 0..4 {
                let sample = |offset: f32| {
                    let at = (y as i32 - 1) as f32 + offset;
                    let low = at.floor() as i32;
                    let fraction = ((at - low as f32) * 256.0 + 0.5).floor() as u32;
                    let a = u32::from(
                        input.row(low.clamp(0, height - 1) as usize)[(x * 4 + channel) as usize],
                    );
                    let b = u32::from(
                        input.row((low + 1).clamp(0, height - 1) as usize)
                            [(x * 4 + channel) as usize],
                    );
                    // UNORM8 过滤在字节单位上舍入到 4 位小数。
                    ((a * (256 - fraction) + b * fraction + 8) >> 4) as f32 / 4080.0
                };
                let value = accumulate_taps(sample);
                let mut bits = encode_binary16(value);
                // 写入 RGBA16Float 纹理向零截断，不是就近舍入。
                if decode_binary16(bits) > value {
                    bits = bits.wrapping_sub(1);
                }
                out[(x * 4 + channel) as usize] = decode_binary16(bits);
            }
        }
    });

    let mut output = ImageBuffer::allocate(descriptor)?;
    let stride = output.row_stride;
    let intermediate = &intermediate;
    parallel_for_each_row_mut(&mut output.pixels, stride, height as usize, |y, out| {
        let row = (y + 1) * width as usize;
        for x in 0..width {
            for channel in 0..4usize {
                let sample = |offset: f32| {
                    let at = x as f32 + offset;
                    let low = at.floor() as i32;
                    let fraction = ((at - low as f32) * 256.0 + 0.5).floor() as u32;
                    let a = intermediate[(row + low.clamp(0, width - 1) as usize) * 4 + channel];
                    let b =
                        intermediate[(row + (low + 1).clamp(0, width - 1) as usize) * 4 + channel];
                    let value = sample_metal_bilinear([a, b, a, b], fraction, 0).unwrap_or(0.0);
                    // 归一化的正 half 输入在这里只会得到有限正常数；采样返回 half 精度，
                    // 中点平局远离零。
                    let mut bits = encode_binary16(value);
                    let rounded = decode_binary16(bits);
                    if rounded < value
                        && value == (rounded + decode_binary16(bits.wrapping_add(1))) * 0.5
                    {
                        bits = bits.wrapping_add(1);
                    }
                    decode_binary16(bits)
                };
                out[x as usize * 4 + channel] = quantize_ties_even(accumulate_taps(sample));
            }
        }
    });
    Ok(output)
}
