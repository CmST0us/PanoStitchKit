// SPDX-License-Identifier: LicenseRef-Proprietary

//! `HighPrecision` 配方的张量打包与解包。
//!
//! 数值契约（与 C++ `tensor.cpp` 逐位一致）：
//! 1. 缩放系数先从 `f64` 窄化为 `f32`（`(2.0 / 255.0) as f32` 或 `(1.0 / 255.0) as f32`）。
//! 2. 像素数 `>= 8` 且打包 RGB 时走 `mul_add(value, scale, -1.0)`（对应 `std::fma`）；
//!    像素数 `< 8` 或打包 alpha 遮罩时走分开的乘加（不做中间 FMA 收缩）。
//! 3. 解包按 `value = (v * 127.5) + 127.5` 截断并饱和到 `u32`，再取低 8 位字节（对应
//!    `AArch64` `FCVTZU` + 双级 `XTN`），像素总数必须是 8 的倍数。

use core::hint::black_box;
use core::mem::size_of;

use pano_contracts::{ChannelOrder, ImageDescriptor, Rect, SampleType};
use pano_core::{Error, ErrorCode, Result, domain};
use pano_provider_host::{ImageBuffer, ImageSpan, SharedMut, channel_index, parallel_for_rows};

fn is_four_channel8(descriptor: &ImageDescriptor) -> bool {
    descriptor.sample == SampleType::Unorm8
        && descriptor.bits_per_sample == 8
        && matches!(descriptor.channels, ChannelOrder::Bgra | ChannelOrder::Rgba)
}

/// 将四通道 8-bit 图像打包成 planar `[1, 3, H, W]` 张量。
///
/// `alpha_mask` 为 `true` 时三个平面均为归一到 `[0, 1]` 的 alpha 通道；
/// 为 `false` 时为归一到 `[-1, 1]` 的 RGB 通道。
///
/// # Errors
///
/// - 图像视图无效时透传校验错误；
/// - 图像不是 8-bit BGRA/RGBA 时返回 [`ErrorCode::Unsupported`]；
/// - 尺寸乘法溢出时返回 [`ErrorCode::OutOfBounds`]。
pub fn pack_tensor(image: &ImageSpan<'_>, alpha_mask: bool) -> Result<Vec<f32>> {
    let _profile = pano_core::profile::ProfileScope::new("hp.pack_tensor");
    image.validate()?;
    if !is_four_channel8(&image.descriptor) {
        return Err(Error::new(
            domain::CORE,
            ErrorCode::Unsupported,
            "HighPrecision 的张量打包只接 BGRA8 或 RGBA8",
        ));
    }
    let width = image.descriptor.width as usize;
    let height = image.descriptor.height as usize;
    if width > usize::MAX / height / 3 / size_of::<f32>() {
        return Err(Error::new(
            domain::CORE,
            ErrorCode::OutOfBounds,
            "HighPrecision 的张量尺寸溢出",
        ));
    }
    let plane = width * height;
    let mut output = vec![0.0f32; plane * 3];

    let scale = if alpha_mask {
        (1.0f64 / 255.0f64) as f32
    } else {
        (2.0f64 / 255.0f64) as f32
    };
    // 行并行：每行只写三个平面的第 y 行，区间互不重叠，结果与串行逐位相同。
    let shared = SharedMut::new(&mut output);
    parallel_for_rows(height, |begin, end| {
        for y in begin..end {
            let row = image.row(y);
            for c in 0..3 {
                let component = if alpha_mask {
                    3
                } else {
                    channel_index(image.descriptor.channels, c)
                };
                // SAFETY: 行区间互不重叠；第 c 个平面的第 y 行只在这里取一次。
                let out_row =
                    unsafe { shared.slice(c * plane + y * width, c * plane + (y + 1) * width) };
                for x in 0..width {
                    let value = f32::from(row[x * 4 + component]);
                    out_row[x] = if !alpha_mask && plane >= 8 {
                        value.mul_add(scale, -1.0f32)
                    } else {
                        let scaled = black_box(value * scale);
                        if alpha_mask { scaled } else { scaled - 1.0f32 }
                    };
                }
            }
        }
    });
    Ok(output)
}

/// 从 planar `[1, 3, H, W]` RGB 张量解包回不透明的 BGRA8/RGBA8 图像。
///
/// 像素总数（`width * height`）必须是 8 的倍数。
///
/// # Errors
///
/// - `order` 不是 BGRA/RGBA，或 `width * height` 不是 8 的倍数时返回 [`ErrorCode::Unsupported`]；
/// - `width` / `height` 为 0 或 `tensor.len() != width * height * 3` 时返回 [`ErrorCode::InvalidArgument`]；
/// - 尺寸溢出时返回 [`ErrorCode::OutOfBounds`]。
pub fn unpack_tensor(
    tensor: &[f32],
    width: usize,
    height: usize,
    order: ChannelOrder,
) -> Result<ImageBuffer> {
    let _profile = pano_core::profile::ProfileScope::new("hp.unpack_tensor");
    if order != ChannelOrder::Bgra && order != ChannelOrder::Rgba {
        return Err(Error::new(
            domain::CORE,
            ErrorCode::Unsupported,
            "HighPrecision 的输出只支持 BGRA8 或 RGBA8",
        ));
    }
    if width == 0 || height == 0 {
        return Err(Error::new(
            domain::CORE,
            ErrorCode::InvalidArgument,
            "HighPrecision 的输出尺寸不能为零",
        ));
    }
    if width > usize::MAX / height / 3 / size_of::<f32>() {
        return Err(Error::new(
            domain::CORE,
            ErrorCode::OutOfBounds,
            "HighPrecision 的输出张量尺寸溢出",
        ));
    }
    let plane = width * height;
    if plane % 8 != 0 {
        return Err(Error::new(
            domain::CORE,
            ErrorCode::Unsupported,
            "HighPrecision 的原生输出要求像素数是 8 的倍数",
        ));
    }
    if tensor.len() != plane * 3 {
        return Err(Error::new(
            domain::CORE,
            ErrorCode::InvalidArgument,
            "HighPrecision 的输出张量形状不符",
        ));
    }

    let descriptor = ImageDescriptor {
        width: width as u32,
        height: height as u32,
        sample: SampleType::Unorm8,
        channels: order,
        bits_per_sample: 8,
        has_alpha: true,
        valid_region: Rect {
            x: 0,
            y: 0,
            width: width as u32,
            height: height as u32,
        },
        ..ImageDescriptor::default()
    };
    let mut image = ImageBuffer::allocate(descriptor)?;

    let r_idx = channel_index(order, 0);
    let g_idx = channel_index(order, 1);
    let b_idx = channel_index(order, 2);
    let ch_map = [r_idx, g_idx, b_idx];

    // 行并行：每行只写自己的输出行，逐位不变。
    let row_len = image.row_stride;
    let shared = SharedMut::new(&mut image.pixels);
    parallel_for_rows(height, |begin, end| {
        for y in begin..end {
            // SAFETY: 行区间互不重叠；第 y 行只在这里取一次。
            let row = unsafe { shared.slice(y * row_len, (y + 1) * row_len) };
            for x in 0..width {
                let index = y * width + x;
                for (c, &dst_c) in ch_map.iter().enumerate() {
                    let product = black_box(tensor[c * plane + index] * 127.5f32);
                    let value = product + 127.5f32;
                    let integer = if value <= 0.0f32 || value.is_nan() {
                        0u32
                    } else if value >= 4_294_967_296.0f32 {
                        u32::MAX
                    } else {
                        value as u32
                    };
                    row[x * 4 + dst_c] = integer as u8;
                }
                row[x * 4 + 3] = 255;
            }
        }
    });
    Ok(image)
}
