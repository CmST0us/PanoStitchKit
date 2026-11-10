// SPDX-License-Identifier: LicenseRef-Proprietary

//! 补偿统计量的前置：把重叠区裁出来、缩到 DSP 网格、再模糊一次。
//!
//! 缩放不是普通的双线性：采样在 UNORM8 的定点域里完成（256 级权重、加 2048 后右移
//! 12 位），结果先落到 binary16 再量化回字节。
//!
//! 输出同时给出缩放图与模糊图：后续分析要用**同一张**未校正的缩放图喂两个补偿器。

use pano_contracts::{ChannelOrder, Rect, SampleType};
use pano_core::half::{decode_binary16, encode_binary16};
use pano_core::{Error, ErrorCode, Result, domain};

use crate::gaussian_blur::{blur_gaussian15, quantize_ties_even};
use crate::image_view::{ImageBuffer, ImageSpan};
use crate::metal_compatible_math::metal_fast_reciprocal;
use crate::parallel_for::parallel_for_each_row_mut;

const MAXIMUM_SIDE: u32 = 16384;

fn invalid(message: &str) -> Error {
    Error::new(domain::PLATFORM, ErrorCode::InvalidArgument, message)
}

/// 裁剪缩放图与模糊图。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CompensationPreparedImages {
    /// 裁剪并缩放到 DSP 网格的图像。
    pub cropped: [ImageBuffer; 2],
    /// 对上面各做一次 σ=1.5 高斯的结果。
    pub statistics: [ImageBuffer; 2],
}

/// `top` / `roi_height` 是源图像上的垂直裁剪窗口；`width` / `height` 是 DSP 网格。水平方向
/// 不裁剪——重叠区在垂直方向定义。
///
/// # Errors
///
/// 输入非法、格式不一致或裁剪窗口越界返回 [`ErrorCode::InvalidArgument`]；格式不支持
/// 返回 [`ErrorCode::Unsupported`]；尺寸超限返回 [`ErrorCode::OutOfBounds`]。
pub fn prepare_compensation_images(
    first: &ImageSpan<'_>,
    second: &ImageSpan<'_>,
    top: u32,
    roi_height: u32,
    width: u32,
    height: u32,
) -> Result<CompensationPreparedImages> {
    first.validate()?;
    second.validate()?;
    let a = first.descriptor;
    let b = second.descriptor;
    if a.width != b.width
        || a.height != b.height
        || a.sample != b.sample
        || a.channels != b.channels
    {
        return Err(invalid("裁剪的两路图像尺寸或像素格式不一致"));
    }
    if a.sample != SampleType::Unorm8
        || !a.has_alpha
        || !b.has_alpha
        || (a.channels != ChannelOrder::Rgba && a.channels != ChannelOrder::Bgra)
    {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::Unsupported,
            "裁剪只实现了 8 bit 四通道带 alpha 的输入",
        ));
    }
    if a.width > MAXIMUM_SIDE
        || a.height > MAXIMUM_SIDE
        || width == 0
        || height == 0
        || width > MAXIMUM_SIDE
        || height > MAXIMUM_SIDE
    {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::OutOfBounds,
            "裁剪的源图或目标网格超出支持的尺寸",
        ));
    }
    if roi_height == 0 || top >= a.height || roi_height > a.height - top {
        return Err(invalid("垂直裁剪窗口落在源图像之外"));
    }

    // 三个倒数都走 Metal 的近似倒数：着色器里是除法，用精确除法会在采样位置上偏一个
    // ulp，进而在边界像素上选到相邻的一行。
    let inverse_width = metal_fast_reciprocal(width as f32);
    let inverse_height = metal_fast_reciprocal(height as f32);
    let inverse_source_height = metal_fast_reciprocal(a.height as f32);

    let mut target = a;
    target.width = width;
    target.height = height;
    target.valid_region = Rect::default();

    let inputs = [first, second];
    let mut cropped: [ImageBuffer; 2] = Default::default();
    let mut statistics: [ImageBuffer; 2] = Default::default();
    for eye in 0..2 {
        let mut out = ImageBuffer::allocate(target)?;
        let input = inputs[eye];
        let source_width = input.descriptor.width as i32;
        let source_height = input.descriptor.height as i32;
        let stride = out.row_stride;

        parallel_for_each_row_mut(&mut out.pixels, stride, height as usize, |y, row| {
            // 先在归一化坐标里把 ROI 映回整幅源图，再转成像素中心。
            let v = (roi_height as f32 * (y as f32 + 0.5)).mul_add(inverse_height, top as f32)
                * inverse_source_height;
            let py = v * source_height as f32 - 0.5;
            let y0 = py.floor() as i32;
            let fy = ((py - y0 as f32) * 256.0 + 0.5).floor() as u32;
            let row0 = input.row(y0.clamp(0, source_height - 1) as usize);
            let row1 = input.row((y0 + 1).clamp(0, source_height - 1) as usize);

            for x in 0..width as usize {
                let u = (x as f32 + 0.5) * inverse_width;
                let px = u * source_width as f32 - 0.5;
                let x0 = px.floor() as i32;
                let fx = ((px - x0 as f32) * 256.0 + 0.5).floor() as u32;
                let col0 = x0.clamp(0, source_width - 1) as usize * 4;
                let col1 = (x0 + 1).clamp(0, source_width - 1) as usize * 4;

                for channel in 0..4 {
                    // 双线性在定点域完成：两次水平混合再一次垂直混合，全程整数，最后一次性
                    // 归一化。
                    let sum = (u32::from(row0[col0 + channel]) * (256 - fx)
                        + u32::from(row0[col1 + channel]) * fx)
                        * (256 - fy)
                        + (u32::from(row1[col0 + channel]) * (256 - fx)
                            + u32::from(row1[col1 + channel]) * fx)
                            * fy;
                    let sampled =
                        decode_binary16(encode_binary16(((sum + 2048) >> 12) as f32 / 4080.0));
                    row[x * 4 + channel] = quantize_ties_even(sampled);
                }
            }
        });

        statistics[eye] = blur_gaussian15(&out.span())?;
        cropped[eye] = out;
    }
    Ok(CompensationPreparedImages {
        cropped,
        statistics,
    })
}
