// SPDX-License-Identifier: LicenseRef-Proprietary

//! `RGBA16Float` → NV12（BT.709、video range、8 bit）。
//!
//! RK3588 的硬件 HEVC 编码器**只出 8 bit**，所以那条产品路径上的成片是 HEVC Main 8 bit。
//! **输出格式是平台事实，不是配方的选择。**
//!
//! ## 数值契约逐字取自旧实现
//!
//! 1. half → float 走一张 65536 项的查表，NaN 记 0，其余 clamp 到 [0,1]；
//! 2. 亮度系数是 **0.2126 / 0.7152 / 0.0722**（与 P010 那条路上的参数块不同——两处取值
//!    不同是旧实现的事实，不是笔误）；
//! 3. `Y = 16 + 219*l`，clamp 到 [16,235]；
//! 4. 色度：`cb = (b-l)/1.8556`、`cr = (r-l)/1.5748`，在每个 2×2 块内**求和**（不除以 4），
//!    再 `128 + 56*sum`，clamp 到 [16,240]——56 = 224/4，平均折进了系数里；
//! 5. 量化是 `floor(x + 0.5)` 的正数 half-up，然后 clamp。

use std::sync::OnceLock;

use pano_core::half::decode_binary16;
use pano_core::{Error, ErrorCode, Status, domain};

use crate::p010_bt709::ConstRgba16FloatImage;
use crate::parallel_for::{SharedMut, parallel_for_rows};

fn invalid(message: &str) -> Error {
    Error::new(domain::PLATFORM, ErrorCode::InvalidArgument, message)
}

/// half 位型 → [0,1] 的查表。NaN 记 0。查表本身是契约的一部分。
fn sample_table() -> &'static [f32] {
    static TABLE: OnceLock<Vec<f32>> = OnceLock::new();
    TABLE.get_or_init(|| {
        (0..=u16::MAX)
            .map(|index| {
                let value = decode_binary16(index);
                if value.is_nan() {
                    0.0
                } else {
                    value.clamp(0.0, 1.0)
                }
            })
            .collect()
    })
}

/// 正数的 half-up 量化再 clamp，逐字取自旧实现的 `code()`。
fn code(value: f32, low: i32, high: i32) -> u8 {
    ((value + 0.5).floor() as i32).clamp(low, high) as u8
}

/// NV12 的两个平面。亮度 W×H，色度 (W/2)×(H/2) 个交错的 (Cb,Cr) 对，也就是每行 W 字节。
/// 行跨度可以带 padding。
#[derive(Debug, Default)]
pub struct Nv12Image<'a> {
    /// 亮度平面。
    pub luma: &'a mut [u8],
    /// 色度平面。
    pub chroma: &'a mut [u8],
    /// 宽。
    pub width: u32,
    /// 高。
    pub height: u32,
    /// 亮度行跨度。
    pub luma_row_stride: usize,
    /// 色度行跨度。
    pub chroma_row_stride: usize,
}

impl Nv12Image<'_> {
    /// 校验尺寸与范围。
    ///
    /// # Errors
    ///
    /// 尺寸为空或为奇数、行跨度不足、平面字节数不够时返回 [`ErrorCode::InvalidArgument`]。
    pub fn validate(&self) -> Status {
        if self.width == 0 || self.height == 0 {
            return Err(invalid("NV12 图像的尺寸为空"));
        }
        if self.width % 2 != 0 || self.height % 2 != 0 {
            return Err(invalid("NV12 的宽高必须是偶数（4:2:0）"));
        }
        let width = self.width as usize;
        if self.luma_row_stride < width || self.chroma_row_stride < width {
            return Err(invalid("NV12 的行跨度小于一行的字节数"));
        }
        let luma_needed = self
            .luma_row_stride
            .checked_mul(self.height as usize - 1)
            .and_then(|value| value.checked_add(width));
        let chroma_needed = self
            .chroma_row_stride
            .checked_mul(self.height as usize / 2 - 1)
            .and_then(|value| value.checked_add(width));
        match (luma_needed, chroma_needed) {
            (Some(luma), Some(chroma))
                if self.luma.len() >= luma && self.chroma.len() >= chroma =>
            {
                Ok(())
            }
            _ => Err(invalid("NV12 的平面字节数不够一整帧")),
        }
    }
}

/// 宽高必须是偶数（4:2:0 的 2×2 块）。
///
/// # Errors
///
/// 视图非法或尺寸不一致时返回错误。
pub fn convert_rgba16_float_to_nv12(
    input: &ConstRgba16FloatImage<'_>,
    output: &mut Nv12Image<'_>,
) -> Status {
    convert_rgba16_float_to_nv12_with_color(input, output, pano_contracts::ColorSpec::default())
}

/// Quantize to NV12 with the specified matrix and range.
pub fn convert_rgba16_float_to_nv12_with_color(
    input: &ConstRgba16FloatImage<'_>,
    output: &mut Nv12Image<'_>,
    color: pano_contracts::ColorSpec,
) -> Status {
    input.validate()?;
    output.validate()?;
    if input.width != output.width || input.height != output.height {
        return Err(invalid("NV12 转换的输入与输出尺寸不一致"));
    }
    if input.width % 2 != 0 || input.height % 2 != 0 {
        return Err(invalid("NV12 转换的宽高必须是偶数（4:2:0）"));
    }
    if input.row_stride_bytes % size_of::<u16>() != 0 {
        return Err(invalid("RGBA16Float 的行跨度未按 16 位对齐"));
    }

    let table = sample_table();
    let input_stride_words = input.row_stride_bytes / size_of::<u16>();
    let width = output.width as usize;
    let luma_stride = output.luma_row_stride;
    let chroma_stride = output.chroma_row_stride;
    let luma = SharedMut::new(&mut *output.luma);
    let chroma = SharedMut::new(&mut *output.chroma);
    let matrix = pano_contracts::ycbcr_parameters(color, 8);
    let [y_min, y_max, c_min, c_max] = matrix.code_limits.map(|x| x as i32);
    let [y_offset, y_scale, c_offset, c_scale] = matrix.encode_code;
    let cb_scale = matrix.ycbcr_to_b[1].recip();
    let cr_scale = matrix.ycbcr_to_r[2].recip();
    let [kr, kg, kb, _] = matrix.rgb_to_y;
    // 逐 2×2 块。行并行按**块行**切，否则两条线程会写同一个色度对。
    parallel_for_rows(output.height as usize / 2, |begin, end| {
        for block in begin..end {
            let y = block * 2;
            // SAFETY: 块行 `block` 独占亮度第 2·block、2·block+1 行与色度第 block 行，
            // 块行区间互不重叠。
            let luma_rows = unsafe { luma.slice(y * luma_stride, (y + 1) * luma_stride + width) };
            // SAFETY: 同上。
            let pairs =
                unsafe { chroma.slice(block * chroma_stride, block * chroma_stride + width) };
            for x in (0..width).step_by(2) {
                let mut cb = 0.0f32;
                let mut cr = 0.0f32;
                for dy in 0..2 {
                    for dx in 0..2 {
                        let pixel = &input.data[(y + dy) * input_stride_words + (x + dx) * 4..];
                        let red = table[pixel[0] as usize];
                        let green = table[pixel[1] as usize];
                        let blue = table[pixel[2] as usize];
                        let luma_value = kr * red + kg * green + kb * blue;
                        luma_rows[dy * luma_stride + x + dx] =
                            code(y_offset + y_scale * luma_value, y_min, y_max);
                        cb += (blue - luma_value) * cb_scale;
                        cr += (red - luma_value) * cr_scale;
                    }
                }
                pairs[x] = code(c_offset + (c_scale * 0.25) * cb, c_min, c_max);
                pairs[x + 1] = code(c_offset + (c_scale * 0.25) * cr, c_min, c_max);
            }
        }
    });
    Ok(())
}
