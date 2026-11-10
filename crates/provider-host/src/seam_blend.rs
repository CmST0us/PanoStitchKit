// SPDX-License-Identifier: LicenseRef-Proprietary

//! 接缝过渡带混合的 CPU 基线。
//!
//! 这是 GPU 着色器的对照实现，不是"另一种算法"：Metal 与 GLES 路径各自有同名着色器，
//! 三条路径必须给出同一张成片。因此运算顺序、常量位型和最终量化规则都是契约。C++ 源文件
//! 关闭了浮点收缩，这里逐位一致。
//!
//! 混合本身逐列独立：每一列先从遮罩边界和接缝行解出一条过渡带 [top, bottom]，带上方全取
//! 第一路、下方全取第二路、带内线性过渡。

use pano_contracts::{ChannelOrder, SampleType};
use pano_core::{Error, ErrorCode, Result, Status, domain};

use crate::image_view::{ImageBuffer, ImageSpan, channel_index};
use crate::metal_compatible_math::metal_fast_reciprocal;
use crate::parallel_for::{SharedMut, parallel_for_each_row_mut, parallel_for_rows};
use crate::photometric::{
    AiCompensation, CompensationDevice, rgb_to_ycrcb, validate_compensation, ycrcb_to_rgb,
};
use crate::pixel_quantize::{NormalizedByte, quantize_unit};

/// 输入宽高的上限。
const MAXIMUM_SIDE: u32 = 16384;

fn invalid(message: &str) -> Error {
    Error::new(domain::PLATFORM, ErrorCode::InvalidArgument, message)
}

/// 每一列的遮罩有效行范围。两个数组都按列索引，长度等于图像宽度。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WarpedMaskBoundaries {
    /// 第一路最后一个有效行；取值范围 [0, height-1]。
    pub first_image_last_valid_row: Vec<i32>,
    /// 第二路第一个有效行；取值范围 [0, height]，等于 height 表示整列无效。
    pub second_image_first_valid_row: Vec<i32>,
}

/// 过渡带的几何。常量来自 studio1211 的着色器，逐字保留。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SeamBlendProfile {
    /// 过渡带从 `seam + seam_offset` 处向上展开 `ramp_rows` 行。
    pub seam_offset: i32,
    /// 过渡带行数。
    pub ramp_rows: f32,
    /// 过渡带两端各自留出的余量，按遮罩有效跨度的比例计算。
    pub margin_fraction: f32,
}

impl Default for SeamBlendProfile {
    fn default() -> Self {
        studio1211_seam_blend()
    }
}

/// 纯混合的默认配置。
#[must_use]
pub const fn studio1211_seam_blend() -> SeamBlendProfile {
    SeamBlendProfile {
        seam_offset: 55,
        ramp_rows: 110.0,
        margin_fraction: 0.05,
    }
}

/// 补偿混合的默认配置。余量比例比 0.05 大 3 个 ulp：这是两个着色器各自烘焙的常量。
#[must_use]
pub const fn studio1211_compensated_seam_blend() -> SeamBlendProfile {
    SeamBlendProfile {
        seam_offset: 55,
        ramp_rows: 110.0,
        // 0.050000011920928955 的 f32 位型。
        margin_fraction: f32::from_bits(0x3d4c_ccd0),
    }
}

/// 两路必须同尺寸、同格式、且带 alpha：alpha 承载遮罩。
fn validate_pair(
    first: &ImageSpan<'_>,
    second: &ImageSpan<'_>,
    boundaries: &WarpedMaskBoundaries,
    seam: &[i32],
) -> Status {
    first.validate()?;
    second.validate()?;
    let a = first.descriptor;
    let b = second.descriptor;
    if a.width != b.width || a.height != b.height {
        return Err(invalid("接缝混合的两路图像尺寸不一致"));
    }
    if a.sample != b.sample || a.channels != b.channels {
        return Err(invalid("接缝混合的两路图像像素格式不一致"));
    }
    if a.sample != SampleType::Unorm8
        || !a.has_alpha
        || !b.has_alpha
        || (a.channels != ChannelOrder::Rgba && a.channels != ChannelOrder::Bgra)
    {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::Unsupported,
            "接缝混合只实现了 8 bit 四通道带 alpha 的输入",
        ));
    }
    if a.width > MAXIMUM_SIDE || a.height > MAXIMUM_SIDE {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::OutOfBounds,
            "接缝混合的图像超出支持的最大边长",
        ));
    }
    let width = a.width as usize;
    if boundaries.first_image_last_valid_row.len() != width
        || boundaries.second_image_first_valid_row.len() != width
        || seam.len() != width
    {
        return Err(invalid("遮罩边界或接缝的长度与图像宽度不一致"));
    }
    // 第二路的首个有效行可以等于 height，表示整列都没有有效样本。
    let height = a.height as i32;
    let columns: [(&[i32], i32); 3] = [
        (&boundaries.first_image_last_valid_row, height - 1),
        (&boundaries.second_image_first_valid_row, height),
        (seam, height - 1),
    ];
    for (rows, limit) in columns {
        if rows.iter().any(|&row| row < 0 || row > limit) {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::OutOfBounds,
                "遮罩边界或接缝的行号落在图像之外",
            ));
        }
    }
    Ok(())
}

/// 一列的过渡带。`inverse` 用 Metal 的近似倒数，不是 `1/(bottom-top)`。
#[derive(Clone, Copy, Default)]
struct ColumnRamp {
    top: i32,
    bottom: i32,
    inverse: f32,
}

impl ColumnRamp {
    fn weight(&self, row: i32) -> f32 {
        if row < self.top {
            1.0
        } else if row > self.bottom {
            0.0
        } else {
            (-((row - self.top) as f32)).mul_add(self.inverse, 1.0)
        }
    }
}

fn solve_column_ramp(
    first_last_valid: i32,
    second_first_valid: i32,
    seam_row: i32,
    height: i32,
    profile: SeamBlendProfile,
) -> ColumnRamp {
    let margin = (first_last_valid - second_first_valid) as f32 * profile.margin_fraction;
    let low = second_first_valid as f32 + margin;
    let high = first_last_valid as f32 - margin;
    let start = (((seam_row + profile.seam_offset) as f32).min(high) - profile.ramp_rows).max(low);
    let top = (start as i32).clamp(0, height - 1);
    let mut bottom = ((start + profile.ramp_rows).min(high) as i32).clamp(0, height - 1);
    // 空过渡带会让倒数变成除零。带至少一行宽。
    bottom = if bottom > top { bottom } else { top + 1 };
    ColumnRamp {
        top,
        bottom,
        inverse: metal_fast_reciprocal((bottom - top) as f32),
    }
}

/// Metal 的 `mix(b, a, w)` 降解成两次 fma。
fn mix(a: f32, b: f32, weight: f32) -> f32 {
    a.mul_add(weight, (-b).mul_add(weight, b))
}

/// 纯接缝混合：不做光度补偿，只按过渡带权重混合两路的 RGB。输出 alpha 恒为 255。
///
/// # Errors
///
/// 输入非法、长度不一致返回 [`ErrorCode::InvalidArgument`]；格式不支持返回
/// [`ErrorCode::Unsupported`]；尺寸或行号越界返回 [`ErrorCode::OutOfBounds`]。
#[expect(
    clippy::needless_range_loop,
    reason = "下标同时索引多张表，与 C++ 逐字对应"
)]
pub fn blend_seam(
    first: &ImageSpan<'_>,
    second: &ImageSpan<'_>,
    boundaries: &WarpedMaskBoundaries,
    seam: &[i32],
    profile: SeamBlendProfile,
) -> Result<ImageBuffer> {
    validate_pair(first, second, boundaries, seam)?;
    let mut out = ImageBuffer::allocate(first.descriptor)?;
    let width = first.descriptor.width as usize;
    let height = first.descriptor.height as usize;
    let rows = height as i32;
    let stride = out.row_stride;
    let normalized = NormalizedByte::new();
    let shared = SharedMut::new(&mut out.pixels);

    // 按**列**并行：每列先解一次过渡带，然后自上而下走完整列。
    parallel_for_rows(width, |begin, end| {
        for x in begin..end {
            let ramp = solve_column_ramp(
                boundaries.first_image_last_valid_row[x],
                boundaries.second_image_first_valid_row[x],
                seam[x],
                rows,
                profile,
            );
            for y in 0..height {
                let weight = ramp.weight(y as i32);
                let p = first.pixel(x, y);
                let q = second.pixel(x, y);
                let offset = y * stride + x * 4;
                // SAFETY: 第 x 列的像素只属于处理这一列的回调，列区间互不重叠。
                let dst = unsafe { shared.slice(offset, offset + 4) };
                // 逐物理通道混合：线性插值与通道顺序无关。
                for channel in 0..3 {
                    let a = normalized.values[p[channel] as usize];
                    let b = normalized.values[q[channel] as usize];
                    dst[channel] = quantize_unit(mix(a, b, weight));
                }
                dst[3] = 255;
            }
        }
    });
    Ok(out)
}

/// 先做光度补偿再混合。补偿在 YCbCr 域进行，逐通道限幅后转回 RGB。
///
/// # Errors
///
/// 同 [`blend_seam`]；补偿参数长度或取值非法返回 [`ErrorCode::InvalidArgument`]。
#[expect(
    clippy::needless_range_loop,
    reason = "下标同时索引多张表，与 C++ 逐字对应"
)]
pub fn blend_compensated_seam(
    first: &ImageSpan<'_>,
    second: &ImageSpan<'_>,
    boundaries: &WarpedMaskBoundaries,
    seam: &[i32],
    compensation: &AiCompensation,
    device: CompensationDevice,
    profile: SeamBlendProfile,
) -> Result<ImageBuffer> {
    validate_pair(first, second, boundaries, seam)?;
    let width = first.descriptor.width as usize;
    let height = first.descriptor.height as usize;

    // 边缘增益的作用高度。这里的判据和下面的高度表达式在参考实现里就是两个不同的写法，
    // 保持原样：合并它们会改变舍入。
    if (height as f32 * 0.5 + width as f32 * 0.019) as u32 == 0 {
        return Err(invalid("补偿的边缘作用高度为零"));
    }
    let mut effective = height as u32;
    if width as f32 * 0.038 < height as f32 {
        effective = (width as f32).mul_add(0.019, height as f32 * 0.5) as u32;
    }
    let inverse_effective = metal_fast_reciprocal(effective as f32);
    validate_compensation(compensation, width, height)?;

    let mut out = ImageBuffer::allocate(first.descriptor)?;
    let rows = height as i32;
    let normalized = NormalizedByte::new();
    let saturate = |value: f32| value.clamp(0.0, 1.0);

    // 补偿路径按**行**并行，因此过渡带必须先整体解好。
    let ramps: Vec<ColumnRamp> = (0..width)
        .map(|x| {
            solve_column_ramp(
                boundaries.first_image_last_valid_row[x],
                boundaries.second_image_first_valid_row[x],
                seam[x],
                rows,
                profile,
            )
        })
        .collect();

    let red_channel = channel_index(first.descriptor.channels, 0);
    let blue_channel = channel_index(first.descriptor.channels, 2);
    let stride = out.row_stride;

    parallel_for_each_row_mut(&mut out.pixels, stride, height, |y, row_out| {
        let alpha = [
            compensation.vertical_alpha[0][y],
            compensation.vertical_alpha[1][y],
        ];
        // 第一路的边缘权重从顶部起算，第二路从底部起算；offset < 0 表示这一行还没进入第二
        // 路的边缘作用区。
        let offset = effective as i32 - rows + y as i32;
        let edge_weights = [
            saturate(y as f32 * inverse_effective),
            if offset < 0 {
                0.0
            } else {
                1.0 - saturate(offset as f32 * inverse_effective)
            },
        ];

        for x in 0..width {
            let weight = ramps[x].weight(y as i32);
            let pixels = [first.pixel(x, y), second.pixel(x, y)];
            // 被抑制的样本留 0：混合权重决定它是否可见，不能用另一路的颜色顶替。
            let mut rgb = [[0.0f32; 3]; 2];
            for eye in 0..2 {
                let src = pixels[eye];
                if device == CompensationDevice::SuppressTranslucent
                    && normalized.values[src[3] as usize] < 0.99
                {
                    continue;
                }
                let mut color = rgb_to_ycrcb(
                    normalized.values[src[red_channel] as usize],
                    normalized.values[src[1] as usize],
                    normalized.values[src[blue_channel] as usize],
                );
                let edge_weight = edge_weights[eye];
                for k in 0..3 {
                    let gain = compensation.horizontal_factors[eye][x * 4 + k];
                    // 两路的乘法结合方式**不同**，逐字保留。
                    let product = if eye != 0 {
                        (gain * 100.0) * color[k]
                    } else {
                        gain * (100.0 * color[k])
                    };
                    let adjusted = product.clamp(0.0, 100.0) * 0.01;
                    let mixed =
                        adjusted.mul_add(alpha[eye], (-color[k]).mul_add(alpha[eye], color[k]));
                    color[k] = saturate(
                        edge_weight.mul_add(compensation.edge_gains[eye][x * 3 + k], mixed),
                    );
                }
                let [red, green, blue] = ycrcb_to_rgb(color);
                rgb[eye][red_channel] = red;
                rgb[eye][1] = green;
                rgb[eye][blue_channel] = blue;
            }

            let dst = &mut row_out[x * 4..x * 4 + 4];
            for channel in 0..3 {
                dst[channel] = quantize_unit(mix(rgb[0][channel], rgb[1][channel], weight));
            }
            dst[3] = 255;
        }
    });
    Ok(out)
}
