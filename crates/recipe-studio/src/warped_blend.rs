// SPDX-License-Identifier: LicenseRef-Proprietary

//! 已 warp 的两张全景图之间的融合。
//!
//! 与 `panorama_remap` 的 `blend_remap()` 是**两件事**，不要合并：
//!
//! * `blend_remap()` 直接从鱼眼原图采样，逐列边界来自建表时的几何；
//! * 这里的输入已经是全景域的两张图，逐列边界来自**实际 alpha 覆盖**的扫描
//!   （`update_warped_mask_boundaries`）。
//!
//! 之所以不能共用：光流对齐、曝光补偿、AB 眩光都会在 warp 之后改写 alpha，此后真实的
//! 有效区与建表时算出来的不再一致。拿建表的边界去融合已经补偿过的图，过渡带会落在错误
//! 的行上——而那不报错，只是接缝位置偏了。
//!
//! ## 只做线性模式
//!
//! multiband 与 AI-color **不在这里实现**。它们的算法已经在 [`crate::multiband`] 里，
//! 这条路上要做的只是先按 [`apply_scalar_gain`] 施加两路增益，再把结果交给那边的入口。
//! 在这里再包一层，就是把"编排"与"算法"重新缝回一个函数，而那正是旧实现里
//! `blendDjiWarpedPanorama` 长到二百多行的原因。这条组合路径与旧的融合实现逐字节相同。
//!
//! 本单元没有关闭浮点收缩，允许最低有效位级别的差异。

use pano_contracts::{SampleType, bytes_per_pixel};
use pano_core::{Error, ErrorCode, Result, Status, domain};
use pano_provider_host::image16::{Rgba16Buffer, Rgba16Span};
use pano_provider_host::{ImageBuffer, ImageSpan, WarpedMaskBoundaries};

use crate::multiband_weights::{
    novel_linear_master_weight, novel_linear_shrink_master_weight, seam_linear_master_weight,
};

/// 融合模式。
///
/// 取值与 Studio 的 stitchType 对应，**不要重排**——它们会被当作枚举序号写进配置。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum BlendMode {
    /// 非 seam 线性融合。
    #[default]
    NovelLinear = 0,
    /// 非 seam 线性融合加 AI 颜色。
    NovelLinearAiColor = 1,
    /// seam 居中线性融合。
    SeamLinear = 2,
    /// seam 居中线性融合加 AI 颜色。
    SeamLinearAiColor = 3,
    /// 两路等权。
    EqualWeights = 4,
    /// 多频段（非 seam）。
    MultibandLowHigh = 5,
    /// 多频段（seam 居中）。
    MultibandSeamLowHigh = 6,
    /// 多频段加 AI 颜色。
    MultibandAiColor = 7,
    /// 每路 RGB 先乘各自 alpha 再等权；输出 alpha 是两路 alpha 的乘积。
    EqualWeightsWithMask = 8,
    /// 过渡带收进画面中部的非 seam 线性融合。
    NovelLinearShrink = 9,
}

/// 融合参数。
#[derive(Clone, Debug, PartialEq)]
pub struct BlendOptions {
    /// 融合模式。
    pub mode: BlendMode,
    /// 下路（master）相机增益。
    pub master_gain: f64,
    /// 上路（slave）相机增益。
    pub slave_gain: f64,
    /// seamLinear 必需：每个输出列一个全景行坐标。
    pub seam_row: Vec<i32>,
    /// 只有 multiband 系列读它。放在这里而不是单独一个参数，是因为它和 mode 永远一起
    /// 出现——分开传迟早会出现"改了 mode 忘了改 step"。
    pub multiband_step: i32,
}

impl Default for BlendOptions {
    fn default() -> Self {
        Self {
            mode: BlendMode::NovelLinear,
            master_gain: 1.0,
            slave_gain: 1.0,
            seam_row: Vec::new(),
            multiband_step: 2,
        }
    }
}

/// 本文件与 `blend_remap*()` 支持的融合模式。
///
/// multiband 与 AI-color 依赖产品 shader 与 MNN 推理，这两条路上**没有**等价实现——所以
/// 它们被明确拒绝，而不是悄悄退化成线性融合。退化会让一次配置失误变成"画面看起来差不多
/// 但接缝不对"。
#[must_use]
pub const fn is_linear_blend_mode(mode: BlendMode) -> bool {
    matches!(
        mode,
        BlendMode::NovelLinear
            | BlendMode::NovelLinearShrink
            | BlendMode::SeamLinear
            | BlendMode::EqualWeights
            | BlendMode::EqualWeightsWithMask
    )
}

const RGBA16_MAXIMUM: f64 = 65535.0;

fn error(code: ErrorCode, message: &str) -> Error {
    Error::new(domain::CONTRACTS, code, message)
}

fn quantize_rgba16(value: f64) -> u16 {
    value.clamp(0.0, RGBA16_MAXIMUM).round() as u16
}

fn quantize_unorm8(value: f64) -> u8 {
    value.clamp(0.0, 255.0).round() as u8
}

/// 除等权两式之外的线性模式都要读逐列边界。novelLinear 在这条路上也要读——与
/// `blend_remap()` 不同，那边的权重建表时就算好了，这边的边界来自 warp 之后的实际 alpha，
/// 建表时还不知道。
fn needs_boundaries(mode: BlendMode) -> bool {
    mode != BlendMode::EqualWeights && mode != BlendMode::EqualWeightsWithMask
}

fn validate_warped_blend(
    width: usize,
    height: usize,
    boundaries: &WarpedMaskBoundaries,
    blend: &BlendOptions,
) -> Status {
    if !blend.master_gain.is_finite()
        || !blend.slave_gain.is_finite()
        || blend.master_gain < 0.0
        || blend.slave_gain < 0.0
    {
        return Err(error(
            ErrorCode::InvalidArgument,
            "相机增益必须是非负有限数",
        ));
    }
    if !is_linear_blend_mode(blend.mode) {
        return Err(error(
            ErrorCode::Unsupported,
            "warp 后融合只做线性模式；multiband / AI-color 请先用 \
             applyScalarGain() 施加增益，再调用 multiband.hpp 的入口",
        ));
    }
    if needs_boundaries(blend.mode) {
        if boundaries.first_image_last_valid_row.len() != width
            || boundaries.second_image_first_valid_row.len() != width
        {
            return Err(error(
                ErrorCode::InvalidArgument,
                "线性融合需要每个输出列都有两条有效掩码边界",
            ));
        }
        if height == 0 || height > i32::MAX as usize {
            return Err(error(
                ErrorCode::OutOfBounds,
                "融合高度超出 int32 边界坐标范围",
            ));
        }
        let last = (height - 1) as i32;
        let end = height as i32;
        // upper 的末行上界是 height-1，lower 的首行上界是 **height**——后者多一格是因为
        // 整列都没有下路时它留在 height。两边用同一个上界会误拒合法的扫描结果。
        let out_of_range = boundaries
            .first_image_last_valid_row
            .iter()
            .zip(&boundaries.second_image_first_valid_row)
            .any(|(&first, &second)| !(0..=last).contains(&first) || !(0..=end).contains(&second));
        if out_of_range {
            return Err(error(ErrorCode::InvalidArgument, "掩码边界超出融合高度"));
        }
    }
    if blend.mode == BlendMode::SeamLinear && blend.seam_row.len() != width {
        return Err(error(
            ErrorCode::InvalidArgument,
            "seamLinear 需要每个输出列一个接缝行",
        ));
    }
    Ok(())
}

/// 两支融合共用的权重选择。上下两路的比例只取决于模式、边界与行号，与元素类型无关——
/// 写两份会让某一天只改一份。
fn master_weight_at(
    boundaries: &WarpedMaskBoundaries,
    blend: &BlendOptions,
    height: usize,
    x: usize,
    y: usize,
) -> f64 {
    match blend.mode {
        BlendMode::NovelLinear => f64::from(novel_linear_master_weight(
            boundaries.first_image_last_valid_row[x],
            boundaries.second_image_first_valid_row[x],
            height,
            y,
        )),
        BlendMode::NovelLinearShrink => f64::from(novel_linear_shrink_master_weight(
            boundaries.first_image_last_valid_row[x],
            boundaries.second_image_first_valid_row[x],
            height,
            y,
        )),
        BlendMode::SeamLinear => f64::from(seam_linear_master_weight(
            boundaries.first_image_last_valid_row[x],
            boundaries.second_image_first_valid_row[x],
            blend.seam_row[x],
            height,
            y,
        )),
        // equalWeights 与 equalWeightsWithMask 都是各占一半。
        _ => 0.5,
    }
}

/// 逐像素乘一个标量增益，**alpha 通道不乘**。
///
/// 旧实现在进 multiband / AI-color 之前用它施加两路相机增益。alpha 不参与是关键：alpha
/// 在下游被当作覆盖掩码用，乘上增益会让"有效区"随曝光比例伸缩。
///
/// # Errors
///
/// 视图非法、增益不是非负有限数、不是交错 unorm8 时返回错误。
pub fn apply_scalar_gain(image: &ImageSpan<'_>, gain: f64) -> Result<ImageBuffer> {
    image.validate()?;
    if !gain.is_finite() || gain < 0.0 {
        return Err(error(
            ErrorCode::InvalidArgument,
            "标量增益必须是非负有限数",
        ));
    }
    let channels = bytes_per_pixel(image.descriptor.sample, image.descriptor.channels);
    if image.descriptor.sample != SampleType::Unorm8 || channels == 0 || channels > 4 {
        return Err(error(ErrorCode::Unsupported, "标量增益只支持交错的 unorm8"));
    }
    let mut output = ImageBuffer::allocate(image.descriptor)?;
    let alpha = channels == 4;
    let width = image.descriptor.width as usize;
    for y in 0..image.descriptor.height as usize {
        let source = image.row(y);
        let destination = output.row_mut(y);
        for offset in 0..width * channels {
            // alpha 不乘增益：它在下游当覆盖掩码用。
            let scale = if alpha && offset % channels == 3 {
                1.0
            } else {
                gain
            };
            destination[offset] = quantize_unorm8(f64::from(source[offset]) * scale);
        }
    }
    Ok(output)
}

/// 把两张已 warp 的全景图按逐列边界融合。
///
/// `upper` 是先投影的那一路（旧实现的 imageL，即 slave），`lower` 是 master；增益也照
/// 这个对应关系施加：`slave_gain` 乘 upper、`master_gain` 乘 lower。传反不会报错，只会让
/// 两眼的曝光补偿互换。
///
/// `EqualWeights` 与 `EqualWeightsWithMask` **不读边界**，此时允许传空边界。其余三种线性
/// 模式每列都要两条边界。
///
/// # Errors
///
/// 视图非法、两路格式或尺寸不同、不是交错 unorm8、模式不是线性模式、增益或边界或接缝
/// 行无效时返回错误。
#[expect(clippy::manual_midpoint, reason = "逐字保留 0.5 * (a + b) 的求值顺序")]
pub fn blend_warped_panorama(
    upper: &ImageSpan<'_>,
    lower: &ImageSpan<'_>,
    boundaries: &WarpedMaskBoundaries,
    blend: &BlendOptions,
) -> Result<ImageBuffer> {
    upper.validate()?;
    lower.validate()?;
    if upper.descriptor.width != lower.descriptor.width
        || upper.descriptor.height != lower.descriptor.height
        || upper.descriptor.sample != lower.descriptor.sample
        || upper.descriptor.channels != lower.descriptor.channels
    {
        return Err(error(
            ErrorCode::InvalidArgument,
            "warp 后融合要求两路的尺寸与像素格式完全相同",
        ));
    }
    let channels = bytes_per_pixel(upper.descriptor.sample, upper.descriptor.channels);
    if upper.descriptor.sample != SampleType::Unorm8 || channels == 0 || channels > 4 {
        return Err(error(
            ErrorCode::Unsupported,
            "warp 后的 8 位融合只支持交错的 unorm8",
        ));
    }
    let alpha = channels == 4;
    if blend.mode == BlendMode::EqualWeightsWithMask && !alpha {
        return Err(error(
            ErrorCode::InvalidArgument,
            "带掩码等权融合需要带 alpha 的四通道视图",
        ));
    }
    let width = upper.descriptor.width as usize;
    let height = upper.descriptor.height as usize;
    validate_warped_blend(width, height, boundaries, blend)?;

    let mut output = ImageBuffer::allocate(upper.descriptor)?;
    for y in 0..height {
        let row_upper = upper.row(y);
        let row_lower = lower.row(y);
        let destination = output.row_mut(y);
        for x in 0..width {
            let base = x * channels;
            if blend.mode == BlendMode::EqualWeightsWithMask {
                let upper_alpha = f64::from(row_upper[base + 3]) / 255.0;
                let lower_alpha = f64::from(row_lower[base + 3]) / 255.0;
                for channel in 0..3 {
                    destination[base + channel] = quantize_unorm8(
                        0.5 * (f64::from(row_upper[base + channel])
                            * blend.slave_gain
                            * upper_alpha
                            + f64::from(row_lower[base + channel])
                                * blend.master_gain
                                * lower_alpha),
                    );
                }
                destination[base + 3] = quantize_unorm8(upper_alpha * lower_alpha * 255.0);
                continue;
            }
            let master_weight = master_weight_at(boundaries, blend, height, x, y);
            let slave_weight = 1.0 - master_weight;
            for channel in 0..channels {
                let offset = base + channel;
                if alpha && channel == 3 {
                    // 三个不带掩码的 Studio 融合内核都把输出 alpha 强制为满值。
                    destination[offset] = 255;
                    continue;
                }
                destination[offset] = quantize_unorm8(
                    f64::from(row_upper[offset]) * blend.slave_gain * slave_weight
                        + f64::from(row_lower[offset]) * blend.master_gain * master_weight,
                );
            }
        }
    }
    Ok(output)
}

/// RGBA16 视图第 `y` 行起的分量；行跨度以字节计且已校验为偶数。
fn rgba16_row<'a>(image: &Rgba16Span<'a>, y: usize) -> &'a [u16] {
    &image.data[y * image.row_stride / 2..]
}

/// RGBA16 的同一条逻辑。
///
/// 与 8 位那支逐字相同，只差元素类型与量化上限；另外它**总是**写满值 alpha，而 8 位那支
/// 只在输入带 alpha 时写。
///
/// # Errors
///
/// 两路尺寸不同、模式不是线性模式、增益或边界或接缝行无效、分配失败或视图非法时返回
/// 错误。
#[expect(clippy::manual_midpoint, reason = "逐字保留 0.5 * (a + b) 的求值顺序")]
pub fn blend_warped_panorama_rgba16(
    upper: &Rgba16Span<'_>,
    lower: &Rgba16Span<'_>,
    boundaries: &WarpedMaskBoundaries,
    blend: &BlendOptions,
) -> Result<Rgba16Buffer> {
    if upper.width != lower.width || upper.height != lower.height {
        return Err(error(
            ErrorCode::InvalidArgument,
            "warp 后融合要求两路 RGBA16 的尺寸完全相同",
        ));
    }
    validate_warped_blend(upper.width, upper.height, boundaries, blend)?;
    let mut output = Rgba16Buffer::allocate(upper.width, upper.height)?;
    // C++ 直接按裸指针访问；切片访问前先确认两路数据足以容纳全部行。
    upper.validate()?;
    lower.validate()?;

    let width = upper.width;
    let height = upper.height;
    for y in 0..height {
        let row_upper = rgba16_row(upper, y);
        let row_lower = rgba16_row(lower, y);
        let destination = &mut output.pixels[y * width * 4..(y + 1) * width * 4];
        for x in 0..width {
            let base = x * 4;
            if blend.mode == BlendMode::EqualWeightsWithMask {
                let upper_alpha = f64::from(row_upper[base + 3]) / RGBA16_MAXIMUM;
                let lower_alpha = f64::from(row_lower[base + 3]) / RGBA16_MAXIMUM;
                for channel in 0..3 {
                    destination[base + channel] = quantize_rgba16(
                        0.5 * (f64::from(row_upper[base + channel])
                            * blend.slave_gain
                            * upper_alpha
                            + f64::from(row_lower[base + channel])
                                * blend.master_gain
                                * lower_alpha),
                    );
                }
                destination[base + 3] = quantize_rgba16(upper_alpha * lower_alpha * RGBA16_MAXIMUM);
                continue;
            }
            let master_weight = master_weight_at(boundaries, blend, height, x, y);
            let slave_weight = 1.0 - master_weight;
            for channel in 0..3 {
                destination[base + channel] = quantize_rgba16(
                    f64::from(row_upper[base + channel]) * blend.slave_gain * slave_weight
                        + f64::from(row_lower[base + channel]) * blend.master_gain * master_weight,
                );
            }
            destination[base + 3] = u16::MAX;
        }
    }
    Ok(output)
}
