// SPDX-License-Identifier: LicenseRef-Proprietary

//! 全景 remap：给等距柱面输出的每个像素找出两眼各自的源坐标与融合权重。
//!
//! 这是拼接几何的核心表。**它只算坐标，不采样**——采样是下一步的事，两者分开才能让同一
//! 张表服务 8 位与 16 位两条路径，也才能把"几何对不对"与"重采样对不对"分别验证。
//!
//! ## 重叠区的两条边界不是对称的
//!
//! [`RemapOptions::master_overlap_begin`] / [`RemapOptions::master_overlap_end`] 是
//! **归一化的纵向位置**：低于 begin 的行只取 slave，高于 end 的行只取 master，中间两者
//! 都算。这两个值来自 Studio 的 CPU 网格分割（slave 0..65%，master 35..100%），不是可
//! 随意调的美学参数。
//!
//! ## 逐列的有效行边界，搜索方向相反
//!
//! `slave_last_valid_row` 从**底向顶**搜，`master_first_valid_row` 从**顶向底**搜——
//! 对应 Studio 的 initSelfiStickMaskInfoShader。方向搞反会让自拍杆遮挡区的边界落在
//! 画面另一端，而混合权重正是按这两条边界算的。
//!
//! ## 权重分两轮
//!
//! 第一轮只标"仅 master 有效"的像素为 1.0；两眼都有效的留 0.0。等逐列边界搜完之后
//! 第二轮才用 [`novel_linear_master_weight`] 填它们。合成一轮做不到——权重依赖整列的
//! 边界，而边界要扫完整列才知道。
//!
//! C++ 源文件没有关闭浮点收缩，本模块允许最低有效位级别的差异；运算顺序与中间类型仍与
//! C++ 一致。

use pano_contracts::{SampleType, bytes_per_pixel};
use pano_core::math::{Matrix3, Quaternion, Vector2, Vector3};
use pano_core::{Error, ErrorCode, Result, Status, domain};
use pano_provider_host::image16::{Rgba16Buffer, Rgba16Span};
use pano_provider_host::{ImageBuffer, ImageSpan};

use crate::multiband_weights::{
    novel_linear_master_weight, novel_linear_shrink_master_weight, seam_linear_master_weight,
};
use crate::pano_mesh::{DualLensCalibration, LensCalibration};
use crate::projection::{FThetaCalibration, equirectangular_ray, project_f_theta};
use crate::quaternion_slerp::{
    inverse_for_dji_view_hold, normalized_for_dji_view_hold, quaternion_from_rotation_matrix,
    rotate_dji_compatible,
};
use crate::view_hold::{ViewHoldOptions, view_hold_attitude_for_row};
use crate::warped_blend::{BlendMode, BlendOptions, is_linear_blend_mode};

/// 全景 remap 的建表选项。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RemapOptions {
    /// 输出全景宽。
    pub output_width: usize,
    /// 输出全景高。
    pub output_height: usize,
    /// master 开始有效的归一化纵向位置。
    pub master_overlap_begin: f64,
    /// slave 停止有效的归一化纵向位置。
    pub master_overlap_end: f64,
}

impl Default for RemapOptions {
    fn default() -> Self {
        Self {
            output_width: 0,
            output_height: 0,
            master_overlap_begin: 0.35,
            master_overlap_end: 0.65,
        }
    }
}

/// [`RemapPoint::valid`] 的 bit 0：master 坐标有效。
pub const MASTER_VALID: u8 = 1;
/// [`RemapPoint::valid`] 的 bit 1：slave 坐标有效。
pub const SLAVE_VALID: u8 = 2;

/// 输出全景上一个像素的两眼源坐标与融合权重。
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RemapPoint {
    /// master 源列坐标。
    pub master_x: f32,
    /// master 源行坐标。
    pub master_y: f32,
    /// slave 源列坐标。
    pub slave_x: f32,
    /// slave 源行坐标。
    pub slave_y: f32,
    /// master 的融合权重。
    pub master_weight: f32,
    /// bit 0：master 坐标有效；bit 1：slave 坐标有效。
    pub valid: u8,
}

/// 全景 remap 表。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PanoramaRemap {
    /// 输出全景宽。
    pub output_width: usize,
    /// 输出全景高。
    pub output_height: usize,
    /// master 源图宽。
    pub master_width: usize,
    /// master 源图高。
    pub master_height: usize,
    /// slave 源图宽。
    pub slave_width: usize,
    /// slave 源图高。
    pub slave_height: usize,
    /// 行主序，`output_width * output_height` 项。
    pub points: Vec<RemapPoint>,
    /// 每列 slave 的最后一个有效行（从底向顶搜）。见模块文档：两者的搜索方向相反。
    pub slave_last_valid_row: Vec<i32>,
    /// 每列 master 的第一个有效行（从顶向底搜）。
    pub master_first_valid_row: Vec<i32>,
}

/// 按 remap 表 warp 到全景域、**未混合**的两眼 8 位图。
///
/// upper 是 slave、lower 是 master——顺序与 `PanoRect` 一致，下游按这个约定取眼别。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WarpedPair {
    /// slave。
    pub upper: ImageBuffer,
    /// master。
    pub lower: ImageBuffer,
}

/// [`WarpedPair`] 的 RGBA16 版本。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WarpedPairRgba16 {
    /// slave。
    pub upper: Rgba16Buffer,
    /// master。
    pub lower: Rgba16Buffer,
}

const DEGREES_TO_RADIANS: f64 = core::f64::consts::PI / 180.0;
const RGBA16_MAXIMUM: f64 = 65535.0;

fn error(code: ErrorCode, message: &str) -> Error {
    Error::new(domain::CONTRACTS, code, message)
}

fn finite_quaternion(value: &Quaternion) -> bool {
    value.x.is_finite() && value.y.is_finite() && value.z.is_finite() && value.w.is_finite()
}

/// 工厂标定 → 投影用的 f-theta 参数。
///
/// `radial_count` / `tangential_count` 决定取多少项：标定记录能装十项，但投影只用前
/// `count` 项。全部拿去用会改变几何——多出来的项在记录里是零填充，而零系数与"这一项
/// 不存在"在多项式里不是一回事（次数不同）。
fn to_f_theta(camera: &LensCalibration) -> FThetaCalibration {
    let radial_count = usize::from(camera.radial_count).min(camera.radial.len());
    let tangential_count = usize::from(camera.tangential_count).min(camera.tangential.len());
    FThetaCalibration {
        focal_length_x: camera.fx,
        focal_length_y: camera.fy,
        principal_point_x: camera.cx,
        principal_point_y: camera.cy,
        radial: camera.radial[..radial_count].to_vec(),
        tangential: camera.tangential[..tangential_count].to_vec(),
    }
}

/// 双线性采样，**两个方向都夹取**。与 `ViewHold` 那条的区别只在这里：那条的经度方向是
/// 环形的。用错一条会让鱼眼图的左右边缘互相污染，而那不报错。
///
/// 调用方保证 `width`、`height` 不为零，且 `row(y)` 对 `y < height` 至少覆盖
/// `width * channels` 个元素。
fn sample_clamped<'a, T>(
    row: impl Fn(usize) -> &'a [T],
    width: usize,
    height: usize,
    channels: usize,
    x: f32,
    y: f32,
    output: &mut [f64; 4],
) where
    T: Copy + Into<f64> + 'a,
{
    let clamped_x = f64::from(x).clamp(0.0, (width - 1) as f64);
    let clamped_y = f64::from(y).clamp(0.0, (height - 1) as f64);
    let x0 = clamped_x.floor() as usize;
    let y0 = clamped_y.floor() as usize;
    let x1 = (x0 + 1).min(width - 1);
    let y1 = (y0 + 1).min(height - 1);
    let tx = clamped_x - x0 as f64;
    let ty = clamped_y - y0 as f64;
    let row0 = row(y0);
    let row1 = row(y1);
    for (channel, value) in output.iter_mut().enumerate().take(channels) {
        let top = row0[x0 * channels + channel].into() * (1.0 - tx)
            + row0[x1 * channels + channel].into() * tx;
        let bottom = row1[x0 * channels + channel].into() * (1.0 - tx)
            + row1[x1 * channels + channel].into() * tx;
        *value = top * (1.0 - ty) + bottom * ty;
    }
}

fn quantize_unorm8(value: f64) -> u8 {
    value.clamp(0.0, 255.0).round() as u8
}

fn quantize_rgba16(value: f64) -> u16 {
    value.clamp(0.0, RGBA16_MAXIMUM).round() as u16
}

/// 以 `u16` 元素为单位取 RGBA16 视图的第 `y` 行。行跨度以字节计，视图校验已保证它按
/// 16 位对齐且覆盖到末行。
fn rgba16_row<'a>(image: &Rgba16Span<'a>, y: usize) -> &'a [u16] {
    let data = image.data;
    &data[y * (image.row_stride / 2)..]
}

fn validate_unorm8_pair(
    master: &ImageSpan<'_>,
    slave: &ImageSpan<'_>,
    remap: &PanoramaRemap,
) -> Status {
    master.validate()?;
    slave.validate()?;
    if master.descriptor.sample != slave.descriptor.sample
        || master.descriptor.channels != slave.descriptor.channels
    {
        return Err(error(ErrorCode::InvalidArgument, "两眼的像素格式不同"));
    }
    if master.descriptor.width as usize != remap.master_width
        || master.descriptor.height as usize != remap.master_height
        || slave.descriptor.width as usize != remap.slave_width
        || slave.descriptor.height as usize != remap.slave_height
    {
        return Err(error(
            ErrorCode::InvalidArgument,
            "两眼的尺寸与 remap 表记录的不一致",
        ));
    }
    Ok(())
}

fn validate_rgba16_pair(
    master: &Rgba16Span<'_>,
    slave: &Rgba16Span<'_>,
    remap: &PanoramaRemap,
) -> Status {
    if master.width != remap.master_width
        || master.height != remap.master_height
        || slave.width != remap.slave_width
        || slave.height != remap.slave_height
    {
        return Err(error(
            ErrorCode::InvalidArgument,
            "两眼的尺寸与 remap 表记录的不一致",
        ));
    }
    // C++ 用裸指针读两张源图，没有校验；这里在尺寸核对之后补上视图校验，保证采样不越界。
    master.validate()?;
    slave.validate()
}

fn output_descriptor(
    master: &ImageSpan<'_>,
    remap: &PanoramaRemap,
) -> Result<pano_contracts::ImageDescriptor> {
    let mut descriptor = master.descriptor;
    descriptor.width = u32::try_from(remap.output_width)
        .map_err(|_| error(ErrorCode::OutOfBounds, "全景 remap 的尺寸溢出"))?;
    descriptor.height = u32::try_from(remap.output_height)
        .map_err(|_| error(ErrorCode::OutOfBounds, "全景 remap 的尺寸溢出"))?;
    Ok(descriptor)
}

/// 按 remap 表把两眼各自 warp 到全景域，**不混合**。
///
/// upper 是 slave、lower 是 master——顺序与 `PanoRect` 一致，下游按这个约定取眼别。无效
/// 的像素保持零，不写：调用方靠 `valid` 位判断，写一个"看起来合理"的值会让无效区与
/// 有效的黑色像素分不开。
///
/// 这里的采样**两个方向都夹取**，与 `ViewHold` 那条不同——那条的经度方向是环形的。用错
/// 一条会让鱼眼图的左右边缘互相污染。
///
/// # Errors
///
/// 视图非法时透传其错误；两眼格式不同或尺寸与表不一致返回
/// [`ErrorCode::InvalidArgument`]；不是交错 unorm8 返回 [`ErrorCode::Unsupported`]；
/// 分配失败时透传其错误。
pub fn render_remap_views(
    master: &ImageSpan<'_>,
    slave: &ImageSpan<'_>,
    remap: &PanoramaRemap,
) -> Result<WarpedPair> {
    validate_unorm8_pair(master, slave, remap)?;
    let channels = bytes_per_pixel(master.descriptor.sample, master.descriptor.channels);
    if master.descriptor.sample != SampleType::Unorm8 || channels == 0 || channels > 4 {
        return Err(error(
            ErrorCode::Unsupported,
            "remap 的 8 位 warp 只支持交错的 unorm8",
        ));
    }

    let descriptor = output_descriptor(master, remap)?;
    let mut output = WarpedPair {
        upper: ImageBuffer::allocate(descriptor)?,
        lower: ImageBuffer::allocate(descriptor)?,
    };

    let mut sample = [0.0_f64; 4];
    let master_row = |y: usize| master.row(y);
    let slave_row = |y: usize| slave.row(y);
    for ((point, upper_pixel), lower_pixel) in remap
        .points
        .iter()
        .zip(output.upper.pixels.chunks_exact_mut(channels))
        .zip(output.lower.pixels.chunks_exact_mut(channels))
    {
        if (point.valid & SLAVE_VALID) != 0 {
            sample_clamped(
                slave_row,
                remap.slave_width,
                remap.slave_height,
                channels,
                point.slave_x,
                point.slave_y,
                &mut sample,
            );
            for (value, &sampled) in upper_pixel.iter_mut().zip(&sample) {
                *value = quantize_unorm8(sampled);
            }
        }
        if (point.valid & MASTER_VALID) != 0 {
            sample_clamped(
                master_row,
                remap.master_width,
                remap.master_height,
                channels,
                point.master_x,
                point.master_y,
                &mut sample,
            );
            for (value, &sampled) in lower_pixel.iter_mut().zip(&sample) {
                *value = quantize_unorm8(sampled);
            }
        }
    }
    Ok(output)
}

/// [`render_remap_views`] 的 RGBA16 版本。
///
/// C++ 不校验源视图（裸指针无法校验）；这里在尺寸核对之后额外校验源视图。
///
/// # Errors
///
/// 尺寸与表不一致返回 [`ErrorCode::InvalidArgument`]；源视图非法或分配失败时透传其
/// 错误。
pub fn render_remap_views_rgba16(
    master: &Rgba16Span<'_>,
    slave: &Rgba16Span<'_>,
    remap: &PanoramaRemap,
) -> Result<WarpedPairRgba16> {
    validate_rgba16_pair(master, slave, remap)?;
    let mut output = WarpedPairRgba16 {
        upper: Rgba16Buffer::allocate(remap.output_width, remap.output_height)?,
        lower: Rgba16Buffer::allocate(remap.output_width, remap.output_height)?,
    };

    let master_row = |y: usize| rgba16_row(master, y);
    let slave_row = |y: usize| rgba16_row(slave, y);
    let mut sample = [0.0_f64; 4];
    for ((point, upper_pixel), lower_pixel) in remap
        .points
        .iter()
        .zip(output.upper.pixels.chunks_exact_mut(4))
        .zip(output.lower.pixels.chunks_exact_mut(4))
    {
        if (point.valid & SLAVE_VALID) != 0 {
            sample_clamped(
                slave_row,
                remap.slave_width,
                remap.slave_height,
                4,
                point.slave_x,
                point.slave_y,
                &mut sample,
            );
            for (value, &sampled) in upper_pixel.iter_mut().zip(&sample) {
                *value = quantize_rgba16(sampled);
            }
        }
        if (point.valid & MASTER_VALID) != 0 {
            sample_clamped(
                master_row,
                remap.master_width,
                remap.master_height,
                4,
                point.master_x,
                point.master_y,
                &mut sample,
            );
            for (value, &sampled) in lower_pixel.iter_mut().zip(&sample) {
                *value = quantize_rgba16(sampled);
            }
        }
    }
    Ok(output)
}

fn validate_blend(remap: &PanoramaRemap, blend: &BlendOptions) -> Status {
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
            "RGBA16 通路没有 multiband / AI-color 的等价实现；请选择线性融合模式",
        ));
    }
    // 只有这两种模式在**融合时**还要用逐列边界；novelLinear 的权重建表时就算好了。
    let needs_boundaries =
        blend.mode == BlendMode::NovelLinearShrink || blend.mode == BlendMode::SeamLinear;
    if needs_boundaries {
        if remap.slave_last_valid_row.len() != remap.output_width
            || remap.master_first_valid_row.len() != remap.output_width
        {
            return Err(error(
                ErrorCode::InvalidArgument,
                "线性融合需要每个输出列都有两条有效掩码边界",
            ));
        }
        if remap.output_height == 0 || remap.output_height > i32::MAX as usize {
            return Err(error(
                ErrorCode::OutOfBounds,
                "融合高度超出 int32 边界坐标范围",
            ));
        }
        let last = (remap.output_height - 1) as i32;
        let end = remap.output_height as i32;
        // slave 的末行上界是 height-1，master 的首行上界是 **height**——后者多一格是因为
        // "整列都没有 master"时它保持初值 0，而搜索失败的列会留在 height。两边用同一个
        // 上界会误拒合法的表。
        let out_of_range = remap
            .slave_last_valid_row
            .iter()
            .zip(&remap.master_first_valid_row)
            .any(|(&slave, &master)| slave < 0 || slave > last || master < 0 || master > end);
        if out_of_range {
            return Err(error(ErrorCode::InvalidArgument, "掩码边界超出输出高度"));
        }
    }
    if blend.mode == BlendMode::SeamLinear {
        if blend.seam_row.len() != remap.output_width {
            return Err(error(
                ErrorCode::InvalidArgument,
                "SeamLinear 需要每个输出列都有 seam 行坐标",
            ));
        }
        let last = (remap.output_height - 1) as i32;
        for &seam in &blend.seam_row {
            // +55 是 seam_linear_master_weight 里的半带宽；先挡住溢出再进那条曲线。
            if seam < 0 || seam > last || seam > i32::MAX - 55 {
                return Err(error(
                    ErrorCode::InvalidArgument,
                    "SeamLinear 的 seam 行坐标超出输出高度或安全整数域",
                ));
            }
        }
    }
    Ok(())
}

/// 两眼都有效时的 master 权重。`validate_blend` 已挡住非线性模式与越界边界。
fn linear_master_weight(
    remap: &PanoramaRemap,
    blend: &BlendOptions,
    point: &RemapPoint,
    index: usize,
) -> Result<f64> {
    let x = index % remap.output_width;
    let y = index / remap.output_width;
    Ok(match blend.mode {
        BlendMode::NovelLinear => {
            if !point.master_weight.is_finite() {
                return Err(error(
                    ErrorCode::InvalidArgument,
                    "remap 表含非有限的融合权重",
                ));
            }
            f64::from(point.master_weight).clamp(0.0, 1.0)
        }
        BlendMode::NovelLinearShrink => f64::from(novel_linear_shrink_master_weight(
            remap.slave_last_valid_row[x],
            remap.master_first_valid_row[x],
            remap.output_height,
            y,
        )),
        BlendMode::SeamLinear => f64::from(seam_linear_master_weight(
            remap.slave_last_valid_row[x],
            remap.master_first_valid_row[x],
            blend.seam_row[x],
            remap.output_height,
            y,
        )),
        BlendMode::EqualWeights => 0.5,
        // 其余模式已被 validate_blend 挡住。
        _ => 1.0,
    })
}

/// 按权重把两眼合成一幅 RGBA16。
///
/// 权重来源随模式不同：novelLinear 直接用表里算好的 `master_weight`；novelLinearShrink
/// 与 seamLinear 用逐列边界**当场**算——因为它们的过渡带取决于调用方给的 seam 行，而那
/// 不在建表时已知。
///
/// 融合模式与选项见 [`crate::warped_blend`]：它们同时服务这里的 remap 融合与那边的 warp
/// 后融合，放在更基础的模块里，免得两处各写一份枚举序号。
///
/// # Errors
///
/// 尺寸与表不一致、增益或边界或 seam 行无效、表含非有限权重时返回
/// [`ErrorCode::InvalidArgument`]；非线性模式返回 [`ErrorCode::Unsupported`]；高度超出
/// `i32` 返回 [`ErrorCode::OutOfBounds`]；源视图非法或分配失败时透传其错误。
#[expect(clippy::manual_midpoint, reason = "逐字保留 0.5 * (a + b) 的求值顺序")]
pub fn blend_remap_rgba16(
    master: &Rgba16Span<'_>,
    slave: &Rgba16Span<'_>,
    remap: &PanoramaRemap,
    blend: &BlendOptions,
) -> Result<Rgba16Buffer> {
    validate_rgba16_pair(master, slave, remap)?;
    validate_blend(remap, blend)?;
    let mut output = Rgba16Buffer::allocate(remap.output_width, remap.output_height)?;

    let master_row = |y: usize| rgba16_row(master, y);
    let slave_row = |y: usize| rgba16_row(slave, y);

    for (index, (point, destination)) in remap
        .points
        .iter()
        .zip(output.pixels.chunks_exact_mut(4))
        .enumerate()
    {
        let master_valid = (point.valid & MASTER_VALID) != 0;
        let slave_valid = (point.valid & SLAVE_VALID) != 0;
        // 两眼都无效时**什么都不写**：保持零。写一个"看起来合理"的值会让无效区与有效的
        // 黑色像素分不开。
        if !master_valid && !slave_valid {
            continue;
        }

        let mut master_sample = [0.0_f64; 4];
        let mut slave_sample = [0.0_f64; 4];
        if master_valid {
            sample_clamped(
                master_row,
                remap.master_width,
                remap.master_height,
                4,
                point.master_x,
                point.master_y,
                &mut master_sample,
            );
        }
        if slave_valid {
            sample_clamped(
                slave_row,
                remap.slave_width,
                remap.slave_height,
                4,
                point.slave_x,
                point.slave_y,
                &mut slave_sample,
            );
        }

        if blend.mode == BlendMode::EqualWeightsWithMask {
            // 每路 RGB 先乘各自 alpha 再等权；输出 alpha 是两路 alpha 的乘积。这条规则来自
            // 1.1.45 metallib 的数值探针，不是推导出来的。
            let slave_alpha = if slave_valid {
                slave_sample[3] / RGBA16_MAXIMUM
            } else {
                0.0
            };
            let master_alpha = if master_valid {
                master_sample[3] / RGBA16_MAXIMUM
            } else {
                0.0
            };
            for channel in 0..3 {
                destination[channel] = quantize_rgba16(
                    0.5 * (slave_sample[channel] * blend.slave_gain * slave_alpha
                        + master_sample[channel] * blend.master_gain * master_alpha),
                );
            }
            destination[3] = quantize_rgba16(slave_alpha * master_alpha * RGBA16_MAXIMUM);
            continue;
        }

        let mut master_weight = if master_valid { 1.0 } else { 0.0 };
        if master_valid && slave_valid {
            master_weight = linear_master_weight(remap, blend, point, index)?;
        }
        let slave_weight = if slave_valid {
            1.0 - master_weight
        } else {
            0.0
        };
        for channel in 0..3 {
            destination[channel] = quantize_rgba16(
                master_sample[channel] * blend.master_gain * master_weight
                    + slave_sample[channel] * blend.slave_gain * slave_weight,
            );
        }
        // Studio 的不带掩码线性融合把有效像素的 alpha 固定为满值。
        destination[3] = u16::MAX;
    }
    Ok(output)
}

/// 按权重把两眼合成一幅 RGBA8。与 RGBA16 那支逻辑逐字相同，只差元素类型与量化上限。
///
/// **只做线性模式。** multiband 与 AI-color 不在这里实现——它们已经在
/// [`crate::multiband`] 里，调用方用 [`render_remap_views`] warp 出两张图再交给那边即可。
/// 在这里再包一层会把"编排"与"算法"重新缝回一个函数，而那正是旧实现里
/// `applyPanoramaRemap` 变成三百行的原因。这条组合路径与旧的融合实现逐字节相同。
///
/// # Errors
///
/// 视图非法时透传其错误；两眼格式不同、尺寸与表不一致、增益或边界或 seam 行无效、表含
/// 非有限权重时返回 [`ErrorCode::InvalidArgument`]；非线性模式或不是交错 unorm8 返回
/// [`ErrorCode::Unsupported`]；高度超出 `i32` 返回 [`ErrorCode::OutOfBounds`]。
#[expect(clippy::manual_midpoint, reason = "逐字保留 0.5 * (a + b) 的求值顺序")]
pub fn blend_remap(
    master: &ImageSpan<'_>,
    slave: &ImageSpan<'_>,
    remap: &PanoramaRemap,
    blend: &BlendOptions,
) -> Result<ImageBuffer> {
    validate_unorm8_pair(master, slave, remap)?;
    validate_blend(remap, blend)?;
    let channels = bytes_per_pixel(master.descriptor.sample, master.descriptor.channels);
    if master.descriptor.sample != SampleType::Unorm8 || channels == 0 || channels > 4 {
        return Err(error(
            ErrorCode::Unsupported,
            "remap 的 8 位融合只支持交错的 unorm8",
        ));
    }

    let mut output = ImageBuffer::allocate(output_descriptor(master, remap)?)?;
    let color_channels = channels.min(3);

    let master_row = |y: usize| master.row(y);
    let slave_row = |y: usize| slave.row(y);
    for (index, (point, destination)) in remap
        .points
        .iter()
        .zip(output.pixels.chunks_exact_mut(channels))
        .enumerate()
    {
        let master_valid = (point.valid & MASTER_VALID) != 0;
        let slave_valid = (point.valid & SLAVE_VALID) != 0;
        if !master_valid && !slave_valid {
            continue;
        }

        let mut master_sample = [0.0_f64; 4];
        let mut slave_sample = [0.0_f64; 4];
        if master_valid {
            sample_clamped(
                master_row,
                remap.master_width,
                remap.master_height,
                channels,
                point.master_x,
                point.master_y,
                &mut master_sample,
            );
        }
        if slave_valid {
            sample_clamped(
                slave_row,
                remap.slave_width,
                remap.slave_height,
                channels,
                point.slave_x,
                point.slave_y,
                &mut slave_sample,
            );
        }

        if blend.mode == BlendMode::EqualWeightsWithMask {
            let slave_alpha = if slave_valid {
                slave_sample[3] / 255.0
            } else {
                0.0
            };
            let master_alpha = if master_valid {
                master_sample[3] / 255.0
            } else {
                0.0
            };
            for channel in 0..color_channels {
                destination[channel] = quantize_unorm8(
                    0.5 * (slave_sample[channel] * blend.slave_gain * slave_alpha
                        + master_sample[channel] * blend.master_gain * master_alpha),
                );
            }
            if channels == 4 {
                destination[3] = quantize_unorm8(slave_alpha * master_alpha * 255.0);
            }
            continue;
        }

        let mut master_weight = if master_valid { 1.0 } else { 0.0 };
        if master_valid && slave_valid {
            master_weight = linear_master_weight(remap, blend, point, index)?;
        }
        let slave_weight = if slave_valid {
            1.0 - master_weight
        } else {
            0.0
        };
        for channel in 0..color_channels {
            destination[channel] = quantize_unorm8(
                master_sample[channel] * blend.master_gain * master_weight
                    + slave_sample[channel] * blend.slave_gain * slave_weight,
            );
        }
        if channels == 4 {
            destination[3] = 255;
        }
    }
    Ok(output)
}

/// DJI 的外参旋转。pitch/yaw/roll 以**度**为单位，矩阵按行主序返回。
///
/// 这不是通用的欧拉角转换：轴序与符号是 DJI 的约定，换一种同样"正确"的约定会让两眼的
/// 投影整体偏转，而那不报错。
#[must_use]
pub fn dji_extrinsic_rotation(pitch_degrees: f64, yaw_degrees: f64, roll_degrees: f64) -> Matrix3 {
    let pitch = pitch_degrees * DEGREES_TO_RADIANS;
    let yaw = yaw_degrees * DEGREES_TO_RADIANS;
    let roll = roll_degrees * DEGREES_TO_RADIANS;
    let cp = pitch.cos();
    let sp = pitch.sin();
    let cy = yaw.cos();
    let sy = yaw.sin();
    let cr = roll.cos();
    let sr = roll.sin();

    Matrix3 {
        rows: [
            [cy * cr, sy * sp - cy * sr * cp, cy * sr * sp + sy * cp],
            [sr, cr * cp, -cr * sp],
            [-sy * cr, sy * sr * cp + cy * sp, -sy * sr * sp + cy * cp],
        ],
    }
}

/// 同一个旋转的四元数形式。**不是**"顺手加的便利函数"：`ViewHold` 那条链全程用四元数，
/// 而矩阵→四元数的转换带自己的分支与归一化（见 [`crate::quaternion_slerp`]），在外面
/// 临时拼一遍很容易用上 Core 的归一化，那与这条链的其余部分不逐位一致。
#[must_use]
pub fn dji_extrinsic_quaternion(
    pitch_degrees: f64,
    yaw_degrees: f64,
    roll_degrees: f64,
) -> Quaternion {
    quaternion_from_rotation_matrix(&dji_extrinsic_rotation(
        pitch_degrees,
        yaw_degrees,
        roll_degrees,
    ))
}

/// 全景射线 → 某一眼的源像素坐标。
///
/// 越界时返回 outOfBounds——**不夹取**。夹取会让视场之外的方向贴到鱼眼边缘，在两眼交界
/// 处糊出一圈拉伸的纹理。
///
/// # Errors
///
/// 投影失败时透传其错误；结果非有限或落在源图之外返回 [`ErrorCode::OutOfBounds`]。
pub fn remap_camera_coordinate(
    camera: &LensCalibration,
    panorama_to_raw: &Matrix3,
    panorama_ray: Vector3,
    source_width: usize,
    source_height: usize,
) -> Result<Vector2> {
    let raw_ray = panorama_to_raw.apply(panorama_ray);
    let coordinate = if camera.xi.abs() > 1.0e-6 {
        // UnifiedCentral5 (Mei 统一球面中心相机模型)：与 `pano_mesh::project_unified_central5` 一致。
        let norm = (raw_ray.x * raw_ray.x + raw_ray.y * raw_ray.y + raw_ray.z * raw_ray.z).sqrt();
        if !norm.is_finite() || norm <= 1.0e-12 {
            return Err(error(ErrorCode::OutOfBounds, "投影射线退化为零向量"));
        }
        let ux = raw_ray.x / norm;
        let uy = raw_ray.y / norm;
        let uz = raw_ray.z / norm;
        let denom = camera.xi + uz;
        if !denom.is_finite() || denom <= 0.0 {
            return Err(error(ErrorCode::OutOfBounds, "射线落在统一球面模型背面"));
        }
        let x = ux / denom;
        let y = uy / denom;
        let r2 = x * x + y * y;
        let mut fr = 1.0_f64;
        let mut power = r2;
        let r_cnt = usize::from(camera.radial_count).min(camera.radial.len());
        for &k in &camera.radial[..r_cnt] {
            fr += k * power;
            power *= r2;
        }
        let p0 = if camera.tangential_count >= 1 {
            camera.tangential[0]
        } else {
            0.0
        };
        let p1 = if camera.tangential_count >= 2 {
            camera.tangential[1]
        } else {
            0.0
        };
        let xd = fr * x + 2.0 * p0 * x * y + p1 * (r2 + 2.0 * x * x);
        let yd = fr * y + p0 * (r2 + 2.0 * y * y) + 2.0 * p1 * x * y;
        Vector2 {
            x: camera.fx * xd + camera.cx,
            y: camera.fy * yd + camera.cy,
        }
    } else {
        project_f_theta(&to_f_theta(camera), raw_ray, 1.0)?
    };

    // C++ 的 size_t 减法在尺寸为 0 时回绕；这里用 wrapping_sub 保持同一语义。
    let source_last_x = source_width.wrapping_sub(1) as f64;
    let source_last_y = source_height.wrapping_sub(1) as f64;
    // 标定尺寸为 0 或 1 时退回源图尺寸：那表示这份标定没有记录自己的分辨率，按源图算等于
    // "标定就是在这个分辨率上做的"。
    let calibration_width = if camera.image_width > 1 {
        f64::from(camera.image_width - 1)
    } else {
        source_last_x
    };
    let calibration_height = if camera.image_height > 1 {
        f64::from(camera.image_height - 1)
    } else {
        source_last_y
    };
    let width_scale = if source_width > 1 {
        source_last_x / calibration_width
    } else {
        1.0
    };
    let height_scale = if source_height > 1 {
        source_last_y / calibration_height
    } else {
        1.0
    };
    let scaled = Vector2 {
        x: coordinate.x * width_scale,
        y: coordinate.y * height_scale,
    };
    if !scaled.x.is_finite()
        || !scaled.y.is_finite()
        || scaled.x < 0.0
        || scaled.y < 0.0
        || scaled.x > source_last_x
        || scaled.y > source_last_y
    {
        return Err(error(
            ErrorCode::OutOfBounds,
            "投影出的鱼眼坐标落在源图之外",
        ));
    }
    Ok(scaled)
}

#[expect(
    clippy::neg_cmp_op_on_partial_ord,
    reason = "NaN 必须落进拒绝分支，与 C++ 的 !(x >= y) 一致"
)]
fn validate_remap_inputs(
    calibration: &DualLensCalibration,
    source: [usize; 4],
    options: &RemapOptions,
    view_hold: &ViewHoldOptions,
) -> Status {
    let [master_width, master_height, slave_width, slave_height] = source;
    if master_width < 2
        || master_height < 2
        || slave_width < 2
        || slave_height < 2
        || options.output_width == 0
        || options.output_height == 0
    {
        return Err(error(
            ErrorCode::InvalidArgument,
            "源图与输出全景的尺寸必须非空",
        ));
    }
    if !(options.master_overlap_begin >= 0.0)
        || !(options.master_overlap_end <= 1.0)
        || !(options.master_overlap_begin < options.master_overlap_end)
    {
        return Err(error(
            ErrorCode::InvalidArgument,
            "重叠区必须满足 0 <= begin < end <= 1",
        ));
    }
    if !(calibration.master.fx > 0.0)
        || !(calibration.master.fy > 0.0)
        || !(calibration.slave.fx > 0.0)
        || !(calibration.slave.fy > 0.0)
    {
        return Err(error(
            ErrorCode::InvalidArgument,
            "两颗相机的标定都需要正的焦距",
        ));
    }
    if options.output_width > usize::MAX / options.output_height
        || options.output_height > i32::MAX as usize
    {
        return Err(error(ErrorCode::OutOfBounds, "全景 remap 的尺寸溢出"));
    }
    if view_hold.enabled {
        if view_hold.current_imu_to_world.is_empty()
            || !finite_quaternion(&view_hold.reference_imu_to_world)
            || !finite_quaternion(&view_hold.panorama_to_imu)
        {
            return Err(error(
                ErrorCode::InvalidArgument,
                "ViewHold 需要有效的参考/当前姿态与 panoramaToImu",
            ));
        }
        if !view_hold.current_imu_to_world.iter().all(finite_quaternion) {
            return Err(error(
                ErrorCode::InvalidArgument,
                "ViewHold 的姿态流含无效四元数",
            ));
        }
    }
    Ok(())
}

/// 建全景 remap 表。
///
/// # Errors
///
/// 尺寸为空、重叠区或焦距非法、`ViewHold` 姿态无效时返回 [`ErrorCode::InvalidArgument`]；
/// 尺寸溢出返回 [`ErrorCode::OutOfBounds`]；经纬射线计算失败时透传其错误。
pub fn build_panorama_remap(
    calibration: &DualLensCalibration,
    master_width: usize,
    master_height: usize,
    slave_width: usize,
    slave_height: usize,
    options: &RemapOptions,
    view_hold: &ViewHoldOptions,
) -> Result<PanoramaRemap> {
    validate_remap_inputs(
        calibration,
        [master_width, master_height, slave_width, slave_height],
        options,
        view_hold,
    )?;

    let width = options.output_width;
    let height = options.output_height;
    let mut output = PanoramaRemap {
        output_width: width,
        output_height: height,
        master_width,
        master_height,
        slave_width,
        slave_height,
        points: vec![RemapPoint::default(); width * height],
        // 初值是"整列都没有有效像素"时的答案：slave 的边界在末行，master 在首行。
        slave_last_valid_row: vec![(height - 1) as i32; width],
        master_first_valid_row: vec![0; width],
    };

    let master_panorama_to_raw = dji_extrinsic_rotation(
        calibration.master.pitch,
        calibration.master.yaw,
        calibration.master.roll,
    );
    let slave_panorama_to_raw = dji_extrinsic_rotation(
        calibration.slave.pitch,
        calibration.slave.yaw,
        calibration.slave.roll,
    );
    let reference_panorama_to_world = if view_hold.enabled {
        normalized_for_dji_view_hold(
            &view_hold
                .reference_imu_to_world
                .multiplied(view_hold.panorama_to_imu),
        )
    } else {
        Quaternion::default()
    };

    for (y, row) in output.points.chunks_exact_mut(width).enumerate() {
        let vertical = (y as f64 + 0.5) / height as f64;
        let mut output_to_current = Quaternion::default();
        if view_hold.enabled {
            let current_imu_to_world = view_hold_attitude_for_row(view_hold, y, height);
            let current_panorama_to_world = normalized_for_dji_view_hold(
                &current_imu_to_world.multiplied(view_hold.panorama_to_imu),
            );
            output_to_current = normalized_for_dji_view_hold(
                &inverse_for_dji_view_hold(&current_panorama_to_world)
                    .multiplied(reference_panorama_to_world),
            );
        }

        for (x, point) in row.iter_mut().enumerate() {
            let mut ray = equirectangular_ray(x as u32, y as u32, width as u32, height as u32)?;
            // DJI 版，不是 Core 的 `Quaternion::rotate()`——那条不归一化、对角线的结合也
            // 不同。见 quaternion_slerp。
            if view_hold.enabled {
                ray = rotate_dji_compatible(&output_to_current, ray);
            }

            if vertical >= options.master_overlap_begin
                && let Ok(coordinate) = remap_camera_coordinate(
                    &calibration.master,
                    &master_panorama_to_raw,
                    ray,
                    master_width,
                    master_height,
                )
            {
                point.master_x = coordinate.x as f32;
                point.master_y = coordinate.y as f32;
                point.valid |= MASTER_VALID;
            }
            if vertical <= options.master_overlap_end
                && let Ok(coordinate) = remap_camera_coordinate(
                    &calibration.slave,
                    &slave_panorama_to_raw,
                    ray,
                    slave_width,
                    slave_height,
                )
            {
                point.slave_x = coordinate.x as f32;
                point.slave_y = coordinate.y as f32;
                point.valid |= SLAVE_VALID;
            }

            // 第一轮只处理"只有 master"的像素。两眼都有效的要等整列扫完。
            point.master_weight =
                if (point.valid & MASTER_VALID) != 0 && (point.valid & SLAVE_VALID) == 0 {
                    1.0
                } else {
                    0.0
                };
        }
    }

    // 逐列的有效行边界。**两个方向相反**，对应 initSelfiStickMaskInfoShader：slave 是上方
    // 的 seam，从底向顶搜；master 是下方的，从顶向底搜。
    for x in 0..width {
        if let Some(y) = (0..height)
            .rev()
            .find(|&y| (output.points[y * width + x].valid & SLAVE_VALID) != 0)
        {
            output.slave_last_valid_row[x] = y as i32;
        }
        if let Some(y) =
            (0..height).find(|&y| (output.points[y * width + x].valid & MASTER_VALID) != 0)
        {
            output.master_first_valid_row[x] = y as i32;
        }
        // 第二轮：两眼都有效的像素按整列的边界取线性权重。
        let slave_last = output.slave_last_valid_row[x];
        let master_first = output.master_first_valid_row[x];
        for y in 0..height {
            let point = &mut output.points[y * width + x];
            if point.valid == (MASTER_VALID | SLAVE_VALID) {
                point.master_weight =
                    novel_linear_master_weight(slave_last, master_first, height, y);
            }
        }
    }
    Ok(output)
}
