// SPDX-License-Identifier: LicenseRef-Proprietary

//! 经纬全景域的 ViewHold：把逐行（或逐切片）的姿态差折算成一张反向采样表。
//!
//! `ViewHold` 的作用是让画面"锁住"参考时刻的朝向：相机在曝光期间转了，输出仍按参考姿态
//! 取景。滚动快门下**每一行的姿态都不同**，所以它必须是逐行的——按整帧一个姿态处理会在
//! 快速转动时留下剪切形变，而那不报错。
//!
//! ## 坐标表与采样分开
//!
//! [`build_view_hold_map`] 只产出浮点源坐标，[`apply_view_hold_map`] /
//! [`apply_view_hold_map_rgba16`] 才采样。同一帧的 8 位与 16 位两条路共用一张表——姿态
//! warp 只算一次。合在一起写会让位深不同的两条路各算一遍同样的三角函数。
//!
//! ## 两种样本布局，语义不同
//!
//! - [`ViewHoldSampleLayout::NormalizedEndpoints`]：首尾样本对应画面归一化坐标 0 与 1，
//!   中间线性插值。
//! - [`ViewHoldSampleLayout::SliceCenters`]：第 i 个样本对应第 i 个等分切片的**中心**。
//!   样本数等于输出高度时，第 y 行直接取第 y 个样本，不再二次插值。那条捷径当前**在
//!   数值上是冗余的**——但它是第二道保险，理由见 [`view_hold_attitude_for_row`]。
//!
//! ## 水平循环、垂直夹取
//!
//! 经纬图在经度方向是环形的，所以 x 采样要循环；纬度方向没有环形可言，超出就夹到首末
//! 行。用同一种处理会让极点附近的像素从另一极取样。
//!
//! C++ 源文件没有关闭浮点收缩，本模块允许最低有效位级别的差异；运算顺序与中间类型仍与
//! C++ 一致。

use core::f64::consts::PI;

use pano_contracts::{SampleType, bytes_per_pixel};
use pano_core::math::Quaternion;
use pano_core::{Error, ErrorCode, Result, Status, domain};
use pano_provider_host::image16::{Rgba16Buffer, Rgba16Span};
use pano_provider_host::{ImageBuffer, ImageSpan};

use crate::projection::equirectangular_ray;
use crate::quaternion_slerp::{
    inverse_for_dji_view_hold, normalized_for_dji_view_hold, rotate_dji_compatible,
    slerp_dji_compatible,
};

/// 姿态样本在画面纵向上的布局。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ViewHoldSampleLayout {
    /// 首尾样本对应画面归一化坐标 0 与 1，中间线性插值。
    #[default]
    NormalizedEndpoints,
    /// 第 i 个样本对应第 i 个等分切片的中心。
    SliceCenters,
}

/// `ViewHold` 的输入。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ViewHoldOptions {
    /// 是否启用。
    pub enabled: bool,
    /// 参考时刻的 IMU → 世界姿态。
    pub reference_imu_to_world: Quaternion,
    /// 逐行或逐切片的当前姿态。为空且 `enabled` 时是错误，不是"退化成不启用"。
    pub current_imu_to_world: Vec<Quaternion>,
    /// 全景 → IMU 的外参。
    pub panorama_to_imu: Quaternion,
    /// DNG 的扫描方向决定按时间排列的样本是从底到顶还是从顶到底。
    pub reverse_scan: bool,
    /// 样本布局。
    pub sample_layout: ViewHoldSampleLayout,
}

/// 源全景的浮点像素坐标。
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ViewHoldSourceCoordinate {
    /// 列坐标。
    pub x: f32,
    /// 行坐标。
    pub y: f32,
}

/// 反向采样表。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ViewHoldMap {
    /// 宽。
    pub width: usize,
    /// 高。
    pub height: usize,
    /// 行主序的源坐标，`width * height` 项。
    pub source_coordinates: Vec<ViewHoldSourceCoordinate>,
}

fn finite_quaternion(value: &Quaternion) -> bool {
    value.x.is_finite() && value.y.is_finite() && value.z.is_finite() && value.w.is_finite()
}

/// 给定行取到的姿态。导出是为了让对照能单独钉住"切片中心不再二次插值"这条。
///
/// 等高切片（[`ViewHoldSampleLayout::SliceCenters`] 且样本数等于行数）不经过浮点坐标
/// 换算，输出行直接取同索引的姿态。**这条捷径当前是冗余的，但不能因此删掉**：
/// `(row + 0.5) / n * n - 0.5` 并不精确落回 `row`，差的那点恰好被
/// [`slerp_dji_compatible`] 里的 `f32` 插值参数吸收，于是插值退化成取端点、与捷径同解。
/// 单独去掉捷径不出错，单独把 slerp 的 `t` 改成 `f64` 会出错，两者同时改则一定出错
/// ——捷径是这条链上的第二道保险，删掉它等于把安全边界押在 slerp 永远用 float 上。
///
/// C++ 对空样本或越界行号是未定义行为；这里返回恒等旋转。
#[must_use]
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "逐位复刻 C++ 的 double/size_t 转换；样本位置已夹到非负"
)]
pub fn view_hold_attitude_for_row(
    options: &ViewHoldOptions,
    row: usize,
    row_count: usize,
) -> Quaternion {
    let samples = &options.current_imu_to_world;
    if samples.len() == 1 {
        return normalized_for_dji_view_hold(&samples[0]);
    }
    if samples.is_empty() {
        return Quaternion::IDENTITY;
    }

    if options.sample_layout == ViewHoldSampleLayout::SliceCenters && samples.len() == row_count {
        let sample = if options.reverse_scan {
            row_count.wrapping_sub(1).wrapping_sub(row)
        } else {
            row
        };
        return samples
            .get(sample)
            .map_or(Quaternion::IDENTITY, normalized_for_dji_view_hold);
    }

    let mut position = (row as f64 + 0.5) / row_count as f64;
    if options.reverse_scan {
        position = 1.0 - position;
    }
    let last = samples.len() - 1;
    let sample_position = if options.sample_layout == ViewHoldSampleLayout::SliceCenters {
        // 样本数与输出高度不同时仍按切片中心对齐，不引入半行偏移。
        position * samples.len() as f64 - 0.5
    } else {
        position * last as f64
    };
    let sample_position = sample_position.clamp(0.0, last as f64);
    let first = sample_position.floor() as usize;
    let second = (first + 1).min(last);
    match (samples.get(first), samples.get(second)) {
        (Some(a), Some(b)) => slerp_dji_compatible(a, b, sample_position - first as f64),
        _ => Quaternion::IDENTITY,
    }
}

/// 建反向采样表。
///
/// `enabled` 为 false 时表是恒等的——仍然产出，因为调用方按同一条路径走，少一个分支。
///
/// # Errors
///
/// 尺寸为空或溢出、启用时姿态流为空或任一四元数非有限时返回
/// [`ErrorCode::InvalidArgument`]；等距柱状射线的错误透传。
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "逐位复刻 C++ 的 double/float/uint32_t 转换"
)]
pub fn build_view_hold_map(
    width: usize,
    height: usize,
    view_hold: &ViewHoldOptions,
) -> Result<ViewHoldMap> {
    if width == 0
        || height == 0
        || width > i64::MAX.unsigned_abs() as usize
        || width > usize::MAX / height
    {
        return Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::InvalidArgument,
            "ViewHold 坐标表的尺寸为空或溢出",
        ));
    }
    if view_hold.enabled {
        // 启用却没有姿态流是错误，不是"退化成不启用"——后者会让一次配置失误静默地变成
        // "没做稳定"，而画面看起来只是抖。
        if view_hold.current_imu_to_world.is_empty()
            || !finite_quaternion(&view_hold.reference_imu_to_world)
            || !finite_quaternion(&view_hold.panorama_to_imu)
        {
            return Err(Error::new(
                domain::CONTRACTS,
                ErrorCode::InvalidArgument,
                "ViewHold 需要有效的参考/当前姿态与 panoramaToImu",
            ));
        }
        if !view_hold.current_imu_to_world.iter().all(finite_quaternion) {
            return Err(Error::new(
                domain::CONTRACTS,
                ErrorCode::InvalidArgument,
                "ViewHold 的姿态流含无效四元数",
            ));
        }
    }

    let mut source_coordinates = vec![ViewHoldSourceCoordinate::default(); width * height];
    let reference_panorama_to_world = if view_hold.enabled {
        normalized_for_dji_view_hold(
            &view_hold
                .reference_imu_to_world
                .multiplied(view_hold.panorama_to_imu),
        )
    } else {
        Quaternion::IDENTITY
    };
    let width_scale = width as f64 / (2.0 * PI);
    let height_scale = height as f64 / PI;
    let last_row = (height - 1) as f64;

    for (y, row) in source_coordinates.chunks_exact_mut(width).enumerate() {
        let mut output_to_current = Quaternion::IDENTITY;
        if view_hold.enabled {
            let current = view_hold_attitude_for_row(view_hold, y, height);
            let current_panorama_to_world =
                normalized_for_dji_view_hold(&current.multiplied(view_hold.panorama_to_imu));
            // 单位四元数的逆即共轭。归一化一律用 DJI 版：这条链上混用两种写法会让姿态在
            // 最后一两位漂开，而长序列上会累积。
            output_to_current = normalized_for_dji_view_hold(
                &inverse_for_dji_view_hold(&current_panorama_to_world)
                    .multiplied(reference_panorama_to_world),
            );
        }
        for (x, coordinate) in row.iter_mut().enumerate() {
            let mut direction =
                equirectangular_ray(x as u32, y as u32, width as u32, height as u32)?;
            // 用 DJI 版而不是 core 的 `Quaternion::rotate`：那条不归一化、对角线的结合也
            // 不同，实测已归一化输入上仍有约 74% 逐位不同。
            if view_hold.enabled {
                direction = rotate_dji_compatible(&output_to_current, direction);
            }
            let longitude = direction.x.atan2(direction.z);
            let latitude = direction.y.atan2(direction.x.hypot(direction.z));
            let source_x = (longitude + PI) * width_scale - 0.5;
            // 纬度方向夹取，经度方向**不夹**——采样时循环。夹了会让接近 ±π 的像素统统
            // 贴到同一列。
            let source_y = ((latitude + 0.5 * PI) * height_scale - 0.5).clamp(0.0, last_row);
            *coordinate = ViewHoldSourceCoordinate {
                x: source_x as f32,
                y: source_y as f32,
            };
        }
    }
    Ok(ViewHoldMap {
        width,
        height,
        source_coordinates,
    })
}

/// 采样表的公共校验。
///
/// x 允许到 -0.501 是因为经度方向循环采样——最左一列的左邻居在图像右端，坐标可以落在
/// -0.5 附近。y 不允许越界：纬度方向没有环形可言。
#[expect(
    clippy::cast_precision_loss,
    reason = "逐位复刻 C++ 的 static_cast<float>"
)]
fn validate_map(map: &ViewHoldMap, source_width: usize, source_height: usize) -> Status {
    if source_width != map.width
        || source_height != map.height
        || map.width == 0
        || map.height == 0
        || map.width > i64::MAX.unsigned_abs() as usize
        || map.width > usize::MAX / map.height
        || map.source_coordinates.len() != map.width * map.height
    {
        return Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::InvalidArgument,
            "ViewHold 采样表与源图的尺寸或项目数不一致",
        ));
    }
    let max_x = map.width as f32 - 0.499;
    let max_y = (map.height - 1) as f32;
    let out_of_range = map.source_coordinates.iter().any(|coordinate| {
        !coordinate.x.is_finite()
            || !coordinate.y.is_finite()
            || coordinate.x < -0.501
            || coordinate.x > max_x
            || coordinate.y < 0.0
            || coordinate.y > max_y
    });
    if out_of_range {
        return Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::InvalidArgument,
            "ViewHold 采样表含非有限或越界的坐标",
        ));
    }
    Ok(())
}

/// 双线性采样：x 循环、y 夹取。**在 double 上做**，最后一步才量化。
///
/// `row(y)` 返回第 `y` 行起的元素；每像素 `channels` 个元素。
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    reason = "逐位复刻 C++ 的 double/int64/size_t 转换；取模结果非负"
)]
fn sample_bilinear<'a, T, F>(
    row: F,
    channels: usize,
    width: usize,
    height: usize,
    coordinate: ViewHoldSourceCoordinate,
    output: &mut [f64; 4],
) where
    T: Copy + Into<f64> + 'a,
    F: Fn(usize) -> &'a [T],
{
    let source_x = f64::from(coordinate.x);
    let source_y = f64::from(coordinate.y).clamp(0.0, (height - 1) as f64);
    let x_floor = source_x.floor();
    let signed_x = x_floor as i64;
    let signed_width = width as i64;
    // **两次取模**：对负数取余得到负值，一次取模会得到负下标。
    let x0 = (((signed_x % signed_width) + signed_width) % signed_width) as usize;
    let x1 = (x0 + 1) % width;
    let y0 = source_y.floor() as usize;
    // 这个 min 是**内存安全**的守卫，不是数值上的：source_y 已夹到 [0, height-1]，y0 落在
    // 末行时 ty 恒为 0，第二行的权重是零；去掉它读的是越出缓冲的一行。
    let y1 = (y0 + 1).min(height - 1);
    let tx = source_x - x_floor;
    let ty = source_y - y0 as f64;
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

/// 按采样表重采样 8 位交错图像。
///
/// 采样在 `f64` 上做、最后一步才量化（半值远离零舍入），中途落回 8 位会在双线性权重上
/// 丢精度。采样表在这里**再校验一遍**（有限、在界内）：表是上一步产出的，理论上不会
/// 越界；但这个入口是公开的，调用方可能自己拼一张表。
///
/// 两通道（`Rg`）的处理与 C++ 不同：C++ 在这种情况下落到四通道分支，按每像素 4 字节
/// 读取（越界读，未定义行为）；这里按每像素 2 字节采样。
///
/// # Errors
///
/// 源视图非法时透传其错误；采样表与源图不一致或含越界坐标时返回
/// [`ErrorCode::InvalidArgument`]；不是交错的 `unorm8`（1..=4 字节每像素）时返回
/// [`ErrorCode::Unsupported`]。
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "std::lround 后的值已夹到 [0, 255]"
)]
pub fn apply_view_hold_map(source: &ImageSpan<'_>, map: &ViewHoldMap) -> Result<ImageBuffer> {
    source.validate()?;
    validate_map(
        map,
        source.descriptor.width as usize,
        source.descriptor.height as usize,
    )?;
    let mut output = ImageBuffer::allocate(source.descriptor)?;
    // 只支持交错的 unorm8。平面格式没有单一的"每像素字节数"，在这条路径上也没有意义
    // ——ViewHold 重采样是逐像素的。
    let channels = bytes_per_pixel(source.descriptor.sample, source.descriptor.channels);
    if source.descriptor.sample != SampleType::Unorm8 || channels == 0 || channels > 4 {
        return Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::Unsupported,
            "ViewHold 的 8 位重采样只支持交错的 unorm8",
        ));
    }
    let mut sampled = [0.0_f64; 4];
    let row = |y: usize| source.row(y);
    for (&coordinate, destination) in map
        .source_coordinates
        .iter()
        .zip(output.pixels.chunks_exact_mut(channels))
    {
        sample_bilinear(
            row,
            channels,
            map.width,
            map.height,
            coordinate,
            &mut sampled,
        );
        for (value, &sample) in destination.iter_mut().zip(&sampled) {
            *value = sample.clamp(0.0, 255.0).round() as u8;
        }
    }
    Ok(output)
}

/// 按采样表重采样 RGBA16 图像。逻辑与 [`apply_view_hold_map`] 逐字相同，只差元素类型与
/// 量化上限。
///
/// C++ 不校验源视图（裸指针无法校验）；这里在采样表校验之后额外校验源视图。
///
/// # Errors
///
/// 采样表与源图不一致或含越界坐标时返回 [`ErrorCode::InvalidArgument`]；源视图非法或
/// 分配失败时透传其错误。
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "std::lround 后的值已夹到 [0, 65535]"
)]
pub fn apply_view_hold_map_rgba16(
    source: &Rgba16Span<'_>,
    map: &ViewHoldMap,
) -> Result<Rgba16Buffer> {
    validate_map(map, source.width, source.height)?;
    source.validate()?;
    let mut output = Rgba16Buffer::allocate(source.width, source.height)?;
    let mut sampled = [0.0_f64; 4];
    // 行跨度以字节计，校验已保证它按 16 位对齐。
    let stride = source.row_stride / 2;
    let row = |y: usize| &source.data[y * stride..];
    for (&coordinate, destination) in map
        .source_coordinates
        .iter()
        .zip(output.pixels.chunks_exact_mut(4))
    {
        sample_bilinear(row, 4, map.width, map.height, coordinate, &mut sampled);
        for (value, &sample) in destination.iter_mut().zip(&sampled) {
            *value = sample.clamp(0.0, 65535.0).round() as u16;
        }
    }
    Ok(output)
}
