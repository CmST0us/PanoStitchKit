// SPDX-License-Identifier: LicenseRef-Proprietary

//! 归一化坐标的双线性重采样。
//!
//! ONNX 的 `GridSample`、Core ML MIL 的 `resample`、torch 的 `grid_sample` 是同一个算子。
//! RK3588 的 librknnrt 没有它的 CPU 实现，所以这条路上它必须由我们自己算。
//!
//! ## 四条约定，每一条都会改变结果而都不会报错
//!
//! 1. **坐标是 xy 序**，不是 yx：`coordinates[..., 0]` 是横向。
//! 2. **归一到 [-1, 1]**。
//! 3. `align_corners` 决定 [-1,1] 映到哪里：为真时映到 `[0, n-1]`，为假时映到
//!    `[-0.5, n-0.5]`（half-pixel）。
//! 4. **越界怎么办有三种**：零填充（ONNX 默认）、夹取、镜像。三种的结果都不同。
//!
//! 张量是 planar `[1, C, H, W]` 的 `f32`。

use pano_core::{Error, ErrorCode, Result, Status, domain};

/// 越界的采样点怎么取。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum GridSamplePadding {
    /// 界外贡献 0（ONNX 的默认）。
    #[default]
    Zeros,
    /// 夹到最近的边缘像素。
    Border,
    /// 把坐标镜像折回界内。
    Reflection,
}

/// 采样选项。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct GridSampleOptions {
    /// 见模块文档第 3 条。
    pub align_corners: bool,
    /// 见模块文档第 4 条。
    pub padding: GridSamplePadding,
}

/// 归一化坐标 → 源坐标。
#[expect(
    clippy::manual_midpoint,
    reason = "求值次序与 C++ 逐字一致，`midpoint` 的实现会换一种舍入路径"
)]
fn source_coordinate(normalized: f64, extent: usize, align_corners: bool) -> f64 {
    let size = extent as f64;
    if align_corners {
        return (normalized + 1.0) / 2.0 * (size - 1.0);
    }
    ((normalized + 1.0) * size - 1.0) / 2.0
}

/// 把坐标镜像折回 [low, high]。周期是 2*(high-low)，折点在两端。
fn reflect(value: f64, low: f64, high: f64) -> f64 {
    if high <= low {
        return low;
    }
    let span = (high - low) * 2.0;
    let mut shifted = (value - low) % span;
    if shifted < 0.0 {
        shifted += span;
    }
    if shifted <= high - low {
        low + shifted
    } else {
        low + span - shifted
    }
}

/// 一批的数值规则。单张版与批量版共用这一份。
#[expect(clippy::too_many_arguments, reason = "张量几何逐项对应 C++ 入口")]
fn sample_one(
    source: &[f32],
    channels: usize,
    height: usize,
    width: usize,
    coordinates: &[f32],
    out_height: usize,
    out_width: usize,
    options: GridSampleOptions,
    destination: &mut [f32],
) {
    let zero_padding = options.padding == GridSamplePadding::Zeros;
    for row in 0..out_height {
        for column in 0..out_width {
            let at = (row * out_width + column) * 2;
            // 第 1 条：xy 序。
            let mut x = source_coordinate(f64::from(coordinates[at]), width, options.align_corners);
            let mut y = source_coordinate(
                f64::from(coordinates[at + 1]),
                height,
                options.align_corners,
            );
            if options.padding == GridSamplePadding::Reflection {
                // **先折坐标，再取邻居。**
                let (low_x, high_x, low_y, high_y) = if options.align_corners {
                    (0.0, width as f64 - 1.0, 0.0, height as f64 - 1.0)
                } else {
                    (-0.5, width as f64 - 0.5, -0.5, height as f64 - 0.5)
                };
                x = reflect(x, low_x, high_x);
                y = reflect(y, low_y, high_y);
            }
            let left_edge = x.floor();
            let top_edge = y.floor();
            let dx = x - left_edge;
            let dy = y - top_edge;
            let left = left_edge as i64;
            let top = top_edge as i64;
            // 第 4 条：四个邻居各自判界，越界的那个贡献 0——权重照算。
            let columns = [left, left + 1];
            let rows = [top, top + 1];
            let weights = [
                [(1.0 - dy) * (1.0 - dx), (1.0 - dy) * dx],
                [dy * (1.0 - dx), dy * dx],
            ];
            for channel in 0..channels {
                let plane = channel * height * width;
                let mut sum = 0.0f64;
                for vertical in 0..2 {
                    let sample_row = rows[vertical];
                    if zero_padding && (sample_row < 0 || sample_row >= height as i64) {
                        continue;
                    }
                    let clamped_row = sample_row.max(0).min(height as i64 - 1) as usize;
                    for horizontal in 0..2 {
                        let sample_column = columns[horizontal];
                        if zero_padding && (sample_column < 0 || sample_column >= width as i64) {
                            continue;
                        }
                        let weight = weights[vertical][horizontal];
                        if weight == 0.0 {
                            continue;
                        }
                        // border 与 reflection 都在这里夹取。
                        let clamped_column = sample_column.max(0).min(width as i64 - 1) as usize;
                        sum += weight
                            * f64::from(source[plane + clamped_row * width + clamped_column]);
                    }
                }
                destination[channel * out_height * out_width + row * out_width + column] =
                    sum as f32;
            }
        }
    }
}

fn non_zero() -> Error {
    Error::new(
        domain::PLATFORM,
        ErrorCode::InvalidArgument,
        "重采样的张量尺寸必须非零",
    )
}

/// `source` 是 `[1, channels, height, width]`，`coordinates` 是 `[1, out_height, out_width, 2]`，
/// 返回 `[1, channels, out_height, out_width]`。
///
/// # Errors
///
/// 尺寸为零或元素数不符时返回 [`ErrorCode::InvalidArgument`]。
#[expect(clippy::too_many_arguments, reason = "张量几何逐项对应 C++ 入口")]
pub fn grid_sample_bilinear(
    source: &[f32],
    channels: usize,
    height: usize,
    width: usize,
    coordinates: &[f32],
    out_height: usize,
    out_width: usize,
    options: GridSampleOptions,
) -> Result<Vec<f32>> {
    if channels == 0 || height == 0 || width == 0 || out_height == 0 || out_width == 0 {
        return Err(non_zero());
    }
    if source.len() != channels * height * width {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::InvalidArgument,
            "源张量的元素数与声明的 [1,C,H,W] 不符",
        ));
    }
    if coordinates.len() != out_height * out_width * 2 {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::InvalidArgument,
            "坐标张量的元素数与声明的 [1,H,W,2] 不符",
        ));
    }
    let mut output = vec![0.0f32; channels * out_height * out_width];
    sample_one(
        source,
        channels,
        height,
        width,
        coordinates,
        out_height,
        out_width,
        options,
        &mut output,
    );
    Ok(output)
}

/// 批量版，写进调用方给的缓冲。批之间互不影响，数值规则与单张版是同一份代码。
///
/// `source` 是 `[batch, channels, height, width]`，`coordinates` 是
/// `[batch, out_height, out_width, 2]`，`destination` 是 `[batch, channels, out_height, out_width]`。
///
/// # Errors
///
/// 尺寸为零或元素数不符时返回 [`ErrorCode::InvalidArgument`]。
#[expect(clippy::too_many_arguments, reason = "张量几何逐项对应 C++ 入口")]
pub fn grid_sample_bilinear_batch(
    source: &[f32],
    batch: usize,
    channels: usize,
    height: usize,
    width: usize,
    coordinates: &[f32],
    out_height: usize,
    out_width: usize,
    destination: &mut [f32],
    options: GridSampleOptions,
) -> Status {
    if batch == 0 || channels == 0 || height == 0 || width == 0 || out_height == 0 || out_width == 0
    {
        return Err(non_zero());
    }
    let source_stride = channels * height * width;
    let coordinate_stride = out_height * out_width * 2;
    let destination_stride = channels * out_height * out_width;
    if source.len() != batch * source_stride {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::InvalidArgument,
            "源张量的元素数与声明的 [N,C,H,W] 不符",
        ));
    }
    if coordinates.len() != batch * coordinate_stride {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::InvalidArgument,
            "坐标张量的元素数与声明的 [N,H,W,2] 不符",
        ));
    }
    if destination.len() != batch * destination_stride {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::InvalidArgument,
            "目标张量的元素数与声明的 [N,C,H,W] 不符",
        ));
    }
    for ((source, coordinates), destination) in source
        .chunks_exact(source_stride)
        .zip(coordinates.chunks_exact(coordinate_stride))
        .zip(destination.chunks_exact_mut(destination_stride))
    {
        sample_one(
            source,
            channels,
            height,
            width,
            coordinates,
            out_height,
            out_width,
            options,
            destination,
        );
    }
    Ok(())
}
