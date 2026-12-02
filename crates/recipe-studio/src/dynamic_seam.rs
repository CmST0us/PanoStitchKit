// SPDX-License-Identifier: LicenseRef-Proprietary

//! 动态接缝：掩码缩放与有状态的接缝求解。
//!
//! 接缝是全景图上两路交接的那条线。这里的求解器是**有状态**的：它把上一帧的接缝作为
//! 代价项之一，让接缝跨帧连续。没有这一项，静止画面下接缝也会在等代价的区域里来回跳。
//!
//! 三段纯函数（动态规划求解与两个放大）在 [`crate::seam`]，这里不重复。C++ 的
//! `dynamic_seam.cpp` 里另有一份逐字相同算法的定义（只是错误消息为英文），与
//! `seam.cpp` 中的定义同名同签名；Rust 版只保留 [`crate::seam`] 那一份。
//!
//! ## 浮点收缩
//!
//! C++ 源文件在文件顶部写了 `#pragma clang fp contract(off)`，覆盖整个文件，因此本
//! 模块逐位一致：显式的 `std::fma` 写成 `mul_add`，其余乘加保留各自的舍入。迁移时漏掉
//! 它，代价场会与参考实现差一个 ulp——接缝随之在等代价的区域里选到相邻的一行。

use pano_core::{Error, ErrorCode, Result, Status, domain};
use pano_provider_host::FlowSpan;

use crate::seam::find_horizontal_seam;

/// 开方前加上的小量，避免零运动处的导数发散。
const SQRT_EPSILON: f32 = 1.0e-6;
/// Studio 在裁剪缩放后的网格上检查上眼的纵向位移。
const EXTREME_VERTICAL_FLOW: f32 = 11.0;

fn invalid_argument(message: &str) -> Error {
    Error::new(domain::CONTRACTS, ErrorCode::InvalidArgument, message)
}

/// 单通道 8 位掩码视图。`row_stride` 以字节计。
#[derive(Clone, Copy, Debug, Default)]
pub struct MaskSpan<'a> {
    /// 掩码字节。
    pub data: &'a [u8],
    /// 宽。
    pub width: usize,
    /// 高。
    pub height: usize,
    /// 相邻行首的字节间距。
    pub row_stride: usize,
}

impl MaskSpan<'_> {
    /// 校验布局。
    ///
    /// 除 C++ 的空指针、空尺寸与行跨度检查外，还确认 `data` 覆盖到末行最后一个字节
    /// ——C++ 的裸指针无法检查这一条。
    ///
    /// # Errors
    ///
    /// 布局为空、不自洽或数据不足时返回 [`ErrorCode::InvalidArgument`]。
    pub fn validate(&self) -> Status {
        let required = self
            .row_stride
            .checked_mul(self.height.wrapping_sub(1))
            .and_then(|value| value.checked_add(self.width));
        let covered = required.is_some_and(|required| required <= self.data.len());
        if self.data.is_empty()
            || self.width == 0
            || self.height == 0
            || self.row_stride < self.width
            || !covered
        {
            return Err(invalid_argument("mask has an empty or inconsistent layout"));
        }
        Ok(())
    }
}

/// 从 Studio `PISFlowAi`/`PISFlowAi_Sep` 实例化的 `FastHorizontalSeamFinder` 中恢复
/// 的默认值。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DynamicSeamOptions {
    /// 裁剪起始行（含）。
    pub crop_y0: usize,
    /// 裁剪结束行（不含该行）。
    pub crop_y1: usize,
    /// 求解网格宽。
    pub seam_width: usize,
    /// 求解网格高。
    pub seam_height: usize,

    /// 偏离中心行的代价权重。
    pub center_weight: f32,
    /// 光流异常或无效区的附加惩罚。
    pub bad_flow_penalty: f32,
    /// 偏离上一帧接缝的代价权重。
    pub temporal_weight: f32,
    /// 时间项的距离归一化半径。
    pub temporal_radius: i32,
    /// 坏区掩码的纵向膨胀半径。
    pub bad_mask_dilation: i32,
    /// 动态规划的换行惩罚。
    pub step_penalty: f32,
    /// 无效区的代价。
    pub invalid_cost: f32,

    /// 纵向光流梯度的代价权重（恢复实现中硬编码的常量）。
    pub gradient_weight: f32,
    /// 纵向光流的归一化尺度。
    pub vertical_flow_scale: f32,
    /// 时间列权重的运动归一化尺度。
    pub temporal_flow_scale: f32,
    /// 时间列权重的下限。
    pub temporal_min_weight: f32,
    /// 时间列权重取均值的尾部比例。
    pub temporal_tail_fraction: f32,
    /// 光流差异的异常阈值。
    pub bad_flow_difference_threshold: f32,
    /// 光流梯度的异常阈值（参考实现计算了但未接入，见 [`DynamicSeamFinder::compute`]）。
    pub bad_flow_gradient_threshold: f32,
    /// 相邻两帧接缝每列允许的最大行变化。
    pub temporal_step_limit: i32,
}

impl Default for DynamicSeamOptions {
    fn default() -> Self {
        Self {
            crop_y0: 6,
            crop_y1: 42,
            seam_width: 120,
            seam_height: 36,
            center_weight: 0.15,
            bad_flow_penalty: 60.0,
            temporal_weight: 5.0,
            temporal_radius: 1,
            bad_mask_dilation: 2,
            step_penalty: 0.1,
            invalid_cost: 1_000_000.0,
            gradient_weight: 3.0,
            vertical_flow_scale: 7.0,
            temporal_flow_scale: 4.0,
            temporal_min_weight: 0.1,
            temporal_tail_fraction: 0.2,
            bad_flow_difference_threshold: 3000.0,
            bad_flow_gradient_threshold: 2.0,
            temporal_step_limit: 1,
        }
    }
}

/// 动态接缝的求解结果。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DynamicSeamResult {
    /// 接缝坐标位于输入光流网格中，且已包含 `crop_y0`。
    pub seam_y: Vec<i32>,
    /// 动态规划使用的精确小网格代价图。
    pub cost: Vec<f32>,
    /// 代价图宽。
    pub cost_width: usize,
    /// 代价图高。
    pub cost_height: usize,
}

/// `BORDER_REFLECT_101` 的坐标折返。
fn reflect101(coordinate: isize, length: usize) -> usize {
    if length <= 1 {
        return 0;
    }
    let size = isize::try_from(length).unwrap_or(isize::MAX);
    let mut coordinate = coordinate;
    while coordinate < 0 || coordinate >= size {
        if coordinate < 0 {
            coordinate = -coordinate;
        } else {
            coordinate = size * 2 - coordinate - 2;
        }
    }
    coordinate.unsigned_abs()
}

/// 夹取后的双线性坐标：返回 (小数部分, 首样本, 次样本)。
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "逐位复刻 C++ 的 double/size_t/float 转换；clamped 非负"
)]
fn bilinear_coordinate(coordinate: f64, length: usize) -> (f32, usize, usize) {
    let clamped = coordinate.clamp(0.0, (length - 1) as f64);
    let first = clamped.floor() as usize;
    let second = (first + 1).min(length - 1);
    ((clamped - first as f64) as f32, first, second)
}

/// 光流裁剪后缩放到求解网格（`mcv::resize(CV_32F, INTER_LINEAR)` 语义）。
#[expect(
    clippy::cast_precision_loss,
    reason = "逐位复刻 C++ 的 static_cast<double>"
)]
fn resize_flow_crop(source: &FlowSpan<'_>, options: &DynamicSeamOptions) -> Vec<f32> {
    let crop_height = options.crop_y1 - options.crop_y0;
    let mut output = vec![0.0_f32; options.seam_width * options.seam_height * 2];
    for y in 0..options.seam_height {
        let source_y = (y as f64 + 0.5) * crop_height as f64 / options.seam_height as f64 - 0.5
            + options.crop_y0 as f64;
        let (ty, y0, y1) = bilinear_coordinate(source_y, source.height);
        for x in 0..options.seam_width {
            let source_x = (x as f64 + 0.5) * source.width as f64 / options.seam_width as f64 - 0.5;
            let (tx, x0, x1) = bilinear_coordinate(source_x, source.width);
            for channel in 0..2 {
                let top_left = source.values[y0 * source.row_stride + x0 * 2 + channel];
                let top_right = source.values[y0 * source.row_stride + x1 * 2 + channel];
                let bottom_left = source.values[y1 * source.row_stride + x0 * 2 + channel];
                let bottom_right = source.values[y1 * source.row_stride + x1 * 2 + channel];
                // mcv::resize(CV_32F, INTER_LINEAR) 先分别乘两个 alpha/beta 系数再相加，
                // 不使用 a+(b-a)t 改写。
                let top = top_left * (1.0 - tx) + top_right * tx;
                let bottom = bottom_left * (1.0 - tx) + bottom_right * tx;
                output[(y * options.seam_width + x) * 2 + channel] = top * (1.0 - ty) + bottom * ty;
            }
        }
    }
    output
}

/// 掩码裁剪后缩放到求解网格。
fn resize_mask_crop(source: &MaskSpan<'_>, options: &DynamicSeamOptions) -> Result<Vec<u8>> {
    // 调用方已校验 crop_y0 < crop_y1 <= height，因此起点落在数据之内。
    let crop = MaskSpan {
        data: source
            .data
            .get(options.crop_y0 * source.row_stride..)
            .unwrap_or_default(),
        width: source.width,
        height: options.crop_y1 - options.crop_y0,
        row_stride: source.row_stride,
    };
    resize_mcv_linear_mask(&crop, options.seam_width, options.seam_height)
}

/// 纵向光流梯度（两通道绝对值之和）。
fn vertical_flow_gradient(flow: &[f32], width: usize, height: usize) -> Vec<f32> {
    let mut output = vec![0.0_f32; width * height];
    // mcv Sobel 先做可分离的行平滑，再做纵向相减；九点直接累加的浮点舍入不同。
    let signed = |value: usize| isize::try_from(value).unwrap_or(isize::MAX);
    for y in 0..height {
        for x in 0..width {
            let mut gradients = [0.0_f32; 2];
            for (channel, gradient) in gradients.iter_mut().enumerate() {
                let mut rows = [0.0_f32; 2];
                for (row, value) in rows.iter_mut().enumerate() {
                    let sy = reflect101(signed(y) + if row == 1 { 1 } else { -1 }, height);
                    let left = reflect101(signed(x) - 1, width);
                    let right = reflect101(signed(x) + 1, width);
                    *value = (flow[(sy * width + left) * 2 + channel]
                        + flow[(sy * width + right) * 2 + channel])
                        + 2.0 * flow[(sy * width + x) * 2 + channel];
                }
                *gradient = rows[1] - rows[0];
            }
            output[y * width + x] = gradients[0].abs() + gradients[1].abs();
        }
    }
    output
}

/// 向上膨胀：每个位置取自身与下方 `radius` 行内的最大值。
fn dilate_toward_top(values: &mut [f32], width: usize, height: usize, radius: i32) {
    let source = values.to_vec();
    for shift in 1..=radius {
        let offset = shift.unsigned_abs() as usize;
        if offset >= height {
            break;
        }
        for y in 0..height - offset {
            for x in 0..width {
                let destination = y * width + x;
                values[destination] =
                    std_max(values[destination], source[(y + offset) * width + x]);
            }
        }
    }
}

/// 向下膨胀：每个位置取自身与上方 `radius` 行内的最大值。
fn dilate_toward_bottom(values: &mut [f32], width: usize, height: usize, radius: i32) {
    let source = values.to_vec();
    for shift in 1..=radius {
        let offset = shift.unsigned_abs() as usize;
        if offset >= height {
            break;
        }
        for y in offset..height {
            for x in 0..width {
                let destination = y * width + x;
                values[destination] =
                    std_max(values[destination], source[(y - offset) * width + x]);
            }
        }
    }
}

/// `std::max(a, b)`：`a < b` 时取 `b`，否则取 `a`。
fn std_max(a: f32, b: f32) -> f32 {
    if a < b { b } else { a }
}

/// 掩码的纵向膨胀：半径内任一行非零即置 255。
fn vertical_dilate_mask(source: &[u8], width: usize, height: usize, radius: i32) -> Vec<u8> {
    let radius = radius.unsigned_abs() as usize;
    let mut output = vec![0_u8; width * height];
    for y in 0..height {
        let begin = y.saturating_sub(radius);
        let end = (height - 1).min(y.saturating_add(radius));
        for x in 0..width {
            if (begin..=end).any(|source_y| source[source_y * width + x] != 0) {
                output[y * width + x] = 255;
            }
        }
    }
    output
}

/// 逐列的时间项权重：运动越大，越不强求贴住上一帧的接缝。
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "逐位复刻 C++ 的 float/size_t 转换；ceil 结果非负"
)]
#[expect(
    clippy::manual_midpoint,
    reason = "f32::midpoint 的舍入路径不同；保留 C++ 的 0.5 * (a + b)"
)]
fn temporal_column_weights(
    flow_upper_to_lower: &[f32],
    flow_lower_to_upper: &[f32],
    width: usize,
    height: usize,
    options: &DynamicSeamOptions,
) -> Vec<f32> {
    let mut output = vec![1.0_f32; width];
    let mut column: Vec<f32> = Vec::with_capacity(height);
    for (x, weight) in output.iter_mut().enumerate() {
        column.clear();
        for y in 0..height {
            let index = (y * width + x) * 2 + 1;
            column
                .push(0.5 * (flow_upper_to_lower[index].abs() + flow_lower_to_upper[index].abs()));
        }
        // 值都是非负有限数，total_cmp 与 C++ 的 operator< 排序结果相同。
        column.sort_by(f32::total_cmp);
        let tail = ((column.len() as f32 * options.temporal_tail_fraction).ceil() as usize).max(1);
        let mut mean = 0.0_f32;
        for value in &column[column.len() - tail..] {
            mean += value;
        }
        mean /= tail as f32;
        let motion = (mean / options.temporal_flow_scale).clamp(0.0, 1.0);
        *weight =
            (1.0 - options.temporal_min_weight).mul_add(1.0 - motion, options.temporal_min_weight);
    }
    output
}

fn validate_options(options: &DynamicSeamOptions) -> Status {
    // 额外确认 seam_width*seam_height*2（光流缓冲的元素数）不溢出。
    let count_overflows = options
        .seam_width
        .checked_mul(options.seam_height)
        .and_then(|count| count.checked_mul(2))
        .is_none();
    if options.crop_y1 <= options.crop_y0
        || options.seam_width == 0
        || options.seam_height == 0
        || count_overflows
    {
        return Err(invalid_argument(
            "dynamic seam crop and output dimensions are invalid",
        ));
    }
    let finite_values = [
        options.center_weight,
        options.bad_flow_penalty,
        options.temporal_weight,
        options.step_penalty,
        options.invalid_cost,
        options.gradient_weight,
        options.vertical_flow_scale,
        options.temporal_flow_scale,
        options.temporal_min_weight,
        options.temporal_tail_fraction,
        options.bad_flow_difference_threshold,
        options.bad_flow_gradient_threshold,
    ];
    if finite_values.iter().any(|value| !value.is_finite()) {
        return Err(invalid_argument("dynamic seam options must be finite"));
    }
    if options.temporal_radius < 0
        || options.bad_mask_dilation < 0
        || options.temporal_step_limit < 0
        || options.step_penalty < 0.0
        || options.invalid_cost < 0.0
        || options.vertical_flow_scale <= 0.0
        || options.temporal_flow_scale <= 0.0
        || options.temporal_tail_fraction <= 0.0
        || options.temporal_tail_fraction > 1.0
    {
        return Err(invalid_argument(
            "dynamic seam penalties and scale values are invalid",
        ));
    }
    Ok(())
}

/// Studio 随附 openmcv2 的 `CV_8UC1`/`INTER_LINEAR` 缩放。
///
/// 该入口固定复现 Studio arm64 的 Carotene 7 位双遍路径，以及小尺寸通用路径的 11 位
/// 系数、分段整数舍入及末尾标量回退，供 AI seam 的 alpha 掩码和接缝内部裁剪共同使用。
///
/// # Errors
///
/// 源掩码布局非法时透传 [`MaskSpan::validate`] 的错误；目标尺寸为空、溢出或任一尺寸
/// 超过 `i32` 时返回 [`ErrorCode::InvalidArgument`]。
pub fn resize_mcv_linear_mask(
    source: &MaskSpan<'_>,
    destination_width: usize,
    destination_height: usize,
) -> Result<Vec<u8>> {
    source.validate()?;
    resize_mask_channel::<1>(source, destination_width, destination_height)
}

// The input has been validated by the caller. A stride of four samples the
// alpha channel directly from the packed seam at the exact same coordinates.
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    reason = "逐位复刻 C++ 的 float/double/ptrdiff_t/int 转换；尺寸已限制在 i32 内"
)]
#[expect(
    clippy::too_many_lines,
    reason = "与 C++ 的单一函数逐段对应，便于逐位对照"
)]
pub(crate) fn resize_mask_channel<const PIXEL_STRIDE: usize>(
    source: &MaskSpan<'_>,
    destination_width: usize,
    destination_height: usize,
) -> Result<Vec<u8>> {
    const COEFFICIENT_BITS: i32 = 11;
    const COEFFICIENT_SCALE: i32 = 1 << COEFFICIENT_BITS;

    #[derive(Clone, Copy, Default)]
    struct AxisSample {
        first: usize,
        second: usize,
        first_weight: i32,
        second_weight: i32,
    }

    let int_max = i32::MAX.unsigned_abs() as usize;
    if destination_width == 0
        || destination_height == 0
        || destination_width.checked_mul(destination_height).is_none()
        || source.width > int_max
        || source.height > int_max
        || destination_width > int_max
        || destination_height > int_max
    {
        return Err(invalid_argument(
            "DJI mcv 掩码缩放尺寸为空、溢出或超过 int32 范围",
        ));
    }

    // Studio mcv HAL 把足够大的字节掩码派给 Carotene。它先纵向、后横向的两遍 7 位
    // 运算各自舍入到一个字节。
    if source.width >= 8
        && destination_width >= 8
        && destination_height >= 8
        && !(source.width == destination_width * 2 && source.height == destination_height * 2)
    {
        let sx = (source.width as f64 / destination_width as f64) as f32;
        let sy = (source.height as f64 / destination_height as f64) as f32;
        let x_offset = sx.mul_add(0.5, -0.5);
        let last_row = source.height as isize - 1;
        let last_column = source.width as isize - 1;
        let mut output = vec![0_u8; destination_width * destination_height];
        for y in 0..destination_height {
            let py = (y as f32 + 0.5).mul_add(sy, -0.5);
            let y0 = py.floor() as isize;
            let wy = (((y0 + 1) as f32 - py) * 128.0) as i32;
            let top = y0.clamp(0, last_row) as usize;
            let bottom = (y0 + 1).clamp(0, last_row) as usize;
            for x in 0..destination_width {
                let px = (x as f32).mul_add(sx, x_offset);
                let x1 = px.ceil() as isize;
                let wx = ((x1 as f32 - px) * 128.0) as i32;
                let left = (x1 - 1).clamp(0, last_column) as usize;
                let right = x1.clamp(0, last_column) as usize;
                let vertical = |column: usize| {
                    (i32::from(source.data[top * source.row_stride + column * PIXEL_STRIDE]) * wy
                        + i32::from(
                            source.data[bottom * source.row_stride + column * PIXEL_STRIDE],
                        ) * (128 - wy)
                        + 64)
                        >> 7
                };
                // static_cast<uint8_t> 取低 8 位。
                output[y * destination_width + x] =
                    ((vertical(left) * wx + vertical(right) * (128 - wx) + 64) >> 7) as u8;
            }
        }
        return Ok(output);
    }

    let make_axis = |source_length: usize, destination_length: usize| {
        let scale = source_length as f64 / destination_length as f64;
        (0..destination_length)
            .map(|destination| {
                // OpenCV 4.10 先用 double 计算，再缩窄为 float 后执行 cvFloor。
                let mut fraction = ((destination as f64 + 0.5) * scale - 0.5) as f32;
                let mut first = fraction.floor() as i64;
                fraction -= first as f32;
                if first < 0 {
                    first = 0;
                    fraction = 0.0;
                } else if first >= (source_length - 1) as i64 {
                    first = (source_length - 1) as i64;
                    fraction = 0.0;
                }
                let first = first as usize;
                // arm64 的 saturate_cast<short> 使用就近偶数舍入。
                AxisSample {
                    first,
                    second: (first + 1).min(source_length - 1),
                    first_weight: ((1.0 - fraction) * COEFFICIENT_SCALE as f32).round_ties_even()
                        as i32,
                    second_weight: (fraction * COEFFICIENT_SCALE as f32).round_ties_even() as i32,
                }
            })
            .collect::<Vec<AxisSample>>()
    };

    let horizontal = make_axis(source.width, destination_width);
    let vertical = make_axis(source.height, destination_height);
    let mut output = vec![0_u8; destination_width * destination_height];

    // openmcv2 的 NEON VResizeLinear 每次先处理 16 像素，再在余数大于 8 时处理 8 像素；
    // 最后 1..8 像素回到标量 FixedPtCast。
    let mut simd_width = (destination_width / 16) * 16;
    if destination_width - simd_width > 8 {
        simd_width += 8;
    }

    for (y, vertical_sample) in vertical.iter().enumerate() {
        let first_row = &source.data[vertical_sample.first * source.row_stride..];
        let second_row = &source.data[vertical_sample.second * source.row_stride..];
        for (x, horizontal_sample) in horizontal.iter().enumerate() {
            let first_horizontal = i32::from(first_row[horizontal_sample.first * PIXEL_STRIDE])
                * horizontal_sample.first_weight
                + i32::from(first_row[horizontal_sample.second * PIXEL_STRIDE])
                    * horizontal_sample.second_weight;
            let second_horizontal = i32::from(second_row[horizontal_sample.first * PIXEL_STRIDE])
                * horizontal_sample.first_weight
                + i32::from(second_row[horizontal_sample.second * PIXEL_STRIDE])
                    * horizontal_sample.second_weight;

            let value = if x < simd_width {
                // 对应 v_shr<4>、有符号 v_mul_hi 与 v_rshr_pack_u<2>。
                let first_product = ((first_horizontal >> 4) * vertical_sample.first_weight) >> 16;
                let second_product =
                    ((second_horizontal >> 4) * vertical_sample.second_weight) >> 16;
                (first_product + second_product + 2) >> 2
            } else {
                const ROUNDING: i64 = 1_i64 << (COEFFICIENT_BITS * 2 - 1);
                ((i64::from(first_horizontal) * i64::from(vertical_sample.first_weight)
                    + i64::from(second_horizontal) * i64::from(vertical_sample.second_weight)
                    + ROUNDING)
                    >> (COEFFICIENT_BITS * 2)) as i32
            };
            output[y * destination_width + x] = value.clamp(0, 255) as u8;
        }
    }
    Ok(output)
}

/// 有状态的动态接缝求解器。
#[derive(Clone, Debug, Default)]
pub struct DynamicSeamFinder {
    options: DynamicSeamOptions,
    previous_small_seam: Vec<i32>,
}

impl DynamicSeamFinder {
    /// 以给定参数构造。C++ 的默认参数对应 [`DynamicSeamFinder::default`]。
    #[must_use]
    pub fn new(options: DynamicSeamOptions) -> Self {
        Self {
            options,
            previous_small_seam: Vec::new(),
        }
    }

    /// 求解一帧的接缝，并把结果记为下一帧的时间参考。
    ///
    /// # Errors
    ///
    /// 参数非法、光流或掩码布局非法、几何不一致或光流含非有限值时返回
    /// [`ErrorCode::InvalidArgument`]（布局错误透传各自 `validate` 的错误）。
    #[expect(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "逐位复刻 C++ 的 float 与 int32 转换"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "与 C++ 的单一函数逐段对应，便于逐位对照"
    )]
    #[expect(
        clippy::manual_midpoint,
        reason = "f32::midpoint 的舍入路径不同；保留 C++ 的 0.5 * (a + b)"
    )]
    pub fn compute(
        &mut self,
        flow_upper_to_lower: &FlowSpan<'_>,
        flow_lower_to_upper: &FlowSpan<'_>,
        cut_mask_upper: &MaskSpan<'_>,
        cut_mask_lower: &MaskSpan<'_>,
    ) -> Result<DynamicSeamResult> {
        let options = self.options;
        validate_options(&options)?;
        flow_upper_to_lower.validate()?;
        flow_lower_to_upper.validate()?;
        cut_mask_upper.validate()?;
        cut_mask_lower.validate()?;
        if flow_upper_to_lower.width != flow_lower_to_upper.width
            || flow_upper_to_lower.height != flow_lower_to_upper.height
            || cut_mask_upper.width != flow_upper_to_lower.width
            || cut_mask_upper.height != flow_upper_to_lower.height
            || cut_mask_lower.width != flow_upper_to_lower.width
            || cut_mask_lower.height != flow_upper_to_lower.height
            || options.crop_y1 > flow_upper_to_lower.height
        {
            return Err(invalid_argument(
                "dynamic seam flow fields, masks, and crop must share one geometry",
            ));
        }

        for y in 0..flow_upper_to_lower.height {
            let upper = &flow_upper_to_lower.row(y)[..flow_upper_to_lower.width * 2];
            let lower = &flow_lower_to_upper.row(y)[..flow_lower_to_upper.width * 2];
            if upper
                .iter()
                .zip(lower)
                .any(|(a, b)| !a.is_finite() || !b.is_finite())
            {
                return Err(invalid_argument(
                    "dynamic seam flow contains a non-finite value",
                ));
            }
        }

        let width = options.seam_width;
        let height = options.seam_height;
        let count = width * height;
        let upper_flow = resize_flow_crop(flow_upper_to_lower, &options);
        let lower_flow = resize_flow_crop(flow_lower_to_upper, &options);
        let upper_mask = resize_mask_crop(cut_mask_upper, &options)?;
        let lower_mask = resize_mask_crop(cut_mask_lower, &options)?;

        let mut flow_difference = vec![0.0_f32; count];
        let mut average_vertical_flow = vec![0.0_f32; count];
        let mut valid = vec![0_u8; count];
        for index in 0..count {
            let upper_u = upper_flow[index * 2];
            let upper_v = upper_flow[index * 2 + 1];
            let lower_u = lower_flow[index * 2];
            let lower_v = lower_flow[index * 2 + 1];
            flow_difference[index] =
                (upper_u.abs() - lower_u.abs()).abs() + (upper_v.abs() - lower_v.abs()).abs();
            average_vertical_flow[index] = 0.5 * (upper_v.abs() + lower_v.abs());
            valid[index] = if upper_mask[index] > 0 && lower_mask[index] > 0 {
                255
            } else {
                0
            };
        }

        let mut upper_gradient = vertical_flow_gradient(&upper_flow, width, height);
        let mut lower_gradient = vertical_flow_gradient(&lower_flow, width, height);
        dilate_toward_top(&mut upper_gradient, width, height, 2);
        dilate_toward_bottom(&mut lower_gradient, width, height, 2);
        let mut gradient_cost = vec![0.0_f32; count];
        let mut bad = vec![0_u8; count];
        for index in 0..count {
            gradient_cost[index] = 0.5 * (upper_gradient[index] + lower_gradient[index]);
            let flow_outlier = flow_difference[index] >= options.bad_flow_difference_threshold;
            // Studio 计算了 gradient_cost>=2 的掩码，
            // buildCostMapHorizontalSeamUnion 随后的 OR 却接入了 invalid-region 掩码。
            // 这一产品级连线特性必须保留：bad penalty 实际覆盖光流异常与无效区的纵向膨胀。
            // C++ 写作 (flow_outlier && valid) || !valid，与下式逻辑等价。
            bad[index] = if flow_outlier || valid[index] == 0 {
                255
            } else {
                0
            };
        }
        let mut bad = vertical_dilate_mask(&bad, width, height, options.bad_mask_dilation);
        // addExtremeFlowCondition 保留两条中央行原有的掩码值，对该列其余行施加坏区代价。
        let center_rows = (height / 2).saturating_sub(1)..=height / 2;
        for x in 0..width {
            if upper_flow
                .chunks_exact(width * 2)
                .any(|row| row[x * 2 + 1].abs() > EXTREME_VERTICAL_FLOW)
            {
                for (y, row) in bad.chunks_exact_mut(width).enumerate() {
                    if !center_rows.contains(&y) {
                        row[x] = 255;
                    }
                }
            }
        }
        let mut cost = vec![0.0_f32; count];
        let center = (height - 1) as f32 * 0.5;
        let center_denominator = std_max(height as f32 * 0.5, SQRT_EPSILON);
        for y in 0..height {
            let center_cost = (y as f32 - center).abs() / center_denominator;
            for x in 0..width {
                let index = y * width + x;
                // 输入有限，clamp 与 std::clamp 等价。
                let normalized_vertical = (average_vertical_flow[index]
                    * (1.0 / options.vertical_flow_scale))
                    .clamp(0.0, 1.0);
                let motion_cost = 1.0 - (normalized_vertical + SQRT_EPSILON).sqrt();
                cost[index] = options.center_weight.mul_add(center_cost, motion_cost);
            }
        }

        if self.previous_small_seam.len() == width {
            let column_weight =
                temporal_column_weights(&upper_flow, &lower_flow, width, height, &options);
            let radius = options.temporal_radius.max(1) as f32;
            for (x, (&previous, &weight)) in self
                .previous_small_seam
                .iter()
                .zip(&column_weight)
                .enumerate()
            {
                for y in 0..height {
                    let distance = ((y as f32 - previous as f32).abs() / radius).min(1.0);
                    let index = y * width + x;
                    cost[index] = (options.temporal_weight * weight).mul_add(distance, cost[index]);
                }
            }
        }

        // Studio 把裁剪网格的上下各两行从有效区中排除，最终赋为 invalid_cost；这能防止
        // 零光流时接缝吸附到裁剪边缘。
        for x in 0..width {
            valid[x] = 0;
            if height > 1 {
                valid[width + x] = 0;
                valid[(height - 2) * width + x] = 0;
                valid[(height - 1) * width + x] = 0;
            }
        }
        for index in 0..count {
            cost[index] += options.gradient_weight * gradient_cost[index];
            if bad[index] != 0 {
                cost[index] += options.bad_flow_penalty;
            }
            if valid[index] == 0 {
                cost[index] = options.invalid_cost;
            }
        }

        let mut small_seam = find_horizontal_seam(&cost, width, height, options.step_penalty)?;
        if self.previous_small_seam.len() == small_seam.len() {
            for (row, &previous) in small_seam.iter_mut().zip(&self.previous_small_seam) {
                let difference = (*row - previous)
                    .clamp(-options.temporal_step_limit, options.temporal_step_limit);
                *row = previous + difference;
            }
        }
        self.previous_small_seam.clone_from(&small_seam);

        let crop_y0 = options.crop_y0 as i32;
        Ok(DynamicSeamResult {
            seam_y: small_seam.iter().map(|&row| crop_y0 + row).collect(),
            cost,
            cost_width: width,
            cost_height: height,
        })
    }

    /// 清除时间状态：下一帧不再参考上一帧的接缝。
    pub fn reset_temporal_state(&mut self) {
        self.previous_small_seam.clear();
    }

    /// 上一帧在求解网格中的接缝（不含 `crop_y0`）。
    #[must_use]
    pub fn previous_small_seam(&self) -> &[i32] {
        &self.previous_small_seam
    }

    /// 设置上一帧在求解网格中的接缝。空切片等价于清除时间状态。
    ///
    /// # Errors
    ///
    /// 非空且宽度与求解网格不符时返回 [`ErrorCode::InvalidArgument`]；行号落在求解网格
    /// 之外时返回 [`ErrorCode::OutOfBounds`]。
    pub fn set_previous_small_seam(&mut self, seam: &[i32]) -> Status {
        if !seam.is_empty() && seam.len() != self.options.seam_width {
            return Err(invalid_argument(
                "previous seam width differs from the configured seam grid",
            ));
        }
        if seam
            .iter()
            .any(|&row| usize::try_from(row).map_or(true, |row| row >= self.options.seam_height))
        {
            return Err(Error::new(
                domain::CONTRACTS,
                ErrorCode::OutOfBounds,
                "previous seam row lies outside the seam grid",
            ));
        }
        self.previous_small_seam = seam.to_vec();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extreme_upper_vertical_flow_penalizes_only_outside_the_two_center_rows() {
        let (width, height) = (5, 10);
        let mut upper = vec![0.0; width * height * 2];
        let mut lower = upper.clone();
        upper[1] = 11.0;
        upper[3] = -11.25;
        upper[4] = 20.0;
        lower[7] = 20.0;
        upper[9] = 11.25;
        let field = FlowSpan {
            values: &upper,
            width,
            height,
            row_stride: width * 2,
        };
        let visible = vec![255; width * height];
        let mask = MaskSpan {
            data: &visible,
            width,
            height,
            row_stride: width,
        };
        let options = DynamicSeamOptions {
            crop_y0: 0,
            crop_y1: height,
            seam_width: width,
            seam_height: height,
            gradient_weight: 0.0,
            ..DynamicSeamOptions::default()
        };
        let result = DynamicSeamFinder::new(options)
            .compute(
                &field,
                &FlowSpan {
                    values: &lower,
                    ..field
                },
                &mask,
                &mask,
            )
            .unwrap();
        for y in 2..height - 2 {
            let row = &result.cost[y * width..(y + 1) * width];
            let expected = if (4..=5).contains(&y) {
                row[0]
            } else {
                row[0] + 60.0
            };
            assert_eq!(row, [row[0], expected, row[0], row[0], expected]);
        }
    }
}
