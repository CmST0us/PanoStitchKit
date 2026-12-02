// SPDX-License-Identifier: LicenseRef-Proprietary

//! 传统 `PISFlowAB` 光流。
//!
//! 它在两路重叠区上解出一张双向位移场，用来把两路对齐后再混合。与 AI 路径的区别不只是
//! "用不用模型"：这条路径的金字塔层数、边框处理与对称化方式都是版本化的配方，改动等同于
//! 改成片。
//!
//! 本模块是 DJI Studio 的逐位复刻：金字塔的层数与降采样核、patch 的搜索顺序与平局规则、
//! 边框的去除与对称化，都是数值契约。实现按机械变换搬运，原有逐处说明"为什么不能整理"
//! 的注释全部保留。
//!
//! 内部沿用自己的图像视图与光流表示（[`View`] / [`Flow`]），只在公开入口与 provider 的
//! [`ImageSpan`] / [`FlowSpan`] 转换一次。这条管线里有十几个内部核靠这两个表示串联，
//! 换掉它们等于把每一处采样重新推导一遍。
//!
//! 光流场与图像视图都来自 host provider——像素与位移的可寻址表示属于 provider，配方只
//! 负责怎么用它们。
//!
//! ## 浮点
//!
//! patch 采样、误差累加和邻域加权使用 `mul_add` 复现 Studio arm64 的浮点收缩顺序。
//! 在位移阈值处，末位舍入会改变候选能否进入下一轮搜索。C++ 中 `std::clamp` / `std::min` / `std::max`
//! 的比较语义（NaN 时的取舍）由本模块的小工具函数逐字保留。

use std::sync::atomic::{AtomicBool, Ordering};

use pano_contracts::{ChannelOrder, ImageDescriptor, SampleType};
use pano_core::{Error, ErrorCode, Result, Status, domain};
use pano_provider_host::parallel_for::apply_worker_qos_class;
use pano_provider_host::seam_blend::WarpedMaskBoundaries;
use pano_provider_host::{
    FlowBuffer, FlowSpan, ImageBuffer, ImageSpan, SharedMut, parallel_for_rows,
};

use crate::optical_flow_image::{
    Flow, FlowView, Image, PixelFormat, View, channel_count, has_alpha, logical_channel_index,
};

/// patch 边长（像素）。
///
/// 传统 PIS 的固定几何。patch 是 8×8、步进 5，因此相邻 patch 重叠——这不是笔误：重叠让
/// 位移场在 patch 边界上连续，改成不重叠会出现网格状的接缝。
pub const PIS_PATCH_SIZE: usize = 8;
/// patch 步进（像素）。
pub const PIS_PATCH_STRIDE: usize = 5;
/// `coarsest_scale == 1` 时最细光流网格的高度。
pub const PIS_DEFAULT_FLOW_HEIGHT: usize = 30;
/// `coarsest_scale == 2` 时最细光流网格的高度。
pub const PIS_LARGE_FLOW_HEIGHT: usize = 60;
/// 掩码有效阈值 200/255，烘焙值。
pub const PIS_MASK_THRESHOLD: f32 = 200.0 / 255.0;

fn error(code: ErrorCode, message: &str) -> Error {
    Error::new(domain::CONTRACTS, code, message)
}

// ---- C++ 比较语义的小工具 ----

/// `std::clamp(value, low, high)`：`value < low ? low : (high < value ? high : value)`。
#[inline]
fn clamp_f32(value: f32, low: f32, high: f32) -> f32 {
    if value < low {
        low
    } else if high < value {
        high
    } else {
        value
    }
}

/// `std::clamp` 的 `double` 版本。
#[inline]
fn clamp_f64(value: f64, low: f64, high: f64) -> f64 {
    if value < low {
        low
    } else if high < value {
        high
    } else {
        value
    }
}

/// `std::min(a, b)`：`b < a ? b : a`。
#[inline]
fn min_f32(a: f32, b: f32) -> f32 {
    if b < a { b } else { a }
}

/// `std::max(a, b)`：`a < b ? b : a`。
#[inline]
fn max_f32(a: f32, b: f32) -> f32 {
    if a < b { b } else { a }
}

/// `std::max` 的 `double` 版本。
#[inline]
fn max_f64(a: f64, b: f64) -> f64 {
    if a < b { b } else { a }
}

/// `std::ldexp(value, exponent)`，只用于很小的非负指数，乘以 2 的幂是精确的。
#[inline]
fn ldexp_f32(value: f32, exponent: i32) -> f32 {
    value * 2.0_f32.powi(exponent)
}

// ---- 公开类型 ----

/// 跨帧的时域滤波状态。
///
/// 新状态复现首帧只缓存不滤波的行为，后续调用应用运动自适应 EMA。改变视频流几何前必须
/// [`reset`](Self::reset)。
#[derive(Debug, Default)]
pub struct PisTemporalState {
    inner: TemporalImpl,
}

impl PisTemporalState {
    /// 尚未缓存任何帧的新状态。
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// 丢弃缓存，回到首帧行为。
    pub fn reset(&mut self) {
        self.inner = TemporalImpl::default();
    }

    /// 是否已经缓存过一帧。
    #[must_use]
    pub fn initialized(&self) -> bool {
        self.inner.initialized
    }
}

/// PIS 光流选项。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PisFlowOptions {
    /// Studio 通常取 1，得到高 30 像素的最细光流网格和一层半分辨率金字塔；已恢复的备选值
    /// 2 使用高 60 像素网格和两层半分辨率。
    pub coarsest_scale: i32,
    /// RGBA/BGRA alpha 是 Studio 有效性掩码；RGB 和灰度输入视为完全有效。
    pub use_alpha_mask: bool,
    /// Studio 移除两路方向场边框，形成 (l2r-r2l)/2，再对该对称对齐场应用可分离 5×5
    /// box filter。仅在数值研究和诊断时关闭。
    pub apply_product_filter: bool,
    /// 导出 warp 直接采样 `alignment_grid`。全尺寸光流场是诊断输出；产品路径中省略
    /// 它们的分配与重采样。
    pub materialize_diagnostic_fields: bool,
}

impl Default for PisFlowOptions {
    fn default() -> Self {
        Self {
            coarsest_scale: 1,
            use_alpha_mask: true,
            apply_product_filter: true,
            materialize_diagnostic_fields: true,
        }
    }
}

/// 双向 PIS 光流结果。
#[derive(Clone, Debug, PartialEq)]
pub struct BidirectionalFlow {
    /// 去边框并重采样到输入尺寸的方向 PIS 估计（第一路到第二路）。
    ///
    /// 它们是诊断场，Studio 不会把任一路直接传给 FlowResizeWithRGBAWarpFragment；分量
    /// 单位为输入图像像素。`materialize_diagnostic_fields == false` 时这三张全尺寸诊断
    /// 场为空。
    pub first_to_second: FlowBuffer,
    /// 第二路到第一路的全尺寸诊断场。
    pub second_to_first: FlowBuffer,
    /// Studio 的 bidir_flow：(first_to_second-second_to_first)/2 后接产品 5×5 滤波。
    /// 这是全景 warp 使用的场，分量单位为输入图像像素。
    pub alignment: FlowBuffer,
    /// 同三张场的产品网格版本，分量单位仍为网格像素。warp 着色器采样
    /// `alignment_grid`；两路方向网格用于诊断。
    pub first_to_second_grid: FlowBuffer,
    /// 第二路到第一路的产品网格场。
    pub second_to_first_grid: FlowBuffer,
    /// 对称对齐的产品网格场。
    pub alignment_grid: FlowBuffer,
    /// Studio 光流网格缩放回输入前的宽度。
    pub computation_width: usize,
    /// Studio 光流网格缩放回输入前的高度。
    pub computation_height: usize,
    /// 两侧水平环绕边框的总宽度。
    pub horizontal_border: usize,
    /// `PISFlowAB` 日志中的 `flowScaleW`。产品 warp 对上图应用 `flow_scale_h`，对下图应用
    /// `flow_scale_w`；每个标量都同时乘两个分量。
    pub flow_scale_w: f32,
    /// `PISFlowAB` 日志中的 `flowScaleH`。
    pub flow_scale_h: f32,
}

impl Default for BidirectionalFlow {
    fn default() -> Self {
        Self {
            first_to_second: FlowBuffer::default(),
            second_to_first: FlowBuffer::default(),
            alignment: FlowBuffer::default(),
            first_to_second_grid: FlowBuffer::default(),
            second_to_first_grid: FlowBuffer::default(),
            alignment_grid: FlowBuffer::default(),
            computation_width: 0,
            computation_height: 0,
            horizontal_border: 0,
            flow_scale_w: 1.0,
            flow_scale_h: 1.0,
        }
    }
}

/// 光流 warp 的缓冲区参数。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlowWarpOptions {
    /// `FlowResizeWithRGBAWarpFragment` 的精确缓冲区参数（作用于下图）。所给光流已用完整
    /// 分辨率图像像素表示时使用 1/1。
    pub scale_factor_w: f32,
    /// 作用于上图的缩放。
    pub scale_factor_h: f32,
}

impl Default for FlowWarpOptions {
    fn default() -> Self {
        Self {
            scale_factor_w: 1.0,
            scale_factor_h: 1.0,
        }
    }
}

/// warp 后的上下两路。
#[derive(Clone, Debug, Default)]
pub struct FlowWarpedPair {
    /// 上图。
    pub upper: ImageBuffer,
    /// 下图。
    pub lower: ImageBuffer,
}

// ---- 边界转换 ----

/// 内部光流场搬到公开表示。行跨度以分量计，两边一致，直接搬走存储即可。
fn to_flow_buffer(flow: Flow) -> FlowBuffer {
    FlowBuffer {
        values: flow.values,
        width: flow.width,
        height: flow.height,
        row_stride: flow.row_stride,
    }
}

/// 反向：公开表示进内部管线。
fn to_flow_view<'a>(span: &FlowSpan<'a>) -> FlowView<'a> {
    FlowView {
        data: span.values,
        width: span.width,
        height: span.height,
        row_stride: span.row_stride,
    }
}

fn to_image_buffer(image: Image) -> ImageBuffer {
    ImageBuffer {
        descriptor: ImageDescriptor {
            width: image.width as u32,
            height: image.height as u32,
            sample: SampleType::Unorm8,
            channels: image.format,
            has_alpha: has_alpha(image.format),
            ..ImageDescriptor::default()
        },
        row_stride: image.row_stride,
        pixels: image.pixels,
    }
}

fn to_view<'a>(span: &ImageSpan<'a>) -> Result<View<'a>> {
    span.validate()?;
    if span.descriptor.sample != SampleType::Unorm8 {
        return Err(error(ErrorCode::Unsupported, "光流只实现了 8 bit 输入"));
    }
    Ok(View {
        data: span.data,
        width: span.descriptor.width as usize,
        height: span.descriptor.height as usize,
        row_stride: span.row_stride,
        format: span.descriptor.channels,
    })
}

// ---- 内部常量与表示 ----

const INVALID_PATCH_ERROR: f32 = 1.0e10;
const PATCH_VALIDITY_ERROR: f32 = 1.0e5;
const DETERMINANT_EPSILON: f32 = 0.001;
const BASE_HORIZONTAL_FLOW_LIMIT: f32 = 0.2;
const BASE_VERTICAL_FLOW_LIMIT: f32 = 8.0;
const SMALL_ERROR: f32 = 50.0;
const SMALL_IMPROVEMENT: f32 = 5.0;
const MAXIMUM_DESCENT_DISTANCE: f32 = 4.0;
const DISCRETE_CANDIDATE_IMPROVEMENT: f32 = 10.0;
const NEIGHBORHOOD_ABSOLUTE_ERROR: f32 = 20.0;
const NEIGHBORHOOD_RELATIVE_ERROR: f32 = 0.2;
const NEIGHBORHOOD_WEIGHT_EPSILON: f32 = 1.0e-5;
/// 时域滤波中运动量的缩放（float 字面量的精确展开）。
#[expect(
    clippy::excessive_precision,
    reason = "逐字保留 C++ float 字面量的精确十进制展开"
)]
const MOTION_SCALE: f32 = 0.637_499_988_079_071;
/// patch 矩形越过图像边缘时至少保留的源行数。
const EDGE_OVERLAP: i32 = 2;
/// 尺度 0、可靠 patch 的垂直探针。
const SCALE_ZERO_CANDIDATES: [f32; 4] = [-0.2, 0.2, 0.5, 0.8];
/// 尺度 0、低可靠 patch 的垂直探针。
const SCALE_ZERO_LOW_RELIABILITY_CANDIDATES: [f32; 6] = [1.0, 2.0, 3.0, 4.0, 6.0, 8.0];
/// 尺度 1 的垂直探针。
const SCALE_ONE_CANDIDATES: [f32; 5] = [-0.4, 0.5, 1.0, 1.5, 2.0];
const SCALE_ONE_RELIABLE_CANDIDATES: [f32; 3] = [-0.2, 0.2, 0.4];
#[expect(
    clippy::excessive_precision,
    reason = "逐字保留 C++ 的 float 字面量（1.001F 的精确十进制展开）"
)]
const DENSIFICATION_EDGE: f32 = 1.001_000_046_730_041_5;

/// 半精度位模式 0x2f4c。
#[expect(
    clippy::excessive_precision,
    reason = "半精度常量的精确十进制展开，逐字保留"
)]
const GRAY_BLUE: f32 = 0.114_013_671_875;
/// 半精度位模式 0x38b2。
#[expect(
    clippy::excessive_precision,
    reason = "半精度常量的精确十进制展开，逐字保留"
)]
const GRAY_GREEN: f32 = 0.586_914_062_5;
/// 半精度位模式 0x34c9。
#[expect(
    clippy::excessive_precision,
    reason = "半精度常量的精确十进制展开，逐字保留"
)]
const GRAY_RED: f32 = 0.299_072_265_625;

fn product_overflows(a: usize, b: usize) -> bool {
    a != 0 && b > usize::MAX / a
}

#[derive(Clone, Debug, Default)]
struct Plane {
    width: usize,
    height: usize,
    values: Vec<f32>,
}

impl Plane {
    fn new(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            values: vec![0.0; width * height],
        }
    }

    #[inline]
    fn at(&self, x: usize, y: usize) -> f32 {
        self.values[y * self.width + x]
    }

    #[inline]
    fn set(&mut self, x: usize, y: usize, value: f32) {
        self.values[y * self.width + x] = value;
    }
}

#[derive(Clone, Debug, Default)]
struct GrayMask {
    gray: Plane,
    mask: Plane,
    /// 供反复的 patch / 梯度读取使用的不可变字节域取值。归一化平面保持不变，用于构建金字塔
    /// 和稠密化。
    gray_bytes: Plane,
    /// 无效像素个数的二维前缀和：完全有效的 patch 矩形可以跳过掩码读取，而不改变插值、
    /// 归约顺序或混合掩码的情况。
    invalid_prefix: Vec<usize>,
}

impl GrayMask {
    fn from_planes(gray: Plane, mask: Plane) -> Self {
        Self {
            gray,
            mask,
            gray_bytes: Plane::default(),
            invalid_prefix: Vec::new(),
        }
    }

    #[inline]
    fn byte_at(&self, x: usize, y: usize) -> f32 {
        self.gray_bytes.at(x, y)
    }
}

/// 逻辑通道顺序为 R、G、B、A。Metal 对 BGRA 纹理采样时也向着色器提供逻辑 RGBA，因此
/// 这里不受物理存储通道交换影响。
#[derive(Clone, Debug, Default)]
struct DownsampledColor {
    channels: [Plane; 4],
}

#[derive(Clone, Debug, Default)]
struct DenseFlow {
    horizontal: Plane,
    vertical: Plane,
}

#[derive(Debug)]
struct TemporalImpl {
    initialized: bool,
    computation_width: usize,
    computation_height: usize,
    horizontal_border: usize,
    coarsest_scale: i32,
    first_format: PixelFormat,
    second_format: PixelFormat,
    previous_first_color: DownsampledColor,
    previous_second_color: DownsampledColor,
    previous_first_to_second: DenseFlow,
    previous_second_to_first: DenseFlow,
}

impl Default for TemporalImpl {
    fn default() -> Self {
        Self {
            initialized: false,
            computation_width: 0,
            computation_height: 0,
            horizontal_border: 0,
            coarsest_scale: 0,
            first_format: ChannelOrder::R,
            second_format: ChannelOrder::R,
            previous_first_color: DownsampledColor::default(),
            previous_second_color: DownsampledColor::default(),
            previous_first_to_second: DenseFlow::default(),
            previous_second_to_first: DenseFlow::default(),
        }
    }
}

/// 时域状态必须与之一致的几何。
#[derive(Clone, Copy, Debug)]
struct TemporalGeometry {
    computation_width: usize,
    computation_height: usize,
    horizontal_border: usize,
    coarsest_scale: i32,
    first_format: PixelFormat,
    second_format: PixelFormat,
}

#[derive(Clone, Debug)]
struct SparseFlow {
    width: usize,
    height: usize,
    horizontal: Vec<f32>,
    vertical: Vec<f32>,
}

impl SparseFlow {
    fn new(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            horizontal: vec![0.0; width * height],
            vertical: vec![0.0; width * height],
        }
    }

    fn average_panorama_edges(&mut self) {
        for component in [&mut self.horizontal, &mut self.vertical] {
            for row in component.chunks_exact_mut(self.width) {
                let last = row.len() - 1;
                let displacement = (row[0] + row[last]) * 0.5;
                row[0] = displacement;
                row[last] = displacement;
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct PatchTensor {
    sum_x: f32,
    sum_y: f32,
    xx: f32,
    yy: f32,
    xy: f32,
}

#[derive(Clone, Copy, Debug)]
struct PatchStatistics {
    gradient_x: f32,
    gradient_y: f32,
    error: f32,
    raw_error: f32,
    valid: bool,
}

impl Default for PatchStatistics {
    fn default() -> Self {
        Self {
            gradient_x: 0.0,
            gradient_y: 0.0,
            error: INVALID_PATCH_ERROR,
            raw_error: INVALID_PATCH_ERROR,
            valid: false,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct PatchBox {
    x: i32,
    y: i32,
    width: i32,
    height: i32,
}

// ---- 半精度舍入 ----

fn half_round(value: f32) -> f32 {
    pano_core::half::decode_binary16(pano_core::half::encode_binary16(value))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PlaneQuantization {
    None,
    Half,
    Unorm8,
}

fn quantize_plane_value(value: f32, quantization: PlaneQuantization) -> f32 {
    match quantization {
        PlaneQuantization::None => value,
        PlaneQuantization::Half => half_round(value),
        PlaneQuantization::Unorm8 => {
            let clamped = clamp_f32(value, 0.0, 1.0);
            (clamped * 255.0 + 0.5).floor() / 255.0
        }
    }
}

fn reflect_coordinate(mut coordinate: isize, length: usize) -> usize {
    if length <= 1 {
        return 0;
    }
    let size = length as isize;
    while coordinate < 0 || coordinate >= size {
        if coordinate < 0 {
            coordinate = -coordinate;
        } else {
            coordinate = size * 2 - coordinate - 2;
        }
    }
    coordinate as usize
}

fn bilinear_sample(source: &Plane, x: f64, y: f64) -> f32 {
    let x = clamp_f64(x, 0.0, (source.width - 1) as f64);
    let y = clamp_f64(y, 0.0, (source.height - 1) as f64);
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let x1 = (x0 + 1).min(source.width - 1);
    let y1 = (y0 + 1).min(source.height - 1);
    let tx = (x - x0 as f64) as f32;
    let ty = (y - y0 as f64) as f32;
    let top = source.at(x0, y0) + (source.at(x1, y0) - source.at(x0, y0)) * tx;
    let bottom = source.at(x0, y1) + (source.at(x1, y1) - source.at(x0, y1)) * tx;
    top + (bottom - top) * ty
}

/// 输出像素中心映射回源图的坐标：`(i + 0.5) * source / output - 0.5`，全程 `double`。
#[inline]
fn source_coordinate(index: usize, source_extent: usize, output_extent: usize) -> f64 {
    (index as f64 + 0.5) * source_extent as f64 / output_extent as f64 - 0.5
}

fn resize_plane(
    source: &Plane,
    width: usize,
    height: usize,
    quantization: PlaneQuantization,
) -> Plane {
    let mut output = Plane::new(width, height);
    for y in 0..height {
        let source_y = source_coordinate(y, source.height, height);
        for x in 0..width {
            let source_x = source_coordinate(x, source.width, width);
            let value = bilinear_sample(source, source_x, source_y);
            output.set(x, y, quantize_plane_value(value, quantization));
        }
    }
    output
}

#[expect(
    clippy::excessive_precision,
    reason = "核系数是 1/65536 的整数倍，逐字保留其精确十进制展开"
)]
fn gaussian_blur_resize5(
    source: &Plane,
    width: usize,
    height: usize,
    quantization: PlaneQuantization,
) -> Plane {
    // gaussianBlur_Sigma1_5_RenderShader。系数是 half 精度常量，即 1/65536 的整数倍；它们
    // 刻意相加为 0.99993896484375，而不是一。
    const KERNEL: [[f32; 5]; 5] = [
        [
            0.014_419_555_664_062_5,
            0.028_091_430_664_062_5,
            0.035_064_697_265_625,
            0.028_091_430_664_062_5,
            0.014_419_555_664_062_5,
        ],
        [
            0.028_091_430_664_062_5,
            0.054_687_5,
            0.068_298_339_843_75,
            0.054_687_5,
            0.028_091_430_664_062_5,
        ],
        [
            0.035_064_697_265_625,
            0.068_298_339_843_75,
            0.085_327_148_437_5,
            0.068_298_339_843_75,
            0.035_064_697_265_625,
        ],
        [
            0.028_091_430_664_062_5,
            0.054_687_5,
            0.068_298_339_843_75,
            0.054_687_5,
            0.028_091_430_664_062_5,
        ],
        [
            0.014_419_555_664_062_5,
            0.028_091_430_664_062_5,
            0.035_064_697_265_625,
            0.028_091_430_664_062_5,
            0.014_419_555_664_062_5,
        ],
    ];
    let mut output = Plane::new(width, height);
    for y in 0..height {
        let source_y = source_coordinate(y, source.height, height);
        for x in 0..width {
            let source_x = source_coordinate(x, source.width, width);
            let mut sum = 0.0_f32;
            for (offset_y, kernel_row) in (-2_i32..=2).zip(KERNEL.iter()) {
                for (offset_x, &weight) in (-2_i32..=2).zip(kernel_row.iter()) {
                    sum += bilinear_sample(
                        source,
                        source_x + f64::from(offset_x),
                        source_y + f64::from(offset_y),
                    ) * weight;
                }
            }
            output.set(x, y, quantize_plane_value(sum, quantization));
        }
    }
    output
}

fn extract_image_channel(image: &View<'_>, logical_channel: usize) -> Plane {
    let mut result = Plane::new(image.width, image.height);
    let channels = channel_count(image.format);
    for y in 0..image.height {
        let row = image.row(y);
        for x in 0..image.width {
            let pixel = &row[x * channels..];
            let mut value = 1.0_f32;
            if logical_channel < 3 {
                let source_channel = logical_channel_index(image.format, logical_channel);
                value = f32::from(pixel[source_channel]) / 255.0;
            } else if has_alpha(image.format) {
                value = f32::from(pixel[3]) / 255.0;
            }
            result.set(x, y, value);
        }
    }
    result
}

fn anti_aliasing_downsample_channel(
    image: &View<'_>,
    logical_channel: usize,
    width: usize,
    height: usize,
) -> Plane {
    let mut current = extract_image_channel(image, logical_channel);

    // prepareDownsampleBuffers 仅在第一次二分后的高度仍超过目标高度四倍时进入多级二分；
    // 一旦进入，还会包含比例首次降到不大于四倍的那一级。
    let first_half_height = current.height / 2;
    if first_half_height as f64 / height as f64 > 4.0 {
        loop {
            current = resize_plane(
                &current,
                current.width / 2,
                current.height / 2,
                PlaneQuantization::Half,
            );
            if current.height as f64 / height as f64 <= 4.0 {
                break;
            }
        }
    }

    // gaussianBlur_Sigma1_5_RenderShader 在缩放到目标尺寸的同时模糊 RGB；alpha 则保留
    // 未模糊的中心样本，因此这里对 alpha 走普通 ResizeTexture 路径。
    if logical_channel == 3 {
        return resize_plane(&current, width, height, PlaneQuantization::Half);
    }
    gaussian_blur_resize5(&current, width, height, PlaneQuantization::Half)
}

fn anti_aliasing_downsample(image: &View<'_>, width: usize, height: usize) -> DownsampledColor {
    let mut output = DownsampledColor::default();
    for (channel, plane) in output.channels.iter_mut().enumerate() {
        *plane = anti_aliasing_downsample_channel(image, channel, width, height);
    }
    output
}

fn convert_downsampled_color(color: &DownsampledColor, use_alpha_mask: bool) -> GrayMask {
    let width = color.channels[0].width;
    let height = color.channels[0].height;
    let mut output = GrayMask::from_planes(Plane::new(width, height), Plane::new(width, height));
    for y in 0..height {
        for x in 0..width {
            // CvtGrayAlphaWithXBorder samples half and accumulates B, G, R in that order.
            let blue = half_round(half_round(color.channels[2].at(x, y)) * GRAY_BLUE);
            let green =
                half_round(half_round(color.channels[1].at(x, y)).mul_add(GRAY_GREEN, blue));
            let gray = half_round(half_round(color.channels[0].at(x, y)).mul_add(GRAY_RED, green));
            // CvtGrayWithXBorder 写入 R8Unorm CVMetalTexture。字节转换发生在这里，早于 Sobel
            // 和金字塔缩放。
            output
                .gray
                .set(x, y, quantize_plane_value(gray, PlaneQuantization::Unorm8));
            let mask = if use_alpha_mask {
                quantize_plane_value(color.channels[3].at(x, y), PlaneQuantization::Unorm8)
            } else {
                1.0
            };
            output.mask.set(x, y, mask);
        }
    }
    output
}

fn add_horizontal_wrap_plane(source: &Plane, border_each_side: usize) -> Plane {
    let mut output = Plane::new(source.width + border_each_side * 2, source.height);
    let source_width = source.width as isize;
    for y in 0..source.height {
        for x in 0..output.width {
            let raw = x as isize - border_each_side as isize;
            // C++ 的 `raw % width` 再对负数加 width，等价于欧几里得取余。
            let wrapped = raw.rem_euclid(source_width);
            output.set(x, y, source.at(wrapped as usize, y));
        }
    }
    output
}

fn add_horizontal_wrap_gray(mut source: GrayMask, border_each_side: usize) -> GrayMask {
    source.gray = add_horizontal_wrap_plane(&source.gray, border_each_side);
    source.mask = add_horizontal_wrap_plane(&source.mask, border_each_side);
    source
}

fn add_horizontal_wrap_color(
    mut source: DownsampledColor,
    border_each_side: usize,
) -> DownsampledColor {
    for channel in &mut source.channels {
        *channel = add_horizontal_wrap_plane(channel, border_each_side);
    }
    source
}

fn validate_temporal_state_geometry(state: &TemporalImpl, geometry: &TemporalGeometry) -> Status {
    if !state.initialized {
        return Ok(());
    }
    if state.computation_width != geometry.computation_width
        || state.computation_height != geometry.computation_height
        || state.horizontal_border != geometry.horizontal_border
        || state.coarsest_scale != geometry.coarsest_scale
        || state.first_format != geometry.first_format
        || state.second_format != geometry.second_format
    {
        return Err(error(
            ErrorCode::InvalidArgument,
            "DJI PIS temporal state geometry changed; reset it first",
        ));
    }
    Ok(())
}

fn half_rgb_l1_distance(
    current: &DownsampledColor,
    previous: &DownsampledColor,
    x: usize,
    y: usize,
) -> f32 {
    let mut differences = [0.0_f32; 3];
    for (channel, difference) in differences.iter_mut().enumerate() {
        *difference = half_round(
            half_round(current.channels[channel].at(x, y))
                - half_round(previous.channels[channel].at(x, y)),
        )
        .abs();
    }
    half_round(half_round(differences[0] + differences[1]) + differences[2])
}

fn filter_temporal_component(current: &mut Plane, previous: &mut Plane, motion: &Plane) {
    let height = current.height as f32;
    for y in 0..current.height {
        let row = y as f32;
        for x in 0..current.width {
            let mut history_weight = clamp_f32(1.0 - motion.at(x, y) * 4.0, 0.1, 0.8);
            if row < height * 0.25 || row > height * 0.75 {
                history_weight = clamp_f32(history_weight, 0.1, 0.5);
            }
            let old_value = previous.at(x, y);
            let new_value = current.at(x, y);
            let filtered = (old_value - new_value).mul_add(history_weight, new_value);
            current.set(x, y, filtered);
            previous.set(x, y, filtered);
        }
    }
}

fn apply_product_temporal_filter(
    first_to_second: &mut DenseFlow,
    second_to_first: &mut DenseFlow,
    first_color: DownsampledColor,
    second_color: DownsampledColor,
    geometry: &TemporalGeometry,
    state: &mut TemporalImpl,
) {
    if !state.initialized {
        state.initialized = true;
        state.computation_width = geometry.computation_width;
        state.computation_height = geometry.computation_height;
        state.horizontal_border = geometry.horizontal_border;
        state.coarsest_scale = geometry.coarsest_scale;
        state.first_format = geometry.first_format;
        state.second_format = geometry.second_format;
        state.previous_first_color = first_color;
        state.previous_second_color = second_color;
        state.previous_first_to_second = first_to_second.clone();
        state.previous_second_to_first = second_to_first.clone();
        return;
    }

    let width = first_color.channels[0].width;
    let height = first_color.channels[0].height;
    let mut motion = Plane::new(width, height);
    for y in 0..height {
        for x in 0..width {
            let first_difference =
                half_rgb_l1_distance(&first_color, &state.previous_first_color, x, y);
            let second_difference =
                half_rgb_l1_distance(&second_color, &state.previous_second_color, x, y);
            motion.set(
                x,
                y,
                min_f32(
                    1.0,
                    max_f32(first_difference, second_difference) * MOTION_SCALE,
                ),
            );
        }
    }

    filter_temporal_component(
        &mut first_to_second.horizontal,
        &mut state.previous_first_to_second.horizontal,
        &motion,
    );
    filter_temporal_component(
        &mut first_to_second.vertical,
        &mut state.previous_first_to_second.vertical,
        &motion,
    );
    filter_temporal_component(
        &mut second_to_first.horizontal,
        &mut state.previous_second_to_first.horizontal,
        &motion,
    );
    filter_temporal_component(
        &mut second_to_first.vertical,
        &mut state.previous_second_to_first.vertical,
        &motion,
    );
    state.previous_first_color = first_color;
    state.previous_second_color = second_color;
}

fn gray_byte(value: f32) -> f32 {
    // `std::lround` 是四舍五入远离零；取值已钳制到 [0, 255]。
    ((clamp_f32(value, 0.0, 1.0) * 255.0).round() as i64).clamp(0, 255) as f32
}

// ResizeTextureSep samples R8 with eight fractional coordinate bits, rounds the
// interpolated code to four fractional bits, then writes a half value to R8.
fn resize_pyramid_r8(source: &Plane, width: usize, height: usize) -> Plane {
    let axis = |index: usize, src: usize, dst: usize| {
        let uv = (index as f32 + 0.5) / dst as f32;
        let at = (uv * src as f32 - 0.5).clamp(0.0, (src - 1) as f32);
        let left = at as usize;
        (
            left,
            (left + 1).min(src - 1),
            ((at - left as f32) * 256.0).round() / 256.0,
        )
    };
    let xs: Vec<_> = (0..width).map(|x| axis(x, source.width, width)).collect();
    let mut output = Plane::new(width, height);
    for y in 0..height {
        let (y0, y1, fy) = axis(y, source.height, height);
        for (x, &(x0, x1, fx)) in xs.iter().enumerate() {
            let row = |iy| {
                let a = gray_byte(source.at(x0, iy));
                a + (gray_byte(source.at(x1, iy)) - a) * fx
            };
            let top = row(y0);
            let code = top + (row(y1) - top) * fy;
            let sample = half_round((code * 16.0).round() / (16.0 * 255.0));
            output.set(x, y, (sample * 255.0).round_ties_even() / 255.0);
        }
    }
    output
}

fn build_pyramid(finest: GrayMask, coarsest_scale: i32) -> Vec<GrayMask> {
    let mut levels: Vec<GrayMask> = Vec::with_capacity(coarsest_scale as usize + 1);
    levels.push(finest);
    for _ in 1..=coarsest_scale {
        let Some(previous) = levels.last() else {
            break;
        };
        let width = (previous.gray.width / 2).max(1);
        let height = (previous.gray.height / 2).max(1);
        // prepareBuffers 把每一级灰度图和掩码都分配为 L008/R8Unorm；因此 ResizeTextureSep
        // 会在每次双线性缩放后执行量化。
        let level = GrayMask::from_planes(
            resize_pyramid_r8(&previous.gray, width, height),
            resize_pyramid_r8(&previous.mask, width, height),
        );
        levels.push(level);
    }
    for level in &mut levels {
        level.gray_bytes = Plane {
            width: level.gray.width,
            height: level.gray.height,
            values: level
                .gray
                .values
                .iter()
                .map(|&value| gray_byte(value))
                .collect(),
        };
        let stride = level.mask.width + 1;
        level.invalid_prefix = vec![0; stride * (level.mask.height + 1)];
        for y in 0..level.mask.height {
            let mut invalid = 0_usize;
            for x in 0..level.mask.width {
                invalid += usize::from(!mask_valid(level.mask.at(x, y)));
                level.invalid_prefix[(y + 1) * stride + x + 1] =
                    level.invalid_prefix[y * stride + x + 1] + invalid;
            }
        }
    }
    levels
}

fn sobel_gradient(image: &GrayMask) -> (Plane, Plane) {
    let mut gradient_x = Plane::new(image.gray.width, image.gray.height);
    let mut gradient_y = Plane::new(image.gray.width, image.gray.height);
    for y in 0..image.gray.height {
        let top = reflect_coordinate(y as isize - 1, image.gray.height);
        let bottom = reflect_coordinate(y as isize + 1, image.gray.height);
        for x in 0..image.gray.width {
            if !above_mask_threshold(image.mask.at(x, y)) {
                continue;
            }
            let left = reflect_coordinate(x as isize - 1, image.gray.width);
            let right = reflect_coordinate(x as isize + 1, image.gray.width);
            let top_left = image.byte_at(left, top);
            let top_center = image.byte_at(x, top);
            let top_right = image.byte_at(right, top);
            let center_left = image.byte_at(left, y);
            let center_right = image.byte_at(right, y);
            let bottom_left = image.byte_at(left, bottom);
            let bottom_center = image.byte_at(x, bottom);
            let bottom_right = image.byte_at(right, bottom);
            gradient_x.set(
                x,
                y,
                (top_right + bottom_right - top_left - bottom_left)
                    + 2.0 * (center_right - center_left),
            );
            gradient_y.set(
                x,
                y,
                (bottom_left + bottom_right - top_left - top_right)
                    + 2.0 * (bottom_center - top_center),
            );
        }
    }
    (gradient_x, gradient_y)
}

fn compute_patch_tensors(
    gradient_x: &Plane,
    gradient_y: &Plane,
    patch_width: usize,
    patch_height: usize,
) -> Vec<PatchTensor> {
    let mut tensors = vec![PatchTensor::default(); patch_width * patch_height];
    for patch_y in 0..patch_height {
        for patch_x in 0..patch_width {
            let mut tensor = PatchTensor::default();
            let x0 = patch_x * PIS_PATCH_STRIDE;
            let y0 = patch_y * PIS_PATCH_STRIDE;
            for dy in 0..PIS_PATCH_SIZE {
                for dx in 0..PIS_PATCH_SIZE {
                    let gx = gradient_x.at(x0 + dx, y0 + dy);
                    let gy = gradient_y.at(x0 + dx, y0 + dy);
                    tensor.sum_x += gx;
                    tensor.sum_y += gy;
                    tensor.xx += gx * gx;
                    tensor.yy += gy * gy;
                    tensor.xy += gx * gy;
                }
            }
            tensors[patch_y * patch_width + patch_x] = tensor;
        }
    }
    tensors
}

/// Sobel 只在掩码严格大于阈值的像素上计算梯度。
#[inline]
fn above_mask_threshold(value: f32) -> bool {
    value > PIS_MASK_THRESHOLD
}

#[inline]
fn mask_valid(value: f32) -> bool {
    value >= PIS_MASK_THRESHOLD
}

fn compute_product_patch_boxes(
    patch_x: usize,
    patch_y: usize,
    patch_height: usize,
    image_width: usize,
    image_height: usize,
    horizontal: f32,
    vertical: f32,
) -> Option<(PatchBox, PatchBox)> {
    let width = image_width as i32;
    let height = image_height as i32;
    let source_x = (patch_x * PIS_PATCH_STRIDE) as i32;
    let mut source_y = (patch_y * PIS_PATCH_STRIDE) as i32;
    let patch_size = PIS_PATCH_SIZE as i32;
    let mut source_height = patch_size;
    if patch_y == 0 || patch_y + 1 == patch_height {
        source_height = height - ((patch_height - 1) * PIS_PATCH_STRIDE) as i32;
    }

    let mut source_box = PatchBox {
        x: source_x,
        y: source_y,
        width: patch_size,
        height: source_height,
    };

    let raw_target_x = source_x as f32 + horizontal;
    let raw_target_y = source_y as f32 + vertical;
    // arm64 辅助函数先截断位移，再与整数 patch 原点相加。对于负的小数水平流，这不同于先
    // 求和再截断，例如 10 + int(-0.2) 的结果是 10。
    let mut target_box = PatchBox {
        x: source_x.wrapping_add(horizontal as i32),
        y: raw_target_y as i32,
        width: patch_size,
        height: source_height,
    };

    if !(raw_target_x >= 0.0 && raw_target_x < width as f32 && raw_target_y < height as f32) {
        return None;
    }

    // computePatchBox_AB 至少保留两个可用源行。位移后的矩形越过图像边缘时，它会同时平移
    // 源矩形和目标矩形，再裁剪两者的共同高度。在首尾 patch 行，这里使用 ceilf 而非截断，
    // 对每个小数位移都可观察。
    if raw_target_y < (EDGE_OVERLAP - source_height) as f32 {
        return None;
    }
    if raw_target_y < 0.0 {
        let shift = (-raw_target_y).ceil() as i32;
        source_y += shift;
        target_box.y = 0;
    } else if raw_target_y > (height - source_height) as f32 {
        let rounded_target = raw_target_y.ceil() as i32;
        let overflow = rounded_target - (height - source_height);
        let shift = source_y.min(overflow).min(rounded_target);
        source_y -= shift;
        target_box.y = rounded_target - shift;
    }

    if EDGE_OVERLAP > source_height {
        return None;
    }
    source_box.y = source_y.max(0);
    target_box.y = target_box.y.max(0);
    let common_height = source_height.min(height - source_box.y.max(target_box.y));
    source_box.height = common_height;
    target_box.height = common_height;

    let rectangle_valid = |patch: &PatchBox| {
        patch.x >= 0
            && patch.y >= 0
            && patch.width > 0
            && patch.height > 0
            && patch.x < width
            && patch.y < height
            && patch.x + patch.width <= width
            && patch.y + patch.height <= height
    };
    if !rectangle_valid(&source_box) || !rectangle_valid(&target_box) {
        return None;
    }
    Some((source_box, target_box))
}

/// 一个金字塔层上单方向搜索共享的只读输入。
struct PatchContext<'a> {
    source: &'a GrayMask,
    target: &'a GrayMask,
    gradient_x: &'a Plane,
    gradient_y: &'a Plane,
    direction: i32,
    scale: i32,
}

#[derive(Clone, Copy, Debug, Default)]
struct PatchSums {
    count: f32,
    sum_difference: f32,
    sum_squared_difference: f32,
    sum_gradient_x_difference: f32,
    sum_gradient_y_difference: f32,
}

/// 整个矩形内都没有无效像素。
fn all_valid(image: &GrayMask, patch: &PatchBox) -> bool {
    let stride = image.mask.width + 1;
    let x = patch.x as usize;
    let y = patch.y as usize;
    let right = x + patch.width as usize;
    let bottom = y + patch.height as usize;
    let prefix = &image.invalid_prefix;
    prefix[bottom * stride + right] - prefix[y * stride + right]
        == prefix[bottom * stride + x] - prefix[y * stride + x]
}

fn accumulate_patch<const CHECK_MASKS: bool>(
    context: &PatchContext<'_>,
    source_box: &PatchBox,
    target_box: &PatchBox,
    weights: [f32; 4],
) -> PatchSums {
    let source = context.source;
    let target = context.target;
    let [weight_00, weight_10, weight_01, weight_11] = weights;
    let mut sums = PatchSums::default();
    for dy in 0..source_box.height {
        let sy = (source_box.y + dy) as usize;
        let ty = (target_box.y + dy) as usize;
        for dx in 0..source_box.width {
            let sx = (source_box.x + dx) as usize;
            let tx = (target_box.x + dx) as usize;
            if CHECK_MASKS {
                if !mask_valid(source.mask.at(sx, sy)) {
                    continue;
                }
                if !mask_valid(target.mask.at(tx, ty)) {
                    continue;
                }
            }
            let mut sampled = target.byte_at(tx, ty);
            let interpolate = dx + 1 < source_box.width && dy + 1 < source_box.height;
            if interpolate {
                if CHECK_MASKS
                    && (!mask_valid(target.mask.at(tx + 1, ty))
                        || !mask_valid(target.mask.at(tx, ty + 1))
                        || !mask_valid(target.mask.at(tx + 1, ty + 1)))
                {
                    continue;
                }
                let top = weight_00.mul_add(
                    target.byte_at(tx, ty),
                    weight_10 * target.byte_at(tx + 1, ty),
                );
                let left = weight_01.mul_add(target.byte_at(tx, ty + 1), top);
                sampled = weight_11.mul_add(target.byte_at(tx + 1, ty + 1), left);
            }
            let difference = sampled - source.byte_at(sx, sy);
            let gx = context.gradient_x.at(sx, sy);
            let gy = context.gradient_y.at(sx, sy);
            sums.count += 1.0;
            sums.sum_difference += difference;
            sums.sum_squared_difference =
                difference.mul_add(difference, sums.sum_squared_difference);
            sums.sum_gradient_x_difference = difference.mul_add(gx, sums.sum_gradient_x_difference);
            sums.sum_gradient_y_difference = difference.mul_add(gy, sums.sum_gradient_y_difference);
        }
    }
    sums
}

fn evaluate_patch(
    context: &PatchContext<'_>,
    tensor: &PatchTensor,
    patch_x: usize,
    patch_y: usize,
    horizontal: f32,
    vertical: f32,
) -> PatchStatistics {
    let source = context.source;
    let patch_height = (source.gray.height - PIS_PATCH_SIZE) / PIS_PATCH_STRIDE + 1;
    let Some((source_box, target_box)) = compute_product_patch_boxes(
        patch_x,
        patch_y,
        patch_height,
        source.gray.width,
        source.gray.height,
        horizontal,
        vertical,
    ) else {
        return PatchStatistics::default();
    };

    let sample_origin_x = clamp_f32(
        source_box.x as f32 + horizontal,
        0.0,
        (source.gray.width - 1) as f32,
    );
    let sample_origin_y = clamp_f32(
        source_box.y as f32 + vertical,
        0.0,
        (source.gray.height - 1) as f32,
    );
    let fraction_x = sample_origin_x - sample_origin_x.floor();
    let fraction_y = sample_origin_y - sample_origin_y.floor();
    let one_minus_x = 1.0 - fraction_x;
    let one_minus_y = 1.0 - fraction_y;
    let weights = [
        one_minus_x * one_minus_y,
        fraction_x * one_minus_y,
        one_minus_x * fraction_y,
        fraction_x * fraction_y,
    ];

    measure_patch(context, tensor, &source_box, &target_box, weights)
}

fn measure_patch(
    context: &PatchContext<'_>,
    tensor: &PatchTensor,
    source_box: &PatchBox,
    target_box: &PatchBox,
    weights: [f32; 4],
) -> PatchStatistics {
    let sums = if all_valid(context.source, source_box) && all_valid(context.target, target_box) {
        accumulate_patch::<false>(context, source_box, target_box, weights)
    } else {
        accumulate_patch::<true>(context, source_box, target_box, weights)
    };

    let mut statistics = PatchStatistics::default();
    let count = sums.count;
    if count < 16.0 {
        return statistics;
    }
    statistics.gradient_x =
        sums.sum_gradient_x_difference - sums.sum_difference * tensor.sum_x / count;
    statistics.gradient_y =
        sums.sum_gradient_y_difference - sums.sum_difference * tensor.sum_y / count;
    statistics.error =
        (sums.sum_squared_difference - sums.sum_difference * sums.sum_difference / count) / count;
    statistics.raw_error = sums.sum_squared_difference / count;
    statistics.valid = statistics.error < PATCH_VALIDITY_ERROR;
    statistics
}

// A large vertical probe clips the top patch. Compare zero displacement over the same
// surviving rows so a smaller sample cannot win simply by dropping mismatched pixels.
fn zero_matches_clipped_patch(
    context: &PatchContext<'_>,
    tensor: &PatchTensor,
    patch_x: usize,
    patch_height: usize,
    vertical: f32,
    best: &PatchStatistics,
    last_probe_error: f32,
) -> bool {
    let gray = &context.source.gray;
    let Some((source, target)) = compute_product_patch_boxes(
        patch_x,
        0,
        patch_height,
        gray.width,
        gray.height,
        0.0,
        vertical,
    ) else {
        return false;
    };
    let overlap = if context.direction < 0 {
        source
    } else {
        target
    };
    let zero = measure_patch(context, tensor, &overlap, &overlap, [1.0, 0.0, 0.0, 0.0]);
    zero.valid
        && zero.raw_error < best.raw_error
        && zero.error < best.error
        && (last_probe_error <= 500.0 || (zero.raw_error < 500.0 && zero.error < 250.0))
}

#[expect(
    clippy::neg_cmp_op_on_partial_ord,
    reason = "误差为 NaN 时必须与 C++ 的 !(a < b) 一样判为停止"
)]
fn descend_patch(
    context: &PatchContext<'_>,
    tensor: &PatchTensor,
    patch_x: usize,
    patch_y: usize,
    horizontal: f32,
    vertical: f32,
) -> (f32, f32) {
    let horizontal_limit = ldexp_f32(BASE_HORIZONTAL_FLOW_LIMIT, context.scale);
    let vertical_limit = BASE_VERTICAL_FLOW_LIMIT * (context.scale + 1) as f32;
    let mut determinant = tensor.yy * tensor.xx - tensor.xy * tensor.xy;
    if determinant.abs() < DETERMINANT_EPSILON {
        determinant = DETERMINANT_EPSILON;
    }
    let inverse_xx = tensor.yy / determinant;
    let inverse_xy = -tensor.xy / determinant;
    let inverse_yy = tensor.xx / determinant;

    let entry_horizontal = horizontal;
    let entry_vertical = vertical;
    let mut accepted_horizontal = horizontal;
    let mut accepted_vertical = vertical;
    let mut candidate_horizontal = horizontal;
    let mut candidate_vertical = vertical;
    let mut previous_error = INVALID_PATCH_ERROR;

    for _ in 0..4 {
        let statistics = evaluate_patch(
            context,
            tensor,
            patch_x,
            patch_y,
            candidate_horizontal,
            candidate_vertical,
        );
        let next_horizontal = candidate_horizontal
            - statistics
                .gradient_x
                .mul_add(inverse_xx, statistics.gradient_y * inverse_xy);
        let next_vertical = candidate_vertical
            - statistics
                .gradient_x
                .mul_add(inverse_xy, statistics.gradient_y * inverse_yy);
        let invalid_update = !statistics.valid
            || next_horizontal.abs() > horizontal_limit
            || context.direction as f32 * next_vertical < -horizontal_limit;
        if invalid_update || !(statistics.error < previous_error) {
            break;
        }
        if previous_error <= SMALL_ERROR && previous_error - statistics.error < SMALL_IMPROVEMENT {
            break;
        }
        accepted_horizontal = candidate_horizontal;
        accepted_vertical = candidate_vertical;
        previous_error = statistics.error;
        candidate_horizontal = next_horizontal;
        candidate_vertical = next_vertical;
    }

    let delta_horizontal = accepted_horizontal - entry_horizontal;
    let delta_vertical = accepted_vertical - entry_vertical;
    if (delta_horizontal * delta_horizontal + delta_vertical * delta_vertical).sqrt()
        > MAXIMUM_DESCENT_DISTANCE
    {
        accepted_horizontal = entry_horizontal;
        accepted_vertical = entry_vertical;
    }
    accepted_horizontal = clamp_f32(accepted_horizontal, -horizontal_limit, horizontal_limit);
    accepted_vertical = clamp_f32(accepted_vertical, -vertical_limit, vertical_limit);
    (accepted_horizontal, accepted_vertical)
}

fn resize_flow(
    source: &DenseFlow,
    width: usize,
    height: usize,
    horizontal_scale: f32,
    vertical_scale: f32,
) -> DenseFlow {
    let mut output = DenseFlow {
        horizontal: resize_plane(&source.horizontal, width, height, PlaneQuantization::None),
        vertical: resize_plane(&source.vertical, width, height, PlaneQuantization::None),
    };
    for value in &mut output.horizontal.values {
        *value *= horizontal_scale;
    }
    for value in &mut output.vertical.values {
        *value *= vertical_scale;
    }
    output
}

/// 正向搜索中邻域加权的候选集合；更好的候选会清空此前的候选。
struct ForwardCandidates {
    error: f32,
    weights: Vec<f32>,
    horizontal_values: Vec<f32>,
    vertical_values: Vec<f32>,
}

impl ForwardCandidates {
    fn consider_neighbor(
        &mut self,
        evaluate: impl Fn(f32, f32) -> PatchStatistics,
        horizontal_limit: f32,
        candidate_horizontal: f32,
        candidate_vertical: f32,
        maximum_raw_error: f32,
    ) {
        if candidate_horizontal.abs() > horizontal_limit {
            return;
        }
        let candidate = evaluate(candidate_horizontal, candidate_vertical);
        if !candidate.valid || candidate.raw_error > maximum_raw_error {
            return;
        }
        let difference = candidate.error - self.error;
        if difference > NEIGHBORHOOD_ABSOLUTE_ERROR
            && difference > self.error * NEIGHBORHOOD_RELATIVE_ERROR
        {
            return;
        }
        let weight = 1.0 / max_f32(1.0, candidate.error);
        if self.error - candidate.error >= self.error * NEIGHBORHOOD_RELATIVE_ERROR {
            self.weights.clear();
            self.horizontal_values.clear();
            self.vertical_values.clear();
            self.error = candidate.error;
        }
        self.weights.push(weight);
        self.horizontal_values.push(candidate_horizontal);
        self.vertical_values.push(candidate_vertical);
    }
}

// The fine pass reads the coarse confidence mask using half its own patch-row stride.
// For odd geometries the packed mask can end before the last lookup. The padding is zero.
fn reliable_coarse_match(mask: &[u8], x: usize, y: usize, width: usize, height: usize) -> bool {
    let row = (y.saturating_sub(1) / 2).min((height / 2).saturating_sub(1));
    let row_sum = |r: usize| {
        let offset = width * r / 2;
        let sample = |i: usize| u16::from(mask.get(offset + i).copied().unwrap_or(0));
        sample(x.saturating_sub(1) / 2) + sample(x / 2)
    };
    if y == 2 {
        row_sum(row) + row_sum(row + 1) > 4 * 200
    } else {
        row_sum(row) > 2 * 200
    }
}

// Adding a half-precision product to a half accumulator rounds only once on the GPU.
// Round to odd for the f64-to-f32 intermediate so a value just off a binary16 midpoint
// stays on the same side of it when half_round converts to nearest-even.
fn accumulate_half_product(accumulator: f32, product: f32) -> f32 {
    let exact = f64::from(accumulator) + f64::from(product);
    let nearest = exact as f32;
    let rounded = if nearest.to_bits() & 1 == 0 && f64::from(nearest) != exact {
        if f64::from(nearest) < exact {
            nearest.next_up()
        } else {
            nearest.next_down()
        }
    } else {
        nearest
    };
    half_round(rounded)
}

// The optical-flow seed shader forms four FP16 weights and sums in FP16.
fn sample_coarse_seed(plane: &Plane, x: usize, y: usize, width: usize, height: usize) -> f32 {
    let axis = |i: usize, src: usize, dst: usize| {
        let scale = src as f32 * (1.0 / dst as f32);
        let coordinate = ((i as f32 + 0.5) * scale - 0.5).max(0.0);
        let lo = coordinate as usize;
        (lo, (lo + 1).min(src - 1), coordinate - lo as f32)
    };
    let (x0, x1, fx) = axis(x, plane.width, width);
    let (y0, y1, fy) = axis(y, plane.height, height);
    let rounded_product = |px, py, w| half_round(plane.at(px, py)) * half_round(w);
    let tl = rounded_product(x0, y0, (1.0 - fx) * (1.0 - fy));
    let tr = rounded_product(x1, y0, fx * (1.0 - fy));
    let bl = rounded_product(x0, y1, (1.0 - fx) * fy);
    let br = rounded_product(x1, y1, fx * fy);
    let top = accumulate_half_product(half_round(tl), tr);
    let left = accumulate_half_product(top, bl);
    2.0 * accumulate_half_product(left, br)
}

fn product_forward_search(
    context: &PatchContext<'_>,
    tensors: &[PatchTensor],
    initial: &DenseFlow,
    patch_width: usize,
    patch_height: usize,
    coarse_confidence: &mut [u8],
) -> SparseFlow {
    let direction = context.direction;
    let scale = context.scale;
    let mut output = SparseFlow::new(patch_width, patch_height);
    let horizontal_limit = ldexp_f32(BASE_HORIZONTAL_FLOW_LIMIT, scale);

    // PISFwdCPUNew 按列优先遍历。由于只传播已经计算的左侧和上方 patch，该顺序会影响可观察
    // 结果。
    for patch_x in 0..patch_width {
        for patch_y in 0..patch_height {
            let index = patch_y * patch_width + patch_x;
            let tensor = tensors[index];
            let evaluate = |candidate_horizontal: f32, candidate_vertical: f32| {
                evaluate_patch(
                    context,
                    &tensor,
                    patch_x,
                    patch_y,
                    candidate_horizontal,
                    candidate_vertical,
                )
            };

            let mut horizontal = 0.0_f32;
            let mut vertical = 0.0_f32;
            if scale > 0 {
                let center_x = patch_x * PIS_PATCH_STRIDE + PIS_PATCH_SIZE / 2;
                let center_y = patch_y * PIS_PATCH_STRIDE + PIS_PATCH_SIZE / 2;
                let sample = |plane: &Plane| {
                    sample_coarse_seed(
                        plane,
                        center_x,
                        center_y,
                        context.source.gray.width,
                        context.source.gray.height,
                    )
                };
                horizontal = sample(&initial.horizontal);
                vertical = sample(&initial.vertical);
            }

            let initial_match = evaluate(horizontal, vertical);
            if scale == 0 {
                coarse_confidence[index] =
                    if initial_match.error <= 80.0 && initial_match.raw_error <= 80.0 {
                        255
                    } else {
                        0
                    };
            }
            let mut error = initial_match.error;

            // A reliable coarse match limits the fine search around zero disparity.
            let mut candidates: &[f32] = &[];
            let mut low_reliability_search = false;
            if scale == 0 && error <= 500.0 {
                candidates = &SCALE_ZERO_CANDIDATES;
            } else if scale == 0 && error < PATCH_VALIDITY_ERROR {
                candidates = &SCALE_ZERO_LOW_RELIABILITY_CANDIDATES;
                low_reliability_search = true;
            } else if scale == 1 && error < PATCH_VALIDITY_ERROR && vertical.abs() < 2.2 {
                candidates = if reliable_coarse_match(
                    coarse_confidence,
                    patch_x,
                    patch_y,
                    patch_width,
                    patch_height,
                ) {
                    &SCALE_ONE_RELIABLE_CANDIDATES
                } else {
                    &SCALE_ONE_CANDIDATES
                };
            }
            let mut first_rejected_probe = None;
            if low_reliability_search {
                let mut best = initial_match;
                let mut last_probe_error = initial_match.error;
                let mut reliability = ((500.0 - error) / 1000.0).exp();
                let mut search_stopped = false;
                let mut large_rise_seen = false;
                let mut reliable_candidate_committed = false;
                for &candidate_value in candidates {
                    let candidate_vertical = candidate_value * direction as f32;
                    let candidate = evaluate(0.0, candidate_vertical);
                    last_probe_error = candidate.error;
                    let difference = candidate.error - error;
                    if difference > 1000.0 || (error < 1000.0 && difference > 700.0) {
                        first_rejected_probe.get_or_insert(candidate_value);
                    }
                    let candidate_reliability = ((500.0 - candidate.error) / 1000.0).exp();
                    let improves = !search_stopped
                        && candidate.valid
                        && candidate.raw_error < 8000.0
                        && candidate.error + DISCRETE_CANDIDATE_IMPROVEMENT < error;
                    large_rise_seen = large_rise_seen || difference > 500.0;

                    // PISFwdCPUNew 在单调搜索停止后还有一条恢复路径。仅当最佳匹配很差
                    // （>1000）、随后出现极好 patch（<125），且此前没有上升 500 点时才可到达。
                    // 显式保留该分支也保留了 arm64 产品的状态机顺序。
                    let exceptional_recovery = search_stopped
                        && !large_rise_seen
                        && reliability < 1.0
                        && error > 1000.0
                        && candidate.error < 125.0
                        && candidate.raw_error < 8000.0;
                    let blocks_commit = reliable_candidate_committed && difference > 50.0;
                    let commit = (improves || exceptional_recovery) && !blocks_commit;
                    if commit {
                        first_rejected_probe = None;
                        best = candidate;
                        horizontal = 0.0;
                        vertical = candidate_vertical;
                        error = candidate.error;
                        reliability = candidate_reliability;
                        reliable_candidate_committed =
                            reliable_candidate_committed || candidate_reliability >= 1.0;
                    }

                    // 候选沿局部盆地另一侧上升得足够远后，后续位移更大的探针会被抑制。该标志
                    // 具有粘滞性：之后即使误差更低也不能重新开启搜索，除非进入上面的特殊恢复
                    // 路径。
                    if !commit {
                        let reliability_drop = reliability - candidate_reliability;
                        let reliability_stop = reliability_drop > 0.1
                            || (reliability_drop > 0.05 && reliability < 0.3);
                        search_stopped = search_stopped
                            || large_rise_seen
                            || difference > error * 0.1
                            || reliability_stop;
                    }
                }
                if patch_y == 0
                    && vertical != 0.0
                    && zero_matches_clipped_patch(
                        context,
                        &tensor,
                        patch_x,
                        patch_height,
                        vertical,
                        &best,
                        last_probe_error,
                    )
                {
                    // The score still determines the weight of this patch during propagation.
                    vertical = 0.0;
                }
            } else {
                for (candidate_index, &candidate_value) in candidates.iter().enumerate() {
                    let candidate_vertical = candidate_value * direction as f32;
                    let candidate = evaluate(0.0, candidate_vertical);
                    // 第一个探针之后，PIS 把相对当前最佳误差上升 60% 视为越过局部最小值的
                    // 另一侧，并抑制剩余项。
                    if candidate_index != 0 && candidate.error > error * 1.6 {
                        break;
                    }
                    if candidate.valid && candidate.error + DISCRETE_CANDIDATE_IMPROVEMENT < error {
                        horizontal = 0.0;
                        vertical = candidate_vertical;
                        error = candidate.error;
                    }
                }
            }

            let mut neighborhood = ForwardCandidates {
                error,
                weights: vec![1.0 / max_f32(1.0, error)],
                horizontal_values: vec![horizontal],
                vertical_values: vec![vertical],
            };

            // If the seed has too few valid pixels, preserve its disparity. Propagating a
            // better-scoring neighbor here can drag subsequent patches across a masked edge.
            if initial_match.valid {
                // The first column's left candidate comes from the zero-padded row stride.
                let (left_x, left_y) = if patch_x > 0 {
                    (output.horizontal[index - 1], output.vertical[index - 1])
                } else {
                    (0.0, 0.0)
                };
                // Only horizontal propagation checks the uncentered photometric error.
                // Vertically adjacent patches can differ in exposure across the lens overlap.
                // A rejected coarse probe bounds how far the preceding column can propagate.
                if first_rejected_probe.is_none_or(|probe| left_y.abs() - probe < 0.5) {
                    neighborhood.consider_neighbor(
                        evaluate,
                        horizontal_limit,
                        left_x,
                        left_y,
                        8000.0,
                    );
                }
                if patch_y > 0 {
                    let top = index - patch_width;
                    neighborhood.consider_neighbor(
                        evaluate,
                        horizontal_limit,
                        output.horizontal[top],
                        output.vertical[top],
                        f32::INFINITY,
                    );
                }
            }

            let mut weight_sum = 0.0_f32;
            let mut weighted_horizontal = 0.0_f32;
            let mut weighted_vertical = 0.0_f32;
            for ((&weight, &candidate_horizontal), &candidate_vertical) in neighborhood
                .weights
                .iter()
                .zip(&neighborhood.horizontal_values)
                .zip(&neighborhood.vertical_values)
            {
                weight_sum += weight;
                weighted_horizontal = weight.mul_add(candidate_horizontal, weighted_horizontal);
                weighted_vertical = weight.mul_add(candidate_vertical, weighted_vertical);
            }
            if weight_sum >= NEIGHBORHOOD_WEIGHT_EPSILON {
                horizontal = weighted_horizontal / weight_sum;
                vertical = weighted_vertical / weight_sum;
            }

            let refined = descend_patch(context, &tensor, patch_x, patch_y, horizontal, vertical);
            output.horizontal[index] = refined.0;
            output.vertical[index] = refined.1;
        }
    }
    output
}

fn ceil_divide_by_stride(value: i32) -> i32 {
    let stride = PIS_PATCH_STRIDE as i32;
    if value > 0 {
        return (value + stride - 1) / stride;
    }
    value / stride
}

fn densify(source: &GrayMask, target: &GrayMask, sparse: &SparseFlow) -> DenseFlow {
    let mut output = DenseFlow {
        horizontal: Plane::new(source.gray.width, source.gray.height),
        vertical: Plane::new(source.gray.width, source.gray.height),
    };
    let sparse_width = sparse.width as i32;
    let sparse_height = sparse.height as i32;
    let maximum_x = source.gray.width as f32 - DENSIFICATION_EDGE;
    let maximum_y = source.gray.height as f32 - DENSIFICATION_EDGE;
    let patch_size = PIS_PATCH_SIZE as i32;
    for y in 0..source.gray.height {
        // The remaining rows and columns beyond the final full patch inherit its displacement.
        let start_y = ceil_divide_by_stride(y as i32 + 1 - patch_size).clamp(0, sparse_height - 1);
        let end_y = (sparse_height - 1).min((y / PIS_PATCH_STRIDE) as i32);
        for x in 0..source.gray.width {
            let start_x =
                ceil_divide_by_stride(x as i32 + 1 - patch_size).clamp(0, sparse_width - 1);
            let end_x = (sparse_width - 1).min((x / PIS_PATCH_STRIDE) as i32);
            let mut weighted_horizontal = 0.0_f32;
            let mut weighted_vertical = 0.0_f32;
            let mut weight_sum = 0.0_f32;
            for patch_y in start_y..=end_y {
                for patch_x in start_x..=end_x {
                    let index = patch_y as usize * sparse.width + patch_x as usize;
                    let horizontal = sparse.horizontal[index];
                    let vertical = sparse.vertical[index];
                    let target_x = clamp_f32(x as f32 + horizontal, 0.0, maximum_x);
                    let target_y = clamp_f32(y as f32 + vertical, 0.0, maximum_y);
                    let sampled =
                        bilinear_sample(&target.gray, f64::from(target_x), f64::from(target_y));
                    let residual = (sampled - source.gray.at(x, y)) * 255.0;
                    let weight = 1.0 / max_f32(1.0, residual.abs());
                    weighted_horizontal += horizontal * weight;
                    weighted_vertical += vertical * weight;
                    weight_sum += weight;
                }
            }
            if weight_sum > 0.0 {
                output
                    .horizontal
                    .set(x, y, weighted_horizontal / weight_sum);
                output.vertical.set(x, y, weighted_vertical / weight_sum);
            }
        }
    }
    output
}

/// 反向搜索中邻域加权的候选集合，最多当前值加两个邻居。
struct BackwardCandidates {
    comparison_error: f32,
    current_valid: bool,
    count: usize,
    weights: [f32; 3],
    horizontal_values: [f32; 3],
    vertical_values: [f32; 3],
}

fn inverse_error_weight(error: f32) -> f32 {
    (1.0 / max_f64(1.0, f64::from(error))) as f32
}

impl BackwardCandidates {
    fn consider_neighbor(
        &mut self,
        context: &PatchContext<'_>,
        evaluate: impl Fn(f32, f32) -> PatchStatistics,
        horizontal_limit: f32,
        candidate_horizontal: f32,
        candidate_vertical: f32,
    ) {
        let candidate = evaluate(candidate_horizontal, candidate_vertical);
        if !candidate.valid
            || candidate_horizontal.abs() > horizontal_limit
            || context.direction as f32 * candidate_vertical < -BASE_HORIZONTAL_FLOW_LIMIT
        {
            return;
        }

        let error_increase = candidate.error - self.comparison_error;
        if error_increase > NEIGHBORHOOD_ABSOLUTE_ERROR
            && error_increase > self.comparison_error * NEIGHBORHOOD_RELATIVE_ERROR
        {
            return;
        }

        // 只有在金字塔第 1 层且匹配很强时，有效邻居才能挽救当前无效 patch；产品实现对每个
        // 当前有效 patch 都会绕过该条件。
        let rescued = context.scale == 1 && candidate.error < 80.0;
        if !self.current_valid && !rescued {
            return;
        }

        if self.comparison_error - candidate.error
            >= self.comparison_error * NEIGHBORHOOD_RELATIVE_ERROR
        {
            self.count = 0;
            self.comparison_error = candidate.error;
        }
        self.weights[self.count] = inverse_error_weight(candidate.error);
        self.horizontal_values[self.count] = candidate_horizontal;
        self.vertical_values[self.count] = candidate_vertical;
        self.count += 1;
    }
}

fn product_backward_search(
    context: &PatchContext<'_>,
    tensors: &[PatchTensor],
    flow: &mut SparseFlow,
) {
    if flow.width == 0 || flow.height == 0 {
        return;
    }

    let horizontal_limit = ldexp_f32(BASE_HORIZONTAL_FLOW_LIMIT, context.scale);

    // PISBwdCPU 从右下向左上遍历稀疏网格，因此右侧和下方候选已经更新。最后一列环绕到仍只有
    // 正向结果的第一列，从而保留全景的水平周期边界。
    for patch_y in (0..flow.height).rev() {
        for patch_x in (0..flow.width).rev() {
            let index = patch_y * flow.width + patch_x;
            let tensor = tensors[index];
            let evaluate = |candidate_horizontal: f32, candidate_vertical: f32| {
                evaluate_patch(
                    context,
                    &tensor,
                    patch_x,
                    patch_y,
                    candidate_horizontal,
                    candidate_vertical,
                )
            };

            let current_horizontal = flow.horizontal[index];
            let current_vertical = flow.vertical[index];
            let current = evaluate(current_horizontal, current_vertical);
            let mut candidates = BackwardCandidates {
                comparison_error: current.error,
                current_valid: current.valid,
                count: 1,
                weights: [inverse_error_weight(current.error), 0.0, 0.0],
                horizontal_values: [current_horizontal, 0.0, 0.0],
                vertical_values: [current_vertical, 0.0, 0.0],
            };

            let right_x = if patch_x + 1 < flow.width {
                patch_x + 1
            } else {
                0
            };
            let right = patch_y * flow.width + right_x;
            candidates.consider_neighbor(
                context,
                evaluate,
                horizontal_limit,
                flow.horizontal[right],
                flow.vertical[right],
            );
            if patch_y + 1 < flow.height {
                let below = index + flow.width;
                candidates.consider_neighbor(
                    context,
                    evaluate,
                    horizontal_limit,
                    flow.horizontal[below],
                    flow.vertical[below],
                );
            }

            let mut weight_sum = 0.0_f32;
            let mut weighted_horizontal = 0.0_f32;
            let mut weighted_vertical = 0.0_f32;
            for candidate_index in 0..candidates.count {
                let weight = candidates.weights[candidate_index];
                weight_sum += weight;
                weighted_horizontal = weight.mul_add(
                    candidates.horizontal_values[candidate_index],
                    weighted_horizontal,
                );
                weighted_vertical = weight.mul_add(
                    candidates.vertical_values[candidate_index],
                    weighted_vertical,
                );
            }
            if weight_sum >= NEIGHBORHOOD_WEIGHT_EPSILON {
                flow.horizontal[index] = weighted_horizontal / weight_sum;
                flow.vertical[index] = weighted_vertical / weight_sum;
            }
        }
    }
}

fn estimate_one_direction(
    source_pyramid: &[GrayMask],
    target_pyramid: &[GrayMask],
    direction: i32,
) -> DenseFlow {
    let mut dense = DenseFlow::default();
    let mut coarse_confidence = Vec::new();
    // PIS numbers the initial coarse search zero. Every finer pass samples the upscaled seed.
    for (scale, (source, target)) in source_pyramid.iter().zip(target_pyramid).rev().enumerate() {
        let (gradient_x, gradient_y) = sobel_gradient(source);
        let patch_width = (source.gray.width - PIS_PATCH_SIZE) / PIS_PATCH_STRIDE + 1;
        let patch_height = (source.gray.height - PIS_PATCH_SIZE) / PIS_PATCH_STRIDE + 1;
        let tensors = compute_patch_tensors(&gradient_x, &gradient_y, patch_width, patch_height);
        let context = PatchContext {
            source,
            target,
            gradient_x: &gradient_x,
            gradient_y: &gradient_y,
            direction,
            scale: scale as i32,
        };
        if scale == 0 {
            coarse_confidence.resize(patch_width * patch_height, 0);
        }
        let mut sparse = product_forward_search(
            &context,
            &tensors,
            &dense,
            patch_width,
            patch_height,
            &mut coarse_confidence,
        );
        product_backward_search(&context, &tensors, &mut sparse);
        if scale + 1 == source_pyramid.len() {
            // The two ends of each finest-level patch row cover the same panorama seam.
            sparse.average_panorama_edges();
        }
        dense = densify(source, target, &sparse);
    }
    dense
}

fn remove_horizontal_border(source: &Plane, border_each_side: usize, output_width: usize) -> Plane {
    let mut output = Plane::new(output_width, source.height);
    for y in 0..source.height {
        let start = y * source.width + border_each_side;
        output.values[y * output_width..(y + 1) * output_width]
            .copy_from_slice(&source.values[start..start + output_width]);
    }
    output
}

fn box_reflect_coordinate(mut coordinate: isize, length: usize) -> usize {
    if length <= 1 {
        return 0;
    }
    let size = length as isize;
    while coordinate < 0 || coordinate >= size {
        coordinate = if coordinate < 0 {
            -coordinate - 1
        } else {
            coordinate
        };
        if coordinate >= size {
            coordinate = size * 2 - coordinate - 1;
        }
    }
    coordinate as usize
}

fn merge_and_filter_component(
    first_to_second: &Plane,
    second_to_first: &Plane,
    apply_filter: bool,
) -> Plane {
    let mut output = Plane::new(first_to_second.width, first_to_second.height);
    if !apply_filter {
        for ((value, &forward), &backward) in output
            .values
            .iter_mut()
            .zip(&first_to_second.values)
            .zip(&second_to_first.values)
        {
            *value = (forward - backward) * 0.5;
        }
        return output;
    }

    // boxfilterX 读取两张方向纹理并累加其差值的一半；全景 X 边界只做一次周期环绕。
    let mut temporary = Plane::new(first_to_second.width, first_to_second.height);
    let width = first_to_second.width as isize;
    for y in 0..first_to_second.height {
        for x in 0..first_to_second.width {
            let mut sum = 0.0_f32;
            for offset in -2_isize..=2 {
                let mut coordinate = x as isize + offset;
                if coordinate < 0 {
                    coordinate += width;
                } else if coordinate >= width {
                    coordinate -= width;
                }
                let sx = coordinate as usize;
                sum += (first_to_second.at(sx, y) - second_to_first.at(sx, y)) * 0.5;
            }
            temporary.set(x, y, sum * 0.2);
        }
    }

    // The vertical filter repeats the edge sample on both sides.
    for y in 0..first_to_second.height {
        for x in 0..first_to_second.width {
            let mut sum = 0.0_f32;
            for offset in -2_isize..=2 {
                let sy = box_reflect_coordinate(y as isize + offset, first_to_second.height);
                sum += temporary.at(x, sy);
            }
            output.set(x, y, sum * 0.2);
        }
    }
    output
}

fn merge_product_flow(
    first_to_second: &DenseFlow,
    second_to_first: &DenseFlow,
    apply_filter: bool,
) -> DenseFlow {
    DenseFlow {
        horizontal: merge_and_filter_component(
            &first_to_second.horizontal,
            &second_to_first.horizontal,
            apply_filter,
        ),
        vertical: merge_and_filter_component(
            &first_to_second.vertical,
            &second_to_first.vertical,
            apply_filter,
        ),
    }
}

fn pack_flow_field(flow: &DenseFlow) -> Flow {
    let width = flow.horizontal.width;
    let height = flow.horizontal.height;
    let row_stride = width * 2;
    let mut values = vec![0.0_f32; row_stride * height];
    for y in 0..height {
        for x in 0..width {
            values[y * row_stride + x * 2] = flow.horizontal.at(x, y);
            values[y * row_stride + x * 2 + 1] = flow.vertical.at(x, y);
        }
    }
    Flow {
        width,
        height,
        row_stride,
        values,
    }
}

fn scale_to_input(product_flow: &DenseFlow, width: usize, height: usize) -> Flow {
    let resized = resize_flow(
        product_flow,
        width,
        height,
        width as f32 / product_flow.horizontal.width as f32,
        height as f32 / product_flow.horizontal.height as f32,
    );
    pack_flow_field(&resized)
}

#[derive(Clone, Copy, Debug)]
struct FlowSampleAxis {
    first: usize,
    second: usize,
    fraction: f32,
}

fn flow_sample_axis(normalized: f32, extent: usize) -> FlowSampleAxis {
    let source = normalized.mul_add(extent as f32, -0.5);
    let clamped = clamp_f32(source, 0.0, (extent - 1) as f32);
    let first = clamped.floor() as usize;
    FlowSampleAxis {
        first,
        second: (first + 1).min(extent - 1),
        fraction: clamped - first as f32,
    }
}

fn sample_flow_normalized(
    flow: &FlowView<'_>,
    horizontal: &FlowSampleAxis,
    vertical: &FlowSampleAxis,
) -> [f32; 2] {
    let (x0, x1) = (horizontal.first, horizontal.second);
    let (y0, y1) = (vertical.first, vertical.second);
    let (tx, ty) = (horizontal.fraction, vertical.fraction);
    let mut output = [0.0_f32; 2];
    for (channel, value) in output.iter_mut().enumerate() {
        let top_left = flow.data[y0 * flow.row_stride + x0 * 2 + channel];
        let top_right = flow.data[y0 * flow.row_stride + x1 * 2 + channel];
        let bottom_left = flow.data[y1 * flow.row_stride + x0 * 2 + channel];
        let bottom_right = flow.data[y1 * flow.row_stride + x1 * 2 + channel];
        let top = (top_right - top_left).mul_add(tx, top_left);
        let bottom = (bottom_right - bottom_left).mul_add(tx, bottom_left);
        *value = (bottom - top).mul_add(ty, top);
    }
    output
}

/// 在像素中心坐标 `(center_x, center_y)` 双线性采样，写入 `destination` 的每个通道。
///
/// C++ 在 arm64 上对四通道有一条 NEON 分支：四个物理通道独立计算，保留与标量相同的 FMA
/// 顺序（`vfmaq_n_f32(a, b-a, t)` 即 `fma(b-a, t, a)`），钳制到 [0, 255] 后用 FCVTAU
/// 舍入（远离零，等同于正数上的 `std::lround`）。因此这里的标量实现与它逐位一致。
fn sample_image_at_center(image: &View<'_>, center_x: f32, center_y: f32, destination: &mut [u8]) {
    let channels = channel_count(image.format);
    let pixel_x = clamp_f32(center_x - 0.5, 0.0, (image.width - 1) as f32);
    let pixel_y = clamp_f32(center_y - 0.5, 0.0, (image.height - 1) as f32);
    let x0 = pixel_x.floor() as usize;
    let y0 = pixel_y.floor() as usize;
    let x1 = (x0 + 1).min(image.width - 1);
    let y1 = (y0 + 1).min(image.height - 1);
    let tx = pixel_x - x0 as f32;
    let ty = pixel_y - y0 as f32;
    let row0 = image.row(y0);
    let row1 = image.row(y1);
    for (channel, output) in destination.iter_mut().enumerate().take(channels) {
        let a = f32::from(row0[x0 * channels + channel]);
        let b = f32::from(row0[x1 * channels + channel]);
        let c = f32::from(row1[x0 * channels + channel]);
        let d = f32::from(row1[x1 * channels + channel]);
        let top = (b - a).mul_add(tx, a);
        let bottom = (d - c).mul_add(tx, c);
        *output = clamp_f32((bottom - top).mul_add(ty, top), 0.0, 255.0).round() as u8;
    }
}

/// 校验两路输入并推出产品网格几何：`(computation_width, computation_height, border)`。
fn validate_geometry(
    first: &View<'_>,
    second: &View<'_>,
    options: PisFlowOptions,
) -> Result<(usize, usize, usize)> {
    first.validate()?;
    second.validate()?;
    if first.width != second.width || first.height != second.height {
        return Err(error(
            ErrorCode::InvalidArgument,
            "PIS 光流的两张输入必须具有相同尺寸",
        ));
    }
    if first.format != second.format {
        return Err(error(
            ErrorCode::InvalidFormat,
            "PIS 光流的两张输入必须具有相同像素格式",
        ));
    }
    if options.coarsest_scale != 1 && options.coarsest_scale != 2 {
        return Err(error(
            ErrorCode::InvalidArgument,
            "DJI PIS coarsestScale must be the recovered value 1 or 2",
        ));
    }
    let computation_height = if options.coarsest_scale == 2 {
        PIS_LARGE_FLOW_HEIGHT
    } else {
        PIS_DEFAULT_FLOW_HEIGHT
    };
    if product_overflows(first.width, computation_height) {
        return Err(error(
            ErrorCode::OutOfBounds,
            "PIS computation width overflows",
        ));
    }
    let computation_width = first.width * computation_height / first.height;
    let border_factor = (computation_height * 69) >> 10;
    if product_overflows(border_factor, PIS_PATCH_SIZE) {
        return Err(error(
            ErrorCode::OutOfBounds,
            "PIS horizontal border overflows",
        ));
    }
    let border = border_factor * PIS_PATCH_SIZE;
    if computation_width == 0 || (border & 1) != 0 {
        return Err(error(
            ErrorCode::Unsupported,
            "input aspect ratio cannot form DJI's PIS grid",
        ));
    }
    let mut level_width = computation_width + border;
    let mut level_height = computation_height;
    for _ in 0..=options.coarsest_scale {
        if level_width < PIS_PATCH_SIZE || level_height < PIS_PATCH_SIZE {
            return Err(error(
                ErrorCode::Unsupported,
                "input aspect ratio is too narrow for DJI's 8x8 PIS patches",
            ));
        }
        level_width /= 2;
        level_height /= 2;
    }
    if product_overflows(first.width, 2) || product_overflows(first.width * 2, first.height) {
        return Err(error(
            ErrorCode::OutOfBounds,
            "PIS output flow allocation overflows",
        ));
    }
    Ok((computation_width, computation_height, border))
}

fn read_prepared_low(image: &View<'_>) -> DownsampledColor {
    let mut output = DownsampledColor::default();
    for (channel, plane) in output.channels.iter_mut().enumerate() {
        *plane = extract_image_channel(image, channel);
    }
    output
}

fn estimate_pis_flow_core(
    first: &View<'_>,
    second: &View<'_>,
    first_prepared_low: Option<&View<'_>>,
    second_prepared_low: Option<&View<'_>>,
    options: PisFlowOptions,
    temporal_state: Option<&mut TemporalImpl>,
) -> Result<BidirectionalFlow> {
    let (computation_width, computation_height, border) =
        validate_geometry(first, second, options)?;
    let geometry = TemporalGeometry {
        computation_width,
        computation_height,
        horizontal_border: border,
        coarsest_scale: options.coarsest_scale,
        first_format: first.format,
        second_format: second.format,
    };
    if let Some(state) = temporal_state.as_deref() {
        validate_temporal_state_geometry(state, &geometry)?;
    }

    let (first_color, second_color) = if first_prepared_low.is_some()
        || second_prepared_low.is_some()
    {
        let (Some(first_low), Some(second_low)) = (first_prepared_low, second_prepared_low) else {
            return Err(error(
                ErrorCode::InvalidArgument,
                "PIS prepared low 必须同时提供两张纹理",
            ));
        };
        first_low.validate()?;
        second_low.validate()?;
        if first_low.width != computation_width
            || first_low.height != computation_height
            || second_low.width != computation_width
            || second_low.height != computation_height
        {
            return Err(error(
                ErrorCode::InvalidArgument,
                "PIS prepared low 尺寸必须精确匹配产品计算网格",
            ));
        }
        if first_low.format != first.format
            || second_low.format != second.format
            || first.format != second.format
            || (first.format != ChannelOrder::Rgba && first.format != ChannelOrder::Bgra)
        {
            return Err(error(
                ErrorCode::InvalidFormat,
                "PIS prepared low 必须与 full U/D 使用相同的 RGBA8/BGRA8 格式",
            ));
        }
        (read_prepared_low(first_low), read_prepared_low(second_low))
    } else {
        (
            anti_aliasing_downsample(first, computation_width, computation_height),
            anti_aliasing_downsample(second, computation_width, computation_height),
        )
    };
    let first_base = convert_downsampled_color(&first_color, options.use_alpha_mask);
    let second_base = convert_downsampled_color(&second_color, options.use_alpha_mask);
    let border_each_side = border / 2;
    let temporal_colors = if temporal_state.is_some() {
        Some((
            add_horizontal_wrap_color(first_color, border_each_side),
            add_horizontal_wrap_color(second_color, border_each_side),
        ))
    } else {
        None
    };
    let first_base = add_horizontal_wrap_gray(first_base, border_each_side);
    let second_base = add_horizontal_wrap_gray(second_base, border_each_side);
    let first_pyramid = build_pyramid(first_base, options.coarsest_scale);
    let second_pyramid = build_pyramid(second_base, options.coarsest_scale);

    // Studio 分别以 cur_dir=-1 和 cur_dir=+1 分派两个 PIS 方向。
    // 两个方向只读已完成的金字塔，各自拥有全部搜索状态。在触碰共享的时域历史之前汇合；
    // 绝不并行同一方向内按依赖顺序传播的 patch。
    let (mut forward, mut backward) = std::thread::scope(|scope| {
        let forward_task = scope.spawn(|| {
            apply_worker_qos_class();
            estimate_one_direction(&first_pyramid, &second_pyramid, -1)
        });
        let backward = estimate_one_direction(&second_pyramid, &first_pyramid, 1);
        match forward_task.join() {
            Ok(forward) => (forward, backward),
            // 与 C++ `future::get()` 重新抛出异常一致：把工作线程的 panic 原样传回。
            Err(payload) => std::panic::resume_unwind(payload),
        }
    });
    if let (Some(state), Some((first_temporal_color, second_temporal_color))) =
        (temporal_state, temporal_colors)
    {
        apply_product_temporal_filter(
            &mut forward,
            &mut backward,
            first_temporal_color,
            second_temporal_color,
            &geometry,
            state,
        );
    }
    forward.horizontal =
        remove_horizontal_border(&forward.horizontal, border_each_side, computation_width);
    forward.vertical =
        remove_horizontal_border(&forward.vertical, border_each_side, computation_width);
    backward.horizontal =
        remove_horizontal_border(&backward.horizontal, border_each_side, computation_width);
    backward.vertical =
        remove_horizontal_border(&backward.vertical, border_each_side, computation_width);

    let alignment = merge_product_flow(&forward, &backward, options.apply_product_filter);

    let mut result = BidirectionalFlow {
        first_to_second_grid: to_flow_buffer(pack_flow_field(&forward)),
        second_to_first_grid: to_flow_buffer(pack_flow_field(&backward)),
        alignment_grid: to_flow_buffer(pack_flow_field(&alignment)),
        ..BidirectionalFlow::default()
    };
    if options.materialize_diagnostic_fields {
        result.first_to_second =
            to_flow_buffer(scale_to_input(&forward, first.width, first.height));
        result.second_to_first =
            to_flow_buffer(scale_to_input(&backward, first.width, first.height));
        result.alignment = to_flow_buffer(scale_to_input(&alignment, first.width, first.height));
    }
    result.computation_width = computation_width;
    result.computation_height = computation_height;
    result.horizontal_border = border;
    result.flow_scale_w = first.width as f32 / computation_width as f32;
    result.flow_scale_h = first.height as f32 / computation_height as f32;
    Ok(result)
}

/// 每个输出列的归一化坐标与光流网格邻居。
#[derive(Clone, Copy, Debug)]
struct WarpColumn {
    normalized: f32,
    sample: FlowSampleAxis,
}

fn warp_flow_aligned_pair_from_views(
    upper: &View<'_>,
    lower: &View<'_>,
    upper_to_lower: &FlowView<'_>,
    options: FlowWarpOptions,
) -> Result<(Image, Image)> {
    upper.validate()?;
    lower.validate()?;
    upper_to_lower.validate()?;
    if upper.width != lower.width || upper.height != lower.height || upper.format != lower.format {
        return Err(error(
            ErrorCode::InvalidArgument,
            "DJI flow warp inputs must have identical dimensions and formats",
        ));
    }
    if !options.scale_factor_w.is_finite()
        || !options.scale_factor_h.is_finite()
        || options.scale_factor_w <= 0.0
        || options.scale_factor_h <= 0.0
    {
        return Err(error(
            ErrorCode::InvalidArgument,
            "DJI flow warp scale factors must be finite and positive",
        ));
    }
    if upper.width > i32::MAX as usize || upper.height > i32::MAX as usize {
        return Err(error(
            ErrorCode::OutOfBounds,
            "DJI flow warp image dimensions exceed int32",
        ));
    }

    let mut upper_output = Image::allocate(upper.width, upper.height, upper.format)?;
    let mut lower_output = Image::allocate(lower.width, lower.height, lower.format)?;
    let width = upper.width as f32;
    let height = upper.height as f32;

    // 归一化坐标和网格邻居只取决于输出列，与当前行和光流取值无关。保留原有的除法与
    // clamp/floor 算术，但每列只算一次而不是每个像素算一次。
    let columns: Vec<WarpColumn> = (0..upper.width)
        .map(|x| {
            let u = (x as f32 + 0.5) / width;
            WarpColumn {
                normalized: u,
                sample: flow_sample_axis(u, upper_to_lower.width),
            }
        })
        .collect();

    let invalid_flow = AtomicBool::new(false);
    let channels = channel_count(upper.format);
    let upper_stride = upper_output.row_stride;
    let lower_stride = lower_output.row_stride;
    let upper_pixels = SharedMut::new(&mut upper_output.pixels);
    let lower_pixels = SharedMut::new(&mut lower_output.pixels);
    let scale_w = options.scale_factor_w;
    let scale_h = options.scale_factor_h;
    parallel_for_rows(upper.height, |begin, end| {
        for y in begin..end {
            // SAFETY: `parallel_for_rows` 交出的行区间互不重叠，第 `y` 行的字节只在这里被取
            // 一次，因此这段切片在本次回调期间是独占的。
            let upper_row = unsafe { upper_pixels.slice(y * upper_stride, (y + 1) * upper_stride) };
            // SAFETY: 同上，下图输出与上图输出是两块独立缓冲。
            let lower_row = unsafe { lower_pixels.slice(y * lower_stride, (y + 1) * lower_stride) };
            let t = (y as f32 + 0.5) / height;
            let vertical = flow_sample_axis(t, upper_to_lower.height);
            for (x, column) in columns.iter().enumerate() {
                let u = column.normalized;
                let flow = sample_flow_normalized(upper_to_lower, &column.sample, &vertical);
                if !flow[0].is_finite() || !flow[1].is_finite() {
                    invalid_flow.store(true, Ordering::Relaxed);
                    continue;
                }

                let upper_pixel = &mut upper_row[x * channels..(x + 1) * channels];
                let lower_pixel = &mut lower_row[x * channels..(x + 1) * channels];

                // FlowResizeWithRGBAWarpFragment 先在像素中心坐标中检查范围，再为纹理采样器
                // 做归一化。显式收缩与 Metal 参考在任何编译器上一致；否则 GCC 与 Clang 会
                // 选择不同的 FMA 项。
                let upper_center_y = (-scale_h).mul_add(flow[1], height) * t;
                if upper_center_y >= 0.0 && upper_center_y < height {
                    let mut upper_center_x = width.mul_add(u, (scale_h * flow[0]) * (-t));
                    if upper_center_x < 0.0 {
                        upper_center_x += width;
                    }
                    if upper_center_x >= width {
                        upper_center_x -= width;
                    }
                    sample_image_at_center(upper, upper_center_x, upper_center_y, upper_pixel);
                } else {
                    upper_pixel.fill(0);
                }

                let one_minus_t = 1.0 - t;
                let lower_center_y = height.mul_add(t, (scale_w * flow[1]) * one_minus_t);
                if lower_center_y >= 0.0 && lower_center_y < height {
                    let mut lower_center_x = width.mul_add(u, (scale_w * flow[0]) * one_minus_t);
                    if lower_center_x < 0.0 {
                        lower_center_x += width;
                    }
                    if lower_center_x >= width {
                        lower_center_x -= width;
                    }
                    sample_image_at_center(lower, lower_center_x, lower_center_y, lower_pixel);
                } else {
                    lower_pixel.fill(0);
                }
            }
        }
    });
    if invalid_flow.load(Ordering::Relaxed) {
        return Err(error(
            ErrorCode::InvalidArgument,
            "DJI flow warp field contains a non-finite value",
        ));
    }
    Ok((upper_output, lower_output))
}

fn warp_flow_aligned_pair_with_flow_from_views(
    upper: &View<'_>,
    lower: &View<'_>,
    flow: &BidirectionalFlow,
) -> Result<(Image, Image)> {
    let grid = flow.alignment_grid.span();
    grid.validate()?;
    if flow.computation_width != flow.alignment_grid.width
        || flow.computation_height != flow.alignment_grid.height
    {
        return Err(error(
            ErrorCode::InvalidArgument,
            "DJI PIS product flow geometry and grid dimensions differ",
        ));
    }
    warp_flow_aligned_pair_from_views(
        upper,
        lower,
        &to_flow_view(&grid),
        FlowWarpOptions {
            scale_factor_w: flow.flow_scale_w,
            scale_factor_h: flow.flow_scale_h,
        },
    )
}

fn update_warped_mask_boundaries_from_views(
    upper: &View<'_>,
    lower: &View<'_>,
    coverage_threshold: f32,
) -> Result<WarpedMaskBoundaries> {
    upper.validate()?;
    lower.validate()?;
    if upper.width != lower.width
        || upper.height != lower.height
        || upper.format != lower.format
        || !has_alpha(upper.format)
    {
        return Err(error(
            ErrorCode::InvalidArgument,
            "DJI warp 掩码刷新要求两张同尺寸、同格式的四通道 alpha 图像",
        ));
    }
    if !coverage_threshold.is_finite()
        || coverage_threshold < 0.0
        || coverage_threshold > 1.0
        || upper.height > i32::MAX as usize
    {
        return Err(error(
            ErrorCode::InvalidArgument,
            "DJI warp 掩码覆盖阈值或图像高度无效",
        ));
    }

    let mut output = WarpedMaskBoundaries {
        first_image_last_valid_row: vec![(upper.height - 1) as i32; upper.width],
        second_image_first_valid_row: vec![0; upper.width],
    };
    {
        let first_rows = SharedMut::new(&mut output.first_image_last_valid_row);
        let second_rows = SharedMut::new(&mut output.second_image_first_valid_row);
        let scan_columns = |begin: usize, end: usize| {
            for x in begin..end {
                // imageR/lower 的有效区朝向底部。着色器自底向上扫描，遇到首个低于阈值的
                // alpha 后保存 y + 1。
                for y in (0..lower.height).rev() {
                    let alpha = f32::from(lower.data[y * lower.row_stride + x * 4 + 3]) / 255.0;
                    if alpha < coverage_threshold {
                        // SAFETY: 列区间互不重叠，第 `x` 列只由本次回调写入。
                        unsafe { second_rows.write(x, (y + 1) as i32) };
                        break;
                    }
                }

                // imageL/upper 的有效区朝向顶部。首个低于阈值的样本映射到前一行，并按产品
                // 规则钳制到零。
                for y in 0..upper.height {
                    let alpha = f32::from(upper.data[y * upper.row_stride + x * 4 + 3]) / 255.0;
                    if alpha < coverage_threshold {
                        let row = if y == 0 { 0 } else { (y - 1) as i32 };
                        // SAFETY: 列区间互不重叠，第 `x` 列只由本次回调写入。
                        unsafe { first_rows.write(x, row) };
                        break;
                    }
                }
            }
        };
        if upper.width >= 256 && upper.height >= 128 {
            parallel_for_rows(upper.width, scan_columns);
        } else {
            scan_columns(0, upper.width);
        }
    }
    Ok(output)
}

// ---- 公开入口：在这里做一次 ImageSpan/View 与 Image/ImageBuffer 的转换 ----

/// DJI Studio 传统 `PISFlowAB` 路径的无依赖 CPU 重建。
///
/// 输入尺寸和像素格式必须一致，返回位移使用原始输入的像素坐标系。给出
/// `temporal_state` 时应用产品时域滤波并更新该状态。
///
/// # Errors
///
/// 输入不是合法的 8 bit 图像、两路尺寸或格式不一致、`coarsest_scale` 不是 1 或 2、
/// 宽高比无法形成 PIS 网格、尺寸计算溢出，或时域状态几何与本次不一致时返回错误。
pub fn estimate_pis_flow(
    first: &ImageSpan<'_>,
    second: &ImageSpan<'_>,
    options: PisFlowOptions,
    temporal_state: Option<&mut PisTemporalState>,
) -> Result<BidirectionalFlow> {
    let a = to_view(first)?;
    let b = to_view(second)?;
    estimate_pis_flow_core(
        &a,
        &b,
        None,
        None,
        options,
        temporal_state.map(|state| &mut state.inner),
    )
}

/// 使用调用方给出的产品 low 纹理估计 PIS 光流。
///
/// 传统 `calcBidirection` 在 `SunGlare` 前生成 computation-size low 纹理，随后即使 full
/// U/D 被防眩光修改，光流仍复用原 low。该入口显式接收这两张产品 low，跳过二次
/// antiAliasingDownsample；full 图仍决定位移尺度和时域状态几何。low 必须与 full 同为
/// RGBA8/BGRA8，并精确匹配 `coarsest_scale` 对应的网格。
///
/// # Errors
///
/// 除 [`estimate_pis_flow`] 的错误外，low 纹理非法、尺寸不匹配产品计算网格或格式不是
/// 与 full 相同的 RGBA8/BGRA8 时返回错误。
pub fn estimate_pis_flow_with_prepared_low(
    first: &ImageSpan<'_>,
    second: &ImageSpan<'_>,
    first_low: &ImageSpan<'_>,
    second_low: &ImageSpan<'_>,
    options: PisFlowOptions,
    temporal_state: Option<&mut PisTemporalState>,
) -> Result<BidirectionalFlow> {
    let a = to_view(first)?;
    let b = to_view(second)?;
    let c = to_view(first_low)?;
    let d = to_view(second_low)?;
    estimate_pis_flow_core(
        &a,
        &b,
        Some(&c),
        Some(&d),
        options,
        temporal_state.map(|state| &mut state.inner),
    )
}

/// `FlowResizeWithRGBAWarpFragment` 的 CPU 翻译。
///
/// 光流纹理在归一化坐标中线性采样，X 跨全景边界环绕一次，Y 越界样本变为透明黑。归一化
/// 行 t 上，上图在 p-tF 采样，下图在 p+(1-t)F 采样，并使用 `options` 中的两个产品 scale。
///
/// # Errors
///
/// 图像或光流场非法、两路尺寸或格式不一致、scale 非有限正数、尺寸超过 `i32`，或光流
/// 采样出非有限值时返回错误。
pub fn warp_flow_aligned_pair(
    upper: &ImageSpan<'_>,
    lower: &ImageSpan<'_>,
    upper_to_lower: &FlowSpan<'_>,
    options: FlowWarpOptions,
) -> Result<FlowWarpedPair> {
    let a = to_view(upper)?;
    let b = to_view(lower)?;
    let (upper, lower) =
        warp_flow_aligned_pair_from_views(&a, &b, &to_flow_view(upper_to_lower), options)?;
    Ok(FlowWarpedPair {
        upper: to_image_buffer(upper),
        lower: to_image_buffer(lower),
    })
}

/// 便捷版本：使用 Studio 产品分辨率的对称 alignment 网格和 [`estimate_pis_flow`] 返回的
/// 精确 scale。
///
/// # Errors
///
/// 除 [`warp_flow_aligned_pair`] 的错误外，`alignment_grid` 非法或与记录的计算网格尺寸
/// 不一致时返回错误。
pub fn warp_flow_aligned_pair_with_flow(
    upper: &ImageSpan<'_>,
    lower: &ImageSpan<'_>,
    flow: &BidirectionalFlow,
) -> Result<FlowWarpedPair> {
    let a = to_view(upper)?;
    let b = to_view(lower)?;
    let (upper, lower) = warp_flow_aligned_pair_with_flow_from_views(&a, &b, flow)?;
    Ok(FlowWarpedPair {
        upper: to_image_buffer(upper),
        lower: to_image_buffer(lower),
    })
}

/// `updateSelfiStickMaskInfoShader` 的精确 alpha 扫描。
///
/// Studio 在无曝光补偿时传 0.5，补偿后传 0.99。
///
/// # Errors
///
/// 图像非法、两路尺寸或格式不一致、没有 alpha、阈值不在 [0, 1] 或高度超过 `i32` 时
/// 返回错误。
pub fn update_warped_mask_boundaries(
    upper: &ImageSpan<'_>,
    lower: &ImageSpan<'_>,
    coverage_threshold: f32,
) -> Result<WarpedMaskBoundaries> {
    let a = to_view(upper)?;
    let b = to_view(lower)?;
    update_warped_mask_boundaries_from_views(&a, &b, coverage_threshold)
}

#[cfg(test)]
mod tests {
    use super::{
        DownsampledColor, GrayMask, Plane, SparseFlow, convert_downsampled_color, densify,
    };

    #[test]
    fn gray_conversion_rounds_each_half_precision_accumulation() {
        let row = |value: u8| Plane {
            width: 1,
            height: 1,
            values: vec![f32::from(value) / 255.0],
        };
        let color = DownsampledColor {
            channels: [row(78), row(88), row(22), row(255)],
        };
        let converted = convert_downsampled_color(&color, true);
        assert_eq!(converted.gray.at(0, 0), 78.0 / 255.0);
    }

    #[test]
    fn static_seam_keeps_history_and_moving_seam_tracks_current_flow() {
        let mut current = Plane::new(2, 4);
        current.values.fill(1.0);
        let mut history = Plane::new(2, 4);
        let mut motion = Plane::new(2, 4);
        motion.set(1, 2, 1.0);
        super::filter_temporal_component(&mut current, &mut history, &motion);
        assert!((current.at(0, 2) - 0.2).abs() < 1e-6);
        assert!((current.at(1, 2) - 0.9).abs() < 1e-6);
        assert_eq!(history.values, current.values);
    }

    #[test]
    fn coarse_gray_sample_uses_the_r8_sampler_precision() {
        let mut image = Plane::new(805, 2);
        for (x, y, code) in [(72, 0, 48u8), (73, 0, 43), (72, 1, 42), (73, 1, 42)] {
            image.set(x, y, f32::from(code) / 255.0);
        }
        assert_eq!(
            super::resize_pyramid_r8(&image, 402, 1).at(36, 0),
            43.0 / 255.0
        );
    }

    #[test]
    fn coarse_flow_interpolates_seed_in_half_precision() {
        let coarse = Plane {
            width: 2,
            height: 2,
            values: vec![0.13, 0.57, -0.22, 1.31],
        };
        assert_eq!(super::sample_coarse_seed(&coarse, 1, 1, 4, 4), 0.440_917_97);
    }

    #[test]
    fn coarse_seed_forms_the_resize_ratio_before_sampling() {
        let mut coarse = Plane::new(402, 1);
        coarse.set(68, 0, 1.0);
        assert_eq!(
            super::sample_coarse_seed(&coarse, 135, 0, 805, 1),
            0.331_542_97
        );
    }

    #[test]
    fn half_accumulation_rounds_once_at_a_binary16_midpoint() {
        let product = 0.513_671_9 - 2.0 * f32::EPSILON;
        assert_eq!(
            super::accumulate_half_product(5.515_625, product),
            6.027_343_8
        );
    }

    #[test]
    fn fine_search_requires_confidence_in_each_coarse_neighbor() {
        let mut matches = vec![255; 8];
        matches[5] = 0;
        assert!(super::reliable_coarse_match(&matches, 2, 1, 8, 5));
        assert!(!super::reliable_coarse_match(&matches, 2, 2, 8, 5));
        assert!(!super::reliable_coarse_match(&matches, 2, 3, 8, 5));
    }

    #[test]
    fn masked_seed_preserves_disparity_during_forward_search() {
        let mut visible = Plane::new(18, 18);
        visible.values.fill(1.0);
        let level = |mask| super::build_pyramid(GrayMask::from_planes(Plane::new(18, 18), mask), 0);
        let source = level(visible.clone());
        visible.values[..9 * 18].fill(0.0);
        let target = level(visible);
        let zero = Plane::new(18, 18);
        let context = super::PatchContext {
            source: &source[0],
            target: &target[0],
            gradient_x: &zero,
            gradient_y: &zero,
            direction: -1,
            scale: 1,
        };
        let mut seed = super::DenseFlow {
            horizontal: Plane::new(9, 9),
            vertical: Plane::new(9, 9),
        };
        seed.vertical.values.fill(-2.0);
        let tensor = super::PatchTensor::default();
        assert!(!super::evaluate_patch(&context, &tensor, 0, 1, 0.0, -4.0).valid);
        assert!(super::evaluate_patch(&context, &tensor, 0, 1, 0.0, 0.0).valid);
        let sparse = super::product_forward_search(&context, &[tensor; 9], &seed, 3, 3, &mut [0]);
        assert_eq!(sparse.vertical[3], -4.0);
    }

    #[test]
    fn panorama_patch_rows_share_one_displacement_at_the_wrap() {
        let mut sparse = SparseFlow::new(3, 2);
        sparse
            .horizontal
            .copy_from_slice(&[1.0, 8.0, 3.0, -2.0, 5.0, 0.0]);
        sparse
            .vertical
            .copy_from_slice(&[2.0, 1.0, -4.0, 0.0, 3.0, 2.0]);
        sparse.average_panorama_edges();
        assert_eq!(sparse.horizontal, [2.0, 8.0, 2.0, -1.0, 5.0, -1.0]);
        assert_eq!(sparse.vertical, [-1.0, 1.0, -1.0, 1.0, 3.0, 1.0]);
    }

    #[test]
    fn vertical_propagation_accepts_matching_texture_with_an_exposure_offset() {
        let mut visible = Plane::new(18, 18);
        visible.values.fill(1.0);
        let scene = |shift: usize, brightness: f32| {
            let mut gray = Plane::new(18, 18);
            for y in 0..18 {
                for x in 0..18 {
                    let value = (((y + shift) * 37 + x * 19) % 96) as f32;
                    gray.set(x, y, (value + brightness) / 255.0);
                }
            }
            super::build_pyramid(GrayMask::from_planes(gray, visible.clone()), 0)
        };
        let source = scene(0, 0.0);
        let target = scene(1, 100.0);
        let zero = Plane::new(18, 18);
        let context = super::PatchContext {
            source: &source[0],
            target: &target[0],
            gradient_x: &zero,
            gradient_y: &zero,
            direction: -1,
            scale: 1,
        };
        let mut seed = super::DenseFlow {
            horizontal: Plane::new(9, 9),
            vertical: Plane::new(9, 9),
        };
        // The top row supplies the correct one-pixel displacement to the next row.
        // Its two-pixel initial error keeps it outside the fine search's smallest probes.
        seed.vertical.values.fill(-1.5);
        seed.vertical.values[..4 * 9].fill(-0.5);
        let tensor = super::PatchTensor::default();
        let propagated = super::evaluate_patch(&context, &tensor, 0, 1, 0.0, -1.0);
        assert!(propagated.valid && propagated.raw_error > 8000.0);
        let sparse = super::product_forward_search(&context, &[tensor; 9], &seed, 3, 3, &mut [0]);
        assert_eq!(sparse.vertical[3], -1.0);
    }

    fn coarse_vertical_displacements(
        width: usize,
        height: usize,
        pixels: impl Fn(usize, usize) -> (u8, u8),
    ) -> Vec<f32> {
        let mut source = Plane::new(width, height);
        let mut target = Plane::new(width, height);
        let mut visible = Plane::new(width, height);
        visible.values.fill(1.0);
        for y in 0..height {
            for x in 0..width {
                let (a, b) = pixels(x, y);
                source.set(x, y, f32::from(a) / 255.0);
                target.set(x, y, f32::from(b) / 255.0);
            }
        }
        let source = super::build_pyramid(GrayMask::from_planes(source, visible.clone()), 0);
        let target = super::build_pyramid(GrayMask::from_planes(target, visible), 0);
        let zero = Plane::new(width, height);
        let context = super::PatchContext {
            source: &source[0],
            target: &target[0],
            gradient_x: &zero,
            gradient_y: &zero,
            direction: -1,
            scale: 0,
        };
        let seed = super::DenseFlow {
            horizontal: zero.clone(),
            vertical: zero.clone(),
        };
        let patch_width = (width - super::PIS_PATCH_SIZE) / super::PIS_PATCH_STRIDE + 1;
        let patch_height = (height - super::PIS_PATCH_SIZE) / super::PIS_PATCH_STRIDE + 1;
        let count = patch_width * patch_height;
        super::product_forward_search(
            &context,
            &vec![super::PatchTensor::default(); count],
            &seed,
            patch_width,
            patch_height,
            &mut vec![0; count],
        )
        .vertical
    }

    #[test]
    fn clipped_probe_checks_zero_displacement_over_the_same_rows() {
        // Only exposure changes in the top eight rows. A displacement of -8 crops them away.
        let flow = coarse_vertical_displacements(8, 15, |x, y| {
            let texture = 45 + ((y + x * 13) % 23) as u8;
            (texture + 9 * 8usize.saturating_sub(y) as u8, texture)
        });
        assert_eq!(flow[0], 0.0);
    }

    #[test]
    fn rejected_coarse_probe_stops_disparity_from_crossing_a_motion_boundary() {
        let flow = coarse_vertical_displacements(23, 15, |x, y| {
            let texture =
                |row: usize| ((row * row * 14 + (row + 1) * (x + 19) + x * x * 3) % 171 + 36) as u8;
            (texture(y), texture(if x < 12 { y + 6 } else { y }))
        });
        assert_eq!(flow[5], -6.0);
        assert_eq!(flow[6], 0.0);
    }

    #[test]
    fn densification_extends_last_patch_to_image_edges() {
        let image = GrayMask::from_planes(Plane::new(15, 15), Plane::new(15, 15));
        let mut sparse = SparseFlow::new(2, 2);
        sparse.horizontal.copy_from_slice(&[1.0, 2.0, 3.0, 4.0]);
        sparse.vertical.copy_from_slice(&[-1.0, -2.0, -3.0, -4.0]);
        let dense = densify(&image, &image, &sparse);
        assert_eq!(dense.horizontal.at(14, 0), 2.0);
        assert_eq!(dense.vertical.at(0, 14), -3.0);
        assert_eq!(dense.vertical.at(14, 14), -4.0);
    }
}
