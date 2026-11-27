// SPDX-License-Identifier: LicenseRef-Proprietary

//! 传统 `PISFlowAB` 路径的去眩光。
//!
//! 与 host provider 里那条**不是**同一条：那条是 GPU [`SunGlarePass`] 的逐位复刻，这条是
//! AB 路径自己的宿主控制流与 `antiAliasingDownsample`。两者的判据、作用范围与参数都不同，
//! 名字相近但不能互相替换；真正的眩光渲染仍交给 provider 的 [`SunGlarePass`]。
//!
//! 逐位复刻，按机械变换搬运。本单元没有关闭浮点收缩，C++ 显式的 `std::fma` 写成
//! `mul_add`。

use std::fmt;
use std::sync::OnceLock;

use pano_contracts::{ChannelOrder, ImageDescriptor, SampleType};
use pano_core::{Error, ErrorCode, Result, Status, domain};
use pano_provider_host::image16::round_to_binary16;
use pano_provider_host::{
    ImageBuffer, ImageSpan, SunGlareOptions, SunGlarePass, parallel_for_each_row_mut,
};

use crate::multiband_internal::to_image_buffer;
use crate::optical_flow_image::{Image, View, has_alpha};

/// 上下两张 low 图。
pub type AbLowImagePair = (ImageBuffer, ImageBuffer);

/// 可替换的 low 图准备器（例如 GPU 加速实现）。
///
/// 同步调用；返回的 low 图必须拥有自己的存储。
pub trait AbLowImagePreparing {
    /// 把上下两路下采样到 `width`×`height`。
    ///
    /// # Errors
    ///
    /// 输入或几何非法、实现自身失败时返回错误。
    fn prepare_low(
        &mut self,
        upper: ImageSpan<'_>,
        lower: ImageSpan<'_>,
        width: usize,
        height: usize,
    ) -> Result<AbLowImagePair>;
}

/// DJI Studio 1.1.45 传统 `PISFlow/PISFlowAB` 中 `SunGlare` 的两个宿主入口。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum DjiPisFlowAbSunGlareEntry {
    /// 对应 `PISFlowAB::calcSunGlare`。
    #[default]
    SimpleStitch,
    /// 对应传统 `PISFlow/PISFlowAB::calcBidirection` 开头的同一段处理。
    FlowStitch,
}

/// AB 去眩光的选项。
pub struct AbSunGlareOptions<'a> {
    /// 宿主入口。
    pub entry: DjiPisFlowAbSunGlareEntry,
    /// 是否执行眩光渲染。
    pub enable_sun_glare: bool,
    /// 仅 `flow_stitch` 的 `PISFlowAB` 构造器读取低档标志，将 `kernel_max` 从 8 降为 7。
    /// `simple_stitch` 的惰性 `PISFlowAB` 构造点硬编码正常档，忽略该值。
    pub low_level: bool,
    /// `simple_stitch` 在产品中固定使用 `coarsest_scale=2`，目标 low 高度为 60；非并行
    /// `flow_stitch` 由产品构造分支确定：10.1.0/10.2.0 为 1，53.0.0 为 2，分别得到 30 或
    /// 60。独立低层入口保留显式参数；正式安装的并行配置命中时，00.1.0/10.1.0/10.2.0 会
    /// 改走独立 `PISFlowAB_Sep` Host。
    pub coarsest_scale: i32,
    /// `calcSunGlare` 的尾部 `deviceType` 参数及 `calcBidirection` 的 `SunGlare` 分支都不读取
    /// 该值。保留它是为了让研究调用能记录高层路由；2、3、4 选择 PISFlowAB，其他值选择
    /// `PISFlow`，但两者的传统 `SunGlare` 前导一致。
    pub device_type: i32,
    /// 借用的同步 low 图准备器；为空时使用宿主实现 [`prepare_ab_low_images`]。
    pub low_preparer: Option<&'a mut dyn AbLowImagePreparing>,
    /// 为 `false` 且未渲染时，结果的 upper/lower 为空（内部编排可继续借用输入）；gamma
    /// 与两张 low 仍然拥有存储。默认值保持公开接口"输出自带存储"的约定。
    pub copy_unmodified_full: bool,
}

impl Default for AbSunGlareOptions<'_> {
    fn default() -> Self {
        Self {
            entry: DjiPisFlowAbSunGlareEntry::SimpleStitch,
            enable_sun_glare: false,
            low_level: false,
            coarsest_scale: 1,
            device_type: 2,
            low_preparer: None,
            copy_unmodified_full: true,
        }
    }
}

impl fmt::Debug for AbSunGlareOptions<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("AbSunGlareOptions")
            .field("entry", &self.entry)
            .field("enable_sun_glare", &self.enable_sun_glare)
            .field("low_level", &self.low_level)
            .field("coarsest_scale", &self.coarsest_scale)
            .field("device_type", &self.device_type)
            .field("low_preparer", &self.low_preparer.is_some())
            .field("copy_unmodified_full", &self.copy_unmodified_full)
            .finish()
    }
}

/// AB 去眩光的结果。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AbSunGlareResult {
    /// 上路全分辨率图。
    pub upper: ImageBuffer,
    /// 下路全分辨率图。
    pub lower: ImageBuffer,
    /// gamma 图；输入没有 gamma 时为空。
    pub gamma: Option<ImageBuffer>,
    /// 产品即使在禁用或 gamma=nil 时也会刷新这两张私有 low 纹理。正式接口返回它们，便于
    /// 逐阶段 oracle；它们不会被后续拼接 API 直接暴露。
    pub upper_low: ImageBuffer,
    /// 下路 low 纹理。
    pub lower_low: ImageBuffer,
    /// 是否执行了眩光渲染。
    pub rendered: bool,
}

const BASE_FLOW_HEIGHT: usize = 15;

/// `gaussianBlur_Sigma1_5_RenderShader` 中写死的 binary16 系数；总和故意不是 1。
#[expect(
    clippy::excessive_precision,
    reason = "逐字保留 shader 中 binary16 系数的精确十进制展开"
)]
const GAUSSIAN_KERNEL: [[f32; 5]; 5] = [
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

fn error(code: ErrorCode, message: &str) -> Error {
    Error::new(domain::CONTRACTS, code, message)
}

fn to_span<'a>(view: &View<'a>) -> ImageSpan<'a> {
    let descriptor = ImageDescriptor {
        width: view.width as u32,
        height: view.height as u32,
        sample: SampleType::Unorm8,
        channels: view.format,
        has_alpha: has_alpha(view.format),
        ..ImageDescriptor::default()
    };
    ImageSpan {
        data: view.data,
        row_stride: view.row_stride,
        descriptor,
    }
}

/// 本路径的视图转换不检查样本类型，与 C++ 一致（融合那边的转换会拒绝非 8 bit）。
fn to_view<'a>(span: &ImageSpan<'a>) -> Result<View<'a>> {
    span.validate()?;
    Ok(View {
        data: span.data,
        width: span.descriptor.width as usize,
        height: span.descriptor.height as usize,
        row_stride: span.row_stride,
        format: span.descriptor.channels,
    })
}

fn quantize_unorm8(normalized: f32) -> u8 {
    (normalized.clamp(0.0, 1.0) * 255.0).round_ties_even() as u8
}

/// Apple RGBA8 纹理单元先把双线性结果量化到 8.4 定点，再以 RNE 把精确比值 N/4080 转成
/// normalized binary32。必须直接做除法；`N * (1/4080)` 会多一次常量舍入，实机探针中最多
/// 会高 1 ULP。
fn normalize_unorm8_fixed4(byte_value: f32) -> f32 {
    const FIXED_SCALE: f32 = 16.0;
    const NORMALIZED_DENOMINATOR: f32 = 255.0 * FIXED_SCALE;
    let numerator = (byte_value * FIXED_SCALE + 0.5).floor();
    numerator / NORMALIZED_DENOMINATOR
}

/// `sample_linear` 恰好产生 N/16，N ∈ [0, 4080]。对这个完整定义域缓存原始换算，包括只有
/// `resize_half` 用到的 half 舍入。在启动行 worker 之前构造一次，而不是逐像素构造。
struct SampleConversions {
    normalized: [f32; 4081],
    half_bytes: [u8; 4081],
}

fn sample_conversions() -> &'static SampleConversions {
    static CONVERSIONS: OnceLock<SampleConversions> = OnceLock::new();
    CONVERSIONS.get_or_init(|| {
        let mut conversions = SampleConversions {
            normalized: [0.0; 4081],
            half_bytes: [0; 4081],
        };
        for (index, (normalized, half_byte)) in conversions
            .normalized
            .iter_mut()
            .zip(conversions.half_bytes.iter_mut())
            .enumerate()
        {
            *normalized = normalize_unorm8_fixed4(index as f32 / 16.0);
            *half_byte = quantize_unorm8(round_to_binary16(*normalized));
        }
        conversions
    })
}

fn sample_index(value: f32) -> usize {
    (value * 16.0) as usize
}

fn sample_linear(image: &View<'_>, source_x: f32, source_y: f32) -> [f32; 4] {
    let hardware_weight = |value: f32| (value * 256.0 + 0.5).floor() * (1.0 / 256.0);
    let floor_x = source_x.floor();
    let floor_y = source_y.floor();
    let raw_x0 = floor_x as i64;
    let raw_y0 = floor_y as i64;
    let last_x = image.width as i64 - 1;
    let last_y = image.height as i64 - 1;
    let x0 = raw_x0.clamp(0, last_x) as usize;
    let x1 = (raw_x0 + 1).clamp(0, last_x) as usize;
    let y0 = raw_y0.clamp(0, last_y) as usize;
    let y1 = (raw_y0 + 1).clamp(0, last_y) as usize;
    let tx = hardware_weight(source_x - floor_x);
    let ty = hardware_weight(source_y - floor_y);
    core::array::from_fn(|channel| {
        let read =
            |x: usize, y: usize| f32::from(image.data[y * image.row_stride + x * 4 + channel]);
        let top = read(x0, y0) + (read(x1, y0) - read(x0, y0)) * tx;
        let bottom = read(x0, y1) + (read(x1, y1) - read(x0, y1)) * tx;
        let filtered = top + (bottom - top) * ty;
        // Apple 对 RGBA8/BGRA8 的线性过滤结果落在 8.4 定点网格：Metal 探针读回 float 后
        // 乘 255，总是 1/16 的整数倍。
        (filtered * 16.0 + 0.5).floor() * (1.0 / 16.0)
    })
}

fn copy_image(source: &View<'_>) -> Result<Image> {
    let mut output = Image::allocate(source.width, source.height, source.format)?;
    let row_bytes = source.width * 4;
    for y in 0..source.height {
        output.row_mut(y)[..row_bytes].copy_from_slice(&source.row(y)[..row_bytes]);
    }
    Ok(output)
}

fn resize_half(source: &View<'_>, width: usize, height: usize) -> Result<Image> {
    let mut output = Image::allocate(width, height, source.format)?;
    let conversions = sample_conversions();
    let row_stride = output.row_stride;
    parallel_for_each_row_mut(&mut output.pixels, row_stride, height, |y, destination| {
        let texture_y = (y as f32 + 0.5) / height as f32;
        let source_y = texture_y * source.height as f32 - 0.5;
        for (x, pixel) in destination.chunks_exact_mut(4).enumerate().take(width) {
            let texture_x = (x as f32 + 0.5) / width as f32;
            let source_x = texture_x * source.width as f32 - 0.5;
            let sample = sample_linear(source, source_x, source_y);
            for (target, value) in pixel.iter_mut().zip(sample) {
                *target = conversions.half_bytes[sample_index(value)];
            }
        }
    });
    Ok(output)
}

fn gaussian_resize(source: &View<'_>, width: usize, height: usize) -> Result<Image> {
    let mut output = Image::allocate(width, height, source.format)?;
    let conversions = sample_conversions();
    let source_width = source.width as f32;
    let source_height = source.height as f32;
    let row_stride = output.row_stride;
    parallel_for_each_row_mut(&mut output.pixels, row_stride, height, |y, destination| {
        let texture_y = (y as f32 + 0.5) / height as f32;
        for (x, pixel) in destination.chunks_exact_mut(4).enumerate().take(width) {
            let texture_x = (x as f32 + 0.5) / width as f32;
            let mut rgb = [0.0_f32; 3];
            for (ky, kernel_row) in (-2_i32..=2).zip(&GAUSSIAN_KERNEL) {
                for (kx, &weight) in (-2_i32..=2).zip(kernel_row) {
                    // AIR 先在归一化纹理坐标中计算 offset/srcSize，再由 sampler 转换为
                    // texel 坐标；保留该运算顺序可避免阈值处出现另一种代数等价但舍入不同
                    // 的结果。
                    let sample_x = (kx as f32 / source_width + texture_x) * source_width - 0.5;
                    let sample_y = (ky as f32 / source_height + texture_y) * source_height - 0.5;
                    let sample = sample_linear(source, sample_x, sample_y);
                    for (sum, value) in rgb.iter_mut().zip(sample) {
                        *sum = conversions.normalized[sample_index(value)].mul_add(weight, *sum);
                    }
                }
            }
            let center = sample_linear(
                source,
                texture_x * source_width - 0.5,
                texture_y * source_height - 0.5,
            );
            for (target, value) in pixel.iter_mut().zip(rgb) {
                *target = quantize_unorm8(value);
            }
            pixel[3] = quantize_unorm8(conversions.normalized[sample_index(center[3])]);
        }
    });
    Ok(output)
}

fn anti_aliasing_downsample(
    source: &View<'_>,
    target_width: usize,
    target_height: usize,
) -> Result<Image> {
    // 第一次缩放只读输入；在产生中间层之前一直借用它，而不是先分配并拷贝一整张全分辨率
    // seam。
    let mut current: Option<Image> = None;

    // prepareDownsampleBuffers 在 H/2 >= 4*targetH 时至少创建一个二分层；之后只要当前层
    // 仍大于四倍目标高度，就继续二分。
    let half_height = source.height / 2;
    if half_height >= target_height * 4 {
        loop {
            let current_view = current.as_ref().map_or(*source, Image::view);
            let next_width = current_view.width / 2;
            let next_height = current_view.height / 2;
            if next_width == 0 || next_height == 0 {
                return Err(error(
                    ErrorCode::Unsupported,
                    "PISFlowAB 二分预处理产生了空纹理",
                ));
            }
            let next = resize_half(&current_view, next_width, next_height)?;
            let next_height = next.height;
            current = Some(next);
            if next_height <= target_height * 4 {
                break;
            }
        }
    }
    let current_view = current.as_ref().map_or(*source, Image::view);
    gaussian_resize(&current_view, target_width, target_height)
}

fn validate_inputs(
    upper: &View<'_>,
    lower: &View<'_>,
    gamma: Option<&View<'_>>,
    entry: DjiPisFlowAbSunGlareEntry,
    coarsest_scale: i32,
) -> Status {
    upper.validate()?;
    lower.validate()?;
    if upper.width != lower.width || upper.height != lower.height {
        return Err(error(
            ErrorCode::InvalidArgument,
            "PISFlowAB SunGlare 的 U/D 尺寸必须一致",
        ));
    }
    if upper.format != lower.format
        || (upper.format != ChannelOrder::Rgba && upper.format != ChannelOrder::Bgra)
    {
        return Err(error(
            ErrorCode::InvalidFormat,
            "PISFlowAB SunGlare 要求同格式的 RGBA8/BGRA8 U/D 纹理",
        ));
    }
    if entry == DjiPisFlowAbSunGlareEntry::FlowStitch && coarsest_scale != 1 && coarsest_scale != 2
    {
        return Err(error(
            ErrorCode::Unsupported,
            "当前只确认 flow_stitch 的 coarsest_scale=1 或 2",
        ));
    }
    if let Some(gamma) = gamma {
        gamma.validate()?;
        if gamma.format != upper.format {
            return Err(error(
                ErrorCode::InvalidFormat,
                "gamma 必须与 U/D 使用相同的 RGBA8/BGRA8 格式",
            ));
        }
    }
    Ok(())
}

fn make_low_pair(
    upper: &View<'_>,
    lower: &View<'_>,
    target_width: usize,
    target_height: usize,
) -> Result<(Image, Image)> {
    let upper_low = anti_aliasing_downsample(upper, target_width, target_height)?;
    let lower_low = anti_aliasing_downsample(lower, target_width, target_height)?;
    Ok((upper_low, lower_low))
}

/// 宿主实现的 low 图准备：对上下两路各做一次 `antiAliasingDownsample`。
///
/// # Errors
///
/// 视图非法、目标几何无效、U/D 尺寸或格式不符、二分预处理产生空纹理时返回错误。
pub fn prepare_ab_low_images(
    upper: ImageSpan<'_>,
    lower: ImageSpan<'_>,
    width: usize,
    height: usize,
) -> Result<AbLowImagePair> {
    let a = to_view(&upper)?;
    let b = to_view(&lower)?;
    if width == 0 || height == 0 || height > usize::MAX / 4 {
        return Err(error(
            ErrorCode::InvalidArgument,
            "Invalid low-image geometry",
        ));
    }
    let defaults = AbSunGlareOptions::default();
    validate_inputs(&a, &b, None, defaults.entry, defaults.coarsest_scale)?;
    let (upper_low, lower_low) = make_low_pair(&a, &b, width, height)?;
    Ok((to_image_buffer(upper_low), to_image_buffer(lower_low)))
}

/// 复现传统 `PISFlowAB` `SunGlare` 的宿主控制流和 `antiAliasingDownsample`。
///
/// [`SunGlarePass`] 是有状态资源：首次真正 render 后锁定几何；改变尺寸前调用
/// [`AbSunGlare::reset`]。
#[derive(Debug)]
pub struct AbSunGlare<'a> {
    options: AbSunGlareOptions<'a>,
    pass: SunGlarePass,
}

impl<'a> AbSunGlare<'a> {
    /// 按选项构造。
    #[must_use]
    pub fn new(options: AbSunGlareOptions<'a>) -> Self {
        let pass = SunGlarePass::new(SunGlareOptions {
            low_level: options.entry == DjiPisFlowAbSunGlareEntry::FlowStitch && options.low_level,
            // 传统 AB 路径走非 AI 分支，与 C++ 构造器的字面值一致。
            use_ai: false,
            ssim_eps: 1.0,
            ssim_c: 0.001,
        });
        Self { options, pass }
    }

    /// 处理一帧。
    ///
    /// `gamma` 为 `None` 等价于 Objective-C 的 nil。gamma 的已有内容只在不执行 render 时
    /// 原样保留；产品执行 render 时会完整覆写该纹理。
    ///
    /// # Errors
    ///
    /// 视图非法、U/D 尺寸或格式不符、`coarsest_scale` 不受支持、low 几何无效、low 准备或
    /// 眩光渲染失败时返回错误。
    pub fn process(
        &mut self,
        upper_span: ImageSpan<'_>,
        lower_span: ImageSpan<'_>,
        gamma_span: Option<&ImageSpan<'_>>,
    ) -> Result<AbSunGlareResult> {
        let upper = to_view(&upper_span)?;
        let lower = to_view(&lower_span)?;
        let gamma = gamma_span.map(to_view).transpose()?;
        validate_inputs(
            &upper,
            &lower,
            gamma.as_ref(),
            self.options.entry,
            self.options.coarsest_scale,
        )?;

        let scale = if self.options.entry == DjiPisFlowAbSunGlareEntry::SimpleStitch {
            2
        } else {
            self.options.coarsest_scale
        };
        // validate_inputs 已把 scale 限定为 1 或 2。
        let target_height = BASE_FLOW_HEIGHT << scale as u32;
        if upper.width > usize::MAX / target_height {
            return Err(error(ErrorCode::OutOfBounds, "PISFlowAB low 宽度计算溢出"));
        }
        let target_width = upper.width * target_height / upper.height;
        if target_width == 0 || target_height > usize::MAX / 4 {
            return Err(error(
                ErrorCode::InvalidArgument,
                "PISFlowAB low 纹理尺寸无效",
            ));
        }

        // calcSunGlare/calcBidirection 无条件先刷新 low 纹理，随后才判断开关与 gamma。
        let (upper_low, lower_low) = match self.options.low_preparer.as_mut() {
            Some(preparer) => {
                preparer.prepare_low(upper_span, lower_span, target_width, target_height)?
            }
            None => prepare_ab_low_images(upper_span, lower_span, target_width, target_height)?,
        };

        if self.options.enable_sun_glare
            && let Some(gamma) = gamma.as_ref()
        {
            let result = self.pass.render(
                &to_span(&upper),
                &to_span(&lower),
                &upper_low.span(),
                &lower_low.span(),
                gamma.width,
                gamma.height,
            )?;
            return Ok(AbSunGlareResult {
                upper: result.upper,
                lower: result.lower,
                gamma: Some(result.gamma),
                upper_low,
                lower_low,
                rendered: true,
            });
        }

        let upper_copy = if self.options.copy_unmodified_full {
            copy_image(&upper)?
        } else {
            Image::default()
        };
        let lower_copy = if self.options.copy_unmodified_full {
            copy_image(&lower)?
        } else {
            Image::default()
        };
        let gamma_copy = gamma.as_ref().map(copy_image).transpose()?;
        Ok(AbSunGlareResult {
            upper: to_image_buffer(upper_copy),
            lower: to_image_buffer(lower_copy),
            gamma: gamma_copy.map(to_image_buffer),
            upper_low,
            lower_low,
            rendered: false,
        })
    }

    /// 解除 [`SunGlarePass`] 的几何锁定。
    pub fn reset(&mut self) {
        self.pass.reset();
    }

    /// 构造时的选项。
    #[must_use]
    pub fn options(&self) -> &AbSunGlareOptions<'a> {
        &self.options
    }
}

/// 无需跨帧复用 [`SunGlarePass`] 状态时的单次入口。
///
/// # Errors
///
/// 与 [`AbSunGlare::process`] 相同。
pub fn apply_ab_sun_glare(
    upper: ImageSpan<'_>,
    lower: ImageSpan<'_>,
    gamma: Option<&ImageSpan<'_>>,
    options: AbSunGlareOptions<'_>,
) -> Result<AbSunGlareResult> {
    let mut pass = AbSunGlare::new(options);
    pass.process(upper, lower, gamma)
}
