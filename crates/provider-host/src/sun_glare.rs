// SPDX-License-Identifier: LicenseRef-Proprietary

//! 太阳眩光去除。
//!
//! 太阳直射进鱼眼镜头时，两路在重叠区看到的眩光形状完全不同。这条通道用一个引导滤波
//! 求解器把两路的低频结构对齐，再据此重写重叠区。
//!
//! 实现是 DJI Studio `SunGlarePass` 的**逐位复刻**：从 half 纹理的写回舍入（截断）、到纹理
//! 单元的 8 位定点插值权重、到 `UNorm` 采样落在 8.4 定点网格上，每一步都按实测的 Apple
//! GPU 行为复现。大量看起来可以简化的地方都不能简化。
//!
//! 内部沿用自己的 RGBA 表示（[`View`] / [`Buffer`]），只在入口与出口和 provider 的
//! [`ImageSpan`] / [`ImageBuffer`] 转换一次。
//!
//! 浮点的 `min`/`max`/`clamp` 在这里按 C++ `std::min`/`std::max` 的比较语义写出（NaN 原样
//! 透传），而不是用 `f32::min`/`f32::max`（它们会吞掉 NaN）。

use pano_contracts::{ChannelOrder, ImageDescriptor, SampleType};
use pano_core::{Error, ErrorCode, Result, Status, domain};

use crate::image_view::{ImageBuffer, ImageSpan, channel_index};

const AI_WORK_HEIGHT: usize = 292;
const STRIPE_HEIGHT: usize = 30;
const AI_CUT_WIDTH: usize = 789;
const AI_CUT_HEIGHT: usize = 78;
const ALPHA_THRESHOLD: f32 = 128.0 / 255.0;

type Format = ChannelOrder;

/// 只支持交错的 8 bit 四通道。
const fn channel_count(format: Format) -> usize {
    match format {
        ChannelOrder::Rgba | ChannelOrder::Bgra => 4,
        _ => 0,
    }
}

/// C++ `std::max(a, b)`：`a < b ? b : a`。
fn cpp_max(a: f32, b: f32) -> f32 {
    if a < b { b } else { a }
}

/// C++ `std::min(a, b)`：`b < a ? b : a`。
fn cpp_min(a: f32, b: f32) -> f32 {
    if b < a { b } else { a }
}

fn clamp_float(value: f32, lo: f32, hi: f32) -> f32 {
    cpp_min(cpp_max(value, lo), hi)
}

#[derive(Clone, Copy, Debug, Default)]
struct Vec4 {
    r: f32,
    g: f32,
    b: f32,
    a: f32,
}

impl Vec4 {
    const fn new(r: f32, g: f32, b: f32, a: f32) -> Self {
        Self { r, g, b, a }
    }
}

/// binary32 → binary16，**向零截断**。
///
/// 对本版本 Apple GPU 的真实纹理写回做逐 half 探针后可见其截断尾数，而不是语言层常被
/// 假定的 RNE；例如 44/255 写入 `R16Float` 得到 0x3185，而 RNE 会是 0x3186。
fn float_to_half_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = (bits >> 16) & 0x8000;
    let exponent = (bits >> 23) & 0xff;
    let mut mantissa = bits & 0x007f_ffff;

    if exponent == 0xff {
        if mantissa == 0 {
            return (sign | 0x7c00) as u16;
        }
        mantissa >>= 13;
        return (sign | 0x7c00 | mantissa | u32::from(mantissa == 0)) as u16;
    }

    let half_exponent = exponent as i32 - 127 + 15;
    if half_exponent >= 31 {
        return (sign | 0x7bff) as u16;
    }
    if half_exponent <= 0 {
        if half_exponent < -10 {
            return sign as u16;
        }
        mantissa |= 0x0080_0000;
        let shift = (14 - half_exponent) as u32;
        return (sign | (mantissa >> shift)) as u16;
    }
    (sign | ((half_exponent as u32) << 10) | (mantissa >> 13)) as u16
}

fn half_bits_to_float(half: u16) -> f32 {
    crate::image16::decode_binary16_local(half)
}

fn clamp_index(value: i64, limit: usize) -> usize {
    if value <= 0 {
        return 0;
    }
    (value as usize).min(limit - 1)
}

fn wrap_index(value: i64, width: usize) -> usize {
    let signed_width = width as i64;
    let mut wrapped = value % signed_width;
    if wrapped < 0 {
        wrapped += signed_width;
    }
    wrapped as usize
}

#[derive(Clone, Debug, Default)]
struct HalfTexture {
    width: usize,
    height: usize,
    channels: usize,
    data: Vec<u16>,
}

impl HalfTexture {
    fn new(width: usize, height: usize, channels: usize) -> Self {
        Self {
            width,
            height,
            channels,
            data: vec![0; width * height * channels],
        }
    }

    fn read(&self, x: usize, y: usize) -> Vec4 {
        // Metal 读取 R/RG 纹理时补齐 (0,0,1)。
        let mut value = Vec4::new(0.0, 0.0, 0.0, 1.0);
        let offset = (y * self.width + x) * self.channels;
        if self.channels > 0 {
            value.r = half_bits_to_float(self.data[offset]);
        }
        if self.channels > 1 {
            value.g = half_bits_to_float(self.data[offset + 1]);
        }
        if self.channels > 2 {
            value.b = half_bits_to_float(self.data[offset + 2]);
        }
        if self.channels > 3 {
            value.a = half_bits_to_float(self.data[offset + 3]);
        }
        value
    }

    fn write(&mut self, x: usize, y: usize, value: Vec4) {
        let offset = (y * self.width + x) * self.channels;
        if self.channels > 0 {
            self.data[offset] = float_to_half_bits(value.r);
        }
        if self.channels > 1 {
            self.data[offset + 1] = float_to_half_bits(value.g);
        }
        if self.channels > 2 {
            self.data[offset + 2] = float_to_half_bits(value.b);
        }
        if self.channels > 3 {
            self.data[offset + 3] = float_to_half_bits(value.a);
        }
    }
}

/// 眩光通道内部的只读 RGBA8 视图。
#[derive(Clone, Copy)]
struct View<'a> {
    data: &'a [u8],
    width: usize,
    height: usize,
    row_stride: usize,
    format: Format,
}

impl View<'_> {
    fn validate(&self) -> Status {
        let channels = channel_count(self.format);
        if self.data.is_empty() || self.width == 0 || self.height == 0 || channels == 0 {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "眩光通道的输入图像为空或格式不受支持",
            ));
        }
        let Some(tight) = self.width.checked_mul(channels) else {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::OutOfBounds,
                "眩光通道的行宽计算溢出",
            ));
        };
        if self.row_stride < tight {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "行跨度小于一行紧密排列像素所需字节数",
            ));
        }
        let required = self
            .row_stride
            .checked_mul(self.height - 1)
            .and_then(|value| value.checked_add(tight));
        match required {
            Some(required) if required <= self.data.len() => Ok(()),
            _ => Err(Error::new(
                domain::PLATFORM,
                ErrorCode::OutOfBounds,
                "眩光通道的末行地址计算溢出",
            )),
        }
    }
}

/// 眩光通道内部的紧密排列 RGBA8 缓冲。
#[derive(Clone, Debug, Default)]
struct Buffer {
    width: usize,
    height: usize,
    row_stride: usize,
    format: Format,
    pixels: Vec<u8>,
}

impl Buffer {
    fn view(&self) -> View<'_> {
        View {
            data: &self.pixels,
            width: self.width,
            height: self.height,
            row_stride: self.row_stride,
            format: self.format,
        }
    }

    fn allocate(width: usize, height: usize, format: Format) -> Result<Self> {
        let channels = channel_count(format);
        if width == 0 || height == 0 || channels == 0 {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "眩光通道的图像尺寸或像素格式无效",
            ));
        }
        let Some(stride) = width.checked_mul(channels) else {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "眩光通道的图像尺寸或像素格式无效",
            ));
        };
        let Some(total) = stride.checked_mul(height) else {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::OutOfBounds,
                "眩光通道的图像分配大小溢出",
            ));
        };
        Ok(Self {
            width,
            height,
            row_stride: stride,
            format,
            pixels: vec![0; total],
        })
    }
}

fn read_color(image: &View<'_>, x: usize, y: usize) -> Vec4 {
    let channels = channel_count(image.format);
    let base = y * image.row_stride + x * channels;
    let mut logical = [0.0f32, 0.0, 0.0, 1.0];
    for (channel, value) in logical.iter_mut().enumerate() {
        let physical = channel_index(image.format, channel);
        if physical < channels {
            // UNorm 读取先把整数转为 float，再执行除法；预先折叠的 1/255 常量会在 half
            // 写回边界上产生一位差异。
            *value = f32::from(image.data[base + physical]) / 255.0;
        }
    }
    Vec4::new(logical[0], logical[1], logical[2], logical[3])
}

/// `lround(clamp(v, 0, 1) * 255)`。
fn unorm_byte(value: f32) -> u8 {
    (clamp_float(value, 0.0, 1.0) * 255.0).round() as u8
}

fn write_color(image: &mut Buffer, x: usize, y: usize, value: Vec4) {
    let channels = channel_count(image.format);
    let base = y * image.row_stride + x * channels;
    let logical = [value.r, value.g, value.b, value.a];
    for (channel, &component) in logical.iter().enumerate() {
        let physical = channel_index(image.format, channel);
        if physical < channels {
            image.pixels[base + physical] = unorm_byte(component);
        }
    }
}

fn write_linear_sample_color(image: &mut Buffer, x: usize, y: usize, value: Vec4) {
    let channels = channel_count(image.format);
    let base = y * image.row_stride + x * channels;
    let logical = [value.r, value.g, value.b, value.a];
    for (channel, &component) in logical.iter().enumerate() {
        let physical = channel_index(image.format, channel);
        if physical < channels {
            // resizeFragmentPass 的 8.4 sampler 值可能位于精确半整数稍下方。用 f64 做最终
            // *255 才能保留该方向。
            let scaled = f64::from(clamp_float(component, 0.0, 1.0)) * 255.0;
            image.pixels[base + physical] = (scaled + 0.5).floor() as u8;
        }
    }
}

fn copy_image(input: &View<'_>) -> Result<Buffer> {
    let mut output = Buffer::allocate(input.width, input.height, input.format)?;
    let bytes = input.width * channel_count(input.format);
    for y in 0..input.height {
        let source = &input.data[y * input.row_stride..y * input.row_stride + bytes];
        output.pixels[y * output.row_stride..y * output.row_stride + bytes].copy_from_slice(source);
    }
    Ok(output)
}

fn crop_image(
    input: &View<'_>,
    x0: usize,
    y0: usize,
    width: usize,
    height: usize,
) -> Result<Buffer> {
    let mut output = Buffer::allocate(width, height, input.format)?;
    let channels = channel_count(input.format);
    let bytes = width * channels;
    for y in 0..height {
        let start = (y0 + y) * input.row_stride + x0 * channels;
        output.pixels[y * output.row_stride..y * output.row_stride + bytes]
            .copy_from_slice(&input.data[start..start + bytes]);
    }
    Ok(output)
}

fn lerp_vec(lhs: Vec4, rhs: Vec4, amount: f32) -> Vec4 {
    Vec4::new(
        amount.mul_add(rhs.r - lhs.r, lhs.r),
        amount.mul_add(rhs.g - lhs.g, lhs.g),
        amount.mul_add(rhs.b - lhs.b, lhs.b),
        amount.mul_add(rhs.a - lhs.a, lhs.a),
    )
}

/// Apple 纹理单元的线性插值权重是 8 位定点。
fn hardware_weight(value: f32) -> f32 {
    (value * 256.0 + 0.5).floor() * (1.0 / 256.0)
}

fn sample_half_nearest(texture: &HalfTexture, u: f32, v: f32) -> Vec4 {
    let x = clamp_index((u * texture.width as f32).floor() as i64, texture.width);
    let y = clamp_index((v * texture.height as f32).floor() as i64, texture.height);
    texture.read(x, y)
}

fn sample_half_linear_hardware(texture: &HalfTexture, u: f32, v: f32) -> Vec4 {
    let px = u * texture.width as f32 - 0.5;
    let py = v * texture.height as f32 - 0.5;
    let x0 = px.floor() as i64;
    let y0 = py.floor() as i64;
    let tx = hardware_weight(px - x0 as f32);
    let ty = hardware_weight(py - y0 as f32);
    let (w, h) = (texture.width, texture.height);
    let top = lerp_vec(
        texture.read(clamp_index(x0, w), clamp_index(y0, h)),
        texture.read(clamp_index(x0 + 1, w), clamp_index(y0, h)),
        tx,
    );
    let bottom = lerp_vec(
        texture.read(clamp_index(x0, w), clamp_index(y0 + 1, h)),
        texture.read(clamp_index(x0 + 1, w), clamp_index(y0 + 1, h)),
        tx,
    );
    let mut sampled = lerp_vec(top, bottom, ty);
    // RGBA16Float 的硬件线性采样结果仍落在 binary16 网格上。
    sampled.r = half_bits_to_float(float_to_half_bits(sampled.r));
    sampled.g = half_bits_to_float(float_to_half_bits(sampled.g));
    sampled.b = half_bits_to_float(float_to_half_bits(sampled.b));
    sampled.a = half_bits_to_float(float_to_half_bits(sampled.a));
    sampled
}

fn sample_color_nearest(image: &View<'_>, u: f32, v: f32) -> Vec4 {
    let x = clamp_index((u * image.width as f32).floor() as i64, image.width);
    let y = clamp_index((v * image.height as f32).floor() as i64, image.height);
    read_color(image, x, y)
}

/// `UNorm` 采样值落在 8.4 定点网格上。Metal 逐 bit 探针确认这里是普通 binary32 除法的 RNE
/// 结果；不能改写为 reciprocal 乘法。
fn quantize_unorm_sample(value: f32) -> f32 {
    const SCALE: f32 = 255.0 * 16.0;
    let fixed = (value * SCALE + 0.5).floor() as u32;
    fixed as f32 / SCALE
}

fn sample_color_linear(image: &View<'_>, u: f32, v: f32) -> Vec4 {
    let px = u * image.width as f32 - 0.5;
    let py = v * image.height as f32 - 0.5;
    let x0 = px.floor() as i64;
    let y0 = py.floor() as i64;
    let tx = hardware_weight(px - x0 as f32);
    let ty = hardware_weight(py - y0 as f32);
    let (w, h) = (image.width, image.height);
    let top = lerp_vec(
        read_color(image, clamp_index(x0, w), clamp_index(y0, h)),
        read_color(image, clamp_index(x0 + 1, w), clamp_index(y0, h)),
        tx,
    );
    let bottom = lerp_vec(
        read_color(image, clamp_index(x0, w), clamp_index(y0 + 1, h)),
        read_color(image, clamp_index(x0 + 1, w), clamp_index(y0 + 1, h)),
        tx,
    );
    let mut sampled = lerp_vec(top, bottom, ty);
    sampled.r = quantize_unorm_sample(sampled.r);
    sampled.g = quantize_unorm_sample(sampled.g);
    sampled.b = quantize_unorm_sample(sampled.b);
    sampled.a = quantize_unorm_sample(sampled.a);
    sampled
}

fn pixel_center(index: usize, extent: usize) -> f32 {
    (index as f32 + 0.5) / extent as f32
}

fn resize_half(source: &HalfTexture, width: usize, height: usize, linear: bool) -> HalfTexture {
    let mut output = HalfTexture::new(width, height, source.channels);
    for y in 0..height {
        for x in 0..width {
            let u = pixel_center(x, width);
            let v = pixel_center(y, height);
            let value = if linear {
                sample_half_linear_hardware(source, u, v)
            } else {
                sample_half_nearest(source, u, v)
            };
            output.write(x, y, value);
        }
    }
    output
}

fn resize_color_linear(source: &View<'_>, width: usize, height: usize) -> Result<Buffer> {
    let mut output = Buffer::allocate(width, height, source.format)?;
    for y in 0..height {
        for x in 0..width {
            let u = pixel_center(x, width);
            let v = pixel_center(y, height);
            let value = sample_color_linear(source, u, v);
            write_linear_sample_color(&mut output, x, y, value);
        }
    }
    Ok(output)
}

fn rounded_positive(value: f32) -> i32 {
    (value + 0.5).floor() as i32
}

struct AlphaWeight {
    alpha: HalfTexture,
    weight: HalfTexture,
}

fn build_alpha_weight(upper: &View<'_>, lower: &View<'_>, use_ai: bool) -> AlphaWeight {
    let mut result = AlphaWeight {
        alpha: HalfTexture::new(upper.width, upper.height, 1),
        weight: HalfTexture::new(upper.width, upper.height, 1),
    };
    let height = upper.height as i32;
    let center = height / 2;
    let outer_size = rounded_positive(upper.width as f32 * (292.0 / 7680.0));
    let inner_size = rounded_positive(upper.width as f32 * (146.0 / 7680.0));
    let outer_half = (outer_size / 2).max(0);
    let inner_half = (inner_size / 2).max(0);

    for x in 0..upper.width {
        let mut first = height;
        let mut last = -1;
        for y in 0..height {
            let valid = read_color(upper, x, y as usize).a > ALPHA_THRESHOLD
                && read_color(lower, x, y as usize).a > ALPHA_THRESHOLD;
            if valid {
                result
                    .weight
                    .write(x, y as usize, Vec4::new(1.0, 0.0, 0.0, 1.0));
                first = first.min(y);
                last = last.max(y);
            }
        }
        if last < first {
            continue;
        }

        // blendEraseRatio 在产品调用中固定为 0，因此 trim 精确为 0。
        let outer_start = first.max(center - outer_half);
        let outer_end = last.min(center + outer_half);
        for y in 0..height {
            if y < outer_start || y >= outer_end {
                result
                    .weight
                    .write(x, y as usize, Vec4::new(0.0, 0.0, 0.0, 1.0));
            }
        }

        let inner_start = outer_start.max(center - inner_half);
        let inner_end = outer_end.min(center + inner_half);
        let denominator = inner_end - inner_start;
        for y in 0..height {
            let mut alpha = 0.0f32;
            if use_ai {
                if y > inner_end {
                    alpha = 1.0;
                } else if y >= inner_start && denominator != 0 {
                    alpha = (y - inner_start) as f32 / denominator as f32;
                }
            } else if y < inner_start {
                alpha = 1.0;
            } else if y <= inner_end && denominator != 0 {
                alpha = 1.0 - (y - inner_start) as f32 / denominator as f32;
            }
            result
                .alpha
                .write(x, y as usize, Vec4::new(alpha, 0.0, 0.0, 1.0));
        }
    }
    result
}

fn add_vec(lhs: Vec4, rhs: Vec4) -> Vec4 {
    Vec4::new(lhs.r + rhs.r, lhs.g + rhs.g, lhs.b + rhs.b, lhs.a + rhs.a)
}

fn subtract_vec(lhs: Vec4, rhs: Vec4) -> Vec4 {
    Vec4::new(lhs.r - rhs.r, lhs.g - rhs.g, lhs.b - rhs.b, lhs.a - rhs.a)
}

fn divide_vec(value: Vec4, denominator: f32) -> Vec4 {
    Vec4::new(
        value.r / denominator,
        value.g / denominator,
        value.b / denominator,
        value.a / denominator,
    )
}

/// 单通道时只累加 r，其余通道保持零——与 C++ 的两条分支逐字对应。
fn accumulate(sample: Vec4, sum: Vec4, single: bool) -> Vec4 {
    if single {
        Vec4 {
            r: sample.r + sum.r,
            ..sum
        }
    } else {
        add_vec(sample, sum)
    }
}

fn divide_by(sum: Vec4, denominator: f32, single: bool) -> Vec4 {
    if single {
        Vec4 {
            r: sum.r / denominator,
            ..sum
        }
    } else {
        divide_vec(sum, denominator)
    }
}

fn stripe_box_mean(source: &HalfTexture, kernel_x: usize, kernel_y: usize) -> HalfTexture {
    let width = source.width;
    let height = source.height;
    let radius_x = kernel_x / 2;
    let radius_y = kernel_y / 2;
    let single = source.channels == 1;
    let mut horizontal = HalfTexture::new(width, height, source.channels);
    let mut row_extended = vec![Vec4::default(); width + 2 * radius_x];

    // Metal 每行使用 256 个线程。宽度不超过 256 时每个像素都从零按升序累加；更宽时保留其
    // x+=256 的滑动更新次序，包括该版本的步长行为。
    for y in 0..height {
        for (x, value) in row_extended.iter_mut().enumerate() {
            let source_x = x as i64 - radius_x as i64;
            *value = source.read(wrap_index(source_x, width), y);
        }
        let lanes = width.min(256);
        for lane in 0..lanes {
            let mut sum = Vec4::default();
            for item in &row_extended[lane..=lane + 2 * radius_x] {
                sum = accumulate(*item, sum, single);
            }
            horizontal.write(lane, y, sum);
            let mut x = lane + 256;
            while x < width {
                if single {
                    sum.r += row_extended[x + 2 * radius_x].r - row_extended[x - 1].r;
                } else {
                    sum = add_vec(
                        subtract_vec(row_extended[x + 2 * radius_x], row_extended[x - 1]),
                        sum,
                    );
                }
                horizontal.write(x, y, sum);
                x += 256;
            }
        }
    }

    let mut output = HalfTexture::new(width, height, source.channels);
    for y in 0..height {
        for x in 0..width {
            let mut sum = Vec4::default();
            let mut valid_rows = 0usize;
            for offset in -(radius_y as i64)..=radius_y as i64 {
                let source_y = y as i64 + offset;
                if source_y < 0 || source_y >= height as i64 {
                    continue;
                }
                valid_rows += 1;
                sum = accumulate(horizontal.read(x, source_y as usize), sum, single);
            }
            let denominator = (kernel_x * valid_rows) as f32;
            output.write(x, y, divide_by(sum, denominator, single));
        }
    }
    output
}

fn integral_box_mean(source: &HalfTexture, kernel_x: usize, kernel_y: usize) -> HalfTexture {
    let width = source.width;
    let height = source.height;
    let radius_x = kernel_x / 2;
    let radius_y = kernel_y / 2;
    let wrapped_width = width + 2 * radius_x;
    let single = source.channels == 1;

    let mut wrapped = HalfTexture::new(wrapped_width, height, source.channels);
    for y in 0..height {
        for x in 0..wrapped_width {
            let source_x = x as i64 - radius_x as i64;
            let value = source.read(wrap_index(source_x, width), y);
            wrapped.write(x, y, value);
        }
    }

    let mut horizontal = HalfTexture::new(wrapped_width, height, source.channels);
    for y in 0..height {
        let mut accumulator = Vec4::default();
        for x in 0..wrapped_width {
            accumulator = accumulate(wrapped.read(x, y), accumulator, single);
            horizontal.write(x, y, accumulator);
        }
    }

    let mut integral = HalfTexture::new(wrapped_width, height, source.channels);
    for x in 0..wrapped_width {
        let mut accumulator = Vec4::default();
        for y in 0..height {
            accumulator = accumulate(horizontal.read(x, y), accumulator, single);
            integral.write(x, y, accumulator);
        }
    }

    let mut output = HalfTexture::new(width, height, source.channels);
    for y in 0..height {
        let bottom = (y + radius_y).min(height - 1);
        let has_top = y > radius_y;
        let top = if has_top { y - radius_y - 1 } else { 0 };
        let valid_rows = bottom - if has_top { top + 1 } else { 0 } + 1;
        for x in 0..width {
            let right = x + 2 * radius_x;
            let has_left = x != 0;
            let left = if has_left { x - 1 } else { 0 };
            let right_bottom = integral.read(right, bottom);
            let left_bottom = if has_left {
                integral.read(left, bottom)
            } else {
                Vec4::default()
            };
            let right_top = if has_top {
                integral.read(right, top)
            } else {
                Vec4::default()
            };
            let left_top = if has_left && has_top {
                integral.read(left, top)
            } else {
                Vec4::default()
            };
            // AIR 的求值次序是 right - (left + top) + corner。
            let sum = add_vec(
                subtract_vec(right_bottom, add_vec(left_bottom, right_top)),
                left_top,
            );
            let denominator = (kernel_x * valid_rows) as f32;
            output.write(x, y, divide_by(sum, denominator, single));
        }
    }
    output
}

fn box_mean(source: &HalfTexture, kernel_x: usize, kernel_y: usize) -> HalfTexture {
    if source.height < 60 {
        stripe_box_mean(source, kernel_x, kernel_y)
    } else {
        integral_box_mean(source, kernel_x, kernel_y)
    }
}

/// 四角取样的和：(xp,yp)+(xp,ym)+(xm,yp)+(xm,ym)，按 C++ 的结合次序。
fn four_corner_sum(source: &HalfTexture, x: usize, y: usize, radius: i64) -> Vec4 {
    let yp = clamp_index(y as i64 + radius, source.height);
    let ym = clamp_index(y as i64 - radius, source.height);
    let xp = wrap_index(x as i64 + radius, source.width);
    let xm = wrap_index(x as i64 - radius, source.width);
    let mut sum = add_vec(source.read(xp, yp), source.read(xp, ym));
    sum = add_vec(sum, source.read(xm, yp));
    add_vec(sum, source.read(xm, ym))
}

fn fast_box_rgba(source: &HalfTexture, kernel: usize, kernel_sum: f32) -> HalfTexture {
    let radius = (kernel / 2) as i64;
    let mut output = HalfTexture::new(source.width, source.height, source.channels);
    for y in 0..source.height {
        for x in 0..source.width {
            let sum = four_corner_sum(source, x, y, radius);
            output.write(
                x,
                y,
                Vec4::new(
                    sum.r / kernel_sum,
                    sum.g / kernel_sum,
                    sum.b / kernel_sum,
                    1.0,
                ),
            );
        }
    }
    output
}

fn fast_box_rg_clamp(source: &HalfTexture, kernel: usize, kernel_sum: f32) -> HalfTexture {
    let radius = (kernel / 2) as i64;
    let lower = 1.0 / ((kernel + 1) as f32 * (kernel + 1) as f32);
    let mut output = HalfTexture::new(source.width, source.height, 2);
    for y in 0..source.height {
        for x in 0..source.width {
            let sum = four_corner_sum(source, x, y, radius);
            output.write(
                x,
                y,
                Vec4::new(
                    clamp_float(sum.r / kernel_sum, lower, 1.0),
                    clamp_float(sum.g / kernel_sum, lower, 1.0),
                    0.0,
                    0.0,
                ),
            );
        }
    }
    output
}

fn mix_upper_lower(upper: &View<'_>, lower: &View<'_>, alpha: &HalfTexture) -> Result<Buffer> {
    let mut output = Buffer::allocate(upper.width, upper.height, upper.format)?;
    for y in 0..upper.height {
        for x in 0..upper.width {
            let up = read_color(upper, x, y);
            let down = read_color(lower, x, y);
            let a = alpha.read(x, y).r;
            let inverse = 1.0 - a;
            write_color(
                &mut output,
                x,
                y,
                Vec4::new(
                    a * up.r + inverse * down.r,
                    a * up.g + inverse * down.g,
                    a * up.b + inverse * down.b,
                    1.0,
                ),
            );
        }
    }
    Ok(output)
}

struct SolverConstants {
    delta: HalfTexture,
    weight_delta: HalfTexture,
    weighted_upper: HalfTexture,
    weighted_lower: HalfTexture,
}

fn build_solver_constants(
    upper: &View<'_>,
    lower: &View<'_>,
    alpha: &HalfTexture,
    weight: &HalfTexture,
) -> SolverConstants {
    let mut output = SolverConstants {
        delta: HalfTexture::new(upper.width, upper.height, 1),
        weight_delta: HalfTexture::new(upper.width, upper.height, 2),
        weighted_upper: HalfTexture::new(upper.width, upper.height, 4),
        weighted_lower: HalfTexture::new(upper.width, upper.height, 4),
    };
    for y in 0..upper.height {
        for x in 0..upper.width {
            let up = read_color(upper, x, y);
            let down = read_color(lower, x, y);
            let a = alpha.read(x, y).r;
            let w = weight.read(x, y).r;
            let delta = a + -0.5;
            let delta_squared = delta * delta;
            output.delta.write(x, y, Vec4::new(delta, 0.0, 0.0, 1.0));
            output
                .weight_delta
                .write(x, y, Vec4::new(w, delta_squared * w, 0.0, 0.0));
            output
                .weighted_upper
                .write(x, y, Vec4::new(w * up.r, w * up.g, w * up.b, 1.0));
            output
                .weighted_lower
                .write(x, y, Vec4::new(w * down.r, w * down.g, w * down.b, 1.0));
        }
    }
    output
}

fn normalize_box(box_sum: &HalfTexture, denominator: &HalfTexture) -> HalfTexture {
    let mut output = HalfTexture::new(box_sum.width, box_sum.height, 4);
    for y in 0..box_sum.height {
        for x in 0..box_sum.width {
            let sum = box_sum.read(x, y);
            let denom = cpp_max(denominator.read(x, y).r, 1.0e-6);
            output.write(
                x,
                y,
                Vec4::new(sum.r / denom, sum.g / denom, sum.b / denom, 1.0),
            );
        }
    }
    output
}

fn luminance_dji(r: f32, g: f32, b: f32) -> f32 {
    (r * 0.114 + g * 0.587) + b * 0.299
}

fn write_variance(
    weight: &HalfTexture,
    source: &View<'_>,
    mean: &HalfTexture,
    scratch: &HalfTexture,
    channel: usize,
) -> HalfTexture {
    let mut output = HalfTexture::new(scratch.width, scratch.height, 4);
    for y in 0..scratch.height {
        for x in 0..scratch.width {
            let w = weight.read(x, y).r;
            let sample = read_color(source, x, y);
            let mu = mean.read(x, y);
            let dr = sample.r - mu.r;
            let dg = sample.g - mu.g;
            let db = sample.b - mu.b;
            let value = luminance_dji((dr * dr) * w, (dg * dg) * w, (db * db) * w);
            let mut combined = scratch.read(x, y);
            if channel == 0 {
                combined.r = value;
            } else if channel == 1 {
                combined.g = value;
            }
            combined.a = 1.0;
            output.write(x, y, combined);
        }
    }
    output
}

fn write_covariance(
    weight: &HalfTexture,
    upper: &View<'_>,
    upper_mean: &HalfTexture,
    lower: &View<'_>,
    lower_mean: &HalfTexture,
    scratch: &HalfTexture,
) -> HalfTexture {
    let mut output = HalfTexture::new(scratch.width, scratch.height, 4);
    for y in 0..scratch.height {
        for x in 0..scratch.width {
            let w = weight.read(x, y).r;
            let up = read_color(upper, x, y);
            let up_mean = upper_mean.read(x, y);
            let down = read_color(lower, x, y);
            let down_mean = lower_mean.read(x, y);
            let value = luminance_dji(
                ((up.r - up_mean.r) * w) * (down.r - down_mean.r),
                ((up.g - up_mean.g) * w) * (down.g - down_mean.g),
                ((up.b - up_mean.b) * w) * (down.b - down_mean.b),
            );
            let mut combined = scratch.read(x, y);
            combined.b = value;
            combined.a = 1.0;
            output.write(x, y, combined);
        }
    }
    output
}

fn build_similarity(covariance: &HalfTexture, numerator: &HalfTexture, c: f32) -> HalfTexture {
    let mut output = HalfTexture::new(covariance.width, covariance.height, 1);
    for y in 0..covariance.height {
        for x in 0..covariance.width {
            let cov = covariance.read(x, y);
            let stabilizer = numerator.read(x, y).r * c;
            let result = (stabilizer + cov.b * 2.0) / ((cov.r + cov.g) + stabilizer);
            output.write(x, y, Vec4::new(result, 0.0, 0.0, 0.0));
        }
    }
    output
}

struct SimilarityLevel {
    mean_weight_delta: HalfTexture,
    similarity: HalfTexture,
}

fn build_similarity_pyramid(
    upper: &View<'_>,
    lower: &View<'_>,
    weight: &HalfTexture,
    constants: &SolverConstants,
    kernels: &[usize],
    ssim_c: f32,
) -> Vec<SimilarityLevel> {
    let mut levels: Vec<SimilarityLevel> = Vec::with_capacity(kernels.len());
    for (index, &kernel) in kernels.iter().enumerate() {
        let previous = if index == 0 { None } else { levels.last() };
        let mean_weight_delta = match previous {
            None => box_mean(&constants.weight_delta, kernel, kernel),
            Some(level) => fast_box_rg_clamp(&level.mean_weight_delta, kernel - 1, 4.0),
        };
        // 产品从第二层起仍从原始 wS1/wS2 取四角，而不是递推上一层均值。
        let (weighted_upper_mean, weighted_lower_mean) = if index == 0 {
            (
                box_mean(&constants.weighted_upper, kernel, kernel),
                box_mean(&constants.weighted_lower, kernel, kernel),
            )
        } else {
            (
                fast_box_rgba(&constants.weighted_upper, kernel - 1, 4.0),
                fast_box_rgba(&constants.weighted_lower, kernel - 1, 4.0),
            )
        };

        let upper_mean = normalize_box(&weighted_upper_mean, &mean_weight_delta);
        let lower_mean = normalize_box(&weighted_lower_mean, &mean_weight_delta);
        let mut scratch = HalfTexture::new(upper.width, upper.height, 4);
        scratch = write_variance(weight, upper, &upper_mean, &scratch, 0);
        scratch = write_variance(weight, lower, &lower_mean, &scratch, 1);
        scratch = write_covariance(weight, upper, &upper_mean, lower, &lower_mean, &scratch);
        let mean_covariance = box_mean(&scratch, kernel, kernel);
        let similarity = build_similarity(&mean_covariance, &mean_weight_delta, ssim_c);
        levels.push(SimilarityLevel {
            mean_weight_delta,
            similarity,
        });
    }
    levels
}

fn round_ties_to_even_positive(value: f64) -> i32 {
    let floor_value = value.floor();
    let fraction = value - floor_value;
    let mut integer = floor_value as i64;
    if fraction > 0.5 || (fraction == 0.5 && (integer & 1) != 0) {
        integer += 1;
    }
    integer as i32
}

fn cut_gamma_stripe(source: &HalfTexture, destination: &mut HalfTexture, ai_cut: bool) {
    let (band, half) = if ai_cut {
        (78usize, 39usize)
    } else {
        let rounded = round_ties_to_even_positive(source.width as f64 * 292.0 / 7680.0);
        let half = (rounded / 2).max(0) as usize;
        let band = if rounded < 2 {
            1
        } else {
            (rounded & !1) as usize
        };
        (band, half)
    };
    let copy_width = source.width.min(destination.width);
    let copy_height = band.min(source.height).min(destination.height);
    let centered = (source.height / 2) as i64 - half as i64;
    let source_y = clamp_index(
        centered.min((source.height - copy_height) as i64),
        source.height,
    );
    for y in 0..copy_height {
        for x in 0..copy_width {
            let value = source.read(x, source_y + y);
            destination.write(x, y, value);
        }
    }
}

#[expect(
    clippy::manual_midpoint,
    reason = "求值次序与 C++ 逐字一致，`midpoint` 的实现会换一种舍入路径"
)]
fn build_target(
    upper: &View<'_>,
    lower: &View<'_>,
    mixed: &View<'_>,
    gamma_stripe: &HalfTexture,
    delta: &HalfTexture,
) -> HalfTexture {
    let mut output = HalfTexture::new(upper.width, upper.height, 4);
    for y in 0..upper.height {
        for x in 0..upper.width {
            let u = pixel_center(x, output.width);
            let v = pixel_center(y, output.height);
            let image = sample_color_nearest(mixed, u, v);
            let up = read_color(upper, x, y);
            let down = read_color(lower, x, y);
            let gamma = gamma_stripe.read(x, y);
            let d = delta.read(x, y).r;
            output.write(
                x,
                y,
                Vec4::new(
                    (up.r + down.r) * 0.5 - (image.r + gamma.r * d),
                    (up.g + down.g) * 0.5 - (image.g + gamma.g * d),
                    (up.b + down.b) * 0.5 - (image.b + gamma.b * d),
                    1.0,
                ),
            );
        }
    }
    output
}

fn build_weighted_target(
    weight: &HalfTexture,
    target: &HalfTexture,
    delta: &HalfTexture,
) -> HalfTexture {
    let mut output = HalfTexture::new(target.width, target.height, 4);
    for y in 0..target.height {
        for x in 0..target.width {
            let scale = weight.read(x, y).r * delta.read(x, y).r;
            let value = target.read(x, y);
            output.write(
                x,
                y,
                Vec4::new(value.r * scale, value.g * scale, value.b * scale, 1.0),
            );
        }
    }
    output
}

fn clamp_weight_delta(source: &HalfTexture) -> HalfTexture {
    let mut output = HalfTexture::new(source.width, source.height, 1);
    for y in 0..source.height {
        for x in 0..source.width {
            let value = clamp_float(source.read(x, y).g, 1.0e-4, 1.0);
            output.write(x, y, Vec4::new(value, 0.0, 0.0, 1.0));
        }
    }
    output
}

fn solve_gamma_temporary(
    weighted_target_mean: &HalfTexture,
    clamped_weight_delta: &HalfTexture,
    similarity: &HalfTexture,
    epsilon: f32,
) -> HalfTexture {
    let mut output = HalfTexture::new(weighted_target_mean.width, weighted_target_mean.height, 4);
    for y in 0..output.height {
        for x in 0..output.width {
            let numerator = weighted_target_mean.read(x, y);
            let one_minus = 1.0 - similarity.read(x, y).r;
            let penalty = epsilon * clamp_float(one_minus * one_minus, 1.0e-4, 1.0);
            let denominator = clamped_weight_delta.read(x, y).r + penalty;
            output.write(
                x,
                y,
                Vec4::new(
                    numerator.r / denominator,
                    numerator.g / denominator,
                    numerator.b / denominator,
                    1.0,
                ),
            );
        }
    }
    output
}

fn target_band(width: usize) -> usize {
    (width as f64 * 292.0 / 7680.0).round().max(1.0) as usize
}

fn place_gamma_band(source: &HalfTexture, destination: &mut HalfTexture) {
    let requested = target_band(destination.width);
    let band = requested.min(destination.height);
    let destination_start = (destination.height - band) / 2;
    let copy_width = source.width.min(destination.width);
    if band <= source.height {
        let source_start = (source.height - band) / 2;
        for y in 0..band {
            for x in 0..copy_width {
                let value = source.read(x, source_start + y);
                destination.write(x, destination_start + y, value);
            }
        }
        return;
    }

    // 源条带更矮时，宿主先把一张全零临时纹理写入整个目标 band，再把源条带居中覆盖；这一
    // 步也清掉了上一尺度遗留的值。
    for y in 0..band {
        for x in 0..destination.width {
            destination.write(x, destination_start + y, Vec4::default());
        }
    }
    let source_height = source.height.min(band);
    let source_start = if source.height > source_height {
        (source.height - source_height) / 2
    } else {
        0
    };
    let centered_destination = destination_start + (band - source_height) / 2;
    for y in 0..source_height {
        for x in 0..copy_width {
            let value = source.read(x, source_start + y);
            destination.write(x, centered_destination + y, value);
        }
    }
}

fn add_and_copy_gamma(current: &HalfTexture, increment: &HalfTexture) -> HalfTexture {
    let mut intermediate = HalfTexture::new(current.width, current.height, 4);
    for y in 0..current.height {
        for x in 0..current.width {
            let a = current.read(x, y);
            let b = increment.read(x, y);
            intermediate.write(x, y, Vec4::new(b.r + a.r, b.g + a.g, b.b + a.b, 1.0));
        }
    }
    let mut output = HalfTexture::new(current.width, current.height, 4);
    for y in 0..current.height {
        for x in 0..current.width {
            let mut value = intermediate.read(x, y);
            value.a = 1.0;
            output.write(x, y, value);
        }
    }
    output
}

#[expect(clippy::too_many_arguments, reason = "逐字对应 C++ 的金字塔求解入口")]
fn solve_gamma_pyramid(
    upper: &View<'_>,
    lower: &View<'_>,
    mixed: &View<'_>,
    weight: &HalfTexture,
    constants: &SolverConstants,
    kernels: &[usize],
    levels: &[SimilarityLevel],
    gamma_height: usize,
    epsilon: f32,
) -> HalfTexture {
    let gamma_quarter_height = gamma_height / 4;
    let mut gamma_current = HalfTexture::new(upper.width, gamma_quarter_height, 4);
    let mut gamma_stripe = HalfTexture::new(upper.width, STRIPE_HEIGHT, 4);
    let mut gamma_band = HalfTexture::new(upper.width, gamma_quarter_height, 4);

    for (kernel, level) in kernels.iter().zip(levels).rev() {
        let kernel = *kernel;
        cut_gamma_stripe(&gamma_current, &mut gamma_stripe, false);
        let target = build_target(upper, lower, mixed, &gamma_stripe, &constants.delta);
        let weighted_target = build_weighted_target(weight, &target, &constants.delta);
        let weighted_target_mean = box_mean(&weighted_target, kernel, kernel);
        let clamped = clamp_weight_delta(&level.mean_weight_delta);
        let temporary =
            solve_gamma_temporary(&weighted_target_mean, &clamped, &level.similarity, epsilon);
        place_gamma_band(&temporary, &mut gamma_band);
        let mean_temporary = box_mean(&gamma_band, kernel, kernel);
        gamma_current = add_and_copy_gamma(&gamma_current, &mean_temporary);
    }
    gamma_current
}

fn quantize_ratio(numerator: i32, denominator: i32, ties_to_even: bool) -> u8 {
    if denominator <= 0 {
        return 255;
    }
    // 尺寸 uniform 虽然是 int32，但乘 255 仍可能越过 int32；先提升到 i64。
    let scaled = i64::from(numerator) * 255;
    let denominator = i64::from(denominator);
    let mut quotient = scaled / denominator;
    let remainder = scaled % denominator;
    let doubled = remainder * 2;
    if doubled > denominator || (doubled == denominator && (!ties_to_even || (quotient & 1) != 0)) {
        quotient += 1;
    }
    quotient.clamp(0, 255) as u8
}

fn expand_gamma(
    source: &HalfTexture,
    width: usize,
    height: usize,
    format: Format,
    invert: bool,
) -> Result<Buffer> {
    let mut output = Buffer::allocate(width, height, format)?;
    let destination_height = height as i32;
    let source_height = source.height as i32;
    let start = (destination_height / 2 - source_height / 2).clamp(0, destination_height - 1);
    let end = (start + source_height - 1).clamp(0, destination_height - 1);
    let lo = start.min(end);
    let hi = start.max(end);
    let alpha_index = channel_index(output.format, 3);
    let channels = channel_count(output.format);

    for y in 0..height {
        let yi = y as i32;
        let mut source_y = 0usize;
        let mut fade = 1.0f32;
        if yi <= lo {
            fade = if lo == 0 { 1.0 } else { yi as f32 / lo as f32 };
        } else if yi >= hi {
            source_y = source.height - 1;
            let remaining = destination_height - 1 - hi;
            fade = if remaining < 1 {
                1.0
            } else {
                1.0 - (yi - hi) as f32 / remaining as f32
            };
        } else {
            let span = (hi - lo).max(1);
            let mapped = (source_height - 1) as f32 * (yi - lo) as f32 / span as f32;
            source_y = (mapped.round() as usize).min(source.height - 1);
        }
        for x in 0..width {
            let source_x = x.min(source.width - 1);
            let mut value = source.read(source_x, source_y);
            value.r *= fade;
            value.g *= fade;
            value.b *= fade;
            value.a *= fade;
            if invert {
                value.r = -value.r;
                value.g = -value.g;
                value.b = -value.b;
            }
            write_color(&mut output, x, y, value);
            // updateGamma 的上坡是 fast-div 后直接 UNorm，半格向上；下坡的 `1-d/remain` 在
            // Apple GPU 上落在半格下侧，实测等价于精确比值 ties-to-even。
            let mut alpha_byte = 255u8;
            if yi <= lo {
                if lo != 0 {
                    alpha_byte = quantize_ratio(yi, lo, false);
                }
            } else if yi >= hi {
                let remaining = destination_height - 1 - hi;
                if remaining >= 1 {
                    alpha_byte = quantize_ratio(remaining - (yi - hi), remaining, true);
                }
            }
            output.pixels[y * output.row_stride + x * channels + alpha_index] = alpha_byte;
        }
    }
    Ok(output)
}

fn update_input_images(
    upper: &View<'_>,
    lower: &View<'_>,
    gamma: &HalfTexture,
) -> Result<(Buffer, Buffer)> {
    let mut upper_output = copy_image(upper)?;
    let mut lower_output = copy_image(lower)?;
    for y in 0..upper.height {
        for x in 0..upper.width {
            let u = pixel_center(x, upper.width);
            let v = pixel_center(y, upper.height);
            let correction = sample_half_linear_hardware(gamma, u, v);
            let up = read_color(upper, x, y);
            let down = read_color(lower, x, y);
            write_color(
                &mut upper_output,
                x,
                y,
                Vec4::new(
                    correction.r.mul_add(0.5, up.r),
                    correction.g.mul_add(0.5, up.g),
                    correction.b.mul_add(0.5, up.b),
                    up.a,
                ),
            );
            write_color(
                &mut lower_output,
                x,
                y,
                Vec4::new(
                    correction.r.mul_add(-0.5, down.r),
                    correction.g.mul_add(-0.5, down.g),
                    correction.b.mul_add(-0.5, down.b),
                    down.a,
                ),
            );
        }
    }
    Ok((upper_output, lower_output))
}

/// 固定参数。产品路径固定启用 AI 分支；`use_ai` 保留只是为了复现二进制里尚存但产品
/// 未调用的旧分支。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SunGlareOptions {
    /// 低档：金字塔少一层，gamma 宽度下限 64。
    pub low_level: bool,
    /// AI 分支。
    pub use_ai: bool,
    /// SSIM 惩罚系数。
    pub ssim_eps: f32,
    /// SSIM 稳定项。
    pub ssim_c: f32,
}

impl Default for SunGlareOptions {
    fn default() -> Self {
        Self {
            low_level: false,
            use_ai: true,
            ssim_eps: 1.0,
            ssim_c: 0.001,
        }
    }
}

/// 通道会像原实现一样同时改写上下两张接缝图，并完整覆写 gamma。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SunGlareResult {
    /// 改写后的上图。
    pub upper: ImageBuffer,
    /// 改写后的下图。
    pub lower: ImageBuffer,
    /// gamma 图。
    pub gamma: ImageBuffer,
}

struct PassResult {
    upper: Buffer,
    lower: Buffer,
    gamma: Buffer,
}

fn argument(message: &str) -> Error {
    Error::new(domain::PLATFORM, ErrorCode::InvalidArgument, message)
}

fn out_of_bounds(message: &str) -> Error {
    Error::new(domain::PLATFORM, ErrorCode::OutOfBounds, message)
}

fn validate_inputs(
    upper: &View<'_>,
    lower: &View<'_>,
    upper_low: &View<'_>,
    lower_low: &View<'_>,
    gamma_width: usize,
    gamma_height: usize,
    options: &SunGlareOptions,
) -> Status {
    for input in [upper, lower, upper_low, lower_low] {
        input.validate()?;
    }
    if upper.format != Format::Rgba && upper.format != Format::Bgra {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::InvalidFormat,
            "SunGlarePass 只支持 RGBA8 或 BGRA8，且按逻辑 RGBA 通道计算",
        ));
    }
    if lower.format != upper.format
        || upper_low.format != upper.format
        || lower_low.format != upper.format
    {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::InvalidFormat,
            "U/D 与 UL/DL 必须使用完全相同的 RGBA8/BGRA8 像素格式",
        ));
    }
    if lower.width != upper.width || lower.height != upper.height {
        return Err(argument("U 与 D 的尺寸必须一致"));
    }
    if lower_low.width != upper_low.width || lower_low.height != upper_low.height {
        return Err(argument("UL 与 DL 的尺寸必须一致"));
    }
    if gamma_width == 0 || gamma_height < 4 {
        return Err(argument("gamma 宽度必须非零，且高度必须至少为 4"));
    }
    if !options.ssim_eps.is_finite() || !options.ssim_c.is_finite() {
        return Err(argument("SSIM 参数必须是有限浮点数"));
    }

    let minimum_gamma_width = if options.low_level { 64 } else { 128 };
    if gamma_width < minimum_gamma_width {
        return Err(argument(if options.low_level {
            "low-level 的 K=127 环绕 box 要求 gamma 宽度至少为 64"
        } else {
            "正常档的 K=255 环绕 box 要求 gamma 宽度至少为 128"
        }));
    }
    if gamma_width > 1538 {
        return Err(out_of_bounds(
            "gamma 宽度超过 DJI 的 GW+510 scratch / 2048 元素边界",
        ));
    }
    if target_band(gamma_width) > gamma_height / 4 {
        return Err(out_of_bounds(
            "gamma 四分之一高度装不下按宽度计算的中心 band",
        ));
    }

    if options.use_ai {
        if upper.height < AI_WORK_HEIGHT {
            return Err(argument("AI SunGlare 路径要求 U/D 高度至少为 292"));
        }
        if upper_low.height < STRIPE_HEIGHT || upper_low.width < gamma_width {
            return Err(argument(
                "AI SunGlare 路径要求 low 高度至少为 30、宽度不小于 gamma 宽度",
            ));
        }
        if gamma_width > AI_CUT_WIDTH {
            return Err(out_of_bounds(
                "AI 路径会把 gamma 全宽复制到固定 789×78 ai_cut，故 GW 不能超过 789",
            ));
        }
    }

    let int_max = i32::MAX as usize;
    if upper.width > int_max
        || upper.height > int_max
        || upper_low.width > int_max
        || upper_low.height > int_max
        || gamma_width > int_max
        || gamma_height > int_max
    {
        return Err(out_of_bounds(
            "纹理尺寸超过 DJI Metal uniform 的 32 位有符号范围",
        ));
    }
    Ok(())
}

fn render_pass(
    options: &SunGlareOptions,
    upper: &View<'_>,
    lower: &View<'_>,
    upper_low: &View<'_>,
    lower_low: &View<'_>,
    gamma_width: usize,
    gamma_height: usize,
) -> Result<PassResult> {
    validate_inputs(
        upper,
        lower,
        upper_low,
        lower_low,
        gamma_width,
        gamma_height,
        options,
    )?;

    let (upper_work, lower_work, upper_stripe, lower_stripe) = if options.use_ai {
        let full_y = (upper.height - AI_WORK_HEIGHT) / 2;
        let low_y = (upper_low.height - STRIPE_HEIGHT) / 2;
        (
            crop_image(upper, 0, full_y, upper.width, AI_WORK_HEIGHT)?,
            crop_image(lower, 0, full_y, lower.width, AI_WORK_HEIGHT)?,
            crop_image(upper_low, 0, low_y, gamma_width, STRIPE_HEIGHT)?,
            crop_image(lower_low, 0, low_y, gamma_width, STRIPE_HEIGHT)?,
        )
    } else {
        (
            copy_image(upper)?,
            copy_image(lower)?,
            resize_color_linear(upper_low, gamma_width, STRIPE_HEIGHT)?,
            resize_color_linear(lower_low, gamma_width, STRIPE_HEIGHT)?,
        )
    };

    let full_alpha_weight =
        build_alpha_weight(&upper_work.view(), &lower_work.view(), options.use_ai);
    let alpha = resize_half(&full_alpha_weight.alpha, gamma_width, STRIPE_HEIGHT, true);
    let weight = resize_half(&full_alpha_weight.weight, gamma_width, STRIPE_HEIGHT, false);
    let mixed = mix_upper_lower(&upper_stripe.view(), &lower_stripe.view(), &alpha)?;
    let constants =
        build_solver_constants(&upper_stripe.view(), &lower_stripe.view(), &alpha, &weight);

    let kernels: &[usize] = if options.low_level {
        &[31, 63, 127]
    } else {
        &[31, 63, 127, 255]
    };
    let levels = build_similarity_pyramid(
        &upper_stripe.view(),
        &lower_stripe.view(),
        &weight,
        &constants,
        kernels,
        options.ssim_c,
    );
    let gamma_current = solve_gamma_pyramid(
        &upper_stripe.view(),
        &lower_stripe.view(),
        &mixed.view(),
        &weight,
        &constants,
        kernels,
        &levels,
        gamma_height,
        options.ssim_eps,
    );

    let gamma = expand_gamma(
        &gamma_current,
        gamma_width,
        gamma_height,
        upper.format,
        options.use_ai,
    )?;

    let mut update_gamma = if options.use_ai {
        HalfTexture::new(AI_CUT_WIDTH, AI_CUT_HEIGHT, 4)
    } else {
        HalfTexture::new(gamma_width, STRIPE_HEIGHT, 4)
    };
    cut_gamma_stripe(&gamma_current, &mut update_gamma, options.use_ai);
    let (upper, lower) = update_input_images(upper, lower, &update_gamma)?;
    Ok(PassResult {
        upper,
        lower,
        gamma,
    })
}

/// 边界转换。眩光通道只接受 8 bit 四通道交错格式，其余在这里就被挡住。
fn to_view<'a>(span: &ImageSpan<'a>) -> Result<View<'a>> {
    span.validate()?;
    let descriptor = span.descriptor;
    if descriptor.sample != SampleType::Unorm8
        || (descriptor.channels != ChannelOrder::Rgba && descriptor.channels != ChannelOrder::Bgra)
    {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::Unsupported,
            "眩光通道只实现了 8 bit 四通道输入",
        ));
    }
    Ok(View {
        data: span.data,
        width: descriptor.width as usize,
        height: descriptor.height as usize,
        row_stride: span.row_stride,
        format: descriptor.channels,
    })
}

/// 内部 Buffer 的行跨度总是紧密排列，因此可以整体搬走像素。
fn to_image_buffer(source: Buffer) -> ImageBuffer {
    ImageBuffer {
        descriptor: ImageDescriptor {
            width: source.width as u32,
            height: source.height as u32,
            sample: SampleType::Unorm8,
            channels: source.format,
            has_alpha: true,
            ..ImageDescriptor::default()
        },
        row_stride: source.row_stride,
        pixels: source.pixels,
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Geometry {
    width: usize,
    height: usize,
    low_width: usize,
    low_height: usize,
    gamma_width: usize,
    gamma_height: usize,
    format: Format,
}

/// 复用中间资源的通道对象。
///
/// 第一次成功调用会锁定全部几何与像素格式。尺寸变化时返回明确错误，而不是继续按旧
/// 尺寸访问纹理——后者在原实现里是一次越界读。`reset()` 之后可以接受另一组几何。
#[derive(Clone, Debug, Default)]
pub struct SunGlarePass {
    options: SunGlareOptions,
    geometry: Option<Geometry>,
}

impl SunGlarePass {
    /// 以固定参数构造。
    #[must_use]
    pub fn new(options: SunGlareOptions) -> Self {
        Self {
            options,
            geometry: None,
        }
    }

    /// 渲染一帧。
    ///
    /// # Errors
    ///
    /// 输入非法、格式不支持、几何与锁定的首帧不一致或参数越界时返回错误。
    pub fn render(
        &mut self,
        upper: &ImageSpan<'_>,
        lower: &ImageSpan<'_>,
        upper_low: &ImageSpan<'_>,
        lower_low: &ImageSpan<'_>,
        gamma_width: usize,
        gamma_height: usize,
    ) -> Result<SunGlareResult> {
        let views = [
            to_view(upper)?,
            to_view(lower)?,
            to_view(upper_low)?,
            to_view(lower_low)?,
        ];
        let geometry = Geometry {
            width: views[0].width,
            height: views[0].height,
            low_width: views[2].width,
            low_height: views[2].height,
            gamma_width,
            gamma_height,
            format: views[0].format,
        };
        // 几何锁定属于通道对象的状态，不属于渲染本身。
        if self.geometry.is_some_and(|locked| locked != geometry) {
            return Err(argument(
                "眩光通道已锁定首帧几何；尺寸或格式变化前必须先 reset()",
            ));
        }
        let result = render_pass(
            &self.options,
            &views[0],
            &views[1],
            &views[2],
            &views[3],
            gamma_width,
            gamma_height,
        )?;
        if self.geometry.is_none() {
            self.geometry = Some(geometry);
        }
        Ok(SunGlareResult {
            upper: to_image_buffer(result.upper),
            lower: to_image_buffer(result.lower),
            gamma: to_image_buffer(result.gamma),
        })
    }

    /// 解除几何锁定。
    pub fn reset(&mut self) {
        self.geometry = None;
    }

    /// 是否已锁定几何。
    #[must_use]
    pub fn initialized(&self) -> bool {
        self.geometry.is_some()
    }

    /// 固定参数。
    #[must_use]
    pub fn options(&self) -> &SunGlareOptions {
        &self.options
    }
}

/// 不需要复用中间资源时的单次调用入口。
///
/// # Errors
///
/// 同 [`SunGlarePass::render`]。
pub fn apply_sun_glare(
    upper: &ImageSpan<'_>,
    lower: &ImageSpan<'_>,
    upper_low: &ImageSpan<'_>,
    lower_low: &ImageSpan<'_>,
    gamma_width: usize,
    gamma_height: usize,
    options: SunGlareOptions,
) -> Result<SunGlareResult> {
    SunGlarePass::new(options).render(
        upper,
        lower,
        upper_low,
        lower_low,
        gamma_width,
        gamma_height,
    )
}
