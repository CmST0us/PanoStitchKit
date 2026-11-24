// SPDX-License-Identifier: LicenseRef-Proprietary

//! BT.709 non-constant-luminance、video range 的 P010 ↔ `RGBA16Float` 转换。
//!
//! 参数块是 CPU 与 shader 的**唯一**来源（`pano_contracts::BT709_LIMITED_PARAMETERS`）。
//!
//! 本模块不执行 OETF/EOTF：矩阵作用于 BT.709 非线性 R'G'B' 信号值。逐行点积顺序固定为
//! `fma(row.z, z, fma(row.y, y, row.x * x))`，以便 GPU 端用同样的 fma 顺序得到相同结果。
//!
//! ## 舍入模式
//!
//! C++ 在批处理期间把浮点环境固定为 `FE_TONEAREST`。Rust 的浮点语义本身就规定为就近
//! 偶数且不受线程浮点环境影响，所以这里没有对应的作用域对象。
//!
//! ## 重叠检查
//!
//! C++ 显式检查输入与输出不重叠。这里输入是共享借用、输出是独占借用，借用规则已经保证
//! 两者不重叠。
//!
//! ## 行并行
//!
//! 两个方向的每一行（编码方向是每一个 2×2 块行）都只写自己那一段输出，读的是共享输入，
//! 所以按行切分**逐位不变**：点积顺序、量化与求和顺序都在行内，跨行没有任何归约。
//! 8K 一帧 3840 行单线程标量跑要几百毫秒，而这条链上每一步都在等它。

pub use pano_contracts::{
    BT709_LIMITED_PARAMETERS, Bt709LimitedParameters, ConstP010Image, ConstPlaneView, P010Image,
    PlaneView, bt709_limited_parameters,
};
use pano_core::half::{decode_binary16, encode_binary16};
use pano_core::{Error, ErrorCode, Status, domain};

use crate::parallel_for::{SharedMut, parallel_for_rows};

#[cfg(target_arch = "x86_64")]
#[path = "p010_bt709_x86.rs"]
mod x86;

const CHANNELS: usize = 4;
const BYTES_PER_RGBA_PIXEL: usize = CHANNELS * size_of::<u16>();
const PARAMETERS: &Bt709LimitedParameters = &BT709_LIMITED_PARAMETERS;

/// 固定的点积顺序，GPU 端使用同一顺序。
fn dot3(row: &[f32; 4], first: f32, second: f32, third: f32) -> f32 {
    row[2].mul_add(third, row[1].mul_add(second, row[0] * first))
}

/// NaN 的比较全为假，因此这个顺序把 NaN 归到 0。
fn clamp_unit(value: f32) -> f32 {
    if value.is_nan() || value <= 0.0 {
        return 0.0;
    }
    if value >= 1.0 {
        return 1.0;
    }
    value
}

fn quantize_code(value: f32, offset: f32, scale: f32, minimum: f32, maximum: f32) -> u32 {
    let code = minimum.max(maximum.min(value.mul_add(scale, offset)));
    (code + 0.5).floor() as u32
}

fn dimension_error(what: &str) -> Error {
    Error::new(domain::PLATFORM, ErrorCode::InvalidArgument, what)
}

/// 检查 `row_count` 行、每行 `bytes_per_row` 字节是否落在范围内。
fn validate_plane_extent(
    size_bytes: usize,
    row_stride_bytes: usize,
    bytes_per_row: usize,
    row_count: usize,
    what: &str,
) -> Status {
    if bytes_per_row == 0 || row_count == 0 {
        return Err(dimension_error(what));
    }
    if row_stride_bytes < bytes_per_row || row_stride_bytes % size_of::<u16>() != 0 {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::InvalidArgument,
            "row stride 小于一行的有效字节数或未按 16 位对齐",
        )
        .with("plane", what));
    }
    // 最后一行只需要 bytes_per_row，不必占满一个 stride。
    let required = row_stride_bytes
        .checked_mul(row_count - 1)
        .and_then(|value| value.checked_add(bytes_per_row));
    match required {
        Some(required) if size_bytes >= required => Ok(()),
        required => Err(Error::new(
            domain::PLATFORM,
            ErrorCode::OutOfBounds,
            "plane 范围不足以容纳全部行",
        )
        .with("plane", what)
        .with(
            "requiredBytes",
            required.map_or_else(|| "overflow".to_owned(), |value| value.to_string()),
        )
        .with("actualBytes", size_bytes)),
    }
}

fn validate_dimensions(width: u32, height: u32) -> Status {
    // 4:2:0 要求宽高均为非零偶数，否则 2×2 block 不完整。
    if width == 0 || height == 0 {
        return Err(dimension_error("宽高必须非零"));
    }
    if width % 2 != 0 || height % 2 != 0 {
        return Err(dimension_error("P010 4:2:0 要求宽高均为偶数"));
    }
    Ok(())
}

fn validate_rgba(data_len: usize, width: u32, height: u32, row_stride_bytes: usize) -> Status {
    validate_dimensions(width, height)?;
    validate_plane_extent(
        data_len * size_of::<u16>(),
        row_stride_bytes,
        width as usize * BYTES_PER_RGBA_PIXEL,
        height as usize,
        "rgba",
    )
}

/// 只读 `RGBA16Float`：每像素四个 binary16 位型。允许行尾 padding。
#[derive(Clone, Copy, Debug, Default)]
pub struct ConstRgba16FloatImage<'a> {
    /// 位型数据。
    pub data: &'a [u16],
    /// 宽。
    pub width: u32,
    /// 高。
    pub height: u32,
    /// 行跨度（字节）。
    pub row_stride_bytes: usize,
}

impl ConstRgba16FloatImage<'_> {
    /// 校验尺寸与范围。
    ///
    /// # Errors
    ///
    /// 尺寸非法或行跨度不足返回 [`ErrorCode::InvalidArgument`]；范围不足返回
    /// [`ErrorCode::OutOfBounds`]。
    pub fn validate(&self) -> Status {
        validate_rgba(
            self.data.len(),
            self.width,
            self.height,
            self.row_stride_bytes,
        )
    }
}

/// 可写 `RGBA16Float`。
#[derive(Debug, Default)]
pub struct Rgba16FloatImage<'a> {
    /// 位型数据。
    pub data: &'a mut [u16],
    /// 宽。
    pub width: u32,
    /// 高。
    pub height: u32,
    /// 行跨度（字节）。
    pub row_stride_bytes: usize,
}

impl Rgba16FloatImage<'_> {
    /// 校验尺寸与范围。
    ///
    /// # Errors
    ///
    /// 同 [`ConstRgba16FloatImage::validate`]。
    pub fn validate(&self) -> Status {
        validate_rgba(
            self.data.len(),
            self.width,
            self.height,
            self.row_stride_bytes,
        )
    }
}

fn require_even_stride(stride: usize) -> Status {
    if stride % size_of::<u16>() != 0 {
        return Err(dimension_error("plane 的行跨度未按 16 位对齐"));
    }
    Ok(())
}

/// P010 → `RGBA16Float`。
///
/// 1. 每个 u16 右移 6 位；Y clamp 到 [64,940]，Cb/Cr clamp 到 [64,960]；
/// 2. Y = (code-64)/876，Cb/Cr = (code-512)/896；
/// 3. 每个交错 `CbCr` 对直接复制给对应 2×2 luma block，不做额外插值；随后使用参数块中的
///    BT.709 NCL 矩阵；
/// 4. RGB 分别 clamp 到 [0,1]，alpha 固定为 1，按 IEEE RNE 写 binary16。
///
/// # Errors
///
/// 视图非法或尺寸不一致时返回错误。
pub fn convert_p010_to_rgba16_float(
    input: &ConstP010Image<'_>,
    output: &mut Rgba16FloatImage<'_>,
) -> Status {
    convert_p010_to_rgba16_float_with_parameters(input, output, PARAMETERS)
}

/// 按给定 [`Bt709LimitedParameters`]（支持 BT.709 / BT.2020 NCL / BT.601 及 Limited / Full 范围）
/// 将 P010 转为 `RGBA16Float`。
///
/// # Errors
///
/// 视图非法或尺寸不一致时返回错误。
pub fn convert_p010_to_rgba16_float_with_parameters(
    input: &ConstP010Image<'_>,
    output: &mut Rgba16FloatImage<'_>,
    parameters: &Bt709LimitedParameters,
) -> Status {
    input.validate()?;
    output.validate()?;
    require_even_stride(input.luma.row_stride_bytes)?;
    require_even_stride(input.chroma.row_stride_bytes)?;
    if input.width != output.width || input.height != output.height {
        return Err(dimension_error("输入与输出尺寸必须相同"));
    }

    let luma_stride = input.luma.row_stride_bytes / 2;
    let chroma_stride = input.chroma.row_stride_bytes / 2;
    let output_stride = output.row_stride_bytes / 2;
    let limits = parameters.code_limits;
    let decode = parameters.decode_code;
    let shift = parameters.storage[0];
    let height = input.height as usize;
    let width = input.width as usize;
    #[cfg(target_arch = "x86_64")]
    let vectorized = x86::available() && parameters == PARAMETERS;
    let destination = SharedMut::new(output.data);
    parallel_for_rows(height, |begin, end| {
        for y in begin..end {
            let luma_row = &input.luma.data[y * luma_stride..];
            let chroma_row = &input.chroma.data[(y / 2) * chroma_stride..];
            // SAFETY: `parallel_for_rows` 交出的行区间互不重叠，第 y 行的元素区间只在这里
            // 取一次；`validate()` 已保证输出覆盖 height 行、每行 width*4 个 u16。
            let destination_row =
                unsafe { destination.slice(y * output_stride, (y + 1) * output_stride) };
            let vector_end = 0;
            #[cfg(target_arch = "x86_64")]
            let vector_end = if vectorized {
                // SAFETY: 已检测 AVX2/FMA/F16C；视图已校验，每行读写有效像素，
                // SIMD 只处理完整的 8 像素块，余下像素继续走标量路径。
                unsafe {
                    x86::decode_row(
                        &luma_row[..width],
                        &chroma_row[..width],
                        &mut destination_row[..width * CHANNELS],
                    )
                }
            } else {
                vector_end
            };
            for x in vector_end..width {
                let luma_code =
                    (u32::from(luma_row[x]) >> shift).clamp(limits[0] as u32, limits[1] as u32);
                // 每个交错 CbCr 对直接复制给 2×2 block，不做插值。
                let chroma_index = (x / 2) * 2;
                let cb_code = (u32::from(chroma_row[chroma_index]) >> shift)
                    .clamp(limits[2] as u32, limits[3] as u32);
                let cr_code = (u32::from(chroma_row[chroma_index + 1]) >> shift)
                    .clamp(limits[2] as u32, limits[3] as u32);

                let luma = (luma_code as f32 - decode[0]) * decode[1];
                let cb = (cb_code as f32 - decode[2]) * decode[3];
                let cr = (cr_code as f32 - decode[2]) * decode[3];

                let pixel = &mut destination_row[x * CHANNELS..x * CHANNELS + CHANNELS];
                pixel[0] = encode_binary16(clamp_unit(dot3(&parameters.ycbcr_to_r, luma, cb, cr)));
                pixel[1] = encode_binary16(clamp_unit(dot3(&parameters.ycbcr_to_g, luma, cb, cr)));
                pixel[2] = encode_binary16(clamp_unit(dot3(&parameters.ycbcr_to_b, luma, cb, cr)));
                pixel[3] = encode_binary16(1.0);
            }
        }
    });
    Ok(())
}

/// `RGBA16Float` → P010。
///
/// 1. RGB half 精确提升到 float；NaN 与负数记 0，大于 1 记 1，alpha 忽略；
/// 2. 每像素计算 BT.709 NCL 的 Y/Cb/Cr；Y 独立量化，Cb/Cr 在每个 2×2 block 内对**未量化
///    值**按 `((c00+c01)+(c10+c11)) * 0.25` 求平均后再量化；
/// 3. code clamp 到 legal range，按 `floor(code+0.5)` 的正数 half-up 量化；
/// 4. 10-bit code 左移 6 位写入，低 6 位始终清零。
///
/// # Errors
///
/// 视图非法或尺寸不一致时返回错误。
pub fn convert_rgba16_float_to_p010(
    input: &ConstRgba16FloatImage<'_>,
    output: &mut P010Image<'_>,
) -> Status {
    convert_rgba16_float_to_p010_with_parameters(input, output, PARAMETERS)
}

/// 按给定 [`Bt709LimitedParameters`]（支持 BT.709 / BT.2020 NCL / BT.601 及 Limited / Full 范围）
/// 将 `RGBA16Float` 转为 P010。
///
/// # Errors
///
/// 视图非法或尺寸不一致时返回错误。
pub fn convert_rgba16_float_to_p010_with_parameters(
    input: &ConstRgba16FloatImage<'_>,
    output: &mut P010Image<'_>,
    parameters: &Bt709LimitedParameters,
) -> Status {
    input.validate()?;
    output.validate()?;
    require_even_stride(output.luma.row_stride_bytes)?;
    require_even_stride(output.chroma.row_stride_bytes)?;
    if input.width != output.width || input.height != output.height {
        return Err(dimension_error("输入与输出尺寸必须相同"));
    }

    let input_stride = input.row_stride_bytes / 2;
    let luma_stride = output.luma.row_stride_bytes / 2;
    let chroma_stride = output.chroma.row_stride_bytes / 2;
    let encode = parameters.encode_code;
    let limits = parameters.code_limits;
    let shift = parameters.storage[0];
    let mask = parameters.storage[1];
    let pack = |code: u32| ((code & mask) << shift) as u16;
    let rgb_at = |x: usize, y: usize| {
        let pixel = &input.data[y * input_stride + x * CHANNELS..];
        // alpha 被忽略。
        [
            clamp_unit(decode_binary16(pixel[0])),
            clamp_unit(decode_binary16(pixel[1])),
            clamp_unit(decode_binary16(pixel[2])),
        ]
    };

    let height = output.height as usize;
    let width = output.width as usize;
    let block_rows = height / 2;
    let luma = SharedMut::new(output.luma.data);
    let chroma = SharedMut::new(output.chroma.data);
    parallel_for_rows(block_rows, |begin, end| {
        for block_row in begin..end {
            let block_y = block_row * 2;
            // SAFETY: 块行区间互不重叠。第 block_row 个块行只写 luma 的第 block_y 与
            // block_y+1 行、chroma 的第 block_row 行，这三段都只在这里取一次；
            // `validate()` 已保证两个平面覆盖各自的行数与行宽。
            let luma_top =
                unsafe { luma.slice(block_y * luma_stride, (block_y + 1) * luma_stride) };
            // SAFETY: 同上，且与上一段不重叠（相邻行）。
            let luma_bottom =
                unsafe { luma.slice((block_y + 1) * luma_stride, (block_y + 2) * luma_stride) };
            // SAFETY: 同上，chroma 是另一个平面。
            let chroma_row =
                unsafe { chroma.slice(block_row * chroma_stride, (block_row + 1) * chroma_stride) };
            for block_x in (0..width).step_by(2) {
                let mut cb_sum = [0.0f32; 4];
                let mut cr_sum = [0.0f32; 4];
                let mut corner = 0;
                for dy in 0..2 {
                    let luma_row = if dy == 0 {
                        &mut *luma_top
                    } else {
                        &mut *luma_bottom
                    };
                    for dx in 0..2 {
                        let [r, g, b] = rgb_at(block_x + dx, block_y + dy);
                        // Y 独立量化。
                        let luma_value = dot3(&parameters.rgb_to_y, r, g, b);
                        luma_row[block_x + dx] = pack(quantize_code(
                            luma_value, encode[0], encode[1], limits[0], limits[1],
                        ));
                        // Cb/Cr 先收集未量化值，整块平均后再量化。
                        cb_sum[corner] = dot3(&parameters.rgb_to_cb, r, g, b);
                        cr_sum[corner] = dot3(&parameters.rgb_to_cr, r, g, b);
                        corner += 1;
                    }
                }
                // 求和顺序固定为 ((c00+c01)+(c10+c11))*0.25，换顺序会改变最低位。
                let cb = ((cb_sum[0] + cb_sum[1]) + (cb_sum[2] + cb_sum[3])) * 0.25;
                let cr = ((cr_sum[0] + cr_sum[1]) + (cr_sum[2] + cr_sum[3])) * 0.25;
                chroma_row[block_x] = pack(quantize_code(
                    cb, encode[2], encode[3], limits[2], limits[3],
                ));
                chroma_row[block_x + 1] = pack(quantize_code(
                    cr, encode[2], encode[3], limits[2], limits[3],
                ));
            }
        }
    });
    Ok(())
}
