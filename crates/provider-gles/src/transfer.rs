// SPDX-License-Identifier: LicenseRef-Proprietary

//! host 内存与 GL 纹理之间的搬运。
//!
//! 这一层从 kernel 里分出来是有原因的：旧实现每个 operation 都自己 upload、dispatch、
//! readback 一条龙，于是每个 operation 都被迫接受 CPU 图像参数——即使调用方手里已经是
//! 一张 GPU 纹理。分开之后 kernel 只认纹理，搬运只搬运。

use pano_contracts::{Rgba16FloatBuffer, Rgba16FloatSpan};
use pano_core::half::encode_binary16;
use pano_core::{Error, ErrorCode, Result, Status, domain};

use crate::gl_api::{GlApi, check_gl_error};
use crate::gl_types::{
    GL_COLOR_ATTACHMENT0, GL_FLOAT, GL_FRAMEBUFFER, GL_FRAMEBUFFER_COMPLETE, GL_HALF_FLOAT,
    GL_IMPLEMENTATION_COLOR_READ_FORMAT, GL_IMPLEMENTATION_COLOR_READ_TYPE, GL_PACK_ALIGNMENT,
    GL_RGBA, GL_RGBA8, GL_RGBA16F, GL_TEXTURE_2D, GL_UNPACK_ALIGNMENT, GL_UNPACK_ROW_LENGTH,
    GL_UNSIGNED_BYTE, GlInt, GlSizei, GlUint,
};
use crate::resource_cache::{GlesResourceCache, TextureDescriptor};

fn invalid(message: &str) -> Error {
    Error::new(domain::PLATFORM, ErrorCode::InvalidArgument, message)
}

/// `stride * (rows - 1) + last` 字节：最后一行只需要 `last`，不必占满一个 stride。
fn required_bytes(stride: usize, rows: usize, last: usize) -> Option<usize> {
    stride.checked_mul(rows.checked_sub(1)?)?.checked_add(last)
}

/// 把 `RGBA16Float` 视图上传到缓存里的纹理槽，返回纹理名。
///
/// # Errors
///
/// 视图非法、取纹理失败或 GL 报错时返回错误。
pub fn upload_rgba16_float(
    api: &GlApi,
    cache: &mut GlesResourceCache,
    slot: &str,
    source: &Rgba16FloatSpan<'_>,
) -> Result<GlUint> {
    source.validate()?;
    let lease = cache.texture(
        slot,
        &TextureDescriptor {
            internal_format: GL_RGBA16F,
            width: source.width,
            height: source.height,
            linear_filter: true,
        },
    )?;
    let texture = lease.object;
    api.bind_texture(GL_TEXTURE_2D, texture);
    let tight_row = source.width * 4 * size_of::<u16>();
    let bytes = source.data.as_ptr().cast::<u8>();
    if source.row_stride == tight_row {
        // SAFETY: `validate()` 保证数据覆盖 height 行、每行 width*8 字节；行字节数是 8 的
        // 倍数，任何解包对齐都不会插入填充；行长为默认（provider 的上传入口用完都恢复）。
        unsafe {
            api.tex_sub_image_2d(
                GL_TEXTURE_2D,
                0,
                0,
                0,
                source.width as GlSizei,
                source.height as GlSizei,
                GL_RGBA,
                GL_HALF_FLOAT,
                bytes.cast(),
            );
        };
    } else {
        // 行跨度不紧密时逐行上传，不依赖 GL_UNPACK_ROW_LENGTH 的字节语义——那个参数以
        // **像素**为单位，而这里的跨度以字节计，换算容易错。
        for row in 0..source.height {
            let line = bytes.wrapping_add(row * source.row_stride);
            // SAFETY: `validate()` 保证第 row 行的 width*8 字节都在数据范围内。
            unsafe {
                api.tex_sub_image_2d(
                    GL_TEXTURE_2D,
                    0,
                    0,
                    row as GlInt,
                    source.width as GlSizei,
                    1,
                    GL_RGBA,
                    GL_HALF_FLOAT,
                    line.cast(),
                );
            };
        }
    }
    check_gl_error(api, "上传 RGBA16Float 纹理")?;
    Ok(texture)
}

fn attach_for_readback(api: &GlApi, framebuffer: GlUint, texture: GlUint) -> bool {
    api.bind_framebuffer(GL_FRAMEBUFFER, framebuffer);
    api.framebuffer_texture_2d(
        GL_FRAMEBUFFER,
        GL_COLOR_ATTACHMENT0,
        GL_TEXTURE_2D,
        texture,
        0,
    );
    if api.check_framebuffer_status(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE {
        return false;
    }
    api.read_buffer(GL_COLOR_ATTACHMENT0);
    api.pixel_store_i(GL_PACK_ALIGNMENT, 1);
    true
}

/// 用 framebuffer 把纹理读回 host。
///
/// `flip_rows` 用于光栅化产生的纹理——GL 的 framebuffer 首行在**底部**，compute 写出的
/// 纹理首行在顶部，两者不能共用一个读回路径。
///
/// # Errors
///
/// 帧缓冲不完整返回 [`ErrorCode::IoError`]；分配或 GL 失败返回对应错误。
pub fn read_back_rgba16_float(
    api: &GlApi,
    framebuffer: GlUint,
    texture: GlUint,
    width: usize,
    height: usize,
    flip_rows: bool,
) -> Result<Rgba16FloatBuffer> {
    if !attach_for_readback(api, framebuffer, texture) {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::IoError,
            "RGBA16Float 读回帧缓冲不完整",
        ));
    }
    let mut image = Rgba16FloatBuffer::allocate(width, height)?;
    let row_elements = width * 4;

    // 实现支持时按 GL_HALF_FLOAT 直接读回：GPU 内部已经是 half，位型无损，也完全跳过
    // CPU 的收窄循环——而收窄是有舍入的，跳过它就不会引入舍入差异。
    // SAFETY: 两个查询都只写回一个整数。
    let read_format = unsafe { api.get_integer(GL_IMPLEMENTATION_COLOR_READ_FORMAT) };
    // SAFETY: 同上。
    let read_type = unsafe { api.get_integer(GL_IMPLEMENTATION_COLOR_READ_TYPE) };
    if read_format == GL_RGBA as GlInt && read_type == GL_HALF_FLOAT as GlInt {
        if !flip_rows {
            // SAFETY: 打包对齐为 1；`allocate` 给出紧密排列的 width*height*4 个 u16，正是
            // GL 写出的量。
            unsafe {
                api.read_pixels(
                    0,
                    0,
                    width as GlSizei,
                    height as GlSizei,
                    GL_RGBA,
                    GL_HALF_FLOAT,
                    image.half_bits.as_mut_ptr().cast(),
                );
            };
            check_gl_error(api, "读回 RGBA16Float(half)")?;
            return Ok(image);
        }
        let mut rows = vec![0_u16; row_elements * height];
        // SAFETY: 同上，`rows` 与 GL 写出的量一样大。
        unsafe {
            api.read_pixels(
                0,
                0,
                width as GlSizei,
                height as GlSizei,
                GL_RGBA,
                GL_HALF_FLOAT,
                rows.as_mut_ptr().cast(),
            );
        };
        check_gl_error(api, "读回 RGBA16Float(half)")?;
        for (target, source) in image
            .half_bits
            .chunks_exact_mut(row_elements)
            .zip(rows.chunks_exact(row_elements).rev())
        {
            target.copy_from_slice(source);
        }
        return Ok(image);
    }

    // 回退：按 float32 读回后用工程自有的 RNE 收窄回 binary16。不用驱动的收窄，因为它的
    // 舍入模式没有保证。
    let mut pixels = vec![0.0_f32; row_elements * height];
    // SAFETY: 打包对齐为 1；`pixels` 容纳 width*height*4 个 f32，正是 GL 写出的量。
    unsafe {
        api.read_pixels(
            0,
            0,
            width as GlSizei,
            height as GlSizei,
            GL_RGBA,
            GL_FLOAT,
            pixels.as_mut_ptr().cast(),
        );
    };
    check_gl_error(api, "读回 RGBA16Float(float)")?;
    for (row, target) in image.half_bits.chunks_exact_mut(row_elements).enumerate() {
        let source_row = if flip_rows { height - 1 - row } else { row };
        let start = source_row * row_elements;
        let Some(line) = pixels.get(start..start + row_elements) else {
            break;
        };
        for (out, &value) in target.iter_mut().zip(line) {
            *out = encode_binary16(value);
        }
    }
    Ok(image)
}

/// 上传物理 BGRA8 图像。
///
/// Metal 用 `BGRA8Unorm` 直接消费产品的物理字节序；GL ES 没有等价的**可渲染**内部格式，
/// 所以这里在上传时换成 RGBA8，采样结果的逻辑通道顺序保持一致。换序发生在 CPU 上，
/// 因为 GL 的 `GL_BGRA` 只在扩展里，不能指望它存在。
///
/// # Errors
///
/// 尺寸为空、行跨度不足返回 [`ErrorCode::InvalidArgument`]；源缓冲不足返回
/// [`ErrorCode::OutOfBounds`]；取纹理或 GL 失败返回对应错误。
pub fn upload_bgra8(
    api: &GlApi,
    cache: &mut GlesResourceCache,
    slot: &str,
    source: &[u8],
    width: usize,
    height: usize,
    row_stride: usize,
) -> Result<GlUint> {
    if width == 0 || height == 0 {
        return Err(invalid("BGRA8 上传的尺寸为空"));
    }
    let tight_row = width * 4;
    if row_stride < tight_row {
        return Err(invalid("BGRA8 上传的行跨度小于一行字节数"));
    }
    if required_bytes(row_stride, height, tight_row).is_none_or(|needed| source.len() < needed) {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::OutOfBounds,
            "BGRA8 上传的源缓冲不足以容纳全部行",
        ));
    }
    let lease = cache.texture(
        slot,
        &TextureDescriptor {
            internal_format: GL_RGBA8,
            width,
            height,
            linear_filter: true,
        },
    )?;

    let mut rgba = vec![0_u8; tight_row * height];
    for (row, target) in rgba.chunks_exact_mut(tight_row).enumerate() {
        let start = row * row_stride;
        let Some(line) = source.get(start..start + tight_row) else {
            break;
        };
        for (out, pixel) in target.chunks_exact_mut(4).zip(line.chunks_exact(4)) {
            out[0] = pixel[2];
            out[1] = pixel[1];
            out[2] = pixel[0];
            out[3] = pixel[3];
        }
    }
    api.bind_texture(GL_TEXTURE_2D, lease.object);
    api.pixel_store_i(GL_UNPACK_ALIGNMENT, 1);
    api.pixel_store_i(GL_UNPACK_ROW_LENGTH, 0);
    // SAFETY: 解包对齐为 1、行长为 0，GL 读取 width*height*4 字节，正是 `rgba` 的长度。
    unsafe {
        api.tex_sub_image_2d(
            GL_TEXTURE_2D,
            0,
            0,
            0,
            width as GlSizei,
            height as GlSizei,
            GL_RGBA,
            GL_UNSIGNED_BYTE,
            rgba.as_ptr().cast(),
        );
    };
    check_gl_error(api, "上传 BGRA8 纹理")?;
    Ok(lease.object)
}

/// 把纹理按 BGRA8 读回调用方给的缓冲。
///
/// 不返回拥有内存的图像类型：流水线里这些纹理本该留在 GPU 上，读回只在对照与调试时
/// 发生，由调用方决定内存从哪来。`flip_rows` 的含义同 [`read_back_rgba16_float`]。
///
/// # Errors
///
/// 尺寸为空、行跨度不足返回 [`ErrorCode::InvalidArgument`]；目标缓冲不足返回
/// [`ErrorCode::OutOfBounds`]；帧缓冲不完整返回 [`ErrorCode::IoError`]。
#[expect(
    clippy::too_many_arguments,
    reason = "与 C++ 的 readBackBgra8 逐项对应"
)]
pub fn read_back_bgra8(
    api: &GlApi,
    framebuffer: GlUint,
    texture: GlUint,
    width: usize,
    height: usize,
    flip_rows: bool,
    destination: &mut [u8],
    destination_row_stride: usize,
) -> Status {
    if width == 0 || height == 0 {
        return Err(invalid("BGRA8 读回的尺寸为空"));
    }
    let tight_row = width * 4;
    if destination_row_stride < tight_row {
        return Err(invalid("BGRA8 读回的目标行跨度小于一行字节数"));
    }
    if required_bytes(destination_row_stride, height, tight_row)
        .is_none_or(|needed| destination.len() < needed)
    {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::OutOfBounds,
            "BGRA8 读回的目标缓冲不足以容纳全部行",
        ));
    }
    if !attach_for_readback(api, framebuffer, texture) {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::IoError,
            "BGRA8 读回帧缓冲不完整",
        ));
    }
    let mut pixels = vec![0_u8; tight_row * height];
    // SAFETY: 打包对齐为 1，GL 写出 width*height*4 字节，正是 `pixels` 的长度。
    unsafe {
        api.read_pixels(
            0,
            0,
            width as GlSizei,
            height as GlSizei,
            GL_RGBA,
            GL_UNSIGNED_BYTE,
            pixels.as_mut_ptr().cast(),
        );
    };
    check_gl_error(api, "读回 BGRA8")?;
    // 读回的是 RGBA 顺序，产品要的是 BGRA 物理字节序；行序按 flip_rows 处理。
    for row in 0..height {
        let source_row = if flip_rows { height - 1 - row } else { row };
        let start = source_row * tight_row;
        let target_start = row * destination_row_stride;
        let (Some(source), Some(target)) = (
            pixels.get(start..start + tight_row),
            destination.get_mut(target_start..target_start + tight_row),
        ) else {
            break;
        };
        for (out, pixel) in target.chunks_exact_mut(4).zip(source.chunks_exact(4)) {
            out[0] = pixel[2];
            out[1] = pixel[1];
            out[2] = pixel[0];
            out[3] = pixel[3];
        }
    }
    Ok(())
}
