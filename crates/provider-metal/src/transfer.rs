// SPDX-License-Identifier: LicenseRef-Proprietary

//! Metal 纹理与 host 内存之间的读回。
//!
//! 上传走 [`crate::MetalResourceCache::upload_texture`]；这里补的是**读回**——在此之前每个
//! kernel 的便利入口各自 `getBytes:` 一次，于是想把两个 kernel 串起来就只能走便利入口，
//! 被迫读回再传上去。有了这个入口，串接就是 `encode_a → encode_b(a) → read_back(b)`，中间
//! 的纹理始终留在 GPU 上。
//!
//! 注意：`getBytes:` 只对 **shared** 存储的纹理有效。缓存里的纹理默认是 shared；池里的原生
//! 帧是 private，要经 staging buffer（见 [`crate::native_frame`]）。

use pano_core::{ErrorCode, Status};

use crate::context::MetalContext;
use crate::objc_runtime::{
    AutoreleasePool, MetalObject, platform_error, region_2d, sel, send, unavailable,
};
use crate::resource_cache::PlainData;

/// 按 `RGBA16Float` 把纹理读回调用方给的缓冲。
///
/// 不返回拥有内存的图像类型：流水线里这些纹理本该留在 GPU 上，读回只在对照与调试时发生，
/// 内存从哪来由调用方决定。
///
/// # Errors
///
/// 纹理为空、尺寸为零或目标缓冲装不下时返回错误。
///
/// # Safety
///
/// `texture` 为 nil 或存活的 shared `RGBA16Float` 纹理，尺寸不小于 `width × height`。
pub unsafe fn read_back_rgba16_float(
    _context: &MetalContext,
    texture: MetalObject,
    width: usize,
    height: usize,
    destination: &mut [u16],
    destination_row_stride_bytes: usize,
) -> Status {
    // SAFETY: 纹理格式由调用方保证，每个像素包含四个 u16。
    unsafe {
        read_back_four_channels(
            texture,
            width,
            height,
            destination,
            destination_row_stride_bytes,
        )
    }
}

/// 从已同步的 shared RGBA8 / BGRA8 纹理读回原始通道字节。
///
/// # Errors
///
/// 纹理为空、尺寸为零或目标缓冲装不下时返回错误。
///
/// # Safety
///
/// `texture` 为 nil 或存活的四通道 8 位 shared 纹理，尺寸不小于 `width × height`。
pub unsafe fn read_back_rgba8(
    texture: MetalObject,
    width: usize,
    height: usize,
    destination: &mut [u8],
    destination_row_stride_bytes: usize,
) -> Status {
    // SAFETY: 纹理格式由调用方保证，每个像素包含四个 u8。
    unsafe {
        read_back_four_channels(
            texture,
            width,
            height,
            destination,
            destination_row_stride_bytes,
        )
    }
}

unsafe fn read_back_four_channels<T: PlainData>(
    texture: MetalObject,
    width: usize,
    height: usize,
    destination: &mut [T],
    destination_row_stride_bytes: usize,
) -> Status {
    if cfg!(not(target_vendor = "apple")) {
        return Err(unavailable());
    }
    if texture.is_null() || width == 0 || height == 0 {
        return Err(platform_error(
            ErrorCode::InvalidArgument,
            "读回需要非空纹理与非零尺寸",
        ));
    }
    let row_bytes = width.checked_mul(4 * size_of::<T>());
    let required = row_bytes.and_then(|row| {
        destination_row_stride_bytes
            .checked_mul(height - 1)?
            .checked_add(row)
    });
    match (row_bytes, required) {
        (Some(row), Some(required))
            if destination_row_stride_bytes >= row && size_of_val(destination) >= required => {}
        _ => {
            return Err(platform_error(
                ErrorCode::OutOfBounds,
                "读回的目标缓冲装不下这张纹理",
            ));
        }
    }
    let _pool = AutoreleasePool::new();
    // SAFETY: 调用方保证纹理存活且是 shared；目标缓冲已核对能容纳全部行。
    unsafe {
        send::<(), _>(
            texture,
            sel!("getBytes:bytesPerRow:fromRegion:mipmapLevel:"),
            (
                destination.as_mut_ptr().cast::<core::ffi::c_void>(),
                destination_row_stride_bytes,
                region_2d(width, height),
                0_usize,
            ),
        );
    };
    Ok(())
}
