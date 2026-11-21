// SPDX-License-Identifier: LicenseRef-Proprietary

//! Metal kernel 包。
//!
//! 每个 kernel 自带着色器（MSL 源码原样保存在 `shaders/*.metal`，全局旋转是构建期汇成的
//! metallib），只借用 [`crate::MetalContext`] 的设备、队列与管线缓存。
//!
//! 每个 kernel 都有两种入口：`*_into` 形式只编码到调用方给的原生资源（可选地编进调用方的
//! 命令缓冲），便利入口则从 [`crate::MetalResourceCache`] 取/上传资源、提交并读回。两条路
//! 走的是**同一段编码逻辑**。

pub mod cylinder;
pub mod direct_reframe;
pub mod global_rotation;
pub mod p010_convert;
pub mod pano_rect;

use pano_core::{ErrorCode, Result};

use crate::context::MetalContext;
use crate::objc_runtime::{MetalObject, platform_error, sel, send};

/// 调用方给了命令缓冲就用它，否则从上下文的队列取一个（autoreleased）。
pub(crate) fn command_or_new(
    context: &MetalContext,
    command_buffer: MetalObject,
    code: ErrorCode,
    message: &str,
) -> Result<MetalObject> {
    if !command_buffer.is_null() {
        return Ok(command_buffer);
    }
    // SAFETY: 命令队列为 nil 或上下文持有的 MTLCommandQueue；`commandBuffer` 返回
    // autoreleased 对象或 nil。
    let command: MetalObject = unsafe { send(context.command_queue(), sel!("commandBuffer"), ()) };
    if command.is_null() {
        return Err(platform_error(code, message));
    }
    Ok(command)
}

/// `getBytes:bytesPerRow:fromRegion:mipmapLevel:` 读回整幅二维区域。
///
/// # Safety
///
/// `texture` 是存活的 shared 纹理；`destination` 指向至少
/// `row_stride × (height − 1)` 加一行像素字节的可写内存。
pub(crate) unsafe fn get_bytes(
    texture: MetalObject,
    destination: *mut core::ffi::c_void,
    row_stride: usize,
    width: usize,
    height: usize,
) {
    // SAFETY: 前置条件由调用方保证；参数类型与该消息的声明一致。
    unsafe {
        send::<(), _>(
            texture,
            sel!("getBytes:bytesPerRow:fromRegion:mipmapLevel:"),
            (
                destination,
                row_stride,
                crate::objc_runtime::region_2d(width, height),
                0_usize,
            ),
        );
    };
}
