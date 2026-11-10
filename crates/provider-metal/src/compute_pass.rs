// SPDX-License-Identifier: LicenseRef-Proprietary

//! Metal 的 compute 通道：编码一次 dispatch。
//!
//! 与 [`crate::render_pass`] 并列。之前迁过来的三个 kernel 都是 render pipeline，所以
//! provider 里一直没有这条路径；P010 转换是第一个 compute kernel。
//!
//! ## 线程组大小不是随便选的
//!
//! 宽度取 `threadExecutionWidth`（与 SIMD 宽度对齐，否则每个线程组都有一截空转），高度
//! 取 `min(256, maxTotalThreadsPerThreadgroup)` 除以宽度。写死 8×8 在执行宽度是 32 的
//! 设备上会让每个线程组只用四分之一的 SIMD 通道——不报错，只是慢四倍。
//!
//! `dispatchThreads:` 按**元素数**而不是线程组数派发，驱动自己算边界；kernel 里仍要判
//! 越界，因为线程组会被补齐到整数倍。

use core::ffi::c_void;

use pano_core::{ErrorCode, Status};

use crate::objc_runtime::{MetalObject, MtlSize, platform_error, sel, send, unavailable};

/// 一次 compute 派发。
#[derive(Clone, Copy, Debug)]
pub struct ComputeDispatch<'a> {
    /// `id<MTLComputePipelineState>`。
    pub pipeline: MetalObject,
    /// 按绑定序号排列。空槽用 nil 占位——编号错位不报错，只会让 kernel 采到别人的纹理。
    pub textures: &'a [MetalObject],
    /// 常量缓冲，绑到 buffer(0)。为空时不绑。
    pub constants: *const c_void,
    /// 常量缓冲的字节数。
    pub constants_size: usize,
    /// 派发的元素数（不是线程组数）。
    pub width: usize,
    /// 派发的元素数（不是线程组数）。
    pub height: usize,
    /// 设备缓冲从 buffer(1) 开始；buffer(0) 留给常量。
    pub buffers: &'a [MetalObject],
}

impl Default for ComputeDispatch<'_> {
    fn default() -> Self {
        Self {
            pipeline: core::ptr::null_mut(),
            textures: &[],
            constants: core::ptr::null(),
            constants_size: 0,
            width: 0,
            height: 0,
            buffers: &[],
        }
    }
}

/// 把一次 dispatch 编进给定的命令缓冲。**不提交**——调用方可能要在同一个命令缓冲里
/// 串接多级。
///
/// # Errors
///
/// 缺命令缓冲或管线、派发尺寸为零、无法创建 encoder 时返回错误。
///
/// # Safety
///
/// `command_buffer` 为 nil 或尚未提交的存活命令缓冲；`pipeline` 为 nil 或存活的计算管线；
/// `textures`、`buffers` 的每一项为 nil 或与 kernel 绑定类型一致的存活对象；`constants`
/// 非空时指向至少 `constants_size` 个可读字节。
pub unsafe fn encode_compute(
    command_buffer: MetalObject,
    dispatch: &ComputeDispatch<'_>,
) -> Status {
    if cfg!(not(target_vendor = "apple")) {
        return Err(unavailable());
    }
    if command_buffer.is_null() || dispatch.pipeline.is_null() {
        return Err(platform_error(
            ErrorCode::InvalidArgument,
            "compute dispatch 需要 command buffer 与 pipeline",
        ));
    }
    if dispatch.width == 0 || dispatch.height == 0 {
        return Err(platform_error(
            ErrorCode::InvalidArgument,
            "compute dispatch 的派发尺寸为零",
        ));
    }
    // SAFETY: 命令缓冲存活；`computeCommandEncoder` 返回 autoreleased encoder 或 nil。
    let encoder: MetalObject = unsafe { send(command_buffer, sel!("computeCommandEncoder"), ()) };
    if encoder.is_null() {
        return Err(platform_error(
            ErrorCode::IoError,
            "无法创建 compute encoder",
        ));
    }
    // SAFETY: `encoder` 存活；管线由调用方保证。
    unsafe {
        send::<(), _>(
            encoder,
            sel!("setComputePipelineState:"),
            (dispatch.pipeline,),
        );
    };
    for (index, &texture) in dispatch.textures.iter().enumerate() {
        // SAFETY: 纹理为 nil 或存活纹理；下标是 NSUInteger。
        unsafe { send::<(), _>(encoder, sel!("setTexture:atIndex:"), (texture, index)) };
    }
    if !dispatch.constants.is_null() && dispatch.constants_size != 0 {
        // SAFETY: `constants` 指向至少 `constants_size` 字节；Metal 在调用期间复制它们。
        unsafe {
            send::<(), _>(
                encoder,
                sel!("setBytes:length:atIndex:"),
                (dispatch.constants, dispatch.constants_size, 0_usize),
            );
        };
    }

    for (i, &buffer) in dispatch.buffers.iter().enumerate() {
        // SAFETY: 缓冲为 nil 或存活的 MTLBuffer；偏移与下标是 NSUInteger。
        unsafe {
            send::<(), _>(
                encoder,
                sel!("setBuffer:offset:atIndex:"),
                (buffer, 0_usize, i + 1),
            );
        };
    }

    // Keep full SIMD rows, but do not equate the pipeline's legal maximum
    // with its best scheduling granularity. Bound independent pixel kernels to
    // 256 threads while respecting each pipeline's smaller hardware limit.
    // SAFETY: 管线存活；`maxTotalThreadsPerThreadgroup` 返回 NSUInteger。
    let maximum: usize =
        unsafe { send(dispatch.pipeline, sel!("maxTotalThreadsPerThreadgroup"), ()) };
    // SAFETY: 管线存活；`threadExecutionWidth` 返回 NSUInteger。
    let execution_width: usize =
        unsafe { send(dispatch.pipeline, sel!("threadExecutionWidth"), ()) };
    let group_width = execution_width.max(1);
    let group_height = (256_usize.min(maximum.max(1)) / group_width).max(1);
    let threads_per_group = MtlSize {
        width: group_width,
        height: group_height,
        depth: 1,
    };
    let grid = MtlSize {
        width: dispatch.width,
        height: dispatch.height,
        depth: 1,
    };
    // SAFETY: `encoder` 存活；两个参数都是按值传递的 MTLSize。
    unsafe {
        send::<(), _>(
            encoder,
            sel!("dispatchThreads:threadsPerThreadgroup:"),
            (grid, threads_per_group),
        );
    };
    // SAFETY: `encoder` 存活；`endEncoding` 无返回值。
    unsafe { send::<(), _>(encoder, sel!("endEncoding"), ()) };
    Ok(())
}
