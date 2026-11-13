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

/// 把**多个互不依赖**的 dispatch 编进同一个 `MTLDispatchTypeConcurrent` encoder。
///
/// 与逐个 [`encode_compute`] 的区别只在 encoder 边界：串行 encoder 之间强制 drain 屏障，
/// 即使两次 dispatch 读写的纹理完全不相交也被串行化。合并进一个 concurrent encoder 后，
/// 驱动可在同一 encoder 内交错调度这些独立 dispatch，省掉中间的屏障与 encoder 建立/收尾。
///
/// **逐像素算术不变**：每个 dispatch 仍按各自的 pipeline/纹理/常量/网格独立编码，
/// `dispatchThreads` 的 gid→像素映射与 threadgroup 计算与 [`encode_compute`] 逐字一致；
/// concurrent 只改变 dispatch 间的调度，不改变任何线程的指令序列。
///
/// # Safety
///
/// 除 [`encode_compute`] 的各项要求外，**调用方必须保证各 dispatch 读写的纹理/缓冲两两
/// 不相交**：串行下别名是确定的后写覆盖，concurrent 下是数据竞争。本入口不做别名检查。
///
/// # Errors
///
/// 命令缓冲为空、任一 dispatch 非法、无法创建 encoder 时返回错误。
pub unsafe fn encode_compute_concurrent(
    command_buffer: MetalObject,
    dispatches: &[ComputeDispatch<'_>],
) -> Status {
    if cfg!(not(target_vendor = "apple")) {
        return Err(unavailable());
    }
    if command_buffer.is_null() || dispatches.is_empty() {
        return Err(platform_error(
            ErrorCode::InvalidArgument,
            "concurrent compute 需要 command buffer 与非空 dispatch 列表",
        ));
    }
    for dispatch in dispatches {
        if dispatch.pipeline.is_null() || dispatch.width == 0 || dispatch.height == 0 {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "concurrent compute 的 dispatch 需要 pipeline 与非零派发尺寸",
            ));
        }
    }
    // SAFETY: 命令缓冲存活；`computeCommandEncoderWithDispatchType:` 返回 autoreleased
    // encoder 或 nil；`MTLDispatchTypeConcurrent` = 1。
    let encoder: MetalObject = unsafe {
        send(
            command_buffer,
            sel!("computeCommandEncoderWithDispatchType:"),
            (1_usize,),
        )
    };
    if encoder.is_null() {
        return Err(platform_error(
            ErrorCode::IoError,
            "无法创建 concurrent compute encoder",
        ));
    }
    for dispatch in dispatches {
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
        // SAFETY: 管线存活；`maxTotalThreadsPerThreadgroup` 返回 NSUInteger。
        let maximum: usize =
            unsafe { send(dispatch.pipeline, sel!("maxTotalThreadsPerThreadgroup"), ()) };
        // SAFETY: 管线存活；`threadExecutionWidth` 返回 NSUInteger。threadgroup 计算与
        // encode_compute 逐字一致。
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
    }
    // SAFETY: `encoder` 存活；`endEncoding` 无返回值。
    unsafe { send::<(), _>(encoder, sel!("endEncoding"), ()) };
    Ok(())
}
