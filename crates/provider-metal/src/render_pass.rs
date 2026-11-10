// SPDX-License-Identifier: LicenseRef-Proprietary

//! 渲染通道与命令提交的最小封装。
//!
//! 这几个动作每个渲染 kernel 都要做一遍：建 pass descriptor、拿 encoder、提交并等待。
//! 旧实现把它们和十几个 operation 写在同一个类里，于是每个 operation 都重复一次同样的
//! `objc_msgSend` 序列。
//!
//! loadAction 固定为 dontCare、storeAction 固定为 store：这些 kernel 都整幅覆盖输出，
//! 清屏是白花的带宽。**这一点不能随手改**——旧实现里有着色器在被抑制的样本上写
//! `float4(0)` 而不是 discard，正是靠"输出被完全覆盖"这个前提才不受 clear color 影响。

use std::io::Write;

use pano_core::profile::{
    ProfileScope, Timeline, TimelineScope, profile_enabled, timeline_enabled,
};
use pano_core::{ErrorCode, Result, Status};

use crate::objc_runtime::{
    MetalObject, class, error_description, platform_error, sel, send, unavailable,
};

/// `MTLLoadActionDontCare`。
pub const LOAD_ACTION_DONT_CARE: usize = 0;
/// `MTLStoreActionStore`。
pub const STORE_ACTION_STORE: usize = 1;
/// `MTLPrimitiveTypeTriangle`。
pub const PRIMITIVE_TYPE_TRIANGLE: usize = 3;
/// `MTLPrimitiveTypeTriangleStrip`。
pub const PRIMITIVE_TYPE_TRIANGLE_STRIP: usize = 4;
/// `MTLIndexTypeUInt16`。
pub const INDEX_TYPE_UINT16: usize = 0;
/// `MTLIndexTypeUInt32`。
pub const INDEX_TYPE_UINT32: usize = 1;

/// 建一个只有 color attachment 的渲染通道描述符。
///
/// 返回的是 autoreleased 对象，调用方必须在同一个自动释放池作用域内用完。
///
/// # Errors
///
/// 没有 attachment、有空 attachment 或 Metal 运行期缺类时返回错误。
///
/// # Safety
///
/// `color_textures` 的每一项为 nil 或存活的 `id<MTLTexture>`；调用方持有一个自动释放池。
pub unsafe fn make_color_render_pass(color_textures: &[MetalObject]) -> Result<MetalObject> {
    if cfg!(not(target_vendor = "apple")) {
        return Err(unavailable());
    }
    if color_textures.is_empty() {
        return Err(platform_error(
            ErrorCode::InvalidArgument,
            "渲染通道没有 color attachment",
        ));
    }
    let descriptor_class = class(c"MTLRenderPassDescriptor");
    if descriptor_class.is_null() {
        return Err(platform_error(
            ErrorCode::Unsupported,
            "Metal 运行期缺少 MTLRenderPassDescriptor",
        ));
    }
    // SAFETY: `MTLRenderPassDescriptor` 响应 `+renderPassDescriptor`，返回 autoreleased 对象。
    let descriptor: MetalObject =
        unsafe { send(descriptor_class, sel!("renderPassDescriptor"), ()) };
    if descriptor.is_null() {
        return Err(platform_error(
            ErrorCode::InternalError,
            "无法创建渲染通道描述符",
        ));
    }
    // SAFETY: `descriptor` 存活；`colorAttachments` 返回不归调用方所有的数组。
    let attachments: MetalObject = unsafe { send(descriptor, sel!("colorAttachments"), ()) };
    for (index, &texture) in color_textures.iter().enumerate() {
        if texture.is_null() {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "color attachment 为空",
            ));
        }
        // SAFETY: `attachments` 是 attachment 描述符数组；下标是 NSUInteger。
        let attachment: MetalObject =
            unsafe { send(attachments, sel!("objectAtIndexedSubscript:"), (index,)) };
        if attachment.is_null() {
            return Err(platform_error(
                ErrorCode::InternalError,
                "取不到 color attachment",
            ));
        }
        // SAFETY: `attachment` 存活；`texture` 由调用方保证是存活的纹理。
        unsafe { send::<(), _>(attachment, sel!("setTexture:"), (texture,)) };
        // SAFETY: `setLoadAction:` 接受 NSUInteger 枚举值。
        unsafe {
            send::<(), _>(attachment, sel!("setLoadAction:"), (LOAD_ACTION_DONT_CARE,));
        };
        // SAFETY: `setStoreAction:` 接受 NSUInteger 枚举值。
        unsafe { send::<(), _>(attachment, sel!("setStoreAction:"), (STORE_ACTION_STORE,)) };
    }
    Ok(descriptor)
}

/// 提交命令缓冲并等待完成，把 GPU 侧的错误带出来。
///
/// # Errors
///
/// 没有命令缓冲时返回 invalid argument；GPU 执行失败时返回 device lost 并带上 Metal 的
/// 错误描述。
///
/// # Safety
///
/// `command_buffer` 为 nil 或一个尚未提交的存活 `id<MTLCommandBuffer>`。
pub unsafe fn commit_and_wait(command_buffer: MetalObject, label: &'static str) -> Status {
    if cfg!(not(target_vendor = "apple")) {
        return Err(unavailable());
    }
    if command_buffer.is_null() {
        return Err(platform_error(
            ErrorCode::InvalidArgument,
            format!("{label}：没有 command buffer"),
        ));
    }
    let source = command_buffer.addr();
    let _timeline = TimelineScope::new(label, Timeline::current(), source);
    let _profile = ProfileScope::new(label);
    // SAFETY: 调用方保证命令缓冲存活且未提交；`commit` 无返回值。
    unsafe { send::<(), _>(command_buffer, sel!("commit"), ()) };
    // SAFETY: 命令缓冲已提交；`waitUntilCompleted` 阻塞到完成，无返回值。
    unsafe { send::<(), _>(command_buffer, sel!("waitUntilCompleted"), ()) };
    if profile_enabled() || timeline_enabled() {
        // SAFETY: `GPUStartTime` 返回 CFTimeInterval（double）。
        let began: f64 = unsafe { send(command_buffer, sel!("GPUStartTime"), ()) };
        // SAFETY: `GPUEndTime` 返回 CFTimeInterval（double）。
        let ended: f64 = unsafe { send(command_buffer, sel!("GPUEndTime"), ()) };
        if began > 0.0 && ended >= began {
            Timeline::event(
                "gpu.duration_us",
                Timeline::current(),
                source,
                ((ended - began) * 1e6) as i64,
                'I',
            );
        }
        if profile_enabled() && began > 0.0 && ended >= began {
            // 诊断输出失败不影响处理结果，忽略写入错误。
            let _ = writeln!(
                std::io::stderr(),
                "PANO_GPU\t{label}\t{:.6}",
                (ended - began) * 1000.0
            );
        }
    }
    // SAFETY: 命令缓冲已完成；`error` 返回 NSError 或 nil。
    let error: MetalObject = unsafe { send(command_buffer, sel!("error"), ()) };
    if !error.is_null() {
        // GPU 侧的失败只能在这里发现。丢掉它的描述就只剩"结果不对"。
        // SAFETY: `error` 是存活的 NSError。
        let description = unsafe { error_description(error) };
        return Err(platform_error(
            ErrorCode::DeviceLost,
            format!("{label} 执行失败：{description}"),
        ));
    }
    Ok(())
}
