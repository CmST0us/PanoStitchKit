// SPDX-License-Identifier: LicenseRef-Proprietary

//! Apple `VideoToolbox` provider（C++ 的 `pano_provider_apple_video`）。
//!
//! HEVC Main10 的硬件解码器与编码器，以及它们到执行协议（`VideoDecoding` /
//! `VideoEncoding`）的适配。**没有软件回退。**
//!
//! # 组成
//!
//! - [`hevc_decoder`]：解码器配置、与设备无关的配置校验、解码器本身。
//! - [`hevc_encoder`]：编码器配置、与设备无关的配置校验、编码器本身。
//! - [`native`]：原生 `CVPixelBuffer` 的所有权包装，供组合根导入 / 导出 Metal。
//! - [`video_codec`]：带租约、背压与工厂的协议适配。
//!
//! # 平台
//!
//! 配置校验是**与设备无关**的纯函数，在任何平台都编译——"这份参数集不是 4:2:0
//! Main10"的答案不该因为换了台机器而不同。协议适配同样在任何平台都编译：它调的是
//! 校验与具体的解 / 编码器，而两种平台都提供了后者。非 Apple 平台上解 / 编码器的
//! `create` 先做同样的校验，再如实报告"这个平台没有 `VideoToolbox`"。
//!
//! # 回调与线程
//!
//! 与 C++ 一致，`VideoToolbox` 的输出回调是 C 函数指针，不用 block。回调在
//! `VideoToolbox` 的内部线程上运行：它只把结果放进由互斥锁保护的队列，失败记下来带到
//! 下一次同步调用上。回调的 refcon 指向一份 `Arc` 共享状态，这份 `Arc` 由会话包装
//! 持有，直到会话 `Invalidate` 之后才释放，所以回调永远不会看到悬空指针。

pub mod hevc_decoder;
pub mod hevc_encoder;
pub mod native;
#[cfg(target_vendor = "apple")]
pub mod pixel_transfer;
pub mod video_codec;

#[cfg(target_vendor = "apple")]
mod cf_support;

#[cfg(target_vendor = "apple")]
pub use cf_support::{
    create_p010_pixel_buffer_pool, create_pixel_buffer_pool, create_semi_planar_pixel_buffer_pool,
};

pub use hevc_decoder::{
    DecodedFrame, HevcDecoder, HevcDecoderConfig, validate_decoder_config, video_toolbox_available,
};
pub use hevc_encoder::{
    HevcEncoder, HevcEncoderConfig, validate_encoder_config, video_toolbox_encoder_available,
};
pub use native::{NativeEncoderFrame, NativePixelBuffer};
pub use video_codec::{
    AppleEncoderPolicy, AppleVideoDecoderFactory, AppleVideoDecoding, AppleVideoEncoderFactory,
    AppleVideoEncoding, NativeImageExporter, NativeImageImporter,
};

use std::sync::{Mutex, MutexGuard, PoisonError};

/// 取锁。
///
/// 持锁的代码段只搬运队列与状态，不会让数据停在不一致的中间态，所以中毒的锁照常
/// 使用，而不是把一次回调里的 panic 放大成整条流的失败。
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}
