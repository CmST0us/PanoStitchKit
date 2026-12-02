// SPDX-License-Identifier: LicenseRef-Proprietary

//! `VideoToolbox` 的 HEVC Main10 解码器。**没有软件回退。**
//!
//! 与 Rockchip MPP 那个解码器刻意保持同一形状：同样的参数集来源（`pano-container-hevc`）、
//! 同样的时间类型（`MediaTime`）、同样的输出缓冲（`P010Buffer`）。两个平台实现同一份
//! 契约，这是架构要证明的事情之一。
//!
//! 不同的地方也说清楚：
//!
//! - 输出种类：MPP 能交出原生 DMA-BUF（NV15 / AFBC），这里交出的是 `CVPixelBuffer`。
//!   默认输出 host P010；`retain_native` 保留 `CVPixelBuffer`，供组合根导入 Metal。
//! - 颜色附件：`VideoToolbox` 解出来的 buffer 在某些 macOS / 码流 VUI 组合下附件不完整。
//!   旧实现用已经 fail-closed 校验过的解码器配置补齐，这里照搬——否则"缺标签"会被
//!   下游静默当成 BT.709。
//!
//! 调用必须串行。[`HevcDecoder::finish`] 排空延迟帧并等待异步解码结束。

use std::sync::Arc;

use pano_container_hevc::{ParameterSets, parse_sps_configuration_fields};
use pano_contracts::{ColorSpec, ImageDescriptor, P010Buffer};
use pano_core::{Error, ErrorCode, MediaTime, Status, domain};

use crate::native::NativePixelBuffer;

#[cfg(not(target_vendor = "apple"))]
mod unavailable;
#[cfg(target_vendor = "apple")]
mod video_toolbox;

#[cfg(not(target_vendor = "apple"))]
pub use unavailable::{HevcDecoder, video_toolbox_available};
#[cfg(target_vendor = "apple")]
pub(crate) use video_toolbox::copy_to_host;
#[cfg(target_vendor = "apple")]
pub use video_toolbox::{HevcDecoder, video_toolbox_available};

/// 解码器配置。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HevcDecoderConfig {
    /// VPS/SPS/PPS 与 NAL 长度字段宽度。
    pub parameter_sets: ParameterSets,
    /// 解码输出的附件不完整时用它补齐。必须显式给，不默认 BT.709——默认值会把
    /// "调用方没想清楚"变成一个看起来正常的结果。
    pub color: ColorSpec,
    /// Optional color conversion before publishing decoded frames.
    pub output_color: Option<ColorSpec>,
    /// 为 false 时允许软件解码器。产品路径应保持 true。
    pub require_hardware: bool,
    /// 为 true 时保留 `CVPixelBuffer`，不拷到主机。
    pub retain_native: bool,
    /// Decode directly to BGR10A2 for Metal panorama sampling.
    pub packed_rgb10: bool,
}

impl Default for HevcDecoderConfig {
    fn default() -> Self {
        Self {
            parameter_sets: ParameterSets::default(),
            color: ColorSpec::default(),
            output_color: None,
            require_hardware: true,
            retain_native: false,
            packed_rgb10: false,
        }
    }
}

/// 配置是否可解。**不碰 `VideoToolbox`**，因此在非 Apple 机器上也能跑——"这份参数集
/// 不是 4:2:0 Main10"的答案不该因为换了台机器而不同。
///
/// # Errors
///
/// 参数集不完整或长度字段不是 4 字节时返回 [`ErrorCode::InvalidArgument`]；SPS 无法
/// 解析时返回其解析错误；不是 4:2:0 Main10 时返回 [`ErrorCode::Unsupported`]。
pub fn validate_decoder_config(config: &HevcDecoderConfig) -> Status {
    let sets = &config.parameter_sets;
    // 长度字段宽度必须是 4：CMSampleBuffer 按这个宽度切 NAL，填错会把长度字段当成
    // NAL 内容读，解出来是一堆错误帧而不是一个明确的失败。
    if sets.nal_length_size != 4
        || sets.vps.is_empty()
        || sets.sps.is_empty()
        || sets.pps.is_empty()
    {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::InvalidArgument,
            "VideoToolbox 解码器需要完整且 4 字节长度前缀的参数集",
        ));
    }
    let fields = parse_sps_configuration_fields(&sets.sps)?;
    if config.packed_rgb10
        && (!config.retain_native
            || config.output_color.is_some()
            || fields.bit_depth_luma_minus8 != 2)
    {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::Unsupported,
            "BGR10A2 decode requires native Main10 output without a color transform",
        ));
    }
    let supported_depth = (fields.bit_depth_luma_minus8 == 2
        && fields.bit_depth_chroma_minus8 == 2)
        || (fields.bit_depth_luma_minus8 == 0 && fields.bit_depth_chroma_minus8 == 0);
    if fields.chroma_format_idc != 1 || !supported_depth {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::Unsupported,
            "VideoToolbox 解码器只支持 4:2:0 8-bit Main 或 10-bit Main10",
        ));
    }
    Ok(())
}

/// 解出来的一帧。`host` 与 `native` 恰有其一。
#[derive(Clone, Debug, Default)]
pub struct DecodedFrame {
    /// 呈现时间。
    pub presentation_time: MediaTime,
    /// 时长。
    pub duration: MediaTime,
    /// 拷到主机的 P010（`retain_native` 为 false 时）。
    pub host: Option<Arc<P010Buffer>>,
    /// 保留的 `CVPixelBuffer`（`retain_native` 为 true 时）。
    pub native: Option<NativePixelBuffer>,
    /// 原生帧的描述；主机帧不填。
    pub descriptor: ImageDescriptor,
}
