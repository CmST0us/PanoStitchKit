// SPDX-License-Identifier: LicenseRef-Proprietary

//! Rockchip MPP 的 HEVC Main10 解码器。**没有软件回退**。
//!
//! 没有回退是有意的：一个悄悄降级到软件解码的路径会在板子上以"慢十倍"的形式表现
//! 出来，而不是以错误的形式——那种问题要靠看时间才能发现。这里宁可失败。
//!
//! ## 三种输出，不是两种
//!
//! - `HostP010`：解包成 P010 交给 CPU。要跨 `PCIe` 式的拷贝，但任何后端都能用。
//! - `NativeNv15`：原生 DMA-BUF，线性 NV15。零拷贝，可直接导入 GLES 或喂 RGA。
//! - `NativeAfbc`：原生 DMA-BUF，稀疏 AFBC。零拷贝且带宽最省，但**只能**由 GLES
//!   直接导入——RGA 不接受 AFBC 面。
//!
//! 三者不是"同一件事的三档质量"：选了 native 之后，帧的所有权、生存期与可用的下游
//! 都变了。因此它是配置项而不是运行期的自动选择——自动选择会让调用方以为拿到的永远
//! 是同一种东西。
//!
//! ## 帧的生存期
//!
//! native 输出的 [`Image`] 持有一份对 MPP 缓冲的引用（lease）。**不放掉它，解码器的
//! 缓冲池就会耗尽**，而耗尽表现为 `decode()` 超时，不是一个明确的错误。调用方必须在
//! 设备端用完之后尽快释放。
//!
//! ## 定序
//!
//! 调用必须串行。[`HevcDecoder::finish`] 排空到 EOS，并核对**每一个提交的 access
//! unit 都恰好产出了一帧**——少一帧意味着码流或解码器出了问题，静默少一帧会让后续的
//! 时间戳整体错位。

use std::sync::Arc;

use pano_container_hevc::{ParameterSets, parse_sps_configuration_fields};
use pano_contracts::P010Buffer;
use pano_core::{Error, ErrorCode, MediaTime, Result, Status, domain};
use pano_interop_dmabuf::Image;

#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
#[path = "hevc_decoder_mpp.rs"]
mod imp;
#[cfg(not(all(target_os = "linux", target_arch = "aarch64")))]
#[path = "hevc_decoder_unavailable.rs"]
mod imp;

/// 解码输出落在哪里。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum DecoderOutput {
    /// 解包成 P010 交给 CPU。
    #[default]
    HostP010,
    /// 原生 DMA-BUF，线性 NV15。
    NativeNv15,
    /// 原生 DMA-BUF，稀疏 AFBC。
    NativeAfbc,
}

/// 解码器配置。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HevcDecoderConfig {
    /// 流的 VPS/SPS/PPS。
    pub parameter_sets: ParameterSets,
    /// 输出形态。
    pub output: DecoderOutput,
}

/// 配置是否可解。**不碰 MPP**，因此在没有 `librockchip_mpp` 的机器上也能跑——"这份
/// 参数集不是 4:2:0 Main10"的答案不该因为换了台机器而不同。
///
/// # Errors
///
/// 参数集不完整或长度前缀不是 4 字节时返回 [`ErrorCode::InvalidArgument`]；SPS 无法
/// 解析时透传解析错误；不是 4:2:0 Main10 时返回 [`ErrorCode::Unsupported`]。
pub fn validate_decoder_config(config: &HevcDecoderConfig) -> Status {
    let sets = &config.parameter_sets;
    // nal_length_size 必须是 4：MPP 收的是长度前缀的 access unit，前缀宽度错了会被
    // 当成 NAL 内容读，解出来是一堆错误帧而不是一个明确的失败。
    if sets.nal_length_size != 4
        || sets.vps.is_empty()
        || sets.sps.is_empty()
        || sets.pps.is_empty()
    {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::InvalidArgument,
            "MPP 解码器需要完整且 4 字节长度前缀的参数集",
        ));
    }
    let fields = parse_sps_configuration_fields(&sets.sps)?;
    if fields.chroma_format_idc != 1
        || fields.bit_depth_luma_minus8 != 2
        || fields.bit_depth_chroma_minus8 != 2
    {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::Unsupported,
            "MPP 解码器只支持 4:2:0 Main10",
        ));
    }
    Ok(())
}

/// 解包好的 P010 帧，自带存储。
///
/// 这个类型原先长在这里，现已提升到 [`pano_contracts::P010Buffer`]——Apple
/// `VideoToolbox` 的解码器输出是同一种东西，各写一份只会让"同一种东西"长出两个不兼容
/// 的类型。保留这个别名，调用方不必改。
pub type HostP010Frame = P010Buffer;

/// 解出来的一帧。
#[derive(Clone, Debug, Default)]
pub struct DecodedFrame {
    /// 呈现时间。
    pub presentation_time: MediaTime,
    /// 时长。
    pub duration: MediaTime,
    /// 主机 P010。与 `native` 恰有其一非空，由配置的 output 决定。
    pub host: Option<Arc<HostP010Frame>>,
    /// 原生 DMA-BUF。
    pub native: Option<Arc<Image>>,
}

/// 这台机器是否有 MPP。
#[must_use]
pub fn mpp_available() -> bool {
    imp::mpp_available()
}

/// HEVC Main10 硬件解码器。
pub struct HevcDecoder {
    inner: imp::Decoder,
}

impl core::fmt::Debug for HevcDecoder {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("HevcDecoder").finish_non_exhaustive()
    }
}

impl HevcDecoder {
    /// 打开一路解码器。
    ///
    /// # Errors
    ///
    /// 配置非法时透传 [`validate_decoder_config`] 的错误；构建时没有 MPP 时返回
    /// [`ErrorCode::Unsupported`]；MPP 初始化失败时返回 [`ErrorCode::IoError`]。
    pub fn create(config: &HevcDecoderConfig) -> Result<Self> {
        validate_decoder_config(config)?;
        imp::Decoder::create(config).map(|inner| Self { inner })
    }

    /// 提交一个 **4 字节长度前缀**的 access unit（不是 Annex-B）。产出的帧追加到
    /// `completed`——一次提交可能产出零帧、一帧，或补上之前积压的若干帧。
    ///
    /// `keyframe` 由调用方（容器）告知，解码器**不从码流推导**：哪一帧需要重发参数集
    /// 是容器的语义。第一帧与每个同步帧之前会带上 VPS/SPS/PPS，否则随机访问时那一帧
    /// 无法独立解码——而解码器不会因此报错，只会给出错误的画面。
    ///
    /// # Errors
    ///
    /// 时间无效或数据为空时返回 [`ErrorCode::InvalidArgument`]；码流或 MPP 失败时返回
    /// [`ErrorCode::IoError`]，之后的调用一律返回第一次失败的原因。
    pub fn decode(
        &mut self,
        access_unit: &[u8],
        presentation_time: MediaTime,
        duration: MediaTime,
        keyframe: bool,
        completed: &mut Vec<DecodedFrame>,
    ) -> Status {
        self.inner.decode(
            access_unit,
            presentation_time,
            duration,
            keyframe,
            completed,
        )
    }

    /// 取走当前已经解出来的帧，不发 EOS。
    ///
    /// # Errors
    ///
    /// MPP 失败时返回 [`ErrorCode::IoError`]。
    pub fn drain(&mut self, completed: &mut Vec<DecodedFrame>) -> Status {
        self.inner.drain(completed)
    }

    /// 发 EOS 并排空。之后这个实例不再接受提交。
    ///
    /// # Errors
    ///
    /// MPP 失败、等待 EOS 超时，或到达 EOS 时仍有提交的 access unit 没有产出帧时返回
    /// [`ErrorCode::IoError`]。
    pub fn finish(&mut self, completed: &mut Vec<DecodedFrame>) -> Status {
        self.inner.finish(completed)
    }
}
