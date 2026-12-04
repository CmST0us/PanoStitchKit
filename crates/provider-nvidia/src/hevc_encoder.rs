// SPDX-License-Identifier: LicenseRef-Proprietary

//! NVENC 的 HEVC 编码器：Main10/P010 与 Main/NV12 两档。**没有软件回退**。
//!
//! 立场与解码侧逐字相同：一个悄悄降级到软件编码的路径会以"慢十倍"的形式出现而不是以
//! 错误的形式——这里宁可失败。
//!
//! ## 码率控制：CBR，不是 FIXQP
//!
//! 与 MPP 那边不同，NVENC 这条链的调用方（CLI）给的是平均码率，产品语义是 CBR。
//! 无 B 帧（`frameIntervalP = 1`）、同步模式、PTD 交给驱动：输出顺序与提交顺序一致，
//! DTS == PTS，封装器不需要重排。
//!
//! ## 输出
//!
//! Annex-B 转 4 字节长度前缀的 access unit；同步帧上从驱动取 VPS/SPS/PPS 并组装完整的
//! hvcC（经 `pano-container-hevc`，不自己猜 profile compatibility 字段）。
//!
//! **档次由输入决定，并且要核对 NVENC 真的产出了它**：P010 输入要 Main10
//! （`profile_idc` 2、bitDepth 10），NV12 输入要 Main。配了不等于给了——驱动交出别的
//! 档次时构造直接失败，而不是让封装器隐式收下这些样本。
//!
//! ## 定序
//!
//! 调用必须串行，`encode_*` 是同步的、一次返回一个 access unit，PTS 必须严格递增。
//! `last = true` 提交 EOS，之后不能再有帧。

use std::sync::Arc;

use pano_container_hevc::ParameterSets;
use pano_core::{Error, ErrorCode, MediaTime, Result, Status, domain};

use crate::context::CudaContext;

mod imp;

/// 编码器配置。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HevcEncoderConfig {
    /// YCbCr signal encoded into the HEVC VUI.
    pub color: pano_contracts::ColorSpec,
    /// 宽。
    pub width: u32,
    /// 高。
    pub height: u32,
    /// 帧率分子。
    pub frame_rate_numerator: u32,
    /// 帧率分母。
    pub frame_rate_denominator: u32,
    /// 同步帧间隔。
    pub keyframe_interval: u32,
    /// 平均码率（bit/s），CBR。
    pub average_bitrate: u32,
    /// 输入是 10 bit P010（否则 8 bit NV12）。
    pub ten_bit: bool,
}

impl Default for HevcEncoderConfig {
    fn default() -> Self {
        Self {
            color: Default::default(),
            width: 0,
            height: 0,
            frame_rate_numerator: 30,
            frame_rate_denominator: 1,
            keyframe_interval: 30,
            average_bitrate: 60_000_000,
            ten_bit: true,
        }
    }
}

fn invalid(message: &str) -> Error {
    Error::new(domain::PLATFORM, ErrorCode::InvalidArgument, message)
}

/// 配置是否可用。**不碰驱动**：这组尺寸/帧率/GOP 合不合法不该因为换了台机器而不同。
///
/// # Errors
///
/// 任何一项越界时返回 [`ErrorCode::InvalidArgument`]。
pub fn validate_encoder_config(config: &HevcEncoderConfig) -> Status {
    // 下界按 HEVC 的最小 CTB 对齐收口；真实上下界由 create 时的 caps 查询与驱动核对。
    if config.width < 64 || config.height < 64 || config.width > 8192 || config.height > 8192 {
        return Err(invalid("NVENC 编码器的尺寸必须在 64..8192 之间"));
    }
    if config.width % 2 != 0 || config.height % 2 != 0 {
        return Err(invalid("NVENC 编码器的尺寸必须是偶数（4:2:0）"));
    }
    if config.frame_rate_numerator == 0
        || config.frame_rate_denominator == 0
        || config.frame_rate_numerator > 1_000_000
        || config.frame_rate_denominator > 1_000_000
    {
        return Err(invalid("NVENC 编码器的帧率必须非零且在上界内"));
    }
    if config.keyframe_interval == 0 || config.keyframe_interval > 1_000_000 {
        return Err(invalid("NVENC 编码器需要一个明确的同步帧间隔"));
    }
    if config.average_bitrate == 0 {
        return Err(invalid("NVENC 编码器需要一个非零的平均码率"));
    }
    Ok(())
}

/// 这台机器上有没有 NVENC（库在、会话开得出来）。
#[must_use]
pub fn nvenc_available() -> bool {
    static AVAILABLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *AVAILABLE.get_or_init(|| {
        imp::probe(&HevcEncoderConfig {
            width: 256,
            height: 256,
            ten_bit: false,
            ..HevcEncoderConfig::default()
        })
    })
}

/// 这块硬件到底能不能编 **Main10**。与 MPP 那边同一立场：只能量，不能从配置里读。
/// 第一次调用时建一个 256×256 的 Main10 会话再销毁，量一次并记住。
#[must_use]
pub fn nvenc_main10_available() -> bool {
    static AVAILABLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *AVAILABLE.get_or_init(|| {
        nvenc_available()
            && imp::probe(&HevcEncoderConfig {
                width: 256,
                height: 256,
                ten_bit: true,
                ..HevcEncoderConfig::default()
            })
    })
}

/// 主机内存里的一帧 NV12。两个平面的行跨度由调用方声明，它们可以不等于宽度。
#[derive(Clone, Copy, Debug, Default)]
pub struct HostNv12Frame<'a> {
    /// 宽。
    pub width: u32,
    /// 高。
    pub height: u32,
    /// 亮度平面。
    pub luma: &'a [u8],
    /// 交错 `CbCr` 平面。
    pub chroma: &'a [u8],
    /// 亮度行跨度（字节）。
    pub luma_row_stride: usize,
    /// 色度行跨度（字节）。
    pub chroma_row_stride: usize,
}

/// 主机内存里的一帧 P010（样本在 u16 高位）。行跨度按字节声明，可以带 padding。
#[derive(Clone, Copy, Debug, Default)]
pub struct HostP010EncodeFrame<'a> {
    /// 宽。
    pub width: u32,
    /// 高。
    pub height: u32,
    /// 亮度平面。
    pub luma: &'a [u16],
    /// 交错 `CbCr` 平面。
    pub chroma: &'a [u16],
    /// 亮度行跨度（字节）。
    pub luma_row_stride_bytes: usize,
    /// 色度行跨度（字节）。
    pub chroma_row_stride_bytes: usize,
}

/// 一个编码好的 access unit。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EncodedAccessUnit {
    /// 4 字节长度前缀的 access unit。
    pub data: Vec<u8>,
    /// 呈现时间。
    pub presentation_time: MediaTime,
    /// 时长。
    pub duration: MediaTime,
    /// 是否同步帧。
    pub keyframe: bool,
    /// 仅同步帧：完整的 hvcC。
    pub configuration: Option<Vec<u8>>,
    /// 仅同步帧：hvcC 里的参数集。
    pub parameter_sets: Option<ParameterSets>,
}

/// 交给实现的一帧输入。
pub(crate) enum EncodeInput<'a> {
    Device(crate::resource_pool::EncoderSurface),
    Nv12(&'a HostNv12Frame<'a>),
    P010(&'a HostP010EncodeFrame<'a>),
}

/// 一个平面在 `rows` 行、每行 `row_elements` 个元素、行跨度 `stride` 个元素时至少要
/// 多少个元素。
fn plane_elements(rows: usize, stride: usize, row_elements: usize) -> Option<usize> {
    if rows == 0 {
        return Some(0);
    }
    (rows - 1).checked_mul(stride)?.checked_add(row_elements)
}

/// HEVC 硬件编码器。
pub struct HevcEncoder {
    inner: imp::Encoder,
}

impl core::fmt::Debug for HevcEncoder {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("HevcEncoder").finish_non_exhaustive()
    }
}

impl HevcEncoder {
    /// 打开一路编码器。
    ///
    /// # Errors
    ///
    /// 配置非法时透传 [`validate_encoder_config`] 的错误；没有 NVENC、硬件不支持请求
    /// 的档次/尺寸，或驱动交出的档次与配置不符时返回 [`ErrorCode::Unsupported`]；
    /// 驱动失败时返回 [`ErrorCode::IoError`]。
    pub fn create(context: Arc<CudaContext>, config: &HevcEncoderConfig) -> Result<Self> {
        validate_encoder_config(config)?;
        imp::Encoder::create(context, config).map(|inner| Self { inner })
    }

    pub(crate) fn device_input_stream(&mut self) -> Result<pano_sys_nvidia::CUstream> {
        self.inner.device_input_stream()
    }

    pub(crate) fn encode_device(
        &mut self,
        surface: crate::resource_pool::EncoderSurface,
        pts: MediaTime,
        duration: MediaTime,
        last: bool,
    ) -> Result<EncodedAccessUnit> {
        self.inner
            .encode(&EncodeInput::Device(surface), pts, duration, last)
    }

    /// 主机 NV12。配置成 P010 时拒绝——不要替调用方做位深转换。
    ///
    /// # Errors
    ///
    /// 输入与配置不符、平面缺失或行跨度不足时返回 [`ErrorCode::InvalidArgument`]；
    /// PTS 不严格递增、时长非正或已提交过 EOS 时返回 [`ErrorCode::InvalidArgument`]；
    /// 驱动失败时返回 [`ErrorCode::IoError`]，之后的调用一律返回第一次失败的原因。
    pub fn encode_host(
        &mut self,
        frame: &HostNv12Frame<'_>,
        presentation_time: MediaTime,
        duration: MediaTime,
        last: bool,
    ) -> Result<EncodedAccessUnit> {
        if self.inner.config().ten_bit {
            return Err(invalid("这个编码器配的是 P010 输入，不收 NV12"));
        }
        if frame.luma.is_empty() || frame.chroma.is_empty() {
            return Err(invalid("主机帧缺少亮度或色度平面"));
        }
        let config = self.inner.config();
        if frame.width != config.width || frame.height != config.height {
            return Err(invalid("帧尺寸与编码器配置不一致"));
        }
        let width = frame.width as usize;
        if frame.luma_row_stride < width || frame.chroma_row_stride < width {
            return Err(invalid("行跨度小于一行的字节数"));
        }
        let height = frame.height as usize;
        let luma = plane_elements(height, frame.luma_row_stride, width);
        let chroma = plane_elements(height / 2, frame.chroma_row_stride, width);
        if luma.is_none_or(|needed| frame.luma.len() < needed)
            || chroma.is_none_or(|needed| frame.chroma.len() < needed)
        {
            return Err(invalid("主机帧的平面比声明的尺寸与行跨度小"));
        }
        self.inner
            .encode(&EncodeInput::Nv12(frame), presentation_time, duration, last)
    }

    /// 主机 P010。配置成 NV12 时拒绝。
    ///
    /// # Errors
    ///
    /// 同 [`HevcEncoder::encode_host`]。
    pub fn encode_host_p010(
        &mut self,
        frame: &HostP010EncodeFrame<'_>,
        presentation_time: MediaTime,
        duration: MediaTime,
        last: bool,
    ) -> Result<EncodedAccessUnit> {
        if !self.inner.config().ten_bit {
            return Err(invalid("这个编码器配的是 NV12 输入，不收 P010"));
        }
        if frame.luma.is_empty() || frame.chroma.is_empty() {
            return Err(invalid("P010 帧缺少亮度或色度平面"));
        }
        let config = self.inner.config();
        if frame.width != config.width || frame.height != config.height {
            return Err(invalid("帧尺寸与编码器配置不一致"));
        }
        let row_bytes = frame.width as usize * 2;
        if frame.luma_row_stride_bytes < row_bytes || frame.chroma_row_stride_bytes < row_bytes {
            return Err(invalid("P010 的行跨度小于一行的字节数"));
        }
        if frame.luma_row_stride_bytes % 2 != 0 || frame.chroma_row_stride_bytes % 2 != 0 {
            return Err(invalid("P010 的行跨度必须是两字节的整数倍"));
        }
        let width = frame.width as usize;
        let height = frame.height as usize;
        let luma = plane_elements(height, frame.luma_row_stride_bytes / 2, width);
        let chroma = plane_elements(height / 2, frame.chroma_row_stride_bytes / 2, width);
        if luma.is_none_or(|needed| frame.luma.len() < needed)
            || chroma.is_none_or(|needed| frame.chroma.len() < needed)
        {
            return Err(invalid("P010 帧的平面比声明的尺寸与行跨度小"));
        }
        self.inner
            .encode(&EncodeInput::P010(frame), presentation_time, duration, last)
    }

    /// 是否已经提交过 EOS。
    #[must_use]
    pub fn finished(&self) -> bool {
        self.inner.done()
    }
}

#[cfg(test)]
mod host_input_tests {
    use super::*;
    use pano_core::ClockId;

    #[test]
    #[ignore = "requires NVENC with HEVC Main10"]
    fn first_host_frame_supplies_the_pitch_for_nv12_and_p010() -> Result<()> {
        let context = Arc::new(CudaContext::initialize(0)?);
        let clock = ClockId::new(1);
        let duration = MediaTime::new(1, 25, clock)?;
        for ten_bit in [false, true] {
            let config = HevcEncoderConfig {
                width: 256,
                height: 256,
                ten_bit,
                ..Default::default()
            };
            let mut encoder = HevcEncoder::create(context.clone(), &config)?;
            let stride = 272;
            let bytes = vec![128u8; stride * 256];
            let words = vec![512u16 << 6; stride * 256];
            for index in 0..2 {
                let pts = MediaTime::new(index, 25, clock)?;
                let encoded = if ten_bit {
                    encoder.encode_host_p010(
                        &HostP010EncodeFrame {
                            width: 256,
                            height: 256,
                            luma: &words,
                            chroma: &words[..stride * 128],
                            luma_row_stride_bytes: 2 * stride,
                            chroma_row_stride_bytes: 2 * stride,
                        },
                        pts,
                        duration,
                        index == 1,
                    )?
                } else {
                    encoder.encode_host(
                        &HostNv12Frame {
                            width: 256,
                            height: 256,
                            luma: &bytes,
                            chroma: &bytes[..stride * 128],
                            luma_row_stride: stride,
                            chroma_row_stride: stride,
                        },
                        pts,
                        duration,
                        index == 1,
                    )?
                };
                assert_eq!(encoded.presentation_time, pts);
                assert!(!encoded.data.is_empty());
            }
        }
        Ok(())
    }
}
