// SPDX-License-Identifier: LicenseRef-Proprietary

//! NVDEC 的 HEVC 解码器（Main10 与 Main）。**没有软件回退**。
//!
//! 立场与 MPP provider 逐字相同：一个悄悄降级到软件解码的路径会以"慢十倍"的形式出现
//! 而不是以错误的形式——这里宁可失败。
//!
//! ## 结构：parser + decoder
//!
//! `cuvidCreateVideoParser` 负责码流解析与重排序，`cuvidCreateDecoder` 负责硬件解码。
//! 三个回调（sequence / decode / display）都由驱动在 `cuvidParseVideoData` 内**同步**
//! 调用，所以整条解码路径都在提交线程上串行发生，不需要额外的解码线程。
//!
//! ## 输出：主机 P010 与 CUDA P010
//!
//! display 回调里 `cuvidMapVideoFrame64` 把解码面映射成设备指针，`cuMemcpy2D` 逐平面
//! 搬至请求域并在完成后 unmap。**不放掉映射，解码器的输出面池就会耗尽**，而耗尽表现为解码
//! 卡住而不是一个明确的错误——所以映射与拷贝在同一个函数里闭合。
//!
//! 10 bit 输出是 P016 布局（样本在 u16 高位），低 6 位由驱动清零后即是 P010；8 bit
//! 输出 NV12，按样本左移 8 位提升成同一套 P010 管线，下游只认一种输入。
//!
//! ## 定序
//!
//! 调用必须串行。[`HevcDecoder::finish`] 排空到 EOS，并核对每一个提交的 access unit
//! 都恰好产出了一帧——静默少一帧会让后续时间戳整体错位。

use std::sync::Arc;

use pano_container_hevc::{ParameterSets, parse_sps_configuration_fields};
use pano_contracts::P010Buffer;
use pano_core::{Error, ErrorCode, MediaTime, Result, Status, domain};

use crate::context::CudaContext;
use pano_video::QueuedDecodedFrame;

mod imp;

/// 解码器配置。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HevcDecoderConfig {
    /// 流的 VPS/SPS/PPS（不含起始码）。
    pub parameter_sets: ParameterSets,
}

/// 配置是否可解。**不碰驱动**：一份参数集是不是 4:2:0 的 8/10 bit HEVC，答案不该因为
/// 换了台机器而不同。
///
/// # Errors
///
/// 参数集不完整或长度前缀不是 4 字节时返回 [`ErrorCode::InvalidArgument`]；SPS 无法
/// 解析时透传解析错误；不是 4:2:0 的 8/10 bit 时返回 [`ErrorCode::Unsupported`]。
pub fn validate_decoder_config(config: &HevcDecoderConfig) -> Status {
    let sets = &config.parameter_sets;
    if sets.nal_length_size != 4
        || sets.vps.is_empty()
        || sets.sps.is_empty()
        || sets.pps.is_empty()
    {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::InvalidArgument,
            "NVDEC 解码器需要完整且 4 字节长度前缀的参数集",
        ));
    }
    let fields = parse_sps_configuration_fields(&sets.sps)?;
    let luma = fields.bit_depth_luma_minus8;
    let chroma = fields.bit_depth_chroma_minus8;
    if fields.chroma_format_idc != 1 || luma != chroma || (luma != 0 && luma != 2) {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::Unsupported,
            "NVDEC 解码器只支持 4:2:0 的 8 bit 或 10 bit HEVC",
        ));
    }
    Ok(())
}

/// 解出来的一帧：统一成 P010（8 bit 输入已提升）。
#[derive(Clone, Debug, Default)]
pub struct DecodedFrame {
    /// 呈现时间。
    pub presentation_time: MediaTime,
    /// 时长。
    pub duration: MediaTime,
    /// 主机 P010。
    pub host: Arc<P010Buffer>,
}

/// 这台机器是否有 NVDEC（库在、设备在、HEVC 4:2:0 10bit 可解）。
///
/// 第一次调用时量一次并记住：建一个 CUDA 上下文再问 caps，比在 `open()` 上失败便宜。
#[must_use]
pub fn nvdec_available() -> bool {
    static AVAILABLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *AVAILABLE.get_or_init(imp::probe)
}

/// HEVC 硬件解码器。
pub struct HevcDecoder {
    inner: imp::Decoder,
}

impl core::fmt::Debug for HevcDecoder {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("HevcDecoder").finish_non_exhaustive()
    }
}

impl HevcDecoder {
    /// 打开一路解码器。parser 立即建立；硬件解码器在第一个 sequence 回调里按码流
    /// 真实的尺寸与位深建立。
    ///
    /// # Errors
    ///
    /// 配置非法时透传 [`validate_decoder_config`] 的错误；没有 NVDEC 时返回
    /// [`ErrorCode::Unsupported`]；驱动初始化失败时返回 [`ErrorCode::IoError`]。
    pub fn create(context: Arc<CudaContext>, config: &HevcDecoderConfig) -> Result<Self> {
        validate_decoder_config(config)?;
        imp::Decoder::create(context, config).map(|inner| Self { inner })
    }

    /// 提交一个 **4 字节长度前缀**的 access unit（不是 Annex-B）。产出的帧追加到
    /// `completed`——一次提交可能产出零帧、一帧，或补上之前积压的若干帧。
    ///
    /// `keyframe` 由调用方（容器）告知。第一帧与每个同步帧之前会重发 VPS/SPS/PPS，
    /// 否则随机访问时那一帧无法独立解码——解码器不会因此报错，只会给出错误的画面。
    ///
    /// # Errors
    ///
    /// 时间无效或数据为空时返回 [`ErrorCode::InvalidArgument`]；码流或驱动失败时返回
    /// [`ErrorCode::IoError`]，之后的调用一律返回第一次失败的原因。
    pub fn decode(
        &mut self,
        access_unit: &[u8],
        presentation_time: MediaTime,
        duration: MediaTime,
        keyframe: bool,
        completed: &mut Vec<DecodedFrame>,
    ) -> Status {
        let mut frames = Vec::new();
        let status = self.decode_queued(
            access_unit,
            presentation_time,
            duration,
            keyframe,
            &mut frames,
        );
        Self::append_host(frames, completed)?;
        status
    }

    pub(crate) fn set_device_pool(&mut self, pool: Arc<crate::CudaResourcePool>) -> Status {
        self.inner.set_device_pool(pool)
    }

    pub(crate) fn decode_queued(
        &mut self,
        data: &[u8],
        pts: MediaTime,
        duration: MediaTime,
        key: bool,
        frames: &mut Vec<QueuedDecodedFrame>,
    ) -> Status {
        self.inner.decode(data, pts, duration, key, frames)
    }

    fn append_host(frames: Vec<QueuedDecodedFrame>, output: &mut Vec<DecodedFrame>) -> Status {
        for frame in frames {
            output.push(DecodedFrame {
                presentation_time: frame.presentation_time,
                duration: frame.duration,
                host: frame.host.ok_or_else(|| {
                    Error::new(
                        domain::PLATFORM,
                        ErrorCode::InternalError,
                        "expected host decoder output",
                    )
                })?,
            });
        }
        Ok(())
    }

    /// 发 EOS 并排空。之后这个实例不再接受提交。
    ///
    /// # Errors
    ///
    /// 驱动失败，或到达 EOS 时仍有提交的 access unit 没有产出帧时返回
    /// [`ErrorCode::IoError`]。
    pub fn finish(&mut self, completed: &mut Vec<DecodedFrame>) -> Status {
        let mut frames = Vec::new();
        let status = self.finish_queued(&mut frames);
        Self::append_host(frames, completed)?;
        status
    }

    pub(crate) fn finish_queued(&mut self, completed: &mut Vec<QueuedDecodedFrame>) -> Status {
        self.inner.finish(completed)
    }
}
