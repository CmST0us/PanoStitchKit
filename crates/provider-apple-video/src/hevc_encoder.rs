// SPDX-License-Identifier: LicenseRef-Proprietary

//! `VideoToolbox` 的 HEVC Main10 编码器。**没有软件回退**（`require_hardware` 为真时）。
//!
//! 输出是 [`pano_container_hevc::Sample`]——与解复用器产出、MP4 muxer 消费的是**同一个
//! 类型**。编码器产出自己的样本类型，然后在某处逐字段拷贝过去，是这条链上最容易出错
//! 的地方：拷漏一个可选字段不报错，只是某一帧的 hvcC 不见了。
//!
//! # 同步帧上必须带两样东西
//!
//! 参数集（VPS/SPS/PPS）与完整的 hvcC。两者都从 `VideoToolbox` 的 format description
//! 取，**而不是**从参数集重新组装——重新组装要猜 profile compatibility、constraint、
//! level 与 temporal-layer 字段，猜错了播放端才发现。
//!
//! # 时间
//!
//! `decode_time` 在禁止帧重排时 `VideoToolbox` 常给 invalid，表示与 pts 相同；这时补齐。
//! **允许重排时绝不补**——那时 invalid 意味着真的缺失，猜一个值会把整条流的顺序搞错。
//!
//! # 线程
//!
//! 方法都取 `&self`：协议适配的原生路径由一个提交线程调用
//! [`HevcEncoder::encode_native`]，同时由调用方线程 [`HevcEncoder::drain`]。同一种输入的
//! 提交必须串行，[`HevcEncoder::finish`] 只能在提交都返回之后调用——与 C++ 的约定一致。

use pano_contracts::ColorSpec;
use pano_core::{Error, ErrorCode, Status, domain};

#[cfg(not(target_vendor = "apple"))]
mod unavailable;
#[cfg(target_vendor = "apple")]
mod video_toolbox;

#[cfg(not(target_vendor = "apple"))]
pub use unavailable::{HevcEncoder, video_toolbox_encoder_available};
#[cfg(target_vendor = "apple")]
pub use video_toolbox::{HevcEncoder, video_toolbox_encoder_available};

/// 编码器配置。
#[expect(
    clippy::struct_excessive_bools,
    reason = "与 C++ 的配置逐项对应，每个开关独立映射到一条 VideoToolbox 属性"
)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HevcEncoderConfig {
    /// 宽。
    pub width: u32,
    /// 高。
    pub height: u32,
    /// 平均码率（bit/s）。
    pub average_bitrate: u32,
    /// 两个关键帧之间最多隔多少帧。
    pub keyframe_interval: u32,
    /// 帧率分子。
    pub frame_rate_numerator: u32,
    /// 帧率分母。
    pub frame_rate_denominator: u32,
    /// 将名义帧率作为 `ExpectedFrameRate` 提示传给 `VideoToolbox`。
    pub use_frame_rate_hint: bool,
    /// 颜色学。三项都必须有对应的 `VideoToolbox` 常量，否则创建失败。
    pub color: ColorSpec,
    /// 有效位深（8 = HEVC Main NV12，10 = HEVC Main10 P010）。默认 10。
    pub bits_per_sample: u8,
    /// 实时模式。
    pub real_time: bool,
    /// 未设置时完全沿用编码器在给定码率下的默认策略。
    pub quality: Option<f64>,
    /// 只在调用方明确选择时设置；`VideoToolbox` 不支持该属性时创建失败，不静默忽略。
    pub prioritize_speed_over_quality: bool,
    /// 是否允许帧重排（B 帧）。
    pub allow_frame_reordering: bool,
    /// 为真时不接受软件编码器。
    pub require_hardware: bool,
}

impl Default for HevcEncoderConfig {
    fn default() -> Self {
        Self {
            width: 0,
            height: 0,
            average_bitrate: 0,
            keyframe_interval: 60,
            frame_rate_numerator: 30000,
            frame_rate_denominator: 1001,
            use_frame_rate_hint: true,
            color: ColorSpec::default(),
            bits_per_sample: 10,
            real_time: true,
            quality: None,
            prioritize_speed_over_quality: false,
            allow_frame_reordering: false,
            require_hardware: true,
        }
    }
}

/// 配置是否可用。**不碰 `VideoToolbox`**，因此在任何平台都能跑。
///
/// # Errors
///
/// 宽高不是落在 int32 范围内的非零偶数、码率 / 关键帧间隔 / 帧率为零，或质量不在
/// 0..1 时返回 [`ErrorCode::InvalidArgument`]。
pub fn validate_encoder_config(config: &HevcEncoderConfig) -> Status {
    if config.width == 0
        || config.height == 0
        || config.width & 1 != 0
        || config.height & 1 != 0
        || config.width > 0x7FFF_FFFF
        || config.height > 0x7FFF_FFFF
    {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::InvalidArgument,
            "编码宽高必须是非零偶数且落在 int32 范围内",
        ));
    }
    if config.average_bitrate == 0
        || config.keyframe_interval == 0
        || config.frame_rate_numerator == 0
        || config.frame_rate_denominator == 0
    {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::InvalidArgument,
            "码率、关键帧间隔与帧率分子分母都必须大于零",
        ));
    }
    if config.bits_per_sample != 8 && config.bits_per_sample != 10 {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::InvalidArgument,
            "编码位深只支持 8 (Main/NV12) 或 10 (Main10/P010)",
        ));
    }
    if config
        .quality
        .is_some_and(|quality| !quality.is_finite() || !(0.0..=1.0).contains(&quality))
    {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::InvalidArgument,
            "编码质量必须落在 0..1",
        ));
    }
    Ok(())
}

#[cfg(all(test, target_vendor = "apple"))]
mod apple_compat_tests {
    use super::*;
    use crate::hevc_decoder::{HevcDecoder, HevcDecoderConfig};
    use pano_contracts::{
        ColorMatrix, ColorPrimaries, ColorRange, ColorSpec, ConstP010Image, ConstPlaneView,
        TransferFunction,
    };
    use pano_core::{MediaTime, Status, clocks};

    fn roundtrip_p010(width: u32, height: u32, color: ColorSpec) -> Status {
        let encoder = HevcEncoder::create(&HevcEncoderConfig {
            width,
            height,
            average_bitrate: 10_000_000,
            frame_rate_numerator: 30,
            frame_rate_denominator: 1,
            bits_per_sample: 10,
            color,
            require_hardware: true,
            ..HevcEncoderConfig::default()
        })?;

        let y_val: u16 = if color.range == ColorRange::Full {
            512 << 6
        } else {
            502 << 6
        };
        let luma = vec![y_val; (width * height) as usize];
        let chroma = vec![512_u16 << 6; (width * height / 2) as usize];
        let image = ConstP010Image {
            width,
            height,
            luma: ConstPlaneView {
                data: &luma,
                row_stride_bytes: (width * 2) as usize,
            },
            chroma: ConstPlaneView {
                data: &chroma,
                row_stride_bytes: (width * 2) as usize,
            },
        };
        let mut packets = Vec::new();
        let pts = MediaTime::new_unchecked(0, 30, clocks::PRESENTATION);
        let dur = MediaTime::new_unchecked(1, 30, clocks::PRESENTATION);
        encoder.encode(&image, pts, dur, &mut packets)?;
        encoder.finish(&mut packets)?;
        assert!(!packets.is_empty());

        let params = packets
            .iter()
            .find_map(|p| p.parameter_sets.clone())
            .ok_or_else(|| {
                Error::new(domain::PLATFORM, ErrorCode::InternalError, "编码输出缺少参数集")
            })?;
        let mut decoder = HevcDecoder::create(&HevcDecoderConfig {
            parameter_sets: params.clone(),
            color,
            output_color: None,
            require_hardware: true,
            retain_native: false,
            packed_rgb10: false,
        })?;
        let mut frames = Vec::new();
        for pkt in &packets {
            decoder.decode(
                &pkt.data,
                pkt.presentation_time,
                pkt.decode_time,
                pkt.duration,
                &mut frames,
            )?;
        }
        decoder.flush_gop(&mut frames)?;
        assert_eq!(frames.len(), 1);
        let host = frames[0].host.as_ref().ok_or_else(|| {
            Error::new(domain::PLATFORM, ErrorCode::InternalError, "缺少解码主机帧")
        })?;
        assert_eq!(host.width, width);
        assert_eq!(host.height, height);
        if color.transfer == TransferFunction::Bt709 && color.range == ColorRange::Limited {
            let mut config = HevcDecoderConfig {
                parameter_sets: params,
                color,
                packed_rgb10: true,
                ..Default::default()
            };
            assert!(crate::hevc_decoder::validate_decoder_config(&config).is_err());
            config.retain_native = true;
            let mut packed = HevcDecoder::create(&config)?;
            let mut decoded = Vec::new();
            for packet in &packets {
                packed.decode(
                    &packet.data,
                    packet.presentation_time,
                    packet.decode_time,
                    packet.duration,
                    &mut decoded,
                )?;
            }
            packed.flush_gop(&mut decoded)?;
            assert_eq!(decoded.len(), 1);
            let frame = &decoded[0];
            assert!(frame.native.is_some() && frame.descriptor.is_bgr10a2());
            assert_eq!(frame.descriptor.color.matrix, ColorMatrix::Identity);
            assert_eq!(frame.descriptor.color.range, ColorRange::Full);
            assert_eq!(
                pano_contracts::image_byte_size(&frame.descriptor),
                u64::from(width) * u64::from(height) * 4
            );
        }
        Ok(())
    }

    #[test]
    fn hardware_hevc_roundtrip_8bit_nv12_and_10bit_hdr_and_full_range() -> Status {
        if !video_toolbox_encoder_available() {
            return Ok(());
        }

        // 1. 8-bit HEVC Main (NV12) Video Range & Full Range
        for range in [ColorRange::Limited, ColorRange::Full] {
            let color = ColorSpec {
                primaries: ColorPrimaries::Bt709,
                transfer: TransferFunction::Bt709,
                matrix: ColorMatrix::Bt709,
                range,
            };
            let (w, h) = (640_u32, 640_u32);
            let encoder = HevcEncoder::create(&HevcEncoderConfig {
                width: w,
                height: h,
                average_bitrate: 6_000_000,
                frame_rate_numerator: 30,
                frame_rate_denominator: 1,
                bits_per_sample: 8,
                color,
                require_hardware: true,
                ..HevcEncoderConfig::default()
            })?;
            let luma = vec![128_u8; (w * h) as usize];
            let chroma = vec![128_u8; (w * h / 2) as usize];
            let mut packets = Vec::new();
            encoder.encode_nv12(
                &luma,
                w as usize,
                &chroma,
                w as usize,
                MediaTime::new_unchecked(0, 30, clocks::PRESENTATION),
                MediaTime::new_unchecked(1, 30, clocks::PRESENTATION),
                &mut packets,
            )?;
            encoder.finish(&mut packets)?;
            assert!(!packets.is_empty());

            let params = packets
                .iter()
                .find_map(|p| p.parameter_sets.clone())
                .ok_or_else(|| {
                    Error::new(domain::PLATFORM, ErrorCode::InternalError, "NV12 编码缺少参数集")
                })?;
            let mut decoder = HevcDecoder::create(&HevcDecoderConfig {
                parameter_sets: params,
                color,
                output_color: None,
                require_hardware: true,
                retain_native: true,
                packed_rgb10: false,
            })?;
            let mut frames = Vec::new();
            for pkt in &packets {
                decoder.decode(
                    &pkt.data,
                    pkt.presentation_time,
                    pkt.decode_time,
                    pkt.duration,
                    &mut frames,
                )?;
            }
            decoder.flush_gop(&mut frames)?;
            assert_eq!(frames.len(), 1);
            let native = frames[0].native.as_ref().ok_or_else(|| {
                Error::new(domain::PLATFORM, ErrorCode::InternalError, "缺少原生 NV12 帧")
            })?;
            assert!(native.is_nv12());
            assert_eq!(native.is_full_range(), range == ColorRange::Full);
        }

        // 2. 10-bit HEVC Main10 BT.2020 HLG (Limited), BT.2020 PQ (Limited), BT.709 Full Range
        for color in [
            ColorSpec {
                primaries: ColorPrimaries::Bt709,
                transfer: TransferFunction::Bt709,
                matrix: ColorMatrix::Bt709,
                range: ColorRange::Limited,
            },
            ColorSpec {
                primaries: ColorPrimaries::Bt2020,
                transfer: TransferFunction::Hlg,
                matrix: ColorMatrix::Bt2020Ncl,
                range: ColorRange::Limited,
            },
            ColorSpec {
                primaries: ColorPrimaries::Bt2020,
                transfer: TransferFunction::Pq,
                matrix: ColorMatrix::Bt2020Ncl,
                range: ColorRange::Limited,
            },
            ColorSpec {
                primaries: ColorPrimaries::Bt709,
                transfer: TransferFunction::Bt709,
                matrix: ColorMatrix::Bt709,
                range: ColorRange::Full,
            },
        ] {
            roundtrip_p010(640, 640, color)?;
        }
        Ok(())
    }
}
