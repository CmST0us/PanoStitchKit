// SPDX-License-Identifier: LicenseRef-Proprietary

//! Rockchip MPP provider：HEVC Main10 硬件解码、HEVC 硬件编码与紧凑 10 bit 解包。
//!
//! 紧凑 10 bit 解包与编解码器的配置校验都是**纯函数**，不需要 `librockchip_mpp`，因此
//! 在任何机器上都编译——"这份参数集是不是 4:2:0 Main10"的答案不该因为换了台机器而
//! 不同。aarch64 上解包还同时有 NEON 与标量两条路径，所以 Apple Silicon 的 Mac 也能
//! 覆盖向量那条。
//!
//! 编解码器本身与容器插件同一套模式：`librockchip_mpp` 只在 Linux ARM64 上链接（见
//! `pano-sys-rockchip`），真实实现只在 `cfg(all(target_os = "linux",
//! target_arch = "aarch64"))` 下编译；其余平台编译"如实报告不可用"的那一份，两者产出
//! 同一个 crate、同一套 API。

pub mod hevc_decoder;
pub mod hevc_encoder;
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
mod mpp_handle;
pub mod p010_unpack;
pub mod video_decoding;
pub mod video_encoding;

pub use hevc_decoder::{
    DecodedFrame, DecoderOutput, HevcDecoder, HevcDecoderConfig, HostP010Frame, mpp_available,
    validate_decoder_config,
};
pub use hevc_encoder::{
    EncodedAccessUnit, EncoderInput, HevcEncoder, HevcEncoderConfig, HostNv12Frame,
    HostP010EncodeFrame, mpp_encoder_available, mpp_main10_encoder_available,
    validate_encoder_config,
};
pub use p010_unpack::{
    unpack_mpp_10bit_row, unpack_mpp_10bit_row_scalar, vectorized_unpack_available,
};
pub use video_decoding::{
    DecodedFrameQueue, HostDecodedFrame, MppVideoDecoderFactory, MppVideoDecoding,
};
pub use video_encoding::{MppVideoEncoderFactory, MppVideoEncoding};
