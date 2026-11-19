// SPDX-License-Identifier: LicenseRef-Proprietary

//! NVIDIA provider：CUDA 资源域 + NVDEC 解码 + NVENC 编码。
//!
//! 与 GLES / MPP provider 同一套约定：**在所有平台都能编译**。`libcuda.so.1`、
//! `libnvcuvid.so.1` 与 `libnvidia-encode.so.1` 全部在运行时打开
//! （[`pano_sys_nvidia`] 的 libloading 加载器），不链接任何 NVIDIA 库。没有驱动的机器上
//! [`CudaContext::initialize`] 如实返回 unsupported，"这台机器没有 NVDEC/NVENC"是一个
//! 可以查询的结果，不是链接失败。
//!
//! # 组成
//!
//! - [`cuda_api`]：三个库的入口表与错误翻译。
//! - [`context`]：CUDA 设备上下文（primary context，按线程绑定）。
//! - [`resource_pool`]、[`resource_access`]、[`device_services`]、[`domain_interop`]：
//!   CUDA 资源域（pitch-linear 设备内存）的契约层实现。
//! - [`hevc_decoder`]：NVDEC HEVC 解码器（parser + decoder，主机 P010 输出）。
//! - [`hevc_encoder`]：NVENC HEVC 编码器（Main10/P010 与 Main/NV12，CBR）。
//! - [`video_decoding`]、[`video_encoding`]：`VideoDecoding` / `VideoEncoding` 协议适配。
//!
//! # 数值与档次的立场
//!
//! 与 MPP provider 逐字相同的立场：**没有软件回退**。一个悄悄降级到软件编解码的路径
//! 会以"慢十倍"的形式出现而不是以错误的形式——这里宁可失败。
//!
//! # 线程
//!
//! CUDA 上下文按线程 current。本 provider 的入口在需要时自己 push/pop 上下文
//! （[`context::CudaContext::enter`]），调用方不必管理绑定；解码器与编码器的调用必须
//! 串行（协议适配层已保证）。

pub mod context;
pub mod cuda_api;
pub mod device_services;
pub mod domain_interop;
pub mod graph;
pub mod hevc_decoder;
pub mod hevc_encoder;
pub mod kernel;
pub mod mil;
pub mod resource_access;
pub mod resource_pool;
pub mod texture_writer;
pub mod video_decoding;
pub mod video_encoding;

pub use context::{CudaContext, CudaDeviceInfo};
pub use device_services::CudaDeviceServices;
pub use domain_interop::CudaDomainInterop;
pub use graph::{CudaGraphExec, StreamCapture};
pub use hevc_decoder::{
    DecodedFrame, HevcDecoder, HevcDecoderConfig, nvdec_available, validate_decoder_config,
};
pub use hevc_encoder::{
    EncodedAccessUnit, HevcEncoder, HevcEncoderConfig, nvenc_available, nvenc_main10_available,
    validate_encoder_config,
};
pub use kernel::{CudaFunction, CudaModule, DeviceBuffer};
pub use mil::{MilProgram, MilTensor, parse_mil};
pub use mil::{MilAttr, MilDType, MilData, MilGraph, MilOp, MilValue};
pub use resource_access::CudaResourceAccess;
pub use resource_pool::{CUDA_DOMAIN, CudaResourcePool};
pub use video_decoding::{NvidiaVideoDecoderFactory, NvidiaVideoDecoding};
pub use video_encoding::{NvidiaVideoEncoderFactory, NvidiaVideoEncoding};
