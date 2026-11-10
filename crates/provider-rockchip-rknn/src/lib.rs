// SPDX-License-Identifier: LicenseRef-Proprietary

//! RKNN provider：NPU 上的两进两出光流推理、按名字取张量的会话与链，以及
//! `cstGridSample` 自定义算子。
//!
//! 与 MPP / RGA 同一套模式：librknnrt 只在 Linux ARM64 上链接（见 `pano-sys-rockchip`），
//! 真实实现只在 `cfg(all(target_os = "linux", target_arch = "aarch64"))` 下编译；其余平台
//! 编译"如实报告不可用"的那一份，两者产出同一个 crate、同一套 API。
//!
//! 链清单的解析与链的主机侧逻辑（段间排列、主机注意力）到处都编：它们是纯文本与纯数值
//! 处理，而清单解析是这一层唯一容易写错的部分。

pub mod chain_manifest;
pub mod custom_ops;
pub mod inference;
mod model_file;
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
mod rknn_handle;
pub mod tensor_session;

pub use chain_manifest::{
    RknnChainManifest, RknnHostAttention, RknnRowPermutation, parse_chain_manifest,
};
pub use custom_ops::{
    GRID_SAMPLE_CUSTOM_OP_TYPE, GRID_SAMPLE_PADDING_BORDER, GRID_SAMPLE_PADDING_REFLECTION,
    GRID_SAMPLE_PADDING_ZEROS, grid_sample_custom_op_invocations, register_grid_sample_custom_op,
};
pub use inference::{RknnInference, RknnInferenceFactory, RknnModelShape, rknn_available};
pub use tensor_session::{
    DEFAULT_MAX_MODEL_BYTES, RknnTensorChain, RknnTensorInfo, RknnTensorSession,
};
