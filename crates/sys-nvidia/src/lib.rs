// SPDX-License-Identifier: LicenseRef-Proprietary

//! bindgen 生成的 CUDA Driver / NVDEC / NVENC 绑定。
//!
//! 只包含 SDK 实际调用的入口、类型与常量。所有函数都是 `unsafe` 的原始绑定，安全封装在
//! `pano-provider-nvidia` 中完成。
//!
//! 加载方式与 GLES 那边一致：所有库都在运行时打开，**从不参与链接**，所以本 crate 在
//! 所有平台上都能编译——包括没有 NVIDIA 驱动的 macOS 与 RK3588。
//!
//! - [`CudaLibrary`]：`libcuda.so.1`（先试 [`CUDA_LIBRARY_NAMES`] 的第一项）。
//! - [`CuvidLibrary`]：`libnvcuvid.so.1`（[`CUVID_LIBRARY_NAMES`]），NVDEC。
//! - [`NvEncodeLibrary`]：`libnvidia-encode.so.1`（[`NVENC_LIBRARY_NAMES`]），NVENC。
//!   它只导出 `NvEncodeAPICreateInstance`；其余入口在它填出的
//!   [`NV_ENCODE_API_FUNCTION_LIST`] 函数表里。
//!
//! 用 `libloading::os::unix::Library::open`（`RTLD_NOW | RTLD_LOCAL`）打开后交给各结构体
//! 的 `from_library`。三者都要求全部入口解析成功，缺一个就整体失败。
//!
//! NVENC 的结构体版本号常量（`NV_ENC_*_VER`）由头文件宏展开生成，与驱动支持的
//! `NVENCAPI_VERSION` 绑定：升级 `third_party/nvidia/include/nvEncodeAPI.h` 时这些值
//! 随之变化，不要手写。

#![allow(
    non_camel_case_types,
    non_snake_case,
    non_upper_case_globals,
    missing_docs,
    unreachable_pub,
    clippy::all,
    clippy::pedantic,
    clippy::undocumented_unsafe_blocks,
    clippy::missing_safety_doc,
    clippy::multiple_unsafe_ops_per_block
)]
// bindgen 为位域访问器生成同型 transmute；生成代码不在本仓库的修改范围内。
#![allow(unnecessary_transmutes)]

pub use libloading;

#[allow(unsafe_op_in_unsafe_fn)]
mod types {
    include!(concat!(env!("OUT_DIR"), "/types.rs"));
}
pub use types::*;

mod cuda {
    use super::*;
    include!(concat!(env!("OUT_DIR"), "/cuda.rs"));
}

mod cuvid {
    use super::*;
    include!(concat!(env!("OUT_DIR"), "/cuvid.rs"));
}

mod nvencode {
    use super::*;
    include!(concat!(env!("OUT_DIR"), "/nvencode.rs"));
}

pub use cuda::CudaLibrary;
pub use cuvid::CuvidLibrary;
pub use nvencode::NvEncodeLibrary;

// GUID 在头文件里是 `static const`，bindgen 把它们生成为 extern static——而驱动并不
// 导出这些符号，链接会失败。这里按头文件的字面值重建为真正的常量（与
// nvEncodeAPI.h 逐字对应，升级头文件时要同步核对）。

/// HEVC 编码 GUID。
pub const NV_ENC_CODEC_HEVC_GUID: GUID = GUID {
    Data1: 0x790c_dc88,
    Data2: 0x4522,
    Data3: 0x4d7b,
    Data4: [0x94, 0x25, 0xbd, 0xa9, 0x97, 0x5f, 0x76, 0x03],
};
/// HEVC Main profile GUID。
pub const NV_ENC_HEVC_PROFILE_MAIN_GUID: GUID = GUID {
    Data1: 0xb514_c39a,
    Data2: 0xb55b,
    Data3: 0x40fa,
    Data4: [0x87, 0x8f, 0xf1, 0x25, 0x3b, 0x4d, 0xfd, 0xec],
};
/// HEVC Main10 profile GUID。
pub const NV_ENC_HEVC_PROFILE_MAIN10_GUID: GUID = GUID {
    Data1: 0xfa4d_2b6c,
    Data2: 0x3a5b,
    Data3: 0x411a,
    Data4: [0x80, 0x18, 0x0a, 0x3f, 0x5e, 0x3c, 0x9b, 0xe5],
};
/// 预设 P1（最快）。
pub const NV_ENC_PRESET_P1_GUID: GUID = GUID {
    Data1: 0xfc0a_8d3e,
    Data2: 0x45f8,
    Data3: 0x4cf8,
    Data4: [0x80, 0xc7, 0x29, 0x88, 0x71, 0x59, 0x0e, 0xbf],
};
/// 预设 P4（速度/质量均衡）。
pub const NV_ENC_PRESET_P4_GUID: GUID = GUID {
    Data1: 0x90a7_b826,
    Data2: 0xdf06,
    Data3: 0x4862,
    Data4: [0xb9, 0xd2, 0xcd, 0x6d, 0x73, 0xa0, 0x86, 0x81],
};
/// 预设 P7（最慢、质量最高）。
pub const NV_ENC_PRESET_P7_GUID: GUID = GUID {
    Data1: 0x8484_8c12,
    Data2: 0x6f71,
    Data3: 0x4c13,
    Data4: [0x93, 0x1b, 0x53, 0xe2, 0x83, 0xf5, 0x79, 0x74],
};

/// `NV_ENCODE_API_FUNCTION_LIST` 的结构体版本号。
pub const NV_ENCODE_API_FUNCTION_LIST_VER: u32 = types::PANO_NV_ENCODE_API_FUNCTION_LIST_VER;
/// `NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS` 的结构体版本号。
pub const NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER: u32 =
    types::PANO_NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER;
/// `NV_ENC_INITIALIZE_PARAMS` 的结构体版本号。
pub const NV_ENC_INITIALIZE_PARAMS_VER: u32 = types::PANO_NV_ENC_INITIALIZE_PARAMS_VER;
/// `NV_ENC_CONFIG` 的结构体版本号。
pub const NV_ENC_CONFIG_VER: u32 = types::PANO_NV_ENC_CONFIG_VER;
/// `NV_ENC_RC_PARAMS` 的结构体版本号。
pub const NV_ENC_RC_PARAMS_VER: u32 = types::PANO_NV_ENC_RC_PARAMS_VER;
/// `NV_ENC_PRESET_CONFIG` 的结构体版本号。
pub const NV_ENC_PRESET_CONFIG_VER: u32 = types::PANO_NV_ENC_PRESET_CONFIG_VER;
/// `NV_ENC_CREATE_INPUT_BUFFER` 的结构体版本号。
pub const NV_ENC_CREATE_INPUT_BUFFER_VER: u32 = types::PANO_NV_ENC_CREATE_INPUT_BUFFER_VER;
/// `NV_ENC_LOCK_INPUT_BUFFER` 的结构体版本号。
pub const NV_ENC_LOCK_INPUT_BUFFER_VER: u32 = types::PANO_NV_ENC_LOCK_INPUT_BUFFER_VER;
/// `NV_ENC_CREATE_BITSTREAM_BUFFER` 的结构体版本号。
pub const NV_ENC_CREATE_BITSTREAM_BUFFER_VER: u32 = types::PANO_NV_ENC_CREATE_BITSTREAM_BUFFER_VER;
/// `NV_ENC_PIC_PARAMS` 的结构体版本号。
pub const NV_ENC_PIC_PARAMS_VER: u32 = types::PANO_NV_ENC_PIC_PARAMS_VER;
/// `NV_ENC_LOCK_BITSTREAM` 的结构体版本号。
pub const NV_ENC_LOCK_BITSTREAM_VER: u32 = types::PANO_NV_ENC_LOCK_BITSTREAM_VER;
/// `NV_ENC_REGISTER_RESOURCE` 的结构体版本号。
pub const NV_ENC_REGISTER_RESOURCE_VER: u32 = types::PANO_NV_ENC_REGISTER_RESOURCE_VER;
/// `NV_ENC_MAP_INPUT_RESOURCE` 的结构体版本号。
pub const NV_ENC_MAP_INPUT_RESOURCE_VER: u32 = types::PANO_NV_ENC_MAP_INPUT_RESOURCE_VER;
/// `NV_ENC_SEQUENCE_PARAM_PAYLOAD` 的结构体版本号。
pub const NV_ENC_SEQUENCE_PARAM_PAYLOAD_VER: u32 = types::PANO_NV_ENC_SEQUENCE_PARAM_PAYLOAD_VER;
/// `NV_ENC_CAPS_PARAM` 的结构体版本号。
pub const NV_ENC_CAPS_PARAM_VER: u32 = types::PANO_NV_ENC_CAPS_PARAM_VER;

/// `libcuda` 的候选名。先试带版本号的 SONAME，再试开发包的软链：只装了驱动的系统上
/// 没有不带版本的那条链接，所以顺序不能反。
pub const CUDA_LIBRARY_NAMES: [&str; 2] = ["libcuda.so.1", "libcuda.so"];

/// `libnvcuvid` 的候选名，顺序理由同 [`CUDA_LIBRARY_NAMES`]。
pub const CUVID_LIBRARY_NAMES: [&str; 2] = ["libnvcuvid.so.1", "libnvcuvid.so"];

/// `libnvidia-encode` 的候选名，顺序理由同 [`CUDA_LIBRARY_NAMES`]。
pub const NVENC_LIBRARY_NAMES: [&str; 2] = ["libnvidia-encode.so.1", "libnvidia-encode.so"];
