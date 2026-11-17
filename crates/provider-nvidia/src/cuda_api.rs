// SPDX-License-Identifier: LicenseRef-Proprietary

//! CUDA / NVDEC / NVENC 的运行时入口表。
//!
//! 全部入口都在运行时解析（`pano-sys-nvidia` 的 libloading 加载器），provider 因此不会
//! 把"这台机器没有 NVIDIA 驱动"变成链接失败。三个库分别打开：
//!
//! - `libcuda.so.1`：驱动 API。缺它一切免谈。
//! - `libnvcuvid.so.1`：NVDEC。没有它只影响解码。
//! - `libnvidia-encode.so.1`：NVENC。没有它只影响编码。
//!
//! CUDA 是必需的；两个编解码库各自可缺——一台只装了计算驱动的机器上"能跑 CUDA 但没有
//! NVDEC"是真实存在的状态，把它与"没有 CUDA"混成一个 bool 会让诊断说不出缺的是哪一块。

use std::sync::Arc;

use pano_core::{Error, ErrorCode, Result, domain};
use pano_sys_nvidia as sys;

fn unsupported(message: impl Into<String>) -> Error {
    Error::new(domain::PLATFORM, ErrorCode::Unsupported, message)
}

#[cfg(unix)]
fn open_first(names: &[&str]) -> Option<sys::libloading::os::unix::Library> {
    use sys::libloading::os::unix::{Library, RTLD_LOCAL, RTLD_NOW};
    for name in names {
        // SAFETY: 打开 NVIDIA 用户态驱动库会运行它的初始化代码，与 C++ 的 dlopen 相同；
        // 这些库由驱动安装器提供，进程信任它们。RTLD_LOCAL 避免符号污染全局命名空间。
        if let Ok(library) = unsafe { Library::open(Some(name), RTLD_NOW | RTLD_LOCAL) } {
            return Some(library);
        }
    }
    None
}

/// NVENC 的入口表。除 `NvEncodeAPICreateInstance` 外的入口都在驱动填出的函数表里；
/// 这里只保存 provider 用到的那些，并核对它们非空。
pub struct NvEncApi {
    /// 函数表本体。表里的指针指向 `libnvidia-encode` 的代码，`_library` 保证它活着。
    pub functions: sys::NV_ENCODE_API_FUNCTION_LIST,
    _library: sys::libloading::Library,
}

impl NvEncApi {
    /// 必需的入口。任何一项为空都表示这个驱动版本太老，整体拒绝而不是编到一半崩。
    const REQUIRED: &[&str] = &[
        "nvEncOpenEncodeSessionEx",
        "nvEncGetEncodeCaps",
        "nvEncGetEncodePresetConfigEx",
        "nvEncInitializeEncoder",
        "nvEncCreateInputBuffer",
        "nvEncDestroyInputBuffer",
        "nvEncCreateBitstreamBuffer",
        "nvEncDestroyBitstreamBuffer",
        "nvEncEncodePicture",
        "nvEncLockBitstream",
        "nvEncUnlockBitstream",
        "nvEncLockInputBuffer",
        "nvEncUnlockInputBuffer",
        "nvEncGetSequenceParams",
        "nvEncDestroyEncoder",
        "nvEncGetLastErrorString",
    ];

    fn validate(functions: &sys::NV_ENCODE_API_FUNCTION_LIST) -> Result<()> {
        let pointers = [
            functions.nvEncOpenEncodeSessionEx.is_some(),
            functions.nvEncGetEncodeCaps.is_some(),
            functions.nvEncGetEncodePresetConfigEx.is_some(),
            functions.nvEncInitializeEncoder.is_some(),
            functions.nvEncCreateInputBuffer.is_some(),
            functions.nvEncDestroyInputBuffer.is_some(),
            functions.nvEncCreateBitstreamBuffer.is_some(),
            functions.nvEncDestroyBitstreamBuffer.is_some(),
            functions.nvEncEncodePicture.is_some(),
            functions.nvEncLockBitstream.is_some(),
            functions.nvEncUnlockBitstream.is_some(),
            functions.nvEncLockInputBuffer.is_some(),
            functions.nvEncUnlockInputBuffer.is_some(),
            functions.nvEncGetSequenceParams.is_some(),
            functions.nvEncDestroyEncoder.is_some(),
            functions.nvEncGetLastErrorString.is_some(),
        ];
        for (present, name) in pointers.iter().zip(Self::REQUIRED) {
            if !present {
                return Err(unsupported(format!("NVENC 驱动缺少入口 {name}")));
            }
        }
        Ok(())
    }

    #[cfg(unix)]
    fn load() -> Result<Self> {
        let library = open_first(&sys::NVENC_LIBRARY_NAMES)
            .ok_or_else(|| unsupported("打不开 libnvidia-encode.so.1"))?;
        // SAFETY: 库刚打开且在本结构体存活期间不会卸载；入口签名与头文件一致。
        let loader = unsafe { sys::NvEncodeLibrary::from_library(library) }
            .map_err(|error| unsupported(format!("libnvidia-encode 缺少入口：{error}")))?;
        let mut functions = sys::NV_ENCODE_API_FUNCTION_LIST {
            version: sys::NV_ENCODE_API_FUNCTION_LIST_VER,
            ..Default::default()
        };
        // SAFETY: functions 按头文件声明的 version 初始化，指针指向足够大的本地结构。
        let status = unsafe { loader.NvEncodeAPICreateInstance(&raw mut functions) };
        if status != sys::NV_ENC_SUCCESS {
            return Err(unsupported(format!(
                "NvEncodeAPICreateInstance 失败（{status}）：驱动可能比头文件的 API 版本旧"
            )));
        }
        Self::validate(&functions)?;
        // 库句柄单独持有：函数表里的指针指向它的代码，句柄活着它们才有效。
        let library = open_first(&sys::NVENC_LIBRARY_NAMES)
            .ok_or_else(|| unsupported("libnvidia-encode 在加载途中消失"))?;
        Ok(Self {
            functions,
            _library: library.into(),
        })
    }

    #[cfg(not(unix))]
    fn load() -> Result<Self> {
        Err(unsupported("这个平台没有 dlopen，NVENC 不可用"))
    }
}

// SAFETY: 函数表里的指针指向 libnvidia-encode 的代码，库句柄由本结构体持有且活到
// 最后一份 Arc 释放；入口本身无共享可变状态，驱动内部自行同步。
unsafe impl Send for NvEncApi {}
// SAFETY: 同上；&NvEncApi 只暴露不可变的函数表。
unsafe impl Sync for NvEncApi {}

/// 三个库的入口表。CUDA 必有；NVDEC / NVENC 各自可缺。
pub struct NvidiaApi {
    /// CUDA 驱动入口。
    pub cuda: sys::CudaLibrary,
    /// NVDEC 入口。缺失表示这台机器不能硬件解码。
    pub cuvid: Option<sys::CuvidLibrary>,
    /// NVENC 入口。缺失表示这台机器不能硬件编码。
    pub nvenc: Option<Arc<NvEncApi>>,
    /// NVENC 加载失败的原因（诊断用）。
    pub nvenc_error: Option<String>,
    /// NVDEC 加载失败的原因（诊断用）。
    pub cuvid_error: Option<String>,
}

// SAFETY: 三个加载器各自持有库句柄（libloading 的 Library 本身 Send+Sync），入口表
// 初始化后只读；驱动入口的线程安全性由 CUDA/NVDEC/NVENC 驱动保证。
unsafe impl Send for NvidiaApi {}
// SAFETY: 同上。
unsafe impl Sync for NvidiaApi {}

impl core::fmt::Debug for NvidiaApi {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("NvidiaApi")
            .field("cuvid", &self.cuvid.is_some())
            .field("nvenc", &self.nvenc.is_some())
            .finish_non_exhaustive()
    }
}

impl NvidiaApi {
    /// 打开三个库。CUDA 打不开时整体失败；两个编解码库各自如实记录缺失原因。
    ///
    /// # Errors
    ///
    /// 平台没有 `dlopen`、`libcuda` 打不开或缺少必需入口时返回
    /// [`ErrorCode::Unsupported`]。
    #[cfg(unix)]
    pub fn load() -> Result<Self> {
        let cuda_library = open_first(&sys::CUDA_LIBRARY_NAMES)
            .ok_or_else(|| unsupported("打不开 libcuda.so.1：没有 NVIDIA 驱动"))?;
        // SAFETY: 库刚打开且由本结构体持有；入口签名与头文件一致。
        let cuda = unsafe { sys::CudaLibrary::from_library(cuda_library) }
            .map_err(|error| unsupported(format!("libcuda 缺少入口：{error}")))?;

        let (cuvid, cuvid_error) = match open_first(&sys::CUVID_LIBRARY_NAMES) {
            // SAFETY: 同上。
            Some(library) => match unsafe { sys::CuvidLibrary::from_library(library) } {
                Ok(loader) => (Some(loader), None),
                Err(error) => (None, Some(format!("libnvcuvid 缺少入口：{error}"))),
            },
            None => (None, Some("打不开 libnvcuvid.so.1".to_owned())),
        };
        let (nvenc, nvenc_error) = match NvEncApi::load() {
            Ok(api) => (Some(Arc::new(api)), None),
            Err(error) => (None, Some(error.message().to_owned())),
        };
        Ok(Self {
            cuda,
            cuvid,
            nvenc,
            nvenc_error,
            cuvid_error,
        })
    }

    /// 这个平台没有 `dlopen`，NVIDIA provider 不可用。
    ///
    /// # Errors
    ///
    /// 恒返回 [`ErrorCode::Unsupported`]。
    #[cfg(not(unix))]
    pub fn load() -> Result<Self> {
        Err(unsupported("这个平台没有 dlopen，NVIDIA provider 不可用"))
    }
}

/// 把 `CUresult` 翻译成带驱动错误名的 [`Error`]。成功返回 `Ok(())`。
///
/// # Errors
///
/// `status` 非 `CUDA_SUCCESS` 时返回 [`ErrorCode::IoError`]，附驱动给出的错误名。
pub fn check_cuda(api: &sys::CudaLibrary, status: sys::CUresult, what: &str) -> Result<()> {
    if status == sys::CUDA_SUCCESS {
        return Ok(());
    }
    let mut name: *const core::ffi::c_char = core::ptr::null();
    // SAFETY: name 是本地变量，驱动只写入一个指向静态字符串的指针。
    let named = unsafe { api.cuGetErrorName(status, &raw mut name) } == sys::CUDA_SUCCESS
        && !name.is_null();
    let detail = if named {
        // SAFETY: 驱动保证该指针指向以 NUL 结尾的静态字符串。
        unsafe { core::ffi::CStr::from_ptr(name) }.to_string_lossy()
    } else {
        std::borrow::Cow::Owned(format!("CUresult {status}"))
    };
    Err(Error::new(
        domain::PLATFORM,
        ErrorCode::IoError,
        format!("{what} 失败：{detail}"),
    ))
}

/// 把 `NVENCSTATUS` 翻译成 [`Error`]。成功返回 `Ok(())`。
///
/// # Errors
///
/// `status` 非 `NV_ENC_SUCCESS` 时返回 [`ErrorCode::IoError`]，附驱动的最后错误文本。
///
/// # Safety
///
/// `encoder` 必须是 `api` 对应驱动打开的会话句柄或空指针；驱动会解引用它取最后错误。
pub unsafe fn check_nvenc(
    api: &NvEncApi,
    encoder: *mut core::ffi::c_void,
    status: sys::NVENCSTATUS,
    what: &str,
) -> Result<()> {
    if status == sys::NV_ENC_SUCCESS {
        return Ok(());
    }
    let mut detail = format!("NVENCSTATUS {status}");
    if let Some(get_last) = api.functions.nvEncGetLastErrorString {
        if !encoder.is_null() {
            // SAFETY: encoder 是打开的会话句柄；驱动返回指向内部静态缓冲的字符串。
            let text = unsafe { get_last(encoder) };
            if !text.is_null() {
                // SAFETY: 驱动保证该指针指向以 NUL 结尾的字符串。
                let text = unsafe { core::ffi::CStr::from_ptr(text) }.to_string_lossy();
                if !text.is_empty() {
                    detail = format!("{detail}（{text}）");
                }
            }
        }
    }
    Err(Error::new(
        domain::PLATFORM,
        ErrorCode::IoError,
        format!("{what} 失败：{detail}"),
    ))
}
