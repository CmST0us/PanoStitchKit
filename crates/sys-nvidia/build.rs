// SPDX-License-Identifier: LicenseRef-Proprietary

//! 用 bindgen 从随仓库提供的 NVIDIA 头文件生成 CUDA / NVDEC / NVENC 绑定。
//!
//! 生成四份：
//!
//! - `types.rs`：类型、结构体、枚举常量与 GUID / 版本号常量。不含任何函数。
//! - `cuda.rs`：`libcuda.so.1` 的 libloading 加载器。
//! - `cuvid.rs`：`libnvcuvid.so.1` 的加载器（NVDEC）。
//! - `nvencode.rs`：`libnvidia-encode.so.1` 的加载器。NVENC 只有一个导出符号
//!   `NvEncodeAPICreateInstance`，其余入口都在它填出的函数表里。
//!
//! 加载器都设 `dynamic_link_require_all(true)`：缺任何一个入口都整体失败——半张入口表
//! 比没有入口表更危险。库只在运行时打开，从不参与链接，所以所有平台都能编译。

use std::env;
use std::path::{Path, PathBuf};

/// CUDA Driver 入口。头文件把函数声明写成 `typedef CUresult tcuInit(...)`（函数类型，
/// 不是函数声明），bindgen 不把它们当函数；[`ensure_prototypes`] 先补一份真正的原型。
/// 声明名带 `t` 前缀，真实导出符号不带，[`dynamic_library`] 生成后统一改回真实符号。
const CUDA_FUNCTIONS: &[&str] = &[
    "tcuInit",
    "tcuDriverGetVersion",
    "tcuDeviceGetCount",
    "tcuDeviceGet",
    "tcuDeviceGetName",
    "tcuDeviceGetAttribute",
    "tcuDevicePrimaryCtxRetain",
    "tcuDevicePrimaryCtxRelease",
    "tcuDevicePrimaryCtxSetFlags",
    "tcuCtxGetCurrent",
    "tcuCtxPushCurrent_v2",
    "tcuCtxPopCurrent_v2",
    "tcuCtxSynchronize",
    "tcuCtxSetLimit",
    "tcuCtxGetLimit",
    "tcuMemAlloc_v2",
    "tcuMemFree_v2",
    "tcuMemcpyHtoD_v2",
    "tcuMemcpyDtoH_v2",
    "tcuMemcpy2D_v2",
    "tcuMemcpy2DAsync_v2",
    "tcuGraphicsGLRegisterBuffer",
    "tcuGraphicsGLRegisterImage",
    "tcuSurfObjectCreate",
    "tcuSurfObjectDestroy",
    "tcuGraphicsSubResourceGetMappedArray",
    "tcuGraphicsMapResources",
    "tcuGraphicsUnmapResources",
    "tcuGraphicsResourceGetMappedPointer_v2",
    "tcuGraphicsUnregisterResource",
    "tcuMemcpyDtoD_v2",
    "tcuMemcpyDtoDAsync_v2",

    "tcuStreamCreate",
    "tcuStreamDestroy_v2",
    "tcuStreamSynchronize",
    "tcuStreamWaitEvent",
    "tcuEventCreate",
    "tcuEventDestroy_v2",
    "tcuEventRecord",
    "tcuEventQuery",
    "tcuEventSynchronize",
    "tcuModuleLoadData",
    "tcuModuleUnload",
    "tcuModuleGetFunction",
    "tcuLaunchKernel",
    "tcuMemsetD32Async",
    "tcuGraphInstantiateWithFlags",
    "tcuGraphLaunch",
    "tcuGraphExecDestroy",
    "tcuGraphDestroy",
    "tcuStreamBeginCapture_v2",
    "tcuStreamEndCapture",
    "tcuGetErrorName",
    "tcuGetErrorString",
];

/// NVDEC 入口（`libnvcuvid`）。64 位映射用带 `64` 后缀的真实导出符号；头文件里
/// `tcuvidMapVideoFrame` 是映射到它的宏，bindgen 不展开宏。
const CUVID_FUNCTIONS: &[&str] = &[
    "tcuvidGetDecoderCaps",
    "tcuvidCreateDecoder",
    "tcuvidDestroyDecoder",
    "tcuvidDecodePicture",
    "tcuvidMapVideoFrame64",
    "tcuvidUnmapVideoFrame64",
    "tcuvidCtxLockCreate",
    "tcuvidCtxLockDestroy",
    "tcuvidCreateVideoParser",
    "tcuvidParseVideoData",
    "tcuvidDestroyVideoParser",
];

/// NVENC 的唯一导出符号。其余入口经 `NV_ENCODE_API_FUNCTION_LIST` 取得。
const NVENCODE_FUNCTIONS: &[&str] = &["NvEncodeAPICreateInstance"];

/// provider 用到的类型。允许一个类型时 bindgen 会递归带上它引用的类型。
const TYPES: &[&str] = &[
    "GLuint",
    "GLenum",
    // CUDA Driver。
    "CUresult",
    "CUdevice",
    "CUdeviceptr",
    "CUcontext",
    "CUlimit",
    "CUstream",
    "CUevent",
    "CUdevice_attribute",
    "CUgraphicsResource",
    "CUgraphicsRegisterFlags",
    "CUDA_RESOURCE_DESC",
    "CUsurfObject",
    "CUmodule",
    "CUfunction",
    "CUgraph",
    "CUgraphExec",
    "CUstreamCaptureMode",
    "CUDA_MEMCPY2D",
    "CUmemorytype",
    // NVDEC。
    "CUvideodecoder",
    "CUvideoparser",
    "CUvideoctxlock",
    "CUvideotimestamp",
    "CUVIDDECODECAPS",
    "CUVIDDECODECREATEINFO",
    "CUVIDPICPARAMS",
    "CUVIDPROCPARAMS",
    "CUVIDSOURCEDATAPACKET",
    "CUVIDPARSERDISPINFO",
    "CUVIDPARSERPARAMS",
    "CUVIDEOFORMAT",
    "cudaVideoCodec",
    "cudaVideoChromaFormat",
    "cudaVideoSurfaceFormat",
    "cudaVideoDeinterlaceMode",
    "cudaVideoCreateFlags",
    "CUvideopacketflags",
    // NVENC。
    "GUID",
    "NVENCSTATUS",
    "NV_ENCODE_API_FUNCTION_LIST",
    "NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS",
    "NV_ENC_DEVICE_TYPE",
    "NV_ENC_INITIALIZE_PARAMS",
    "NV_ENC_CONFIG",
    "NV_ENC_CONFIG_HEVC",
    "NV_ENC_RC_PARAMS",
    "NV_ENC_PRESET_CONFIG",
    "NV_ENC_CREATE_INPUT_BUFFER",
    "NV_ENC_LOCK_INPUT_BUFFER",
    "NV_ENC_CREATE_BITSTREAM_BUFFER",
    "NV_ENC_PIC_PARAMS",
    "NV_ENC_LOCK_BITSTREAM",
    "NV_ENC_REGISTER_RESOURCE",
    "NV_ENC_MAP_INPUT_RESOURCE",
    "NV_ENC_SEQUENCE_PARAM_PAYLOAD",
    "NV_ENC_CAPS_PARAM",
    "NV_ENC_CAPS",
    "NV_ENC_BUFFER_FORMAT",
    "NV_ENC_INPUT_RESOURCE_TYPE",
    "NV_ENC_PIC_FLAGS",
    "NV_ENC_PIC_STRUCT",
    "NV_ENC_TUNING_INFO",
    "NV_ENC_PARAMS_RC_MODE",
    "NV_ENC_PARAMS_FRAME_FIELD_MODE",
    "NV_ENC_MULTI_PASS",
    "NV_ENC_LEVEL",
    "NV_ENC_TIER",
];

/// provider 用到的常量与 GUID。GUID 是头文件里的 `static const` 变量，随 allowlist
/// 生成为字节布局正确的常量。
const VARS: &[&str] = &[
    // CUDA。
    "CUDA_SUCCESS",
    "CUDA_ERROR_NOT_READY",
    "CU_EVENT_DISABLE_TIMING",
    "CU_EVENT_BLOCKING_SYNC",
    "CU_CTX_SCHED_BLOCKING_SYNC",
    "CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR",
    "CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR",
    "CU_MEMORYTYPE_HOST",
    "CU_MEMORYTYPE_DEVICE",
    "CU_RESOURCE_TYPE_ARRAY",
    "CU_GRAPHICS_REGISTER_FLAGS_SURFACE_LDST",
    "CU_STREAM_DEFAULT",
    "CU_STREAM_NON_BLOCKING",
    "CU_STREAM_CAPTURE_MODE_THREAD_LOCAL",
    // NVDEC。
    "cudaVideoCodec_HEVC",
    "cudaVideoChromaFormat_420",
    "cudaVideoSurfaceFormat_NV12",
    "cudaVideoSurfaceFormat_P016",
    "cudaVideoDeinterlaceMode_Weave",
    "cudaVideoCreate_PreferCUVID",
    "CUVID_PKT_ENDOFSTREAM",
    "CUVID_PKT_TIMESTAMP",
    // NVENC 版本号（经 wrapper.h 的枚举求值）。
    "NVENCAPI_VERSION",
    "PANO_NV_ENCODE_API_FUNCTION_LIST_VER",
    "PANO_NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER",
    "PANO_NV_ENC_INITIALIZE_PARAMS_VER",
    "PANO_NV_ENC_CONFIG_VER",
    "PANO_NV_ENC_RC_PARAMS_VER",
    "PANO_NV_ENC_PRESET_CONFIG_VER",
    "PANO_NV_ENC_CREATE_INPUT_BUFFER_VER",
    "PANO_NV_ENC_LOCK_INPUT_BUFFER_VER",
    "PANO_NV_ENC_CREATE_BITSTREAM_BUFFER_VER",
    "PANO_NV_ENC_PIC_PARAMS_VER",
    "PANO_NV_ENC_LOCK_BITSTREAM_VER",
    "PANO_NV_ENC_REGISTER_RESOURCE_VER",
    "PANO_NV_ENC_MAP_INPUT_RESOURCE_VER",
    "PANO_NV_ENC_SEQUENCE_PARAM_PAYLOAD_VER",
    "PANO_NV_ENC_CAPS_PARAM_VER",
    // NVENC 枚举常量。
    "NV_ENC_SUCCESS",
    "NV_ENC_ERR_NEED_MORE_INPUT",
    "NV_ENC_DEVICE_TYPE_CUDA",
    "NV_ENC_BUFFER_FORMAT_NV12",
    "NV_ENC_BUFFER_FORMAT_YUV420_10BIT",
    "NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR",
    "NV_ENC_PIC_FLAG_FORCEIDR",
    "NV_ENC_PIC_FLAG_EOS",
    "NV_ENC_PIC_STRUCT_FRAME",
    "NV_ENC_TUNING_INFO_HIGH_QUALITY",
    "NV_ENC_PARAMS_RC_CBR",
    "NV_ENC_PARAMS_FRAME_FIELD_MODE_FRAME",
    "NV_ENC_MULTI_PASS_DISABLED",
    "NV_ENC_CAPS_WIDTH_MAX",
    "NV_ENC_CAPS_HEIGHT_MAX",
    "NV_ENC_CAPS_SUPPORT_10BIT_ENCODE",
    "NVENC_INFINITE_GOPLENGTH",
    // NVENC GUID 是头文件里的 static const，bindgen 会生成为驱动不导出的 extern
    // static；它们在 lib.rs 里按头文件字面值重建为常量，这里不生成。
];

fn nvidia_include() -> Option<PathBuf> {
    let manifest = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR")?);
    let manifest = std::fs::canonicalize(&manifest).unwrap_or(manifest);
    let root_path = manifest.join("../../third_party/nvidia/include");
    if root_path.is_dir() {
        return Some(root_path);
    }
    let sub_path = manifest.join("../../../third_party/nvidia/include");
    sub_path.is_dir().then_some(sub_path)
}

/// crate 根目录（wrapper.h 所在处）。
fn manifest_dir() -> PathBuf {
    env::var_os("CARGO_MANIFEST_DIR").map_or_else(|| PathBuf::from("."), PathBuf::from)
}

fn base_builder(include: &Path) -> bindgen::Builder {
    bindgen::Builder::default()
        .header("wrapper.h")
        .clang_arg(format!("-I{}", include.display()))
        .layout_tests(false)
        .generate_comments(false)
        .default_enum_style(bindgen::EnumVariation::Consts)
        .prepend_enum_name(false)
        // 位域访问器是 bindgen 生成的 unsafe fn，内部按 C 语义直接解引用；与
        // sys-gles 一致在生成侧放宽 edition 2024 的 unsafe_op_in_unsafe_fn。
        .wrap_unsafe_ops(true)
        // NVIDIA 的结构体几乎全部要求"保留字段清零"，Default 派生让调用方
        // `..Default::default()` 就能满足这个前置条件。
        .derive_default(true)
}

/// dynlink 头文件的函数都是 `typedef ... tXxx(args);` 形式（供 dlsym 用的函数类型），
/// bindgen 只把真正的函数声明当入口。这里为每个入口补一行 `extern tXxx Xxx;` 原型，
/// 写进 `OUT_DIR` 的 shim 头，不改动随仓库提供的上游头文件。
fn ensure_prototypes(out: &Path, functions: &[&str]) -> Option<PathBuf> {
    let mut text = String::from("#include \"wrapper.h\"\n");
    // The bundled FFmpeg dynlink header declares the setter only.
    if functions.contains(&"tcuCtxGetLimit") {
        text.push_str("typedef CUresult CUDAAPI tcuCtxGetLimit(size_t *, CUlimit);\n");
    }
    for function in functions {
        // NVENC 的入口是真正的函数声明，不需要补原型。
        if let Some(symbol) = function.strip_prefix('t') {
            text.push_str("extern ");
            text.push_str(function);
            text.push(' ');
            text.push_str(symbol);
            text.push_str(";\n");
        }
    }
    let path = out.join("prototypes.h");
    std::fs::write(&path, text).ok()?;
    Some(path)
}

fn generate(builder: bindgen::Builder, out: &Path, name: &str) -> bool {
    let Ok(bindings) = builder.generate() else {
        println!("cargo:warning=bindgen 无法生成 {name}");
        return false;
    };
    if bindings.write_to_file(out.join(name)).is_err() {
        println!("cargo:warning=无法写出 {name}");
        return false;
    }
    true
}

fn dynamic_library(
    include: &Path,
    out: &Path,
    functions: &[&str],
    struct_name: &str,
    file: &str,
) -> bool {
    let Some(prototypes) = ensure_prototypes(out, functions) else {
        println!("cargo:warning=无法写出 {file} 的原型头");
        return false;
    };
    let mut builder = base_builder(include)
        .header(prototypes.display().to_string())
        // shim 头在 OUT_DIR，wrapper.h 在 crate 根目录。
        .clang_arg(format!("-I{}", manifest_dir().display()))
        .allowlist_recursively(false)
        .dynamic_library_name(struct_name)
        .dynamic_link_require_all(true);
    for function in functions {
        // 补出的原型名不带 t 前缀；真函数声明（NvEncodeAPICreateInstance）保持原名。
        builder = builder.allowlist_function(function.strip_prefix('t').unwrap_or(function));
    }
    let Ok(bindings) = builder.generate() else {
        println!("cargo:warning=bindgen 无法生成 {file}");
        return false;
    };
    // 把 typedef 风格的声明名改回真实导出符号：方法名、字段名与 dlsym 字符串一起改，
    // 加载器语义不变。
    let mut text = bindings.to_string();
    for function in functions {
        if let Some(symbol) = function.strip_prefix('t') {
            text = text.replace(function, symbol);
        }
    }
    if std::fs::write(out.join(file), text).is_err() {
        println!("cargo:warning=无法写出 {file}");
        return false;
    }
    true
}

fn main() {
    println!("cargo:rerun-if-changed=wrapper.h");
    let Some(include) = nvidia_include() else {
        println!("cargo:warning=找不到 third_party/nvidia/include");
        std::process::exit(1);
    };
    println!("cargo:rerun-if-changed={}", include.display());
    let Some(out) = env::var_os("OUT_DIR").map(PathBuf::from) else {
        std::process::exit(1);
    };

    let mut types = base_builder(&include);
    for ty in TYPES {
        types = types.allowlist_type(ty);
    }
    for var in VARS {
        types = types.allowlist_var(var);
    }
    let mut generated = generate(types, &out, "types.rs");
    generated &= dynamic_library(&include, &out, CUDA_FUNCTIONS, "CudaLibrary", "cuda.rs");
    generated &= dynamic_library(&include, &out, CUVID_FUNCTIONS, "CuvidLibrary", "cuvid.rs");
    generated &= dynamic_library(
        &include,
        &out,
        NVENCODE_FUNCTIONS,
        "NvEncodeLibrary",
        "nvencode.rs",
    );
    if !generated {
        std::process::exit(1);
    }
}
