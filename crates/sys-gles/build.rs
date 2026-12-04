// SPDX-License-Identifier: LicenseRef-Proprietary

//! 用 bindgen 从随仓库提供的 Khronos 头文件生成 EGL / GLES 绑定。
//!
//! 生成四份：
//!
//! - `types.rs`：类型、扩展入口的函数指针类型（`PFN...PROC`）与常量。不含任何函数。
//! - `egl.rs`、`gles.rs`：`libEGL` 与 `libGLESv2` 各一个 libloading 加载器结构体。两个库
//!   分别打开（与 C++ 一致），所以必须是两个结构体；`allowlist_recursively(false)` 让
//!   它们只引用 `types.rs` 里的类型而不重复生成。
//! - `gbm.rs`：`libgbm` 的加载器（专有 Mali 驱动的无头入口）。
//!
//! 加载器都设 `dynamic_link_require_all(true)`：C++ 的 `GlApi::load()` 缺任何一个入口都
//! 整体失败——半张入口表比没有入口表更危险。
//!
//! 头文件随仓库提供，所以所有平台都能生成；库只在运行时打开，从不参与链接。

use std::env;
use std::path::{Path, PathBuf};

use bindgen::callbacks::{IntKind, ParseCallbacks};

/// EGL 入口，与 C++ `GlApi` 的 EGL 部分一一对应，另加 `eglGetProcAddress`（C++ 在
/// `procAddress()` 里按需 dlsym 它）。
const EGL_FUNCTIONS: &[&str] = &[
    "eglGetError",
    "eglGetDisplay",
    "eglInitialize",
    "eglTerminate",
    "eglBindAPI",
    "eglChooseConfig",
    "eglCreateContext",
    "eglDestroyContext",
    "eglMakeCurrent",
    "eglQueryString",
    "eglGetProcAddress",
];

/// GLES 入口，与 C++ `GlApi::load()` 解析的列表逐项一致。
const GLES_FUNCTIONS: &[&str] = &[
    "glGetString",
    "glGetIntegerv",
    "glGetError",
    "glGenTextures",
    "glDeleteTextures",
    "glBindTexture",
    "glTexStorage2D",
    "glTexSubImage2D",
    "glTexParameteri",
    "glPixelStorei",
    "glGenFramebuffers",
    "glDeleteFramebuffers",
    "glBindFramebuffer",
    "glFramebufferTexture2D",
    "glCheckFramebufferStatus",
    "glReadPixels",
    "glReadBuffer",
    "glDrawBuffers",
    "glViewport",
    "glCreateShader",
    "glShaderSource",
    "glCompileShader",
    "glGetShaderiv",
    "glGetShaderInfoLog",
    "glDeleteShader",
    "glCreateProgram",
    "glAttachShader",
    "glLinkProgram",
    "glGetProgramiv",
    "glGetProgramInfoLog",
    "glDeleteProgram",
    "glUseProgram",
    "glGetUniformLocation",
    "glUniform1i",
    "glUniform1ui",
    "glUniform2i",
    "glUniform2ui",
    "glUniform1f",
    "glUniform2f",
    "glUniform3f",
    "glUniform4f",
    "glGenBuffers",
    "glDeleteBuffers",
    "glBindBuffer",
    "glBindBufferBase",
    "glBufferData",
    "glMapBufferRange",
    "glUnmapBuffer",
    "glBufferSubData",
    "glActiveTexture",
    "glBindImageTexture",
    "glDispatchCompute",
    "glMemoryBarrier",
    "glGenVertexArrays",
    "glDeleteVertexArrays",
    "glBindVertexArray",
    "glVertexAttribPointer",
    "glEnableVertexAttribArray",
    "glDrawArrays",
    "glDrawElements",
    "glDisable",
    "glClearColor",
    "glClear",
    "glFlush",
    "glFinish",
];

/// 基本类型与经 `eglGetProcAddress` 取得的扩展入口的函数指针类型。
const TYPES: &[&str] = &[
    "EGLDisplay",
    "EGLConfig",
    "EGLContext",
    "EGLSurface",
    "EGLint",
    "EGLBoolean",
    "EGLenum",
    "EGLNativeDisplayType",
    "EGLClientBuffer",
    "EGLImageKHR",
    "EGLSyncKHR",
    "GLenum",
    "GLboolean",
    "GLbitfield",
    "GLbyte",
    "GLubyte",
    "GLshort",
    "GLushort",
    "GLint",
    "GLuint",
    "GLsizei",
    "GLfloat",
    "GLchar",
    "GLintptr",
    "GLsizeiptr",
    "GLeglImageOES",
    "__eglMustCastToProperFunctionPointerType",
    // 平台 display（surfaceless / device / GBM）。
    "PFNEGLGETPLATFORMDISPLAYEXTPROC",
    "PFNEGLQUERYDEVICESEXTPROC",
    "PFNEGLQUERYDEVICEATTRIBEXTPROC",
    // 当前绑定（配方在借用上下文前后保存与恢复它）。
    "PFNEGLGETCURRENTDISPLAYPROC",
    "PFNEGLGETCURRENTCONTEXTPROC",
    "PFNEGLGETCURRENTSURFACEPROC",
    // 原生 fence（EGL_KHR_fence_sync / EGL_ANDROID_native_fence_sync）。
    "PFNEGLCREATESYNCKHRPROC",
    "PFNEGLDESTROYSYNCKHRPROC",
    "PFNEGLCLIENTWAITSYNCKHRPROC",
    "PFNEGLWAITSYNCKHRPROC",
    "PFNEGLDUPNATIVEFENCEFDANDROIDPROC",
    // DMA-BUF 导入（EGL_KHR_image_base、GL_OES_EGL_image、GL_EXT_EGL_image_storage）。
    "PFNEGLCREATEIMAGEKHRPROC",
    "PFNEGLDESTROYIMAGEKHRPROC",
    "PFNGLEGLIMAGETARGETTEXTURE2DOESPROC",
    "PFNGLEGLIMAGETARGETTEXSTORAGEEXTPROC",
    "PFNGLGETSTRINGIPROC",
];

/// provider 与配方用到的全部常量。
const VARS: &[&str] = &[
    // EGL 核心。
    "EGL_FALSE",
    "EGL_TRUE",
    "EGL_NONE",
    "EGL_SUCCESS",
    "EGL_SURFACE_TYPE",
    "EGL_PBUFFER_BIT",
    "EGL_WINDOW_BIT",
    "EGL_RENDERABLE_TYPE",
    "EGL_OPENGL_ES3_BIT",
    "EGL_CONTEXT_MAJOR_VERSION",
    "EGL_CONTEXT_MINOR_VERSION",
    "EGL_OPENGL_ES_API",
    "EGL_EXTENSIONS",
    "EGL_WIDTH",
    "EGL_HEIGHT",
    "EGL_DRAW",
    "EGL_READ",
    // 平台扩展。
    "EGL_PLATFORM_SURFACELESS_MESA",
    "EGL_PLATFORM_DEVICE_EXT",
    "EGL_CUDA_DEVICE_NV",
    "EGL_PLATFORM_GBM_KHR",
    // 原生 fence。
    "EGL_SYNC_NATIVE_FENCE_ANDROID",
    "EGL_SYNC_FENCE_KHR",
    "EGL_CONDITION_SATISFIED_KHR",
    "EGL_TIMEOUT_EXPIRED_KHR",
    "EGL_NO_NATIVE_FENCE_FD_ANDROID",
    // DMA-BUF 导入。
    "EGL_LINUX_DMA_BUF_EXT",
    "EGL_LINUX_DRM_FOURCC_EXT",
    "EGL_DMA_BUF_PLANE0_FD_EXT",
    "EGL_DMA_BUF_PLANE0_OFFSET_EXT",
    "EGL_DMA_BUF_PLANE0_PITCH_EXT",
    "EGL_DMA_BUF_PLANE1_FD_EXT",
    "EGL_DMA_BUF_PLANE1_OFFSET_EXT",
    "EGL_DMA_BUF_PLANE1_PITCH_EXT",
    "EGL_DMA_BUF_PLANE0_MODIFIER_LO_EXT",
    "EGL_DMA_BUF_PLANE0_MODIFIER_HI_EXT",
    "EGL_YUV_COLOR_SPACE_HINT_EXT",
    "EGL_SAMPLE_RANGE_HINT_EXT",
    "EGL_ITU_REC709_EXT",
    "EGL_ITU_REC601_EXT",
    "EGL_ITU_REC2020_EXT",
    "EGL_YUV_FULL_RANGE_EXT",
    "EGL_YUV_NARROW_RANGE_EXT",
    // GLES。
    "GL_NO_ERROR",
    "GL_FALSE",
    "GL_TRUE",
    "GL_VENDOR",
    "GL_RENDERER",
    "GL_VERSION",
    "GL_EXTENSIONS",
    "GL_NUM_EXTENSIONS",
    "GL_MAX_TEXTURE_SIZE",
    "GL_MAX_SHADER_STORAGE_BLOCK_SIZE",
    "GL_MAX_COMPUTE_WORK_GROUP_INVOCATIONS",
    "GL_COMPUTE_SHADER",
    "GL_VERTEX_SHADER",
    "GL_FRAGMENT_SHADER",
    "GL_COMPILE_STATUS",
    "GL_LINK_STATUS",
    "GL_INFO_LOG_LENGTH",
    "GL_TEXTURE_2D",
    "GL_TEXTURE_EXTERNAL_OES",
    "GL_FRAMEBUFFER",
    "GL_FRAMEBUFFER_COMPLETE",
    "GL_COLOR_ATTACHMENT0",
    "GL_COLOR_ATTACHMENT1",
    "GL_COLOR_BUFFER_BIT",
    "GL_DEPTH_TEST",
    "GL_BLEND",
    "GL_CULL_FACE",
    "GL_TRIANGLE_STRIP",
    "GL_TRIANGLES",
    "GL_UNSIGNED_INT",
    "GL_ARRAY_BUFFER",
    "GL_ELEMENT_ARRAY_BUFFER",
    "GL_SHADER_STORAGE_BUFFER",
    "GL_STATIC_DRAW",
    "GL_DYNAMIC_DRAW",
    "GL_TEXTURE_MIN_FILTER",
    "GL_TEXTURE_MAG_FILTER",
    "GL_TEXTURE_WRAP_S",
    "GL_TEXTURE_WRAP_T",
    "GL_NEAREST",
    "GL_LINEAR",
    "GL_CLAMP_TO_EDGE",
    "GL_UNPACK_ALIGNMENT",
    "GL_UNPACK_ROW_LENGTH",
    "GL_PACK_ALIGNMENT",
    "GL_PIXEL_UNPACK_BUFFER",
    "GL_R8",
    "GL_R16UI",
    "GL_RG16UI",
    "GL_RGBA8",
    "GL_RGBA16F",
    "GL_RGBA32F",
    "GL_RG32F",
    "GL_SRGB8_ALPHA8",
    "GL_RED",
    "GL_RG",
    "GL_RGBA",
    "GL_RED_INTEGER",
    "GL_RG_INTEGER",
    "GL_UNSIGNED_BYTE",
    "GL_UNSIGNED_SHORT",
    "GL_FLOAT",
    "GL_HALF_FLOAT",
    "GL_IMPLEMENTATION_COLOR_READ_FORMAT",
    "GL_IMPLEMENTATION_COLOR_READ_TYPE",
    "GL_TEXTURE0",
    "GL_READ_ONLY",
    "GL_WRITE_ONLY",
    "GL_READ_WRITE",
    "GL_MAP_READ_BIT",
    "GL_TEXTURE_UPDATE_BARRIER_BIT",
    "GL_FRAMEBUFFER_BARRIER_BIT",
    "GL_BUFFER_UPDATE_BARRIER_BIT",
    "GL_PIXEL_BUFFER_BARRIER_BIT",
    "GL_SHADER_STORAGE_BARRIER_BIT",
    "GL_SHADER_IMAGE_ACCESS_BARRIER_BIT",
    "GL_TEXTURE_FETCH_BARRIER_BIT",
];

/// 宏常量的类型：`EGL_*` 生成为 `EGLint`（属性表与查询名都是它），`GL_*` 生成为
/// `GLenum`。不设的话 bindgen 按取值推断成 `u32`，`EGL_NO_NATIVE_FENCE_FD_ANDROID`
/// 这种负值又会变成 `i32`，同一族常量类型不一。
#[derive(Debug)]
struct MacroTypes;

impl ParseCallbacks for MacroTypes {
    fn int_macro(&self, name: &str, _value: i64) -> Option<IntKind> {
        if name.starts_with("EGL_") {
            Some(IntKind::Int)
        } else if name.starts_with("GL_") {
            Some(IntKind::UInt)
        } else {
            None
        }
    }
}

fn khronos_include() -> Option<PathBuf> {
    let manifest = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR")?);
    // 解析符号链接：crate 目录可能是从别处链接进来的。
    let manifest = std::fs::canonicalize(&manifest).unwrap_or(manifest);
    let root_path = manifest.join("../../third_party/khronos/include");
    if root_path.is_dir() {
        return Some(root_path);
    }
    let sub_path = manifest.join("../../../third_party/khronos/include");
    sub_path.is_dir().then_some(sub_path)
}

fn base_builder(include: &Path, header: &str) -> bindgen::Builder {
    bindgen::Builder::default()
        .header(header)
        .clang_arg(format!("-I{}", include.display()))
        .layout_tests(false)
        .generate_comments(false)
        .default_enum_style(bindgen::EnumVariation::Consts)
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
    let mut builder = base_builder(include, "wrapper.h")
        .allowlist_recursively(false)
        .dynamic_library_name(struct_name)
        .dynamic_link_require_all(true);
    for function in functions {
        builder = builder.allowlist_function(function);
    }
    generate(builder, out, file)
}

fn main() {
    println!("cargo:rerun-if-changed=wrapper.h");
    println!("cargo:rerun-if-changed=wrapper_gbm.h");
    let Some(include) = khronos_include() else {
        println!("cargo:warning=找不到 third_party/khronos/include");
        std::process::exit(1);
    };
    println!("cargo:rerun-if-changed={}", include.display());
    let Some(out) = env::var_os("OUT_DIR").map(PathBuf::from) else {
        std::process::exit(1);
    };

    let mut types = base_builder(&include, "wrapper.h").parse_callbacks(Box::new(MacroTypes));
    for ty in TYPES {
        types = types.allowlist_type(ty);
    }
    for var in VARS {
        types = types.allowlist_var(var);
    }
    let mut generated = generate(types, &out, "types.rs");
    generated &= dynamic_library(&include, &out, EGL_FUNCTIONS, "EglLibrary", "egl.rs");
    generated &= dynamic_library(&include, &out, GLES_FUNCTIONS, "GlesLibrary", "gles.rs");

    let gbm = base_builder(&include, "wrapper_gbm.h")
        .allowlist_function("gbm_create_device|gbm_device_destroy")
        .dynamic_library_name("GbmLibrary")
        .dynamic_link_require_all(true);
    generated &= generate(gbm, &out, "gbm.rs");
    if !generated {
        std::process::exit(1);
    }
}
