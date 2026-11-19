// SPDX-License-Identifier: LicenseRef-Proprietary

//! EGL 与 OpenGL ES 的类型与常量。
//!
//! C++ 在这里手写了一遍类型与常量（为了在没有 Khronos 头的平台上编译），再用
//! `gl_conformance.cpp` 的 `static_assert` 对照真实头文件锁住。Rust 侧的绑定由 bindgen
//! 直接从随仓库提供的真实头文件生成（`pano-sys-gles`），所以那道对照检查在这里由构造
//! 保证：这些别名与常量**就是**头文件里的那一份。
//!
//! 常量的类型由生成器统一：`EGL_*` 是 `EGLint`，`GL_*` 是 `GLenum`。作为 `EGLenum` 或
//! `GLint` 传递的那几个（平台枚举、纹理参数值）在调用处显式转换。

use core::ffi::c_void;

use pano_sys_gles as sys;

/// `GLenum`。
pub type GlEnum = sys::GLenum;
/// `GLboolean`。
pub type GlBoolean = sys::GLboolean;
/// `GLbitfield`。
pub type GlBitfield = sys::GLbitfield;
/// `GLbyte`。
pub type GlByte = sys::GLbyte;
/// `GLubyte`。
pub type GlUbyte = sys::GLubyte;
/// `GLshort`。
pub type GlShort = sys::GLshort;
/// `GLushort`。
pub type GlUshort = sys::GLushort;
/// `GLint`。
pub type GlInt = sys::GLint;
/// `GLuint`。
pub type GlUint = sys::GLuint;
/// `GLsizei`。
pub type GlSizei = sys::GLsizei;
/// `GLfloat`。
pub type GlFloat = sys::GLfloat;
/// `GLchar`。
pub type GlChar = sys::GLchar;
/// `GLintptr`。
pub type GlIntptr = sys::GLintptr;
/// `GLsizeiptr`。
pub type GlSizeiptr = sys::GLsizeiptr;

/// `EGLDisplay`。
pub type EglDisplay = sys::EGLDisplay;
/// `EGLConfig`。
pub type EglConfig = sys::EGLConfig;
/// `EGLContext`。
pub type EglContext = sys::EGLContext;
/// `EGLSurface`。
pub type EglSurface = sys::EGLSurface;
/// `EGLNativeDisplayType`。生成时定义了 `EGL_NO_PLATFORM_SPECIFIC_TYPES`，所以在所有
/// 平台上都是 `void*`：这里只传 `EGL_DEFAULT_DISPLAY` 与 GBM 设备指针。
pub type EglNativeDisplay = sys::EGLNativeDisplayType;
/// `EGLint`。
pub type EglInt = sys::EGLint;
/// `EGLBoolean`。
pub type EglBoolean = sys::EGLBoolean;
/// `EGLenum`。
pub type EglEnum = sys::EGLenum;
/// `EGLImageKHR`。
pub type EglImage = sys::EGLImageKHR;
/// `EGLClientBuffer`。
pub type EglClientBuffer = sys::EGLClientBuffer;

/// `EGL_NO_DISPLAY`、`EGL_NO_CONTEXT`、`EGL_NO_SURFACE` 与 `EGL_DEFAULT_DISPLAY`：头文件里
/// 是指针转换宏，bindgen 不生成，这里写出它们共同的取值。
pub const EGL_NO_HANDLE: *mut c_void = core::ptr::null_mut();

pub use sys::{
    EGL_CONTEXT_MAJOR_VERSION, EGL_CONTEXT_MINOR_VERSION, EGL_DMA_BUF_PLANE0_FD_EXT,
    EGL_DMA_BUF_PLANE0_MODIFIER_HI_EXT, EGL_DMA_BUF_PLANE0_MODIFIER_LO_EXT,
    EGL_DMA_BUF_PLANE0_OFFSET_EXT, EGL_DMA_BUF_PLANE0_PITCH_EXT, EGL_DMA_BUF_PLANE1_FD_EXT,
    EGL_DMA_BUF_PLANE1_OFFSET_EXT, EGL_DMA_BUF_PLANE1_PITCH_EXT, EGL_DRAW, EGL_EXTENSIONS,
    EGL_FALSE, EGL_HEIGHT, EGL_ITU_REC709_EXT, EGL_LINUX_DMA_BUF_EXT, EGL_LINUX_DRM_FOURCC_EXT,
    EGL_NO_NATIVE_FENCE_FD_ANDROID, EGL_NONE, EGL_OPENGL_ES_API, EGL_OPENGL_ES3_BIT,
    EGL_PBUFFER_BIT, EGL_PLATFORM_DEVICE_EXT, EGL_PLATFORM_GBM_KHR, EGL_PLATFORM_SURFACELESS_MESA,
    EGL_READ, EGL_RENDERABLE_TYPE, EGL_SAMPLE_RANGE_HINT_EXT, EGL_SUCCESS, EGL_SURFACE_TYPE,
    EGL_SYNC_NATIVE_FENCE_ANDROID, EGL_TRUE, EGL_WIDTH, EGL_WINDOW_BIT,
    EGL_YUV_COLOR_SPACE_HINT_EXT, EGL_YUV_NARROW_RANGE_EXT, GL_ARRAY_BUFFER, GL_BLEND,
    GL_BUFFER_UPDATE_BARRIER_BIT, GL_CLAMP_TO_EDGE, GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1,
    GL_COLOR_BUFFER_BIT, GL_COMPILE_STATUS, GL_COMPUTE_SHADER, GL_CULL_FACE, GL_DEPTH_TEST,
    GL_DYNAMIC_DRAW, GL_ELEMENT_ARRAY_BUFFER, GL_EXTENSIONS, GL_FALSE, GL_FLOAT,
    GL_FRAGMENT_SHADER, GL_FRAMEBUFFER, GL_FRAMEBUFFER_BARRIER_BIT, GL_FRAMEBUFFER_COMPLETE,
    GL_HALF_FLOAT, GL_IMPLEMENTATION_COLOR_READ_FORMAT, GL_IMPLEMENTATION_COLOR_READ_TYPE,
    GL_INFO_LOG_LENGTH, GL_LINEAR, GL_LINK_STATUS, GL_MAP_READ_BIT,
    GL_MAX_COMPUTE_WORK_GROUP_INVOCATIONS, GL_MAX_SHADER_STORAGE_BLOCK_SIZE, GL_MAX_TEXTURE_SIZE,
    GL_NEAREST, GL_NO_ERROR, GL_NUM_EXTENSIONS, GL_PACK_ALIGNMENT, GL_PIXEL_BUFFER_BARRIER_BIT,
    GL_PIXEL_UNPACK_BUFFER, GL_R8, GL_R16UI, GL_READ_ONLY, GL_READ_WRITE, GL_RED, GL_RED_INTEGER,
    GL_RENDERER, GL_RG, GL_RG_INTEGER, GL_RG16UI, GL_RG32F, GL_RGBA, GL_RGBA8, GL_RGBA16F,
    GL_RGBA32F, GL_SHADER_IMAGE_ACCESS_BARRIER_BIT, GL_SHADER_STORAGE_BARRIER_BIT,
    GL_SHADER_STORAGE_BUFFER, GL_SRGB8_ALPHA8, GL_STATIC_DRAW, GL_TEXTURE_2D,
    GL_TEXTURE_EXTERNAL_OES, GL_TEXTURE_FETCH_BARRIER_BIT, GL_TEXTURE_MAG_FILTER,
    GL_TEXTURE_MIN_FILTER, GL_TEXTURE_UPDATE_BARRIER_BIT, GL_TEXTURE_WRAP_S, GL_TEXTURE_WRAP_T,
    GL_TEXTURE0, GL_TRIANGLE_STRIP, GL_TRIANGLES, GL_TRUE, GL_UNPACK_ALIGNMENT,
    GL_UNPACK_ROW_LENGTH, GL_UNSIGNED_BYTE, GL_UNSIGNED_INT, GL_UNSIGNED_SHORT, GL_VENDOR,
    GL_VERSION, GL_VERTEX_SHADER, GL_WRITE_ONLY,
};
