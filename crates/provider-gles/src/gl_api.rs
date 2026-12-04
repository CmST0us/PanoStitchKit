// SPDX-License-Identifier: LicenseRef-Proprietary

//! EGL / OpenGL ES 的运行期入口表与它的安全封装。
//!
//! 全部入口都在运行时解析（`pano-sys-gles` 的 libloading 加载器），provider 因此不会把
//! libEGL / libGLESv2 变成硬链接依赖：没有 GPU 栈的部署仍然能加载这个库，只是
//! [`GlApi::load`] 返回 unsupported。这与 Metal provider 运行时打开框架是同一条规则。
//!
//! ## 安全封装的边界
//!
//! 每个 GL / EGL 入口在这里有一个方法。参数只有数值、或指向 Rust 自有内存且长度与 GL
//! 读写量一致的指针时，方法是安全的；GL 读写的字节数取决于全局状态（像素存储参数、
//! 当前绑定的缓冲）而这里核实不了时，方法是 `unsafe fn`，调用方负责那份状态：
//! [`GlApi::tex_sub_image_2d`]、[`GlApi::read_pixels`]、[`GlApi::get_integer`]、
//! [`GlApi::map_buffer_range`]、[`GlApi::draw_arrays`]、[`GlApi::draw_elements`]。
//!
//! 与 C++ 一样，所有 GL 调用都要求调用线程上有这个 API 所属的上下文 current——GL 上下文
//! 是线程绑定的，provider 不替调用方做 make-current。
//!
//! ## 卸载
//!
//! C++ 的 `GlApi::unload()` 关闭库并把函数指针置空，之后引用它的对象据 `loaded()` 跳过
//! GL 调用。这里入口表以 `Arc` 共享，库在最后一个引用消失时才关闭（比 C++ 更不容易在
//! 已卸载的代码里跑）；[`GlApi::loaded`] 仍然在上下文复位时变为 false，持有者据此跳过
//! GL 调用，语义与 C++ 一致。

use core::ffi::{CStr, c_char, c_void};
use std::ffi::CString;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

use pano_contracts::Bt709LimitedParameters;
use pano_core::{Error, ErrorCode, Result, Status, domain};
use pano_sys_gles as sys;

use crate::gl_types::{
    EglBoolean, EglConfig, EglContext, EglDisplay, EglEnum, EglInt, EglNativeDisplay, EglSurface,
    GL_NO_ERROR, GlBitfield, GlBoolean, GlEnum, GlFloat, GlInt, GlIntptr, GlSizei, GlSizeiptr,
    GlUint,
};

/// `eglGetProcAddress` 的返回值。调用前必须转换成对应扩展的 `PFN...PROC` 类型。
pub type ProcAddress = sys::__eglMustCastToProperFunctionPointerType;

/// 可以按原样交给 GL 的缓冲数据：没有填充字节、没有指针，任意位型都合法。
///
/// # Safety
///
/// 实现者必须没有填充字节（GL 会把整个对象按字节读走），并且不含引用或指针。
pub unsafe trait GlPlainData: Copy {}

// SAFETY: 基本数值类型没有填充字节，也不含指针。
unsafe impl GlPlainData for u8 {}
// SAFETY: 同上。
unsafe impl GlPlainData for u16 {}
// SAFETY: 同上。
unsafe impl GlPlainData for u32 {}
// SAFETY: 同上。
unsafe impl GlPlainData for i32 {}
// SAFETY: 同上。
unsafe impl GlPlainData for f32 {}
// SAFETY: `#[repr(C, align(16))]`，九个 `[f32; 4]` 加一个 `[u32; 4]`，每个成员都是 16
// 字节且按 16 字节对齐，结构体没有填充字节，也不含指针。
unsafe impl GlPlainData for Bt709LimitedParameters {}

/// 当前线程上的 EGL 绑定（`eglGetCurrent*` 的结果）。
///
/// 配方在借用 provider 的上下文前保存它，用完再恢复——同一线程上可能还有别人的上下文。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CurrentBinding {
    /// 当前 display。
    pub display: EglDisplay,
    /// 当前的 draw surface。
    pub draw: EglSurface,
    /// 当前的 read surface。
    pub read: EglSurface,
    /// 当前上下文。
    pub context: EglContext,
}

struct CurrentBindingQueries {
    display: unsafe extern "C" fn() -> EglDisplay,
    context: unsafe extern "C" fn() -> EglContext,
    surface: unsafe extern "C" fn(EglInt) -> EglSurface,
}

/// EGL 与 GLES 的入口表。
///
/// 不可复制。它是一张纯句柄表，以 `Arc` 在上下文与引用它的对象之间共享。
///
/// # Invariants
///
/// `egl` 与 `gles` 的每一个入口都已解析（加载器要求全部解析成功）。
pub struct GlApi {
    // 字段按声明顺序析构：先 GLES 后 EGL。GLES 的实现通常依赖 EGL，反过来关会让后者
    // 的析构在已卸载的代码里跑。
    gles: sys::GlesLibrary,
    egl: sys::EglLibrary,
    loaded: AtomicBool,
    binding_queries: OnceLock<Option<CurrentBindingQueries>>,
}

impl core::fmt::Debug for GlApi {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("GlApi")
            .field("loaded", &self.loaded())
            .finish_non_exhaustive()
    }
}

fn unsupported(message: impl Into<String>) -> Error {
    Error::new(domain::PLATFORM, ErrorCode::Unsupported, message)
}

#[cfg(unix)]
fn open_first(names: &[&str]) -> Option<sys::libloading::os::unix::Library> {
    use sys::libloading::os::unix::{Library, RTLD_LOCAL, RTLD_NOW};
    let flags = RTLD_NOW | RTLD_LOCAL;
    // GLVND registers per-thread cleanup callbacks. A rendering thread can exit
    // after the final context drops its loader, so keep their code mapped on Linux.
    #[cfg(target_os = "linux")]
    let flags = flags | pano_sys_libc::RTLD_NODELETE as i32;
    names.iter().find_map(|name| {
        // SAFETY: 打开平台的图形栈会运行它的初始化代码，与 C++ 的 `dlopen` 相同；这些
        // 初始化不依赖调用方的任何状态。
        unsafe { Library::open(Some(name), flags) }.ok()
    })
}

impl GlApi {
    /// 打开 libEGL 与 libGLESv2 并解析全部入口。
    ///
    /// 任何一个缺失都整体失败——半个入口表比没有入口表更危险：调用方无从知道哪些能用。
    ///
    /// # Errors
    ///
    /// 库打不开、缺少符号或平台没有 `dlopen` 时返回 [`ErrorCode::Unsupported`]。
    #[cfg(unix)]
    pub fn load() -> Result<Self> {
        let Some(egl) = open_first(&sys::EGL_LIBRARY_NAMES) else {
            return Err(unsupported("无法加载 libEGL，OpenGL ES provider 不可用"));
        };
        let Some(gles) = open_first(&sys::GLES_LIBRARY_NAMES) else {
            return Err(unsupported("无法加载 libGLESv2，OpenGL ES provider 不可用"));
        };
        let missing = |error: sys::libloading::Error| {
            unsupported("OpenGL ES provider 缺少符号").with("detail", error)
        };
        // SAFETY: 入口的函数指针类型由 bindgen 从同一份 Khronos 头文件生成，与库导出的
        // 原型一致。
        let egl = unsafe { sys::EglLibrary::from_library(egl) }.map_err(missing)?;
        // SAFETY: 同上。
        let gles = unsafe { sys::GlesLibrary::from_library(gles) }.map_err(missing)?;
        // INVARIANT: 两个加载器都要求全部入口解析成功，走到这里就是完整的表。
        Ok(Self {
            gles,
            egl,
            loaded: AtomicBool::new(true),
            binding_queries: OnceLock::new(),
        })
    }

    /// 这个平台没有 `dlopen`，OpenGL ES provider 不可用。
    ///
    /// # Errors
    ///
    /// 总是返回 [`ErrorCode::Unsupported`]。
    #[cfg(not(unix))]
    pub fn load() -> Result<Self> {
        Err(unsupported(
            "这个平台没有 dlopen，OpenGL ES provider 不可用",
        ))
    }

    /// 入口表是否仍然有效。上下文复位后为 false，持有者据此跳过 GL 调用。
    #[must_use]
    pub fn loaded(&self) -> bool {
        self.loaded.load(Ordering::Acquire)
    }

    /// 上下文复位时调用：之后引用这张表的对象不再发出 GL 调用。
    pub(crate) fn mark_unloaded(&self) {
        self.loaded.store(false, Ordering::Release);
    }

    /// `eglGetProcAddress`：取平台扩展与可选入口。表已失效时返回 `None`。
    #[must_use]
    pub fn proc_address(&self, name: &CStr) -> ProcAddress {
        if !self.loaded() {
            return None;
        }
        // SAFETY: `name` 是以 NUL 结尾的字符串，在调用期间有效。
        unsafe { self.egl.eglGetProcAddress(name.as_ptr()) }
    }

    /// 当前线程上的 EGL 绑定。三个查询入口经 `eglGetProcAddress` 取得，任何一个取不到时
    /// 返回 `None`。
    #[must_use]
    pub fn current_binding(&self) -> Option<CurrentBinding> {
        if !self.loaded() {
            return None;
        }
        let queries = self
            .binding_queries
            .get_or_init(|| self.load_binding_queries())
            .as_ref()?;
        // SAFETY: 无参数的查询。
        let display = unsafe { (queries.display)() };
        // SAFETY: 无参数的查询。
        let context = unsafe { (queries.context)() };
        // SAFETY: 参数是合法的枚举值。
        let draw = unsafe { (queries.surface)(crate::gl_types::EGL_DRAW) };
        // SAFETY: 同上。
        let read = unsafe { (queries.surface)(crate::gl_types::EGL_READ) };
        Some(CurrentBinding {
            display,
            draw,
            read,
            context,
        })
    }

    fn load_binding_queries(&self) -> Option<CurrentBindingQueries> {
        let display = self.proc_address(c"eglGetCurrentDisplay")?;
        let context = self.proc_address(c"eglGetCurrentContext")?;
        let surface = self.proc_address(c"eglGetCurrentSurface")?;
        // SAFETY: 这个名字的入口原型就是 `PFNEGLGETCURRENTDISPLAYPROC`；两边都是同样大小的
        // 可空函数指针。
        let display = unsafe {
            core::mem::transmute::<unsafe extern "C" fn(), unsafe extern "C" fn() -> EglDisplay>(
                display,
            )
        };
        // SAFETY: 原型是 `PFNEGLGETCURRENTCONTEXTPROC`。
        let context = unsafe {
            core::mem::transmute::<unsafe extern "C" fn(), unsafe extern "C" fn() -> EglContext>(
                context,
            )
        };
        // SAFETY: 原型是 `PFNEGLGETCURRENTSURFACEPROC`。
        let surface = unsafe {
            core::mem::transmute::<unsafe extern "C" fn(), unsafe extern "C" fn(EglInt) -> EglSurface>(
                surface,
            )
        };
        Some(CurrentBindingQueries {
            display,
            context,
            surface,
        })
    }

    // ---------------------------------------------------------------- EGL

    /// `eglGetError`。
    #[must_use]
    pub fn egl_get_error(&self) -> EglInt {
        // SAFETY: 无参数。
        unsafe { self.egl.eglGetError() }
    }

    /// `eglGetDisplay`。
    #[must_use]
    #[expect(
        clippy::not_unsafe_ptr_arg_deref,
        reason = "EGL 句柄是不透明令牌，只原样交给 EGL 校验，Rust 侧从不解引用"
    )]
    pub fn egl_get_display(&self, native: EglNativeDisplay) -> EglDisplay {
        // SAFETY: EGL 把 native display 当作不透明句柄；非法值得到 `EGL_NO_DISPLAY`。
        unsafe { self.egl.eglGetDisplay(native) }
    }

    /// `eglInitialize`。返回是否成功。
    #[must_use]
    #[expect(
        clippy::not_unsafe_ptr_arg_deref,
        reason = "EGL 句柄是不透明令牌，只原样交给 EGL 校验，Rust 侧从不解引用"
    )]
    pub fn egl_initialize(&self, display: EglDisplay) -> bool {
        let mut major: EglInt = 0;
        let mut minor: EglInt = 0;
        // SAFETY: 两个输出指针指向本地变量。
        let result = unsafe {
            self.egl
                .eglInitialize(display, &raw mut major, &raw mut minor)
        };
        result == crate::gl_types::EGL_TRUE as EglBoolean
    }

    /// `eglTerminate`。
    #[expect(
        clippy::not_unsafe_ptr_arg_deref,
        reason = "EGL 句柄是不透明令牌，只原样交给 EGL 校验，Rust 侧从不解引用"
    )]
    pub fn egl_terminate(&self, display: EglDisplay) -> EglBoolean {
        // SAFETY: display 是不透明句柄，非法值由 EGL 报 `EGL_BAD_DISPLAY`。
        unsafe { self.egl.eglTerminate(display) }
    }

    /// `eglBindAPI`。
    pub fn egl_bind_api(&self, api: EglEnum) -> EglBoolean {
        // SAFETY: 数值参数。
        unsafe { self.egl.eglBindAPI(api) }
    }

    /// `eglChooseConfig`，只取第一个匹配的配置。返回 `(是否成功, 配置, 匹配数)`。
    ///
    /// `attributes` 必须以 `EGL_NONE` 结尾，否则返回失败。
    #[must_use]
    #[expect(
        clippy::not_unsafe_ptr_arg_deref,
        reason = "EGL 句柄是不透明令牌，只原样交给 EGL 校验，Rust 侧从不解引用"
    )]
    pub fn egl_choose_config(
        &self,
        display: EglDisplay,
        attributes: &[EglInt],
    ) -> (bool, EglConfig, EglInt) {
        let mut config: EglConfig = core::ptr::null_mut();
        let mut count: EglInt = 0;
        if attributes.last() != Some(&crate::gl_types::EGL_NONE) {
            return (false, config, count);
        }
        // SAFETY: 属性表以 EGL_NONE 结尾；配置数组容量为 1，与传入的 config_size 一致。
        let result = unsafe {
            self.egl.eglChooseConfig(
                display,
                attributes.as_ptr(),
                &raw mut config,
                1,
                &raw mut count,
            )
        };
        (
            result == crate::gl_types::EGL_TRUE as EglBoolean,
            config,
            count,
        )
    }

    /// `eglCreateContext`。`attributes` 必须以 `EGL_NONE` 结尾，否则返回空句柄。
    #[must_use]
    #[expect(
        clippy::not_unsafe_ptr_arg_deref,
        reason = "EGL 句柄是不透明令牌，只原样交给 EGL 校验，Rust 侧从不解引用"
    )]
    pub fn egl_create_context(
        &self,
        display: EglDisplay,
        config: EglConfig,
        share: EglContext,
        attributes: &[EglInt],
    ) -> EglContext {
        if attributes.last() != Some(&crate::gl_types::EGL_NONE) {
            return core::ptr::null_mut();
        }
        // SAFETY: 属性表以 EGL_NONE 结尾，在调用期间有效。
        unsafe {
            self.egl
                .eglCreateContext(display, config, share, attributes.as_ptr())
        }
    }

    /// `eglDestroyContext`。
    #[expect(
        clippy::not_unsafe_ptr_arg_deref,
        reason = "EGL 句柄是不透明令牌，只原样交给 EGL 校验，Rust 侧从不解引用"
    )]
    pub fn egl_destroy_context(&self, display: EglDisplay, context: EglContext) -> EglBoolean {
        // SAFETY: 句柄由 EGL 校验。
        unsafe { self.egl.eglDestroyContext(display, context) }
    }

    /// `eglMakeCurrent`。返回是否成功。
    #[expect(
        clippy::not_unsafe_ptr_arg_deref,
        reason = "EGL 句柄是不透明令牌，只原样交给 EGL 校验，Rust 侧从不解引用"
    )]
    pub fn egl_make_current(
        &self,
        display: EglDisplay,
        draw: EglSurface,
        read: EglSurface,
        context: EglContext,
    ) -> bool {
        // SAFETY: 句柄由 EGL 校验。
        let result = unsafe { self.egl.eglMakeCurrent(display, draw, read, context) };
        result == crate::gl_types::EGL_TRUE as EglBoolean
    }

    /// `eglQueryString`，复制成 `String`。失败时返回 `None`。
    #[must_use]
    #[expect(
        clippy::not_unsafe_ptr_arg_deref,
        reason = "EGL 句柄是不透明令牌，只原样交给 EGL 校验，Rust 侧从不解引用"
    )]
    pub fn egl_query_string(&self, display: EglDisplay, name: EglInt) -> Option<String> {
        // SAFETY: 句柄由 EGL 校验，失败返回空指针。
        let value = unsafe { self.egl.eglQueryString(display, name) };
        if value.is_null() {
            return None;
        }
        // SAFETY: EGL 返回以 NUL 结尾、由实现持有的静态字符串。
        let text = unsafe { CStr::from_ptr(value) };
        Some(text.to_string_lossy().into_owned())
    }

    // ---------------------------------------------------------------- GLES

    /// `glGetString`，复制成 `String`。失败时返回 `None`。
    #[must_use]
    pub fn get_string(&self, name: GlEnum) -> Option<String> {
        // SAFETY: 数值参数，非法名字返回空指针。
        let value = unsafe { self.gles.glGetString(name) };
        if value.is_null() {
            return None;
        }
        // SAFETY: GL 返回以 NUL 结尾、由实现持有的静态字符串。
        let text = unsafe { CStr::from_ptr(value.cast::<c_char>()) };
        Some(text.to_string_lossy().into_owned())
    }

    /// `glGetIntegerv`，取一个值。
    ///
    /// # Safety
    ///
    /// `name` 必须是只写回**一个**整数的查询名；返回多值的查询会越过这里的单个输出。
    #[must_use]
    pub unsafe fn get_integer(&self, name: GlEnum) -> GlInt {
        let mut value: GlInt = 0;
        // SAFETY: 调用方保证该查询只写一个整数，输出指向本地变量。
        unsafe { self.gles.glGetIntegerv(name, &raw mut value) };
        value
    }

    /// `glGetError`。
    #[must_use]
    pub fn get_error(&self) -> GlEnum {
        // SAFETY: 无参数。
        unsafe { self.gles.glGetError() }
    }

    /// `glGenTextures(1, ...)`。
    #[must_use]
    pub fn gen_texture(&self) -> GlUint {
        let mut name: GlUint = 0;
        // SAFETY: 输出数组长度为 1，与 n 一致。
        unsafe { self.gles.glGenTextures(1, &raw mut name) };
        name
    }

    /// `glDeleteTextures(1, ...)`。
    pub fn delete_texture(&self, name: GlUint) {
        // SAFETY: 输入数组长度为 1，与 n 一致。
        unsafe { self.gles.glDeleteTextures(1, &raw const name) };
    }

    /// `glBindTexture`。
    pub fn bind_texture(&self, target: GlEnum, texture: GlUint) {
        // SAFETY: 数值参数。
        unsafe { self.gles.glBindTexture(target, texture) };
    }

    /// `glTexStorage2D`。
    pub fn tex_storage_2d(
        &self,
        target: GlEnum,
        levels: GlSizei,
        internal_format: GlEnum,
        width: GlSizei,
        height: GlSizei,
    ) {
        // SAFETY: 数值参数。
        unsafe {
            self.gles
                .glTexStorage2D(target, levels, internal_format, width, height);
        };
    }

    /// `glTexSubImage2D`。
    ///
    /// # Safety
    ///
    /// `pixels` 必须指向至少 GL 按当前解包参数（`GL_UNPACK_ALIGNMENT`、
    /// `GL_UNPACK_ROW_LENGTH`）与 `format`/`ty` 为 `width`×`height` 读取的字节数，且在
    /// 调用期间有效；或者为空且绑定了 `GL_PIXEL_UNPACK_BUFFER`。
    #[expect(
        clippy::too_many_arguments,
        reason = "与 glTexSubImage2D 的原型逐项对应"
    )]
    pub unsafe fn tex_sub_image_2d(
        &self,
        target: GlEnum,
        level: GlInt,
        x: GlInt,
        y: GlInt,
        width: GlSizei,
        height: GlSizei,
        format: GlEnum,
        ty: GlEnum,
        pixels: *const c_void,
    ) {
        // SAFETY: 调用方保证 pixels 覆盖 GL 读取的范围。
        unsafe {
            self.gles
                .glTexSubImage2D(target, level, x, y, width, height, format, ty, pixels);
        };
    }

    /// `glTexParameteri`。
    pub fn tex_parameter_i(&self, target: GlEnum, name: GlEnum, value: GlInt) {
        // SAFETY: 数值参数。
        unsafe { self.gles.glTexParameteri(target, name, value) };
    }

    /// `glPixelStorei`。
    pub fn pixel_store_i(&self, name: GlEnum, value: GlInt) {
        // SAFETY: 数值参数。
        unsafe { self.gles.glPixelStorei(name, value) };
    }

    /// `glGenFramebuffers(1, ...)`。
    #[must_use]
    pub fn gen_framebuffer(&self) -> GlUint {
        let mut name: GlUint = 0;
        // SAFETY: 输出数组长度为 1，与 n 一致。
        unsafe { self.gles.glGenFramebuffers(1, &raw mut name) };
        name
    }

    /// `glDeleteFramebuffers(1, ...)`。
    pub fn delete_framebuffer(&self, name: GlUint) {
        // SAFETY: 输入数组长度为 1，与 n 一致。
        unsafe { self.gles.glDeleteFramebuffers(1, &raw const name) };
    }

    /// `glBindFramebuffer`。
    pub fn bind_framebuffer(&self, target: GlEnum, framebuffer: GlUint) {
        // SAFETY: 数值参数。
        unsafe { self.gles.glBindFramebuffer(target, framebuffer) };
    }

    /// `glFramebufferTexture2D`。
    pub fn framebuffer_texture_2d(
        &self,
        target: GlEnum,
        attachment: GlEnum,
        texture_target: GlEnum,
        texture: GlUint,
        level: GlInt,
    ) {
        // SAFETY: 数值参数。
        unsafe {
            self.gles
                .glFramebufferTexture2D(target, attachment, texture_target, texture, level);
        };
    }

    /// `glCheckFramebufferStatus`。
    #[must_use]
    pub fn check_framebuffer_status(&self, target: GlEnum) -> GlEnum {
        // SAFETY: 数值参数。
        unsafe { self.gles.glCheckFramebufferStatus(target) }
    }

    /// `glReadPixels`。
    ///
    /// # Safety
    ///
    /// `pixels` 必须指向至少 GL 按当前打包参数（`GL_PACK_ALIGNMENT` 等）与
    /// `format`/`ty` 为 `width`×`height` 写出的字节数，且在调用期间可写；或者为空且绑定了
    /// `GL_PIXEL_PACK_BUFFER`。
    #[expect(clippy::too_many_arguments, reason = "与 glReadPixels 的原型逐项对应")]
    pub unsafe fn read_pixels(
        &self,
        x: GlInt,
        y: GlInt,
        width: GlSizei,
        height: GlSizei,
        format: GlEnum,
        ty: GlEnum,
        pixels: *mut c_void,
    ) {
        // SAFETY: 调用方保证 pixels 覆盖 GL 写出的范围。
        unsafe {
            self.gles
                .glReadPixels(x, y, width, height, format, ty, pixels);
        };
    }

    /// `glReadBuffer`。
    pub fn read_buffer(&self, source: GlEnum) {
        // SAFETY: 数值参数。
        unsafe { self.gles.glReadBuffer(source) };
    }

    /// `glDrawBuffers`。
    pub fn draw_buffers(&self, buffers: &[GlEnum]) {
        let count = GlSizei::try_from(buffers.len()).unwrap_or(GlSizei::MAX);
        // SAFETY: 数组长度至少为 count。
        unsafe { self.gles.glDrawBuffers(count, buffers.as_ptr()) };
    }

    /// `glViewport`。
    pub fn viewport(&self, x: GlInt, y: GlInt, width: GlSizei, height: GlSizei) {
        // SAFETY: 数值参数。
        unsafe { self.gles.glViewport(x, y, width, height) };
    }

    /// `glCreateShader`。
    #[must_use]
    pub fn create_shader(&self, ty: GlEnum) -> GlUint {
        // SAFETY: 数值参数。
        unsafe { self.gles.glCreateShader(ty) }
    }

    /// `glShaderSource`，单段源码，显式给出长度（不要求 NUL 结尾）。
    ///
    /// # Errors
    ///
    /// 源码长度超出 `GLint` 时返回 [`ErrorCode::InvalidArgument`]。
    pub fn shader_source(&self, shader: GlUint, source: &str) -> Status {
        let Ok(length) = GlInt::try_from(source.len()) else {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "着色器源码超出 GLint 长度",
            ));
        };
        let pointer = source.as_ptr().cast::<c_char>();
        // SAFETY: 一段源码，指针与长度来自同一个 `&str`，在调用期间有效。
        unsafe {
            self.gles
                .glShaderSource(shader, 1, &raw const pointer, &raw const length);
        };
        Ok(())
    }

    /// `glCompileShader`。
    pub fn compile_shader(&self, shader: GlUint) {
        // SAFETY: 数值参数。
        unsafe { self.gles.glCompileShader(shader) };
    }

    /// `glGetShaderiv`。
    #[must_use]
    pub fn get_shader_iv(&self, shader: GlUint, name: GlEnum) -> GlInt {
        // 着色器查询最多写回一个值；多留两个位置给扩展查询。
        let mut value: [GlInt; 3] = [0; 3];
        // SAFETY: 输出数组容量覆盖任何着色器查询的写回量。
        unsafe { self.gles.glGetShaderiv(shader, name, value.as_mut_ptr()) };
        value[0]
    }

    /// `glGetShaderInfoLog`，按 C++ 的做法读 `max(length, 1)` 字节并截到第一个 NUL。
    #[must_use]
    pub fn get_shader_info_log(&self, shader: GlUint, length: GlInt) -> String {
        let mut log = vec![0_u8; usize::try_from(length.max(1)).unwrap_or(1)];
        let capacity = GlSizei::try_from(log.len()).unwrap_or(GlSizei::MAX);
        // SAFETY: 缓冲容量与传入的 bufSize 一致；长度输出为空是允许的。
        unsafe {
            self.gles.glGetShaderInfoLog(
                shader,
                capacity.min(length),
                core::ptr::null_mut(),
                log.as_mut_ptr().cast::<c_char>(),
            );
        };
        nul_terminated(&log)
    }

    /// `glDeleteShader`。
    pub fn delete_shader(&self, shader: GlUint) {
        // SAFETY: 数值参数。
        unsafe { self.gles.glDeleteShader(shader) };
    }

    /// `glCreateProgram`。
    #[must_use]
    pub fn create_program(&self) -> GlUint {
        // SAFETY: 无参数。
        unsafe { self.gles.glCreateProgram() }
    }

    /// `glAttachShader`。
    pub fn attach_shader(&self, program: GlUint, shader: GlUint) {
        // SAFETY: 数值参数。
        unsafe { self.gles.glAttachShader(program, shader) };
    }

    /// `glLinkProgram`。
    pub fn link_program(&self, program: GlUint) {
        // SAFETY: 数值参数。
        unsafe { self.gles.glLinkProgram(program) };
    }

    /// `glGetProgramiv`。
    #[must_use]
    pub fn get_program_iv(&self, program: GlUint, name: GlEnum) -> GlInt {
        // `GL_COMPUTE_WORK_GROUP_SIZE` 写回三个值，其余写回一个。
        let mut value: [GlInt; 3] = [0; 3];
        // SAFETY: 输出数组容量覆盖任何 program 查询的写回量。
        unsafe { self.gles.glGetProgramiv(program, name, value.as_mut_ptr()) };
        value[0]
    }

    /// `glGetProgramInfoLog`，读法同 [`GlApi::get_shader_info_log`]。
    #[must_use]
    pub fn get_program_info_log(&self, program: GlUint, length: GlInt) -> String {
        let mut log = vec![0_u8; usize::try_from(length.max(1)).unwrap_or(1)];
        let capacity = GlSizei::try_from(log.len()).unwrap_or(GlSizei::MAX);
        // SAFETY: 缓冲容量不小于传入的 bufSize；长度输出为空是允许的。
        unsafe {
            self.gles.glGetProgramInfoLog(
                program,
                capacity.min(length),
                core::ptr::null_mut(),
                log.as_mut_ptr().cast::<c_char>(),
            );
        };
        nul_terminated(&log)
    }

    /// `glDeleteProgram`。
    pub fn delete_program(&self, program: GlUint) {
        // SAFETY: 数值参数。
        unsafe { self.gles.glDeleteProgram(program) };
    }

    /// `glUseProgram`。
    pub fn use_program(&self, program: GlUint) {
        // SAFETY: 数值参数。
        unsafe { self.gles.glUseProgram(program) };
    }

    /// `glGetUniformLocation`。名字含 NUL 时返回 -1（GL 的"没有这个 uniform"）。
    #[must_use]
    pub fn get_uniform_location(&self, program: GlUint, name: &str) -> GlInt {
        let Ok(name) = CString::new(name) else {
            return -1;
        };
        // SAFETY: name 以 NUL 结尾，在调用期间有效。
        unsafe { self.gles.glGetUniformLocation(program, name.as_ptr()) }
    }

    /// `glUniform1i`。
    pub fn uniform_1i(&self, location: GlInt, v0: GlInt) {
        // SAFETY: 数值参数。
        unsafe { self.gles.glUniform1i(location, v0) };
    }

    /// `glUniform1ui`。
    pub fn uniform_1ui(&self, location: GlInt, v0: GlUint) {
        // SAFETY: 数值参数。
        unsafe { self.gles.glUniform1ui(location, v0) };
    }

    /// `glUniform2ui`。
    pub fn uniform_2ui(&self, location: GlInt, v0: GlUint, v1: GlUint) {
        // SAFETY: 数值参数。
        unsafe { self.gles.glUniform2ui(location, v0, v1) };
    }

    /// `glUniform2i`。
    ///
    /// **`ivec2` 的 uniform 只能用这一个。** GL ES 对 uniform 的类型是严格匹配的：
    /// 拿 `glUniform2ui` 去写一个 `ivec2` 会置 `GL_INVALID_OPERATION`，而且**不在写入
    /// 时报**——错误要到下一次 `glDispatchCompute` 才被看到。
    pub fn uniform_2i(&self, location: GlInt, v0: GlInt, v1: GlInt) {
        // SAFETY: 数值参数。
        unsafe { self.gles.glUniform2i(location, v0, v1) };
    }

    /// `glUniform1f`。
    pub fn uniform_1f(&self, location: GlInt, v0: GlFloat) {
        // SAFETY: 数值参数。
        unsafe { self.gles.glUniform1f(location, v0) };
    }

    /// `glUniform2f`。
    pub fn uniform_2f(&self, location: GlInt, v0: GlFloat, v1: GlFloat) {
        // SAFETY: 数值参数。
        unsafe { self.gles.glUniform2f(location, v0, v1) };
    }

    /// `glUniform3f`。
    pub fn uniform_3f(&self, location: GlInt, v0: GlFloat, v1: GlFloat, v2: GlFloat) {
        // SAFETY: 数值参数。
        unsafe { self.gles.glUniform3f(location, v0, v1, v2) };
    }

    /// `glUniform4f`。
    pub fn uniform_4f(&self, location: GlInt, v0: GlFloat, v1: GlFloat, v2: GlFloat, v3: GlFloat) {
        // SAFETY: 数值参数。
        unsafe { self.gles.glUniform4f(location, v0, v1, v2, v3) };
    }

    /// `glGenBuffers(1, ...)`。
    #[must_use]
    pub fn gen_buffer(&self) -> GlUint {
        let mut name: GlUint = 0;
        // SAFETY: 输出数组长度为 1，与 n 一致。
        unsafe { self.gles.glGenBuffers(1, &raw mut name) };
        name
    }

    /// `glDeleteBuffers(1, ...)`。
    pub fn delete_buffer(&self, name: GlUint) {
        // SAFETY: 输入数组长度为 1，与 n 一致。
        unsafe { self.gles.glDeleteBuffers(1, &raw const name) };
    }

    /// `glBindBuffer`。
    pub fn bind_buffer(&self, target: GlEnum, buffer: GlUint) {
        // SAFETY: 数值参数。
        unsafe { self.gles.glBindBuffer(target, buffer) };
    }

    /// `glBindBufferBase`。
    pub fn bind_buffer_base(&self, target: GlEnum, index: GlUint, buffer: GlUint) {
        // SAFETY: 数值参数。
        unsafe { self.gles.glBindBufferBase(target, index, buffer) };
    }

    /// `glBufferData`，以 `data` 的全部字节初始化。
    pub fn buffer_data<T: GlPlainData>(&self, target: GlEnum, data: &[T], usage: GlEnum) {
        let bytes = core::mem::size_of_val(data) as GlSizeiptr;
        // SAFETY: GL 读取 `bytes` 字节，正是 `data` 的大小；`GlPlainData` 保证没有填充。
        unsafe {
            self.gles
                .glBufferData(target, bytes, data.as_ptr().cast::<c_void>(), usage);
        };
    }

    /// `glBufferData`，只分配 `bytes` 字节、不初始化内容。
    pub fn buffer_data_uninit(&self, target: GlEnum, bytes: usize, usage: GlEnum) {
        // SAFETY: 数据指针为空，GL 只分配存储。
        unsafe {
            self.gles
                .glBufferData(target, bytes as GlSizeiptr, core::ptr::null(), usage);
        };
    }

    /// `glBufferSubData`，写入 `data` 的全部字节。
    pub fn buffer_sub_data<T: GlPlainData>(&self, target: GlEnum, offset: GlIntptr, data: &[T]) {
        let bytes = core::mem::size_of_val(data) as GlSizeiptr;
        // SAFETY: GL 读取 `bytes` 字节，正是 `data` 的大小；`GlPlainData` 保证没有填充。
        unsafe {
            self.gles
                .glBufferSubData(target, offset, bytes, data.as_ptr().cast::<c_void>());
        };
    }

    /// `glMapBufferRange`。
    ///
    /// # Safety
    ///
    /// 返回的指针只在 [`GlApi::unmap_buffer`] 之前、且只在当前上下文所在线程上有效；
    /// 调用方按 `access` 声明的方向、在 `length` 字节内访问它。
    #[must_use]
    pub unsafe fn map_buffer_range(
        &self,
        target: GlEnum,
        offset: GlIntptr,
        length: GlSizeiptr,
        access: GlBitfield,
    ) -> *mut c_void {
        let _profile = pano_core::profile::ProfileScope::new("wait.gl.map");
        // SAFETY: 数值参数；返回指针的使用由调用方负责。
        unsafe { self.gles.glMapBufferRange(target, offset, length, access) }
    }

    /// `glUnmapBuffer`。返回 GL 是否报告映射期间内容完好。
    pub fn unmap_buffer(&self, target: GlEnum) -> bool {
        // SAFETY: 数值参数。
        let result = unsafe { self.gles.glUnmapBuffer(target) };
        result == crate::gl_types::GL_TRUE as GlBoolean
    }

    /// `glActiveTexture`。
    pub fn active_texture(&self, unit: GlEnum) {
        // SAFETY: 数值参数。
        unsafe { self.gles.glActiveTexture(unit) };
    }

    /// `glBindImageTexture`。
    #[expect(
        clippy::too_many_arguments,
        reason = "与 glBindImageTexture 的原型逐项对应"
    )]
    pub fn bind_image_texture(
        &self,
        unit: GlUint,
        texture: GlUint,
        level: GlInt,
        layered: GlBoolean,
        layer: GlInt,
        access: GlEnum,
        format: GlEnum,
    ) {
        // SAFETY: 数值参数。
        unsafe {
            self.gles
                .glBindImageTexture(unit, texture, level, layered, layer, access, format);
        };
    }

    /// `glDispatchCompute`。
    pub fn dispatch_compute(&self, x: GlUint, y: GlUint, z: GlUint) {
        // SAFETY: 数值参数。
        unsafe { self.gles.glDispatchCompute(x, y, z) };
    }

    /// `glMemoryBarrier`。
    pub fn memory_barrier(&self, barriers: GlBitfield) {
        // SAFETY: 数值参数。
        unsafe { self.gles.glMemoryBarrier(barriers) };
    }

    /// `glGenVertexArrays(1, ...)`。
    #[must_use]
    pub fn gen_vertex_array(&self) -> GlUint {
        let mut name: GlUint = 0;
        // SAFETY: 输出数组长度为 1，与 n 一致。
        unsafe { self.gles.glGenVertexArrays(1, &raw mut name) };
        name
    }

    /// `glDeleteVertexArrays(1, ...)`。
    pub fn delete_vertex_array(&self, name: GlUint) {
        // SAFETY: 输入数组长度为 1，与 n 一致。
        unsafe { self.gles.glDeleteVertexArrays(1, &raw const name) };
    }

    /// `glBindVertexArray`。
    pub fn bind_vertex_array(&self, array: GlUint) {
        // SAFETY: 数值参数。
        unsafe { self.gles.glBindVertexArray(array) };
    }

    /// `glVertexAttribPointer`，`offset` 是当前 `GL_ARRAY_BUFFER` 内的字节偏移。
    ///
    /// 这里只记录属性格式；真正的读取发生在绘制时，所以安全要求落在
    /// [`GlApi::draw_elements`] 与 [`GlApi::draw_arrays`] 上。
    pub fn vertex_attrib_pointer(
        &self,
        index: GlUint,
        size: GlInt,
        ty: GlEnum,
        normalized: GlBoolean,
        stride: GlSizei,
        offset: usize,
    ) {
        let pointer = core::ptr::without_provenance::<c_void>(offset);
        // SAFETY: 绑定了数组缓冲时 pointer 只是偏移，GL 在这里不解引用它。
        unsafe {
            self.gles
                .glVertexAttribPointer(index, size, ty, normalized, stride, pointer);
        };
    }

    /// `glEnableVertexAttribArray`。
    pub fn enable_vertex_attrib_array(&self, index: GlUint) {
        // SAFETY: 数值参数。
        unsafe { self.gles.glEnableVertexAttribArray(index) };
    }

    /// `glDrawArrays`。
    ///
    /// # Safety
    ///
    /// 每个启用的顶点属性都必须来自绑定的缓冲对象，且覆盖 `first + count` 个顶点。
    pub unsafe fn draw_arrays(&self, mode: GlEnum, first: GlInt, count: GlSizei) {
        // SAFETY: 调用方保证顶点属性来自缓冲对象且范围足够。
        unsafe { self.gles.glDrawArrays(mode, first, count) };
    }

    /// `glDrawElements`，`offset` 是当前 `GL_ELEMENT_ARRAY_BUFFER` 内的字节偏移。
    ///
    /// # Safety
    ///
    /// 当前 VAO 必须绑定了元素缓冲，且从 `offset` 起容纳 `count` 个索引；每个启用的顶点
    /// 属性都必须来自缓冲对象，且覆盖索引引用到的每一个顶点。
    pub unsafe fn draw_elements(&self, mode: GlEnum, count: GlSizei, ty: GlEnum, offset: usize) {
        let pointer = core::ptr::without_provenance::<c_void>(offset);
        // SAFETY: 调用方保证元素缓冲与顶点缓冲的范围。
        unsafe { self.gles.glDrawElements(mode, count, ty, pointer) };
    }

    /// `glDisable`。
    pub fn disable(&self, capability: GlEnum) {
        // SAFETY: 数值参数。
        unsafe { self.gles.glDisable(capability) };
    }

    /// `glClearColor`。
    pub fn clear_color(&self, red: GlFloat, green: GlFloat, blue: GlFloat, alpha: GlFloat) {
        // SAFETY: 数值参数。
        unsafe { self.gles.glClearColor(red, green, blue, alpha) };
    }

    /// `glClear`。
    pub fn clear(&self, mask: GlBitfield) {
        // SAFETY: 数值参数。
        unsafe { self.gles.glClear(mask) };
    }

    /// `glFlush`。
    pub fn flush(&self) {
        // SAFETY: 无参数。
        unsafe { self.gles.glFlush() };
    }

    /// `glFinish`。
    pub fn finish(&self) {
        let _profile = pano_core::profile::ProfileScope::new("wait.gl.finish");
        // SAFETY: 无参数。
        unsafe { self.gles.glFinish() };
    }
}

/// 截到第一个 NUL，与 C++ 用 `log.c_str()` 拼接诊断时的效果一致。
fn nul_terminated(bytes: &[u8]) -> String {
    let end = bytes
        .iter()
        .position(|&byte| byte == 0)
        .unwrap_or(bytes.len());
    String::from_utf8_lossy(bytes.get(..end).unwrap_or_default()).into_owned()
}

/// 取一次 GL 错误码并排空错误队列。不排空的话下一次调用会误报上一次的失败。
///
/// # Errors
///
/// 有错误码时返回 [`ErrorCode::IoError`]，说明里带 `stage` 与十六进制错误码。
pub fn check_gl_error(api: &GlApi, stage: &str) -> Status {
    if !api.loaded() {
        return Ok(());
    }
    let error = api.get_error();
    if error == GL_NO_ERROR {
        return Ok(());
    }
    // 排空错误队列，否则下一次调用会误报这一次的失败。
    while api.get_error() != GL_NO_ERROR {}
    Err(Error::new(
        domain::PLATFORM,
        ErrorCode::IoError,
        format!(
            "OpenGL ES {stage} 失败，glGetError=0x{:04x}",
            error & 0xFFFF
        ),
    ))
}
