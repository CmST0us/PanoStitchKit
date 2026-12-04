// SPDX-License-Identifier: LicenseRef-Proprietary

//! 无头 OpenGL ES 上下文：EGL display、ES 3.1 上下文、设备信息与 program 缓存。
//!
//! 它是所有 GLES kernel 包共用的那一份状态。拆出来的理由与 Metal provider 相同：**每个
//! kernel 包都需要它，但没有一个 kernel 包应该拥有它**。
//!
//! display 的获取顺序是 CUDA 对应的 EGL 设备 → surfaceless（Mesa）→ 默认 → GBM
//! （仅 Linux，专有 Mali），让同一份实现覆盖容器、无头服务器、桌面会话与板子。compute
//! shader 需要 ES 3.1，不接受降级到 3.0——降级会让 kernel 在链接期才失败，而且错误信息
//! 毫无线索。
//!
//! ## 共享句柄
//!
//! C++ 里资源池、DMA-BUF 导入缓存与域适配器都只引用上下文。Rust 里它们持有
//! [`GlesContextHandle`]：入口表、display 与 EGL 上下文句柄的共享快照，上下文复位时
//! 一起失效。program 缓存仍然只属于 [`GlesContext`]，编译 program 需要 `&mut`。

use core::ffi::c_void;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use pano_contracts::Completion;
use pano_core::{Error, ErrorCode, Result, Status, domain};
use pano_sys_gles as sys;

use crate::gl_api::GlApi;
use crate::gl_types::{
    EGL_CONTEXT_MAJOR_VERSION, EGL_CONTEXT_MINOR_VERSION, EGL_NO_HANDLE, EGL_NONE,
    EGL_OPENGL_ES_API, EGL_OPENGL_ES3_BIT, EGL_PBUFFER_BIT, EGL_PLATFORM_DEVICE_EXT,
    EGL_PLATFORM_SURFACELESS_MESA, EGL_RENDERABLE_TYPE, EGL_SURFACE_TYPE, EGL_TRUE, EglBoolean,
    EglDisplay, EglEnum, EglInt, GL_COMPILE_STATUS, GL_COMPUTE_SHADER, GL_FRAGMENT_SHADER,
    GL_INFO_LOG_LENGTH, GL_LINK_STATUS, GL_MAX_COMPUTE_WORK_GROUP_INVOCATIONS, GL_MAX_TEXTURE_SIZE,
    GL_RENDERER, GL_TRUE, GL_VENDOR, GL_VERSION, GL_VERTEX_SHADER, GlEnum, GlInt, GlUint,
};

/// 上下文的生命周期阶段。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ContextState {
    /// 还没尝试初始化。
    #[default]
    Idle,
    /// 已就绪。
    Ready,
    /// 初始化失败，原因已返回。再次 [`GlesContext::initialize`] 会重试。
    Failed,
}

/// 设备信息。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DeviceInfo {
    /// `GL_RENDERER`。
    pub renderer: String,
    /// `GL_VENDOR`。
    pub vendor: String,
    /// `GL_VERSION`。
    pub api_version: String,
    /// `GL_MAX_TEXTURE_SIZE`。
    pub max_texture_size: usize,
    /// `GL_MAX_COMPUTE_WORK_GROUP_INVOCATIONS`。
    pub max_compute_invocations: usize,
    /// llvmpipe / softpipe / swiftshader / swrast 都是 CPU 光栅化实现。调用方需要据此
    /// 判断这条链路**不能**当作硬件加速使用——它能跑出正确结果，但比 host provider 还慢。
    pub software_rasterizer: bool,
}

/// 一个 EGL 句柄（display、上下文、GBM 设备）。
///
/// 以暴露了来源的地址保存：EGL 句柄是不透明令牌，可以在任何线程上传给 EGL（真正的线程
/// 约束是"上下文在哪个线程 current"，由 `eglMakeCurrent` 管），所以持有它的结构体可以
/// 跨线程移动。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct EglHandle(usize);

impl EglHandle {
    pub(crate) fn from_ptr(pointer: *mut c_void) -> Self {
        Self(pointer.expose_provenance())
    }

    pub(crate) fn ptr(self) -> *mut c_void {
        core::ptr::with_exposed_provenance_mut(self.0)
    }

    pub(crate) fn is_null(self) -> bool {
        self.0 == 0
    }
}

/// Surfaceless ES context for a dedicated worker operating on textures in the parent share group.
pub struct TextureWorkerContext {
    api: Arc<GlApi>,
    display: EglHandle,
    context: EglHandle,
    queue: Option<Arc<crate::fence::EglCommandQueue>>,
    _parent: Arc<Mutex<GlesContext>>,
}

impl TextureWorkerContext {
    /// Create a second context with the parent's exact EGL config and share group.
    /// # Errors
    /// Propagates EGL initialization and context creation errors.
    pub fn new(parent: &Arc<Mutex<GlesContext>>) -> Result<Self> {
        let gl = parent.lock().unwrap_or_else(PoisonError::into_inner);
        let api = gl.loaded_api()?;
        let attrs = [
            EGL_CONTEXT_MAJOR_VERSION,
            3,
            EGL_CONTEXT_MINOR_VERSION,
            1,
            EGL_NONE,
        ];
        if api.egl_bind_api(EGL_OPENGL_ES_API as EglEnum) != EGL_TRUE as EglBoolean {
            return Err(not_initialized());
        }
        let child =
            api.egl_create_context(gl.display.ptr(), gl.config.ptr(), gl.context.ptr(), &attrs);
        if child.is_null() {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::Unsupported,
                "Cannot create shared texture context",
            ));
        }
        Ok(Self {
            queue: gl
                .command_queue
                .as_ref()
                .and_then(|_| crate::fence::EglCommandQueue::new(&api, gl.display)),
            api,
            display: gl.display,
            context: EglHandle::from_ptr(child),
            _parent: parent.clone(),
        })
    }

    /// Publish a flushed fence on this current worker context after CUDA unmaps the eyes.
    /// If EGL cannot publish a fence, the consumer waits for the exact CUDA marker.
    pub fn completion_after_unmap(&self, cuda: Completion) -> Completion {
        self.queue
            .as_ref()
            .and_then(|queue| queue.publish().ok())
            .unwrap_or(cuda)
    }

    /// Order the producer's flushed fence before CUDA maps this texture on the current worker.
    ///
    /// # Errors
    /// Propagates producer failures and driver errors inserting a cross-context wait.
    pub fn wait_before_cuda_map(&self, ready: &Completion) -> Status {
        if let (Some(queue), Some(fence)) =
            (&self.queue, ready.native_signal::<crate::fence::EglFence>())
        {
            if queue.can_wait(fence) {
                return queue.wait_on(fence);
            }
        }
        ready.wait()
    }

    /// 在共享纹理上下文执行，随后恢复本线程原有的 EGL 绑定。
    ///
    /// # Errors
    /// 查询或绑定上下文失败时返回错误。
    pub fn with_current<T>(&mut self, operation: impl FnOnce(&Self) -> Result<T>) -> Result<T> {
        struct Restore<'a>(&'a TextureWorkerContext, crate::gl_api::CurrentBinding);
        impl Drop for Restore<'_> {
            fn drop(&mut self) {
                let binding = self.1;
                let display = if binding.display.is_null() {
                    self.0.display.ptr()
                } else {
                    binding.display
                };
                self.0
                    .api
                    .egl_make_current(display, binding.draw, binding.read, binding.context);
            }
        }
        if !self.api.loaded() {
            return Err(not_initialized());
        }
        let previous = self.api.current_binding().ok_or_else(not_initialized)?;
        make_current_with(&self.api, self.display, self.context)?;
        let _restore = Restore(self, previous);
        operation(self)
    }
}

impl Drop for TextureWorkerContext {
    fn drop(&mut self) {
        self.api
            .egl_destroy_context(self.display.ptr(), self.context.ptr());
    }
}

struct Live {
    api: Arc<GlApi>,
    display: EglHandle,
    context: EglHandle,
}

/// 上下文的共享句柄：入口表、display 与 EGL 上下文。
///
/// 引用上下文的长期对象（DMA-BUF 导入缓存、域适配器）持有它。上下文就绪时它给出同一
/// 份入口表与句柄；上下文复位或析构后 [`GlesContextHandle::ready`] 变为 false，持有者
/// 据此如实报告未就绪——与 C++ 里它们检查 `context.state()` 一致。
#[derive(Clone, Default)]
pub struct GlesContextHandle {
    live: Arc<Mutex<Option<Live>>>,
}

impl core::fmt::Debug for GlesContextHandle {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("GlesContextHandle")
            .field("ready", &self.ready())
            .finish()
    }
}

impl GlesContextHandle {
    fn lock(&self) -> MutexGuard<'_, Option<Live>> {
        self.live.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn set(&self, live: Option<Live>) {
        *self.lock() = live;
    }

    fn snapshot(&self) -> Option<(Arc<GlApi>, EglHandle, EglHandle)> {
        self.lock()
            .as_ref()
            .map(|live| (Arc::clone(&live.api), live.display, live.context))
    }

    /// 上下文是否就绪。
    #[must_use]
    pub fn ready(&self) -> bool {
        self.lock().is_some()
    }

    /// 入口表。上下文未就绪时为 `None`。
    #[must_use]
    pub fn api(&self) -> Option<Arc<GlApi>> {
        self.snapshot().map(|(api, _, _)| api)
    }

    /// EGL display。上下文未就绪时为空句柄。
    #[must_use]
    pub fn display(&self) -> EglDisplay {
        self.snapshot()
            .map_or(EGL_NO_HANDLE, |(_, display, _)| display.ptr())
    }

    /// 把当前线程切到这个上下文。
    ///
    /// # Errors
    ///
    /// 未就绪返回 [`ErrorCode::NotReady`]；`eglMakeCurrent` 失败返回
    /// [`ErrorCode::DeviceLost`]。
    pub fn make_current(&self) -> Status {
        let Some((api, display, context)) = self.snapshot() else {
            return Err(not_initialized());
        };
        make_current_with(&api, display, context)
    }
}

fn not_initialized() -> Error {
    Error::new(
        domain::PLATFORM,
        ErrorCode::NotReady,
        "GLES 上下文尚未初始化",
    )
}

fn make_current_with(api: &GlApi, display: EglHandle, context: EglHandle) -> Status {
    // Query the thread's actual binding. Other libraries may have changed it.
    if api.current_binding().is_some_and(|binding| {
        binding.context == context.ptr()
            && binding.display == display.ptr()
            && binding.draw.is_null()
            && binding.read.is_null()
    }) {
        return Ok(());
    }
    if !api.egl_make_current(display.ptr(), EGL_NO_HANDLE, EGL_NO_HANDLE, context.ptr()) {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::DeviceLost,
            "无法把 GLES 上下文切到当前线程",
        ));
    }
    Ok(())
}

/// 专有 Mali 的无头入口：GBM 设备与它背后的 DRM 节点。
#[cfg(target_os = "linux")]
struct GbmDisplay {
    library: sys::GbmLibrary,
    device: EglHandle,
    // 析构时关闭 DRM 节点；必须晚于 `gbm_device_destroy`，见 `GlesContext::release`。
    fd: std::os::fd::OwnedFd,
}

#[derive(Clone, Copy, Debug)]
struct Program {
    object: GlUint,
    fingerprint: u64,
}

/// 无头 OpenGL ES 3.1 上下文。
///
/// GL 上下文是线程绑定的：跨线程使用前必须 [`GlesContext::make_current`]——静默地在
/// 错误线程上调用 GL 是段错误，不是错误码。
pub struct GlesContext {
    handle: GlesContextHandle,
    command_queue: Option<Arc<crate::fence::EglCommandQueue>>,
    api: Option<Arc<GlApi>>,
    phase: ContextState,
    config: EglHandle,
    display: EglHandle,
    context: EglHandle,
    #[cfg(target_os = "linux")]
    gbm: Option<GbmDisplay>,
    info: DeviceInfo,
    // 名字 → (program, 源码指纹)。指纹用来挡住"同名不同源"。
    programs: HashMap<String, Program>,
}

impl core::fmt::Debug for GlesContext {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("GlesContext")
            .field("state", &self.phase)
            .field("info", &self.info)
            .field("programs", &self.programs.len())
            .finish_non_exhaustive()
    }
}

impl Default for GlesContext {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for GlesContext {
    fn drop(&mut self) {
        self.release();
    }
}

type GetPlatformDisplay = unsafe extern "C" fn(EglEnum, *mut c_void, *const EglInt) -> EglDisplay;

/// 每个候选都要 `eglInitialize` 成功才算数——拿到一个非空 display 却没能初始化，后面
/// 每一步都会以毫无线索的方式失败。
fn try_display(api: &GlApi, candidate: EglDisplay, display: &mut EglHandle) -> bool {
    if candidate.is_null() {
        return false;
    }
    if !api.egl_initialize(candidate) {
        return false;
    }
    *display = EglHandle::from_ptr(candidate);
    true
}

fn platform_display(get: GetPlatformDisplay, platform: EglInt, native: *mut c_void) -> EglDisplay {
    // SAFETY: 入口来自 `eglGetPlatformDisplayEXT`；属性表为空是允许的，native 是平台
    // 约定的句柄（surfaceless 为空，device 和 GBM 传各自的设备指针）。
    unsafe { get(platform as EglEnum, native, core::ptr::null()) }
}

/// 找到与视频编解码器使用同一 CUDA 序号的 EGL 设备。
fn cuda_egl_device(api: &GlApi, ordinal: sys::EGLAttrib) -> Option<sys::EGLDeviceEXT> {
    use crate::gl_api::ProcAddress;
    // SAFETY: EGL_EXT_device_base 声明了该入口的原型。
    let enumerate = unsafe {
        core::mem::transmute::<ProcAddress, sys::PFNEGLQUERYDEVICESEXTPROC>(
            api.proc_address(c"eglQueryDevicesEXT"),
        )
    }?;
    // SAFETY: 查询的入口名与 PFNEGLQUERYDEVICEATTRIBEXTPROC 一致。
    let attribute = unsafe {
        core::mem::transmute::<ProcAddress, sys::PFNEGLQUERYDEVICEATTRIBEXTPROC>(
            api.proc_address(c"eglQueryDeviceAttribEXT"),
        )
    }?;
    let mut count = 0;
    // SAFETY: 空数组只查询设备数。
    if unsafe { enumerate(0, core::ptr::null_mut(), &raw mut count) } == 0 || count <= 0 {
        return None;
    }
    let mut devices = vec![core::ptr::null_mut(); usize::try_from(count).ok()?];
    // SAFETY: 数组可容纳 count 个句柄，EGL 写回实际数量。
    if unsafe { enumerate(count, devices.as_mut_ptr(), &raw mut count) } == 0 {
        return None;
    }
    devices.truncate(usize::try_from(count).ok()?);
    devices.into_iter().find(|&device| {
        let mut cuda_device = -1;
        // SAFETY: 设备句柄由 EGL 枚举得到，输出属性占一个 EGLAttrib。
        let ok = unsafe { attribute(device, sys::EGL_CUDA_DEVICE_NV, &raw mut cuda_device) };
        ok != 0 && cuda_device == ordinal
    })
}

impl GlesContext {
    /// 新建一个尚未初始化的上下文。
    #[must_use]
    pub fn new() -> Self {
        Self {
            handle: GlesContextHandle::default(),
            command_queue: None,
            api: None,
            phase: ContextState::Idle,
            config: EglHandle::default(),
            display: EglHandle::default(),
            context: EglHandle::default(),
            #[cfg(target_os = "linux")]
            gbm: None,
            info: DeviceInfo::default(),
            programs: HashMap::new(),
        }
    }

    /// 生命周期阶段。
    #[must_use]
    pub fn state(&self) -> ContextState {
        self.phase
    }

    /// 设备信息。未就绪时为默认值。
    #[must_use]
    pub fn device_info(&self) -> &DeviceInfo {
        &self.info
    }

    /// 入口表。未加载时为 `None`。
    #[must_use]
    pub fn api(&self) -> Option<&Arc<GlApi>> {
        self.api.as_ref()
    }

    /// 已加载的入口表。kernel 在 [`GlesContext::make_current`] 之后用它。
    ///
    /// # Errors
    ///
    /// 上下文未就绪时返回 [`ErrorCode::NotReady`]。
    pub fn loaded_api(&self) -> Result<Arc<GlApi>> {
        match &self.api {
            Some(api) if self.phase == ContextState::Ready && api.loaded() => Ok(Arc::clone(api)),
            _ => Err(not_initialized()),
        }
    }

    /// EGL display。DMA-BUF 导入与扩展查询需要它——扩展字符串必须按 display 查，按
    /// `EGL_NO_DISPLAY` 查到的是客户端扩展，那是另一张表。
    #[must_use]
    pub fn display(&self) -> EglDisplay {
        self.display.ptr()
    }

    /// 共享句柄。见模块文档。
    #[must_use]
    pub fn handle(&self) -> &GlesContextHandle {
        &self.handle
    }

    /// 释放全部 GL 对象、销毁上下文、关闭库。之后可以重新 [`GlesContext::initialize`]。
    pub fn reset(&mut self) {
        self.release();
    }

    fn release(&mut self) {
        // 先让共享句柄失效：持有者此后不会再拿着即将销毁的上下文去 make-current。
        self.handle.set(None);
        self.command_queue = None;
        if let Some(api) = &self.api {
            if api.loaded() && !self.display.is_null() {
                // GL 对象必须在上下文还 current 的时候删；顺序反了就是泄漏。
                if !self.context.is_null() {
                    let display = self.display.ptr();
                    api.egl_make_current(display, EGL_NO_HANDLE, EGL_NO_HANDLE, self.context.ptr());
                    for program in self.programs.values() {
                        if program.object != 0 {
                            api.delete_program(program.object);
                        }
                    }
                    api.egl_make_current(display, EGL_NO_HANDLE, EGL_NO_HANDLE, EGL_NO_HANDLE);
                    api.egl_destroy_context(display, self.context.ptr());
                }
                // display 是进程级共享的，这里只放掉自己这一份引用。eglTerminate 会作用于
                // 同一 display 的**所有**使用者，所以不调用它。
                //
                // GBM display 例外：它属于我们独占的 native 设备。先销毁 EGL，再释放设备、
                // 它的 fd 与 GBM 库。
                #[cfg(target_os = "linux")]
                if self.gbm.is_some() {
                    api.egl_terminate(self.display.ptr());
                }
            }
        }
        #[cfg(target_os = "linux")]
        if let Some(gbm) = self.gbm.take() {
            // SAFETY: device 由同一个库的 `gbm_create_device` 创建，只在这里销毁一次。
            unsafe {
                gbm.library
                    .gbm_device_destroy(gbm.device.ptr().cast::<sys::gbm_device>());
            };
            // 字段析构顺序：先关 DRM 节点，再关 GBM 库。
            let GbmDisplay { library, fd, .. } = gbm;
            drop(fd);
            drop(library);
        }
        self.programs.clear();
        self.context = EglHandle::default();
        self.display = EglHandle::default();
        self.info = DeviceInfo::default();
        if let Some(api) = self.api.take() {
            api.mark_unloaded();
        }
        self.phase = ContextState::Idle;
    }

    fn fail(&mut self, error: Error) -> Status {
        self.release();
        self.phase = ContextState::Failed;
        Err(error)
    }

    /// 加载入口表、取 display、建 ES 3.1 上下文并 make-current。已就绪时是空操作。
    ///
    /// # Errors
    ///
    /// 没有 GLES 库、没有可用 display、不支持 ES 3.1 时返回
    /// [`ErrorCode::Unsupported`]；make-current 失败返回 [`ErrorCode::DeviceLost`]。
    pub fn initialize(&mut self) -> Status {
        if self.phase == ContextState::Ready {
            return Ok(());
        }
        self.release();

        let api = match GlApi::load() {
            Ok(api) => Arc::new(api),
            Err(error) => {
                self.phase = ContextState::Failed;
                return Err(error);
            }
        };
        self.api = Some(Arc::clone(&api));

        // 有 NVIDIA 硬件的机器上，Mesa 也可能成功初始化 llvmpipe。
        let address = api.proc_address(c"eglGetPlatformDisplayEXT");
        // SAFETY: 这个名字的入口原型就是 `PFNEGLGETPLATFORMDISPLAYEXTPROC`；两边都是
        // 同样大小的可空函数指针。
        let get_platform_display: sys::PFNEGLGETPLATFORMDISPLAYEXTPROC = unsafe {
            core::mem::transmute::<crate::gl_api::ProcAddress, sys::PFNEGLGETPLATFORMDISPLAYEXTPROC>(
                address,
            )
        };
        let mut display = EglHandle::default();
        let mut cuda_display = false;
        if let Some(get) = get_platform_display {
            if let Some(device) = cuda_egl_device(&api, 0) {
                cuda_display = try_display(
                    &api,
                    platform_display(get, EGL_PLATFORM_DEVICE_EXT, device),
                    &mut display,
                );
            }
            if display.is_null() {
                try_display(
                    &api,
                    platform_display(get, EGL_PLATFORM_SURFACELESS_MESA, EGL_NO_HANDLE),
                    &mut display,
                );
            }
        }
        if display.is_null() {
            try_display(&api, api.egl_get_display(EGL_NO_HANDLE), &mut display);
        }
        #[cfg(target_os = "linux")]
        if display.is_null() {
            if let Some(get) = get_platform_display {
                self.gbm = open_gbm_display(&api, get, &mut display);
            }
        }
        self.display = display;
        if self.display.is_null() {
            self.phase = ContextState::Failed;
            if let Some(api) = self.api.take() {
                api.mark_unloaded();
            }
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::Unsupported,
                "没有可用的 EGL display，无法建立无头 GLES 上下文",
            ));
        }

        if api.egl_bind_api(EGL_OPENGL_ES_API as EglEnum) != EGL_TRUE as EglBoolean {
            return self.fail(Error::new(
                domain::PLATFORM,
                ErrorCode::Unsupported,
                "当前 EGL 实现不支持 OpenGL ES API",
            ));
        }

        #[cfg_attr(
            not(target_os = "linux"),
            expect(unused_mut, reason = "只有 GBM 路径改写它")
        )]
        let mut surface_type = EGL_PBUFFER_BIT;
        // GBM 驱动可能只公布 window 配置；渲染仍然只用离屏 FBO 与
        // EGL_KHR_surfaceless_context，从不需要显示窗口。
        #[cfg(target_os = "linux")]
        if self.gbm.is_some() {
            surface_type = crate::gl_types::EGL_WINDOW_BIT;
        }
        let config_attributes = [
            EGL_SURFACE_TYPE,
            surface_type,
            EGL_RENDERABLE_TYPE,
            EGL_OPENGL_ES3_BIT,
            EGL_NONE,
        ];
        let (chosen, config, count) = api.egl_choose_config(self.display.ptr(), &config_attributes);
        if !chosen || count < 1 {
            return self.fail(Error::new(
                domain::PLATFORM,
                ErrorCode::Unsupported,
                "没有可用的 OpenGL ES 3 EGLConfig",
            ));
        }

        // compute shader 需要 ES 3.1，不接受降级到 3.0。
        let context_attributes = [
            EGL_CONTEXT_MAJOR_VERSION,
            3,
            EGL_CONTEXT_MINOR_VERSION,
            1,
            EGL_NONE,
        ];
        let context = api.egl_create_context(
            self.display.ptr(),
            config,
            EGL_NO_HANDLE,
            &context_attributes,
        );
        if context.is_null() {
            return self.fail(Error::new(
                domain::PLATFORM,
                ErrorCode::Unsupported,
                "无法创建 OpenGL ES 3.1 上下文；GPU 计算需要 compute shader",
            ));
        }
        self.config = EglHandle::from_ptr(config);
        self.context = EglHandle::from_ptr(context);

        // phase 要先置 ready，make_current 才肯做事。失败时再退回去。
        self.phase = ContextState::Ready;
        self.handle.set(Some(Live {
            api: Arc::clone(&api),
            display: self.display,
            context: self.context,
        }));
        if let Err(error) = self.make_current() {
            return self.fail(error);
        }
        if cuda_display {
            self.command_queue = crate::fence::EglCommandQueue::new(&api, display);
        }

        let renderer = api.get_string(GL_RENDERER).unwrap_or_default();
        let vendor = api.get_string(GL_VENDOR).unwrap_or_default();
        let api_version = api.get_string(GL_VERSION).unwrap_or_default();
        // SAFETY: GL_MAX_TEXTURE_SIZE 只写回一个整数。
        let max_texture_size = unsafe { api.get_integer(GL_MAX_TEXTURE_SIZE) };
        // SAFETY: GL_MAX_COMPUTE_WORK_GROUP_INVOCATIONS 只写回一个整数。
        let max_invocations = unsafe { api.get_integer(GL_MAX_COMPUTE_WORK_GROUP_INVOCATIONS) };
        let name = renderer.to_ascii_lowercase();
        self.info = DeviceInfo {
            software_rasterizer: name.contains("llvmpipe")
                || name.contains("softpipe")
                || name.contains("swiftshader")
                || name.contains("swrast"),
            renderer,
            vendor,
            api_version,
            max_texture_size: usize::try_from(max_texture_size.max(0)).unwrap_or(0),
            max_compute_invocations: usize::try_from(max_invocations.max(0)).unwrap_or(0),
        };
        Ok(())
    }

    /// 把当前线程切到这个上下文。GL 上下文是线程绑定的，跨线程使用必须显式切换。
    ///
    /// # Errors
    ///
    /// 未就绪返回 [`ErrorCode::NotReady`]；`eglMakeCurrent` 失败返回
    /// [`ErrorCode::DeviceLost`]。
    pub fn make_current(&self) -> Status {
        if self.phase != ContextState::Ready {
            return Err(not_initialized());
        }
        let Some(api) = &self.api else {
            return Err(not_initialized());
        };
        make_current_with(api, self.display, self.context)
    }

    /// Publish the command stream's current position. Call with this context current.
    ///
    /// # Errors
    /// Reports a missing context or a driver failure creating its fence.
    pub fn publish_completion(&self) -> Result<Completion> {
        if let Some(queue) = &self.command_queue {
            return queue.publish();
        }
        crate::fence::publish_fence(
            self.api.as_ref().ok_or_else(not_initialized)?,
            self.display(),
        )
    }

    /// Acquire the graphics context for a submission. Its own preceding commands are
    /// ordered by GL. Other producers may need this mutex to finish, so wait outside it.
    ///
    /// # Errors
    /// Propagates producer failures, a poisoned mutex, or a context reset while waiting.
    pub fn lock_after<'a, 'i>(
        context: &'a Mutex<Self>,
        inputs: impl IntoIterator<Item = &'i Completion>,
    ) -> Result<MutexGuard<'a, Self>> {
        let lock = || {
            context.lock().map_err(|_| {
                Error::new(
                    domain::PLATFORM,
                    ErrorCode::InternalError,
                    "GLES context mutex poisoned",
                )
            })
        };
        let mut guard = lock()?;
        let mut waited_fence = None;
        for input in inputs {
            if input.ordered_before(guard.command_queue.as_ref().map(|q| &q.id)) {
                continue;
            }
            if let (Some(queue), Some(fence)) = (
                &guard.command_queue,
                input.native_signal::<crate::fence::EglFence>(),
            ) {
                if queue.can_wait(fence) {
                    if !waited_fence.is_some_and(|previous| core::ptr::eq(previous, fence)) {
                        guard.make_current()?;
                        queue.wait_on(fence)?;
                        waited_fence = Some(fence);
                    }
                    continue;
                }
            }
            let generation = guard.loaded_api()?;
            drop(guard);
            input.wait()?;
            guard = lock()?;
            if !Arc::ptr_eq(&generation, &guard.loaded_api()?) {
                return Err(Error::new(
                    domain::PLATFORM,
                    ErrorCode::DeviceLost,
                    "GLES context reset during input wait",
                ));
            }
        }
        Ok(guard)
    }

    /// 已缓存的 program。没编译过时返回 [`ErrorCode::InvalidArgument`]——问一个不存在
    /// 的名字是调用方的错，不是设备能力问题。
    ///
    /// # Errors
    ///
    /// 见上。
    pub fn cached_program(&self, name: &str) -> Result<GlUint> {
        self.programs
            .get(name)
            .map(|program| program.object)
            .ok_or_else(|| {
                Error::new(
                    domain::PLATFORM,
                    ErrorCode::InvalidArgument,
                    format!("没有名为 {name} 的 GLES program"),
                )
            })
    }

    /// 已缓存的 program 数。
    #[must_use]
    pub fn cached_program_count(&self) -> usize {
        self.programs.len()
    }

    fn cached_or_conflict(&self, name: &str, fingerprint: u64) -> Option<Result<GlUint>> {
        let found = self.programs.get(name)?;
        // 同名但源码不同：多半是名字撞了，而不是有意替换。静默返回旧的那个会让调用方
        // 拿到一个完全不相干的 program。
        if found.fingerprint != fingerprint {
            return Some(Err(Error::new(
                domain::PLATFORM,
                ErrorCode::ResourceMismatch,
                format!("program 名字 {name} 已被另一份源码占用"),
            )));
        }
        Some(Ok(found.object))
    }

    /// 按名字取 compute program；缓存命中时不重新编译。同名重复注册不同源码会被拒绝。
    ///
    /// # Errors
    ///
    /// 未就绪返回 [`ErrorCode::NotReady`]；同名不同源返回
    /// [`ErrorCode::ResourceMismatch`]；编译或链接失败返回 [`ErrorCode::IoError`] 并带上
    /// 编译器的原话。
    pub fn compute_program(&mut self, name: &str, source: &str) -> Result<GlUint> {
        if self.phase != ContextState::Ready {
            return Err(not_initialized());
        }
        let fingerprint = fingerprint_of(&[source]);
        if let Some(cached) = self.cached_or_conflict(name, fingerprint) {
            return cached;
        }
        let api = self.loaded_api()?;
        let shader = compile_shader(&api, GL_COMPUTE_SHADER, source, name)?;
        let program = link_program(&api, &[shader], name)?;
        self.programs.insert(
            name.to_owned(),
            Program {
                object: program,
                fingerprint,
            },
        );
        Ok(program)
    }

    /// 顶点 + 片元 program，规则同 [`GlesContext::compute_program`]。
    ///
    /// # Errors
    ///
    /// 同 [`GlesContext::compute_program`]。
    pub fn render_program(
        &mut self,
        name: &str,
        vertex_source: &str,
        fragment_source: &str,
    ) -> Result<GlUint> {
        if self.phase != ContextState::Ready {
            return Err(not_initialized());
        }
        let fingerprint = fingerprint_of(&[vertex_source, fragment_source]);
        if let Some(cached) = self.cached_or_conflict(name, fingerprint) {
            return cached;
        }
        let api = self.loaded_api()?;
        let vertex = compile_shader(
            &api,
            GL_VERTEX_SHADER,
            vertex_source,
            &format!("{name}.vertex"),
        )?;
        let fragment = match compile_shader(
            &api,
            GL_FRAGMENT_SHADER,
            fragment_source,
            &format!("{name}.fragment"),
        ) {
            Ok(fragment) => fragment,
            Err(error) => {
                api.delete_shader(vertex);
                return Err(error);
            }
        };
        let program = link_program(&api, &[vertex, fragment], name)?;
        self.programs.insert(
            name.to_owned(),
            Program {
                object: program,
                fingerprint,
            },
        );
        Ok(program)
    }
}

#[cfg(target_os = "linux")]
fn open_gbm_display(
    api: &GlApi,
    get: GetPlatformDisplay,
    display: &mut EglHandle,
) -> Option<GbmDisplay> {
    use std::os::fd::{AsRawFd, OwnedFd};

    use sys::libloading::os::unix::{Library, RTLD_LOCAL, RTLD_NOW};

    // 专有 Mali 的无头入口是 GBM，不是 Mesa surfaceless。可选加载：可移植构建与没有 GBM
    // 的系统沿用前面的路径。
    // SAFETY: 打开平台的 GBM 库会运行它的初始化代码，与 C++ 的 `dlopen` 相同。
    let library =
        unsafe { Library::open(Some(sys::GBM_LIBRARY_NAME), RTLD_NOW | RTLD_LOCAL) }.ok()?;
    // SAFETY: 两个入口的原型来自 wrapper_gbm.h，与 Mesa <gbm.h> 一致；缺任何一个都整体
    // 放弃，与 C++ 的 `create && destroy` 一致。
    let library = unsafe { sys::GbmLibrary::from_library(library) }.ok()?;
    for card in 0..16_u32 {
        let path = format!("/dev/dri/card{card}");
        // std 打开文件时总是带 O_CLOEXEC，与 C++ 的 `O_RDWR | O_CLOEXEC` 一致。
        let Ok(file) = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path)
        else {
            continue;
        };
        let fd = OwnedFd::from(file);
        // SAFETY: fd 是刚打开、在本次调用期间有效的 DRM 节点。
        let device = unsafe { library.gbm_create_device(fd.as_raw_fd()) };
        if !device.is_null()
            && try_display(
                api,
                platform_display(
                    get,
                    crate::gl_types::EGL_PLATFORM_GBM_KHR,
                    device.cast::<c_void>(),
                ),
                display,
            )
        {
            return Some(GbmDisplay {
                library,
                device: EglHandle::from_ptr(device.cast::<c_void>()),
                fd,
            });
        }
        if !device.is_null() {
            // SAFETY: device 由同一个库创建，此后不再使用。
            unsafe { library.gbm_device_destroy(device) };
        }
        drop(fd);
    }
    None
}

fn compile_shader(api: &GlApi, ty: GlEnum, source: &str, label: &str) -> Result<GlUint> {
    let shader = api.create_shader(ty);
    if shader == 0 {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::IoError,
            format!("无法创建着色器 {label}"),
        ));
    }
    if let Err(error) = api.shader_source(shader, source) {
        api.delete_shader(shader);
        return Err(error);
    }
    api.compile_shader(shader);
    let compiled = api.get_shader_iv(shader, GL_COMPILE_STATUS);
    if compiled != GL_TRUE as GlInt {
        let length = api.get_shader_iv(shader, GL_INFO_LOG_LENGTH);
        let log = api.get_shader_info_log(shader, length);
        api.delete_shader(shader);
        // 编译器的原话要带出去。丢掉它等于让调用方对着一行"编译失败"猜。
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::IoError,
            format!("着色器 {label} 编译失败: {log}"),
        ));
    }
    Ok(shader)
}

fn link_program(api: &GlApi, shaders: &[GlUint], label: &str) -> Result<GlUint> {
    let program = api.create_program();
    if program == 0 {
        for &shader in shaders {
            api.delete_shader(shader);
        }
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::IoError,
            format!("无法创建 program {label}"),
        ));
    }
    for &shader in shaders {
        api.attach_shader(program, shader);
    }
    api.link_program(program);
    // attach 之后就能删：program 持有引用，链接完成后 shader 对象不再需要。
    for &shader in shaders {
        api.delete_shader(shader);
    }
    let linked = api.get_program_iv(program, GL_LINK_STATUS);
    if linked != GL_TRUE as GlInt {
        let length = api.get_program_iv(program, GL_INFO_LOG_LENGTH);
        let log = api.get_program_info_log(program, length);
        api.delete_program(program);
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::IoError,
            format!("program {label} 链接失败: {log}"),
        ));
    }
    Ok(program)
}

/// FNV-1a，每段源码之后再混入一个 0xFF 作分隔，与 C++ 的 `fingerprintOf` 逐字一致。
fn fingerprint_of(sources: &[&str]) -> u64 {
    let mut hash: u64 = 14_695_981_039_346_656_037;
    for source in sources {
        for &byte in source.as_bytes() {
            hash = (hash ^ u64::from(byte)).wrapping_mul(1_099_511_628_211);
        }
        hash = (hash ^ 0xFF).wrapping_mul(1_099_511_628_211);
    }
    hash
}

#[cfg(test)]
mod command_queue_tests {
    use super::*;
    use pano_contracts::{CompletionSource, CompletionState};

    #[test]
    #[ignore = "requires two contexts on the CUDA device EGL display"]
    fn worker_fence_orders_the_parent_and_the_return_mapping() -> Result<()> {
        let mut root = GlesContext::new();
        root.initialize()?;
        let shared = Arc::new(Mutex::new(root));
        let mut worker = TextureWorkerContext::new(&shared)?;
        let input =
            worker.with_current(|gl| Ok(gl.completion_after_unmap(Completion::immediate())))?;
        let fence = input
            .native_signal::<crate::fence::EglFence>()
            .ok_or_else(not_initialized)?;
        let parent = shared.lock().unwrap();
        let queue = parent.command_queue.as_ref().ok_or_else(not_initialized)?;
        assert!(queue.can_wait(fence));
        assert!(!input.ordered_before(Some(&queue.id)));
        drop(parent);
        let parent = GlesContext::lock_after(&shared, [&input, &input])?;
        let output = parent.publish_completion()?;
        drop(parent);
        worker.with_current(|gl| gl.wait_before_cuda_map(&output))?;
        output.wait()
    }

    #[test]
    #[ignore = "requires the CUDA device EGL display"]
    fn egl_fence_is_ordered_only_on_its_producer_and_survives_reset() -> Result<()> {
        let mut context = GlesContext::new();
        context.initialize()?;
        let first = context
            .command_queue
            .as_ref()
            .ok_or_else(not_initialized)?
            .id
            .clone();
        let fence = context.publish_completion()?;
        assert!(fence.ordered_before(Some(&first)));
        assert!(!fence.ordered_before(None));
        let host = Arc::new(CompletionSource::new());
        let unrelated = Completion::new(host.clone());
        assert!(!unrelated.ordered_before(Some(&first)));
        host.signal_cancelled();
        let context = Mutex::new(context);
        assert!(GlesContext::lock_after(&context, [&unrelated]).is_err());
        let mut context = GlesContext::lock_after(&context, [&fence])?;
        context.reset();
        context.initialize()?;
        let second = &context
            .command_queue
            .as_ref()
            .ok_or_else(not_initialized)?
            .id;
        assert!(!fence.ordered_before(Some(second)));
        std::thread::scope(|scope| scope.spawn(|| fence.wait()).join())
            .map_err(|_| not_initialized())??;
        assert_eq!(fence.state(), CompletionState::Ready);
        Ok(())
    }
}
