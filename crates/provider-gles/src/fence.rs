// SPDX-License-Identifier: LicenseRef-Proprietary

//! GPU 完成信号：原生 fence。
//!
//! ## 它修的是一句谎话
//!
//! GLES 的 kernel 结尾是 `glMemoryBarrier`。对"同一个 GL 上下文里接着读"的消费者，屏障
//! 是够的；对 CPU 映射 DMA-BUF、RGA 读同一块 DMA-BUF、NPU 绑同一个 fd 的消费者不够——
//! 它们都不在那个 GL 上下文里。发布一个"已就绪"的 Completion 会让它们读到还没画完的
//! 像素，**而那不会报错**。
//!
//! ## 为什么是 fd，不是一条线程
//!
//! 内核推进 fence，我们只能 poll。给每个 fence 配一条线程去 poll 再 signal 一个普通的
//! `CompletionSource`，一帧几个 fence 就是几条线程。所以这里直接实现
//! [`CompletionSignal`]。
//!
//! ## 拿不到 fence 时**不假装**
//!
//! `EGL_ANDROID_native_fence_sync` 不是必备扩展。拿不到它时 [`publish_fence`] 退到
//! `glFinish` 再给一个立即就绪的 Completion——那是真的（glFinish 是阻塞完成），只是把
//! 等待搬到了 CPU 上。退了要能看出来，所以有 [`fence_supported`]。
//!
//! poll 只在 Linux 与 Apple 平台上实现（与 C++ 一致）；其他平台上原生 fence 的 fd 一律
//! 报告失败。

use std::sync::{Arc, Mutex, MutexGuard, PoisonError, TryLockError};

use pano_contracts::{CommandQueueId, Completion, CompletionSignal, CompletionState};
use pano_core::{Error, ErrorCode, Result, Status, domain};
use pano_sys_gles as sys;

use crate::context::EglHandle;
use crate::gl_api::{GlApi, ProcAddress};
use crate::gl_types::{
    EGL_NO_NATIVE_FENCE_FD_ANDROID, EGL_SYNC_NATIVE_FENCE_ANDROID, EglDisplay, EglEnum,
};

/// `EGL_KHR_fence_sync` / `EGL_ANDROID_native_fence_sync` 的三个入口。
#[derive(Clone, Copy, Default)]
struct FenceEntryPoints {
    create: sys::PFNEGLCREATESYNCKHRPROC,
    destroy: sys::PFNEGLDESTROYSYNCKHRPROC,
    dup: sys::PFNEGLDUPNATIVEFENCEFDANDROIDPROC,
}

impl FenceEntryPoints {
    fn complete(&self) -> bool {
        self.create.is_some() && self.destroy.is_some() && self.dup.is_some()
    }
}

fn resolve(api: &GlApi, display: EglDisplay) -> FenceEntryPoints {
    // GLVND 在 display 无法导出同步 fd 时也可能返回分发入口。
    if display.is_null()
        || !api
            .egl_query_string(display, crate::gl_types::EGL_EXTENSIONS)
            .is_some_and(|s| {
                s.split_ascii_whitespace()
                    .any(|ext| ext == "EGL_ANDROID_native_fence_sync")
            })
    {
        return FenceEntryPoints::default();
    }
    let create: ProcAddress = api.proc_address(c"eglCreateSyncKHR");
    let destroy: ProcAddress = api.proc_address(c"eglDestroySyncKHR");
    let dup: ProcAddress = api.proc_address(c"eglDupNativeFenceFDANDROID");
    FenceEntryPoints {
        // SAFETY: 这个名字的入口原型就是 `PFNEGLCREATESYNCKHRPROC`；两边都是同样大小的
        // 可空函数指针。
        create: unsafe {
            core::mem::transmute::<ProcAddress, sys::PFNEGLCREATESYNCKHRPROC>(create)
        },
        // SAFETY: 原型是 `PFNEGLDESTROYSYNCKHRPROC`。
        destroy: unsafe {
            core::mem::transmute::<ProcAddress, sys::PFNEGLDESTROYSYNCKHRPROC>(destroy)
        },
        // SAFETY: 原型是 `PFNEGLDUPNATIVEFENCEFDANDROIDPROC`。
        dup: unsafe {
            core::mem::transmute::<ProcAddress, sys::PFNEGLDUPNATIVEFENCEFDANDROIDPROC>(dup)
        },
    }
}

fn fence_failed() -> Error {
    Error::new(
        domain::PLATFORM,
        ErrorCode::DeviceLost,
        "GPU 的原生 fence 报告失败",
    )
}

/// Fences for the CUDA device's process-wide EGL display. That display is never
/// terminated by `GlesContext`. Fences can therefore outlive their submitting
/// context, and retain the dispatch library needed for queries and destruction.
pub(crate) struct EglCommandQueue {
    pub(crate) id: CommandQueueId,
    api: Arc<GlApi>,
    display: EglHandle,
    create: sys::PFNEGLCREATESYNCKHRPROC,
    destroy: sys::PFNEGLDESTROYSYNCKHRPROC,
    client_wait: sys::PFNEGLCLIENTWAITSYNCKHRPROC,
    server_wait: sys::PFNEGLWAITSYNCKHRPROC,
}

impl EglCommandQueue {
    pub(crate) fn new(api: &Arc<GlApi>, display: EglHandle) -> Option<Arc<Self>> {
        let extensions = api.egl_query_string(display.ptr(), crate::gl_types::EGL_EXTENSIONS)?;
        if !extensions
            .split_ascii_whitespace()
            .any(|e| e == "EGL_KHR_fence_sync")
        {
            return None;
        }
        // SAFETY: each symbol uses its corresponding Khronos function prototype.
        let create = unsafe {
            core::mem::transmute::<ProcAddress, sys::PFNEGLCREATESYNCKHRPROC>(
                api.proc_address(c"eglCreateSyncKHR"),
            )
        };
        // SAFETY: the entry has the PFNEGLDESTROYSYNCKHRPROC signature.
        let destroy = unsafe {
            core::mem::transmute::<ProcAddress, sys::PFNEGLDESTROYSYNCKHRPROC>(
                api.proc_address(c"eglDestroySyncKHR"),
            )
        };
        // SAFETY: the entry has the PFNEGLCLIENTWAITSYNCKHRPROC signature.
        let client_wait = unsafe {
            core::mem::transmute::<ProcAddress, sys::PFNEGLCLIENTWAITSYNCKHRPROC>(
                api.proc_address(c"eglClientWaitSyncKHR"),
            )
        };
        let server_wait = if extensions
            .split_ascii_whitespace()
            .any(|e| e == "EGL_KHR_wait_sync")
        {
            // SAFETY: the Khronos extension defines this entry point and prototype.
            unsafe {
                core::mem::transmute::<ProcAddress, sys::PFNEGLWAITSYNCKHRPROC>(
                    api.proc_address(c"eglWaitSyncKHR"),
                )
            }
        } else {
            None
        };
        (create.is_some() && destroy.is_some() && client_wait.is_some()).then(|| {
            Arc::new(Self {
                id: CommandQueueId::default(),
                api: Arc::clone(api),
                display,
                create,
                destroy,
                client_wait,
                server_wait,
            })
        })
    }

    pub(crate) fn can_wait(&self, fence: &EglFence) -> bool {
        self.server_wait.is_some() && self.display.ptr() == fence.queue.display.ptr()
    }

    /// Insert a cross-context dependency in the current queue on the same display.
    pub(crate) fn wait_on(&self, fence: &EglFence) -> Result<()> {
        let wait = self.server_wait.ok_or_else(fence_failed)?;
        let _profile = pano_core::profile::ProfileScope::new("submit.egl.server_wait");
        // SAFETY: both queues own this display and the producer flushed before publication.
        if unsafe { wait(self.display.ptr(), fence.sync.ptr(), 0) } == sys::EGL_TRUE {
            Ok(())
        } else {
            Err(fence_failed())
        }
    }

    pub(crate) fn publish(self: &Arc<Self>) -> Result<Completion> {
        let create = self.create.ok_or_else(fence_failed)?;
        // SAFETY: the caller has made this queue current; a fence takes an empty attribute list.
        let handle = unsafe {
            create(
                self.display.ptr(),
                sys::EGL_SYNC_FENCE_KHR as EglEnum,
                core::ptr::null(),
            )
        };
        if handle.is_null() {
            return Err(fence_failed());
        }
        // A CPU or a second context can wait immediately after publication.
        self.api.flush();
        Ok(Completion::new(Arc::new(EglFence {
            queue: Arc::clone(self),
            sync: EglHandle::from_ptr(handle),
        })))
    }
}

pub(crate) struct EglFence {
    queue: Arc<EglCommandQueue>,
    sync: EglHandle,
}

impl EglFence {
    fn query(&self, timeout: u64) -> CompletionState {
        let Some(wait) = self.queue.client_wait else {
            return CompletionState::Failed;
        };
        // SAFETY: EGL permits concurrent client waits without a current context.
        // An Arc keeps the sync, its display and its driver alive through this call.
        let status = unsafe { wait(self.queue.display.ptr(), self.sync.ptr(), 0, timeout) };
        match status {
            sys::EGL_CONDITION_SATISFIED_KHR => CompletionState::Ready,
            sys::EGL_TIMEOUT_EXPIRED_KHR => CompletionState::Pending,
            _ => CompletionState::Failed,
        }
    }
}

impl CompletionSignal for EglFence {
    fn command_queue(&self) -> Option<&CommandQueueId> {
        Some(&self.queue.id)
    }

    fn state(&self) -> CompletionState {
        self.query(0)
    }

    fn wait(&self) -> Status {
        let _profile = pano_core::profile::ProfileScope::new("wait.egl.client");
        if self.query(u64::MAX) == CompletionState::Ready {
            Ok(())
        } else {
            Err(fence_failed())
        }
    }

    fn error(&self) -> Option<Error> {
        (self.state() == CompletionState::Failed).then(fence_failed)
    }
}

impl Drop for EglFence {
    fn drop(&mut self) {
        let Some(destroy) = self.queue.destroy else {
            return;
        };
        // SAFETY: this is the last reference. Destroying the observer leaves the queued commands intact.
        unsafe { destroy(self.queue.display.ptr(), self.sync.ptr()) };
    }
}

#[derive(Debug)]
struct FenceState {
    #[cfg(any(target_os = "linux", target_vendor = "apple"))]
    fd: Option<std::os::fd::OwnedFd>,
    done: bool,
    failed: bool,
    failure: Option<Error>,
}

/// 一个由 `sync_file` fd 承载的完成信号。
///
/// fd 是**独占**的：`eglDupNativeFenceFDANDROID` 给的是一个复制品，它在原 `EGLSync` 被
/// 销毁之后、甚至在这个 GL 上下文被销毁之后仍然有效，也可以从任何线程 poll。
#[derive(Debug)]
struct FenceCompletion {
    state: Mutex<FenceState>,
}

impl FenceCompletion {
    fn lock(&self) -> MutexGuard<'_, FenceState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// 不阻塞地取锁。锁被别人拿着（正在阻塞等待）时返回 `None`。
    fn try_lock(&self) -> Option<MutexGuard<'_, FenceState>> {
        match self.state.try_lock() {
            Ok(guard) => Some(guard),
            Err(TryLockError::Poisoned(poisoned)) => Some(poisoned.into_inner()),
            Err(TryLockError::WouldBlock) => None,
        }
    }
}

/// 返回"是否已经进入终态"。`timeout` 为 0 时不阻塞，-1 时阻塞到底。
#[cfg(any(target_os = "linux", target_vendor = "apple"))]
fn poll_locked(state: &mut FenceState, timeout: i32) -> bool {
    use std::os::fd::AsRawFd;

    use pano_sys_libc as libc;

    if state.done {
        return true;
    }
    let Some(fd) = &state.fd else {
        state.done = true;
        state.failed = true;
        return true;
    };
    let mut descriptor = libc::pollfd {
        fd: fd.as_raw_fd(),
        events: libc::POLLIN as i16,
        revents: 0,
    };
    let result = loop {
        // SAFETY: 一个 pollfd，指针指向本地变量，数量与之一致。
        let result = unsafe { libc::poll(&raw mut descriptor, 1, timeout) };
        if result >= 0 {
            break result;
        }
        if std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted {
            continue;
        }
        // **系统调用失败不是"GPU 完成了"的证据。** 非阻塞查询就说"还没到"；阻塞路径上
        // 歇一下再试（内核 ENOMEM 是可以恢复的）。
        if timeout == 0 {
            return false;
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    };
    if result == 0 {
        return false;
    }
    let revents = i32::from(descriptor.revents);
    state.done = true;
    state.failed = (revents & (libc::POLLERR | libc::POLLNVAL | libc::POLLHUP) as i32) != 0
        || (revents & libc::POLLIN as i32) == 0;
    if state.failed {
        state.failure = Some(fence_failed());
    }
    true
}

#[cfg(not(any(target_os = "linux", target_vendor = "apple")))]
fn poll_locked(state: &mut FenceState, _timeout: i32) -> bool {
    state.done = true;
    state.failed = true;
    true
}

impl CompletionSignal for FenceCompletion {
    fn state(&self) -> CompletionState {
        // **不阻塞。** 查询状态的人可能在决定"要不要等"，让查询本身阻塞会把那个决定
        // 变成一次等待。
        let Some(mut state) = self.try_lock() else {
            return CompletionState::Pending;
        };
        if !poll_locked(&mut state, 0) {
            return CompletionState::Pending;
        }
        if state.failed {
            CompletionState::Failed
        } else {
            CompletionState::Ready
        }
    }

    fn wait(&self) -> Status {
        let mut state = self.lock();
        poll_locked(&mut state, -1);
        if state.failed {
            return Err(fence_failed());
        }
        Ok(())
    }

    fn error(&self) -> Option<Error> {
        let state = self.try_lock()?;
        if !state.done || !state.failed {
            return None;
        }
        Some(state.failure.clone().unwrap_or_else(fence_failed))
    }
}

impl Drop for FenceCompletion {
    fn drop(&mut self) {
        // 析构前把它等完。**不等就关 fd** 会让内核那一侧的等待者提前醒，而这一侧已经没人
        // 知道结果了。fd 随状态一起关闭。
        #[cfg(any(target_os = "linux", target_vendor = "apple"))]
        {
            let state = self.state.get_mut().unwrap_or_else(PoisonError::into_inner);
            poll_locked(state, -1);
        }
    }
}

#[cfg(any(target_os = "linux", target_vendor = "apple"))]
fn fence_from_fd(descriptor: i32) -> FenceCompletion {
    use std::os::fd::{FromRawFd, OwnedFd};
    // SAFETY: descriptor 是 `eglDupNativeFenceFDANDROID` 刚给出的新 fd（已排除 -1），此后
    // 只由这个 `OwnedFd` 拥有。
    let fd = unsafe { OwnedFd::from_raw_fd(descriptor) };
    FenceCompletion {
        state: Mutex::new(FenceState {
            fd: Some(fd),
            done: false,
            failed: false,
            failure: None,
        }),
    }
}

#[cfg(not(any(target_os = "linux", target_vendor = "apple")))]
fn fence_from_fd(_descriptor: i32) -> FenceCompletion {
    FenceCompletion {
        state: Mutex::new(FenceState {
            done: false,
            failed: false,
            failure: None,
        }),
    }
}

/// 这个上下文能不能做原生 fence。**在入口表加载之后问**：它要 `eglGetProcAddress`。
#[must_use]
pub fn fence_supported(api: &GlApi, display: EglDisplay) -> bool {
    api.loaded() && resolve(api, display).complete()
}

/// 插一个 fence 并把它包成 Completion。
///
/// 拿不到原生 fence 时退到 `glFinish` 并返回立即就绪的 Completion——见模块文档，那不是
/// 假装，是把等待搬到 CPU 上。
///
/// # Errors
///
/// 入口表未加载返回 [`ErrorCode::Unsupported`]；建不出 fence 或取不到 fd 返回
/// [`ErrorCode::InternalError`]。
#[expect(
    clippy::not_unsafe_ptr_arg_deref,
    reason = "EGL display 是不透明令牌，只原样交给 EGL 校验，Rust 侧从不解引用"
)]
pub fn publish_fence(api: &GlApi, display: EglDisplay) -> Result<Completion> {
    if !api.loaded() {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::Unsupported,
            "GL 入口表还没加载",
        ));
    }
    let points = resolve(api, display);
    let (Some(create), Some(destroy), Some(dup)) = (points.create, points.destroy, points.dup)
    else {
        // 没有原生 fence 这条路。**退到 glFinish**：它是阻塞完成，所以之后的"立即就绪"
        // 是真的，只是等待发生在 CPU 上。
        api.finish();
        return Ok(Completion::immediate());
    };
    // SAFETY: 入口来自 `eglCreateSyncKHR`；属性表为空是允许的。
    let sync = unsafe {
        create(
            display,
            EGL_SYNC_NATIVE_FENCE_ANDROID as EglEnum,
            core::ptr::null(),
        )
    };
    if sync.is_null() {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::InternalError,
            "建不出原生 fence",
        ));
    }
    // **必须 flush 才能拿到 fd。** 扩展要求 fence 已经进了命令流；不 flush 时
    // `eglDupNativeFenceFDANDROID` 返回 -1，而那看起来像"这台机器不支持"。
    api.flush();
    // SAFETY: sync 是刚建出的 EGLSync，属于这个 display。
    let descriptor = unsafe { dup(display, sync) };
    // EGLSync 本身不再需要：fd 是独占的复制品，它比这个上下文活得更久。
    // SAFETY: sync 只在这里销毁一次。
    unsafe { destroy(display, sync) };
    if descriptor == EGL_NO_NATIVE_FENCE_FD_ANDROID {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::InternalError,
            "取不到原生 fence 的文件描述符",
        ));
    }
    Ok(Completion::new(Arc::new(fence_from_fd(descriptor))))
}
