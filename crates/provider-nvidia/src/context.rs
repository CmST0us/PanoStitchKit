// SPDX-License-Identifier: LicenseRef-Proprietary

//! CUDA 设备上下文。
//!
//! 用驱动的 **primary context**（`cuDevicePrimaryCtxRetain`）而不是自建上下文：NVDEC 与
//! NVENC 都要求与分配内存的上下文一致，primary context 是同一进程里各方（包括将来可能
//! 接入的 CUDA 计算 kernel）天然共享的那一个。引用计数由驱动管理，[`CudaContext`] 析构
//! 时 Release。
//!
//! ## 线程绑定
//!
//! CUDA 上下文按线程 current。本 provider 的每个需要上下文的入口都通过 [`enter`] 自己
//! push/pop（RAII），调用方不必管理绑定；同一个对象可以从不同线程串行使用。
//!
//! [`enter`]: CudaContext::enter

use std::sync::Arc;

use pano_contracts::{CompletionSignal, CompletionState};
use pano_core::{Error, ErrorCode, Result, domain};
use pano_sys_nvidia as sys;

use crate::cuda_api::{NvidiaApi, check_cuda};

fn unsupported(message: impl Into<String>) -> Error {
    Error::new(domain::PLATFORM, ErrorCode::Unsupported, message)
}

/// 设备的可诊断属性。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CudaDeviceInfo {
    /// 设备名（`cuDeviceGetName`）。
    pub name: String,
    /// 驱动版本（`cuDriverGetVersion`，如 13000）。
    pub driver_version: i32,
    /// 计算能力主版本。
    pub compute_major: i32,
    /// 计算能力次版本。
    pub compute_minor: i32,
    /// 设备序号。
    pub ordinal: i32,
}

/// 一个已初始化的 CUDA 设备上下文。
pub struct CudaContext {
    api: Arc<NvidiaApi>,
    device: sys::CUdevice,
    context: sys::CUcontext,
    info: CudaDeviceInfo,
}

impl core::fmt::Debug for CudaContext {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("CudaContext")
            .field("info", &self.info)
            .finish_non_exhaustive()
    }
}

// SAFETY: 上下文句柄不绑定创建线程；所有 CUDA 调用都先经 enter() 把上下文绑到调用线程，
// 对象整体移交给另一个线程是安全的。
unsafe impl Send for CudaContext {}
// SAFETY: 同上；&CudaContext 暴露的操作各自 push/pop 上下文，驱动内部对上下文切换有锁。
unsafe impl Sync for CudaContext {}

/// Single recording of a producer stream's position. Never re-recorded while a
/// consumer might still refer to it.
pub(crate) struct CudaEvent {
    context: Arc<CudaContext>,
    event: sys::CUevent,
}

// SAFETY: CUDA accepts immutable, recorded events from multiple threads.
// All operations enter their owning context and the last reference destroys the event.
unsafe impl Send for CudaEvent {}
// SAFETY: this event is recorded once before publication and its context is retained.
unsafe impl Sync for CudaEvent {}

impl CudaEvent {
    pub(crate) fn record(context: &Arc<CudaContext>, stream: sys::CUstream) -> Result<Arc<Self>> {
        let _guard = context.enter()?;
        let api = &context.api().cuda;
        let mut event = core::ptr::null_mut();
        let flags = sys::CU_EVENT_BLOCKING_SYNC | sys::CU_EVENT_DISABLE_TIMING;
        check_cuda(
            api,
            // SAFETY: event is an output handle and stream belongs to this context.
            unsafe { api.cuEventCreate(&raw mut event, flags) },
            "cuEventCreate",
        )?;
        let marker = Arc::new(Self {
            context: Arc::clone(context),
            event,
        });
        check_cuda(
            api,
            // SAFETY: both handles are live. The marker also destroys the event on failure.
            unsafe { api.cuEventRecord(event, stream) },
            "cuEventRecord",
        )?;
        Ok(marker)
    }

    pub(crate) fn wait_on(&self, stream: sys::CUstream) -> Result<()> {
        let _guard = self.context.enter()?;
        let api = &self.context.api().cuda;
        check_cuda(
            api,
            // SAFETY: the caller's stream is live and the event was recorded before publication.
            unsafe { api.cuStreamWaitEvent(stream, self.event, 0) },
            "cuStreamWaitEvent",
        )
    }

    fn query(&self) -> Result<CompletionState> {
        let _guard = self.context.enter()?;
        let api = &self.context.api().cuda;
        // SAFETY: self owns the event throughout the query.
        let result = unsafe { api.cuEventQuery(self.event) };
        if result == sys::CUDA_ERROR_NOT_READY {
            return Ok(CompletionState::Pending);
        }
        check_cuda(api, result, "cuEventQuery")?;
        Ok(CompletionState::Ready)
    }
}

impl CompletionSignal for CudaEvent {
    fn state(&self) -> CompletionState {
        self.query().unwrap_or(CompletionState::Failed)
    }

    fn wait(&self) -> Result<()> {
        if self.query()? == CompletionState::Ready {
            return Ok(());
        }
        let _profile = pano_core::profile::ProfileScope::new("wait.cuda.event");
        let _guard = self.context.enter()?;
        let api = &self.context.api().cuda;
        check_cuda(
            api,
            // SAFETY: host access and unused-frame retirement wait only for this recording.
            unsafe { api.cuEventSynchronize(self.event) },
            "cuEventSynchronize",
        )
    }

    fn error(&self) -> Option<Error> {
        self.query().err()
    }
}

impl Drop for CudaEvent {
    fn drop(&mut self) {
        if let Ok(_guard) = self.context.enter() {
            // SAFETY: the last reference destroys the event; queued device waits retain their dependency.
            unsafe { self.context.api().cuda.cuEventDestroy_v2(self.event) };
        }
    }
}

/// 一次线程绑定的 RAII 守卫。析构时 pop 回原上下文。
///
/// 持有入口表的 `Arc` 而不是上下文借用：守卫存活期间调用方还要继续用上下文对象。
pub struct CurrentGuard {
    api: Arc<NvidiaApi>,
}

impl Drop for CurrentGuard {
    fn drop(&mut self) {
        let mut popped: sys::CUcontext = core::ptr::null_mut();
        // SAFETY: enter() 已成功 push，栈上恰有一层本上下文的绑定；popped 是本地变量。
        let _ = unsafe { self.api.cuda.cuCtxPopCurrent_v2(&raw mut popped) };
    }
}

impl CudaContext {
    /// 探测并初始化第 `ordinal` 块 NVIDIA 设备。
    ///
    /// # Errors
    ///
    /// 没有驱动、没有设备或驱动初始化失败时返回 [`ErrorCode::Unsupported`] /
    /// [`ErrorCode::IoError`]。
    pub fn initialize(ordinal: i32) -> Result<Self> {
        let api = Arc::new(NvidiaApi::load()?);
        // SAFETY: cuInit 只接受 flags=0，可重复调用。
        check_cuda(&api.cuda, unsafe { api.cuda.cuInit(0) }, "cuInit")?;
        let mut count: i32 = 0;
        check_cuda(
            &api.cuda,
            // SAFETY: count 是本地变量。
            unsafe { api.cuda.cuDeviceGetCount(&raw mut count) },
            "cuDeviceGetCount",
        )?;
        if ordinal < 0 || ordinal >= count {
            return Err(unsupported(format!(
                "没有第 {ordinal} 块 CUDA 设备（共 {count} 块）"
            )));
        }
        let mut device: sys::CUdevice = 0;
        check_cuda(
            &api.cuda,
            // SAFETY: device 是本地变量，ordinal 已核对在范围内。
            unsafe { api.cuda.cuDeviceGet(&raw mut device, ordinal) },
            "cuDeviceGet",
        )?;
        let mut driver_version: i32 = 0;
        check_cuda(
            &api.cuda,
            // SAFETY: driver_version 是本地变量。
            unsafe { api.cuda.cuDriverGetVersion(&raw mut driver_version) },
            "cuDriverGetVersion",
        )?;
        let mut name = [0 as core::ffi::c_char; 256];
        check_cuda(
            &api.cuda,
            // SAFETY: name 是 256 字节的本地缓冲，长度参数与它一致；驱动保证 NUL 结尾。
            unsafe {
                api.cuda
                    .cuDeviceGetName(name.as_mut_ptr(), name.len() as i32, device)
            },
            "cuDeviceGetName",
        )?;
        // SAFETY: 上一步成功后 name 以 NUL 结尾。
        let name = unsafe { core::ffi::CStr::from_ptr(name.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        let attribute = |attribute: sys::CUdevice_attribute| -> Result<i32> {
            let mut value: i32 = 0;
            check_cuda(
                &api.cuda,
                // SAFETY: value 是本地变量。
                unsafe {
                    api.cuda
                        .cuDeviceGetAttribute(&raw mut value, attribute, device)
                },
                "cuDeviceGetAttribute",
            )?;
            Ok(value)
        };
        let info = CudaDeviceInfo {
            name,
            driver_version,
            compute_major: attribute(sys::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?,
            compute_minor: attribute(sys::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?,
            ordinal,
        };
        // 阻塞同步：等待 GPU 时让出 CPU，而不是自旋烧掉一个核。primary context 已经
        // 激活时（同进程里另一个探测先建过）SetFlags 会报 PRIMARY_CONTEXT_ACTIVE——
        // 那不是错误，沿用已激活的调度标志即可。
        // SAFETY: device 有效。
        let flags_status = unsafe {
            api.cuda
                .cuDevicePrimaryCtxSetFlags(device, sys::CU_CTX_SCHED_BLOCKING_SYNC)
        };
        if flags_status != sys::CUDA_SUCCESS {
            let mut name: *const core::ffi::c_char = core::ptr::null();
            // SAFETY: name 是本地变量。
            let named = unsafe { api.cuda.cuGetErrorName(flags_status, &raw mut name) }
                == sys::CUDA_SUCCESS
                && !name.is_null();
            // SAFETY: 驱动保证错误名指针指向以 NUL 结尾的静态字符串。
            let active = named
                && unsafe { core::ffi::CStr::from_ptr(name) }.to_bytes()
                    == b"CUDA_ERROR_PRIMARY_CONTEXT_ACTIVE";
            if !active {
                check_cuda(&api.cuda, flags_status, "cuDevicePrimaryCtxSetFlags")?;
            }
        }
        let mut context: sys::CUcontext = core::ptr::null_mut();
        check_cuda(
            &api.cuda,
            // SAFETY: context 是本地变量，device 有效。
            unsafe { api.cuda.cuDevicePrimaryCtxRetain(&raw mut context, device) },
            "cuDevicePrimaryCtxRetain",
        )?;
        Ok(Self {
            api,
            device,
            context,
            info,
        })
    }

    /// 这台机器上有没有可用的 CUDA 设备（探测第 0 块，成功即释放）。
    #[must_use]
    pub fn available() -> bool {
        Self::initialize(0).is_ok()
    }

    /// 入口表。
    #[must_use]
    pub fn api(&self) -> &Arc<NvidiaApi> {
        &self.api
    }

    /// 设备信息。
    #[must_use]
    pub fn info(&self) -> &CudaDeviceInfo {
        &self.info
    }

    /// 上下文句柄。只交给 NVDEC / NVENC 的会话入口，不做别的用途。
    #[must_use]
    pub fn raw(&self) -> sys::CUcontext {
        self.context
    }

    /// 设备序号对应的驱动设备句柄。
    #[must_use]
    pub fn device(&self) -> sys::CUdevice {
        self.device
    }

    /// Reserve per-thread call-stack space before launching kernels with nested solvers.
    ///
    /// # Errors
    /// Returns the CUDA error if the requested limit cannot be provided.
    pub fn reserve_stack(&self, bytes: usize) -> Result<()> {
        let _guard = self.enter()?;
        let api = &self.api.cuda;
        let mut current = 0;
        // SAFETY: limit zero is CU_LIMIT_STACK_SIZE and current is a live output.
        check_cuda(
            api,
            unsafe { api.cuCtxGetLimit(&raw mut current, 0) },
            "get CUDA stack limit",
        )?;
        if current < bytes {
            // SAFETY: the limit belongs to the current primary context.
            check_cuda(
                api,
                unsafe { api.cuCtxSetLimit(0, bytes) },
                "reserve CUDA exposure stack",
            )?;
        }
        Ok(())
    }

    /// 把上下文绑到当前线程，返回 RAII 守卫。守卫存活期间可以做 CUDA 调用。
    ///
    /// # Errors
    ///
    /// 绑定失败时返回 [`ErrorCode::IoError`]。
    pub fn enter(&self) -> Result<CurrentGuard> {
        check_cuda(
            &self.api.cuda,
            // SAFETY: context 由本对象持有且存活；push 接受有效上下文句柄。
            unsafe { self.api.cuda.cuCtxPushCurrent_v2(self.context) },
            "cuCtxPushCurrent",
        )?;
        Ok(CurrentGuard {
            api: Arc::clone(&self.api),
        })
    }

    /// 分配设备内存。
    ///
    /// # Errors
    ///
    /// 大小为零或分配失败时返回错误。
    pub fn alloc(&self, bytes: usize) -> Result<sys::CUdeviceptr> {
        if bytes == 0 {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "设备分配大小不能为零",
            ));
        }
        let _guard = self.enter()?;
        let mut pointer: sys::CUdeviceptr = 0;
        check_cuda(
            &self.api.cuda,
            // SAFETY: pointer 是本地变量；上下文已绑到本线程。
            unsafe { self.api.cuda.cuMemAlloc_v2(&raw mut pointer, bytes) },
            "cuMemAlloc",
        )?;
        Ok(pointer)
    }

    /// Copy between device allocations on the default stream.
    /// # Safety
    /// Both pointers must address at least `bytes` bytes on this context.
    /// # Errors
    /// Propagates context and CUDA driver errors.
    pub unsafe fn copy_device(&self, dest: u64, src: u64, bytes: usize) -> Result<()> {
        let _guard = self.enter()?;
        // SAFETY: the caller owns and bounds-checks both allocations.
        check_cuda(
            &self.api.cuda,
            unsafe { self.api.cuda.cuMemcpyDtoD_v2(dest, src, bytes) },
            "CUDA tensor copy",
        )
    }
    /// 将当前 GL 上下文的缓冲传至同一 GPU 的 CUDA 分配。
    ///
    /// # Safety
    /// GL 缓冲必须存活至返回，目标必须可写且至少容纳 bytes 字节。
    ///
    /// # Errors
    /// 图形互操作、映射或设备拷贝失败时返回驱动错误。
    pub unsafe fn copy_gl_buffer(&self, buffer: u32, destination: u64, bytes: usize) -> Result<()> {
        // SAFETY: the caller owns both allocations for the duration of the mapping.
        unsafe {
            self.with_mapped_gl_buffer(buffer, false, |ptr, size| {
                if size < bytes {
                    return Err(Error::new(
                        domain::PLATFORM,
                        ErrorCode::OutOfBounds,
                        "GL P010 缓冲不足",
                    ));
                }
                check_cuda(
                    &self.api.cuda,
                    self.api.cuda.cuMemcpyDtoD_v2(destination, ptr, bytes),
                    "copy P010 on GPU",
                )
            })
        }
    }

    /// Run a default-stream operation on a GL buffer while CUDA owns the mapping.
    ///
    /// # Safety
    /// The GL context must be current and the caller must hold the buffer live and
    /// exclusively accessible. The callback must respect the mapped extent, access
    /// direction and lifetime, ordering all asynchronous work on the default stream.
    ///
    /// # Errors
    /// Returns the first driver or callback failure after releasing the mapping.
    pub unsafe fn with_mapped_gl_buffer(
        &self,
        buffer: u32,
        write_discard: bool,
        operation: impl FnOnce(u64, usize) -> Result<()>,
    ) -> Result<()> {
        let _guard = self.enter()?;
        let api = &self.api.cuda;
        let mut resource = core::ptr::null_mut();
        let flags = if write_discard { 2 } else { 1 };
        // SAFETY: current GL context and live buffer guaranteed by caller.
        let status = unsafe { api.cuGraphicsGLRegisterBuffer(&raw mut resource, buffer, flags) };
        check_cuda(api, status, "register GL buffer")?;
        let result = self.map_registered(resource, operation);
        // SAFETY: 回收本次注册。
        let release = check_cuda(
            api,
            unsafe { api.cuGraphicsUnregisterResource(resource) },
            "unregister GL P010",
        );
        result.and(release)
    }

    fn map_registered(
        &self,
        mut resource: sys::CUgraphicsResource,
        operation: impl FnOnce(u64, usize) -> Result<()>,
    ) -> Result<()> {
        let api = &self.api.cuda;
        let stream = core::ptr::null_mut();

        check_cuda(
            api,
            // SAFETY: 已成功注册，映射单个资源。
            unsafe { api.cuGraphicsMapResources(1, &raw mut resource, stream) },
            "map GL P010",
        )?;
        let mut ptr = 0;
        let mut size = 0;
        // SAFETY: 当前映射存活，两个输出变量有效。
        let copy = check_cuda(
            api,
            unsafe {
                api.cuGraphicsResourceGetMappedPointer_v2(&raw mut ptr, &raw mut size, resource)
            },
            "get GL pointer",
        )
        .and_then(|()| operation(ptr, size));
        // SAFETY: 同一流结束映射。
        let unmap = check_cuda(
            api,
            unsafe { api.cuGraphicsUnmapResources(1, &raw mut resource, stream) },
            "unmap GL P010",
        );
        copy.and(unmap)
    }

    /// 创建一条非阻塞流（不与默认流隐式同步）。
    ///
    /// # Errors
    ///
    /// 上下文绑定或驱动调用失败时返回错误。
    pub fn create_stream(&self) -> Result<sys::CUstream> {
        self.create_stream_with_flags(sys::CU_STREAM_NON_BLOCKING)
    }

    pub(crate) fn create_stream_with_flags(&self, flags: u32) -> Result<sys::CUstream> {
        let _guard = self.enter()?;
        let mut stream: sys::CUstream = core::ptr::null_mut();
        check_cuda(
            &self.api.cuda,
            // SAFETY: stream 是本地出参；flags 是头文件常量；上下文已绑定。
            unsafe { self.api.cuda.cuStreamCreate(&raw mut stream, flags) },
            "cuStreamCreate",
        )?;
        Ok(stream)
    }

    /// 等一条流上已提交的全部工作完成。
    ///
    /// # Errors
    ///
    /// 上下文绑定或驱动调用失败时返回错误。
    pub fn synchronize_stream(&self, stream: sys::CUstream) -> Result<()> {
        let _profile = pano_core::profile::ProfileScope::new("wait.cuda.stream");
        let _guard = self.enter()?;
        check_cuda(
            &self.api.cuda,
            // SAFETY: stream 由本上下文创建且仍存活（调用方保证）；上下文已绑定。
            unsafe { self.api.cuda.cuStreamSynchronize(stream) },
            "cuStreamSynchronize",
        )
    }

    /// 销毁一条流（其上未完成的工作会先完成）。
    pub fn destroy_stream(&self, stream: sys::CUstream) {
        if stream.is_null() {
            return;
        }
        if let Ok(_guard) = self.enter() {
            // SAFETY: stream 由本上下文创建且只销毁一次（调用方保证）。
            let _ = unsafe { self.api.cuda.cuStreamDestroy_v2(stream) };
        }
    }

    /// 释放设备内存。失败只影响诊断，不改变对象状态。
    pub fn free(&self, pointer: sys::CUdeviceptr) {
        if pointer == 0 {
            return;
        }
        let Ok(_guard) = self.enter() else {
            return;
        };
        // SAFETY: pointer 来自 alloc 且只释放一次（调用方保证）；上下文已绑定。
        let _ = unsafe { self.api.cuda.cuMemFree_v2(pointer) };
    }

    /// 主机 → 设备的一维拷贝（同步）。
    ///
    /// # Errors
    ///
    /// 拷贝失败时返回 [`ErrorCode::IoError`]。
    pub fn copy_h2d(&self, destination: sys::CUdeviceptr, source: &[u8]) -> Result<()> {
        let _guard = self.enter()?;
        check_cuda(
            &self.api.cuda,
            // SAFETY: source 在本函数内有效且恰有 len 字节；destination 由调用方保证
            // 至少有 len 字节（池按租约大小核对）。
            unsafe {
                self.api.cuda.cuMemcpyHtoD_v2(
                    destination,
                    source.as_ptr().cast::<core::ffi::c_void>(),
                    source.len(),
                )
            },
            "cuMemcpyHtoD",
        )
    }

    /// 设备 → 主机的一维拷贝（同步）。
    ///
    /// # Errors
    ///
    /// 拷贝失败时返回 [`ErrorCode::IoError`]。
    pub fn copy_d2h(&self, destination: &mut [u8], source: sys::CUdeviceptr) -> Result<()> {
        let _guard = self.enter()?;
        check_cuda(
            &self.api.cuda,
            // SAFETY: destination 在本函数内有效且恰有 len 字节；source 由调用方保证
            // 至少有 len 字节。
            unsafe {
                self.api.cuda.cuMemcpyDtoH_v2(
                    destination.as_mut_ptr().cast::<core::ffi::c_void>(),
                    source,
                    destination.len(),
                )
            },
            "cuMemcpyDtoH",
        )
    }

    /// 带行跨度的二维拷贝（同步）。两个方向由 `to_device` 决定。
    ///
    /// # Errors
    ///
    /// 拷贝失败时返回 [`ErrorCode::IoError`]。
    #[expect(
        clippy::too_many_arguments,
        reason = "二维拷贝的两端各有基址与行跨度，加尺寸恰是这七个事实"
    )]
    pub fn copy_2d(
        &self,
        host: *mut u8,
        host_pitch: usize,
        device: sys::CUdeviceptr,
        device_pitch: usize,
        row_bytes: usize,
        rows: usize,
        to_device: bool,
    ) -> Result<()> {
        if rows == 0 || row_bytes == 0 {
            return Ok(());
        }
        let mut copy = sys::CUDA_MEMCPY2D {
            srcPitch: if to_device { host_pitch } else { device_pitch },
            dstPitch: if to_device { device_pitch } else { host_pitch },
            WidthInBytes: row_bytes,
            Height: rows,
            ..Default::default()
        };
        if to_device {
            copy.srcMemoryType = sys::CU_MEMORYTYPE_HOST;
            copy.srcHost = host.cast_const().cast::<core::ffi::c_void>();
            copy.dstMemoryType = sys::CU_MEMORYTYPE_DEVICE;
            copy.dstDevice = device;
        } else {
            copy.srcMemoryType = sys::CU_MEMORYTYPE_DEVICE;
            copy.srcDevice = device;
            copy.dstMemoryType = sys::CU_MEMORYTYPE_HOST;
            copy.dstHost = host.cast::<core::ffi::c_void>();
        }
        let _guard = self.enter()?;
        check_cuda(
            &self.api.cuda,
            // SAFETY: copy 按 CUDA_MEMCPY2D 的约定填写；两端缓冲在各自方向上至少有
            // (rows-1)*pitch + row_bytes 字节（调用方核对）；本函数返回前拷贝已完成。
            unsafe { self.api.cuda.cuMemcpy2D_v2(&raw const copy) },
            "cuMemcpy2D",
        )
    }
}

impl Drop for CudaContext {
    fn drop(&mut self) {
        // SAFETY: device 有效；本对象持有的一次 Retain 在此归还。
        let _ = unsafe { self.api.cuda.cuDevicePrimaryCtxRelease(self.device) };
    }
}

/// A fixed-size GL buffer registered once for the lifetime of the rendering session.
pub struct RegisteredGlBuffer {
    context: Arc<CudaContext>,
    resource: sys::CUgraphicsResource,
    to_gl: bool,
    buffer: u32,
}
// SAFETY: transfers require exclusive access, and every driver call enters the owning context.
unsafe impl Send for RegisteredGlBuffer {}
impl RegisteredGlBuffer {
    /// Register the entire buffer for reading or overwriting.
    ///
    /// # Safety
    /// The GL context must be current. The caller must retain the buffer storage
    /// unchanged until this registration is dropped, and exclude GL access during transfer.
    ///
    /// # Errors
    /// Returns a driver error if the buffer and CUDA device cannot interoperate.
    pub unsafe fn new(context: &Arc<CudaContext>, buffer: u32, to_gl: bool) -> Result<Self> {
        let _guard = context.enter()?;
        let mut resource = core::ptr::null_mut();
        let api = &context.api.cuda;
        // SAFETY: the constructor's caller owns the live GL allocation.
        check_cuda(
            api,
            unsafe {
                api.cuGraphicsGLRegisterBuffer(&raw mut resource, buffer, if to_gl { 2 } else { 1 })
            },
            "register model buffer",
        )?;
        Ok(Self {
            context: context.clone(),
            resource,
            to_gl,
            buffer,
        })
    }
    /// GL name for use while unmapped.
    pub fn buffer(&self) -> u32 {
        self.buffer
    }

    /// Execute CUDA work directly on this GL allocation on the default stream.
    /// The address is valid only for the duration of `operation`. Unmapping orders
    /// subsequent GL access after the work submitted by the closure.
    ///
    /// # Safety
    /// The caller must keep the GL context current, exclude GL access during the
    /// mapping, and respect the registered read/write mode and byte count.
    pub unsafe fn with_pointer(
        &mut self,
        operation: impl FnOnce(u64, usize) -> Result<()>,
    ) -> Result<()> {
        let _guard = self.context.enter()?;
        self.context.map_registered(self.resource, operation)
    }

    /// Copy an ordered group of device tensors on the default stream. Unmapping
    /// orders subsequent graphics commands after the copies without a host fence.
    ///
    /// # Errors
    /// Returns an error for a mismatched context or size, or a failed CUDA operation.
    pub fn transfer(&mut self, tensors: &[&crate::DeviceBuffer]) -> Result<()> {
        let _guard = self.context.enter()?;
        self.context.map_registered(self.resource, |base, bytes| {
            let size = tensors
                .iter()
                .try_fold(0usize, |n, t| n.checked_add(t.bytes()));
            if size != Some(bytes)
                || tensors
                    .iter()
                    .any(|t| !Arc::ptr_eq(t.context(), &self.context))
            {
                return Err(Error::new(
                    domain::PLATFORM,
                    ErrorCode::InvalidArgument,
                    "CUDA/GL tensor layout mismatch",
                ));
            }
            let api = &self.context.api.cuda;
            let mut offset = 0;
            for t in tensors {
                let gl = base + offset;
                let (dst, src) = if self.to_gl {
                    (gl, t.pointer())
                } else {
                    (t.pointer(), gl)
                };
                // SAFETY: both ranges were checked above and the mapping is released on this stream.
                check_cuda(
                    api,
                    unsafe { api.cuMemcpyDtoDAsync_v2(dst, src, t.bytes(), core::ptr::null_mut()) },
                    "copy mapped tensor",
                )?;
                offset += t.bytes() as u64;
            }
            Ok(())
        })
    }
}
impl Drop for RegisteredGlBuffer {
    fn drop(&mut self) {
        if let Ok(_guard) = self.context.enter() {
            // SAFETY: this object owns the registration and no transfer is in progress.
            unsafe {
                self.context
                    .api
                    .cuda
                    .cuGraphicsUnregisterResource(self.resource)
            };
        }
    }
}
