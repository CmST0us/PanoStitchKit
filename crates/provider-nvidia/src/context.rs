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
        let mut name = [0_i8; 256];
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
