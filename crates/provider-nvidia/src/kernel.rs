// SPDX-License-Identifier: LicenseRef-Proprietary

//! CUDA 模块与 kernel 的安全封装。
//!
//! 入口全部来自 [`crate::cuda_api`] 的运行时加载器（`cuModuleLoadData` /
//! `cuModuleGetFunction` / `cuLaunchKernel`），不链接任何 NVIDIA 库。模块字节可以是
//! **cubin 或 PTX**：驱动对 PTX 走内置 JIT（`libnvidia-ptxjitcompiler` 随驱动分发），
//! 所以离线只编到 PTX 就能在任何计算能力 ≥ 编译目标的 GPU 上跑——DJI 的 `.trt`
//! 引擎里没有 SM75 cubin，这正是那条路在本机不可用而这条路可用的原因。
//!
//! # 线程
//!
//! 与 [`crate::context::CudaContext`] 同一立场：launch 自己 push/pop 上下文，调用
//! 方不必管理绑定；同一个模块可以被多个线程并发 launch（驱动内部串行化提交）。

use std::ffi::CString;
use std::sync::Arc;

use pano_core::{Error, ErrorCode, Result, domain};
use pano_sys_nvidia as sys;

use crate::context::CudaContext;
use crate::cuda_api::check_cuda;

fn invalid(message: impl Into<String>) -> Error {
    Error::new(domain::PLATFORM, ErrorCode::InvalidArgument, message)
}

/// 一个已加载的 CUDA 模块（cubin 或 PTX）。析构时卸载。
pub struct CudaModule {
    context: Arc<CudaContext>,
    module: sys::CUmodule,
}

// SAFETY: 模块句柄不绑定线程；launch 经 CudaContext::enter 绑定调用线程，驱动对
// 模块的并发使用有内部锁。
unsafe impl Send for CudaModule {}
// SAFETY: 同上。
unsafe impl Sync for CudaModule {}

impl core::fmt::Debug for CudaModule {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter.debug_struct("CudaModule").finish_non_exhaustive()
    }
}

impl CudaModule {
    /// 从 cubin / PTX / fatbin 字节加载模块。
    ///
    /// # Errors
    ///
    /// 字节为空、上下文绑定失败或驱动拒绝镜像（如 PTX 版本比驱动新）时返回错误。
    pub fn load(context: &Arc<CudaContext>, image: &[u8]) -> Result<Self> {
        if image.is_empty() {
            return Err(invalid("CUDA 模块镜像不能为空"));
        }
        // PTX 是文本，必须以 NUL 结尾交给驱动；cubin 以魔数识别，多一个尾部 NUL 无害。
        let mut owned = Vec::with_capacity(image.len() + 1);
        owned.extend_from_slice(image);
        owned.push(0);
        let _guard = context.enter()?;
        let mut module: sys::CUmodule = core::ptr::null_mut();
        check_cuda(
            &context.api().cuda,
            // SAFETY: owned 覆盖镜像全部字节并以 NUL 结尾；module 是本地出参；
            // 上下文已绑到本线程。
            unsafe {
                context
                    .api()
                    .cuda
                    .cuModuleLoadData(&raw mut module, owned.as_ptr().cast())
            },
            "cuModuleLoadData",
        )?;
        Ok(Self {
            context: Arc::clone(context),
            module,
        })
    }

    /// 按名字取一个 kernel 入口。
    ///
    /// # Errors
    ///
    /// 名字含 NUL、模块里没有这个入口或驱动调用失败时返回错误。
    pub fn function(&self, name: &str) -> Result<CudaFunction> {
        let cname = CString::new(name).map_err(|_| invalid("kernel 名字含 NUL"))?;
        let _guard = self.context.enter()?;
        let mut function: sys::CUfunction = core::ptr::null_mut();
        check_cuda(
            &self.context.api().cuda,
            // SAFETY: module 由本对象持有且存活；cname 以 NUL 结尾；function 是本地出参。
            unsafe {
                self.context.api().cuda.cuModuleGetFunction(
                    &raw mut function,
                    self.module,
                    cname.as_ptr(),
                )
            },
            "cuModuleGetFunction",
        )?;
        Ok(CudaFunction {
            context: Arc::clone(&self.context),
            function,
        })
    }
}

impl Drop for CudaModule {
    fn drop(&mut self) {
        if self.module.is_null() {
            return;
        }
        if let Ok(_guard) = self.context.enter() {
            // SAFETY: module 由本对象持有，只在这里卸载一次。
            let _ = unsafe { self.context.api().cuda.cuModuleUnload(self.module) };
        }
    }
}

/// 模块里的一个 kernel 入口。
pub struct CudaFunction {
    context: Arc<CudaContext>,
    function: sys::CUfunction,
}

// SAFETY: 同 CudaModule。
unsafe impl Send for CudaFunction {}
// SAFETY: 同 CudaModule。
unsafe impl Sync for CudaFunction {}

impl core::fmt::Debug for CudaFunction {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter
            .debug_struct("CudaFunction")
            .finish_non_exhaustive()
    }
}

impl CudaFunction {
    /// 同步 launch：提交到默认流并等它完成。
    ///
    /// `args` 是**指向各参数值的指针**数组，与 `cuLaunchKernel` 的 `kernelParams`
    /// 语义一致：设备指针参数传 `&CUdeviceptr`，标量传 `&u32` 等。
    ///
    /// # Safety
    ///
    /// `args` 的每一项必须指向与该 kernel 签名对应类型、且在本次调用期间有效的值；
    /// 设备指针参数必须指向足量、当前上下文可访问的设备内存。
    ///
    /// # Errors
    ///
    /// 上下文绑定、launch 或同步失败时返回错误。
    pub unsafe fn launch_sync(
        &self,
        grid: [u32; 3],
        block: [u32; 3],
        shared_bytes: u32,
        args: &mut [*mut core::ffi::c_void],
    ) -> Result<()> {
        let _guard = self.context.enter()?;
        let api = &self.context.api().cuda;
        check_cuda(
            api,
            // SAFETY: 调用方保证 args 与签名一致且存活；function 由模块持有且模块
            // 活得比本对象久（CudaFunction 不持有模块引用——调用方保证模块存活）。
            unsafe {
                api.cuLaunchKernel(
                    self.function,
                    grid[0],
                    grid[1],
                    grid[2],
                    block[0],
                    block[1],
                    block[2],
                    shared_bytes,
                    core::ptr::null_mut(),
                    args.as_mut_ptr(),
                    core::ptr::null_mut(),
                )
            },
            "cuLaunchKernel",
        )?;
        check_cuda(
            api,
            // SAFETY: 默认流句柄合法；上下文已绑定。
            unsafe { api.cuStreamSynchronize(core::ptr::null_mut()) },
            "cuStreamSynchronize",
        )
    }
}

/// 一块按值持有的设备缓冲。析构时释放。
pub struct DeviceBuffer {
    context: Arc<CudaContext>,
    pointer: sys::CUdeviceptr,
    bytes: usize,
}

// SAFETY: 设备指针不绑定线程；所有访问经上下文绑定。
unsafe impl Send for DeviceBuffer {}
// SAFETY: 同上。
unsafe impl Sync for DeviceBuffer {}

impl core::fmt::Debug for DeviceBuffer {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter
            .debug_struct("DeviceBuffer")
            .field("bytes", &self.bytes)
            .finish_non_exhaustive()
    }
}

impl DeviceBuffer {
    /// 分配 `bytes` 字节的设备内存。
    ///
    /// # Errors
    ///
    /// 大小为零或分配失败时返回错误。
    pub fn alloc(context: &Arc<CudaContext>, bytes: usize) -> Result<Self> {
        let pointer = context.alloc(bytes)?;
        Ok(Self {
            context: Arc::clone(context),
            pointer,
            bytes,
        })
    }

    /// 分配并上传主机字节。
    ///
    /// # Errors
    ///
    /// 同 [`Self::alloc`]，以及拷贝失败。
    pub fn from_host(context: &Arc<CudaContext>, bytes: &[u8]) -> Result<Self> {
        let buffer = Self::alloc(context, bytes.len())?;
        context.copy_h2d(buffer.pointer, bytes)?;
        Ok(buffer)
    }

    /// 设备指针。
    #[must_use]
    pub fn pointer(&self) -> sys::CUdeviceptr {
        self.pointer
    }

    /// 字节数。
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// 上传主机字节（长度必须等于容量）。
    ///
    /// # Errors
    ///
    /// 长度不符或拷贝失败时返回错误。
    pub fn write(&self, bytes: &[u8]) -> Result<()> {
        if bytes.len() != self.bytes {
            return Err(invalid("上传长度与设备缓冲容量不符"));
        }
        self.context.copy_h2d(self.pointer, bytes)
    }

    /// 读回主机（长度必须等于容量）。
    ///
    /// # Errors
    ///
    /// 长度不符或拷贝失败时返回错误。
    pub fn read(&self, bytes: &mut [u8]) -> Result<()> {
        if bytes.len() != self.bytes {
            return Err(invalid("读回长度与设备缓冲容量不符"));
        }
        self.context.copy_d2h(bytes, self.pointer)
    }
}

impl Drop for DeviceBuffer {
    fn drop(&mut self) {
        self.context.free(self.pointer);
    }
}
