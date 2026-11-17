// SPDX-License-Identifier: LicenseRef-Proprietary

//! CUDA 域的 `DeviceResourceServices`。
//!
//! 执行器是同步的：本 provider 的传输与编解码入口在返回前都完成了设备工作
//! （`cuMemcpy*` 同步、NVENC lock/unlock 同步），所以 `drain()` 只需确认上下文仍在。

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use pano_contracts::{
    Access, BufferDescriptor, Completion, DeviceResourceServices, Executor, ExecutorWork,
    ImageDescriptor, NativeLayoutToken, ResourceAllocator, ResourceOwner, WritableLease,
};
use pano_core::{Error, ErrorCode, Result, Status, domain};

use crate::resource_pool::CudaResourcePool;

/// CUDA 域的分配器与同步执行器。
#[derive(Debug)]
pub struct CudaDeviceServices {
    pool: Arc<CudaResourcePool>,
    budget: u64,
    cancelled: AtomicBool,
}

impl CudaDeviceServices {
    /// 以池与预算（字节，0 表示不限）构造。
    #[must_use]
    pub fn new(pool: Arc<CudaResourcePool>, budget_bytes: u64) -> Self {
        Self {
            pool,
            budget: budget_bytes,
            cancelled: AtomicBool::new(false),
        }
    }

    fn check_budget(&self, bytes: u64) -> Status {
        let live = self.pool.live_bytes();
        if self.budget != 0 && live.wrapping_add(bytes) > self.budget {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InsufficientMemory,
                "超出 CUDA 设备内存预算",
            )
            .with("requested", bytes)
            .with("live", live)
            .with("budget", self.budget));
        }
        Ok(())
    }
}

impl DeviceResourceServices for CudaDeviceServices {
    fn allocator(&self) -> &dyn ResourceAllocator {
        self
    }

    fn executor(&self) -> &dyn Executor {
        self
    }

    fn device_lost(&self) -> bool {
        !self.pool.alive()
    }
}

impl ResourceAllocator for CudaDeviceServices {
    fn allocate(
        &self,
        size_in_bytes: u64,
        access: Access,
        _layout: NativeLayoutToken,
    ) -> Result<WritableLease> {
        self.check_budget(size_in_bytes)?;
        let descriptor = BufferDescriptor {
            byte_size: size_in_bytes,
            ..BufferDescriptor::default()
        };
        let lease = self.pool.acquire_buffer(&descriptor)?;
        if !lease.descriptor().access.contains(access) {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::Unsupported,
                "CUDA 缓冲给不了请求的权限",
            )
            .with("requested", access)
            .with("granted", lease.descriptor().access));
        }
        Ok(lease)
    }

    fn allocate_image(
        &self,
        descriptor: &ImageDescriptor,
        access: Access,
    ) -> Result<WritableLease> {
        let lease = self.pool.acquire_image(descriptor)?;
        self.check_budget(lease.descriptor().size_in_bytes)?;
        if !lease.descriptor().access.contains(access) {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::Unsupported,
                "CUDA 设备内存给不了请求的权限（读写要走显式传输）",
            )
            .with("requested", access)
            .with("granted", lease.descriptor().access));
        }
        Ok(lease)
    }

    fn reserved_bytes(&self) -> u64 {
        self.pool.live_bytes()
    }

    fn budget_bytes(&self) -> u64 {
        self.budget
    }
}

impl Executor for CudaDeviceServices {
    fn try_submit(&self, work: ExecutorWork) -> Result<Completion> {
        if self.cancelled() {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::Cancelled,
                "CUDA 执行器已取消，不再接收任务",
            ));
        }
        work()?;
        Ok(Completion::immediate())
    }

    fn drain(&self) -> Status {
        Ok(())
    }

    fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    fn cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }

    fn in_flight(&self) -> usize {
        0
    }

    fn capacity(&self) -> usize {
        1
    }
}
