// SPDX-License-Identifier: LicenseRef-Proprietary

//! 主机域的 `DeviceResourceServices`：分配器 + 执行器。
//!
//! ## 执行器是同步的，而且如实这么说
//!
//! 主机路径上没有设备队列，任务提交即执行。`try_submit` 返回一个已完成的
//! `Completion`，`in_flight()` 恒为 0。**不**假装成异步：假装异步意味着要么真的起线程
//! （那会把确定性交出去），要么返回一个永远 pending 的 Completion（那会让调用方死等）。

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use pano_contracts::{
    Access, BufferDescriptor, Completion, DeviceResourceServices, Executor, ExecutorWork,
    ImageDescriptor, NativeLayoutToken, ResourceAllocator, ResourceOwner, WritableLease,
};
use pano_core::{Error, ErrorCode, Result, Status, domain};

use crate::resource_pool::HostResourcePool;

/// 带预算的主机分配器。
#[derive(Debug)]
pub struct HostAllocator {
    pool: Arc<HostResourcePool>,
    budget: u64,
}

impl HostAllocator {
    /// `budget_bytes` 为 0 表示不设上限。
    #[must_use]
    pub fn new(pool: Arc<HostResourcePool>, budget_bytes: u64) -> Self {
        Self {
            pool,
            budget: budget_bytes,
        }
    }

    /// 预算是硬上限，比的是**当前在用**的字节。超了就如实说缺多少。
    fn check_budget(&self, bytes: u64) -> Status {
        let live = self.pool.live_bytes();
        if self.budget != 0 && live.saturating_add(bytes) > self.budget {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InsufficientMemory,
                "超出设备内存预算",
            )
            .with("requested", bytes)
            .with("live", live)
            .with("budget", self.budget));
        }
        Ok(())
    }
}

impl ResourceAllocator for HostAllocator {
    fn allocate(
        &self,
        size_in_bytes: u64,
        _access: Access,
        _layout: NativeLayoutToken,
    ) -> Result<WritableLease> {
        self.check_budget(size_in_bytes)?;
        self.pool.acquire_buffer(&BufferDescriptor {
            byte_size: size_in_bytes,
            element_stride: 0,
        })
    }

    fn allocate_image(
        &self,
        descriptor: &ImageDescriptor,
        _access: Access,
    ) -> Result<WritableLease> {
        if !descriptor.valid() {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "图像描述非法，不能分配",
            ));
        }
        // 尺寸问池要，不自己算：自己按每像素字节数算的那一版不认识 4:2:0 半平面。
        let bytes = HostResourcePool::image_byte_size(descriptor)?;
        self.check_budget(bytes)?;
        self.pool.acquire_image(descriptor)
    }

    /// **当前在用**的字节，不是累计申请过的字节。
    fn reserved_bytes(&self) -> u64 {
        self.pool.live_bytes()
    }

    fn budget_bytes(&self) -> u64 {
        self.budget
    }
}

/// 同步执行器。
#[derive(Debug, Default)]
pub struct HostExecutor {
    cancelled: AtomicBool,
}

impl Executor for HostExecutor {
    fn try_submit(&self, work: ExecutorWork) -> Result<Completion> {
        if self.cancelled.load(Ordering::Acquire) {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::Cancelled,
                "执行器已取消，不再接收任务",
            ));
        }
        // 同步执行：失败要作为**错误**返回，而不是塞进一个 failed 的 Completion。
        work()?;
        Ok(Completion::immediate())
    }

    /// 同步执行器里没有在途任务，"返回后队列必然为空"恒真。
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

/// 主机域的设备资源服务。
#[derive(Debug)]
pub struct HostDeviceServices {
    pool: Arc<HostResourcePool>,
    allocator: HostAllocator,
    executor: HostExecutor,
}

impl HostDeviceServices {
    /// 以资源池与预算构造。
    #[must_use]
    pub fn new(pool: Arc<HostResourcePool>, budget_bytes: u64) -> Self {
        Self {
            allocator: HostAllocator::new(Arc::clone(&pool), budget_bytes),
            pool,
            executor: HostExecutor::default(),
        }
    }
}

impl DeviceResourceServices for HostDeviceServices {
    fn allocator(&self) -> &dyn ResourceAllocator {
        &self.allocator
    }

    fn executor(&self) -> &dyn Executor {
        &self.executor
    }

    fn device_lost(&self) -> bool {
        !self.pool.alive()
    }
}
