// SPDX-License-Identifier: LicenseRef-Proprietary

//! Metal 域的 `DeviceResourceServices`。
//!
//! 在它之前，唯一有 `ResourceAllocator` 实现的域是主机域——于是执行器只会从主机内存里
//! 分配输出面，一个 Metal 的 stage 拿到的是别的域的租约，只能拒绝。
//!
//! ## 执行器是同步的，因为 provider 已经 commit-and-wait 了
//!
//! Metal 的配方在返回之前 commit 命令缓冲并等它完成。所以这里的 `try_submit` 立即执行、
//! `drain()` 是空操作——**如实这么说**，假装异步意味着返回一个永远 pending 的 Completion，
//! 那会让调用方死等。
//!
//! GLES 那边不一样：它发布的是真 fence，所以那边的 `drain()` 要真的 glFinish。两个域在这件
//! 事上的差别是真实的，不该被一层"统一的执行器"抹平。

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use pano_contracts::{
    Access, BufferDescriptor, Completion, DeviceResourceServices, Executor, ExecutorWork,
    ImageDescriptor, NativeLayoutToken, ResourceAllocator, ResourceOwner, WritableLease,
    image_byte_size, immediate_completion,
};
use pano_core::{ErrorCode, Result, Status};

use crate::objc_runtime::platform_error;
use crate::resource_pool::MetalResourcePool;

/// Metal 域的分配器。
#[derive(Debug)]
pub struct MetalAllocator {
    pool: Arc<MetalResourcePool>,
    budget: u64,
}

impl MetalAllocator {
    /// 以池与预算（字节，0 表示不限）构造。
    #[must_use]
    pub fn new(pool: Arc<MetalResourcePool>, budget_bytes: u64) -> Self {
        Self {
            pool,
            budget: budget_bytes,
        }
    }

    fn check_budget(&self, bytes: u64) -> Status {
        // 与主机分配器逐字相同的语义：预算是硬上限，比的是**当前在用**的字节。
        let live = self.pool.live_bytes();
        if self.budget != 0
            && live
                .checked_add(bytes)
                .is_none_or(|total| total > self.budget)
        {
            return Err(
                platform_error(ErrorCode::InsufficientMemory, "超出 Metal 设备内存预算")
                    .with("requested", bytes)
                    .with("live", live)
                    .with("budget", self.budget),
            );
        }
        Ok(())
    }
}

impl ResourceAllocator for MetalAllocator {
    fn allocate(
        &self,
        size_in_bytes: u64,
        access: Access,
        _layout: NativeLayoutToken,
    ) -> Result<WritableLease> {
        // 缓冲**可以**映射（shared 存储有 contents），纹理不行。所以按字节分配时才可能
        // 满足 hostMappable；下面的 allocate_image 要求这一位时必须拒绝。
        self.check_budget(size_in_bytes)?;
        let descriptor = BufferDescriptor {
            byte_size: size_in_bytes,
            ..BufferDescriptor::default()
        };
        let lease = self.pool.acquire_buffer(&descriptor)?;
        if !lease.descriptor().access.contains(access) {
            return Err(
                platform_error(ErrorCode::Unsupported, "Metal 缓冲给不了请求的权限")
                    .with("requested", access.describe())
                    .with("granted", lease.descriptor().access.describe()),
            );
        }
        Ok(lease)
    }

    fn allocate_image(
        &self,
        descriptor: &ImageDescriptor,
        access: Access,
    ) -> Result<WritableLease> {
        if !descriptor.valid() {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "图像描述非法，不能分配",
            ));
        }
        // **字节数只有一处算法**（`image_byte_size`）。
        let bytes = image_byte_size(descriptor);
        if bytes == 0 {
            return Err(platform_error(
                ErrorCode::Unsupported,
                "Metal 分配器算不出这个描述符的字节数",
            )
            .with("descriptor", descriptor.describe()));
        }
        self.check_budget(bytes)?;
        let lease = self.pool.acquire_image(descriptor)?;
        // **检查授予的权限覆盖了请求。** 纹理给不了 hostMappable，而调用方要是按"能映射"
        // 往下走，拿到的会是一个无法映射的对象。
        if !lease.descriptor().access.contains(access) {
            return Err(
                platform_error(ErrorCode::Unsupported, "Metal 纹理给不了请求的权限")
                    .with("requested", access.describe())
                    .with("granted", lease.descriptor().access.describe()),
            );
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

/// 同步执行器。见模块文档：它不假装异步。
#[derive(Debug, Default)]
pub struct MetalExecutor {
    cancelled: AtomicBool,
}

impl Executor for MetalExecutor {
    fn try_submit(&self, work: ExecutorWork) -> Result<Completion> {
        if self.cancelled.load(Ordering::Acquire) {
            return Err(platform_error(
                ErrorCode::Cancelled,
                "执行器已取消，不再接收任务",
            ));
        }
        // 同步执行：失败作为**错误**返回，而不是塞进一个 failed 的 Completion 然后让返回值
        // 看起来成功。
        work()?;
        Ok(immediate_completion())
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

/// Metal 域的资源与执行服务。
#[derive(Debug)]
pub struct MetalDeviceServices {
    pool: Arc<MetalResourcePool>,
    allocator: MetalAllocator,
    executor: MetalExecutor,
}

impl MetalDeviceServices {
    /// 以池与预算构造。
    #[must_use]
    pub fn new(pool: Arc<MetalResourcePool>, budget_bytes: u64) -> Self {
        Self {
            allocator: MetalAllocator::new(pool.clone(), budget_bytes),
            pool,
            executor: MetalExecutor::default(),
        }
    }
}

impl DeviceResourceServices for MetalDeviceServices {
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
