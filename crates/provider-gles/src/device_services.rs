// SPDX-License-Identifier: LicenseRef-Proprietary

//! GLES 域的 `DeviceResourceServices`。
//!
//! 没有它，一个 GLES 的 stage 会从主机内存里拿到输出面，于是板子上的 GPU 路径在新链
//! 里根本不存在。
//!
//! ## 这里的执行器**不是**空操作
//!
//! GLES provider 发布的是真 fence（[`crate::fence`]），也就是说 submit 返回时 GPU 可能
//! 还在跑。所以 `drain()` 要真的 `glFinish`——Metal 那边可以是空操作，因为它的 provider
//! 在返回前 commitAndWait 了。两个域在这件事上的差别是真实的，不该被一层"统一的执行器"
//! 抹平。

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use pano_contracts::{
    Access, BufferDescriptor, Completion, DeviceResourceServices, Executor, ExecutorWork,
    ImageDescriptor, NativeLayoutToken, ResourceAllocator, WritableLease, bytes_per_pixel,
};
use pano_core::{Error, ErrorCode, Result, Status, domain};

use crate::gl_api::GlApi;
use crate::resource_pool::GlesResourcePool;

/// GLES 域的分配器：在预算内向资源池取租约。
#[derive(Debug)]
pub struct GlesAllocator {
    pool: Arc<GlesResourcePool>,
    budget: u64,
}

impl GlesAllocator {
    /// 以池与预算（字节，0 表示不限）构造。
    #[must_use]
    pub fn new(pool: Arc<GlesResourcePool>, budget_bytes: u64) -> Self {
        Self {
            pool,
            budget: budget_bytes,
        }
    }

    fn check_budget(&self, bytes: u64) -> Status {
        let live = self.pool.live_bytes();
        if self.budget != 0 && live.wrapping_add(bytes) > self.budget {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InsufficientMemory,
                "超出 GLES 设备内存预算",
            )
            .with("requested", bytes)
            .with("live", live)
            .with("budget", self.budget));
        }
        Ok(())
    }
}

fn access_not_granted(what: &str, requested: Access, granted: Access) -> Error {
    Error::new(domain::PLATFORM, ErrorCode::Unsupported, what)
        .with("requested", requested)
        .with("granted", granted)
}

impl ResourceAllocator for GlesAllocator {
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
            return Err(access_not_granted(
                "GLES 缓冲给不了请求的权限",
                access,
                lease.descriptor().access,
            ));
        }
        Ok(lease)
    }

    fn allocate_image(
        &self,
        descriptor: &ImageDescriptor,
        access: Access,
    ) -> Result<WritableLease> {
        if !descriptor.valid() {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "图像描述非法，不能分配",
            ));
        }
        let per_pixel = bytes_per_pixel(descriptor.sample, descriptor.channels);
        if per_pixel == 0 {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::Unsupported,
                "GLES 分配器只分配交错排列的格式",
            ));
        }
        let bytes = u64::from(descriptor.width)
            .wrapping_mul(u64::from(descriptor.height))
            .wrapping_mul(per_pixel as u64);
        self.check_budget(bytes)?;
        let lease = self.pool.acquire_image(descriptor)?;
        // 授予的权限必须覆盖请求。GL 纹理给不了 hostMappable——读回要走 `glReadPixels`，
        // 那是一次真实的传输，不是一次映射。
        if !lease.descriptor().access.contains(access) {
            return Err(access_not_granted(
                "GLES 纹理给不了请求的权限",
                access,
                lease.descriptor().access,
            ));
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

/// 提交即执行；`drain()` 真的等 GPU。见模块文档。
#[derive(Debug)]
pub struct GlesExecutor {
    api: Arc<GlApi>,
    cancelled: AtomicBool,
}

impl GlesExecutor {
    /// 以入口表构造。
    #[must_use]
    pub fn new(api: Arc<GlApi>) -> Self {
        Self {
            api,
            cancelled: AtomicBool::new(false),
        }
    }
}

impl Executor for GlesExecutor {
    fn try_submit(&self, work: ExecutorWork) -> Result<Completion> {
        if self.cancelled() {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::Cancelled,
                "执行器已取消，不再接收任务",
            ));
        }
        work()?;
        // 命令**已发出**，但 GPU 可能还在跑。这里给的立即就绪指的是"提交完成"，而等 GPU
        // 是 `drain()` 的事——GLES provider 自己发布的是真 fence。
        Ok(Completion::immediate())
    }

    fn drain(&self) -> Status {
        if !self.api.loaded() {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::NotReady,
                "GL 入口表里没有 glFinish，无法确认 GPU 已排空",
            ));
        }
        self.api.finish();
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

/// GLES 域的资源与执行服务。
#[derive(Debug)]
pub struct GlesDeviceServices {
    pool: Arc<GlesResourcePool>,
    allocator: GlesAllocator,
    executor: GlesExecutor,
}

impl GlesDeviceServices {
    /// 以入口表、池与预算构造。
    #[must_use]
    pub fn new(api: Arc<GlApi>, pool: Arc<GlesResourcePool>, budget_bytes: u64) -> Self {
        Self {
            allocator: GlesAllocator::new(Arc::clone(&pool), budget_bytes),
            pool,
            executor: GlesExecutor::new(api),
        }
    }
}

impl DeviceResourceServices for GlesDeviceServices {
    fn allocator(&self) -> &dyn ResourceAllocator {
        &self.allocator
    }

    fn executor(&self) -> &dyn Executor {
        &self.executor
    }

    fn device_lost(&self) -> bool {
        !pano_contracts::ResourceOwner::alive(self.pool.as_ref())
    }
}
