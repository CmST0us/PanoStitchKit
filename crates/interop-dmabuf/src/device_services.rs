// SPDX-License-Identifier: LicenseRef-Proprietary

//! DMA-BUF 域的设备资源服务。
//!
//! 使用这份服务的固定功能 provider 在返回前就完成设备工作，所以执行器是同步的。

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use pano_contracts::{
    Access, Completion, DeviceResourceServices, Executor, ExecutorWork, ImageDescriptor,
    NativeLayoutToken, ResourceAllocator, ResourceOwner, WritableLease,
};
use pano_core::{Error, ErrorCode, Result, Status, domain};

use crate::resource_pool::DmaBufResourcePool;

/// DMA-BUF 域的分配器与同步执行器。
#[derive(Debug)]
pub struct DmaBufDeviceServices {
    pool: Arc<DmaBufResourcePool>,
    cancelled: AtomicBool,
}

impl DmaBufDeviceServices {
    /// 以资源池构造。
    #[must_use]
    pub fn new(pool: Arc<DmaBufResourcePool>) -> Self {
        Self {
            pool,
            cancelled: AtomicBool::new(false),
        }
    }
}

impl DeviceResourceServices for DmaBufDeviceServices {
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

impl ResourceAllocator for DmaBufDeviceServices {
    fn allocate(
        &self,
        _size_in_bytes: u64,
        _access: Access,
        _layout: NativeLayoutToken,
    ) -> Result<WritableLease> {
        Err(Error::new(
            domain::PLATFORM,
            ErrorCode::Unsupported,
            "DMA-BUF requires an image descriptor",
        ))
    }

    fn allocate_image(
        &self,
        descriptor: &ImageDescriptor,
        access: Access,
    ) -> Result<WritableLease> {
        let lease = self.pool.acquire_image(descriptor)?;
        if !lease.descriptor().access.contains(access) {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::Unsupported,
                "Unsupported DMA-BUF access",
            ));
        }
        Ok(lease)
    }

    fn reserved_bytes(&self) -> u64 {
        self.pool.live_bytes()
    }

    fn budget_bytes(&self) -> u64 {
        0
    }
}

impl Executor for DmaBufDeviceServices {
    fn try_submit(&self, work: ExecutorWork) -> Result<Completion> {
        if self.cancelled.load(Ordering::Acquire) {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::Cancelled,
                "DMA-BUF executor cancelled",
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
