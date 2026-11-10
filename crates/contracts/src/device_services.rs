// SPDX-License-Identifier: LicenseRef-Proprietary

//! 设备侧的资源与执行服务。
//!
//! 每个算法实例拿到的是**一组已绑定的最小句柄**：它需要的 allocator、executor 和取消
//! 信号，仅此而已。它不持有整个宿主 Context，执行时也不再按字符串去某个注册表里找
//! 服务——依赖在 prepare 阶段就解析完了。
//!
//! 队列是有界的。满了就返回 `WouldBlock`，让调用方等 credit，而不是在自己这边无界
//! 缓存——那只会把内存压力挪个地方，并且让死锁更难定位。

use pano_core::{Result, Status};

use crate::access::Access;
use crate::completion::Completion;
use crate::image::ImageDescriptor;
use crate::native_layout::NativeLayoutToken;
use crate::resource::WritableLease;

/// 设备内存分配。预算由 Runtime 决定，这里只负责在给定预算内取用。
pub trait ResourceAllocator: Send + Sync {
    /// 取一块可写资源。线性布局时 `layout` 传 [`NativeLayoutToken::default`]。
    ///
    /// # Errors
    ///
    /// 超出预算时返回 `InsufficientMemory` 并说明缺口，而不是先分配再期待别处失败。
    fn allocate(
        &self,
        size_in_bytes: u64,
        access: Access,
        layout: NativeLayoutToken,
    ) -> Result<WritableLease>;

    /// 取一块可写的**图像**资源。
    ///
    /// 与按字节分配是两回事，不能由它替代：按字节分配出来的块没有行跨度，之后任何按行
    /// 寻址的映射都无从下手。
    ///
    /// # Errors
    ///
    /// 描述非法、格式不支持或超出预算时失败。
    fn allocate_image(&self, descriptor: &ImageDescriptor, access: Access)
    -> Result<WritableLease>;

    /// 当前占用。诊断与预算核对用。
    fn reserved_bytes(&self) -> u64;

    /// 上限。
    fn budget_bytes(&self) -> u64;
}

/// 一个设备任务。
pub type ExecutorWork = Box<dyn FnOnce() -> Status + Send>;

/// 设备任务的提交口。
pub trait Executor: Send + Sync {
    /// 提交一个任务。
    ///
    /// # Errors
    ///
    /// 队列满时返回 `WouldBlock` —— 这是背压信号，不是错误。已取消或已排空时返回
    /// 对应错误。
    fn try_submit(&self, work: ExecutorWork) -> Result<Completion>;

    /// 停止接收新任务并等待在途任务结束。返回后队列必然为空。
    ///
    /// # Errors
    ///
    /// 在途任务失败时返回第一个失败。
    fn drain(&self) -> Status;

    /// 请求取消。它唤醒所有等待者，但不保证设备已经停止——调用方仍需 drain 才能安全
    /// 归还资源。
    fn cancel(&self);

    /// 是否已请求取消。
    fn cancelled(&self) -> bool;

    /// 在途任务数。
    fn in_flight(&self) -> usize;

    /// 队列容量。
    fn capacity(&self) -> usize;
}

/// 一个设备上的资源与执行服务集合。
pub trait DeviceResourceServices: Send + Sync {
    /// 分配器。
    fn allocator(&self) -> &dyn ResourceAllocator;

    /// 执行器。
    fn executor(&self) -> &dyn Executor;

    /// 设备丢失后资源被标记失效并隔离，不重入资源池。
    fn device_lost(&self) -> bool;
}
