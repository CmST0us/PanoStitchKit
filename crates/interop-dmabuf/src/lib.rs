// SPDX-License-Identifier: LicenseRef-Proprietary

//! DMA-BUF / EGL 互操作。
//!
//! 描述布局与所有权，并从内核的 DMA heap 分配。**不导入、不执行 GPU 操作**——导入是
//! 各 provider 的 adapter 的事，而能不能导入必须由两端逐边协商。
//!
//! 因此这个 crate 不链接 EGL，也不链接 librga：分配一块 DMA-BUF 只需要
//! `<linux/dma-heap.h>`。少了 RGA 仍然可以分配、映射、导入。
//!
//! 内核相关的部分只在 Linux 上实现；其他平台上布局算术照常工作，分配与映射如实报告
//! 不可用。

pub mod adopted;
#[cfg(unix)]
pub mod allocation;
pub mod device_services;
pub mod domain_interop;
pub mod heap;
pub mod image;
pub mod resource_access;
pub mod resource_pool;

pub use adopted::{
    AdoptedDmaBufTable, CompositeImageSource, ImageSource, describe_image, host_mappable,
    layout_token_for,
};
#[cfg(unix)]
pub use allocation::{
    AllocationIdentity, RetainedAllocation, allocation_identity, same_allocation, same_layout,
};
pub use device_services::DmaBufDeviceServices;
pub use domain_interop::DmaBufDomainInterop;
pub use heap::{
    HeapKind, HeapLayout, HeapMapping, allocate_from_heap, describe_heap_layout, heap_available,
};
pub use image::{DmaBufCompletion, DmaBufLease, Image, PixelFormat, same_identity};
pub use resource_access::DmaBufResourceAccess;
pub use resource_pool::{DMABUF_DOMAIN, DmaBufResourcePool};
