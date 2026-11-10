// SPDX-License-Identifier: LicenseRef-Proprietary

//! DMA-BUF 资源域：按租约管理的堆分配。
//!
//! 这是唯一一个**存在的理由就是跨设备共享**的资源域：MPP 解出来的帧、GLES 导入的外部
//! 纹理、RGA 的源与目的，是同一块内存的三种看法。前三个域（host / Metal / GLES）各自
//! 属于一个设备；这一个属于**总线**。
//!
//! ## 可映射性：能，但要发 SYNC ioctl
//!
//! 这个域的 `MappedImageView` **持有映射对象**，析构时先 `end_cpu_access` 再 munmap。
//!
//! ## 行跨度来自堆布局，不是宽度
//!
//! 堆布局把行跨度对齐到 64 字节、存储高度对齐到 16 行（RGA 的要求），所以这个域的面
//! **几乎总是带 padding**。

use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use pano_contracts::{
    Access, AllocationId, ChannelOrder, ImageDescriptor, NativeLayoutToken, ResourceDescriptor,
    ResourceDomainId, ResourceOwner, SampleType, WritableLease,
};
use pano_core::{Error, ErrorCode, Result, domain};

use crate::adopted::ImageSource;
use crate::heap::{HeapKind, allocate_from_heap, heap_available};
use crate::image::{Image, PixelFormat};

/// DMA-BUF 的资源域标识。
pub const DMABUF_DOMAIN: ResourceDomainId = ResourceDomainId::new("dmabuf");

/// DMA-BUF 的面可以被任何一个导入它的设备读写，也可以被 CPU 映射（要发 SYNC）。它
/// **不是**渲染目标：那是导入方给自己的纹理点的位，不是这块内存的性质。
const DMABUF_ACCESS: Access = Access::from_bits(
    Access::DEVICE_READ.bits()
        | Access::DEVICE_WRITE.bits()
        | Access::HOST_MAPPABLE.bits()
        | Access::DEVICE_COPY_SOURCE.bits()
        | Access::DEVICE_COPY_TARGET.bits()
        | Access::EXPORTABLE.bits(),
);

fn format_for(descriptor: &ImageDescriptor) -> Result<PixelFormat> {
    match (descriptor.sample, descriptor.channels) {
        // 堆只认 rgba8 这一种线性 32 位格式；BGRA 的面以同样的字节数分配，通道顺序由
        // 导入方负责。
        (SampleType::Unorm8, ChannelOrder::Rgba | ChannelOrder::Bgra) => Ok(PixelFormat::Rgba8),
        (SampleType::Unorm8, ChannelOrder::Yuv420SemiPlanar) => Ok(PixelFormat::Nv12),
        // 10 bit 紧凑：MPP 的 nativeNv15 输出就是它。
        (SampleType::Unorm16, ChannelOrder::Yuv420SemiPlanar) => Ok(PixelFormat::Nv15),
        _ => Err(Error::new(
            domain::PLATFORM,
            ErrorCode::Unsupported,
            "DMA-BUF 堆不分配这种格式",
        )
        .with("descriptor", descriptor)),
    }
}

#[derive(Debug)]
struct Block {
    image: Image,
    width: u32,
    height: u32,
    format: PixelFormat,
    generation: u64,
    in_use: bool,
}

#[derive(Debug)]
struct PoolState {
    blocks: HashMap<u64, Block>,
    next_allocation: u64,
    reuse_count: u64,
    alive: bool,
}

/// DMA-BUF 资源池。分配、编码器查找与租约回收可以在不同线程上发生。
#[derive(Debug)]
pub struct DmaBufResourcePool {
    kind: HeapKind,
    state: Mutex<PoolState>,
}

fn resource_for(id: u64, generation: u64, size_bytes: usize) -> ResourceDescriptor {
    ResourceDescriptor {
        domain: DMABUF_DOMAIN,
        allocation: AllocationId::new(id),
        generation,
        size_in_bytes: size_bytes as u64,
        access: DMABUF_ACCESS,
        layout: NativeLayoutToken::default(),
    }
}

impl DmaBufResourcePool {
    /// `kind` 决定一致性策略。
    ///
    /// # Errors
    ///
    /// **没有这个堆时如实拒绝**（[`ErrorCode::Unsupported`]）：悄悄换一个堆会让一致性
    /// 策略变掉。
    pub fn create(kind: HeapKind) -> Result<Arc<Self>> {
        if !heap_available(kind) {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::Unsupported,
                "这台机器上没有这个 dma_heap",
            ));
        }
        Ok(Arc::new(Self {
            kind,
            state: Mutex::new(PoolState {
                blocks: HashMap::new(),
                next_allocation: 1,
                reuse_count: 0,
                alive: true,
            }),
        }))
    }

    fn lock(&self) -> MutexGuard<'_, PoolState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// 取一块可写的图像。
    ///
    /// # Errors
    ///
    /// 池已丢失返回 [`ErrorCode::DeviceLost`]；描述非法返回
    /// [`ErrorCode::InvalidArgument`]；格式不支持返回 [`ErrorCode::Unsupported`]；
    /// 堆分配失败时透传。
    pub fn acquire_image(self: &Arc<Self>, descriptor: &ImageDescriptor) -> Result<WritableLease> {
        let mut state = self.lock();
        if !state.alive {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::DeviceLost,
                "DMA-BUF 资源池已标记为丢失，不再分配",
            ));
        }
        if !descriptor.valid() {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "图像描述非法，不能分配",
            ));
        }
        let format = format_for(descriptor)?;
        let owner = || Arc::clone(self) as Arc<dyn ResourceOwner>;

        // 只复用**尺寸与格式都完全一致**的空闲块。"字节数相同"完全可能对应不同的宽度。
        let mut reused = None;
        for (&id, block) in &mut state.blocks {
            if block.in_use
                || block.width != descriptor.width
                || block.height != descriptor.height
                || block.format != format
            {
                continue;
            }
            block.in_use = true;
            block.generation = block.generation.saturating_add(1);
            reused = Some(resource_for(id, block.generation, block.image.size_bytes));
            break;
        }
        if let Some(resource) = reused {
            state.reuse_count = state.reuse_count.saturating_add(1);
            drop(state);
            return Ok(WritableLease::new(resource, owner()));
        }

        let image = allocate_from_heap(descriptor.width, descriptor.height, format, self.kind)?;
        let id = state.next_allocation;
        state.next_allocation = id.saturating_add(1);
        let resource = resource_for(id, 1, image.size_bytes);
        state.blocks.insert(
            id,
            Block {
                image,
                width: descriptor.width,
                height: descriptor.height,
                format,
                generation: 1,
                in_use: true,
            },
        );
        drop(state);
        Ok(WritableLease::new(resource, owner()))
    }

    /// 标记丢失：不再分配，租约释放时也不再回池。
    pub fn mark_lost(&self) {
        self.lock().alive = false;
    }

    /// 在用的分配数。
    #[must_use]
    pub fn live_allocation_count(&self) -> usize {
        self.lock()
            .blocks
            .values()
            .filter(|block| block.in_use)
            .count()
    }

    /// 空闲块数。
    #[must_use]
    pub fn free_block_count(&self) -> usize {
        self.lock()
            .blocks
            .values()
            .filter(|block| !block.in_use)
            .count()
    }

    /// 累计复用次数。
    #[must_use]
    pub fn reuse_count(&self) -> u64 {
        self.lock().reuse_count
    }

    /// 在用字节数。
    #[must_use]
    pub fn live_bytes(&self) -> u64 {
        self.lock()
            .blocks
            .values()
            .filter(|block| block.in_use)
            .map(|block| block.image.size_bytes as u64)
            .sum()
    }
}

impl ImageSource for DmaBufResourcePool {
    /// 取原生的 DMA-BUF 描述。仅供同域的 adapter 与 interop 使用；域或代次不符时拒绝。
    fn image_for(&self, resource: &ResourceDescriptor) -> Result<Image> {
        // AllocationId 只在域内唯一——每个池都从 1 开始发号。
        let state = self.lock();
        let found = (resource.domain == DMABUF_DOMAIN)
            .then(|| state.blocks.get(&resource.allocation.value()))
            .flatten()
            .filter(|block| block.in_use && block.generation == resource.generation);
        found.map(|block| block.image.clone()).ok_or_else(|| {
            Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "DMA-BUF 池里没有这块分配（或代次已过期）",
            )
        })
    }
}

impl ResourceOwner for DmaBufResourcePool {
    fn on_lease_released(&self, descriptor: &ResourceDescriptor) {
        if let Some(block) = self.lock().blocks.get_mut(&descriptor.allocation.value()) {
            block.in_use = false;
        }
    }

    fn alive(&self) -> bool {
        self.lock().alive
    }
}
