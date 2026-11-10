// SPDX-License-Identifier: LicenseRef-Proprietary

//! 主机资源域：分配、租约、回收。
//!
//! 主机域是唯一保证可映射的域，所以它也是其余域的功能基线：任何一条 GPU 路径都必须
//! 能在这里跑出正确结果。
//!
//! ## 池复用必须推进 generation
//!
//! 同一个 `AllocationId` 被复用时 generation 加一。旧租约的 `matches()` 因此变成
//! false——没有它，一个被回收并重新分配的 allocation 会让旧持有者读到别人的内容，而且
//! 不报错。
//!
//! ## 分配不做"差不多大小"的复用
//!
//! 只复用**字节数与行跨度完全相同**的空闲块。按"够大就行"复用会让 stride 与实际分配
//! 大小脱节，而纹理的 stride 不能从字节数推导。
//!
//! ## 大块按页对齐
//!
//! 不小于 64 KiB 的分配按 64 KiB 对齐，让设备 adapter 可以不拷贝地借用整页。逻辑尺寸、
//! 行跨度与租约所有权不变。

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::collections::HashMap;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use pano_contracts::{
    Access, AllocationId, BufferDescriptor, ChannelOrder, ImageDescriptor, NativeLayoutToken,
    ResourceDescriptor, ResourceOwner, SampleType, WritableLease, bytes_per_pixel, domains,
    image_byte_size,
};
use pano_core::{Error, ErrorCode, Result, Status, domain};

/// 大分配的对齐与门槛。
const PAGE_ALIGNMENT: usize = 65536;
/// 小分配的对齐。
const DEFAULT_ALIGNMENT: usize = 16;

/// 主机内存能做的事。它**没有** renderTarget：主机不是渲染目标。
pub const HOST_ACCESS: Access = Access::from_bits(
    Access::DEVICE_READ.bits()
        | Access::DEVICE_WRITE.bits()
        | Access::HOST_MAPPABLE.bits()
        | Access::DEVICE_COPY_SOURCE.bits()
        | Access::DEVICE_COPY_TARGET.bits()
        | Access::EXPORTABLE.bits(),
);

/// 一块清零的堆存储。
///
/// # Invariants
///
/// `pointer` 由 `alloc_zeroed(layout)` 返回且非空，`layout.size() > 0`，在析构前一直
/// 有效、地址不变。
struct ImageStorage {
    pointer: NonNull<u8>,
    layout: Layout,
}

// SAFETY: 本类型独占它的分配，像普通的 `Vec<u8>` 一样可以跨线程移交与共享只读引用。
unsafe impl Send for ImageStorage {}
// SAFETY: 同上；写入经由映射视图进行，其独占性由写租约保证。
unsafe impl Sync for ImageStorage {}

impl ImageStorage {
    fn allocate(size: usize) -> Result<Self> {
        // 小块与 C++ 的 `operator new` 一样按 16 字节对齐：调用方会把映射按 `u16`/`f32`
        // 解释。
        let alignment = if size >= PAGE_ALIGNMENT {
            PAGE_ALIGNMENT
        } else {
            DEFAULT_ALIGNMENT
        };
        let Ok(layout) = Layout::from_size_align(size.max(1), alignment) else {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InsufficientMemory,
                "主机分配的大小无法表示",
            ));
        };
        // SAFETY: `layout` 的大小非零。
        let raw = unsafe { alloc_zeroed(layout) };
        let Some(pointer) = NonNull::new(raw) else {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InsufficientMemory,
                "主机内存分配失败",
            )
            .with("bytes", size));
        };
        // INVARIANT: 指针来自 `alloc_zeroed(layout)` 且非空。
        Ok(Self { pointer, layout })
    }
}

impl Drop for ImageStorage {
    fn drop(&mut self) {
        // SAFETY: 按类型不变量，`pointer` 由同一个 `layout` 分配且尚未释放。
        unsafe { dealloc(self.pointer.as_ptr(), self.layout) };
    }
}

/// 一块分配里第二个平面的布局。交错格式的 `height` 为 0。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PlaneLayout {
    /// 块内字节偏移。
    pub offset: usize,
    /// 行跨度。
    pub row_stride: usize,
    /// 行数。
    pub height: u32,
}

/// 一块主机分配的地址与字节数。
///
/// 指针在对应租约存活（且 generation 不变）期间有效。
#[derive(Clone, Copy, Debug)]
pub struct HostBytes {
    /// 首地址。
    pub data: *mut u8,
    /// 字节数。
    pub len: usize,
}

struct Block {
    bytes: ImageStorage,
    byte_size: u64,
    row_stride: usize,
    second: PlaneLayout,
    generation: u64,
    in_use: bool,
}

struct PoolState {
    blocks: HashMap<u64, Block>,
    next_allocation: u64,
    reuse_count: u64,
    alive: bool,
}

/// 主机资源池。分配、查找与租约回收可以在不同线程上发生。
pub struct HostResourcePool {
    state: Mutex<PoolState>,
}

impl core::fmt::Debug for HostResourcePool {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("HostResourcePool")
            .field("live", &self.live_allocation_count())
            .field("free", &self.free_block_count())
            .finish_non_exhaustive()
    }
}

fn invalid(message: &str) -> Error {
    Error::new(domain::PLATFORM, ErrorCode::InvalidArgument, message)
}

fn descriptor_for(id: u64, generation: u64, byte_size: u64, access: Access) -> ResourceDescriptor {
    ResourceDescriptor {
        domain: domains::HOST,
        allocation: AllocationId::new(id),
        generation,
        size_in_bytes: byte_size,
        access,
        layout: NativeLayoutToken::linear_layout(),
    }
}

/// 别的域的描述符必须被拒绝：`AllocationId` 只在域内唯一，两个池都从 1 开始发号。
fn require_own_domain(resource: &ResourceDescriptor) -> Status {
    if resource.domain != domains::HOST {
        return Err(invalid("这个描述符不属于主机域").with("domain", resource.domain.name()));
    }
    Ok(())
}

impl HostResourcePool {
    /// 新建一个空池。
    #[must_use]
    pub fn create() -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(PoolState {
                blocks: HashMap::new(),
                next_allocation: 1,
                reuse_count: 0,
                alive: true,
            }),
        })
    }

    fn lock(&self) -> MutexGuard<'_, PoolState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// 一张主机图像要占多少字节。`acquire_image` 与带预算的分配器共用这一份算式。
    ///
    /// # Errors
    ///
    /// 描述非法、半平面高度为奇数时返回 [`ErrorCode::InvalidArgument`]；格式不支持返回
    /// [`ErrorCode::Unsupported`]。
    pub fn image_byte_size(descriptor: &ImageDescriptor) -> Result<u64> {
        if !descriptor.valid() {
            return Err(invalid("图像描述非法，不能算尺寸"));
        }
        if descriptor.channels == ChannelOrder::Yuv420SemiPlanar {
            if descriptor.sample != SampleType::Unorm16 && descriptor.sample != SampleType::Unorm8 {
                return Err(Error::new(
                    domain::PLATFORM,
                    ErrorCode::Unsupported,
                    "半平面只支持 8 位与 16 位样本",
                ));
            }
            // 色度平面是半高，奇数高度没有唯一的取整方式。
            if descriptor.height % 2 != 0 {
                return Err(invalid("4:2:0 半平面的高度必须是偶数"));
            }
        }
        let bytes = image_byte_size(descriptor);
        if bytes == 0 {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::Unsupported,
                "主机池只分配交错排列的格式与 4:2:0 半平面",
            ));
        }
        Ok(bytes)
    }

    fn acquire(
        &self,
        byte_size: u64,
        row_stride: usize,
        second: PlaneLayout,
        access: Access,
    ) -> Result<ResourceDescriptor> {
        let mut state = self.lock();
        if !state.alive {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::DeviceLost,
                "主机资源池已标记为丢失，不再分配",
            ));
        }
        if byte_size == 0 {
            return Err(invalid("分配大小不能为零"));
        }
        // 只复用字节数与行跨度都完全相同的空闲块。
        let mut reused = None;
        for (&id, block) in &mut state.blocks {
            if block.in_use || block.byte_size != byte_size || block.row_stride != row_stride {
                continue;
            }
            block.in_use = true;
            // 复用时重设平面布局：复用判据只看字节数与行跨度，一块原先装 P010 的内存
            // 完全可能被一张交错图复用走。
            block.second = second;
            // 复用必须推进 generation：旧租约的 matches() 因此变成 false。
            block.generation = block.generation.wrapping_add(1);
            reused = Some(descriptor_for(id, block.generation, byte_size, access));
            break;
        }
        if let Some(descriptor) = reused {
            state.reuse_count = state.reuse_count.wrapping_add(1);
            return Ok(descriptor);
        }

        let Ok(size) = usize::try_from(byte_size) else {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InsufficientMemory,
                "分配大小超出地址空间",
            ));
        };
        let bytes = ImageStorage::allocate(size)?;
        let id = state.next_allocation;
        state.next_allocation = id.wrapping_add(1);
        state.blocks.insert(
            id,
            Block {
                bytes,
                byte_size,
                row_stride,
                second,
                generation: 1,
                in_use: true,
            },
        );
        Ok(descriptor_for(id, 1, byte_size, access))
    }

    /// 申请一张主机图像的**写租约**。行跨度是紧密排列。
    ///
    /// `Yuv420SemiPlanar` 分配两段连续存储：亮度 W×H，色度 W×(H/2)（两个分量交错）。
    ///
    /// # Errors
    ///
    /// 池已丢失返回 [`ErrorCode::DeviceLost`]；描述非法返回
    /// [`ErrorCode::InvalidArgument`]；格式不支持返回 [`ErrorCode::Unsupported`]。
    pub fn acquire_image(self: &Arc<Self>, descriptor: &ImageDescriptor) -> Result<WritableLease> {
        if !descriptor.valid() {
            return Err(invalid("图像描述非法，不能分配"));
        }
        if descriptor.channels == ChannelOrder::Yuv420SemiPlanar {
            if descriptor.sample != SampleType::Unorm16 && descriptor.sample != SampleType::Unorm8 {
                return Err(Error::new(
                    domain::PLATFORM,
                    ErrorCode::Unsupported,
                    "半平面只支持 8 位与 16 位样本",
                ));
            }
            if descriptor.height % 2 != 0 {
                return Err(invalid("4:2:0 半平面的高度必须是偶数"));
            }
            let sample_bytes: usize = if descriptor.sample == SampleType::Unorm16 {
                2
            } else {
                1
            };
            let luma_stride = descriptor.width as usize * sample_bytes;
            // 色度一行是 W/2 个样本对，即与亮度同宽的字节数。
            let chroma_stride = luma_stride;
            let chroma_height = descriptor.height / 2;
            let luma_bytes = luma_stride * descriptor.height as usize;
            let second = PlaneLayout {
                offset: luma_bytes,
                row_stride: chroma_stride,
                height: chroma_height,
            };
            let byte_size = (luma_bytes + chroma_stride * chroma_height as usize) as u64;
            let resource = self.acquire(byte_size, luma_stride, second, HOST_ACCESS)?;
            return Ok(WritableLease::new(
                resource,
                Arc::clone(self) as Arc<dyn ResourceOwner>,
            ));
        }
        let per_pixel = bytes_per_pixel(descriptor.sample, descriptor.channels);
        if per_pixel == 0 {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::Unsupported,
                "主机池只分配交错排列的格式",
            ));
        }
        let row_stride = descriptor.width as usize * per_pixel;
        let byte_size = row_stride as u64 * u64::from(descriptor.height);
        let resource = self.acquire(byte_size, row_stride, PlaneLayout::default(), HOST_ACCESS)?;
        Ok(WritableLease::new(
            resource,
            Arc::clone(self) as Arc<dyn ResourceOwner>,
        ))
    }

    /// 申请一段主机缓冲的写租约。
    ///
    /// 缓冲没有行的概念，用 0 作为"无行跨度"，它同时参与复用匹配——这样一块缓冲不会
    /// 被当成同尺寸图像的空闲块复用过去。
    ///
    /// # Errors
    ///
    /// 描述非法或池已丢失时失败。
    pub fn acquire_buffer(
        self: &Arc<Self>,
        descriptor: &BufferDescriptor,
    ) -> Result<WritableLease> {
        if !descriptor.valid() {
            return Err(invalid("缓冲描述非法，不能分配"));
        }
        let resource =
            self.acquire(descriptor.byte_size, 0, PlaneLayout::default(), HOST_ACCESS)?;
        Ok(WritableLease::new(
            resource,
            Arc::clone(self) as Arc<dyn ResourceOwner>,
        ))
    }

    fn with_block<R>(
        &self,
        resource: &ResourceDescriptor,
        read: impl FnOnce(&Block) -> R,
    ) -> Result<R> {
        require_own_domain(resource)?;
        let state = self.lock();
        let Some(block) = state
            .blocks
            .get(&resource.allocation.value())
            .filter(|block| block.in_use)
        else {
            return Err(invalid("主机池里没有这个分配"));
        };
        // 代次必须对上：对不上说明这块已经被回收并重新分配。
        if block.generation != resource.generation {
            return Err(invalid("租约的代次与当前分配不符：这块已经被复用"));
        }
        Ok(read(block))
    }

    /// 取字节。仅供同域的 `ResourceAccess` 与设备 adapter 使用——**不要**把它当成公共
    /// 读写口，那会绕过租约的就绪性与代次检查。
    ///
    /// # Errors
    ///
    /// 描述符不属于主机域、分配不存在或代次过期时返回 [`ErrorCode::InvalidArgument`]。
    pub fn bytes_for(&self, resource: &ResourceDescriptor) -> Result<HostBytes> {
        self.with_block(resource, |block| HostBytes {
            data: block.bytes.pointer.as_ptr(),
            len: block.bytes.layout.size().min(block.byte_size as usize),
        })
    }

    /// 图像的行跨度。池自己记着它，因为字节数推不出来。
    ///
    /// # Errors
    ///
    /// 同 [`HostResourcePool::bytes_for`]。
    pub fn row_stride_for(&self, resource: &ResourceDescriptor) -> Result<usize> {
        self.with_block(resource, |block| block.row_stride)
    }

    /// 第二个平面的布局。单平面的分配返回 `height == 0` 的布局。
    ///
    /// # Errors
    ///
    /// 同 [`HostResourcePool::bytes_for`]。
    pub fn second_plane_for(&self, resource: &ResourceDescriptor) -> Result<PlaneLayout> {
        self.with_block(resource, |block| block.second)
    }

    /// 设备丢失的模拟入口：之后所有分配失败，已发出的租约不再回池。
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

    /// 当前**在用**的字节合计。预算按它算：回了池的块不该继续占预算。
    #[must_use]
    pub fn live_bytes(&self) -> u64 {
        self.lock()
            .blocks
            .values()
            .filter(|block| block.in_use)
            .map(|block| block.byte_size)
            .sum()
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
}

impl ResourceOwner for HostResourcePool {
    fn on_lease_released(&self, descriptor: &ResourceDescriptor) {
        // "丢失后不回池"由契约保证：拥有者不 alive 时租约根本不调用这里。
        if let Some(block) = self.lock().blocks.get_mut(&descriptor.allocation.value()) {
            block.in_use = false;
        }
    }

    fn alive(&self) -> bool {
        self.lock().alive
    }
}
