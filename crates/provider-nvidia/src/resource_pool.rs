// SPDX-License-Identifier: LicenseRef-Proprietary

//! CUDA 资源域：按租约管理的 pitch-linear 设备内存。
//!
//! 这个域的面是 `cuMemAlloc` 出来的线性缓冲：交错图一块，4:2:0 半平面（NV12/P010）
//! 亮度与色度各一块。行跨度向上对齐到 64 字节——NVENC 对 pitch 的对齐要求由设备内存
//! 分配天然满足（`cuMemAlloc` 至少 256 字节对齐），64 是我们自己声明的布局约定。
//!
//! ## 可映射性：否
//!
//! 设备指针不是 CPU 地址。`HOST_MAPPABLE` 不给，读写必须走
//! [`crate::resource_access`] 的显式传输——与 GLES 域同一立场。
//!
//! ## 身份与复用
//!
//! 与其余域同一套规则：复用推进 generation，旧租约的 `matches()` 变 false；设备丢失
//! 后不回池。释放只把块标记为空闲，真正的 `cuMemFree` 在池析构时发生——最后一份租约
//! 可能还在别的线程上析构，那里不适合做 CUDA 调用。

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use pano_contracts::{
    Access, AllocationId, BufferDescriptor, ChannelOrder, Completion, CompletionSignal,
    ImageDescriptor, NativeLayoutToken, ResourceDescriptor, ResourceDomainId, ResourceLease,
    ResourceOwner, SampleType, WritableLease, image_byte_size,
};
use pano_core::{Error, ErrorCode, Result, domain};
use pano_sys_nvidia as sys;

use crate::context::{CudaContext, CudaEvent};

/// CUDA 的资源域标识。
pub const CUDA_DOMAIN: ResourceDomainId = ResourceDomainId::new("cuda");

/// 行跨度对齐（字节）。
pub const ROW_ALIGNMENT: usize = 64;

/// 设备内存可以设备读写、设备内复制，也可以显式传输到主机；不可直接 host 映射。
const CUDA_ACCESS: Access = Access::from_bits(
    Access::DEVICE_READ.bits()
        | Access::DEVICE_WRITE.bits()
        | Access::DEVICE_COPY_SOURCE.bits()
        | Access::DEVICE_COPY_TARGET.bits(),
);

fn invalid(message: &str) -> Error {
    Error::new(domain::PLATFORM, ErrorCode::InvalidArgument, message)
}

/// 一个平面的设备布局。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CudaPlane {
    /// 设备指针。
    pub pointer: sys::CUdeviceptr,
    /// 行跨度（字节）。缓冲没有行的概念，为 0。
    pub row_stride: usize,
    /// 行数。缓冲为 0。
    pub height: u32,
    /// 平面字节数。
    pub bytes: usize,
}

/// 一次分配的全部平面。交错图与缓冲只有 `luma`；半平面另有 `chroma`。
#[derive(Clone, Copy, Debug, Default)]
pub struct CudaPlanes {
    /// 第一平面（交错图 / 亮度 / 缓冲本体）。
    pub luma: CudaPlane,
    /// 色度平面。`pointer == 0` 表示没有。
    pub chroma: CudaPlane,
}

/// Only pool allocations have a stable address after a picture lease is returned.
pub(crate) struct EncoderSurface {
    pub(crate) planes: CudaPlanes,
    pub(crate) storage: Option<Arc<CudaResourcePool>>,
}

#[derive(Debug)]
struct Block {
    planes: CudaPlanes,
    byte_size: u64,
    generation: u64,
    in_use: bool,
}

struct MappedImage {
    planes: CudaPlanes,
    ready: Arc<CudaEvent>,
    // 析构时将解码面交还给 NVDEC。
    _mapping: Box<dyn Send + Sync>,
}

impl Drop for MappedImage {
    fn drop(&mut self) {
        // An unused or cancelled frame still owns its NVDEC mapping until postprocessing
        // finishes. On the normal path the converting stream has already passed this event.
        let _ = self.ready.wait();
    }
}

#[derive(Default)]
struct PoolState {
    blocks: BTreeMap<u64, Block>,
    mapped: BTreeMap<u64, MappedImage>,
    next_allocation: u64,
    reuse_count: u64,
    live_bytes: u64,
    alive: bool,
}

/// CUDA 设备内存池。分配与租约回收可以在不同线程上发生。
pub struct CudaResourcePool {
    context: Arc<CudaContext>,
    state: Mutex<PoolState>,
}

impl core::fmt::Debug for CudaResourcePool {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("CudaResourcePool")
            .field("live_bytes", &self.live_bytes())
            .finish_non_exhaustive()
    }
}

fn aligned_stride(row_bytes: usize) -> usize {
    row_bytes.div_ceil(ROW_ALIGNMENT) * ROW_ALIGNMENT
}

/// 描述符要求的平面布局。不支持的格式如实拒绝。
fn layout_for(descriptor: &ImageDescriptor) -> Result<CudaPlanes> {
    if !descriptor.valid() {
        return Err(invalid("图像描述非法，不能分配"));
    }
    let width = descriptor.width as usize;
    let height = descriptor.height as usize;
    if descriptor.channels == ChannelOrder::Yuv420SemiPlanar {
        let sample_bytes = match descriptor.sample {
            SampleType::Unorm8 => 1,
            SampleType::Unorm16 => 2,
            _ => {
                return Err(Error::new(
                    domain::PLATFORM,
                    ErrorCode::Unsupported,
                    "CUDA 半平面只支持 8 位与 16 位样本",
                ));
            }
        };
        if height % 2 != 0 {
            return Err(invalid("4:2:0 半平面的高度必须是偶数"));
        }
        let stride = aligned_stride(width * sample_bytes);
        return Ok(CudaPlanes {
            luma: CudaPlane {
                pointer: 0,
                row_stride: stride,
                height: descriptor.height,
                bytes: stride * height,
            },
            chroma: CudaPlane {
                pointer: 0,
                row_stride: stride,
                height: descriptor.height / 2,
                bytes: stride * (height / 2),
            },
        });
    }
    let tight = image_byte_size(descriptor);
    if tight == 0 {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::Unsupported,
            "CUDA 池只分配交错排列的格式与 4:2:0 半平面",
        ));
    }
    Ok(CudaPlanes {
        luma: CudaPlane {
            pointer: 0,
            row_stride: tight as usize / height.max(1),
            height: descriptor.height,
            bytes: tight as usize,
        },
        chroma: CudaPlane::default(),
    })
}

impl CudaResourcePool {
    /// 以设备上下文建池。
    #[must_use]
    pub fn create(context: Arc<CudaContext>) -> Arc<Self> {
        Arc::new(Self {
            context,
            state: Mutex::new(PoolState {
                next_allocation: 1,
                alive: true,
                ..PoolState::default()
            }),
        })
    }

    fn lock(&self) -> MutexGuard<'_, PoolState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// 设备上下文。
    #[must_use]
    pub fn context(&self) -> &Arc<CudaContext> {
        &self.context
    }

    /// 当前占用的设备字节数。
    #[must_use]
    pub fn live_bytes(&self) -> u64 {
        self.lock().live_bytes
    }

    fn acquire(&self, mut planes: CudaPlanes, byte_size: u64) -> Result<ResourceDescriptor> {
        // 复用只看总字节数与两个平面的行跨度：一块原先装 P010 的内存可能被同布局的
        // 另一帧复用，但不能被别的布局复用走。
        let mut state = self.lock();
        if !state.alive {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::DeviceLost,
                "CUDA 资源池已标记为丢失，不再分配",
            ));
        }
        let reusable = state.blocks.iter().find_map(|(&id, block)| {
            if !block.in_use
                && block.byte_size == byte_size
                && block.planes.luma.row_stride == planes.luma.row_stride
                && block.planes.chroma.row_stride == planes.chroma.row_stride
            {
                Some(id)
            } else {
                None
            }
        });
        if let Some(id) = reusable {
            if let Some(block) = state.blocks.get_mut(&id) {
                block.in_use = true;
                block.generation += 1;
                block.planes.luma.height = planes.luma.height;
                block.planes.chroma.height = planes.chroma.height;
                let descriptor = ResourceDescriptor {
                    domain: CUDA_DOMAIN,
                    allocation: AllocationId::new(id),
                    generation: block.generation,
                    size_in_bytes: byte_size,
                    access: CUDA_ACCESS,
                    layout: NativeLayoutToken::linear_layout(),
                };
                state.reuse_count += 1;
                return Ok(descriptor);
            }
        }
        drop(state);

        // 分配在锁外做：cuMemAlloc 可能慢，不该挡住别的线程回收租约。
        planes.luma.pointer = self
            .context
            .alloc(planes.luma.bytes + planes.chroma.bytes)?;
        if planes.chroma.bytes != 0 {
            planes.chroma.pointer = planes.luma.pointer + planes.luma.bytes as u64;
        }

        let mut state = self.lock();
        if !state.alive {
            self.context.free(planes.luma.pointer);

            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::DeviceLost,
                "CUDA 资源池已标记为丢失，不再分配",
            ));
        }
        let id = state.next_allocation;
        state.next_allocation += 1;
        state.live_bytes += byte_size;
        state.blocks.insert(
            id,
            Block {
                planes,
                byte_size,
                generation: 1,
                in_use: true,
            },
        );
        Ok(ResourceDescriptor {
            domain: CUDA_DOMAIN,
            allocation: AllocationId::new(id),
            generation: 1,
            size_in_bytes: byte_size,
            access: CUDA_ACCESS,
            layout: NativeLayoutToken::linear_layout(),
        })
    }

    /// 申请一张图像的写租约。
    ///
    /// # Errors
    ///
    /// 描述非法、格式不支持、设备分配失败或池已丢失时返回错误。
    pub fn acquire_image(self: &Arc<Self>, descriptor: &ImageDescriptor) -> Result<WritableLease> {
        let planes = layout_for(descriptor)?;
        let byte_size = (planes.luma.bytes + planes.chroma.bytes) as u64;
        let resource = self.acquire(planes, byte_size)?;
        Ok(WritableLease::new(
            resource,
            Arc::clone(self) as Arc<dyn ResourceOwner>,
        ))
    }

    /// 申请一段缓冲的写租约。
    ///
    /// # Errors
    ///
    /// 描述非法、设备分配失败或池已丢失时返回错误。
    pub fn acquire_buffer(
        self: &Arc<Self>,
        descriptor: &BufferDescriptor,
    ) -> Result<WritableLease> {
        if !descriptor.valid() {
            return Err(invalid("缓冲描述非法，不能分配"));
        }
        let bytes = descriptor.byte_size as usize;
        let planes = CudaPlanes {
            luma: CudaPlane {
                pointer: 0,
                row_stride: 0,
                height: 0,
                bytes,
            },
            chroma: CudaPlane::default(),
        };
        let resource = self.acquire(planes, descriptor.byte_size)?;
        Ok(WritableLease::new(
            resource,
            Arc::clone(self) as Arc<dyn ResourceOwner>,
        ))
    }

    /// 发布借用的只读设备面。最后一份租约析构时释放映射，池不释放其显存。
    ///
    /// # Safety
    /// 事件必须标记此 CUDA 上下文写完两个平面的位置。平面在 mapping 析构前有效。
    pub(crate) unsafe fn publish_mapped(
        self: &Arc<Self>,
        planes: CudaPlanes,
        ready: Arc<CudaEvent>,
        mapping: impl Send + Sync + 'static,
    ) -> Result<ResourceLease> {
        let mapped = MappedImage {
            planes,
            ready: Arc::clone(&ready),
            _mapping: Box::new(mapping),
        };
        let mut state = self.lock();
        if !state.alive {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::DeviceLost,
                "CUDA 资源池已失效",
            ));
        }
        let id = state.next_allocation;
        state.next_allocation += 1;
        state.mapped.insert(id, mapped);
        let descriptor = ResourceDescriptor {
            domain: CUDA_DOMAIN,
            allocation: AllocationId::new(id),
            generation: 1,
            size_in_bytes: (planes.luma.bytes + planes.chroma.bytes) as u64,
            access: Access::DEVICE_READ,
            layout: NativeLayoutToken::linear_layout(),
        };
        Ok(ResourceLease::new(
            descriptor,
            self.clone(),
            Completion::new(ready),
        ))
    }

    /// 取一次分配的平面布局。仅供同域的 adapter 与协议胶水使用。
    ///
    /// # Errors
    ///
    /// 描述符不属于 CUDA 域、分配不存在或代次过期时返回 [`ErrorCode::InvalidArgument`]。
    pub fn planes_for(&self, resource: &ResourceDescriptor) -> Result<CudaPlanes> {
        self.lookup_planes(resource).map(|(planes, _)| planes)
    }

    /// Make the source ready on a CUDA consumer stream, then return its planes.
    ///
    /// # Safety
    /// The stream must be live in this pool's context. Retain the lease through the last read.
    /// # Errors
    /// Reports stale leases, producer failures, or an invalid CUDA stream.
    pub unsafe fn planes_for_stream(
        &self,
        lease: &ResourceLease,
        stream: sys::CUstream,
    ) -> Result<CudaPlanes> {
        // SAFETY: the public caller supplies a stream in this pool's context.
        unsafe { self.stream_planes(lease, stream) }.map(|(planes, _)| planes)
    }

    pub(crate) unsafe fn encoder_surface(
        self: &Arc<Self>,
        lease: &ResourceLease,
        stream: sys::CUstream,
    ) -> Result<EncoderSurface> {
        // SAFETY: the encoder consumes this lease on its configured input stream.
        let (planes, owned) = unsafe { self.stream_planes(lease, stream) }?;
        Ok(EncoderSurface {
            planes,
            storage: owned.then(|| self.clone()),
        })
    }

    unsafe fn stream_planes(
        &self,
        lease: &ResourceLease,
        stream: sys::CUstream,
    ) -> Result<(CudaPlanes, bool)> {
        if !lease
            .owner()
            .is_some_and(|owner| core::ptr::addr_eq(Arc::as_ptr(owner), self))
        {
            return Err(invalid("CUDA lease belongs to another pool"));
        }
        let (planes, event) = self.lookup_planes(lease.descriptor())?;
        let owned = event.is_none();
        if let Some(event) = event {
            event.wait_on(stream)?;
        } else if let Some(submission) = lease
            .ready()
            .native_signal::<crate::texture_writer::CudaSubmission>()
        {
            submission.wait_on(stream)?;
        } else {
            lease.ready().wait()?;
        }
        Ok((planes, owned))
    }

    fn lookup_planes(
        &self,
        resource: &ResourceDescriptor,
    ) -> Result<(CudaPlanes, Option<Arc<CudaEvent>>)> {
        if resource.domain != CUDA_DOMAIN {
            return Err(invalid("这个租约不在 CUDA 域上"));
        }
        let state = self.lock();
        if let Some(mapped) = state.mapped.get(&resource.allocation.value()) {
            if resource.generation != 1 {
                return Err(invalid("借用的 CUDA 面代次不匹配"));
            }
            return Ok((mapped.planes, Some(Arc::clone(&mapped.ready))));
        }
        let Some(block) = state
            .blocks
            .get(&resource.allocation.value())
            .filter(|block| block.in_use)
        else {
            return Err(invalid("CUDA 池里没有这个分配"));
        };
        if block.generation != resource.generation {
            return Err(invalid("租约的代次与当前分配不符：这块已经被复用"));
        }
        Ok((block.planes, None))
    }

    /// 设备丢失：之后所有分配失败，已发出的租约不再回池。
    pub fn mark_lost(&self) {
        self.lock().alive = false;
    }
}

impl ResourceOwner for CudaResourcePool {
    fn on_lease_released(&self, descriptor: &ResourceDescriptor) {
        let mut state = self.lock();
        if descriptor.generation == 1
            && let Some(mapped) = state.mapped.remove(&descriptor.allocation.value())
        {
            drop(state);
            drop(mapped);
            return;
        }
        if let Some(block) = state.blocks.get_mut(&descriptor.allocation.value()) {
            // 代次对不上说明这是旧租约迟到的析构，那块已经是别人的了——不能动它。
            if block.generation == descriptor.generation && block.in_use {
                block.in_use = false;
            }
        }
    }

    fn alive(&self) -> bool {
        self.lock().alive
    }
}

impl Drop for CudaResourcePool {
    fn drop(&mut self) {
        let state = self.lock();
        for block in state.blocks.values() {
            self.context.free(block.planes.luma.pointer);
        }
    }
}

#[cfg(test)]
mod event_tests {
    use super::*;
    use crate::{DeviceBuffer, cuda_api::check_cuda};

    #[test]
    #[ignore = "requires an NVIDIA CUDA device"]
    fn mapped_frame_orders_a_second_stream_and_retires_unused_frames() -> Result<()> {
        let ctx = Arc::new(CudaContext::initialize(0)?);
        let _current = ctx.enter()?;
        let pool = CudaResourcePool::create(Arc::clone(&ctx));
        let producer = ctx.create_stream()?;
        let consumer = ctx.create_stream()?;
        let result = (|| {
            let api = &ctx.api().cuda;
            let bytes = 1 << 20;
            for consume in [true, false] {
                let image = DeviceBuffer::alloc(&ctx, bytes)?;
                check_cuda(
                    api,
                    // SAFETY: bytes/4 words fit the allocation; the mapping below owns it.
                    unsafe {
                        api.cuMemsetD32Async(image.pointer(), 0x3737_3737, bytes / 4, producer)
                    },
                    "test source",
                )?;
                let marker = CudaEvent::record(&ctx, producer)?;
                let plane = CudaPlane {
                    pointer: image.pointer(),
                    row_stride: bytes,
                    height: 1,
                    bytes,
                };
                // SAFETY: image owns the allocation and marker follows its final write.
                let lease = unsafe {
                    pool.publish_mapped(
                        CudaPlanes {
                            luma: plane,
                            ..Default::default()
                        },
                        marker,
                        image,
                    )
                }?;
                let desc = lease.descriptor().clone();
                let completion = lease.ready().clone();
                if consume {
                    let destination = DeviceBuffer::alloc(&ctx, bytes)?;
                    // SAFETY: consumer belongs to ctx; the lease stays live through its final read.
                    let view = unsafe { pool.planes_for_stream(&lease, consumer) }?;
                    check_cuda(
                        api,
                        // SAFETY: both allocations cover bytes and are live on consumer.
                        unsafe {
                            api.cuMemcpyDtoDAsync_v2(
                                destination.pointer(),
                                view.luma.pointer,
                                bytes,
                                consumer,
                            )
                        },
                        "test consumer",
                    )?;
                    ctx.synchronize_stream(consumer)?;
                    let mut output = vec![0; bytes];
                    destination.read(&mut output)?;
                    assert!(output.iter().all(|&b| b == 0x37));
                }
                drop(lease);
                assert!(completion.ready());
                assert!(pool.planes_for(&desc).is_err());
            }
            Ok(())
        })();
        ctx.destroy_stream(consumer);
        ctx.destroy_stream(producer);
        result
    }
}
