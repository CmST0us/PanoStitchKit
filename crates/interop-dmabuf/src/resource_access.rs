// SPDX-License-Identifier: LicenseRef-Proprietary

//! DMA-BUF 域的 `ResourceAccess`。
//!
//! 它与另外三个域的区别只有一条，但那一条很要紧：**映射前后必须发
//! `DMA_BUF_IOCTL_SYNC`**。没有它，CPU 读到的可能是旧缓存行，而那不会报错，只会偶尔
//! 给出一帧花屏。
//!
//! 所以这里的 `MappedImageView` **持有那个映射对象**，析构时先 `end_cpu_access()` 再
//! munmap。把 SYNC 交给调用方记得调，等于把一类不报错的数据竞争交给人去记。
//!
//! ## 行跨度来自堆布局
//!
//! 这个域的面**几乎总是带 padding**。`MappedPlane::row_stride` 报的是堆的跨度，不是
//! width×bpp。

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use pano_contracts::{
    Access, BufferDescriptor, BufferSurface, ChannelOrder, Completion, ImageDescriptor,
    ImageSurface, MappedBufferView, MappedImageView, MappedPlane, ResourceAccess,
    ResourceDescriptor, ResourceLease, SampleType, WritableLease, domains,
};
use pano_core::{Error, ErrorCode, Result, Status, domain};

use crate::adopted::ImageSource;
use crate::heap::HeapMapping;
use crate::resource_pool::{DMABUF_DOMAIN, DmaBufResourcePool};

/// 一次映射的生存期。**析构时先 `end_cpu_access` 再 munmap**——顺序反了的话 SYNC 发给
/// 一个已经解除映射的缓冲。
struct HeapImageView {
    descriptor: ImageDescriptor,
    mapping: HeapMapping,
    row_stride: usize,
    syncs: Arc<AtomicUsize>,
}

impl Drop for HeapImageView {
    fn drop(&mut self) {
        if self.mapping.end_cpu_access().is_ok() {
            self.syncs.fetch_add(1, Ordering::Relaxed);
        }
        // 字段在这之后析构：munmap 发生在 SYNC 之后。
    }
}

impl MappedImageView for HeapImageView {
    fn plane_count(&self) -> usize {
        1
    }

    fn plane(&self, index: usize) -> Result<MappedPlane> {
        if index != 0 {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::OutOfBounds,
                "这个视图只有一个平面",
            ));
        }
        Ok(MappedPlane {
            data: self.mapping.data(),
            row_stride: self.row_stride,
            width: self.descriptor.width,
            height: self.descriptor.height,
        })
    }

    fn descriptor(&self) -> &ImageDescriptor {
        &self.descriptor
    }
}

/// 交错格式按样本字节数，半平面按亮度样本字节数。
fn row_bytes(descriptor: &ImageDescriptor) -> usize {
    let per_pixel = if descriptor.channels == ChannelOrder::Yuv420SemiPlanar {
        if descriptor.sample == SampleType::Unorm16 {
            2
        } else {
            1
        }
    } else {
        4
    };
    descriptor.width as usize * per_pixel
}

fn map_image(
    pool: &DmaBufResourcePool,
    resource: &ResourceDescriptor,
    descriptor: &ImageDescriptor,
    syncs: &Arc<AtomicUsize>,
) -> Result<Box<dyn MappedImageView>> {
    let image = pool.image_for(resource)?;
    // 描述与分配必须对得上。比的是"逻辑行宽 ≤ 堆的行跨度"，不是相等。
    if descriptor.width > image.width
        || descriptor.height > image.height
        || row_bytes(descriptor) > image.stride_bytes as usize
    {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::IncompatibleSurface,
            "图像描述超出这块 DMA-BUF 的尺寸",
        ));
    }
    let mapping = HeapMapping::map(&image)?;
    // **SYNC 在映射之后、读写之前。**
    mapping.begin_cpu_access()?;
    syncs.fetch_add(1, Ordering::Relaxed);
    Ok(Box::new(HeapImageView {
        descriptor: *descriptor,
        mapping,
        row_stride: image.stride_bytes as usize,
        syncs: Arc::clone(syncs),
    }))
}

/// 逐行复制两个映射平面。两端的行跨度几乎必然不同：堆对齐到 64 字节，主机池紧密排列。
fn copy_plane_rows(from: &MappedPlane, to: &MappedPlane, row_bytes: usize, rows: u32) -> Status {
    if from.data.is_null()
        || to.data.is_null()
        || from.row_stride < row_bytes
        || to.row_stride < row_bytes
        || from.height < rows
        || to.height < rows
    {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::InternalError,
            "映射平面容不下要复制的行",
        ));
    }
    for row in 0..rows as usize {
        let source = from.data.wrapping_add(row * from.row_stride);
        let target = to.data.wrapping_add(row * to.row_stride);
        // SAFETY: 两个平面都在各自的视图存活期间有效；上面已核对行数与行跨度，所以
        // 两个区间都落在映射内；源与目标属于不同的分配，不会重叠。
        unsafe { core::ptr::copy_nonoverlapping(source.cast_const(), target, row_bytes) };
    }
    Ok(())
}

fn same_shape(a: &ImageDescriptor, b: &ImageDescriptor) -> bool {
    a.width == b.width && a.height == b.height && a.sample == b.sample && a.channels == b.channels
}

/// DMA-BUF 域的映射与传输。
pub struct DmaBufResourceAccess {
    pool: Arc<DmaBufResourcePool>,
    host_access: Arc<dyn ResourceAccess>,
    transfers: AtomicUsize,
    bytes: AtomicU64,
    syncs: Arc<AtomicUsize>,
}

impl core::fmt::Debug for DmaBufResourceAccess {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("DmaBufResourceAccess")
            .field("pool", &self.pool)
            .field("transfers", &self.transfers)
            .field("bytes", &self.bytes)
            .field("syncs", &self.syncs)
            .finish_non_exhaustive()
    }
}

impl DmaBufResourceAccess {
    /// `host_access` 用来解析 `copy_to_host` 的目标——它在主机域，本对象解析不了。
    #[must_use]
    pub fn new(pool: Arc<DmaBufResourcePool>, host_access: Arc<dyn ResourceAccess>) -> Self {
        Self {
            pool,
            host_access,
            transfers: AtomicUsize::new(0),
            bytes: AtomicU64::new(0),
            syncs: Arc::new(AtomicUsize::new(0)),
        }
    }

    /// 主机传输次数。
    #[must_use]
    pub fn host_transfer_count(&self) -> usize {
        self.transfers.load(Ordering::Relaxed)
    }

    /// 主机传输字节数。
    #[must_use]
    pub fn host_transfer_bytes(&self) -> u64 {
        self.bytes.load(Ordering::Relaxed)
    }

    /// 发过几次 SYNC ioctl。**成对**——每次映射一进一出。
    #[must_use]
    pub fn sync_count(&self) -> usize {
        self.syncs.load(Ordering::Relaxed)
    }

    fn count_transfer(&self, row_bytes: usize, rows: u32) {
        self.transfers.fetch_add(1, Ordering::Relaxed);
        self.bytes.fetch_add(
            (row_bytes as u64).saturating_mul(u64::from(rows)),
            Ordering::Relaxed,
        );
    }
}

fn buffers_unsupported() -> Error {
    // 这个池只分配图像。缓冲要的是另一套布局，混用会让"够大就行"的复用把一张图的内存
    // 交给一段缓冲。
    Error::new(
        domain::PLATFORM,
        ErrorCode::Unsupported,
        "DMA-BUF 域目前只分配图像，不分配缓冲",
    )
}

impl ResourceAccess for DmaBufResourceAccess {
    fn map_read(&self, surface: &ImageSurface) -> Result<Box<dyn MappedImageView>> {
        if !surface.valid() {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "面无效",
            ));
        }
        if !surface.lease().access().contains(Access::HOST_MAPPABLE) {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::Unsupported,
                "该资源没有声明 hostMappable",
            ));
        }
        // 持有句柄不等于可以读：就绪性要单独确认。
        if !surface.ready().ready() {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::NotReady,
                "资源尚未就绪，现在映射读到的内容未定义",
            ));
        }
        map_image(
            &self.pool,
            surface.lease().descriptor(),
            surface.descriptor(),
            &self.syncs,
        )
    }

    fn map_read_buffer(&self, _surface: &BufferSurface) -> Result<Box<dyn MappedBufferView>> {
        Err(buffers_unsupported())
    }

    fn map_output(
        &self,
        lease: &WritableLease,
        descriptor: &ImageDescriptor,
    ) -> Result<Box<dyn MappedImageView>> {
        if !lease.valid() {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "写租约无效",
            ));
        }
        let access = lease.descriptor().access;
        if !access.contains(Access::DEVICE_WRITE) || !access.contains(Access::HOST_MAPPABLE) {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::Unsupported,
                "该资源没有声明可写或不可映射",
            ));
        }
        map_image(&self.pool, lease.descriptor(), descriptor, &self.syncs)
    }

    fn map_output_buffer(
        &self,
        _lease: &WritableLease,
        _descriptor: &BufferDescriptor,
    ) -> Result<Box<dyn MappedBufferView>> {
        Err(buffers_unsupported())
    }

    fn copy_to_host(
        &self,
        source: &ImageSurface,
        descriptor: &ImageDescriptor,
        destination: WritableLease,
    ) -> Result<ResourceLease> {
        if !same_shape(source.descriptor(), descriptor) {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::IncompatibleSurface,
                "显式传输要求两端的图像描述一致",
            ));
        }
        if source.domain() != DMABUF_DOMAIN {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::IncompatibleSurface,
                "源不在 DMA-BUF 域上",
            ));
        }
        // 参数校验在等待就绪之前：参数本来就错的调用不该先去等设备。
        if destination.descriptor().domain != domains::HOST {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "copyToHost 的目标必须位于 host 域",
            ));
        }
        source.ready().wait()?;
        let rows = descriptor.height;
        let bytes = row_bytes(descriptor);
        {
            let view = self.map_read(source)?;
            let from = view.plane(0)?;
            let target = self.host_access.map_output(&destination, descriptor)?;
            let to = target.plane(0)?;
            // **逐行。** 一次整块复制会把 padding 当成像素搬过去。
            copy_plane_rows(&from, &to, bytes, rows)?;
        }
        self.count_transfer(bytes, rows);
        destination.publish(Completion::immediate())
    }

    fn upload_from_host(
        &self,
        source: &ImageSurface,
        destination: &WritableLease,
        descriptor: &ImageDescriptor,
    ) -> Status {
        if !same_shape(source.descriptor(), descriptor) {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::IncompatibleSurface,
                "上传要求两端的图像描述一致",
            ));
        }
        if source.domain() != domains::HOST {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::IncompatibleSurface,
                "上传的源必须在 host 域",
            ));
        }
        if destination.descriptor().domain != DMABUF_DOMAIN {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "上传的目标必须在 DMA-BUF 域",
            ));
        }
        // 这个域可映射，所以上行不需要第二条传输机制。**AFBC 那种不可映射**，
        // `map_output` 会如实拒绝。
        let rows = descriptor.height;
        let bytes = row_bytes(descriptor);
        {
            let view = self.host_access.map_read(source)?;
            let from = view.plane(0)?;
            // 目标的映射在块尾收掉：SYNC 的另一半在析构里发。
            let target = self.map_output(destination, descriptor)?;
            let to = target.plane(0)?;
            copy_plane_rows(&from, &to, bytes, rows)?;
        }
        self.count_transfer(bytes, rows);
        Ok(())
    }

    fn upload_buffer_from_host(
        &self,
        _source: &BufferSurface,
        _destination: &WritableLease,
        _descriptor: &BufferDescriptor,
    ) -> Status {
        // 这个域只有图像面。缓冲的上行没有目标可写——**如实拒绝**，而不是悄悄成功。
        Err(Error::new(
            domain::PLATFORM,
            ErrorCode::Unsupported,
            "DMA-BUF 域没有缓冲资源",
        ))
    }
}
