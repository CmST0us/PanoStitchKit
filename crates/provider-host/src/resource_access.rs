// SPDX-License-Identifier: LicenseRef-Proprietary

//! 主机域的 `ResourceAccess` 实现。
//!
//! 主机内存是唯一保证可映射的域，所以这里的映射是**真映射**——直接把池里的字节交出去，
//! 没有中间拷贝。
//!
//! `copy_to_host` 在同一个域内退化成一次显式拷贝。它仍然计数——**同域拷贝也是拷贝**，
//! 把它记成零会让传输预算失真。

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use pano_contracts::{
    Access, BufferDescriptor, BufferSurface, ChannelOrder, Completion, ImageDescriptor,
    ImageSurface, MappedBufferView, MappedImageView, MappedPlane, ResourceAccess, ResourceLease,
    SampleType, WritableLease, bytes_per_pixel,
};
use pano_core::{Error, ErrorCode, Result, Status, domain};

use crate::resource_pool::{HostResourcePool, PlaneLayout};

struct PoolImageView {
    descriptor: ImageDescriptor,
    data: *mut u8,
    row_stride: usize,
    second: PlaneLayout,
}

impl MappedImageView for PoolImageView {
    fn plane_count(&self) -> usize {
        if self.second.height == 0 { 1 } else { 2 }
    }

    fn plane(&self, index: usize) -> Result<MappedPlane> {
        if index == 0 {
            return Ok(MappedPlane {
                data: self.data,
                row_stride: self.row_stride,
                width: self.descriptor.width,
                height: self.descriptor.height,
            });
        }
        // 半平面的第二个平面：色度，半高。**宽度报的是亮度宽**，因为一行色度是 W/2 个
        // 样本对——按 W/2 报会让按 `width * bytesPerPixel` 算行长的调用方少算一半。
        if index == 1 && self.second.height != 0 {
            return Ok(MappedPlane {
                data: self.data.wrapping_add(self.second.offset),
                row_stride: self.second.row_stride,
                width: self.descriptor.width,
                height: self.second.height,
            });
        }
        Err(Error::new(
            domain::PLATFORM,
            ErrorCode::OutOfBounds,
            format!("这个格式没有第 {index} 个平面"),
        ))
    }

    fn descriptor(&self) -> &ImageDescriptor {
        &self.descriptor
    }
}

struct PoolBufferView {
    descriptor: BufferDescriptor,
    data: *mut u8,
}

impl MappedBufferView for PoolBufferView {
    fn data(&self) -> *mut u8 {
        self.data
    }

    fn byte_size(&self) -> u64 {
        self.descriptor.byte_size
    }

    fn descriptor(&self) -> &BufferDescriptor {
        &self.descriptor
    }
}

fn require_mappable(lease: &ResourceLease) -> Status {
    if !lease.valid() {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::InvalidArgument,
            "租约无效",
        ));
    }
    // 先看声明，再看域：按域推导可映射性正是访问能力契约反对的那种合并。
    if !lease.access().contains(Access::HOST_MAPPABLE) {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::Unsupported,
            "该资源没有声明 hostMappable",
        ));
    }
    // 持有句柄不等于可以读：就绪性要单独确认。
    if !lease.ready().ready() {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::NotReady,
            "资源尚未就绪，现在映射读到的内容未定义",
        ));
    }
    Ok(())
}

/// 写租约的公共校验。**不看 `ready()`**：这块内存的内容正要由调用方产生。
fn require_writable(lease: &WritableLease) -> Status {
    if !lease.valid() {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::InvalidArgument,
            "写租约无效",
        ));
    }
    if !lease.descriptor().access.contains(Access::DEVICE_WRITE) {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::Unsupported,
            "该输出资源没有声明可写",
        ));
    }
    if !lease.descriptor().access.contains(Access::HOST_MAPPABLE) {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::Unsupported,
            "该输出资源没有声明 hostMappable",
        ));
    }
    Ok(())
}

fn same_shape(a: &ImageDescriptor, b: &ImageDescriptor) -> bool {
    a.width == b.width && a.height == b.height && a.sample == b.sample && a.channels == b.channels
}

/// 逐行复制平面 0。两个视图属于不同的分配。
fn copy_rows(from: &MappedPlane, to: &MappedPlane, row_bytes: usize, rows: u32) {
    for row in 0..rows as usize {
        let source = from.data.wrapping_add(row * from.row_stride).cast_const();
        let target = to.data.wrapping_add(row * to.row_stride);
        // SAFETY: 两个平面在各自视图存活期间有效；行数与行宽已由映射校验落在分配内；源与
        // 目标是不同的分配，不会重叠。
        unsafe { core::ptr::copy_nonoverlapping(source, target, row_bytes) };
    }
}

/// 主机域的映射与传输。
pub struct HostResourceAccess {
    pool: Arc<HostResourcePool>,
    transfers: AtomicUsize,
    bytes: AtomicU64,
}

impl core::fmt::Debug for HostResourceAccess {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("HostResourceAccess")
            .field("pool", &self.pool)
            .field("transfers", &self.transfers)
            .field("bytes", &self.bytes)
            .finish()
    }
}

impl HostResourceAccess {
    /// 以资源池构造。
    #[must_use]
    pub fn new(pool: Arc<HostResourcePool>) -> Self {
        Self {
            pool,
            transfers: AtomicUsize::new(0),
            bytes: AtomicU64::new(0),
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

    fn count(&self, bytes: u64) {
        self.transfers.fetch_add(1, Ordering::Relaxed);
        self.bytes.fetch_add(bytes, Ordering::Relaxed);
    }
}

impl ResourceAccess for HostResourceAccess {
    fn map_read(&self, surface: &ImageSurface) -> Result<Box<dyn MappedImageView>> {
        require_mappable(surface.lease())?;
        let resource = surface.lease().descriptor();
        let bytes = self.pool.bytes_for(resource)?;
        let row_stride = self.pool.row_stride_for(resource)?;
        let second = self.pool.second_plane_for(resource)?;
        Ok(Box::new(PoolImageView {
            descriptor: *surface.descriptor(),
            data: bytes.data,
            row_stride,
            second,
        }))
    }

    fn map_read_buffer(&self, surface: &BufferSurface) -> Result<Box<dyn MappedBufferView>> {
        require_mappable(surface.lease())?;
        let bytes = self.pool.bytes_for(surface.lease().descriptor())?;
        Ok(Box::new(PoolBufferView {
            descriptor: *surface.descriptor(),
            data: bytes.data,
        }))
    }

    fn map_output(
        &self,
        lease: &WritableLease,
        descriptor: &ImageDescriptor,
    ) -> Result<Box<dyn MappedImageView>> {
        require_writable(lease)?;
        let resource = lease.descriptor();
        let stride = self.pool.row_stride_for(resource)?;
        // 描述与分配必须对得上：写租约只知道字节数，图像描述来自调用方。半平面的字节数
        // 不是 stride × height——还有半高的色度平面。
        let per_pixel = bytes_per_pixel(descriptor.sample, descriptor.channels);
        let required = if descriptor.channels == ChannelOrder::Yuv420SemiPlanar {
            let sample_bytes: usize = if descriptor.sample == SampleType::Unorm16 {
                2
            } else {
                1
            };
            let luma_row = descriptor.width as usize * sample_bytes;
            if luma_row > stride {
                return Err(Error::new(
                    domain::PLATFORM,
                    ErrorCode::IncompatibleSurface,
                    "图像描述的亮度行宽超出该分配的行跨度",
                ));
            }
            stride as u64 * u64::from(descriptor.height)
                + luma_row as u64 * u64::from(descriptor.height / 2)
        } else {
            let row_bytes = descriptor.width as usize * per_pixel;
            if row_bytes > stride {
                return Err(Error::new(
                    domain::PLATFORM,
                    ErrorCode::IncompatibleSurface,
                    "图像描述的行宽超出该分配的行跨度",
                ));
            }
            stride as u64 * u64::from(descriptor.height)
        };
        if required > resource.size_in_bytes {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::IncompatibleSurface,
                "图像描述超出该分配的字节数",
            ));
        }
        let bytes = self.pool.bytes_for(resource)?;
        let second = self.pool.second_plane_for(resource)?;
        Ok(Box::new(PoolImageView {
            descriptor: *descriptor,
            data: bytes.data,
            row_stride: stride,
            second,
        }))
    }

    fn map_output_buffer(
        &self,
        lease: &WritableLease,
        descriptor: &BufferDescriptor,
    ) -> Result<Box<dyn MappedBufferView>> {
        require_writable(lease)?;
        if !descriptor.valid() {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "缓冲描述非法",
            ));
        }
        if descriptor.byte_size > lease.descriptor().size_in_bytes {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::IncompatibleSurface,
                "缓冲描述超出该分配的字节数",
            ));
        }
        let bytes = self.pool.bytes_for(lease.descriptor())?;
        Ok(Box::new(PoolBufferView {
            descriptor: *descriptor,
            data: bytes.data,
        }))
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
        let row_bytes = source.descriptor().width as usize
            * bytes_per_pixel(source.descriptor().sample, source.descriptor().channels);
        let rows = source.descriptor().height;
        {
            let readable = self.map_read(source)?;
            let writable = self.map_output(&destination, descriptor)?;
            let from = readable.plane(0)?;
            let to = writable.plane(0)?;
            copy_rows(&from, &to, row_bytes, rows);
        }
        // 同域拷贝也是拷贝：照样计数，否则传输预算会失真。
        self.count(row_bytes as u64 * u64::from(rows));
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
        let row_bytes =
            descriptor.width as usize * bytes_per_pixel(descriptor.sample, descriptor.channels);
        let rows = descriptor.height;
        {
            let readable = self.map_read(source)?;
            let writable = self.map_output(destination, descriptor)?;
            let from = readable.plane(0)?;
            let to = writable.plane(0)?;
            copy_rows(&from, &to, row_bytes, rows);
        }
        self.count(row_bytes as u64 * u64::from(rows));
        Ok(())
    }

    fn upload_buffer_from_host(
        &self,
        source: &BufferSurface,
        destination: &WritableLease,
        descriptor: &BufferDescriptor,
    ) -> Status {
        if source.descriptor().byte_size != descriptor.byte_size
            || source.descriptor().element_stride != descriptor.element_stride
        {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::IncompatibleSurface,
                "上传要求两端的缓冲描述一致",
            ));
        }
        let Ok(count) = usize::try_from(descriptor.byte_size) else {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::OutOfBounds,
                "缓冲字节数超出地址空间",
            ));
        };
        {
            let readable = self.map_read_buffer(source)?;
            let writable = self.map_output_buffer(destination, descriptor)?;
            // SAFETY: 两个映射在本块内有效；字节数已由映射校验不超过各自的分配；源与目标
            // 是不同的分配。
            unsafe {
                core::ptr::copy_nonoverlapping(
                    readable.data().cast_const(),
                    writable.data(),
                    count,
                );
            };
        }
        self.count(descriptor.byte_size);
        Ok(())
    }
}
