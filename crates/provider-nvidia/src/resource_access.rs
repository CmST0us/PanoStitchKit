// SPDX-License-Identifier: LicenseRef-Proprietary

//! CUDA 域的 `ResourceAccess`。
//!
//! 四个映射入口均拒绝：设备指针不是 CPU 地址，读写必须走显式传输——与 GLES 域同一
//! 立场。业务算法不通过 `map_read()` 偷偷完成 GPU → CPU 回退；计划需要 CPU 阶段时由
//! 协商器插入显式的 `HostTransfer` 边，落在下面两个传输入口上。

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use pano_contracts::{
    Access, BufferDescriptor, BufferSurface, Completion, ImageDescriptor, ImageSurface,
    MappedBufferView, MappedImageView, ResourceAccess, ResourceLease, WritableLease, domains,
};
use pano_core::{Error, ErrorCode, Result, Status, domain};
use pano_provider_host::{HostResourceAccess, HostResourcePool};

use crate::resource_pool::{CUDA_DOMAIN, CudaPlane, CudaResourcePool};

fn nothing_is_mappable(what: &str) -> Error {
    Error::new(
        domain::PLATFORM,
        ErrorCode::Unsupported,
        format!("CUDA 域的{what}不可 host 映射：设备指针不是 CPU 地址，读写必须走显式传输"),
    )
}

fn incompatible(message: &str) -> Error {
    Error::new(domain::PLATFORM, ErrorCode::IncompatibleSurface, message)
}

fn same_shape(a: &ImageDescriptor, b: &ImageDescriptor) -> bool {
    a.width == b.width && a.height == b.height && a.sample == b.sample && a.channels == b.channels
}

/// 映射平面覆盖 `rows` 行、每行至少 `row_bytes` 字节时，返回可写切片的长度。
fn plane_extent(
    row_stride: usize,
    plane_height: u32,
    rows: u32,
    row_bytes: usize,
) -> Option<usize> {
    if (plane_height as usize) < rows as usize || row_stride < row_bytes || rows == 0 {
        return None;
    }
    row_stride
        .checked_mul(rows as usize - 1)?
        .checked_add(row_bytes)
}

/// CUDA 域的显式传输。见模块文档。
pub struct CudaResourceAccess {
    pool: Arc<CudaResourcePool>,
    host_access: Arc<HostResourceAccess>,
    host_pool: Arc<HostResourcePool>,
    transfers: AtomicUsize,
    bytes: AtomicU64,
}

impl core::fmt::Debug for CudaResourceAccess {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("CudaResourceAccess")
            .field("transfers", &self.host_transfer_count())
            .field("bytes", &self.host_transfer_bytes())
            .finish_non_exhaustive()
    }
}

impl CudaResourceAccess {
    /// 以本域的池、主机池与主机访问器构造。
    #[must_use]
    pub fn new(
        pool: Arc<CudaResourcePool>,
        host_pool: Arc<HostResourcePool>,
        host_access: Arc<HostResourceAccess>,
    ) -> Self {
        Self {
            pool,
            host_access,
            host_pool,
            transfers: AtomicUsize::new(0),
            bytes: AtomicU64::new(0),
        }
    }

    /// 上行与下行的传输次数。
    #[must_use]
    pub fn host_transfer_count(&self) -> usize {
        self.transfers.load(Ordering::Relaxed)
    }

    /// 上行与下行的传输字节数。
    #[must_use]
    pub fn host_transfer_bytes(&self) -> u64 {
        self.bytes.load(Ordering::Relaxed)
    }

    fn count(&self, bytes: u64) {
        self.transfers.fetch_add(1, Ordering::Relaxed);
        self.bytes.fetch_add(bytes, Ordering::Relaxed);
    }

    /// 主机侧一个平面的地址与行跨度。
    fn host_plane(
        view: &dyn MappedImageView,
        index: usize,
        rows: u32,
        row_bytes: usize,
    ) -> Result<(*mut u8, usize)> {
        let plane = view.plane(index)?;
        if plane.data.is_null()
            || plane_extent(plane.row_stride, plane.height, rows, row_bytes).is_none()
        {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::OutOfBounds,
                "主机侧的映射平面容纳不下整幅传输",
            ));
        }
        Ok((plane.data, plane.row_stride))
    }

    fn transfer_plane(
        &self,
        device: &CudaPlane,
        host: *mut u8,
        host_pitch: usize,
        rows: u32,
        row_bytes: usize,
        to_device: bool,
    ) -> Status {
        self.pool.context().copy_2d(
            host,
            host_pitch,
            device.pointer,
            device.row_stride,
            row_bytes,
            rows as usize,
            to_device,
        )?;
        self.count((row_bytes * rows as usize) as u64);
        Ok(())
    }

    fn transfer_image(
        &self,
        cuda: &ImageSurface,
        descriptor: &ImageDescriptor,
        host_view: &dyn MappedImageView,
        to_device: bool,
    ) -> Status {
        let planes = self.pool.planes_for(cuda.lease().descriptor())?;
        let width = descriptor.width as usize;
        if planes.chroma.pointer != 0 {
            // 半平面：亮度与色度各一次二维拷贝。色度一行是 W/2 对样本，字节数与亮度
            // 相同——但行数减半，不能拿亮度行数去套。
            let sample_bytes = match descriptor.sample {
                pano_contracts::SampleType::Unorm8 => 1,
                _ => 2,
            };
            let row_bytes = width * sample_bytes;
            let (luma, luma_pitch) = Self::host_plane(host_view, 0, descriptor.height, row_bytes)?;
            let (chroma, chroma_pitch) =
                Self::host_plane(host_view, 1, descriptor.height / 2, row_bytes)?;
            self.transfer_plane(
                &planes.luma,
                luma,
                luma_pitch,
                descriptor.height,
                row_bytes,
                to_device,
            )?;
            self.transfer_plane(
                &planes.chroma,
                chroma,
                chroma_pitch,
                descriptor.height / 2,
                row_bytes,
                to_device,
            )
        } else {
            let row_bytes = planes.luma.row_stride;
            let (data, pitch) = Self::host_plane(host_view, 0, descriptor.height, row_bytes)?;
            self.transfer_plane(
                &planes.luma,
                data,
                pitch,
                descriptor.height,
                row_bytes,
                to_device,
            )
        }
    }
}

impl ResourceAccess for CudaResourceAccess {
    fn map_read(&self, _surface: &ImageSurface) -> Result<Box<dyn MappedImageView>> {
        Err(nothing_is_mappable("图像"))
    }

    fn map_read_buffer(&self, _surface: &BufferSurface) -> Result<Box<dyn MappedBufferView>> {
        Err(nothing_is_mappable("缓冲"))
    }

    fn map_output(
        &self,
        _lease: &WritableLease,
        _descriptor: &ImageDescriptor,
    ) -> Result<Box<dyn MappedImageView>> {
        Err(nothing_is_mappable("图像"))
    }

    fn map_output_buffer(
        &self,
        _lease: &WritableLease,
        _descriptor: &BufferDescriptor,
    ) -> Result<Box<dyn MappedBufferView>> {
        Err(nothing_is_mappable("缓冲"))
    }

    fn copy_to_host(
        &self,
        source: &ImageSurface,
        descriptor: &ImageDescriptor,
        destination: WritableLease,
    ) -> Result<ResourceLease> {
        if !same_shape(source.descriptor(), descriptor) {
            return Err(incompatible("显式传输要求两端的图像描述一致"));
        }
        if source.domain() != CUDA_DOMAIN {
            return Err(incompatible("源不在 CUDA 域上"));
        }
        if destination.descriptor().domain != domains::HOST {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "copy_to_host 的目标必须位于 host 域",
            ));
        }
        if !source.lease().access().contains(Access::DEVICE_COPY_SOURCE) {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::Unsupported,
                "源资源不能作为复制源",
            ));
        }
        source.ready().wait()?;
        let target = self.host_access.map_output(&destination, descriptor)?;
        self.transfer_image(source, descriptor, target.as_ref(), false)?;
        // 同步拷贝已完成，"立即就绪"是真的。
        destination.publish(Completion::immediate())
    }

    fn upload_from_host(
        &self,
        source: &ImageSurface,
        destination: &WritableLease,
        descriptor: &ImageDescriptor,
    ) -> Status {
        if !same_shape(source.descriptor(), descriptor) {
            return Err(incompatible("显式传输要求两端的图像描述一致"));
        }
        if source.domain() != domains::HOST {
            return Err(incompatible("上传的源必须位于 host 域"));
        }
        if destination.descriptor().domain != CUDA_DOMAIN {
            return Err(incompatible("上传的目标必须在 CUDA 域"));
        }
        source.ready().wait()?;
        let view = self.host_access.map_read(source)?;
        // 传输按写租约的分配身份取设备平面；这里造一个临时的只读视图只是为了复用
        // transfer_image 的平面分发，不发布、不改变写权限。
        let cuda = ImageSurface::new(
            *descriptor,
            ResourceLease::new(
                destination.descriptor().clone(),
                destination
                    .owner()
                    .cloned()
                    .ok_or_else(|| incompatible("写租约没有拥有者"))?,
                Completion::immediate(),
            ),
        );
        self.transfer_image(&cuda, descriptor, view.as_ref(), true)?;
        Ok(())
    }

    fn upload_buffer_from_host(
        &self,
        source: &BufferSurface,
        destination: &WritableLease,
        descriptor: &BufferDescriptor,
    ) -> Status {
        if source.descriptor() != descriptor {
            return Err(incompatible("缓冲上传要求两端的描述一致"));
        }
        if source.domain() != domains::HOST || destination.descriptor().domain != CUDA_DOMAIN {
            return Err(incompatible("缓冲上传必须从 host 域到 CUDA 域"));
        }
        if descriptor.byte_size != destination.descriptor().size_in_bytes {
            return Err(incompatible("上传的字节数与租约记录的分配大小不一致"));
        }
        source.ready().wait()?;
        let bytes = self.host_pool.bytes_for(source.lease().descriptor())?;
        if (bytes.len as u64) < descriptor.byte_size {
            return Err(incompatible("主机缓冲比声明的字节数小"));
        }
        let planes = self.pool.planes_for(destination.descriptor())?;
        // SAFETY: bytes_for 已核对分配与代次；指针在源租约存活期间有效，长度已核对。
        let slice =
            unsafe { core::slice::from_raw_parts(bytes.data, descriptor.byte_size as usize) };
        self.pool.context().copy_h2d(planes.luma.pointer, slice)?;
        self.count(descriptor.byte_size);
        Ok(())
    }
}
