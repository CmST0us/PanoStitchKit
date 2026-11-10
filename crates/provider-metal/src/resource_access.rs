// SPDX-License-Identifier: LicenseRef-Proprietary

//! Metal 域的 `ResourceAccess`。
//!
//! 普通纹理不伪装成映射，必须通过显式 `copy_to_host` / `upload_from_host` 传输。显式启用
//! 的线性小图以 shared `MTLBuffer` 为真实 backing，映射直接返回同一份 contents 与对齐后的
//! 行跨度；读映射等待 completion 并保活租约。

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use pano_contracts::{
    Access, BufferDescriptor, BufferSurface, ChannelOrder, Completion, ImageDescriptor,
    ImageSurface, MappedBufferView, MappedImageView, MappedPlane, ResourceAccess, ResourceLease,
    SampleType, WritableLease, domains,
};
use pano_core::{Error, ErrorCode, Result, Status};

use crate::objc_runtime::{MtlOrigin, MtlRegion, MtlSize, platform_error, sel, send};
use crate::resource_pool::{LinearImage, METAL_DOMAIN, MetalResourcePool};

struct LinearImageView {
    descriptor: ImageDescriptor,
    backing: LinearImage,
    _owner: ResourceLease,
}

impl MappedImageView for LinearImageView {
    fn plane_count(&self) -> usize {
        1
    }

    fn plane(&self, index: usize) -> Result<MappedPlane> {
        if index != 0 {
            return Err(platform_error(
                ErrorCode::OutOfBounds,
                "Linear image has one plane",
            ));
        }
        Ok(MappedPlane {
            data: self.backing.data,
            row_stride: self.backing.row_stride,
            width: self.descriptor.width,
            height: self.descriptor.height,
        })
    }

    fn descriptor(&self) -> &ImageDescriptor {
        &self.descriptor
    }
}

struct BufferView {
    descriptor: BufferDescriptor,
    data: *mut u8,
}

impl MappedBufferView for BufferView {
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

// 纹理不可映射的统一答复。写成一个函数是为了让这条理由只有一处措辞：它会被问到四次
// （读、写、以及两个方向的误用），四处说法不一致会让人以为是四种不同的情况。
fn texture_is_not_mappable() -> Error {
    platform_error(
        ErrorCode::Unsupported,
        "Metal 纹理不可 host 映射：MTLTexture 没有 contents，读它只能 getBytes，那是一次拷贝。请用显式的 copyToHost",
    )
}

fn bytes_per_pixel_of(descriptor: &ImageDescriptor) -> usize {
    let channels: usize = match descriptor.channels {
        ChannelOrder::R => 1,
        ChannelOrder::Rg => 2,
        ChannelOrder::Rgb => 3,
        _ => 4,
    };
    let bits = if descriptor.bits_per_sample == 0 {
        8
    } else {
        usize::from(descriptor.bits_per_sample)
    };
    channels * (bits / 8)
}

// 一张面在 Metal 域上占几个平面。半平面两个，其余一个。
fn plane_count_of(descriptor: &ImageDescriptor) -> usize {
    if descriptor.channels == ChannelOrder::Yuv420SemiPlanar {
        2
    } else {
        1
    }
}

// 某个平面那张**纹理**的尺寸与行字节数。
//
// 注意与 `MappedPlane` 的宽度不是一回事：那边色度平面报的是**亮度宽**（一行是 W/2 个样本
// 对，报 W/2 会让按 `width × bytes_per_pixel` 算行长的调用方少算一半）。这里要的是纹理的
// 真实宽度，因为 `getBytes:fromRegion:` 按纹素算。
struct PlaneGeometry {
    width: u32,
    height: u32,
    row_bytes: usize,
}

fn plane_geometry_of(descriptor: &ImageDescriptor, plane: usize) -> PlaneGeometry {
    if descriptor.channels != ChannelOrder::Yuv420SemiPlanar {
        return PlaneGeometry {
            width: descriptor.width,
            height: descriptor.height,
            row_bytes: descriptor.width as usize * bytes_per_pixel_of(descriptor),
        };
    }
    let sample_bytes = if descriptor.sample == SampleType::Unorm16 {
        2
    } else {
        1
    };
    if plane == 0 {
        return PlaneGeometry {
            width: descriptor.width,
            height: descriptor.height,
            row_bytes: descriptor.width as usize * sample_bytes,
        };
    }
    // 色度：半宽半高，两个分量——一行的字节数与亮度相同。
    PlaneGeometry {
        width: descriptor.width / 2,
        height: descriptor.height / 2,
        row_bytes: descriptor.width as usize * sample_bytes,
    }
}

fn plane_region(geometry: &PlaneGeometry) -> MtlRegion {
    MtlRegion {
        origin: MtlOrigin { x: 0, y: 0, z: 0 },
        size: MtlSize {
            width: geometry.width as usize,
            height: geometry.height as usize,
            depth: 1,
        },
    }
}

/// Metal 域的映射与显式传输。
pub struct MetalResourceAccess {
    pool: Arc<MetalResourcePool>,
    host_access: Arc<dyn ResourceAccess>,
    transfers: AtomicUsize,
    bytes: AtomicU64,
}

impl core::fmt::Debug for MetalResourceAccess {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("MetalResourceAccess")
            .field("pool", &self.pool)
            .field("transfers", &self.transfers)
            .field("bytes", &self.bytes)
            .finish_non_exhaustive()
    }
}

impl MetalResourceAccess {
    /// `host_access` 用来解析 `copy_to_host` 的**目标**——目标在主机域，本对象解析不了
    /// 它。一次传输牵涉两个域，执行它的对象就得同时够得着两边。
    #[must_use]
    pub fn new(pool: Arc<MetalResourcePool>, host_access: Arc<dyn ResourceAccess>) -> Self {
        Self {
            pool,
            host_access,
            transfers: AtomicUsize::new(0),
            bytes: AtomicU64::new(0),
        }
    }

    /// 主机传输次数（两个方向合计）。
    #[must_use]
    pub fn host_transfer_count(&self) -> usize {
        self.transfers.load(Ordering::Relaxed)
    }

    /// 主机传输字节数（两个方向合计）。
    #[must_use]
    pub fn host_transfer_bytes(&self) -> u64 {
        self.bytes.load(Ordering::Relaxed)
    }

    fn count(&self, geometry: &PlaneGeometry) {
        self.transfers.fetch_add(1, Ordering::Relaxed);
        self.bytes.fetch_add(
            geometry.row_bytes as u64 * u64::from(geometry.height),
            Ordering::Relaxed,
        );
    }
}

impl ResourceAccess for MetalResourceAccess {
    fn map_read(&self, surface: &ImageSurface) -> Result<Box<dyn MappedImageView>> {
        if !surface.valid() || !surface.lease().access().contains(Access::HOST_MAPPABLE) {
            return Err(texture_is_not_mappable());
        }
        surface.ready().wait()?;
        let backing = self
            .pool
            .linear_image(surface.lease().descriptor(), surface.descriptor())?;
        Ok(Box::new(LinearImageView {
            descriptor: *surface.descriptor(),
            backing,
            _owner: surface.lease().clone(),
        }))
    }

    fn map_read_buffer(&self, surface: &BufferSurface) -> Result<Box<dyn MappedBufferView>> {
        if !surface.valid() {
            return Err(platform_error(ErrorCode::InvalidArgument, "缓冲面无效"));
        }
        if !surface.lease().access().contains(Access::HOST_MAPPABLE) {
            return Err(platform_error(
                ErrorCode::Unsupported,
                "该缓冲没有声明 hostMappable",
            ));
        }
        // 持有句柄不等于可以读：就绪性要单独确认。
        if !surface.ready().ready() {
            return Err(platform_error(
                ErrorCode::NotReady,
                "缓冲尚未就绪，现在映射读到的内容未定义",
            ));
        }
        let contents = self.pool.buffer_contents(surface.lease().descriptor())?;
        Ok(Box::new(BufferView {
            descriptor: *surface.descriptor(),
            data: contents,
        }))
    }

    fn map_output(
        &self,
        lease: &WritableLease,
        descriptor: &ImageDescriptor,
    ) -> Result<Box<dyn MappedImageView>> {
        if !lease.valid() || !lease.descriptor().access.contains(Access::HOST_MAPPABLE) {
            return Err(texture_is_not_mappable());
        }
        let backing = self.pool.linear_image(lease.descriptor(), descriptor)?;
        Ok(Box::new(LinearImageView {
            descriptor: *descriptor,
            backing,
            _owner: ResourceLease::default(),
        }))
    }

    fn map_output_buffer(
        &self,
        lease: &WritableLease,
        descriptor: &BufferDescriptor,
    ) -> Result<Box<dyn MappedBufferView>> {
        if !lease.valid() {
            return Err(platform_error(ErrorCode::InvalidArgument, "写租约无效"));
        }
        if !lease.descriptor().access.contains(Access::DEVICE_WRITE)
            || !lease.descriptor().access.contains(Access::HOST_MAPPABLE)
        {
            return Err(platform_error(
                ErrorCode::Unsupported,
                "该缓冲没有声明可写或不可映射",
            ));
        }
        if !descriptor.valid() {
            return Err(platform_error(ErrorCode::InvalidArgument, "缓冲描述非法"));
        }
        if descriptor.byte_size > lease.descriptor().size_in_bytes {
            return Err(platform_error(
                ErrorCode::IncompatibleSurface,
                "缓冲描述超出该分配的字节数",
            ));
        }
        let contents = self.pool.buffer_contents(lease.descriptor())?;
        Ok(Box::new(BufferView {
            descriptor: *descriptor,
            data: contents,
        }))
    }

    fn copy_to_host(
        &self,
        source: &ImageSurface,
        descriptor: &ImageDescriptor,
        destination: WritableLease,
    ) -> Result<ResourceLease> {
        let source_descriptor = source.descriptor();
        if source_descriptor.width != descriptor.width
            || source_descriptor.height != descriptor.height
            || source_descriptor.sample != descriptor.sample
            || source_descriptor.channels != descriptor.channels
        {
            return Err(platform_error(
                ErrorCode::IncompatibleSurface,
                "显式传输要求两端的图像描述一致",
            ));
        }
        if source.domain() != METAL_DOMAIN {
            return Err(platform_error(
                ErrorCode::IncompatibleSurface,
                "源不在 Metal 域上",
            ));
        }
        // 目标域的校验**必须在等待就绪之前**：参数本来就错的调用不该先去 GPU 栅栏上阻塞，
        // 然后才发现目标压根不对。
        if destination.descriptor().domain != domains::HOST {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "copyToHost 的目标必须位于 host 域",
            ));
        }
        if !source.lease().access().contains(Access::DEVICE_COPY_SOURCE) {
            return Err(platform_error(
                ErrorCode::Unsupported,
                "源资源不能作为复制源",
            ));
        }
        // 读之前先等就绪。GPU 还在写的时候 getBytes 读到的是半成品——而那不会报错，只会
        // 给出一帧坏画面。
        source.ready().wait()?;

        // 目标在主机域，本对象解析不了它——交给主机侧的 access。
        let target = self.host_access.map_output(&destination, descriptor)?;

        // **逐平面读回。** 半平面（P010）在这个域上是两张纹理；只读平面 0 会让色度整段是
        // 未初始化内存，而那不报错——成片上是一片洋红。
        let planes = plane_count_of(descriptor);
        if target.plane_count() < planes {
            return Err(
                platform_error(ErrorCode::IncompatibleSurface, "主机侧的目标平面数少于源")
                    .with("source", planes)
                    .with("destination", target.plane_count()),
            );
        }
        for index in 0..planes {
            let texture = self.pool.texture_for(source.lease().descriptor(), index)?;
            let plane = target.plane(index)?;
            let geometry = plane_geometry_of(descriptor, index);
            if geometry.row_bytes > plane.row_stride {
                return Err(platform_error(
                    ErrorCode::IncompatibleSurface,
                    "主机侧的行跨度装不下这个平面的一行",
                ));
            }
            // SAFETY: `texture` 是池持有的存活纹理；`plane.data` 是主机映射，按主机域的
            // 契约覆盖该平面的全部行，行跨度不小于一行的字节数。
            unsafe {
                send::<(), _>(
                    texture,
                    sel!("getBytes:bytesPerRow:fromRegion:mipmapLevel:"),
                    (
                        plane.data,
                        plane.row_stride,
                        plane_region(&geometry),
                        0_usize,
                    ),
                );
            };
            self.count(&geometry);
        }

        drop(target);
        destination.publish(Completion::immediate())
    }

    fn upload_from_host(
        &self,
        source: &ImageSurface,
        destination: &WritableLease,
        descriptor: &ImageDescriptor,
    ) -> Status {
        if source.domain() != domains::HOST {
            return Err(platform_error(
                ErrorCode::IncompatibleSurface,
                "上传的源必须在 host 域",
            ));
        }
        if destination.descriptor().domain != METAL_DOMAIN {
            return Err(platform_error(
                ErrorCode::IncompatibleSurface,
                "上传的目标必须在 Metal 域",
            ));
        }
        let source_descriptor = source.descriptor();
        if source_descriptor.width != descriptor.width
            || source_descriptor.height != descriptor.height
            || source_descriptor.sample != descriptor.sample
            || source_descriptor.channels != descriptor.channels
        {
            return Err(platform_error(
                ErrorCode::IncompatibleSurface,
                "上传要求两端的图像描述一致",
            ));
        }
        let view = self.host_access.map_read(source)?;

        // 与 `copy_to_host` 对称：半平面要逐平面上传。
        let planes = plane_count_of(descriptor);
        if view.plane_count() < planes {
            return Err(
                platform_error(ErrorCode::IncompatibleSurface, "主机侧的源平面数少于目标")
                    .with("destination", planes)
                    .with("source", view.plane_count()),
            );
        }
        for index in 0..planes {
            let plane = view.plane(index)?;
            let texture = self.pool.texture_for(destination.descriptor(), index)?;
            let geometry = plane_geometry_of(descriptor, index);
            if geometry.row_bytes > plane.row_stride {
                return Err(platform_error(
                    ErrorCode::IncompatibleSurface,
                    "主机侧的行跨度装不下这个平面的一行",
                ));
            }
            // SAFETY: `texture` 是池持有的 shared 纹理；`plane.data` 是主机映射，覆盖该平面
            // 的全部行。
            unsafe {
                send::<(), _>(
                    texture,
                    sel!("replaceRegion:mipmapLevel:withBytes:bytesPerRow:"),
                    (
                        plane_region(&geometry),
                        0_usize,
                        plane.data.cast_const(),
                        plane.row_stride,
                    ),
                );
            };
            self.count(&geometry);
        }
        Ok(())
    }

    fn upload_buffer_from_host(
        &self,
        source: &BufferSurface,
        destination: &WritableLease,
        descriptor: &BufferDescriptor,
    ) -> Status {
        if source.domain() != domains::HOST {
            return Err(platform_error(
                ErrorCode::IncompatibleSurface,
                "上传的源必须在 host 域",
            ));
        }
        if destination.descriptor().domain != METAL_DOMAIN {
            return Err(platform_error(
                ErrorCode::IncompatibleSurface,
                "上传的目标必须在 Metal 域",
            ));
        }
        if source.descriptor().byte_size != descriptor.byte_size
            || source.descriptor().element_stride != descriptor.element_stride
        {
            return Err(platform_error(
                ErrorCode::IncompatibleSurface,
                "上传要求两端的缓冲描述一致",
            ));
        }
        // **Metal 的缓冲可主机映射**（纹理不可），所以这一条不需要 blit：直接映射目标再拷。
        let readable = self.host_access.map_read_buffer(source)?;
        let writable = self.map_output_buffer(destination, descriptor)?;
        let length = usize::try_from(descriptor.byte_size)
            .map_err(|_| platform_error(ErrorCode::OutOfBounds, "缓冲字节数超出地址空间"))?;
        // SAFETY: 两个映射都至少有 `byte_size` 字节（源与描述一致，目标已核对不超出分配）；
        // 它们属于不同的资源域，不重叠。
        unsafe { core::ptr::copy_nonoverlapping(readable.data(), writable.data(), length) };
        self.transfers.fetch_add(1, Ordering::Relaxed);
        self.bytes
            .fetch_add(descriptor.byte_size, Ordering::Relaxed);
        Ok(())
    }
}
