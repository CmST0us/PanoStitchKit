// SPDX-License-Identifier: LicenseRef-Proprietary

//! GLES 域的 `ResourceAccess`。
//!
//! 四个资源映射入口均拒绝。GL 对象受当前上下文约束，资源访问走显式传输。这是三个域里
//! 唯一一个连缓冲都不可映射的：
//!
//! host 两者皆可 / Metal 只有缓冲可 / GLES 两者皆不可
//!
//! 所有操作都要求上下文 current，池与这个对象都不自己 make-current。

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use pano_contracts::{
    Access, BufferDescriptor, BufferSurface, ChannelOrder, ImageDescriptor, ImageSurface,
    MappedBufferView, MappedImageView, ResourceAccess, ResourceLease, SampleType, WritableLease,
    domains,
};
use pano_core::{Error, ErrorCode, Result, Status, domain};

use crate::gl_types::{
    GL_ARRAY_BUFFER, GL_COLOR_ATTACHMENT0, GL_FLOAT, GL_FRAMEBUFFER, GL_FRAMEBUFFER_COMPLETE,
    GL_HALF_FLOAT, GL_NO_ERROR, GL_PACK_ALIGNMENT, GL_RED, GL_RG, GL_RGBA, GL_STATIC_DRAW,
    GL_TEXTURE_2D, GL_UNPACK_ALIGNMENT, GL_UNSIGNED_BYTE, GlEnum, GlSizei,
};
use crate::resource_pool::{GLES_DOMAIN, GlesResourcePool};

/// 这条理由会被问到四次。写成一个函数，四处说法才一致。
fn nothing_is_mappable(what: &str) -> Error {
    Error::new(
        domain::PLATFORM,
        ErrorCode::Unsupported,
        format!("GLES 域的{what}不可 host 映射：GL 对象是句柄不是地址，读写必须走显式传输"),
    )
}

fn incompatible(message: &str) -> Error {
    Error::new(domain::PLATFORM, ErrorCode::IncompatibleSurface, message)
}

#[derive(Clone, Copy, Debug)]
struct TransferFormat {
    format: GlEnum,
    ty: GlEnum,
    bytes_per_pixel: usize,
}

fn transfer_format_of(descriptor: &ImageDescriptor) -> Result<TransferFormat> {
    let format = |format: GlEnum, ty: GlEnum, bytes_per_pixel: usize| -> Result<TransferFormat> {
        Ok(TransferFormat {
            format,
            ty,
            bytes_per_pixel,
        })
    };
    match (descriptor.sample, descriptor.channels) {
        (SampleType::Unorm8, ChannelOrder::R) => format(GL_RED, GL_UNSIGNED_BYTE, 1),
        // GL ES 的 glReadPixels 只保证 GL_RGBA。BGRA 的面在这里按 RGBA 搬运，再在主机边界
        // 上交换 R 与 B，见 `swap_red_blue`。
        (SampleType::Unorm8, ChannelOrder::Rgba | ChannelOrder::Bgra) => {
            format(GL_RGBA, GL_UNSIGNED_BYTE, 4)
        }
        (SampleType::Float16, ChannelOrder::Rgba) => format(GL_RGBA, GL_HALF_FLOAT, 8),
        // CPST 的补偿表。两通道与四通道是**两条**，理由同资源池里的内部格式表。
        (SampleType::Float32, ChannelOrder::Rgba) => format(GL_RGBA, GL_FLOAT, 16),
        (SampleType::Float32, ChannelOrder::Rg) => format(GL_RG, GL_FLOAT, 8),
        _ => Err(Error::new(
            domain::PLATFORM,
            ErrorCode::Unsupported,
            "GLES 传输不支持这种格式",
        )
        .with("descriptor", descriptor)),
    }
}

/// BGRA 的面在 GLES 域里**以逻辑 RGBA 存储**。
///
/// 资源池把 BGRA8 映到 `GL_RGBA8`，片元着色器写的是逻辑 RGB，而 `transfer` 里的
/// `upload_bgra8` / `read_back_bgra8` 正是在主机边界上做这次交换。缺了它，主机侧按 BGRA
/// 排的字节被原样塞进逻辑 RGBA 的通道里，R 与 B 互换——**不报错**，只是颜色不对。
fn swap_red_blue(row: &mut [u8]) {
    for pixel in row.chunks_exact_mut(4) {
        pixel.swap(0, 2);
    }
}

fn needs_red_blue_swap(descriptor: &ImageDescriptor) -> bool {
    descriptor.channels == ChannelOrder::Bgra && descriptor.sample == SampleType::Unorm8
}

fn same_shape(a: &ImageDescriptor, b: &ImageDescriptor) -> bool {
    a.width == b.width && a.height == b.height && a.sample == b.sample && a.channels == b.channels
}

/// GLES 域的显式传输。见模块文档。
pub struct GlesResourceAccess {
    pool: Arc<GlesResourcePool>,
    // 用来解析传输的**另一端**——它在主机域，本对象解析不了。
    host_access: Arc<dyn ResourceAccess>,
    transfers: AtomicUsize,
    bytes: AtomicU64,
}

impl core::fmt::Debug for GlesResourceAccess {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("GlesResourceAccess")
            .field("transfers", &self.host_transfer_count())
            .field("bytes", &self.host_transfer_bytes())
            .finish_non_exhaustive()
    }
}

impl GlesResourceAccess {
    /// 以本域的池与主机域的访问对象构造。
    #[must_use]
    pub fn new(pool: Arc<GlesResourcePool>, host_access: Arc<dyn ResourceAccess>) -> Self {
        Self {
            pool,
            host_access,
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

    /// 缓冲的上行。`glBufferData` 会重新分配存储，所以字节数必须与租约一致：传一个更小
    /// 的会让租约记的大小与实际不符，之后的越界检查随之失效。
    ///
    /// # Errors
    ///
    /// 目标不在 GLES 域或字节数不符返回 [`ErrorCode::IncompatibleSurface`]；找不到缓冲或
    /// GL 报错时返回对应错误。
    pub fn upload_buffer(&self, destination: &WritableLease, bytes: &[u8]) -> Status {
        if destination.descriptor().domain != GLES_DOMAIN {
            return Err(incompatible("上传的目标必须在 GLES 域"));
        }
        if bytes.len() as u64 != destination.descriptor().size_in_bytes {
            return Err(incompatible("上传的字节数与租约记录的分配大小不一致"));
        }
        let buffer = self.pool.buffer_for(destination.descriptor())?;
        let api = self.pool.api();
        api.bind_buffer(GL_ARRAY_BUFFER, buffer);
        api.buffer_data(GL_ARRAY_BUFFER, bytes, GL_STATIC_DRAW);
        api.bind_buffer(GL_ARRAY_BUFFER, 0);
        let error = api.get_error();
        if error != GL_NO_ERROR {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InternalError,
                "上传缓冲时 GL 报错",
            )
            .with("gl_error", error));
        }
        self.count(bytes.len() as u64);
        Ok(())
    }
}

/// 映射平面覆盖 `height` 行、每行至少 `row_bytes` 字节时，返回它作为可写切片的长度。
fn plane_extent(
    row_stride: usize,
    plane_height: u32,
    height: u32,
    row_bytes: usize,
) -> Option<usize> {
    if plane_height < height || row_stride < row_bytes || height == 0 {
        return None;
    }
    row_stride
        .checked_mul(height as usize - 1)?
        .checked_add(row_bytes)
}

impl ResourceAccess for GlesResourceAccess {
    fn map_read(&self, _surface: &ImageSurface) -> Result<Box<dyn MappedImageView>> {
        Err(nothing_is_mappable("纹理"))
    }

    fn map_read_buffer(&self, _surface: &BufferSurface) -> Result<Box<dyn MappedBufferView>> {
        Err(nothing_is_mappable("缓冲"))
    }

    fn map_output(
        &self,
        _lease: &WritableLease,
        _descriptor: &ImageDescriptor,
    ) -> Result<Box<dyn MappedImageView>> {
        Err(nothing_is_mappable("纹理"))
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
        if source.domain() != GLES_DOMAIN {
            return Err(incompatible("源不在 GLES 域上"));
        }
        // 参数校验在等待就绪**之前**：参数本来就错的调用不该先去 GPU 栅栏上阻塞。
        if destination.descriptor().domain != domains::HOST {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "copyToHost 的目标必须位于 host 域",
            ));
        }
        if !source.lease().access().contains(Access::DEVICE_COPY_SOURCE) {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::Unsupported,
                "源资源不能作为复制源",
            ));
        }
        let format = transfer_format_of(descriptor)?;
        source.ready().wait()?;

        let texture = self.pool.texture_for(source.lease().descriptor())?;
        let target = self.host_access.map_output(&destination, descriptor)?;
        let plane = target.plane(0)?;

        let api = self.pool.api();
        let framebuffer = self.pool.readback_framebuffer()?;
        api.bind_framebuffer(GL_FRAMEBUFFER, framebuffer);
        api.framebuffer_texture_2d(
            GL_FRAMEBUFFER,
            GL_COLOR_ATTACHMENT0,
            GL_TEXTURE_2D,
            texture,
            0,
        );
        let status = api.check_framebuffer_status(GL_FRAMEBUFFER);
        if status != GL_FRAMEBUFFER_COMPLETE {
            api.bind_framebuffer(GL_FRAMEBUFFER, 0);
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::Unsupported,
                "这张纹理不能作为回读的 framebuffer 附件",
            )
            .with("status", status));
        }

        let width = descriptor.width as usize;
        let height = descriptor.height as usize;
        let row_bytes = width * format.bytes_per_pixel;
        let Some(extent) =
            plane_extent(plane.row_stride, plane.height, descriptor.height, row_bytes)
        else {
            api.bind_framebuffer(GL_FRAMEBUFFER, 0);
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::OutOfBounds,
                "主机目标的映射平面容纳不下整幅回读",
            ));
        };
        // SAFETY: 映射视图在 `target` 存活期间有效，平面至少有 `extent` 字节（上面按行跨度
        // 与高度核对过）；这段时间内没有别的引用指向它。
        let mapped = unsafe { core::slice::from_raw_parts_mut(plane.data, extent) };

        // **一次读整幅，不逐行读。** 逐行 glReadPixels 在宽面（7680×768）上实测会从
        // x≈2059 起出现像素重复，而同一张纹理一次读整幅就逐字节正确。padding 由一次紧密
        // 读 + 逐行分发处理；跨度本来就紧密时直接读进目标。
        //
        // 打包对齐显式置 1：GL 写出的每一行就是 `row_bytes`，与下面的分发一致。
        api.pixel_store_i(GL_PACK_ALIGNMENT, 1);
        let swap = needs_red_blue_swap(descriptor);
        let tight = plane.row_stride == row_bytes;
        let mut scratch = Vec::new();
        let read_into = if tight {
            mapped.as_mut_ptr()
        } else {
            scratch.resize(row_bytes * height, 0_u8);
            scratch.as_mut_ptr()
        };
        // SAFETY: 打包对齐为 1，GL 写出 height 行 × row_bytes 字节；紧密时 `mapped` 正好
        // 这么大，否则 `scratch` 这么大。
        unsafe {
            api.read_pixels(
                0,
                0,
                descriptor.width as GlSizei,
                descriptor.height as GlSizei,
                format.format,
                format.ty,
                read_into.cast(),
            );
        };
        for row in 0..height {
            let start = row * plane.row_stride;
            let Some(line) = mapped.get_mut(start..start + row_bytes) else {
                break;
            };
            if !tight {
                if let Some(source) = scratch.get(row * row_bytes..(row + 1) * row_bytes) {
                    line.copy_from_slice(source);
                }
            }
            // 回读出来的是逻辑 RGBA；BGRA 的面要在主机边界上换回去。
            if swap {
                swap_red_blue(line);
            }
        }
        api.bind_framebuffer(GL_FRAMEBUFFER, 0);
        let error = api.get_error();
        if error != GL_NO_ERROR {
            return Err(
                Error::new(domain::PLATFORM, ErrorCode::InternalError, "回读时 GL 报错")
                    .with("gl_error", error),
            );
        }

        self.count((row_bytes as u64).wrapping_mul(u64::from(descriptor.height)));
        drop(target);
        destination.publish(pano_contracts::Completion::default())
    }

    fn upload_from_host(
        &self,
        source: &ImageSurface,
        destination: &WritableLease,
        descriptor: &ImageDescriptor,
    ) -> Status {
        if source.domain() != domains::HOST {
            return Err(incompatible("上传的源必须在 host 域"));
        }
        if destination.descriptor().domain != GLES_DOMAIN {
            return Err(incompatible("上传的目标必须在 GLES 域"));
        }
        if !same_shape(source.descriptor(), descriptor) {
            return Err(incompatible("上传要求两端的图像描述一致"));
        }
        let format = transfer_format_of(descriptor)?;

        let view = self.host_access.map_read(source)?;
        let plane = view.plane(0)?;
        let texture = self.pool.texture_for(destination.descriptor())?;

        let width = descriptor.width as usize;
        let height = descriptor.height as usize;
        let tight_row = width * format.bytes_per_pixel;
        let Some(extent) =
            plane_extent(plane.row_stride, plane.height, descriptor.height, tight_row)
        else {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::OutOfBounds,
                "主机源的映射平面容纳不下整幅上传",
            ));
        };
        // SAFETY: 映射视图在 `view` 存活期间有效，平面至少有 `extent` 字节；只读访问。
        let mapped = unsafe { core::slice::from_raw_parts(plane.data.cast_const(), extent) };

        let api = self.pool.api();
        api.bind_texture(GL_TEXTURE_2D, texture);
        // BGRA 的面要在这里交换 R 与 B：GLES 域里存的是逻辑 RGBA。
        let swap = needs_red_blue_swap(descriptor);

        // **一次传整幅，不逐行传。** 逐行 glTexSubImage2D 在 7680×768 上实测会出现像素
        // 重复，而同一份字节整幅一次传就逐字节正确。padding 由一次紧密拷贝处理；跨度本来
        // 就紧密且不需要换 R/B 时直接从映射视图传。
        let tight = plane.row_stride == tight_row;
        let mut scratch = Vec::new();
        let pixels = if swap || !tight {
            scratch.resize(tight_row * height, 0_u8);
            for (row, target) in scratch.chunks_exact_mut(tight_row).enumerate() {
                let start = row * plane.row_stride;
                if let Some(line) = mapped.get(start..start + tight_row) {
                    target.copy_from_slice(line);
                }
                if swap {
                    swap_red_blue(target);
                }
            }
            scratch.as_ptr()
        } else {
            mapped.as_ptr()
        };
        // 解包对齐显式置 1：GL 读取的每一行就是 `tight_row`。
        api.pixel_store_i(GL_UNPACK_ALIGNMENT, 1);
        // SAFETY: 解包对齐为 1、行长为默认，GL 读取 height 行 × tight_row 字节；`pixels`
        // 指向的 `scratch` 或紧密的映射平面正好这么大。
        unsafe {
            api.tex_sub_image_2d(
                GL_TEXTURE_2D,
                0,
                0,
                0,
                descriptor.width as GlSizei,
                descriptor.height as GlSizei,
                format.format,
                format.ty,
                pixels.cast(),
            );
        };
        api.bind_texture(GL_TEXTURE_2D, 0);
        let error = api.get_error();
        if error != GL_NO_ERROR {
            return Err(
                Error::new(domain::PLATFORM, ErrorCode::InternalError, "上传时 GL 报错")
                    .with("gl_error", error),
            );
        }
        self.count((tight_row as u64).wrapping_mul(u64::from(descriptor.height)));
        Ok(())
    }

    fn upload_buffer_from_host(
        &self,
        source: &BufferSurface,
        destination: &WritableLease,
        descriptor: &BufferDescriptor,
    ) -> Status {
        if source.domain() != domains::HOST {
            return Err(incompatible("上传的源必须在 host 域"));
        }
        if source.descriptor().byte_size != descriptor.byte_size
            || source.descriptor().element_stride != descriptor.element_stride
        {
            return Err(incompatible("上传要求两端的缓冲描述一致"));
        }
        // **GLES 的缓冲不可主机映射**，所以目标那一侧只能走 `glBufferData`；主机那一侧
        // 照常映射。`upload_buffer` 就是那条路，这里只是它的协议口。
        let readable = self.host_access.map_read_buffer(source)?;
        if readable.byte_size() < descriptor.byte_size || readable.data().is_null() {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::OutOfBounds,
                "主机源的映射范围小于缓冲描述",
            ));
        }
        let length = usize::try_from(descriptor.byte_size).map_err(|_| {
            Error::new(
                domain::PLATFORM,
                ErrorCode::OutOfBounds,
                "缓冲大小超出地址空间",
            )
        })?;
        // SAFETY: 映射视图在 `readable` 存活期间有效，至少有 `byte_size` 字节（上面核对
        // 过）；只读访问。
        let bytes = unsafe { core::slice::from_raw_parts(readable.data().cast_const(), length) };
        self.upload_buffer(destination, bytes)
    }
}
