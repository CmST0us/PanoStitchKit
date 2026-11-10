// SPDX-License-Identifier: LicenseRef-Proprietary

//! 把主机字节搬进某台设备的域，以及在域之间搬运已发布的面。**一份，中立的。**
//!
//! ## 它为什么必须存在
//!
//! 在这之前这件事没有中立的做法：每个需要"把一张表送上 GPU"的地方都自己写一遍，而
//! 每一份都要自己记得：
//!
//! - 先在主机域分配、映射、逐行写、`publish()`，才有一张能当源的面；
//! - 目标域的分配要请求它**真的授予**的权限（Metal 纹理给不了 `HOST_MAPPABLE`，GLES
//!   缓冲也给不了）；
//! - 图像与缓冲的可映射性是**两件事**，不能合成一个布尔。
//!
//! 任意一份记错一条，都不会报错——只会让某一张表是旧内容或者全零。
//!
//! ## 它不做的事
//!
//! 不选择机制：具体走 `replaceRegion:`、`glTexSubImage2D` 还是映射后逐行拷，由目标域
//! 的 `upload_from_host` 自己决定。

use std::sync::Arc;

use pano_contracts::{
    Access, BufferDescriptor, BufferSurface, Completion, DeviceResourceServices, ImageDescriptor,
    ImageSurface, MappedPlane, NativeLayoutToken, ResourceAccess, ResourceDomainId,
    bytes_per_pixel, domains,
};
use pano_core::{Error, ErrorCode, Result, Status, domain};

use crate::device::BackendDeviceId;
use crate::device_services::DeviceServicesSet;

/// 主机中转面要能映射（写进去）、能当复制源（交给目标域）。**不要多请求**：多请求一位
/// 就可能被某个域如实拒绝，而那一位根本用不上。
const STAGE_ACCESS: Access =
    Access::from_bits(Access::HOST_MAPPABLE.bits() | Access::DEVICE_COPY_SOURCE.bits());

/// 目标面要设备可读写、能当复制目标。**不请求 `HOST_MAPPABLE`**：Metal 的纹理与 GLES
/// 的缓冲都给不了它，而上传并不需要它——机制由目标域自己选。
const TARGET_ACCESS: Access = Access::from_bits(
    Access::DEVICE_READ.bits() | Access::DEVICE_WRITE.bits() | Access::DEVICE_COPY_TARGET.bits(),
);

fn size_error(what: &str) -> Error {
    Error::new(domain::PLATFORM, ErrorCode::InvalidArgument, what)
}

fn mapping_error(what: &str) -> Error {
    Error::new(domain::PLATFORM, ErrorCode::InternalError, what)
}

/// 一张交错格式图像按行跨度的字节数。
fn moved_image_bytes(descriptor: &ImageDescriptor) -> u64 {
    u64::from(descriptor.height)
        .saturating_mul(bytes_per_pixel(descriptor.sample, descriptor.channels) as u64)
        .saturating_mul(u64::from(descriptor.width))
}

/// 把 `rows` 行、每行 `row_bytes` 字节从 `source`（行跨度 `stride`）写进映射平面。
fn copy_rows(
    plane: &MappedPlane,
    source: &[u8],
    stride: usize,
    row_bytes: usize,
    rows: u32,
) -> Status {
    // 映射是 adapter 给的，这里在写之前核对它确实容得下这些行。
    if plane.data.is_null() || plane.row_stride < row_bytes || plane.height < rows {
        return Err(mapping_error("映射平面容不下要写入的行"));
    }
    for row in 0..rows as usize {
        let offset = row * stride;
        let Some(line) = source.get(offset..offset + row_bytes) else {
            return Err(size_error("上传的源字节不够一整张图"));
        };
        let target = plane.data.wrapping_add(row * plane.row_stride);
        // SAFETY: 平面在映射视图存活期间有效，且上面已核对 `row < plane.height`、
        // `row_bytes <= plane.row_stride`，所以目标区间落在映射内；源是独立的切片，
        // 与映射不重叠。
        unsafe { core::ptr::copy_nonoverlapping(line.as_ptr(), target, row_bytes) };
    }
    Ok(())
}

/// 把 `bytes` 写进缓冲映射。
fn copy_into_buffer(data: *mut u8, capacity: u64, bytes: &[u8]) -> Status {
    if data.is_null() || capacity < bytes.len() as u64 {
        return Err(mapping_error("缓冲映射容不下要写入的字节"));
    }
    // SAFETY: 映射在视图存活期间有效，上面已核对容量不小于写入长度；源是独立切片。
    unsafe { core::ptr::copy_nonoverlapping(bytes.as_ptr(), data, bytes.len()) };
    Ok(())
}

/// 把主机字节送进一台设备的域。
#[derive(Clone)]
pub struct DomainUploader {
    host_services: Arc<dyn DeviceResourceServices>,
    host_access: Arc<dyn ResourceAccess>,
    target_services: Arc<dyn DeviceResourceServices>,
    target_access: Arc<dyn ResourceAccess>,
    target: BackendDeviceId,
}

impl DomainUploader {
    /// 两台设备都必须登记了 access。缺任何一边都是**可解释的失败**，因为回退到另一台
    /// 设备的 access 会把字节写进别的域，而那不报错。
    ///
    /// # Errors
    ///
    /// 任一设备未登记服务或映射口时返回 [`ErrorCode::Unsupported`]。
    pub fn create(
        services: &DeviceServicesSet,
        host_device: BackendDeviceId,
        target_device: BackendDeviceId,
    ) -> Result<Self> {
        let host_services = Arc::clone(services.for_device(host_device)?);
        let host_access = Arc::clone(services.access_for(host_device)?);
        let target_services = Arc::clone(services.for_device(target_device)?);
        let target_access = Arc::clone(services.access_for(target_device)?);
        Ok(Self {
            host_services,
            host_access,
            target_services,
            target_access,
            target: target_device,
        })
    }

    /// 上传一张图。`source_row_stride` 是**调用方那块内存**的行跨度，可以带 padding；
    /// 紧密排列时传 0 表示按 `width × bytes_per_pixel` 算。
    ///
    /// 返回的是已发布的只读面。
    ///
    /// # Errors
    ///
    /// 平面格式返回 [`ErrorCode::Unsupported`]；行跨度或字节数不足返回
    /// [`ErrorCode::InvalidArgument`]；分配、映射或上传失败时透传。
    pub fn image(
        &self,
        descriptor: &ImageDescriptor,
        bytes: &[u8],
        source_row_stride: usize,
    ) -> Result<ImageSurface> {
        let staged = self.stage_image(descriptor, bytes, source_row_stride)?;
        let lease = self
            .target_services
            .allocator()
            .allocate_image(descriptor, TARGET_ACCESS)?;
        self.target_access
            .upload_from_host(&staged, &lease, descriptor)?;
        let published = lease.publish(Completion::immediate())?;
        Ok(ImageSurface::new(*descriptor, published))
    }

    /// 上传一块缓冲。字节数必须与描述一致——传一块更小的会让租约记的大小与实际不符，
    /// 之后的越界检查随之失效。
    ///
    /// # Errors
    ///
    /// 字节数不符返回 [`ErrorCode::InvalidArgument`]；分配、映射或上传失败时透传。
    pub fn buffer(&self, descriptor: &BufferDescriptor, bytes: &[u8]) -> Result<BufferSurface> {
        let staged = self.stage_buffer(descriptor, bytes)?;
        let lease = self.target_services.allocator().allocate(
            descriptor.byte_size,
            TARGET_ACCESS,
            NativeLayoutToken::default(),
        )?;
        self.target_access
            .upload_buffer_from_host(&staged, &lease, descriptor)?;
        let published = lease.publish(Completion::immediate())?;
        Ok(BufferSurface::new(*descriptor, published))
    }

    /// 目标设备。诊断用。
    #[must_use]
    pub fn target_device(&self) -> BackendDeviceId {
        self.target
    }

    /// 主机那一侧的中转面。上传源必须在 host 域，所以这一步不能省。
    fn stage_image(
        &self,
        descriptor: &ImageDescriptor,
        bytes: &[u8],
        source_row_stride: usize,
    ) -> Result<ImageSurface> {
        let per_pixel = bytes_per_pixel(descriptor.sample, descriptor.channels);
        if per_pixel == 0 {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::Unsupported,
                "只能上传交错排列的格式",
            ));
        }
        let row_bytes = descriptor.width as usize * per_pixel;
        let stride = if source_row_stride == 0 {
            row_bytes
        } else {
            source_row_stride
        };
        if stride < row_bytes {
            return Err(size_error("源的行跨度小于一行像素")
                .with("stride", stride)
                .with("rowBytes", row_bytes));
        }
        // **最后一行不要求带 padding。** 要求 stride × height 会把一块刚好装得下像素的
        // 紧密缓冲判成太小，而那正是最常见的情形。
        let needed = if descriptor.height == 0 {
            Some(0)
        } else {
            stride
                .checked_mul(descriptor.height as usize - 1)
                .and_then(|value| value.checked_add(row_bytes))
        };
        if needed.is_none_or(|needed| bytes.len() < needed) {
            return Err(size_error("上传的源字节不够一整张图")
                .with(
                    "expected",
                    needed.map_or_else(|| "overflow".to_owned(), |value| value.to_string()),
                )
                .with("actual", bytes.len()));
        }

        let lease = self
            .host_services
            .allocator()
            .allocate_image(descriptor, STAGE_ACCESS)?;
        {
            let view = self.host_access.map_output(&lease, descriptor)?;
            let plane = view.plane(0)?;
            // 逐行：两端的行跨度都可能带 padding，一次整块拷会把 padding 当像素搬。
            copy_rows(&plane, bytes, stride, row_bytes, descriptor.height)?;
        }
        let published = lease.publish(Completion::immediate())?;
        Ok(ImageSurface::new(*descriptor, published))
    }

    fn stage_buffer(&self, descriptor: &BufferDescriptor, bytes: &[u8]) -> Result<BufferSurface> {
        if bytes.len() as u64 != descriptor.byte_size {
            return Err(size_error("上传的缓冲字节数与描述不符")
                .with("expected", descriptor.byte_size)
                .with("actual", bytes.len()));
        }
        let lease = self.host_services.allocator().allocate(
            descriptor.byte_size,
            STAGE_ACCESS,
            NativeLayoutToken::default(),
        )?;
        {
            let view = self.host_access.map_output_buffer(&lease, descriptor)?;
            copy_into_buffer(view.data(), view.byte_size(), bytes)?;
        }
        let published = lease.publish(Completion::immediate())?;
        Ok(BufferSurface::new(*descriptor, published))
    }
}

/// 把一张**已发布**的面搬进另一台设备的域。
///
/// 计划编译会算出"这条边要经主机"并计入预算，执行器据此真的搬。三条路径，代价不同：
///
/// - 同域：原样返回，不复制。
/// - host → 设备：一次上传（`upload_from_host`）。
/// - 设备 → host：一次回读（`copy_to_host`）。
/// - 设备 → 设备：两步，经主机。**没有原生共享那条**：谁能与谁原生共享由
///   `ResourceInterop` 回答，而那是编译期的判断，不该在这里第二次做。
///
/// 搬了多少字节记在 [`DomainTransfer::moved_bytes`] 里：跨域的代价是这条链最大的单项
/// 开销。
#[derive(Clone, Debug)]
pub struct DomainTransfer {
    services: DeviceServicesSet,
    host_device: BackendDeviceId,
    domains: Vec<(ResourceDomainId, BackendDeviceId)>,
    moved_bytes: u64,
}

impl DomainTransfer {
    /// 以服务集合的快照构造。主机那一侧现在就核对：它是每条跨域路径的中转站。
    ///
    /// # Errors
    ///
    /// 主机设备未登记服务或映射口时返回 [`ErrorCode::Unsupported`]。
    pub fn create(services: &DeviceServicesSet, host_device: BackendDeviceId) -> Result<Self> {
        services.for_device(host_device)?;
        services.access_for(host_device)?;
        Ok(Self {
            services: services.clone(),
            host_device,
            domains: Vec::new(),
            moved_bytes: 0,
        })
    }

    /// 登记"这个域由这台设备服务"。
    ///
    /// **面只带域，不带设备号**，而回读要用源那台设备的映射口。这张表的唯一正确来源
    /// 是**计划**：里面每个 stage 都带着 (device, domain) 一对，执行器逐条填进来。
    ///
    /// # Errors
    ///
    /// 任一无效，或同一个域登记了两台不同设备时返回 [`ErrorCode::InvalidArgument`]。
    pub fn map_domain(&mut self, domain: ResourceDomainId, device: BackendDeviceId) -> Status {
        if !domain.valid() || !device.valid() {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "登记域与设备的对应关系时两者都必须有效",
            ));
        }
        if let Some((_, existing)) = self.domains.iter().find(|(known, _)| *known == domain) {
            if *existing == device {
                return Ok(());
            }
            // 同一个域对上两台设备说明计划本身矛盾。取其中一个会让回读落到另一台设备上。
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "同一个域登记了两台不同的设备",
            )
            .with("domain", domain.name())
            .with("first", existing.value())
            .with("second", device.value()));
        }
        self.domains.push((domain, device));
        Ok(())
    }

    /// 把图像搬到目标设备的目标域。
    ///
    /// # Errors
    ///
    /// 源无效返回 [`ErrorCode::InvalidArgument`]；搬完的面不在目标域返回
    /// [`ErrorCode::IncompatibleSurface`]；其余失败透传。
    pub fn image(
        &mut self,
        source: &ImageSurface,
        target_device: BackendDeviceId,
        target_domain: ResourceDomainId,
    ) -> Result<ImageSurface> {
        if !source.valid() {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "要搬的面无效",
            ));
        }
        // 同域原样返回。**这一条要在最前面**：否则每一步都会付一次全尺寸的拷贝。
        if source.domain() == target_domain {
            return Ok(source.clone());
        }
        if target_domain == domains::HOST {
            return self.download_to_host(source);
        }
        // 源不在主机域：先回读，再上传。
        let staged = if source.domain() == domains::HOST {
            source.clone()
        } else {
            self.download_to_host(source)?
        };
        let target_services = Arc::clone(self.services.for_device(target_device)?);
        let target_access = Arc::clone(self.services.access_for(target_device)?);
        // (设备, 域) 这一对来自计划，不在这里第二次判断。
        let descriptor = *staged.descriptor();
        let lease = target_services
            .allocator()
            .allocate_image(&descriptor, TARGET_ACCESS)?;
        target_access.upload_from_host(&staged, &lease, &descriptor)?;
        let published = lease.publish(Completion::immediate())?;
        // **后置条件**：搬完之后面自己带的域必须就是要的那个。
        if published.domain() != target_domain {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::IncompatibleSurface,
                "搬过去的面不在要求的域上：设备与域的对应关系填错了",
            )
            .with("device", target_device.value())
            .with("wanted", target_domain.name())
            .with("actual", published.domain().name()));
        }
        self.moved_bytes = self
            .moved_bytes
            .saturating_add(moved_image_bytes(&descriptor));
        Ok(ImageSurface::new(descriptor, published))
    }

    /// 把缓冲搬到目标设备的目标域。
    ///
    /// # Errors
    ///
    /// 源无效返回 [`ErrorCode::InvalidArgument`]；两个设备域之间返回
    /// [`ErrorCode::Unsupported`]；其余失败透传。
    pub fn buffer(
        &mut self,
        source: &BufferSurface,
        target_device: BackendDeviceId,
        target_domain: ResourceDomainId,
    ) -> Result<BufferSurface> {
        if !source.valid() {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "要搬的缓冲无效",
            ));
        }
        if source.domain() == target_domain {
            return Ok(source.clone());
        }
        let descriptor = *source.descriptor();

        // 设备 → 主机：映射源缓冲再拷进一块主机缓冲。**这条路不是每个域都有**——映射
        // 失败时如实报出来，而不是悄悄给一块零。
        if target_domain == domains::HOST {
            let access = Arc::clone(self.access_for_domain(source.domain())?);
            let host_services = Arc::clone(self.services.for_device(self.host_device)?);
            let host_access = Arc::clone(self.services.access_for(self.host_device)?);
            let view = access
                .map_read_buffer(source)
                .map_err(|error| error.with("from", source.domain().name()))?;
            let lease = host_services.allocator().allocate(
                descriptor.byte_size,
                STAGE_ACCESS,
                NativeLayoutToken::default(),
            )?;
            {
                let target = host_access.map_output_buffer(&lease, &descriptor)?;
                let length = usize::try_from(descriptor.byte_size)
                    .map_err(|_| size_error("缓冲字节数超出地址空间"))?;
                if view.data().is_null() || view.byte_size() < descriptor.byte_size {
                    return Err(mapping_error("源缓冲映射小于描述的字节数"));
                }
                // SAFETY: 源映射在 `view` 存活期间有效，上面已核对它至少有 `length`
                // 字节；两块映射属于不同的分配，不会重叠。
                let bytes = unsafe { core::slice::from_raw_parts(view.data(), length) };
                copy_into_buffer(target.data(), target.byte_size(), bytes)?;
            }
            let published = lease.publish(Completion::immediate())?;
            self.moved_bytes = self.moved_bytes.saturating_add(descriptor.byte_size);
            return Ok(BufferSurface::new(descriptor, published));
        }

        // 设备 → 设备：没有实现。这条链上没有这种边，如实拒绝，不要用一条看似通用的
        // 实现掩盖"没人验过"。
        if source.domain() != domains::HOST {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::Unsupported,
                "缓冲在两个设备域之间没有直连搬运",
            )
            .with("from", source.domain().name())
            .with("to", target_domain.name()));
        }
        let target_services = Arc::clone(self.services.for_device(target_device)?);
        let target_access = Arc::clone(self.services.access_for(target_device)?);
        let lease = target_services.allocator().allocate(
            descriptor.byte_size,
            TARGET_ACCESS,
            NativeLayoutToken::default(),
        )?;
        target_access.upload_buffer_from_host(source, &lease, &descriptor)?;
        let published = lease.publish(Completion::immediate())?;
        self.moved_bytes = self.moved_bytes.saturating_add(descriptor.byte_size);
        Ok(BufferSurface::new(descriptor, published))
    }

    /// 累计搬运字节数。
    #[must_use]
    pub fn moved_bytes(&self) -> u64 {
        self.moved_bytes
    }

    /// 清零计数。
    pub fn reset_counters(&mut self) {
        self.moved_bytes = 0;
    }

    /// 先落到主机域的一张面。设备 → 设备那条走两次。
    fn download_to_host(&mut self, source: &ImageSurface) -> Result<ImageSurface> {
        let host_services = Arc::clone(self.services.for_device(self.host_device)?);
        let access = Arc::clone(self.access_for_domain(source.domain())?);
        let descriptor = *source.descriptor();
        let lease = host_services
            .allocator()
            .allocate_image(&descriptor, STAGE_ACCESS)?;
        let copied = access.copy_to_host(source, &descriptor, lease)?;
        self.moved_bytes = self
            .moved_bytes
            .saturating_add(moved_image_bytes(&descriptor));
        Ok(ImageSurface::new(descriptor, copied))
    }

    /// 源那台设备的映射口。登记过才有。
    fn access_for_domain(&self, domain: ResourceDomainId) -> Result<&Arc<dyn ResourceAccess>> {
        if domain == domains::HOST {
            return self.services.access_for(self.host_device);
        }
        match self.domains.iter().find(|(known, _)| *known == domain) {
            Some((_, device)) => self.services.access_for(*device),
            None => Err(Error::new(
                domain::PLATFORM,
                ErrorCode::Unsupported,
                "没有登记这个域由哪台设备服务",
            )
            .with("domain", domain.name())),
        }
    }
}
