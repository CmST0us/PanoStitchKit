// SPDX-License-Identifier: LicenseRef-Proprietary

//! CPU 可寻址的图像视图。
//!
//! 它和 contracts 里的 `ImageSurface` 是两回事：`ImageSurface` 是一个租约，像素不一定在
//! CPU 能读的地方；这里的视图**已经**是一段可寻址内存，由调用方通过 host 映射或自有分配
//! 取得。
//!
//! 通道顺序留在描述符里而不是折叠成"RGBA"，因为 bgra 的物理字节顺序与逻辑颜色不同。
//!
//! 视图以切片持有像素，`validate()` 除 C++ 版本的检查外还确认切片足以容纳全部行。

use pano_contracts::{
    ChannelOrder, Completion, ImageDescriptor, MappedImageView, ResourceAccess, ResourceLease,
    SampleType, WritableLease, bytes_per_pixel,
};
use pano_core::{Error, ErrorCode, Result, Status, domain};

/// 逻辑 R/G/B/A 通道号换算成内存中的分量号。
///
/// 越界或该格式没有的通道返回分量总数，调用方据此使用默认值（通常是不透明 alpha），
/// 而不是读到相邻像素的字节。
#[must_use]
pub const fn channel_index(order: ChannelOrder, logical: usize) -> usize {
    match order {
        ChannelOrder::R => {
            if logical < 3 {
                0
            } else {
                1
            }
        }
        ChannelOrder::Rg => {
            if logical < 2 {
                logical
            } else {
                2
            }
        }
        ChannelOrder::Rgb => {
            if logical < 3 {
                logical
            } else {
                3
            }
        }
        ChannelOrder::Rgba => {
            if logical < 4 {
                logical
            } else {
                4
            }
        }
        ChannelOrder::Bgra => match logical {
            0 => 2,
            1 => 1,
            2 => 0,
            3 => 3,
            _ => 4,
        },
        ChannelOrder::Yuv420SemiPlanar => 4,
    }
}

fn invalid(message: impl Into<String>) -> Error {
    Error::new(domain::PLATFORM, ErrorCode::InvalidArgument, message)
}

/// 只读视图。不持有像素。
#[derive(Clone, Copy, Debug)]
pub struct ImageSpan<'a> {
    /// 像素字节。至少覆盖到末行的最后一个像素。
    pub data: &'a [u8],
    /// 相邻行首的字节间距。
    pub row_stride: usize,
    /// 逻辑描述。
    pub descriptor: ImageDescriptor,
}

impl<'a> ImageSpan<'a> {
    /// 第 `y` 行起的字节。越界检查交给 [`ImageSpan::validate`]。
    #[must_use]
    pub fn row(&self, y: usize) -> &'a [u8] {
        &self.data[y * self.row_stride..]
    }

    /// 像素 `(x, y)` 的字节（每像素字节数个）。
    #[must_use]
    pub fn pixel(&self, x: usize, y: usize) -> &'a [u8] {
        let per_pixel = bytes_per_pixel(self.descriptor.sample, self.descriptor.channels);
        let start = y * self.row_stride + x * per_pixel;
        &self.data[start..start + per_pixel]
    }

    /// 校验地址、格式、尺寸与行跨度。
    ///
    /// # Errors
    ///
    /// 不可寻址格式、描述非法、行跨度不足返回 [`ErrorCode::InvalidArgument`]；有效区域
    /// 越界、地址计算溢出或数据长度不足返回 [`ErrorCode::OutOfBounds`]。
    pub fn validate(&self) -> Status {
        let stride = bytes_per_pixel(self.descriptor.sample, self.descriptor.channels);
        if self.data.is_empty() {
            return Err(invalid("图像视图没有像素地址"));
        }
        if stride == 0 {
            return Err(invalid("图像视图的样本类型与通道顺序不是交错可寻址格式"));
        }
        if !self.descriptor.valid() {
            return Err(invalid(format!(
                "图像描述符无效：{}",
                self.descriptor.describe()
            )));
        }
        if !self.descriptor.valid_region_in_bounds() {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::OutOfBounds,
                "有效区域落在图像之外",
            ));
        }
        let width = self.descriptor.width as usize;
        let height = self.descriptor.height as usize;
        let Some(tight_row) = width.checked_mul(stride) else {
            return Err(invalid("图像紧密行宽计算溢出"));
        };
        if self.row_stride < tight_row {
            return Err(invalid("行跨度小于一行紧密排列像素所需的字节数"));
        }
        let required = self
            .row_stride
            .checked_mul(height - 1)
            .and_then(|value| value.checked_add(tight_row));
        let Some(required) = required else {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::OutOfBounds,
                "图像末行地址计算溢出",
            ));
        };
        if self.data.len() < required {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::OutOfBounds,
                "图像视图的数据长度不足以容纳全部行",
            )
            .with("requiredBytes", required)
            .with("actualBytes", self.data.len()));
        }
        Ok(())
    }
}

/// 拥有像素的紧密排列缓冲。行跨度等于一行的字节数，没有对齐填充。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ImageBuffer {
    /// 像素字节。
    pub pixels: Vec<u8>,
    /// 行跨度。
    pub row_stride: usize,
    /// 逻辑描述。
    pub descriptor: ImageDescriptor,
}

impl ImageBuffer {
    /// 第 `y` 行起的可写字节。
    #[must_use]
    pub fn row_mut(&mut self, y: usize) -> &mut [u8] {
        let start = y * self.row_stride;
        &mut self.pixels[start..]
    }

    /// 只读视图。
    #[must_use]
    pub fn span(&self) -> ImageSpan<'_> {
        ImageSpan {
            data: &self.pixels,
            row_stride: self.row_stride,
            descriptor: self.descriptor,
        }
    }

    /// 按描述分配一张全零的图像。
    ///
    /// # Errors
    ///
    /// 不可寻址格式或描述非法返回 [`ErrorCode::InvalidArgument`]；大小溢出返回
    /// [`ErrorCode::OutOfBounds`]。
    pub fn allocate(descriptor: ImageDescriptor) -> Result<Self> {
        let stride = bytes_per_pixel(descriptor.sample, descriptor.channels);
        if stride == 0 {
            return Err(invalid("请求分配的样本类型与通道顺序不是交错可寻址格式"));
        }
        if !descriptor.valid() {
            return Err(invalid(format!(
                "请求分配的图像描述符无效：{}",
                descriptor.describe()
            )));
        }
        let width = descriptor.width as usize;
        let height = descriptor.height as usize;
        let Some(row_bytes) = width.checked_mul(stride) else {
            return Err(invalid("输出图像行字节数溢出"));
        };
        let Some(total) = row_bytes.checked_mul(height) else {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::OutOfBounds,
                "输出图像分配大小溢出",
            ));
        };
        Ok(Self {
            pixels: vec![0; total],
            row_stride: row_bytes,
            descriptor,
        })
    }
}

/// RGBA8 与 BGRA8 之间的字节置换。**不改数值**，只换 R 与 B 的位置。
///
/// 同一个顺序时**照样拷一份**，不返回一个别名：调用方拿到的是一块它可以自己拥有的存储。
///
/// # Errors
///
/// 源视图非法时透传；不是 8 位四通道时返回 [`ErrorCode::Unsupported`]。
pub fn reorder_red_blue(source: &ImageSpan<'_>, target: ChannelOrder) -> Result<ImageBuffer> {
    source.validate()?;
    let from = source.descriptor.channels;
    if (from != ChannelOrder::Rgba && from != ChannelOrder::Bgra)
        || (target != ChannelOrder::Rgba && target != ChannelOrder::Bgra)
    {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::Unsupported,
            "通道置换只在 RGBA8 与 BGRA8 之间进行",
        ));
    }
    if source.descriptor.sample != SampleType::Unorm8 || source.descriptor.bits_per_sample != 8 {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::Unsupported,
            "通道置换只做 8 位四通道",
        ));
    }
    let mut descriptor = source.descriptor;
    descriptor.channels = target;
    let mut image = ImageBuffer::allocate(descriptor)?;
    let swap = from != target;
    let width = descriptor.width as usize;
    for y in 0..descriptor.height as usize {
        let input = source.row(y);
        let output = image.row_mut(y);
        for x in 0..width {
            output[x * 4] = input[x * 4 + if swap { 2 } else { 0 }];
            output[x * 4 + 1] = input[x * 4 + 1];
            output[x * 4 + 2] = input[x * 4 + if swap { 0 } else { 2 }];
            output[x * 4 + 3] = input[x * 4 + 3];
        }
    }
    Ok(image)
}

/// 把一张已映射的面当成只读 [`ImageSpan`] 看，**不拷贝**。
///
/// 返回的视图借用 `view`：映射存活期间它有效。
///
/// # Errors
///
/// 取平面失败或视图非法时返回错误。
pub fn view_as_span<'a>(
    view: &'a dyn MappedImageView,
    descriptor: &ImageDescriptor,
) -> Result<ImageSpan<'a>> {
    let plane = view.plane(0)?;
    let per_pixel = bytes_per_pixel(descriptor.sample, descriptor.channels);
    if plane.data.is_null() || per_pixel == 0 || descriptor.width == 0 || descriptor.height == 0 {
        return Err(invalid("映射平面为空或描述不是交错可寻址格式"));
    }
    if descriptor.width > plane.width || descriptor.height > plane.height {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::IncompatibleSurface,
            "图像描述超出映射平面的尺寸",
        ));
    }
    let tight_row = (descriptor.width as usize).checked_mul(per_pixel);
    let length = plane
        .row_stride
        .checked_mul(descriptor.height as usize - 1)
        .and_then(|value| value.checked_add(tight_row?));
    let Some(length) = length else {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::OutOfBounds,
            "图像末行地址计算溢出",
        ));
    };
    if tight_row.is_some_and(|row| row > plane.row_stride) {
        return Err(invalid("行跨度小于一行紧密排列像素所需的字节数"));
    }
    // SAFETY: 映射平面在 `view` 存活期间有效；描述的宽高不超过平面，行宽不超过行跨度，
    // 所以 `length` 字节都落在映射内。返回的切片借用 `view`，不会比映射活得久。
    let data = unsafe { core::slice::from_raw_parts(plane.data.cast_const(), length) };
    let span = ImageSpan {
        data,
        row_stride: plane.row_stride,
        descriptor: *descriptor,
    };
    span.validate()?;
    Ok(span)
}

/// 把一张源图按需要交换 R/B **直接写进输出面**，只走一遍，然后发布。
///
/// 只做 8 位四通道，与 [`reorder_red_blue`] 同一条限制。
///
/// # Errors
///
/// 尺寸不一致返回 [`ErrorCode::IncompatibleSurface`]；格式不支持返回
/// [`ErrorCode::Unsupported`]；映射或发布失败时透传。
pub fn publish_reordered(
    access: &dyn ResourceAccess,
    lease: WritableLease,
    descriptor: &ImageDescriptor,
    source: &ImageSpan<'_>,
    swap_red_blue: bool,
) -> Result<ResourceLease> {
    if source.descriptor.width != descriptor.width || source.descriptor.height != descriptor.height
    {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::IncompatibleSurface,
            "输出面与源图的尺寸不一致",
        ));
    }
    if descriptor.sample != SampleType::Unorm8
        || descriptor.bits_per_sample != 8
        || (descriptor.channels != ChannelOrder::Rgba && descriptor.channels != ChannelOrder::Bgra)
    {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::Unsupported,
            "只写 8 位四通道的 RGBA / BGRA 输出面",
        ));
    }
    source.validate()?;
    {
        let view = access.map_output(&lease, descriptor)?;
        let plane = view.plane(0)?;
        let row_bytes = descriptor.width as usize * 4;
        if plane.data.is_null() || plane.row_stride < row_bytes {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::IncompatibleSurface,
                "输出面的行跨度容不下一行像素",
            ));
        }
        for y in 0..descriptor.height as usize {
            let input = &source.row(y)[..row_bytes];
            let target = plane.data.wrapping_add(y * plane.row_stride);
            // SAFETY: 映射在本块内有效，`map_output` 已核对描述不超出分配，所以第 `y` 行的
            // `row_bytes` 字节落在映射内；源是另一块内存，此刻没有别的引用指向这一行。
            let output = unsafe { core::slice::from_raw_parts_mut(target, row_bytes) };
            if !swap_red_blue {
                output.copy_from_slice(input);
                continue;
            }
            for x in 0..descriptor.width as usize {
                output[x * 4] = input[x * 4 + 2];
                output[x * 4 + 1] = input[x * 4 + 1];
                output[x * 4 + 2] = input[x * 4];
                output[x * 4 + 3] = input[x * 4 + 3];
            }
        }
    }
    lease.publish(Completion::immediate())
}

/// Publish a decoded host P010 frame while preserving its stored luma and chroma codes.
///
/// # Errors
/// The descriptor, source storage and writable mapped planes must agree on the P010 layout.
pub fn publish_p010(
    host: &pano_contracts::P010Buffer,
    descriptor: &ImageDescriptor,
    access: &dyn ResourceAccess,
    lease: WritableLease,
) -> Result<pano_contracts::ImageSurface> {
    host.view().validate()?;
    if (descriptor.width, descriptor.height) != (host.width, host.height)
        || descriptor.channels != ChannelOrder::Yuv420SemiPlanar
        || descriptor.bits_per_sample != 10
        || descriptor.sample != SampleType::Unorm16
    {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::InvalidFormat,
            "incompatible P010 output descriptor",
        ));
    }
    {
        let view = access.map_output(&lease, descriptor)?;
        let width = host.width as usize;
        let row_bytes = width * size_of::<u16>();
        for (p, source) in [&host.luma, &host.chroma].into_iter().enumerate() {
            let plane = view.plane(p)?;
            let rows = host.height as usize >> p;
            if plane.data.is_null()
                || plane.row_stride < row_bytes
                || (plane.height as usize) < rows
            {
                return Err(Error::new(
                    domain::PLATFORM,
                    ErrorCode::InvalidFormat,
                    "invalid mapped P010 plane",
                ));
            }
            for (y, row) in source.chunks_exact(width).take(rows).enumerate() {
                let target = plane.data.wrapping_add(y * plane.row_stride);
                // SAFETY: the checked mapped row and the independent source row each span row_bytes.
                unsafe {
                    core::ptr::copy_nonoverlapping(row.as_ptr().cast::<u8>(), target, row_bytes);
                }
            }
        }
    }
    Ok(pano_contracts::ImageSurface::new(
        *descriptor,
        lease.publish(Completion::immediate())?,
    ))
}
