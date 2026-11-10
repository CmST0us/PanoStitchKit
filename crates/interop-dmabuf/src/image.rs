// SPDX-License-Identifier: LicenseRef-Proprietary

//! DMA-BUF 图像：跨设备共享一块分配的描述。
//!
//! 这一层只描述**布局与所有权**，不导入、不映射、不执行任何 GPU 操作。
//!
//! ## 所有权
//!
//! `lease` 让分配器或解码器的缓冲保持存活，`fd` 是**借来的**：它的生存期由 lease
//! 决定，不由这个结构体决定。调用方必须在修改或回收同一块分配之前完成所有设备端的
//! 工作——持有 lease 不代表设备已经读完。
//!
//! ## 格式
//!
//! NV15 把四个 10 bit 分量打包进五个字节。AFBC 用 DRM YU10 的稀疏 16×16 块
//! （modifier `0x0800000000000041`），单平面、偏移为零、EGL pitch 是
//! `stride_bytes * 3 / 2`——**它不是线性 NV15**，按线性解读会得到一张错位的图。

use core::any::Any;
use core::fmt;
use std::sync::Arc;

use pano_core::{Error, ErrorCode, Status, domain};

/// 像素格式。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum PixelFormat {
    /// 线性 RGBA8。
    #[default]
    Rgba8,
    /// 线性 NV12。
    Nv12,
    /// 线性 NV15（10 bit 紧凑）。
    Nv15,
    /// 稀疏 16×16 AFBC YUV420 10 bit。
    AfbcYuv420_10bit,
}

/// 显式异步提交返回的完成对象。
///
/// `wait()` 是线程安全的，且**不需要 GPU 上下文**。消费者必须先等待成功，才能读取或
/// 回收输出、或复用输入的分配。只持有这个对象**不**为另一个设备的访问定序。
pub trait DmaBufCompletion: Send + Sync {
    /// 等待完成。
    ///
    /// # Errors
    ///
    /// 设备端失败时返回错误。
    fn wait(&self) -> Status;
}

/// 让 fd 背后那块缓冲保持存活的不透明所有权。
pub type DmaBufLease = Arc<dyn Any + Send + Sync>;

/// 一块 DMA-BUF 的布局与所有权。
#[derive(Clone)]
pub struct Image {
    /// 借来的 fd。生存期由 `lease` 决定。
    pub fd: i32,
    /// 可见宽度。
    pub width: u32,
    /// 可见高度。
    pub height: u32,
    /// 行跨度（字节）。
    pub stride_bytes: u32,
    /// 存储高度（行）。
    pub storage_height: u32,
    /// 分配字节数。
    pub size_bytes: usize,
    /// 像素格式。
    pub format: PixelFormat,
    /// 保持分配器/解码器的缓冲存活。
    pub lease: Option<DmaBufLease>,
    /// **仅 AFBC**：对齐后的存储宽度。此时 `stride_bytes` 是 MPP 的 luma 等效字节跨度，
    /// 即 `storage_width * 10 / 8`。线性格式要求它与裁剪原点保持为零。
    pub storage_width: u32,
    /// **仅 AFBC**：可见矩形左边。
    pub crop_left: u32,
    /// **仅 AFBC**：可见矩形上边。
    pub crop_top: u32,
}

impl Default for Image {
    fn default() -> Self {
        Self {
            fd: -1,
            width: 0,
            height: 0,
            stride_bytes: 0,
            storage_height: 0,
            size_bytes: 0,
            format: PixelFormat::Rgba8,
            lease: None,
            storage_width: 0,
            crop_left: 0,
            crop_top: 0,
        }
    }
}

impl fmt::Debug for Image {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Image")
            .field("fd", &self.fd)
            .field("width", &self.width)
            .field("height", &self.height)
            .field("stride_bytes", &self.stride_bytes)
            .field("storage_height", &self.storage_height)
            .field("size_bytes", &self.size_bytes)
            .field("format", &self.format)
            .field("leased", &self.lease.is_some())
            .field("storage_width", &self.storage_width)
            .field("crop_left", &self.crop_left)
            .field("crop_top", &self.crop_top)
            .finish()
    }
}

fn invalid(message: &str) -> Error {
    Error::new(domain::PLATFORM, ErrorCode::InvalidArgument, message)
}

impl Image {
    /// 校验所有权与布局。
    ///
    /// # Errors
    ///
    /// 任何几何、所有权或存储大小不自洽时返回 [`ErrorCode::InvalidArgument`]。
    pub fn validate(&self) -> Status {
        if self.fd < 0
            || self.lease.is_none()
            || self.width == 0
            || self.height == 0
            || self.width > 16384
            || self.height > 16384
            || self.storage_height < self.height
            || self.storage_height > 32768
        {
            return Err(invalid("Invalid DMA-BUF image lease/geometry"));
        }
        if self.format == PixelFormat::AfbcYuv420_10bit {
            if self.storage_width < self.width
                || self.storage_width > 32768
                || (self.storage_width | self.storage_height) & 15 != 0
                || (self.width | self.height | self.crop_left | self.crop_top) & 1 != 0
                || self.crop_left > self.storage_width - self.width
                || self.crop_top > self.storage_height - self.height
                || self.stride_bytes as usize != self.storage_width as usize * 10 / 8
            {
                return Err(invalid("Invalid sparse 16x16 AFBC geometry/crop"));
            }
            // 稀疏 15-bpp YUV420：每块 16 字节头部，480 字节主体向上取到 128 的倍数；
            // 整个头部对齐到 64 字节。
            let blocks = (self.storage_width / 16) as usize * (self.storage_height / 16) as usize;
            let minimum = ((blocks * 16 + 63) & !63usize) + blocks * 512;
            if self.size_bytes < minimum {
                return Err(invalid("Truncated sparse AFBC storage"));
            }
            return Ok(());
        }
        if self.storage_width != 0 || self.crop_left != 0 || self.crop_top != 0 {
            return Err(invalid("Linear DMA-BUF cannot carry AFBC crop metadata"));
        }
        let mut rows = self.storage_height as usize;
        let row = match self.format {
            PixelFormat::Rgba8 => self.width as usize * 4,
            PixelFormat::Nv12 => {
                rows += (self.storage_height / 2) as usize;
                self.width as usize
            }
            PixelFormat::Nv15 => {
                rows += (self.storage_height / 2) as usize;
                (self.width as usize * 10).div_ceil(8)
            }
            PixelFormat::AfbcYuv420_10bit => return Err(invalid("Invalid DMA-BUF format")),
        };
        if self.format != PixelFormat::Rgba8
            && (self.width | self.height | self.storage_height) & 1 != 0
        {
            return Err(invalid("YUV420 DMA-BUF requires even dimensions"));
        }
        if (self.stride_bytes as usize) < row
            || self.stride_bytes > 131_072
            || self.size_bytes < self.stride_bytes as usize * rows
        {
            return Err(invalid("Truncated DMA-BUF storage"));
        }
        Ok(())
    }
}

/// 两个 DMA-BUF 是否**同一块分配**。
///
/// fd 的数值会被回收，所以只比 fd 会把两块不同的缓冲认成同一块。这里要求共享所有权
/// 一致，再加上每一个参与 EGL/RGA 导入的描述字段。少比一项，缓存就可能交出一张装着
/// 别人内容的纹理，而且不报错。
#[must_use]
pub fn same_identity(a: &Image, b: &Image) -> bool {
    let same_lease = match (&a.lease, &b.lease) {
        (Some(left), Some(right)) => Arc::ptr_eq(left, right),
        _ => false,
    };
    same_lease && a.fd == b.fd && same_layout_fields(a, b)
}

/// 布局字段是否相同（不比 fd、不比 lease）。
pub(crate) fn same_layout_fields(a: &Image, b: &Image) -> bool {
    a.width == b.width
        && a.height == b.height
        && a.stride_bytes == b.stride_bytes
        && a.storage_height == b.storage_height
        && a.size_bytes == b.size_bytes
        && a.format == b.format
        && a.storage_width == b.storage_width
        && a.crop_left == b.crop_left
        && a.crop_top == b.crop_top
}
