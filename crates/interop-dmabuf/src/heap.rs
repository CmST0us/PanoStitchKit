// SPDX-License-Identifier: LicenseRef-Proprietary

//! 从内核的 DMA heap 分配一块 DMA-BUF，并把它映射到 host 地址空间。
//!
//! 这是 [`Image`] 的**来源**之一（另一个来源是解码器）。分配出来的缓冲要同时喂给 EGL
//! 导入与 RGA——它不属于任何单独一端。
//!
//! ## 为什么布局算术单独拆出来
//!
//! [`describe_heap_layout`] 不碰内核，任何机器上都能跑。它算出的 stride 与
//! `storage_height` 正是导入属性表里那几个数的来源——算错了 EGL **不会报错**，只会给出
//! 一张错位的图。
//!
//! ## CPU 访问
//!
//! 即使是 system-uncached 堆，读写映射也必须用 `DMA_BUF_IOCTL_SYNC` 括起来。不括，
//! 设备端看到的可能是旧内容，而且不报错。

use pano_core::{Error, ErrorCode, Result, Status, domain};

use crate::image::{Image, PixelFormat};

const ROW_ALIGNMENT: u32 = 64;
const ROW_COUNT_ALIGNMENT: u32 = 16;
const MAX_EXTENT: u32 = 8192;
#[cfg_attr(
    not(target_os = "linux"),
    expect(dead_code, reason = "只有 Linux 实现映射")
)]
const PAGE_SIZE: usize = 4096;

const fn align_up(value: u32, to: u32) -> u32 {
    value.div_ceil(to) * to
}

/// 一块堆分配的字节布局。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HeapLayout {
    /// 行跨度（字节）。
    pub stride_bytes: u32,
    /// 存储高度（行）。
    pub storage_height: u32,
    /// 分配字节数。
    pub size_bytes: usize,
    /// 仅 AFBC；线性格式保持为零。
    pub storage_width: u32,
}

/// 算布局，不分配。
///
/// 行跨度对齐到 64 字节、存储高度对齐到 16 行——两者都来自 RGA 对源/目的缓冲的要求。
/// AFBC 另算：16×16 稀疏块，64 字节对齐的头部加上每块 512 字节的主体。
///
/// 尺寸要求为偶数（含 RGBA8）：这个分配器的缓冲要与 YUV 缓冲成对使用，放宽只会让一侧
/// 能分配、另一侧不能。
///
/// # Errors
///
/// 尺寸为零、奇数或超过 8192 时返回 [`ErrorCode::InvalidArgument`]。
pub fn describe_heap_layout(width: u32, height: u32, format: PixelFormat) -> Result<HeapLayout> {
    if width == 0
        || height == 0
        || width > MAX_EXTENT
        || height > MAX_EXTENT
        || (width | height) & 1 != 0
    {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::InvalidArgument,
            "DMA heap 分配要求偶数尺寸且不超过 8192",
        ));
    }
    if format == PixelFormat::AfbcYuv420_10bit {
        // 稀疏 16×16：存储尺寸对齐到块，跨度是 luma 等效字节跨度。
        let storage_width = align_up(width, 16);
        let storage_height = align_up(height, 16);
        let blocks = (storage_width / 16) as usize * (storage_height / 16) as usize;
        // 头部 16 字节/块并整体对齐到 64；主体 480 字节/块向上取到 128 的倍数。
        return Ok(HeapLayout {
            storage_width,
            storage_height,
            stride_bytes: storage_width * 10 / 8,
            size_bytes: ((blocks * 16 + 63) & !63usize) + blocks * 512,
        });
    }
    let row = match format {
        PixelFormat::Rgba8 => width * 4,
        PixelFormat::Nv12 => width,
        PixelFormat::Nv15 => (width * 10).div_ceil(8),
        PixelFormat::AfbcYuv420_10bit => {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "未知的 DMA heap 像素格式",
            ));
        }
    };
    let stride_bytes = align_up(row, ROW_ALIGNMENT);
    let storage_height = align_up(height, ROW_COUNT_ALIGNMENT);
    let mut size_bytes = stride_bytes as usize * storage_height as usize;
    if format != PixelFormat::Rgba8 {
        // 半平面：色度平面是亮度平面的一半高。
        size_bytes = size_bytes * 3 / 2;
    }
    Ok(HeapLayout {
        stride_bytes,
        storage_height,
        size_bytes,
        storage_width: 0,
    })
}

/// 堆的种类。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum HeapKind {
    /// 默认：一致性由 SYNC ioctl 管，CPU 侧无缓存，适合与设备来回倒的缓冲。
    #[default]
    SystemUncached,
    /// 有缓存的系统堆。
    System,
    /// 连续内存。
    Cma,
}

impl HeapKind {
    /// 设备节点路径。
    #[must_use]
    pub const fn path(self) -> &'static str {
        match self {
            Self::SystemUncached => "/dev/dma_heap/system-uncached",
            Self::System => "/dev/dma_heap/system",
            Self::Cma => "/dev/dma_heap/cma",
        }
    }
}

/// 这台机器上有没有这个堆。没有 `dma_heap` 的平台恒为 false。
#[must_use]
pub fn heap_available(kind: HeapKind) -> bool {
    #[cfg(target_os = "linux")]
    {
        std::fs::File::open(kind.path()).is_ok()
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = kind;
        false
    }
}

/// 分配一块 DMA-BUF。返回的 [`Image`] 自带 lease，最后一份副本释放时关闭 fd。
///
/// # Errors
///
/// 布局非法返回 [`ErrorCode::InvalidArgument`]；打开堆或分配失败返回
/// [`ErrorCode::IoError`]；非 Linux 平台返回 [`ErrorCode::Unsupported`]。
pub fn allocate_from_heap(
    width: u32,
    height: u32,
    format: PixelFormat,
    kind: HeapKind,
) -> Result<Image> {
    // 布局仍然要算：算错了要在这里就报出来，而不是等到搬上板子。
    let layout = describe_heap_layout(width, height, format)?;
    #[cfg(target_os = "linux")]
    {
        let lease = linux::allocate(kind, layout.size_bytes)?;
        let image = Image {
            fd: lease.fd(),
            width,
            height,
            stride_bytes: layout.stride_bytes,
            storage_height: layout.storage_height,
            size_bytes: layout.size_bytes,
            format,
            lease: Some(lease.into_lease()),
            storage_width: layout.storage_width,
            crop_left: 0,
            crop_top: 0,
        };
        // 布局函数与 validate() 对不上，说明两边的规则漂了。宁可在这里失败，也不要把
        // 一个 EGL 会静默错解的描述交出去。
        image.validate()?;
        Ok(image)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (layout, kind);
        Err(Error::new(
            domain::PLATFORM,
            ErrorCode::Unsupported,
            "这个平台没有 DMA heap",
        ))
    }
}

/// 一块 DMA-BUF 的 host 映射。
///
/// 构造即 mmap，析构即 munmap。读写前后必须调用 [`HeapMapping::begin_cpu_access`] /
/// [`HeapMapping::end_cpu_access`]——它们发的是 `DMA_BUF_IOCTL_SYNC`。
///
/// # Invariants
///
/// `data` 非空时指向一段长度为 `size` 的有效共享映射，由本对象独占，直到析构。
#[derive(Debug)]
pub struct HeapMapping {
    data: *mut u8,
    size: usize,
    fd: i32,
}

impl Default for HeapMapping {
    fn default() -> Self {
        Self {
            data: core::ptr::null_mut(),
            size: 0,
            fd: -1,
        }
    }
}

impl Drop for HeapMapping {
    fn drop(&mut self) {
        #[cfg(target_os = "linux")]
        if !self.data.is_null() {
            linux::unmap(self.data, self.size);
        }
    }
}

impl HeapMapping {
    /// 映射一块 DMA-BUF。映射长度向上取整到页。
    ///
    /// # Errors
    ///
    /// 描述非法返回 [`ErrorCode::InvalidArgument`]；mmap 失败返回
    /// [`ErrorCode::IoError`]；非 Linux 平台返回 [`ErrorCode::Unsupported`]。
    pub fn map(image: &Image) -> Result<Self> {
        image.validate()?;
        #[cfg(target_os = "linux")]
        {
            let length = image
                .size_bytes
                .checked_next_multiple_of(PAGE_SIZE)
                .ok_or_else(|| {
                    Error::new(domain::PLATFORM, ErrorCode::OutOfBounds, "映射长度溢出")
                })?;
            let data = linux::map(image.fd, length)?;
            // INVARIANT: `data` 是刚建立的长度为 `length` 的共享映射。
            Ok(Self {
                data,
                size: length,
                fd: image.fd,
            })
        }
        #[cfg(not(target_os = "linux"))]
        {
            Err(unavailable())
        }
    }

    /// 映射首地址。
    #[must_use]
    pub fn data(&self) -> *mut u8 {
        self.data
    }

    /// 映射的长度：向上取整到页，因此不小于 `image.size_bytes`。
    #[must_use]
    pub fn size(&self) -> usize {
        self.size
    }

    /// 是否已映射。
    #[must_use]
    pub fn valid(&self) -> bool {
        !self.data.is_null()
    }

    /// 以只读切片访问整段映射。
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        if self.data.is_null() {
            return &[];
        }
        // SAFETY: 按类型不变量，`data` 指向长度为 `size` 的有效映射，且在 `&self` 存活
        // 期间不会被解除映射。
        unsafe { core::slice::from_raw_parts(self.data, self.size) }
    }

    /// 以可写切片访问整段映射。
    #[must_use]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        if self.data.is_null() {
            return &mut [];
        }
        // SAFETY: 按类型不变量，`data` 指向长度为 `size` 的有效映射，由本对象独占；
        // `&mut self` 保证没有别的切片同时存在。
        unsafe { core::slice::from_raw_parts_mut(self.data, self.size) }
    }

    /// 开始 CPU 访问（`DMA_BUF_SYNC_START`）。
    ///
    /// # Errors
    ///
    /// 映射尚未建立返回 [`ErrorCode::NotReady`]；ioctl 失败返回 [`ErrorCode::IoError`]；
    /// 非 Linux 平台返回 [`ErrorCode::Unsupported`]。
    pub fn begin_cpu_access(&self) -> Status {
        #[cfg(target_os = "linux")]
        {
            linux::sync(self.fd, linux::SYNC_START)
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = self.fd;
            Err(unavailable())
        }
    }

    /// 结束 CPU 访问（`DMA_BUF_SYNC_END`）。
    ///
    /// # Errors
    ///
    /// 同 [`HeapMapping::begin_cpu_access`]。
    pub fn end_cpu_access(&self) -> Status {
        #[cfg(target_os = "linux")]
        {
            linux::sync(self.fd, linux::SYNC_END)
        }
        #[cfg(not(target_os = "linux"))]
        {
            Err(unavailable())
        }
    }
}

#[cfg(not(target_os = "linux"))]
fn unavailable() -> Error {
    Error::new(
        domain::PLATFORM,
        ErrorCode::Unsupported,
        "这个平台没有 DMA-BUF 映射",
    )
}

#[cfg(target_os = "linux")]
mod linux {
    use core::ffi::{c_int, c_ulong, c_void};
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
    use std::sync::Arc;

    use pano_core::{Error, ErrorCode, Result, Status, domain};
    use pano_sys_libc as sys;

    use super::{HeapKind, PAGE_SIZE};
    use crate::image::DmaBufLease;

    pub(super) const SYNC_START: u64 = sys::DMA_BUF_SYNC_START as u64;
    pub(super) const SYNC_END: u64 = sys::DMA_BUF_SYNC_END as u64;

    // asm-generic 的 ioctl 编码：dir << 30 | size << 16 | type << 8 | nr。
    const IOC_WRITE: c_ulong = 1;
    const IOC_READ: c_ulong = 2;

    const fn ioc(dir: c_ulong, kind: u8, nr: u8, size: usize) -> c_ulong {
        (dir << 30) | ((size as c_ulong) << 16) | ((kind as c_ulong) << 8) | nr as c_ulong
    }

    /// `DMA_HEAP_IOCTL_ALLOC = _IOWR('H', 0x0, struct dma_heap_allocation_data)`。
    const DMA_HEAP_IOCTL_ALLOC: c_ulong = ioc(
        IOC_READ | IOC_WRITE,
        b'H',
        0,
        size_of::<sys::dma_heap_allocation_data>(),
    );
    /// `DMA_BUF_IOCTL_SYNC = _IOW('b', 0, struct dma_buf_sync)`。
    const DMA_BUF_IOCTL_SYNC: c_ulong = ioc(IOC_WRITE, b'b', 0, size_of::<sys::dma_buf_sync>());

    /// 堆分配出来的 fd。最后一份 lease 释放时关闭。
    pub(super) struct HeapBuffer(OwnedFd);

    impl HeapBuffer {
        pub(super) fn fd(&self) -> i32 {
            self.0.as_raw_fd()
        }

        pub(super) fn into_lease(self) -> DmaBufLease {
            Arc::new(self.0)
        }
    }

    fn io_error(message: &str) -> Error {
        Error::new(
            domain::PLATFORM,
            ErrorCode::IoError,
            format!("{message}：{}", std::io::Error::last_os_error()),
        )
    }

    pub(super) fn allocate(kind: HeapKind, size_bytes: usize) -> Result<HeapBuffer> {
        let heap = std::fs::File::open(kind.path()).map_err(|error| {
            Error::new(
                domain::PLATFORM,
                ErrorCode::IoError,
                format!("无法打开 DMA heap {}：{error}", kind.path()),
            )
        })?;
        let length = size_bytes
            .checked_next_multiple_of(PAGE_SIZE)
            .ok_or_else(|| Error::new(domain::PLATFORM, ErrorCode::OutOfBounds, "分配长度溢出"))?;
        let mut request = sys::dma_heap_allocation_data {
            len: length as u64,
            fd: 0,
            fd_flags: (sys::O_RDWR | sys::O_CLOEXEC) as _,
            heap_flags: 0,
        };
        // SAFETY: `heap` 是打开的堆设备；`request` 是与 DMA_HEAP_IOCTL_ALLOC 匹配的结构，
        // 内核只在调用期间读写它。
        let status = unsafe {
            sys::ioctl(
                heap.as_raw_fd(),
                DMA_HEAP_IOCTL_ALLOC as _,
                &raw mut request,
            )
        };
        if status < 0 {
            return Err(io_error("DMA heap 分配失败"));
        }
        drop(heap);
        let fd = c_int::try_from(request.fd)
            .map_err(|_| Error::new(domain::PLATFORM, ErrorCode::IoError, "内核返回了非法 fd"))?;
        // SAFETY: 分配成功时内核返回一个新打开的 fd，此后只由这个 `OwnedFd` 拥有。
        Ok(HeapBuffer(unsafe { OwnedFd::from_raw_fd(fd) }))
    }

    pub(super) fn map(fd: i32, length: usize) -> Result<*mut u8> {
        // SAFETY: 让内核选择地址建立新映射，不影响已有内存；fd 由调用方的 lease 保活。
        let address = unsafe {
            sys::mmap(
                core::ptr::null_mut(),
                length,
                (sys::PROT_READ | sys::PROT_WRITE) as c_int,
                sys::MAP_SHARED as c_int,
                fd,
                0,
            )
        };
        // MAP_FAILED 是 `(void *) -1`。
        if address.is_null() || address.addr() == usize::MAX {
            return Err(io_error("无法映射 DMA-BUF"));
        }
        Ok(address.cast())
    }

    pub(super) fn unmap(data: *mut u8, length: usize) {
        // SAFETY: `data` 与 `length` 正是之前 mmap 返回与使用的那一对，且只解除一次。
        let _ = unsafe { sys::munmap(data.cast::<c_void>(), length) };
    }

    pub(super) fn sync(fd: i32, flags: u64) -> Status {
        if fd < 0 {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::NotReady,
                "映射尚未建立",
            ));
        }
        let mut request = sys::dma_buf_sync {
            flags: flags | u64::from(sys::DMA_BUF_SYNC_RW),
        };
        // SAFETY: `request` 是与 DMA_BUF_IOCTL_SYNC 匹配的结构，内核只在调用期间读取它。
        let status = unsafe { sys::ioctl(fd, DMA_BUF_IOCTL_SYNC as _, &raw mut request) };
        if status < 0 {
            return Err(io_error("DMA-BUF 同步失败"));
        }
        Ok(())
    }
}
