// SPDX-License-Identifier: LicenseRef-Proprietary

//! 原生 `CVPixelBuffer` 的所有权包装。
//!
//! C++ 用 `std::shared_ptr<void>` 传原生帧：解码侧的 `get()` 是一个被保留的
//! `CVPixelBuffer`，编码侧是一个"别名所有者"——`get()` 指向 `CVPixelBuffer`，所有者
//! 同时钉住输入图像的租约。这里拆成两个有类型的值：[`NativePixelBuffer`] 持有一个 CF
//! 引用；[`NativeEncoderFrame`] 再带上任意的生产者资源，直到编码回调完成（包括丢帧与
//! 出错的回调）才释放。
//!
//! 非 Apple 平台上 [`NativePixelBuffer`] 无法构造：那里没有 `CVPixelBuffer`。

use core::any::Any;
use core::ffi::c_void;
use core::fmt;

#[cfg(target_vendor = "apple")]
use crate::cf_support::CfRef;
#[cfg(target_vendor = "apple")]
use pano_sys_apple as sys;

/// 一个被持有的 `CVPixelBuffer`。克隆即 `CFRetain`，析构即 `CFRelease`。
#[derive(Clone)]
pub struct NativePixelBuffer {
    #[cfg(target_vendor = "apple")]
    buffer: CfRef<sys::CVPixelBufferRef>,
    #[cfg(not(target_vendor = "apple"))]
    never: core::convert::Infallible,
}

// SAFETY: `CVPixelBuffer` 是 CF 对象，引用计数操作是线程安全的；本类型只暴露只读的
// 尺寸查询与原始指针，像素内容的并发访问由使用原始指针的调用方负责（那需要 `unsafe`）。
unsafe impl Send for NativePixelBuffer {}

// SAFETY: 同上；`&NativePixelBuffer` 上的操作都是线程安全的 CoreVideo 只读查询。
unsafe impl Sync for NativePixelBuffer {}

impl fmt::Debug for NativePixelBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NativePixelBuffer")
            .field("buffer", &self.as_ptr())
            .finish()
    }
}

#[cfg(target_vendor = "apple")]
impl NativePixelBuffer {
    /// 接管一个 +1 引用的 `CVPixelBuffer`。`raw` 为空时返回 `None`。
    ///
    /// # Safety
    ///
    /// `raw` 为空，或是调用方持有 +1 引用的 `CVPixelBufferRef`；所有权转交给返回值。
    #[must_use]
    pub unsafe fn from_retained(raw: *mut c_void) -> Option<Self> {
        // SAFETY: 由调用方按本函数的 Safety 约定保证。
        let buffer = unsafe { CfRef::from_create(raw.cast::<sys::__CVBuffer>()) }?;
        Some(Self { buffer })
    }

    /// 对一个借来的 `CVPixelBuffer` 再持有一份引用。`raw` 为空时返回 `None`。
    ///
    /// # Safety
    ///
    /// `raw` 为空，或是在本调用期间有效的 `CVPixelBufferRef`。
    #[must_use]
    pub unsafe fn retain(raw: *mut c_void) -> Option<Self> {
        // SAFETY: 由调用方按本函数的 Safety 约定保证。
        let buffer = unsafe { CfRef::retain(raw.cast::<sys::__CVBuffer>()) }?;
        Some(Self { buffer })
    }

    /// 原始 `CVPixelBufferRef`。引用仍归本对象所有，本对象存活期间有效。
    #[must_use]
    pub fn as_ptr(&self) -> *mut c_void {
        self.buffer.get().cast()
    }

    pub(crate) fn raw(&self) -> sys::CVPixelBufferRef {
        self.buffer.get()
    }

    /// 宽（像素）。
    #[must_use]
    pub fn width(&self) -> usize {
        // SAFETY: 按 `CfRef` 的不变量缓冲有效。
        unsafe { sys::CVPixelBufferGetWidth(self.raw()) }
    }

    /// 高（像素）。
    #[must_use]
    pub fn height(&self) -> usize {
        // SAFETY: 按 `CfRef` 的不变量缓冲有效。
        unsafe { sys::CVPixelBufferGetHeight(self.raw()) }
    }

    /// 像素格式的 `OSType`。
    #[must_use]
    pub fn pixel_format(&self) -> u32 {
        // SAFETY: 按 `CfRef` 的不变量缓冲有效。
        unsafe { sys::CVPixelBufferGetPixelFormatType(self.raw()) }
    }

    /// 平面数。
    #[must_use]
    pub fn plane_count(&self) -> usize {
        // SAFETY: 按 `CfRef` 的不变量缓冲有效。
        unsafe { sys::CVPixelBufferGetPlaneCount(self.raw()) }
    }

    /// 是否是双平面 10-bit P010（video-range 或 full-range）。
    pub(crate) fn is_p010(&self) -> bool {
        let format = self.pixel_format();
        (format == crate::cf_support::P010_VIDEO_RANGE
            || format == crate::cf_support::P010_FULL_RANGE)
            && self.plane_count() == 2
    }

    /// 是否是双平面 8-bit NV12（video-range 或 full-range）。
    pub(crate) fn is_nv12(&self) -> bool {
        let format = self.pixel_format();
        (format == crate::cf_support::NV12_VIDEO_RANGE
            || format == crate::cf_support::NV12_FULL_RANGE)
            && self.plane_count() == 2
    }

    /// 是否为 full-range 半平面像素格式。
    pub(crate) fn is_full_range(&self) -> bool {
        let format = self.pixel_format();
        format == crate::cf_support::P010_FULL_RANGE || format == crate::cf_support::NV12_FULL_RANGE
    }
}

#[cfg(not(target_vendor = "apple"))]
impl NativePixelBuffer {
    /// 原始 `CVPixelBufferRef`。非 Apple 平台上本类型无法构造。
    #[must_use]
    pub fn as_ptr(&self) -> *mut c_void {
        match self.never {}
    }

    /// 宽（像素）。
    #[must_use]
    pub fn width(&self) -> usize {
        match self.never {}
    }

    /// 高（像素）。
    #[must_use]
    pub fn height(&self) -> usize {
        match self.never {}
    }
}

/// 锁住基址的 `CVPixelBuffer`，析构时解锁。
///
/// 锁是承重的，不是形式：不锁时 `CVPixelBufferGetBaseAddressOfPlane` 返回空指针。
///
/// # Invariants
///
/// `buffer` 的基址已以 `flags` 锁定，且只在本对象析构时解锁一次。
#[cfg(target_vendor = "apple")]
pub(crate) struct PixelBufferLock<'a> {
    buffer: &'a NativePixelBuffer,
    flags: sys::CVPixelBufferLockFlags,
}

#[cfg(target_vendor = "apple")]
impl<'a> PixelBufferLock<'a> {
    /// 锁定基址。失败时返回 `CVReturn`。
    pub(crate) fn new(
        buffer: &'a NativePixelBuffer,
        read_only: bool,
    ) -> Result<Self, sys::CVReturn> {
        let flags = if read_only {
            sys::CVPixelBufferLockFlags::from(sys::kCVPixelBufferLock_ReadOnly)
        } else {
            0
        };
        // SAFETY: 缓冲按 `CfRef` 的不变量有效。
        let status = unsafe { sys::CVPixelBufferLockBaseAddress(buffer.raw(), flags) };
        if status != crate::cf_support::CV_RETURN_SUCCESS {
            return Err(status);
        }
        // INVARIANT: 刚刚以 `flags` 锁定成功。
        Ok(Self { buffer, flags })
    }

    pub(crate) fn packed_half_layout(&self) -> (*mut u16, usize) {
        // SAFETY: both queries borrow the retained buffer under the live lock.
        let base = unsafe { sys::CVPixelBufferGetBaseAddress(self.buffer.raw()) };
        // SAFETY: the buffer remains live and locked.
        let stride = unsafe { sys::CVPixelBufferGetBytesPerRow(self.buffer.raw()) };
        let pixels = base.cast::<u16>();
        if !pixels.is_aligned() || stride % size_of::<u16>() != 0 {
            return (core::ptr::null_mut(), 0);
        }
        (pixels, stride / size_of::<u16>())
    }

    /// 第 `plane` 个平面的基址；锁存活期间有效。可能为空。
    pub(crate) fn base_address(&self, plane: usize) -> *mut u8 {
        // SAFETY: 缓冲有效且已锁定。
        unsafe { sys::CVPixelBufferGetBaseAddressOfPlane(self.buffer.raw(), plane) }.cast()
    }

    /// 第 `plane` 个平面的行跨度（字节）。
    pub(crate) fn bytes_per_row(&self, plane: usize) -> usize {
        // SAFETY: 缓冲有效。
        unsafe { sys::CVPixelBufferGetBytesPerRowOfPlane(self.buffer.raw(), plane) }
    }
}

#[cfg(target_vendor = "apple")]
impl Drop for PixelBufferLock<'_> {
    fn drop(&mut self) {
        // SAFETY: 按不变量基址已以同样的 `flags` 锁定，这是唯一的一次解锁。
        unsafe { sys::CVPixelBufferUnlockBaseAddress(self.buffer.raw(), self.flags) };
    }
}

/// 交给编码器的一帧原生输入：`CVPixelBuffer` 加上生产者那一侧要钉住的资源。
///
/// `owner` 通常持有输入图像的租约。编码器把整个值留到这一帧的编码回调完成——包括
/// 丢帧与出错的回调——才析构，所以生产者在那之前不会复用这块内存。
pub struct NativeEncoderFrame {
    /// 输入像素。
    pub buffer: NativePixelBuffer,
    /// 与像素同生共死的生产者资源。
    pub owner: Option<Box<dyn Any + Send>>,
}

impl NativeEncoderFrame {
    /// 以像素与生产者资源构造。
    #[must_use]
    pub fn new(buffer: NativePixelBuffer, owner: Option<Box<dyn Any + Send>>) -> Self {
        Self { buffer, owner }
    }
}

impl fmt::Debug for NativeEncoderFrame {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NativeEncoderFrame")
            .field("buffer", &self.buffer)
            .field("owner", &self.owner.is_some())
            .finish()
    }
}
