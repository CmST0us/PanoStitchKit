// SPDX-License-Identifier: LicenseRef-Proprietary

//! 按槽位复用的 Metal 纹理与缓冲。
//!
//! 渲染每一帧都需要同样几张中间纹理。每帧重新分配会让 GPU 驱动反复做页表工作，而尺寸和
//! 格式在整段视频里几乎不变——所以按**槽位名**缓存，几何或格式变了才重建。
//!
//! 缓冲的复用规则与纹理**不同**：缓冲只在容量不够时重建，够大就直接用。纹理不能这样——
//! 一张更大的纹理不能当作小纹理用，采样坐标会错。
//!
//! 这个缓存不加锁：方法都要求 `&mut self`，由借用规则保证调用方独占它。
//!
//! 与 C++ 的一处差别：C++ 以裸指针引用设备并要求上下文活得更久；这里构造时对设备发送一次
//! `retain`，让缓存自己保证设备存活。

use core::ffi::c_void;
use std::collections::BTreeMap;
use std::sync::{Mutex, PoisonError};

use pano_core::{ErrorCode, Result, Status};

use crate::context::MetalContext;
use crate::objc_runtime::{
    MetalObject, Retained, class, no, platform_error, region_2d, sel, send, truthy,
};

/// `MTLStorageModeShared`。
pub const STORAGE_MODE_SHARED: usize = 0;
/// `MTLStorageModePrivate`。
pub const STORAGE_MODE_PRIVATE: usize = 2;
/// `MTLTextureUsageShaderRead`。
pub const TEXTURE_USAGE_SHADER_READ: usize = 1;
/// `MTLTextureUsageShaderWrite`。
pub const TEXTURE_USAGE_SHADER_WRITE: usize = 2;
/// `MTLTextureUsageRenderTarget`。
pub const TEXTURE_USAGE_RENDER_TARGET: usize = 4;

/// 一张二维纹理的描述。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TextureDescriptor {
    /// 宽。
    pub width: usize,
    /// 高。
    pub height: usize,
    /// `MTLPixelFormat`。
    pub pixel_format: usize,
    /// `MTLTextureUsage`。
    pub usage: usize,
    /// `MTLStorageMode`。
    pub storage_mode: usize,
}

impl Default for TextureDescriptor {
    fn default() -> Self {
        Self {
            width: 0,
            height: 0,
            pixel_format: 0,
            usage: TEXTURE_USAGE_SHADER_READ,
            storage_mode: STORAGE_MODE_SHARED,
        }
    }
}

/// 可以按字节原样上传的元素类型：没有填充字节，任何位型都是合法值。
///
/// # Safety
///
/// 实现者必须没有填充字节，且其内存表示的每个字节都已初始化。
pub unsafe trait PlainData: Copy {}

// SAFETY: 标量没有填充字节。
unsafe impl PlainData for u8 {}
// SAFETY: 同上。
unsafe impl PlainData for u16 {}
// SAFETY: 同上。
unsafe impl PlainData for u32 {}
// SAFETY: 同上。
unsafe impl PlainData for i32 {}
// SAFETY: 同上。
unsafe impl PlainData for f32 {}

/// 把一段 [`PlainData`] 看成字节。
#[must_use]
pub fn as_bytes<T: PlainData>(values: &[T]) -> &[u8] {
    // SAFETY: `T: PlainData` 没有填充字节；指针与长度来自同一个切片，字节数不溢出
    // （切片本身已经占用这么多字节）。
    unsafe { core::slice::from_raw_parts(values.as_ptr().cast(), core::mem::size_of_val(values)) }
}

/// Apple 上的内存页大小。
#[cfg(target_vendor = "apple")]
fn page_size() -> usize {
    // SAFETY: `sysconf` 线程安全；`_SC_PAGESIZE` 是合法的名字。
    let size = unsafe { pano_sys_libc::sysconf(pano_sys_libc::_SC_PAGESIZE as core::ffi::c_int) };
    usize::try_from(size).unwrap_or(0)
}

#[cfg(not(target_vendor = "apple"))]
fn page_size() -> usize {
    0
}

pub(crate) fn page_size_bytes() -> usize {
    page_size()
}

#[derive(Clone, Copy)]
struct PoolSharedEntry {
    base_addr: usize,
    device_addr: usize,
    buffer_addr: usize,
    capacity: usize,
}

static POOL_SHARED_BUFFERS: Mutex<Vec<PoolSharedEntry>> = Mutex::new(Vec::new());

pub(crate) fn register_pool_shared_buffer(
    base_addr: usize,
    device: MetalObject,
    buffer: MetalObject,
    capacity: usize,
) {
    if base_addr == 0 || device.is_null() || buffer.is_null() || capacity == 0 {
        return;
    }
    let mut guard = POOL_SHARED_BUFFERS
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    guard.retain(|e| e.buffer_addr != buffer.addr() && e.base_addr != base_addr);
    guard.push(PoolSharedEntry {
        base_addr,
        device_addr: device.addr(),
        buffer_addr: buffer.addr(),
        capacity,
    });
}

pub(crate) fn unregister_pool_shared_buffer(buffer: MetalObject) {
    if buffer.is_null() {
        return;
    }
    let target = buffer.addr();
    let mut guard = POOL_SHARED_BUFFERS
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    guard.retain(|e| e.buffer_addr != target);
}

fn lookup_pool_shared_buffer(base_addr: usize) -> Option<PoolSharedEntry> {
    let guard = POOL_SHARED_BUFFERS
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    guard.iter().copied().find(|e| e.base_addr == base_addr)
}

/// 仅在统一内存设备上、数据来自池共享缓冲或是**完整对齐的页**时，返回一个借用这段内存的
/// autoreleased `MTLBuffer`（不归调用方所有）；返回 nil 表示走拷贝的回退路径。
///
/// 对 `MetalResourcePool` 已按页补齐分配的线性纹理（例如 `6000×600` BGRA8 = `14,400,000` 字节，
/// 逻辑长度非 `16384` 整数倍但底层 `MTLBuffer` 已页对齐分配），同设备直接零开销复用原 `MTLBuffer`，
/// 跨设备上下文按底层真实页对齐容量零拷贝借用；对外部任意指针绝不越界取整。
///
/// # Safety
///
/// `device` 是存活的 `id<MTLDevice>`；`data` 指向至少 `bytes` 个可读字节，并且在所有
/// 已编码的工作完成前保持有效。GPU 写入时，该内存必须可写并由 GPU 独占。调用方持有一个自动释放池。
pub unsafe fn borrow_shared_buffer(
    device: MetalObject,
    data: *const c_void,
    bytes: usize,
) -> MetalObject {
    if cfg!(not(target_vendor = "apple")) || device.is_null() || data.is_null() || bytes == 0 {
        return core::ptr::null_mut();
    }
    let mut effective_bytes = bytes;
    if let Some(entry) = lookup_pool_shared_buffer(data.addr()) {
        if bytes <= entry.capacity {
            if entry.device_addr == device.addr() {
                let raw_buf = entry.buffer_addr as MetalObject;
                // SAFETY: `raw_buf` 在 `MetalResourcePool` 存活期间有效；`retain` 返回 +1 引用。
                let retained: MetalObject = unsafe { send(raw_buf, sel!("retain"), ()) };
                // SAFETY: `retained` 是刚获取的 +1 引用，交给当前自动释放池管理生命周期。
                let _: MetalObject = unsafe { send(retained, sel!("autorelease"), ()) };
                if pano_core::profile::profile_enabled() {
                    use std::io::Write;
                    let _ = writeln!(std::io::stderr(), "PANO_SHARED_BUFFER\t{bytes}");
                }
                return retained;
            }
            let page = page_size();
            if page > 0 {
                let padded = bytes.div_ceil(page).saturating_mul(page);
                if padded <= entry.capacity {
                    effective_bytes = padded;
                }
            }
        }
    }

    let page = page_size();
    if page == 0 || data.addr() % page != 0 || effective_bytes % page != 0 {
        return core::ptr::null_mut();
    }
    // SAFETY: `device` 是存活的 MTLDevice；`hasUnifiedMemory` 返回 BOOL。
    let unified = unsafe { send(device, sel!("hasUnifiedMemory"), ()) };
    if !truthy(unified) {
        return core::ptr::null_mut();
    }
    // SAFETY: 调用方（或池注册表）保证 `data` 覆盖 `effective_bytes` 字节且活到工作完成；
    // options 为 0（shared），deallocator 为 nil（不接管内存）；返回 +1 的 MTLBuffer 或 nil。
    let buffer: MetalObject = unsafe {
        send(
            device,
            sel!("newBufferWithBytesNoCopy:length:options:deallocator:"),
            (
                data.cast_mut(),
                effective_bytes,
                0_usize,
                core::ptr::null_mut::<c_void>(),
            ),
        )
    };
    if !buffer.is_null() {
        // SAFETY: `buffer` 是刚得到的 +1 引用，交给当前自动释放池。
        let _: MetalObject = unsafe { send(buffer, sel!("autorelease"), ()) };
        if pano_core::profile::profile_enabled() {
            use std::io::Write;
            // 诊断输出失败不影响处理结果，忽略写入错误。
            let _ = writeln!(std::io::stderr(), "PANO_SHARED_BUFFER\t{bytes}");
        }
    }
    buffer
}

/// 映射的 shared 缓冲。
#[derive(Clone, Copy, Debug)]
pub struct MappedBuffer {
    /// `id<MTLBuffer>`，归缓存所有。
    pub buffer: MetalObject,
    /// shared 存储的可写首地址。
    pub contents: *mut c_void,
}

#[derive(Debug)]
struct CachedTexture {
    object: Retained,
    descriptor: TextureDescriptor,
}

#[derive(Debug)]
struct CachedBuffer {
    object: Retained,
    capacity: usize,
}

/// 按槽位复用的纹理与缓冲。
///
/// # Invariants
///
/// `device` 为空，或持有一份存活 `id<MTLDevice>` 的引用。
#[derive(Debug)]
pub struct MetalResourceCache {
    device: Retained,
    textures: BTreeMap<String, CachedTexture>,
    buffers: BTreeMap<String, CachedBuffer>,
}

// SAFETY: 缓存里只有 Metal 设备、纹理与缓冲，它们的引用计数操作是线程安全的；所有访问都经
// `&mut self`，因而是串行的。
unsafe impl Send for MetalResourceCache {}

/// 在 `device` 上按描述建一张纹理。返回 +1 引用或 nil。
///
/// # Safety
///
/// `device` 是存活的 `id<MTLDevice>`；调用方持有一个自动释放池。
pub(crate) unsafe fn create_texture(
    device: MetalObject,
    descriptor: &TextureDescriptor,
) -> MetalObject {
    let descriptor_class = class(c"MTLTextureDescriptor");
    if descriptor_class.is_null() {
        return core::ptr::null_mut();
    }
    // SAFETY: `MTLTextureDescriptor` 响应该类方法；参数依次是 NSUInteger×3 与 BOOL，返回
    // autoreleased 描述符。
    let handle: MetalObject = unsafe {
        send(
            descriptor_class,
            sel!("texture2DDescriptorWithPixelFormat:width:height:mipmapped:"),
            (
                descriptor.pixel_format,
                descriptor.width,
                descriptor.height,
                no(),
            ),
        )
    };
    if handle.is_null() {
        return core::ptr::null_mut();
    }
    // SAFETY: `handle` 存活；`setUsage:` 接受 NSUInteger。
    unsafe { send::<(), _>(handle, sel!("setUsage:"), (descriptor.usage,)) };
    // SAFETY: `handle` 存活；`setStorageMode:` 接受 NSUInteger。
    unsafe { send::<(), _>(handle, sel!("setStorageMode:"), (descriptor.storage_mode,)) };
    // SAFETY: `device` 存活；返回 +1 的纹理或 nil。
    unsafe { send(device, sel!("newTextureWithDescriptor:"), (handle,)) }
}

impl MetalResourceCache {
    /// 用上下文的设备建一个空缓存。上下文未就绪时缓存的每个入口都返回 not ready。
    #[must_use]
    pub fn new(context: &MetalContext) -> Self {
        let device = context.device();
        let mut retained = Retained::null();
        if !device.is_null() {
            // SAFETY: `device` 是上下文持有的存活 MTLDevice；`retain` 返回接收者本身。
            let object: MetalObject = unsafe { send(device, sel!("retain"), ()) };
            // SAFETY: 刚 retain 的那份引用转交给缓存。
            unsafe { retained.reset(object) };
        }
        // INVARIANT: `retained` 为空或持有设备的一份引用。
        Self {
            device: retained,
            textures: BTreeMap::new(),
            buffers: BTreeMap::new(),
        }
    }

    fn device(&self) -> Result<MetalObject> {
        let device = self.device.get();
        if device.is_null() {
            return Err(platform_error(ErrorCode::NotReady, "Metal 设备尚未就绪"));
        }
        Ok(device)
    }

    /// 取一张纹理。描述符与缓存中的完全一致时复用，否则重建。返回的对象归缓存所有。
    ///
    /// # Errors
    ///
    /// 设备未就绪、尺寸为零或分配失败时返回错误。
    pub fn texture(&mut self, slot: &str, descriptor: &TextureDescriptor) -> Result<MetalObject> {
        let device = self.device()?;
        if descriptor.width == 0 || descriptor.height == 0 {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                format!("纹理槽位 {slot} 的尺寸为零"),
            ));
        }
        // 描述符必须**完全一致**才复用：更大的纹理不能当小纹理用，采样坐标会错。
        if let Some(existing) = self.textures.get(slot) {
            if !existing.object.get().is_null() && existing.descriptor == *descriptor {
                return Ok(existing.object.get());
            }
        }

        let _pool = crate::objc_runtime::AutoreleasePool::new();
        // SAFETY: `device` 由类型不变量保证存活；当前持有自动释放池。
        let created = unsafe { create_texture(device, descriptor) };
        if created.is_null() {
            return Err(platform_error(
                ErrorCode::InsufficientMemory,
                format!("Metal 无法分配纹理槽位 {slot}"),
            ));
        }
        // SAFETY: `create_texture` 返回 +1 引用，转交给缓存；旧对象（若有）随替换释放。
        let object = unsafe { Retained::adopt(created) };
        self.textures.insert(
            slot.to_owned(),
            CachedTexture {
                object,
                descriptor: *descriptor,
            },
        );
        Ok(created)
    }

    /// 取一个至少 `required_size` 字节的 shared 缓冲。够大就复用，不缩小。
    ///
    /// # Errors
    ///
    /// 设备未就绪、大小为零、分配失败或缓冲没有 contents 时返回错误。
    pub fn buffer(&mut self, slot: &str, required_size: usize) -> Result<MappedBuffer> {
        let device = self.device()?;
        if required_size == 0 {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                format!("缓冲槽位不接受零字节：{slot}"),
            ));
        }
        // 缓冲够大就复用——它没有几何，只有容量。
        let reusable = self.buffers.get(slot).is_some_and(|existing| {
            !existing.object.get().is_null() && existing.capacity >= required_size
        });
        if !reusable {
            // SAFETY: `device` 存活；参数是 NSUInteger 长度与 options，返回 +1 的 MTLBuffer
            // 或 nil。
            let created: MetalObject = unsafe {
                send(
                    device,
                    sel!("newBufferWithLength:options:"),
                    (required_size, STORAGE_MODE_SHARED),
                )
            };
            if created.is_null() {
                return Err(platform_error(
                    ErrorCode::InsufficientMemory,
                    format!("Metal 无法分配缓冲槽位 {slot}"),
                ));
            }
            // SAFETY: `new…` 方法返回的 +1 引用转交给缓存；旧对象随替换释放。
            let object = unsafe { Retained::adopt(created) };
            self.buffers.insert(
                slot.to_owned(),
                CachedBuffer {
                    object,
                    capacity: required_size,
                },
            );
        }
        let buffer = self
            .buffers
            .get(slot)
            .map_or(core::ptr::null_mut(), |entry| entry.object.get());
        // SAFETY: `buffer` 是缓存持有的 MTLBuffer；`contents` 返回 shared 存储的首地址。
        let contents: *mut c_void = unsafe { send(buffer, sel!("contents"), ()) };
        if contents.is_null() {
            return Err(platform_error(
                ErrorCode::InternalError,
                format!("shared 缓冲没有可写的 contents：{slot}"),
            ));
        }
        Ok(MappedBuffer { buffer, contents })
    }

    /// 取缓冲并写入内容。
    ///
    /// # Errors
    ///
    /// 数据为空或取缓冲失败时返回错误。
    pub fn upload_buffer(&mut self, slot: &str, bytes: &[u8]) -> Status {
        let mapped = self.buffer(slot, bytes.len())?;
        // SAFETY: `contents` 至少有 `bytes.len()` 个可写字节（缓冲容量不小于它）；两段内存
        // 不重叠。
        unsafe {
            core::ptr::copy_nonoverlapping(bytes.as_ptr(), mapped.contents.cast(), bytes.len());
        };
        Ok(())
    }

    /// 取纹理并整幅写入。usage 固定为 shaderRead——上传目标就是给着色器读的。
    ///
    /// # Errors
    ///
    /// 数据为空、行跨度为零或取纹理失败时返回错误。
    ///
    /// # Safety
    ///
    /// `bytes` 为空，或指向至少 `bytes_per_row × (height − 1)` 加一行像素字节的可读内存。
    pub unsafe fn upload_texture(
        &mut self,
        slot: &str,
        width: usize,
        height: usize,
        pixel_format: usize,
        bytes: *const c_void,
        bytes_per_row: usize,
    ) -> Result<MetalObject> {
        if bytes.is_null() || bytes_per_row == 0 {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                format!("纹理上传缺少数据：{slot}"),
            ));
        }
        let descriptor = TextureDescriptor {
            width,
            height,
            pixel_format,
            usage: TEXTURE_USAGE_SHADER_READ,
            storage_mode: STORAGE_MODE_SHARED,
        };
        let handle = self.texture(slot, &descriptor)?;
        let region = region_2d(width, height);
        // SAFETY: `handle` 是缓存持有的 shared 纹理；调用方保证 `bytes` 覆盖整块区域。
        unsafe {
            send::<(), _>(
                handle,
                sel!("replaceRegion:mipmapLevel:withBytes:bytesPerRow:"),
                (region, 0_usize, bytes, bytes_per_row),
            );
        };
        Ok(handle)
    }

    /// 释放全部纹理与缓冲。
    pub fn clear(&mut self) {
        self.textures.clear();
        self.buffers.clear();
    }

    /// 已缓存的纹理数。
    #[must_use]
    pub fn texture_count(&self) -> usize {
        self.textures.len()
    }

    /// 已缓存的缓冲数。
    #[must_use]
    pub fn buffer_count(&self) -> usize {
        self.buffers.len()
    }
}

impl Drop for MetalResourceCache {
    fn drop(&mut self) {
        // 先放纹理与缓冲，再放设备。
        self.clear();
    }
}
