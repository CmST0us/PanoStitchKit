// SPDX-License-Identifier: LicenseRef-Proprietary

//! GPU 侧的原生纹理帧、它的有界池，以及与 host 之间的搬运。
//!
//! 池按**像素格式**参数化，不是每种格式抄一份。旧实现有两个结构完全相同的池（`BGRA8Unorm`
//! 三槽、`RGBA16Float` 两槽），连空闲判定与失败闭合的逻辑都逐字重复。这里只有一份。
//!
//! ## 池为什么是有界的，以及为什么槽满时失败
//!
//! 这些纹理是 storage private 的 GPU 资源，下游可能还在采样。池满时**失败闭合**：既不覆盖
//! 仍在使用的纹理，也不临时扩容。覆盖会让一个仍被采样的纹理变成另一帧的内容——不报错，只
//! 是画面错。临时扩容会把"下游没有及时释放"从一个可见的错误变成静默的内存增长。
//!
//! 槽的空闲判定是 **lease 的引用计数为 1**，即只有池自己持有。拿到 frame 的人只要还留着
//! 它，那个槽就不会被回收。
//!
//! ## 搬运的行对齐是**保守的**，而且在实测设备上不承重
//!
//! host ↔ 纹理经共享 staging buffer，行跨度按
//! `max(256, minimumLinearTextureAlignmentForPixelFormat:)` 补齐——与旧实现逐字一致。Apple
//! M1 Max 上这个查询一律返回 16，恒小于 256 的下限；把跨度改成完全不对齐的行长，上传再读回
//! 仍然逐字节相同。保留这个写法是因为迁移期的规则是逐字搬运，而且它是安全的方向。
//!
//! ## 读回不返回拥有内存的图像类型
//!
//! 流水线里这些纹理本该留在 GPU 上，读回只在对照与调试时发生，内存从哪来由调用方决定。

use std::sync::Arc;

use pano_core::{ErrorCode, Result, Status};

use crate::context::MetalContext;
use crate::objc_runtime::{
    AutoreleasePool, MetalObject, MtlOrigin, MtlSize, Retained, class, no, platform_error, sel,
    send,
};
use crate::render_pass::commit_and_wait;
use crate::resource_cache::{
    MetalResourceCache, STORAGE_MODE_PRIVATE, TEXTURE_USAGE_RENDER_TARGET,
    TEXTURE_USAGE_SHADER_READ, TEXTURE_USAGE_SHADER_WRITE,
};

/// 池支持的像素格式。取值就是 `MTLPixelFormat` 的枚举值。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum NativePixelFormat {
    /// `MTLPixelFormatBGRA8Unorm`。
    #[default]
    Bgra8Unorm = 80,
    /// `MTLPixelFormatRGBA16Float`。
    Rgba16Float = 115,
}

impl NativePixelFormat {
    /// `MTLPixelFormat` 的数值。
    #[must_use]
    pub const fn value(self) -> usize {
        self as usize
    }

    /// 每像素字节数。搬运的行长由它决定，取错了整行错位。
    #[must_use]
    pub const fn bytes_per_pixel(self) -> usize {
        match self {
            Self::Rgba16Float => 8,
            Self::Bgra8Unorm => 4,
        }
    }
}

// 旧实现的两个池各有自己的默认容量：BGRA 三槽（一条 MRT 加一个在途帧），RGBA16Float 两槽。
const fn default_capacity(format: NativePixelFormat) -> usize {
    match format {
        NativePixelFormat::Rgba16Float => 2,
        NativePixelFormat::Bgra8Unorm => 3,
    }
}

// Metal 的线性纹理起始地址至少要 256 对齐；设备可能要求更严。
const MINIMUM_ALIGNMENT: usize = 256;

// 向设备查这块格式的线性对齐，再与 256 取大。
fn linear_alignment(device: MetalObject, format: NativePixelFormat) -> usize {
    // SAFETY: `device` 为 nil 或上下文持有的 MTLDevice；参数与返回值都是 NSUInteger。
    let reported: usize = unsafe {
        send(
            device,
            sel!("minimumLinearTextureAlignmentForPixelFormat:"),
            (format.value(),),
        )
    };
    MINIMUM_ALIGNMENT.max(reported)
}

fn align_up(value: usize, to: usize) -> Option<usize> {
    value.checked_add(to - 1)?.checked_div(to)?.checked_mul(to)
}

/// 池里的一张纹理。持有 lease；析构后槽才可能被回收。
#[derive(Clone, Debug)]
pub struct NativeFrame {
    texture: MetalObject,
    width: usize,
    height: usize,
    format: NativePixelFormat,
    lease: Option<Arc<u8>>,
}

impl Default for NativeFrame {
    fn default() -> Self {
        Self {
            texture: core::ptr::null_mut(),
            width: 0,
            height: 0,
            format: NativePixelFormat::default(),
            lease: None,
        }
    }
}

// SAFETY: frame 只是一个句柄：纹理归池所有，向它发消息的入口都是 `unsafe` 的并要求池仍然
// 存活；lease 是 `Arc`。
unsafe impl Send for NativeFrame {}
// SAFETY: 同上，frame 没有内部可变性。
unsafe impl Sync for NativeFrame {}

impl NativeFrame {
    /// `id<MTLTexture>`，归池所有。
    #[must_use]
    pub fn texture(&self) -> MetalObject {
        self.texture
    }

    /// 宽。
    #[must_use]
    pub fn width(&self) -> usize {
        self.width
    }

    /// 高。
    #[must_use]
    pub fn height(&self) -> usize {
        self.height
    }

    /// 像素格式。
    #[must_use]
    pub fn format(&self) -> NativePixelFormat {
        self.format
    }

    /// 持有纹理与租约。
    #[must_use]
    pub fn valid(&self) -> bool {
        !self.texture.is_null() && self.lease.is_some()
    }
}

#[derive(Debug)]
struct Slot {
    texture: Retained,
    width: usize,
    height: usize,
    // 只有池自己持有时（strong_count == 1）这个槽才算空闲。
    lease: Option<Arc<u8>>,
}

impl Slot {
    fn free(&self) -> bool {
        !self.texture.get().is_null()
            && self
                .lease
                .as_ref()
                .is_some_and(|lease| Arc::strong_count(lease) == 1)
    }
}

/// 原生纹理的有界池。
#[derive(Debug)]
pub struct NativeTexturePool {
    context: MetalContext,
    format: NativePixelFormat,
    capacity: usize,
    acquired: bool,
    slots: Vec<Slot>,
}

// SAFETY: 池只持有纹理的引用计数；所有可变访问都经 `&mut self`，因而是串行的。Metal 纹理
// 可以在任意线程上释放。
unsafe impl Send for NativeTexturePool {}

impl NativeTexturePool {
    /// 引用上下文（共享句柄）。默认容量随格式：`BGRA8Unorm` 三槽、`RGBA16Float` 两槽，与旧实现
    /// 的两个池一致。
    #[must_use]
    pub fn new(context: &MetalContext, format: NativePixelFormat) -> Self {
        Self {
            context: context.clone(),
            format,
            capacity: default_capacity(format),
            acquired: false,
            slots: Vec::new(),
        }
    }

    /// 像素格式。
    #[must_use]
    pub fn format(&self) -> NativePixelFormat {
        self.format
    }

    /// 设定容量。**只能在取出第一张之前**设定：中途改容量会让"槽满"的含义在一次运行里前后
    /// 不同，那种时序相关的错误极难复现。
    ///
    /// 这里接受 1..64，比旧实现的 {3, 4} 宽——那不是设备约束，是**流水线的策略**，属于会话
    /// 外观，不属于这个 provider 原语。
    ///
    /// # Errors
    ///
    /// 容量越界或已经取出过纹理时返回 invalid argument。
    pub fn set_capacity(&mut self, capacity: usize) -> Status {
        if capacity == 0 || capacity > 64 {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "纹理池的容量必须在 1..64 之间",
            ));
        }
        if self.acquired {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "纹理池的容量只能在取出第一张之前设定",
            ));
        }
        self.capacity = capacity;
        Ok(())
    }

    /// 容量。
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// 已创建的槽数。
    #[must_use]
    pub fn slot_count(&self) -> usize {
        self.slots.len()
    }

    /// 被调用方持有的槽数。
    #[must_use]
    pub fn in_use_count(&self) -> usize {
        self.slots
            .iter()
            .filter(|slot| {
                slot.lease
                    .as_ref()
                    .is_some_and(|lease| Arc::strong_count(lease) > 1)
            })
            .count()
    }

    fn create_texture(&self, device: MetalObject, width: usize, height: usize) -> MetalObject {
        let descriptor_class = class(c"MTLTextureDescriptor");
        if descriptor_class.is_null() {
            return core::ptr::null_mut();
        }
        // SAFETY: `MTLTextureDescriptor` 响应该类方法；参数是 NSUInteger×3 与 BOOL，返回
        // autoreleased 描述符。
        let descriptor: MetalObject = unsafe {
            send(
                descriptor_class,
                sel!("texture2DDescriptorWithPixelFormat:width:height:mipmapped:"),
                (self.format.value(), width, height, no()),
            )
        };
        if descriptor.is_null() {
            return core::ptr::null_mut();
        }
        // SAFETY: `descriptor` 存活；`setUsage:` 接受 NSUInteger。
        unsafe {
            send::<(), _>(
                descriptor,
                sel!("setUsage:"),
                (TEXTURE_USAGE_SHADER_READ
                    | TEXTURE_USAGE_SHADER_WRITE
                    | TEXTURE_USAGE_RENDER_TARGET,),
            );
        };
        // private：这些是 GPU 侧资源，CPU 访问一律经 staging buffer。
        // SAFETY: `descriptor` 存活；`setStorageMode:` 接受 NSUInteger。
        unsafe { send::<(), _>(descriptor, sel!("setStorageMode:"), (STORAGE_MODE_PRIVATE,)) };
        // SAFETY: `device` 是上下文持有的 MTLDevice；返回 +1 的纹理或 nil。
        unsafe { send(device, sel!("newTextureWithDescriptor:"), (descriptor,)) }
    }

    /// 取一张**未初始化**的纹理。尺寸相同的空闲槽优先复用；没有相同尺寸时复用任一空闲槽
    /// 并重建纹理；全部占用且已达容量时返回 out of bounds。
    ///
    /// # Errors
    ///
    /// 尺寸为空或超过 u32、上下文未就绪、池已满或分配失败时返回错误。
    pub fn acquire(&mut self, width: usize, height: usize) -> Result<NativeFrame> {
        const MAX_EXTENT: usize = u32::MAX as usize;
        if width == 0
            || height == 0
            || width > MAX_EXTENT
            || height > MAX_EXTENT
            || width.checked_mul(height).is_none()
        {
            return Err(platform_error(
                ErrorCode::OutOfBounds,
                "原生输出尺寸为空、溢出或超过 uint32",
            ));
        }
        let device = self.context.device();
        if device.is_null() {
            return Err(platform_error(ErrorCode::NotReady, "Metal 上下文尚未就绪"));
        }
        let _pool = AutoreleasePool::new();

        // 先找尺寸相同的空闲槽；没有就用任一空闲槽重建。
        let mut reusable = None;
        for (index, slot) in self.slots.iter().enumerate() {
            if !slot.free() {
                continue;
            }
            if slot.width == width && slot.height == height {
                reusable = Some(index);
                break;
            }
            if reusable.is_none() {
                reusable = Some(index);
            }
        }

        if reusable.is_none() && self.slots.len() >= self.capacity {
            // 失败闭合。不覆盖仍在使用的纹理，也不临时扩容。
            return Err(platform_error(
                ErrorCode::OutOfBounds,
                "纹理池的槽全部被占用；请先释放旧 frame",
            ));
        }

        let index = match reusable {
            None => {
                let created = self.create_texture(device, width, height);
                if created.is_null() {
                    return Err(platform_error(
                        ErrorCode::IoError,
                        "Metal 无法分配原生输出纹理",
                    ));
                }
                self.slots.push(Slot {
                    // SAFETY: `newTextureWithDescriptor:` 返回 +1 引用，转交给槽。
                    texture: unsafe { Retained::adopt(created) },
                    width,
                    height,
                    lease: Some(Arc::new(0)),
                });
                self.slots.len() - 1
            }
            Some(index) => {
                let resize = self
                    .slots
                    .get(index)
                    .is_some_and(|slot| slot.width != width || slot.height != height);
                if resize {
                    let created = self.create_texture(device, width, height);
                    if created.is_null() {
                        return Err(platform_error(
                            ErrorCode::IoError,
                            "Metal 无法重建原生输出纹理",
                        ));
                    }
                    if let Some(slot) = self.slots.get_mut(index) {
                        // SAFETY: `newTextureWithDescriptor:` 返回 +1 引用，转交给槽；旧纹理
                        // 随之释放。
                        unsafe { slot.texture.reset(created) };
                        slot.width = width;
                        slot.height = height;
                    }
                }
                index
            }
        };

        self.acquired = true;
        let slot = self
            .slots
            .get(index)
            .ok_or_else(|| platform_error(ErrorCode::InternalError, "纹理池的槽下标越界"))?;
        Ok(NativeFrame {
            texture: slot.texture.get(),
            width: slot.width,
            height: slot.height,
            format: self.format,
            lease: slot.lease.clone(),
        })
    }

    /// 释放全部槽。
    ///
    /// # Safety
    ///
    /// 仍被持有的 frame 之后会变成悬垂：调用方保证之后不再把这个池发出的任何 frame 交给
    /// 会向其纹理发消息的入口。
    pub unsafe fn clear(&mut self) {
        self.slots.clear();
        self.acquired = false;
    }
}

/// 传输计数。两个方向、两种格式分开记：一次多余的读回与一次多余的上传在性能上的含义不同，
/// 合并成一个数字就看不出是哪边。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NativeTransferCounters {
    /// BGRA 读回次数。
    pub bgra_readbacks: usize,
    /// BGRA 上传次数。
    pub bgra_uploads: usize,
    /// `RGBA16Float` 读回次数。
    pub rgba16_float_readbacks: usize,
    /// `RGBA16Float` 上传次数。
    pub rgba16_float_uploads: usize,
}

fn check_frame(frame: &NativeFrame) -> Status {
    if !frame.valid() {
        return Err(platform_error(
            ErrorCode::InvalidArgument,
            "原生 frame 无效或已被释放",
        ));
    }
    Ok(())
}

/// `stride × (height − 1) + row` 不溢出时的值。
fn required_bytes(stride: usize, height: usize, row: usize) -> Option<usize> {
    stride.checked_mul(height.checked_sub(1)?)?.checked_add(row)
}

/// 把纹理按它自己的格式读回调用方给的缓冲。行长是 `width × bytes_per_pixel(format)`。
///
/// # Errors
///
/// frame 无效、目标缓冲装不下、staging 分配或 GPU 执行失败时返回错误。
///
/// # Safety
///
/// `frame` 来自一个仍然存活、且自那以后没有被 [`NativeTexturePool::clear`] 的池，池所在的
/// 上下文就是 `context`。
pub unsafe fn read_back_native_frame(
    context: &MetalContext,
    cache: &mut MetalResourceCache,
    frame: &NativeFrame,
    destination: &mut [u8],
    destination_row_stride: usize,
    counters: &mut NativeTransferCounters,
) -> Status {
    check_frame(frame)?;
    let row_bytes = frame
        .width()
        .checked_mul(frame.format().bytes_per_pixel())
        .ok_or_else(|| platform_error(ErrorCode::OutOfBounds, "读回的目标缓冲装不下这一帧"))?;
    if destination_row_stride < row_bytes
        || required_bytes(destination_row_stride, frame.height(), row_bytes)
            .is_none_or(|required| destination.len() < required)
    {
        return Err(platform_error(
            ErrorCode::OutOfBounds,
            "读回的目标缓冲装不下这一帧",
        ));
    }
    let _pool = AutoreleasePool::new();
    let stride = align_up(
        row_bytes,
        linear_alignment(context.device(), frame.format()),
    );
    let length = stride.and_then(|stride| stride.checked_mul(frame.height()));
    let (Some(stride), Some(length)) = (stride, length) else {
        return Err(platform_error(
            ErrorCode::OutOfBounds,
            "读回的 staging 字节数溢出",
        ));
    };
    // 两种格式各用一个 staging 槽。共用一个槽**也是正确的**——缓冲"够大就复用、不缩小"。
    // 分开是**内存占用**的考虑：共用时小格式那条会一直占着大格式撑出来的那块。
    let staging = cache.buffer(
        if frame.format() == NativePixelFormat::Rgba16Float {
            "native_rgba16f.readback"
        } else {
            "native_bgra.readback"
        },
        length,
    )?;

    // SAFETY: 命令队列为 nil 或上下文持有的 MTLCommandQueue；返回 autoreleased 命令缓冲。
    let command: MetalObject = unsafe { send(context.command_queue(), sel!("commandBuffer"), ()) };
    if command.is_null() {
        return Err(platform_error(
            ErrorCode::IoError,
            "无法创建原生读回的命令缓冲",
        ));
    }
    // SAFETY: `command` 存活；返回 autoreleased blit encoder 或 nil。
    let encoder: MetalObject = unsafe { send(command, sel!("blitCommandEncoder"), ()) };
    if encoder.is_null() {
        return Err(platform_error(
            ErrorCode::IoError,
            "无法创建原生读回的 blit encoder",
        ));
    }
    let origin = MtlOrigin { x: 0, y: 0, z: 0 };
    let size = MtlSize {
        width: frame.width(),
        height: frame.height(),
        depth: 1,
    };
    // SAFETY: 调用方保证 frame 的纹理存活；staging 缓冲有 `length` 字节，正好容纳
    // `stride × height`；参数类型与该 blit 消息的声明逐一一致。
    unsafe {
        send::<(), _>(
            encoder,
            sel!(
                "copyFromTexture:sourceSlice:sourceLevel:sourceOrigin:sourceSize:toBuffer:destinationOffset:destinationBytesPerRow:destinationBytesPerImage:"
            ),
            (
                frame.texture(),
                0_usize,
                0_usize,
                origin,
                size,
                staging.buffer,
                0_usize,
                stride,
                length,
            ),
        );
    };
    // SAFETY: `encoder` 存活；`endEncoding` 无返回值。
    unsafe { send::<(), _>(encoder, sel!("endEncoding"), ()) };
    // SAFETY: `command` 是刚创建、尚未提交的命令缓冲。
    unsafe { commit_and_wait(command, "原生纹理线性读回") }?;

    // SAFETY: staging 是 shared 缓冲，`contents` 至少有 `length` 字节；GPU 已完成写入，
    // 此后到函数返回之前没有其他访问者。
    let staged = unsafe { core::slice::from_raw_parts(staging.contents.cast::<u8>(), length) };
    for y in 0..frame.height() {
        let source = staged
            .get(y * stride..)
            .and_then(|tail| tail.get(..row_bytes));
        let target = destination
            .get_mut(y * destination_row_stride..)
            .and_then(|tail| tail.get_mut(..row_bytes));
        let (Some(source), Some(target)) = (source, target) else {
            return Err(platform_error(
                ErrorCode::OutOfBounds,
                "读回的目标缓冲装不下这一帧",
            ));
        };
        target.copy_from_slice(source);
    }
    if frame.format() == NativePixelFormat::Rgba16Float {
        counters.rgba16_float_readbacks += 1;
    } else {
        counters.bgra_readbacks += 1;
    }
    Ok(())
}

/// 把 host 字节上传成池里的一张纹理。源的格式必须与池的格式一致。
///
/// # Errors
///
/// 源缓冲与尺寸/跨度不符、池已满、staging 分配或 GPU 执行失败时返回错误。
#[expect(clippy::too_many_arguments, reason = "与 C++ 入口的参数逐一对应")]
pub fn upload_native_frame(
    context: &MetalContext,
    cache: &mut MetalResourceCache,
    pool: &mut NativeTexturePool,
    source: &[u8],
    width: usize,
    height: usize,
    source_row_stride: usize,
    counters: &mut NativeTransferCounters,
) -> Result<NativeFrame> {
    let row_bytes = width.checked_mul(pool.format().bytes_per_pixel());
    let valid = row_bytes.is_some_and(|row| {
        width != 0
            && height != 0
            && source_row_stride >= row
            && required_bytes(source_row_stride, height, row)
                .is_some_and(|required| source.len() >= required)
    });
    let (true, Some(row_bytes)) = (valid, row_bytes) else {
        return Err(platform_error(
            ErrorCode::OutOfBounds,
            "上传的源缓冲与声明的尺寸/跨度不符",
        ));
    };
    let acquired = pool.acquire(width, height)?;

    let _pool = AutoreleasePool::new();
    let stride = align_up(row_bytes, linear_alignment(context.device(), pool.format()));
    let length = stride.and_then(|stride| stride.checked_mul(height));
    let (Some(stride), Some(length)) = (stride, length) else {
        return Err(platform_error(
            ErrorCode::OutOfBounds,
            "上传的 staging 字节数溢出",
        ));
    };
    let staging = cache.buffer(
        if pool.format() == NativePixelFormat::Rgba16Float {
            "native_rgba16f.upload"
        } else {
            "native_bgra.upload"
        },
        length,
    )?;
    // SAFETY: staging 是 shared 缓冲，`contents` 至少有 `length` 字节；GPU 尚未引用它，此后到
    // 编码之前没有其他访问者。
    let staged = unsafe { core::slice::from_raw_parts_mut(staging.contents.cast::<u8>(), length) };
    for y in 0..height {
        let row = source
            .get(y * source_row_stride..)
            .and_then(|tail| tail.get(..row_bytes));
        let target = staged
            .get_mut(y * stride..)
            .and_then(|tail| tail.get_mut(..row_bytes));
        let (Some(row), Some(target)) = (row, target) else {
            return Err(platform_error(
                ErrorCode::OutOfBounds,
                "上传的源缓冲与声明的尺寸/跨度不符",
            ));
        };
        target.copy_from_slice(row);
    }

    // SAFETY: 命令队列为 nil 或上下文持有的 MTLCommandQueue；返回 autoreleased 命令缓冲。
    let command: MetalObject = unsafe { send(context.command_queue(), sel!("commandBuffer"), ()) };
    if command.is_null() {
        return Err(platform_error(
            ErrorCode::IoError,
            "无法创建原生上传的命令缓冲",
        ));
    }
    // SAFETY: `command` 存活；返回 autoreleased blit encoder 或 nil。
    let encoder: MetalObject = unsafe { send(command, sel!("blitCommandEncoder"), ()) };
    if encoder.is_null() {
        return Err(platform_error(
            ErrorCode::IoError,
            "无法创建原生上传的 blit encoder",
        ));
    }
    let origin = MtlOrigin { x: 0, y: 0, z: 0 };
    let size = MtlSize {
        width,
        height,
        depth: 1,
    };
    // SAFETY: staging 缓冲有 `length` 字节；目标纹理刚从池中取出，存活且尺寸为
    // `width × height`；参数类型与该 blit 消息的声明逐一一致。
    unsafe {
        send::<(), _>(
            encoder,
            sel!(
                "copyFromBuffer:sourceOffset:sourceBytesPerRow:sourceBytesPerImage:sourceSize:toTexture:destinationSlice:destinationLevel:destinationOrigin:"
            ),
            (
                staging.buffer,
                0_usize,
                stride,
                length,
                size,
                acquired.texture(),
                0_usize,
                0_usize,
                origin,
            ),
        );
    };
    // SAFETY: `encoder` 存活；`endEncoding` 无返回值。
    unsafe { send::<(), _>(encoder, sel!("endEncoding"), ()) };
    // SAFETY: `command` 是刚创建、尚未提交的命令缓冲。
    unsafe { commit_and_wait(command, "原生纹理线性上传") }?;
    if pool.format() == NativePixelFormat::Rgba16Float {
        counters.rgba16_float_uploads += 1;
    } else {
        counters.bgra_uploads += 1;
    }
    Ok(acquired)
}
