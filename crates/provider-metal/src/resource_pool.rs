// SPDX-License-Identifier: LicenseRef-Proprietary

//! Metal 资源域：按租约管理的纹理与缓冲。
//!
//! 与 [`crate::resource_cache::MetalResourceCache`] 是**两件事**，不要混。那个是按**槽位名**
//! 缓存的渲染中间纹理——同一个名字每帧复用同一张。这里是按 `AllocationId` 发租约的资源
//! 池：谁持有、什么时候能读、复用后旧持有者是否失效，全部由租约机制回答。渲染中间量用
//! 前者，跨 stage 传递的面用后者。
//!
//! 默认纹理不可映射，回读必须显式计数。[`MetalResourcePool::set_linear_image_limit`] 可在
//! 创建会话前为小型 `RGBA8` / `RG32Float` 图像启用 shared `MTLBuffer` backing，只有这些真实
//! 共享内存的纹理视图声明 hostMappable，不会在映射时暗中复制。
//!
//! ## 半平面（P010）是**两张纹理**，不是一张
//!
//! `MTLTextureType2D` 只有一个像素格式，而 P010 的 Y 是 `R16Unorm` 全分辨率、`CbCr` 是
//! `RG16Unorm` 半分辨率——没有哪个单一格式能同时表达两者。Apple 自己那条路
//! （`CVMetalTextureCacheCreateTextureFromImage`）也是按 `planeIndex` 各建一张。所以一个
//! `AllocationId` 下挂**至多两个**原生对象，[`MetalResourcePool::texture_for`] 因此多一个
//! 平面号。
//!
//! 合成一张的诱惑是把 `CbCr` 也按 `R16Unorm` 建、宽度记两倍——那能编过，但采样时
//! `read(gid)` 会把 Cb 当成一个独立纹素，色度整体右移半个块而不报错。
//!
//! 与 C++ 的一处差别：C++ 以裸指针引用设备并要求上下文活得更久；这里创建时对设备发送一次
//! `retain`，让池自己保证设备存活。

use core::any::Any;
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};

use pano_contracts::{
    Access, AllocationId, BufferDescriptor, ChannelOrder, Generation, ImageDescriptor,
    ResourceDescriptor, ResourceDomainId, ResourceOwner, SampleType, TransferFunction,
    WritableLease, image_byte_size,
};
use pano_core::{Error, ErrorCode, Result, Status};

use crate::command_batch::MetalCommandBatch;
use crate::context::{ContextState, MetalContext};
use crate::objc_runtime::{
    AutoreleasePool, MetalObject, PIXEL_FORMAT_BGRA8_UNORM, PIXEL_FORMAT_RG32_FLOAT,
    PIXEL_FORMAT_RGBA8_UNORM, Retained, class, no, platform_error, release, sel, send,
};
use crate::resource_cache::{
    STORAGE_MODE_SHARED, TEXTURE_USAGE_RENDER_TARGET, TEXTURE_USAGE_SHADER_READ,
    TEXTURE_USAGE_SHADER_WRITE, TextureDescriptor,
};

/// Metal 的资源域标识。它与 `domains::HOST` 是两个域，两者之间的每一次搬运都要经过
/// 协商并计入预算。
pub const METAL_DOMAIN: ResourceDomainId = ResourceDomainId::new("metal");

// 纹理可以是渲染目标——这与主机域不同，那边连这一位都不该点。
const TEXTURE_ACCESS: Access = Access::from_bits(
    Access::DEVICE_READ.bits()
        | Access::DEVICE_WRITE.bits()
        | Access::RENDER_TARGET.bits()
        | Access::DEVICE_COPY_SOURCE.bits()
        | Access::DEVICE_COPY_TARGET.bits(),
);
// shared 缓冲有 contents，所以它**可以**声明可映射；纹理不行，见模块文档。
const BUFFER_ACCESS: Access = Access::from_bits(
    Access::DEVICE_READ.bits()
        | Access::DEVICE_WRITE.bits()
        | Access::HOST_MAPPABLE.bits()
        | Access::DEVICE_COPY_SOURCE.bits()
        | Access::DEVICE_COPY_TARGET.bits(),
);

// MTLPixelFormat 的稳定数值。只列这个 provider 真的会分配的几种。
const PIXEL_FORMAT_R8_UNORM: usize = 10;
const PIXEL_FORMAT_RGBA16_FLOAT: usize = 115;
const PIXEL_FORMAT_RGBA8_UNORM_SRGB: usize = 71;
const PIXEL_FORMAT_BGRA8_UNORM_SRGB: usize = 81;
const PIXEL_FORMAT_RGBA32_FLOAT: usize = 125;
// 半平面的两个平面。10-bit P010 用 R16Unorm/RG16Unorm，8-bit NV12 用 R8Unorm/RG8Unorm。
const PIXEL_FORMAT_RG8_UNORM: usize = 30;
const PIXEL_FORMAT_R16_UNORM: usize = 20;
const PIXEL_FORMAT_RG16_UNORM: usize = 60;

fn pixel_format_for(descriptor: &ImageDescriptor) -> Result<usize> {
    if descriptor.is_bgr10a2() {
        return Ok(crate::objc_runtime::PIXEL_FORMAT_BGR10A2_UNORM);
    }
    if descriptor.sample == SampleType::Unorm8 && descriptor.channels == ChannelOrder::R {
        return Ok(PIXEL_FORMAT_R8_UNORM);
    }
    if descriptor.sample == SampleType::Float16 && descriptor.channels == ChannelOrder::Rgba {
        return Ok(PIXEL_FORMAT_RGBA16_FLOAT);
    }
    if descriptor.sample == SampleType::Unorm8
        && (descriptor.channels == ChannelOrder::Rgba || descriptor.channels == ChannelOrder::Bgra)
    {
        // **transfer 决定要不要 sRGB 变体。** 采样时的 EOTF 由硬件做，选错格式不会报错，
        // 只会让整条过渡带的亮度偏掉。
        let srgb = descriptor.color.transfer == TransferFunction::SRgb;
        if descriptor.channels == ChannelOrder::Rgba {
            return Ok(if srgb {
                PIXEL_FORMAT_RGBA8_UNORM_SRGB
            } else {
                PIXEL_FORMAT_RGBA8_UNORM
            });
        }
        return Ok(if srgb {
            PIXEL_FORMAT_BGRA8_UNORM_SRGB
        } else {
            PIXEL_FORMAT_BGRA8_UNORM
        });
    }
    if descriptor.sample == SampleType::Float32 && descriptor.channels == ChannelOrder::Rg {
        return Ok(PIXEL_FORMAT_RG32_FLOAT);
    }
    // RGBA32Float。逐列补偿的因子表用它：三个分量装 Y/Cr/Cb，第四个通道空着。
    //
    // **两通道与四通道要分开列**：因子表是四通道、alpha 表是两通道，用错格式不会报错——
    // 采样时多出来的通道读到 0，表现为某一路补偿整体失效。
    if descriptor.sample == SampleType::Float32 && descriptor.channels == ChannelOrder::Rgba {
        return Ok(PIXEL_FORMAT_RGBA32_FLOAT);
    }
    // 不认识的格式如实拒绝。**不要**退到某个"差不多"的像素格式——那会让颜色悄悄错掉而
    // 没有任何地方报错。
    Err(
        platform_error(ErrorCode::Unsupported, "Metal 池不分配这种像素格式")
            .with("descriptor", descriptor.describe()),
    )
}

// 字节数只有一处算法：`image_byte_size`（Contracts）。**这里按 `sample` 算，不按
// `bits_per_sample`**——unorm16 容器里的 10 bit 样本按 2 字节计。
fn bytes_for(descriptor: &ImageDescriptor) -> u64 {
    image_byte_size(descriptor)
}

// 一张面在这个池里占哪几个平面。交错格式一个，半平面两个。
fn planes_for(
    descriptor: &ImageDescriptor,
    usage: usize,
    storage_mode: usize,
) -> Result<Vec<TextureDescriptor>> {
    if descriptor.channels == ChannelOrder::Yuv420SemiPlanar {
        let (luma_fmt, chroma_fmt) =
            if descriptor.sample == SampleType::Unorm16 && descriptor.bits_per_sample == 10 {
                (PIXEL_FORMAT_R16_UNORM, PIXEL_FORMAT_RG16_UNORM)
            } else if descriptor.sample == SampleType::Unorm8 && descriptor.bits_per_sample == 8 {
                (PIXEL_FORMAT_R8_UNORM, PIXEL_FORMAT_RG8_UNORM)
            } else {
                return Err(platform_error(
                    ErrorCode::Unsupported,
                    "Metal 池的半平面只支持 8-bit NV12 或 10-bit P010",
                )
                .with("descriptor", descriptor.describe()));
            };
        // 色度是半宽半高的样本对。奇数尺寸没有唯一的取整方式，而各处取整不一致的后果是
        // 最后一行或一列错位——那不会报错。
        if descriptor.width % 2 != 0 || descriptor.height % 2 != 0 {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "4:2:0 半平面的宽高都必须是偶数",
            ));
        }
        let luma = TextureDescriptor {
            width: descriptor.width as usize,
            height: descriptor.height as usize,
            pixel_format: luma_fmt,
            usage,
            storage_mode,
        };
        let chroma = TextureDescriptor {
            width: (descriptor.width / 2) as usize,
            height: (descriptor.height / 2) as usize,
            pixel_format: chroma_fmt,
            ..luma
        };
        return Ok(vec![luma, chroma]);
    }
    let format = pixel_format_for(descriptor)?;
    Ok(vec![TextureDescriptor {
        width: descriptor.width as usize,
        height: descriptor.height as usize,
        pixel_format: format,
        usage,
        storage_mode,
    }])
}

const POOL_TEXTURE_USAGE: usize =
    TEXTURE_USAGE_SHADER_READ | TEXTURE_USAGE_SHADER_WRITE | TEXTURE_USAGE_RENDER_TARGET;

/// 外部拥有的纹理平面。拥有者让所有平面纹理及其 backing 保持存活。
#[derive(Clone)]
pub struct ExternalTextures {
    /// 至多两个平面的 `id<MTLTexture>`。
    pub textures: [MetalObject; 2],
    /// 拥有者。
    pub owner: Option<Arc<dyn Any + Send + Sync>>,
    /// 拥有者的类型标签，供 [`MetalResourcePool::external_owner_for`] 核对。
    pub type_name: String,
    /// backing 的字节数。
    pub backing_bytes: u64,
}

impl Default for ExternalTextures {
    fn default() -> Self {
        Self {
            textures: [core::ptr::null_mut(); 2],
            owner: None,
            type_name: String::new(),
            backing_bytes: 0,
        }
    }
}

impl core::fmt::Debug for ExternalTextures {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ExternalTextures")
            .field("textures", &self.textures)
            .field("owned", &self.owner.is_some())
            .field("type_name", &self.type_name)
            .field("backing_bytes", &self.backing_bytes)
            .finish()
    }
}

/// P010 分配工厂。在会话开始前配置；工厂不得捕获这个池。
pub type P010Allocator = Arc<dyn Fn(&ImageDescriptor) -> Result<ExternalTextures> + Send + Sync>;

/// 有 shared 缓冲 backing 的线性纹理。
#[derive(Clone, Copy, Debug)]
pub struct LinearImage {
    /// 首地址。
    pub data: *mut u8,
    /// 行跨度（字节）。
    pub row_stride: usize,
    /// backing 的 `id<MTLBuffer>`。
    pub buffer: MetalObject,
}

struct Block {
    // 至多两个平面。缓冲用 objects[0]，plane_count 为 0。
    objects: [MetalObject; 2],
    textures: [TextureDescriptor; 2],
    plane_count: usize,
    is_texture: bool,
    backing_buffer: MetalObject,
    row_stride: usize,
    external_owner: Option<Arc<dyn Any + Send + Sync>>,
    external_type: String,
    byte_size: u64,
    generation: Generation,
    in_use: bool,
    batch: Weak<MetalCommandBatch>,
}

impl Block {
    fn empty() -> Self {
        Self {
            objects: [core::ptr::null_mut(); 2],
            textures: [TextureDescriptor::default(); 2],
            plane_count: 0,
            is_texture: false,
            backing_buffer: core::ptr::null_mut(),
            row_stride: 0,
            external_owner: None,
            external_type: String::new(),
            byte_size: 0,
            generation: 0,
            in_use: false,
            batch: Weak::new(),
        }
    }
}

struct PoolState {
    blocks: BTreeMap<u64, Block>,
    next_allocation: u64,
    reuse_count: u64,
    alive: bool,
    p010_allocator: Option<P010Allocator>,
    rgba_video_size: Option<(u32, u32)>,
    linear_width: usize,
    linear_height: usize,
    linear_bgra_width: usize,
    linear_bgra_height: usize,
}

impl PoolState {
    fn find(&self, resource: &ResourceDescriptor) -> Option<&Block> {
        // **`AllocationId` 只在域内唯一。** 两个池都从 1 开始发号，所以一个主机域的
        // allocation 1 拿到这里来查会命中本池的 block 1，代次也可能恰好相同。那不会报错，
        // 会返回一个完全无关的原生对象。
        if resource.domain != METAL_DOMAIN {
            return None;
        }
        let block = self.blocks.get(&resource.allocation.value())?;
        if !block.in_use {
            return None;
        }
        // 代次不符说明这块已经被复用给了别人。返回它就是让旧持有者读到别人的内容——
        // **这正是代次机制存在的全部理由**。
        (block.generation == resource.generation).then_some(block)
    }
}

/// Metal 资源域的资源池。
///
/// # Invariants
///
/// `device` 持有一份存活 `id<MTLDevice>` 的引用；每个非外部 block 拥有其 `objects` 与
/// `backing_buffer` 各一份引用。
pub struct MetalResourcePool {
    device: Retained,
    state: Mutex<PoolState>,
}

// SAFETY: 池里的 Metal 对象（设备、纹理、缓冲）的引用计数与查询操作是线程安全的；可变
// 状态全部在互斥锁内。
unsafe impl Send for MetalResourcePool {}
// SAFETY: 同上，共享访问经由互斥锁串行化。
unsafe impl Sync for MetalResourcePool {}

impl core::fmt::Debug for MetalResourcePool {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("MetalResourcePool")
            .field("device", &self.device)
            .finish_non_exhaustive()
    }
}

fn texture_missing() -> Error {
    platform_error(
        ErrorCode::InvalidArgument,
        "Metal 池里没有这张纹理（或代次已过期）",
    )
}

fn descriptor_for(
    id: u64,
    generation: Generation,
    size: u64,
    access: Access,
) -> ResourceDescriptor {
    ResourceDescriptor {
        domain: METAL_DOMAIN,
        allocation: AllocationId::new(id),
        generation,
        size_in_bytes: size,
        access,
        ..ResourceDescriptor::default()
    }
}

impl MetalResourcePool {
    /// 建一个池。上下文必须已经 [`MetalContext::initialize`] 过。
    ///
    /// # Errors
    ///
    /// 上下文未就绪时返回 not ready。
    pub fn create(context: &MetalContext) -> Result<Arc<Self>> {
        if context.state() != ContextState::Ready {
            return Err(platform_error(
                ErrorCode::NotReady,
                "Metal 上下文尚未就绪，不能建资源池",
            ));
        }
        let device = context.device();
        // SAFETY: `device` 是就绪上下文持有的 MTLDevice；`retain` 返回接收者本身。
        let retained: MetalObject = unsafe { send(device, sel!("retain"), ()) };
        // INVARIANT: 刚 retain 的那份引用转交给池。
        // SAFETY: 同上。
        let device = unsafe { Retained::adopt(retained) };
        Ok(Arc::new(Self {
            device,
            state: Mutex::new(PoolState {
                blocks: BTreeMap::new(),
                next_allocation: 1,
                reuse_count: 0,
                alive: true,
                p010_allocator: None,
                rgba_video_size: None,
                linear_width: 0,
                linear_height: 0,
                linear_bgra_width: 0,
                linear_bgra_height: 0,
            }),
        }))
    }

    fn lock(&self) -> MutexGuard<'_, PoolState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// 设备。
    #[must_use]
    pub fn device(&self) -> MetalObject {
        self.device.get()
    }

    /// 配置 P010 的外部分配工厂。在会话开始前调用；工厂不得捕获这个池。
    ///
    /// # Safety
    ///
    /// 工厂返回的每一份 [`ExternalTextures`] 都必须满足 [`MetalResourcePool::adopt_image`]
    /// 的前置条件。
    pub unsafe fn set_p010_allocator(&self, allocator: Option<P010Allocator>) {
        self.lock().p010_allocator = allocator;
    }

    /// Also allocate matching RGBA-half render targets through the native video allocator.
    ///
    /// # Safety
    /// The installed allocator must accept RGBA-half and keep its returned textures alive.
    pub unsafe fn set_native_rgba_video_size(&self, width: u32, height: u32) {
        self.lock().rgba_video_size = Some((width, height));
    }

    /// 在会话开始前启用：不超过这个尺寸的 `RGBA8` / `RG32Float` 图像用 shared 缓冲作真实
    /// backing；普通的 private/渲染纹理仍不可映射。
    pub fn set_linear_image_limit(&self, width: usize, height: usize) {
        let mut state = self.lock();
        state.linear_width = width;
        state.linear_height = height;
    }

    /// CPU 可见的普通 seam 渲染目标（BGRA8）的独立开关。
    pub fn set_linear_bgra_image_limit(&self, width: usize, height: usize) {
        let mut state = self.lock();
        state.linear_bgra_width = width;
        state.linear_bgra_height = height;
    }

    fn acquire_texture(
        &self,
        planes: &[TextureDescriptor],
        byte_size: u64,
        mut access: Access,
    ) -> Result<ResourceDescriptor> {
        let mut state = self.lock();
        if !state.alive {
            return Err(platform_error(
                ErrorCode::DeviceLost,
                "Metal 资源池已标记为丢失，不再分配",
            ));
        }
        if planes.is_empty() || planes.len() > 2 {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "一个分配只能挂一到两个平面",
            ));
        }
        let linear = planes.len() == 1
            && ((planes[0].width <= state.linear_width
                && planes[0].height <= state.linear_height
                && (planes[0].pixel_format == PIXEL_FORMAT_RGBA8_UNORM
                    || planes[0].pixel_format == PIXEL_FORMAT_RG32_FLOAT))
                || (planes[0].width <= state.linear_bgra_width
                    && planes[0].height <= state.linear_bgra_height
                    && planes[0].pixel_format == PIXEL_FORMAT_BGRA8_UNORM));
        if linear {
            access |= Access::HOST_MAPPABLE;
        }
        // 只复用**每个平面的描述都完全一致**的空闲分配。更大的纹理不能当小纹理用——采样
        // 坐标会错。这与 `MetalResourceCache` 的规则一致，理由也一致。
        let mut reused = None;
        for (&id, block) in &mut state.blocks {
            if block.in_use || !block.is_texture || block.backing_buffer.is_null() == linear {
                continue;
            }
            if block.plane_count != planes.len() {
                continue;
            }
            if !planes
                .iter()
                .enumerate()
                .all(|(plane, texture)| block.textures[plane] == *texture)
            {
                continue;
            }
            block.in_use = true;
            // 复用推进代次：旧租约的 matches() 因此为假。没有它，一个被回收并重新分配的
            // allocation 会让旧持有者读到别人的内容而不报错。
            block.generation += 1;
            reused = Some(descriptor_for(
                id,
                block.generation,
                block.byte_size,
                access,
            ));
            break;
        }
        if let Some(resource) = reused {
            state.reuse_count += 1;
            return Ok(resource);
        }

        let descriptor_class = class(c"MTLTextureDescriptor");
        if descriptor_class.is_null() {
            return Err(platform_error(
                ErrorCode::NotReady,
                "取不到 MTLTextureDescriptor 类",
            ));
        }
        let _pool = AutoreleasePool::new();
        let device = self.device.get();
        let mut block = Block::empty();
        block.is_texture = true;
        block.byte_size = byte_size;
        block.generation = 1;
        block.in_use = true;
        for (plane, texture) in planes.iter().enumerate() {
            // SAFETY: `MTLTextureDescriptor` 响应该类方法；参数是 NSUInteger×3 与 BOOL，返回
            // autoreleased 描述符。
            let handle: MetalObject = unsafe {
                send(
                    descriptor_class,
                    sel!("texture2DDescriptorWithPixelFormat:width:height:mipmapped:"),
                    (texture.pixel_format, texture.width, texture.height, no()),
                )
            };
            if handle.is_null() {
                release_block(&block);
                return Err(platform_error(
                    ErrorCode::InternalError,
                    "构造 MTLTextureDescriptor 失败",
                ));
            }
            // SAFETY: `handle` 存活；`setUsage:` 接受 NSUInteger。
            unsafe { send::<(), _>(handle, sel!("setUsage:"), (texture.usage,)) };
            // SAFETY: `handle` 存活；`setStorageMode:` 接受 NSUInteger。
            unsafe { send::<(), _>(handle, sel!("setStorageMode:"), (texture.storage_mode,)) };
            let mut object: MetalObject = core::ptr::null_mut();
            if linear {
                // SAFETY: `device` 存活；参数是 NSUInteger 像素格式，返回 NSUInteger。
                let alignment: usize = unsafe {
                    send(
                        device,
                        sel!("minimumLinearTextureAlignmentForPixelFormat:"),
                        (texture.pixel_format,),
                    )
                };
                if alignment == 0 {
                    release_block(&block);
                    return Err(platform_error(
                        ErrorCode::Unsupported,
                        "Linear texture alignment unavailable",
                    ));
                }
                let pixel_bytes = if texture.pixel_format == PIXEL_FORMAT_RG32_FLOAT {
                    8
                } else {
                    4
                };
                let Some((row_stride, total)) =
                    linear_layout(texture.width, texture.height, pixel_bytes, alignment)
                else {
                    release_block(&block);
                    return Err(platform_error(
                        ErrorCode::OutOfBounds,
                        "线性纹理的字节数溢出",
                    ));
                };
                block.row_stride = row_stride;
                block.byte_size = total as u64;
                let page = crate::resource_cache::page_size_bytes();
                let alloc_total = if page > 0 {
                    let Some(padded) = total.div_ceil(page).checked_mul(page) else {
                        release_block(&block);
                        return Err(platform_error(
                            ErrorCode::OutOfBounds,
                            "线性纹理页对齐字节数溢出",
                        ));
                    };
                    padded
                } else {
                    total
                };
                // SAFETY: `device` 存活；返回 +1 的 shared MTLBuffer 或 nil。
                block.backing_buffer = unsafe {
                    send(
                        device,
                        sel!("newBufferWithLength:options:"),
                        (alloc_total, 0_usize),
                    )
                };
                if !block.backing_buffer.is_null() {
                    // SAFETY: backing 缓冲存活；`contents` 返回 shared 首地址。
                    let contents: *mut u8 =
                        unsafe { send(block.backing_buffer, sel!("contents"), ()) };
                    if !contents.is_null() {
                        crate::resource_cache::register_pool_shared_buffer(
                            contents.addr(),
                            device,
                            block.backing_buffer,
                            alloc_total,
                        );
                    }
                    // SAFETY: backing 缓冲存活；描述符、偏移与行跨度满足线性纹理的对齐；
                    // 返回 +1 的纹理或 nil。
                    object = unsafe {
                        send(
                            block.backing_buffer,
                            sel!("newTextureWithDescriptor:offset:bytesPerRow:"),
                            (handle, 0_usize, row_stride),
                        )
                    };
                }
            } else {
                // SAFETY: `device` 存活；返回 +1 的纹理或 nil。
                object = unsafe { send(device, sel!("newTextureWithDescriptor:"), (handle,)) };
            }
            if object.is_null() {
                // 第二个平面失败时第一个已经建出来了。不释放它就是泄漏一张全分辨率纹理，
                // 而那在逐帧的路径上会很快变成内存耗尽。
                release_block(&block);
                return Err(platform_error(
                    ErrorCode::InsufficientMemory,
                    "创建 MTLTexture 失败",
                ));
            }
            block.objects[plane] = object;
            block.textures[plane] = *texture;
            block.plane_count += 1;
        }

        let id = state.next_allocation;
        state.next_allocation += 1;
        let resource = descriptor_for(id, 1, block.byte_size, access);
        state.blocks.insert(id, block);
        Ok(resource)
    }

    fn acquire_buffer_block(&self, byte_size: u64, access: Access) -> Result<ResourceDescriptor> {
        let mut state = self.lock();
        if !state.alive {
            return Err(platform_error(
                ErrorCode::DeviceLost,
                "Metal 资源池已标记为丢失，不再分配",
            ));
        }
        // 缓冲**也按字节数精确匹配**复用。`MetalResourceCache` 那边"够大就用"是因为它按
        // 槽位复用同一个用途的缓冲；这里发的是租约，租约的 size_in_bytes 必须与实际分配
        // 一致，否则越界检查会以为自己有更多空间。
        let mut reused = None;
        for (&id, block) in &mut state.blocks {
            if block.in_use || block.is_texture || block.byte_size != byte_size {
                continue;
            }
            block.in_use = true;
            block.generation += 1;
            reused = Some(descriptor_for(id, block.generation, byte_size, access));
            break;
        }
        if let Some(resource) = reused {
            state.reuse_count += 1;
            return Ok(resource);
        }

        let length = usize::try_from(byte_size)
            .map_err(|_| platform_error(ErrorCode::OutOfBounds, "缓冲字节数超出地址空间"))?;
        // SAFETY: 按类型不变量设备存活；返回 +1 的 shared MTLBuffer 或 nil。
        let object: MetalObject = unsafe {
            send(
                self.device.get(),
                sel!("newBufferWithLength:options:"),
                (length, STORAGE_MODE_SHARED),
            )
        };
        if object.is_null() {
            return Err(platform_error(
                ErrorCode::InsufficientMemory,
                "创建 MTLBuffer 失败",
            ));
        }
        let id = state.next_allocation;
        state.next_allocation += 1;
        let mut block = Block::empty();
        block.objects[0] = object;
        block.is_texture = false;
        block.byte_size = byte_size;
        block.generation = 1;
        block.in_use = true;
        state.blocks.insert(id, block);
        Ok(descriptor_for(id, 1, byte_size, access))
    }

    /// 申请一张纹理的写租约。
    ///
    /// usage 固定为 shaderRead | shaderWrite | renderTarget：Metal 的纹理**可以**作为渲染
    /// 目标，这与主机域不同。
    ///
    /// # Errors
    ///
    /// 描述非法、格式不支持、池已丢失或分配失败时返回错误。
    pub fn acquire_image(self: &Arc<Self>, descriptor: &ImageDescriptor) -> Result<WritableLease> {
        if !descriptor.valid() {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "图像描述非法，不能分配",
            ));
        }
        let (allocator, rgba_size) = {
            let state = self.lock();
            (state.p010_allocator.clone(), state.rgba_video_size)
        };
        if let Some(allocator) = allocator {
            let is_p010 =
                descriptor.sample == SampleType::Unorm16 && descriptor.bits_per_sample == 10;
            let is_nv12 =
                descriptor.sample == SampleType::Unorm8 && descriptor.bits_per_sample == 8;
            let video_rgb = rgba_size == Some((descriptor.width, descriptor.height))
                && descriptor.sample == SampleType::Float16
                && descriptor.channels == ChannelOrder::Rgba;
            if video_rgb
                || (descriptor.channels == ChannelOrder::Yuv420SemiPlanar && (is_p010 || is_nv12))
            {
                let external = allocator(descriptor)?;
                // SAFETY: `set_p010_allocator` 的调用方保证工厂返回的纹理存活并由拥有者保活。
                return unsafe { self.adopt_image(descriptor, external) };
            }
        }
        let planes = planes_for(descriptor, POOL_TEXTURE_USAGE, STORAGE_MODE_SHARED)?;
        let resource = self.acquire_texture(&planes, bytes_for(descriptor), TEXTURE_ACCESS)?;
        Ok(WritableLease::new(resource, self.clone()))
    }

    /// 接管外部拥有的纹理平面。外部拥有者让全部平面及其 backing 保持存活；这些分配在最后
    /// 一个租约释放时移除，不会作为 scratch 回收。
    ///
    /// # Errors
    ///
    /// 描述或外部纹理非法、平面与描述不符、池已丢失时返回错误。
    ///
    /// # Safety
    ///
    /// `external.textures` 中前若干项（与描述的平面数相同）为 nil 或存活的
    /// `id<MTLTexture>`，并由 `external.owner` 保持存活直到最后一个租约释放。
    pub unsafe fn adopt_image(
        self: &Arc<Self>,
        descriptor: &ImageDescriptor,
        external: ExternalTextures,
    ) -> Result<WritableLease> {
        let Some(owner) = external
            .owner
            .filter(|_| descriptor.valid() && !external.type_name.is_empty())
        else {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "Invalid external Metal image",
            ));
        };
        let planes = planes_for(descriptor, POOL_TEXTURE_USAGE, STORAGE_MODE_SHARED)?;
        for (index, expected) in planes.iter().enumerate() {
            let texture = external
                .textures
                .get(index)
                .copied()
                .unwrap_or(core::ptr::null_mut());
            let matches = !texture.is_null() && self.plane_matches(texture, expected);
            if !matches {
                return Err(platform_error(
                    ErrorCode::IncompatibleSurface,
                    "External Metal planes mismatch",
                ));
            }
        }
        let mut state = self.lock();
        if !state.alive {
            return Err(platform_error(ErrorCode::DeviceLost, "Metal device lost"));
        }
        let mut block = Block::empty();
        block.objects = external.textures;
        block.external_owner = Some(owner);
        block.external_type = external.type_name;
        block.is_texture = true;
        block.plane_count = planes.len();
        for (slot, plane) in block.textures.iter_mut().zip(&planes) {
            *slot = *plane;
        }
        block.byte_size = bytes_for(descriptor).max(external.backing_bytes);
        block.generation = 1;
        block.in_use = true;
        let id = state.next_allocation;
        state.next_allocation += 1;
        let resource = descriptor_for(id, 1, block.byte_size, TEXTURE_ACCESS);
        state.blocks.insert(id, block);
        drop(state);
        Ok(WritableLease::new(resource, self.clone()))
    }

    /// 外部纹理是否属于本设备且尺寸、格式与期望的平面一致。按 C++ 的顺序逐项短路。
    fn plane_matches(&self, texture: MetalObject, expected: &TextureDescriptor) -> bool {
        // SAFETY: 外部纹理由拥有者保持存活；`device` 返回 `id<MTLDevice>`。
        let device: MetalObject = unsafe { send(texture, sel!("device"), ()) };
        if device != self.device.get() {
            return false;
        }
        // SAFETY: 同上；`width` 返回 NSUInteger。
        let width: usize = unsafe { send(texture, sel!("width"), ()) };
        if width != expected.width {
            return false;
        }
        // SAFETY: 同上；`height` 返回 NSUInteger。
        let height: usize = unsafe { send(texture, sel!("height"), ()) };
        if height != expected.height {
            return false;
        }
        // SAFETY: 同上；`pixelFormat` 返回 NSUInteger。
        let format: usize = unsafe { send(texture, sel!("pixelFormat"), ()) };
        format == expected.pixel_format
    }

    /// 外部图像的拥有者。类型标签不符时拒绝。
    ///
    /// # Errors
    ///
    /// 不是一张标签相符的外部图像时返回 incompatible surface。
    pub fn external_owner_for(
        &self,
        resource: &ResourceDescriptor,
        type_name: &str,
    ) -> Result<Arc<dyn Any + Send + Sync>> {
        let state = self.lock();
        state
            .find(resource)
            .filter(|block| block.external_type == type_name)
            .and_then(|block| block.external_owner.clone())
            .ok_or_else(|| {
                platform_error(
                    ErrorCode::IncompatibleSurface,
                    "Not a matching external Metal image",
                )
            })
    }

    /// 申请一块 shared 存储的缓冲。它可映射。
    ///
    /// # Errors
    ///
    /// 描述非法、池已丢失或分配失败时返回错误。
    pub fn acquire_buffer(
        self: &Arc<Self>,
        descriptor: &BufferDescriptor,
    ) -> Result<WritableLease> {
        if !descriptor.valid() {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "缓冲描述非法，不能分配",
            ));
        }
        let resource = self.acquire_buffer_block(descriptor.byte_size, BUFFER_ACCESS)?;
        Ok(WritableLease::new(resource, self.clone()))
    }

    /// 弱注记一个命令批，按代次核对；不延长资源的生存期。
    ///
    /// # Errors
    ///
    /// 资源不在池中（或代次已过期）时返回 invalid argument。
    pub fn attach_batch(
        &self,
        resource: &ResourceDescriptor,
        batch: &Arc<MetalCommandBatch>,
    ) -> Status {
        let mut state = self.lock();
        if state.find(resource).is_none() {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "Invalid batch resource",
            ));
        }
        if let Some(block) = state.blocks.get_mut(&resource.allocation.value()) {
            block.batch = Arc::downgrade(batch);
        }
        Ok(())
    }

    /// 注记在这个资源上的命令批（若仍存活）。
    #[must_use]
    pub fn batch_for(&self, resource: &ResourceDescriptor) -> Option<Arc<MetalCommandBatch>> {
        let state = self.lock();
        state.find(resource).and_then(|block| block.batch.upgrade())
    }

    /// 线性纹理的 shared backing。
    ///
    /// # Errors
    ///
    /// 资源没有 shared backing 或描述与分配不符时返回错误。
    pub fn linear_image(
        &self,
        resource: &ResourceDescriptor,
        descriptor: &ImageDescriptor,
    ) -> Result<LinearImage> {
        let state = self.lock();
        let Some(block) = state
            .find(resource)
            .filter(|block| !block.backing_buffer.is_null())
        else {
            return Err(platform_error(
                ErrorCode::Unsupported,
                "Texture has no shared buffer backing",
            ));
        };
        let format = pixel_format_for(descriptor)?;
        if block.textures[0].width != descriptor.width as usize
            || block.textures[0].height != descriptor.height as usize
            || block.textures[0].pixel_format != format
        {
            return Err(platform_error(
                ErrorCode::IncompatibleSurface,
                "Linear image descriptor mismatch",
            ));
        }
        // SAFETY: backing 缓冲由池持有；`contents` 返回 shared 存储的首地址。
        let data: *mut u8 = unsafe { send(block.backing_buffer, sel!("contents"), ()) };
        Ok(LinearImage {
            data,
            row_stride: block.row_stride,
            buffer: block.backing_buffer,
        })
    }

    /// 取原生纹理。仅供同域的 adapter 使用；代次不符时拒绝。
    ///
    /// `plane` 是平面号：交错格式只有 0，半平面的 1 是 `CbCr`。越界如实拒绝——悄悄回落到
    /// 平面 0 会让色度那一步读到亮度。
    ///
    /// # Errors
    ///
    /// 不是本池的纹理、代次过期或平面越界时返回 invalid argument。
    pub fn texture_for(&self, resource: &ResourceDescriptor, plane: usize) -> Result<MetalObject> {
        let state = self.lock();
        let block = state
            .find(resource)
            .filter(|block| block.is_texture)
            .ok_or_else(texture_missing)?;
        if plane >= block.plane_count {
            return Err(
                platform_error(ErrorCode::InvalidArgument, "这个分配没有这个平面")
                    .with("plane", plane)
                    .with("planeCount", block.plane_count),
            );
        }
        Ok(block.objects[plane])
    }

    /// 这个分配挂了几个平面。
    ///
    /// # Errors
    ///
    /// 不是本池的纹理或代次过期时返回 invalid argument。
    pub fn plane_count_for(&self, resource: &ResourceDescriptor) -> Result<usize> {
        let state = self.lock();
        state
            .find(resource)
            .filter(|block| block.is_texture)
            .map(|block| block.plane_count)
            .ok_or_else(texture_missing)
    }

    /// 某个平面那张纹理的描述。
    ///
    /// **不是调试用的方便入口。** 平面的格式与尺寸是这个池与 MSL 之间的契约：着色器按
    /// `.r` / `.rg` 取分量、并用 `cbcr_plane.get_width()` 做越界判断，所以"色度是
    /// (W/2)×(H/2) 的 `RG16Unorm`"这句话必须有东西钉着。
    ///
    /// # Errors
    ///
    /// 不是本池的纹理、代次过期或平面越界时返回 invalid argument。
    pub fn plane_descriptor_for(
        &self,
        resource: &ResourceDescriptor,
        plane: usize,
    ) -> Result<TextureDescriptor> {
        let state = self.lock();
        let block = state
            .find(resource)
            .filter(|block| block.is_texture)
            .ok_or_else(texture_missing)?;
        if plane >= block.plane_count {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "这个分配没有这个平面",
            ));
        }
        Ok(block.textures[plane])
    }

    /// 原生缓冲。
    ///
    /// # Errors
    ///
    /// 不是本池的缓冲或代次过期时返回 invalid argument。
    pub fn buffer_for(&self, resource: &ResourceDescriptor) -> Result<MetalObject> {
        let state = self.lock();
        state
            .find(resource)
            .filter(|block| !block.is_texture)
            .map(|block| block.objects[0])
            .ok_or_else(|| {
                platform_error(
                    ErrorCode::InvalidArgument,
                    "Metal 池里没有这块缓冲（或代次已过期）",
                )
            })
    }

    /// shared 缓冲的可写首地址。纹理没有对应物——见模块文档。
    ///
    /// # Errors
    ///
    /// 不是本池的缓冲、代次过期或缓冲没有 contents 时返回错误。
    pub fn buffer_contents(&self, resource: &ResourceDescriptor) -> Result<*mut u8> {
        let object = self.buffer_for(resource)?;
        // SAFETY: `object` 是池持有的 shared MTLBuffer；`contents` 返回首地址。
        let contents: *mut u8 = unsafe { send(object, sel!("contents"), ()) };
        if contents.is_null() {
            return Err(platform_error(
                ErrorCode::Unsupported,
                "这块缓冲没有可寻址的 contents",
            ));
        }
        Ok(contents)
    }

    /// 标记设备丢失。之后不再分配，租约释放时也不回池。
    pub fn mark_lost(&self) {
        self.lock().alive = false;
    }

    /// 在用的分配数。
    #[must_use]
    pub fn live_allocation_count(&self) -> usize {
        self.lock()
            .blocks
            .values()
            .filter(|block| block.in_use)
            .count()
    }

    /// 空闲的分配数。
    #[must_use]
    pub fn free_block_count(&self) -> usize {
        self.lock()
            .blocks
            .values()
            .filter(|block| !block.in_use)
            .count()
    }

    /// 复用次数。
    #[must_use]
    pub fn reuse_count(&self) -> u64 {
        self.lock().reuse_count
    }

    /// 在用的字节数。
    #[must_use]
    pub fn live_bytes(&self) -> u64 {
        self.lock()
            .blocks
            .values()
            .filter(|block| block.in_use)
            .map(|block| block.byte_size)
            .sum()
    }
}

/// 行跨度按 `alignment` 补齐后的 (行跨度, 总字节数)。溢出时为 `None`。
fn linear_layout(
    width: usize,
    height: usize,
    pixel_bytes: usize,
    alignment: usize,
) -> Option<(usize, usize)> {
    let row_bytes = width.checked_mul(pixel_bytes)?;
    let row_stride = row_bytes
        .checked_add(alignment - 1)?
        .checked_div(alignment)?
        .checked_mul(alignment)?;
    Some((row_stride, row_stride.checked_mul(height)?))
}

/// 释放一个尚未入表（或正在销毁）的 block 持有的对象。
fn release_block(block: &Block) {
    crate::resource_cache::unregister_pool_shared_buffer(block.backing_buffer);
    // SAFETY: 非外部 block 拥有 backing 缓冲与各平面对象的一份引用，这里归还。
    unsafe { release(block.backing_buffer) };
    for &object in &block.objects {
        // SAFETY: 同上。
        unsafe { release(object) };
    }
}

impl ResourceOwner for MetalResourcePool {
    fn on_lease_released(&self, descriptor: &ResourceDescriptor) {
        let mut state = self.lock();
        let id = descriptor.allocation.value();
        let Some(block) = state.blocks.get_mut(&id) else {
            return;
        };
        // 设备丢失后的隔离由 `ResourceLease` 的 alive() 守卫负责，这里不重复一遍。
        if block.generation != descriptor.generation {
            return;
        }
        if block.external_owner.is_some() {
            state.blocks.remove(&id);
            return;
        }
        block.batch = Weak::new();
        block.in_use = false;
    }

    fn alive(&self) -> bool {
        self.lock().alive
    }
}

impl Drop for MetalResourcePool {
    fn drop(&mut self) {
        let mut state = self.lock();
        for block in state.blocks.values() {
            if block.external_owner.is_some() {
                continue;
            }
            release_block(block);
        }
        state.blocks.clear();
    }
}
