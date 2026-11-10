// SPDX-License-Identifier: LicenseRef-Proprietary

//! GLES 资源域：按租约管理的纹理与缓冲。
//!
//! 与 [`crate::resource_cache::GlesResourceCache`] 是**两件事**。那个按**槽位名**缓存
//! 渲染中间量，同一个名字每帧复用同一张；这里按 `AllocationId` 发租约，回答的是"谁持
//! 有、什么时候能读、复用后旧持有者是否失效"。渲染中间量用前者，跨 stage 传递的面用
//! 后者。
//!
//! ## 这个域里**什么都不可映射**
//!
//! GL 对象是句柄，不是地址。资源租约不声明 hostMappable，读写走显式传输。
//!
//! |            | host | Metal | GLES |
//! |------------|------|-------|------|
//! | 纹理可映射 | 是   | 否    | 否   |
//! | 缓冲可映射 | 是   | 是    | 否   |
//!
//! ## 所有操作都要求上下文 current
//!
//! GL 上下文是线程绑定的。这个池不自己 make-current：调用方必须在持有上下文的那个线程
//! 上用它。池的簿记由互斥量保护（`ResourceOwner` 要求 `Send + Sync`，租约可能在任何线程
//! 上析构），GL 调用本身仍然只能发生在上下文线程上。

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use pano_contracts::{
    Access, AllocationId, BufferDescriptor, ChannelOrder, Generation, ImageDescriptor,
    ResourceDescriptor, ResourceDomainId, ResourceOwner, SampleType, TransferFunction,
    WritableLease,
};
use pano_core::{Error, ErrorCode, Result, domain};

use crate::gl_api::GlApi;
use crate::gl_types::{
    GL_ARRAY_BUFFER, GL_CLAMP_TO_EDGE, GL_LINEAR, GL_NO_ERROR, GL_R8, GL_RG32F, GL_RGBA8,
    GL_RGBA16F, GL_RGBA32F, GL_SRGB8_ALPHA8, GL_STATIC_DRAW, GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER,
    GL_TEXTURE_MIN_FILTER, GL_TEXTURE_WRAP_S, GL_TEXTURE_WRAP_T, GlEnum, GlInt, GlSizei, GlUint,
};

/// GLES 的资源域标识。与 host、Metal 域都是不同的域：三者之间的每一次搬运都要经过
/// `ResourceInterop` 协商并计入预算。
pub const GLES_DOMAIN: ResourceDomainId = ResourceDomainId::new("gles");

/// GL 纹理可以是渲染目标，但**不可 host 映射**。
const TEXTURE_ACCESS: Access = Access::from_bits(
    Access::DEVICE_READ.bits()
        | Access::DEVICE_WRITE.bits()
        | Access::RENDER_TARGET.bits()
        | Access::DEVICE_COPY_SOURCE.bits()
        | Access::DEVICE_COPY_TARGET.bits(),
);
/// 缓冲租约同样不开放主机映射；私有统计缓冲另走显式回读。
const BUFFER_ACCESS: Access = Access::from_bits(
    Access::DEVICE_READ.bits()
        | Access::DEVICE_WRITE.bits()
        | Access::DEVICE_COPY_SOURCE.bits()
        | Access::DEVICE_COPY_TARGET.bits(),
);

fn internal_format_of(descriptor: &ImageDescriptor) -> Result<GlEnum> {
    match (descriptor.sample, descriptor.channels) {
        (SampleType::Unorm8, ChannelOrder::R) => Ok(GL_R8),
        // GL ES 没有 BGRA 内部格式：BGRA8 的面在这里以 RGBA8 存储，通道顺序由着色器与
        // 回读时的 format 负责。**transfer 决定要不要 sRGB 变体**：采样时的 EOTF 由驱动
        // 做，而 GL ES 核心里只有 4 通道的 sRGB 格式。
        (SampleType::Unorm8, ChannelOrder::Rgba | ChannelOrder::Bgra) => {
            Ok(if descriptor.color.transfer == TransferFunction::SRgb {
                GL_SRGB8_ALPHA8
            } else {
                GL_RGBA8
            })
        }
        (SampleType::Float16, ChannelOrder::Rgba) => Ok(GL_RGBA16F),
        // CPST 的逐列补偿表：四通道装 Y/Cr/Cb，两通道装 master/slave 两路。**两种都要
        // 列**：按四通道分配两通道的表会每行多读一倍。
        (SampleType::Float32, ChannelOrder::Rgba) => Ok(GL_RGBA32F),
        (SampleType::Float32, ChannelOrder::Rg) => Ok(GL_RG32F),
        // 不认识的格式如实拒绝，不退到"差不多"的那个。
        _ => Err(Error::new(
            domain::PLATFORM,
            ErrorCode::Unsupported,
            "GLES 池不分配这种内部格式",
        )
        .with("descriptor", descriptor)),
    }
}

fn bytes_of(descriptor: &ImageDescriptor) -> u64 {
    let channels: u64 = match descriptor.channels {
        ChannelOrder::R => 1,
        ChannelOrder::Rg => 2,
        ChannelOrder::Rgb => 3,
        _ => 4,
    };
    let bits: u64 = if descriptor.bits_per_sample == 0 {
        8
    } else {
        u64::from(descriptor.bits_per_sample)
    };
    u64::from(descriptor.width)
        .wrapping_mul(u64::from(descriptor.height))
        .wrapping_mul(channels)
        .wrapping_mul(bits / 8)
}

#[derive(Clone, Copy, Debug, Default)]
struct Block {
    object: GlUint,
    is_texture: bool,
    internal_format: GlEnum,
    width: u32,
    height: u32,
    byte_size: u64,
    generation: Generation,
    in_use: bool,
}

#[derive(Debug, Default)]
struct PoolState {
    readback_framebuffer: GlUint,
    // 有序表：复用时按分配号从小到大挑空闲块，结果可复现。
    blocks: BTreeMap<u64, Block>,
    next_allocation: u64,
    reuse_count: u64,
}

/// 按租约管理的 GLES 纹理与缓冲。见模块文档。
#[derive(Debug)]
pub struct GlesResourcePool {
    api: Arc<GlApi>,
    state: Mutex<PoolState>,
    alive: AtomicBool,
}

fn lease_descriptor(id: u64, block: &Block, access: Access) -> ResourceDescriptor {
    ResourceDescriptor {
        domain: GLES_DOMAIN,
        allocation: AllocationId::new(id),
        generation: block.generation,
        size_in_bytes: block.byte_size,
        access,
        ..ResourceDescriptor::default()
    }
}

impl GlesResourcePool {
    /// 建池。`api` 的上下文必须在池的整个生命期内有效，且在使用它的线程上 current。
    ///
    /// # Errors
    ///
    /// 入口表已失效时返回 [`ErrorCode::NotReady`]。
    pub fn create(api: Arc<GlApi>) -> Result<Arc<Self>> {
        // 入口表的每一项都在加载时解析过；这里只需确认它没有随上下文复位而失效。
        if !api.loaded() {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::NotReady,
                "GLES 入口表缺少资源池需要的函数",
            ));
        }
        Ok(Arc::new(Self {
            api,
            state: Mutex::new(PoolState {
                next_allocation: 1,
                ..PoolState::default()
            }),
            alive: AtomicBool::new(true),
        }))
    }

    fn lock(&self) -> MutexGuard<'_, PoolState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn lost() -> Error {
        Error::new(
            domain::PLATFORM,
            ErrorCode::DeviceLost,
            "GLES 资源池已标记为丢失，不再分配",
        )
    }

    /// 供同域 adapter 做显式传输用。
    #[must_use]
    pub fn api(&self) -> &Arc<GlApi> {
        &self.api
    }

    /// 取一张纹理的写租约。只复用**内部格式与尺寸都完全一致**的空闲纹理。
    ///
    /// # Errors
    ///
    /// 池已丢失返回 [`ErrorCode::DeviceLost`]；描述非法返回
    /// [`ErrorCode::InvalidArgument`]；格式不支持返回 [`ErrorCode::Unsupported`]；GL 分配
    /// 失败返回 [`ErrorCode::InsufficientMemory`] 或 [`ErrorCode::InternalError`]。
    pub fn acquire_image(self: &Arc<Self>, descriptor: &ImageDescriptor) -> Result<WritableLease> {
        if !self.alive() {
            return Err(Self::lost());
        }
        if !descriptor.valid() {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "图像描述非法，不能分配",
            ));
        }
        let format = internal_format_of(descriptor)?;
        let mut state = self.lock();

        // 更大的纹理不能当小的用，采样坐标会错——这与资源缓存的规则一致。
        let reusable = state.blocks.iter_mut().find(|(_, block)| {
            !block.in_use
                && block.is_texture
                && block.internal_format == format
                && block.width == descriptor.width
                && block.height == descriptor.height
        });
        if let Some((&id, block)) = reusable {
            block.in_use = true;
            block.generation += 1;
            let resource = lease_descriptor(id, block, TEXTURE_ACCESS);
            state.reuse_count += 1;
            drop(state);
            return Ok(WritableLease::new(
                resource,
                Arc::clone(self) as Arc<dyn ResourceOwner>,
            ));
        }

        let api = &self.api;
        let object = api.gen_texture();
        if object == 0 {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InsufficientMemory,
                "glGenTextures 没有给出对象",
            ));
        }
        api.bind_texture(GL_TEXTURE_2D, object);
        api.tex_storage_2d(
            GL_TEXTURE_2D,
            1,
            format,
            descriptor.width as GlSizei,
            descriptor.height as GlSizei,
        );
        // **必须显式设采样状态。** GL 的默认是 `NEAREST_MIPMAP_LINEAR` 与 `REPEAT`，而这些
        // kernel 复刻的是 Metal 那侧的**线性 + clamp_to_edge** 采样器。默认值会让缩小时
        // 按 nearest 取点、全景接缝处绕回另一端——都不报错。
        api.tex_parameter_i(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR as GlInt);
        api.tex_parameter_i(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR as GlInt);
        api.tex_parameter_i(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE as GlInt);
        api.tex_parameter_i(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE as GlInt);
        api.bind_texture(GL_TEXTURE_2D, 0);
        let error = api.get_error();
        if error != GL_NO_ERROR {
            api.delete_texture(object);
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InternalError,
                "分配纹理时 GL 报错",
            )
            .with("gl_error", error));
        }

        let id = state.next_allocation;
        state.next_allocation += 1;
        let block = Block {
            object,
            is_texture: true,
            internal_format: format,
            width: descriptor.width,
            height: descriptor.height,
            byte_size: bytes_of(descriptor),
            generation: 1,
            in_use: true,
        };
        state.blocks.insert(id, block);
        drop(state);
        Ok(WritableLease::new(
            lease_descriptor(id, &block, TEXTURE_ACCESS),
            Arc::clone(self) as Arc<dyn ResourceOwner>,
        ))
    }

    /// 取一块缓冲的写租约。按字节数精确匹配复用：租约的大小必须与实际分配一致，否则
    /// 越界检查会以为自己有更多空间。
    ///
    /// # Errors
    ///
    /// 同 [`GlesResourcePool::acquire_image`]。
    pub fn acquire_buffer(
        self: &Arc<Self>,
        descriptor: &BufferDescriptor,
    ) -> Result<WritableLease> {
        if !self.alive() {
            return Err(Self::lost());
        }
        if !descriptor.valid() {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "缓冲描述非法，不能分配",
            ));
        }
        let mut state = self.lock();
        let reusable = state.blocks.iter_mut().find(|(_, block)| {
            !block.in_use && !block.is_texture && block.byte_size == descriptor.byte_size
        });
        if let Some((&id, block)) = reusable {
            block.in_use = true;
            block.generation += 1;
            let resource = lease_descriptor(id, block, BUFFER_ACCESS);
            state.reuse_count += 1;
            drop(state);
            return Ok(WritableLease::new(
                resource,
                Arc::clone(self) as Arc<dyn ResourceOwner>,
            ));
        }

        let api = &self.api;
        let object = api.gen_buffer();
        if object == 0 {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InsufficientMemory,
                "glGenBuffers 没有给出对象",
            ));
        }
        api.bind_buffer(GL_ARRAY_BUFFER, object);
        api.buffer_data_uninit(
            GL_ARRAY_BUFFER,
            descriptor.byte_size as usize,
            GL_STATIC_DRAW,
        );
        api.bind_buffer(GL_ARRAY_BUFFER, 0);
        let error = api.get_error();
        if error != GL_NO_ERROR {
            api.delete_buffer(object);
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InternalError,
                "分配缓冲时 GL 报错",
            )
            .with("gl_error", error));
        }

        let id = state.next_allocation;
        state.next_allocation += 1;
        let block = Block {
            object,
            byte_size: descriptor.byte_size,
            generation: 1,
            in_use: true,
            ..Block::default()
        };
        state.blocks.insert(id, block);
        drop(state);
        Ok(WritableLease::new(
            lease_descriptor(id, &block, BUFFER_ACCESS),
            Arc::clone(self) as Arc<dyn ResourceOwner>,
        ))
    }

    /// **`AllocationId` 只在域内唯一。** 三个池都从 1 开始发号，别的域的 allocation 1
    /// 拿到这里来查会命中本池的 block 1，代次也可能恰好相同。
    fn find(&self, resource: &ResourceDescriptor) -> Option<Block> {
        if resource.domain != GLES_DOMAIN {
            return None;
        }
        let state = self.lock();
        let block = state.blocks.get(&resource.allocation.value())?;
        (block.in_use && block.generation == resource.generation).then_some(*block)
    }

    /// 纹理的原生句柄。仅供同域的 adapter 使用；域或代次不符时拒绝。
    ///
    /// # Errors
    ///
    /// 找不到或代次过期时返回 [`ErrorCode::InvalidArgument`]。
    pub fn texture_for(&self, resource: &ResourceDescriptor) -> Result<GlUint> {
        match self.find(resource) {
            Some(block) if block.is_texture => Ok(block.object),
            _ => Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "GLES 池里没有这张纹理（或代次已过期）",
            )),
        }
    }

    /// 缓冲的原生句柄。
    ///
    /// # Errors
    ///
    /// 找不到或代次过期时返回 [`ErrorCode::InvalidArgument`]。
    pub fn buffer_for(&self, resource: &ResourceDescriptor) -> Result<GlUint> {
        match self.find(resource) {
            Some(block) if !block.is_texture => Ok(block.object),
            _ => Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "GLES 池里没有这块缓冲（或代次已过期）",
            )),
        }
    }

    /// 纹理的内部格式。回读时要据此决定 glReadPixels 的 format/type。
    ///
    /// # Errors
    ///
    /// 找不到或代次过期时返回 [`ErrorCode::InvalidArgument`]。
    pub fn internal_format_for(&self, resource: &ResourceDescriptor) -> Result<GlEnum> {
        match self.find(resource) {
            Some(block) if block.is_texture => Ok(block.internal_format),
            _ => Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "GLES 池里没有这张纹理（或代次已过期）",
            )),
        }
    }

    /// 回读用的 framebuffer。池自己持有一个并复用——每次回读都 gen/delete 一个 FBO 是
    /// 纯粹的浪费，而它的生存期与池一致。
    ///
    /// # Errors
    ///
    /// 入口表已失效返回 [`ErrorCode::NotReady`]；GL 没给出对象返回
    /// [`ErrorCode::InternalError`]。
    pub fn readback_framebuffer(&self) -> Result<GlUint> {
        let mut state = self.lock();
        if state.readback_framebuffer != 0 {
            return Ok(state.readback_framebuffer);
        }
        if !self.api.loaded() {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::NotReady,
                "GLES 入口表里没有 glGenFramebuffers",
            ));
        }
        let object = self.api.gen_framebuffer();
        if object == 0 {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InternalError,
                "glGenFramebuffers 没有给出对象",
            ));
        }
        state.readback_framebuffer = object;
        Ok(object)
    }

    /// 标记设备丢失：之后不再分配，已发出的租约析构时不回池。
    pub fn mark_lost(&self) {
        self.alive.store(false, Ordering::Release);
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

    /// 空闲块数。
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
            .fold(0_u64, u64::wrapping_add)
    }
}

impl ResourceOwner for GlesResourcePool {
    fn on_lease_released(&self, descriptor: &ResourceDescriptor) {
        // 设备丢失后的隔离由租约析构时的 alive() 守卫负责，这里不重复一遍。
        if let Some(block) = self.lock().blocks.get_mut(&descriptor.allocation.value()) {
            block.in_use = false;
        }
    }

    fn alive(&self) -> bool {
        self.alive.load(Ordering::Acquire)
    }
}

impl Drop for GlesResourcePool {
    fn drop(&mut self) {
        // GL 对象只能在自己的上下文里删。调用方必须保证析构时上下文仍然 current——这与
        // 资源缓存的 `clear()` 要求一致。入口表已随上下文复位失效时，对象已随上下文销毁。
        let state = self.state.get_mut().unwrap_or_else(PoisonError::into_inner);
        if self.api.loaded() {
            for block in state.blocks.values() {
                if block.object == 0 {
                    continue;
                }
                if block.is_texture {
                    self.api.delete_texture(block.object);
                } else {
                    self.api.delete_buffer(block.object);
                }
            }
            if state.readback_framebuffer != 0 {
                self.api.delete_framebuffer(state.readback_framebuffer);
            }
        }
        state.blocks.clear();
        state.readback_framebuffer = 0;
    }
}
