// SPDX-License-Identifier: LicenseRef-Proprietary

//! **收养**一块外来的 DMA-BUF：解码器给的帧不是我们分配的。
//!
//! 资源池能回答"这个描述符背后是哪块 DMA-BUF"，因为那块是它自己分配的。可解码器给的
//! 帧不是——MPP 自己持有那块缓冲，我们只拿到 fd 加一个让它活着的 `lease`。
//!
//! ## 它不是一个池
//!
//! 池的职责是**分配与复用**；这里一样都不做。它做的是**登记**：给外来的缓冲一个
//! `AllocationId` 与 generation，让租约的那套所有权规则能管住它，并在租约释放时松手。
//! 那块内存什么时候真的被释放由 `Image::lease` 决定——收养不等于占有。
//!
//! ## 为什么要 [`ImageSource`]
//!
//! 消费侧（GLES 的导入、RGA 的转换）需要的只是"把描述符换成原生 [`Image`]"。它不该
//! 知道那块缓冲是分配来的还是收养来的。

use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use pano_contracts::{
    Access, AllocationId, ChannelOrder, ColorMatrix, ColorPrimaries, ColorRange, ImageDescriptor,
    NativeLayoutToken, Rect, ResourceDescriptor, ResourceOwner, SampleType, TransferFunction,
    WritableLease,
};
use pano_core::{Error, ErrorCode, Result, domain};

use crate::image::{Image, PixelFormat};
use crate::resource_pool::DMABUF_DOMAIN;

/// AFBC 的 DRM format modifier。填错会被驱动拒绝。
const AFBC_MODIFIER: u64 = 0x0800_0000_0000_0041;
/// 这个 adapter 的标识。token 的相等判断把 producer 也比进去，所以它必须稳定。
const PRODUCER: &str = "interop.dmabuf";

/// 能把资源描述符换回原生 [`Image`] 的东西。
pub trait ImageSource: Send + Sync {
    /// 域或代次不符时拒绝。**不要**在这里做"差不多"的匹配：交出一张装着别人内容的
    /// 缓冲不会报错。
    ///
    /// # Errors
    ///
    /// 不认识这个描述符时返回 [`ErrorCode::InvalidArgument`]。
    fn image_for(&self, resource: &ResourceDescriptor) -> Result<Image>;
}

/// 把几个 [`ImageSource`] 串起来：按顺序问，谁认就用谁。
///
/// DMA-BUF 域上有两种面：池分配的与收养来的，它们由两个不同的对象登记，而
/// `AllocationId` 只在**各自**的登记表里唯一。两边都不认时报**最后**那个的理由。
#[derive(Clone, Default)]
pub struct CompositeImageSource {
    sources: Vec<Arc<dyn ImageSource>>,
}

impl CompositeImageSource {
    /// 以有序的来源构造。
    #[must_use]
    pub fn new(sources: Vec<Arc<dyn ImageSource>>) -> Self {
        Self { sources }
    }
}

impl core::fmt::Debug for CompositeImageSource {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("CompositeImageSource")
            .field("sources", &self.sources.len())
            .finish()
    }
}

impl ImageSource for CompositeImageSource {
    fn image_for(&self, resource: &ResourceDescriptor) -> Result<Image> {
        let mut last = None;
        for source in &self.sources {
            match source.image_for(resource) {
                Ok(image) => return Ok(image),
                Err(error) => last = Some(error),
            }
        }
        Err(last.unwrap_or_else(|| {
            Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "没有任何 ImageSource 能解析这个描述符",
            )
        }))
    }
}

/// 把原生 [`Image`] 描述成逻辑图像。
///
/// 尺寸取**可见**矩形：那是这张图逻辑上有多大。AFBC 的存储尺寸与裁剪原点留在
/// `Image` 里，只有导入方需要它们。
///
/// # Errors
///
/// `Image` 自身不合法时返回 [`ErrorCode::InvalidArgument`]。
pub fn describe_image(image: &Image) -> Result<ImageDescriptor> {
    image.validate()?;
    let mut descriptor = ImageDescriptor {
        width: image.width,
        height: image.height,
        valid_region: Rect {
            x: 0,
            y: 0,
            width: image.width,
            height: image.height,
        },
        ..ImageDescriptor::default()
    };
    match image.format {
        PixelFormat::Rgba8 => {
            descriptor.sample = SampleType::Unorm8;
            descriptor.channels = ChannelOrder::Rgba;
            descriptor.bits_per_sample = 8;
            descriptor.has_alpha = true;
            return Ok(descriptor);
        }
        PixelFormat::Nv12 => {
            descriptor.sample = SampleType::Unorm8;
            descriptor.channels = ChannelOrder::Yuv420SemiPlanar;
            descriptor.bits_per_sample = 8;
        }
        PixelFormat::Nv15 | PixelFormat::AfbcYuv420_10bit => {
            descriptor.sample = SampleType::Unorm16;
            descriptor.channels = ChannelOrder::Yuv420SemiPlanar;
            // **10，不是 16。** 位深是数据的性质；`Unorm16` 只是承载它的样本类型。
            descriptor.bits_per_sample = 10;
        }
    }
    // 解码器出来的 YUV 是 BT.709 limited——产品的约定而不是可调项。**显式写出来**：
    // 留 unspecified 会让下游各自猜。
    descriptor.color.primaries = ColorPrimaries::Bt709;
    descriptor.color.transfer = TransferFunction::Bt709;
    descriptor.color.matrix = ColorMatrix::Bt709;
    descriptor.color.range = ColorRange::Limited;
    Ok(descriptor)
}

/// 这块缓冲的原生布局。线性格式返回 linear；AFBC 返回一个带 DRM modifier 的 token。
#[must_use]
pub fn layout_token_for(image: &Image) -> NativeLayoutToken {
    if image.format == PixelFormat::AfbcYuv420_10bit {
        NativeLayoutToken::new(PRODUCER, AFBC_MODIFIER)
    } else {
        NativeLayoutToken::default()
    }
}

/// 这块缓冲能不能被主机按 stride 解释。AFBC **不能**：按线性解读那块内存得到的是一张
/// 错位的图。这一位不是"方便与否"，是"读出来对不对"。
#[must_use]
pub fn host_mappable(image: &Image) -> bool {
    image.format != PixelFormat::AfbcYuv420_10bit
}

#[derive(Debug)]
struct Entry {
    image: Image,
    generation: u64,
    in_use: bool,
}

#[derive(Debug)]
struct TableState {
    entries: HashMap<u64, Entry>,
    next_allocation: u64,
    adoptions: u64,
    alive: bool,
}

/// 外来 DMA-BUF 的登记表。
#[derive(Debug)]
pub struct AdoptedDmaBufTable {
    state: Mutex<TableState>,
}

impl AdoptedDmaBufTable {
    /// 新建一张空表。
    #[must_use]
    pub fn create() -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(TableState {
                entries: HashMap::new(),
                next_allocation: 1,
                adoptions: 0,
                alive: true,
            }),
        })
    }

    fn lock(&self) -> MutexGuard<'_, TableState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// 收养一块外来缓冲，得到一个写租约。
    ///
    /// 描述符与权限由 [`describe_image`] / [`host_mappable`] 推出来，布局由
    /// [`layout_token_for`] 推出来——**不让调用方自己填**。
    ///
    /// # Errors
    ///
    /// `Image` 不合法或没有 lease 返回 [`ErrorCode::InvalidArgument`]；表已标记丢失
    /// 返回 [`ErrorCode::DeviceLost`]。
    pub fn adopt(self: &Arc<Self>, image: Image) -> Result<WritableLease> {
        image.validate()?;
        if image.lease.is_none() {
            // 没有 lease 就没人保证那块内存活着。
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "收养的 DMA-BUF 必须带着让它存活的 lease",
            ));
        }
        describe_image(&image)?;
        let mut state = self.lock();
        if !state.alive {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::DeviceLost,
                "收养表已标记为丢失，不再收养",
            ));
        }
        let id = state.next_allocation;
        state.next_allocation = id.saturating_add(1);
        // **每次收养一个新号，不复用。** 收养的每一帧是解码器**另外**一块缓冲，给它旧号
        // 会让按分配身份缓存的导入交出上一帧的纹理。
        let mut access = Access::DEVICE_READ | Access::DEVICE_COPY_SOURCE | Access::EXPORTABLE;
        if host_mappable(&image) {
            access |= Access::HOST_MAPPABLE;
        }
        let resource = ResourceDescriptor {
            domain: DMABUF_DOMAIN,
            allocation: AllocationId::new(id),
            generation: 1,
            size_in_bytes: image.size_bytes as u64,
            access,
            layout: layout_token_for(&image),
        };
        state.entries.insert(
            id,
            Entry {
                image,
                generation: 1,
                in_use: true,
            },
        );
        state.adoptions = state.adoptions.saturating_add(1);
        drop(state);
        let owner: Arc<dyn ResourceOwner> = Arc::clone(self) as Arc<dyn ResourceOwner>;
        Ok(WritableLease::new(resource, owner))
    }

    /// 标记丢失：不再收养，租约释放时也不再回收。
    pub fn mark_lost(&self) {
        self.lock().alive = false;
    }

    /// 当前还被租约持有的收养数。
    #[must_use]
    pub fn live_count(&self) -> usize {
        self.lock().entries.len()
    }

    /// 累计收养次数。
    #[must_use]
    pub fn adoption_count(&self) -> u64 {
        self.lock().adoptions
    }
}

impl ImageSource for AdoptedDmaBufTable {
    fn image_for(&self, resource: &ResourceDescriptor) -> Result<Image> {
        // AllocationId 只在域内唯一，所以域不对就一定不是这里的。
        if resource.domain != DMABUF_DOMAIN {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "这个描述符不在 DMA-BUF 域上",
            ));
        }
        let state = self.lock();
        match state.entries.get(&resource.allocation.value()) {
            Some(entry) if entry.in_use && entry.generation == resource.generation => {
                Ok(entry.image.clone())
            }
            _ => Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "收养表里没有这块缓冲（或代次已过期）",
            )),
        }
    }
}

impl ResourceOwner for AdoptedDmaBufTable {
    fn on_lease_released(&self, descriptor: &ResourceDescriptor) {
        // **整条登记删掉**，不是标记空闲：这块缓冲不是我们的，松手就该让
        // `Image::lease` 去决定它什么时候真的被释放。
        let removed = self.lock().entries.remove(&descriptor.allocation.value());
        // 在锁外释放 lease：它的析构可能回调解码器。
        drop(removed);
    }

    fn alive(&self) -> bool {
        self.lock().alive
    }
}
