// SPDX-License-Identifier: LicenseRef-Proprietary

//! 解码输出的队列与 `VideoDecoding` 的协议语义。
//!
//! **这里没有任何一家硬件。** 队列深度、背压、`FormatChanged` 的时机、flush 之后要重新
//! 宣告格式——这些是协议的事，与哪个硬件解的码无关。MPP 与 `VideoToolbox` 要的是同一份：
//! 各写一份的结果是同一套时序语义长出两种实现，然后慢慢分叉。

use std::collections::VecDeque;
use std::sync::Arc;

use pano_contracts::{
    ChannelOrder, ColorMatrix, ColorPrimaries, ColorRange, Completion, DecodedPicture,
    ImageDescriptor, ImageSurface, P010Buffer, ReceiveOutcome, Rect, ResourceAccess,
    ResourceDomainId, SampleType, TransferFunction,
};
use pano_core::{Error, ErrorCode, MediaTime, Result, domain};
use pano_interop_dmabuf::{AdoptedDmaBufTable, Image, describe_image};
use pano_provider_host::{HostResourceAccess, HostResourcePool};

/// 队列上限。满了返回 `WouldBlock`——那是背压信号，不是错误。
///
/// 取 8 是因为硬件解码器的重排序窗口远小于它，而再大也只是多攒几帧未被消费的 8K P010，
/// 每帧 60 MiB。
pub const MAX_PENDING_FRAMES: usize = 8;

/// 一帧解码输出：主机 P010、原生 DMA-BUF 或已经持有资源租约的 `ImageSurface`。
///
/// 三个载荷恰有其一有效，队列在收下时检查载荷类型和域。不模板化：模板会让"这一帧是
/// 主机的还是总线上的"从类型上消失，而那件事恰恰要看得见。
#[derive(Clone, Debug, Default)]
pub struct QueuedDecodedFrame {
    /// 呈现时间。
    pub presentation_time: MediaTime,
    /// 时长。
    pub duration: MediaTime,
    /// 主机 P010 载荷。
    pub host: Option<Arc<P010Buffer>>,
    /// 原生 DMA-BUF 载荷。
    pub native: Option<Arc<Image>>,
    /// 已发布的面。
    pub surface: ImageSurface,
}

/// 旧名字。调用方不必改。
pub type HostDecodedFrame = QueuedDecodedFrame;

/// P010 的图像描述。**颜色学显式写出来**，不让下游去猜。
#[must_use]
pub fn p010_descriptor(width: u32, height: u32) -> ImageDescriptor {
    let mut descriptor = ImageDescriptor {
        width,
        height,
        sample: SampleType::Unorm16,
        channels: ChannelOrder::Yuv420SemiPlanar,
        bits_per_sample: 10,
        has_alpha: false,
        valid_region: Rect {
            x: 0,
            y: 0,
            width,
            height,
        },
        ..ImageDescriptor::default()
    };
    // P010 是 BT.2020 / PQ 的 limited range——**显式写出来**。让它保持 unspecified 会让
    // 下游的转换各自猜，而猜错不会报错。
    descriptor.color.primaries = ColorPrimaries::Bt2020;
    descriptor.color.transfer = TransferFunction::Pq;
    descriptor.color.matrix = ColorMatrix::Bt2020Ncl;
    descriptor.color.range = ColorRange::Limited;
    descriptor
}

/// 队列只收一种载荷。
#[derive(Debug)]
enum Payload {
    /// 已持有租约、且位于这个域上的面。
    Surface(ResourceDomainId),
    /// 主机 P010，发布时拷进这个池。
    Host(Arc<HostResourcePool>),
    /// 原生 DMA-BUF，发布时登记进这张收养表。
    Native(Arc<AdoptedDmaBufTable>),
}

/// 解码输出队列。
#[derive(Debug)]
pub struct DecodedFrameQueue {
    payload: Payload,
    ready: VecDeque<QueuedDecodedFrame>,
    format: ImageDescriptor,
    /// 上一次宣告过的格式。与 `format` 不同时下一次 receive 报 `FormatChanged`。
    announced: ImageDescriptor,
    finished: bool,
    rejected: usize,
}

fn internal(message: &str) -> Error {
    Error::new(domain::PLATFORM, ErrorCode::InternalError, message)
}

impl DecodedFrameQueue {
    fn with_payload(payload: Payload) -> Self {
        Self {
            payload,
            ready: VecDeque::new(),
            format: ImageDescriptor::default(),
            announced: ImageDescriptor::default(),
            finished: false,
            rejected: 0,
        }
    }

    /// 只收已发布、位于 `domain` 上的面的队列。
    #[must_use]
    pub fn for_surfaces(domain: ResourceDomainId) -> Self {
        Self::with_payload(Payload::Surface(domain))
    }

    /// 只收主机帧的队列。
    #[must_use]
    pub fn for_host(pool: Arc<HostResourcePool>) -> Self {
        Self::with_payload(Payload::Host(pool))
    }

    /// 收原生 DMA-BUF 帧的队列。
    ///
    /// `adoptions` 是把解码器的缓冲登记成租约的那张表——**必须给**：没有它，一帧原生输出
    /// 就没法落在 DMA-BUF 域上，而"悄悄搬到主机域"会让计划里记的域与实际不符。
    #[must_use]
    pub fn for_native(adoptions: Arc<AdoptedDmaBufTable>) -> Self {
        Self::with_payload(Payload::Native(adoptions))
    }

    /// 队列是否已满。满了要返回 `WouldBlock`。
    #[must_use]
    pub fn full(&self) -> bool {
        self.ready.len() >= MAX_PENDING_FRAMES
    }

    /// 收下一批刚解出来的帧。载荷与这个队列的类型不符时**丢掉并记下来**——见
    /// [`DecodedFrameQueue::rejected_count`]。
    pub fn push(&mut self, frames: Vec<QueuedDecodedFrame>) {
        for frame in frames {
            // 载荷必须与这个队列的类型对上，而且恰有其一。
            let accepted = match &self.payload {
                Payload::Surface(domain) => {
                    frame.surface.valid()
                        && frame.surface.domain() == *domain
                        && frame.host.is_none()
                        && frame.native.is_none()
                }
                Payload::Host(_) => {
                    frame.host.is_some() && frame.native.is_none() && !frame.surface.valid()
                }
                Payload::Native(_) => {
                    frame.native.is_some() && frame.host.is_none() && !frame.surface.valid()
                }
            };
            if accepted {
                self.ready.push_back(frame);
            } else {
                self.rejected += 1;
            }
        }
    }

    /// 因为载荷类型不符而被丢掉的帧数。它不该是非零。
    #[must_use]
    pub fn rejected_count(&self) -> usize {
        self.rejected
    }

    /// 排空结束：之后队列空了就是 `EndOfStream`。
    pub fn mark_finished(&mut self) {
        self.finished = true;
    }

    /// seek：丢掉队列并重新开始宣告格式。已经交出去的面不受影响——它们由租约管着。
    pub fn reset(&mut self) {
        self.ready.clear();
        self.finished = false;
        // 新的 epoch：下一次 receive 要重新宣告格式。
        self.announced = ImageDescriptor::default();
    }

    /// 最近一帧的格式。
    ///
    /// # Errors
    ///
    /// 还没有解出任何一帧时返回 [`ErrorCode::NotReady`]。
    pub fn current_format(&self) -> Result<ImageDescriptor> {
        if !self.format.valid() {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::NotReady,
                "还没有解出任何一帧，格式未知",
            ));
        }
        Ok(self.format)
    }

    /// 队列里待取的帧数。
    #[must_use]
    pub fn pending_count(&self) -> usize {
        self.ready.len()
    }

    /// 是否已排空结束。
    #[must_use]
    pub fn finished(&self) -> bool {
        self.finished
    }

    /// 取下一帧。
    ///
    /// 格式变了要先返回 `FormatChanged`，**这一帧留在队列里**：调用方重新准备好下游之后
    /// 再来取。
    ///
    /// # Errors
    ///
    /// 描述或发布失败时返回错误；那一帧留在队列里。
    pub fn receive(&mut self, output: &mut DecodedPicture) -> Result<ReceiveOutcome> {
        let Some(frame) = self.ready.front() else {
            // 排空完且队列空了才是 EndOfStream。没排空就只是"暂时没有"。
            return Ok(if self.finished {
                ReceiveOutcome::EndOfStream
            } else {
                ReceiveOutcome::NotReady
            });
        };
        self.format = descriptor_of(frame)?;
        if self.format != self.announced {
            self.announced = self.format;
            return Ok(ReceiveOutcome::FormatChanged);
        }

        let surface = self.publish(frame)?;
        output.image = surface;
        // **时间随帧走。**
        output.presentation_time = frame.presentation_time;
        output.duration = frame.duration;
        self.ready.pop_front();
        Ok(ReceiveOutcome::Produced)
    }

    fn publish(&self, frame: &QueuedDecodedFrame) -> Result<ImageSurface> {
        if frame.surface.valid() {
            return Ok(frame.surface.clone());
        }
        if let Some(native) = &frame.native {
            return self.publish_native(native);
        }
        self.publish_host(frame)
    }

    fn publish_native(&self, native: &Image) -> Result<ImageSurface> {
        let Payload::Native(adoptions) = &self.payload else {
            return Err(internal(
                "原生输出却没有收养表，这一帧无法落在 DMA-BUF 域上",
            ));
        };
        let descriptor = describe_image(native)?;
        // **不拷一个字节。** 收养做的是登记；`Image::lease` 负责让它活着。
        let lease = adoptions.adopt(native.clone())?;
        // 解码器交出帧时那块内存已经可读，所以这里的"立即就绪"是真的。
        let published = lease.publish(Completion::immediate())?;
        Ok(ImageSurface::new(descriptor, published))
    }

    fn publish_host(&self, frame: &QueuedDecodedFrame) -> Result<ImageSurface> {
        let (Payload::Host(pool), Some(host)) = (&self.payload, &frame.host) else {
            return Err(internal("hostP010 配置却拿到一帧没有主机存储的输出"));
        };
        // 载荷自己声明的尺寸必须与它的存储对得上，否则下面按行拷贝会越界。
        host.view().validate()?;
        let descriptor = p010_descriptor(host.width, host.height);
        let lease = pool.acquire_image(&descriptor)?;
        {
            let access = HostResourceAccess::new(Arc::clone(pool));
            let view = access.map_output(&lease, &descriptor)?;
            let luma = view.plane(0)?;
            let chroma = view.plane(1)?;

            // **逐行拷。** 当前的主机池行跨度总是紧密排列，与整块拷贝语义相同；但那是池的
            // 实现细节而不是契约。
            let width = descriptor.width as usize;
            let row_bytes = width * size_of::<u16>();
            if luma.row_stride < row_bytes || chroma.row_stride < row_bytes {
                return Err(internal("主机池的行跨度小于 P010 一行的字节数"));
            }
            for row in 0..descriptor.height as usize {
                let source = host.luma[row * width..(row + 1) * width]
                    .as_ptr()
                    .cast::<u8>();
                let target = luma.data.wrapping_add(row * luma.row_stride);
                // SAFETY: 映射在本块内有效，`map_output` 已核对描述不超出分配，所以第 `row`
                // 行的 `row_bytes` 字节落在映射内；源切片恰有 `row_bytes` 字节；两者属于
                // 不同的分配。
                unsafe { core::ptr::copy_nonoverlapping(source, target, row_bytes) };
            }
            for row in 0..chroma.height as usize {
                let source = host.chroma[row * width..(row + 1) * width]
                    .as_ptr()
                    .cast::<u8>();
                let target = chroma.data.wrapping_add(row * chroma.row_stride);
                // SAFETY: 同上；色度平面有 `chroma.height` 行，每行 `row_bytes` 字节。
                unsafe { core::ptr::copy_nonoverlapping(source, target, row_bytes) };
            }
        }
        let published = lease.publish(Completion::immediate())?;
        Ok(ImageSurface::new(descriptor, published))
    }
}

/// 这一帧的逻辑描述。`receive` 与 `publish` 用的是同一个来源。
fn descriptor_of(frame: &QueuedDecodedFrame) -> Result<ImageDescriptor> {
    if frame.surface.valid() {
        return Ok(*frame.surface.descriptor());
    }
    if let Some(host) = &frame.host {
        return Ok(p010_descriptor(host.width, host.height));
    }
    if let Some(native) = &frame.native {
        // 原生帧的描述由那块缓冲说：`describe_image` 是唯一的翻译处。
        return describe_image(native);
    }
    Err(internal("队列里有一帧两种载荷都为空"))
}
