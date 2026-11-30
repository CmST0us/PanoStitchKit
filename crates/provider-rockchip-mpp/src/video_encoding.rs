// SPDX-License-Identifier: LicenseRef-Proprietary

//! MPP 编码器的 `VideoEncoding` 适配：Linux 侧的**输出口**。
//!
//! 在它之前，`capabilities::VIDEO_ENCODING` 只有 Apple 一个实现。于是板子上的
//! `PanoramaSession` 即使解得了码、拼得出画，`openEncoder()` 也开不出编码器——新链在
//! Linux 上没有产品路径的出口。这是 P5 的必要条件之一。
//!
//! 与解码侧对称的三件事，都是**这条协议关心而编码器本身不关心**的：
//!
//! - 背压是**信号**而不是错误：队列满返回 `WouldBlock`，调用方等 credit；
//! - `accepted_input_format()` 要如实说出它收什么，计划编译据此决定要不要插转换节点，
//!   而不是假定"位深一样就能直接喂"；
//! - 时间随帧走。[`TimedPicture`] 带着呈现时间与时长，编码器不按提交顺序编号——那在
//!   丢帧或变帧率时立刻就错。
//!
//! 编码工作在线程内串行执行；队列同时限制输入、在途和待取样本总数。drain 等到所有已
//! 接收帧完成，析构等待在途设备操作并丢弃尚未开始的帧。

use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;

use pano_contracts::{
    ChannelOrder, EncodedSample, ImageDescriptor, MappedPlane, ReceiveOutcome, ResourceAccess,
    SampleType, SubmitOutcome, TimedPicture, VideoEncoderFactory, VideoEncoderRequest,
    VideoEncoding, domains,
};
use pano_core::{Error, ErrorCode, Result, Status, domain};
use pano_interop_dmabuf::{DMABUF_DOMAIN, ImageSource};

use crate::hevc_encoder::{
    EncodedAccessUnit, EncoderInput, HevcEncoder, HevcEncoderConfig, HostNv12Frame,
    HostP010EncodeFrame, mpp_encoder_available, mpp_main10_encoder_available,
    validate_encoder_config,
};

/// 包含已编码未取走的样本，防止消费者停止时无界增长。
const MAX_PENDING: usize = 3;

fn is_nv12(descriptor: &ImageDescriptor) -> bool {
    descriptor.sample == SampleType::Unorm8
        && descriptor.channels == ChannelOrder::Yuv420SemiPlanar
        && descriptor.bits_per_sample == 8
}

/// P010：`bits_per_sample` 是**有效位**（10），不是容器位宽——见
/// `ImageDescriptor::bits_per_sample` 的说明。
fn is_p010(descriptor: &ImageDescriptor) -> bool {
    descriptor.sample == SampleType::Unorm16
        && descriptor.channels == ChannelOrder::Yuv420SemiPlanar
        && descriptor.bits_per_sample == 10
}

fn is_rgba8(descriptor: &ImageDescriptor) -> bool {
    descriptor.sample == SampleType::Unorm8
        && descriptor.channels == ChannelOrder::Rgba
        && descriptor.bits_per_sample == 8
}

fn unsupported(message: &str) -> Error {
    Error::new(domain::PLATFORM, ErrorCode::Unsupported, message)
}

/// 请求翻译成编码器配置。**不认识的组合如实拒绝**，不去猜。
fn config_for(request: &VideoEncoderRequest) -> Result<HevcEncoderConfig> {
    if request.codec != "hevc" {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::Unsupported,
            format!("这个 provider 只编 HEVC：{}", request.codec),
        ));
    }
    if !request.input.valid() {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::InvalidArgument,
            "编码请求缺少合法的输入描述",
        ));
    }
    let mut config = HevcEncoderConfig {
        color: request.input.color,
        width: request.input.width,
        height: request.input.height,
        ..HevcEncoderConfig::default()
    };
    if request.frame_rate_numerator != 0 && request.frame_rate_denominator != 0 {
        config.frame_rate_numerator = request.frame_rate_numerator;
        config.frame_rate_denominator = request.frame_rate_denominator;
    }
    // 请求里 0 表示"由实现决定"，这一层给它一个确定值——`validate_encoder_config` 不
    // 接受 0，因为导出的可复现性依赖一个明确的 GOP。
    if request.keyframe_interval != 0 {
        config.keyframe_interval = request.keyframe_interval;
    }

    let dma_buf = request.input_domain == DMABUF_DOMAIN;
    let host = !request.input_domain.valid() || request.input_domain == domains::HOST;
    if is_nv12(&request.input) {
        if host {
            config.input = EncoderInput::HostNv12;
        } else if dma_buf {
            config.input = EncoderInput::NativeNv12;
        } else {
            return Err(unsupported("NV12 输入只接主机域或 DMA-BUF 域")
                .with("domain", request.input_domain.name()));
        }
    } else if is_p010(&request.input) {
        // 产品的 ordinary Main10 链就是这一档。DMA-BUF 里的 10 bit 另算：那要一个
        // `NativeP010` 与对应的对齐约定，没人验过之前不声明支持。
        if !host {
            return Err(
                unsupported("P010 输入目前只接主机域").with("domain", request.input_domain.name())
            );
        }
        config.input = EncoderInput::HostP010;
    } else if is_rgba8(&request.input) {
        // RGBA 只走 DMA-BUF：硬件自己做 RGB→YUV，而主机那一路没有对应的实现——**不要**
        // 替调用方先转一遍，那会让一次隐式转换藏在编码器里。
        if !dma_buf {
            return Err(unsupported("RGBA8 输入只接 DMA-BUF 域"));
        }
        config.input = EncoderInput::NativeRgba8;
    } else {
        return Err(unsupported("这个编码器只接 NV12、P010 或 RGBA8 的输入")
            .with("descriptor", request.input.describe()));
    }
    validate_encoder_config(&config)?;
    Ok(config)
}

/// 工作线程与调用方共享的状态。
#[derive(Default)]
struct Queue {
    queued: VecDeque<TimedPicture>,
    ready: VecDeque<EncodedSample>,
    failure: Option<Error>,
    outstanding: usize,
    active: bool,
    finished: bool,
    stopping: bool,
}

#[derive(Default)]
struct Shared {
    queue: Mutex<Queue>,
    changed: Condvar,
}

impl Shared {
    /// 锁。工作线程里没有会 panic 的代码，中毒只可能来自调用方线程上的 panic；那时
    /// 状态仍然一致（每次修改都在一个临界区内完成），照常使用。
    fn lock(&self) -> MutexGuard<'_, Queue> {
        self.queue.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn wait_while<'a>(
        &self,
        guard: MutexGuard<'a, Queue>,
        condition: impl FnMut(&mut Queue) -> bool,
    ) -> MutexGuard<'a, Queue> {
        self.changed
            .wait_while(guard, condition)
            .unwrap_or_else(PoisonError::into_inner)
    }
}

/// 工作线程持有的编码器与输入来源。
struct Worker {
    encoder: HevcEncoder,
    /// 输入是不是 P010。**从接受的描述里算一次**，不在每帧重新判断——两处各判一遍就有
    /// 两份可以分叉的事实，而分叉的那一刻色度平面会整段错位。
    ten_bit: bool,
    host_access: Option<Arc<dyn ResourceAccess>>,
    source: Option<Arc<dyn ImageSource>>,
}

/// 映射平面上 `rows` 行、每行 `row_bytes` 字节至少要多少字节。
fn mapped_bytes(plane: &MappedPlane, rows: usize, row_bytes: usize) -> Option<usize> {
    if plane.data.is_null() || plane.row_stride < row_bytes || (plane.height as usize) < rows {
        return None;
    }
    if rows == 0 {
        return Some(0);
    }
    (rows - 1)
        .checked_mul(plane.row_stride)?
        .checked_add(row_bytes)
}

fn incompatible(message: &str) -> Error {
    Error::new(domain::PLATFORM, ErrorCode::IncompatibleSurface, message)
}

impl Worker {
    fn encode_one(&mut self, frame: &TimedPicture, last: bool) -> Result<EncodedAccessUnit> {
        if !frame.image.valid() {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "提交的帧没有有效的面",
            ));
        }
        // 持有句柄不等于可以读。
        frame.image.ready().wait()?;
        if let Some(source) = &self.source {
            if frame.image.domain() != DMABUF_DOMAIN {
                return Err(incompatible("这个编码器配的是 DMA-BUF 输入")
                    .with("domain", frame.image.domain().name()));
            }
            let image = source.image_for(frame.image.lease().descriptor())?;
            return self.encoder.encode_dmabuf(
                &image,
                frame.presentation_time,
                frame.duration,
                last,
            );
        }
        if frame.image.domain() != domains::HOST {
            return Err(incompatible("这个编码器配的是主机输入")
                .with("domain", frame.image.domain().name()));
        }
        let Some(host_access) = &self.host_access else {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "主机输入需要一个 ResourceAccess 来映射那一帧",
            ));
        };
        let view = host_access.map_read(&frame.image)?;
        // NV12 是**两个平面**。只取第 0 个平面再按宽高推色度的位置，会在带 padding 的池
        // 上错位——`MappedImageView` 把平面分开列出来正是为了这一点。
        let luma = view.plane(0)?;
        let chroma = view.plane(1)?;
        let width = frame.image.descriptor().width;
        let height = frame.image.descriptor().height;
        let sample_bytes = if self.ten_bit { 2 } else { 1 };
        let row_bytes = width as usize * sample_bytes;
        let luma_bytes = mapped_bytes(&luma, height as usize, row_bytes);
        let chroma_bytes = mapped_bytes(&chroma, height as usize / 2, row_bytes);
        let (Some(luma_bytes), Some(chroma_bytes)) = (luma_bytes, chroma_bytes) else {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::OutOfBounds,
                "映射出的平面比帧的尺寸小",
            ));
        };
        if self.ten_bit {
            // P010 的两个平面也是 u16，行跨度按字节声明。**不要**把它塞进
            // `HostNv12Frame`：那一份的平面是 u8、行跨度按样本算，混用会让色度平面整段
            // 错位而不报错。
            if luma.data.align_offset(2) != 0
                || chroma.data.align_offset(2) != 0
                || luma_bytes % 2 != 0
                || chroma_bytes % 2 != 0
            {
                return Err(Error::new(
                    domain::PLATFORM,
                    ErrorCode::InvalidArgument,
                    "P010 的平面必须按两字节对齐",
                ));
            }
            // SAFETY: 映射视图 `view` 在本函数内一直存活，平面 0 从 data 起至少
            // luma_bytes 字节可读（行跨度与行数已核对）；data 按两字节对齐、长度是偶数。
            #[expect(clippy::cast_ptr_alignment, reason = "上面已核对两字节对齐")]
            let luma_samples = unsafe {
                core::slice::from_raw_parts(luma.data.cast_const().cast::<u16>(), luma_bytes / 2)
            };
            // SAFETY: 同上，平面 1 从 data 起至少 chroma_bytes 字节可读，按两字节对齐。
            #[expect(clippy::cast_ptr_alignment, reason = "上面已核对两字节对齐")]
            let chroma_samples = unsafe {
                core::slice::from_raw_parts(
                    chroma.data.cast_const().cast::<u16>(),
                    chroma_bytes / 2,
                )
            };
            let host = HostP010EncodeFrame {
                width,
                height,
                luma: luma_samples,
                chroma: chroma_samples,
                luma_row_stride_bytes: luma.row_stride,
                chroma_row_stride_bytes: chroma.row_stride,
            };
            return self.encoder.encode_host_p010(
                &host,
                frame.presentation_time,
                frame.duration,
                last,
            );
        }
        // SAFETY: 映射视图 `view` 在本函数内一直存活，平面 0 从 data 起至少 luma_bytes
        // 字节可读（行跨度与行数已核对）。
        let luma_samples =
            unsafe { core::slice::from_raw_parts(luma.data.cast_const(), luma_bytes) };
        // SAFETY: 同上，平面 1 从 data 起至少 chroma_bytes 字节可读。
        let chroma_samples =
            unsafe { core::slice::from_raw_parts(chroma.data.cast_const(), chroma_bytes) };
        let host = HostNv12Frame {
            width,
            height,
            luma: luma_samples,
            chroma: chroma_samples,
            luma_row_stride: luma.row_stride,
            chroma_row_stride: chroma.row_stride,
        };
        self.encoder
            .encode_host(&host, frame.presentation_time, frame.duration, last)
    }

    fn run(mut self, shared: &Shared) {
        let mut guard = shared.lock();
        loop {
            guard = shared.wait_while(guard, |queue| !queue.stopping && queue.queued.is_empty());
            if guard.stopping {
                return;
            }
            let Some(frame) = guard.queued.pop_front() else {
                continue;
            };
            guard.active = true;
            drop(guard);
            let unit = self.encode_one(&frame, false);
            // 设备已完成才能释放输入 lease。
            drop(frame);
            guard = shared.lock();
            guard.active = false;
            match unit {
                Err(error) => {
                    guard.failure = Some(error);
                    guard.queued.clear();
                    shared.changed.notify_all();
                    return;
                }
                Ok(unit) => {
                    // FIXQP 无 B 帧，保持原来的 DTS/PTS 与参数集。
                    guard.ready.push_back(EncodedSample {
                        data: unit.data,
                        presentation_time: unit.presentation_time,
                        decode_time: unit.presentation_time,
                        duration: unit.duration,
                        keyframe: unit.keyframe,
                        decoder_configuration: unit.configuration,
                        dolby_vision_configuration: None,
                    });
                    shared.changed.notify_all();
                }
            }
        }
    }
}

/// 一路 MPP 编码，接在 [`VideoEncoding`] 协议上。
pub struct MppVideoEncoding {
    input: ImageDescriptor,
    shared: Arc<Shared>,
    worker: Option<JoinHandle<()>>,
}

impl core::fmt::Debug for MppVideoEncoding {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("MppVideoEncoding")
            .field("input", &self.input)
            .finish_non_exhaustive()
    }
}

impl MppVideoEncoding {
    /// 开一路。`source` 只在输入落在 DMA-BUF 域时需要（把描述符换成原生 `Image`）；
    /// 主机输入那一路传 `None`。给错时如实拒绝，而不是悄悄换一条路。
    ///
    /// # Errors
    ///
    /// 主机输入缺 `host_access`、DMA-BUF 输入缺 `source` 时返回
    /// [`ErrorCode::InvalidArgument`]；其余透传 [`HevcEncoder::create`] 的错误；工作线程
    /// 起不来时返回 [`ErrorCode::InternalError`]。
    pub fn create(
        config: &HevcEncoderConfig,
        input: ImageDescriptor,
        host_access: Option<Arc<dyn ResourceAccess>>,
        source: Option<Arc<dyn ImageSource>>,
    ) -> Result<Self> {
        let host_input = !config.input.is_native();
        if host_input && host_access.is_none() {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "主机输入需要一个 ResourceAccess 来映射那一帧",
            ));
        }
        if !host_input && source.is_none() {
            // 没有 ImageSource 就无从把描述符换成原生 `Image`。如实拒绝，而不是退回一条经
            // 主机的路——那会让一次零拷贝导出悄悄慢一倍。
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "DMA-BUF 输入需要一个 ImageSource",
            ));
        }
        let encoder = HevcEncoder::create(config)?;
        let worker = Worker {
            encoder,
            ten_bit: config.input == EncoderInput::HostP010,
            host_access,
            source,
        };
        let shared = Arc::new(Shared::default());
        let thread_shared = Arc::clone(&shared);
        let handle = std::thread::Builder::new()
            .name("pano-mpp-encode".to_owned())
            .spawn(move || worker.run(&thread_shared))
            .map_err(|error| {
                Error::new(
                    domain::PLATFORM,
                    ErrorCode::InternalError,
                    format!("MPP 编码线程起不来：{error}"),
                )
            })?;
        Ok(Self {
            input,
            shared,
            worker: Some(handle),
        })
    }

    /// 已接收、尚未被取走的帧数（排队、在途与待取之和）。
    #[must_use]
    pub fn pending_count(&self) -> usize {
        self.shared.lock().outstanding
    }
}

impl Drop for MppVideoEncoding {
    fn drop(&mut self) {
        {
            let mut guard = self.shared.lock();
            guard.stopping = true;
            guard.queued.clear();
        }
        self.shared.changed.notify_all();
        if let Some(worker) = self.worker.take() {
            // 工作线程没有会 panic 的代码；join 的错误只能是那种不该发生的 panic，此时
            // 析构里也没有更好的处理。
            let _ = worker.join();
        }
    }
}

impl VideoEncoding for MppVideoEncoding {
    fn submit(&mut self, frame: TimedPicture) -> Result<SubmitOutcome> {
        let mut guard = self.shared.lock();
        if let Some(failure) = &guard.failure {
            return Err(failure.clone());
        }
        if guard.finished {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::NotReady,
                "已经排空，不再接收新帧",
            ));
        }
        if !frame.image.valid() {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "提交的帧没有有效的面",
            ));
        }
        if guard.outstanding >= MAX_PENDING {
            return Ok(SubmitOutcome::WouldBlock);
        }
        guard.queued.push_back(frame);
        guard.outstanding += 1;
        drop(guard);
        self.shared.changed.notify_all();
        Ok(SubmitOutcome::Accepted)
    }

    fn receive(&mut self, output: &mut EncodedSample) -> Result<ReceiveOutcome> {
        let mut guard = self.shared.lock();
        // 满队列时等待一个 credit，避免 session 的有限排空重试预算被忙轮询耗尽。
        if guard.outstanding >= MAX_PENDING {
            guard = self.shared.wait_while(guard, |queue| {
                queue.failure.is_none() && queue.ready.is_empty()
            });
        }
        if let Some(failure) = &guard.failure {
            return Err(failure.clone());
        }
        let Some(sample) = guard.ready.pop_front() else {
            return Ok(if guard.finished {
                ReceiveOutcome::EndOfStream
            } else {
                ReceiveOutcome::NotReady
            });
        };
        *output = sample;
        guard.outstanding = guard.outstanding.saturating_sub(1);
        Ok(ReceiveOutcome::Produced)
    }

    fn drain(&mut self) -> Status {
        let mut guard = self.shared.lock();
        guard.finished = true;
        guard = self.shared.wait_while(guard, |queue| {
            queue.failure.is_none() && (!queue.queued.is_empty() || queue.active)
        });
        if let Some(failure) = &guard.failure {
            return Err(failure.clone());
        }
        Ok(())
    }

    fn accepted_input_format(&self) -> Result<ImageDescriptor> {
        Ok(self.input)
    }
}

/// 按 `capabilities::VIDEO_ENCODING` 注册的那个工厂。
///
/// 注册的是**工厂**，不是 [`VideoEncoding`]：编码器每一路一个，它持有这一路的分辨率、
/// 码率控制状态与参数集，两路共用会把它们混在一起而不报错。
#[derive(Clone, Default)]
pub struct MppVideoEncoderFactory {
    host_access: Option<Arc<dyn ResourceAccess>>,
    source: Option<Arc<dyn ImageSource>>,
}

impl core::fmt::Debug for MppVideoEncoderFactory {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("MppVideoEncoderFactory")
            .field("host_access", &self.host_access.is_some())
            .field("source", &self.source.is_some())
            .finish()
    }
}

impl MppVideoEncoderFactory {
    /// 以主机访问器与（可选的）DMA-BUF 描述符解析器构造。
    #[must_use]
    pub fn new(
        host_access: Option<Arc<dyn ResourceAccess>>,
        source: Option<Arc<dyn ImageSource>>,
    ) -> Self {
        Self {
            host_access,
            source,
        }
    }
}

impl VideoEncoderFactory for MppVideoEncoderFactory {
    fn supports(&self, request: &VideoEncoderRequest) -> bool {
        let Ok(config) = config_for(request) else {
            return false;
        };
        // **与 `open()` 一致。** 只看配置能不能解析的话，一个缺 ImageSource 的工厂会对
        // DMA-BUF 的请求说"能"，然后第一帧才失败——那正是 `supports()` 要避免的。
        match config.input {
            // **10 bit 能不能编是量出来的**，见 `mpp_main10_encoder_available`：RK3588
            // 上配了 Main10 也只交回 Main 8 bit，而在这里说"能"、到 `openEncoder` 再
            // 失败，正是这个协议禁止的答法。
            EncoderInput::HostP010 => self.host_access.is_some() && mpp_main10_encoder_available(),
            EncoderInput::HostNv12 => self.host_access.is_some() && mpp_encoder_available(),
            EncoderInput::NativeNv12 | EncoderInput::NativeRgba8 => {
                self.source.is_some() && mpp_encoder_available()
            }
        }
    }

    fn open(&self, request: &VideoEncoderRequest) -> Result<Box<dyn VideoEncoding>> {
        let config = config_for(request)?;
        // **主机输入那一路不要把 `source` 递进去。** 工厂上同时挂着 host_access 与
        // DMA-BUF 池是常态（板子上就是），而 `encode_one` 是按"手里有没有 source"分路
        // 的——递进去之后一帧主机面会被当成 DMA-BUF 面，报出来是"这个编码器配的是
        // DMA-BUF 输入"，而配置里写的明明是 `HostNv12`。板子上第一次跑真素材就撞在这里。
        let source = if config.input.is_native() {
            self.source.clone()
        } else {
            None
        };
        let encoder =
            MppVideoEncoding::create(&config, request.input, self.host_access.clone(), source)?;
        Ok(Box::new(encoder))
    }
}
