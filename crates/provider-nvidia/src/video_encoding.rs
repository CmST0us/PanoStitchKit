// SPDX-License-Identifier: LicenseRef-Proprietary

//! NVENC 编码器的 `VideoEncoding` 适配：桌面 Linux 侧的**输出口**。
//!
//! 与 MPP 那边对称的三件事：背压是信号（`WouldBlock`）、`accepted_input_format()` 如实
//! 说出收什么、时间随帧走。编码工作在线程内串行执行；队列同时限制输入、在途和待取样本
//! 总数。drain 等到所有已接收帧完成，析构等待在途设备操作并丢弃尚未开始的帧。
//!
//! 主机域接收 NV12 / P010。CUDA 域直接注册池中的双平面 P010 分配，工作线程
//! 持有输入租约直到 NVENC 返回该帧的码流。

use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;

use pano_contracts::{
    ChannelOrder, EncodedOutputReader, EncodedSample, ImageDescriptor, MappedPlane, ReceiveOutcome,
    ResourceAccess, SampleType, SubmitOutcome, TimedPicture, VideoEncoderFactory,
    VideoEncoderRequest, VideoEncoding, domains,
};
use pano_core::{Error, ErrorCode, Result, Status, domain, profile::TimelineScope};

use crate::context::CudaContext;
use crate::hevc_encoder::{
    EncodedAccessUnit, HevcEncoder, HevcEncoderConfig, HostNv12Frame, HostP010EncodeFrame,
    nvenc_available, nvenc_main10_available, validate_encoder_config,
};

/// 包含已编码未取走的样本，防止消费者停止时无界增长。
const MAX_PENDING: usize = 3;

fn is_nv12(descriptor: &ImageDescriptor) -> bool {
    descriptor.sample == SampleType::Unorm8
        && descriptor.channels == ChannelOrder::Yuv420SemiPlanar
        && descriptor.bits_per_sample == 8
}

fn is_p010(descriptor: &ImageDescriptor) -> bool {
    descriptor.sample == SampleType::Unorm16
        && descriptor.channels == ChannelOrder::Yuv420SemiPlanar
        && descriptor.bits_per_sample == 10
}

fn unsupported(message: &str) -> Error {
    Error::new(domain::PLATFORM, ErrorCode::Unsupported, message)
}

/// 请求翻译成编码器配置。**不认识的组合如实拒绝**，不去猜。
fn config_for(request: &VideoEncoderRequest) -> Result<HevcEncoderConfig> {
    if request.codec != "hevc" {
        return Err(unsupported(&format!(
            "这个 provider 只编 HEVC：{}",
            request.codec
        )));
    }
    if !request.input.valid() {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::InvalidArgument,
            "编码请求缺少合法的输入描述",
        ));
    }
    let host = !request.input_domain.valid() || request.input_domain == domains::HOST;
    if !(host || request.input_domain == crate::CUDA_DOMAIN && is_p010(&request.input)) {
        return Err(unsupported("NVENC 输入需要主机 NV12/P010 或 CUDA P010")
            .with("domain", request.input_domain.name()));
    }
    let ten_bit = if is_p010(&request.input) {
        true
    } else if is_nv12(&request.input) {
        false
    } else {
        return Err(unsupported("这个编码器只接 NV12 或 P010 的输入")
            .with("descriptor", request.input.describe()));
    };
    let mut config = HevcEncoderConfig {
        color: request.input.color,
        width: request.input.width,
        height: request.input.height,
        ten_bit,
        ..HevcEncoderConfig::default()
    };
    if request.average_bitrate != 0 {
        config.average_bitrate = request.average_bitrate;
    }
    if request.frame_rate_numerator != 0 && request.frame_rate_denominator != 0 {
        config.frame_rate_numerator = request.frame_rate_numerator;
        config.frame_rate_denominator = request.frame_rate_denominator;
    }
    if request.keyframe_interval != 0 {
        config.keyframe_interval = request.keyframe_interval;
    }
    validate_encoder_config(&config)?;
    Ok(config)
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum OutputDelivery {
    #[default]
    Poll,
    Reader,
    Closed,
}

/// 工作线程与调用方共享的状态。
#[derive(Default)]
struct Queue {
    queued: VecDeque<TimedPicture>,
    ready: VecDeque<EncodedSample>,
    output: OutputDelivery,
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
    /// 状态仍然一致，照常使用。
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

struct OutputReader(Arc<Shared>);

impl EncodedOutputReader for OutputReader {
    fn next_sample(&mut self) -> Result<Option<EncodedSample>> {
        let mut queue = self.0.wait_while(self.0.lock(), |q| {
            q.ready.is_empty()
                && q.failure.is_none()
                && !q.stopping
                && q.output == OutputDelivery::Reader
                && !(q.finished && q.queued.is_empty() && !q.active)
        });
        if let Some(error) = &queue.failure {
            return Err(error.clone());
        }
        let sample = queue.ready.pop_front();
        if sample.is_some() {
            queue.outstanding -= 1;
            self.0.changed.notify_all();
        }
        Ok(sample)
    }
}

impl Drop for OutputReader {
    fn drop(&mut self) {
        let mut queue = self.0.lock();
        if queue.output == OutputDelivery::Reader
            && !queue.finished
            && !queue.stopping
            && queue.failure.is_none()
        {
            queue.failure = Some(Error::new(
                domain::PLATFORM,
                ErrorCode::Cancelled,
                "Encoded output reader stopped",
            ));
            queue.queued.clear();
        }
        self.0.changed.notify_all();
    }
}

/// 工作线程持有的编码器与输入来源。
struct Worker {
    pool: Option<Arc<crate::CudaResourcePool>>,
    encoder: HevcEncoder,
    /// 输入是不是 P010。从接受的描述里算一次，不在每帧重新判断。
    ten_bit: bool,
    host_access: Arc<dyn ResourceAccess>,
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

impl Worker {
    fn encode_one(&mut self, frame: &TimedPicture, last: bool) -> Result<EncodedAccessUnit> {
        if !frame.image.valid() {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "提交的帧没有有效的面",
            ));
        }
        if frame.image.domain() == crate::CUDA_DOMAIN {
            let pool = self
                .pool
                .as_ref()
                .ok_or_else(|| unsupported("CUDA 输入未配置"))?;
            let mut preparing = TimelineScope::new("nvenc.input_ready", frame.presentation_time, 0);
            let stream = self.encoder.device_input_stream()?;
            // SAFETY: the encoder reads on this stream and retains the input until bitstream lock.
            let surface = unsafe { pool.encoder_surface(frame.image.lease(), stream) }?;
            preparing.finish();
            let planes = surface.planes;
            let d = frame.image.descriptor();
            if !is_p010(d)
                || planes.luma.height != d.height
                || planes.luma.row_stride < d.width as usize * 2
                || planes.chroma.pointer != planes.luma.pointer + planes.luma.bytes as u64
            {
                return Err(unsupported("CUDA P010 布局不匹配"));
            }
            return self.encoder.encode_device(
                surface,
                frame.presentation_time,
                frame.duration,
                last,
            );
        }
        frame.image.ready().wait()?;
        if frame.image.domain() != domains::HOST {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::IncompatibleSurface,
                "这个编码器配的是主机输入",
            )
            .with("domain", frame.image.domain().name()));
        }
        let view = self.host_access.map_read(&frame.image)?;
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
            // SAFETY: 映射视图 view 在本函数内一直存活，平面 0 从 data 起至少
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
        // SAFETY: 映射视图 view 在本函数内一直存活，平面 0 从 data 起至少 luma_bytes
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
                    pano_core::profile::Timeline::event(
                        "nvenc.output_ready",
                        unit.presentation_time,
                        0,
                        0,
                        'I',
                    );
                    // 无 B 帧，DTS == PTS。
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

/// 一路 NVENC 编码，接在 [`VideoEncoding`] 协议上。
pub struct NvidiaVideoEncoding {
    input: ImageDescriptor,
    shared: Arc<Shared>,
    worker: Option<JoinHandle<()>>,
}

impl core::fmt::Debug for NvidiaVideoEncoding {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("NvidiaVideoEncoding")
            .field("input", &self.input)
            .finish_non_exhaustive()
    }
}

impl NvidiaVideoEncoding {
    /// 开一路。
    ///
    /// # Errors
    ///
    /// 透传 [`HevcEncoder::create`] 的错误；工作线程起不来时返回
    /// [`ErrorCode::InternalError`]。
    pub fn create(
        context: Arc<CudaContext>,
        config: &HevcEncoderConfig,
        input: ImageDescriptor,
        host_access: Arc<dyn ResourceAccess>,
    ) -> Result<Self> {
        Self::create_with_pool(context, config, input, host_access, None)
    }

    fn create_with_pool(
        context: Arc<CudaContext>,
        config: &HevcEncoderConfig,
        input: ImageDescriptor,
        host_access: Arc<dyn ResourceAccess>,
        pool: Option<Arc<crate::CudaResourcePool>>,
    ) -> Result<Self> {
        let encoder = HevcEncoder::create(context, config)?;
        let worker = Worker {
            pool,
            encoder,
            ten_bit: config.ten_bit,
            host_access,
        };
        let shared = Arc::new(Shared::default());
        let thread_shared = Arc::clone(&shared);
        let handle = std::thread::Builder::new()
            .name("pano-nvenc-encode".to_owned())
            .spawn(move || worker.run(&thread_shared))
            .map_err(|error| {
                Error::new(
                    domain::PLATFORM,
                    ErrorCode::InternalError,
                    format!("NVENC 编码线程起不来：{error}"),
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

impl Drop for NvidiaVideoEncoding {
    fn drop(&mut self) {
        {
            let mut guard = self.shared.lock();
            guard.stopping = true;
            guard.queued.clear();
        }
        self.shared.changed.notify_all();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

impl VideoEncoding for NvidiaVideoEncoding {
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
        let descriptor = frame.image.descriptor();
        if (
            descriptor.width,
            descriptor.height,
            descriptor.channels,
            descriptor.sample,
            descriptor.bits_per_sample,
        ) != (
            self.input.width,
            self.input.height,
            self.input.channels,
            self.input.sample,
            self.input.bits_per_sample,
        ) {
            return Err(unsupported("提交帧的尺寸或像素格式与 NVENC 会话配置不符"));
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
        if guard.output != OutputDelivery::Poll {
            if let Some(failure) = &guard.failure {
                return Err(failure.clone());
            }
            return Ok(if guard.finished {
                ReceiveOutcome::EndOfStream
            } else {
                ReceiveOutcome::NotReady
            });
        }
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
        self.shared.changed.notify_all();
        guard = self.shared.wait_while(guard, |queue| {
            queue.failure.is_none() && (!queue.queued.is_empty() || queue.active)
        });
        if let Some(failure) = &guard.failure {
            return Err(failure.clone());
        }
        Ok(())
    }

    fn take_output_reader(&mut self) -> Option<Box<dyn EncodedOutputReader>> {
        let mut queue = self.shared.lock();
        if queue.output != OutputDelivery::Poll
            || queue.outstanding != 0
            || queue.finished
            || queue.failure.is_some()
        {
            return None;
        }
        queue.output = OutputDelivery::Reader;
        Some(Box::new(OutputReader(Arc::clone(&self.shared))))
    }

    fn close_output_reader(&mut self) {
        self.shared.lock().output = OutputDelivery::Closed;
        self.shared.changed.notify_all();
    }

    fn wait_for_progress(&self, timeout: std::time::Duration) {
        let _ = self
            .shared
            .changed
            .wait_timeout_while(self.shared.lock(), timeout, |q| {
                q.outstanding >= MAX_PENDING
                    && q.failure.is_none()
                    && !q.stopping
                    && (q.output == OutputDelivery::Reader || q.ready.is_empty())
            });
    }

    fn accepted_input_format(&self) -> Result<ImageDescriptor> {
        Ok(self.input)
    }
}

/// 按 `capabilities::VIDEO_ENCODING` 注册的工厂。
#[derive(Clone)]
pub struct NvidiaVideoEncoderFactory {
    pool: Option<Arc<crate::CudaResourcePool>>,
    context: Option<Arc<CudaContext>>,
    host_access: Option<Arc<dyn ResourceAccess>>,
}

impl core::fmt::Debug for NvidiaVideoEncoderFactory {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("NvidiaVideoEncoderFactory")
            .field("context", &self.context.is_some())
            .field("host_access", &self.host_access.is_some())
            .finish()
    }
}

impl NvidiaVideoEncoderFactory {
    /// 为设备帧配置共享的 CUDA 图像池。
    #[must_use]
    pub fn with_pool(mut self, pool: Option<Arc<crate::CudaResourcePool>>) -> Self {
        self.pool = pool;
        self
    }
    /// 以 CUDA 上下文与主机访问器构造。任一为 `None` 时如实拒绝所有请求。
    #[must_use]
    pub fn new(
        context: Option<Arc<CudaContext>>,
        host_access: Option<Arc<dyn ResourceAccess>>,
    ) -> Self {
        Self {
            pool: None,
            context,
            host_access,
        }
    }
}

impl VideoEncoderFactory for NvidiaVideoEncoderFactory {
    fn supports(&self, request: &VideoEncoderRequest) -> bool {
        let Ok(config) = config_for(request) else {
            return false;
        };
        if request.input_domain == crate::CUDA_DOMAIN && self.pool.is_none() {
            return false;
        }
        if self.context.is_none() || self.host_access.is_none() {
            return false;
        }
        // 10 bit 能不能编是量出来的，见 nvenc_main10_available。
        if config.ten_bit {
            nvenc_main10_available()
        } else {
            nvenc_available()
        }
    }

    fn open(&self, request: &VideoEncoderRequest) -> Result<Box<dyn VideoEncoding>> {
        let config = config_for(request)?;
        let context = self
            .context
            .clone()
            .ok_or_else(|| unsupported("这台机器没有 CUDA 上下文，NVENC 不可用"))?;
        let host_access = self.host_access.clone().ok_or_else(|| {
            Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "主机输入需要一个 ResourceAccess 来映射那一帧",
            )
        })?;
        let pool = if request.input_domain == crate::CUDA_DOMAIN {
            Some(
                self.pool
                    .clone()
                    .ok_or_else(|| unsupported("CUDA 输入未配置"))?,
            )
        } else {
            None
        };
        let encoder = NvidiaVideoEncoding::create_with_pool(
            context,
            &config,
            request.input,
            host_access,
            pool,
        )?;
        Ok(Box::new(encoder))
    }
}

#[cfg(test)]
mod output_reader_tests {
    use super::*;

    fn encoder() -> NvidiaVideoEncoding {
        NvidiaVideoEncoding {
            input: ImageDescriptor::default(),
            shared: Arc::new(Shared::default()),
            worker: None,
        }
    }

    #[test]
    fn reader_owns_packets_and_releases_credit_in_order() -> Status {
        let mut encoder = encoder();
        let mut reader = encoder.take_output_reader().unwrap();
        assert!(encoder.take_output_reader().is_none());
        {
            let mut queue = encoder.shared.lock();
            for value in 1..=MAX_PENDING {
                queue.ready.push_back(EncodedSample {
                    data: vec![value as u8],
                    ..Default::default()
                });
            }
            queue.outstanding = MAX_PENDING;
        }
        assert_eq!(
            encoder.receive(&mut EncodedSample::default())?,
            ReceiveOutcome::NotReady
        );
        assert_eq!(reader.next_sample()?.unwrap().data, [1]);
        assert_eq!(encoder.pending_count(), MAX_PENDING - 1);
        encoder.drain()?;
        encoder.close_output_reader();
        for value in 2..=MAX_PENDING {
            assert_eq!(reader.next_sample()?.unwrap().data, [value as u8]);
        }
        assert!(reader.next_sample()?.is_none());
        assert_eq!(encoder.pending_count(), 0);
        Ok(())
    }

    #[test]
    fn producer_and_writer_failures_wake_the_other_side() {
        let mut producer = encoder();
        let mut reader = producer.take_output_reader().unwrap();
        std::thread::scope(|threads| {
            let consumer = threads.spawn(move || reader.next_sample());
            producer.close_output_reader();
            assert!(consumer.join().unwrap().unwrap().is_none());
        });
        let mut writer = encoder();
        drop(writer.take_output_reader().unwrap());
        assert_eq!(writer.drain().unwrap_err().code(), ErrorCode::Cancelled);
    }
}
