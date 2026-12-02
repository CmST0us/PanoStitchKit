// SPDX-License-Identifier: LicenseRef-Proprietary

//! `VideoToolbox` 的 `VideoDecoding` / `VideoEncoding` 适配。
//!
//! 具体的 [`HevcDecoder`] / [`HevcEncoder`] 是"提交 access unit、取回帧"的解码器与"提交
//! 帧、取回样本"的编码器；执行协议关心的是另外三件事，它们不关心：
//!
//! - 输出要带**租约**——谁持有那块内存、什么时候能读、复用后旧持有者是否失效；
//! - 背压要是**信号**而不是错误：队列满返回 `WouldBlock`；
//! - 每一路是**独立**的，所以注册的是工厂，不是解码器 / 编码器本身。
//!
//! 解码那一侧的队列语义与 Rockchip 那边是同一份（`pano-video`）：谁解的码与"第几帧才报
//! 格式变化"无关，写两遍只会慢慢分叉。
//!
//! # 编码这一侧多一件事：同步帧上的 hvcC
//!
//! `VideoToolbox` 只在同步帧上给得出完整的配置记录，而封装方必须拿到它才能写出可独立
//! 解码的片段。所以它随样本走（`EncodedSample::decoder_configuration`），而不是让封装方
//! 事后去问编码器要——多段、多分辨率的流上那样会取到另一段的配置，并且不报错。
//!
//! # 原生编码的提交线程
//!
//! 原生输入由一个有界的提交线程按序交给编码器。被接收的输入一直持有它的原生所有者；
//! 线程上的错误在下一次 `submit`、`receive` 或 `drain` 时浮出。`drain` 先等待全部提交
//! 结束，再让 `VideoToolbox` 编完。

use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

use pano_container_hevc::{Sample, extract_parameter_sets, parse_configuration_record};
use pano_contracts::{
    ChannelOrder, ColorMatrix, ColorPrimaries, ColorRange, Completion, ConstP010Image,
    ConstPlaneView, DecodedPicture, EncodedSample, ImageDescriptor, ImageSurface, ReceiveOutcome,
    Rect, ResourceAccess, ResourceDomainId, SampleType, SubmitOutcome, TimedPicture,
    TransferFunction, VideoDecoderFactory, VideoDecoderRequest, VideoDecoding, VideoEncoderFactory,
    VideoEncoderRequest, VideoEncoding, domains,
};
use pano_core::{Error, ErrorCode, MediaTime, Result, Status, domain};
use pano_provider_host::HostResourcePool;
use pano_video::{DecodedFrameQueue, QueuedDecodedFrame};

use crate::hevc_decoder::{DecodedFrame, HevcDecoder, HevcDecoderConfig, validate_decoder_config};
use crate::hevc_encoder::{HevcEncoder, HevcEncoderConfig, validate_encoder_config};
use crate::lock;
use crate::native::NativeEncoderFrame;

/// 编码输出的队列上限。理由与解码侧相同：无界队列只是把内存压力挪个地方。编码样本比
/// 解码帧小得多，所以这里给得宽一些。
const MAX_PENDING_SAMPLES: usize = 16;

/// 把解码器保留的原生帧导入成某个资源域上的面。
pub type NativeImageImporter = Arc<dyn Fn(&DecodedFrame) -> Result<ImageSurface> + Send + Sync>;

/// 把输入面导出成原生编码输入。返回值的 `owner` 同时钉住输入图像的租约。
pub type NativeImageExporter =
    Arc<dyn Fn(&ImageSurface) -> Result<NativeEncoderFrame> + Send + Sync>;

fn platform_error(code: ErrorCode, message: impl Into<String>) -> Error {
    Error::new(domain::PLATFORM, code, message)
}

/// 把请求翻译成解码器配置。**不认识的 codec 如实拒绝**，不去猜。
fn decoder_config_for(
    request: &VideoDecoderRequest,
    output_domain: ResourceDomainId,
) -> Result<HevcDecoderConfig> {
    if request.codec != "hevc" {
        return Err(platform_error(
            ErrorCode::Unsupported,
            format!("这个 provider 只解 HEVC：{}", request.codec),
        ));
    }
    // 工厂的域必须与冻结的执行计划一致。
    if request.output_domain.valid() && request.output_domain != output_domain {
        return Err(
            platform_error(ErrorCode::Unsupported, "解码请求的输出域与工厂不匹配")
                .with("requested", request.output_domain.name()),
        );
    }
    let record = parse_configuration_record(&request.configuration)?;
    let sets = extract_parameter_sets(&record)?;

    let mut config = HevcDecoderConfig {
        parameter_sets: sets,
        output_color: request.output_color,
        packed_rgb10: request.packed_rgb10,
        ..HevcDecoderConfig::default()
    };
    // 优先使用请求携带的容器色彩学；未指定分量时按 BT.709 Limited 补齐，
    // 防止硬编码 BT.2020/PQ 污染普通 BT.709 或 Full-Range 片段。
    config.color.primaries = match request.color.primaries {
        ColorPrimaries::Unspecified => ColorPrimaries::Bt709,
        other => other,
    };
    config.color.transfer = match request.color.transfer {
        TransferFunction::Unspecified => TransferFunction::Bt709,
        other => other,
    };
    config.color.matrix = match request.color.matrix {
        ColorMatrix::Unspecified => {
            if config.color.primaries == ColorPrimaries::Bt2020 {
                ColorMatrix::Bt2020Ncl
            } else {
                ColorMatrix::Bt709
            }
        }
        other => other,
    };
    config.color.range = match request.color.range {
        ColorRange::Unspecified => ColorRange::Limited,
        other => other,
    };
    config.require_hardware = true;
    config.retain_native = output_domain != domains::HOST;
    // 参数集能解析不等于能解码：4:2:0 Main / Main10 之外的东西要在这里就被拒绝，而不是等到
    // 第一帧。这层校验是纯函数，非 Apple 机器上也给同样的答案。
    validate_decoder_config(&config)?;
    Ok(config)
}

/// 编码器接受 10-bit P010（`unorm16` 10 bit）或 8-bit NV12（`unorm8` 8 bit）半平面输入。
fn is_supported_encoder_input(descriptor: &ImageDescriptor) -> bool {
    let p010 = descriptor.sample == SampleType::Unorm16 && descriptor.bits_per_sample == 10;
    let nv12 = descriptor.sample == SampleType::Unorm8 && descriptor.bits_per_sample == 8;
    descriptor.channels == ChannelOrder::Yuv420SemiPlanar
        && (p010 || nv12)
        && descriptor.width % 2 == 0
        && descriptor.height % 2 == 0
        && descriptor.width > 0
        && descriptor.height > 0
}

fn encoder_config_for(
    request: &VideoEncoderRequest,
    policy: &AppleEncoderPolicy,
) -> Result<HevcEncoderConfig> {
    if request.codec != "hevc" {
        return Err(platform_error(
            ErrorCode::Unsupported,
            format!("这个 provider 只编 HEVC：{}", request.codec),
        ));
    }
    if !is_supported_encoder_input(&request.input) {
        return Err(platform_error(
            ErrorCode::Unsupported,
            "这个 provider 只接 8-bit NV12 或 10-bit P010 4:2:0 半平面输入",
        ));
    }
    let mut config = HevcEncoderConfig {
        width: request.input.width,
        height: request.input.height,
        average_bitrate: request.average_bitrate,
        bits_per_sample: request.input.bits_per_sample,
        ..HevcEncoderConfig::default()
    };
    if request.frame_rate_numerator != 0 && request.frame_rate_denominator != 0 {
        config.frame_rate_numerator = request.frame_rate_numerator;
        config.frame_rate_denominator = request.frame_rate_denominator;
    }
    config.color = request.input.color;
    config.require_hardware = request.require_hardware;
    config.real_time = policy.real_time;
    config.prioritize_speed_over_quality = policy.prioritize_speed_over_quality;
    config.quality = policy.quality;
    if policy.studio_sdr10
        && config.bits_per_sample == 10
        && config.color.primaries == ColorPrimaries::Bt709
        && config.color.transfer == TransferFunction::Bt709
        && config.color.matrix == ColorMatrix::Bt709
    {
        config.real_time = false;
        config.prioritize_speed_over_quality = true;
        config.allow_frame_reordering = true;
        config.use_frame_rate_hint = false;
        // Studio 1.2.41 取一秒帧数的整数部分，30000/1001 的 GOP 为 29。
        config.keyframe_interval =
            (config.frame_rate_numerator / config.frame_rate_denominator).max(1);
    }
    if request.keyframe_interval != 0 {
        config.keyframe_interval = request.keyframe_interval;
    }
    // 配置是否可用是**纯函数**，不碰 `VideoToolbox`——所以 `supports()` 在任何机器上都给
    // 同样的答案，而不是"这台机器上能开起来吗"。
    validate_encoder_config(&config)?;
    Ok(config)
}

/// 解码器交出来的主机帧转成队列要的形状。
fn to_host_frames(frames: Vec<DecodedFrame>) -> Vec<QueuedDecodedFrame> {
    frames
        .into_iter()
        .map(|frame| QueuedDecodedFrame {
            presentation_time: frame.presentation_time,
            duration: frame.duration,
            host: frame.host,
            host_color: Some(frame.descriptor.color),
            ..QueuedDecodedFrame::default()
        })
        .collect()
}

/// 一路 `VideoToolbox` 解码。
pub struct AppleVideoDecoding {
    importer: Option<NativeImageImporter>,
    decoder: HevcDecoder,
    queue: DecodedFrameQueue,
    draining: bool,
}

impl AppleVideoDecoding {
    /// 解出来的帧落在**主机域**，发布时拷进 `pool`。
    ///
    /// # Errors
    ///
    /// 配置要求保留原生帧，或解码器无法创建时返回错误。
    pub fn create(config: &HevcDecoderConfig, pool: Arc<HostResourcePool>) -> Result<Self> {
        if config.retain_native {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "Native decode requires createNative and an image importer",
            ));
        }
        let decoder = HevcDecoder::create(config)?;
        Ok(Self {
            importer: None,
            decoder,
            queue: DecodedFrameQueue::for_host(pool),
            draining: false,
        })
    }

    /// 解出来的帧保留为 `CVPixelBuffer`，由 `importer` 导入到 `output_domain`。
    ///
    /// # Errors
    ///
    /// 域无效或是主机域、配置没有要求保留原生帧，或解码器无法创建时返回错误。
    pub fn create_native(
        config: &HevcDecoderConfig,
        output_domain: ResourceDomainId,
        importer: NativeImageImporter,
    ) -> Result<Self> {
        if !output_domain.valid() || output_domain == domains::HOST || !config.retain_native {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "Native decode requires an importer and domain",
            ));
        }
        let decoder = HevcDecoder::create(config)?;
        Ok(Self {
            importer: Some(importer),
            decoder,
            queue: DecodedFrameQueue::for_surfaces(output_domain),
            draining: false,
        })
    }

    /// 队列里待取的帧数。
    #[must_use]
    pub fn pending_count(&self) -> usize {
        self.queue.pending_count()
    }

    fn enqueue(&mut self, frames: Vec<DecodedFrame>) -> Status {
        let Some(importer) = &self.importer else {
            self.queue.push(to_host_frames(frames));
            return Ok(());
        };
        let mut converted = Vec::with_capacity(frames.len());
        for frame in &frames {
            let surface = importer(frame)?;
            converted.push(QueuedDecodedFrame {
                presentation_time: frame.presentation_time,
                duration: frame.duration,
                surface,
                ..QueuedDecodedFrame::default()
            });
        }
        let rejected_before = self.queue.rejected_count();
        self.queue.push(converted);
        if self.queue.rejected_count() != rejected_before {
            return Err(platform_error(
                ErrorCode::IncompatibleSurface,
                "Native decoder queue rejected an image",
            ));
        }
        Ok(())
    }
}

impl VideoDecoding for AppleVideoDecoding {
    fn submit(&mut self, sample: EncodedSample) -> Result<SubmitOutcome> {
        if self.draining {
            return Err(platform_error(
                ErrorCode::NotReady,
                "已经开始排空，不再接收新样本",
            ));
        }
        // **先看队列再解码。** 反过来的话这一次解出来的帧仍然要进队列，`WouldBlock` 就成了
        // 谎话——调用方以为没被接收，其实已经解了。
        if self.queue.full() {
            return Ok(SubmitOutcome::WouldBlock);
        }
        let mut completed = Vec::new();
        self.decoder.decode(
            &sample.data,
            sample.presentation_time,
            sample.decode_time,
            sample.duration,
            &mut completed,
        )?;
        self.enqueue(completed)?;
        Ok(SubmitOutcome::Accepted)
    }

    fn receive(&mut self, output: &mut DecodedPicture) -> Result<ReceiveOutcome> {
        self.queue.receive(output)
    }

    fn drain(&mut self) -> Status {
        if self.queue.finished() {
            return Ok(());
        }
        self.draining = true;
        let mut completed = Vec::new();
        self.decoder.finish(&mut completed)?;
        self.enqueue(completed)?;
        self.queue.mark_finished();
        Ok(())
    }

    fn drain_gop(&mut self) -> Status {
        if self.queue.finished() {
            return Ok(());
        }
        let mut completed = Vec::new();
        self.decoder.flush_gop(&mut completed)?;
        self.enqueue(completed)?;
        Ok(())
    }

    fn flush(&mut self) -> Status {
        self.queue.reset();
        self.draining = false;
        Ok(())
    }

    fn current_format(&self) -> Result<ImageDescriptor> {
        self.queue.current_format()
    }
}

/// 解码器输出落在哪里。
#[derive(Clone)]
enum DecoderOutput {
    /// 主机域，发布时拷进这个池。
    Host(Arc<HostResourcePool>),
    /// 原生帧，由导入器放到这个域上。
    Native {
        domain: ResourceDomainId,
        importer: NativeImageImporter,
    },
}

/// 开 `VideoToolbox` 解码器的工厂。
#[derive(Clone)]
pub struct AppleVideoDecoderFactory {
    output: DecoderOutput,
}

impl AppleVideoDecoderFactory {
    /// 解出来的帧落在主机域。池必须活到解码器之后——这里由 `Arc` 保证。
    #[must_use]
    pub fn new(pool: Arc<HostResourcePool>) -> Self {
        Self {
            output: DecoderOutput::Host(pool),
        }
    }

    /// 解出来的帧保留为 `CVPixelBuffer`，由 `importer` 导入到 `domain`。
    #[must_use]
    pub fn new_native(domain: ResourceDomainId, importer: NativeImageImporter) -> Self {
        Self {
            output: DecoderOutput::Native { domain, importer },
        }
    }

    fn domain(&self) -> ResourceDomainId {
        match &self.output {
            DecoderOutput::Host(_) => domains::HOST,
            DecoderOutput::Native { domain, .. } => *domain,
        }
    }
}

impl VideoDecoderFactory for AppleVideoDecoderFactory {
    fn supports(&self, request: &VideoDecoderRequest) -> bool {
        decoder_config_for(request, self.domain()).is_ok()
    }

    fn open(&self, request: &VideoDecoderRequest) -> Result<Box<dyn VideoDecoding>> {
        let config = decoder_config_for(request, self.domain())?;
        let decoder = match &self.output {
            DecoderOutput::Host(pool) => AppleVideoDecoding::create(&config, Arc::clone(pool))?,
            DecoderOutput::Native { domain, importer } => {
                AppleVideoDecoding::create_native(&config, *domain, Arc::clone(importer))?
            }
        };
        Ok(Box::new(decoder))
    }
}

/// 提交线程上的一项工作。
struct Job {
    ready: Completion,
    frame: NativeEncoderFrame,
    presentation_time: MediaTime,
    duration: MediaTime,
}

#[derive(Default)]
struct SubmissionState {
    jobs: VecDeque<Job>,
    completed: Vec<Sample>,
    error: Option<Error>,
    active: bool,
    stopping: bool,
}

#[derive(Default)]
struct SubmissionShared {
    state: Mutex<SubmissionState>,
    changed: Condvar,
}

/// 原生输入的提交线程。它独占地向编码器提交原生帧；调用方只在 `collect` 报告空闲之后
/// 才排空 `VideoToolbox`，所以各批样本保持顺序。
struct NativeSubmission {
    shared: Arc<SubmissionShared>,
    worker: Option<JoinHandle<()>>,
}

impl NativeSubmission {
    fn start(encoder: Arc<HevcEncoder>) -> Result<Self> {
        let shared = Arc::new(SubmissionShared::default());
        let worker_shared = Arc::clone(&shared);
        let worker = std::thread::Builder::new()
            .name("pano-vt-encode-submit".to_owned())
            .spawn(move || run_submission(&worker_shared, &encoder))
            .map_err(|error| {
                platform_error(
                    ErrorCode::InternalError,
                    format!("Cannot start native encoder submission worker: {error}"),
                )
            })?;
        Ok(Self {
            shared,
            worker: Some(worker),
        })
    }

    fn push(&self, job: Job) -> Status {
        let mut state = lock(&self.shared.state);
        if let Some(error) = &state.error {
            return Err(error.clone());
        }
        // `submit` 从共享的 16 帧 `native_pending` 窗口里预留额度；排队的、正在提交的、
        // `VideoToolbox` 在途的与尚未取走的输出共用这个上限。
        state.jobs.push_back(job);
        self.shared.changed.notify_one();
        Ok(())
    }

    /// 把已经编完的样本移到 `out`。`wait` 为真时先等提交线程空闲。返回是否空闲。
    fn collect(&self, out: &mut VecDeque<Sample>, wait: bool) -> Result<bool> {
        let mut state = lock(&self.shared.state);
        if wait {
            state = self
                .shared
                .changed
                .wait_while(state, |state| state.active || !state.jobs.is_empty())
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        if let Some(error) = &state.error {
            return Err(error.clone());
        }
        out.extend(state.completed.drain(..));
        Ok(!state.active && state.jobs.is_empty())
    }
}

impl Drop for NativeSubmission {
    fn drop(&mut self) {
        let abandoned = {
            let mut state = lock(&self.shared.state);
            state.stopping = true;
            core::mem::take(&mut state.jobs)
        };
        drop(abandoned);
        self.shared.changed.notify_all();
        if let Some(worker) = self.worker.take() {
            // 线程体不会 panic；即便 panic，析构也不该再把它传播出去。
            let _ = worker.join();
        }
    }
}

fn run_submission(shared: &SubmissionShared, encoder: &HevcEncoder) {
    loop {
        let job = {
            let state = lock(&shared.state);
            let mut state = shared
                .changed
                .wait_while(state, |state| !state.stopping && state.jobs.is_empty())
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if state.stopping {
                return;
            }
            let Some(job) = state.jobs.pop_front() else {
                continue;
            };
            state.active = true;
            job
        };
        let Job {
            ready,
            frame,
            presentation_time,
            duration,
        } = job;
        let status = ready
            .wait()
            .and_then(|()| encoder.submit_native(frame, presentation_time, duration));
        {
            let mut state = lock(&shared.state);
            if let Err(error) = status {
                state.error = Some(error);
                state.jobs.clear();
            }
            state.active = false;
        }
        shared.changed.notify_all();
    }
}

/// 原生输入路径：导出器、提交线程与在途额度。
struct NativePath {
    /// 提交线程。放在第一个字段：先停下并 join，再放开编码器与其余资源。
    submission: NativeSubmission,
    exporter: NativeImageExporter,
    /// 已接收、编码样本尚未被取走的原生帧数。包括 `VideoToolbox` 的异步在途工作，
    /// 不只是本地的已完成样本队列。
    pending: usize,
}

/// 一路 `VideoToolbox` 编码。
pub struct AppleVideoEncoding {
    native: Option<NativePath>,
    encoder: Arc<HevcEncoder>,
    access: Option<Arc<dyn ResourceAccess>>,
    domain: ResourceDomainId,
    input: ImageDescriptor,
    ready: VecDeque<Sample>,
    draining: bool,
}

impl AppleVideoEncoding {
    /// 创建一路编码。
    ///
    /// `access` 用来读输入帧：编码器要的是主机内存里的两个平面，而"这一帧在哪个域、
    /// 能不能直接映射"是访问器回答的问题，不是编码器的。给了 `exporter` 时输入改走原生
    /// 路径，由提交线程交给编码器。
    ///
    /// # Errors
    ///
    /// 既没有访问器也没有导出器、域无效、编码器无法创建或提交线程无法启动时返回错误。
    pub fn create(
        config: &HevcEncoderConfig,
        access: Option<Arc<dyn ResourceAccess>>,
        input_domain: ResourceDomainId,
        exporter: Option<NativeImageExporter>,
    ) -> Result<Self> {
        if (access.is_none() && exporter.is_none()) || !input_domain.valid() {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "编码器需要一个资源域和它的访问器来读输入帧",
            ));
        }
        let encoder = Arc::new(HevcEncoder::create(config)?);
        let input = ImageDescriptor {
            width: config.width,
            height: config.height,
            sample: if config.bits_per_sample == 8 {
                SampleType::Unorm8
            } else {
                SampleType::Unorm16
            },
            channels: ChannelOrder::Yuv420SemiPlanar,
            bits_per_sample: config.bits_per_sample,
            valid_region: Rect {
                x: 0,
                y: 0,
                width: config.width,
                height: config.height,
            },
            color: config.color,
            ..ImageDescriptor::default()
        };
        let native = match exporter {
            Some(exporter) => Some(NativePath {
                submission: NativeSubmission::start(Arc::clone(&encoder))?,
                exporter,
                pending: 0,
            }),
            None => None,
        };
        Ok(Self {
            native,
            encoder,
            access,
            domain: input_domain,
            input,
            ready: VecDeque::new(),
            draining: false,
        })
    }

    /// 本地已完成、尚未取走的样本数。
    #[must_use]
    pub fn pending_count(&self) -> usize {
        self.ready.len()
    }

    /// 经访问器映射输入帧并交给编码器。
    fn encode_host(&self, picture: &TimedPicture, completed: &mut Vec<Sample>) -> Status {
        let Some(access) = &self.access else {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "编码器需要一个资源域和它的访问器来读输入帧",
            ));
        };
        let view = access.map_read(&picture.image)?;
        if view.plane_count() < 2 {
            return Err(platform_error(
                ErrorCode::IncompatibleSurface,
                "P010 要两个平面",
            ));
        }
        let luma = view.plane(0)?;
        let chroma = view.plane(1)?;

        let height = self.input.height as usize;
        if self.input.bits_per_sample == 8 {
            let luma_len = luma
                .row_stride
                .checked_mul(height)
                .ok_or_else(|| platform_error(ErrorCode::OutOfBounds, "NV12 亮度平面大小溢出"))?;
            let chroma_len = chroma
                .row_stride
                .checked_mul(height / 2)
                .ok_or_else(|| platform_error(ErrorCode::OutOfBounds, "NV12 色度平面大小溢出"))?;
            if luma.data.is_null() || chroma.data.is_null() {
                return Err(platform_error(
                    ErrorCode::IncompatibleSurface,
                    "NV12 平面地址为空",
                ));
            }
            // SAFETY: 平面地址非空，映射范围在 `view` 存活期间有效。
            let luma_slice = unsafe { core::slice::from_raw_parts(luma.data, luma_len) };
            // SAFETY: 同上。
            let chroma_slice = unsafe { core::slice::from_raw_parts(chroma.data, chroma_len) };
            self.encoder.encode_nv12(
                luma_slice,
                luma.row_stride,
                chroma_slice,
                chroma.row_stride,
                picture.presentation_time,
                picture.duration,
                completed,
            )?;
        } else {
            let luma_data = plane_samples(luma.data, luma.row_stride, height)?;
            let chroma_data = plane_samples(chroma.data, chroma.row_stride, height / 2)?;
            // SAFETY: 两个平面的地址非空、按 u16 对齐（`plane_samples` 已核对），范围是映射
            // 声明的行跨度乘行数，映射在 `view` 存活期间有效，而切片只活到本函数结束。
            let luma_slice = unsafe { core::slice::from_raw_parts(luma_data.0, luma_data.1) };
            // SAFETY: 同上。
            let chroma_slice = unsafe { core::slice::from_raw_parts(chroma_data.0, chroma_data.1) };
            let image = ConstP010Image {
                width: self.input.width,
                height: self.input.height,
                luma: ConstPlaneView {
                    data: luma_slice,
                    row_stride_bytes: luma.row_stride,
                },
                chroma: ConstPlaneView {
                    data: chroma_slice,
                    row_stride_bytes: chroma.row_stride,
                },
            };
            image.validate()?;
            self.encoder.encode(
                &image,
                picture.presentation_time,
                picture.duration,
                completed,
            )?;
        }
        drop(view);
        Ok(())
    }
}

/// 映射平面的 u16 视图：首地址与样本数（行跨度 / 2 × 行数）。
#[expect(clippy::cast_ptr_alignment, reason = "转换之前已核对地址按 16 位对齐")]
fn plane_samples(data: *mut u8, row_stride: usize, rows: usize) -> Result<(*const u16, usize)> {
    if data.is_null() || data.align_offset(align_of::<u16>()) != 0 {
        return Err(platform_error(
            ErrorCode::IncompatibleSurface,
            "P010 平面地址为空或未按 16 位对齐",
        ));
    }
    let samples = (row_stride / size_of::<u16>())
        .checked_mul(rows)
        .ok_or_else(|| platform_error(ErrorCode::OutOfBounds, "P010 平面大小溢出"))?;
    Ok((data.cast_const().cast::<u16>(), samples))
}

impl VideoEncoding for AppleVideoEncoding {
    fn submit(&mut self, picture: TimedPicture) -> Result<SubmitOutcome> {
        if let Some(native) = &self.native {
            native.submission.collect(&mut self.ready, false)?;
        }
        if self.draining {
            return Err(platform_error(
                ErrorCode::NotReady,
                "已经开始排空，不再接收新帧",
            ));
        }
        // **先看队列再编码**，理由与解码侧逐字相同。
        if self.ready.len() >= MAX_PENDING_SAMPLES
            || self
                .native
                .as_ref()
                .is_some_and(|native| native.pending >= MAX_PENDING_SAMPLES)
        {
            return Ok(SubmitOutcome::WouldBlock);
        }

        let frame = &picture.image;
        if !frame.valid() || frame.domain() != self.domain {
            return Err(platform_error(
                ErrorCode::IncompatibleSurface,
                "输入帧无效或不在本编码器的资源域上",
            ));
        }
        // 尺寸与格式必须与开这一路时声明的一致。编码器改不了分辨率——中途换一个尺寸不会
        // 报错，只会让这一段的码流与 hvcC 对不上。
        let descriptor = frame.descriptor();
        if descriptor.width != self.input.width
            || descriptor.height != self.input.height
            || descriptor.bits_per_sample != self.input.bits_per_sample
            || !is_supported_encoder_input(descriptor)
        {
            return Err(platform_error(
                ErrorCode::IncompatibleSurface,
                "输入帧的尺寸或格式与这一路编码器声明的不一致",
            ));
        }
        let mut completed = Vec::new();
        if let Some(native) = &mut self.native {
            let exported = (native.exporter)(frame)?;
            if !picture.presentation_time.valid()
                || !picture.duration.valid()
                || picture.duration.value() <= 0
            {
                return Err(platform_error(
                    ErrorCode::InvalidArgument,
                    "Invalid native encoding time",
                ));
            }
            native.submission.push(Job {
                ready: frame.ready().clone(),
                frame: exported,
                presentation_time: picture.presentation_time,
                duration: picture.duration,
            })?;
            native.pending += 1;
        } else {
            // 主机映射路径在当前线程直接读取平面字节，必须先等生产完成。
            frame.ready().wait()?;
            self.encode_host(&picture, &mut completed)?;
        }
        self.ready.extend(completed);
        Ok(SubmitOutcome::Accepted)
    }

    fn receive(&mut self, output: &mut EncodedSample) -> Result<ReceiveOutcome> {
        if let Some(native) = &self.native {
            let _ = native.submission.collect(&mut self.ready, false)?;
        }
        if self.native.is_some() && self.ready.is_empty() && !self.draining {
            // 原生提交线程只负责调用 `submit_native`，由消费侧独占 `encoder.drain()` 严格按序取样，
            // 即使提交线程正在提交下一帧，也能在回调到达的瞬间立即取走编码样本并释放背压额度。
            let mut completed = Vec::new();
            self.encoder.drain(&mut completed)?;
            self.ready.extend(completed);
        }
        let Some(sample) = self.ready.pop_front() else {
            // 排空完且队列空了才是 EndOfStream。没排空就只是"暂时没有"。
            return Ok(if self.draining {
                ReceiveOutcome::EndOfStream
            } else {
                ReceiveOutcome::NotReady
            });
        };
        if let Some(native) = &mut self.native {
            native.pending = native.pending.saturating_sub(1);
        }
        output.data = sample.data;
        output.presentation_time = sample.presentation_time;
        output.decode_time = sample.decode_time;
        output.duration = sample.duration;
        output.keyframe = sample.keyframe;
        // **hvcC 随样本走。** 只有同步帧上有，所以这里照搬 `Option` 而不是"没有就给个空
        // Vec"——后者是坏数据，不是"没有"。
        output.decoder_configuration = sample.decoder_configuration_record;
        output.dolby_vision_configuration = sample.dolby_vision_configuration;
        Ok(ReceiveOutcome::Produced)
    }

    fn drain(&mut self) -> Status {
        if let Some(native) = &self.native {
            native.submission.collect(&mut self.ready, true)?;
        }
        if self.draining {
            return Ok(());
        }
        self.draining = true;
        let mut completed = Vec::new();
        self.encoder.finish(&mut completed)?;
        self.ready.extend(completed);
        Ok(())
    }

    fn accepted_input_format(&self) -> Result<ImageDescriptor> {
        Ok(self.input)
    }

    fn wait_for_progress(&self, timeout: core::time::Duration) {
        if !self.ready.is_empty() {
            return;
        }
        if let Some(native) = &self.native {
            let state = lock(&native.submission.shared.state);
            if !state.completed.is_empty() || state.error.is_some() {
                return;
            }
            drop(state);
        }
        self.encoder.wait_for_output(timeout);
    }
}

/// Apple 专有的编码调优。它在注册 provider 时配置，不放进平台中立的视频请求里。默认与
/// 速度优先两种策略都用 `RealTime`。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AppleEncoderPolicy {
    /// 速度优先。
    pub prioritize_speed_over_quality: bool,
    /// 实时模式。
    pub real_time: bool,
    /// 对 10-bit Rec.709 成片使用 Studio 的离线 HEVC 编码参数。
    pub studio_sdr10: bool,
    /// 质量（0..1）；未设置时沿用编码器默认策略。
    pub quality: Option<f64>,
}

impl Default for AppleEncoderPolicy {
    fn default() -> Self {
        Self {
            prioritize_speed_over_quality: false,
            real_time: true,
            quality: None,
            studio_sdr10: false,
        }
    }
}

/// 开 `VideoToolbox` 编码器的工厂。
#[derive(Clone)]
pub struct AppleVideoEncoderFactory {
    access: Option<Arc<dyn ResourceAccess>>,
    domain: ResourceDomainId,
    exporter: Option<NativeImageExporter>,
    policy: AppleEncoderPolicy,
}

impl AppleVideoEncoderFactory {
    /// 输入帧经 `access` 映射到主机后交给编码器。
    #[must_use]
    pub fn new(
        access: Arc<dyn ResourceAccess>,
        domain: ResourceDomainId,
        policy: AppleEncoderPolicy,
    ) -> Self {
        Self {
            access: Some(access),
            domain,
            exporter: None,
            policy,
        }
    }

    /// 输入帧经 `exporter` 导出成 `CVPixelBuffer` 后交给编码器。
    #[must_use]
    pub fn new_native(
        domain: ResourceDomainId,
        exporter: NativeImageExporter,
        policy: AppleEncoderPolicy,
    ) -> Self {
        Self {
            access: None,
            domain,
            exporter: Some(exporter),
            policy,
        }
    }
}

impl VideoEncoderFactory for AppleVideoEncoderFactory {
    fn supports(&self, request: &VideoEncoderRequest) -> bool {
        if request.input_domain.valid() && request.input_domain != self.domain {
            return false;
        }
        encoder_config_for(request, &self.policy).is_ok()
    }

    fn open(&self, request: &VideoEncoderRequest) -> Result<Box<dyn VideoEncoding>> {
        if request.input_domain.valid() && request.input_domain != self.domain {
            return Err(
                platform_error(ErrorCode::Unsupported, "这个编码器只从自己的资源域读帧")
                    .with("requested", request.input_domain.name()),
            );
        }
        let config = encoder_config_for(request, &self.policy)?;
        let encoder = AppleVideoEncoding::create(
            &config,
            self.access.clone(),
            self.domain,
            self.exporter.clone(),
        )?;
        Ok(Box::new(encoder))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pano_contracts::ColorSpec;

    #[test]
    fn studio_sdr10_selects_offline_encoding_for_rec709_p010() -> Status {
        let policy = AppleEncoderPolicy {
            studio_sdr10: true,
            ..Default::default()
        };
        let mut request = VideoEncoderRequest {
            codec: "hevc".to_owned(),
            average_bitrate: 80_000_000,
            input: ImageDescriptor {
                width: 1024,
                height: 512,
                channels: ChannelOrder::Yuv420SemiPlanar,
                sample: SampleType::Unorm16,
                bits_per_sample: 10,
                color: ColorSpec {
                    primaries: ColorPrimaries::Bt709,
                    transfer: TransferFunction::Bt709,
                    matrix: ColorMatrix::Bt709,
                    range: ColorRange::Limited,
                },
                ..Default::default()
            },
            ..Default::default()
        };
        for (num, den, gop) in [(24, 1, 24), (30, 1, 30), (30_000, 1001, 29)] {
            request.frame_rate_numerator = num;
            request.frame_rate_denominator = den;
            let config = encoder_config_for(&request, &policy)?;
            assert_eq!(config.keyframe_interval, gop);
            assert!(config.prioritize_speed_over_quality && config.allow_frame_reordering);
            assert!(!config.real_time && !config.use_frame_rate_hint);
        }
        request.keyframe_interval = 12;
        assert_eq!(encoder_config_for(&request, &policy)?.keyframe_interval, 12);
        request.input.color.transfer = TransferFunction::Pq;
        assert_eq!(
            encoder_config_for(&request, &policy)?,
            encoder_config_for(&request, &AppleEncoderPolicy::default())?
        );
        request.input.color.transfer = TransferFunction::Bt709;
        request.input.bits_per_sample = 8;
        request.input.sample = SampleType::Unorm8;
        assert_eq!(
            encoder_config_for(&request, &policy)?,
            encoder_config_for(&request, &AppleEncoderPolicy::default())?
        );
        Ok(())
    }
}
