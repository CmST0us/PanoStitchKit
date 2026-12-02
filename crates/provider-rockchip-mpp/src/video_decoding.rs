// SPDX-License-Identifier: LicenseRef-Proprietary

//! MPP 解码器的 `VideoDecoding` 适配：Rockchip 侧第一块接到执行协议上的后端胶水。
//!
//! [`HevcDecoder`] 本身是一个"提交 access unit、取回 [`DecodedFrame`]"的具体解码器；
//! [`VideoDecoding`] 是执行协议里的一种能力。两者形状不同，差别都在**这条协议关心而
//! 解码器不关心**的事上：
//!
//! - 输出要带**租约**——谁持有那块内存、什么时候能读、复用后旧持有者是否失效。
//!   [`DecodedFrame`] 给的是一个 `Arc`，没有这些。
//! - 背压要是**信号**而不是错误：队列满返回 `WouldBlock`，调用方等 credit。
//! - 格式变化要能说出来（`FormatChanged`），而不是让调用方拿新尺寸去喂旧池。
//!
//! ## 两种输出：主机 P010，以及**原生 DMA-BUF**
//!
//! 原生那条此前是拒绝的，理由是「出的是 DMA-BUF，那需要一个 DMA-BUF 资源域——与 GLES
//! 域的导入是同一件事的两端。先不摆空壳」。**那个前提现在满足了**：DMA-BUF 资源域
//! 有了，[`AdoptedDmaBufTable`] 能把解码器的缓冲登记成租约，`StudioGlesCompute`
//! 也能直接采一块 DMA-BUF 的两眼。
//!
//! 于是板子上的链才是端到端零拷贝：MPP 解码 → DMA-BUF(AFBC/NV15) → GLES `PanoRect`。
//! 走 `HostP010` 的那条路一帧要搬一次 8K P010（60 MiB），而它**唯一的用处**是没有
//! GPU 可用时的功能基线。
//!
//! 原生输出的帧**不经过任何拷贝**：收养做的是登记，那块内存由 MPP 自己的 lease 管着
//! 生命期。AFBC 那一路还带上 `NativeLayoutToken`——协商方一直在读它，此前只是没有
//! 生产者。

use std::sync::Arc;

use pano_container_hevc::{extract_parameter_sets, parse_configuration_record};
use pano_contracts::{
    DecodedPicture, EncodedSample, ImageDescriptor, ReceiveOutcome, SubmitOutcome,
    VideoDecoderFactory, VideoDecoderRequest, VideoDecoding, domains,
};
use pano_core::{Error, ErrorCode, Result, Status, domain};
use pano_interop_dmabuf::{AdoptedDmaBufTable, DMABUF_DOMAIN};
use pano_provider_host::HostResourcePool;
use pano_video::QueuedDecodedFrame;

use crate::hevc_decoder::{
    DecodedFrame, DecoderOutput, HevcDecoder, HevcDecoderConfig, validate_decoder_config,
};

/// 解码输出的队列现在住在 `pano-video`：它与哪家硬件解的码无关，`VideoToolbox` 的适配
/// 要的是同一份。保留这些名字，调用方不必改。
pub use pano_video::{DecodedFrameQueue, HostDecodedFrame};

/// 解码器交出来的帧转成队列要的形状。
///
/// **两种载荷都原样搬过去**，不在这里挑：队列自己会检查"载荷与它的类型对不对"，而那条
/// 检查是可见的（`rejected_count()`）。在这里悄悄丢掉一种，配置与队列不是一套时就只
/// 表现为"某些帧没出来"。
fn to_queued_frames(frames: Vec<DecodedFrame>) -> Vec<QueuedDecodedFrame> {
    frames
        .into_iter()
        .map(|frame| QueuedDecodedFrame {
            presentation_time: frame.presentation_time,
            duration: frame.duration,
            host: frame.host,
            native: frame.native,
            ..QueuedDecodedFrame::default()
        })
        .collect()
}

/// 一路 MPP 解码，接在 [`VideoDecoding`] 协议上。
#[derive(Debug)]
pub struct MppVideoDecoding {
    decoder: HevcDecoder,
    queue: DecodedFrameQueue,
    draining: bool,
}

impl MppVideoDecoding {
    /// `HostP010`：解出来的帧落在**主机域**。
    ///
    /// # Errors
    ///
    /// 配置要的不是 `HostP010` 时返回 [`ErrorCode::InvalidArgument`]；其余透传
    /// [`HevcDecoder::create`] 的错误。
    pub fn create_host(config: &HevcDecoderConfig, pool: Arc<HostResourcePool>) -> Result<Self> {
        // 这个入口配的是主机池，所以只接 HostP010。要原生 DMA-BUF 输出就用另一个入口
        // ——**不要**因为调用方给错了池就悄悄换一种输出：那会让计划里记的域与实际不符，
        // 跨域的边随之算错。
        if config.output != DecoderOutput::HostP010 {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "配了主机池却要原生 DMA-BUF 输出；那一路要传 AdoptedDmaBufTable",
            ));
        }
        let decoder = HevcDecoder::create(config)?;
        Ok(Self {
            decoder,
            queue: DecodedFrameQueue::for_host(pool),
            draining: false,
        })
    }

    /// `NativeNv15` / `NativeAfbc`：解出来的帧落在 **DMA-BUF 域**，一个字节都不拷。
    ///
    /// # Errors
    ///
    /// 配置要的是 `HostP010` 时返回 [`ErrorCode::InvalidArgument`]；其余透传
    /// [`HevcDecoder::create`] 的错误。
    pub fn create_native(
        config: &HevcDecoderConfig,
        adoptions: Arc<AdoptedDmaBufTable>,
    ) -> Result<Self> {
        if config.output == DecoderOutput::HostP010 {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "配了收养表却要 hostP010 输出；那一路要传主机池",
            ));
        }
        let decoder = HevcDecoder::create(config)?;
        Ok(Self {
            decoder,
            queue: DecodedFrameQueue::for_native(adoptions),
            draining: false,
        })
    }

    /// 在途未取走的帧数。背压的依据。
    #[must_use]
    pub fn pending_count(&self) -> usize {
        self.queue.pending_count()
    }
}

impl VideoDecoding for MppVideoDecoding {
    fn submit(&mut self, sample: EncodedSample) -> Result<SubmitOutcome> {
        if self.draining {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::NotReady,
                "已经开始排空，不再接收新样本",
            ));
        }
        // **先看队列再解码。** 反过来的话这一次解出来的帧仍然要进队列，WouldBlock 就成了
        // 谎话——调用方以为没被接收，其实已经解了。
        if self.queue.full() {
            return Ok(SubmitOutcome::WouldBlock);
        }
        let mut completed = Vec::new();
        self.decoder.decode(
            &sample.data,
            sample.presentation_time,
            sample.duration,
            sample.keyframe,
            &mut completed,
        )?;
        self.queue.push(to_queued_frames(completed));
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
        self.queue.push(to_queued_frames(completed));
        self.queue.mark_finished();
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

/// 把请求翻译成解码器配置。**不认识的 codec 如实拒绝**，不去猜。
fn config_for(request: &VideoDecoderRequest) -> Result<HevcDecoderConfig> {
    if request.packed_rgb10 {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::Unsupported,
            "packed RGB decode unavailable",
        ));
    }
    if request.output_color.is_some() {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::Unsupported,
            "decoder color conversion unavailable",
        ));
    }
    if request.codec != "hevc" {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::Unsupported,
            format!("这个 provider 只解 HEVC：{}", request.codec),
        ));
    }
    // 输出域**由请求说**。没指定时给主机域：那是功能基线，任何机器上都能跑。
    //
    // **不要**因为调用方要别的域就悄悄给主机域——那会让计划里记的域与实际不符，跨域的
    // 边随之算错。
    let mut output = DecoderOutput::HostP010;
    if request.output_domain.valid() && request.output_domain != domains::HOST {
        if request.output_domain != DMABUF_DOMAIN {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::Unsupported,
                "只把帧解到主机域或 DMA-BUF 域",
            )
            .with("requested", request.output_domain.name()));
        }
        // **AFBC 而不是 NV15。** 两者都是 DMA-BUF，但 AFBC 是 MPP 在 10 bit 上的原生
        // 输出，少一次解压；NV15 要 MPP 自己转一遍。选 NV15 的理由只会是"这块 GPU 没有
        // modifier 扩展"，而那是导入方的事实，不是这里能判断的——真需要时由请求带一个
        // 显式的偏好过来，而不是在这里猜。
        output = DecoderOutput::NativeAfbc;
    }
    let record = parse_configuration_record(&request.configuration)?;
    let config = HevcDecoderConfig {
        parameter_sets: extract_parameter_sets(&record)?,
        output,
    };
    // 参数集能解析不等于能解码：4:2:0 Main10 之外的东西要在这里就被拒绝，而不是等到
    // 第一帧。这层校验是纯函数，没有 MPP 的机器上也给同样的答案。
    validate_decoder_config(&config)?;
    Ok(config)
}

/// 按 `capabilities::VIDEO_DECODING` 注册的那个工厂。
///
/// 它把**不透明的**配置字节（HEVC 是 hvcC）翻译成 [`HevcDecoderConfig`]——那层翻译正是
/// [`VideoDecoderRequest`] 把配置留成字节的理由：Contracts 不该认识每一种编解码，而
/// 容器插件与 provider 之间本来就有这个约定。
#[derive(Clone, Debug, Default)]
pub struct MppVideoDecoderFactory {
    pool: Option<Arc<HostResourcePool>>,
    adoptions: Option<Arc<AdoptedDmaBufTable>>,
}

impl MppVideoDecoderFactory {
    /// 只出 `HostP010` 的工厂。池必须活到工厂开出的所有解码器之后——它们各自持有它。
    #[must_use]
    pub fn new(pool: Option<Arc<HostResourcePool>>) -> Self {
        Self {
            pool,
            adoptions: None,
        }
    }

    /// 两个域都能出的工厂。**由请求里的 `output_domain` 选**，不由这里替它选：计划
    /// 编译已经按域挑过候选，工厂再自作主张会让计划里记的域与实际不符。
    ///
    /// 给了收养表就意味着"这台机器上 DMA-BUF 那条路可用"；只给池时请求 DMA-BUF 会被
    /// 如实拒绝。
    #[must_use]
    pub fn with_adoptions(
        pool: Option<Arc<HostResourcePool>>,
        adoptions: Option<Arc<AdoptedDmaBufTable>>,
    ) -> Self {
        Self { pool, adoptions }
    }
}

impl VideoDecoderFactory for MppVideoDecoderFactory {
    fn supports(&self, request: &VideoDecoderRequest) -> bool {
        let Ok(config) = config_for(request) else {
            return false;
        };
        // **`supports()` 必须与 `open()` 一致。** 只看配置能不能解析的话，这个工厂会对
        // 一个它开不出来的请求说"能"——那正是 `supports()` 存在要避免的事（计划编译
        // 据此选中它，然后第一帧失败）。
        if config.output != DecoderOutput::HostP010 {
            return self.adoptions.is_some();
        }
        self.pool.is_some()
    }

    fn open(&self, request: &VideoDecoderRequest) -> Result<Box<dyn VideoDecoding>> {
        let config = config_for(request)?;
        if config.output != DecoderOutput::HostP010 {
            let Some(adoptions) = &self.adoptions else {
                // 这台机器上没配 DMA-BUF 那条路。如实拒绝，不要退回主机域。
                return Err(Error::new(
                    domain::PLATFORM,
                    ErrorCode::Unsupported,
                    "这个工厂没有收养表，出不了 DMA-BUF 域的帧",
                ));
            };
            let decoder = MppVideoDecoding::create_native(&config, Arc::clone(adoptions))?;
            return Ok(Box::new(decoder));
        }
        let Some(pool) = &self.pool else {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "解码器需要一个资源池来安置输出帧",
            ));
        };
        let decoder = MppVideoDecoding::create_host(&config, Arc::clone(pool))?;
        Ok(Box::new(decoder))
    }
}
