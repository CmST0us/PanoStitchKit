// SPDX-License-Identifier: LicenseRef-Proprietary

//! NVDEC 解码器的 `VideoDecoding` 适配。
//!
//! 队列语义与 MPP / `VideoToolbox` 是同一份（`pano-video`）：背压是信号、格式变化要能
//! 说出来、时间随帧走。按请求发布主机 P010 或 CUDA 图像池中的 Main10 解码面。

use std::sync::Arc;

use pano_container_hevc::{
    extract_parameter_sets, parse_configuration_record, parse_sps_configuration_fields,
};
use pano_contracts::{
    DecodedPicture, EncodedSample, ImageDescriptor, ReceiveOutcome, SubmitOutcome,
    VideoDecoderFactory, VideoDecoderRequest, VideoDecoding, domains,
};
use pano_core::{Error, ErrorCode, Result, Status, domain};
use pano_provider_host::HostResourcePool;
use pano_video::DecodedFrameQueue;

use crate::context::CudaContext;
use crate::hevc_decoder::{
    HevcDecoder, HevcDecoderConfig, nvdec_available, validate_decoder_config,
};

/// 一路 NVDEC 解码，接在 [`VideoDecoding`] 协议上。
#[derive(Debug)]
pub struct NvidiaVideoDecoding {
    decoder: HevcDecoder,
    queue: DecodedFrameQueue,
    draining: bool,
}

impl NvidiaVideoDecoding {
    /// 开一路。解出来的帧落在**主机域**（P010）。
    ///
    /// # Errors
    ///
    /// 透传 [`HevcDecoder::create`] 的错误。
    pub fn create(
        context: Arc<CudaContext>,
        config: &HevcDecoderConfig,
        pool: Arc<HostResourcePool>,
    ) -> Result<Self> {
        let decoder = HevcDecoder::create(context, config)?;
        Ok(Self {
            decoder,
            queue: DecodedFrameQueue::for_host(pool),
            draining: false,
        })
    }

    /// 在途未取走的帧数。背压的依据。
    #[must_use]
    pub fn pending_count(&self) -> usize {
        self.queue.pending_count()
    }
}

impl VideoDecoding for NvidiaVideoDecoding {
    fn submit(&mut self, sample: EncodedSample) -> Result<SubmitOutcome> {
        if self.draining {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::NotReady,
                "已经开始排空，不再接收新样本",
            ));
        }
        // 先看队列再解码：反过来的话 WouldBlock 就成了谎话。
        if self.queue.full() {
            return Ok(SubmitOutcome::WouldBlock);
        }
        let mut completed = Vec::new();
        self.decoder.decode_queued(
            &sample.data,
            sample.presentation_time,
            sample.duration,
            sample.keyframe,
            &mut completed,
        )?;
        self.queue.push(completed);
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
        self.decoder.finish_queued(&mut completed)?;
        self.queue.push(completed);
        self.queue.mark_finished();
        Ok(())
    }

    fn flush(&mut self) -> Status {
        // NVDEC 的 parser 没有可用的中途 flush 入口；seek 由上层重建会话完成。
        // 这里只清空输出队列，与"丢弃在途工作"的语义一致（在途帧随会话作废）。
        self.queue.reset();
        self.draining = false;
        Ok(())
    }

    fn current_format(&self) -> Result<ImageDescriptor> {
        self.queue.current_format()
    }
}

/// 把请求翻译成解码器配置。**不认识的 codec 与输出域如实拒绝**，不去猜。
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
    // 两路 decoder 使用同一个请求域；CUDA 输出还要检查码流的位深。
    if request.output_domain.valid()
        && request.output_domain != domains::HOST
        && request.output_domain != crate::CUDA_DOMAIN
    {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::Unsupported,
            "NVDEC 解码输出需要主机域或 CUDA 域",
        )
        .with("requested", request.output_domain.name()));
    }
    let record = parse_configuration_record(&request.configuration)?;
    let config = HevcDecoderConfig {
        parameter_sets: extract_parameter_sets(&record)?,
    };
    validate_decoder_config(&config)?;
    if request.output_domain == crate::CUDA_DOMAIN
        && parse_sps_configuration_fields(&config.parameter_sets.sps)?.bit_depth_luma_minus8 != 2
    {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::Unsupported,
            "CUDA 输入链需要 Main10 码流",
        ));
    }
    Ok(config)
}

/// 按 `capabilities::VIDEO_DECODING` 注册的工厂。
#[derive(Clone)]
pub struct NvidiaVideoDecoderFactory {
    context: Option<Arc<CudaContext>>,
    pool: Option<Arc<HostResourcePool>>,
    device_pool: Option<Arc<crate::CudaResourcePool>>,
}

impl core::fmt::Debug for NvidiaVideoDecoderFactory {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("NvidiaVideoDecoderFactory")
            .field("context", &self.context.is_some())
            .field("pool", &self.pool.is_some())
            .finish()
    }
}

impl NvidiaVideoDecoderFactory {
    /// 以 CUDA 上下文与主机池构造。任一为 `None` 时如实拒绝所有请求。
    #[must_use]
    pub fn new(context: Option<Arc<CudaContext>>, pool: Option<Arc<HostResourcePool>>) -> Self {
        Self {
            context,
            pool,
            device_pool: None,
        }
    }

    /// 允许从解码回调直接发布该池中的 P010 面。
    #[must_use]
    pub fn with_device_pool(mut self, pool: Option<Arc<crate::CudaResourcePool>>) -> Self {
        self.device_pool = pool.filter(|p| {
            self.context
                .as_ref()
                .is_some_and(|ctx| Arc::ptr_eq(ctx, p.context()))
        });
        self
    }
}

impl VideoDecoderFactory for NvidiaVideoDecoderFactory {
    fn supports(&self, request: &VideoDecoderRequest) -> bool {
        // supports() 必须与 open() 一致：配置能解析但硬件不在时也要说"不能"。
        self.context.is_some()
            && (if request.output_domain == crate::CUDA_DOMAIN {
                self.device_pool.is_some()
            } else {
                self.pool.is_some()
            })
            && nvdec_available()
            && config_for(request).is_ok()
    }

    fn open(&self, request: &VideoDecoderRequest) -> Result<Box<dyn VideoDecoding>> {
        let config = config_for(request)?;
        let context = self.context.clone().ok_or_else(|| {
            Error::new(
                domain::PLATFORM,
                ErrorCode::Unsupported,
                "这台机器没有 CUDA 上下文，NVDEC 不可用",
            )
        })?;
        if request.output_domain == crate::CUDA_DOMAIN {
            let pool = self.device_pool.clone().ok_or_else(|| {
                Error::new(
                    domain::PLATFORM,
                    ErrorCode::Unsupported,
                    "CUDA 解码池不可用",
                )
            })?;
            let mut decoder = HevcDecoder::create(context, &config)?;
            decoder.set_device_pool(pool)?;
            return Ok(Box::new(NvidiaVideoDecoding {
                decoder,
                queue: DecodedFrameQueue::for_surfaces(crate::CUDA_DOMAIN),
                draining: false,
            }));
        }
        let pool = self.pool.clone().ok_or_else(|| {
            Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "解码器需要一个主机资源池来安置输出帧",
            )
        })?;
        let decoder = NvidiaVideoDecoding::create(context, &config, pool)?;
        Ok(Box::new(decoder))
    }
}
