// SPDX-License-Identifier: LicenseRef-Proprietary

//! 会话、已准备的成像意图与上下文。
//!
//! ## 解码流水线的线程边界
//!
//! 启用后，只有工作线程碰解码器、已宣告格式与配对器（[`DecodeSide`]）；只有调用线程
//! 碰协调器、执行器与编码器。面以拥有租约的形式跨越边界，从不以未钉住的原生指针跨越。

use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;
use std::time::Duration;

use pano_contracts::{
    CameraRig, CaptureDescriptor, ComputeProviding, DeviceResourceServices, EncodedOutputReader,
    EncodedSample, ImageDescriptor, ImageSurface, InferenceProviding, ReceiveOutcome,
    ResourceDomainId, ResourceInterop, SubmitOutcome, TimedPicture, VideoDecoderFactory,
    VideoDecoderRequest, VideoDecoding, VideoEncoderFactory, VideoEncoderRequest, VideoEncoding,
    capabilities,
};
use pano_core::profile::{Timeline, TimelineScope};
use pano_core::{
    CameraId, ClipId, Epoch, Error, ErrorCode, FrameId, MediaTime, Result, StageId, Status, domain,
};
use pano_platform::{
    BackendDeviceId, CapabilityGraph, DeviceCatalog, DeviceServicesSet, ProviderRegistry,
};
use pano_runtime::{
    CameraObservation, ExecutionPlan, FrameJoiner, FrameSet, JoinPolicy, PlanCompiler, PlanFailure,
    PreparedExecution, SessionCoordinator, SessionState, StageBinding, StageExecutor, StageGraph,
};

use crate::composition::Composition;

/// 采集内容与其相机装配。由 Importer 提供，只读。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Asset {
    capture: CaptureDescriptor,
    rig: CameraRig,
}

impl Asset {
    /// 以采集描述与装配构造。
    #[must_use]
    pub fn new(capture: CaptureDescriptor, rig: CameraRig) -> Self {
        Self { capture, rig }
    }

    /// 采集描述。
    #[must_use]
    pub fn capture(&self) -> &CaptureDescriptor {
        &self.capture
    }

    /// 相机装配。
    #[must_use]
    pub fn rig(&self) -> &CameraRig {
        &self.rig
    }

    /// 采集描述合法且至少有一路相机。
    #[must_use]
    pub fn valid(&self) -> bool {
        self.capture.valid() && self.rig.camera_count() != 0
    }
}

/// 一次执行的结果。
///
/// 持有输出租约：长期保留会消耗计划中的 output credit，这是明确的背压，不是暗中复制
/// 像素。`outputs` 是最后一个 stage 的**全部**输出面；`output` 是其中第一张。
#[derive(Clone, Debug, Default)]
pub struct FrameResult {
    /// 帧。
    pub frame: FrameId,
    /// 第一张输出。
    pub output: ImageSurface,
    /// 全部输出。
    pub outputs: Vec<ImageSurface>,
    /// 这一帧的呈现时间，取自配好对的观测。
    pub presentation_time: MediaTime,
    /// 这一帧的时长。
    pub duration: MediaTime,
}

/// A completed output from the session's selected preview or encoding path.
#[derive(Debug)]
pub enum SessionOutput {
    /// A stitched device frame ready for the display sink.
    Frame(FrameResult),
    /// A compressed access unit ready for the muxer.
    Sample(EncodedSample),
}

// ---------------------------------------------------------------------------
// 解码侧
// ---------------------------------------------------------------------------

/// 配好对的帧往哪里去：直接进协调器，或者进流水线的输出队列。
trait FrameSink {
    /// 是否经由流水线。
    fn pipelined(&self) -> bool;
    /// 非流水线时核对会话还能接收输入。
    fn intake_open(&self) -> Status;
    /// 交出一帧。
    fn publish(&mut self, frames: FrameSet) -> Status;
}

/// 非流水线：配好对就交给协调器校验帧序。
struct DirectSink<'a> {
    coordinator: &'a mut SessionCoordinator,
    ready: &'a mut VecDeque<FrameSet>,
}

impl FrameSink for DirectSink<'_> {
    fn pipelined(&self) -> bool {
        false
    }

    fn intake_open(&self) -> Status {
        let state = self.coordinator.state();
        if state.is_terminal() {
            return Err(Error::new(
                domain::KIT,
                ErrorCode::NotReady,
                "终态会话不可复用；新片段或 seek 需要新的会话",
            )
            .with("state", state));
        }
        Ok(())
    }

    fn publish(&mut self, frames: FrameSet) -> Status {
        self.coordinator.accept(&frames)?;
        self.ready.push_back(frames);
        Ok(())
    }
}

/// 解码器、已宣告格式与配对器。启用流水线后只有工作线程碰它。
struct DecodeSide {
    decoders: BTreeMap<CameraId, Box<dyn VideoDecoding>>,
    // 每路已经宣告过的格式。**第一次 FormatChanged 是初次宣告，不是变化**。
    announced_formats: BTreeMap<CameraId, ImageDescriptor>,
    // 记录各路解码器当前是否正处于已提交未排空 GOP 的活跃态。
    active_decode: BTreeMap<CameraId, bool>,
    joiner: FrameJoiner,
    decodes: bool,
    // 计划里解码那一步声明的输出域。
    declared_domain: Option<ResourceDomainId>,
    services: DeviceServicesSet,
}

impl DecodeSide {
    fn decode_sample(
        &mut self,
        camera: CameraId,
        sample: EncodedSample,
        sink: &mut dyn FrameSink,
    ) -> Status {
        if !self.decoders.contains_key(&camera) {
            return Err(decoder_not_open());
        }
        self.pump(camera, sink)?;
        let outcome = self
            .decoders
            .get_mut(&camera)
            .ok_or_else(decoder_not_open)?
            .submit(sample)?;
        if outcome == SubmitOutcome::WouldBlock {
            // 背压原样透出去。在这一层吞掉它、把样本攒起来，只是把内存压力挪个地方。
            return Err(Error::new(
                domain::KIT,
                ErrorCode::WouldBlock,
                "解码器满载，等 credit 后重试",
            ));
        }
        self.active_decode.insert(camera, true);
        self.pump(camera, sink)
    }

    /// 按需跳过一路相机的该帧解码：若前一个 GOP 有未吐出的延迟帧，先局部排空再注入
    /// 占位的空面观测，保持严格 PTS 配对与帧序连续性。
    fn skip_sample(
        &mut self,
        camera: CameraId,
        presentation_time: MediaTime,
        duration: MediaTime,
        sink: &mut dyn FrameSink,
    ) -> Status {
        if !self.decoders.contains_key(&camera) {
            return Err(decoder_not_open());
        }
        if self.active_decode.get(&camera).copied().unwrap_or(false) {
            self.decoders
                .get_mut(&camera)
                .ok_or_else(decoder_not_open)?
                .drain_gop()?;
            self.pump(camera, sink)?;
            self.active_decode.insert(camera, false);
        }
        let observation = CameraObservation {
            camera,
            presentation_time,
            duration,
            image: ImageSurface::default(),
        };
        self.accept_observation(observation, sink)
    }

    /// 把这一路已经解出来的帧喂进配对器。`finish()` 也要用：解码器的重排序窗口里还
    /// 压着最后几帧，不 drain 再 pump 就 EOS，那几帧永远不会变成观测。
    fn pump(&mut self, camera: CameraId, sink: &mut dyn FrameSink) -> Status {
        loop {
            let mut picture = TimedPicture::default();
            let decoder = self
                .decoders
                .get_mut(&camera)
                .ok_or_else(decoder_not_open)?;
            let received = decoder.receive(&mut picture)?;
            match received {
                ReceiveOutcome::NotReady | ReceiveOutcome::EndOfStream => break,
                ReceiveOutcome::FormatChanged => {
                    // **第一次是初次宣告，不是流中途变格式。**
                    let format = decoder.current_format()?;
                    if let std::collections::btree_map::Entry::Vacant(entry) =
                        self.announced_formats.entry(camera)
                    {
                        entry.insert(format);
                        continue;
                    }
                    // v1 不支持流中途换格式：下游的池与计划都是按一个尺寸冻结的。
                    return Err(Error::new(
                        domain::KIT,
                        ErrorCode::UnsupportedCombination,
                        "解码输出的格式在流中途变了；v1 的计划是冻结的",
                    )
                    .with("camera", camera.value()));
                }
                ReceiveOutcome::Produced => {}
            }
            if !self.announced_formats.contains_key(&camera) {
                // 解码器没宣告格式就交出帧，是它违反了协议。
                return Err(Error::new(
                    domain::KIT,
                    ErrorCode::NotReady,
                    "解码器在宣告格式之前就交出了帧",
                ));
            }
            let observation = CameraObservation {
                camera,
                presentation_time: picture.presentation_time,
                // 时长跟着帧走。
                duration: picture.duration,
                image: picture.image,
            };
            self.accept_observation(observation, sink)?;
        }
        Ok(())
    }

    fn accept_observation(
        &mut self,
        observation: CameraObservation,
        sink: &mut dyn FrameSink,
    ) -> Status {
        // 计划从解码开始时这条口对外是关着的；内部的解码路径（这一路开过解码器）要用它。
        if self.decodes && !self.decoders.contains_key(&observation.camera) {
            return Err(Error::new(
                domain::KIT,
                ErrorCode::InvalidArgument,
                "这个计划从解码开始；请提交编码样本",
            ));
        }
        if !sink.pipelined() {
            sink.intake_open()?;
        }
        if self.services.any_device_lost() {
            return Err(Error::new(
                domain::KIT,
                ErrorCode::DeviceLost,
                "设备已丢失，会话必须终止",
            ));
        }
        // **解码的输出域与计划里声明的必须一致，而这里是唯一同时看得见两者的地方。**
        if let Some(declared) = self.declared_domain {
            if observation.image.valid() && observation.image.domain() != declared {
                return Err(Error::new(
                    domain::KIT,
                    ErrorCode::IncompatibleSurface,
                    "解码交出的帧不在计划声明的域上",
                )
                .with("declared", declared.name())
                .with("actual", observation.image.domain().name()));
            }
        }
        if let Err(error) = self.joiner.submit(observation) {
            if sink.pipelined() && error.code() == ErrorCode::WouldBlock {
                return Err(Error::new(
                    domain::KIT,
                    ErrorCode::InvalidFormat,
                    "解码后的双目偏移超过配对窗口，不能重交已解码包",
                ));
            }
            return Err(error);
        }
        // 配对成功就交出去。配不齐时不推进任何状态。
        while let Some(frames) = self.joiner.try_join()? {
            sink.publish(frames)?;
        }
        Ok(())
    }

    /// 排空全部解码器并把剩下的帧喂进配对器，然后宣告 EOS。
    fn drain_all(&mut self, sink: &mut dyn FrameSink) -> Status {
        let cameras: Vec<CameraId> = self.decoders.keys().copied().collect();
        for camera in cameras {
            self.decoders
                .get_mut(&camera)
                .ok_or_else(decoder_not_open)?
                .drain()?;
            self.pump(camera, sink)?;
        }
        Ok(())
    }
}

fn decoder_not_open() -> Error {
    Error::new(domain::KIT, ErrorCode::NotReady, "这一路相机还没有开解码器")
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

// ---------------------------------------------------------------------------
// 解码流水线
// ---------------------------------------------------------------------------

const MAX_PACKETS: usize = 4;
/// Feed the decoder while the render thread consumes a prepared frame. The byte limit still applies.
const PREFETCH_PACKETS: usize = 16;
const MAX_BYTES: usize = 32 * 1024 * 1024;
const MAX_FRAMES: usize = 2;
/// 推理预取拆分时，解码线程与预取线程之间的有界帧队列深度：
/// 让硬件解码（VideoToolbox）与推理预取（ANE）真正并行，同时将驻留显存帧数严格封顶。
const DECODED_FRAMES: usize = 2;
/// Two prepared frames let conversion or inference overlap the current render.
const PREFETCH_FRAMES: usize = 2;
const MAX_RETRIES: usize = 4096;

enum PacketPayload {
    Encoded(EncodedSample),
    Skipped {
        presentation_time: MediaTime,
        duration: MediaTime,
    },
}

struct Packet {
    camera: CameraId,
    payload: PacketPayload,
}

fn encoded_packet_bytes(sample: &EncodedSample) -> usize {
    sample.data.len() + sample.decoder_configuration.as_ref().map_or(0, Vec::len)
}

fn packet_bytes(payload: &PacketPayload) -> usize {
    match payload {
        PacketPayload::Encoded(sample) => encoded_packet_bytes(sample),
        PacketPayload::Skipped { .. } => 0,
    }
}

struct PreparedFrame {
    frames: FrameSet,
    execution: Option<Box<PreparedExecution>>,
}

#[expect(
    clippy::struct_excessive_bools,
    reason = "四项生命周期标志分别对应关闭输入、强停、解码结束与整链结束"
)]
#[derive(Default)]
struct PipelineState {
    packets: VecDeque<Packet>,
    decoded: VecDeque<PreparedFrame>,
    frames: VecDeque<PreparedFrame>,
    bytes: usize,
    closing: bool,
    stopped: bool,
    decode_done: bool,
    done: bool,
    failure: Option<Error>,
}

struct PipelineShared {
    state: Mutex<PipelineState>,
    changed: Condvar,
    /// 压缩包输入队列上限。
    packet_limit: usize,
    /// 拆分出独立预取线程时的中间已解码帧队列上限（0 表示未拆分）。
    decoded_limit: usize,
    // Bounds the number of completed frames waiting for the render thread.
    frame_limit: usize,
}

impl PipelineShared {
    fn source(&self) -> usize {
        core::ptr::from_ref(self).addr()
    }

    fn wait<'a>(&self, guard: MutexGuard<'a, PipelineState>) -> MutexGuard<'a, PipelineState> {
        self.changed
            .wait(guard)
            .unwrap_or_else(PoisonError::into_inner)
    }

    fn wait_briefly<'a>(
        &self,
        guard: MutexGuard<'a, PipelineState>,
    ) -> MutexGuard<'a, PipelineState> {
        self.changed
            .wait_timeout(guard, Duration::from_millis(1))
            .map_or_else(|poisoned| poisoned.into_inner().0, |(guard, _)| guard)
    }

    fn wait_for_progress(&self, timeout: Duration) {
        let state = lock(&self.state);
        if state.stopped
            || state.done
            || state.failure.is_some()
            || !state.frames.is_empty()
            || (state.packets.len() < self.packet_limit && state.bytes < MAX_BYTES)
        {
            return;
        }
        let _ = self.changed.wait_timeout(state, timeout);
    }

    fn stop(&self) {
        {
            let mut state = lock(&self.state);
            state.stopped = true;
            state.packets.clear();
            state.decoded.clear();
            state.frames.clear();
            state.bytes = 0;
        }
        self.changed.notify_all();
    }

    fn push(&self, camera: CameraId, sample: &mut EncodedSample) -> Status {
        let size = encoded_packet_bytes(sample);
        self.push_payload(camera, size, || {
            PacketPayload::Encoded(std::mem::take(sample))
        })
    }

    fn push_skipped(
        &self,
        camera: CameraId,
        presentation_time: MediaTime,
        duration: MediaTime,
    ) -> Status {
        self.push_payload(camera, 0, || PacketPayload::Skipped {
            presentation_time,
            duration,
        })
    }

    fn push_payload(
        &self,
        camera: CameraId,
        size: usize,
        payload: impl FnOnce() -> PacketPayload,
    ) -> Status {
        let mut state = lock(&self.state);
        if let Some(failure) = &state.failure {
            return Err(failure.clone());
        }
        if state.closing || state.stopped {
            return Err(Error::new(
                domain::KIT,
                ErrorCode::NotReady,
                "解码流水线已停止接收",
            ));
        }
        if size > MAX_BYTES {
            return Err(Error::new(
                domain::KIT,
                ErrorCode::InsufficientMemory,
                "压缩包超过流水线的 32 MiB 上限",
            ));
        }
        if state.packets.len() == self.packet_limit || size > MAX_BYTES - state.bytes {
            return Err(Error::new(
                domain::KIT,
                ErrorCode::WouldBlock,
                "解码流水线输入队列已满",
            ));
        }
        state.bytes += size;
        state.packets.push_back(Packet {
            camera,
            payload: payload(),
        });
        self.changed.notify_all();
        Ok(())
    }

    fn publish_decoded(
        &self,
        frames: FrameSet,
        prefix: &mut Option<(StageExecutor, usize)>,
    ) -> Status {
        let pts = frames.first_presentation_time();
        {
            let mut state = lock(&self.state);
            Timeline::event("frame.decoded", pts, self.source(), 0, 'I');
            let mut room = TimelineScope::new("queue.wait_decoded_room", pts, self.source());
            while !state.stopped
                && state.failure.is_none()
                && state.decoded.len() >= self.decoded_limit
            {
                state = self.wait(state);
            }
            room.finish();
            if state.stopped || state.failure.is_some() {
                return Err(Error::new(
                    domain::KIT,
                    ErrorCode::Cancelled,
                    "解码流水线已取消",
                ));
            }
        }
        let execution = match prefix.as_mut() {
            Some((executor, index)) => Some(executor.prepare_prefix(&frames, *index)?),
            None => None,
        };
        let mut state = lock(&self.state);
        if state.stopped || state.failure.is_some() {
            return Err(Error::new(
                domain::KIT,
                ErrorCode::Cancelled,
                "解码流水线已取消",
            ));
        }
        state.decoded.push_back(PreparedFrame { frames, execution });
        self.changed.notify_all();
        Ok(())
    }

    fn publish(&self, frames: FrameSet, prefetch: &mut Option<(StageExecutor, usize)>) -> Status {
        let pts = frames.first_presentation_time();
        let mut state = lock(&self.state);
        Timeline::event("frame.ready", pts, self.source(), 0, 'I');
        let mut room = TimelineScope::new("queue.wait_room", pts, self.source());
        while !state.stopped && state.frames.len() >= self.frame_limit {
            state = self.wait(state);
        }
        room.finish();
        if state.stopped {
            return Err(Error::new(
                domain::KIT,
                ErrorCode::Cancelled,
                "解码流水线已取消",
            ));
        }
        drop(state);
        let execution = match prefetch.as_mut() {
            Some((executor, index)) => Some(executor.prepare_until(&frames, *index)?),
            None => None,
        };
        let mut state = lock(&self.state);
        if state.stopped {
            return Err(Error::new(
                domain::KIT,
                ErrorCode::Cancelled,
                "Preparation cancelled",
            ));
        }
        state.frames.push_back(PreparedFrame { frames, execution });
        Timeline::event(
            "queue.push",
            pts,
            self.source(),
            i64::try_from(state.frames.len()).unwrap_or(i64::MAX),
            'I',
        );
        self.changed.notify_all();
        Ok(())
    }

    fn take(&self) -> Result<Option<PreparedFrame>> {
        let mut state = lock(&self.state);
        // 有界等待：在 EOF 之前不无限等另一只眼。
        let mut waiting =
            TimelineScope::new("queue.wait_frame", MediaTime::default(), self.source());
        let ready = |state: &PipelineState| {
            state.stopped || state.done || state.failure.is_some() || !state.frames.is_empty()
        };
        if state.closing {
            while !ready(&state) {
                state = self.wait(state);
            }
        } else if !ready(&state) {
            state = self.wait_briefly(state);
        }
        waiting.finish();
        if let Some(failure) = &state.failure {
            return Err(failure.clone());
        }
        if state.stopped {
            return Err(Error::new(
                domain::KIT,
                ErrorCode::Cancelled,
                "解码流水线已取消",
            ));
        }
        let Some(frame) = state.frames.pop_front() else {
            return Ok(None);
        };
        Timeline::event(
            "queue.take",
            frame.frames.first_presentation_time(),
            self.source(),
            i64::try_from(state.frames.len()).unwrap_or(i64::MAX),
            'I',
        );
        self.changed.notify_all();
        Ok(Some(frame))
    }

    fn close(&self) {
        lock(&self.state).closing = true;
        self.changed.notify_all();
    }

    /// 解码工作线程主体（阶段 1）。
    fn run(
        &self,
        decode: &Mutex<DecodeSide>,
        mut prefetch: Option<(StageExecutor, usize)>,
        split_prefetch: bool,
    ) {
        let work = || -> Status {
            loop {
                let packet = {
                    let mut state = lock(&self.state);
                    while !(state.stopped
                        || state.failure.is_some()
                        || state.closing
                        || !state.packets.is_empty())
                    {
                        state = self.wait(state);
                    }
                    if state.stopped || state.failure.is_some() {
                        return Ok(());
                    }
                    let Some(packet) = state.packets.pop_front() else {
                        break;
                    };
                    state.bytes = state.bytes.saturating_sub(packet_bytes(&packet.payload));
                    self.changed.notify_all();
                    packet
                };
                // 原样保留被拒的包；有界重试是给需要轮询的 provider，而不是再要一个包。
                let mut retries = 0usize;
                loop {
                    let mut sink = PipelineSink {
                        shared: self,
                        prefetch: &mut prefetch,
                        split_prefetch,
                    };
                    let status = match &packet.payload {
                        PacketPayload::Encoded(sample) => {
                            lock(decode).decode_sample(packet.camera, sample.clone(), &mut sink)
                        }
                        PacketPayload::Skipped {
                            presentation_time,
                            duration,
                        } => lock(decode).skip_sample(
                            packet.camera,
                            *presentation_time,
                            *duration,
                            &mut sink,
                        ),
                    };
                    let Err(error) = status else {
                        break;
                    };
                    retries += 1;
                    if error.code() != ErrorCode::WouldBlock || retries > MAX_RETRIES {
                        return Err(error);
                    }
                    let state = self.wait_briefly(lock(&self.state));
                    if state.stopped || state.failure.is_some() {
                        return Ok(());
                    }
                }
            }
            let mut sink = PipelineSink {
                shared: self,
                prefetch: &mut prefetch,
                split_prefetch,
            };
            let mut side = lock(decode);
            side.drain_all(&mut sink)?;
            side.joiner.end_of_stream()
        };
        let status =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(work)).unwrap_or_else(|_| {
                Err(Error::new(
                    domain::KIT,
                    ErrorCode::InternalError,
                    "解码工作线程异常",
                ))
            });
        let mut state = lock(&self.state);
        if let Err(error) = status {
            if !state.stopped && state.failure.is_none() {
                state.failure = Some(error);
            }
        }
        state.decode_done = true;
        if !split_prefetch {
            state.done = true;
        }
        state.packets.clear();
        state.bytes = 0;
        self.changed.notify_all();
    }

    /// 独立推理预取工作线程主体（阶段 2）：仅运行模型主体推理（如 ANE `Backbone + NNFlow`），
    /// 前缀（解码、网格、`PanoRect`、`MetalPrepare`）已由阶段 1（`pano-decode`）提前完成。
    fn run_prefetch(&self, mut executor: StageExecutor, boundary_index: usize) {
        let work = || -> Status {
            loop {
                let mut item = {
                    let mut state = lock(&self.state);
                    while !(state.stopped
                        || state.failure.is_some()
                        || !state.decoded.is_empty()
                        || state.decode_done)
                    {
                        state = self.wait(state);
                    }
                    if state.stopped || state.failure.is_some() {
                        return Ok(());
                    }
                    let Some(item) = state.decoded.pop_front() else {
                        break;
                    };
                    // 立即唤醒解码线程，让下一帧的解码 + PanoRect + MetalPrepare 与本帧 ANE 完全并行。
                    self.changed.notify_all();
                    item
                };
                let pts = item.frames.first_presentation_time();
                {
                    let mut state = lock(&self.state);
                    Timeline::event("frame.ready", pts, self.source(), 0, 'I');
                    let mut room = TimelineScope::new("queue.wait_room", pts, self.source());
                    while !state.stopped
                        && state.failure.is_none()
                        && state.frames.len() >= self.frame_limit
                    {
                        state = self.wait(state);
                    }
                    room.finish();
                    if state.stopped || state.failure.is_some() {
                        return Ok(());
                    }
                }
                if let Some(execution) = item.execution.as_deref_mut() {
                    executor.finish_prepared_boundary(execution)?;
                } else {
                    item.execution = Some(executor.prepare_until(&item.frames, boundary_index)?);
                }
                let mut state = lock(&self.state);
                if state.stopped || state.failure.is_some() {
                    return Ok(());
                }
                state.frames.push_back(item);
                Timeline::event(
                    "queue.push",
                    pts,
                    self.source(),
                    i64::try_from(state.frames.len()).unwrap_or(i64::MAX),
                    'I',
                );
                self.changed.notify_all();
            }
            Ok(())
        };
        let status =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(work)).unwrap_or_else(|_| {
                Err(Error::new(
                    domain::KIT,
                    ErrorCode::InternalError,
                    "推理预取工作线程异常",
                ))
            });
        let mut state = lock(&self.state);
        if let Err(error) = status {
            if !state.stopped && state.failure.is_none() {
                state.failure = Some(error);
            }
        }
        state.done = true;
        state.decoded.clear();
        self.changed.notify_all();
    }
}

/// 流水线：配好对的帧进输出队列，必要时先交由独立预取线程或内联做推理预备。
struct PipelineSink<'a> {
    shared: &'a PipelineShared,
    prefetch: &'a mut Option<(StageExecutor, usize)>,
    split_prefetch: bool,
}

impl FrameSink for PipelineSink<'_> {
    fn pipelined(&self) -> bool {
        true
    }

    fn intake_open(&self) -> Status {
        Ok(())
    }

    fn publish(&mut self, frames: FrameSet) -> Status {
        if self.split_prefetch {
            self.shared.publish_decoded(frames, self.prefetch)
        } else {
            self.shared.publish(frames, self.prefetch)
        }
    }
}

struct DecodePipeline {
    shared: Arc<PipelineShared>,
    worker: Option<JoinHandle<()>>,
    prefetch_worker: Option<JoinHandle<()>>,
    // 启用时开过解码器的那几路。输入线程据此判断，不去碰解码侧。
    cameras: Vec<CameraId>,
}

impl DecodePipeline {
    fn stop(&mut self) {
        self.shared.stop();
        self.join();
    }

    fn join(&mut self) {
        if let Some(worker) = self.worker.take() {
            // 工作线程自己捕获了 panic，join 的错误只可能来自那之外，忽略即可。
            let _ = worker.join();
        }
        if let Some(prefetch_worker) = self.prefetch_worker.take() {
            let _ = prefetch_worker.join();
        }
    }
}

// ---------------------------------------------------------------------------
// 会话
// ---------------------------------------------------------------------------

/// 有序的单生产者会话。
///
/// 同一 session 的提交必须按序；调用线程可以变化。启用解码流水线后，允许一个输入线程
/// 调用 `submit_sample`，与一个输出线程调用 `try_receive` / `try_receive_sample` 并行
/// （需要调用方自己把会话的访问分给两条线程，例如放进 `Mutex`）。
#[expect(
    clippy::struct_excessive_bools,
    reason = "这些开关各自对应计划冻结时定下的一项独立事实，与 C++ 会话逐一对应"
)]
pub struct PanoramaSession {
    decode: Arc<Mutex<DecodeSide>>,
    pipeline: Option<DecodePipeline>,
    prefetch: Option<(StageExecutor, usize)>,
    prefetch_enabled: bool,
    ready_preparation: Option<Box<PreparedExecution>>,
    coordinator: SessionCoordinator,
    services: DeviceServicesSet,
    plan: Arc<ExecutionPlan>,
    registry: Arc<ProviderRegistry>,
    executor: StageExecutor,
    decodes: bool,
    input_started: bool,
    decoder_provider: String,
    encodes: bool,
    encoder_provider: String,
    encoder: Option<Box<dyn VideoEncoding>>,
    encoder_drained: bool,
    // `finish()` 为了完成排空会自己把管道推到底——它必须**把取出来的东西留下**。
    finished_samples: VecDeque<EncodedSample>,
    finished_frames: VecDeque<FrameResult>,
    // 已配对但尚未提交给执行器的帧。
    ready: VecDeque<FrameSet>,
    // 已经跑完但编码器当时满了的那一帧。**留着它**：丢掉就是白跑一整帧。
    pending_picture: Option<FrameResult>,
}

impl core::fmt::Debug for PanoramaSession {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("PanoramaSession")
            .field("state", &self.coordinator.state())
            .field("decodes", &self.decodes)
            .field("encodes", &self.encodes)
            .finish_non_exhaustive()
    }
}

impl Drop for PanoramaSession {
    fn drop(&mut self) {
        // 在工作线程用到的任何成员销毁之前汇合它。
        if let Some(pipeline) = &mut self.pipeline {
            pipeline.stop();
        }
    }
}

impl PanoramaSession {
    /// 注册表**按值**传入：会话拥有它。`PreparedComposition::make_frame_session` 交进来
    /// 的是 `instantiate_for_session()` 造的那一份。
    #[must_use]
    pub fn new(
        clip: ClipId,
        epoch: Epoch,
        cameras: Vec<CameraId>,
        services: DeviceServicesSet,
        plan: Arc<ExecutionPlan>,
        registry: ProviderRegistry,
    ) -> Self {
        let registry = Arc::new(registry);
        let executor =
            StageExecutor::new(Arc::clone(&plan), Arc::clone(&registry), services.clone());
        // 计划的第一个 stage 是解码时，这个会话从**编码样本**开始；最后一个是编码时，交出
        // 的是**编码样本**。在构造时定下来，不在每次提交时判。
        let first = plan.stages().first();
        let decodes = first.is_some_and(|stage| stage.capability == capabilities::VIDEO_DECODING);
        let decoder_provider = if decodes {
            first
                .map(|stage| stage.provider.clone())
                .unwrap_or_default()
        } else {
            String::new()
        };
        let last = plan.stages().last();
        let encodes = last.is_some_and(|stage| stage.capability == capabilities::VIDEO_ENCODING);
        let encoder_provider = if encodes {
            last.map(|stage| stage.provider.clone()).unwrap_or_default()
        } else {
            String::new()
        };
        let decode = DecodeSide {
            decoders: BTreeMap::new(),
            announced_formats: BTreeMap::new(),
            active_decode: BTreeMap::new(),
            joiner: FrameJoiner::new(clip, epoch, cameras, JoinPolicy::default()),
            decodes,
            declared_domain: if decodes {
                first.map(|stage| stage.domain)
            } else {
                None
            },
            services: services.clone(),
        };
        Self {
            decode: Arc::new(Mutex::new(decode)),
            pipeline: None,
            prefetch: None,
            prefetch_enabled: false,
            ready_preparation: None,
            coordinator: SessionCoordinator::new(clip, epoch),
            services,
            plan,
            registry,
            executor,
            decodes,
            input_started: false,
            decoder_provider,
            encodes,
            encoder_provider,
            encoder: None,
            encoder_drained: false,
            finished_samples: VecDeque::new(),
            finished_frames: VecDeque::new(),
            ready: VecDeque::new(),
            pending_picture: None,
        }
    }

    /// 在开好编解码器、绑定 stage 后启用推理预取。必须在启用解码流水线之前调用。
    ///
    /// # Errors
    ///
    /// 时机不对返回 [`ErrorCode::InvalidArgument`]；计划的前缀或推理不支持隔离预备时
    /// 返回 [`ErrorCode::Unsupported`]。
    pub fn enable_inference_prefetch(&mut self) -> Status {
        self.enable_prefetch(None).map(|_| ())
    }

    /// Overlap frame-local GPU preparation of the first compute stage with rendering.
    /// # Errors
    /// Returns false for plans without this boundary. Setup and registry errors propagate.
    pub fn enable_compute_prefetch(&mut self, provider: &str) -> Result<bool> {
        self.enable_prefetch(Some(provider))
    }

    fn enable_prefetch(&mut self, compute: Option<&str>) -> Result<bool> {
        let no_decoders = lock(&self.decode).decoders.is_empty();
        if self.pipeline.is_some()
            || self.prefetch_enabled
            || self.input_started
            || !self.decodes
            || no_decoders
        {
            return Err(Error::new(
                domain::KIT,
                ErrorCode::InvalidArgument,
                "Enable preparation after binding/opening codecs and before decode pipeline",
            ));
        }
        let mut isolate: Vec<String> = Vec::new();
        for (index, stage) in self.plan.stages().iter().enumerate() {
            if stage.capability == capabilities::VIDEO_DECODING {
                continue;
            }
            if let Some(name) = compute {
                let Some(probe) = &stage.compute_probe else {
                    return Ok(false);
                };
                if stage.capability != capabilities::COMPUTE_PROVIDING
                    || stage.provider != name
                    || !self
                        .registry
                        .acquire_named::<dyn ComputeProviding>(name)?
                        .supports_preparation(probe)
                {
                    return Ok(false);
                }
                self.prefetch = Some((self.executor.with_registry(self.registry.clone()), index));
                self.prefetch_enabled = true;
                return Ok(true);
            }
            if stage.capability == capabilities::INFERENCE_PROVIDING {
                let provider = self
                    .registry
                    .acquire_named::<dyn InferenceProviding>(&stage.provider)?;
                if stage
                    .inference_probe
                    .as_ref()
                    .is_none_or(|probe| !provider.supports_preparation(probe))
                {
                    return Err(Error::new(
                        domain::KIT,
                        ErrorCode::Unsupported,
                        "First inference does not support isolated preparation",
                    ));
                }
                let registry = Arc::new(self.registry.isolate(&isolate)?);
                self.prefetch = Some((self.executor.with_registry(registry), index));
                self.prefetch_enabled = true;
                return Ok(true);
            }
            if stage.capability != capabilities::COMPUTE_PROVIDING {
                return Err(Error::new(
                    domain::KIT,
                    ErrorCode::Unsupported,
                    "Preparation prefix must contain only isolated compute stages",
                ));
            }
            if !isolate.contains(&stage.provider) {
                isolate.push(stage.provider.clone());
            }
        }
        if compute.is_some() {
            return Ok(false);
        }
        Err(Error::new(
            domain::KIT,
            ErrorCode::Unsupported,
            "No preparable inference stage",
        ))
    }

    /// Whether the decode worker prepares frame-local work ahead of rendering.
    #[must_use]
    pub fn frame_preparation_enabled(&self) -> bool {
        self.prefetch_enabled && self.pipeline.is_some()
    }

    /// 在开好编解码器、绑定 stage 后启用解码流水线。
    ///
    /// 解码/配对独占一个工作线程，拼接与跨帧状态仍由调用线程顺序执行。固定上限：4 个
    /// 压缩包（32 MiB）、2 对已解码帧，另加工作中的一个包及 provider 自身的重排序窗口。
    /// 必须在首次提交之前调用。
    ///
    /// # Errors
    ///
    /// 时机不对返回 [`ErrorCode::InvalidArgument`]；线程创建失败返回
    /// [`ErrorCode::InternalError`]。
    pub fn enable_decode_pipeline(&mut self) -> Status {
        let (no_decoders, announced, cameras) = {
            let side = lock(&self.decode);
            (
                side.decoders.is_empty(),
                !side.announced_formats.is_empty(),
                side.decoders.keys().copied().collect::<Vec<_>>(),
            )
        };
        if self.pipeline.is_some()
            || !self.decodes
            || no_decoders
            || (self.encodes && self.encoder.is_none())
            || self.input_started
            || self.coordinator.accepted_count() != 0
            || self.coordinator.state() != SessionState::Ready
            || announced
        {
            return Err(Error::new(
                domain::KIT,
                ErrorCode::InvalidArgument,
                "流水线必须在开好解码器后、首次提交前启用一次",
            ));
        }
        let prefetch = self.prefetch.take();
        let is_compute_prefetch = prefetch.as_ref().is_some_and(|(_, index)| {
            self.plan.stages()[*index].capability == capabilities::COMPUTE_PROVIDING
        });
        let split_prefetch = prefetch.is_some() && !is_compute_prefetch;
        let shared = Arc::new(PipelineShared {
            state: Mutex::new(PipelineState::default()),
            changed: Condvar::new(),
            packet_limit: if prefetch.is_some() {
                PREFETCH_PACKETS
            } else {
                MAX_PACKETS
            },
            decoded_limit: if split_prefetch { DECODED_FRAMES } else { 0 },
            frame_limit: if prefetch.is_some() {
                PREFETCH_FRAMES
            } else {
                MAX_FRAMES
            },
        });
        let (decode_prefetch, split_prefetch_task) = if split_prefetch {
            let boundary_index = prefetch.as_ref().map_or(0, |(_, idx)| *idx);
            let ane_executor = self.executor.with_registry(Arc::clone(&self.registry));
            (prefetch, Some((ane_executor, boundary_index)))
        } else {
            (prefetch, None)
        };
        let worker_shared = Arc::clone(&shared);
        let decode = Arc::clone(&self.decode);
        let spawned = std::thread::Builder::new()
            .name("pano-decode".to_owned())
            .spawn(move || worker_shared.run(&decode, decode_prefetch, split_prefetch));
        let worker = spawned.map_err(|error| {
            Error::new(domain::KIT, ErrorCode::InternalError, error.to_string())
        })?;
        let prefetch_worker = if let Some((executor, boundary_index)) = split_prefetch_task {
            let prefetch_shared = Arc::clone(&shared);
            match std::thread::Builder::new()
                .name("pano-prefetch".to_owned())
                .spawn(move || prefetch_shared.run_prefetch(executor, boundary_index))
            {
                Ok(handle) => Some(handle),
                Err(error) => {
                    shared.stop();
                    let _ = worker.join();
                    return Err(Error::new(
                        domain::KIT,
                        ErrorCode::InternalError,
                        error.to_string(),
                    ));
                }
            }
        } else {
            None
        };
        self.pipeline = Some(DecodePipeline {
            shared,
            worker: Some(worker),
            prefetch_worker,
            cameras,
        });
        Ok(())
    }

    /// 解码流水线是否已启用。
    #[must_use]
    pub fn decode_pipeline_enabled(&self) -> bool {
        self.pipeline.is_some()
    }

    /// 绑定一个 stage。**每个 stage 都必须绑定，否则 `try_receive` 会失败。**
    ///
    /// # Errors
    ///
    /// 流水线或预取已启用返回 [`ErrorCode::NotReady`]；计划里没有这个 stage 返回
    /// [`ErrorCode::InvalidArgument`]。
    pub fn bind_stage(&mut self, stage: StageId, binding: Arc<dyn StageBinding>) -> Status {
        if self.prefetch_enabled || self.pipeline.is_some() {
            return Err(Error::new(
                domain::KIT,
                ErrorCode::NotReady,
                "Cannot rebind a running/prepared pipeline",
            ));
        }
        self.executor.bind_stage(stage, binding)
    }

    /// 这个会话是从**编码样本**开始的吗。由已冻结的计划决定。
    #[must_use]
    pub fn decodes_input(&self) -> bool {
        self.decodes
    }

    /// 为某一路相机开一个解码器。**只在 `decodes_input()` 为真时有效。**
    ///
    /// 解码器是每条流一个的有状态对象，所以每路相机各开一个。配置字节由调用方给。
    ///
    /// # Errors
    ///
    /// 流水线已启用返回 [`ErrorCode::NotReady`]；计划不从解码开始或这一路已开过返回
    /// [`ErrorCode::InvalidArgument`]；工厂取用或打开失败时透传。
    pub fn open_decoder(&mut self, camera: CameraId, request: &VideoDecoderRequest) -> Status {
        if self.pipeline.is_some() {
            return Err(Error::new(
                domain::KIT,
                ErrorCode::NotReady,
                "流水线启用后不能重配编解码器",
            ));
        }
        if !self.decodes {
            return Err(Error::new(
                domain::KIT,
                ErrorCode::InvalidArgument,
                "这个计划不从解码开始，不需要解码器",
            ));
        }
        if lock(&self.decode).decoders.contains_key(&camera) {
            // 重复开一路会把上一路的在途状态丢掉而不报错。要换流就换会话。
            return Err(Error::new(
                domain::KIT,
                ErrorCode::InvalidArgument,
                "这一路相机已经开过解码器了",
            ));
        }
        // 按**名字**取工厂。`open()` 必须拒绝 `supports()` 拒绝的东西，这里不再先问一遍。
        let factory = self
            .registry
            .acquire_named::<dyn VideoDecoderFactory>(&self.decoder_provider)?;
        let decoder = factory.open(request)?;
        lock(&self.decode).decoders.insert(camera, decoder);
        Ok(())
    }

    /// 提交一路观测。**只在 `decodes_input()` 为假时有效。**
    ///
    /// # Errors
    ///
    /// 流水线已启用或计划从解码开始返回 [`ErrorCode::InvalidArgument`]；积压满返回
    /// [`ErrorCode::WouldBlock`]——等 credit 后重试；其余校验失败时透传。
    pub fn submit(&mut self, observation: CameraObservation) -> Status {
        if self.pipeline.is_some() {
            return Err(Error::new(
                domain::KIT,
                ErrorCode::InvalidArgument,
                "解码流水线只接收编码样本",
            ));
        }
        let mut sink = DirectSink {
            coordinator: &mut self.coordinator,
            ready: &mut self.ready,
        };
        lock(&self.decode).accept_observation(observation, &mut sink)
    }

    /// 提交一路的编码样本。**只在 `decodes_input()` 为真时有效。**
    ///
    /// # Errors
    ///
    /// 解码器满载或流水线队列满返回 [`ErrorCode::WouldBlock`]；计划不从解码开始返回
    /// [`ErrorCode::InvalidArgument`]；终态或没开解码器返回 [`ErrorCode::NotReady`]。
    pub fn submit_sample(&mut self, camera: CameraId, mut sample: EncodedSample) -> Status {
        // 配置一旦启用就冻结；输入线程不能读协调器，它只属于输出线程。
        if let Some(pipeline) = &self.pipeline {
            if !pipeline.cameras.contains(&camera) {
                return Err(decoder_not_open());
            }
            return pipeline.shared.push(camera, &mut sample);
        }
        if !self.decodes {
            return Err(Error::new(
                domain::KIT,
                ErrorCode::InvalidArgument,
                "这个计划不从解码开始；请提交已解码的观测",
            ));
        }
        let state = self.coordinator.state();
        if state.is_terminal() {
            return Err(Error::new(
                domain::KIT,
                ErrorCode::NotReady,
                "终态会话不可复用；新片段或 seek 需要新的会话",
            )
            .with("state", state));
        }
        let mut side = lock(&self.decode);
        if !side.decoders.contains_key(&camera) {
            return Err(decoder_not_open());
        }
        self.input_started = true;
        let mut sink = DirectSink {
            coordinator: &mut self.coordinator,
            ready: &mut self.ready,
        };
        side.decode_sample(camera, sample, &mut sink)
    }

    /// Submit a demuxed packet, leaving it available for retry on backpressure.
    /// The decode pipeline takes ownership of its bytes only after reserving queue credit.
    ///
    /// # Errors
    /// Returns the same submission errors as [`Self::submit_sample`].
    pub fn try_submit_sample(&mut self, camera: CameraId, sample: &mut EncodedSample) -> Status {
        if let Some(pipeline) = &self.pipeline {
            if !pipeline.cameras.contains(&camera) {
                return Err(decoder_not_open());
            }
            return pipeline.shared.push(camera, sample);
        }
        self.submit_sample(camera, sample.clone())?;
        *sample = EncodedSample::default();
        Ok(())
    }

    /// 按需跳过一路相机的该帧解码（用于 GOP 级单镜头直出），仅向配对器登记时间戳占位。
    ///
    /// # Errors
    ///
    /// 流水线队列满返回 [`ErrorCode::WouldBlock`]；计划不从解码开始、终态或未开解码器时报错。
    pub fn submit_skipped_sample(
        &mut self,
        camera: CameraId,
        presentation_time: MediaTime,
        duration: MediaTime,
    ) -> Status {
        if let Some(pipeline) = &self.pipeline {
            if !pipeline.cameras.contains(&camera) {
                return Err(decoder_not_open());
            }
            return pipeline
                .shared
                .push_skipped(camera, presentation_time, duration);
        }
        if !self.decodes {
            return Err(Error::new(
                domain::KIT,
                ErrorCode::InvalidArgument,
                "这个计划不从解码开始；不能跳过编码样本",
            ));
        }
        let state = self.coordinator.state();
        if state.is_terminal() {
            return Err(Error::new(
                domain::KIT,
                ErrorCode::NotReady,
                "终态会话不可复用；新片段或 seek 需要新的会话",
            )
            .with("state", state));
        }
        let mut side = lock(&self.decode);
        if !side.decoders.contains_key(&camera) {
            return Err(decoder_not_open());
        }
        self.input_started = true;
        let mut sink = DirectSink {
            coordinator: &mut self.coordinator,
            ready: &mut self.ready,
        };
        side.skip_sample(camera, presentation_time, duration, &mut sink)
    }

    /// 这个会话的输出是**编码样本**吗。由已冻结的计划决定。
    #[must_use]
    pub fn encodes_output(&self) -> bool {
        self.encodes
    }

    /// 开输出编码器。**只在 `encodes_output()` 为真时有效**，而且只有一个。
    ///
    /// # Errors
    ///
    /// 流水线已启用返回 [`ErrorCode::NotReady`]；计划不以编码结束或已开过返回
    /// [`ErrorCode::InvalidArgument`]；工厂取用或打开失败时透传。
    pub fn open_encoder(&mut self, request: &VideoEncoderRequest) -> Status {
        if self.pipeline.is_some() {
            return Err(Error::new(
                domain::KIT,
                ErrorCode::NotReady,
                "流水线启用后不能重配编解码器",
            ));
        }
        if !self.encodes {
            return Err(Error::new(
                domain::KIT,
                ErrorCode::InvalidArgument,
                "这个计划不以编码结束，不需要编码器",
            ));
        }
        if self.encoder.is_some() {
            // 重复开一次会把上一次的在途重排序状态丢掉而不报错。
            return Err(Error::new(
                domain::KIT,
                ErrorCode::InvalidArgument,
                "这个会话已经开过编码器了",
            ));
        }
        let factory = self
            .registry
            .acquire_named::<dyn VideoEncoderFactory>(&self.encoder_provider)?;
        self.encoder = Some(factory.open(request)?);
        Ok(())
    }

    /// Give a pipelined export exclusive access to completed packets while it feeds frames.
    /// The reader is woken on every exit, including a failed or unwinding producer.
    pub fn with_encoded_output_reader<T>(
        &mut self,
        drive: impl FnOnce(&mut Self, Option<Box<dyn EncodedOutputReader>>) -> T,
    ) -> T {
        let reader = if self.frame_preparation_enabled() {
            self.encoder
                .as_mut()
                .and_then(|encoder| encoder.take_output_reader())
        } else {
            None
        };
        let Some(reader) = reader else {
            return drive(self, None);
        };

        struct OutputScope<'a>(&'a mut PanoramaSession);
        impl Drop for OutputScope<'_> {
            fn drop(&mut self) {
                if let Some(encoder) = &mut self.0.encoder {
                    encoder.close_output_reader();
                }
            }
        }
        let scope = OutputScope(self);
        drive(scope.0, Some(reader))
    }

    /// 取一帧已完成的结果。尚未就绪时返回 `None`。**只在 `encodes_output()` 为假时有效。**
    ///
    /// # Errors
    ///
    /// 计划以编码结束返回 [`ErrorCode::InvalidArgument`]；执行或提交失败时透传。
    pub fn try_receive(&mut self) -> Result<Option<FrameResult>> {
        if self.encodes {
            return Err(Error::new(
                domain::KIT,
                ErrorCode::InvalidArgument,
                "这个计划以编码结束；请取编码样本",
            ));
        }
        // `finish()` 排空时跑出来的那些先交出去，按产出顺序。
        if let Some(frame) = self.finished_frames.pop_front() {
            return Ok(Some(frame));
        }
        self.run_frame()
    }

    /// 取一个编码样本。**只在 `encodes_output()` 为真时有效。**
    ///
    /// 它会在需要时先跑一帧：编码器要有输入才有输出。尚未就绪时返回 `None`。
    ///
    /// # Errors
    ///
    /// 计划不以编码结束返回 [`ErrorCode::InvalidArgument`]；没开编码器返回
    /// [`ErrorCode::NotReady`]；执行或编码失败时透传。
    pub fn try_receive_sample(&mut self) -> Result<Option<EncodedSample>> {
        if !self.encodes {
            return Err(Error::new(
                domain::KIT,
                ErrorCode::InvalidArgument,
                "这个计划不以编码结束；请取已拼好的帧",
            ));
        }
        if self.encoder.is_none() {
            return Err(Error::new(
                domain::KIT,
                ErrorCode::NotReady,
                "还没有开编码器",
            ));
        }
        if let Some(sample) = self.finished_samples.pop_front() {
            return Ok(Some(sample));
        }
        self.receive_sample_from_encoder()
    }

    fn poll_encoder(&mut self) -> Result<Option<EncodedSample>> {
        let encoder = self
            .encoder
            .as_mut()
            .ok_or_else(|| Error::new(domain::KIT, ErrorCode::NotReady, "还没有开编码器"))?;
        let mut sample = EncodedSample::default();
        if encoder.receive(&mut sample)? == ReceiveOutcome::Produced {
            Timeline::event("encoder.received", sample.presentation_time, 0, 0, 'I');
            return Ok(Some(sample));
        }
        Ok(None)
    }

    /// `try_receive_sample()` 的下半截：只问编码器，不看 `finished_samples`。
    fn receive_sample_from_encoder(&mut self) -> Result<Option<EncodedSample>> {
        // 先看编码器手里有没有攒好的。**不要每次都先塞一帧**：那会让重排序窗口无界增长。
        if let Some(sample) = self.poll_encoder()? {
            return Ok(Some(sample));
        }
        if self.encoder_drained {
            return Ok(None);
        }
        // 手里没有，就跑一帧喂给它。
        let Some(produced) = self.run_frame()? else {
            return Ok(None);
        };
        // **时间随帧走。**
        let picture = TimedPicture {
            image: produced.outputs.first().cloned().unwrap_or_default(),
            presentation_time: produced.presentation_time,
            duration: produced.duration,
        };
        let encoder = self
            .encoder
            .as_mut()
            .ok_or_else(|| Error::new(domain::KIT, ErrorCode::NotReady, "还没有开编码器"))?;
        let mut encoding = TimelineScope::new("encoder.submit", picture.presentation_time, 0);
        let submitted = encoder.submit(picture);
        encoding.finish();
        if submitted? == SubmitOutcome::WouldBlock {
            // 编码器满了。这一帧**没有被接收**，但它已经跑过了，丢掉就是白跑。
            Timeline::event(
                "encoder.backpressure",
                produced.presentation_time,
                0,
                0,
                'I',
            );
            self.pending_picture = Some(produced);
            return Ok(None);
        }
        self.poll_encoder()
    }

    /// 跑一帧并提交给协调器。两个取口共用它。
    fn run_frame(&mut self) -> Result<Option<FrameResult>> {
        // 上一次跑完但编码器当时满了的那一帧优先。
        if let Some(held) = self.pending_picture.take() {
            return Ok(Some(held));
        }
        if self.ready.is_empty() {
            if let Some(pipeline) = &self.pipeline {
                if let Some(next) = pipeline.shared.take()? {
                    self.coordinator.accept(&next.frames)?;
                    self.ready_preparation = next.execution;
                    self.ready.push_back(next.frames);
                }
            }
        }
        let Some(frames) = self.ready.pop_front() else {
            return Ok(None);
        };

        // **真的按计划执行。**
        let mut execution_scope =
            TimelineScope::new("frame.execute", frames.first_presentation_time(), 0);
        let outputs = match self.ready_preparation.take() {
            Some(prepared) => self.executor.resume(&frames, prepared),
            None => self.executor.run(&frames),
        };
        execution_scope.finish();
        let outputs = match outputs {
            Ok(outputs) => outputs,
            Err(error) => {
                if let Some(pipeline) = &mut self.pipeline {
                    pipeline.stop();
                }
                let _ = self.coordinator.fail(frames.id(), error.clone());
                return Err(error);
            }
        };

        // 提交阶段本身不做可失败的设备操作：任务在此之前已经完成。
        self.coordinator.commit(frames.id())?;

        // **时间取自配好对的观测。** 用第一路是对的，因为配对正是按时间做的。
        let first = frames.observations().first();
        Ok(Some(FrameResult {
            frame: *frames.id(),
            output: outputs.first().cloned().unwrap_or_default(),
            outputs,
            presentation_time: first.map(|o| o.presentation_time).unwrap_or_default(),
            duration: first.map(|o| o.duration).unwrap_or_default(),
        }))
    }

    /// 流水线模式下的排空：边消费边等工作线程排空，否则两帧的队列满时会死锁。
    fn finish_pipeline(&mut self, emit: &mut dyn FnMut(SessionOutput) -> Status) -> Status {
        let Some(shared) = self.pipeline.as_ref().map(|p| Arc::clone(&p.shared)) else {
            return Ok(());
        };
        shared.close();
        let mut idle_rounds = 0usize;
        loop {
            let committed_before = self.coordinator.committed_count();
            let output = if self.encodes {
                self.receive_sample_from_encoder()?
                    .map(SessionOutput::Sample)
            } else {
                self.run_frame()?.map(SessionOutput::Frame)
            };
            if let Some(output) = output {
                emit(output)?;
                idle_rounds = 0;
            } else if self.coordinator.committed_count() != committed_before {
                idle_rounds = 0;
            } else if self.pending_picture.is_some() {
                idle_rounds += 1;
                if idle_rounds > MAX_RETRIES {
                    return Err(Error::new(
                        domain::KIT,
                        ErrorCode::WouldBlock,
                        "编码器持续拒收，流水线无法排空",
                    ));
                }
                std::thread::sleep(Duration::from_millis(1));
            }
            let state = lock(&shared.state);
            if let Some(failure) = &state.failure {
                return Err(failure.clone());
            }
            if state.done && state.frames.is_empty() && self.pending_picture.is_none() {
                break;
            }
        }
        if let Some(pipeline) = &mut self.pipeline {
            pipeline.join();
        }
        Ok(())
    }

    /// 输入结束：停止预取，排空在途，然后进入 completed。
    ///
    /// # Errors
    ///
    /// 解码器排空、配对 EOS、编码器排空、设备排空或状态转换失败时透传。
    pub fn finish(&mut self) -> Status {
        let mut samples = std::mem::take(&mut self.finished_samples);
        let mut frames = std::mem::take(&mut self.finished_frames);
        let result = self.finish_to(&mut |output| {
            match output {
                SessionOutput::Frame(frame) => frames.push_back(frame),
                SessionOutput::Sample(sample) => samples.push_back(sample),
            }
            Ok(())
        });
        self.finished_samples = samples;
        self.finished_frames = frames;
        result
    }

    /// Close input and deliver each remaining output to the sink as soon as it is ready.
    /// The callback runs on the calling thread in the same order as normal receives.
    ///
    /// # Errors
    ///
    /// Propagates the first pipeline or sink error and stops further delivery.
    pub fn finish_with_output(&mut self, mut emit: impl FnMut(SessionOutput) -> Status) -> Status {
        let result = self.finish_to(&mut emit);
        if let Err(error) = &result {
            if let Some(pipeline) = &mut self.pipeline {
                pipeline.stop();
            }
            if !self.coordinator.state().is_terminal() {
                let _ = self.coordinator.fail(&FrameId::default(), error.clone());
            }
        }
        result
    }

    fn finish_to(&mut self, emit: &mut dyn FnMut(SessionOutput) -> Status) -> Status {
        if self.pipeline.is_some() {
            self.finish_pipeline(emit)?;
        } else {
            // **先把解码器排空。** 这一步必须在 `begin_drain()` 之前——之后再提交观测会被
            // 协调器如实拒绝。
            let mut side = lock(&self.decode);
            let mut sink = DirectSink {
                coordinator: &mut self.coordinator,
                ready: &mut self.ready,
            };
            side.drain_all(&mut sink)?;
            // 输入结束后先确认各路都排空且没有缺眼，再进入排空。
            if let Err(error) = side.joiner.end_of_stream() {
                let _ = self.coordinator.fail(&FrameId::default(), error.clone());
                return Err(error);
            }
        }
        self.coordinator.begin_drain()?;
        // 两个取口各走自己的那条：以编码结束的计划要把编码器也排空。
        if self.encodes {
            if self.encoder.is_some() {
                // **手里还有帧就不能收工**，但也不能无限等：余量与剩余帧数成比例。
                let mut budget = self.ready.len() + 16;
                while !self.ready.is_empty() || self.pending_picture.is_some() {
                    if let Some(sample) = self.receive_sample_from_encoder()? {
                        emit(SessionOutput::Sample(sample))?;
                        continue;
                    }
                    if budget == 0 {
                        return Err(Error::new(
                            domain::KIT,
                            ErrorCode::NotReady,
                            "编码器始终不接收剩下的帧，排空无法完成",
                        ));
                    }
                    budget -= 1;
                }
                if let Some(encoder) = self.encoder.as_mut() {
                    encoder.drain()?;
                }
                self.encoder_drained = true;
                // Deliver the encoder's remaining reorder window in provider order.
                while let Some(sample) = self.receive_sample_from_encoder()? {
                    emit(SessionOutput::Sample(sample))?;
                }
            }
        } else {
            while !self.ready.is_empty() || self.pending_picture.is_some() {
                let Some(frame) = self.run_frame()? else {
                    break;
                };
                emit(SessionOutput::Frame(frame))?;
            }
        }
        self.services.drain_all()?;
        self.coordinator.finish_drain()
    }

    /// 取消：先禁止新提交，再等已提交的设备工作终止。
    ///
    /// # Errors
    ///
    /// 终态会话或设备排空失败时返回错误。
    pub fn cancel(&mut self) -> Status {
        self.coordinator.cancel()?;
        if let Some(pipeline) = &mut self.pipeline {
            pipeline.stop();
        }
        self.services.cancel_all();
        self.services.drain_all()?;
        self.ready.clear();
        self.ready_preparation = None;
        self.coordinator.finish_cancel()
    }

    /// 会话状态。
    #[must_use]
    pub fn state(&self) -> SessionState {
        self.coordinator.state()
    }

    /// 已接收的帧数。
    #[must_use]
    pub fn accepted_count(&self) -> u64 {
        self.coordinator.accepted_count()
    }

    /// 已提交的帧数。
    #[must_use]
    pub fn committed_count(&self) -> u64 {
        self.coordinator.committed_count()
    }

    /// 已冻结的计划。
    #[must_use]
    pub fn plan(&self) -> &ExecutionPlan {
        &self.plan
    }

    /// 失败原因。
    #[must_use]
    pub fn failure(&self) -> Option<&Error> {
        self.coordinator.failure()
    }

    /// 执行器实际派发的 stage 累计次数。
    #[must_use]
    pub fn executor_dispatch_count(&self) -> usize {
        self.executor.dispatch_count()
    }

    /// 执行器按需跳过的 stage 累计次数。
    #[must_use]
    pub fn executor_bypassed_count(&self) -> usize {
        self.executor.bypassed_count()
    }

    /// 当输入提交受背压且暂无可取输出时，阻塞等待解码/编码/预取流水线状态推进或超时，
    /// 避免搬运主循环空转自旋或固定 1ms 轮询睡眠。
    pub fn wait_for_progress(&self, timeout: Duration) {
        if self.pending_picture.is_some() {
            if let Some(encoder) = &self.encoder {
                encoder.wait_for_progress(timeout);
            } else {
                std::thread::yield_now();
            }
            return;
        }
        if let Some(pipeline) = &self.pipeline {
            pipeline.shared.wait_for_progress(timeout);
        } else {
            std::thread::yield_now();
        }
    }

    /// 这个会话自己的那一份注册表。
    ///
    /// **给宿主用来把配方内部的每会话对象接起来**：每会话一个的 provider 实例是
    /// `instantiate_for_session()` 之后才存在的，宿主从**这一份**里按名字取实例。只读：
    /// 计划已经冻结了，之后加的候选没有任何 stage 会用到它。
    #[must_use]
    pub fn providers(&self) -> &ProviderRegistry {
        &self.registry
    }
}

// ---------------------------------------------------------------------------
// PreparedComposition 与 Context
// ---------------------------------------------------------------------------

/// 已解析并冻结的计划。它已经完成能力协商与预算预留，因此创建会话不会再失败于
/// "缺能力"。
#[derive(Debug)]
pub struct PreparedComposition<'a> {
    asset: Asset,
    composition: Composition,
    plan: Arc<ExecutionPlan>,
    services: DeviceServicesSet,
    registry: &'a ProviderRegistry,
}

impl<'a> PreparedComposition<'a> {
    /// 以已冻结的计划构造。
    #[must_use]
    pub fn new(
        asset: Asset,
        composition: Composition,
        plan: ExecutionPlan,
        services: DeviceServicesSet,
        registry: &'a ProviderRegistry,
    ) -> Self {
        Self {
            asset,
            composition,
            plan: Arc::new(plan),
            services,
            registry,
        }
    }

    /// 已冻结的计划。
    #[must_use]
    pub fn plan(&self) -> &ExecutionPlan {
        &self.plan
    }

    /// 成像意图。
    #[must_use]
    pub fn composition(&self) -> &Composition {
        &self.composition
    }

    /// 创建一个会话。每个会话一份注册表：其中带跨帧状态的 provider 是这个会话独有的
    /// 实例。默认 epoch 为 1。
    ///
    /// # Errors
    ///
    /// 设备已丢失返回 [`ErrorCode::DeviceLost`]；每会话实例化失败时透传。
    pub fn make_frame_session(&self, epoch: Epoch) -> Result<Box<PanoramaSession>> {
        if self.services.any_device_lost() {
            return Err(Error::new(
                domain::KIT,
                ErrorCode::DeviceLost,
                "设备已丢失，不能创建会话",
            ));
        }
        let cameras = self
            .asset
            .rig()
            .cameras()
            .iter()
            .map(|camera| camera.id)
            .collect();
        // 这一步可能失败，所以它在这里而不是在会话构造函数里。
        let registry = self.registry.instantiate_for_session()?;
        // 工厂成功即就绪。
        Ok(Box::new(PanoramaSession::new(
            self.asset.capture().clip,
            epoch,
            cameras,
            self.services.clone(),
            Arc::clone(&self.plan),
            registry,
        )))
    }
}

/// 明确创建的设备资源域，不是进程全局单例。
#[derive(Debug)]
pub struct Context<'a> {
    compiler: PlanCompiler<'a>,
    services: DeviceServicesSet,
    // 执行期要按**名字**取用 provider，所以注册表必须活到会话结束。
    registry: &'a ProviderRegistry,
}

impl<'a> Context<'a> {
    /// 每台设备一份资源服务。GPU 的 stage 要从它自己域里的分配器取输出面。
    #[must_use]
    pub fn new(
        catalog: &'a DeviceCatalog,
        registry: &'a ProviderRegistry,
        interop: &'a dyn ResourceInterop,
        services: DeviceServicesSet,
    ) -> Self {
        Self {
            compiler: PlanCompiler::new(catalog, CapabilityGraph::new(catalog, registry), interop),
            services,
            registry,
        }
    }

    /// 单设备的简写。计划里的每个 stage 都必须落在这台设备上。
    #[must_use]
    pub fn with_device(
        catalog: &'a DeviceCatalog,
        registry: &'a ProviderRegistry,
        interop: &'a dyn ResourceInterop,
        device: BackendDeviceId,
        services: Arc<dyn DeviceResourceServices>,
    ) -> Self {
        Self::new(
            catalog,
            registry,
            interop,
            DeviceServicesSet::single(device, services, None),
        )
    }

    /// 六步计划编译在这里发生。失败时给出可解释的诊断。
    ///
    /// # Errors
    ///
    /// Asset 或 Composition 不合法返回 [`ErrorCode::InvalidArgument`]；计划编译失败时
    /// 透传，诊断见 [`Context::last_failure`]。
    pub fn prepare(
        &mut self,
        asset: &Asset,
        composition: &Composition,
        graph: &StageGraph,
    ) -> Result<PreparedComposition<'a>> {
        if !asset.valid() {
            return Err(Error::new(
                domain::KIT,
                ErrorCode::InvalidArgument,
                "Asset 缺少采集描述或相机装配",
            ));
        }
        composition.validate()?;
        let plan = self.compiler.compile(graph, &composition.execution)?;
        Ok(PreparedComposition::new(
            asset.clone(),
            composition.clone(),
            plan,
            self.services.clone(),
            self.registry,
        ))
    }

    /// 上一次编译失败的完整诊断。
    #[must_use]
    pub fn last_failure(&self) -> &PlanFailure {
        self.compiler.last_failure()
    }
}

#[cfg(test)]
mod drain_tests {
    use super::*;
    use std::sync::atomic::{AtomicU8, Ordering};

    struct TailEncoder {
        produced: Arc<AtomicU8>,
        drained: bool,
    }

    impl VideoEncoding for TailEncoder {
        fn submit(&mut self, _: TimedPicture) -> Result<SubmitOutcome> {
            Ok(SubmitOutcome::Accepted)
        }

        fn receive(&mut self, output: &mut EncodedSample) -> Result<ReceiveOutcome> {
            let produced = self.produced.load(Ordering::Relaxed);
            if produced == 3 {
                return Ok(ReceiveOutcome::EndOfStream);
            }
            if produced == 1 && !self.drained {
                return Ok(ReceiveOutcome::NotReady);
            }
            output.data = vec![produced + 1];
            self.produced.store(produced + 1, Ordering::Relaxed);
            Ok(ReceiveOutcome::Produced)
        }

        fn drain(&mut self) -> Status {
            self.drained = true;
            Ok(())
        }

        fn accepted_input_format(&self) -> Result<ImageDescriptor> {
            Ok(ImageDescriptor::default())
        }
    }

    fn tail_session() -> (PanoramaSession, Arc<AtomicU8>) {
        let mut session = PanoramaSession::new(
            ClipId::new(1),
            Epoch::new(1),
            vec![CameraId::new(1)],
            DeviceServicesSet::new(),
            Arc::new(ExecutionPlan::default()),
            ProviderRegistry::new(),
        );
        let produced = Arc::new(AtomicU8::new(0));
        session.encodes = true;
        session.encoder = Some(Box::new(TailEncoder {
            produced: Arc::clone(&produced),
            drained: false,
        }));
        // Simulate the decoder worker having just reached EOF with its output queue empty.
        session.pipeline = Some(DecodePipeline {
            shared: Arc::new(PipelineShared {
                state: Mutex::new(PipelineState {
                    done: true,
                    ..PipelineState::default()
                }),
                changed: Condvar::new(),
                packet_limit: 1,
                decoded_limit: 1,
                frame_limit: 1,
            }),
            worker: None,
            prefetch_worker: None,
            cameras: vec![CameraId::new(1)],
        });
        (session, produced)
    }

    #[test]
    fn backpressure_retains_packet_bytes_until_queue_admission() -> Status {
        let (mut session, _) = tail_session();
        let camera = CameraId::new(1);
        let mut packet = EncodedSample {
            data: vec![17, 19],
            ..Default::default()
        };
        session.try_submit_sample(camera, &mut packet)?;
        assert!(packet.data.is_empty());

        packet.data = vec![23, 29];
        let allocation = packet.data.as_ptr();
        assert_eq!(
            session
                .try_submit_sample(camera, &mut packet)
                .unwrap_err()
                .code(),
            ErrorCode::WouldBlock
        );
        assert_eq!(packet.data, [23, 29]);
        let shared = Arc::clone(&session.pipeline.as_ref().unwrap().shared);
        {
            let mut state = lock(&shared.state);
            state.packets.pop_front();
            state.bytes = 0;
        }
        session.try_submit_sample(camera, &mut packet)?;
        let state = lock(&shared.state);
        let PacketPayload::Encoded(admitted) = &state.packets[0].payload else {
            unreachable!()
        };
        assert_eq!(admitted.data.as_ptr(), allocation);
        assert_eq!(state.bytes, 2);
        Ok(())
    }

    #[test]
    fn finish_delivers_before_polling_the_next_tail_sample() -> Status {
        let (mut session, produced) = tail_session();
        let mut received = Vec::new();
        session.finish_with_output(|output| {
            let SessionOutput::Sample(sample) = output else {
                unreachable!()
            };
            assert_eq!(sample.data, [produced.load(Ordering::Relaxed)]);
            received.extend(sample.data);
            Ok(())
        })?;
        assert_eq!(received, [1, 2, 3]);
        assert_eq!(session.state(), SessionState::Completed);
        assert!(session.try_receive_sample()?.is_none());
        Ok(())
    }

    #[test]
    fn sink_failure_stops_tail_delivery_and_legacy_finish_preserves_order() -> Status {
        let (mut session, produced) = tail_session();
        let error = Error::new(domain::KIT, ErrorCode::IoError, "mux write failed");
        let mut calls = 0;
        let result = session.finish_with_output(|_| {
            calls += 1;
            if calls == 2 {
                Err(error.clone())
            } else {
                Ok(())
            }
        });
        assert_eq!(result.as_ref().err().map(Error::code), Some(error.code()));
        assert_eq!(produced.load(Ordering::Relaxed), 2);
        assert_eq!(session.state(), SessionState::Failing);

        let (mut legacy, _) = tail_session();
        legacy.finish()?;
        let mut received = Vec::new();
        while let Some(sample) = legacy.try_receive_sample()? {
            received.extend(sample.data);
        }
        assert_eq!(received, [1, 2, 3]);
        Ok(())
    }
}
