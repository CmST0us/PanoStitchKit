// SPDX-License-Identifier: LicenseRef-Proprietary

//! 片段流水线搬运：将 OSV 容器解复用出的码流送入全景会话处理，并将产出的样本封包写入 MP4。
//!
//! 处理以下核心机制：
//! 1. **背压与重试**：会话或编码队列满载（`WouldBlock`）时触发暂避重试，避免过早报错中断；
//! 2. **音频前缀直写**：音频包原样写入封装器，不积压在内存中导致溢出；
//! 3. **会话排空（Drain）**：输入结束后边排空边写出剩余视频帧，最后使封装器收尾；
//! 4. **双路映射**：根据调用方配置确定 master/slave 相机 ID。

mod packets;
use packets::ClipReader;
use std::collections::VecDeque;
use std::sync::{Arc, Mutex, PoisonError};

use pano_container_hevc::Sample;
use pano_container_mp4::HevcMuxer;
use pano_container_osv::{Camera, CameraVideoPacket, DemuxedPacket, Demuxer};
use pano_contracts::{ColorSpec, EncodedSample, RequiredEyes};
use pano_core::profile::{Timeline, TimelineScope};
use pano_core::{CameraId, Error, ErrorCode, MediaTime, Result, Status, domain};
use pano_kit::session::{FrameResult, PanoramaSession, SessionOutput};

/// 单相机 GOP 缓冲上限（防止极端长 GOP 导致内存无界增长）。
const MAX_GOP_BUFFER: usize = 256;

/// GOP 级单目解码跳过计划。
#[derive(Clone, Debug)]
pub struct GopEyePlan {
    /// 配方逻辑主目对应的 `CameraId`。
    pub logical_master: CameraId,
    /// 配方逻辑副目对应的 `CameraId`。
    pub logical_slave: CameraId,
    /// 逐帧可见镜头需求表（下标即展示顺序帧号）。
    pub frames: Arc<[RequiredEyes]>,
}

/// 片段搬运执行选项。
#[derive(Clone, Default)]
pub struct ClipTransportOptions {
    /// 目标 MP4 输出路径。
    pub output_path: String,
    /// 是否覆盖已存在的目标文件。
    pub overwrite_existing: bool,
    /// 视频输出宽（像素）。
    pub width: u32,
    /// 视频输出高（像素）。
    pub height: u32,
    /// 输出色彩学标准（None 时沿用输入）。
    pub color: Option<ColorSpec>,
    /// Master 相机 ID（默认为 1）。
    pub master_camera: CameraId,
    /// Slave 相机 ID（默认为 2）。
    pub slave_camera: CameraId,
    /// 最大连续空转满载轮数（超过则放弃，0 表示不限）。
    pub max_stall_rounds: usize,
    /// 最多处理的帧对数量（0 表示处理完整片段）。
    pub max_frame_pairs: usize,
    /// 进度回调函数（参数为已输出样本数）。
    pub progress: Option<Arc<dyn Fn(usize) + Send + Sync>>,
    /// 可选的 GOP 级单目解码跳过计划。
    ///
    /// 当某只眼在整段闭合 GOP 内所有帧都不被需要时，直接向会话提交跳过占位帧而
    /// 不送入 `VideoToolbox` 解码器，保持严格 PTS 配对的同时消除 50% 硬件解码负载。
    pub gop_eye_plan: Option<GopEyePlan>,
}

/// 片段搬运执行统计报告。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ClipTransportReport {
    /// 输入的视频包总数。
    pub video_packets_in: usize,
    /// 通过 GOP 级单目跳过省去的视频包总数。
    pub skipped_video_packets: usize,
    /// 输入并写入的音频包总数。
    pub audio_packets_in: usize,
    /// 忽略丢弃的非音频不透明流包数（如元数据、调试轨）。
    pub dropped_opaque_packets: usize,
    /// 成功封装输出的视频样本总数。
    pub samples_out: usize,
    /// 触发背压等待的空转轮数。
    pub stalls: usize,
}

enum ReadyCameraItem {
    Encoded {
        camera: CameraId,
        sample: EncodedSample,
    },
    Skipped {
        camera: CameraId,
        presentation_time: MediaTime,
        duration: MediaTime,
    },
}

struct EyeGopBuffer {
    camera: CameraId,
    is_master: bool,
    base_frame_index: usize,
    gop_accum: Vec<CameraVideoPacket>,
    ready: VecDeque<ReadyCameraItem>,
    submitted: usize,
}

impl EyeGopBuffer {
    fn new(camera: CameraId, is_master: bool) -> Self {
        Self {
            camera,
            is_master,
            base_frame_index: 0,
            gop_accum: Vec::new(),
            ready: VecDeque::new(),
            submitted: 0,
        }
    }

    fn push_packet(
        &mut self,
        pkt: CameraVideoPacket,
        plan: &[RequiredEyes],
        skipped_counter: &mut usize,
    ) {
        if pkt.sample.keyframe && !self.gop_accum.is_empty() {
            self.decide_gop(plan, true, skipped_counter);
        }
        self.gop_accum.push(pkt);
        if self.gop_accum.len() >= MAX_GOP_BUFFER {
            // 超长未闭合 GOP 保守按正常解码刷出，不跳过。
            self.decide_gop(plan, false, skipped_counter);
        }
    }

    fn flush_eof(&mut self, plan: &[RequiredEyes], skipped_counter: &mut usize) {
        if !self.gop_accum.is_empty() {
            self.decide_gop(plan, true, skipped_counter);
        }
    }

    fn decide_gop(&mut self, plan: &[RequiredEyes], closed_gop: bool, skipped_counter: &mut usize) {
        let len = self.gop_accum.len();
        let start = self.base_frame_index;
        let end = start + len;
        let can_skip = closed_gop
            && end <= plan.len()
            && plan[start..end].iter().all(|req| {
                if self.is_master {
                    !req.needs_master()
                } else {
                    !req.needs_slave()
                }
            });
        self.base_frame_index = end;

        if can_skip {
            // 按显示时间戳排序发出占位帧，与解码器重排输出顺序严格一致。
            let mut times: Vec<(MediaTime, MediaTime)> = self
                .gop_accum
                .drain(..)
                .map(|pkt| (pkt.sample.presentation_time, pkt.sample.duration))
                .collect();
            times.sort_by(|a, b| {
                let lhs = i128::from(a.0.value()) * i128::from(b.0.timescale().max(1));
                let rhs = i128::from(b.0.value()) * i128::from(a.0.timescale().max(1));
                lhs.cmp(&rhs)
            });
            *skipped_counter = skipped_counter.saturating_add(times.len());
            for (presentation_time, duration) in times {
                self.ready.push_back(ReadyCameraItem::Skipped {
                    camera: self.camera,
                    presentation_time,
                    duration,
                });
            }
        } else {
            for pkt in self.gop_accum.drain(..) {
                self.ready.push_back(ReadyCameraItem::Encoded {
                    camera: self.camera,
                    sample: to_encoded_sample(pkt.sample),
                });
            }
        }
    }
}

struct GopTransportScheduler<'a> {
    plan: &'a [RequiredEyes],
    master: EyeGopBuffer,
    slave: EyeGopBuffer,
    eof: bool,
}

impl<'a> GopTransportScheduler<'a> {
    fn new(plan: &'a GopEyePlan, container_cam0: CameraId, container_cam1: CameraId) -> Self {
        Self {
            plan: &plan.frames,
            master: EyeGopBuffer::new(container_cam0, container_cam0 == plan.logical_master),
            slave: EyeGopBuffer::new(container_cam1, container_cam1 == plan.logical_master),
            eof: false,
        }
    }

    fn needs_more_input(&self) -> bool {
        !self.eof && (self.master.ready.is_empty() || self.slave.ready.is_empty())
    }

    fn ingest(&mut self, video: CameraVideoPacket, skipped_counter: &mut usize) {
        match video.camera {
            Camera::Camera00Master => self.master.push_packet(video, self.plan, skipped_counter),
            Camera::Camera01Slave => self.slave.push_packet(video, self.plan, skipped_counter),
        }
    }

    fn mark_eof(&mut self, skipped_counter: &mut usize) {
        self.eof = true;
        self.master.flush_eof(self.plan, skipped_counter);
        self.slave.flush_eof(self.plan, skipped_counter);
    }

    fn pop_balanced(&mut self) -> Option<ReadyCameraItem> {
        let pick_master = match (self.master.ready.is_empty(), self.slave.ready.is_empty()) {
            (true, true) => return None,
            (false, true) => true,
            (true, false) => false,
            (false, false) => self.master.submitted <= self.slave.submitted,
        };
        if pick_master {
            self.master.submitted += 1;
            self.master.ready.pop_front()
        } else {
            self.slave.submitted += 1;
            self.slave.ready.pop_front()
        }
    }
}

fn to_encoded_sample(sample: Sample) -> EncodedSample {
    EncodedSample {
        data: sample.data,
        presentation_time: sample.presentation_time,
        decode_time: sample.decode_time,
        duration: sample.duration,
        keyframe: sample.keyframe,
        decoder_configuration: sample.decoder_configuration_record,
        dolby_vision_configuration: sample.dolby_vision_configuration,
    }
}

fn to_muxer_sample(sample: EncodedSample) -> Sample {
    Sample {
        data: sample.data,
        presentation_time: sample.presentation_time,
        decode_time: sample.decode_time,
        duration: sample.duration,
        keyframe: sample.keyframe,
        parameter_sets: None,
        decoder_configuration_record: sample.decoder_configuration,
        dolby_vision_configuration: sample.dolby_vision_configuration,
    }
}

fn is_would_block(err: &Error) -> bool {
    err.code() == ErrorCode::WouldBlock
}

/// 把容器原始 tick 换算成微秒，用于跨流比较先后（视频与音频时间基不同）。
fn timing_microseconds(timing: &pano_container_osv::PacketTiming) -> Option<f64> {
    let ticks = timing.presentation_ticks?;
    let numerator = f64::from(timing.time_base.numerator);
    let denominator = f64::from(timing.time_base.denominator);
    if denominator == 0.0 {
        return None;
    }
    Some(ticks as f64 * numerator / denominator * 1_000_000.0)
}

/// 搬运一条 OSV 片段穿过全景会话并封装进 MP4。
///
/// # Errors
///
/// 当会话不支持解码输入或编码输出、读写 I/O 错误或流水线卡死满载时返回错误。
pub fn transport_clip(
    demuxer: &mut Demuxer,
    session: &mut PanoramaSession,
    muxer: &mut HevcMuxer,
    audio_stream_indices: &[i32],
    options: &ClipTransportOptions,
) -> Result<ClipTransportReport> {
    let muxer = Mutex::new(muxer);
    let mut sink = ClipSink::Export(&muxer);
    let reader = ClipReader::new(demuxer, audio_stream_indices, options.max_frame_pairs);
    let drive = |session: &mut PanoramaSession| {
        packets::with_read_ahead(reader, |next| {
            transport(next, session, &mut sink, audio_stream_indices, options)
        })
    };
    let report = std::thread::scope(|scope| -> Result<ClipTransportReport> {
        let (result, consumer) = session.with_encoded_output_reader(|session, reader| {
            let consumer = reader
                .map(|mut reader| {
                    let muxer = &muxer;
                    std::thread::Builder::new()
                        .name("pano-mux-video".into())
                        .spawn_scoped(scope, move || {
                            let mut count = 0;
                            while let Some(sample) = reader.next_sample()? {
                                Timeline::event(
                                    "encoder.received",
                                    sample.presentation_time,
                                    0,
                                    0,
                                    'I',
                                );
                                write_video(muxer, sample)?;
                                count += 1;
                                if let Some(progress) = &options.progress {
                                    progress(count);
                                }
                            }
                            Ok::<_, Error>(count)
                        })
                })
                .transpose()
                .map_err(|error| {
                    Error::new(domain::RUNTIME, ErrorCode::InternalError, error.to_string())
                })?;
            Ok::<_, Error>((drive(session), consumer))
        })?;
        let count = match consumer {
            Some(worker) => worker.join().map_err(|_| {
                Error::new(
                    domain::RUNTIME,
                    ErrorCode::InternalError,
                    "Video mux worker stopped",
                )
            })??,
            None => 0,
        };
        result.map(|mut report| {
            report.samples_out += count;
            report
        })
    })?;
    muxer
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .finish()?;
    Ok(report)
}

/// Deliver the fully projected, stabilized frames in presentation order to a display sink.
///
/// # Errors
/// Propagates errors from the decoder, stitch graph, or display sink.
pub fn preview_clip(
    demuxer: &mut Demuxer,
    session: &mut PanoramaSession,
    options: &ClipTransportOptions,
    mut display: impl FnMut(FrameResult) -> Result<()>,
) -> Result<ClipTransportReport> {
    let mut reader = ClipReader::new(demuxer, &[], options.max_frame_pairs);
    transport(
        &mut || reader.next(),
        session,
        &mut ClipSink::Preview(&mut display),
        &[],
        options,
    )
}

enum ClipSink<'a> {
    Export(&'a Mutex<&'a mut HevcMuxer>),
    Preview(&'a mut dyn FnMut(FrameResult) -> Result<()>),
}

fn write_video(muxer: &Mutex<&mut HevcMuxer>, sample: EncodedSample) -> Status {
    let _write = TimelineScope::new("muxer.write_video", sample.presentation_time, 0);
    muxer
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .write_sample(&to_muxer_sample(sample))
}

impl ClipSink<'_> {
    fn deliver(
        &mut self,
        output: SessionOutput,
        report: &mut ClipTransportReport,
        progress: Option<&Arc<dyn Fn(usize) + Send + Sync>>,
    ) -> Status {
        match (self, output) {
            (Self::Export(muxer), SessionOutput::Sample(sample)) => {
                write_video(muxer, sample)?;
            }
            (Self::Preview(display), SessionOutput::Frame(frame)) => display(frame)?,
            _ => {
                return Err(Error::new(
                    domain::RUNTIME,
                    ErrorCode::InternalError,
                    "会话输出与目标不匹配",
                ));
            }
        }
        report.samples_out += 1;
        if let Some(cb) = progress {
            cb(report.samples_out);
        }
        Ok(())
    }
}

fn transport(
    next: &mut dyn FnMut() -> Result<Option<DemuxedPacket>>,
    session: &mut PanoramaSession,
    sink: &mut ClipSink<'_>,
    audio_stream_indices: &[i32],
    options: &ClipTransportOptions,
) -> Result<ClipTransportReport> {
    if !session.decodes_input() || session.encodes_output() != matches!(sink, ClipSink::Export(_)) {
        return Err(Error::new(
            domain::RUNTIME,
            ErrorCode::InvalidArgument,
            "解码会话的输出类型与目标不匹配",
        )
        .with("decodes_input", session.decodes_input().to_string())
        .with("encodes_output", session.encodes_output().to_string()));
    }

    let mut report = ClipTransportReport::default();
    let mut pending: Option<ReadyCameraItem> = None;
    let mut stall_rounds = 0;
    let prefetch = session.frame_preparation_enabled();
    let mut gop_scheduler = options
        .gop_eye_plan
        .as_ref()
        .map(|plan| GopTransportScheduler::new(plan, options.master_camera, options.slave_camera));

    loop {
        if pending.is_none() {
            if let Some(scheduler) = gop_scheduler.as_mut() {
                while scheduler.needs_more_input() {
                    let Some(packet) = next()? else {
                        scheduler.mark_eof(&mut report.skipped_video_packets);
                        break;
                    };
                    match packet {
                        DemuxedPacket::Camera(video) => {
                            report.video_packets_in += 1;
                            scheduler.ingest(video, &mut report.skipped_video_packets);
                        }
                        DemuxedPacket::Opaque(opaque) => {
                            let is_audio = audio_stream_indices.contains(&opaque.stream_index);
                            if let ClipSink::Export(muxer) = sink
                                && is_audio
                            {
                                muxer
                                    .lock()
                                    .unwrap_or_else(PoisonError::into_inner)
                                    .write_audio_packet(&opaque)?;
                                report.audio_packets_in += 1;
                            } else {
                                report.dropped_opaque_packets += 1;
                            }
                        }
                    }
                }
                pending = scheduler.pop_balanced();
                if pending.is_none() {
                    break;
                }
            } else {
                let packet_opt = next()?;
                let Some(packet) = packet_opt else {
                    break;
                };

                match packet {
                    DemuxedPacket::Camera(video) => {
                        let camera = match video.camera {
                            Camera::Camera00Master => options.master_camera,
                            Camera::Camera01Slave => options.slave_camera,
                        };
                        pending = Some(ReadyCameraItem::Encoded {
                            camera,
                            sample: to_encoded_sample(video.sample),
                        });
                        report.video_packets_in += 1;
                    }
                    DemuxedPacket::Opaque(opaque) => {
                        let is_audio = audio_stream_indices.contains(&opaque.stream_index);
                        if let ClipSink::Export(muxer) = sink
                            && is_audio
                        {
                            muxer
                                .lock()
                                .unwrap_or_else(PoisonError::into_inner)
                                .write_audio_packet(&opaque)?;
                            report.audio_packets_in += 1;
                        } else {
                            report.dropped_opaque_packets += 1;
                        }
                        continue;
                    }
                }
            }
        }

        let item = pending.as_mut().ok_or_else(|| {
            Error::new(domain::RUNTIME, ErrorCode::InternalError, "丢失视频包状态")
        })?;
        let (camera_id, submit_res) = match item {
            ReadyCameraItem::Encoded { camera, sample } => {
                (*camera, session.try_submit_sample(*camera, sample))
            }
            ReadyCameraItem::Skipped {
                camera,
                presentation_time,
                duration,
            } => (
                *camera,
                session.submit_skipped_sample(*camera, *presentation_time, *duration),
            ),
        };

        let mut submitted_ok = false;
        match submit_res {
            Ok(()) => {
                pending = None;
                submitted_ok = true;
            }
            Err(e) if is_would_block(&e) => {
                // 背压满载，保留 pending 并尝试排干输出
            }
            Err(e) => {
                return Err(e.with("camera", camera_id.value().to_string()));
            }
        }

        // Feed the bounded decode queue before rendering. On backpressure render one
        // picture, then refill, so both compressed eyes are available to the worker.
        if submitted_ok && prefetch {
            stall_rounds = 0;
            continue;
        }
        let committed_before = session.committed_count();
        let moved = drain_session_samples(
            session,
            sink,
            &mut report,
            options.progress.as_ref(),
            if prefetch { 1 } else { usize::MAX },
        )?;
        if submitted_ok || moved != 0 || session.committed_count() != committed_before {
            stall_rounds = 0;
        } else {
            session.wait_for_progress(std::time::Duration::from_millis(5));
            stall_rounds += 1;
            report.stalls += 1;
            if options.max_stall_rounds != 0 && stall_rounds > options.max_stall_rounds {
                return Err(Error::new(
                    domain::RUNTIME,
                    ErrorCode::WouldBlock,
                    "搬运卡住了：既提交不进去也取不出样本",
                )
                .with("rounds", stall_rounds.to_string())
                .with("video_packets_in", report.video_packets_in.to_string())
                .with("samples_out", report.samples_out.to_string()));
            }
        }
    }

    session.finish_with_output(|output| {
        sink.deliver(output, &mut report, options.progress.as_ref())
    })?;

    Ok(report)
}

/// 排出已处理完成的样本并写入混合器。
///
/// # Errors
///
/// 当接收样本或写入混合器失败时返回错误。
fn drain_session_samples(
    session: &mut PanoramaSession,
    sink: &mut ClipSink<'_>,
    report: &mut ClipTransportReport,
    progress: Option<&Arc<dyn Fn(usize) + Send + Sync>>,
    limit: usize,
) -> Result<usize> {
    let mut moved = 0;
    while moved < limit {
        let output = match sink {
            ClipSink::Export(_) => session.try_receive_sample()?.map(SessionOutput::Sample),
            ClipSink::Preview(_) => session.try_receive()?.map(SessionOutput::Frame),
        };
        let Some(output) = output else { break };
        sink.deliver(output, report, progress)?;
        moved += 1;
    }
    Ok(moved)
}

#[cfg(test)]
mod tests {
    use super::*;
    use pano_container_osv::PacketTiming;
    use pano_core::ClockId;

    fn make_pkt(camera: Camera, pts: i64, keyframe: bool) -> CameraVideoPacket {
        let pts_time = MediaTime::new(pts, 30, ClockId::new(1)).unwrap_or_default();
        let dur_time = MediaTime::new(1, 30, ClockId::new(1)).unwrap_or_default();
        CameraVideoPacket {
            stream_index: 0,
            camera,
            sample: Sample {
                data: vec![0xAA; 16],
                presentation_time: pts_time,
                decode_time: pts_time,
                duration: dur_time,
                keyframe,
                parameter_sets: None,
                decoder_configuration_record: None,
                dolby_vision_configuration: None,
            },
            original_timing: PacketTiming::default(),
            side_data: Vec::new(),
        }
    }

    #[test]
    fn gop_scheduler_skips_closed_unused_eye_gop_and_preserves_mixed_gop() {
        let master_id = CameraId::new(1);
        let slave_id = CameraId::new(2);
        // 2 个 GOP，每个 GOP 3 帧：
        // - GOP 0 (帧 0..3): 全部仅需主目 -> 副目整段跳过；
        // - GOP 1 (帧 3..6): 第 4 帧需双目 -> 副目整段必须保留解码。
        let frames = Arc::from([
            RequiredEyes::MasterOnly,
            RequiredEyes::MasterOnly,
            RequiredEyes::MasterOnly,
            RequiredEyes::MasterOnly,
            RequiredEyes::Both,
            RequiredEyes::MasterOnly,
        ]);
        let plan = GopEyePlan {
            logical_master: master_id,
            logical_slave: slave_id,
            frames,
        };
        // 测试互换角色场景（模拟 oq101 的 swap_eyes = true）：
        // Camera00Master -> slave_id，Camera01Slave -> master_id。
        let mut scheduler = GopTransportScheduler::new(&plan, slave_id, master_id);
        let mut skipped = 0;

        for f in 0..6_i64 {
            let kf = f % 3 == 0;
            scheduler.ingest(make_pkt(Camera::Camera00Master, f, kf), &mut skipped);
            scheduler.ingest(make_pkt(Camera::Camera01Slave, f, kf), &mut skipped);
        }
        scheduler.mark_eof(&mut skipped);

        assert_eq!(skipped, 3, "仅 GOP 0 的 3 帧副目应被跳过");

        let mut master_encoded = 0;
        let mut slave_encoded = 0;
        let mut slave_skipped = 0;
        let mut unexpected = 0;
        while let Some(item) = scheduler.pop_balanced() {
            match item {
                ReadyCameraItem::Encoded { camera, .. } if camera == master_id => {
                    master_encoded += 1;
                }
                ReadyCameraItem::Encoded { camera, .. } if camera == slave_id => {
                    slave_encoded += 1;
                }
                ReadyCameraItem::Skipped { camera, .. } if camera == slave_id => {
                    slave_skipped += 1;
                }
                ReadyCameraItem::Skipped { .. } | ReadyCameraItem::Encoded { .. } => {
                    unexpected += 1;
                }
            }
        }
        assert_eq!(unexpected, 0, "不应出现意外相机状态");
        assert_eq!(master_encoded, 6);
        assert_eq!(slave_skipped, 3);
        assert_eq!(slave_encoded, 3);
    }
}
