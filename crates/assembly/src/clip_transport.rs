// SPDX-License-Identifier: LicenseRef-Proprietary

//! 片段流水线搬运：将 OSV 容器解复用出的码流送入全景会话处理，并将产出的样本封包写入 MP4。
//!
//! 处理以下核心机制：
//! 1. **背压与重试**：会话或编码队列满载（`WouldBlock`）时触发暂避重试，避免过早报错中断；
//! 2. **音频前缀直写**：音频包原样写入封装器，不积压在内存中导致溢出；
//! 3. **会话排空（Drain）**：输入结束（EOF）后，先令会话 `finish()`，排干内部在途处理的剩余视频帧，再使封装器收尾；
//! 4. **双路映射**：根据调用方配置确定 master/slave 相机 ID。

use std::sync::Arc;

use pano_container_hevc::Sample;
use pano_container_mp4::HevcMuxer;
use pano_container_osv::{Camera, CameraVideoPacket, DemuxedPacket, Demuxer};
use pano_contracts::{ColorSpec, EncodedSample};
use pano_core::{CameraId, Error, ErrorCode, Result, domain};
use pano_kit::session::PanoramaSession;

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
}

/// 片段搬运执行统计报告。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ClipTransportReport {
    /// 输入的视频包总数。
    pub video_packets_in: usize,
    /// 输入并写入的音频包总数。
    pub audio_packets_in: usize,
    /// 忽略丢弃的非音频不透明流包数（如元数据、调试轨）。
    pub dropped_opaque_packets: usize,
    /// 成功封装输出的视频样本总数。
    pub samples_out: usize,
    /// 触发背压等待的空转轮数。
    pub stalls: usize,
}

fn to_encoded_sample(sample: &Sample) -> EncodedSample {
    EncodedSample {
        data: sample.data.clone(),
        presentation_time: sample.presentation_time,
        decode_time: sample.decode_time,
        duration: sample.duration,
        keyframe: sample.keyframe,
        decoder_configuration: sample.decoder_configuration_record.clone(),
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
    if !session.decodes_input() || !session.encodes_output() {
        return Err(Error::new(
            domain::RUNTIME,
            ErrorCode::InvalidArgument,
            "搬运需要一条从解码开始、到编码结束的会话",
        )
        .with("decodes_input", session.decodes_input().to_string())
        .with("encodes_output", session.encodes_output().to_string()));
    }

    let mut report = ClipTransportReport::default();
    let mut pending: Option<CameraVideoPacket> = None;
    let mut stall_rounds = 0;
    // 已搬运视频的最大显示时间（微秒）。截断导出（max_frame_pairs）时用来界定
    // 应当补喂的音频范围，避免声明了音轨却没有 packet 导致封装收尾失败。
    let mut video_bound_us: Option<f64> = None;

    while pending.is_some()
        || (options.max_frame_pairs == 0 || report.video_packets_in < options.max_frame_pairs * 2)
    {
        if pending.is_none() {
            let packet_opt = demuxer.read_packet()?;
            let Some(packet) = packet_opt else {
                break;
            };

            match packet {
                DemuxedPacket::Camera(video) => {
                    if let Some(us) = timing_microseconds(&video.original_timing) {
                        video_bound_us = Some(video_bound_us.map_or(us, |last| last.max(us)));
                    }
                    pending = Some(video);
                    report.video_packets_in += 1;
                }
                DemuxedPacket::Opaque(opaque) => {
                    let is_audio = audio_stream_indices.contains(&opaque.stream_index);
                    if is_audio {
                        muxer.write_audio_packet(&opaque)?;
                        report.audio_packets_in += 1;
                    } else {
                        report.dropped_opaque_packets += 1;
                    }
                    continue;
                }
            }
        }

        let camera_pkt = pending.as_ref().ok_or_else(|| {
            Error::new(domain::RUNTIME, ErrorCode::InternalError, "丢失视频包状态")
        })?;

        let camera_id = match camera_pkt.camera {
            Camera::Camera00Master => options.master_camera,
            Camera::Camera01Slave => options.slave_camera,
        };

        let encoded = to_encoded_sample(&camera_pkt.sample);
        let submit_res = session.submit_sample(camera_id, encoded);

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

        let moved = drain_session_samples(session, muxer, &mut report, options.progress.as_ref())?;
        if submitted_ok || moved != 0 {
            stall_rounds = 0;
        } else {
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

    // 截断导出时主循环会在读到音频包之前就停下（DJI OSV 的音频不与前几帧视频交错）。
    // 这里继续读到 EOF，只补喂显示时间落在已搬运视频范围内的音频包，保证声明的音轨
    // 都有 packet；完整导出时主循环已读到 EOF，此循环立即结束。
    if !audio_stream_indices.is_empty() {
        if let Some(bound_us) = video_bound_us {
            while let Some(packet) = demuxer.read_packet()? {
                if let DemuxedPacket::Opaque(opaque) = packet {
                    if !audio_stream_indices.contains(&opaque.stream_index) {
                        continue;
                    }
                    let within = timing_microseconds(&opaque.original_timing)
                        .is_some_and(|us| us <= bound_us);
                    if within {
                        muxer.write_audio_packet(&opaque)?;
                        report.audio_packets_in += 1;
                    }
                }
            }
        }
    }

    session.finish()?;
    loop {
        let moved = drain_session_samples(session, muxer, &mut report, options.progress.as_ref())?;
        if moved == 0 {
            break;
        }
    }
    muxer.finish()?;

    Ok(report)
}

/// 排出已处理完成的样本并写入混合器。
///
/// # Errors
///
/// 当接收样本或写入混合器失败时返回错误。
fn drain_session_samples(
    session: &mut PanoramaSession,
    muxer: &mut HevcMuxer,
    report: &mut ClipTransportReport,
    progress: Option<&Arc<dyn Fn(usize) + Send + Sync>>,
) -> Result<usize> {
    let mut moved = 0;
    loop {
        let sample_opt = session.try_receive_sample()?;
        let Some(sample) = sample_opt else {
            break;
        };
        muxer.write_sample(&to_muxer_sample(sample))?;
        moved += 1;
        report.samples_out += 1;
        if let Some(cb) = progress {
            cb(report.samples_out);
        }
    }
    Ok(moved)
}
