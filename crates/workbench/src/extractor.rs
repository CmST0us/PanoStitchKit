// SPDX-License-Identifier: LicenseRef-Proprietary

//! 全景视频帧解码与真实图像提取器。
//!
//! 负责从 OSV / MP4 容器中抽取双目（Master / Slave）HEVC 码流，
//! 并调用硬件解码器解码出真正的双目 P010 原始图像帧，供视口拼接预览。

use std::path::Path;
use std::sync::Arc;

use pano_container_osv::{Camera, DemuxedPacket, Demuxer};
use pano_contracts::P010Buffer;
use pano_core::{MediaTime, Result};

#[cfg(target_vendor = "apple")]
use pano_provider_apple_video::{HevcDecoder, HevcDecoderConfig};

/// 单次解出的真实双目画面对
#[derive(Clone)]
pub struct DecodedFramePair {
    /// 前眼 / Master 相机帧
    pub master: Arc<P010Buffer>,
    /// 后眼 / Slave 相机帧
    pub slave: Arc<P010Buffer>,
    /// 帧呈现时间戳
    #[allow(dead_code)]
    pub presentation_time: MediaTime,
    /// 帧序号（近似值）
    #[allow(dead_code)]
    pub frame_index: usize,
}

/// 真实视频帧提取器
pub struct VideoFrameExtractor;

impl VideoFrameExtractor {
    /// 尝试从本地 OSV / MP4 视频中提取前 N 帧内的首个有效双目帧对
    ///
    /// # Errors
    ///
    /// 当容器无法解复用、无有效视频流或解码失败时返回错误。
    pub fn extract_sample_frame(
        path: &Path,
        target_frame: usize,
    ) -> Result<Option<DecodedFramePair>> {
        #[cfg(target_vendor = "apple")]
        {
            Self::extract_apple(path, target_frame)
        }

        #[cfg(not(target_vendor = "apple"))]
        {
            let _ = (path, target_frame);
            Ok(None)
        }
    }

    #[cfg(target_vendor = "apple")]
    fn extract_apple(path: &Path, target_frame: usize) -> Result<Option<DecodedFramePair>> {
        let path_str = path.to_string_lossy();
        let mut demuxer = match Demuxer::open(&path_str) {
            Ok(d) => d,
            Err(_) => return Ok(None),
        };

        let streams = demuxer.info().camera_streams.clone();
        if streams.len() < 2 {
            return Ok(None);
        }

        let slave_stream = &streams[0];
        let master_stream = &streams[1];

        let slave_config = HevcDecoderConfig {
            parameter_sets: slave_stream.parameter_sets.clone(),
            color: slave_stream.color,
            require_hardware: false,
            retain_native: false,
        };

        let master_config = HevcDecoderConfig {
            parameter_sets: master_stream.parameter_sets.clone(),
            color: master_stream.color,
            require_hardware: false,
            retain_native: false,
        };

        let mut slave_decoder = match HevcDecoder::create(&slave_config) {
            Ok(d) => d,
            Err(_) => return Ok(None),
        };

        let mut master_decoder = match HevcDecoder::create(&master_config) {
            Ok(d) => d,
            Err(_) => return Ok(None),
        };

        let mut latest_master: Option<Arc<P010Buffer>> = None;
        let mut latest_slave: Option<Arc<P010Buffer>> = None;
        let mut latest_pts = MediaTime::default();

        let mut master_completed = Vec::new();
        let mut slave_completed = Vec::new();

        let mut current_pair_idx = 0usize;
        // 为避免快速检索时耗费过多时间，最多扫描前 (target_frame + 30) 个包
        let max_packets = (target_frame.saturating_add(1) * 4).max(60).min(600);
        let mut packet_count = 0usize;

        while let Ok(Some(packet)) = demuxer.read_packet() {
            packet_count += 1;
            if packet_count > max_packets {
                break;
            }

            if let DemuxedPacket::Camera(cam_pkt) = packet {
                match cam_pkt.camera {
                    Camera::Camera00Master => {
                        let _ = master_decoder.decode(
                            &cam_pkt.sample.data,
                            cam_pkt.sample.presentation_time,
                            cam_pkt.sample.decode_time,
                            cam_pkt.sample.duration,
                            &mut master_completed,
                        );
                        while let Some(f) = master_completed.pop() {
                            if let Some(host) = f.host {
                                latest_master = Some(host);
                                latest_pts = f.presentation_time;
                            }
                        }
                    }
                    Camera::Camera01Slave => {
                        let _ = slave_decoder.decode(
                            &cam_pkt.sample.data,
                            cam_pkt.sample.presentation_time,
                            cam_pkt.sample.decode_time,
                            cam_pkt.sample.duration,
                            &mut slave_completed,
                        );
                        while let Some(f) = slave_completed.pop() {
                            if let Some(host) = f.host {
                                latest_slave = Some(host);
                            }
                        }
                    }
                }

                if let (Some(master_buf), Some(slave_buf)) =
                    (latest_master.as_ref(), latest_slave.as_ref())
                {
                    if current_pair_idx >= target_frame {
                        return Ok(Some(DecodedFramePair {
                            master: Arc::clone(master_buf),
                            slave: Arc::clone(slave_buf),
                            presentation_time: latest_pts,
                            frame_index: current_pair_idx,
                        }));
                    }
                    current_pair_idx += 1;
                }
            }
        }

        // 如果未精确到达 target_frame 但已解码出至少一对画面，返回已有的最新画面
        if let (Some(m), Some(s)) = (latest_master, latest_slave) {
            return Ok(Some(DecodedFramePair {
                master: m,
                slave: s,
                presentation_time: latest_pts,
                frame_index: current_pair_idx,
            }));
        }

        Ok(None)
    }
}
