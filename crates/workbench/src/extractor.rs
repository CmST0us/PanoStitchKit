// SPDX-License-Identifier: LicenseRef-Proprietary

//! 全景视频帧解码与真实图像提取器。
//!
//! 负责从 OSV / MP4 容器中抽取双目（Master / Slave）HEVC 码流，
//! 并调用硬件解码器解码出真正的双目 P010 原始图像帧，供视口拼接预览。
//!
//! 双目配对**按 PTS 对齐**：硬件解码异步、两路延迟不同，若各取“最新已解码帧”会把
//! 相邻甚至更远的两眼错配成一对，运动画面在重叠区出现重影。这里用 [`DualEyeDecoder`]
//! 维护两路按 PTS 排序的队列，只有同一时刻的两眼都解出才计一帧并融合，与 DJI 同时戳
//! 双目融合一致。帧号按“帧对”而非“包”计数（每视频帧有 master+slave 两个包）。

use std::path::Path;
use std::sync::Arc;

use pano_container_osv::{DemuxedPacket, Demuxer};
use pano_contracts::{ColorSpec, P010Buffer};
use pano_core::{MediaTime, Result};

use std::collections::VecDeque;

use pano_container_osv::{Camera, CameraStreamInfo, CameraVideoPacket};
#[cfg(target_vendor = "apple")]
use pano_provider_apple_video::{DecodedFrame, HevcDecoder, HevcDecoderConfig, NativePixelBuffer};
#[cfg(not(target_vendor = "apple"))]
use pano_provider_nvidia::{CudaContext, DecodedFrame, HevcDecoder, HevcDecoderConfig};

/// 单次解出的真实双目画面对
#[derive(Clone)]
pub struct DecodedFramePair {
    /// 前眼 / Master 相机帧（Apple 零拷贝模式下可能为空，按需由 `materialize_p010_eyes` 物化）
    pub master: Arc<P010Buffer>,
    /// 后眼 / Slave 相机帧（Apple 零拷贝模式下可能为空，按需由 `materialize_p010_eyes` 物化）
    pub slave: Arc<P010Buffer>,
    /// Apple VideoToolbox 零拷贝原生 `CVPixelBuffer` 双目句柄（供 Metal 预览直接零拷贝导入）
    #[cfg(target_vendor = "apple")]
    pub(crate) native: Option<(NativePixelBuffer, NativePixelBuffer)>,
    /// 源码流色彩学描述（矩阵与量化范围）
    pub color: ColorSpec,
    /// 帧呈现时间戳
    #[allow(dead_code)]
    pub presentation_time: MediaTime,
    /// 帧序号（按 PTS 对齐的帧对计数，0 起）
    #[allow(dead_code)]
    pub frame_index: usize,
}

impl DecodedFramePair {
    /// 获取主机侧双目 P010 缓冲：若帧已驻留主机则零拷贝复用；若为 Apple 原生零拷贝帧，
    /// 则按需锁读 `CVPixelBuffer` 物化为 P010（供双鱼眼/单目去畸变/CPU 回退路径使用）。
    pub(crate) fn materialize_p010_eyes(&self) -> Option<(Arc<P010Buffer>, Arc<P010Buffer>)> {
        if self.master.width > 0 && self.slave.width > 0 && !self.master.luma.is_empty() {
            return Some((Arc::clone(&self.master), Arc::clone(&self.slave)));
        }
        #[cfg(target_vendor = "apple")]
        if let Some((native_m, native_s)) = &self.native {
            let m = native_pixel_buffer_to_p010(native_m)?;
            let s = native_pixel_buffer_to_p010(native_s)?;
            return Some((Arc::new(m), Arc::new(s)));
        }
        None
    }
}

#[cfg(target_vendor = "apple")]
fn native_pixel_buffer_to_p010(native: &NativePixelBuffer) -> Option<P010Buffer> {
    use pano_sys_apple as sys;
    let buf = native.as_ptr().cast::<sys::__CVBuffer>();
    if buf.is_null() {
        return None;
    }
    // SAFETY: `native` 持有有效的 `CVPixelBufferRef`；只读加锁并在函数退出前成对解锁。
    let lock_status = unsafe {
        sys::CVPixelBufferLockBaseAddress(buf, u64::from(sys::kCVPixelBufferLock_ReadOnly))
    };
    if lock_status != 0 {
        return None;
    }
    struct UnlockGuard(sys::CVPixelBufferRef);
    impl Drop for UnlockGuard {
        fn drop(&mut self) {
            // SAFETY: 与上方 `CVPixelBufferLockBaseAddress` 成对解锁。
            unsafe {
                sys::CVPixelBufferUnlockBaseAddress(
                    self.0,
                    u64::from(sys::kCVPixelBufferLock_ReadOnly),
                );
            }
        }
    }
    let _unlock = UnlockGuard(buf);

    let width = native.width();
    let height = native.height();
    let format = native.pixel_format();
    let is_p010 = format == sys::kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange
        || format == sys::kCVPixelFormatType_420YpCbCr10BiPlanarFullRange;
    let is_nv12 = format == sys::kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
        || format == sys::kCVPixelFormatType_420YpCbCr8BiPlanarFullRange;
    if width < 2 || height < 2 || (!is_p010 && !is_nv12) || native.plane_count() != 2 {
        return None;
    }

    // SAFETY: 缓冲已只读加锁且校验过有 2 个平面。
    let y_ptr = unsafe { sys::CVPixelBufferGetBaseAddressOfPlane(buf, 0) }.cast::<u8>();
    // SAFETY: 同上。
    let y_stride = unsafe { sys::CVPixelBufferGetBytesPerRowOfPlane(buf, 0) };
    // SAFETY: 同上。
    let uv_ptr = unsafe { sys::CVPixelBufferGetBaseAddressOfPlane(buf, 1) }.cast::<u8>();
    // SAFETY: 同上。
    let uv_stride = unsafe { sys::CVPixelBufferGetBytesPerRowOfPlane(buf, 1) };
    if y_ptr.is_null() || uv_ptr.is_null() {
        return None;
    }

    let mut luma = vec![0u16; width * height];
    let mut chroma = vec![0u16; width * (height / 2)];
    if is_p010 {
        if y_stride < width * 2 || uv_stride < width * 2 {
            return None;
        }
        for row in 0..height {
            let row_ptr = y_ptr.wrapping_add(row * y_stride);
            // SAFETY: 平面 0 已只读加锁且覆盖 `height * y_stride` 字节。
            let src = unsafe { core::slice::from_raw_parts(row_ptr, width * 2) };
            let dst = &mut luma[row * width..(row + 1) * width];
            for (out, bytes) in dst.iter_mut().zip(src.chunks_exact(2)) {
                *out = u16::from_ne_bytes([bytes[0], bytes[1]]);
            }
        }
        for row in 0..(height / 2) {
            let row_ptr = uv_ptr.wrapping_add(row * uv_stride);
            // SAFETY: 平面 1 已只读加锁且覆盖 `(height / 2) * uv_stride` 字节。
            let src = unsafe { core::slice::from_raw_parts(row_ptr, width * 2) };
            let dst = &mut chroma[row * width..(row + 1) * width];
            for (out, bytes) in dst.iter_mut().zip(src.chunks_exact(2)) {
                *out = u16::from_ne_bytes([bytes[0], bytes[1]]);
            }
        }
    } else {
        if y_stride < width || uv_stride < width {
            return None;
        }
        for row in 0..height {
            let row_ptr = y_ptr.wrapping_add(row * y_stride);
            // SAFETY: 平面 0 已只读加锁且覆盖 `height * y_stride` 字节。
            let src = unsafe { core::slice::from_raw_parts(row_ptr, width) };
            let dst = &mut luma[row * width..(row + 1) * width];
            for (out, &byte) in dst.iter_mut().zip(src.iter()) {
                *out = u16::from(byte) << 8;
            }
        }
        for row in 0..(height / 2) {
            let row_ptr = uv_ptr.wrapping_add(row * uv_stride);
            // SAFETY: 平面 1 已只读加锁且覆盖 `(height / 2) * uv_stride` 字节。
            let src = unsafe { core::slice::from_raw_parts(row_ptr, width) };
            let dst = &mut chroma[row * width..(row + 1) * width];
            for (out, &byte) in dst.iter_mut().zip(src.iter()) {
                *out = u16::from(byte) << 8;
            }
        }
    }

    Some(P010Buffer {
        width: width as u32,
        height: height as u32,
        luma,
        chroma,
    })
}

/// 把 PTS 归一化成微秒整数键：两路同步帧同一时刻，键相等即配对；
/// 跨 timescale 也能比较（不依赖两路 time_base 恰好相同）。
fn pts_key_us(pts: MediaTime) -> i64 {
    (pts.approximate_seconds() * 1_000_000.0).round() as i64
}

/// 一帧已解码画面及其 PTS。
struct StampedFrame {
    key_us: i64,
    pts: MediaTime,
    buffer: Option<Arc<P010Buffer>>,
    #[cfg(target_vendor = "apple")]
    native: Option<NativePixelBuffer>,
}

/// 双目 PTS 对齐解码器：两路各自按 PTS 排序缓存，只有同一时刻的两眼都解出才产出一帧对。
///
/// 复用既有 `HevcDecoder` 解码阶段，不新增任何产品管线；只修正“如何配对/计数”。
pub struct DualEyeDecoder {
    master: HevcDecoder,
    slave: HevcDecoder,
    color: ColorSpec,
    swap_eyes: bool,
    master_frames: VecDeque<StampedFrame>,
    slave_frames: VecDeque<StampedFrame>,
    master_done: Vec<DecodedFrame>,
    slave_done: Vec<DecodedFrame>,
    pair_count: usize,
}

impl DualEyeDecoder {
    /// 由两路流信息建解码器；任一创建失败返回 `None`。
    pub fn new(master_stream: &CameraStreamInfo, slave_stream: &CameraStreamInfo) -> Option<Self> {
        Self::new_with_swap(master_stream, slave_stream, false)
    }

    /// 由两路流信息建解码器；`swap_eyes = true` 时交换 Master/Slave 逻辑角色（适配 `oq102`）。
    pub fn new_with_swap(
        master_stream: &CameraStreamInfo,
        slave_stream: &CameraStreamInfo,
        swap_eyes: bool,
    ) -> Option<Self> {
        Self::new_with_swap_and_native(master_stream, slave_stream, swap_eyes, false)
    }

    /// 由两路流信息建解码器；Apple 平台 `retain_native = true` 时零拷贝保留原生 `CVPixelBuffer`。
    pub(crate) fn new_with_swap_and_native(
        master_stream: &CameraStreamInfo,
        slave_stream: &CameraStreamInfo,
        swap_eyes: bool,
        retain_native: bool,
    ) -> Option<Self> {
        #[cfg(not(target_vendor = "apple"))]
        let _ = retain_native;
        let (m_stream, s_stream) = if swap_eyes {
            (slave_stream, master_stream)
        } else {
            (master_stream, slave_stream)
        };
        #[cfg(target_vendor = "apple")]
        let master = HevcDecoder::create(&HevcDecoderConfig {
            parameter_sets: m_stream.parameter_sets.clone(),
            color: m_stream.color,
            require_hardware: false,
            retain_native,
        })
        .ok()?;
        #[cfg(target_vendor = "apple")]
        let slave = HevcDecoder::create(&HevcDecoderConfig {
            parameter_sets: s_stream.parameter_sets.clone(),
            color: s_stream.color,
            require_hardware: false,
            retain_native,
        })
        .ok()?;
        #[cfg(not(target_vendor = "apple"))]
        let (master, slave) = {
            // NVIDIA 路径：NVDEC 解到主机 P010。没有 CUDA/NVDEC 时如实返回 None，
            // 预览回退到无真实帧的状态，不编造画面。
            let context = Arc::new(CudaContext::initialize(0).ok()?);
            let master = HevcDecoder::create(
                context.clone(),
                &HevcDecoderConfig {
                    parameter_sets: m_stream.parameter_sets.clone(),
                },
            )
            .ok()?;
            let slave = HevcDecoder::create(
                context,
                &HevcDecoderConfig {
                    parameter_sets: s_stream.parameter_sets.clone(),
                },
            )
            .ok()?;
            (master, slave)
        };
        Some(Self {
            master,
            slave,
            color: m_stream.color,
            swap_eyes,
            master_frames: VecDeque::new(),
            slave_frames: VecDeque::new(),
            master_done: Vec::new(),
            slave_done: Vec::new(),
            pair_count: 0,
        })
    }

    /// 已产出的帧对数（= 下一帧对的帧号）。
    pub fn pair_count(&self) -> usize {
        self.pair_count
    }

    /// 设置下一帧对的起始帧号（供 GOP 级快速定位对齐真实帧序号）。
    pub fn set_pair_count(&mut self, count: usize) {
        self.pair_count = count;
    }

    fn ingest_completed(done: &mut Vec<DecodedFrame>, queue: &mut VecDeque<StampedFrame>) {
        for frame in done.drain(..) {
            #[cfg(target_vendor = "apple")]
            let (host, native) = (frame.host, frame.native);
            #[cfg(not(target_vendor = "apple"))]
            let host = Some(frame.host);

            #[cfg(target_vendor = "apple")]
            let valid = host.is_some() || native.is_some();
            #[cfg(not(target_vendor = "apple"))]
            let valid = host.is_some();

            if valid {
                let key_us = pts_key_us(frame.presentation_time);
                let pos = queue.partition_point(|s| s.key_us < key_us);
                queue.insert(
                    pos,
                    StampedFrame {
                        key_us,
                        pts: frame.presentation_time,
                        buffer: host,
                        #[cfg(target_vendor = "apple")]
                        native,
                    },
                );
            }
        }
    }

    /// 喂入一路相机包并把已解出的帧按 PTS 插入对应队列。
    pub fn push(&mut self, cam_pkt: &CameraVideoPacket) {
        self.push_internal(cam_pkt, true);
    }

    /// 喂入一路仅更新硬件 DPB 参考帧、不拷出 P010 主机内存的包（供 GOP 内精确追帧提速 5–8×）。
    pub fn push_skip_output(&mut self, cam_pkt: &CameraVideoPacket) {
        self.push_internal(cam_pkt, false);
    }

    fn push_internal(&mut self, cam_pkt: &CameraVideoPacket, emit_output: bool) {
        let is_master = match cam_pkt.camera {
            Camera::Camera00Master => !self.swap_eyes,
            Camera::Camera01Slave => self.swap_eyes,
        };
        let (dec, done, queue) = if is_master {
            (
                &mut self.master,
                &mut self.master_done,
                &mut self.master_frames,
            )
        } else {
            (
                &mut self.slave,
                &mut self.slave_done,
                &mut self.slave_frames,
            )
        };
        #[cfg(target_vendor = "apple")]
        if emit_output {
            let _ = dec.decode(
                &cam_pkt.sample.data,
                cam_pkt.sample.presentation_time,
                cam_pkt.sample.decode_time,
                cam_pkt.sample.duration,
                done,
            );
        } else {
            let _ = dec.decode_skip_output(
                &cam_pkt.sample.data,
                cam_pkt.sample.presentation_time,
                cam_pkt.sample.decode_time,
                cam_pkt.sample.duration,
                done,
            );
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            let _ = dec.decode(
                &cam_pkt.sample.data,
                cam_pkt.sample.presentation_time,
                cam_pkt.sample.duration,
                cam_pkt.sample.keyframe,
                done,
            );
            if !emit_output {
                done.clear();
            }
        }
        Self::ingest_completed(done, queue);
    }

    /// 排空单路当前 GOP 的延迟重排帧，供跳跃 GOP 分析在下一 IDR 恢复。
    pub fn flush_eye_gop(&mut self, camera: Camera) {
        let is_master = match camera {
            Camera::Camera00Master => !self.swap_eyes,
            Camera::Camera01Slave => self.swap_eyes,
        };
        let (dec, done, queue) = if is_master {
            (
                &mut self.master,
                &mut self.master_done,
                &mut self.master_frames,
            )
        } else {
            (
                &mut self.slave,
                &mut self.slave_done,
                &mut self.slave_frames,
            )
        };
        #[cfg(target_vendor = "apple")]
        {
            let _ = dec.flush_gop(done);
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            let _ = dec;
        }
        Self::ingest_completed(done, queue);
    }

    /// 排空双路在途解码帧。
    pub fn flush_all(&mut self) {
        #[cfg(target_vendor = "apple")]
        {
            let _ = self.master.flush_gop(&mut self.master_done);
            let _ = self.slave.flush_gop(&mut self.slave_done);
        }
        Self::ingest_completed(&mut self.master_done, &mut self.master_frames);
        Self::ingest_completed(&mut self.slave_done, &mut self.slave_frames);
    }

    /// 清空双路未配对的滞留帧队列（跳跃 GOP 边界时避免旧 GOP 残帧跨段错配）。
    pub fn clear_queues(&mut self) {
        self.master_frames.clear();
        self.slave_frames.clear();
        self.master_done.clear();
        self.slave_done.clear();
    }

    /// 复用已有硬件解码会话执行快速跳转重置（避免每次拖动销毁重建 VTDecompressionSession 的 ~18ms 开销）。
    pub fn reset_for_seek(&mut self, next_pair_index: usize) {
        self.flush_all();
        self.clear_queues();
        self.pair_count = next_pair_index;
    }

    /// 取下一个 PTS 对齐的双目帧对（按时间顺序）；暂无配对时返回 `None`。
    ///
    /// 两路队首 PTS 相等才融合并计一帧；不等则丢弃滞后的一眼（宁可丢帧也不重影）。
    pub fn next_pair(&mut self) -> Option<DecodedFramePair> {
        loop {
            let mk = self.master_frames.front()?.key_us;
            let sk = self.slave_frames.front()?.key_us;
            if mk == sk {
                let m = self.master_frames.pop_front()?;
                let s = self.slave_frames.pop_front()?;
                let idx = self.pair_count;
                self.pair_count += 1;
                let empty_buf = || {
                    Arc::new(P010Buffer {
                        width: 0,
                        height: 0,
                        luma: Vec::new(),
                        chroma: Vec::new(),
                    })
                };
                return Some(DecodedFramePair {
                    master: m.buffer.unwrap_or_else(empty_buf),
                    slave: s.buffer.unwrap_or_else(empty_buf),
                    #[cfg(target_vendor = "apple")]
                    native: m.native.zip(s.native),
                    color: self.color,
                    presentation_time: m.pts,
                    frame_index: idx,
                });
            } else if mk < sk {
                self.master_frames.pop_front();
            } else {
                self.slave_frames.pop_front();
            }
        }
    }
}

/// 真实视频帧提取器
pub struct VideoFrameExtractor;

impl VideoFrameExtractor {
    /// 顺序解码到第 `target_frame` 个 PTS 对齐帧对并返回它。
    ///
    /// 按帧对（而非包）计数，去掉旧实现的包数封顶——旧实现把时间轴约 98% 冻死在
    /// 前 ~2.5s。解复用器暂无 seek API，故顺序解码到目标帧（关键帧加速 seek 属后续
    /// 基础设施增强）。到达 EOF 仍未及目标帧时诚实回退到已解出的最后一对。
    ///
    /// # Errors
    ///
    /// 当容器无法解复用、无有效视频流或解码失败时返回错误。
    pub fn extract_sample_frame(
        path: &Path,
        target_frame: usize,
    ) -> Result<Option<DecodedFramePair>> {
        Self::extract_sample_frame_with_swap(path, target_frame, false)
    }

    /// 同 [`Self::extract_sample_frame`]，支持按机型（`oq102`）交换 Master/Slave 逻辑角色。
    pub fn extract_sample_frame_with_swap(
        path: &Path,
        target_frame: usize,
        swap_eyes: bool,
    ) -> Result<Option<DecodedFramePair>> {
        let path_str = path.to_string_lossy();
        let mut demuxer = match Demuxer::open(&path_str) {
            Ok(d) => d,
            Err(_) => return Ok(None),
        };

        let info = demuxer.info();
        let Some(mut decoder) = DualEyeDecoder::new_with_swap(
            &info.camera_streams[1],
            &info.camera_streams[0],
            swap_eyes,
        ) else {
            return Ok(None);
        };

        let mut last: Option<DecodedFramePair> = None;
        while let Ok(Some(packet)) = demuxer.read_packet() {
            if let DemuxedPacket::Camera(cam_pkt) = &packet {
                decoder.push(cam_pkt);
            }
            while let Some(pair) = decoder.next_pair() {
                if pair.frame_index >= target_frame {
                    return Ok(Some(pair));
                }
                last = Some(pair);
            }
        }

        // EOF：未精确到达 target_frame，返回已解出的最后一对（诚实回退）。
        Ok(last)
    }
}

/// 探测素材真实色彩域与位深（供元数据面板显示，避免凭空填充硬编码值）。
///
/// 读取既有 `Demuxer::info().camera_streams[].color` 的 primaries 与 hvcC 位深；
/// 探测失败时返回 `("--", "--")`，绝不编造。
pub fn probe_color_info(path: &Path) -> (String, String) {
    use pano_contracts::{ColorPrimaries, ColorRange, TransferFunction};
    let path_str = path.to_string_lossy();
    if let Ok(demuxer) = Demuxer::open(&path_str) {
        let stream = &demuxer.info().camera_streams[0];
        let base = match stream.color.primaries {
            ColorPrimaries::Bt709 => "Rec.709",
            ColorPrimaries::Bt2020 => "Rec.2020",
            ColorPrimaries::P3 => "Display P3",
            ColorPrimaries::Unspecified => "未指定",
        };
        let trc = match stream.color.transfer {
            TransferFunction::Hlg => " HLG",
            TransferFunction::Pq => " PQ",
            TransferFunction::SRgb => " sRGB",
            _ => "",
        };
        let range = if stream.color.range == ColorRange::Full {
            " (Full)"
        } else {
            ""
        };
        let color_space = format!("{base}{trc}{range}");
        let bits = stream.bit_depth();
        let bit_depth = match bits {
            10 => "10-bit P010".to_string(),
            8 => "8-bit NV12".to_string(),
            other => format!("{other}-bit"),
        };
        return (color_space, bit_depth);
    }
    ("--".to_string(), "--".to_string())
}
