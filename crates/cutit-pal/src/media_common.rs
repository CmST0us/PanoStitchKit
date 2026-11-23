// SPDX-License-Identifier: LicenseRef-Proprietary

//! 跨平台标准媒体探测、图像解码、视频帧 LRU 解码、音频波形提取与硬件加速导出实现。
//!
//! 通过参数化的 [`VideoAccelKind`] 在 macOS 自动调度 VideoToolbox (`-hwaccel videotoolbox` +
//! `h264_videotoolbox` / `hevc_videotoolbox`)，在其他平台自动切换 NVDEC/NVENC、VA-API 或软件路径。

use std::collections::VecDeque;
use std::fs::File;
use std::io::BufReader;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

use crate::traits::{ExportBackend, PalNotifyCallback, StandardMediaBackend, StandardVideoSession};
use crate::types::{
    DecodedFrame, ExportJobSpec, ExportProgress, FrameSourceKind, IMU_CURVE_POINTS, MediaKind,
    MediaProbe, PalError, PalResult, VideoAccelKind, WaveformPeaks,
};

/// 根据扩展名推断媒体分类。
#[must_use]
pub(crate) fn classify_media_path(path: &Path) -> MediaKind {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();
    match ext.as_str() {
        "osv" => MediaKind::Pano360Osv,
        "mp4" | "mov" | "m4v" | "mkv" | "webm" | "avi" => MediaKind::StandardVideo,
        "png" | "jpg" | "jpeg" | "webp" | "bmp" | "tif" | "tiff" => MediaKind::Image,
        "wav" | "mp3" | "m4a" | "aac" | "flac" | "ogg" | "opus" => MediaKind::Audio,
        _ => MediaKind::Unknown,
    }
}

/// 跨平台标准媒体后端（内部受 [`VideoAccelKind`] 驱动硬件解码加速）。
pub(crate) struct CommonStandardMediaBackend {
    video_accel: VideoAccelKind,
}

impl CommonStandardMediaBackend {
    #[must_use]
    pub(crate) fn new(video_accel: VideoAccelKind) -> Self {
        Self { video_accel }
    }

    fn probe_pano_osv(path: &Path, thumb_w: u32, thumb_h: u32) -> PalResult<MediaProbe> {
        let probe = pano_workbench::engine::WorkbenchEngine::probe_clip(path, thumb_w, thumb_h)
            .map_err(PalError::Runtime)?;
        let file_size_bytes = std::fs::metadata(path).map_or(0, |m| m.len());
        let display_name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("360.OSV")
            .to_string();
        let (width, height) = parse_dimensions(&probe.dimensions).unwrap_or((3840, 3840));
        let waveform = extract_waveform_ffmpeg(path, 96).unwrap_or_default();
        let has_audio = !waveform.peaks.is_empty();

        Ok(MediaProbe {
            kind: MediaKind::Pano360Osv,
            path: path.to_path_buf(),
            display_name,
            product_name: probe.product_name,
            width,
            height,
            dimensions_text: probe.dimensions,
            color_space: probe.color_space,
            bit_depth: probe.bit_depth,
            total_frames: probe.total_frames,
            fps: probe.fps,
            duration_secs: probe.duration_secs,
            file_size_bytes,
            has_audio,
            is_pano_360: true,
            has_calibration: probe.has_calibration,
            has_imu_track: probe.has_imu_track,
            imu_samples: probe.imu_samples,
            default_yaw_deg: probe.default_yaw_deg,
            default_pitch_deg: probe.default_pitch_deg,
            imu_curve: probe.imu_curve,
            thumb_width: probe.thumb_width,
            thumb_height: probe.thumb_height,
            thumb_rgba: probe.thumb_rgba,
            waveform,
        })
    }

    fn probe_image(path: &Path, thumb_w: u32, thumb_h: u32) -> PalResult<MediaProbe> {
        let frame = decode_image_rgba(path)?;
        let file_size_bytes = std::fs::metadata(path).map_or(0, |m| m.len());
        let display_name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("image")
            .to_string();
        let (tw, th, thumb_rgba) = if thumb_w > 0 && thumb_h > 0 {
            let scaled =
                resize_rgba_bilinear(&frame.rgba, frame.width, frame.height, thumb_w, thumb_h);
            (thumb_w, thumb_h, scaled)
        } else {
            (0, 0, Vec::new())
        };

        Ok(MediaProbe {
            kind: MediaKind::Image,
            path: path.to_path_buf(),
            display_name,
            product_name: "静态图像".to_string(),
            width: frame.width,
            height: frame.height,
            dimensions_text: format!("{}×{}", frame.width, frame.height),
            color_space: "sRGB".to_string(),
            bit_depth: "8-bit".to_string(),
            total_frames: 150,
            fps: 30.0,
            duration_secs: 5.0,
            file_size_bytes,
            has_audio: false,
            is_pano_360: false,
            has_calibration: false,
            has_imu_track: false,
            imu_samples: 0,
            default_yaw_deg: 0.0,
            default_pitch_deg: 0.0,
            imu_curve: [0.0; IMU_CURVE_POINTS],
            thumb_width: tw,
            thumb_height: th,
            thumb_rgba,
            waveform: WaveformPeaks::default(),
        })
    }

    fn probe_standard_av(
        &self,
        path: &Path,
        kind: MediaKind,
        thumb_w: u32,
        thumb_h: u32,
    ) -> MediaProbe {
        let file_size_bytes = std::fs::metadata(path).map_or(0, |m| m.len());
        let display_name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("media")
            .to_string();

        let (mut width, mut height, mut fps, mut duration_secs, mut has_audio, mut codec_name) =
            (0u32, 0u32, 30.0_f32, 0.0_f64, false, String::new());

        if let Ok(output) = Command::new("ffprobe")
            .args([
                "-v",
                "error",
                "-show_entries",
                "stream=codec_type,codec_name,width,height,avg_frame_rate:format=duration",
                "-of",
                "default=noprint_wrappers=1",
            ])
            .arg(path)
            .output()
        {
            if output.status.success() {
                let text = String::from_utf8_lossy(&output.stdout);
                let mut cur_type = String::new();
                for line in text.lines() {
                    let Some((k, v)) = line.split_once('=') else {
                        continue;
                    };
                    let val = v.trim();
                    match k.trim() {
                        "codec_type" => {
                            cur_type = val.to_string();
                            if val == "audio" {
                                has_audio = true;
                            }
                        }
                        "codec_name" if cur_type == "video" && codec_name.is_empty() => {
                            codec_name = val.to_ascii_uppercase();
                        }
                        "width" if cur_type == "video" && width == 0 => {
                            width = val.parse::<u32>().unwrap_or(0);
                        }
                        "height" if cur_type == "video" && height == 0 => {
                            height = val.parse::<u32>().unwrap_or(0);
                        }
                        "avg_frame_rate" if cur_type == "video" => {
                            if let Some((num, den)) = val.split_once('/') {
                                let n = num.parse::<f64>().unwrap_or(0.0);
                                let d = den.parse::<f64>().unwrap_or(1.0);
                                if n > 0.0 && d > 0.0 {
                                    fps = (n / d).clamp(1.0, 240.0) as f32;
                                }
                            }
                        }
                        "duration" if duration_secs <= 0.0 => {
                            if let Ok(d) = val.parse::<f64>() {
                                if d.is_finite() && d > 0.0 {
                                    duration_secs = d;
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }

        if duration_secs <= 0.05 {
            duration_secs = if kind == MediaKind::Audio { 10.0 } else { 5.0 };
        }
        let total_frames = ((duration_secs * f64::from(fps)).round() as u32).max(1);
        let waveform = if has_audio || kind == MediaKind::Audio {
            extract_waveform_ffmpeg(path, 128).unwrap_or_default()
        } else {
            WaveformPeaks::default()
        };
        if !waveform.peaks.is_empty() {
            has_audio = true;
        }

        let (tw, th, thumb_rgba) = if kind == MediaKind::StandardVideo && thumb_w > 0 && thumb_h > 0
        {
            decode_single_video_frame_ffmpeg(path, 0.0, thumb_w, thumb_h, self.video_accel)
                .map_or((0, 0, Vec::new()), |f| (f.width, f.height, f.rgba))
        } else {
            (0, 0, Vec::new())
        };

        let dimensions_text = if width > 0 && height > 0 {
            format!("{width}×{height}")
        } else {
            "音频".to_string()
        };
        let product_name = if !codec_name.is_empty() {
            format!("{codec_name} 视频")
        } else if kind == MediaKind::Audio {
            "音频素材".to_string()
        } else {
            "视频素材".to_string()
        };

        MediaProbe {
            kind,
            path: path.to_path_buf(),
            display_name,
            product_name,
            width,
            height,
            dimensions_text,
            color_space: "Rec.709".to_string(),
            bit_depth: "8-bit".to_string(),
            total_frames,
            fps,
            duration_secs,
            file_size_bytes,
            has_audio,
            is_pano_360: false,
            has_calibration: false,
            has_imu_track: false,
            imu_samples: 0,
            default_yaw_deg: 0.0,
            default_pitch_deg: 0.0,
            imu_curve: [0.0; IMU_CURVE_POINTS],
            thumb_width: tw,
            thumb_height: th,
            thumb_rgba,
            waveform,
        }
    }
}

impl StandardMediaBackend for CommonStandardMediaBackend {
    fn probe_media(&self, path: &Path, thumb_w: u32, thumb_h: u32) -> PalResult<MediaProbe> {
        if !path.exists() {
            return Err(PalError::NotFound(path.display().to_string()));
        }
        match classify_media_path(path) {
            MediaKind::Pano360Osv => Self::probe_pano_osv(path, thumb_w, thumb_h),
            MediaKind::Image => Self::probe_image(path, thumb_w, thumb_h),
            MediaKind::Audio => Ok(self.probe_standard_av(path, MediaKind::Audio, 0, 0)),
            MediaKind::StandardVideo => {
                // 若文件实际为 DJI 360° MP4（含双鱼眼与标定元数据），优先走 360° 探测
                if let Ok(pano) = Self::probe_pano_osv(path, thumb_w, thumb_h) {
                    if pano.has_calibration {
                        return Ok(pano);
                    }
                }
                Ok(self.probe_standard_av(path, MediaKind::StandardVideo, thumb_w, thumb_h))
            }
            MediaKind::Unknown => {
                Ok(self.probe_standard_av(path, MediaKind::StandardVideo, thumb_w, thumb_h))
            }
        }
    }

    fn open_video_session(&self, path: &Path) -> PalResult<Box<dyn StandardVideoSession>> {
        let probe = self.probe_standard_av(path, MediaKind::StandardVideo, 0, 0);
        let out_w = probe.width.clamp(64, 1920);
        let out_h = if probe.width > 0 && probe.height > 0 {
            ((u64::from(out_w) * u64::from(probe.height)) / u64::from(probe.width)).clamp(64, 1080)
                as u32
        } else {
            1080
        };
        Ok(Box::new(FfmpegLruVideoSession {
            path: path.to_path_buf(),
            width: out_w & !1,
            height: out_h & !1,
            fps: probe.fps,
            duration_secs: probe.duration_secs,
            video_accel: self.video_accel,
            cache: VecDeque::with_capacity(24),
        }))
    }

    fn decode_image(&self, path: &Path) -> PalResult<DecodedFrame> {
        decode_image_rgba(path)
    }

    fn extract_waveform(&self, path: &Path, bins: usize) -> PalResult<WaveformPeaks> {
        extract_waveform_ffmpeg(path, bins)
    }

    fn decode_audio_pcm_48k_stereo(&self, path: &Path) -> PalResult<Vec<f32>> {
        decode_audio_pcm_ffmpeg(path)
    }
}

struct FfmpegLruVideoSession {
    path: PathBuf,
    width: u32,
    height: u32,
    fps: f32,
    duration_secs: f64,
    video_accel: VideoAccelKind,
    cache: VecDeque<(i64, DecodedFrame)>,
}

impl StandardVideoSession for FfmpegLruVideoSession {
    fn width(&self) -> u32 {
        self.width
    }
    fn height(&self) -> u32 {
        self.height
    }
    fn fps(&self) -> f32 {
        self.fps
    }
    fn duration_secs(&self) -> f64 {
        self.duration_secs
    }

    fn decode_at_secs(&mut self, time_secs: f64) -> PalResult<DecodedFrame> {
        let clamped = time_secs.clamp(0.0, self.duration_secs.max(0.0));
        let key = (clamped * f64::from(self.fps.max(1.0))).round() as i64;
        if let Some((_, cached)) = self.cache.iter().find(|(k, _)| *k == key) {
            return Ok(cached.clone());
        }
        let frame = decode_single_video_frame_ffmpeg(
            &self.path,
            clamped,
            self.width,
            self.height,
            self.video_accel,
        )?;
        if self.cache.len() >= 24 {
            let _ = self.cache.pop_front();
        }
        self.cache.push_back((key, frame.clone()));
        Ok(frame)
    }
}

fn parse_dimensions(dim: &str) -> Option<(u32, u32)> {
    let sep = if dim.contains('×') { '×' } else { 'x' };
    let (a, b) = dim.split_once(sep)?;
    Some((a.trim().parse().ok()?, b.trim().parse().ok()?))
}

/// 纯 Rust PNG 解码（零外部进程），非 PNG 图像经 FFmpeg 解码为 RGBA8。
pub(crate) fn decode_image_rgba(path: &Path) -> PalResult<DecodedFrame> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();
    if ext == "png" {
        if let Ok(file) = File::open(path) {
            let mut decoder = png::Decoder::new(BufReader::new(file));
            decoder
                .set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
            if let Ok(mut reader) = decoder.read_info() {
                if let Some(buf_len) = reader.output_buffer_size() {
                    let mut buf = vec![0u8; buf_len];
                    if let Ok(info) = reader.next_frame(&mut buf) {
                        let pixels = info.width as usize * info.height as usize;
                        let mut rgba = vec![255u8; pixels * 4];
                        match info.color_type {
                            png::ColorType::Rgba => {
                                let len = rgba.len().min(info.buffer_size());
                                rgba[..len].copy_from_slice(&buf[..len]);
                            }
                            png::ColorType::Rgb => {
                                for i in 0..pixels {
                                    rgba[i * 4] = buf[i * 3];
                                    rgba[i * 4 + 1] = buf[i * 3 + 1];
                                    rgba[i * 4 + 2] = buf[i * 3 + 2];
                                }
                            }
                            png::ColorType::GrayscaleAlpha => {
                                for i in 0..pixels {
                                    let g = buf[i * 2];
                                    rgba[i * 4] = g;
                                    rgba[i * 4 + 1] = g;
                                    rgba[i * 4 + 2] = g;
                                    rgba[i * 4 + 3] = buf[i * 2 + 1];
                                }
                            }
                            png::ColorType::Grayscale => {
                                for i in 0..pixels {
                                    let g = buf[i];
                                    rgba[i * 4] = g;
                                    rgba[i * 4 + 1] = g;
                                    rgba[i * 4 + 2] = g;
                                }
                            }
                            png::ColorType::Indexed => {}
                        }
                        return Ok(DecodedFrame {
                            width: info.width,
                            height: info.height,
                            pts_secs: 0.0,
                            source_kind: FrameSourceKind::Flat2D,
                            rgba,
                            gpu_handle: None,
                        });
                    }
                }
            }
        }
    }

    // 通用 JPEG / WebP / TIFF 解码：先读尺寸，再按原生分辨率输出 RGBA8
    let (mut w, mut h) = (1280u32, 720u32);
    if let Ok(out) = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height",
            "-of",
            "csv=s=x:p=0",
        ])
        .arg(path)
        .output()
    {
        if let Some((pw, ph)) = parse_dimensions(String::from_utf8_lossy(&out.stdout).trim()) {
            w = pw.clamp(16, 2560);
            h = ph.clamp(16, 2560);
        }
    }
    decode_single_video_frame_ffmpeg(path, 0.0, w, h, VideoAccelKind::Software)
}

fn hwaccel_args(accel: VideoAccelKind) -> &'static [&'static str] {
    match accel {
        VideoAccelKind::VideoToolbox => &["-hwaccel", "videotoolbox"],
        VideoAccelKind::NvdecNvenc => &["-hwaccel", "cuda"],
        VideoAccelKind::Vaapi => &["-hwaccel", "vaapi"],
        VideoAccelKind::MediaFoundation => &["-hwaccel", "d3d11va"],
        VideoAccelKind::RockchipMpp | VideoAccelKind::Software => &[],
    }
}

pub(crate) fn decode_single_video_frame_ffmpeg(
    path: &Path,
    time_secs: f64,
    width: u32,
    height: u32,
    accel: VideoAccelKind,
) -> PalResult<DecodedFrame> {
    let w = width.max(2);
    let h = height.max(2);
    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-v", "error", "-nostdin"]);
    cmd.args(hwaccel_args(accel));
    if time_secs > 0.01 {
        cmd.args(["-ss", &format!("{time_secs:.3}")]);
    }
    cmd.arg("-i")
        .arg(path)
        .args([
            "-frames:v",
            "1",
            "-vf",
            &format!("scale={w}:{h}:flags=fast_bilinear"),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgba",
            "pipe:1",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::null());

    let output = cmd
        .output()
        .map_err(|e| PalError::Runtime(format!("无法启动视频帧解码: {e}")))?;
    let expected = (w as usize) * (h as usize) * 4;
    if output.stdout.len() < expected {
        return Err(PalError::Runtime("解码帧字节长度不足".to_string()));
    }
    let mut rgba = output.stdout;
    rgba.truncate(expected);
    Ok(DecodedFrame {
        width: w,
        height: h,
        pts_secs: time_secs,
        source_kind: FrameSourceKind::Flat2D,
        rgba,
        gpu_handle: None,
    })
}

pub(crate) fn extract_waveform_ffmpeg(path: &Path, bins: usize) -> PalResult<WaveformPeaks> {
    let bins = bins.clamp(16, 1024);
    let output = Command::new("ffmpeg")
        .args(["-v", "error", "-nostdin", "-i"])
        .arg(path)
        .args(["-vn", "-ac", "1", "-ar", "8000", "-f", "s16le", "pipe:1"])
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .output()
        .map_err(|e| PalError::Runtime(format!("提取波形失败: {e}")))?;

    let bytes = output.stdout;
    let total_samples = bytes.len() / 2;
    if total_samples == 0 {
        return Ok(WaveformPeaks::default());
    }

    let mut peaks = Vec::with_capacity(bins);
    let mut global_max = 1e-4_f32;
    for b in 0..bins {
        let s0 = (b * total_samples) / bins;
        let s1 = (((b + 1) * total_samples) / bins)
            .max(s0 + 1)
            .min(total_samples);
        let mut peak = 0.0_f32;
        for s in s0..s1 {
            let sample = i16::from_le_bytes([bytes[s * 2], bytes[s * 2 + 1]]);
            let amp = (f32::from(sample).abs()) / 32768.0;
            if amp > peak {
                peak = amp;
            }
        }
        if peak > global_max {
            global_max = peak;
        }
        peaks.push(peak);
    }
    let inv = global_max.recip();
    for p in &mut peaks {
        *p = (*p * inv).clamp(0.05, 1.0);
    }
    Ok(WaveformPeaks {
        peaks,
        duration_secs: total_samples as f64 / 8000.0,
        sample_rate: 8000,
        channels: 1,
    })
}

pub(crate) fn decode_audio_pcm_ffmpeg(path: &Path) -> PalResult<Vec<f32>> {
    let output = Command::new("ffmpeg")
        .args(["-v", "error", "-nostdin", "-i"])
        .arg(path)
        .args(["-vn", "-ac", "2", "-ar", "48000", "-f", "f32le", "pipe:1"])
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .output()
        .map_err(|e| PalError::Runtime(format!("音频 PCM 解码失败: {e}")))?;
    let bytes = output.stdout;
    let count = bytes.len() / 4;
    let mut pcm = Vec::with_capacity(count);
    for chunk in bytes.chunks_exact(4) {
        pcm.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(pcm)
}

fn resize_rgba_bilinear(src: &[u8], sw: u32, sh: u32, dw: u32, dh: u32) -> Vec<u8> {
    let swu = sw as usize;
    let shu = sh as usize;
    let dwu = dw as usize;
    let dhu = dh as usize;
    if swu == 0 || shu == 0 || dwu == 0 || dhu == 0 || src.len() < swu * shu * 4 {
        return vec![0u8; dwu * dhu * 4];
    }
    let mut dst = vec![0u8; dwu * dhu * 4];
    for y in 0..dhu {
        let sy = ((y as f32 + 0.5) * (shu as f32 / dhu as f32) - 0.5).clamp(0.0, (shu - 1) as f32);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(shu - 1);
        let ty = sy - y0 as f32;
        for x in 0..dwu {
            let sx =
                ((x as f32 + 0.5) * (swu as f32 / dwu as f32) - 0.5).clamp(0.0, (swu - 1) as f32);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(swu - 1);
            let tx = sx - x0 as f32;
            let i00 = (y0 * swu + x0) * 4;
            let i10 = (y0 * swu + x1) * 4;
            let i01 = (y1 * swu + x0) * 4;
            let i11 = (y1 * swu + x1) * 4;
            let di = (y * dwu + x) * 4;
            for c in 0..4 {
                let top = f32::from(src[i00 + c]) * (1.0 - tx) + f32::from(src[i10 + c]) * tx;
                let bot = f32::from(src[i01 + c]) * (1.0 - tx) + f32::from(src[i11 + c]) * tx;
                dst[di + c] = (top * (1.0 - ty) + bot * ty).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    dst
}

/// 统一导出后端：360° OSV 调度原生硬件 `pano-export`（Metal/VideoToolbox），
/// 常规平面素材调度平台硬件编码器（`h264_videotoolbox` / `hevc_videotoolbox` / `h264_nvenc` / `libx264`）。
pub(crate) struct CommonExportBackend {
    video_accel: VideoAccelKind,
    progress: Arc<Mutex<ExportProgress>>,
    active_pano: Mutex<Option<pano_workbench::export_task::ExportTaskHandle>>,
    active_child: Arc<Mutex<Option<Child>>>,
    cancel_flag: Arc<AtomicBool>,
}

impl CommonExportBackend {
    #[must_use]
    pub(crate) fn new(video_accel: VideoAccelKind) -> Self {
        Self {
            video_accel,
            progress: Arc::new(Mutex::new(ExportProgress::default())),
            active_pano: Mutex::new(None),
            active_child: Arc::new(Mutex::new(None)),
            cancel_flag: Arc::new(AtomicBool::new(false)),
        }
    }

    fn encoder_name(&self, spec: &ExportJobSpec) -> &'static str {
        if spec.container_format == "webm" || spec.video_codec == "vp9" {
            return "libvpx-vp9";
        }
        let want_hevc = spec.video_codec == "hevc" || spec.output_width >= 3840;
        match self.video_accel {
            VideoAccelKind::VideoToolbox => {
                if want_hevc {
                    "hevc_videotoolbox"
                } else {
                    "h264_videotoolbox"
                }
            }
            VideoAccelKind::NvdecNvenc => {
                if want_hevc {
                    "hevc_nvenc"
                } else {
                    "h264_nvenc"
                }
            }
            VideoAccelKind::Vaapi => {
                if want_hevc {
                    "hevc_vaapi"
                } else {
                    "h264_vaapi"
                }
            }
            _ => {
                if want_hevc {
                    "libx265"
                } else {
                    "libx264"
                }
            }
        }
    }
}

impl ExportBackend for CommonExportBackend {
    fn start_export(&self, spec: ExportJobSpec, on_update: PalNotifyCallback) -> PalResult<()> {
        self.cancel_export();
        self.cancel_flag.store(false, Ordering::Release);
        {
            let mut st = self
                .progress
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            *st = ExportProgress {
                is_exporting: true,
                is_finished: false,
                has_error: false,
                progress_ratio: 0.0,
                current_frame: 0,
                total_frames: spec.max_frames,
                fps: 0.0,
                status: "启动硬件导出…".to_string(),
                detail: String::new(),
            };
        }
        on_update();

        if spec.is_pano_360 {
            let cfg = pano_workbench::export_task::ExportTaskConfig {
                input_path: spec.input_path.to_string_lossy().into_owned(),
                output_path: spec.output_path.to_string_lossy().into_owned(),
                resource_root: spec.resource_root.clone(),
                recipe_index: 0,
                high_precision: spec.high_precision,
                ai_flow: spec.ai_flow,
                horizon_correct: spec.horizon_correct,
                stabilize: spec.stabilize,
                achromatization: spec.achromatization,
                output_width: spec.output_width as usize,
                output_height: spec.output_height as usize,
                bitrate: spec.bitrate_bps,
                max_frames: spec.max_frames as usize,
                overwrite: spec.overwrite,
                reframe: spec.reframe,
                reframe_yaw_deg: spec.reframe_yaw_deg,
                reframe_pitch_deg: spec.reframe_pitch_deg,
                reframe_roll_deg: spec.reframe_roll_deg,
                reframe_fov_deg: spec.reframe_fov_deg,
                reframe_projection: spec.reframe_projection,
                reframe_keyframes: spec.reframe_keyframes.clone(),
                no_gop_skip: spec.no_gop_skip,
                encoder_policy: spec.encoder_policy.clone(),
            };
            let prog_arc = Arc::clone(&self.progress);
            let cb = Arc::clone(&on_update);
            let handle = pano_workbench::export_task::start_export_task(cfg, move |u| {
                {
                    let mut st = prog_arc
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    st.current_frame = u.current_frame as u32;
                    st.total_frames = u.total_frames as u32;
                    st.progress_ratio = u.progress_ratio.clamp(0.0, 1.0);
                    st.fps = u.fps;
                    st.status = u.status;
                    if !u.detail.is_empty() {
                        st.detail = u.detail;
                    }
                    st.is_finished = u.is_finished;
                    st.is_exporting = !u.is_finished;
                    st.has_error = u.error_message.is_some();
                }
                cb();
            });
            *self
                .active_pano
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(handle);
            return Ok(());
        }

        // 标准平面视频硬件编码导出（macOS VideoToolbox / NVIDIA NVENC / 软件）
        let encoder = self.encoder_name(&spec).to_string();
        let accel = self.video_accel;
        let prog_arc = Arc::clone(&self.progress);
        let child_arc = Arc::clone(&self.active_child);
        let cancel_arc = Arc::clone(&self.cancel_flag);
        let cb = Arc::clone(&on_update);
        let _ = thread::Builder::new()
            .name("cutit-pal-export".into())
            .spawn(move || {
                let mut cmd = Command::new("ffmpeg");
                cmd.args(["-v", "error", "-nostdin"]);
                if spec.overwrite {
                    cmd.arg("-y");
                }
                cmd.args(hwaccel_args(accel));
                if spec.trim_start_secs > 0.01 {
                    cmd.args(["-ss", &format!("{:.3}", spec.trim_start_secs)]);
                }
                cmd.arg("-i").arg(&spec.input_path);
                if spec.trim_duration_secs > 0.05 {
                    cmd.args(["-t", &format!("{:.3}", spec.trim_duration_secs)]);
                }
                let w = spec.output_width.max(320) & !1;
                let h = spec.output_height.max(240) & !1;
                let bitrate_k = (spec.bitrate_bps / 1000).max(2000);
                cmd.args([
                    "-vf",
                    &format!("scale={w}:{h}:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2"),
                    "-r",
                    &format!("{:.3}", spec.fps.clamp(12.0, 120.0)),
                    "-c:v",
                    &encoder,
                    "-b:v",
                    &format!("{bitrate_k}k"),
                    "-pix_fmt",
                    "yuv420p",
                ]);
                if spec.include_audio {
                    cmd.args(["-c:a", "aac", "-b:a", "192k"]);
                } else {
                    cmd.arg("-an");
                }
                cmd.arg(&spec.output_path)
                    .stdout(Stdio::null())
                    .stderr(Stdio::piped());

                let t0 = Instant::now();
                match cmd.spawn() {
                    Ok(child) => {
                        *child_arc.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(child);
                        loop {
                            if cancel_arc.load(Ordering::Acquire) {
                                if let Some(mut c) =
                                    child_arc.lock().unwrap_or_else(std::sync::PoisonError::into_inner).take()
                                {
                                    let _ = c.kill();
                                    let _ = c.wait();
                                }
                                let mut st = prog_arc.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                                st.is_exporting = false;
                                st.is_finished = true;
                                st.status = "已取消".to_string();
                                drop(st);
                                cb();
                                return;
                            }
                            let done_status = {
                                let mut guard = child_arc.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                                match guard.as_mut() {
                                    Some(c) => match c.try_wait() {
                                        Ok(Some(status)) => {
                                            let _ = guard.take();
                                            Some(Ok(status))
                                        }
                                        Ok(None) => None,
                                        Err(e) => {
                                            let _ = guard.take();
                                            Some(Err(e.to_string()))
                                        }
                                    },
                                    None => Some(Err("导出进程丢失".to_string())),
                                }
                            };
                            if let Some(res) = done_status {
                                let mut st = prog_arc.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                                st.is_exporting = false;
                                st.is_finished = true;
                                match res {
                                    Ok(s) if s.success() => {
                                        st.progress_ratio = 1.0;
                                        st.has_error = false;
                                        st.status = "导出完成".to_string();
                                        st.detail = format!(
                                            "{encoder} · {:.1}s",
                                            t0.elapsed().as_secs_f32()
                                        );
                                    }
                                    Ok(s) => {
                                        st.has_error = true;
                                        st.status = format!("导出失败 (exit {:?})", s.code());
                                    }
                                    Err(msg) => {
                                        st.has_error = true;
                                        st.status = msg;
                                    }
                                }
                                drop(st);
                                cb();
                                return;
                            }
                            {
                                let mut st = prog_arc.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                                let fake = (t0.elapsed().as_secs_f32() * 0.12).min(0.92);
                                st.progress_ratio = fake;
                                st.status = format!("硬件编码中 ({encoder})…");
                            }
                            cb();
                            thread::sleep(std::time::Duration::from_millis(120));
                        }
                    }
                    Err(e) => {
                        let mut st = prog_arc.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                        st.is_exporting = false;
                        st.is_finished = true;
                        st.has_error = true;
                        st.status = format!("无法启动导出进程: {e}");
                        drop(st);
                        cb();
                    }
                }
            });
        Ok(())
    }

    fn cancel_export(&self) {
        self.cancel_flag.store(true, Ordering::Release);
        if let Some(h) = self
            .active_pano
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
        {
            h.cancel();
            drop(h);
        }
        if let Some(mut c) = self
            .active_child
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
        {
            let _ = c.kill();
            let _ = c.wait();
        }
        let mut st = self
            .progress
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if st.is_exporting {
            st.is_exporting = false;
            st.is_finished = true;
            st.status = "已取消".to_string();
        }
    }

    fn export_progress(&self) -> ExportProgress {
        self.progress
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }
}
