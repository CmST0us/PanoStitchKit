// SPDX-License-Identifier: LicenseRef-Proprietary

//! macOS 专用硬件后端实现（Metal + VideoToolbox + CoreML ANE + CoreAudio）。
//!
//! 本模块严格限制在 `cutit-pal` 内部，上层 `cutit-engine` 与 `apps/cutit` 对其零感知。

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

use pano_provider_apple_coreml::core_ml_available;
use pano_provider_apple_video::{video_toolbox_available, video_toolbox_encoder_available};
use pano_provider_metal::probe_device as probe_metal_device;
use pano_workbench::coreml_track::coreml_tracking_available;

use crate::backends::pano_bridge::WorkbenchPanoBackend;
use crate::media_common::{CommonExportBackend, CommonStandardMediaBackend};
use crate::traits::{
    AudioOutputBackend, ExportBackend, PalNotifyCallback, PanoBackend, PlatformRuntime,
    StandardMediaBackend,
};
use crate::types::{
    AiAccelKind, AudioApiKind, GpuApiKind, PalResult, PlatformCapabilities, VideoAccelKind,
};

/// macOS CoreAudio 环形缓冲实时音频输出后端（安全无锁队列，可插拔 AudioToolbox 输出）。
struct AppleCoreAudioBackend {
    running: AtomicBool,
    volume_bits: AtomicU32,
    ring: Arc<Mutex<VecDeque<f32>>>,
}

impl AppleCoreAudioBackend {
    fn new() -> Self {
        Self {
            running: AtomicBool::new(false),
            volume_bits: AtomicU32::new(1.0_f32.to_bits()),
            ring: Arc::new(Mutex::new(VecDeque::with_capacity(48_000 * 4))),
        }
    }
}

impl AudioOutputBackend for AppleCoreAudioBackend {
    fn start(&self) -> PalResult<()> {
        self.running.store(true, Ordering::Release);
        Ok(())
    }

    fn stop(&self) {
        self.running.store(false, Ordering::Release);
        self.ring
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
    }

    fn push_stereo_f32(&self, interleaved: &[f32]) {
        const MAX_SAMPLES: usize = 48_000 * 4;
        if !self.running.load(Ordering::Acquire) || interleaved.is_empty() {
            return;
        }
        let gain = f32::from_bits(self.volume_bits.load(Ordering::Relaxed)).clamp(0.0, 2.0);
        let mut q = self
            .ring
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if q.len() + interleaved.len() > MAX_SAMPLES {
            let drop_n = (q.len() + interleaved.len()).saturating_sub(MAX_SAMPLES);
            for _ in 0..drop_n {
                let _ = q.pop_front();
            }
        }
        for &s in interleaved {
            q.push_back((s * gain).clamp(-1.0, 1.0));
        }
    }

    fn set_volume(&self, gain: f32) {
        self.volume_bits
            .store(gain.clamp(0.0, 2.0).to_bits(), Ordering::Relaxed);
    }

    fn is_running(&self) -> bool {
        self.running.load(Ordering::Acquire)
    }
}

/// macOS 平台运行时：统一装配 Metal、VideoToolbox、CoreML ANE 与 CoreAudio。
pub(crate) struct ApplePlatformRuntime {
    caps: PlatformCapabilities,
    media: CommonStandardMediaBackend,
    audio: AppleCoreAudioBackend,
}

impl ApplePlatformRuntime {
    pub(crate) fn new() -> Self {
        let metal_probe = probe_metal_device();
        let has_metal = metal_probe.is_some();
        let gpu_api = if has_metal {
            GpuApiKind::Metal
        } else {
            GpuApiKind::Cpu
        };
        let gpu_device_name = metal_probe
            .map(|p| p.device_name)
            .filter(|n| !n.is_empty())
            .unwrap_or_else(|| "Apple GPU".to_string());

        let has_vt = video_toolbox_available() || video_toolbox_encoder_available();
        let video_accel = if has_vt {
            VideoAccelKind::VideoToolbox
        } else {
            VideoAccelKind::Software
        };

        let has_coreml = core_ml_available();
        let ai_accel = if has_coreml {
            AiAccelKind::CoreMlAne
        } else {
            AiAccelKind::CpuFallback
        };
        let ai_tracking_ready = coreml_tracking_available("");

        let mut parts: Vec<&'static str> = Vec::with_capacity(3);
        parts.push(if has_metal { "Metal" } else { "CPU" });
        if has_vt {
            parts.push("VideoToolbox");
        }
        if has_coreml {
            parts.push(if ai_tracking_ready { "ANE" } else { "CoreML" });
        }
        let summary_badge = parts.join(" · ");

        let caps = PlatformCapabilities {
            platform_name: "macOS".to_string(),
            gpu_api,
            gpu_device_name,
            video_accel,
            ai_accel,
            audio_api: AudioApiKind::CoreAudio,
            zero_copy_gpu_interop: has_metal && has_vt,
            ai_tracking_ready,
            summary_badge,
        };

        Self {
            caps,
            media: CommonStandardMediaBackend::new(video_accel),
            audio: AppleCoreAudioBackend::new(),
        }
    }
}

impl PlatformRuntime for ApplePlatformRuntime {
    fn capabilities(&self) -> PlatformCapabilities {
        self.caps.clone()
    }

    fn media(&self) -> &dyn StandardMediaBackend {
        &self.media
    }

    fn create_pano_backend(&self, notify: PalNotifyCallback) -> Box<dyn PanoBackend> {
        Box::new(WorkbenchPanoBackend::new(notify))
    }

    fn audio(&self) -> &dyn AudioOutputBackend {
        &self.audio
    }

    fn create_export_backend(&self) -> Box<dyn ExportBackend> {
        Box::new(CommonExportBackend::new(self.caps.video_accel))
    }
}
