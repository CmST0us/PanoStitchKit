// SPDX-License-Identifier: LicenseRef-Proprietary

//! 跨平台通用后端（Linux / Windows / NVIDIA CUDA / Vulkan / Direct3D 12 扩展入口）。

use std::sync::atomic::{AtomicBool, Ordering};

use crate::backends::pano_bridge::WorkbenchPanoBackend;
use crate::media_common::{CommonExportBackend, CommonStandardMediaBackend};
use crate::traits::{
    AudioOutputBackend, ExportBackend, PalNotifyCallback, PanoBackend, PlatformRuntime,
    StandardMediaBackend,
};
use crate::types::{
    AiAccelKind, AudioApiKind, GpuApiKind, PalResult, PlatformCapabilities, VideoAccelKind,
};

struct NullAudioBackend {
    running: AtomicBool,
}

impl NullAudioBackend {
    fn new() -> Self {
        Self {
            running: AtomicBool::new(false),
        }
    }
}

impl AudioOutputBackend for NullAudioBackend {
    fn start(&self) -> PalResult<()> {
        self.running.store(true, Ordering::Release);
        Ok(())
    }

    fn stop(&self) {
        self.running.store(false, Ordering::Release);
    }

    fn push_stereo_f32(&self, _interleaved: &[f32]) {}

    fn set_volume(&self, _gain: f32) {}

    fn is_running(&self) -> bool {
        self.running.load(Ordering::Acquire)
    }
}

/// 非 Apple 平台默认运行时（自动探测 NVIDIA CUDA / 预留 Vulkan / D3D12 / VA-API 扩展点）。
pub(crate) struct GenericPlatformRuntime {
    caps: PlatformCapabilities,
    media: CommonStandardMediaBackend,
    audio: NullAudioBackend,
}

impl GenericPlatformRuntime {
    pub(crate) fn new() -> Self {
        let has_nv =
            pano_provider_nvidia::nvdec_available() || pano_provider_nvidia::nvenc_available();
        let (gpu_api, gpu_device_name, video_accel, ai_accel, badge) = if has_nv {
            (
                GpuApiKind::Cuda,
                "NVIDIA GPU".to_string(),
                VideoAccelKind::NvdecNvenc,
                AiAccelKind::TensorRt,
                "CUDA · NVDEC/NVENC".to_string(),
            )
        } else {
            (
                GpuApiKind::Cpu,
                "Generic Host".to_string(),
                VideoAccelKind::Software,
                AiAccelKind::CpuFallback,
                "Host · Software".to_string(),
            )
        };

        let caps = PlatformCapabilities {
            platform_name: std::env::consts::OS.to_string(),
            gpu_api,
            gpu_device_name,
            video_accel,
            ai_accel,
            audio_api: AudioApiKind::Null,
            zero_copy_gpu_interop: has_nv,
            ai_tracking_ready: false,
            summary_badge: badge,
        };
        Self {
            caps,
            media: CommonStandardMediaBackend::new(video_accel),
            audio: NullAudioBackend::new(),
        }
    }
}

impl PlatformRuntime for GenericPlatformRuntime {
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
