// SPDX-License-Identifier: LicenseRef-Proprietary
#![allow(
    clippy::doc_markdown,
    clippy::struct_excessive_bools,
    clippy::fn_params_excessive_bools,
    clippy::missing_errors_doc
)]

//! CutIt 平台抽象层（Platform Abstraction Layer, PAL）。
//!
//! 严格隔离底层硬件与操作系统专用 API（macOS Metal / VideoToolbox / CoreML ANE / CoreAudio，
//! 以及未来 Linux/Windows 的 Vulkan / Direct3D 12 / CUDA / NVDEC / NVENC / MediaFoundation /
//! VAAPI / WASAPI / PipeWire）。
//!
//! 上层应用（`cutit-engine` 与 `apps/cutit`）仅允许依赖本 crate 导出的平台无关 trait 与值类型，
//! 禁止直接触碰任何供应商或操作系统硬件框架。

mod backends;
mod media_common;
pub mod traits;
pub mod types;

pub use traits::{
    AudioOutputBackend, ExportBackend, PanoBackend, PlatformRuntime, StandardMediaBackend,
    StandardVideoSession,
};
pub use types::{
    AiAccelKind, AudioApiKind, DecodedFrame, ExportJobSpec, ExportProgress, FrameSourceKind,
    GpuApiKind, GpuPixelFormat, GpuSurfaceHandle, HISTOGRAM_BINS, IMU_CURVE_POINTS, MediaKind,
    MediaProbe, PalError, PalResult, PanoDetectedSubject, PanoHistogram, PanoKeyframe,
    PanoPlaybackSnapshot, PanoStitchConfig, PanoSubjectBox, PanoSubjectRequest, PanoSubjectState,
    PanoVelocityState, PanoViewportCamera, PlatformCapabilities, VideoAccelKind, WaveformPeaks,
};

/// 根据当前编译目标与运行时硬件探测创建默认平台运行时实例。
///
/// - macOS (Apple Silicon / Intel): 启用 Metal + VideoToolbox + CoreML ANE + CoreAudio 专用实现；
/// - Linux / Windows / 其他平台: 自动选择对应扩展后端（NVIDIA CUDA / Vulkan / D3D12 / 通用回退）。
#[must_use]
pub fn create_platform_runtime() -> Box<dyn PlatformRuntime> {
    backends::create_default_runtime()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn platform_runtime_reports_honest_capabilities() {
        let rt = create_platform_runtime();
        let caps = rt.capabilities();
        assert_ne!(caps.platform_name, "");
        assert_ne!(caps.summary_badge, "");
        #[cfg(target_vendor = "apple")]
        {
            assert_eq!(caps.gpu_api, GpuApiKind::Metal);
            assert_eq!(caps.video_accel, VideoAccelKind::VideoToolbox);
            assert_eq!(caps.audio_api, AudioApiKind::CoreAudio);
        }
    }
}
