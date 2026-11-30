// SPDX-License-Identifier: LicenseRef-Proprietary
//! Availability on platforms without the Studio Core ML and Metal HDR pipeline.
use pano_core::{Error, ErrorCode, Result, domain};
use std::path::Path;
/// Marker for the unavailable HDR mapper.
pub struct HdrMapper;
impl HdrMapper {
    /// Configure an enhanced output when the native backend is available.
    pub fn set_output_view(&mut self, _: Option<pano_camera_dji::DisplayTarget>) -> Result<()> {
        Self::open(Path::new("")).map(|_| ())
    }
    /// Discard temporal history.
    pub fn reset(&mut self) {}
    /// Report that native HDR processing is unavailable on this platform.
    pub fn open(_: &Path) -> Result<Self> {
        Err(Error::new(
            domain::PLATFORM,
            ErrorCode::Unsupported,
            "HDR 增强需要 Apple Silicon 和 Metal",
        ))
    }
    /// Report the same capability through the host RGB entry point.
    pub fn render_rgb(&mut self, _: usize, _: usize, _: &mut [[f32; 3]]) -> Result<()> {
        Self::open(Path::new("")).map(|_| ())
    }
}
