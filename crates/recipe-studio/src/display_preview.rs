// SPDX-License-Identifier: LicenseRef-Proprietary
//! Apply the export transforms to an RGBA8 viewport on an SDR display.
use crate::hdr::HdrMapper;
use pano_camera_dji::{ColorPipeline, CubeLut3D, DisplayTarget};
use pano_contracts::ColorSpec;
use pano_core::{Error, ErrorCode, Result, domain};
use std::path::Path;

/// The final SDR preview table, including an optional HDR mastering view.
pub fn monitor_table(
    color: ColorPipeline,
    target: Option<DisplayTarget>,
) -> Result<Option<CubeLut3D>> {
    let signal = target.or_else(|| DisplayTarget::from_signal(color.output).ok());
    match signal {
        Some(source) if source != DisplayTarget::Rec709 => {
            Ok(color.map_display(source, DisplayTarget::Rec709)?.lut)
        }
        _ => Ok(color.lut),
    }
}

/// A frame-dependent HDR preview applies the grade before neural enhancement and soft-proofs PQ afterwards.
pub struct HdrPreview {
    mapper: HdrMapper,
    grade: Option<CubeLut3D>,
    display: CubeLut3D,
    previous: Option<u64>,
    rgb: Vec<[f32; 3]>,
}
impl HdrPreview {
    /// Create a separate temporal session for one clip on a Rec.709 monitor.
    pub fn new(root: &Path, color: ColorPipeline) -> Result<Self> {
        Self::for_display(root, color, None)
    }
    /// Preview a neural HDR project on its selected display.
    pub fn for_display(
        root: &Path,
        color: ColorPipeline,
        target: Option<DisplayTarget>,
    ) -> Result<Self> {
        if DisplayTarget::from_signal(color.output)? != DisplayTarget::Rec709 {
            return Err(Error::new(
                domain::CONTRACTS,
                ErrorCode::InvalidArgument,
                "HDR 增强需要 SDR 输入",
            ));
        }
        let mut mapper = HdrMapper::open(root)?;
        mapper.set_output_view(target)?;
        Ok(Self {
            mapper,
            grade: color.lut,
            display: pano_camera_dji::color_pipeline::display_lut(
                target.unwrap_or(DisplayTarget::Pq4000),
                DisplayTarget::Rec709,
            )?,
            previous: None,
            rgb: Vec::new(),
        })
    }
    /// Update the viewport in place. A seek starts a new temporal history.
    pub fn render(
        &mut self,
        width: usize,
        height: usize,
        frame: u64,
        rgba: &mut [u8],
    ) -> Result<()> {
        if width == 0
            || height == 0
            || width.checked_mul(height).and_then(|n| n.checked_mul(4)) != Some(rgba.len())
        {
            return Err(Error::new(
                domain::CONTRACTS,
                ErrorCode::InvalidArgument,
                "预览帧尺寸错误",
            ));
        }
        if self.previous.take().and_then(|i| i.checked_add(1)) != Some(frame) {
            self.mapper.reset();
        }
        self.rgb.clear();
        self.rgb.extend(rgba.chunks_exact(4).map(|p| {
            let rgb = [p[0], p[1], p[2]].map(|c| f32::from(c) / 255.);
            self.grade.as_ref().map_or(rgb, |lut| lut.sample(rgb))
        }));
        self.mapper.render_rgb(width, height, &mut self.rgb)?;
        for (p, rgb) in rgba.chunks_exact_mut(4).zip(&self.rgb) {
            let display = self.display.sample(*rgb);
            p[..3].copy_from_slice(&display.map(|c| (c.clamp(0., 1.) * 255.).round() as u8));
        }
        self.previous = Some(frame);
        Ok(())
    }
}

/// Transform used by the CLI viewport. The workbench can request source RGB for interactive grading.
pub enum PreviewColor {
    /// One static table, or an unchanged stream.
    Static(Option<CubeLut3D>),
    /// Frame-dependent enhancement.
    Hdr(Box<HdrPreview>),
}
impl PreviewColor {
    /// Configure the display path once for the sequence.
    pub fn new(
        root: &Path,
        lut: Option<&CubeLut3D>,
        signal: ColorSpec,
        target: Option<DisplayTarget>,
        hdr: bool,
        software_sdr: bool,
    ) -> Result<Self> {
        let color = ColorPipeline {
            lut: lut.cloned(),
            output: signal,
            software_sdr,
        };
        if hdr {
            Ok(Self::Hdr(Box::new(HdrPreview::for_display(
                root, color, target,
            )?)))
        } else {
            Ok(Self::Static(monitor_table(color, target)?))
        }
    }
    /// Apply the configured preview to a display-sized frame.
    pub fn render(
        &mut self,
        width: usize,
        height: usize,
        frame: u64,
        rgba: &mut [u8],
    ) -> Result<()> {
        match self {
            Self::Static(lut) => {
                if let Some(lut) = lut {
                    lut.apply_rgba8_in_place(rgba);
                }
                Ok(())
            }
            Self::Hdr(hdr) => hdr.render(width, height, frame, rgba),
        }
    }
}
