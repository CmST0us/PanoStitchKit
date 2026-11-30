// SPDX-License-Identifier: LicenseRef-Proprietary

//! Resolve the color transform once per clip, before allocating render targets.

use std::path::Path;
use std::sync::OnceLock;

use pano_contracts::{ColorMatrix, ColorPrimaries, ColorRange, ColorSpec, TransferFunction};
use pano_core::{Error, ErrorCode, Result, domain};

use crate::{ColorMode, ColorTransferPreset, CubeLut3D};

const OSMO: &str = include_str!(
    "../../../resources/studio/filter/LUT/LOG_Osmo360_DLogM/DJI Osmo 360 D-Log M to Rec.709 V1.cube"
);
const AVATA: &str = include_str!(
    "../../../resources/studio/filter/LUT/LOG_Avata360_DLogM/DJI Avata 360 D-Log M to Rec.709 V1.cube"
);

/// Studio's full-strength D-Log M recovery table for the selected camera.
pub fn dlog_m_lut(avata: bool) -> Result<&'static CubeLut3D> {
    static OSMO_LUT: OnceLock<Result<CubeLut3D>> = OnceLock::new();
    static AVATA_LUT: OnceLock<Result<CubeLut3D>> = OnceLock::new();
    let (cell, text) = if avata {
        (&AVATA_LUT, AVATA)
    } else {
        (&OSMO_LUT, OSMO)
    };
    cell.get_or_init(|| CubeLut3D::parse_str(text))
        .as_ref()
        .map_err(Clone::clone)
}

/// Canonical LUTs shared by the identically calibrated Studio camera packages.
pub(crate) fn log_lut(preset: ColorTransferPreset) -> Result<&'static CubeLut3D> {
    const POCKET: &str = include_str!(
        "../../../resources/studio/filter/LUT/LOG_Pocket4P_DLog/DJI OSMO Pocket 4P D-Log to Rec.709 V1.0 size33.cube"
    );
    const MAVIC3: &str = include_str!(
        "../../../resources/studio/filter/LUT/LOG_Mavic3_DLog/DJI Mavic 3 D-Log to Rec.709 V1.cube"
    );
    const LOG2: &str = include_str!(
        "../../../resources/studio/filter/LUT/LOG_Pocket4P_DLog2/DJI OSMO Pocket 4P D-Log2 to Rec.709 V1.0 size65.cube"
    );
    static TABLES: [OnceLock<Result<CubeLut3D>>; 3] = [const { OnceLock::new() }; 3];
    let (index, text) = match preset {
        ColorTransferPreset::DLogToRec709 => (0, POCKET),
        ColorTransferPreset::Mavic3DLogToRec709 => (1, MAVIC3),
        ColorTransferPreset::DLog2ToRec709 => (2, LOG2),
        _ => return Err(invalid_display()),
    };
    TABLES[index]
        .get_or_init(|| {
            let mut cube = CubeLut3D::parse_str(text)?;
            cube.tetrahedral = true;
            // Studio's recovery filter interpolates a 64³ texture. Its nodes are sampled
            // tetrahedrally from each camera cube, including the 65³ D-Log 2 package.
            let size = 64;
            let mut table = Vec::with_capacity(size * size * size);
            for b in 0..size {
                for g in 0..size {
                    for r in 0..size {
                        table.push(cube.sample([r, g, b].map(|v| v as f32 / (size - 1) as f32)));
                    }
                }
            }
            Ok(CubeLut3D {
                size,
                table,
                tetrahedral: false,
                ..cube
            })
        })
        .as_ref()
        .map_err(Clone::clone)
}

/// Select the Mavic 3 family recovery package from the camera's product name.
pub fn uses_mavic3_dlog(product: &str) -> bool {
    let model = product.to_ascii_lowercase().replace([' ', '-'], "");
    model.trim_start_matches("dji").starts_with("mavic3")
}

impl ColorTransferPreset {
    /// Resolve an explicit or automatic camera recovery. Custom cube paths have no preset.
    pub fn for_clip(
        spec: &str,
        mode: Option<ColorMode>,
        source: ColorSpec,
        product: &str,
    ) -> Option<Self> {
        let preset = match spec.trim().to_ascii_lowercase().as_str() {
            "" | "none" | "off" => Some(ColorTransferPreset::None),
            "dlog-m" | "dlog_m" | "d-log-m" | "dlogm" => Some(ColorTransferPreset::DLogMToRec709),
            "dlog2" | "d-log2" | "d-log 2" => Some(ColorTransferPreset::DLog2ToRec709),
            "dlog-mavic3" => Some(ColorTransferPreset::Mavic3DLogToRec709),
            "dlog" | "d-log" => Some(ColorTransferPreset::DLogToRec709),
            "hlg" => Some(ColorTransferPreset::HlgToRec709),
            "pq" => Some(ColorTransferPreset::PqToRec709),
            "auto" => Some(match source.transfer {
                TransferFunction::Hlg => ColorTransferPreset::HlgToRec709,
                TransferFunction::Pq => ColorTransferPreset::PqToRec709,
                _ => ColorTransferPreset::from_color_mode(mode),
            }),
            _ => None,
        };
        match preset {
            Some(ColorTransferPreset::DLogToRec709) if uses_mavic3_dlog(product) => {
                Some(ColorTransferPreset::Mavic3DLogToRec709)
            }
            other => other,
        }
    }

    /// Whether Studio applies a standard D-Log recovery in its RGB-half working space.
    pub fn uses_log_working_rgb(self) -> bool {
        matches!(
            self,
            Self::DLogToRec709 | Self::Mavic3DLogToRec709 | Self::DLog2ToRec709
        )
    }
}

/// Workbench grade in its UI units (EV, percent, percent, kelvin).
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct ColorGrade {
    /// Exposure in stops.
    pub exposure: f32,
    /// Contrast in percent.
    pub contrast: f32,
    /// Saturation in percent.
    pub saturation: f32,
    /// White balance in kelvin.
    pub temperature: f32,
}
impl Default for ColorGrade {
    fn default() -> Self {
        Self {
            exposure: 0.,
            contrast: 0.,
            saturation: 0.,
            temperature: 5200.,
        }
    }
}
impl ColorGrade {
    /// Reject nonfinite and out-of-range settings before creating a render job.
    pub fn validate(self) -> Result<()> {
        if (-2.0..=2.0).contains(&self.exposure)
            && (-50.0..=50.0).contains(&self.contrast)
            && (-50.0..=50.0).contains(&self.saturation)
            && (3200.0..=7500.0).contains(&self.temperature)
        {
            return Ok(());
        }
        Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::InvalidArgument,
            "调色参数超出工作台范围",
        ))
    }
    fn apply(self, mut rgb: [f32; 3]) -> [f32; 3] {
        for c in &mut rgb {
            if self.exposure != 0.0 {
                let mut v = c.max(0.).powf(2.2) * self.exposure.exp2();
                if self.exposure > 0.0 {
                    let over = (v - 0.75).max(0.0);
                    v = v.min(0.75) + over / (1.0 + over * 0.85);
                }
                *c = v.clamp(0., 1.).powf(1. / 2.2);
            }
            *c = (*c - 0.5) * (1. + self.contrast / 100.) + 0.5;
        }
        let y = rgb[0] * 0.2126 + rgb[1] * 0.7152 + rgb[2] * 0.0722;
        let t = (self.temperature - 5200.) / 2300.;
        for (c, k) in rgb.iter_mut().zip([0.065, 0.012, -0.065]) {
            *c = (y + (*c - y) * (1. + self.saturation / 100.) + t * k).clamp(0., 1.);
        }
        rgb
    }
}

/// Pixel transform and matching encoded output description.
pub struct ColorPipeline {
    /// RGB transform, sampled in the source signal domain.
    pub lut: Option<CubeLut3D>,
    /// Color signaling and YCbCr encoding of the transformed pixels.
    pub output: ColorSpec,
    /// Studio uses a distinct HDR-to-SDR curve for software-decoded material.
    pub software_sdr: bool,
}

impl ColorPipeline {
    /// Resolve a recovery preset or custom cube, and apply the creative grade after recovery.
    /// A custom cube has no standardized output color metadata, so it preserves source signaling.
    pub fn resolve(
        spec: &str,
        mode: Option<ColorMode>,
        avata: bool,
        source: ColorSpec,
        grade: ColorGrade,
    ) -> Result<Self> {
        Self::resolve_for_clip(spec, mode, avata, source, grade, false)
    }

    /// Resolve the source decoder variant observed in the Studio project.
    pub fn resolve_for_clip(
        spec: &str,
        mode: Option<ColorMode>,
        avata: bool,
        source: ColorSpec,
        grade: ColorGrade,
        software_sdr: bool,
    ) -> Result<Self> {
        Self::resolve_for_camera(spec, mode, avata, source, grade, software_sdr, "")
    }

    /// Resolve a clip including its camera-specific D-Log calibration.
    pub fn resolve_for_camera(
        spec: &str,
        mode: Option<ColorMode>,
        avata: bool,
        source: ColorSpec,
        grade: ColorGrade,
        software_sdr: bool,
        product: &str,
    ) -> Result<Self> {
        grade.validate()?;
        let spec = spec.trim();
        let preset = ColorTransferPreset::for_clip(spec, mode, source, product);
        let mut lut = match preset {
            Some(ColorTransferPreset::None) => None,
            Some(ColorTransferPreset::DLogMToRec709) => Some(dlog_m_lut(avata)?.clone()),
            Some(ColorTransferPreset::HlgToRec709) => Some(
                project_lut(
                    DisplayTarget::Hlg,
                    DisplayTarget::Rec709,
                    HdrStyle::Accurate,
                    software_sdr,
                )?
                .clone(),
            ),
            Some(ColorTransferPreset::PqToRec709) => Some(
                project_lut(
                    DisplayTarget::Pq1000,
                    DisplayTarget::Rec709,
                    HdrStyle::Accurate,
                    software_sdr,
                )?
                .clone(),
            ),
            Some(log) => Some(log_lut(log)?.clone()),
            None => Some(CubeLut3D::load_file(Path::new(spec))?),
        };
        if grade != ColorGrade::default() {
            if lut.is_none() {
                lut = Some(CubeLut3D::from_preset(ColorTransferPreset::None, 33)?);
            }
            if let Some(table) = &mut lut {
                for entry in &mut table.table {
                    *entry = grade.apply(*entry);
                }
            }
        }
        let output = if preset.is_some_and(|p| p != ColorTransferPreset::None) {
            ColorSpec {
                primaries: ColorPrimaries::Bt709,
                transfer: TransferFunction::Bt709,
                matrix: ColorMatrix::Bt709,
                range: ColorRange::Limited,
            }
        } else {
            source
        };
        Ok(Self {
            lut,
            output,
            software_sdr,
        })
    }
}

/// Studio SDR-to-HDR project rendering style.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum HdrStyle {
    /// Frame-dependent neural enhancement on Apple Silicon.
    #[default]
    Bright,
    /// Studio's accurate static view.
    Accurate,
    /// Studio's professional static view.
    Professional,
}
impl HdrStyle {
    /// CLI spelling shared with the workbench.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bright => "bright",
            Self::Accurate => "accurate",
            Self::Professional => "professional",
        }
    }

    /// Bright SDR footage is processed by the neural model for every HDR destination.
    pub fn needs_neural(self, source: ColorSpec, target: DisplayTarget) -> bool {
        self == Self::Bright
            && matches!(
                DisplayTarget::from_signal(source),
                Ok(DisplayTarget::Rec709)
            )
            && target != DisplayTarget::Rec709
    }
}

/// Display and mastering target used by Studio's ACES 2.0 configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(u32)]
pub enum DisplayTarget {
    /// SDR Rec.709, 100 cd/m².
    #[default]
    Rec709,
    /// BT.2100 HLG, 1000 cd/m² reference.
    Hlg,
    /// BT.2100 PQ, 1000 cd/m² mastering target.
    Pq1000,
    /// BT.2100 PQ, 2000 cd/m² mastering target.
    Pq2000,
    /// BT.2100 PQ, 4000 cd/m² mastering target.
    Pq4000,
}
impl DisplayTarget {
    /// Stable CLI spelling.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Rec709 => "rec709",
            Self::Hlg => "hlg",
            Self::Pq1000 => "pq1000",
            Self::Pq2000 => "pq2000",
            Self::Pq4000 => "pq4000",
        }
    }

    /// Infer the input display from its signal tags, using the 1000-nit reference for PQ.
    pub fn from_signal(input: ColorSpec) -> Result<Self> {
        match (input.primaries, input.transfer) {
            (ColorPrimaries::Bt709, TransferFunction::Bt709) => Ok(Self::Rec709),
            (ColorPrimaries::Bt2020, TransferFunction::Hlg) => Ok(Self::Hlg),
            (ColorPrimaries::Bt2020, TransferFunction::Pq) => Ok(Self::Pq1000),
            _ => Err(invalid_display()),
        }
    }
    /// Corresponding encoded YCbCr signal.
    pub fn color(self) -> ColorSpec {
        use DisplayTarget::*;
        ColorSpec {
            primaries: if self == Rec709 {
                ColorPrimaries::Bt709
            } else {
                ColorPrimaries::Bt2020
            },
            transfer: match self {
                Rec709 => TransferFunction::Bt709,
                Hlg => TransferFunction::Hlg,
                _ => TransferFunction::Pq,
            },
            matrix: if self == Rec709 {
                ColorMatrix::Bt709
            } else {
                ColorMatrix::Bt2020Ncl
            },
            range: ColorRange::Limited,
        }
    }
}
fn invalid_display() -> Error {
    Error::new(
        domain::CONTRACTS,
        ErrorCode::Unsupported,
        "此色彩描述缺少对应的 Studio 显示变换",
    )
}

/// Read one baked display-to-display transform. Ordering matches the Studio resource extraction tool.
pub fn display_lut(source: DisplayTarget, target: DisplayTarget) -> Result<CubeLut3D> {
    if source == DisplayTarget::Rec709 && source == target {
        return CubeLut3D::from_preset(ColorTransferPreset::None, 33);
    }
    cached_display_lut(source, target).cloned()
}

pub(crate) fn cached_display_lut(
    source: DisplayTarget,
    target: DisplayTarget,
) -> Result<&'static CubeLut3D> {
    project_lut(source, target, HdrStyle::Accurate, false)
}

fn project_lut(
    source: DisplayTarget,
    target: DisplayTarget,
    style: HdrStyle,
    software_sdr: bool,
) -> Result<&'static CubeLut3D> {
    use DisplayTarget::*;
    static CACHE: [OnceLock<CubeLut3D>; 20] = [const { OnceLock::new() }; 20];
    const COUNT: usize = 33 * 33 * 33;
    const DATA: &[u8; 20 * COUNT * 6] =
        include_bytes!("../../../resources/studio/filter/ColorManagement/project_33.rgb16le");
    let index = if target == Rec709 {
        if source == Rec709 {
            return Err(invalid_display());
        }
        usize::from(software_sdr) * 2 + usize::from(source != Hlg)
    } else {
        let slot = match (source, style) {
            (Rec709, HdrStyle::Accurate) => 0,
            (Rec709, HdrStyle::Professional) => 1,
            (Rec709, HdrStyle::Bright) => return Err(invalid_display()),
            (Hlg, _) => 2,
            _ => 3,
        };
        4 + (target as usize - 1) * 4 + slot
    };
    let data = DATA
        .get(index * COUNT * 6..(index + 1) * COUNT * 6)
        .ok_or_else(invalid_display)?;
    Ok(CACHE[index].get_or_init(|| {
        let table = data
            .chunks_exact(6)
            .map(|p| {
                std::array::from_fn(|i| {
                    f32::from(u16::from_le_bytes([p[2 * i], p[2 * i + 1]])) / 65535.
                })
            })
            .collect();
        CubeLut3D {
            tetrahedral: target == DisplayTarget::Rec709,
            title: format!("Studio 1.2.41 {source:?} to {target:?} #{index}"),
            domain_min: [0.; 3],
            domain_max: [1.; 3],
            size: 33,
            table,
        }
    }))
}
impl ColorPipeline {
    /// Apply an output display transform after recovery and grading.
    pub fn to_display(self, target: DisplayTarget) -> Result<Self> {
        self.to_display_with_style(target, HdrStyle::Accurate)
    }

    /// Configure a static project view. Bright SDR requires frame-level processing.
    pub fn to_display_with_style(self, target: DisplayTarget, style: HdrStyle) -> Result<Self> {
        let source = DisplayTarget::from_signal(self.output)?;
        self.apply_view(source, target, style)
    }

    /// Render a known mastering view on another display (including 2000/4000-nit PQ previews).
    pub fn map_display(self, source: DisplayTarget, target: DisplayTarget) -> Result<Self> {
        self.apply_view(source, target, HdrStyle::Accurate)
    }

    fn apply_view(
        mut self,
        source: DisplayTarget,
        target: DisplayTarget,
        style: HdrStyle,
    ) -> Result<Self> {
        if (source, target) != (DisplayTarget::Rec709, DisplayTarget::Rec709) {
            let display = project_lut(source, target, style, self.software_sdr)?;
            if let Some(lut) = &mut self.lut {
                lut.tetrahedral |= display.tetrahedral;
                for rgb in &mut lut.table {
                    *rgb = display.sample(*rgb);
                }
            } else {
                self.lut = Some(display.clone());
            }
        }
        self.software_sdr = false;
        self.output = target.color();
        Ok(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn log_modes_select_the_standard_camera_package() -> Result<()> {
        let signal = DisplayTarget::Rec709.color();
        use ColorTransferPreset::{DLog2ToRec709, DLogToRec709, Mavic3DLogToRec709};
        for (name, mode, product, expected) in [
            (
                "auto",
                Some(ColorMode::DLog),
                "DJI Mavic 3 Classic",
                Mavic3DLogToRec709,
            ),
            ("dlog", None, "Mavic 3 Pro Cine", Mavic3DLogToRec709),
            ("dlog", None, "DJI Mavic 4 Pro", DLogToRec709),
            ("dlog", None, "", DLogToRec709),
            ("dlog-mavic3", None, "", Mavic3DLogToRec709),
            (
                "auto",
                Some(ColorMode::DLog2),
                "Osmo Pocket 4P",
                DLog2ToRec709,
            ),
            ("dlog2", None, "", DLog2ToRec709),
        ] {
            assert_eq!(
                ColorTransferPreset::for_clip(name, mode, signal, product),
                Some(expected)
            );
            let lut = log_lut(expected)?;
            assert_eq!(lut.size, 64);
            assert!(!lut.tetrahedral);
        }
        Ok(())
    }

    #[test]
    fn auto_recovers_from_the_camera_specific_official_cube_before_grading() -> Result<()> {
        let source = DisplayTarget::Rec709.color();
        let sample = [12. / 32., 10. / 32., 21. / 32.];
        for (avata, expected) in [
            (false, [0.403016, 0.215697, 0.793592]),
            (true, [0.38747197, 0.23971939, 0.7426845]),
        ] {
            let grade = ColorGrade {
                contrast: 18.,
                temperature: 5800.,
                ..Default::default()
            };
            let pipeline =
                ColorPipeline::resolve("auto", Some(ColorMode::DLogM), avata, source, grade)?;
            let mapped = pipeline
                .lut
                .ok_or_else(invalid_display)?
                .sample_trilinear(sample);
            let expected = grade.apply(expected);
            for (actual, expected) in mapped.into_iter().zip(expected) {
                assert!((actual - expected).abs() < 0.000002);
            }
            assert_eq!(source, pipeline.output);
        }
        Ok(())
    }

    #[test]
    fn project_views_match_independent_studio_patches() -> Result<()> {
        // 10-bit Y codes from the same tagged patch in the Studio 1.2.41 project exports.
        let cases = [
            (
                DisplayTarget::Rec709,
                0.5,
                DisplayTarget::Pq1000,
                HdrStyle::Accurate,
                409.,
            ),
            (
                DisplayTarget::Rec709,
                0.5,
                DisplayTarget::Pq1000,
                HdrStyle::Professional,
                406.,
            ),
            (
                DisplayTarget::Pq1000,
                0.70,
                DisplayTarget::Rec709,
                HdrStyle::Accurate,
                937.,
            ),
        ];
        for (source, level, target, style, expected) in cases {
            let table = project_lut(source, target, style, false)?;
            let [r, g, b] = table.sample([level; 3]);
            let (kr, kb) = if target == DisplayTarget::Rec709 {
                (0.2126, 0.0722)
            } else {
                (0.2627, 0.0593)
            };
            let y = 64. + 876. * (kr * r + (1. - kr - kb) * g + kb * b);
            assert!(
                (y - expected).abs() <= 3.,
                "{source:?} {style:?} {y} vs {expected}"
            );
        }
        Ok(())
    }

    #[test]
    fn keeps_full_range_pq_and_resolves_hdr_without_dji_metadata() -> Result<()> {
        let source = ColorSpec {
            range: ColorRange::Full,
            ..DisplayTarget::Pq1000.color()
        };
        let raw = ColorPipeline::resolve("none", None, false, source, Default::default())?;
        assert_eq!(raw.output, source);
        assert!(raw.lut.is_none());
        // Independent mid-gray patches encoded by Studio (10-bit legal luma).
        for (input, software, expected_y) in [
            (DisplayTarget::Hlg, false, 401.),
            (DisplayTarget::Pq1000, false, 695.),
            (DisplayTarget::Pq1000, true, 482.),
        ] {
            let converted = ColorPipeline::resolve_for_clip(
                "auto",
                None,
                false,
                input.color(),
                Default::default(),
                software,
            )?;
            assert_eq!(converted.output, DisplayTarget::Rec709.color());
            let rgb = converted
                .lut
                .ok_or_else(invalid_display)?
                .sample_trilinear([0.5; 3]);
            let y = 64. + 876. * (rgb[0] * 0.2126 + rgb[1] * 0.7152 + rgb[2] * 0.0722);
            assert!(
                (y - expected_y).abs() <= 3.,
                "{input:?} {software} {y} vs {expected_y}"
            );
        }
        Ok(())
    }
}
