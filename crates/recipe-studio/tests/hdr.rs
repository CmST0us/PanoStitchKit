// SPDX-License-Identifier: LicenseRef-Proprietary
//! Reference pixels from Studio 1.2.41 for a sequence containing a cut.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]
use pano_core::{
    Result,
    half::{decode_binary16 as decode, encode_binary16 as encode},
};
use pano_recipe_studio::hdr::HdrMapper;
use std::path::Path;

#[test]
fn matches_studio_hdr_1241_across_a_scene_cut() -> Result<()> {
    let mut hdr =
        HdrMapper::open(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../resources/studio"))?;
    let samples = include_bytes!("fixtures/hdr_1241_pq.f16le");
    let mut reference = samples
        .chunks_exact(2)
        .map(|x| decode(u16::from_le_bytes([x[0], x[1]])));
    for frame in 0..3 {
        let mut pixels = Vec::new();
        for y in 0..80 {
            for x in 0..144 {
                let a = if frame < 2 {
                    f64::from(x + 1 + frame) / 150.
                } else {
                    0.05
                };
                let b = if frame < 2 {
                    f64::from(y + 1) / 83.
                } else {
                    0.08
                };
                let c = if frame < 2 {
                    (a + 0.012) * f64::from(y + 2) / 83.
                } else {
                    0.02
                };
                pixels.push([a, b, c, 1.].map(|v| encode(v as f32)));
            }
        }
        hdr.render_half(144, 80, &mut pixels)?;
        let mut max = 0.0_f32;
        for p in pixels.iter().step_by(53).chain(pixels.last()) {
            for c in &p[..3] {
                let expected = reference.next().unwrap_or(f32::NAN);
                assert!(expected.is_finite());
                max = max.max((decode(*c) - expected).abs());
            }
        }
        assert!(max <= 0.0006, "frame {frame}: largest PQ code error {max}");
    }
    assert!(reference.next().is_none());
    Ok(())
}
