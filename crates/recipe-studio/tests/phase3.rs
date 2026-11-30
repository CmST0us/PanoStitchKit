// SPDX-License-Identifier: LicenseRef-Proprietary

//! DJI Studio 1.2.41 (34717) 在 M4 上生成的接缝参考样本。

#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

use std::path::Path;

use pano_contracts::{ChannelOrder, ImageDescriptor, Rect, SampleType};
use pano_core::Result;
use pano_provider_host::ImageBuffer;
use pano_recipe_studio::phase3::Phase3Stitcher;

const WIDTH: usize = 1920;
const HEIGHT: usize = 192;
const COLS: usize = 64;
const ROWS: usize = 24;
const REFERENCE: &[u8; 2 * 3 * COLS * ROWS * 4] = include_bytes!("fixtures/phase3_1241_bgra.bin");

fn eye(frame: usize, lens: usize) -> Result<ImageBuffer> {
    let mut image = ImageBuffer::allocate(ImageDescriptor {
        width: WIDTH as u32,
        height: HEIGHT as u32,
        channels: ChannelOrder::Bgra,
        sample: SampleType::Unorm8,
        bits_per_sample: 8,
        has_alpha: true,
        valid_region: Rect {
            x: 0,
            y: 0,
            width: WIDTH as u32,
            height: HEIGHT as u32,
        },
        ..Default::default()
    })?;
    for (i, pixel) in image.pixels.chunks_exact_mut(4).enumerate() {
        let (x, y) = (i % WIDTH, i / WIDTH);
        for (c, value) in pixel[..3].iter_mut().enumerate() {
            let shifted = x + lens * (5 + y / 12) + frame * 4;
            *value = ((shifted / (c + 3) + y * (c + 1) + c * 17 + lens * 22) % 256) as u8;
        }
        let valid = if lens == 0 {
            y < HEIGHT * 9 / 10
        } else {
            y > HEIGHT / 10
        };
        pixel[3] = if valid { 255 } else { 0 };
    }
    Ok(image)
}

#[test]
fn layered_seams_match_studio_across_frames_and_reset() -> Result<()> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../resources/studio");
    let mut stitcher = Phase3Stitcher::open(&root)?;
    let mut first_frame = Vec::new();
    for compensate in [false, true] {
        stitcher.reset();
        for frame in 0..3 {
            let (upper, lower) = (eye(frame, 0)?, eye(frame, 1)?);
            let output = stitcher.stitch(&upper.span(), &lower.span(), compensate)?;
            for row in 0..ROWS {
                let y = row * (HEIGHT - 1) / (ROWS - 1);
                for col in 0..COLS {
                    let x = col * (WIDTH - 1) / (COLS - 1);
                    let offset = (y * WIDTH + x) * 4;
                    let reference =
                        (((usize::from(compensate) * 3 + frame) * ROWS + row) * COLS + col) * 4;
                    for channel in 0..4 {
                        assert!(
                            output.pixels[offset + channel]
                                .abs_diff(REFERENCE[reference + channel])
                                <= u8::from(channel < 3),
                            "frame={frame} compensate={compensate} x={x} y={y} channel={channel}"
                        );
                    }
                }
            }
            let transition = stitcher.take_transition();
            assert_eq!(transition.is_some(), compensate);
            if let Some(tables) = transition.filter(|_| frame == 0) {
                assert_eq!(tables.ext_alpha_height, 160);
                let reference = include_bytes!("fixtures/phase3_1241_edges.f32le");
                for (i, word) in reference.chunks_exact(4).enumerate() {
                    let expected = f32::from_le_bytes([word[0], word[1], word[2], word[3]]);
                    let x = (i / 3 % COLS) * (WIDTH - 1) / (COLS - 1);
                    let band = i / (3 * COLS);
                    assert!((tables.factors[band * 3 + i % 3][x] - expected).abs() < 1.0e-4);
                }
                first_frame = output.pixels;
            }
        }
    }
    let (upper, lower) = (eye(0, 0)?, eye(0, 1)?);
    let mut truncated = upper.span();
    truncated.data = &truncated.data[..4];
    assert!(stitcher.stitch(&truncated, &lower.span(), true).is_err());
    assert_eq!(
        stitcher.stitch(&upper.span(), &lower.span(), true)?.pixels,
        first_frame
    );
    Ok(())
}
