// SPDX-License-Identifier: LicenseRef-Proprietary
#![allow(unreachable_pub, dead_code, clippy::all, clippy::pedantic)]

//! 离屏测量真实帧的预览准备与视角重绘，输出像素 hash 供优化前后核对。
//! `cargo run --release -p pano-workbench --example preview_bench -- <输入.osv>`

use std::{error::Error, path::Path, time::Instant};

#[path = "../src/extractor.rs"]
mod extractor;
#[path = "../src/preview.rs"]
mod preview;

fn main() -> Result<(), Box<dyn Error>> {
    let input = std::env::args().nth(1).ok_or("缺少 OSV 路径")?;
    let path = Path::new(&input);
    let metadata = pano_camera_dji::read_video_metadata(path)?;
    let pair =
        extractor::VideoFrameExtractor::extract_sample_frame(path, 0)?.ok_or("没有解码帧")?;
    let mut engine = preview::PreviewEngine::new(1280, 640);
    let start = Instant::now();
    engine.set_decoded_frame(Some(pair));
    eprintln!("prepare_ms={:.3}", start.elapsed().as_secs_f64() * 1000.0);
    for mode in [
        preview::PreviewMode::Perspective,
        preview::PreviewMode::Equirectangular,
        preview::PreviewMode::Undistort,
    ] {
        let options = preview::PreviewRenderOptions::default();
        let _ = engine.render_preview_buffer(Some(&metadata), 0.0, mode, 0, options);
        let mut elapsed = 0.0;
        let mut hash = 0xcbf2_9ce4_8422_2325_u64;
        for i in 0..12 {
            let start = Instant::now();
            let image =
                engine.render_preview_buffer(Some(&metadata), i as f32 * 3.0, mode, 0, options);
            elapsed += start.elapsed().as_secs_f64();
            for byte in image.as_bytes() {
                hash = (hash ^ u64::from(*byte)).wrapping_mul(0x100_0000_01b3);
            }
        }
        eprintln!(
            "{mode:?}\tmean_ms={:.3}\thash={hash:016x}",
            elapsed * 1000.0 / 12.0
        );
    }
    Ok(())
}
