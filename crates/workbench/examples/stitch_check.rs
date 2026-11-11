// SPDX-License-Identifier: LicenseRef-Proprietary
#![allow(unreachable_pub, dead_code, clippy::all, clippy::pedantic)]

//! 用真实 OSV 素材渲染「真实几何」全景预览并导出 PNG，供与 DJI Studio 逐像素对齐比对。
//!
//! 这不是产品链路的一部分，只是一个离屏校验工具：它复用工作台的预览引擎
//! （其几何已改为真实 `build_panorama_remap`），把解码出的真实双目帧拼成等距柱状全景。
//!
//! 用法：
//! `cargo run -p pano-workbench --example stitch_check -- <输入.osv> <输出前缀> [帧号] [宽]`
//!
//! 会写出 `<输出前缀>.equirect.png` 与 `<输出前缀>.seam.png`（宽×宽/2）。

use std::error::Error;
use std::fs::File;
use std::io::BufWriter;

#[path = "../src/extractor.rs"]
mod extractor;

#[path = "../src/preview.rs"]
mod preview;

use pano_camera_dji::read_video_metadata;

fn write_png(
    path: &str,
    buffer: &slint::SharedPixelBuffer<slint::Rgb8Pixel>,
) -> Result<(), Box<dyn Error>> {
    let width = buffer.width();
    let height = buffer.height();
    let file = BufWriter::new(File::create(path)?);
    let mut encoder = png::Encoder::new(file, width, height);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header()?;
    let bytes: Vec<u8> = buffer.as_bytes().to_vec();
    writer.write_image_data(&bytes)?;
    eprintln!("已写出 {path}（{width}×{height}）");
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args().skip(1);
    let input = args.next().ok_or("缺少输入 OSV 路径")?;
    let prefix = args.next().ok_or("缺少输出前缀")?;
    let frame: usize = args.next().and_then(|s| s.parse().ok()).unwrap_or(0);
    let width: u32 = args.next().and_then(|s| s.parse().ok()).unwrap_or(1920);
    let height = width / 2;

    let path = std::path::Path::new(&input);
    let metadata = read_video_metadata(path)?;
    eprintln!(
        "素材：{} / schema={} / 标定={}",
        metadata.clip.product_name,
        metadata.product_schema,
        if metadata.calibration.is_some() {
            "有"
        } else {
            "无"
        }
    );

    let pair = extractor::VideoFrameExtractor::extract_sample_frame(path, frame)?
        .ok_or("未能从素材解码出双目帧")?;
    eprintln!(
        "解码帧 #{}：master {}×{} / slave {}×{}",
        pair.frame_index,
        pair.master.width,
        pair.master.height,
        pair.slave.width,
        pair.slave.height
    );

    let mut engine = preview::PreviewEngine::new(width, height);
    engine.set_decoded_frame(Some(pair));

    let options = preview::PreviewRenderOptions::default();

    let equirect = engine.render_preview_buffer(
        Some(&metadata),
        0.0,
        preview::PreviewMode::Equirectangular,
        frame,
        options,
    );
    write_png(&format!("{prefix}.equirect.png"), &equirect)?;

    let seam = engine.render_preview_buffer(
        Some(&metadata),
        0.0,
        preview::PreviewMode::SeamBlend,
        frame,
        options,
    );
    write_png(&format!("{prefix}.seam.png"), &seam)?;

    Ok(())
}
