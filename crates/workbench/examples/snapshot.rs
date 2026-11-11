// SPDX-License-Identifier: LicenseRef-Proprietary
#![allow(unreachable_pub)]

//! 离屏渲染工作台界面并保存为 PNG，用于界面走查。
//!
//! 用法：`cargo run -p pano-workbench --example snapshot -- <输出.png> [empty|loaded|exporting]`
//!
//! 使用 Slint 软件渲染器，不需要窗口系统或屏幕录制权限。

use std::error::Error;
use std::fs::File;
use std::io::BufWriter;
use std::rc::Rc;
use std::sync::Arc;

use slint::platform::software_renderer::{MinimalSoftwareWindow, RepaintBufferType};
use slint::platform::{Platform, PlatformError, WindowAdapter};
use slint::{ComponentHandle, PhysicalSize, Rgb8Pixel};

#[path = "../src/extractor.rs"]
#[allow(dead_code, clippy::all, clippy::pedantic)]
mod extractor;

#[path = "../src/preview.rs"]
#[allow(
    dead_code,
    clippy::all,
    clippy::pedantic,
    clippy::unused_self,
    clippy::cast_lossless,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
mod preview;

#[allow(
    missing_docs,
    unreachable_pub,
    clippy::all,
    clippy::pedantic,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    clippy::todo,
    clippy::unimplemented,
    clippy::mem_forget
)]
mod ui {
    slint::include_modules!();
}

use ui::{AppWindow, ExportProgress, MetadataInfo};

const WIDTH: u32 = 1360;
const HEIGHT: u32 = 880;

struct SnapshotPlatform {
    window: Rc<MinimalSoftwareWindow>,
}

impl Platform for SnapshotPlatform {
    fn create_window_adapter(&self) -> Result<Rc<dyn WindowAdapter>, PlatformError> {
        Ok(self.window.clone())
    }
}

#[allow(
    clippy::unwrap_used,
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]
fn build_synthetic_fisheye(
    width: u32,
    height: u32,
    is_master: bool,
) -> Arc<pano_contracts::P010Buffer> {
    let mut buf = pano_contracts::P010Buffer::allocate(width, height).unwrap();
    let cx = width as f32 * 0.5;
    let cy = height as f32 * 0.5;
    let radius = width as f32 * 0.44;

    for y in 0..height {
        for x in 0..width {
            let dx = x as f32 - cx;
            let dy = y as f32 - cy;
            let dist = (dx * dx + dy * dy).sqrt();

            let (r, g, b) = if dist <= radius {
                let norm_r = dist / radius;
                let theta = norm_r * (std::f32::consts::PI * 0.55);
                let (norm_x, norm_y) = if dist > 1e-6 {
                    (dx / dist, dy / dist)
                } else {
                    (0.0, 0.0)
                };

                let (px, py, pz) = if is_master {
                    (theta.sin() * norm_x, -theta.sin() * norm_y, theta.cos())
                } else {
                    (-theta.sin() * norm_x, -theta.sin() * norm_y, -theta.cos())
                };

                let altitude = py;
                let ground_factor = (altitude.max(-0.8) + 0.8) / 1.6;
                if altitude > 0.05 {
                    let sun = ((px - 0.3).powi(2) + (py - 0.6).powi(2) + (pz - 0.7).powi(2)).sqrt();
                    let sun_glow = (-sun * 4.0).exp() * 120.0;
                    let sky_blue = (40.0 + (1.0 - altitude) * 80.0 + sun_glow).min(255.0) as u8;
                    let sky_green = (90.0 + (1.0 - altitude) * 90.0 + sun_glow).min(255.0) as u8;
                    let sky_red =
                        (30.0 + (1.0 - altitude) * 50.0 + sun_glow * 1.2).min(255.0) as u8;
                    (sky_red, sky_green, sky_blue)
                } else if altitude > -0.05 {
                    let ridge = (px * 12.0).sin() * 0.02;
                    if altitude > ridge {
                        (45, 75, 115)
                    } else {
                        (35, 60, 40)
                    }
                } else {
                    let pattern = ((px * 25.0).sin() * (pz * 25.0).cos() > 0.0) as u8;
                    let grass_r = (25.0 + pattern as f32 * 15.0 + ground_factor * 20.0) as u8;
                    let grass_g = (65.0 + pattern as f32 * 25.0 + ground_factor * 30.0) as u8;
                    let grass_b = (30.0 + pattern as f32 * 10.0 + ground_factor * 15.0) as u8;
                    (grass_r, grass_g, grass_b)
                }
            } else if (dist - radius).abs() < 2.0 {
                (0x40, 0x48, 0x60)
            } else {
                (0x0a, 0x0a, 0x0e)
            };

            let rf = r as f32;
            let gf = g as f32;
            let bf = b as f32;
            let y_val = ((0.299 * rf + 0.587 * gf + 0.114 * bf) * (876.0 / 255.0) + 64.0)
                .clamp(64.0, 940.0) as u16;
            let cb_val = ((-0.1687 * rf - 0.3313 * gf + 0.5 * bf) * (896.0 / 255.0) + 512.0)
                .clamp(64.0, 960.0) as u16;
            let cr_val = ((0.5 * rf - 0.4187 * gf - 0.0813 * bf) * (896.0 / 255.0) + 512.0)
                .clamp(64.0, 960.0) as u16;

            let luma_idx = y as usize * width as usize + x as usize;
            buf.luma[luma_idx] = y_val << 6;

            if x % 2 == 0 && y % 2 == 0 {
                let chroma_idx = (y as usize / 2) * width as usize + x as usize;
                buf.chroma[chroma_idx] = cb_val << 6;
                buf.chroma[chroma_idx + 1] = cr_val << 6;
            }
        }
    }

    Arc::new(buf)
}

fn populate(app: &AppWindow, scene: &str) {
    let mut engine = preview::PreviewEngine::new(960, 480);
    if scene == "empty" {
        app.set_preview_image(engine.render_preview(
            None,
            0.0,
            preview::PreviewMode::Equirectangular,
            0,
            preview::PreviewRenderOptions::default(),
        ));
        return;
    }

    let master_p010 = build_synthetic_fisheye(960, 960, true);
    let slave_p010 = build_synthetic_fisheye(960, 960, false);
    engine.set_decoded_frame(Some(extractor::DecodedFramePair {
        master: master_p010,
        slave: slave_p010,
        presentation_time: pano_core::MediaTime::default(),
        frame_index: 420,
    }));

    app.set_input_path("/Volumes/Media/DJI_0042_OQ101.OSV".into());
    app.set_input_name("DJI_0042_OQ101.OSV".into());
    app.set_output_path("/Volumes/Media/DJI_0042_OQ101.stitched.mp4".into());
    app.set_output_name("DJI_0042_OQ101.stitched.mp4".into());
    app.set_metadata(MetadataInfo {
        product_name: "DJI Osmo 360".into(),
        dimensions: "3840 × 3840".into(),
        frame_rate: "29.97 FPS".into(),
        duration: "1798 采样".into(),
        imu_count: "35960 帧".into(),
        calib_status: "出厂双目光学标定已装载".into(),
        color_space: "Rec.709".into(),
        bit_depth: "10-bit P010".into(),
    });
    app.set_preview_max_frame(1797);
    app.set_preview_frame_index(420);
    app.set_panorama_yaw(24.0);

    let mut options = preview::PreviewRenderOptions {
        high_precision: true,
        horizon_correct: true,
        stabilize: true,
        achromatization: true,
    };

    if scene == "no_horizon" {
        options.horizon_correct = false;
        app.set_opt_horizon_correct(false);
    } else if scene == "no_achroma" {
        options.achromatization = false;
        app.set_opt_achromatization(false);
    } else if scene == "optical_flow" {
        options.high_precision = false;
        app.set_opt_high_precision(false);
    } else {
        app.set_opt_high_precision(true);
        app.set_opt_horizon_correct(true);
        app.set_opt_stabilize(true);
        app.set_opt_achromatization(true);
    }

    if scene == "dual" {
        app.set_preview_mode(1);
        app.set_preview_image(engine.render_preview(
            None,
            0.0,
            preview::PreviewMode::DualFisheye,
            420,
            options,
        ));
    } else if scene == "seam" {
        app.set_preview_mode(2);
        app.set_preview_image(engine.render_preview(
            None,
            24.0,
            preview::PreviewMode::SeamBlend,
            420,
            options,
        ));
    } else {
        app.set_preview_image(engine.render_preview(
            None,
            24.0,
            preview::PreviewMode::Equirectangular,
            420,
            options,
        ));
    }

    if scene == "playing" {
        app.set_is_playing(true);
        app.set_playback_fps(29.8);
    }

    if scene == "exporting" {
        app.set_export_state(ExportProgress {
            is_exporting: true,
            progress_ratio: 0.42,
            current_frame: 755,
            total_frames: 1798,
            fps: 23.6,
            status_text: "正在拼接编码帧 #755/1798".into(),
        });
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args().skip(1);
    let output = args.next().unwrap_or_else(|| "workbench.png".to_string());
    let scene = args.next().unwrap_or_else(|| "loaded".to_string());

    let window = MinimalSoftwareWindow::new(RepaintBufferType::NewBuffer);
    window.set_size(PhysicalSize::new(WIDTH, HEIGHT));
    slint::platform::set_platform(Box::new(SnapshotPlatform {
        window: window.clone(),
    }))
    .map_err(|e| format!("无法安装离屏平台：{e}"))?;

    let app = AppWindow::new()?;
    populate(&app, &scene);
    app.show()?;

    let mut buffer = vec![Rgb8Pixel::default(); (WIDTH * HEIGHT) as usize];
    // 布局与图片解码在首帧完成，渲染两次以确保拿到稳定画面。
    for _ in 0..2 {
        slint::platform::update_timers_and_animations();
        window.request_redraw();
        window.draw_if_needed(|renderer| {
            renderer.render(&mut buffer, WIDTH as usize);
        });
    }

    let file = BufWriter::new(File::create(&output)?);
    let mut encoder = png::Encoder::new(file, WIDTH, HEIGHT);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header()?;
    let bytes: Vec<u8> = buffer.iter().flat_map(|p| [p.r, p.g, p.b]).collect();
    writer.write_image_data(&bytes)?;
    eprintln!("已写出 {output}（场景：{scene}）");
    Ok(())
}
