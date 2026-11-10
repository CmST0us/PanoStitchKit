// SPDX-License-Identifier: LicenseRef-Proprietary
#![allow(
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

//! PanoStitchKit 全景素材拼接工作台桌面应用。
//!
//! 基于 Rust 与 Slint UI 构建，提供单个 OSV 全景素材的精细化参数调优、
//! 传感器与相机元数据检视、全景交互式检视与全景视频导出功能。

mod export_task;
mod preview;

use export_task::{ExportTaskConfig, ExportTaskHandle, start_export_task};
use pano_camera_dji::VideoMetadata;
use pano_core::{Error, ErrorCode, Result, domain};
use preview::{PreviewEngine, PreviewMode};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

#[allow(
    missing_docs,
    unreachable_pub,
    clippy::all,
    clippy::pedantic,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable
)]
mod ui {
    slint::include_modules!();
}
use ui::*;

/// 工作台应用状态
struct WorkbenchState {
    input_path: Option<PathBuf>,
    output_path: Option<PathBuf>,
    metadata: Option<VideoMetadata>,
    preview_engine: PreviewEngine,
    active_export: Option<ExportTaskHandle>,
}

fn main() -> Result<()> {
    let app = AppWindow::new().map_err(|e| {
        Error::new(
            domain::PLATFORM,
            ErrorCode::DeviceLost,
            format!("无法创建 Slint 窗口：{e}"),
        )
    })?;

    let state = Arc::new(Mutex::new(WorkbenchState {
        input_path: None,
        output_path: None,
        metadata: None,
        preview_engine: PreviewEngine::new(960, 480),
        active_export: None,
    }));

    // 默认提供一幅空初始预览
    {
        let engine = PreviewEngine::new(960, 480);
        let init_img = engine.render_preview(None, 0.0, PreviewMode::Equirectangular, 0);
        app.set_preview_image(init_img);
    }

    // 1. 浏览输入文件
    {
        let app_weak = app.as_weak();
        let state_clone = Arc::clone(&state);
        app.on_browse_input_file(move || {
            let file = rfd::FileDialog::new()
                .set_title("选择 DJI 全景素材 (.OSV)")
                .add_filter("DJI 全景视频", &["osv", "OSV", "mp4", "MP4"])
                .pick_file();

            let Some(path) = file else { return };
            let path_str = path.to_string_lossy().to_string();

            let meta_res = {
                let guard = match state_clone.lock() {
                    Ok(g) => g,
                    Err(poisoned) => poisoned.into_inner(),
                };
                guard.preview_engine.load_metadata(&path)
            };

            let Some(ui) = app_weak.upgrade() else { return };
            ui.set_input_path(path_str.clone().into());

            // 自动推导默认输出路径
            let mut default_out = path.clone();
            default_out.set_extension("stitched.mp4");
            let out_str = default_out.to_string_lossy().to_string();
            ui.set_output_path(out_str.clone().into());

            match meta_res {
                Ok(meta) => {
                    let p_name = if meta.clip.product_name.is_empty() {
                        "DJI Action/Pano".to_string()
                    } else {
                        meta.clip.product_name.clone()
                    };
                    let dim_str = format!(
                        "{} × {}",
                        meta.clip.sensor_width.unwrap_or(3840),
                        meta.clip.sensor_height.unwrap_or(3840)
                    );
                    let imu_count = format!("{} 帧", meta.imu_frames.len());
                    let calib_str = if meta.calibration.is_some() {
                        "出厂双目光学标定已装载".to_string()
                    } else {
                        "未检测到标定数据".to_string()
                    };

                    ui.set_metadata(MetadataInfo {
                        product_name: p_name.into(),
                        dimensions: dim_str.into(),
                        frame_rate: "29.97 FPS".into(),
                        duration: format!("{} 采样", meta.sample_count).into(),
                        imu_count: imu_count.into(),
                        calib_status: calib_str.into(),
                        color_space: "Rec.709".into(),
                        bit_depth: "10-bit P010".into(),
                    });

                    let max_frame = meta.sample_count.saturating_sub(1) as i32;
                    ui.set_preview_max_frame(max_frame.max(1));

                    // 保存状态
                    let mut guard = match state_clone.lock() {
                        Ok(g) => g,
                        Err(poisoned) => poisoned.into_inner(),
                    };
                    guard.input_path = Some(path);
                    guard.output_path = Some(default_out);
                    guard.metadata = Some(meta);

                    // 触发首帧预览渲染
                    let initial_img = guard.preview_engine.render_preview(
                        guard.metadata.as_ref(),
                        0.0,
                        PreviewMode::Equirectangular,
                        0,
                    );
                    ui.set_preview_image(initial_img);
                }
                Err(e) => {
                    ui.set_metadata(MetadataInfo {
                        product_name: "元数据读取失败".into(),
                        dimensions: "--".into(),
                        frame_rate: "--".into(),
                        duration: "--".into(),
                        imu_count: "--".into(),
                        calib_status: format!("错误: {}", e.message()).into(),
                        color_space: "--".into(),
                        bit_depth: "--".into(),
                    });
                }
            }
        });
    }

    // 2. 浏览输出文件
    {
        let app_weak = app.as_weak();
        let state_clone = Arc::clone(&state);
        app.on_browse_output_file(move || {
            let file = rfd::FileDialog::new()
                .set_title("设置全景导出文件路径 (.mp4)")
                .add_filter("MP4 全景视频", &["mp4", "MP4"])
                .save_file();

            let Some(path) = file else { return };
            let path_str = path.to_string_lossy().to_string();

            if let Some(ui) = app_weak.upgrade() {
                ui.set_output_path(path_str.into());
            }

            let mut guard = match state_clone.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            guard.output_path = Some(path);
        });
    }

    // 3. 浏览算法资源目录
    {
        let app_weak = app.as_weak();
        app.on_browse_resource_dir(move || {
            let folder = rfd::FileDialog::new()
                .set_title("选择算法资源目录 (遮罩与标定数据)")
                .pick_folder();

            let Some(path) = folder else { return };
            let path_str = path.to_string_lossy().to_string();
            if let Some(ui) = app_weak.upgrade() {
                ui.set_resource_path(path_str.into());
            }
        });
    }

    // 4. 请求渲染视口预览
    {
        let app_weak = app.as_weak();
        let state_clone = Arc::clone(&state);
        app.on_request_render_preview(move |frame_idx, yaw, mode_idx| {
            let guard = match state_clone.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };

            let mode = PreviewMode::from_index(mode_idx);
            let img = guard.preview_engine.render_preview(
                guard.metadata.as_ref(),
                yaw,
                mode,
                frame_idx.max(0) as usize,
            );

            if let Some(ui) = app_weak.upgrade() {
                ui.set_preview_image(img);
            }
        });
    }

    // 5. 开始导出
    {
        let app_weak = app.as_weak();
        let state_clone = Arc::clone(&state);
        app.on_start_export(move || {
            let Some(ui) = app_weak.upgrade() else { return };

            let in_path = ui.get_input_path().to_string();
            let out_path = ui.get_output_path().to_string();
            let res_path = ui.get_resource_path().to_string();

            if in_path.is_empty() || out_path.is_empty() {
                return;
            }

            let res_idx = ui.get_output_resolution_index();
            let (out_w, out_h) = if res_idx == 1 {
                (3840usize, 1920usize)
            } else {
                (7680usize, 3840usize)
            };

            let config = ExportTaskConfig {
                input_path: in_path,
                output_path: out_path,
                resource_root: res_path,
                recipe_index: ui.get_selected_recipe_index(),
                color_adjust: ui.get_opt_color_adjust(),
                global_rotation: ui.get_opt_global_rotation(),
                ai_flow: ui.get_opt_ai_flow(),
                seam_width: ui.get_opt_seam_width() as usize,
                output_width: out_w,
                output_height: out_h,
                bitrate: (ui.get_target_bitrate_mbps() as u32).saturating_mul(1_000_000),
                max_frames: ui.get_max_frames() as usize,
                overwrite: ui.get_opt_overwrite(),
            };

            ui.set_export_state(ExportProgress {
                is_exporting: true,
                progress_ratio: 0.0,
                current_frame: 0,
                total_frames: 100,
                fps: 0.0,
                status_text: "正在启动导出任务...".into(),
            });

            let ui_handle = app_weak.clone();
            let task_handle = start_export_task(config, move |event| {
                let ui_weak = ui_handle.clone();
                let _ = slint::invoke_from_event_loop(move || {
                    let Some(ui) = ui_weak.upgrade() else { return };
                    ui.set_export_state(ExportProgress {
                        is_exporting: !event.is_finished,
                        progress_ratio: event.progress_ratio,
                        current_frame: event.current_frame as i32,
                        total_frames: event.total_frames as i32,
                        fps: event.fps,
                        status_text: event.status.into(),
                    });
                });
            });

            let mut guard = match state_clone.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            guard.active_export = Some(task_handle);
        });
    }

    // 6. 取消导出
    {
        let state_clone = Arc::clone(&state);
        app.on_cancel_export(move || {
            let mut guard = match state_clone.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            if let Some(active) = guard.active_export.take() {
                active.cancel();
            }
        });
    }

    app.run().map_err(|e| {
        Error::new(
            domain::PLATFORM,
            ErrorCode::DeviceLost,
            format!("Slint 运行循环退出异常：{e}"),
        )
    })
}
