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
mod extractor;
mod player;
mod preview;

use export_task::{ExportTaskConfig, ExportTaskHandle, start_export_task};
use pano_camera_dji::VideoMetadata;
use pano_core::{Error, ErrorCode, Result, domain};
use preview::{PreviewEngine, PreviewMode, PreviewRenderOptions};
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
    active_export: Option<ExportTaskHandle>,
}

/// 把秒数格式化为可读时长（分秒或秒）。
fn format_duration(secs: f64) -> String {
    if secs >= 60.0 {
        let minutes = (secs / 60.0).floor() as u64;
        let rest = secs - (minutes as f64) * 60.0;
        format!("{minutes} 分 {rest:.1} 秒")
    } else {
        format!("{secs:.1} 秒")
    }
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
        active_export: None,
    }));

    let preview_engine = Arc::new(Mutex::new(PreviewEngine::new(960, 480)));
    let player = Arc::new(player::start_playback_engine(
        app.as_weak(),
        Arc::clone(&preview_engine),
    ));

    // 默认提供一幅空初始预览
    {
        let mut engine = PreviewEngine::new(960, 480);
        let init_img = engine.render_preview(
            None,
            0.0,
            PreviewMode::Equirectangular,
            0,
            PreviewRenderOptions::default(),
        );
        app.set_preview_image(init_img);
    }

    // 1. 浏览输入文件
    {
        let app_weak = app.as_weak();
        let state_clone = Arc::clone(&state);
        let preview_engine_clone = Arc::clone(&preview_engine);
        let player_clone = Arc::clone(&player);

        app.on_browse_input_file(move || {
            let file = rfd::FileDialog::new()
                .set_title("选择 DJI 全景素材 (.OSV)")
                .add_filter("DJI 全景视频", &["osv", "OSV", "mp4", "MP4"])
                .pick_file();

            let Some(path) = file else { return };
            let path_str = path.to_string_lossy().to_string();

            let meta_res = {
                let guard = match preview_engine_clone.lock() {
                    Ok(g) => g,
                    Err(poisoned) => poisoned.into_inner(),
                };
                guard.load_metadata(&path)
            };

            let Some(ui) = app_weak.upgrade() else { return };
            ui.set_input_path(path_str.clone().into());
            let in_name = path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or(&path_str);
            ui.set_input_name(in_name.into());

            // 自动推导默认输出路径
            let mut default_out = path.clone();
            default_out.set_extension("stitched.mp4");
            let out_str = default_out.to_string_lossy().to_string();
            ui.set_output_path(out_str.clone().into());
            let out_name = default_out
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or(&out_str);
            ui.set_output_name(out_name.into());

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

                    // 真实帧率（来自元数据 sensor_frame_rate），缺失显示 "--"，不硬编码。
                    let fps = meta.clip.sensor_frame_rate;
                    let frame_rate = match fps {
                        Some(f) if f > 0.0 => format!("{f:.2} FPS"),
                        _ => "--".to_string(),
                    };
                    // 真实时长 = 视频帧数 / 帧率（每视频帧恰有一条 IMU 帧）。
                    let duration = match fps {
                        Some(f) if f > 0.0 => {
                            format_duration(meta.imu_frames.len() as f64 / f64::from(f))
                        }
                        _ => format!("{} 帧", meta.imu_frames.len()),
                    };
                    // 真实色彩域与位深（探测容器流信息），无法取得显示 "--"，不凭空填充。
                    let (color_space, bit_depth) = extractor::probe_color_info(&path);

                    ui.set_metadata(MetadataInfo {
                        product_name: p_name.into(),
                        dimensions: dim_str.into(),
                        frame_rate: frame_rate.into(),
                        duration: duration.into(),
                        imu_count: imu_count.into(),
                        calib_status: calib_str.into(),
                        color_space: color_space.into(),
                        bit_depth: bit_depth.into(),
                    });

                    // 帧号范围用真实视频帧数（与播放器 max_frames、导出 frame_count 同源），
                    // 而非元数据样本总数（两轨合计约 2x），否则时间轴上半区是死区。
                    let max_frame = meta.imu_frames.len().saturating_sub(1) as i32;
                    ui.set_preview_max_frame(max_frame.max(1));

                    // 保存状态
                    let mut guard = match state_clone.lock() {
                        Ok(g) => g,
                        Err(poisoned) => poisoned.into_inner(),
                    };
                    guard.input_path = Some(path.clone());
                    guard.output_path = Some(default_out);
                    guard.metadata = Some(meta.clone());
                    drop(guard);

                    // 装载/首帧解算期间点亮加载遮罩（帧落地后由 render_and_push 熄灭）。
                    ui.set_is_preview_loading(true);
                    // 通知播放器装载该素材源并即时就绪
                    player_clone.load_source(path, meta);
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
                    // 坏素材：回退已被更新的输入/输出路径与状态，清空预览回诚实占位，
                    // 熄灭 READY 绿标并禁用导出按钮，避免在新文件名下冒充旧素材。
                    ui.set_input_path("".into());
                    ui.set_input_name("".into());
                    ui.set_output_path("".into());
                    ui.set_output_name("".into());
                    ui.set_preview_max_frame(1);
                    ui.set_is_preview_loading(false);
                    let mut guard = match state_clone.lock() {
                        Ok(g) => g,
                        Err(poisoned) => poisoned.into_inner(),
                    };
                    guard.input_path = None;
                    guard.output_path = None;
                    guard.metadata = None;
                    drop(guard);
                    player_clone.clear_source();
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
                let out_name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
                ui.set_output_name(out_name.into());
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

    // 4. 实时播放控制
    {
        let player_clone = Arc::clone(&player);
        app.on_toggle_playback(move || {
            player_clone.toggle();
        });
    }

    // 5. 关键帧跳转定位
    {
        let player_clone = Arc::clone(&player);
        app.on_seek_frame(move |frame| {
            player_clone.seek(frame.max(0) as usize);
        });
    }

    // 6. 请求渲染视口预览 (平移视角 Yaw 或检视模式)
    {
        let player_clone = Arc::clone(&player);
        let preview_engine_clone = Arc::clone(&preview_engine);
        let state_clone = Arc::clone(&state);
        let app_weak = app.as_weak();

        app.on_request_render_preview(move |frame_idx, yaw, mode_idx| {
            player_clone.set_yaw(yaw);
            player_clone.set_mode(mode_idx);

            let Some(ui) = app_weak.upgrade() else { return };
            let options = PreviewRenderOptions {
                high_precision: ui.get_opt_high_precision(),
                horizon_correct: ui.get_opt_horizon_correct(),
                stabilize: ui.get_opt_stabilize(),
                achromatization: ui.get_opt_achromatization(),
                pitch_deg: ui.get_panorama_pitch(),
                fov_deg: ui.get_panorama_fov(),
                undistort_slave: ui.get_undistort_slave(),
                undistort: ui.get_player_undistort(),
            };
            // 同步俯仰/视场角给后台播放器，使播放中拖动环顾、滚轮缩放也即时生效。
            player_clone.set_options(options);

            // 若当前未播放，立即触发视口重绘以获得平滑即时拖动响应
            if !player_clone.is_playing() {
                let mut guard = match preview_engine_clone.lock() {
                    Ok(g) => g,
                    Err(poisoned) => poisoned.into_inner(),
                };
                let st = match state_clone.lock() {
                    Ok(g) => g,
                    Err(poisoned) => poisoned.into_inner(),
                };
                let mode = PreviewMode::from_index(mode_idx);
                let img = guard.render_preview(
                    st.metadata.as_ref(),
                    yaw,
                    mode,
                    frame_idx.max(0) as usize,
                    options,
                );
                ui.set_preview_image(img);
            }
        });
    }

    // 7. 左边栏拼接管线选项实时联动
    {
        let player_clone = Arc::clone(&player);
        let preview_engine_clone = Arc::clone(&preview_engine);
        let state_clone = Arc::clone(&state);
        let app_weak = app.as_weak();

        app.on_update_pipeline_options(move || {
            let Some(ui) = app_weak.upgrade() else { return };
            let options = PreviewRenderOptions {
                high_precision: ui.get_opt_high_precision(),
                horizon_correct: ui.get_opt_horizon_correct(),
                stabilize: ui.get_opt_stabilize(),
                achromatization: ui.get_opt_achromatization(),
                pitch_deg: ui.get_panorama_pitch(),
                fov_deg: ui.get_panorama_fov(),
                undistort_slave: ui.get_undistort_slave(),
                undistort: ui.get_player_undistort(),
            };

            // 同步给后台实时播放调度器
            player_clone.set_options(options);

            // 若当前未处于播放中，立即重新计算并刷新当前视口静止画面
            if !player_clone.is_playing() {
                let mut guard = match preview_engine_clone.lock() {
                    Ok(g) => g,
                    Err(poisoned) => poisoned.into_inner(),
                };
                let st = match state_clone.lock() {
                    Ok(g) => g,
                    Err(poisoned) => poisoned.into_inner(),
                };
                let yaw = ui.get_panorama_yaw();
                let mode = PreviewMode::from_index(ui.get_preview_mode());
                let frame_idx = ui.get_preview_frame_index().max(0) as usize;
                let img = guard.render_preview(st.metadata.as_ref(), yaw, mode, frame_idx, options);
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
                high_precision: ui.get_opt_high_precision(),
                horizon_correct: ui.get_opt_horizon_correct(),
                stabilize: ui.get_opt_stabilize(),
                achromatization: ui.get_opt_achromatization(),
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
