// SPDX-License-Identifier: LicenseRef-Proprietary

//! 后台全景拼接导出任务调度。
//!
//! 在独立工作线程中调度核心拼接管线，并提供取消信号与进度回传。
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

/// 导出任务请求参数
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct ExportTaskConfig {
    pub input_path: String,
    pub output_path: String,
    pub resource_root: String,
    pub recipe_index: i32,
    pub high_precision: bool,
    pub horizon_correct: bool,
    pub stabilize: bool,
    pub achromatization: bool,
    pub output_width: usize,
    pub output_height: usize,
    pub bitrate: u32,
    pub max_frames: usize,
    pub overwrite: bool,
}

/// 导出进度事件
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct ProgressUpdate {
    pub current_frame: usize,
    pub total_frames: usize,
    pub progress_ratio: f32,
    pub fps: f32,
    pub status: String,
    pub is_finished: bool,
    pub error_message: Option<String>,
}

/// 后台导出任务句柄
pub struct ExportTaskHandle {
    cancel_flag: Arc<AtomicBool>,
    child_process: Arc<Mutex<Option<Child>>>,
}

impl ExportTaskHandle {
    /// 触发任务取消
    pub fn cancel(&self) {
        self.cancel_flag.store(true, Ordering::SeqCst);
        if let Ok(mut guard) = self.child_process.lock() {
            if let Some(mut child) = guard.take() {
                let _ = child.kill();
            }
        }
    }
}

/// 自动探测系统的 pano-export 二进制工具路径
fn locate_export_binary() -> Option<PathBuf> {
    if let Ok(current) = std::env::current_exe() {
        if let Some(parent) = current.parent() {
            let candidate = parent.join("pano-export");
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }

    let debug_path = PathBuf::from("target/debug/pano-export");
    if debug_path.is_file() {
        return Some(debug_path);
    }

    let release_path = PathBuf::from("target/release/pano-export");
    if release_path.is_file() {
        return Some(release_path);
    }

    None
}

/// 自动探测 DJI Studio 官方算法资源目录
fn resolve_resource_directory(configured: &str) -> Option<String> {
    if !configured.trim().is_empty() && Path::new(configured).is_dir() {
        return Some(configured.to_string());
    }

    let official_paths = [
        "/Applications/DJI Studio.app/Contents/Frameworks/DualStitcher.framework/Versions/A/Resources/Stitcher-Mac.bundle/case_00",
        "/Applications/DJI Studio.app/Contents/Resources/case_00",
    ];

    for path in official_paths {
        if Path::new(path).is_dir() {
            return Some(path.to_string());
        }
    }

    None
}

/// 启动异步全景导出任务
pub fn start_export_task<F>(config: ExportTaskConfig, on_progress: F) -> ExportTaskHandle
where
    F: Fn(ProgressUpdate) + Send + Sync + 'static,
{
    let cancel_flag = Arc::new(AtomicBool::new(false));
    let cancel_worker = Arc::clone(&cancel_flag);
    let child_holder = Arc::new(Mutex::new(None));
    let child_worker = Arc::clone(&child_holder);
    let progress_cb = Arc::new(on_progress);

    thread::spawn(move || {
        let start_time = Instant::now();

        // 1. 基础合法性校验
        if config.input_path.trim().is_empty() || !Path::new(&config.input_path).is_file() {
            progress_cb(ProgressUpdate {
                current_frame: 0,
                total_frames: 0,
                progress_ratio: 0.0,
                fps: 0.0,
                status: "导出失败：未指定有效的原始素材文件路径".to_string(),
                is_finished: true,
                error_message: Some("输入素材文件不存在".to_string()),
            });
            return;
        }

        // 2. 自动定位算法资源目录
        let resolved_resources = match resolve_resource_directory(&config.resource_root) {
            Some(res) => res,
            None => {
                progress_cb(ProgressUpdate {
                    current_frame: 0,
                    total_frames: 0,
                    progress_ratio: 0.0,
                    fps: 0.0,
                    status: "导出失败：未检测到 DJI Studio 算法资源目录 (Stitcher-Mac.bundle)"
                        .to_string(),
                    is_finished: true,
                    error_message: Some("未找到算法资源，请在左侧指定资源目录".to_string()),
                });
                return;
            }
        };

        // 3. 构建 pano-export 命令行调用
        let mut cmd = if let Some(bin_path) = locate_export_binary() {
            Command::new(bin_path)
        } else {
            let mut c = Command::new("cargo");
            c.args(["run", "-p", "pano-cli", "--bin", "pano-export", "--"]);
            c
        };

        cmd.arg(&config.input_path);
        cmd.arg(&config.output_path);
        cmd.arg("--resources");
        cmd.arg(&resolved_resources);

        if config.high_precision {
            cmd.arg("--high-precision");
        }
        if !config.achromatization {
            cmd.arg("--no-color-adjust");
        }
        if !config.horizon_correct {
            cmd.arg("--no-global-rotation");
        }

        cmd.arg("--output");
        cmd.arg(format!("{}x{}", config.output_width, config.output_height));

        cmd.arg("--bitrate");
        cmd.arg(config.bitrate.to_string());

        if config.overwrite {
            cmd.arg("--overwrite");
        }

        if config.max_frames > 0 {
            cmd.arg("--frames");
            cmd.arg(config.max_frames.to_string());
        }

        cmd.arg("--progress-every");
        cmd.arg("1");

        cmd.stdout(Stdio::piped());
        cmd.stderr(Stdio::piped());

        progress_cb(ProgressUpdate {
            current_frame: 0,
            total_frames: 100,
            progress_ratio: 0.0,
            fps: 0.0,
            status: "正在初始化全景拼接与硬件编码管线...".to_string(),
            is_finished: false,
            error_message: None,
        });

        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(e) => {
                progress_cb(ProgressUpdate {
                    current_frame: 0,
                    total_frames: 0,
                    progress_ratio: 0.0,
                    fps: 0.0,
                    status: format!("启动导出管线进程失败：{e}"),
                    is_finished: true,
                    error_message: Some(e.to_string()),
                });
                return;
            }
        };

        let stderr = child.stderr.take();
        if let Ok(mut guard) = child_worker.lock() {
            *guard = Some(child);
        }

        // 4. 读取实时进度流
        let mut total_frames = 1usize;
        let mut frames_done = 0usize;
        let mut last_report = Instant::now();
        let mut last_done = 0usize;
        let mut last_error_lines = Vec::new();

        if let Some(err_stream) = stderr {
            let reader = BufReader::new(err_stream);
            for line_res in reader.lines() {
                if cancel_worker.load(Ordering::Relaxed) {
                    break;
                }
                let Ok(line) = line_res else { continue };

                // 捕获格式：frame=X/Y
                if let Some(pos) = line.find("frame=") {
                    let part = &line[pos + 6..];
                    if let Some((done_str, tot_str)) = part.split_once('/') {
                        let cur: usize = done_str.trim().parse().unwrap_or(frames_done);
                        let tot: usize = tot_str.trim().parse().unwrap_or(total_frames);
                        frames_done = cur;
                        total_frames = tot.max(1);

                        let now = Instant::now();
                        let elapsed_sec = now.duration_since(last_report).as_secs_f32();
                        if elapsed_sec >= 0.1 || frames_done == total_frames {
                            let delta = frames_done.saturating_sub(last_done) as f32;
                            let current_fps = if elapsed_sec > 0.0 {
                                delta / elapsed_sec
                            } else {
                                0.0
                            };
                            last_report = now;
                            last_done = frames_done;

                            let ratio =
                                ((frames_done as f32) / (total_frames as f32)).clamp(0.0, 1.0);
                            progress_cb(ProgressUpdate {
                                current_frame: frames_done,
                                total_frames,
                                progress_ratio: ratio,
                                fps: current_fps,
                                status: format!("正在拼接编码全景帧 #{frames_done}/{total_frames}"),
                                is_finished: false,
                                error_message: None,
                            });
                        }
                    }
                } else if !line.trim().is_empty() {
                    last_error_lines.push(line);
                    if last_error_lines.len() > 10 {
                        last_error_lines.remove(0);
                    }
                }
            }
        }

        // 5. 等待任务结束并检查产物
        let mut exit_ok = false;
        if let Ok(mut guard) = child_worker.lock() {
            if let Some(mut c) = guard.take() {
                if let Ok(status) = c.wait() {
                    exit_ok = status.success();
                }
            }
        }

        if cancel_worker.load(Ordering::Relaxed) {
            progress_cb(ProgressUpdate {
                current_frame: frames_done,
                total_frames,
                progress_ratio: 0.0,
                fps: 0.0,
                status: "用户已取消导出任务".to_string(),
                is_finished: true,
                error_message: None,
            });
            return;
        }

        let out_path = Path::new(&config.output_path);
        let file_exists = out_path.is_file();
        let file_size = out_path.metadata().map(|m| m.len()).unwrap_or(0);

        if exit_ok && file_exists && file_size > 0 {
            let total_sec = start_time.elapsed().as_secs_f32();
            let avg_fps = if total_sec > 0.0 {
                (frames_done.max(1) as f32) / total_sec
            } else {
                0.0
            };
            let size_mb = file_size as f64 / (1024.0 * 1024.0);

            progress_cb(ProgressUpdate {
                current_frame: total_frames,
                total_frames,
                progress_ratio: 1.0,
                fps: avg_fps,
                status: format!(
                    "全景导出成功！已生成文件 ({size_mb:.1} MB)，用时 {total_sec:.1} 秒"
                ),
                is_finished: true,
                error_message: None,
            });
        } else {
            let err_text = if !last_error_lines.is_empty() {
                last_error_lines.join("; ")
            } else {
                "导出进程未正常写出视频文件".to_string()
            };

            progress_cb(ProgressUpdate {
                current_frame: frames_done,
                total_frames,
                progress_ratio: 0.0,
                fps: 0.0,
                status: format!("导出失败：{err_text}"),
                is_finished: true,
                error_message: Some(err_text),
            });
        }
    });

    ExportTaskHandle {
        cancel_flag,
        child_process: child_holder,
    }
}
