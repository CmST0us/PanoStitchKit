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
#[derive(Debug, Clone, PartialEq, Eq)]
#[allow(dead_code)]
pub struct ExportTaskConfig {
    pub input_path: String,
    pub output_path: String,
    pub resource_root: String,
    pub recipe_index: i32,
    pub high_precision: bool,
    pub ai_flow: bool,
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
    worker: Option<thread::JoinHandle<()>>,
}

impl ExportTaskHandle {
    /// 触发任务取消
    ///
    /// 置位取消标志并 kill 子进程，但**保留**子进程句柄在 mutex 中，由工作线程
    /// `wait()` 回收，避免留下僵尸进程。启动竞态窗口（子进程尚未存入）由工作线程
    /// 在 spawn 前后检查标志兜底。
    pub fn cancel(&self) {
        self.cancel_flag.store(true, Ordering::SeqCst);
        if let Ok(mut guard) = self.child_process.lock() {
            if let Some(child) = guard.as_mut() {
                let _ = child.kill();
            }
        }
    }
}

impl Drop for ExportTaskHandle {
    fn drop(&mut self) {
        self.cancel();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

/// 自动探测系统的 pano-export 二进制工具路径
fn locate_export_binary() -> Option<PathBuf> {
    if let Ok(exe) = std::env::current_exe()
        && let Some(parent) = exe.parent()
    {
        let sibling = parent.join("pano-export");
        if sibling.is_file() {
            return Some(sibling);
        }
        // Cargo may place harnesses in <profile>/deps or <profile>/build/<crate>/<hash>/out.
        if let Some(profile) = parent
            .ancestors()
            .find(|p| p.ends_with("deps") || p.ends_with("build"))
            .and_then(Path::parent)
        {
            let candidate = profile.join("pano-export");
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    for profile in ["release", "debug"] {
        let candidate = Path::new("target").join(profile).join("pano-export");
        if candidate.is_file() {
            return Some(candidate);
        }
    }

    None
}

/// 判断一个目录是否为算法资源包根：必须同时含 `Stitcher-Mac.bundle/case_00`
/// 与 `ml_fis.framework/Resources`（`resolve_studio1211_resources` 期望的布局）。
fn is_resource_root(path: &Path) -> bool {
    path.join("Stitcher-Mac.bundle/case_00/remap_0.bin")
        .is_file()
        && path.join("ml_fis.framework/Resources").is_dir()
}

/// 把找到的资源包根规范化为**绝对路径**。高精度 CoreML 用相对路径加载 `.mlmodelc`
/// 会失败（per-session 工厂造不出实例），故必须 canonicalize 后再交给导出进程。
fn canonical_root(path: &Path) -> Option<String> {
    let absolute = std::fs::canonicalize(path).ok()?;
    Some(absolute.to_string_lossy().into_owned())
}

/// 自动探测算法资源包根目录（返回绝对路径）。
///
/// 用户配置可能指向包根、`Stitcher-Mac.bundle` 或 `case_00`，统一向上归一化到根；
/// 配置无效时回退到仓库自带资源包（相对当前目录与相对可执行文件分别探测）。
pub fn resolve_resource_directory(configured: &str) -> Option<String> {
    if !configured.trim().is_empty() {
        let mut candidate = PathBuf::from(configured);
        for _ in 0..4 {
            if is_resource_root(&candidate) {
                return canonical_root(&candidate);
            }
            if !candidate.pop() {
                break;
            }
        }
    }

    let mut roots: Vec<PathBuf> = Vec::new();
    if let Ok(cwd) = std::env::current_dir() {
        roots.push(cwd);
    }
    // 可执行文件位于 <repo>/target/{debug,release}/pano-workbench，向上三级即仓库根。
    if let Ok(exe) = std::env::current_exe() {
        if let Some(repo) = exe.parent().and_then(Path::parent).and_then(Path::parent) {
            roots.push(repo.to_path_buf());
        }
    }
    for root in roots {
        let pack = root.join("resources/dji-studio/1.2.11-build28782");
        if is_resource_root(&pack) {
            return canonical_root(&pack);
        }
    }

    None
}

/// 清理被 kill 的导出残留的隐藏临时文件。
///
/// `HevcMuxer` 用 `.<输出名>.panostitchkit-XXXXXX` 作原子 rename 前的临时文件；正常结束
/// 会 rename/cleanup，但被 kill（取消/崩溃）时 cleanup 不执行，会在输出目录残留大文件。
/// 这里**仅**删除该命名模式的兄弟文件，避免误删其它内容。
fn cleanup_temporary_outputs(output_path: &str) {
    let target = Path::new(output_path);
    let Some(file_name) = target.file_name().and_then(|n| n.to_str()) else {
        return;
    };
    let parent = match target.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    let prefix = format!(".{file_name}.panostitchkit-");
    let Ok(entries) = std::fs::read_dir(parent) else {
        return;
    };
    for entry in entries.flatten() {
        if let Some(name) = entry.file_name().to_str() {
            if name.starts_with(&prefix) {
                let _ = std::fs::remove_file(entry.path());
            }
        }
    }
}

/// Build both display and file jobs from the same stitch settings.
pub fn pipeline_command(
    config: &ExportTaskConfig,
    resolved_resources: &str,
    output: &str,
) -> Command {
    let mut cmd = if let Some(bin_path) = locate_export_binary() {
        Command::new(bin_path)
    } else {
        let mut c = Command::new("cargo");
        c.args([
            "run",
            "--release",
            "-p",
            "pano-cli",
            "--bin",
            "pano-export",
            "--",
        ]);
        c
    };

    cmd.arg(&config.input_path);
    cmd.arg(output);
    cmd.arg("--resources");
    cmd.arg(resolved_resources);

    if config.high_precision {
        cmd.arg("--high-precision");
    } else if config.ai_flow {
        cmd.arg("--ai-flow");
    }
    if !config.achromatization {
        cmd.arg("--no-color-adjust");
    }
    // 地平线校准与帧间增稳在移植里共用同一条融合 EIS D·E 全局旋转阶段（不可分），
    // 任一关闭都退回相机原生朝向，与预览 compute_orientation 的门控一致。
    if !config.horizon_correct || !config.stabilize {
        cmd.arg("--no-global-rotation");
    }

    cmd.arg("--output");
    cmd.arg(format!("{}x{}", config.output_width, config.output_height));

    cmd.arg("--bitrate");
    cmd.arg(config.bitrate.to_string());

    cmd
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

    let worker = thread::spawn(move || {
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

        let mut cmd = pipeline_command(&config, &resolved_resources, &config.output_path);

        if config.overwrite {
            cmd.arg("--overwrite");
        }

        if config.max_frames > 0 {
            cmd.arg("--frames");
            cmd.arg(config.max_frames.to_string());
        }

        cmd.arg("--progress-every");
        cmd.arg("1");

        // 启动前若已取消，直接回传，不 spawn 子进程。
        if cancel_worker.load(Ordering::Relaxed) {
            progress_cb(ProgressUpdate {
                current_frame: 0,
                total_frames: 0,
                progress_ratio: 0.0,
                fps: 0.0,
                status: "用户已取消导出任务".to_string(),
                is_finished: true,
                error_message: None,
            });
            return;
        }

        // stdout 仅作信息输出、工作台不读取；置 null 彻底消除未读管道的背压隐患。
        // 进度全部走 stderr（frame=X/Y）。
        cmd.stdout(Stdio::null());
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
        // 启动竞态窗口：spawn 期间若已取消，立即 kill（随后由 wait 回收）。
        if let Ok(mut guard) = child_worker.lock() {
            if cancel_worker.load(Ordering::Acquire) {
                let _ = child.kill();
            }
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
        // 读取循环因取消 break 后，wait 前先 kill，确保子进程确定性终止（不依赖 SIGPIPE）。
        if cancel_worker.load(Ordering::Relaxed) {
            if let Ok(mut guard) = child_worker.lock() {
                if let Some(c) = guard.as_mut() {
                    let _ = c.kill();
                }
            }
        }
        // Allow cancellation even if the child closed stderr before exiting.
        let exit_ok = loop {
            let mut guard = child_worker.lock().unwrap_or_else(|e| e.into_inner());
            let Some(child) = guard.as_mut() else {
                break false;
            };
            match child.try_wait() {
                Ok(Some(status)) => {
                    guard.take();
                    break status.success();
                }
                Err(_) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    guard.take();
                    break false;
                }
                Ok(None) => {}
            }
            drop(guard);
            thread::sleep(std::time::Duration::from_millis(5));
        };

        if cancel_worker.load(Ordering::Relaxed) {
            // 被 kill 的导出不会执行 muxer cleanup，清掉残留的隐藏临时文件。
            cleanup_temporary_outputs(&config.output_path);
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
        worker: Some(worker),
    }
}
