// SPDX-License-Identifier: LicenseRef-Proprietary

//! 后台全景拼接导出任务调度。
//!
//! 在独立工作线程中调度 `pano-export` 核心拼接/DirectReframe 管线，提供取消信号与实时进度回传。
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

/// 导出任务请求参数（与 `pano-export` 命令行参数一一对应）。
#[derive(Debug, Clone, PartialEq)]
pub struct ExportTaskConfig {
    pub input_path: String,
    pub output_path: String,
    pub resource_root: String,
    pub recipe_index: i32,
    pub high_precision: bool,
    pub ai_flow: bool,
    /// DJI Studio 1.2.41 分层拼接。
    pub smart_stitch: bool,
    pub horizon_correct: bool,
    pub stabilize: bool,
    pub achromatization: bool,
    pub output_width: usize,
    pub output_height: usize,
    pub bitrate: u32,
    pub max_frames: usize,
    pub overwrite: bool,
    /// 是否启用 DirectReframe 取景直出与按需拼接。
    pub reframe: bool,
    pub reframe_yaw_deg: f32,
    pub reframe_pitch_deg: f32,
    pub reframe_roll_deg: f32,
    pub reframe_fov_deg: f32,
    /// 0 = perspective, 1 = equidistant, 2 = stereographic, 3 = natural (自动平衡畸变与防拉伸)。
    pub reframe_projection: u32,
    /// 关键帧轨道字符串：`frame:yaw:pitch:roll:fov[:eyez];...`（空表示静态视角）。
    pub reframe_keyframes: String,
    /// 是否关闭 GOP 级单目跳眼解码加速。
    pub no_gop_skip: bool,
    /// macOS 硬件编码策略："default" / "speed" / "realtime" / "speed-realtime"。
    pub encoder_policy: String,
    /// 镜头配件/拼接距离模式（默认 `"auto"`，自动匹配保护镜/潜水壳/拼接距离标定与遮罩）。
    pub lens_mode: String,
    /// 色彩传递函数或 `.cube` 3D LUT（空表示保持源曲线；`"dlog-m"` 启用 D-Log M → Rec.709）。
    pub color_lut: String,
    /// ACES output view, or preserve the working signal.
    pub output_display: Option<pano_camera_dji::DisplayTarget>,
    /// Apply the learned SDR to PQ mapper.
    pub hdr_enhance: bool,
    /// SDR-to-HDR project style.
    pub hdr_style: pano_camera_dji::HdrStyle,
    /// Creative corrections copied when the job is enqueued.
    pub grade: pano_camera_dji::ColorGrade,
    /// 视频导出降噪档位（`0 = off`, `1 = light`, `2 = basic`）。
    pub denoise: u8,
}

impl Default for ExportTaskConfig {
    fn default() -> Self {
        Self {
            input_path: String::new(),
            output_path: String::new(),
            resource_root: String::new(),
            recipe_index: 0,
            high_precision: true,
            ai_flow: false,
            smart_stitch: false,
            horizon_correct: true,
            stabilize: true,
            achromatization: true,
            output_width: 3840,
            output_height: 2160,
            bitrate: 80_000_000,
            max_frames: 0,
            overwrite: true,
            reframe: true,
            reframe_yaw_deg: 0.0,
            reframe_pitch_deg: 0.0,
            reframe_roll_deg: 0.0,
            reframe_fov_deg: 90.0,
            reframe_projection: 3,
            reframe_keyframes: String::new(),
            no_gop_skip: false,
            encoder_policy: "speed".to_string(),
            lens_mode: "auto".to_string(),
            color_lut: String::new(),
            grade: Default::default(),
            output_display: None,
            hdr_enhance: false,
            hdr_style: Default::default(),
            denoise: 0,
        }
    }
}

/// 导出进度事件。
#[derive(Debug, Clone)]
pub struct ProgressUpdate {
    pub current_frame: usize,
    pub total_frames: usize,
    pub progress_ratio: f32,
    pub fps: f32,
    pub status: String,
    pub detail: String,
    pub is_finished: bool,
    pub error_message: Option<String>,
}

/// 后台导出任务句柄。
pub struct ExportTaskHandle {
    cancel_flag: Arc<AtomicBool>,
    child_process: Arc<Mutex<Option<Child>>>,
    worker: Option<thread::JoinHandle<()>>,
}

impl ExportTaskHandle {
    /// 触发任务取消：置位取消标志并 kill 子进程，由工作线程 `wait()` 回收。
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

/// 自动探测 `pano-export` 二进制路径（兼容 `target/{release,debug}` 与 `apps/workbench-qt/build/bin`）。
pub fn locate_export_binary() -> Option<PathBuf> {
    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            let sibling = parent.join("pano-export");
            if sibling.is_file() {
                return Some(sibling);
            }
        }
        for ancestor in exe.ancestors() {
            for profile in ["release", "debug"] {
                let candidate = ancestor.join("target").join(profile).join("pano-export");
                if candidate.is_file() {
                    return Some(candidate);
                }
            }
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        for ancestor in cwd.ancestors() {
            for profile in ["release", "debug"] {
                let candidate = ancestor.join("target").join(profile).join("pano-export");
                if candidate.is_file() {
                    return Some(candidate);
                }
            }
        }
    }
    None
}

fn is_resource_root(path: &Path) -> bool {
    let case_ok = path
        .join("Stitcher-Mac.bundle/case_00/mask_list.json")
        .is_file()
        || path
            .join("Stitcher-Mac.bundle/case_00/remap_0.bin")
            .is_file();
    case_ok && path.join("ml_fis.framework/Resources/model").is_dir()
}

fn canonical_root(path: &Path) -> Option<String> {
    let absolute = std::fs::canonicalize(path).ok()?;
    Some(absolute.to_string_lossy().into_owned())
}

/// 自动探测算法资源包根目录（返回绝对路径）。
pub fn resolve_resource_directory(configured: &str) -> Option<String> {
    if !configured.trim().is_empty() {
        let mut candidate = PathBuf::from(configured.trim());
        for _ in 0..4 {
            if is_resource_root(&candidate) {
                return canonical_root(&candidate);
            }
            if !candidate.pop() {
                break;
            }
        }
    }

    let mut search_bases: Vec<PathBuf> = Vec::new();
    if let Ok(cwd) = std::env::current_dir() {
        for a in cwd.ancestors().take(6) {
            search_bases.push(a.to_path_buf());
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        for a in exe.ancestors().take(7) {
            search_bases.push(a.to_path_buf());
        }
    }
    for root in search_bases {
        let studio_dir = root.join("resources/studio");
        if is_resource_root(&studio_dir) {
            return canonical_root(&studio_dir);
        }
    }
    None
}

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

/// 根据统一配置构建 `pano-export` 命令（同时供生产导出与 `--preview-viewport` 成片预览复用）。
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

    // 若用户输入的是伴生 `.LRF` 预览代理且同目录存在原片 `.OSV`，正式导出自动升级使用全分辨率 `.OSV`。
    let resolved_input = if output != "-" {
        pano_container_osv::resolve_companion_media(Path::new(&config.input_path), None)
            .export_path
            .to_string_lossy()
            .into_owned()
    } else {
        config.input_path.clone()
    };
    cmd.arg(&resolved_input);
    cmd.arg(output);
    cmd.arg("--resources");
    cmd.arg(resolved_resources);

    let lens_mode = config.lens_mode.trim();
    if !lens_mode.is_empty() {
        cmd.arg("--lens-mode");
        cmd.arg(lens_mode);
    }
    if output != "-" && config.grade != Default::default() {
        let g = config.grade;
        cmd.arg("--grade").arg(format!(
            "{},{},{},{}",
            g.exposure, g.contrast, g.saturation, g.temperature
        ));
    }
    if output != "-" {
        if let Some(display) = config.output_display {
            cmd.arg("--output-color").arg(display.as_str());
        }
        if config
            .output_display
            .is_some_and(|view| view != pano_camera_dji::DisplayTarget::Rec709)
        {
            cmd.arg("--hdr-style").arg(config.hdr_style.as_str());
        }
        if config.hdr_enhance {
            cmd.arg("--hdr-enhance");
        }
    }
    let color_lut = config.color_lut.trim();
    if !color_lut.is_empty() && output != "-" {
        cmd.arg("--color-lut");
        cmd.arg(color_lut);
    }
    if output != "-" {
        match config.denoise {
            1 => {
                cmd.arg("--denoise");
                cmd.arg("light");
            }
            2 => {
                cmd.arg("--denoise");
                cmd.arg("basic");
            }
            _ => {}
        }
    }

    if config.smart_stitch {
        cmd.arg("--smart-stitch");
    } else if config.high_precision {
        cmd.arg("--high-precision");
        #[cfg(target_vendor = "apple")]
        {
            // Apple Silicon 最快零拷贝三引擎硬件管线：
            // 原生 Metal Warp/Blend + 融合补偿提交 + 解码/ANE/Metal 三引擎并发。
            cmd.arg("--native-metal-post");
            if config.achromatization {
                cmd.arg("--fuse-metal-post");
            }
            cmd.arg("--inference-prefetch");
        }
    } else if config.ai_flow {
        cmd.arg("--ai-flow");
    }
    if !config.achromatization {
        cmd.arg("--no-color-adjust");
    }
    if !config.horizon_correct || !config.stabilize {
        cmd.arg("--no-global-rotation");
    }

    if config.reframe && output != "-" {
        cmd.arg("--reframe");
        let proj = match config.reframe_projection {
            0 => "perspective",
            1 => "equidistant",
            2 => "stereographic",
            4 => "linear",
            _ => "natural",
        };
        cmd.arg("--reframe-projection");
        cmd.arg(proj);

        if !config.reframe_keyframes.trim().is_empty() {
            cmd.arg("--reframe-keyframes");
            cmd.arg(config.reframe_keyframes.trim());
        } else {
            cmd.arg("--reframe-yaw");
            cmd.arg(format!("{:.3}", config.reframe_yaw_deg));
            cmd.arg("--reframe-pitch");
            cmd.arg(format!("{:.3}", config.reframe_pitch_deg));
            cmd.arg("--reframe-roll");
            cmd.arg(format!("{:.3}", config.reframe_roll_deg));
            cmd.arg("--reframe-fov");
            cmd.arg(format!("{:.3}", config.reframe_fov_deg));
        }

        if config.no_gop_skip {
            cmd.arg("--no-gop-skip");
        }
    }

    if output != "-" {
        if config.output_width > 0 && config.output_height > 0 {
            cmd.arg("--output");
            cmd.arg(format!("{}x{}", config.output_width, config.output_height));
        }
        if config.bitrate > 0 {
            cmd.arg("--bitrate");
            cmd.arg(config.bitrate.to_string());
        }
        let policy = config.encoder_policy.trim();
        if !policy.is_empty() && policy != "default" {
            cmd.arg("--encoder-policy");
            cmd.arg(policy);
        }
    }

    cmd
}

/// 启动异步全景 / DirectReframe 导出任务。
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

        if config.input_path.trim().is_empty() || !Path::new(&config.input_path).is_file() {
            progress_cb(ProgressUpdate {
                current_frame: 0,
                total_frames: 0,
                progress_ratio: 0.0,
                fps: 0.0,
                status: "导出失败：输入素材文件不存在".to_string(),
                detail: String::new(),
                is_finished: true,
                error_message: Some("输入素材文件不存在".to_string()),
            });
            return;
        }

        let resolved_resources = match resolve_resource_directory(&config.resource_root) {
            Some(res) => res,
            None => {
                progress_cb(ProgressUpdate {
                    current_frame: 0,
                    total_frames: 0,
                    progress_ratio: 0.0,
                    fps: 0.0,
                    status: "导出失败：未找到算法资源目录 (Stitcher-Mac.bundle)".to_string(),
                    detail: String::new(),
                    is_finished: true,
                    error_message: Some("未找到算法资源目录，请在拼接面板指定资源路径".to_string()),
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
        cmd.arg("2");

        if cancel_worker.load(Ordering::Relaxed) {
            progress_cb(ProgressUpdate {
                current_frame: 0,
                total_frames: 0,
                progress_ratio: 0.0,
                fps: 0.0,
                status: "已取消".to_string(),
                detail: String::new(),
                is_finished: true,
                error_message: None,
            });
            return;
        }

        cmd.stdout(Stdio::piped());
        cmd.stderr(Stdio::piped());

        progress_cb(ProgressUpdate {
            current_frame: 0,
            total_frames: config.max_frames,
            progress_ratio: 0.0,
            fps: 0.0,
            status: "初始化导出管线…".to_string(),
            detail: String::new(),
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
                    status: format!("启动导出进程失败：{e}"),
                    detail: String::new(),
                    is_finished: true,
                    error_message: Some(e.to_string()),
                });
                return;
            }
        };

        let stdout = child.stdout.take();
        let stderr = child.stderr.take();
        if let Ok(mut guard) = child_worker.lock() {
            if cancel_worker.load(Ordering::Acquire) {
                let _ = child.kill();
            }
            *guard = Some(child);
        }

        // 后台实时消费 stdout（绝不阻塞子进程），提取按需拼接规划与跳过统计摘要。
        let pipeline_detail = Arc::new(Mutex::new(String::new()));
        let stdout_handle = stdout.map(|out_stream| {
            let detail_arc = Arc::clone(&pipeline_detail);
            thread::spawn(move || {
                let reader = BufReader::new(out_stream);
                for line in reader.lines().map_while(Result::ok) {
                    if let Some(rest) = line.strip_prefix("DirectReframe 视锥规划：") {
                        *detail_arc.lock().unwrap_or_else(|e| e.into_inner()) =
                            rest.trim().to_string();
                    } else if let Some(rest) = line.strip_prefix("导出完成：") {
                        *detail_arc.lock().unwrap_or_else(|e| e.into_inner()) =
                            rest.trim().to_string();
                    }
                }
            })
        });

        let mut total_frames = config.max_frames.max(1);
        let mut frames_done = 0usize;
        let mut last_report = Instant::now();
        let mut last_done = 0usize;
        let mut smoothed_fps = 0.0f32;
        let mut last_error_lines = Vec::new();

        if let Some(err_stream) = stderr {
            let reader = BufReader::new(err_stream);
            for line_res in reader.lines() {
                if cancel_worker.load(Ordering::Relaxed) {
                    break;
                }
                let Ok(line) = line_res else { continue };

                if let Some(pos) = line.find("frame=") {
                    let part = &line[pos + 6..];
                    if let Some((done_str, tot_str)) = part.split_once('/') {
                        let cur: usize = done_str
                            .trim()
                            .split_whitespace()
                            .next()
                            .and_then(|s| s.parse().ok())
                            .unwrap_or(frames_done);
                        let tot: usize = tot_str
                            .trim()
                            .split_whitespace()
                            .next()
                            .and_then(|s| s.parse().ok())
                            .unwrap_or(total_frames);
                        frames_done = cur;
                        total_frames = tot.max(1);

                        let now = Instant::now();
                        let elapsed_sec = now.duration_since(last_report).as_secs_f32();
                        if elapsed_sec >= 0.25 || frames_done >= total_frames {
                            let delta = frames_done.saturating_sub(last_done) as f32;
                            let inst_fps = if elapsed_sec > 0.0 {
                                delta / elapsed_sec
                            } else {
                                0.0
                            };
                            smoothed_fps = if smoothed_fps <= 0.1 {
                                inst_fps
                            } else {
                                smoothed_fps * 0.65 + inst_fps * 0.35
                            };
                            last_report = now;
                            last_done = frames_done;

                            let ratio =
                                ((frames_done as f32) / (total_frames as f32)).clamp(0.0, 1.0);
                            let detail_now = pipeline_detail
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .clone();
                            progress_cb(ProgressUpdate {
                                current_frame: frames_done,
                                total_frames,
                                progress_ratio: ratio,
                                fps: smoothed_fps,
                                status: format!("{frames_done}/{total_frames}"),
                                detail: detail_now,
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

        if cancel_worker.load(Ordering::Relaxed) {
            if let Ok(mut guard) = child_worker.lock() {
                if let Some(c) = guard.as_mut() {
                    let _ = c.kill();
                }
            }
        }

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

        if let Some(h) = stdout_handle {
            let _ = h.join();
        }
        let final_detail = pipeline_detail
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();

        if cancel_worker.load(Ordering::Relaxed) {
            cleanup_temporary_outputs(&config.output_path);
            progress_cb(ProgressUpdate {
                current_frame: frames_done,
                total_frames,
                progress_ratio: 0.0,
                fps: 0.0,
                status: "已取消".to_string(),
                detail: String::new(),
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
                (frames_done.max(total_frames).max(1) as f32) / total_sec
            } else {
                0.0
            };
            let size_mb = file_size as f64 / (1024.0 * 1024.0);
            progress_cb(ProgressUpdate {
                current_frame: total_frames,
                total_frames,
                progress_ratio: 1.0,
                fps: avg_fps,
                status: format!("已完成 · {avg_fps:.1} fps · {size_mb:.1} MB · {total_sec:.1}s"),
                detail: final_detail,
                is_finished: true,
                error_message: None,
            });
        } else {
            let err_text = if !last_error_lines.is_empty() {
                last_error_lines.join("; ")
            } else {
                "导出进程未生成有效输出文件".to_string()
            };
            progress_cb(ProgressUpdate {
                current_frame: frames_done,
                total_frames,
                progress_ratio: 0.0,
                fps: 0.0,
                status: format!("导出失败：{err_text}"),
                detail: final_detail,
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

#[cfg(test)]
mod tests {
    use super::*;

    fn args_vec(cmd: &Command) -> Vec<String> {
        cmd.get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect()
    }

    #[test]
    fn queued_exports_keep_the_grade_and_mastering_view() {
        let mut cfg = ExportTaskConfig {
            grade: pano_camera_dji::ColorGrade {
                exposure: 1.,
                contrast: 10.,
                saturation: -20.,
                temperature: 6000.,
            },
            output_display: Some(pano_camera_dji::DisplayTarget::Pq4000),
            ..Default::default()
        };
        let args = args_vec(&pipeline_command(&cfg, "resources", "out.mp4"));
        assert!(args.windows(2).any(|p| p == ["--grade", "1,10,-20,6000"]));
        assert!(args.windows(2).any(|p| p == ["--output-color", "pq4000"]));
        cfg.output_display = None;
        cfg.hdr_enhance = true;
        assert!(
            args_vec(&pipeline_command(&cfg, "resources", "out.mp4"))
                .contains(&"--hdr-enhance".to_owned())
        );
        assert!(
            !args_vec(&pipeline_command(&cfg, "resources", "-"))
                .iter()
                .any(|a| matches!(a.as_str(), "--grade" | "--hdr-enhance" | "--output-color"))
        );
    }

    #[test]
    fn pipeline_command_emits_direct_reframe_keyframes_and_flags() {
        let cfg = ExportTaskConfig {
            input_path: "/tmp/in.osv".to_string(),
            output_path: "/tmp/out.mp4".to_string(),
            resource_root: "/tmp/res".to_string(),
            high_precision: true,
            ai_flow: false,
            smart_stitch: false,
            horizon_correct: true,
            stabilize: true,
            achromatization: false,
            output_width: 3840,
            output_height: 2160,
            bitrate: 80_000_000,
            reframe: true,
            reframe_projection: 2,
            reframe_keyframes: "0:0:0:0:90;100:45:-10:0:80".to_string(),
            no_gop_skip: true,
            encoder_policy: "speed".to_string(),
            ..Default::default()
        };
        let cmd = pipeline_command(&cfg, "/tmp/res", "/tmp/out.mp4");
        let args = args_vec(&cmd);
        assert!(args.contains(&"--high-precision".to_string()));
        #[cfg(target_vendor = "apple")]
        {
            assert!(args.contains(&"--native-metal-post".to_string()));
            assert!(args.contains(&"--inference-prefetch".to_string()));
            // achromatization == false 时不得传 --fuse-metal-post
            assert!(!args.contains(&"--fuse-metal-post".to_string()));
        }
        assert!(args.contains(&"--no-color-adjust".to_string()));
        assert!(args.contains(&"--reframe".to_string()));
        assert!(args.contains(&"--reframe-projection".to_string()));
        assert!(args.contains(&"stereographic".to_string()));
        assert!(args.contains(&"--reframe-keyframes".to_string()));
        assert!(args.contains(&"0:0:0:0:90;100:45:-10:0:80".to_string()));
        assert!(args.contains(&"--no-gop-skip".to_string()));
        assert!(args.contains(&"--encoder-policy".to_string()));
        assert!(args.contains(&"speed".to_string()));
        assert!(args.contains(&"3840x2160".to_string()));
    }

    #[test]
    fn pipeline_command_enables_apple_metal_fast_path_for_360_hp() {
        let cfg = ExportTaskConfig {
            input_path: "/tmp/in.osv".to_string(),
            output_path: "/tmp/out360.mp4".to_string(),
            resource_root: "/tmp/res".to_string(),
            high_precision: true,
            achromatization: true,
            output_width: 7680,
            output_height: 3840,
            reframe: false,
            ..Default::default()
        };
        let cmd = pipeline_command(&cfg, "/tmp/res", "/tmp/out360.mp4");
        let args = args_vec(&cmd);
        assert!(args.contains(&"--high-precision".to_string()));
        assert!(args.contains(&"--encoder-policy".to_string()));
        assert!(args.contains(&"speed".to_string()));
        #[cfg(target_vendor = "apple")]
        {
            assert!(args.contains(&"--native-metal-post".to_string()));
            assert!(args.contains(&"--fuse-metal-post".to_string()));
            assert!(args.contains(&"--inference-prefetch".to_string()));
        }
    }

    #[test]
    fn pipeline_command_emits_360_erp_and_ai_flow() {
        let cfg = ExportTaskConfig {
            input_path: "/tmp/in.osv".to_string(),
            output_path: "/tmp/out360.mp4".to_string(),
            resource_root: "/tmp/res".to_string(),
            high_precision: false,
            ai_flow: true,
            horizon_correct: false,
            stabilize: true,
            achromatization: true,
            output_width: 7680,
            output_height: 3840,
            bitrate: 100_000_000,
            reframe: false,
            ..Default::default()
        };
        let cmd = pipeline_command(&cfg, "/tmp/res", "/tmp/out360.mp4");
        let args = args_vec(&cmd);
        assert!(args.contains(&"--ai-flow".to_string()));
        assert!(args.contains(&"--no-global-rotation".to_string()));
        assert!(!args.contains(&"--reframe".to_string()));
        assert!(args.contains(&"7680x3840".to_string()));
    }

    #[test]
    fn pipeline_command_emits_denoise_light_and_basic() {
        let cfg_light = ExportTaskConfig {
            input_path: "/tmp/in.osv".to_string(),
            output_path: "/tmp/out.mp4".to_string(),
            resource_root: "/tmp/res".to_string(),
            denoise: 1,
            ..Default::default()
        };
        let args_light = args_vec(&pipeline_command(&cfg_light, "/tmp/res", "/tmp/out.mp4"));
        assert!(args_light.windows(2).any(|w| w == ["--denoise", "light"]));

        let cfg_basic = ExportTaskConfig {
            denoise: 2,
            ..cfg_light
        };
        let args_basic = args_vec(&pipeline_command(&cfg_basic, "/tmp/res", "/tmp/out.mp4"));
        assert!(args_basic.windows(2).any(|w| w == ["--denoise", "basic"]));

        let args_preview = args_vec(&pipeline_command(&cfg_basic, "/tmp/res", "-"));
        assert!(!args_preview.contains(&"--denoise".to_string()));
    }

    #[test]
    fn resolves_workspace_resources_and_export_binary() {
        let res = resolve_resource_directory("");
        assert!(
            res.is_some(),
            "expected workspace resources/studio to resolve"
        );
        let bin = locate_export_binary();
        assert!(
            bin.is_some(),
            "expected target/{{release,debug}}/pano-export to resolve"
        );
    }
}
