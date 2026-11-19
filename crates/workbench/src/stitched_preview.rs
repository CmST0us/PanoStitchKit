// SPDX-License-Identifier: LicenseRef-Proprietary
//! Bounded display stream from the production stitch graph. A backward seek
//! replays from the beginning so that flow history and stabilization stay valid.
use crate::export_task::{ExportTaskConfig, pipeline_command, resolve_resource_directory};
use crate::ui::AppWindow;
use pano_assembly::viewport::{HEIGHT, WIDTH};
use slint::{Rgba8Pixel, SharedPixelBuffer};
use std::io::{BufRead, BufReader, Read};
use std::process::{Child, Stdio};
use std::sync::mpsc::{Receiver, TryRecvError, sync_channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub const MODE: i32 = 5;

struct Stream {
    child: Child,
    frames: Receiver<std::io::Result<Vec<u8>>>,
    error: Arc<Mutex<String>>,
}

impl Drop for Stream {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Stream {
    fn open(config: &ExportTaskConfig) -> Result<Self, String> {
        let assets =
            resolve_resource_directory(&config.resource_root).ok_or("找不到拼接算法资源")?;
        let mut child = pipeline_command(config, &assets, "-")
            .arg("--preview-viewport")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| e.to_string())?;
        let mut stdout = child.stdout.take().expect("piped stdout");
        let stderr = child.stderr.take().expect("piped stderr");
        let error = Arc::new(Mutex::new(String::new()));
        let last = error.clone();
        std::thread::spawn(move || {
            for line in BufReader::new(stderr).lines().map_while(Result::ok) {
                *last.lock().unwrap_or_else(|e| e.into_inner()) = line;
            }
        });
        let (tx, frames) = sync_channel(1);
        std::thread::spawn(move || {
            loop {
                let mut pixels = vec![0; WIDTH * HEIGHT * 4];
                match stdout.read(&mut pixels[..1]) {
                    Ok(0) => break,
                    Err(e) => {
                        let _ = tx.send(Err(e));
                        break;
                    }
                    Ok(_) => {}
                }
                let result = stdout.read_exact(&mut pixels[1..]).map(|()| pixels);
                let failed = result.is_err();
                if tx.send(result).is_err() || failed {
                    break;
                }
            }
        });
        Ok(Self {
            child,
            frames,
            error,
        })
    }
}

#[derive(Default)]
pub struct StitchedPreview {
    config: Option<ExportTaskConfig>,
    stream: Option<Stream>,
    next: usize,
    target: Option<usize>,
    displayed: Option<usize>,
    playing: bool,
    last: Option<Instant>,
    period: Duration,
}

impl StitchedPreview {
    pub fn stop(&mut self) {
        *self = Self::default();
    }

    pub fn configure(&mut self, ui: &AppWindow, config: ExportTaskConfig, frame: usize, fps: f64) {
        if self.config.as_ref() != Some(&config) {
            self.stop();
            self.period = Duration::from_secs_f64(1. / fps.clamp(1., 240.));
            self.config = Some(config);
            ui.set_is_playing(false);
            self.seek(ui, frame);
        }
    }

    pub fn seek(&mut self, ui: &AppWindow, frame: usize) {
        let Some(config) = &self.config else { return };
        if self.displayed == Some(frame) && self.stream.is_some() {
            self.target = None;
            ui.set_is_preview_loading(false);
            return;
        }
        if self.stream.is_none() || frame < self.next {
            self.stream.take();
            self.next = 0;
            self.displayed = None;
            match Stream::open(config) {
                Ok(stream) => self.stream = Some(stream),
                Err(e) => {
                    self.fail(ui, e);
                    return;
                }
            }
        }
        self.target = Some(frame);
        self.last = None;
        ui.set_preview_error("".into());
        ui.set_is_preview_loading(true);
    }

    pub fn toggle(&mut self, ui: &AppWindow) {
        if self.stream.is_none() {
            self.seek(ui, 0);
        }
        self.playing = self.stream.is_some() && !self.playing;
        ui.set_is_playing(self.playing);
    }

    fn fail(&mut self, ui: &AppWindow, error: String) {
        self.stream.take();
        self.target = None;
        self.playing = false;
        ui.set_is_playing(false);
        ui.set_is_preview_loading(false);
        ui.set_preview_error(format!("成片预览失败：{error}").into());
    }

    pub fn tick(&mut self, ui: &AppWindow) {
        if self.target.is_none()
            && (!self.playing || self.last.is_some_and(|t| t.elapsed() < self.period))
        {
            return;
        }
        let Some(stream) = self.stream.as_mut() else {
            return;
        };
        match stream.frames.try_recv() {
            Ok(Ok(pixels)) => {
                let index = self.next;
                self.next += 1;
                if self.target.is_some_and(|target| index < target) {
                    return;
                }
                self.target = None;
                self.displayed = Some(index);
                let buffer = SharedPixelBuffer::<Rgba8Pixel>::clone_from_slice(
                    &pixels,
                    WIDTH as u32,
                    HEIGHT as u32,
                );
                ui.set_preview_image(slint::Image::from_rgba8(buffer));
                ui.set_preview_frame_index(index as i32);
                ui.set_is_preview_loading(false);
                if let Some(last) = self.last {
                    ui.set_playback_fps(1. / last.elapsed().as_secs_f32().max(0.001));
                }
                self.last = Some(Instant::now());
            }
            Ok(Err(e)) => self.fail(ui, e.to_string()),
            Err(TryRecvError::Empty) => {}
            Err(TryRecvError::Disconnected) => {
                let Ok(Some(status)) = stream.child.try_wait() else {
                    return;
                };
                if !status.success() {
                    let e = stream
                        .error
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .clone();
                    self.fail(ui, format!("{status}  {e}"));
                } else {
                    self.stream.take();
                    self.playing = false;
                    self.target = None;
                    ui.set_is_playing(false);
                    ui.set_is_preview_loading(false);
                }
            }
        }
    }
}
