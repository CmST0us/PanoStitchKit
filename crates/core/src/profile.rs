// SPDX-License-Identifier: LicenseRef-Proprietary

//! 可选的诊断计时与时间线。
//!
//! - `PANO_PROFILE=1`：作用域结束时向 stderr 写一行 `PANO_PROFILE\t<name>\t<ms>`。嵌套
//!   作用域是包含关系，不能直接相加。
//! - `PANO_TIMELINE=1`：写 `PANO_TRACE` TSV 事件，列为 `wall_us`、`thread`、`phase`、
//!   `name`、`pts_value`、`pts_scale`、`pts_clock`、`source`、`detail`。
//!
//! 关闭时不读时钟、不格式化。环境变量只在第一次使用时读取一次。

use std::cell::Cell;
use std::hash::{BuildHasher, RandomState};
use std::io::Write;
use std::sync::OnceLock;
use std::time::Instant;

use crate::time::MediaTime;

fn env_flag(name: &str) -> bool {
    std::env::var_os(name).is_some_and(|value| value == "1")
}

/// `PANO_PROFILE=1` 时为真。
#[must_use]
pub fn profile_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("PANO_PROFILE"))
}

/// `PANO_TIMELINE=1` 时为真。
#[must_use]
pub fn timeline_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("PANO_TIMELINE"))
}

/// 计时作用域。析构或调用 [`ProfileScope::finish`] 时输出一行。
#[derive(Debug)]
pub struct ProfileScope {
    name: &'static str,
    began: Option<Instant>,
}

impl ProfileScope {
    /// 开始计时。关闭时不读时钟。
    #[must_use]
    pub fn new(name: &'static str) -> Self {
        Self {
            name,
            began: profile_enabled().then(Instant::now),
        }
    }

    /// 提前结束并输出。重复调用无效果。
    pub fn finish(&mut self) {
        if let Some(began) = self.began.take() {
            let ms = began.elapsed().as_secs_f64() * 1000.0;
            // 诊断输出失败不影响处理结果，忽略写入错误。
            let _ = writeln!(std::io::stderr(), "PANO_PROFILE\t{}\t{ms:.6}", self.name);
        }
    }
}

impl Drop for ProfileScope {
    fn drop(&mut self) {
        self.finish();
    }
}

thread_local! {
    static CURRENT_PTS: Cell<MediaTime> = const { Cell::new(MediaTime::new_unchecked(0, 0, crate::time::ClockId::new(0))) };
}

fn epoch() -> Instant {
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    *EPOCH.get_or_init(Instant::now)
}

fn thread_tag() -> u64 {
    thread_local! {
        static TAG: u64 = RandomState::new().hash_one(std::thread::current().id());
    }
    TAG.with(|tag| *tag)
}

/// 进程级时间线。
#[derive(Debug)]
pub struct Timeline;

impl Timeline {
    /// 当前线程正在处理的 PTS。
    #[must_use]
    pub fn current() -> MediaTime {
        CURRENT_PTS.with(Cell::get)
    }

    /// 写一条事件。`phase` 为 `'B'`、`'E'` 或 `'I'`。
    pub fn event(name: &str, pts: MediaTime, source: usize, detail: i64, phase: char) {
        if !timeline_enabled() {
            return;
        }
        let us = epoch().elapsed().as_micros();
        // 诊断输出失败不影响处理结果，忽略写入错误。
        let _ = writeln!(
            std::io::stderr(),
            "PANO_TRACE\t{us}\t{}\t{phase}\t{name}\t{}\t{}\t{}\t{source}\t{detail}",
            thread_tag(),
            pts.value(),
            pts.timescale(),
            pts.clock().value(),
        );
    }
}

/// 时间线作用域：开始时写 `B`，结束时写 `E`，并在期间把当前线程的 PTS 设为 `pts`。
#[derive(Debug)]
pub struct TimelineScope {
    name: &'static str,
    pts: MediaTime,
    previous: MediaTime,
    source: usize,
    active: bool,
}

impl TimelineScope {
    /// 进入作用域。
    #[must_use]
    pub fn new(name: &'static str, pts: MediaTime, source: usize) -> Self {
        let active = timeline_enabled();
        let previous = Timeline::current();
        if active {
            CURRENT_PTS.with(|current| current.set(pts));
            Timeline::event(name, pts, source, 0, 'B');
        }
        Self {
            name,
            pts,
            previous,
            source,
            active,
        }
    }

    /// 提前结束。重复调用无效果。
    pub fn finish(&mut self) {
        if !self.active {
            return;
        }
        self.active = false;
        Timeline::event(self.name, self.pts, self.source, 0, 'E');
        CURRENT_PTS.with(|current| current.set(self.previous));
    }
}

impl Drop for TimelineScope {
    fn drop(&mut self) {
        self.finish();
    }
}
