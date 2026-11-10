// SPDX-License-Identifier: LicenseRef-Proprietary

//! 有理数媒体时间。
//!
//! 时间是有理数，不是浮点秒。50 fps 的帧间隔在 timescale=90000 下精确等于 1800；
//! 写成 0.02 秒就已经丢了信息，几千帧之后会漂移到肉眼可见。
//!
//! 时钟是时间的第三个分量。PTS、DTS、IMU tick 与输出序号活在不同时钟上，因此这里
//! 的比较和加减都拒绝跨时钟操作。

use core::cmp::Ordering;
use core::fmt;

use crate::error::{Error, ErrorCode, Result, domain};
use crate::ident::Identifier;

/// [`ClockId`] 的标签。
pub enum ClockTag {}

/// 时间所属的时钟域。
///
/// 不同来源（容器 PTS、传感器 tick、输出帧序）必须使用不同的 `ClockId`，即使它们
/// 碰巧使用相同的 timescale。
pub type ClockId = Identifier<ClockTag, u32>;

/// 内置时钟。
pub mod clocks {
    use super::ClockId;

    /// 容器/轨道的呈现时间轴。
    pub const PRESENTATION: ClockId = ClockId::new(1);
    /// 解码时间轴。与呈现时间数值可比，但语义不同，因此单列。
    pub const DECODE: ClockId = ClockId::new(2);
    /// 传感器采样时间轴。
    pub const SENSOR: ClockId = ClockId::new(3);
    /// 输出帧序时间轴。
    pub const OUTPUT: ClockId = ClockId::new(4);
}

/// 转换到另一个 timescale 时如何处理无法整除的余数。
///
/// 默认要求精确：静默取整会在长序列上累积成时间漂移。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Rounding {
    /// 不精确即失败。
    #[default]
    Exact,
    /// 向零取整。
    TowardZero,
    /// 就近取整，恰好一半时远离零。
    ToNearest,
}

/// `value / timescale` 秒，位于 `clock` 时间轴上。
///
/// 默认值的 timescale 为 0，表示未初始化，不能参与运算。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct MediaTime {
    value: i64,
    timescale: i32,
    clock: ClockId,
}

fn overflow(what: &str) -> Error {
    Error::new(domain::CORE, ErrorCode::OutOfBounds, what)
}

fn clock_mismatch(a: ClockId, b: ClockId) -> Error {
    Error::new(
        domain::CORE,
        ErrorCode::InvalidArgument,
        "跨时钟的时间不能直接比较或相加",
    )
    .with("leftClock", a.value())
    .with("rightClock", b.value())
}

fn narrow(value: i128) -> Result<i64> {
    i64::try_from(value).map_err(|_| overflow("时间运算结果超出 i64 范围"))
}

/// `value * numerator / denominator`，按指定方式取整。`denominator` 必须为正。
fn rescale(value: i64, numerator: i32, denominator: i32, rounding: Rounding) -> Result<i64> {
    let scaled = i128::from(value) * i128::from(numerator);
    let denominator = i128::from(denominator);
    let quotient = scaled / denominator;
    let remainder = scaled % denominator;
    if remainder == 0 {
        return narrow(quotient);
    }
    match rounding {
        Rounding::Exact => Err(Error::new(
            domain::CORE,
            ErrorCode::InvalidArgument,
            "时间无法在目标 timescale 上精确表示",
        )
        .with("requestedTimescale", numerator)
        .with("sourceTimescale", denominator)),
        Rounding::TowardZero => narrow(quotient),
        Rounding::ToNearest => {
            // 整数除法向零取整，因此余数与被除数同号。
            if remainder.abs() * 2 >= denominator {
                narrow(if scaled < 0 {
                    quotient - 1
                } else {
                    quotient + 1
                })
            } else {
                narrow(quotient)
            }
        }
    }
}

const fn gcd(mut a: i64, mut b: i64) -> i64 {
    while b != 0 {
        let rest = a % b;
        a = b;
        b = rest;
    }
    a
}

/// 两个正 timescale 的最小公倍数。放不进 `i32` 时返回 `None`。
fn common_timescale(a: i32, b: i32) -> Option<i32> {
    let a = i64::from(a);
    let b = i64::from(b);
    let lcm = a / gcd(a, b) * b;
    i32::try_from(lcm).ok()
}

impl MediaTime {
    /// 构造一个时间。`timescale` 必须为正。
    ///
    /// # Errors
    ///
    /// `timescale <= 0` 时返回 [`ErrorCode::InvalidArgument`]。
    pub fn new(value: i64, timescale: i32, clock: ClockId) -> Result<Self> {
        if timescale <= 0 {
            return Err(Error::new(
                domain::CORE,
                ErrorCode::InvalidArgument,
                "MediaTime 的 timescale 必须为正",
            ));
        }
        Ok(Self {
            value,
            timescale,
            clock,
        })
    }

    /// 不校验 timescale 的构造。只在调用方已保证 `timescale > 0` 时使用；
    /// 否则得到的是一个未初始化的时间，所有运算都会拒绝它。
    #[must_use]
    pub const fn new_unchecked(value: i64, timescale: i32, clock: ClockId) -> Self {
        Self {
            value,
            timescale,
            clock,
        }
    }

    /// 分子。
    #[must_use]
    pub const fn value(self) -> i64 {
        self.value
    }

    /// 分母。
    #[must_use]
    pub const fn timescale(self) -> i32 {
        self.timescale
    }

    /// 所属时钟。
    #[must_use]
    pub const fn clock(self) -> ClockId {
        self.clock
    }

    /// 是否已初始化。
    #[must_use]
    pub const fn valid(self) -> bool {
        self.timescale > 0
    }

    /// 转换到另一个 timescale。
    ///
    /// # Errors
    ///
    /// 未初始化、目标 timescale 非正、不能精确表示（[`Rounding::Exact`]）或溢出时失败。
    pub fn converted_to(self, timescale: i32, rounding: Rounding) -> Result<Self> {
        if !self.valid() {
            return Err(Error::new(
                domain::CORE,
                ErrorCode::InvalidArgument,
                "未初始化的 MediaTime 不能转换",
            ));
        }
        if timescale <= 0 {
            return Err(Error::new(
                domain::CORE,
                ErrorCode::InvalidArgument,
                "目标 timescale 必须为正",
            ));
        }
        if timescale == self.timescale {
            return Ok(self);
        }
        let value = rescale(self.value, timescale, self.timescale, rounding)?;
        Ok(Self::new_unchecked(value, timescale, self.clock))
    }

    /// 近似秒数，仅供日志与人类阅读。不要用它做比较或推进时间。
    #[must_use]
    pub fn approximate_seconds(self) -> f64 {
        if !self.valid() {
            return f64::NAN;
        }
        self.value as f64 / f64::from(self.timescale)
    }

    /// 把两个时间放到同一个 timescale 上。
    fn align(a: Self, b: Self) -> Result<(i64, i64, i32)> {
        if !a.valid() || !b.valid() {
            return Err(Error::new(
                domain::CORE,
                ErrorCode::InvalidArgument,
                "未初始化的 MediaTime 不能参与运算",
            ));
        }
        if a.clock != b.clock {
            return Err(clock_mismatch(a.clock, b.clock));
        }
        if a.timescale == b.timescale {
            return Ok((a.value, b.value, a.timescale));
        }
        let common = common_timescale(a.timescale, b.timescale).ok_or_else(|| {
            Error::new(
                domain::CORE,
                ErrorCode::OutOfBounds,
                "两个 timescale 的最小公倍数超出 i32 范围",
            )
            .with("leftTimescale", a.timescale)
            .with("rightTimescale", b.timescale)
        })?;
        let left = a.converted_to(common, Rounding::Exact)?;
        let right = b.converted_to(common, Rounding::Exact)?;
        Ok((left.value, right.value, common))
    }

    /// `self + other`。两者必须位于同一时钟。
    ///
    /// # Errors
    ///
    /// 跨时钟、未初始化、公共 timescale 溢出或结果溢出时失败。
    pub fn checked_add(self, other: Self) -> Result<Self> {
        let (left, right, timescale) = Self::align(self, other)?;
        let sum = narrow(i128::from(left) + i128::from(right))?;
        Ok(Self::new_unchecked(sum, timescale, self.clock))
    }

    /// `self - other`。两者必须位于同一时钟。
    ///
    /// # Errors
    ///
    /// 与 [`MediaTime::checked_add`] 相同。
    pub fn checked_sub(self, other: Self) -> Result<Self> {
        let (left, right, timescale) = Self::align(self, other)?;
        let difference = narrow(i128::from(left) - i128::from(right))?;
        Ok(Self::new_unchecked(difference, timescale, self.clock))
    }

    /// 比较两个时间。两者必须位于同一时钟。
    ///
    /// # Errors
    ///
    /// 跨时钟或未初始化时失败。
    pub fn compare(self, other: Self) -> Result<Ordering> {
        if !self.valid() || !other.valid() {
            return Err(Error::new(
                domain::CORE,
                ErrorCode::InvalidArgument,
                "未初始化的 MediaTime 不能比较",
            ));
        }
        if self.clock != other.clock {
            return Err(clock_mismatch(self.clock, other.clock));
        }
        // 交叉相乘比转换到公共 timescale 更不容易溢出，也不需要最小公倍数存在。
        let left = i128::from(self.value) * i128::from(other.timescale);
        let right = i128::from(other.value) * i128::from(self.timescale);
        Ok(left.cmp(&right))
    }

    /// 同一时钟、同一时刻。timescale 不同但表示同一时刻时同样为真。
    ///
    /// # Errors
    ///
    /// 与 [`MediaTime::compare`] 相同。
    pub fn same_instant(self, other: Self) -> Result<bool> {
        Ok(self.compare(other)? == Ordering::Equal)
    }
}

impl fmt::Display for MediaTime {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}/{}@clock{}",
            self.value,
            self.timescale,
            self.clock.value()
        )
    }
}

/// 时间区间 `[start, start + duration)`。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TimeRange {
    /// 起点。
    pub start: MediaTime,
    /// 时长，非负。
    pub duration: MediaTime,
}

impl TimeRange {
    /// 构造一个区间。
    ///
    /// # Errors
    ///
    /// 起点或时长未初始化、跨时钟或时长为负时失败。
    pub fn new(start: MediaTime, duration: MediaTime) -> Result<Self> {
        if !start.valid() || !duration.valid() {
            return Err(Error::new(
                domain::CORE,
                ErrorCode::InvalidArgument,
                "TimeRange 的起点与时长都必须已初始化",
            ));
        }
        if start.clock != duration.clock {
            return Err(clock_mismatch(start.clock, duration.clock));
        }
        if duration.value < 0 {
            return Err(Error::new(
                domain::CORE,
                ErrorCode::InvalidArgument,
                "TimeRange 的时长不能为负",
            ));
        }
        Ok(Self { start, duration })
    }

    /// 区间终点（不含）。
    ///
    /// # Errors
    ///
    /// 与 [`MediaTime::checked_add`] 相同。
    pub fn end(&self) -> Result<MediaTime> {
        self.start.checked_add(self.duration)
    }

    /// 区间是否包含 `time`。
    ///
    /// # Errors
    ///
    /// 与 [`MediaTime::compare`] 相同。
    pub fn contains(&self, time: MediaTime) -> Result<bool> {
        if time.compare(self.start)? == Ordering::Less {
            return Ok(false);
        }
        Ok(time.compare(self.end()?)? == Ordering::Less)
    }
}
