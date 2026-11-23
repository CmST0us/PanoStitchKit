// SPDX-License-Identifier: LicenseRef-Proprietary

//! 三次贝塞尔缓动曲线求值器与 OpenCut 预设曲线库。

/// 三次贝塞尔控制点 `(x1, y1, x2, y2)`，起点 `(0, 0)`、终点 `(1, 1)`。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CubicBezier {
    /// 控制点 1 X（`0.0..=1.0`）。
    pub x1: f64,
    /// 控制点 1 Y。
    pub y1: f64,
    /// 控制点 2 X（`0.0..=1.0`）。
    pub x2: f64,
    /// 控制点 2 Y。
    pub y2: f64,
}

impl Default for CubicBezier {
    fn default() -> Self {
        Self::EASE_IN_OUT
    }
}

impl CubicBezier {
    /// 线性（匀速）。
    pub const LINEAR: Self = Self {
        x1: 0.0,
        y1: 0.0,
        x2: 1.0,
        y2: 1.0,
    };
    /// 标准平滑缓入缓出。
    pub const EASE_IN_OUT: Self = Self {
        x1: 0.42,
        y1: 0.0,
        x2: 0.58,
        y2: 1.0,
    };
    /// 缓入（起步慢、后段加速）。
    pub const EASE_IN: Self = Self {
        x1: 0.42,
        y1: 0.0,
        x2: 1.0,
        y2: 1.0,
    };
    /// 缓出（起步快、落点轻缓）。
    pub const EASE_OUT: Self = Self {
        x1: 0.0,
        y1: 0.0,
        x2: 0.58,
        y2: 1.0,
    };
    /// 丝滑电影运镜（强 S 曲线）。
    pub const CINEMATIC: Self = Self {
        x1: 0.65,
        y1: 0.0,
        x2: 0.35,
        y2: 1.0,
    };
    /// 利落快切（Snap Out）。
    pub const SNAP: Self = Self {
        x1: 0.16,
        y1: 1.0,
        x2: 0.30,
        y2: 1.0,
    };
    /// 轻微回弹（Overshoot）。
    pub const OVERSHOOT: Self = Self {
        x1: 0.34,
        y1: 1.35,
        x2: 0.64,
        y2: 1.0,
    };
}

/// OpenCut 图形编辑器内建缓动预设枚举。
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EasingPreset {
    /// 标准缓入缓出。
    #[default]
    EaseInOut = 0,
    /// 线性匀速。
    Linear = 1,
    /// 缓入。
    EaseIn = 2,
    /// 缓出。
    EaseOut = 3,
    /// 电影级 S 曲线。
    Cinematic = 4,
    /// 利落快切。
    Snap = 5,
    /// 弹性过冲。
    Overshoot = 6,
}

impl EasingPreset {
    /// 获取预设对应的控制点。
    #[must_use]
    pub const fn curve(self) -> CubicBezier {
        match self {
            Self::EaseInOut => CubicBezier::EASE_IN_OUT,
            Self::Linear => CubicBezier::LINEAR,
            Self::EaseIn => CubicBezier::EASE_IN,
            Self::EaseOut => CubicBezier::EASE_OUT,
            Self::Cinematic => CubicBezier::CINEMATIC,
            Self::Snap => CubicBezier::SNAP,
            Self::Overshoot => CubicBezier::OVERSHOOT,
        }
    }
}

#[inline]
fn sample_bezier_axis(a1: f64, a2: f64, u: f64) -> f64 {
    let inv = 1.0 - u;
    3.0 * inv * inv * u * a1 + 3.0 * inv * u * u * a2 + u * u * u
}

#[inline]
fn sample_bezier_deriv(a1: f64, a2: f64, u: f64) -> f64 {
    let inv = 1.0 - u;
    3.0 * inv * inv * a1 + 6.0 * inv * u * (a2 - a1) + 3.0 * u * u * (1.0 - a2)
}

/// 给定时间进度 `t ∈ [0, 1]` 与控制点 `(x1, y1, x2, y2)`，以牛顿-二分混合法精确求解缓动值 `y(t)`。
#[must_use]
pub fn eval_cubic_bezier(x1: f64, y1: f64, x2: f64, y2: f64, t: f64) -> f64 {
    if t <= 0.0 {
        return 0.0;
    }
    if t >= 1.0 {
        return 1.0;
    }
    let cx1 = x1.clamp(0.0, 1.0);
    let cx2 = x2.clamp(0.0, 1.0);
    if (cx1 - y1).abs() < 1e-6 && (cx2 - y2).abs() < 1e-6 {
        return t;
    }

    let mut u = t;
    let mut lo = 0.0_f64;
    let mut hi = 1.0_f64;
    for _ in 0..8 {
        let x = sample_bezier_axis(cx1, cx2, u) - t;
        if x.abs() < 1e-6 {
            break;
        }
        if x > 0.0 {
            hi = u;
        } else {
            lo = u;
        }
        let d = sample_bezier_deriv(cx1, cx2, u);
        if d.abs() > 1e-6 {
            let next = u - x / d;
            if next > lo && next < hi {
                u = next;
                continue;
            }
        }
        u = f64::midpoint(lo, hi);
    }
    sample_bezier_axis(y1, y2, u)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cubic_bezier_endpoints_and_monotonicity() {
        let c = CubicBezier::EASE_IN_OUT;
        assert!((eval_cubic_bezier(c.x1, c.y1, c.x2, c.y2, 0.0) - 0.0).abs() < 1e-6);
        assert!((eval_cubic_bezier(c.x1, c.y1, c.x2, c.y2, 0.5) - 0.5).abs() < 1e-4);
        assert!((eval_cubic_bezier(c.x1, c.y1, c.x2, c.y2, 1.0) - 1.0).abs() < 1e-6);

        let mut prev = 0.0;
        for i in 1..=20 {
            let t = f64::from(i) / 20.0;
            let v = eval_cubic_bezier(c.x1, c.y1, c.x2, c.y2, t);
            assert!(v >= prev - 1e-6);
            prev = v;
        }
    }
}
