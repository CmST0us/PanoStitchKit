// SPDX-License-Identifier: LicenseRef-Proprietary

//! 补偿 alpha 曲线。
//!
//! 这条曲线决定补偿增益在接缝两侧如何淡入淡出。它由一条幂曲线、一次双向指数平滑和
//! 一次归一化构成——三步的顺序和各自的舍入都影响结果。
//!
//! 曲线本身是可移植实现，使用系统 libm 的 pow/exp。C++ 在函数级关闭了浮点收缩，这里
//! 逐位一致：每一处乘加都保留各自的舍入，显式的 `fma` 写成 `mul_add`。

use pano_core::{Error, ErrorCode, Result, domain};

/// 曲线参数。
///
/// 普通构造使用 `shape=0.15`、`exponent_start=2.7`、`exponent_end=1/45`（下方的精确 float
/// 字面量）。遮罩的次级曲线用 0.8 与 1/35。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CompensationAlphaOptions {
    /// 主段高度（行数）。
    pub height: usize,
    /// 范围相对 `height` 的倍数。
    pub extent_scale: f32,
    /// 平坦段所占比例。
    pub shape: f32,
    /// 幂指数的起点。
    pub exponent_start: f32,
    /// 幂指数的终点。
    pub exponent_end: f32,
}

impl Default for CompensationAlphaOptions {
    fn default() -> Self {
        Self {
            height: 0,
            extent_scale: 1.0,
            shape: 0.15,
            exponent_start: 2.7,
            exponent_end: 0.022_222_223,
        }
    }
}

/// 渲染高度分支的遮罩布局。每一对按左/右排列：`main` 含 `height` 行，`caps` 含超出的
/// 额外范围，`secondary` 是次级曲线。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CompensationAlphaLayout {
    /// 主段，左/右。
    pub main: [Vec<f32>; 2],
    /// 超出 `height` 的额外范围，左/右。
    pub caps: [Vec<f32>; 2],
    /// 次级曲线，左/右。
    pub secondary: [Vec<f32>; 2],
}

fn invalid(code: ErrorCode, message: &str) -> Error {
    Error::new(domain::CONTRACTS, code, message)
}

/// C++ `std::max(a, b)`：`a < b ? b : a`。NaN 与有符号零的取舍跟随它，而不是
/// `f32::max`。
fn cpp_max_f32(a: f32, b: f32) -> f32 {
    if a < b { b } else { a }
}

/// 生成一条补偿 alpha 曲线，长度为 `ceil(height * extent_scale)`。
///
/// # Errors
///
/// 参数非法、范围非法或过渡段为空返回 [`ErrorCode::InvalidArgument`]。
pub fn create_compensation_alpha(options: &CompensationAlphaOptions) -> Result<Vec<f32>> {
    if options.height == 0
        || options.height > 16384
        || !options.extent_scale.is_finite()
        || options.extent_scale <= 0.0
        || !options.shape.is_finite()
        || options.shape < 0.0
        || options.shape > 1.0
        || !options.exponent_start.is_finite()
        || !options.exponent_end.is_finite()
        || options.exponent_start < 0.0
        || options.exponent_end < 0.0
    {
        return Err(invalid(ErrorCode::InvalidArgument, "补偿 alpha 参数非法"));
    }
    let scaled = options.extent_scale * options.height as f32;
    if !scaled.is_finite() || scaled < 1.0 || scaled > 65536.0 {
        return Err(invalid(ErrorCode::InvalidArgument, "补偿 alpha 的范围非法"));
    }
    let count = scaled.ceil() as usize;
    let transition = count as i32 - ((1.0 - options.shape) * options.height as f32) as i32;
    if transition <= 0 {
        return Err(invalid(
            ErrorCode::InvalidArgument,
            "补偿 alpha 的过渡段为空",
        ));
    }

    let mut out = vec![0.0f32; count];
    let slope = -(options.exponent_start - options.exponent_end);
    for (i, value) in out.iter_mut().enumerate() {
        let t = i as f32 / transition as f32;
        let base = if i < transition as usize { t } else { 1.0 };
        let exponent = cpp_max_f32(0.0, slope.mul_add(t, options.exponent_start));
        *value = base.powf(exponent);
    }

    // 双向指数平滑：正反各走一遍再取平均，避免单向平滑带来的相位偏移。
    let mut reversed = out.clone();
    reversed.reverse();
    let smoothing_size = {
        let candidate = f64::from((scaled * 20.0) / 276.0);
        (if 5.0 < candidate { candidate } else { 5.0 }) as f32
    };
    let alpha = (-1.89712_f32 / smoothing_size).exp();
    for i in 1..count {
        reversed[i] = alpha.mul_add(reversed[i - 1] - reversed[i], reversed[i]);
        out[i] = alpha.mul_add(out[i - 1] - out[i], out[i]);
    }
    reversed.reverse();
    for (value, &back) in out.iter_mut().zip(&reversed) {
        let difference = *value - back;
        // 这一步在 double 上做，然后收窄回 float——参考实现如此。
        *value = f64::from(difference).mul_add(0.5, f64::from(back)) as f32;
    }

    let mut minimum = out[0];
    let mut maximum = out[0];
    for &value in &out[1..] {
        if value < minimum {
            minimum = value;
        }
        // libc++ minmax_element 取最后一个最大值：条件是 !(value < maximum)。
        if value >= maximum {
            maximum = value;
        }
    }
    // 常量曲线归一化后全为 0，而不是除以零。
    if maximum == minimum {
        out.fill(0.0);
    } else {
        let range = maximum - minimum;
        for value in &mut out {
            *value = (*value - minimum) / range;
        }
    }
    Ok(out)
}

/// 生成渲染高度分支的遮罩布局。
///
/// # Errors
///
/// `extent_scale < 1` 或曲线参数非法返回 [`ErrorCode::InvalidArgument`]；该 extent 的
/// 两种取整结果不一致返回 [`ErrorCode::Unsupported`]。
pub fn create_compensation_alpha_layout(
    options: &CompensationAlphaOptions,
) -> Result<CompensationAlphaLayout> {
    if !options.extent_scale.is_finite() || options.extent_scale < 1.0 {
        return Err(invalid(
            ErrorCode::InvalidArgument,
            "补偿布局要求 extent >= 1",
        ));
    }
    let curve = create_compensation_alpha(options)?;

    let height = options.height as f32;
    let extra = cpp_max_f32(0.0, height.mul_add(options.extent_scale, -height).ceil()) as usize;
    // 参考的 initMask 读取 height+extra 项。某些浮点 extent 会让它超过曲线自身独立
    // 取整后的长度；这种情况必须拒绝，而不是截断。
    if extra + options.height != curve.len() {
        return Err(invalid(
            ErrorCode::Unsupported,
            "该 extent 的取整结果不一致",
        ));
    }

    let secondary_options = CompensationAlphaOptions {
        height: options.height,
        shape: 0.8,
        exponent_end: 0.028_571_429,
        ..CompensationAlphaOptions::default()
    };
    let secondary = create_compensation_alpha(&secondary_options)?;

    let caps = curve[..extra].to_vec();
    let main = curve[extra..].to_vec();
    let reversed = |values: &[f32]| values.iter().rev().copied().collect::<Vec<f32>>();
    Ok(CompensationAlphaLayout {
        caps: [caps.clone(), reversed(&caps)],
        main: [main.clone(), reversed(&main)],
        secondary: [secondary.clone(), reversed(&secondary)],
    })
}
