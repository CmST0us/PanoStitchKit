// SPDX-License-Identifier: LicenseRef-Proprietary

//! studio1211 配方的曝光补偿数值核心。
//!
//! 补偿决定两路交接处的亮度与色度如何对齐。它的失败方式不是崩溃，而是成片上出现一条
//! 肉眼可见的亮度台阶——因此这里的运算顺序、fma 位置与夹取边界都是数值契约，逐字保留
//! 自参考实现。
//!
//! ## 浮点收缩
//!
//! C++ 的 `exposure.cpp` 刻意**没有**关闭浮点收缩：参考结果依赖 clang 在 arm64 上默认的
//! `-ffp-contract=on`（同一表达式内的 `a * b + c` 被融合），关闭后与参考有上万处位差。
//! Rust 从不做隐式收缩，按仓库约定也不去模拟它：这里只把 C++ 显式的 `std::fma` 写成
//! `mul_add`，其余照写普通算术。因此本单元与 C++ 允许最低有效位级别的差异，由成片
//! 对比判定。
//!
//! `std::min` / `std::max` / `std::clamp` 对 NaN 的行为与 Rust 的 `f32::min` / `max` /
//! `clamp` 不同，这里用逐字复刻 C++ 比较顺序的私有辅助函数。

/// Studio 的 Y/Cr/Cb 表示：三个分量都在 0..100，中性色度为 50。
///
/// 这不是任何标准的 YCbCr——range 与偏移都是这条管线自己的约定。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct YCrCb100 {
    /// 亮度，0..100。
    pub y: f32,
    /// 红色差，0..100，中性 50。
    pub cr: f32,
    /// 蓝色差，0..100，中性 50。
    pub cb: f32,
}

impl Default for YCrCb100 {
    fn default() -> Self {
        Self {
            y: 0.0,
            cr: 50.0,
            cb: 50.0,
        }
    }
}

/// 单个通道的重叠匹配权重。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChannelSolveWeights {
    /// 重叠区匹配项权重。
    pub overlap_match: f32,
    /// 向单位增益的正则化权重。
    pub unity_regularization: f32,
}

impl Default for ChannelSolveWeights {
    fn default() -> Self {
        Self {
            overlap_match: 0.1,
            unity_regularization: 120.0,
        }
    }
}

/// 三个通道的求解权重。
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SolveWeights {
    /// 亮度通道。
    pub y: ChannelSolveWeights,
    /// Cr 通道。
    pub cr: ChannelSolveWeights,
    /// Cb 通道。
    pub cb: ChannelSolveWeights,
}

/// 一个水平块的场景测量值，来自两张归一化 24-bin 亮度直方图。
///
/// `peak_mass` 是较小的局部三 bin 峰值质量；`spread_mass` 是较大的峰距加权质量。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SceneMetrics {
    /// 两张直方图的余弦相似度。
    pub cosine_similarity: f32,
    /// 较小的局部三 bin 峰值质量。
    pub peak_mass: f32,
    /// 较大的峰距加权质量。
    pub spread_mass: f32,
    /// 直方图状态；2 表示不可用。
    pub valid: i32,
    /// 是否为边界块（只有一侧有邻居）。
    pub boundary: bool,
}

impl Default for SceneMetrics {
    fn default() -> Self {
        Self {
            cosine_similarity: 1.0,
            peak_mass: 1.0,
            spread_mass: 0.0,
            valid: 1,
            boundary: false,
        }
    }
}

/// 一个通道上下两路的增益。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChannelGainPair {
    /// 上路增益。
    pub upper: f32,
    /// 下路增益。
    pub lower: f32,
}

impl Default for ChannelGainPair {
    fn default() -> Self {
        Self {
            upper: 1.0,
            lower: 1.0,
        }
    }
}

/// 增益的上下界。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GainBounds {
    /// 下界。
    pub minimum: f32,
    /// 上界。
    pub maximum: f32,
}

impl Default for GainBounds {
    fn default() -> Self {
        Self {
            minimum: 1.0,
            maximum: 1.0,
        }
    }
}

// Rec.601 亮度系数。参考实现以 binary32 的完整十进制展开给出；这里写的是同一个 f32 值的
// 最短十进制形式，逐位相同。
const RED_LUMA: f32 = 0.299;
const GREEN_LUMA: f32 = 0.587;
const BLUE_LUMA: f32 = 0.114;
const CR_SCALE: f32 = 0.713;
const CB_SCALE: f32 = 0.564;

/// C++ `std::min(a, b)`：`b < a ? b : a`。
fn cpp_min(a: f32, b: f32) -> f32 {
    if b < a { b } else { a }
}

/// C++ `std::max(a, b)`：`a < b ? b : a`。
fn cpp_max(a: f32, b: f32) -> f32 {
    if a < b { b } else { a }
}

fn clamp01(value: f32) -> f32 {
    cpp_min(cpp_max(value, 0.0), 1.0)
}

/// 一个通道在"峰值集中"与"场景平坦"两组权重之间做双线性插值所需的取值。
struct WeightCorners {
    conservative_match: f32,
    peak_match: f32,
    peak_regularization: f32,
    conservative_regularization: f32,
    flat_match: f32,
    flat_regularization: f32,
}

// 在"峰值集中"与"场景平坦"两组权重之间做双线性插值。
fn interpolate_solve_weights(
    peak_amount: f32,
    scene_amount: f32,
    corners: &WeightCorners,
    global_scale: f32,
) -> ChannelSolveWeights {
    let match_at_peak = peak_amount.mul_add(
        corners.peak_match - corners.conservative_match,
        corners.conservative_match,
    );
    let regularization_at_peak = peak_amount.mul_add(
        corners.peak_regularization - corners.conservative_regularization,
        corners.conservative_regularization,
    );
    ChannelSolveWeights {
        overlap_match: scene_amount.mul_add(corners.flat_match - match_at_peak, match_at_peak)
            * global_scale,
        unity_regularization: scene_amount.mul_add(
            corners.flat_regularization - regularization_at_peak,
            regularization_at_peak,
        ) * global_scale,
    }
}

/// 归一化 RGB → Studio Y/Cr/Cb 的精确转换。
#[must_use]
pub fn rgb_to_y_cr_cb100(red: f32, green: f32, blue: f32) -> YCrCb100 {
    let y_normalized = red * RED_LUMA + green * GREEN_LUMA + blue * BLUE_LUMA;
    YCrCb100 {
        y: y_normalized * 100.0,
        cr: (red - y_normalized) * (CR_SCALE * 100.0) + 50.0,
        cb: (blue - y_normalized) * (CB_SCALE * 100.0) + 50.0,
    }
}

/// Studio Y/Cr/Cb → 归一化 RGB 的精确转换。
#[must_use]
pub fn y_cr_cb100_to_rgb(color: &YCrCb100) -> [f32; 3] {
    // 这些字面量是参考实现里出现的确切 binary32 值（以最短十进制形式写出），不是 1/0.713
    // 之类的重新推导——在 binary32 上重新推导会在最低位上分叉。
    let y = color.y * 0.01;
    let red = y - 0.701_262_3 + color.cr * 0.014_025_246;
    let blue = y - 0.886_524_8 + color.cb * 0.017_730_495;
    let green = (y - red * RED_LUMA - blue * BLUE_LUMA) * 1.703_577_5;
    [red, green, blue]
}

/// 根据场景测量值选择求解权重。
///
/// 直方图不可用、峰值不足或分散过大时，退回保守权重——保守不等于"随便给个值"，它是
/// 一组固定的、已验证的取值。
#[must_use]
pub fn adjust_solve_weights(metrics: &SceneMetrics) -> SolveWeights {
    // 比较在 double 上做并带 epsilon：参考实现如此，直接用 float 比较会在阈值附近产生
    // 不同的分支选择。
    const COMPARISON_EPSILON: f64 = 1.0e-5;
    const MINIMUM_PEAK_MASS: f32 = 0.6;
    const BOUNDARY_MAXIMUM_SPREAD: f32 = 0.35;
    const INTERIOR_MAXIMUM_SPREAD: f32 = 0.25;
    let fallback = SolveWeights::default();

    if metrics.valid == 2
        || !metrics.cosine_similarity.is_finite()
        || !metrics.peak_mass.is_finite()
        || !metrics.spread_mass.is_finite()
        || f64::from(metrics.peak_mass - MINIMUM_PEAK_MASS) < COMPARISON_EPSILON
    {
        return fallback;
    }
    let maximum_spread = if metrics.boundary {
        BOUNDARY_MAXIMUM_SPREAD
    } else {
        INTERIOR_MAXIMUM_SPREAD
    };
    if f64::from(metrics.spread_mass - maximum_spread) > COMPARISON_EPSILON {
        return fallback;
    }

    let peak_amount = clamp01((metrics.peak_mass - MINIMUM_PEAK_MASS) / (1.0 - MINIMUM_PEAK_MASS));
    let normalized_spread = cpp_min(cpp_max(metrics.spread_mass, 0.0), BOUNDARY_MAXIMUM_SPREAD)
        / BOUNDARY_MAXIMUM_SPREAD;
    let spread_power = normalized_spread.powf(0.8);
    let normalized_similarity = (metrics.cosine_similarity - 0.45) / 0.45;
    let similarity_term = if normalized_similarity < 0.0 {
        0.3
    } else {
        (1.0 - cpp_min(normalized_similarity, 1.0)) * 0.3
    };
    let mut scene_amount = spread_power.mul_add(0.7, similarity_term);
    let mut global_scale = 1.0;
    if !metrics.boundary {
        scene_amount = clamp01(scene_amount + 0.3);
        global_scale = 0.8;
    }

    SolveWeights {
        y: interpolate_solve_weights(
            peak_amount,
            scene_amount,
            &WeightCorners {
                conservative_match: 0.1,
                peak_match: 12.5,
                peak_regularization: 80.0,
                conservative_regularization: 120.0,
                flat_match: 0.01,
                flat_regularization: 150.0,
            },
            global_scale,
        ),
        cr: interpolate_solve_weights(
            peak_amount,
            scene_amount,
            &WeightCorners {
                conservative_match: 0.1,
                peak_match: 1.2,
                peak_regularization: 100.0,
                conservative_regularization: 120.0,
                flat_match: 0.1,
                flat_regularization: 130.0,
            },
            global_scale,
        ),
        cb: interpolate_solve_weights(
            peak_amount,
            scene_amount,
            &WeightCorners {
                conservative_match: 0.1,
                peak_match: 1.5,
                peak_regularization: 100.0,
                conservative_regularization: 120.0,
                flat_match: 0.1,
                flat_regularization: 130.0,
            },
            global_scale,
        ),
    }
}

/// 求解 2×2 正则化重叠匹配系统。
///
/// `sample_count` 的四条 lane 依次是：上路全部有效像素、上路重叠区、下路重叠区、下路全部
/// 有效像素。
///
/// 行列式为零或非有限时返回单位增益，而不是让 inf/NaN 传播进成片。
#[must_use]
pub fn solve_channel_gains(
    sample_count: &[f32; 4],
    upper_overlap_mean: f32,
    lower_overlap_mean: f32,
    weights: &ChannelSolveWeights,
) -> ChannelGainPair {
    let zero = 0.0_f32;
    let regularized_upper = weights.unity_regularization.mul_add(
        sample_count[1],
        weights.unity_regularization.mul_add(sample_count[0], zero),
    );
    let regularized_lower = weights.unity_regularization.mul_add(
        sample_count[3],
        weights.unity_regularization.mul_add(sample_count[2], zero),
    );
    let twice_match = weights.overlap_match + weights.overlap_match;
    let upper_cross = (twice_match * sample_count[1]) * upper_overlap_mean;
    let lower_cross = (twice_match * sample_count[2]) * lower_overlap_mean;
    let diagonal_upper = upper_cross.mul_add(upper_overlap_mean, regularized_upper);
    let diagonal_lower = lower_cross.mul_add(lower_overlap_mean, regularized_lower);
    let cross_upper_lower = upper_cross * lower_overlap_mean;
    let cross_lower_upper = lower_cross * upper_overlap_mean;
    let determinant =
        diagonal_upper.mul_add(diagonal_lower, -(cross_upper_lower * cross_lower_upper));
    // 退化系统返回单位增益，而不是让 inf/NaN 传播进成片。
    if determinant == 0.0 || !determinant.is_finite() {
        return ChannelGainPair::default();
    }

    let upper_numerator =
        cross_upper_lower.mul_add(regularized_lower, diagonal_lower * regularized_upper);
    let lower_numerator =
        cross_lower_upper.mul_add(regularized_upper, diagonal_upper * regularized_lower);
    let upper = upper_numerator / determinant;
    let lower = lower_numerator / determinant;
    if !upper.is_finite() || !lower.is_finite() {
        return ChannelGainPair::default();
    }
    ChannelGainPair { upper, lower }
}

/// 由块的归一化平均灰度导出的自适应亮度增益边界。
///
/// 这是 CIE-L* 偏移规则，含 0.0001 分母偏置与最终的 [0.5,1] / [1,2] 夹取。
#[must_use]
pub fn luminance_gain_bounds(normalized_mean_gray: f32) -> GainBounds {
    if !normalized_mean_gray.is_finite() {
        return GainBounds::default();
    }
    let mean = cpp_min(cpp_max(normalized_mean_gray, 0.01), 1.0);
    // CIE L*：L = 116 * cbrt(Y) - 16。
    let lightness = mean.cbrt().mul_add(116.0, -16.0);
    let darkness = 1.0 - lightness / 100.0;
    // 暗部允许更大的增益摆动：同样的绝对误差在暗部更不显眼。
    let relative_excursion = darkness.mul_add(0.1, 0.05);
    let excursion = lightness * relative_excursion;

    let inverse_lightness = |value: f32| {
        let clamped = cpp_min(cpp_max(value, 0.0), 100.0);
        let root = (clamped + 16.0) / 116.0;
        (root * root) * root
    };
    // 0.0001 的分母偏置防止极暗块产生巨大的增益。
    let denominator = mean + 0.0001;
    let minimum = cpp_min(
        cpp_max(inverse_lightness(lightness - excursion) / denominator, 0.5),
        1.0,
    );
    let maximum = cpp_min(
        cpp_max(inverse_lightness(lightness + excursion) / denominator, 1.0),
        2.0,
    );
    GainBounds { minimum, maximum }
}
