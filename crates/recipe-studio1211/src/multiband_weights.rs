// SPDX-License-Identifier: LicenseRef-Proprietary

//! studio1211 配方的多频带融合权重。
//!
//! 这些权重决定接缝两侧如何过渡。它们是复刻自参考实现的**数值行为**，不是"看起来合理的
//! 过渡曲线"：夹取顺序、区间修复的分支、以及 floor/fmin 的先后都会改变最低位，而最低位
//! 在长序列上累积成可见的接缝亮度跳变。
//!
//! 因此这里逐字保留原有的运算顺序，并与旧实现逐位对照。想改进过渡曲线是另一件事，属于
//! 新配方版本，不能就地改写既有参考语义。
//!
//! C++ 源文件以 `-ffp-contract=off` 编译，本模块与之逐位一致（Rust 从不隐式收缩）。
//!
//! 线性融合的主图权重也放在这里：两种构造在参考实现里同属融合权重，因此和多频段的权重
//! 放在一起，而不是留在编排层。

/// 逐像素融合权重。`image_l` 是上方（先投影）的 warp 视图，`image_r` 是下方。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MultiBandWeights {
    /// 低频带中 `image_r` 的权重。
    pub low_image_r: f32,
    /// 高频带中 `image_r` 的权重。
    pub high_image_r: f32,
    /// 高频分量的放大系数。
    pub high_frequency_scale: f32,
}

impl Default for MultiBandWeights {
    fn default() -> Self {
        Self {
            low_image_r: 0.0,
            high_image_r: 0.0,
            high_frequency_scale: 1.0,
        }
    }
}

/// C 的 `fmin(fmax(value, low), high)`；`f32::max`/`f32::min` 与 `fmax`/`fmin` 同样忽略 NaN。
fn clamp_float(value: f32, low: f32, high: f32) -> f32 {
    value.max(low).min(high)
}

/// `std::min`：`b < a ? b : a`。NaN 行为与 `f32::min` 不同，因此单独写出。
fn std_min_f32(a: f32, b: f32) -> f32 {
    if b < a { b } else { a }
}

/// `std::max`：`a < b ? b : a`。
fn std_max_f32(a: f32, b: f32) -> f32 {
    if a < b { b } else { a }
}

/// `std::clamp` 的整数版本：不像 `i32::clamp` 那样在 `low > high` 时 panic。
fn std_clamp_i32(value: i32, low: i32, high: i32) -> i32 {
    if value < low {
        low
    } else if high < value {
        high
    } else {
        value
    }
}

fn right_weight(y: f32, begin: f32, end: f32) -> f32 {
    if y < begin {
        return 0.0;
    }
    if y > end {
        return 1.0;
    }
    (clamp_float(y, begin, end) - begin) / (end - begin)
}

/// 非 seam 路径的区间修复：参考 shader 的 select 不夹取修复后的端点，因此这里也不夹取。
#[expect(
    clippy::neg_cmp_op_on_partial_ord,
    reason = "NaN 端点也要走修复分支，与 shader 的 select 一致"
)]
fn repair_opt_interval(begin: f32, end: &mut f32) {
    if !(*end > begin) {
        *end = begin + 1.0;
    }
}

/// seam 路径的双分支修复。两条分支的差别只在最后一行附近才显现，但那正是全景图上下极点
/// 的位置。
fn repair_seam_interval(last_row: f32, begin: &mut f32, end: &mut f32) {
    if *end > *begin {
        return;
    }
    let advanced = (*begin + 1.0).min(last_row);
    if advanced > *begin {
        *end = advanced;
        return;
    }
    *begin = (advanced - 1.0).max(0.0);
    *end = advanced;
}

/// 极点附近抬高高频权重：全景投影在极点处横向被极度拉伸。
fn high_frequency_scale(y: f32, height: f32) -> f32 {
    let center = height * 0.5;
    let pole_weight = if y < center {
        y / center
    } else {
        (height - y) / center
    };
    1.0 + pole_weight * 0.5
}

fn unusable_height(panorama_height: usize) -> bool {
    panorama_height == 0 || panorama_height > i32::MAX as usize
}

/// 非 seam 路径的权重构造。参考实现使用 `band_step = 2`。
#[must_use]
pub fn multi_band_low_high_weights(
    image_l_last_valid_row: i32,
    image_r_first_valid_row: i32,
    panorama_height: usize,
    row: usize,
    band_step: i32,
) -> MultiBandWeights {
    let mut output = MultiBandWeights::default();
    if unusable_height(panorama_height) {
        return output;
    }

    let height = panorama_height as f32;
    let last_row = (panorama_height - 1) as f32;
    let y = row.min(panorama_height - 1) as f32;
    let image_l = image_l_last_valid_row as f32;
    let image_r = image_r_first_valid_row as f32;
    let delta = image_l - image_r;
    let half_floor = (delta * 0.5).floor();

    let low_cap = half_floor.min(110.0);
    let low_margin = (delta - low_cap) * 0.5;
    let low_begin = clamp_float(image_r + low_margin, 0.0, last_row);
    let mut low_end = clamp_float(image_l - low_margin, 0.0, last_row);
    repair_opt_interval(low_begin, &mut low_end);

    let high_cap = half_floor.min(band_step as f32);
    let high_margin = (delta - high_cap) * 0.5;
    let high_begin = clamp_float(image_r + high_margin, 0.0, last_row);
    let mut high_end = clamp_float(image_l - high_margin, 0.0, last_row);
    repair_opt_interval(high_begin, &mut high_end);

    output.low_image_r = right_weight(y, low_begin, low_end);
    output.high_image_r = right_weight(y, high_begin, high_end);
    output.high_frequency_scale = high_frequency_scale(y, height);
    output
}

/// seam 居中路径的权重构造。低频带最宽 110 行，高频带宽 `band_step` 行。
#[must_use]
pub fn multi_band_seam_low_high_weights(
    image_l_last_valid_row: i32,
    image_r_first_valid_row: i32,
    seam_y: i32,
    panorama_height: usize,
    row: usize,
    band_step: i32,
) -> MultiBandWeights {
    // 区间退化时用最小宽度兜底，避免除零产生 inf/NaN 传播到成片。
    const MINIMUM_WIDTH: f32 = 1.0e-6;

    let mut output = MultiBandWeights::default();
    if unusable_height(panorama_height) {
        return output;
    }

    let height = panorama_height as f32;
    let last_row = (panorama_height - 1) as f32;
    let y = row.min(panorama_height - 1) as f32;
    let image_l = image_l_last_valid_row as f32;
    let image_r = image_r_first_valid_row as f32;
    let seam = seam_y as f32;
    let delta = image_l - image_r;

    // 参考实现的字面值 0.05：先把两段过渡夹到有效重叠的内部 90%，再围绕 seam 居中。
    let inner_begin = clamp_float(image_r + delta * 0.05, 0.0, last_row);
    let inner_end = clamp_float(image_l - delta * 0.05, 0.0, last_row);

    let requested_low_end = (seam + 55.0).min(inner_end);
    let mut low_begin = (requested_low_end - 110.0).max(inner_begin);
    let mut low_end = (low_begin + 110.0).min(inner_end);
    low_begin = clamp_float(low_begin, 0.0, last_row);
    low_end = clamp_float(low_end, 0.0, last_row);
    repair_seam_interval(last_row, &mut low_begin, &mut low_end);

    let high_width = band_step as f32;
    let requested_high_end = (seam + high_width * 0.5).min(inner_end);
    let mut high_begin = (requested_high_end - high_width).max(inner_begin);
    let mut high_end = (high_begin + high_width).min(inner_end);
    high_begin = clamp_float(high_begin, 0.0, last_row);
    high_end = clamp_float(high_end, 0.0, last_row);
    repair_seam_interval(last_row, &mut high_begin, &mut high_end);

    let low_width = (low_end - low_begin).max(MINIMUM_WIDTH);
    let high_interval = (high_end - high_begin).max(MINIMUM_WIDTH);
    output.low_image_r = if y < low_begin {
        0.0
    } else if y > low_end {
        1.0
    } else {
        (clamp_float(y, low_begin, low_end) - low_begin) / low_width
    };
    output.high_image_r = if y < high_begin {
        0.0
    } else if y > high_end {
        1.0
    } else {
        (clamp_float(y, high_begin, high_end) - high_begin) / high_interval
    };
    output.high_frequency_scale = high_frequency_scale(y, height);
    output
}

/// 非 seam 线性路径的过渡区间（整数行）。返回 `(begin, end)`，保证 `begin <= end`。
///
/// 四分之一位移用 float 截断算出来——参考实现的整数转换（AIR 的
/// `air.convert.s.i32.f.f32`）向零截断，改成四舍五入会让过渡带整体挪半行。边界相减在
/// C++ 中溢出属未定义行为，这里按补码环绕。
fn novel_linear_interval(
    image_l_last_valid_row: i32,
    image_r_first_valid_row: i32,
    last_row: i32,
) -> (i32, i32) {
    let delta = image_l_last_valid_row.wrapping_sub(image_r_first_valid_row);
    let half = (delta as f32 * 0.5) as i32;
    let quarter = delta.wrapping_sub(half) / 2;
    let mut begin = std_clamp_i32(image_r_first_valid_row.wrapping_add(quarter), 0, last_row);
    let mut end = std_clamp_i32(image_l_last_valid_row.wrapping_sub(quarter), 0, last_row);
    if end <= begin {
        if begin < last_row {
            end = begin + 1;
        } else if end > 0 {
            begin = end - 1;
        }
    }
    (begin, end)
}

fn clamped_row(row: usize, last_row: i32) -> i32 {
    if row > last_row as usize {
        last_row
    } else {
        row as i32
    }
}

/// 线性融合的主图权重（非 seam 路径）。
///
/// 非 seam 路径把重叠区的中间一半作为过渡带。
#[must_use]
pub fn novel_linear_master_weight(
    image_l_last_valid_row: i32,
    image_r_first_valid_row: i32,
    panorama_height: usize,
    row: usize,
) -> f32 {
    if unusable_height(panorama_height) {
        return 0.0;
    }

    let height = panorama_height as i32;
    let last_row = height - 1;
    let (begin, end) =
        novel_linear_interval(image_l_last_valid_row, image_r_first_valid_row, last_row);
    let y = std_clamp_i32(clamped_row(row, last_row), begin, end);
    (y - begin) as f32 / (end - begin) as f32
}

/// 线性融合的主图权重（seam 路径）。
///
/// 以接缝行为中心取 110 行，两端各留 5% 余量——和接缝混合核用的是同一套几何。
#[must_use]
pub fn seam_linear_master_weight(
    image_l_last_valid_row: i32,
    image_r_first_valid_row: i32,
    seam_y: i32,
    panorama_height: usize,
    row: usize,
) -> f32 {
    if unusable_height(panorama_height) {
        return 0.0;
    }

    let height = panorama_height as i32;
    let last_row = height - 1;
    let delta = image_l_last_valid_row.wrapping_sub(image_r_first_valid_row) as f32;
    let inner_begin = image_r_first_valid_row as f32 + delta * 0.05;
    let inner_end = image_l_last_valid_row as f32 - delta * 0.05;
    let requested_end = std_min_f32(seam_y.wrapping_add(55) as f32, inner_end);
    let begin_value = std_max_f32(requested_end - 110.0, inner_begin);
    let begin = std_clamp_i32(begin_value as i32, 0, last_row);
    let mut end = std_clamp_i32(
        std_min_f32(begin_value + 110.0, inner_end) as i32,
        0,
        last_row,
    );
    if end <= begin {
        // AIR 内核刻意不夹取这个修复值，因此 begin 位于末行时会得到 end == height。
        end = begin + 1;
    }

    let y = clamped_row(row, last_row);
    if y < begin {
        return 0.0;
    }
    if y > end {
        return 1.0;
    }
    (y - begin) as f32 / (end - begin) as f32
}

/// 与 [`novel_linear_master_weight`] 同一条曲线，但把过渡带再收进画面中部的
/// [0.35H, 0.65H]。
///
/// 窄化的两行**顺序不能交换**：`narrowed_begin` 取 `min(lower_limit, end - 1)`，
/// `narrowed_end` 取 `max(upper_limit, narrowed_begin + 1)`——后者依赖前者。交换之后在
/// 过渡带本就很窄时会得到 begin > end，权重变成负数或除零，而那不报错。
///
/// 另：`(delta as f32 * 0.5) as i32` 逐字来自 AIR，但它**不承重**——整数除法同样向零
/// 截断，两者在 |delta| ≤ 2×10⁶ 内一处都不差，首个分叉在 delta = 2²⁴ + 3（那时
/// `delta as f32` 自己已经舍入）。保留写法是逐字搬运的规则，不是因为它改变结果。
#[must_use]
pub fn novel_linear_shrink_master_weight(
    image_l_last_valid_row: i32,
    image_r_first_valid_row: i32,
    panorama_height: usize,
    row: usize,
) -> f32 {
    if panorama_height < 2 || panorama_height > i32::MAX as usize {
        return 0.0;
    }

    let height = panorama_height as i32;
    let last_row = height - 1;
    let (begin, end) =
        novel_linear_interval(image_l_last_valid_row, image_r_first_valid_row, last_row);

    let lower_limit = (height as f32 * 0.35) as i32;
    let upper_limit = (height as f32 * 0.65) as i32;
    let narrowed_begin = begin.max(lower_limit.min(end - 1));
    let narrowed_end = end.min(upper_limit.max(narrowed_begin + 1));
    let y = std_clamp_i32(clamped_row(row, last_row), narrowed_begin, narrowed_end);
    (y - narrowed_begin) as f32 / (narrowed_end - narrowed_begin) as f32
}
