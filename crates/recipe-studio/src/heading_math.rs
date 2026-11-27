// SPDX-License-Identifier: LicenseRef-Proprietary

//! EIS 航向角所需的标量三角函数，逐位复刻已观测到的 macOS arm64 系统 libm。
//!
//! 这些是**算术源码**，不是对 Apple 或 DJI 库的运行期调用：整条增稳链的输出依赖它们的
//! 最低位，换用平台 libm 会让不同 OS 版本产生不同的成片。
//!
//! 迁移时逐字保留了原有的多项式系数、fma 顺序与分支结构。这里没有"可以顺手整理"的余地：
//! 重排任何一步都会改变结果，而这些函数存在的全部理由就是结果逐位可复现。改进精度属于
//! 新的配方版本。
//!
//! 要求常规的 round-to-nearest 浮点环境。
//!
//! ## 浮点收缩
//!
//! C++ 在两个函数体内都用 `#pragma clang fp contract(off)` 关闭了收缩，这里逐位一致：
//! 显式的 `std::fma` 写成 [`f64::mul_add`]，其余乘加保留各自的舍入。
//!
//! 系数用 [`f64::from_bits`] 写出位模式（注释里给出 C++ 的十六进制浮点字面量），因为
//! Rust 没有十六进制浮点字面量，而十进制写法无法一眼核对是否逐位相同。

/// `0x1.921fb54442d18p-1`（π/4）：超过它才需要做象限约减。
const QUARTER_PI: f64 = f64::from_bits(0x3fe9_21fb_5444_2d18);
/// `0x1.45f306dc9c883p-1`（2/π）。
const TWO_OVER_PI: f64 = f64::from_bits(0x3fe4_5f30_6dc9_c883);
/// `0x1.921fb54440000p+0`：π/2 的高位部分。
const HALF_PI_HEAD: f64 = f64::from_bits(0x3ff9_21fb_5444_0000);
/// `0x1.68c234c4c0000p-39`：π/2 的中间部分。
const HALF_PI_MIDDLE: f64 = f64::from_bits(0x3d86_8c23_4c4c_0000);
/// `0x1.98a2e03707345p-77`：π/2 的尾部。
const HALF_PI_TAIL: f64 = f64::from_bits(0x3b29_8a2e_0370_7345);

/// 余弦分支的多项式系数，按 Horner 求值顺序排列（首项是最内层的乘数）。
const COSINE_COEFFICIENTS: [f64; 7] = [
    // -0x1.8fa49a0861a9bp-37
    f64::from_bits(0xbda8_fa49_a086_1a9b),
    // 0x1.1ee9d7b4e3f05p-29
    f64::from_bits(0x3e21_ee9d_7b4e_3f05),
    // -0x1.27e4f7eac4bc6p-22
    f64::from_bits(0xbe92_7e4f_7eac_4bc6),
    // 0x1.a01a019c844f5p-16
    f64::from_bits(0x3efa_01a0_19c8_44f5),
    // -0x1.6c16c16c14f91p-10
    f64::from_bits(0xbf56_c16c_16c1_4f91),
    // 0x1.555555555554bp-5
    f64::from_bits(0x3fa5_5555_5555_554b),
    -0.5,
];

/// 正弦分支的多项式系数，按 Horner 求值顺序排列。
const SINE_COEFFICIENTS: [f64; 6] = [
    // 0x1.5d8fd1fd19ccdp-33
    f64::from_bits(0x3de5_d8fd_1fd1_9ccd),
    // -0x1.ae5e5a9291f5dp-26
    f64::from_bits(0xbe5a_e5e5_a929_1f5d),
    // 0x1.71de3567d48a1p-19
    f64::from_bits(0x3ec7_1de3_567d_48a1),
    // -0x1.a01a019bfdf03p-13
    f64::from_bits(0xbf2a_01a0_19bf_df03),
    // 0x1.111111110f7d0p-7
    f64::from_bits(0x3f81_1111_1110_f7d0),
    // -0x1.5555555555548p-3
    f64::from_bits(0xbfc5_5555_5555_5548),
];

/// 半角正弦。限定 `|x| <= 2`：atan2 导出的 EIS 航向半角落在该范围内，超出范围返回
/// NaN 而不是外推——外推会给出看似合理但错误的姿态。
#[must_use]
pub fn heading_half_angle_sin(input: f64) -> f64 {
    if !input.is_finite() || input.abs() > 2.0 {
        return f64::NAN;
    }
    if input == 0.0 {
        return input;
    }
    let x = input.abs();
    let mut high = 0.0_f64;
    let mut low = x;
    let mut cosine = false;
    if x > QUARTER_PI {
        // 三段 π/2 的 Cody-Waite 约减；|x| <= 2 时象限只可能是 0 或 1。
        let quadrant = (x * TWO_OVER_PI).round_ties_even();
        let head = quadrant * HALF_PI_HEAD;
        let middle = quadrant * HALF_PI_MIDDLE;
        let tail = quadrant * HALF_PI_TAIL;
        let difference = x - head;
        high = difference - middle;
        let residual = difference - high;
        low = (residual - middle) - tail;
        cosine = quadrant == 1.0;
    }
    let result = if cosine {
        let cross = high * low;
        let square = high.mul_add(high, cross + cross);
        let mut p = square.mul_add(COSINE_COEFFICIENTS[0], COSINE_COEFFICIENTS[1]);
        for &coefficient in &COSINE_COEFFICIENTS[2..] {
            p = square.mul_add(p, coefficient);
        }
        square.mul_add(p, 1.0)
    } else {
        let reduced = high + low;
        let square = reduced * reduced;
        let mut p = square.mul_add(SINE_COEFFICIENTS[0], SINE_COEFFICIENTS[1]);
        for &coefficient in &SINE_COEFFICIENTS[2..] {
            p = square.mul_add(p, coefficient);
        }
        let correction = square * p;
        reduced.mul_add(correction, low) + high
    };
    result.copysign(input)
}

/// `0x1.921fb54440000p+1`：π 的高位部分。
const PI_HEAD: f64 = f64::from_bits(0x4009_21fb_5444_0000);
/// `0x1.68c234c4c6629p-38`：π 的低位部分。
const PI_TAIL: f64 = f64::from_bits(0x3d96_8c23_4c4c_6629);
/// `0x1.921fb54440000p-1`：π/4 的高位部分。
const QUARTER_PI_HEAD: f64 = f64::from_bits(0x3fe9_21fb_5444_0000);
/// `0x1.68c234c4c6629p-40`：π/4 的低位部分。
const QUARTER_PI_TAIL: f64 = f64::from_bits(0x3d76_8c23_4c4c_6629);
/// `0x1.68c234c4c6629p-39`：π/2 的低位部分（高位与 [`HALF_PI_HEAD`] 相同）。
const HALF_PI_TAIL_ATAN: f64 = f64::from_bits(0x3d86_8c23_4c4c_6629);
/// `0x1p+256`。
const TWO_POW_256: f64 = f64::from_bits(0x4ff0_0000_0000_0000);
/// `0x1p-256`。
const TWO_POW_MINUS_256: f64 = f64::from_bits(0x2ff0_0000_0000_0000);
/// `0x1p+128`。
const TWO_POW_128: f64 = f64::from_bits(0x47f0_0000_0000_0000);
/// `0x1p-64`。
const TWO_POW_MINUS_64: f64 = f64::from_bits(0x3bf0_0000_0000_0000);
/// `0x1p-128`。
const TWO_POW_MINUS_128: f64 = f64::from_bits(0x37f0_0000_0000_0000);

/// 参数约减用的三档比例。
const REDUCTION_FACTORS: [f64; 3] = [0.5, 0.25, 0.125];
/// `atan(factor)` 的高位：`0x1.dac6705600000p-2`、`0x1.f5b75f92c0000p-3`、
/// `0x1.fd5ba9aac0000p-4`。
const REDUCTION_HEADS: [f64; 3] = [
    f64::from_bits(0x3fdd_ac67_0560_0000),
    f64::from_bits(0x3fcf_5b75_f92c_0000),
    f64::from_bits(0x3fbf_d5ba_9aac_0000),
];
/// `atan(factor)` 的低位：`0x1.bb4f68adfc88cp-38`、`0x1.01bac55b71e7cp-40`、
/// `0x1.7b6e32c89798ap-43`。
const REDUCTION_TAILS: [f64; 3] = [
    f64::from_bits(0x3d9b_b4f6_8adf_c88c),
    f64::from_bits(0x3d70_1bac_55b7_1e7c),
    f64::from_bits(0x3d47_b6e3_2c89_798a),
];

/// `-0x1.555555555548fp-2`。
const ATAN_C1: f64 = f64::from_bits(0xbfd5_5555_5555_548f);
/// `-0x1.027f9f7e28f03p-59`。
const ATAN_C1_TAIL: f64 = f64::from_bits(0xbc40_27f9_f7e2_8f03);
/// `0x1.2c93f48b79173p-4`。
const ATAN_TAIL_SCALE: f64 = f64::from_bits(0x3fb2_c93f_48b7_9173);
/// `-0x1.0bd56e27c9fd4p+1`。
const ATAN_P0_SHIFT: f64 = f64::from_bits(0xc000_bd56_e27c_9fd4);
/// `0x1.af261ae1512b6p+0`。
const ATAN_P0_CONSTANT: f64 = f64::from_bits(0x3ffa_f261_ae15_12b6);
/// `0x1.b594d97787601p-1`。
const ATAN_P1_SHIFT: f64 = f64::from_bits(0x3feb_594d_9778_7601);
/// `0x1.9e459e5bf3b17p+0`。
const ATAN_P1_CONSTANT: f64 = f64::from_bits(0x3ff9_e459_e5bf_3b17);

/// IEEE 754 binary64 的偏置指数字段。
fn exponent(value: f64) -> u32 {
    // 掩码后只剩 11 位，转换无损。
    ((value.to_bits() >> 52) & 2047) as u32
}

/// 有限轴的 atan2，保留标量系统 libm 的运算顺序。
///
/// NaN 或无穷轴是非法的 EIS 输入，返回 NaN，不回退到平台 libm。
#[must_use]
#[expect(
    clippy::float_cmp,
    reason = "参考实现按位比较 den 与 n 的相等，近似比较会换分支"
)]
pub fn heading_atan2(y: f64, x: f64) -> f64 {
    if !x.is_finite() || !y.is_finite() {
        return f64::NAN;
    }
    let mut sign: f64 = if y.is_sign_negative() { -1.0 } else { 1.0 };
    let mut low = 0.0_f64.copysign(y);
    let mut high = low;
    let mut n = y.abs();
    let mut den = x;
    if x.is_sign_negative() {
        high = sign.mul_add(PI_HEAD, low);
        low = sign.mul_add(PI_TAIL, low);
        sign = -sign;
        den = x.abs();
    }
    if den == n {
        if n != 0.0 {
            high = sign.mul_add(QUARTER_PI_HEAD, high);
            low = sign.mul_add(QUARTER_PI_TAIL, low);
        }
        return low + high;
    }
    if den < n {
        high = sign.mul_add(HALF_PI_HEAD, high);
        low = sign.mul_add(HALF_PI_TAIL_ATAN, low);
        sign = -sign;
        core::mem::swap(&mut den, &mut n);
    }
    let mut den_low = 0.0_f64;
    let e = exponent(den);
    let mut reduce = true;
    if e <= 511 {
        den *= TWO_POW_256;
        n *= TWO_POW_256;
    } else if e >= 1535 {
        if exponent(n) < 1531 {
            reduce = false;
        } else {
            den *= TWO_POW_MINUS_256;
            n *= TWO_POW_MINUS_256;
        }
    }
    if reduce {
        for ((&factor, &head), &tail) in REDUCTION_FACTORS
            .iter()
            .zip(&REDUCTION_HEADS)
            .zip(&REDUCTION_TAILS)
        {
            if n >= den * factor {
                let sum = n.mul_add(factor, den);
                let difference = den - sum;
                let error = n.mul_add(factor, difference);
                n = den.mul_add(-factor, n);
                den_low += error;
                high = sign.mul_add(head, high);
                low = sign.mul_add(tail, low);
                den = sum;
            }
        }
    }
    // C++ 这里是无符号减法；保留其回绕语义。
    let gap = exponent(den).wrapping_sub(exponent(n));
    if gap > 30 {
        if gap >= 61 && high != 0.0 {
            return low + high;
        }
        let mut small = (sign * n) / den;
        small *= TWO_POW_128;
        let corrected = small.mul_add(-TWO_POW_MINUS_64, small);
        let tail = corrected.mul_add(TWO_POW_MINUS_128, low);
        if small != 0.0 {
            low = tail;
        }
        return low + high;
    }
    n *= sign;
    let ratio = n / den;
    let square = ratio * ratio;
    let mut residual = (-ratio).mul_add(den, n);
    residual = (-den_low).mul_add(ratio, residual) / den;
    let mut correction = square * ATAN_C1;
    let factor = correction + 1.0;
    let roundoff = 1.0 - factor;
    correction = (correction + roundoff) + ATAN_C1_TAIL;
    let head = ratio * factor;
    let product_error = ratio.mul_add(factor, -head);
    correction = ratio.mul_add(correction, product_error);
    residual = residual.mul_add(factor, correction);
    let mut tail = ratio * ATAN_TAIL_SCALE;
    let p0 = square.mul_add(square + ATAN_P0_SHIFT, ATAN_P0_CONSTANT) * square;
    let p1 = square.mul_add(square + ATAN_P1_SHIFT, ATAN_P1_CONSTANT) * square;
    tail = (tail * p1) * p0;
    let sum = high + head;
    let sum_error = head + (high - sum);
    low += tail;
    // IEEE 加法可交换，与 C++ 的 low + residual 逐位相同。
    residual += low;
    sum + (sum_error + residual)
}
