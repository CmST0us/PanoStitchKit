// SPDX-License-Identifier: LicenseRef-Proprietary

//! 与 Metal 逐位一致的浮点运算。
//!
//! GPU 的 `fast::divide` 不是 IEEE 除法：它有自己的近似与舍入。CPU 路径想和 Metal 路径
//! 给出同一张成片，就必须复现它，而不是用精确除法"更准一点"——更准的那条路径会在接缝
//! 过渡带上与 GPU 结果错开一个量化级。
//!
//! 两张表是从实测 M1 Max 反推得到的资产，无法由公式重建。它们以 `include_bytes!` 引入，
//! 类型里写死字节数，所以长度在编译期就被校验；解码按小端逐项进行。

/// 倒数修正表：按 mantissa 索引，每项 2 bit，取值 {-1, 0, +1}。
static CORRECTIONS: &[u8; 1 << 21] =
    include_bytes!("../../../data/provider-host/metal_reciprocal_corrections.bin");

/// 1..16384 的整数倒数，`f32` 位型，小端。
static INTEGER_RECIPROCALS: &[u8; 16384 * 4] =
    include_bytes!("../../../data/provider-host/metal_integer_reciprocals.bin");

/// 表的指数缩放只在这个区间验证过，两端之外不外推。
const LOWEST_VERIFIED_EXPONENT: i32 = 2;
const HIGHEST_VERIFIED_EXPONENT: i32 = 252;

/// Metal 对整数分母求倒数时的实测结果。
///
/// 着色器里写的是 `1.0 / float(n)`，快速数学下它不是 IEEE 除法。表覆盖 1..16384 的分母；
/// 分母超出范围返回 NaN。
#[must_use]
pub fn metal_integer_reciprocal(denominator: usize) -> f32 {
    if denominator == 0 || denominator > 16384 {
        return f32::NAN;
    }
    let offset = (denominator - 1) * 4;
    match INTEGER_RECIPROCALS.get(offset..offset + 4) {
        Some(&[a, b, c, d]) => f32::from_bits(u32::from_le_bytes([a, b, c, d])),
        _ => f32::NAN,
    }
}

/// 复现 Metal 的 fast reciprocal，适用于结果仍是正常数的正常输入。
///
/// 指数缩放只在 2..252 验证过。范围之外返回 NaN 而不是外推。±0 返回同号无穷，与
/// `fast::divide` 一致。
#[must_use]
#[expect(clippy::verbose_bit_mask, reason = "按 IEEE 位域写出，与 C++ 逐字对应")]
pub fn metal_fast_reciprocal(input: f32) -> f32 {
    let bits = input.to_bits();
    let sign = bits & 0x8000_0000;
    let mantissa = bits & 0x007f_ffff;
    let exponent = ((bits >> 23) & 255) as i32;

    let result = if (bits & 0x7fff_ffff) == 0 {
        sign | 0x7f80_0000
    } else if !(LOWEST_VERIFIED_EXPONENT..=HIGHEST_VERIFIED_EXPONENT).contains(&exponent) {
        return f32::NAN;
    } else {
        // 先在 1.0 附近的固定指数上做一次就近偶数舍入的整数倒数，再按查表的 ±1 ulp
        // 修正，最后把指数搬回去。顺序不能调换：修正量是针对这个已舍入的尾数标定的。
        let denominator = (1u64 << 23) + u64::from(mantissa);
        let mut quotient = (1u64 << 47) / denominator;
        let remainder = (1u64 << 47) % denominator;
        if remainder * 2 > denominator || (remainder * 2 == denominator && (quotient & 1) != 0) {
            quotient += 1;
        }
        let Some(&entry) = CORRECTIONS.get((mantissa / 4) as usize) else {
            return f32::NAN;
        };
        let correction = i64::from((entry >> ((mantissa % 4) * 2)) & 3) - 1;
        let value = (0x3e80_0000_i64 + quotient as i64)
            + correction
            + i64::from(127 - exponent) * 0x0080_0000;
        (value as u32) | sign
    };
    f32::from_bits(result)
}

/// 最高置位的位号；0 返回 -1。
#[must_use]
pub const fn highest_set_bit(mut value: u64) -> i32 {
    let mut bit = -1;
    while value != 0 {
        value >>= 1;
        bit += 1;
    }
    bit
}

/// Metal 对 float 纹理做双线性过滤时的整数参照。
///
/// 采样器不是"四个乘加"：它先把四个权重化到一个共享指数上做整数累加，最后一次性舍入。
///
/// `values` 是 2×2 邻域（左上、右上、左下、右下），`fx`/`fy` 是 0..256 的定点权重。非有限
/// 或次正规输入、以及会落到非正常范围的结果都在验证域之外，返回 `None` 而不是给一个
/// 近似值。
#[must_use]
#[expect(clippy::verbose_bit_mask, reason = "按 IEEE 位域写出，与 C++ 逐字对应")]
pub fn sample_metal_bilinear(values: [f32; 4], fx: u32, fy: u32) -> Option<f32> {
    if fx > 256 || fy > 256 {
        return None;
    }
    let weights = [
        (256 - fx) * (256 - fy),
        fx * (256 - fy),
        (256 - fx) * fy,
        fx * fy,
    ];
    let mut bits = [0u32; 4];
    let mut exponents = [0i32; 4];
    let mut shared = -1024;
    for index in 0..4 {
        bits[index] = values[index].to_bits();
        let encoded = (bits[index] >> 23) & 255;
        if encoded == 255 || (encoded == 0 && (bits[index] & 0x007f_ffff) != 0) {
            return None;
        }
        exponents[index] = encoded as i32 - 127;
        if (bits[index] & 0x7fff_ffff) != 0 && weights[index] != 0 {
            shared = shared.max(exponents[index] + highest_set_bit(u64::from(weights[index])) - 15);
        }
    }
    if shared == -1024 {
        return Some(0.0);
    }

    let mut accumulator: i64 = 0;
    for index in 0..4 {
        if (bits[index] & 0x7fff_ffff) == 0 || weights[index] == 0 {
            continue;
        }
        let mut product =
            u64::from((bits[index] & 0x007f_ffff) | 0x0080_0000) * u64::from(weights[index]);
        let shift = exponents[index] - shared;
        // 共享指数保证每个对齐后的量级都低于 2^41。
        if shift >= 0 {
            product <<= shift;
        } else {
            product = if -shift >= 64 { 0 } else { product >> (-shift) };
        }
        accumulator += if (bits[index] >> 31) != 0 {
            -(product as i64)
        } else {
            product as i64
        };
    }
    if accumulator == 0 {
        return Some(0.0);
    }

    let negative = accumulator < 0;
    let magnitude = accumulator.unsigned_abs();
    let highest = highest_set_bit(magnitude);
    let mut exponent = highest + shared - 39;
    let mut significand = if highest <= 23 {
        magnitude << (23 - highest)
    } else {
        let shift = (highest - 23) as u32;
        (magnitude >> shift) + ((magnitude >> (shift - 1)) & 1)
    };
    if significand == 0x0100_0000 {
        significand >>= 1;
        exponent += 1;
    }
    if !(-126..=127).contains(&exponent) {
        return None;
    }
    let result = (if negative { 0x8000_0000u32 } else { 0 })
        | (((exponent + 127) as u32) << 23)
        | ((significand as u32) & 0x007f_ffff);
    Some(f32::from_bits(result))
}
