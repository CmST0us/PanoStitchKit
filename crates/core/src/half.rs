// SPDX-License-Identifier: LicenseRef-Proprietary

//! IEEE 754 binary16 与 UNORM16 的转换。
//!
//! 数值契约：
//!
//! - 编码：round-to-nearest-even；无穷保留；NaN 统一为安静 NaN `0x7e00`，避免
//!   payload 在不同 CPU 上漂移。
//! - UNORM16 → binary16：逐样本等价于 `encode_binary16(f32::from(u) * (1.0 / 65535.0))`。
//! - binary16 → UNORM16：NaN 或 `value <= 0` 输出 0；`value >= 1` 输出 65535；其余输出
//!   `floor(value * 65535 + 0.5)`。

use crate::error::{Error, ErrorCode, Status, domain};

/// `f32` → binary16，round-to-nearest-even。
#[must_use]
pub const fn encode_binary16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = (bits >> 16) & 0x8000;
    let exponent = (bits >> 23) & 0xff;
    let mantissa = bits & 0x007f_ffff;

    if exponent == 0xff {
        // 无穷保留符号；NaN 一律安静化，payload 不跨平台传播。
        return (sign | if mantissa == 0 { 0x7c00 } else { 0x7e00 }) as u16;
    }

    let mut half_exponent = exponent as i32 - 127 + 15;
    if half_exponent >= 31 {
        return (sign | 0x7c00) as u16;
    }
    if half_exponent <= 0 {
        if half_exponent < -10 {
            return sign as u16;
        }
        // 次正规：补回隐含位再按目标指数右移。
        let significand = mantissa | 0x0080_0000;
        let shift = (14 - half_exponent) as u32;
        let mut rounded = significand >> shift;
        let remainder = significand & ((1 << shift) - 1);
        let halfway = 1 << (shift - 1);
        if remainder > halfway || (remainder == halfway && (rounded & 1) != 0) {
            rounded += 1;
        }
        return (sign | rounded) as u16;
    }

    let mut rounded_mantissa = mantissa >> 13;
    let remainder = mantissa & 0x1fff;
    if remainder > 0x1000 || (remainder == 0x1000 && (rounded_mantissa & 1) != 0) {
        rounded_mantissa += 1;
        if rounded_mantissa == 0x400 {
            rounded_mantissa = 0;
            half_exponent += 1;
            if half_exponent >= 31 {
                return (sign | 0x7c00) as u16;
            }
        }
    }
    (sign | ((half_exponent as u32) << 10) | rounded_mantissa) as u16
}

/// binary16 → `f32`。所有 65536 个位型都有精确的 `f32` 表示，因此无损。
#[must_use]
pub const fn decode_binary16(value: u16) -> f32 {
    let value = value as u32;
    let sign = (value & 0x8000) << 16;
    let exponent = (value >> 10) & 0x1f;
    let mut mantissa = value & 0x3ff;
    let bits = if exponent == 0 {
        if mantissa == 0 {
            sign
        } else {
            // 次正规：规格化到 f32 的指数范围。
            let mut unbiased: i32 = -14;
            while (mantissa & 0x400) == 0 {
                mantissa <<= 1;
                unbiased -= 1;
            }
            mantissa &= 0x3ff;
            sign | (((unbiased + 127) as u32) << 23) | (mantissa << 13)
        }
    } else if exponent == 0x1f {
        sign | 0x7f80_0000 | (mantissa << 13)
    } else {
        sign | ((exponent + 112) << 23) | (mantissa << 13)
    };
    f32::from_bits(bits)
}

fn check_lengths(input: usize, output: usize) -> Status {
    if input != output {
        return Err(Error::new(
            domain::CORE,
            ErrorCode::InvalidArgument,
            "输入与输出样本数必须相同",
        )
        .with("inputSamples", input)
        .with("outputSamples", output));
    }
    Ok(())
}

/// 把 UNORM16 样本批量转换为 binary16。
///
/// # Errors
///
/// 输入与输出长度不同时返回 [`ErrorCode::InvalidArgument`]。
pub fn convert_unorm16_to_binary16(input: &[u16], output: &mut [u16]) -> Status {
    const SCALE: f32 = 1.0 / 65535.0;
    check_lengths(input.len(), output.len())?;
    for (out, &sample) in output.iter_mut().zip(input) {
        *out = encode_binary16(f32::from(sample) * SCALE);
    }
    Ok(())
}

/// 原地把 UNORM16 样本转换为 binary16。
pub fn convert_unorm16_to_binary16_in_place(samples: &mut [u16]) {
    const SCALE: f32 = 1.0 / 65535.0;
    for sample in samples {
        *sample = encode_binary16(f32::from(*sample) * SCALE);
    }
}

fn binary16_to_unorm16(sample: u16) -> u16 {
    let value = decode_binary16(sample);
    // NaN 的所有比较都为假，因此这个顺序把 NaN 归到 0。
    if value.is_nan() || value <= 0.0 {
        0
    } else if value >= 1.0 {
        u16::MAX
    } else {
        // value 在 (0, 1) 内，结果在 [0, 65535] 内。
        (value * 65535.0 + 0.5).floor() as u16
    }
}

/// 把 binary16 样本批量转换为 UNORM16。
///
/// # Errors
///
/// 输入与输出长度不同时返回 [`ErrorCode::InvalidArgument`]。
pub fn convert_binary16_to_unorm16(input: &[u16], output: &mut [u16]) -> Status {
    check_lengths(input.len(), output.len())?;
    for (out, &sample) in output.iter_mut().zip(input) {
        *out = binary16_to_unorm16(sample);
    }
    Ok(())
}

/// 原地把 binary16 样本转换为 UNORM16。
pub fn convert_binary16_to_unorm16_in_place(samples: &mut [u16]) {
    for sample in samples {
        *sample = binary16_to_unorm16(*sample);
    }
}
