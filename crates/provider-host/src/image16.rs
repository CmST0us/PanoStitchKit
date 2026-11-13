// SPDX-License-Identifier: LicenseRef-Proprietary

//! 16 bit 图像的可寻址视图与 binary16 的两种舍入。
//!
//! 这里同时提供**就近偶数**与**向零截断**两种 binary16 编码。它们不是可以二选一的风格
//! 问题：Apple GPU 把 float 写回 half 纹理时截断尾数，而 CPU 侧计算用就近舍入——同一条
//! 管线里两处都要用到，用错一处就与 GPU 分叉。
//!
//! 视图类型本身在 `pano-contracts`，这里再导出。

pub use pano_contracts::{
    Rgba16Buffer, Rgba16FloatBuffer, Rgba16FloatSpan, Rgba16Span, Rgba16WarpedPair,
};
pub use pano_core::half::{decode_binary16, encode_binary16};

/// binary32 → binary16，round-to-nearest-even。
///
/// 与 [`encode_binary16`] 取值相同；保留这一份是因为 C++ 头文件里也有本地副本。
#[must_use]
pub const fn encode_binary16_local(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = (bits >> 16) & 0x8000;
    let exponent = (bits >> 23) & 0xff;
    let mantissa = bits & 0x007f_ffff;
    if exponent == 0xff {
        // 保留无穷；NaN 统一为安静 NaN，避免 payload 在不同 CPU 上漂移。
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

/// binary16 → binary32，精确。
#[must_use]
pub const fn decode_binary16_local(value: u16) -> f32 {
    let sign = ((value & 0x8000) as u32) << 16;
    let mut exponent = ((value as u32) >> 10) & 0x1f;
    let mut mantissa = (value as u32) & 0x3ff;
    let bits = if exponent == 0 {
        if mantissa == 0 {
            sign
        } else {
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
        // exponent∈[1,30]；-15+127 即 +112。先减 15 会在 debug 下对 u32 下溢 panic，
        // 直接加 112 与之逐位等价（release 的 wrapping 结果也是 exponent+112）。
        exponent += 112;
        sign | (exponent << 23) | (mantissa << 13)
    };
    f32::from_bits(bits)
}

/// 就近偶数舍入到 binary16 网格。
#[must_use]
pub const fn round_to_binary16(value: f32) -> f32 {
    decode_binary16_local(encode_binary16_local(value))
}

/// 向零版 binary32 → binary16 编码。
///
/// 调用点必须按具体 pass 的直接 oracle 选用本函数或通用的 RNE 编码：已锁定的 sRGB mask
/// half 返回值与 `RGBA16Float` attachment 写回使用 RTZ；纹理采样返回的 half4 已经
/// half-exact，不能据此反推 attachment 舍入。
#[must_use]
pub const fn encode_binary16_toward_zero(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = (bits >> 16) & 0x8000;
    let exponent = (bits >> 23) & 0xff;
    let mut mantissa = bits & 0x007f_ffff;
    if exponent == 0xff {
        if mantissa == 0 {
            return (sign | 0x7c00) as u16;
        }
        return (sign | 0x7e00) as u16;
    }
    let half_exponent = exponent as i32 - 127 + 15;
    if half_exponent >= 31 {
        return (sign | 0x7bff) as u16;
    }
    if half_exponent <= 0 {
        if half_exponent < -10 {
            return sign as u16;
        }
        mantissa |= 0x0080_0000;
        let shift = (14 - half_exponent) as u32;
        return (sign | (mantissa >> shift)) as u16;
    }
    (sign | ((half_exponent as u32) << 10) | (mantissa >> 13)) as u16
}

/// 向零截断到 binary16 网格。
#[must_use]
pub const fn round_to_binary16_toward_zero(value: f32) -> f32 {
    decode_binary16_local(encode_binary16_toward_zero(value))
}
