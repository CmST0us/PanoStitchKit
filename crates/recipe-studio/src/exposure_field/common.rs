// SPDX-License-Identifier: LicenseRef-Proprietary

//! 增益场各阶段共用的数值工具：C++ 比较语义、binary16 舍入与 `UNorm8` 归一化表。

use pano_contracts::ChannelOrder;
use pano_core::half::{decode_binary16, encode_binary16};
use pano_core::{Error, ErrorCode};

use crate::exposure_rounding::round_normal_exposure_half;

/// half 0.99（alpha 有效阈值）的位型。
pub(super) const ALPHA99_HALF: u16 = 0x3bec;
/// half 0.9（设备专属 alpha 剔除阈值）的位型。
pub(super) const ALPHA90_HALF: u16 = 0x3b33;

/// 曝光链各处使用的 binary32 epsilon。
pub(super) const FLOAT_EPSILON: f32 = 1e-5;

/// C++ `std::min(a, b)`：`b < a ? b : a`。与 `f32::min` 的 NaN 行为不同。
pub(super) fn cpp_min(a: f32, b: f32) -> f32 {
    if b < a { b } else { a }
}

/// C++ `std::max(a, b)`：`a < b ? b : a`。
pub(super) fn cpp_max(a: f32, b: f32) -> f32 {
    if a < b { b } else { a }
}

/// C++ `std::clamp(v, lo, hi)`：`v < lo ? lo : (hi < v ? hi : v)`。
///
/// 与 `f32::clamp` 不同，它在 `lo > hi` 时不 panic。
pub(super) fn cpp_clamp(value: f32, minimum: f32, maximum: f32) -> f32 {
    if value < minimum {
        minimum
    } else if maximum < value {
        maximum
    } else {
        value
    }
}

/// C++ `std::clamp` 的整数形式；`lo > hi` 时不 panic。
pub(super) fn cpp_clamp_i32(value: i32, minimum: i32, maximum: i32) -> i32 {
    if value < minimum {
        minimum
    } else if maximum < value {
        maximum
    } else {
        value
    }
}

pub(super) fn clamp01(value: f32) -> f32 {
    cpp_min(cpp_max(value, 0.0), 1.0)
}

/// binary32 → binary16 位型，最近偶数舍入。Metal 的 half 纹理转换和 fptrunc 使用相同表示。
pub(super) const fn float_to_half_bits(value: f32) -> u16 {
    encode_binary16(value)
}

/// 舍入到 binary16 网格。正规量级走整数快路径，其余走完整转换；两者对有限值逐位相同。
pub(super) const fn round_to_half(value: f32) -> f32 {
    match round_normal_exposure_half(value) {
        Some(rounded) => rounded,
        None => decode_binary16(encode_binary16(value)),
    }
}

/// shader 的 half 累加：先在 binary32 上相加，再收窄到 binary16。
pub(super) const fn half_add(accumulator: f32, value: f32) -> f32 {
    round_to_half(accumulator + value)
}

/// `UNorm8` 只有 256 个可能输入：编译期缓存既有的 binary16 转换结果，而不是每个样本重做
/// 软件位转换。
pub(super) const NORMALIZED_BYTE: [f32; 256] = {
    let mut values = [0.0_f32; 256];
    let mut index = 0;
    while index < 256 {
        values[index] = round_to_half(index as f32 / 255.0);
        index += 1;
    }
    values
};

/// 曝光输入只接受 RGB8、RGBA8、BGRA8。
pub(super) fn supported_color_format(format: ChannelOrder) -> bool {
    matches!(
        format,
        ChannelOrder::Rgb | ChannelOrder::Rgba | ChannelOrder::Bgra
    )
}

/// 四通道带 alpha 才携带有效性信息。
pub(super) fn has_alpha_channel(order: ChannelOrder) -> bool {
    matches!(order, ChannelOrder::Rgba | ChannelOrder::Bgra)
}

/// 统一的契约错误。
pub(super) fn contract_error(code: ErrorCode, message: &str) -> Error {
    Error::new(pano_core::domain::CONTRACTS, code, message)
}

/// 增益场各阶段要求维度能放进 Studio 的 int32 网格。
pub(super) fn fits_i32(value: usize) -> bool {
    i32::try_from(value).is_ok()
}

/// 把一个 24-bin 直方图归一化；总和接近零时保持全零。
pub(super) fn normalize_histogram(source: &[i32; 24]) -> [f32; 24] {
    const DOUBLE_EPSILON: f64 = 1.0e-5;
    let mut destination = [0.0_f32; 24];
    let mut total = 0.0_f32;
    for &value in source {
        total += value as f32;
    }
    if f64::from(total).abs() <= DOUBLE_EPSILON {
        return destination;
    }
    for (output, &value) in destination.iter_mut().zip(source.iter()) {
        *output = value as f32 / total;
    }
    destination
}

/// 无效块修复与时域匹配共用的直方图兼容度：余弦相似度，不足 0.9 时以峰值对齐分数兜底。
pub(super) fn histogram_compatibility(current: &[f32; 24], other: &[f32; 24]) -> f32 {
    const DOUBLE_EPSILON: f64 = 1.0e-5;
    let mut dot = 0.0_f32;
    let mut current_square = FLOAT_EPSILON;
    let mut other_square = FLOAT_EPSILON;
    for (&a, &b) in current.iter().zip(other.iter()) {
        dot = a.mul_add(b, dot);
        current_square = a.mul_add(a, current_square);
        other_square = b.mul_add(b, other_square);
    }
    let current_norm = current_square.sqrt();
    let mut similarity = FLOAT_EPSILON;
    if current_norm >= 0.0001 {
        let other_norm = other_square.sqrt();
        if other_norm >= 0.0001 {
            similarity = (f64::from(dot / (current_norm * other_norm)) + DOUBLE_EPSILON) as f32;
        }
    }

    let peak = |histogram: &[f32; 24]| -> (f32, i32) {
        let mut output = (0.0_f32, 0_i32);
        let mut middle = histogram[1];
        for first in 0..22_usize {
            let sum = (middle + histogram[first]) + histogram[first + 2];
            if f64::from(sum - output.0) > DOUBLE_EPSILON {
                output = (sum, first as i32 + 1);
            }
            middle = histogram[first + 2];
        }
        output
    };
    if similarity < 0.9 {
        let current_peak = peak(current);
        let other_peak = peak(other);
        let raw_distance = ((current_peak.1 - other_peak.1) as f32).abs() - 1.0;
        let distance = if raw_distance > 6.0 {
            6.0
        } else {
            raw_distance
        };
        let distance_amount = if raw_distance < 0.0 {
            6.0
        } else {
            6.0 - distance
        };
        let mut aligned = cpp_min(current_peak.0, other_peak.0) * distance_amount / 6.0;
        aligned = cpp_min(aligned, 1.0);
        aligned = cpp_max(aligned, 0.0);
        similarity = cpp_max(similarity, aligned);
    }
    similarity
}
