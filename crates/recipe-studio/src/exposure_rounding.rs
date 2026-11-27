// SPDX-License-Identifier: LicenseRef-Proprietary

//! 曝光统计用的快速 binary32 → binary16 → binary32 舍入（正规 half 量级）。
//!
//! 结果保持 binary32 表示：带 RNE 偏置丢掉低 13 位尾数。纯整数运算，不依赖 FPCR
//! 或硬件 half 支持。次正规、过小、过大的值与 NaN 不走这里，由调用方的可移植回退处理。

/// 对正规 half 量级的值做精确的 binary16 往返舍入。
///
/// 量级落在 half 正规范围之外（次正规、过小、过大、无穷、NaN）时返回 `None`，
/// 调用方应改用可移植的完整转换。
#[must_use]
pub const fn round_normal_exposure_half(value: f32) -> Option<f32> {
    let bits = value.to_bits();
    let magnitude = bits & 0x7fff_ffff;
    if magnitude < 0x3880_0000 || magnitude >= 0x4780_0000 {
        return None;
    }
    let mut rounded = (magnitude + 0xfff + ((magnitude >> 13) & 1)) & !0x1fff;
    // 最高的半个 bin 舍入到无穷，而不是 binary32 中有限的 65536。
    if rounded >= 0x4780_0000 {
        rounded = 0x7f80_0000;
    }
    Some(f32::from_bits((bits & 0x8000_0000) | rounded))
}
