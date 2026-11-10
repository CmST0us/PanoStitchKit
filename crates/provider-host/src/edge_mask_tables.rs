// SPDX-License-Identifier: LicenseRef-Proprietary

//! UNORM8 与 binary16 之间的精确掩码比较表。
//!
//! 判定"两路的这个字节是否相等到阈值以内"必须在 half 域里做，因为着色器就是在 half 域
//! 里做的。逐像素现算太慢，所以预先对每个字节值二分出可接受的字节区间——区间端点是
//! 精确的，不是近似。

use crate::half_rounding::round_to_half;

pub(crate) struct EdgeMaskByteTables {
    pub(crate) normalized: [f32; 256],
    pub(crate) lower: [u8; 256],
    pub(crate) upper: [u8; 256],
    /// 有效性阈值也要过一次 half：0.99 的 half 近似不等于 0.99。
    pub(crate) alpha: f32,
}

impl EdgeMaskByteTables {
    pub(crate) fn new(threshold: f32) -> Self {
        let mut normalized = [0.0f32; 256];
        for (index, value) in normalized.iter_mut().enumerate() {
            *value = round_to_half(index as f32 / 255.0);
        }
        let mut lower = [0u8; 256];
        let mut upper = [0u8; 256];
        for value in 0..256usize {
            let within = |mid: usize| {
                (round_to_half(normalized[value] - normalized[mid])).abs() <= threshold
            };
            let mut low = 0usize;
            let mut high = value;
            while low < high {
                let mid = low.midpoint(high);
                if within(mid) {
                    high = mid;
                } else {
                    low = mid + 1;
                }
            }
            lower[value] = low as u8;
            low = value;
            high = 255;
            while low < high {
                let mid = (low + high).div_ceil(2);
                if within(mid) {
                    low = mid;
                } else {
                    high = mid - 1;
                }
            }
            upper[value] = low as u8;
        }
        Self {
            normalized,
            lower,
            upper,
            alpha: round_to_half(0.99),
        }
    }

    /// 两路像素的 RGB 都在阈值以内。
    pub(crate) fn matches(&self, p: &[u8], q: &[u8]) -> bool {
        p[0] >= self.lower[q[0] as usize]
            && p[0] <= self.upper[q[0] as usize]
            && p[1] >= self.lower[q[1] as usize]
            && p[1] <= self.upper[q[1] as usize]
            && p[2] >= self.lower[q[2] as usize]
            && p[2] <= self.upper[q[2] as usize]
    }
}
