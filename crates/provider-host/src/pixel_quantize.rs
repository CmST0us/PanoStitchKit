// SPDX-License-Identifier: LicenseRef-Proprietary

//! 逐像素路径共用的两件小事：归一化查表和回写量化。
//!
//! **同一份**规则必须被所有 CPU 核使用——两个核各写一遍就会在某一天分叉，而分叉的表现
//! 只是成片上差一个量化级。

/// 逐像素做 `x / 255.0` 会引入一次额外的除法舍入；查表则和着色器的常量表一致。
pub(crate) struct NormalizedByte {
    pub(crate) values: [f32; 256],
}

impl NormalizedByte {
    pub(crate) fn new() -> Self {
        let mut values = [0.0f32; 256];
        for (index, value) in values.iter_mut().enumerate() {
            *value = index as f32 / 255.0;
        }
        Self { values }
    }
}

/// 单位区间浮点量化回 8 bit：就近舍入，平局取偶。中间量用 `f64`，因为 `f32` 下 0.5 的
/// 平局判定会被前一步的舍入吃掉。
pub(crate) fn quantize_unit(value: f32) -> u8 {
    let scaled = f64::from(value.clamp(0.0, 1.0)) * 255.0;
    let truncated = scaled as u32;
    let fraction = scaled - f64::from(truncated);
    (truncated + u32::from(fraction > 0.5 || (fraction == 0.5 && (truncated & 1) != 0))) as u8
}
