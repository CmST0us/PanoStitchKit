// SPDX-License-Identifier: LicenseRef-Proprietary

//! BT.709 non-constant-luminance、video range 的 P010 ↔ `RGBA16Float` 参数块。
//!
//! 这个结构体连同它的取值是**CPU 与 shader 的唯一来源**，所以它属于契约层。两边各自
//! 写一份"差不多的常量"是这类代码最常见的偏差来源：矩阵系数差在小数第七位，成片上
//! 表现为整体轻微偏色，任何单帧目视检查都发现不了。
//!
//! 转换**实现**仍属各自的 provider，只有参数块在这里。
//!
//! 这里不执行 OETF/EOTF：矩阵作用于 BT.709 非线性 R'G'B' 信号值，不把 `RGBA16Float`
//! 当作 scene-linear RGB。

/// 参数块。所有矩阵行主序，每行补齐到 float4，避免 CPU 与 GPU 端结构体对齐不同。
///
/// - `decode_code` = {Y offset, 1/Y range, C center, 1/C range}
/// - `encode_code` = {Y offset, Y range, C center, C range}
/// - `code_limits` = {Y min, Y max, C min, C max}
/// - `storage` = {有效位右移量, 有效位 mask, 0, 0}
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C, align(16))]
pub struct Bt709LimitedParameters {
    /// [Y, Cb, Cr] → R。
    pub ycbcr_to_r: [f32; 4],
    /// [Y, Cb, Cr] → G。
    pub ycbcr_to_g: [f32; 4],
    /// [Y, Cb, Cr] → B。
    pub ycbcr_to_b: [f32; 4],
    /// [R, G, B] → Y。
    pub rgb_to_y: [f32; 4],
    /// [R, G, B] → Cb。
    pub rgb_to_cb: [f32; 4],
    /// [R, G, B] → Cr。
    pub rgb_to_cr: [f32; 4],
    /// 解码码值参数。
    pub decode_code: [f32; 4],
    /// 编码码值参数。
    pub encode_code: [f32; 4],
    /// 码值上下限。
    pub code_limits: [f32; 4],
    /// 存储位布局。
    pub storage: [u32; 4],
}

/// 唯一的参数取值。第四项只用于 float4 对齐。
#[expect(
    clippy::excessive_precision,
    reason = "系数与 C++ 源码逐字一致，由编译器舍入到 f32"
)]
pub const BT709_LIMITED_PARAMETERS: Bt709LimitedParameters = Bt709LimitedParameters {
    ycbcr_to_r: [1.0, 0.0, 1.5748, 0.0],
    ycbcr_to_g: [
        1.0,
        -0.187_324_272_930_648_8,
        -0.468_124_272_930_648_84,
        0.0,
    ],
    ycbcr_to_b: [1.0, 1.8556, 0.0, 0.0],
    rgb_to_y: [0.2126, 0.7152, 0.0722, 0.0],
    rgb_to_cb: [-0.114_572_106_057_339_96, -0.385_427_893_942_66, 0.5, 0.0],
    rgb_to_cr: [
        0.5,
        -0.454_152_908_305_816_56,
        -0.045_847_091_694_183_39,
        0.0,
    ],
    decode_code: [64.0, 1.0 / 876.0, 512.0, 1.0 / 896.0],
    encode_code: [64.0, 876.0, 512.0, 896.0],
    code_limits: [64.0, 940.0, 64.0, 960.0],
    storage: [6, 0x3ff, 0, 0],
};

/// 参数块的引用。
#[must_use]
pub const fn bt709_limited_parameters() -> &'static Bt709LimitedParameters {
    &BT709_LIMITED_PARAMETERS
}
