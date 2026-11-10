// SPDX-License-Identifier: LicenseRef-Proprietary

//! 光度补偿的参数与色彩链。
//!
//! 补偿在 YCbCr 域进行：增益作用在亮度和两个色度分量上，限幅之后才转回 RGB。顺序不能
//! 调换——先转回 RGB 再限幅会让高光处的色相偏移。
//!
//! 矩阵系数是着色器里烘焙的常量，不是标准 BT.601 的教科书值：正变换用
//! 0.299/0.587/0.114 与 0.713/0.564，反变换用 1.7730495929718018 与 1.4025245904922485，
//! 绿色分量还要再乘 1.7035775184631348。照抄，不要"换成更标准的一组"。

/// 两路各自一份补偿参数。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AiCompensation {
    /// 垂直方向的混合权重，长度 = height，取值在 [0,1]。
    pub vertical_alpha: [Vec<f32>; 2],
    /// 水平方向的增益，长度 = width * 4；每列 4 个，只用前 3 个。
    pub horizontal_factors: [Vec<f32>; 2],
    /// 边缘增益，长度 = width * 3。
    pub edge_gains: [Vec<f32>; 2],
}

/// 补偿的采样策略。两个取值来自参考实现，不是可调开关。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum CompensationDevice {
    /// alpha < 0.99 的样本不参与，保留另一路的颜色。
    SuppressTranslucent = 1,
    /// 无论 alpha 如何都参与。
    KeepTranslucent = 2,
}

/// 补偿参数的长度与取值检查。两个补偿核共用。
pub(crate) fn validate_compensation(
    compensation: &AiCompensation,
    width: usize,
    height: usize,
) -> pano_core::Status {
    use pano_core::{Error, ErrorCode, domain};
    let invalid = |message: &str| Error::new(domain::PLATFORM, ErrorCode::InvalidArgument, message);
    for eye in 0..2 {
        if compensation.vertical_alpha[eye].len() != height
            || compensation.horizontal_factors[eye].len() != width * 4
            || compensation.edge_gains[eye].len() != width * 3
        {
            return Err(invalid("补偿参数的长度与图像尺寸不一致"));
        }
        // 非有限值会在混合里传播成整片 NaN，之后再排查就分不清源头了。
        if compensation.vertical_alpha[eye]
            .iter()
            .any(|alpha| !alpha.is_finite() || *alpha < 0.0 || *alpha > 1.0)
        {
            return Err(invalid("补偿的垂直权重不在 [0,1] 内"));
        }
        if compensation.horizontal_factors[eye]
            .iter()
            .chain(compensation.edge_gains[eye].iter())
            .any(|gain| !gain.is_finite())
        {
            return Err(invalid("补偿增益不是有限值"));
        }
    }
    Ok(())
}

/// 反变换的 Cb 系数，着色器烘焙值。
#[expect(
    clippy::excessive_precision,
    reason = "系数与着色器源码逐字一致，由编译器舍入到 f32"
)]
pub(crate) const INVERSE_CB: f32 = 1.773_049_592_971_801_8;
/// 反变换的 Cr 系数，着色器烘焙值。
#[expect(
    clippy::excessive_precision,
    reason = "系数与着色器源码逐字一致，由编译器舍入到 f32"
)]
pub(crate) const INVERSE_CR: f32 = 1.402_524_590_492_248_5;
/// 绿色分量的缩放，着色器烘焙值。
#[expect(
    clippy::excessive_precision,
    reason = "系数与着色器源码逐字一致，由编译器舍入到 f32"
)]
pub(crate) const GREEN_SCALE: f32 = 1.703_577_518_463_134_8;

/// RGB → (Y, Cr, Cb)，着色器的 BT.601 变体。
pub(crate) fn rgb_to_ycrcb(r: f32, g: f32, b: f32) -> [f32; 3] {
    let luma = b.mul_add(0.114, g.mul_add(0.587, r * 0.299));
    [
        luma,
        (r - luma).mul_add(0.713, 0.5),
        (b - luma).mul_add(0.564, 0.5),
    ]
}

/// (Y, Cr, Cb) → (R, G, B)。
pub(crate) fn ycrcb_to_rgb(color: [f32; 3]) -> [f32; 3] {
    let blue = (color[2] - 0.5).mul_add(INVERSE_CB, color[0]);
    let red = (color[1] - 0.5).mul_add(INVERSE_CR, color[0]);
    let green = red.mul_add(-0.299, blue.mul_add(-0.114, color[0])) * GREEN_SCALE;
    [red, green, blue]
}
