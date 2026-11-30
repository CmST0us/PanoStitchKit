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

use crate::image::{ColorMatrix, ColorRange, ColorSpec};

/// 参数块。所有矩阵行主序，每行补齐到 float4，避免 CPU 与 GPU 端结构体对齐不同。
///
/// - `decode_code` = {Y offset, 1/Y range, C center, 1/C range}
/// - `encode_code` = {Y offset, Y range, C center, C range}
/// - `code_limits` = {Y min, Y max, C min, C max}
/// - `storage` = {有效位右移量, 有效位 mask, UNORM 最大整型值(65535=P010 / 255=NV12 / 0=默认65535), 0}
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

impl Bt709LimitedParameters {
    /// Decode Y, Cb and Cr code values to normalized signal RGB with the configured matrix and range.
    pub fn decode_rgb(&self, y: f32, cb: f32, cr: f32) -> [f32; 3] {
        let [black, luma_scale, neutral, chroma_scale] = self.decode_code;
        let y = (y - black) * luma_scale;
        let cb = (cb - neutral) * chroma_scale;
        let cr = (cr - neutral) * chroma_scale;
        [self.ycbcr_to_r, self.ycbcr_to_g, self.ycbcr_to_b]
            .map(|k| (k[0] * y + k[1] * cb + k[2] * cr).clamp(0., 1.))
    }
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

/// 根据色彩矩阵、量化范围与有效位深（8=NV12, 10=P010）生成统一的 YCbCr ↔ RGB 参数块。
///
/// 对 BT.709 + Limited + 10-bit 返回与 [`BT709_LIMITED_PARAMETERS`] 逐位一致的矩阵与量化参数，
/// 同时完整支持 BT.2020 NCL（HLG / PQ / 10-bit 广色域）、BT.601、Full Range 与 8-bit NV12。
#[expect(
    clippy::excessive_precision,
    reason = "ITU-R BT.709 / BT.2020 / BT.601 标准精确推导系数，由编译器舍入到 f32"
)]
#[must_use]
pub const fn ycbcr_parameters(color: ColorSpec, bits_per_sample: u8) -> Bt709LimitedParameters {
    let (ycbcr_to_r, ycbcr_to_g, ycbcr_to_b, rgb_to_y, rgb_to_cb, rgb_to_cr) = match color.matrix {
        ColorMatrix::Bt2020Ncl => (
            // ITU-R BT.2020 NCL: Kr = 0.2627, Kg = 0.6780, Kb = 0.0593
            [1.0, 0.0, 1.4746, 0.0],
            [
                1.0,
                -0.164_553_126_843_657_82,
                -0.571_353_126_843_657_8,
                0.0,
            ],
            [1.0, 1.8814, 0.0, 0.0],
            [0.2627, 0.6780, 0.0593, 0.0],
            [
                -0.139_630_062_719_251_6,
                -0.360_369_937_280_748_4,
                0.5,
                0.0,
            ],
            [
                0.5,
                -0.459_785_704_597_857_05,
                -0.040_214_295_402_142_95,
                0.0,
            ],
        ),
        ColorMatrix::Bt601 => (
            // ITU-R BT.601: Kr = 0.299, Kg = 0.587, Kb = 0.114
            [1.0, 0.0, 1.402, 0.0],
            [
                1.0,
                -0.344_136_286_201_022_14,
                -0.714_136_286_201_022_1,
                0.0,
            ],
            [1.0, 1.772, 0.0, 0.0],
            [0.299, 0.587, 0.114, 0.0],
            [-0.168_735_891_647_855_5, -0.331_264_108_352_144_5, 0.5, 0.0],
            [0.5, -0.418_687_589_158_345_2, -0.081_312_410_841_654_8, 0.0],
        ),
        ColorMatrix::Bt709 | ColorMatrix::Identity | ColorMatrix::Unspecified => (
            BT709_LIMITED_PARAMETERS.ycbcr_to_r,
            BT709_LIMITED_PARAMETERS.ycbcr_to_g,
            BT709_LIMITED_PARAMETERS.ycbcr_to_b,
            BT709_LIMITED_PARAMETERS.rgb_to_y,
            BT709_LIMITED_PARAMETERS.rgb_to_cb,
            BT709_LIMITED_PARAMETERS.rgb_to_cr,
        ),
    };

    let full = matches!(color.range, ColorRange::Full);
    let (decode_code, encode_code, code_limits, storage) = match (bits_per_sample, full) {
        (8, false) => (
            [16.0, 1.0 / 219.0, 128.0, 1.0 / 224.0],
            [16.0, 219.0, 128.0, 224.0],
            [16.0, 235.0, 16.0, 240.0],
            [0, 0xff, 255, 0],
        ),
        (8, true) => (
            [0.0, 1.0 / 255.0, 128.0, 1.0 / 255.0],
            [0.0, 255.0, 128.0, 255.0],
            [0.0, 255.0, 0.0, 255.0],
            [0, 0xff, 255, 0],
        ),
        (_, true) => (
            [0.0, 1.0 / 1023.0, 512.0, 1.0 / 1023.0],
            [0.0, 1023.0, 512.0, 1023.0],
            [0.0, 1023.0, 0.0, 1023.0],
            [6, 0x3ff, 65535, 0],
        ),
        (_, false) => (
            BT709_LIMITED_PARAMETERS.decode_code,
            BT709_LIMITED_PARAMETERS.encode_code,
            BT709_LIMITED_PARAMETERS.code_limits,
            [6, 0x3ff, 65535, 0],
        ),
    };

    Bt709LimitedParameters {
        ycbcr_to_r,
        ycbcr_to_g,
        ycbcr_to_b,
        rgb_to_y,
        rgb_to_cb,
        rgb_to_cr,
        decode_code,
        encode_code,
        code_limits,
        storage,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ColorMatrix, ColorPrimaries, ColorRange, ColorSpec, TransferFunction};

    #[test]
    fn ycbcr_parameters_bt709_limited_10bit_matches_legacy_constants() {
        let spec = ColorSpec {
            primaries: ColorPrimaries::Bt709,
            transfer: TransferFunction::Bt709,
            matrix: ColorMatrix::Bt709,
            range: ColorRange::Limited,
        };
        let p = ycbcr_parameters(spec, 10);
        let legacy = bt709_limited_parameters();
        assert_eq!(p.ycbcr_to_r, legacy.ycbcr_to_r);
        assert_eq!(p.ycbcr_to_g, legacy.ycbcr_to_g);
        assert_eq!(p.ycbcr_to_b, legacy.ycbcr_to_b);
        assert_eq!(p.rgb_to_y, legacy.rgb_to_y);
        assert_eq!(p.rgb_to_cb, legacy.rgb_to_cb);
        assert_eq!(p.rgb_to_cr, legacy.rgb_to_cr);
        assert_eq!(p.decode_code, legacy.decode_code);
        assert_eq!(p.encode_code, legacy.encode_code);
        assert_eq!(p.code_limits, legacy.code_limits);
        assert_eq!(p.storage[0], legacy.storage[0]);
        assert_eq!(p.storage[1], legacy.storage[1]);
        assert_eq!(p.storage[2], 65535);
    }

    #[test]
    fn ycbcr_parameters_roundtrip_all_matrices_ranges_and_depths() {
        let samples = [
            [0.0_f32, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            [0.8, 0.25, 0.15],
            [0.15, 0.75, 0.3],
            [0.2, 0.35, 0.85],
            [0.5, 0.5, 0.5],
        ];
        for matrix in [ColorMatrix::Bt709, ColorMatrix::Bt2020Ncl, ColorMatrix::Bt601] {
            for range in [ColorRange::Limited, ColorRange::Full] {
                for bits in [8_u8, 10_u8] {
                    let spec = ColorSpec {
                        primaries: ColorPrimaries::Bt709,
                        transfer: TransferFunction::Bt709,
                        matrix,
                        range,
                    };
                    let p = ycbcr_parameters(spec, bits);
                    let tol = if bits == 8 { 0.012 } else { 0.003 };
                    for [r, g, b] in samples {
                        let y_n = p.rgb_to_y[0] * r + p.rgb_to_y[1] * g + p.rgb_to_y[2] * b;
                        let cb_n = p.rgb_to_cb[0] * r + p.rgb_to_cb[1] * g + p.rgb_to_cb[2] * b;
                        let cr_n = p.rgb_to_cr[0] * r + p.rgb_to_cr[1] * g + p.rgb_to_cr[2] * b;

                        let y_code = (p.encode_code[0] + p.encode_code[1] * y_n)
                            .round()
                            .clamp(p.code_limits[0], p.code_limits[1]);
                        let cb_code = (p.encode_code[2] + p.encode_code[3] * cb_n)
                            .round()
                            .clamp(p.code_limits[2], p.code_limits[3]);
                        let cr_code = (p.encode_code[2] + p.encode_code[3] * cr_n)
                            .round()
                            .clamp(p.code_limits[2], p.code_limits[3]);

                        let y_d = (y_code - p.decode_code[0]) * p.decode_code[1];
                        let cb_d = (cb_code - p.decode_code[2]) * p.decode_code[3];
                        let cr_d = (cr_code - p.decode_code[2]) * p.decode_code[3];

                        let rr = (p.ycbcr_to_r[0] * y_d
                            + p.ycbcr_to_r[1] * cb_d
                            + p.ycbcr_to_r[2] * cr_d)
                            .clamp(0.0, 1.0);
                        let gg = (p.ycbcr_to_g[0] * y_d
                            + p.ycbcr_to_g[1] * cb_d
                            + p.ycbcr_to_g[2] * cr_d)
                            .clamp(0.0, 1.0);
                        let bb = (p.ycbcr_to_b[0] * y_d
                            + p.ycbcr_to_b[1] * cb_d
                            + p.ycbcr_to_b[2] * cr_d)
                            .clamp(0.0, 1.0);

                        assert!(
                            (rr - r).abs() <= tol && (gg - g).abs() <= tol && (bb - b).abs() <= tol,
                            "matrix={matrix:?} range={range:?} bits={bits}: [{r},{g},{b}] -> [{rr},{gg},{bb}]"
                        );
                    }
                }
            }
        }
    }
}
