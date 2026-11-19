// SPDX-License-Identifier: LicenseRef-Proprietary

//! P010 行转换的 `x86_64` 批处理；每条 lane 保持标量路径的运算与舍入顺序。

use core::arch::x86_64::{
    _MM_FROUND_TO_NEAREST_INT, _mm_loadu_si128, _mm_set1_epi16, _mm_storeu_si128,
    _mm_unpackhi_epi16, _mm_unpackhi_epi32, _mm_unpacklo_epi16, _mm_unpacklo_epi32,
    _mm256_cvtepi32_ps, _mm256_cvtepu16_epi32, _mm256_cvtps_ph, _mm256_fmadd_ps, _mm256_max_epi32,
    _mm256_max_ps, _mm256_min_epi32, _mm256_min_ps, _mm256_mul_ps, _mm256_permutevar8x32_ps,
    _mm256_set1_epi32, _mm256_set1_ps, _mm256_setr_epi32, _mm256_setzero_ps, _mm256_srli_epi32,
    _mm256_sub_ps,
};

use super::PARAMETERS;

pub(super) fn available() -> bool {
    std::is_x86_feature_detected!("avx2")
        && std::is_x86_feature_detected!("fma")
        && std::is_x86_feature_detected!("f16c")
}

/// 调用方保证 CPU 支持 AVX2/FMA/F16C。切片必须覆盖整行有效像素。
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn decode_row(luma: &[u16], chroma: &[u16], rgba: &mut [u16]) -> usize {
    let end = luma.len() / 8 * 8;
    assert!(chroma.len() >= end && rgba.len() / 4 >= end);
    let limits = PARAMETERS.code_limits;
    let decode = PARAMETERS.decode_code;
    let cb_indices = _mm256_setr_epi32(0, 0, 2, 2, 4, 4, 6, 6);
    let cr_indices = _mm256_setr_epi32(1, 1, 3, 3, 5, 5, 7, 7);
    let zero = _mm256_setzero_ps();
    let one = _mm256_set1_ps(1.0);
    let alpha = _mm_set1_epi16(0x3c00);
    for x in (0..end).step_by(8) {
        // SAFETY: x..x+8 在 luma 范围内，loadu 无对齐要求。
        let y = unsafe { _mm_loadu_si128(luma[x..x + 8].as_ptr().cast()) };
        // SAFETY: 同上，每 8 个亮度像素对应 4 对交错色度（8 个 u16）。
        let uv = unsafe { _mm_loadu_si128(chroma[x..x + 8].as_ptr().cast()) };
        let y = _mm256_srli_epi32::<6>(_mm256_cvtepu16_epi32(y));
        let uv = _mm256_srli_epi32::<6>(_mm256_cvtepu16_epi32(uv));
        let y = _mm256_min_epi32(
            _mm256_max_epi32(y, _mm256_set1_epi32(limits[0] as i32)),
            _mm256_set1_epi32(limits[1] as i32),
        );
        let uv = _mm256_min_epi32(
            _mm256_max_epi32(uv, _mm256_set1_epi32(limits[2] as i32)),
            _mm256_set1_epi32(limits[3] as i32),
        );
        let y = _mm256_mul_ps(
            _mm256_sub_ps(_mm256_cvtepi32_ps(y), _mm256_set1_ps(decode[0])),
            _mm256_set1_ps(decode[1]),
        );
        let uv = _mm256_mul_ps(
            _mm256_sub_ps(_mm256_cvtepi32_ps(uv), _mm256_set1_ps(decode[2])),
            _mm256_set1_ps(decode[3]),
        );
        let cb = _mm256_permutevar8x32_ps(uv, cb_indices);
        let cr = _mm256_permutevar8x32_ps(uv, cr_indices);
        // 保持 row.z*cr + (row.y*cb + row.x*y) 的两次显式 FMA。
        macro_rules! channel {
            ($row:expr) => {{
                let row = $row;
                let value = _mm256_fmadd_ps(_mm256_set1_ps(row[2]), cr,
                    _mm256_fmadd_ps(_mm256_set1_ps(row[1]), cb, _mm256_mul_ps(_mm256_set1_ps(row[0]), y)));
                // 输入码值均为有限数；先 clamp 再按 RNE 转 half，与 encode_binary16 一致。
                _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(
                    _mm256_min_ps(one, _mm256_max_ps(zero, value)))
            }};
        }
        let r = channel!(PARAMETERS.ycbcr_to_r);
        let g = channel!(PARAMETERS.ycbcr_to_g);
        let b = channel!(PARAMETERS.ycbcr_to_b);
        let rg0 = _mm_unpacklo_epi16(r, g);
        let rg1 = _mm_unpackhi_epi16(r, g);
        let ba0 = _mm_unpacklo_epi16(b, alpha);
        let ba1 = _mm_unpackhi_epi16(b, alpha);
        let pixels = [
            _mm_unpacklo_epi32(rg0, ba0),
            _mm_unpackhi_epi32(rg0, ba0),
            _mm_unpacklo_epi32(rg1, ba1),
            _mm_unpackhi_epi32(rg1, ba1),
        ];
        for (part, value) in pixels.into_iter().enumerate() {
            let target = &mut rgba[x * 4 + part * 8..x * 4 + (part + 1) * 8];
            // SAFETY: target 正好是两个 RGBA16 像素（16 字节），storeu 无对齐要求。
            unsafe { _mm_storeu_si128(target.as_mut_ptr().cast(), value) };
        }
    }
    end
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::p010_bt709::{
        ConstP010Image, ConstPlaneView, Rgba16FloatImage, clamp_unit, convert_p010_to_rgba16_float,
        dot3,
    };
    use pano_core::half::encode_binary16;

    fn reference(y: u16, cb: u16, cr: u16) -> [u16; 4] {
        let limits = PARAMETERS.code_limits;
        let decode = PARAMETERS.decode_code;
        let y =
            (f32::from((y >> 6).clamp(limits[0] as u16, limits[1] as u16)) - decode[0]) * decode[1];
        let cb = (f32::from((cb >> 6).clamp(limits[2] as u16, limits[3] as u16)) - decode[2])
            * decode[3];
        let cr = (f32::from((cr >> 6).clamp(limits[2] as u16, limits[3] as u16)) - decode[2])
            * decode[3];
        [
            encode_binary16(clamp_unit(dot3(&PARAMETERS.ycbcr_to_r, y, cb, cr))),
            encode_binary16(clamp_unit(dot3(&PARAMETERS.ycbcr_to_g, y, cb, cr))),
            encode_binary16(clamp_unit(dot3(&PARAMETERS.ycbcr_to_b, y, cb, cr))),
            encode_binary16(1.0),
        ]
    }

    #[test]
    fn decode_matches_scalar_for_all_storage_codes() {
        if !available() {
            return;
        }
        // 遍历全部亮度存储位型，同时覆盖全部色度存储位型、非零低 6 位与超范围码值。
        let y: Vec<u16> = (0..=u16::MAX).collect();
        let uv: Vec<u16> = y
            .iter()
            .map(|v| v.wrapping_mul(173).wrapping_add(101))
            .collect();
        let mut output = vec![0; y.len() * 4];
        // SAFETY: 已检测全部 CPU 特性，输入输出长度匹配。
        let end = unsafe { decode_row(&y, &uv, &mut output) };
        assert_eq!(end, y.len());
        for x in 0..end {
            assert_eq!(
                &output[x * 4..x * 4 + 4],
                &reference(y[x], uv[x / 2 * 2], uv[x / 2 * 2 + 1]),
                "pixel {x}"
            );
        }
    }

    #[test]
    fn decode_preserves_padding_and_handles_tails() -> pano_core::Result<()> {
        for width in [2, 6, 8, 10, 14, 16, 18, 30] {
            let height = 4;
            let y_stride = width + 3;
            let uv_stride = width + 5;
            let rgba_stride = width * 4 + 7;
            // 最后一行只有有效像素；各行有不同 padding，并且不要求 SIMD 对齐。
            let y: Vec<u16> = (0..(height - 1) * y_stride + width)
                .map(|i| (i as u16).wrapping_mul(977))
                .collect();
            let uv: Vec<u16> = (0..uv_stride + width)
                .map(|i| (i as u16).wrapping_mul(311))
                .collect();
            let mut rgba = vec![0xbeef; (height - 1) * rgba_stride + width * 4];
            convert_p010_to_rgba16_float(
                &ConstP010Image {
                    width: width as u32,
                    height: height as u32,
                    luma: ConstPlaneView {
                        data: &y,
                        row_stride_bytes: y_stride * 2,
                    },
                    chroma: ConstPlaneView {
                        data: &uv,
                        row_stride_bytes: uv_stride * 2,
                    },
                },
                &mut Rgba16FloatImage {
                    data: &mut rgba,
                    width: width as u32,
                    height: height as u32,
                    row_stride_bytes: rgba_stride * 2,
                },
            )?;
            for row in 0..height {
                for x in 0..width {
                    let at = row * rgba_stride + x * 4;
                    let chroma = row / 2 * uv_stride + x / 2 * 2;
                    assert_eq!(
                        &rgba[at..at + 4],
                        &reference(y[row * y_stride + x], uv[chroma], uv[chroma + 1])
                    );
                }
                if row + 1 < height {
                    assert!(
                        rgba[row * rgba_stride + width * 4..(row + 1) * rgba_stride]
                            .iter()
                            .all(|v| *v == 0xbeef)
                    );
                }
            }
        }
        Ok(())
    }
}
