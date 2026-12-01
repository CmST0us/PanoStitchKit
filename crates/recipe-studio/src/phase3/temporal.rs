// SPDX-License-Identifier: LicenseRef-Proprietary

//! Studio 的场间平滑、首尾列周期修补和上下边界衰减。

use std::sync::OnceLock;

use pano_provider_host::parallel_for::parallel_for_each_row_mut;

use super::{H, W, decode, encode};

/// 两层的上目 xy、下目 xy、上目权重，最后一路是层间 alpha。
pub(super) type Field = [f32; 11];
const AREA: usize = W * H;

pub(super) type HalfField = [u16; 11];

fn f16_table() -> &'static [f32] {
    static TABLE: OnceLock<Vec<f32>> = OnceLock::new();
    TABLE.get_or_init(|| (0..=u16::MAX).map(decode).collect())
}

#[inline]
fn motion(lut: &[f32], input: [&[u16]; 2], previous: [&[u16]; 2], x: usize, y: usize) -> f32 {
    let mut motion = 0.0;
    for dy in 0..2 {
        for dx in 0..2 {
            let i = (2 * y + dy) * 2 * W + 2 * x + dx;
            let mut largest = 0_f32;
            for (eye, prev) in input.into_iter().zip(previous) {
                let delta: f32 = (0..3)
                    .map(|c| {
                        let p = c * 4 * AREA + i;
                        (lut[eye[p] as usize] - lut[prev[p] as usize]).abs()
                    })
                    .sum();
                largest = largest.max(delta);
            }
            motion += (largest * 0.0025).min(1.0);
        }
    }
    motion * 0.5
}

pub(super) fn filter_into(
    input: [&[u16]; 2],
    raw: &[Vec<u16>; 9],
    previous: Option<[&[u16]; 2]>,
    fields: &mut [Field],
    history: &mut [HalfField],
) {
    let lut = f16_table();
    let sample = |band: usize, i: usize| lut[usize::from(raw[band][i])];
    parallel_for_each_row_mut(fields, W, H, |y, row| {
        for (x, dst) in row.iter_mut().enumerate() {
            let i = y * W + x;
            let mut value = [
                sample(0, i),
                sample(0, AREA + i),
                sample(1, i),
                sample(1, AREA + i),
                sample(2, i),
                sample(3, i),
                sample(3, AREA + i),
                sample(4, i),
                sample(4, AREA + i),
                sample(5, i),
                sample(6, i),
            ];
            if let Some(prev) = previous {
                let above = y.saturating_sub(3) * W + x;
                let below = (y + 3).min(H - 1) * W + x;
                let gradient = (7..9)
                    .map(|band| (sample(band, AREA + above) - sample(band, AREA + below)).abs())
                    .fold(5.0, f32::max);
                let flow_weight = (1.0 - motion(lut, input, prev, x, y) * gradient).clamp(0.0, 0.8);
                let old = history[i].map(|bits| lut[usize::from(bits)]);
                let confidence = |a: f32, b: f32| 2.0 * (a - 0.5).abs().max((b - 0.5).abs());
                let alpha_gradient = (sample(6, above) - sample(6, below)).abs().max(
                    (lut[usize::from(history[above][10])] - lut[usize::from(history[below][10])])
                        .abs(),
                );
                let alpha_weight =
                    1.6 * (0.5 - confidence(value[10], old[10]).max(alpha_gradient)).max(0.0);
                for (k, v) in value.iter_mut().enumerate() {
                    let weight = match k {
                        4 | 9 => (0.8 - confidence(*v, old[k])).max(0.0),
                        10 => alpha_weight,
                        _ => flow_weight,
                    };
                    *v = weight.mul_add(old[k] - *v, *v);
                }
            }
            *dst = value;
        }
    });
    // 历史保留边界修补前的 half 值；本帧纹理在修补后由 upload_fields 舍入。
    parallel_for_each_row_mut(history, W, H, |y, row| {
        for (v, field) in row.iter_mut().zip(&fields[y * W..]) {
            *v = field.map(encode);
        }
    });
    patch_longitude(fields);
    for (y, row) in fields.chunks_exact_mut(W).enumerate() {
        if (5..H - 5).contains(&y) {
            continue;
        }
        let top = (y as f32 * 0.2).min(1.0);
        let bottom = ((H - 1 - y) as f32 * 0.2).min(1.0);
        for v in row {
            for offset in [0, 5] {
                v[offset] *= top;
                v[offset + 1] *= top;
                v[offset + 2] *= bottom;
                v[offset + 3] *= bottom;
                if y < 5 {
                    v[offset + 4] = 1.0 - top * (1.0 - v[offset + 4]);
                } else {
                    v[offset + 4] *= bottom;
                }
            }
        }
    }
}

fn reflect(i: isize, len: usize) -> usize {
    let i = i.unsigned_abs();
    if i >= len { 2 * len - 2 - i } else { i }
}

fn patch_longitude(fields: &mut [Field]) {
    for c in [0, 1, 2, 3, 5, 6, 7, 8, 10] {
        let mut strip = vec![[0.0; 20]; H];
        for (y, s) in strip.iter_mut().enumerate() {
            let row = &fields[y * W..(y + 1) * W];
            let mean = (0..5).fold(0.0, |sum, j| sum + row[j][c] + row[W - 5 + j][c]) * 0.1;
            s[5..15].fill(mean);
            for j in 0..5 {
                s[j] = row[W - 10 + j][c];
                s[15 + j] = row[5 + j][c];
            }
        }
        for y in 0..H {
            for j in 0..20 {
                let mut total = 0.0;
                for dy in -2..=2 {
                    for dx in -2..=2 {
                        total += strip[reflect(y as isize + dy, H)][reflect(j as isize + dx, 20)];
                    }
                }
                fields[y * W + (W - 10 + j) % W][c] = total * 0.04;
            }
        }
    }
}
