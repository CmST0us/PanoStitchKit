// SPDX-License-Identifier: LicenseRef-Proprietary

//! Studio 的场间平滑、首尾列周期修补和上下边界衰减。

use super::{H, W, decode, encode};

/// 两层的上目 xy、下目 xy、上目权重，最后一路是层间 alpha。
pub(super) type Field = [f32; 11];
const AREA: usize = W * H;

pub(super) struct History {
    pub size: (u32, u32),
    pub images: [Vec<u16>; 2],
    pub fields: Vec<Field>,
}

fn motion(input: &[Vec<u16>], previous: &History, x: usize, y: usize) -> f32 {
    let mut motion = 0.0;
    for dy in 0..2 {
        for dx in 0..2 {
            let i = (2 * y + dy) * 2 * W + 2 * x + dx;
            let mut largest = 0_f32;
            for (eye, prev) in input.iter().zip(&previous.images) {
                let delta: f32 = (0..3)
                    .map(|c| {
                        let p = c * 4 * AREA + i;
                        (decode(eye[p]) - decode(prev[p])).abs()
                    })
                    .sum();
                largest = largest.max(delta);
            }
            motion += (largest * 0.0025).min(1.0);
        }
    }
    motion * 0.5
}

fn half(x: f32) -> f32 {
    decode(encode(x))
}

pub(super) fn filter(
    input: &[Vec<u16>],
    raw: &[Vec<f32>],
    previous: Option<&History>,
) -> (Vec<Field>, Vec<Field>) {
    let mut state = Vec::with_capacity(AREA);
    for i in 0..AREA {
        let mut value = [
            raw[0][i],
            raw[0][AREA + i],
            raw[1][i],
            raw[1][AREA + i],
            raw[2][i],
            raw[3][i],
            raw[3][AREA + i],
            raw[4][i],
            raw[4][AREA + i],
            raw[5][i],
            raw[6][i],
        ];
        if let Some(prev) = previous {
            let (x, y) = (i % W, i / W);
            let above = y.saturating_sub(3) * W + x;
            let below = (y + 3).min(H - 1) * W + x;
            let gradient = raw[7..9]
                .iter()
                .map(|b| (b[AREA + above] - b[AREA + below]).abs())
                .fold(5.0, f32::max);
            let flow_weight = (1.0 - motion(input, prev, x, y) * gradient).clamp(0.0, 0.8);
            let old = &prev.fields[i];
            let confidence = |a: f32, b: f32| 2.0 * (a - 0.5).abs().max((b - 0.5).abs());
            let alpha_gradient = (raw[6][above] - raw[6][below])
                .abs()
                .max((prev.fields[above][10] - prev.fields[below][10]).abs());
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
        state.push(value);
    }
    let mut fields = state.clone();
    patch_longitude(&mut fields);
    for (i, v) in fields.iter_mut().enumerate() {
        let row = i / W;
        let top = (row as f32 * 0.2).min(1.0);
        let bottom = ((H - 1 - row) as f32 * 0.2).min(1.0);
        for offset in [0, 5] {
            v[offset] *= top;
            v[offset + 1] *= top;
            v[offset + 2] *= bottom;
            v[offset + 3] *= bottom;
            if row < 5 {
                v[offset + 4] = 1.0 - top * (1.0 - v[offset + 4]);
            } else if H - 1 - row < 5 {
                v[offset + 4] *= bottom;
            }
        }
        *v = v.map(half);
    }
    for v in &mut state {
        *v = v.map(half);
    }
    (fields, state)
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
