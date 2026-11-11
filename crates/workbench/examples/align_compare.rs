// SPDX-License-Identifier: LicenseRef-Proprietary
#![allow(
    unreachable_pub,
    dead_code,
    non_snake_case,
    clippy::all,
    clippy::pedantic
)]

//! 离屏「对齐比对」工具：把本工作台渲染的相机原生帧等距柱状全景，通过球面旋转
//! 重定向到 DJI Studio 的直立坐标系，再与 DJI 基准帧逐像素比对（重点接缝带）。
//!
//! 这只是校验工具，**不改动任何产品链路**：它只读取两张已渲染好的 PNG，
//! 在球面上搜索使两图最接近的旋转 (roll/pitch/yaw)，输出对齐图、差异热图与量化指标。
//!
//! 用法：
//! `cargo run -p pano-workbench --example align_compare -- <我方equirect.png> <DJI基准.png> <输出前缀>`

use std::error::Error;
use std::f32::consts::PI;
use std::fs::File;
use std::io::{BufReader, BufWriter};

use rayon::prelude::*;

type Rgb = [u8; 3];

struct Image {
    w: usize,
    h: usize,
    px: Vec<Rgb>,
}

fn read_rgb(path: &str) -> Result<Image, Box<dyn Error>> {
    let decoder = png::Decoder::new(BufReader::new(File::open(path)?));
    let mut reader = decoder.read_info()?;
    let mut buf = vec![0u8; reader.output_buffer_size().ok_or("无法确定 PNG 缓冲大小")?];
    let info = reader.next_frame(&mut buf)?;
    let (w, h) = (info.width as usize, info.height as usize);
    let mut px = vec![[0u8; 3]; w * h];
    let src = &buf[..info.buffer_size()];
    match info.color_type {
        png::ColorType::Rgb => {
            for i in 0..w * h {
                px[i] = [src[i * 3], src[i * 3 + 1], src[i * 3 + 2]];
            }
        }
        png::ColorType::Rgba => {
            for i in 0..w * h {
                px[i] = [src[i * 4], src[i * 4 + 1], src[i * 4 + 2]];
            }
        }
        png::ColorType::Grayscale => {
            for i in 0..w * h {
                px[i] = [src[i]; 3];
            }
        }
        other => return Err(format!("不支持的 PNG 颜色类型: {other:?}").into()),
    }
    Ok(Image { w, h, px })
}

fn write_png(path: &str, w: usize, h: usize, px: &[Rgb]) -> Result<(), Box<dyn Error>> {
    let file = BufWriter::new(File::create(path)?);
    let mut enc = png::Encoder::new(file, w as u32, h as u32);
    enc.set_color(png::ColorType::Rgb);
    enc.set_depth(png::BitDepth::Eight);
    let mut writer = enc.write_header()?;
    let bytes: Vec<u8> = px.iter().flat_map(|p| p.iter().copied()).collect();
    writer.write_image_data(&bytes)?;
    eprintln!("已写出 {path}（{w}×{h}）");
    Ok(())
}

/// 双线性采样（水平环绕、垂直夹取），输入归一化坐标 u∈[0,1) v∈[0,1]。
fn sample(img: &Image, u: f32, v: f32) -> [f32; 3] {
    let x = u * img.w as f32 - 0.5;
    let y = (v * img.h as f32 - 0.5).clamp(0.0, img.h as f32 - 1.001);
    let x0 = x.floor();
    let y0 = y.floor();
    let fx = x - x0;
    let fy = y - y0;
    let xi0 = (x0 as i64).rem_euclid(img.w as i64) as usize;
    let xi1 = (x0 as i64 + 1).rem_euclid(img.w as i64) as usize;
    let yi0 = y0 as usize;
    let yi1 = (yi0 + 1).min(img.h - 1);
    let p = |xi: usize, yi: usize| {
        let c = img.px[yi * img.w + xi];
        [c[0] as f32, c[1] as f32, c[2] as f32]
    };
    let (a, b, c, d) = (p(xi0, yi0), p(xi1, yi0), p(xi0, yi1), p(xi1, yi1));
    let mut out = [0f32; 3];
    for k in 0..3 {
        let top = a[k] * (1.0 - fx) + b[k] * fx;
        let bot = c[k] * (1.0 - fx) + d[k] * fx;
        out[k] = top * (1.0 - fy) + bot * fy;
    }
    out
}

type Mat3 = [[f32; 3]; 3];

fn mat_mul(a: &Mat3, b: &Mat3) -> Mat3 {
    let mut r = [[0f32; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            r[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    r
}

fn mat_vec(m: &Mat3, v: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

fn transpose(m: &Mat3) -> Mat3 {
    let mut r = [[0f32; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            r[i][j] = m[j][i];
        }
    }
    r
}

fn rx(a: f32) -> Mat3 {
    let (s, c) = a.sin_cos();
    [[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]]
}
fn ry(a: f32) -> Mat3 {
    let (s, c) = a.sin_cos();
    [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]
}
fn rz(a: f32) -> Mat3 {
    let (s, c) = a.sin_cos();
    [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
}

/// R = Rz(yaw)·Ry(pitch)·Rx(roll)，角度制输入。
fn rotation(roll_deg: f32, pitch_deg: f32, yaw_deg: f32) -> Mat3 {
    let d = PI / 180.0;
    mat_mul(
        &rz(yaw_deg * d),
        &mat_mul(&ry(pitch_deg * d), &rx(roll_deg * d)),
    )
}

/// 等距柱状像素 → 单位方向（X 前=λ0，Y 上=天顶，Z 右=λ90）。
fn dir_from_uv(u: f32, v: f32) -> [f32; 3] {
    let lon = u * 2.0 * PI - PI;
    let lat = PI / 2.0 - v * PI;
    let (sl, cl) = lon.sin_cos();
    let (sp, cp) = lat.sin_cos();
    [cp * cl, sp, cp * sl]
}

fn uv_from_dir(d: [f32; 3]) -> (f32, f32) {
    let lat = d[1].clamp(-1.0, 1.0).asin();
    let lon = d[2].atan2(d[0]);
    let u = (lon + PI) / (2.0 * PI);
    let v = (PI / 2.0 - lat) / PI;
    (u.rem_euclid(1.0), v.clamp(0.0, 1.0))
}

/// 给定旋转 R（原生→直立），把 mine 重采样到 sw×sh 的直立网格，返回与 dji 的平均绝对差。
/// 同时可选返回重采样后的像素。
fn warp_and_score(
    mine: &Image,
    dji: &Image,
    rt: &Mat3,
    sw: usize,
    sh: usize,
    keep: bool,
) -> (f64, Option<Vec<Rgb>>) {
    let mut sum = 0f64;
    let mut out = if keep {
        Some(vec![[0u8; 3]; sw * sh])
    } else {
        None
    };
    for y in 0..sh {
        let v = (y as f32 + 0.5) / sh as f32;
        for x in 0..sw {
            let u = (x as f32 + 0.5) / sw as f32;
            let upright = dir_from_uv(u, v);
            let native = mat_vec(rt, upright);
            let (nu, nv) = uv_from_dir(native);
            let c = sample(mine, nu, nv);
            let d = sample(dji, u, v);
            let diff = ((c[0] - d[0]).abs() + (c[1] - d[1]).abs() + (c[2] - d[2]).abs()) / 3.0;
            sum += diff as f64;
            if let Some(ref mut o) = out {
                o[y * sw + x] = [
                    c[0].round().clamp(0.0, 255.0) as u8,
                    c[1].round().clamp(0.0, 255.0) as u8,
                    c[2].round().clamp(0.0, 255.0) as u8,
                ];
            }
        }
    }
    (sum / (sw * sh) as f64, out)
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args().skip(1);
    let mine_path = args.next().ok_or("缺少我方 equirect PNG 路径")?;
    let dji_path = args.next().ok_or("缺少 DJI 基准 PNG 路径")?;
    let prefix = args.next().ok_or("缺少输出前缀")?;

    let mine = read_rgb(&mine_path)?;
    let dji = read_rgb(&dji_path)?;
    eprintln!("我方 {}×{} / DJI 基准 {}×{}", mine.w, mine.h, dji.w, dji.h);

    // 1. 粗搜索：在球面旋转空间里找使两图最接近的 (roll, pitch, yaw)。
    let (sw, sh) = (240usize, 120usize);
    let rolls = [-90.0f32, -45.0, 0.0, 45.0, 90.0];
    let pitches = [-90.0f32, -45.0, 0.0, 45.0, 90.0];
    let yaws: Vec<f32> = (0..8).map(|i| i as f32 * 45.0).collect();
    let mut combos: Vec<(f32, f32, f32)> = Vec::new();
    for &r in &rolls {
        for &p in &pitches {
            for &y in &yaws {
                combos.push((r, p, y));
            }
        }
    }
    let scored: Vec<(f64, f32, f32, f32)> = combos
        .par_iter()
        .map(|&(r, p, y)| {
            let rot = rotation(r, p, y);
            let rt = transpose(&rot);
            let (mae, _) = warp_and_score(&mine, &dji, &rt, sw, sh, false);
            (mae, r, p, y)
        })
        .collect();
    let mut scored = scored;
    scored.sort_by(|a, b| a.0.total_cmp(&b.0));
    eprintln!("粗搜索 Top5（MAE, roll, pitch, yaw）：");
    for s in scored.iter().take(5) {
        eprintln!(
            "  MAE={:.2}  roll={:.0} pitch={:.0} yaw={:.0}",
            s.0, s.1, s.2, s.3
        );
    }

    // 2. 围绕最优粗解做多轮收缩细化（逐步减小步长）。
    let (_, mut br, mut bp, mut by) = scored[0];
    let mut bmae = f64::MAX;
    for (half, step) in [(8.0f32, 2.0f32), (2.0, 0.5), (0.5, 0.1)] {
        let mut refine: Vec<(f32, f32, f32)> = Vec::new();
        let mut k = -half;
        while k <= half + 1e-6 {
            let mut j = -half;
            while j <= half + 1e-6 {
                let mut i = -half;
                while i <= half + 1e-6 {
                    refine.push((br + i, bp + j, by + k));
                    i += step;
                }
                j += step;
            }
            k += step;
        }
        let rscored: Vec<(f64, f32, f32, f32)> = refine
            .par_iter()
            .map(|&(r, p, y)| {
                let rot = rotation(r, p, y);
                let rt = transpose(&rot);
                let (mae, _) = warp_and_score(&mine, &dji, &rt, sw, sh, false);
                (mae, r, p, y)
            })
            .collect();
        for s in rscored {
            if s.0 < bmae {
                bmae = s.0;
                br = s.1;
                bp = s.2;
                by = s.3;
            }
        }
        eprintln!("细化(step={step:.2})：MAE={bmae:.2}  roll={br:.2} pitch={bp:.2} yaw={by:.2}");
    }

    // 3. 以最优旋转把 mine 重采样到 DJI 分辨率，输出对齐图 / 差异热图 / 并排图。
    let rot = rotation(br, bp, by);
    let rt = transpose(&rot);
    let (W, H) = (dji.w, dji.h);
    let (_, aligned) = warp_and_score(&mine, &dji, &rt, W, H, true);
    let Some(aligned) = aligned else {
        return Err("对齐渲染未产出像素".into());
    };

    let mut diff = vec![[0u8; 3]; W * H];
    let mut side = vec![[0u8; 3]; W * 3 * H];
    let mut overall = 0f64;
    let mut seam_sum = 0f64;
    let mut seam_n = 0u64;
    let mut maxd = 0f32;
    for y in 0..H {
        let v = (y as f32 + 0.5) / H as f32;
        let in_seam = (0.35..=0.65).contains(&v);
        for x in 0..W {
            let a = aligned[y * W + x];
            let d = dji.px[y * W + x];
            let dd = ((a[0] as f32 - d[0] as f32).abs()
                + (a[1] as f32 - d[1] as f32).abs()
                + (a[2] as f32 - d[2] as f32).abs())
                / 3.0;
            overall += dd as f64;
            if in_seam {
                seam_sum += dd as f64;
                seam_n += 1;
            }
            maxd = maxd.max(dd);
            // 热图：差值放大 4 倍，灰度→红。
            let g = (dd * 4.0).clamp(0.0, 255.0) as u8;
            diff[y * W + x] = [g, g / 3, g / 3];
            // 并排：DJI | 对齐 | 差异
            side[y * (W * 3) + x] = d;
            side[y * (W * 3) + W + x] = a;
            side[y * (W * 3) + 2 * W + x] = [g, g / 3, g / 3];
        }
    }
    let overall_mae = overall / (W * H) as f64;
    let seam_mae = if seam_n > 0 {
        seam_sum / seam_n as f64
    } else {
        0.0
    };

    // 颜色偏移分析：逐通道平均差（我方 − DJI），以及去除全局色偏后的 MAE。
    let n = (W * H) as f64;
    let mut mean_off = [0f64; 3];
    for i in 0..W * H {
        for k in 0..3 {
            mean_off[k] += aligned[i][k] as f64 - dji.px[i][k] as f64;
        }
    }
    for k in 0..3 {
        mean_off[k] /= n;
    }
    let mut corrected = 0f64;
    for i in 0..W * H {
        let mut d = 0f64;
        for k in 0..3 {
            d += (aligned[i][k] as f64 - mean_off[k] - dji.px[i][k] as f64).abs();
        }
        corrected += d / 3.0;
    }
    let corrected_mae = corrected / n;

    write_png(&format!("{prefix}.aligned.png"), W, H, &aligned)?;
    write_png(&format!("{prefix}.diff.png"), W, H, &diff)?;
    write_png(&format!("{prefix}.side.png"), W * 3, H, &side)?;

    eprintln!("================ 比对结论 ================");
    eprintln!("最优旋转(工具欧拉角)  roll={br:.2}° pitch={bp:.2}° yaw={by:.2}°");
    eprintln!("全图 MAE = {overall_mae:.2} / 255");
    eprintln!("接缝带(35%~65%行) MAE = {seam_mae:.2} / 255");
    eprintln!("单像素最大差 = {maxd:.1} / 255");
    eprintln!(
        "全局色偏(我方−DJI) R={:.1} G={:.1} B={:.1}",
        mean_off[0], mean_off[1], mean_off[2]
    );
    eprintln!("去除全局色偏后 MAE = {corrected_mae:.2} / 255");
    eprintln!("并排图顺序：DJI 基准 | 我方对齐 | 差异热图(×4)");
    Ok(())
}
