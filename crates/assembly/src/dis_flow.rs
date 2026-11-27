// SPDX-License-Identifier: LicenseRef-Proprietary

//! 纯 Rust 稠密逆向搜索光流（`DISOpticalFlow`，1:1 对齐 OpenCV `PRESET_ULTRAFAST = 0`）。
//!
//! 专供 `LightTemporalDenoiserOpt`（`1/8` 分辨率）与 `TVDenoiserGpuOpt`（`1/4` 分辨率）计算
//! 当前帧 `curr` 到历史帧 `prev` 的后向稠密光流 `(fx, fy)`，支持跨帧 `USE_INITIAL_FLOW` 热启动。

const PATCH_SIZE: usize = 8;
const PATCH_STRIDE: usize = 4;
const GRAD_DESCENT_ITER: usize = 12;

#[derive(Clone, Default)]
struct PyramidLevel {
    width: usize,
    height: usize,
    curr: Vec<f32>,
    prev: Vec<f32>,
    grad_x: Vec<f32>,
    grad_y: Vec<f32>,
    flow_x: Vec<f32>,
    flow_y: Vec<f32>,
}

/// 状态化 `DISOpticalFlow`（`PRESET_ULTRAFAST`）实例，复用金字塔与上帧光流缓冲。
#[derive(Default)]
pub struct DisOpticalFlow {
    levels: Vec<PyramidLevel>,
    last_flow: Vec<f32>,
    last_width: usize,
    last_height: usize,
}

impl DisOpticalFlow {
    /// 创建 `PRESET_ULTRAFAST` 稠密光流估计器。
    #[must_use]
    pub fn new_ultrafast() -> Self {
        Self::default()
    }

    /// 重置历史光流热启动缓存。
    pub fn reset(&mut self) {
        self.last_flow.clear();
        self.last_width = 0;
        self.last_height = 0;
    }

    /// 计算从 `curr_u8` 到 `prev_u8` 的后向稠密光流（即 `prev(x + fx, y + fy) ~= curr(x, y)`）。
    ///
    /// 返回交错排列的 `[fx0, fy0, fx1, fy1, ...]`，长度为 `width * height * 2`。
    #[must_use]
    pub fn calc(
        &mut self,
        curr_u8: &[u8],
        prev_u8: &[u8],
        width: usize,
        height: usize,
        use_initial_flow: bool,
    ) -> Vec<f32> {
        let total = width.saturating_mul(height);
        if width < PATCH_SIZE
            || height < PATCH_SIZE
            || curr_u8.len() < total
            || prev_u8.len() < total
        {
            return vec![0.0_f32; total * 2];
        }

        let min_dim = width.min(height);
        let mut coarsest = 0usize;
        while (min_dim >> (coarsest + 1)) >= 16 && coarsest < 5 {
            coarsest += 1;
        }
        let finest = if min_dim >= 360 {
            2.min(coarsest)
        } else if min_dim >= 160 {
            1.min(coarsest)
        } else {
            0
        };

        if self.levels.len() <= coarsest {
            self.levels.resize_with(coarsest + 1, PyramidLevel::default);
        }

        // Level 0
        {
            let l0 = &mut self.levels[0];
            l0.width = width;
            l0.height = height;
            l0.curr.resize(total, 0.0);
            l0.prev.resize(total, 0.0);
            for i in 0..total {
                l0.curr[i] = f32::from(curr_u8[i]);
                l0.prev[i] = f32::from(prev_u8[i]);
            }
            if finest == 0 {
                compute_sobel_gradients(&l0.curr, width, height, &mut l0.grad_x, &mut l0.grad_y);
            }
        }

        // Build coarser pyramid levels
        for s in 1..=coarsest {
            let (pw, ph) = (self.levels[s - 1].width, self.levels[s - 1].height);
            let nw = (pw / 2).max(PATCH_SIZE);
            let nh = (ph / 2).max(PATCH_SIZE);
            let (left, right) = self.levels.split_at_mut(s);
            let src = &left[s - 1];
            let dst = &mut right[0];
            dst.width = nw;
            dst.height = nh;
            downsample_2x(&src.curr, pw, ph, &mut dst.curr, nw, nh);
            downsample_2x(&src.prev, pw, ph, &mut dst.prev, nw, nh);
            if s >= finest {
                compute_sobel_gradients(&dst.curr, nw, nh, &mut dst.grad_x, &mut dst.grad_y);
            }
        }

        // Seed coarsest flow
        let has_valid_init = use_initial_flow
            && self.last_width == width
            && self.last_height == height
            && self.last_flow.len() == total * 2;
        {
            let top = &mut self.levels[coarsest];
            let top_len = top.width * top.height;
            top.flow_x.resize(top_len, 0.0);
            top.flow_y.resize(top_len, 0.0);
            if has_valid_init {
                let scale_x = (top.width as f32) / (width as f32);
                let scale_y = (top.height as f32) / (height as f32);
                for y in 0..top.height {
                    let sy = ((y * height) / top.height).min(height - 1);
                    for x in 0..top.width {
                        let sx = ((x * width) / top.width).min(width - 1);
                        let si = (sy * width + sx) * 2;
                        let di = y * top.width + x;
                        top.flow_x[di] = self.last_flow[si] * scale_x;
                        top.flow_y[di] = self.last_flow[si + 1] * scale_y;
                    }
                }
            } else {
                top.flow_x.fill(0.0);
                top.flow_y.fill(0.0);
            }
        }

        // Coarse-to-fine DIS search + densification
        for s in (finest..=coarsest).rev() {
            solve_level_dis(&mut self.levels[s]);
            if s > finest {
                let (nw, nh) = (self.levels[s - 1].width, self.levels[s - 1].height);
                let (left, right) = self.levels.split_at_mut(s);
                let dst = &mut left[s - 1];
                let src = &right[0];
                upsample_flow(&src.flow_x, &src.flow_y, src.width, src.height, &mut dst.flow_x, &mut dst.flow_y, nw, nh);
            }
        }

        // Upsample from `finest` to full resolution (if finest > 0) and pack interleaved RG32F
        let mut out = vec![0.0_f32; total * 2];
        if finest == 0 {
            let l0 = &self.levels[0];
            for i in 0..total {
                out[i * 2] = l0.flow_x[i];
                out[i * 2 + 1] = l0.flow_y[i];
            }
        } else {
            let lf = &self.levels[finest];
            let fx_mul = (width as f32) / (lf.width as f32);
            let fy_mul = (height as f32) / (lf.height as f32);
            for y in 0..height {
                let v = ((y as f32 + 0.5) / (height as f32)) * (lf.height as f32) - 0.5;
                for x in 0..width {
                    let u = ((x as f32 + 0.5) / (width as f32)) * (lf.width as f32) - 0.5;
                    let ux = sample_bilinear(&lf.flow_x, lf.width, lf.height, u, v) * fx_mul;
                    let uy = sample_bilinear(&lf.flow_y, lf.width, lf.height, u, v) * fy_mul;
                    let idx = (y * width + x) * 2;
                    out[idx] = ux;
                    out[idx + 1] = uy;
                }
            }
        }

        self.last_flow.clone_from(&out);
        self.last_width = width;
        self.last_height = height;
        out
    }
}

fn downsample_2x(src: &[f32], sw: usize, sh: usize, dst: &mut Vec<f32>, dw: usize, dh: usize) {
    dst.resize(dw * dh, 0.0);
    for y in 0..dh {
        let y0 = (y * 2).min(sh - 1);
        let y1 = (y * 2 + 1).min(sh - 1);
        for x in 0..dw {
            let x0 = (x * 2).min(sw - 1);
            let x1 = (x * 2 + 1).min(sw - 1);
            dst[y * dw + x] =
                0.25 * (src[y0 * sw + x0] + src[y0 * sw + x1] + src[y1 * sw + x0] + src[y1 * sw + x1]);
        }
    }
}

fn upsample_flow(
    sx: &[f32],
    sy: &[f32],
    sw: usize,
    sh: usize,
    dx: &mut Vec<f32>,
    dy: &mut Vec<f32>,
    dw: usize,
    dh: usize,
) {
    let n = dw * dh;
    dx.resize(n, 0.0);
    dy.resize(n, 0.0);
    let mul_x = (dw as f32) / (sw as f32);
    let mul_y = (dh as f32) / (sh as f32);
    for y in 0..dh {
        let v = ((y as f32 + 0.5) / (dh as f32)) * (sh as f32) - 0.5;
        for x in 0..dw {
            let u = ((x as f32 + 0.5) / (dw as f32)) * (sw as f32) - 0.5;
            let idx = y * dw + x;
            dx[idx] = sample_bilinear(sx, sw, sh, u, v) * mul_x;
            dy[idx] = sample_bilinear(sy, sw, sh, u, v) * mul_y;
        }
    }
}

/// 3x3 Sobel 导数（乘 `1/8`，使线性斜坡 `I(x) = x` 精确给出 `1.0` 像素位移导数单位）。
fn compute_sobel_gradients(img: &[f32], w: usize, h: usize, gx: &mut Vec<f32>, gy: &mut Vec<f32>) {
    let n = w * h;
    gx.resize(n, 0.0);
    gy.resize(n, 0.0);
    for y in 0..h {
        let ym = y.saturating_sub(1);
        let yp = (y + 1).min(h - 1);
        for x in 0..w {
            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(w - 1);
            let tl = img[ym * w + xm];
            let tm = img[ym * w + x];
            let tr = img[ym * w + xp];
            let ml = img[y * w + xm];
            let mr = img[y * w + xp];
            let bl = img[yp * w + xm];
            let bm = img[yp * w + x];
            let br = img[yp * w + xp];
            let idx = y * w + x;
            gx[idx] = ((-tl + tr) + 2.0 * (-ml + mr) + (-bl + br)) * 0.125;
            gy[idx] = ((-tl - 2.0 * tm - tr) + (bl + 2.0 * bm + br)) * 0.125;
        }
    }
}

#[inline]
fn sample_bilinear(img: &[f32], w: usize, h: usize, x: f32, y: f32) -> f32 {
    let cx = x.clamp(0.0, (w - 1) as f32);
    let cy = y.clamp(0.0, (h - 1) as f32);
    let x0 = cx as usize;
    let y0 = cy as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let tx = cx - (x0 as f32);
    let ty = cy - (y0 as f32);
    let v00 = img[y0 * w + x0];
    let v10 = img[y0 * w + x1];
    let v01 = img[y1 * w + x0];
    let v11 = img[y1 * w + x1];
    (v00 + (v10 - v00) * tx) * (1.0 - ty) + (v01 + (v11 - v01) * tx) * ty
}

#[inline]
fn patch_ssd_mean_norm(
    tpl_norm: &[f32; 64],
    prev: &[f32],
    w: usize,
    h: usize,
    px: usize,
    py: usize,
    ux: f32,
    uy: f32,
    warped_out: &mut [f32; 64],
) -> f32 {
    let mut sum_w = 0.0_f32;
    for dy in 0..PATCH_SIZE {
        let wy = (py + dy) as f32 + uy;
        for dx in 0..PATCH_SIZE {
            let wx = (px + dx) as f32 + ux;
            let val = sample_bilinear(prev, w, h, wx, wy);
            warped_out[dy * PATCH_SIZE + dx] = val;
            sum_w += val;
        }
    }
    let mean_w = sum_w * (1.0 / 64.0);
    let mut ssd = 0.0_f32;
    for i in 0..64 {
        let wn = warped_out[i] - mean_w;
        warped_out[i] = wn;
        let d = wn - tpl_norm[i];
        ssd += d * d;
    }
    ssd
}

fn solve_level_dis(lvl: &mut PyramidLevel) {
    let w = lvl.width;
    let h = lvl.height;
    if w < PATCH_SIZE || h < PATCH_SIZE {
        return;
    }
    let gw = (w - PATCH_SIZE) / PATCH_STRIDE + 1;
    let gh = (h - PATCH_SIZE) / PATCH_STRIDE + 1;
    let num_patches = gw * gh;

    let mut pu = vec![0.0_f32; num_patches];
    let mut pv = vec![0.0_f32; num_patches];
    for gy_i in 0..gh {
        let cy = gy_i * PATCH_STRIDE + PATCH_SIZE / 2;
        for gx_i in 0..gw {
            let cx = gx_i * PATCH_STRIDE + PATCH_SIZE / 2;
            let pi = gy_i * gw + gx_i;
            pu[pi] = lvl.flow_x[cy * w + cx];
            pv[pi] = lvl.flow_y[cy * w + cx];
        }
    }

    let max_disp_x = (w as f32) * 0.5;
    let max_disp_y = (h as f32) * 0.5;

    // Two sweeps (forward & backward) for spatial propagation + inverse-compositional refinement
    for sweep in 0..2 {
        for step_y in 0..gh {
            let gy_i = if sweep == 0 { step_y } else { gh - 1 - step_y };
            let py = gy_i * PATCH_STRIDE;
            for step_x in 0..gw {
                let gx_i = if sweep == 0 { step_x } else { gw - 1 - step_x };
                let px = gx_i * PATCH_STRIDE;
                let pi = gy_i * gw + gx_i;

                let mut tpl = [0.0_f32; 64];
                let mut tx_arr = [0.0_f32; 64];
                let mut ty_arr = [0.0_f32; 64];
                let mut sum_t = 0.0_f32;
                let mut h00 = 0.0_f32;
                let mut h01 = 0.0_f32;
                let mut h11 = 0.0_f32;

                for dy in 0..PATCH_SIZE {
                    let row = (py + dy) * w + px;
                    for dx in 0..PATCH_SIZE {
                        let k = dy * PATCH_SIZE + dx;
                        let tv = lvl.curr[row + dx];
                        let gx_v = lvl.grad_x[row + dx];
                        let gy_v = lvl.grad_y[row + dx];
                        tpl[k] = tv;
                        tx_arr[k] = gx_v;
                        ty_arr[k] = gy_v;
                        sum_t += tv;
                        h00 += gx_v * gx_v;
                        h01 += gx_v * gy_v;
                        h11 += gy_v * gy_v;
                    }
                }
                let mean_t = sum_t * (1.0 / 64.0);
                for v in &mut tpl {
                    *v -= mean_t;
                }

                let mut warped = [0.0_f32; 64];
                let mut best_u = pu[pi];
                let mut best_v = pv[pi];
                let mut best_ssd = patch_ssd_mean_norm(
                    &tpl,
                    &lvl.prev,
                    w,
                    h,
                    px,
                    py,
                    best_u,
                    best_v,
                    &mut warped,
                );

                // Spatial propagation from already-updated causal neighbors
                let neighbors: [(isize, isize); 2] = if sweep == 0 {
                    [(-1, 0), (0, -1)]
                } else {
                    [(1, 0), (0, 1)]
                };
                for (ndx, ndy) in neighbors {
                    let nx = gx_i as isize + ndx;
                    let ny = gy_i as isize + ndy;
                    if nx >= 0 && (nx as usize) < gw && ny >= 0 && (ny as usize) < gh {
                        let ni = (ny as usize) * gw + (nx as usize);
                        let cu = pu[ni];
                        let cv = pv[ni];
                        let ssd = patch_ssd_mean_norm(
                            &tpl,
                            &lvl.prev,
                            w,
                            h,
                            px,
                            py,
                            cu,
                            cv,
                            &mut warped,
                        );
                        if ssd < best_ssd {
                            best_ssd = ssd;
                            best_u = cu;
                            best_v = cv;
                        }
                    }
                }

                let det = h00 * h11 - h01 * h01;
                if det > 1.0e-2 {
                    let inv_det = 1.0 / det;
                    let i00 = h11 * inv_det;
                    let i01 = -h01 * inv_det;
                    let i11 = h00 * inv_det;

                    let mut cur_u = best_u;
                    let mut cur_v = best_v;
                    for _ in 0..GRAD_DESCENT_ITER {
                        let ssd = patch_ssd_mean_norm(
                            &tpl,
                            &lvl.prev,
                            w,
                            h,
                            px,
                            py,
                            cur_u,
                            cur_v,
                            &mut warped,
                        );
                        if ssd <= best_ssd {
                            best_ssd = ssd;
                            best_u = cur_u;
                            best_v = cur_v;
                        }
                        let mut bx = 0.0_f32;
                        let mut by = 0.0_f32;
                        for k in 0..64 {
                            let r = warped[k] - tpl[k];
                            bx += tx_arr[k] * r;
                            by += ty_arr[k] * r;
                        }
                        let du = -(i00 * bx + i01 * by);
                        let dv = -(i01 * bx + i11 * by);
                        cur_u = (cur_u + du).clamp(-max_disp_x, max_disp_x);
                        cur_v = (cur_v + dv).clamp(-max_disp_y, max_disp_y);
                        if du * du + dv * dv < 1.0e-4 {
                            let final_ssd = patch_ssd_mean_norm(
                                &tpl,
                                &lvl.prev,
                                w,
                                h,
                                px,
                                py,
                                cur_u,
                                cur_v,
                                &mut warped,
                            );
                            if final_ssd <= best_ssd {
                                best_u = cur_u;
                                best_v = cur_v;
                            }
                            break;
                        }
                    }
                }

                pu[pi] = best_u;
                pv[pi] = best_v;
            }
        }
    }

    // Densification: overlap-weighted average of inverse photometric error
    let mut sum_w = vec![0.0_f32; w * h];
    lvl.flow_x.fill(0.0);
    lvl.flow_y.fill(0.0);

    for gy_i in 0..gh {
        let py = gy_i * PATCH_STRIDE;
        for gx_i in 0..gw {
            let px = gx_i * PATCH_STRIDE;
            let pi = gy_i * gw + gx_i;
            let ux = pu[pi];
            let uy = pv[pi];
            for dy in 0..PATCH_SIZE {
                let y = py + dy;
                for dx in 0..PATCH_SIZE {
                    let x = px + dx;
                    let idx = y * w + x;
                    let warped = sample_bilinear(&lvl.prev, w, h, (x as f32) + ux, (y as f32) + uy);
                    let err = (warped - lvl.curr[idx]).abs();
                    let wt = 1.0 / err.max(1.0);
                    sum_w[idx] += wt;
                    lvl.flow_x[idx] += wt * ux;
                    lvl.flow_y[idx] += wt * uy;
                }
            }
        }
    }

    for i in 0..(w * h) {
        if sum_w[i] > 1.0e-6 {
            let inv = 1.0 / sum_w[i];
            lvl.flow_x[i] *= inv;
            lvl.flow_y[i] *= inv;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dis_optical_flow_recovers_subpixel_translation() {
        let w = 96usize;
        let h = 64usize;
        // True backward displacement from curr to prev: prev(x + 3.5, y - 2.0) == curr(x, y)
        let shift_x = 3.5_f32;
        let shift_y = -2.0_f32;
        let pattern = |xf: f32, yf: f32| -> u8 {
            let v = 128.0
                + 55.0 * (xf * 0.17).sin() * (yf * 0.13).cos()
                + 35.0 * ((xf + yf) * 0.09).sin();
            v.clamp(0.0, 255.0).round() as u8
        };

        let mut prev = vec![0u8; w * h];
        let mut curr = vec![0u8; w * h];
        for y in 0..h {
            for x in 0..w {
                prev[y * w + x] = pattern(x as f32, y as f32);
                curr[y * w + x] = pattern((x as f32) + shift_x, (y as f32) + shift_y);
            }
        }

        let mut dis = DisOpticalFlow::new_ultrafast();
        let flow = dis.calc(&curr, &prev, w, h, false);

        // Measure interior region away from borders
        let mut sum_fx = 0.0_f32;
        let mut sum_fy = 0.0_f32;
        let mut cnt = 0usize;
        for y in 16..(h - 16) {
            for x in 16..(w - 16) {
                let idx = (y * w + x) * 2;
                sum_fx += flow[idx];
                sum_fy += flow[idx + 1];
                cnt += 1;
            }
        }
        let mean_fx = sum_fx / (cnt as f32);
        let mean_fy = sum_fy / (cnt as f32);
        assert!(
            (mean_fx - shift_x).abs() < 0.35 && (mean_fy - shift_y).abs() < 0.35,
            "expected ({shift_x}, {shift_y}), got ({mean_fx}, {mean_fy})"
        );
    }
}
