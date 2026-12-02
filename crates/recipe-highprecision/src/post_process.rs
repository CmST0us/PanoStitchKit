// SPDX-License-Identifier: LicenseRef-Proprietary

//! `PostProcesser` 的主机端实现（`warp_post_process` 与 `blend_post_process`）。
//!
//! 复刻 `PostProcesser+WithoutBlending` 与 `PostProcesser+OnlyBlending` 算子图的全部数值细节：
//! - 四次低分辨 `resample` 使用 `align_corners = false` + `GridSamplePadding::Border`；
//! - 两次全尺寸 `resample` 使用 `align_corners = true` + `GridSamplePadding::Reflection`；
//! - 修补遮罩使用 9 抽头高斯核，融合遮罩使用模型原始的 3×3 卷积权重。

use pano_core::{Error, ErrorCode, Result, domain};
use pano_provider_host::{GridSampleOptions, GridSamplePadding, grid_sample_bilinear};

/// 低分辨侧宽度（3 套产品包中均为 768）。
pub const POST_LOW_WIDTH: usize = 768;
/// 低分辨侧高度（3 套产品包中均为 96）。
pub const POST_LOW_HEIGHT: usize = 96;
/// `mask_lr_00` 被清零的起始行（`70..96` 清零）。
pub const MASK_00_CLEAR_FROM_ROW: usize = 70;
/// `mask_lr_01` 顶部被清零的行数（`0..28` 清零）。
pub const MASK_01_CLEAR_ROWS: usize = 28;
/// 360° 环绕接缝交叉淡化的列数。
pub const SEAM_COLUMNS: usize = 7;

const WIDTH: usize = POST_LOW_WIDTH;
const HEIGHT: usize = POST_LOW_HEIGHT;
const PLANE: usize = WIDTH * HEIGHT;
const FADE_ROWS: usize = 48;
const ERODE_KERNEL: usize = 7;

const OVERFLOW_HALF: f32 = 0.5;
const OVERFLOW_GAIN: f32 = 1.2;
const REPAIR_GAIN: f32 = 1.5;
const REPAIR_EPSILON: f32 = 0.001;
const LOST_ROWS_CEILING: f32 = 100_000.0;
const MASK_ROWS: f32 = 96.0;
const FLOW_HALF: f32 = 0.5;

const RAMP_ZERO_ROW: usize = 57;
const RAMP_STEPS: usize = 18;

// FP32 coefficients shared by the three OnlyBlending model packages.
const CORNER: f32 = f32::from_bits(0x3d69_f4d5);
const EDGE: f32 = f32::from_bits(0x3dff_80fc);
const CENTER: f32 = f32::from_bits(0x3e8b_8497);
pub(crate) const BLEND_KERNEL: [[f32; 3]; 3] = [
    [CORNER, EDGE, CORNER],
    [EDGE, CENTER, EDGE],
    [CORNER, EDGE, CORNER],
];

/// [`warp_post_process`] 的输入请求。
#[derive(Clone, Copy, Debug)]
pub struct WarpRequest<'a> {
    /// `[1, 2, 96, 768]`，两个平面依次是 x、y 位移。
    pub flow_low_00: &'a [f32],
    /// `[1, 2, 96, 768]`，两个平面依次是 x、y 位移。
    pub flow_low_01: &'a [f32],
    /// `[1, 3, height, width]`。
    pub image_high_00: &'a [f32],
    /// `[1, 3, height, width]`。
    pub image_high_01: &'a [f32],
    /// `[1, 3, 96, 768]`。
    pub mask_low_00: &'a [f32],
    /// `[1, 3, 96, 768]`。
    pub mask_low_01: &'a [f32],
    /// 全尺寸宽度。
    pub width: usize,
    /// 全尺寸高度。
    pub height: usize,
}

/// [`warp_post_process`] 的输出结果。
#[derive(Clone, Debug, Default)]
pub struct WarpResult {
    /// `[1, 3, height, width]`。
    pub warped_image_00: Vec<f32>,
    /// `[1, 3, height, width]`。
    pub warped_image_01: Vec<f32>,
    /// `[1, 3, 96, 768]`。
    pub warped_mask_00: Vec<f32>,
    /// `[1, 3, 96, 768]`。
    pub warped_mask_01: Vec<f32>,
}

/// [`blend_post_process`] 的输入请求。
#[derive(Clone, Copy, Debug)]
pub struct BlendRequest<'a> {
    /// `[1, 3, height, width]`。
    pub warped_image_00: &'a [f32],
    /// `[1, 3, height, width]`。
    pub warped_image_01: &'a [f32],
    /// `[1, 3, 96, 768]`。
    pub warped_mask_00: &'a [f32],
    /// `[1, 3, 96, 768]`。
    pub warped_mask_01: &'a [f32],
    /// 全尺寸宽度。
    pub width: usize,
    /// 全尺寸高度。
    pub height: usize,
}

fn gaussian_taps<const TAPS: usize>(sigma: f64) -> [f32; TAPS] {
    let mut weights = [0.0f64; TAPS];
    let center = (TAPS - 1) as f64 / 2.0;
    let mut total = 0.0f64;
    for (tap, w) in weights.iter_mut().enumerate() {
        let offset = tap as f64 - center;
        *w = (-(offset * offset) / (2.0 * sigma * sigma)).exp();
        total += *w;
    }
    let mut taps = [0.0f32; TAPS];
    for (dst, &w) in taps.iter_mut().zip(weights.iter()) {
        *dst = (w / total) as f32;
    }
    taps
}

/// 修补遮罩 `9×9` 深度可分离卷积核的一维因子（`σ = 1.7` 的归一化高斯，9 抽头）。
#[must_use]
pub fn repair_kernel_taps() -> [f32; 9] {
    gaussian_taps::<9>(1.7)
}

/// 融合高斯的一维参考系数（`σ = 0.8`，3 抽头）。模型卷积使用独立舍入的二维权重。
#[must_use]
pub fn blend_kernel_taps() -> [f32; 3] {
    gaussian_taps::<3>(0.8)
}

/// 融合阶段的常量行斜坡：`clamp((57 - r) / 18, 0, 1)`。
#[must_use]
pub fn blend_row_ramp() -> [f32; POST_LOW_HEIGHT] {
    let mut ramp = [0.0f32; POST_LOW_HEIGHT];
    for (row, dst) in ramp.iter_mut().enumerate() {
        let value = (RAMP_ZERO_ROW as f64 - row as f64) / (RAMP_STEPS as f64);
        *dst = value.clamp(0.0, 1.0) as f32;
    }
    ramp
}

fn bad_shape(what: &str) -> Error {
    Error::new(
        domain::KIT,
        ErrorCode::InvalidArgument,
        format!("warp 的输入形状不符：{what}"),
    )
}

fn clear_rows(mask: &mut [f32], first_row: usize, last_row: usize) {
    for channel in 0..3 {
        let plane = &mut mask[channel * PLANE..(channel + 1) * PLANE];
        plane[first_row * WIDTH..last_row * WIDTH].fill(0.0);
    }
}

fn fade_flow(flow: &[f32], top: bool) -> Vec<f32> {
    let mut faded = flow.to_vec();
    let last = (FADE_ROWS - 1) as f32;
    for channel in 0..2 {
        for row in 0..HEIGHT {
            let in_top = row < FADE_ROWS;
            if in_top != top {
                continue;
            }
            let index = if top { row } else { row - FADE_ROWS };
            let weight = if top {
                (index as f32) / last
            } else {
                1.0f32 - (index as f32) / last
            };
            let line =
                &mut faded[channel * PLANE + row * WIDTH..channel * PLANE + (row + 1) * WIDTH];
            for value in line {
                *value *= weight;
            }
        }
    }
    faded
}

fn build_grid(flow: &[f32]) -> Vec<f32> {
    let mut grid = vec![0.0f32; PLANE * 2];
    let inverse_x = 1.0f32 / ((WIDTH - 1) as f32);
    let inverse_y = 1.0f32 / ((HEIGHT - 1) as f32);
    for row in 0..HEIGHT {
        for column in 0..WIDTH {
            let at = row * WIDTH + column;
            let mesh_x = flow[at] * FLOW_HALF + (column as f32);
            let mesh_y = flow[PLANE + at] * FLOW_HALF + (row as f32);
            grid[at * 2] = ((mesh_x * inverse_x) * 2.0f32) - 1.0f32;
            grid[at * 2 + 1] = ((mesh_y * inverse_y) * 2.0f32) - 1.0f32;
        }
    }
    grid
}

fn sample_binary_mask(mask: &[f32], grid: &[f32]) -> Result<Vec<f32>> {
    let mut values = grid_sample_bilinear(
        mask,
        3,
        HEIGHT,
        WIDTH,
        grid,
        HEIGHT,
        WIDTH,
        GridSampleOptions {
            align_corners: false,
            padding: GridSamplePadding::Border,
        },
    )?;
    for value in &mut values {
        *value = value.ceil().clamp(0.0, 1.0);
    }
    Ok(values)
}

fn min_filter_and_upsample(source: &[f32], channels: usize) -> Vec<f32> {
    let pooled_height = HEIGHT - ERODE_KERNEL + 1;
    let pooled_width = WIDTH - ERODE_KERNEL + 1;
    let mut pooled = vec![0.0f32; channels * pooled_height * pooled_width];
    for channel in 0..channels {
        let input = &source[channel * PLANE..(channel + 1) * PLANE];
        let out = &mut pooled
            [channel * pooled_height * pooled_width..(channel + 1) * pooled_height * pooled_width];
        for row in 0..pooled_height {
            for column in 0..pooled_width {
                let mut smallest = f32::INFINITY;
                for dy in 0..ERODE_KERNEL {
                    let line = &input[(row + dy) * WIDTH + column..];
                    for &val in &line[..ERODE_KERNEL] {
                        smallest = smallest.min(val);
                    }
                }
                out[row * pooled_width + column] = smallest;
            }
        }
    }
    let mut eroded = vec![0.0f32; channels * PLANE];
    for channel in 0..channels {
        let input = &pooled
            [channel * pooled_height * pooled_width..(channel + 1) * pooled_height * pooled_width];
        let out = &mut eroded[channel * PLANE..(channel + 1) * PLANE];
        // Core ML nearest-neighbor upsampling samples at the destination pixel center.
        for row in 0..HEIGHT {
            let source_row = (2 * row + 1) * pooled_height / (2 * HEIGHT);
            for column in 0..WIDTH {
                let source_column = (2 * column + 1) * pooled_width / (2 * WIDTH);
                out[row * WIDTH + column] = input[source_row * pooled_width + source_column];
            }
        }
    }
    eroded
}

fn column_sums(tensor: &[f32]) -> Vec<f32> {
    let mut sums = vec![0.0f32; WIDTH];
    for row in 0..HEIGHT {
        let line = &tensor[row * WIDTH..(row + 1) * WIDTH];
        for (sum, &val) in sums.iter_mut().zip(line.iter()) {
            *sum += val;
        }
    }
    sums
}

fn reflect_coord(index: isize, extent: isize) -> usize {
    if extent <= 1 {
        return 0;
    }
    let period = 2 * (extent - 1);
    let mut wrapped = index % period;
    if wrapped < 0 {
        wrapped += period;
    }
    (if wrapped < extent {
        wrapped
    } else {
        period - wrapped
    }) as usize
}

fn separable_blur(source: &[f32], channels: usize, taps: &[f32]) -> Vec<f32> {
    let pad = (taps.len() - 1) / 2;
    let mut horizontal = vec![0.0f32; source.len()];
    let mut result = vec![0.0f32; source.len()];
    for channel in 0..channels {
        let input = &source[channel * PLANE..(channel + 1) * PLANE];
        let mid = &mut horizontal[channel * PLANE..(channel + 1) * PLANE];
        for row in 0..HEIGHT {
            for column in 0..WIDTH {
                let mut sum = 0.0f32;
                for (tap, &weight) in taps.iter().enumerate() {
                    let sc = reflect_coord((column + tap) as isize - pad as isize, WIDTH as isize);
                    sum += weight * input[row * WIDTH + sc];
                }
                mid[row * WIDTH + column] = sum;
            }
        }
        let out = &mut result[channel * PLANE..(channel + 1) * PLANE];
        for row in 0..HEIGHT {
            for column in 0..WIDTH {
                let mut sum = 0.0f32;
                for (tap, &weight) in taps.iter().enumerate() {
                    let sr = reflect_coord((row + tap) as isize - pad as isize, HEIGHT as isize);
                    sum += weight * mid[sr * WIDTH + column];
                }
                out[row * WIDTH + column] = sum;
            }
        }
    }
    result
}

fn blur_blend_weights(source: &[f32]) -> Vec<f32> {
    let mut output = vec![0.0; source.len()];
    for (src, dst) in source
        .chunks_exact(PLANE)
        .zip(output.chunks_exact_mut(PLANE))
    {
        for (i, pixel) in dst.iter_mut().enumerate() {
            let (x, y) = ((i % WIDTH) as isize, (i / WIDTH) as isize);
            for (dy, taps) in BLEND_KERNEL.iter().enumerate() {
                let row = reflect_coord(y + dy as isize - 1, HEIGHT as isize) * WIDTH;
                let mut sum = 0.0;
                for (dx, &tap) in taps.iter().enumerate() {
                    let col = reflect_coord(x + dx as isize - 1, WIDTH as isize);
                    sum = tap.mul_add(src[row + col], sum);
                }
                *pixel += sum;
            }
        }
    }
    output
}

fn close_seam(flow: &mut [f32]) {
    for channel in 0..2 {
        let plane = &mut flow[channel * PLANE..(channel + 1) * PLANE];
        for row in 0..HEIGHT {
            let line = &mut plane[row * WIDTH..(row + 1) * WIDTH];
            let leftmost = line[0];
            let mut blended = [0.0f32; SEAM_COLUMNS];
            for (index, slot) in blended.iter_mut().enumerate() {
                let to_left = (index as f32) / ((SEAM_COLUMNS - 1) as f32);
                let to_right = 1.0f32 - to_left;
                *slot = to_left * leftmost + to_right * line[WIDTH - SEAM_COLUMNS + index];
            }
            line[WIDTH - SEAM_COLUMNS..].copy_from_slice(&blended);
        }
    }
}

fn upsample_bilinear_plane(
    plane: &[f32],
    in_width: usize,
    in_height: usize,
    out_width: usize,
    out_height: usize,
) -> Vec<f32> {
    let mut scaled = vec![0.0f32; out_width * out_height];
    let scale_x = if out_width > 1 {
        (in_width - 1) as f64 / (out_width - 1) as f64
    } else {
        0.0
    };
    let scale_y = if out_height > 1 {
        (in_height - 1) as f64 / (out_height - 1) as f64
    } else {
        0.0
    };
    for row in 0..out_height {
        let y = (row as f64) * scale_y;
        let top = y.floor() as usize;
        let bottom = (top + 1).min(in_height - 1);
        let dy = y - (top as f64);
        for column in 0..out_width {
            let x = (column as f64) * scale_x;
            let left = x.floor() as usize;
            let right = (left + 1).min(in_width - 1);
            let dx = x - (left as f64);
            let upper = f64::from(plane[top * in_width + left]) * (1.0 - dx)
                + f64::from(plane[top * in_width + right]) * dx;
            let lower = f64::from(plane[bottom * in_width + left]) * (1.0 - dx)
                + f64::from(plane[bottom * in_width + right]) * dx;
            scaled[row * out_width + column] = (upper * (1.0 - dy) + lower * dy) as f32;
        }
    }
    scaled
}

fn upsample_grid(grid: &[f32], width: usize, height: usize) -> Vec<f32> {
    let mut scaled = vec![0.0f32; width * height * 2];
    let mut plane = vec![0.0f32; PLANE];
    for component in 0..2 {
        for at in 0..PLANE {
            plane[at] = grid[at * 2 + component];
        }
        let up = upsample_bilinear_plane(&plane, WIDTH, HEIGHT, width, height);
        for (at, &val) in up.iter().enumerate() {
            scaled[at * 2 + component] = val;
        }
    }
    scaled
}

/// 主机端复刻 `PostProcesser+WithoutBlending`（warp）。
///
/// # Errors
///
/// 当全尺寸宽高为 0 或任一张量长度与声明尺寸不符时返回 [`ErrorCode::InvalidArgument`]。
pub fn warp_post_process(request: &WarpRequest<'_>) -> Result<WarpResult> {
    if request.width == 0 || request.height == 0 {
        return Err(bad_shape("全尺寸的宽高必须非零"));
    }
    if request.flow_low_00.len() != 2 * PLANE || request.flow_low_01.len() != 2 * PLANE {
        return Err(bad_shape("光流必须是 [1,2,96,768]"));
    }
    if request.mask_low_00.len() != 3 * PLANE || request.mask_low_01.len() != 3 * PLANE {
        return Err(bad_shape("遮罩必须是 [1,3,96,768]"));
    }
    let high_plane = request.width * request.height;
    if request.image_high_00.len() != 3 * high_plane
        || request.image_high_01.len() != 3 * high_plane
    {
        return Err(bad_shape("图像必须是 [1,3,height,width]"));
    }

    let mut mask00 = request.mask_low_00.to_vec();
    let mut mask01 = request.mask_low_01.to_vec();
    clear_rows(&mut mask00, MASK_00_CLEAR_FROM_ROW, HEIGHT);
    clear_rows(&mut mask01, 0, MASK_01_CLEAR_ROWS);

    let flow_fade_bottom = fade_flow(request.flow_low_00, false);
    let flow_fade_top = fade_flow(request.flow_low_01, true);

    let binary00 = sample_binary_mask(&mask00, &build_grid(&flow_fade_top))?;
    let binary01 = sample_binary_mask(&mask01, &build_grid(&flow_fade_bottom))?;

    let eroded00 = min_filter_and_upsample(&binary00, 3);
    let eroded01 = min_filter_and_upsample(&binary01, 3);

    let count00 = column_sums(&eroded00);
    let count01 = column_sums(&eroded01);
    let original00 = column_sums(&mask00);
    let original01 = column_sums(&mask01);

    let mut repair_source00 = vec![0.0f32; 2 * PLANE];
    let mut repair_source01 = vec![0.0f32; 2 * PLANE];
    for column in 0..WIDTH {
        let overflow = ((MASK_ROWS - count01[column]) - count00[column]).max(0.0);
        let numerator = (overflow * OVERFLOW_HALF) * OVERFLOW_GAIN * REPAIR_GAIN;
        let lost00 = (original00[column] - count00[column]).clamp(0.0, LOST_ROWS_CEILING);
        let lost01 = (original01[column] - count01[column]).clamp(0.0, LOST_ROWS_CEILING);
        let ratio00 = (numerator / (lost00 + REPAIR_EPSILON)).min(1.0);
        let ratio01 = (numerator / (lost01 + REPAIR_EPSILON)).min(1.0);
        for channel in 0..2 {
            for row in 0..HEIGHT {
                let at = channel * PLANE + row * WIDTH + column;
                repair_source00[at] = 1.0f32 - ratio00;
                repair_source01[at] = 1.0f32 - ratio01;
            }
        }
    }

    let repair_taps = repair_kernel_taps();
    let repair00 = separable_blur(&repair_source00, 2, &repair_taps);
    let repair01 = separable_blur(&repair_source01, 2, &repair_taps);

    let mut flow00 = flow_fade_top;
    let mut flow01 = flow_fade_bottom;
    for at in 0..2 * PLANE {
        flow00[at] *= repair00[at];
        flow01[at] *= repair01[at];
    }
    close_seam(&mut flow00);
    close_seam(&mut flow01);

    let grid00 = build_grid(&flow00);
    let grid01 = build_grid(&flow01);
    let low_opts = GridSampleOptions {
        align_corners: false,
        padding: GridSamplePadding::Border,
    };
    let warped_mask_00 =
        grid_sample_bilinear(&mask00, 3, HEIGHT, WIDTH, &grid00, HEIGHT, WIDTH, low_opts)?;
    let warped_mask_01 =
        grid_sample_bilinear(&mask01, 3, HEIGHT, WIDTH, &grid01, HEIGHT, WIDTH, low_opts)?;

    let high_opts = GridSampleOptions {
        align_corners: true,
        padding: GridSamplePadding::Reflection,
    };
    let high_grid00 = upsample_grid(&grid00, request.width, request.height);
    let warped_image_00 = grid_sample_bilinear(
        request.image_high_00,
        3,
        request.height,
        request.width,
        &high_grid00,
        request.height,
        request.width,
        high_opts,
    )?;

    let high_grid01 = upsample_grid(&grid01, request.width, request.height);
    let warped_image_01 = grid_sample_bilinear(
        request.image_high_01,
        3,
        request.height,
        request.width,
        &high_grid01,
        request.height,
        request.width,
        high_opts,
    )?;

    Ok(WarpResult {
        warped_image_00,
        warped_image_01,
        warped_mask_00,
        warped_mask_01,
    })
}

/// 主机端复刻 `PostProcesser+OnlyBlending`（blend）。
///
/// # Errors
///
/// 当全尺寸宽高为 0 或任一张量长度与声明尺寸不符时返回 [`ErrorCode::InvalidArgument`]。
pub fn blend_post_process(request: &BlendRequest<'_>) -> Result<Vec<f32>> {
    if request.width == 0 || request.height == 0 {
        return Err(bad_shape("全尺寸的宽高必须非零"));
    }
    if request.warped_mask_00.len() != 3 * PLANE || request.warped_mask_01.len() != 3 * PLANE {
        return Err(bad_shape("遮罩必须是 [1,3,96,768]"));
    }
    let high_plane = request.width * request.height;
    if request.warped_image_00.len() != 3 * high_plane
        || request.warped_image_01.len() != 3 * high_plane
    {
        return Err(bad_shape("图像必须是 [1,3,height,width]"));
    }

    let eroded00 = min_filter_and_upsample(request.warped_mask_00, 3);
    let eroded01 = min_filter_and_upsample(request.warped_mask_01, 3);

    let ramp = blend_row_ramp();
    let mut weight = vec![0.0f32; 3 * PLANE];
    for channel in 0..3 {
        for (row, &row_weight) in ramp.iter().enumerate() {
            for column in 0..WIDTH {
                let at = channel * PLANE + row * WIDTH + column;
                let clipped = (row_weight + (1.0f32 - eroded01[at])).clamp(0.0, 1.0);
                let removed = clipped * (1.0f32 - eroded00[at]);
                weight[at] = (clipped - removed).clamp(0.0, 1.0);
            }
        }
    }

    let blurred = blur_blend_weights(&weight);

    let mut stitched = vec![0.0f32; 3 * high_plane];
    for channel in 0..3 {
        let plane = upsample_bilinear_plane(
            &blurred[channel * PLANE..(channel + 1) * PLANE],
            WIDTH,
            HEIGHT,
            request.width,
            request.height,
        );
        for (at, &w) in plane.iter().enumerate() {
            let index = channel * high_plane + at;
            stitched[index] =
                request.warped_image_00[index] * w + request.warped_image_01[index] * (1.0f32 - w);
        }
    }
    Ok(stitched)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flat_blend_weight_matches_the_only_blending_model() {
        // Core ML's convolution of ones differs by two ULP from 1.0. This
        // rounds differently when the resulting blend is converted to bytes.
        let weights = blur_blend_weights(&vec![1.0; PLANE]);
        assert!(weights.iter().all(|v| v.to_bits() == 0x3f7f_fffe));
    }

    #[test]
    fn eroded_mask_resamples_pixel_centers_at_holes_and_borders() {
        let mut mask = vec![1.0; PLANE];
        mask[7 * WIDTH + 7] = 0.0;
        mask[PLANE - 1] = 0.0;
        let eroded = min_filter_and_upsample(&mask, 1);
        // The first hole affects pooled columns and rows 1..=7. At the
        // 762×90 → 768×96 resize this covers output columns 1..=7, rows 1..=8.
        for y in 0..HEIGHT {
            for x in 0..WIDTH {
                let interior_hole = (1..=7).contains(&x) && (1..=8).contains(&y);
                let last_pixel = x == WIDTH - 1 && y == HEIGHT - 1;
                assert_eq!(eroded[y * WIDTH + x] == 0.0, interior_hole || last_pixel);
            }
        }
    }

    #[cfg(target_vendor = "apple")]
    #[test]
    fn metal_blend_samples_the_same_mask_edges_as_the_host() -> Result<()> {
        use crate::{MetalPost, pack_tensor, unpack_tensor};
        use pano_contracts::{ChannelOrder, ImageDescriptor};
        use pano_provider_host::ImageBuffer;

        let (width, height) = (769, HEIGHT);
        let descriptor = ImageDescriptor {
            width: width as u32,
            height: height as u32,
            channels: ChannelOrder::Bgra,
            has_alpha: true,
            ..ImageDescriptor::default()
        };
        let mut upper = ImageBuffer::allocate(descriptor)?;
        let mut lower = ImageBuffer::allocate(descriptor)?;
        upper.pixels.fill(255);
        lower.pixels.fill(0);
        for pixel in lower.pixels.chunks_exact_mut(4) {
            pixel[3] = 255;
        }
        let masks = [
            (0..3 * PLANE)
                .map(|i| if i % PLANE == 7 * WIDTH + 7 { 0.0 } else { 1.0 })
                .collect(),
            vec![1.0; 3 * PLANE],
        ];
        let images = [upper.span(), lower.span()];
        let mut actual = ImageBuffer::allocate(descriptor)?;
        MetalPost::create()?.blend(&images, &masks, &mut actual.pixels, actual.row_stride)?;
        let reference = blend_post_process(&BlendRequest {
            warped_image_00: &pack_tensor(&images[0], false)?,
            warped_image_01: &pack_tensor(&images[1], false)?,
            warped_mask_00: &masks[0],
            warped_mask_01: &masks[1],
            width,
            height,
        })?;
        let reference = unpack_tensor(&reference, width, height, ChannelOrder::Bgra)?;
        assert!(
            actual
                .pixels
                .iter()
                .zip(reference.pixels)
                .all(|(a, b)| a.abs_diff(b) <= 1)
        );
        Ok(())
    }
}
