// SPDX-License-Identifier: LicenseRef-Proprietary

//! Metal 传统接缝融合加速器。
//!
//! 在 Apple 平台上使用 Metal compute 着色器加速：
//! - AB low 图像准备（下采样与高斯滤波）
//! - 曝光直方图前置预计算与遮罩生成
//! - 逐列颜色统计
//! - 曝光补偿应用
//! - 动态 alpha 覆盖边界扫描
//! - 非 AI 多频段接缝融合（`pisBlend`）

use core::ffi::c_void;
use std::sync::{Arc, Mutex};

use pano_contracts::{ChannelOrder, ImageDescriptor, ImageSurface, Rect, SampleType};
use pano_core::{Error, ErrorCode, Result, Status, domain};
use pano_provider_host::{ImageBuffer, ImageSpan, WarpedMaskBoundaries};
use pano_provider_metal::{
    AutoreleasePool, ComputeDispatch, METAL_DOMAIN, MappedBuffer, MetalCommandBatch, MetalContext,
    MetalObject, MetalResourceCache, MetalResourcePool, encode_compute,
};
use pano_recipe_studio1211::ab_sun_glare::{
    AbLowImagePair, AbLowImagePreparing, prepare_ab_low_images,
};
use pano_recipe_studio1211::exposure_field::{
    ExposureColumnStatistics, ExposureGainField, ExposureHistogramColumnStatistics,
    ExposureHistogramPrepass, ExposureHistogramPrepassOptions, ExposureStatisticsComputing,
    ExposureStatisticsOptions, MaskView, compute_exposure_column_statistics,
    compute_exposure_histogram_prepass,
};
use pano_recipe_studio1211::flow_stitch::{
    FlowSeamBlending, FlowSeamComposition, FlowSeamStitchResult, FlowStitchOptions,
    stitch_flow_seams,
};
use pano_recipe_studio1211::optical_flow::{
    BidirectionalFlow, FlowWarpedPair, warp_flow_aligned_pair_with_flow,
};

const SOURCE: &str = include_str!("../shaders/metal_blend.metal");

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct Params {
    w: u32,
    h: u32,
    step: i32,
    red: u32,
    eye: u32,
    device_type: i32,
    threshold: f32,
    valid_difference: f32,
    masked_difference: f32,
    grid_w: u32,
    grid_h: u32,
    scale_w: f32,
    scale_h: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct ColumnConfig {
    upper_height: i32,
    lower_height: i32,
    histogram_override: u32,
}

fn supported(image: &ImageSpan<'_>) -> bool {
    image.validate().is_ok()
        && image.descriptor.sample == SampleType::Unorm8
        && image.descriptor.bits_per_sample == 8
        && image.descriptor.has_alpha
        && (image.descriptor.channels == ChannelOrder::Rgba
            || image.descriptor.channels == ChannelOrder::Bgra)
        && image.descriptor.width <= 16384
        && image.descriptor.height <= 16384
}

fn run_command(
    context: &MetalContext,
    label: &'static str,
    encode: impl FnOnce(MetalObject) -> Status,
) -> Status {
    let batch = MetalCommandBatch::create(context, Some(label))?;
    if !batch.append(encode, true)? {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::InternalError,
            "新建的 Metal 命令批拒绝了编码",
        ));
    }
    Ok(())
}

fn dispatch_compute_named(
    context: &MetalContext,
    cmd: MetalObject,
    name: &str,
    params: &Params,
    buffers: &[MetalObject],
    dispatch_height: Option<usize>,
) -> Status {
    let pipeline = context.compute_pipeline(name)?;
    let d = ComputeDispatch {
        pipeline,
        textures: &[],
        constants: core::ptr::from_ref(params).cast::<c_void>(),
        constants_size: core::mem::size_of::<Params>(),
        width: params.w as usize,
        height: dispatch_height.unwrap_or(params.h as usize),
        buffers,
    };
    // SAFETY: cmd 与 pipeline 均有效存活，buffers 与 constants 匹配。
    unsafe { encode_compute(cmd, &d) }
}

/// Metal 传统接缝多频段加速器。
pub struct MetalBlend {
    context: MetalContext,
    cache: Option<MetalResourceCache>,
}

// SAFETY: MetalBlend 内部在调用前由互斥锁保护，无跨线程数据竞争。
unsafe impl Send for MetalBlend {}

impl MetalBlend {
    /// 初始化 Metal 上下文与着色器管线。
    ///
    /// # Errors
    ///
    /// 当 Metal 设备初始化失败或管线库构建失败时返回错误。
    pub fn initialize(&mut self) -> Result<()> {
        self.context.initialize(SOURCE, false)?;
        let mut cache = MetalResourceCache::new(&self.context);

        // 预分配 256 个实数的归一化表
        let norm = cache.buffer("normalization", 256 * 4)?;
        // SAFETY: normalization 缓冲容量为 256 * 4 字节，由 shared 内存支持。
        let norm_slice =
            unsafe { core::slice::from_raw_parts_mut(norm.contents.cast::<f32>(), 256) };
        for (i, v) in norm_slice.iter_mut().enumerate() {
            *v = i as f32 / 255.0;
        }

        for name in [
            "pisBlend",
            "pisCompensate",
            "pisBounds",
            "pisHistogram",
            "pisColorStatistics",
            "pisWarp",
            "pisLowResize",
            "pisLowGaussian",
        ] {
            self.context.compute_pipeline(name)?;
        }

        self.cache = Some(cache);
        Ok(())
    }

    fn upload(&mut self, slot: &str, image: &ImageSpan<'_>) -> Result<MappedBuffer> {
        let row_bytes = image.descriptor.width as usize * 4;
        let total_bytes = row_bytes * image.descriptor.height as usize;
        let cache = self.cache.as_mut().ok_or_else(|| {
            Error::new(
                domain::PLATFORM,
                ErrorCode::NotReady,
                "Metal cache uninitialized",
            )
        })?;
        let buf = cache.buffer(slot, total_bytes)?;
        // SAFETY: buf.contents 指向至少 total_bytes 个已分配 shared 字节。
        let dst =
            unsafe { core::slice::from_raw_parts_mut(buf.contents.cast::<u8>(), total_bytes) };

        if image.row_stride == row_bytes {
            dst.copy_from_slice(&image.data[..total_bytes]);
        } else {
            for y in 0..image.descriptor.height as usize {
                let row = image.row(y);
                let start = y * row_bytes;
                dst[start..start + row_bytes].copy_from_slice(&row[..row_bytes]);
            }
        }
        Ok(buf)
    }

    fn run(
        &mut self,
        upper: &ImageSpan<'_>,
        lower: &ImageSpan<'_>,
        bounds: Option<&WarpedMaskBoundaries>,
        gains: Option<&ExposureGainField>,
        threshold: f32,
        band_step: i32,
    ) -> Result<FlowSeamComposition> {
        for image in [upper, lower] {
            image.validate()?;
            if image.descriptor.sample != SampleType::Unorm8
                || image.descriptor.bits_per_sample != 8
                || !image.descriptor.has_alpha
                || (image.descriptor.channels != ChannelOrder::Rgba
                    && image.descriptor.channels != ChannelOrder::Bgra)
            {
                return Err(Error::new(
                    domain::PLATFORM,
                    ErrorCode::Unsupported,
                    "Metal traditional multiband requires RGBA8/BGRA8",
                ));
            }
        }

        let w = upper.descriptor.width;
        let h = upper.descriptor.height;
        if w != lower.descriptor.width
            || h != lower.descriptor.height
            || upper.descriptor.channels != lower.descriptor.channels
            || band_step <= 0
            || w > 16384
            || h > 16384
            || !threshold.is_finite()
            || !(0.0..=1.0).contains(&threshold)
            || bounds.is_some_and(|b| {
                b.first_image_last_valid_row.len() != w as usize
                    || b.second_image_first_valid_row.len() != w as usize
            })
        {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "Invalid Metal traditional multiband geometry",
            ));
        }

        let _pool = AutoreleasePool::new();
        let buf_a = self.upload("upper", upper)?;
        let buf_b = self.upload("lower", lower)?;

        let cache = self.cache.as_mut().ok_or_else(|| {
            Error::new(
                domain::PLATFORM,
                ErrorCode::NotReady,
                "Metal cache uninitialized",
            )
        })?;

        let pixels = w as usize * h as usize;
        let last_buf = cache.buffer("last", w as usize * 4)?;
        let first_buf = cache.buffer("first", w as usize * 4)?;
        let result_buf = cache.buffer("out", pixels * 4)?;
        let norm_buf = cache.buffer("normalization", 256 * 4)?;

        if let Some(b) = bounds {
            // SAFETY: last_buf 拥有 w 个 i32 容量。
            let last_slice = unsafe {
                core::slice::from_raw_parts_mut(last_buf.contents.cast::<i32>(), w as usize)
            };
            last_slice.copy_from_slice(&b.first_image_last_valid_row);
            // SAFETY: first_buf 拥有 w 个 i32 容量。
            let first_slice = unsafe {
                core::slice::from_raw_parts_mut(first_buf.contents.cast::<i32>(), w as usize)
            };
            first_slice.copy_from_slice(&b.second_image_first_valid_row);
        }

        let mut p = Params {
            w,
            h,
            step: band_step,
            red: if upper.descriptor.channels == ChannelOrder::Bgra {
                2
            } else {
                0
            },
            eye: 0,
            device_type: 0,
            threshold,
            valid_difference: 0.22,
            masked_difference: 0.18,
            grid_w: 0,
            grid_h: 0,
            scale_w: 1.0,
            scale_h: 1.0,
        };

        let mut gain_buf_opt = None;
        let mut alpha_buf_opt = None;
        if let Some(g) = gains {
            let gain_buf = cache.buffer("gains", w as usize * 16 * 2)?;
            let alpha_buf = cache.buffer("alphas", h as usize * 4 * 2)?;
            // SAFETY: gain_buf 容纳 2 * w 个 ExposureGain (16 字节)。
            let g_slice = unsafe {
                core::slice::from_raw_parts_mut(gain_buf.contents.cast::<f32>(), w as usize * 8)
            };
            for x in 0..w as usize {
                let u = &g.upper[x];
                g_slice[x * 4] = u.y_gain;
                g_slice[x * 4 + 1] = u.cr_gain;
                g_slice[x * 4 + 2] = u.cb_gain;
                g_slice[x * 4 + 3] = u.mean_gray;

                let l = &g.lower[x];
                let base = w as usize * 4 + x * 4;
                g_slice[base] = l.y_gain;
                g_slice[base + 1] = l.cr_gain;
                g_slice[base + 2] = l.cb_gain;
                g_slice[base + 3] = l.mean_gray;
            }

            // SAFETY: alpha_buf 容纳 2 * h 个 float。
            let a_slice = unsafe {
                core::slice::from_raw_parts_mut(alpha_buf.contents.cast::<f32>(), h as usize * 2)
            };
            for y in 0..h as usize {
                a_slice[y] = if g.upper_vertical_alpha.is_empty() {
                    1.0
                } else {
                    g.upper_vertical_alpha[y]
                };
                a_slice[h as usize + y] = if g.lower_vertical_alpha.is_empty() {
                    1.0
                } else {
                    g.lower_vertical_alpha[y]
                };
            }

            p.device_type = g.device_type;
            gain_buf_opt = Some(gain_buf);
            alpha_buf_opt = Some(alpha_buf);
        }

        let context = &self.context;
        run_command(context, "PISFlowAB multiband", |cmd| {
            if let (Some(gb), Some(ab)) = (gain_buf_opt, alpha_buf_opt) {
                let ca = [buf_a.buffer, gb.buffer, ab.buffer, norm_buf.buffer];
                let cb = [buf_b.buffer, gb.buffer, ab.buffer, norm_buf.buffer];

                dispatch_compute_named(context, cmd, "pisCompensate", &p, &ca, None)?;
                p.eye = 1;
                dispatch_compute_named(context, cmd, "pisCompensate", &p, &cb, None)?;
                p.eye = 0;
            }

            if bounds.is_none() {
                let scan = [
                    buf_a.buffer,
                    buf_b.buffer,
                    last_buf.buffer,
                    first_buf.buffer,
                    norm_buf.buffer,
                ];
                dispatch_compute_named(context, cmd, "pisBounds", &p, &scan, Some(1))?;
            }

            let blend_buffers = [
                buf_a.buffer,
                buf_b.buffer,
                last_buf.buffer,
                first_buf.buffer,
                result_buf.buffer,
                norm_buf.buffer,
            ];
            dispatch_compute_named(context, cmd, "pisBlend", &p, &blend_buffers, None)?;
            Ok(())
        })?;

        let mut output = ImageBuffer::allocate(upper.descriptor)?;
        // SAFETY: result_buf 拥有 pixels * 4 字节，output.pixels 也拥有同样大小。
        let res_slice =
            unsafe { core::slice::from_raw_parts(result_buf.contents.cast::<u8>(), pixels * 4) };
        output.pixels.copy_from_slice(res_slice);

        let mut boundaries = WarpedMaskBoundaries::default();
        // SAFETY: last_buf 包含 w 个 i32。
        let last_slice =
            unsafe { core::slice::from_raw_parts(last_buf.contents.cast::<i32>(), w as usize) };
        // SAFETY: first_buf 包含 w 个 i32。
        let first_slice =
            unsafe { core::slice::from_raw_parts(first_buf.contents.cast::<i32>(), w as usize) };
        boundaries.first_image_last_valid_row = last_slice.to_vec();
        boundaries.second_image_first_valid_row = first_slice.to_vec();

        Ok(FlowSeamComposition {
            seam: output,
            boundaries,
        })
    }
}

impl FlowSeamBlending for MetalBlend {
    fn low_image_preparer(&mut self) -> Option<&mut dyn AbLowImagePreparing> {
        Some(self)
    }

    fn warp(
        &mut self,
        upper: &ImageSpan<'_>,
        lower: &ImageSpan<'_>,
        flow: &BidirectionalFlow,
    ) -> Result<FlowWarpedPair> {
        let grid = flow.alignment_grid.span();
        if !supported(upper)
            || !supported(lower)
            || grid.validate().is_err()
            || upper.descriptor.width != lower.descriptor.width
            || upper.descriptor.height != lower.descriptor.height
            || upper.descriptor.channels != lower.descriptor.channels
            || grid.width != flow.computation_width
            || grid.height != flow.computation_height
            || grid.width > 16384
            || grid.height > 16384
            || !flow.flow_scale_w.is_finite()
            || !flow.flow_scale_h.is_finite()
            || flow.flow_scale_w <= 0.0
            || flow.flow_scale_h <= 0.0
        {
            return warp_flow_aligned_pair_with_flow(upper, lower, flow);
        }

        let safe_mag = f32::MAX / 16.0 / (1.0_f32).max(flow.flow_scale_w.max(flow.flow_scale_h));
        let row_elems = grid.width * 2;
        for y in 0..grid.height {
            let row = &grid.row(y)[..row_elems];
            for &val in row {
                if !val.is_finite() || val.abs() > safe_mag {
                    return warp_flow_aligned_pair_with_flow(upper, lower, flow);
                }
            }
        }

        let _pool = AutoreleasePool::new();
        let w = upper.descriptor.width;
        let h = upper.descriptor.height;
        let bytes = w as usize * h as usize * 4;

        let a = self.upload("upper", upper)?;
        let b = self.upload("lower", lower)?;

        let cache = self.cache.as_mut().ok_or_else(|| {
            Error::new(
                domain::PLATFORM,
                ErrorCode::NotReady,
                "Metal cache uninitialized",
            )
        })?;

        let gb = cache.buffer("warp-grid", grid.width * grid.height * 2 * 4)?;
        let axes = cache.buffer("warp-axes", (w as usize + h as usize) * 4)?;
        let oa = cache.buffer("warp-upper", bytes)?;
        let ob = cache.buffer("warp-lower", bytes)?;

        // SAFETY: gb 缓冲足够大，按照行拷贝网格点。
        let gb_slice = unsafe {
            core::slice::from_raw_parts_mut(gb.contents.cast::<f32>(), grid.width * grid.height * 2)
        };
        for y in 0..grid.height {
            let row = &grid.row(y)[..row_elems];
            let start = y * row_elems;
            gb_slice[start..start + row_elems].copy_from_slice(row);
        }

        // SAFETY: axes 缓冲容量为 (w + h) * 4 字节。
        let axes_slice = unsafe {
            core::slice::from_raw_parts_mut(axes.contents.cast::<f32>(), w as usize + h as usize)
        };
        for (x, axis) in axes_slice[..w as usize].iter_mut().enumerate() {
            *axis = (x as f32 + 0.5) / w as f32;
        }
        for (y, axis) in axes_slice[w as usize..].iter_mut().enumerate() {
            *axis = (y as f32 + 0.5) / h as f32;
        }

        let p = Params {
            w,
            h,
            step: 2,
            grid_w: grid.width as u32,
            grid_h: grid.height as u32,
            scale_w: flow.flow_scale_w,
            scale_h: flow.flow_scale_h,
            ..Params::default()
        };

        let context = &self.context;
        run_command(context, "PISFlowAB warp", |cmd| {
            let buffers = [
                a.buffer,
                b.buffer,
                gb.buffer,
                axes.buffer,
                oa.buffer,
                ob.buffer,
            ];
            dispatch_compute_named(context, cmd, "pisWarp", &p, &buffers, None)
        })?;

        let descriptor = ImageDescriptor {
            width: w,
            height: h,
            sample: SampleType::Unorm8,
            channels: upper.descriptor.channels,
            bits_per_sample: 8,
            has_alpha: true,
            valid_region: Rect {
                x: 0,
                y: 0,
                width: w,
                height: h,
            },
            color: upper.descriptor.color,
        };

        let mut out_upper = ImageBuffer::allocate(descriptor)?;
        let mut out_lower = ImageBuffer::allocate(descriptor)?;
        // SAFETY: oa 与 ob 包含完整的 warp 后图像字节。
        let oa_slice = unsafe { core::slice::from_raw_parts(oa.contents.cast::<u8>(), bytes) };
        out_upper.pixels.copy_from_slice(oa_slice);
        // SAFETY: 同上。
        let ob_slice = unsafe { core::slice::from_raw_parts(ob.contents.cast::<u8>(), bytes) };
        out_lower.pixels.copy_from_slice(ob_slice);

        Ok(FlowWarpedPair {
            upper: out_upper,
            lower: out_lower,
        })
    }

    fn exposure_statistics_computer(&mut self) -> Option<&mut dyn ExposureStatisticsComputing> {
        Some(self)
    }

    fn multiband(
        &mut self,
        upper: &ImageSpan<'_>,
        lower: &ImageSpan<'_>,
        bounds: &WarpedMaskBoundaries,
        band_step: i32,
    ) -> Result<ImageBuffer> {
        let res = self.run(upper, lower, Some(bounds), None, 0.5, band_step)?;
        Ok(res.seam)
    }

    fn compose(
        &mut self,
        upper: &ImageSpan<'_>,
        lower: &ImageSpan<'_>,
        gains: Option<&ExposureGainField>,
        coverage_threshold: f32,
        band_step: i32,
    ) -> Result<FlowSeamComposition> {
        self.run(upper, lower, None, gains, coverage_threshold, band_step)
    }
}

impl AbLowImagePreparing for MetalBlend {
    fn prepare_low(
        &mut self,
        upper: ImageSpan<'_>,
        lower: ImageSpan<'_>,
        width: usize,
        height: usize,
    ) -> Result<AbLowImagePair> {
        if !supported(&upper)
            || !supported(&lower)
            || width == 0
            || height == 0
            || width > 16384
            || height > 16384
            || upper.descriptor.width != lower.descriptor.width
            || upper.descriptor.height != lower.descriptor.height
            || upper.descriptor.channels != lower.descriptor.channels
        {
            return prepare_ab_low_images(upper, lower, width, height);
        }

        let _pool = AutoreleasePool::new();
        let a = self.upload("low-source-upper", &upper)?;
        let b = self.upload("low-source-lower", &lower)?;

        let cache = self.cache.as_mut().ok_or_else(|| {
            Error::new(
                domain::PLATFORM,
                ErrorCode::NotReady,
                "Metal cache uninitialized",
            )
        })?;

        let table = cache.buffer("low-normalization", 4081 * 4)?;
        // SAFETY: table 容纳 4081 个 f32。
        let table_slice =
            unsafe { core::slice::from_raw_parts_mut(table.contents.cast::<f32>(), 4081) };
        for (i, v) in table_slice.iter_mut().enumerate() {
            *v = i as f32 / 4080.0;
        }

        let mut levels = Vec::new();
        let mut sw = upper.descriptor.width as usize;
        let mut sh = upper.descriptor.height as usize;
        if sh / 2 >= height * 4 {
            let mut w = sw;
            let mut h = sh;
            loop {
                w /= 2;
                h /= 2;
                levels.push((w, h));
                if h <= height * 4 {
                    break;
                }
            }
        }
        levels.push((width, height));

        let mut first = a;
        let mut second = b;

        let context = &self.context;
        run_command(context, "PISFlowAB low images", |cmd| {
            for (level, &(w, h)) in levels.iter().enumerate() {
                let gaussian = level + 1 == levels.len();
                let suffix = level.to_string();
                let oa = cache.buffer(&format!("low-upper-{suffix}"), w * h * 4)?;
                let ob = cache.buffer(&format!("low-lower-{suffix}"), w * h * 4)?;
                let mult = if gaussian { 6 } else { 1 };
                let axes = cache.buffer(&format!("low-axes-{suffix}"), (w + h) * mult * 4)?;

                // SAFETY: axes 容纳 (w + h) * mult 个 f32。
                let values = unsafe {
                    core::slice::from_raw_parts_mut(axes.contents.cast::<f32>(), (w + h) * mult)
                };
                for i in 0..w {
                    let texture = (i as f32 + 0.5) / w as f32;
                    if gaussian {
                        for k in -2_isize..=2 {
                            let offset = (k + 2) as usize;
                            values[i * 6 + offset] =
                                (k as f32 / sw as f32 + texture) * sw as f32 - 0.5;
                        }
                        values[i * 6 + 5] = texture * sw as f32 - 0.5;
                    } else {
                        values[i] = texture * sw as f32 - 0.5;
                    }
                }
                let y_base = &mut values[w * mult..];
                for i in 0..h {
                    let texture = (i as f32 + 0.5) / h as f32;
                    if gaussian {
                        for k in -2_isize..=2 {
                            let offset = (k + 2) as usize;
                            y_base[i * 6 + offset] =
                                (k as f32 / sh as f32 + texture) * sh as f32 - 0.5;
                        }
                        y_base[i * 6 + 5] = texture * sh as f32 - 0.5;
                    } else {
                        y_base[i] = texture * sh as f32 - 0.5;
                    }
                }

                let p = Params {
                    w: w as u32,
                    h: h as u32,
                    step: 2,
                    grid_w: sw as u32,
                    grid_h: sh as u32,
                    ..Params::default()
                };

                let first_buffers = [first.buffer, oa.buffer, axes.buffer, table.buffer];
                let second_buffers = [second.buffer, ob.buffer, axes.buffer, table.buffer];
                let kernel = if gaussian {
                    "pisLowGaussian"
                } else {
                    "pisLowResize"
                };

                dispatch_compute_named(context, cmd, kernel, &p, &first_buffers, None)?;
                dispatch_compute_named(context, cmd, kernel, &p, &second_buffers, None)?;

                first = oa;
                second = ob;
                sw = w;
                sh = h;
            }
            Ok(())
        })?;

        let descriptor = ImageDescriptor {
            width: width as u32,
            height: height as u32,
            sample: SampleType::Unorm8,
            channels: upper.descriptor.channels,
            bits_per_sample: 8,
            has_alpha: true,
            valid_region: Rect {
                x: 0,
                y: 0,
                width: width as u32,
                height: height as u32,
            },
            color: upper.descriptor.color,
        };

        let mut out_a = ImageBuffer::allocate(descriptor)?;
        let mut out_b = ImageBuffer::allocate(descriptor)?;
        let total_low = width * height * 4;
        // SAFETY: first 包含 total_low 字节。
        let first_slice =
            unsafe { core::slice::from_raw_parts(first.contents.cast::<u8>(), total_low) };
        out_a.pixels.copy_from_slice(first_slice);
        // SAFETY: second 包含 total_low 字节。
        let second_slice =
            unsafe { core::slice::from_raw_parts(second.contents.cast::<u8>(), total_low) };
        out_b.pixels.copy_from_slice(second_slice);

        Ok((out_a, out_b))
    }
}

impl ExposureStatisticsComputing for MetalBlend {
    fn histogram(
        &mut self,
        upper: ImageSpan<'_>,
        lower: ImageSpan<'_>,
        options: &ExposureHistogramPrepassOptions,
    ) -> Result<ExposureHistogramPrepass> {
        if !supported(&upper)
            || !supported(&lower)
            || upper.descriptor.width != lower.descriptor.width
            || upper.descriptor.height != lower.descriptor.height
            || upper.descriptor.channels != lower.descriptor.channels
            || !options.valid_difference_threshold.is_finite()
            || !options.masked_difference_threshold.is_finite()
        {
            return compute_exposure_histogram_prepass(&upper, &lower, options);
        }

        let _pool = AutoreleasePool::new();
        let w = upper.descriptor.width as usize;
        let h = upper.descriptor.height as usize;
        let a = self.upload("upper", &upper)?;
        let b = self.upload("lower", &lower)?;

        let cache = self.cache.as_mut().ok_or_else(|| {
            Error::new(
                domain::PLATFORM,
                ErrorCode::NotReady,
                "Metal cache uninitialized",
            )
        })?;

        let pixels = w * h;
        let mask = cache.buffer("histogram-mask", pixels)?;
        let columns = cache.buffer(
            "histogram-columns",
            w * core::mem::size_of::<ExposureHistogramColumnStatistics>(),
        )?;
        let norm = cache.buffer("normalization", 256 * 4)?;

        let p = Params {
            w: w as u32,
            h: h as u32,
            step: 2,
            red: if upper.descriptor.channels == ChannelOrder::Bgra {
                2
            } else {
                0
            },
            valid_difference: options.valid_difference_threshold,
            masked_difference: options.masked_difference_threshold,
            ..Params::default()
        };

        let context = &self.context;
        run_command(context, "PISFlowAB histogram", |cmd| {
            let buffers = [a.buffer, b.buffer, mask.buffer, columns.buffer, norm.buffer];
            dispatch_compute_named(context, cmd, "pisHistogram", &p, &buffers, Some(1))
        })?;

        let mut comparison_mask = vec![0_u8; pixels];
        // SAFETY: mask 容纳 pixels 个字节。
        let mask_slice = unsafe { core::slice::from_raw_parts(mask.contents.cast::<u8>(), pixels) };
        comparison_mask.copy_from_slice(mask_slice);

        let col_count = w;
        let mut cols = vec![ExposureHistogramColumnStatistics::default(); col_count];
        // SAFETY: columns 缓冲容纳 w 个 ExposureHistogramColumnStatistics。
        let col_slice = unsafe {
            core::slice::from_raw_parts(
                columns.contents.cast::<ExposureHistogramColumnStatistics>(),
                col_count,
            )
        };
        cols.copy_from_slice(col_slice);

        Ok(ExposureHistogramPrepass {
            width: w,
            height: h,
            mask_row_stride: w,
            comparison_mask,
            columns: cols,
        })
    }

    fn columns(
        &mut self,
        upper: ImageSpan<'_>,
        lower: ImageSpan<'_>,
        mask: &MaskView<'_>,
        options: &ExposureStatisticsOptions,
    ) -> Result<Vec<ExposureColumnStatistics>> {
        let w = upper.descriptor.width as usize;
        let h = upper.descriptor.height as usize;
        let disabled = options.column_to_block.is_empty() && options.histogram_blocks.is_empty();

        if !supported(&upper)
            || !supported(&lower)
            || w != lower.descriptor.width as usize
            || h != lower.descriptor.height as usize
            || upper.descriptor.channels != lower.descriptor.channels
            || mask.validate().is_err()
            || mask.width != w
            || mask.height != h
            || options.upper_valid_height.len() != w
            || options.lower_valid_height.len() != w
            || (!disabled && options.column_to_block.len() != w)
        {
            return compute_exposure_column_statistics(&upper, &lower, mask, options);
        }

        let mut config = vec![ColumnConfig::default(); w];
        for (x, item) in config.iter_mut().enumerate().take(w) {
            let uh = options.upper_valid_height[x];
            let lh = options.lower_valid_height[x];
            if uh < 0 || uh > h as i32 || lh < 0 || lh > h as i32 {
                return compute_exposure_column_statistics(&upper, &lower, mask, options);
            }
            let mut hist_override = false;
            if !disabled {
                let block = options.column_to_block[x];
                if block < 0 || block as usize >= options.histogram_blocks.len() {
                    return compute_exposure_column_statistics(&upper, &lower, mask, options);
                }
                let info = &options.histogram_blocks[block as usize];
                let ratio = ((uh - (h as i32 - lh)) as f32 / h as f32).clamp(0.0, 1.0);
                hist_override = info.peak >= 0.99
                    && info.cosine_similarity >= 0.75
                    && (info.mean_upper - info.mean_lower).abs() < 0.3
                    && ratio > 0.95
                    && info.valid != 4;
            }
            *item = ColumnConfig {
                upper_height: uh,
                lower_height: lh,
                histogram_override: u32::from(hist_override),
            };
        }

        let _pool = AutoreleasePool::new();
        let a = self.upload("upper", &upper)?;
        let b = self.upload("lower", &lower)?;

        let cache = self.cache.as_mut().ok_or_else(|| {
            Error::new(
                domain::PLATFORM,
                ErrorCode::NotReady,
                "Metal cache uninitialized",
            )
        })?;

        let mask_buf = cache.buffer("histogram-mask", w * h)?;
        let config_buf = cache.buffer(
            "statistics-config",
            w * core::mem::size_of::<ColumnConfig>(),
        )?;
        let result_buf = cache.buffer(
            "statistics-columns",
            w * core::mem::size_of::<ExposureColumnStatistics>(),
        )?;
        let norm_buf = cache.buffer("normalization", 256 * 4)?;

        // 拷贝遮罩与配置
        // SAFETY: mask_buf 拥有 w * h 字节。
        let mask_dst =
            unsafe { core::slice::from_raw_parts_mut(mask_buf.contents.cast::<u8>(), w * h) };
        for y in 0..h {
            let row = &mask.data[y * mask.row_stride..y * mask.row_stride + mask.width];
            mask_dst[y * w..y * w + w].copy_from_slice(row);
        }

        // SAFETY: config_buf 容纳 w 个 ColumnConfig。
        let cfg_dst = unsafe {
            core::slice::from_raw_parts_mut(config_buf.contents.cast::<ColumnConfig>(), w)
        };
        cfg_dst.copy_from_slice(&config);

        let p = Params {
            w: w as u32,
            h: h as u32,
            step: 2,
            red: if upper.descriptor.channels == ChannelOrder::Bgra {
                2
            } else {
                0
            },
            ..Params::default()
        };

        let context = &self.context;
        run_command(context, "PISFlowAB color statistics", |cmd| {
            let buffers = [
                a.buffer,
                b.buffer,
                mask_buf.buffer,
                config_buf.buffer,
                result_buf.buffer,
                norm_buf.buffer,
            ];
            dispatch_compute_named(context, cmd, "pisColorStatistics", &p, &buffers, Some(1))
        })?;

        let mut out = vec![ExposureColumnStatistics::default(); w];
        // SAFETY: result_buf 容纳 w 个 ExposureColumnStatistics。
        let res_slice = unsafe {
            core::slice::from_raw_parts(result_buf.contents.cast::<ExposureColumnStatistics>(), w)
        };
        out.copy_from_slice(res_slice);
        Ok(out)
    }
}

/// 创建 Metal 传统接缝多频段融合助手。
///
/// # Errors
///
/// 当 Metal 上下文初始化失败时返回错误。
pub fn make_metal_flow_seam_blending() -> Result<Arc<Mutex<dyn FlowSeamBlending + Send>>> {
    let mut helper = MetalBlend {
        context: MetalContext::new(),
        cache: None,
    };
    helper.initialize()?;
    Ok(Arc::new(Mutex::new(helper)))
}

/// 使用 Metal 共享线性图像面执行同步光流接缝缝合。
///
/// # Errors
///
/// 输入面无效、非 Metal 域、或者缝合求解失败时返回错误。
pub fn stitch_metal_flow_seams(
    upper: &ImageSurface,
    lower: &ImageSurface,
    pool: &MetalResourcePool,
    options: &mut FlowStitchOptions<'_>,
) -> Result<FlowSeamStitchResult> {
    for image in [upper, lower] {
        if !image.valid() || image.domain() != METAL_DOMAIN {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::IncompatibleSurface,
                "Native flow requires valid Metal surfaces",
            ));
        }
        image.ready().wait()?;
    }

    let a = pool.linear_image(upper.lease().descriptor(), upper.descriptor())?;
    let b = pool.linear_image(lower.lease().descriptor(), lower.descriptor())?;
    let row_bytes = upper.descriptor().width as usize * 4;
    let total_bytes = a.row_stride * (upper.descriptor().height as usize - 1) + row_bytes;

    // SAFETY: linear_image 提供共享内存缓冲区首地址，已校验有效且未丢弃。
    let first_slice = unsafe { core::slice::from_raw_parts(a.data, total_bytes) };
    let first = ImageSpan {
        data: first_slice,
        row_stride: a.row_stride,
        descriptor: *upper.descriptor(),
    };

    // SAFETY: 同上。
    let second_slice = unsafe { core::slice::from_raw_parts(b.data, total_bytes) };
    let second = ImageSpan {
        data: second_slice,
        row_stride: b.row_stride,
        descriptor: *lower.descriptor(),
    };

    stitch_flow_seams(&first, &second, options, None)
}
