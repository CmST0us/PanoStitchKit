// SPDX-License-Identifier: LicenseRef-Proprietary

//! GLES 上的传统接缝融合（PISFlowAB multiband 加速）。
//!
//! GLES 承担多频段融合。在 NVIDIA 上，两眼的小图预处理与光流对齐 warp 也由计算着色器执行。

use core::ffi::c_void;
use std::sync::{Arc, Mutex};

use pano_contracts::{ChannelOrder, ImageDescriptor, SampleType};
use pano_core::{Error, ErrorCode, Result, domain};
use pano_provider_gles::gl_types::{
    EglDisplay, GL_COLOR_ATTACHMENT0, GL_FALSE, GL_FRAMEBUFFER, GL_FRAMEBUFFER_BARRIER_BIT,
    GL_FRAMEBUFFER_COMPLETE, GL_PACK_ALIGNMENT, GL_RGBA, GL_RGBA8,
    GL_SHADER_IMAGE_ACCESS_BARRIER_BIT, GL_SHADER_STORAGE_BUFFER, GL_TEXTURE_2D, GL_TEXTURE0,
    GL_UNPACK_ALIGNMENT, GL_UNSIGNED_BYTE, GL_WRITE_ONLY, GlBoolean, GlEnum, GlInt, GlSizei,
    GlUint,
};
use pano_provider_gles::gl_types::{
    GL_BUFFER_UPDATE_BARRIER_BIT, GL_MAP_READ_BIT, GL_SHADER_STORAGE_BARRIER_BIT,
};
use pano_provider_gles::{
    CurrentBinding, GlApi, GlesContext, GlesResourceCache, TextureDescriptor, check_gl_error,
};
use pano_provider_host::{ImageBuffer, ImageSpan, WarpedMaskBoundaries};
use pano_recipe_studio1211::ab_sun_glare::{
    AbLowImagePair, AbLowImagePreparing, prepare_ab_low_images,
};
use pano_recipe_studio1211::exposure_field::{ExposureGainField, apply_exposure_compensation};
use pano_recipe_studio1211::flow_stitch::{FlowSeamBlending, FlowSeamComposition};
use pano_recipe_studio1211::optical_flow::{
    BidirectionalFlow, FlowWarpedPair, update_warped_mask_boundaries,
    warp_flow_aligned_pair_with_flow,
};

#[cfg(feature = "cuda")]
mod flow;
#[cfg(feature = "cuda")]
pub mod native;
mod statistics;

enum Grid<'a> {
    Host(&'a [f32]),
    #[cfg(feature = "cuda")]
    Buffer(GlUint),
}

#[derive(Clone, Copy)]
enum Source<'a> {
    Host([ImageSpan<'a>; 2]),
    Buffers(ImageDescriptor, [GlUint; 2]),
}
impl Source<'_> {
    fn descriptor(self) -> ImageDescriptor {
        match self {
            Self::Host(pair) => pair[0].descriptor,
            Self::Buffers(d, _) => d,
        }
    }
}
fn context_error() -> Error {
    Error::new(
        domain::PLATFORM,
        ErrorCode::InternalError,
        "GLES blend context poisoned",
    )
}

const SHADER: &str = include_str!("../shaders/gles_blend.glsl");

struct RestoreBinding<'a> {
    api: &'a GlApi,
    binding: Option<CurrentBinding>,
    context_display: EglDisplay,
}

impl Drop for RestoreBinding<'_> {
    fn drop(&mut self) {
        if let Some(b) = self.binding {
            if !b.display.is_null() {
                self.api
                    .egl_make_current(b.display, b.draw, b.read, b.context);
            } else if !self.context_display.is_null() {
                self.api.egl_make_current(
                    self.context_display,
                    core::ptr::null_mut(),
                    core::ptr::null_mut(),
                    core::ptr::null_mut(),
                );
            }
        }
    }
}

/// GLES 传统接缝多频段融合加速器。
pub struct GlesBlend {
    context: Arc<Mutex<GlesContext>>,
    cache: Option<GlesResourceCache>,
    program: GlUint,
    native_stitch: bool,
    max_storage_bytes: usize,
    api: Arc<GlApi>,
}

// SAFETY: GlesBlend 的内部互斥或独占访问保证在任意单个时刻只有一个线程执行 GL 操作。
unsafe impl Send for GlesBlend {}

impl GlesBlend {
    /// 初始化 GLES 上下文与计算管线。
    ///
    /// # Errors
    ///
    /// 当 GL/EGL 加载失败或着色器程序编译链接失败时返回错误。
    pub fn initialize(&mut self) -> Result<()> {
        let mut context = self.context.lock().map_err(|_| context_error())?;
        let entry = GlApi::load()?;
        let restore = RestoreBinding {
            api: &entry,
            binding: entry.current_binding(),
            context_display: context.display(),
        };
        if restore.binding.is_none() {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::Unsupported,
                "EGL current-context queries unavailable",
            ));
        }

        context.initialize()?;
        context.make_current()?;
        if cfg!(target_endian = "big") || context.device_info().software_rasterizer {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::Unsupported,
                "GLES multiband needs little-endian hardware GLES",
            ));
        }

        let program = context.compute_program("traditional.multiband", SHADER)?;
        self.program = program;

        let api = context.loaded_api()?;
        self.api = Arc::clone(&api);
        let mut cache = GlesResourceCache::new(api);
        self.native_stitch = context.device_info().vendor.contains("NVIDIA")
            && context
                .compute_program(
                    "traditional.warp",
                    include_str!("../shaders/gles_warp.glsl"),
                )
                .is_ok()
            && context
                .compute_program("traditional.low", include_str!("../shaders/gles_low.glsl"))
                .is_ok()
            && context
                .compute_program(
                    "traditional.exposure",
                    include_str!("../shaders/gles_exposure.glsl"),
                )
                .is_ok();
        self.native_stitch = self.native_stitch
            && context
                .compute_program("traditional.statistics", statistics::SHADER)
                .is_ok();
        if self.native_stitch {
            // SAFETY: this scalar query writes one GLint and the GLES context is current.
            self.max_storage_bytes = unsafe {
                self.api
                    .get_integer(pano_provider_gles::gl_types::GL_MAX_SHADER_STORAGE_BLOCK_SIZE)
            }
            .max(0) as usize;
            let normalized: Vec<f32> = (0..=4080)
                .flat_map(|i| {
                    let value = i as f32 / 4080.0;
                    [
                        value,
                        (pano_provider_host::image16::round_to_binary16(value) * 255.0)
                            .round_ties_even(),
                    ]
                })
                .collect();
            cache.upload_buffer("low.normalized", GL_SHADER_STORAGE_BUFFER, &normalized)?;
        }
        self.cache = Some(cache);
        Ok(())
    }
}

impl Drop for GlesBlend {
    fn drop(&mut self) {
        if let Ok(context) = self.context.lock() {
            let api = &self.api;
            let _restore = RestoreBinding {
                api,
                binding: api.current_binding(),
                context_display: context.display(),
            };
            if context.make_current().is_ok() {
                drop(self.cache.take());
            }
        }
    }
}

fn read_packed_image(api: &GlApi, output: GlUint, destination: &mut [u8]) -> Result<()> {
    let bytes = destination.len();
    let target = GL_SHADER_STORAGE_BUFFER;
    api.bind_buffer(target, output);
    // SAFETY: the SSBO covers the full packed image and is mapped for reading.
    let ptr = unsafe {
        api.map_buffer_range(
            target,
            0,
            bytes as pano_provider_gles::gl_types::GlSizeiptr,
            GL_MAP_READ_BIT,
        )
    };
    if ptr.is_null() {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::IoError,
            "PIS readback failed",
        ));
    }
    // SAFETY: both buffers cover bytes, and the GL mapping is live and disjoint.
    unsafe { std::ptr::copy_nonoverlapping(ptr.cast(), destination.as_mut_ptr(), bytes) };
    if !api.unmap_buffer(target) {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::IoError,
            "PIS readback invalidated",
        ));
    }
    Ok(())
}

impl AbLowImagePreparing for GlesBlend {
    fn prepare_low(
        &mut self,
        upper: ImageSpan<'_>,
        lower: ImageSpan<'_>,
        width: usize,
        height: usize,
    ) -> Result<AbLowImagePair> {
        let d = upper.descriptor;
        let sw = d.width as usize;
        let sh = d.height as usize;
        if !(1..=16384).contains(&width)
            || !(1..=4096).contains(&height)
            || sw > 16384
            || sh > 4096
            || sw * sh * 4 > self.max_storage_bytes
            || width * height * 4 > self.max_storage_bytes
            || [&upper, &lower].iter().any(|im| {
                im.validate().is_err()
                    || im.descriptor.sample != SampleType::Unorm8
                    || !matches!(
                        im.descriptor.channels,
                        ChannelOrder::Rgba | ChannelOrder::Bgra
                    )
                    || im.descriptor.channels != d.channels
                    || im.descriptor.width != d.width
                    || im.descriptor.height != d.height
                    || im.row_stride != sw * 4
            })
        {
            return prepare_ab_low_images(upper, lower, width, height);
        }
        self.prepare_buffers(Source::Host([upper, lower]), width, height)
    }
}
impl GlesBlend {
    fn prepare_buffers(
        &mut self,
        inputs: Source<'_>,
        width: usize,
        height: usize,
    ) -> Result<AbLowImagePair> {
        let source = self.prepare_low_buffers(inputs, width, height)?;
        let context = self.context.lock().map_err(|_| context_error())?;
        let api = &self.api;
        let _restore = RestoreBinding {
            api,
            binding: api.current_binding(),
            context_display: context.display(),
        };
        context.make_current()?;
        let d = inputs.descriptor();
        let descriptor = warp_descriptor(width as u32, height as u32, d.channels);
        let mut a = ImageBuffer::allocate(descriptor)?;
        let mut b = ImageBuffer::allocate(descriptor)?;
        read_packed_image(api, source[0], &mut a.pixels)?;
        read_packed_image(api, source[1], &mut b.pixels)?;
        Ok((a, b))
    }
    fn prepare_low_buffers(
        &mut self,
        inputs: Source<'_>,
        width: usize,
        height: usize,
    ) -> Result<[GlUint; 2]> {
        let d = inputs.descriptor();
        let (mut sw, mut sh) = (d.width as usize, d.height as usize);
        let mut levels = Vec::new();
        if sh / 2 >= 4 * height {
            let (mut w, mut h) = (sw, sh);
            loop {
                w /= 2;
                h /= 2;
                if w == 0 {
                    return Err(Error::new(
                        domain::PLATFORM,
                        ErrorCode::InvalidArgument,
                        "Empty low pyramid",
                    ));
                }
                levels.push((w, h, false));
                if h <= 4 * height {
                    break;
                }
            }
        }
        levels.push((width, height, true));
        let mut context = self.context.lock().map_err(|_| context_error())?;
        let api = &self.api;
        let _restore = RestoreBinding {
            api,
            binding: api.current_binding(),
            context_display: context.display(),
        };
        context.make_current()?;
        let program =
            context.compute_program("traditional.low", include_str!("../shaders/gles_low.glsl"))?;
        let cache = self.cache.as_mut().ok_or_else(|| {
            Error::new(
                domain::PLATFORM,
                ErrorCode::NotReady,
                "GLES low cache unavailable",
            )
        })?;
        let target = GL_SHADER_STORAGE_BUFFER;
        let mut source = match inputs {
            Source::Buffers(_, pair) => pair,
            Source::Host(pair) => {
                let mut source = [0; 2];
                for (eye, slot) in ["low.upper", "low.lower"].into_iter().enumerate() {
                    let bytes = sw * sh * 4;
                    cache.upload_buffer(slot, target, &pair[eye].data[..bytes])?;
                    source[eye] = cache.buffer(slot, target, bytes)?;
                }
                source
            }
        };
        api.use_program(program);
        api.bind_buffer_base(target, 3, cache.buffer("low.normalized", target, 4081 * 8)?);
        for (level, (w, h, gaussian)) in levels.into_iter().enumerate() {
            let mut axes = Vec::with_capacity((w + h) * if gaussian { 6 } else { 1 });
            for (src, dst) in [(sw, w), (sh, h)] {
                for i in 0..dst {
                    let t = (i as f32 + 0.5) / dst as f32;
                    if gaussian {
                        for k in -2..=2 {
                            axes.push((k as f32 / src as f32 + t) * src as f32 - 0.5);
                        }
                    }
                    axes.push(t * src as f32 - 0.5);
                }
            }
            cache.upload_buffer("low.axes", target, &axes)?;
            api.bind_buffer_base(target, 2, cache.buffer("low.axes", target, axes.len() * 4)?);
            api.uniform_2i(
                api.get_uniform_location(program, "srcSize"),
                sw as i32,
                sh as i32,
            );
            api.uniform_2i(
                api.get_uniform_location(program, "dstSize"),
                w as i32,
                h as i32,
            );
            api.uniform_1i(
                api.get_uniform_location(program, "gaussian"),
                i32::from(gaussian),
            );
            for (eye, input) in source.iter_mut().enumerate() {
                let output = cache.buffer(&format!("low.{level}.{eye}"), target, w * h * 4)?;
                api.bind_buffer_base(target, 0, *input);
                api.bind_buffer_base(target, 1, output);
                api.dispatch_compute(w.div_ceil(16) as u32, h.div_ceil(8) as u32, 1);
                *input = output;
            }
            api.memory_barrier(GL_SHADER_STORAGE_BARRIER_BIT | GL_BUFFER_UPDATE_BARRIER_BIT);
            check_gl_error(api, "PIS low image preparation")?;
            (sw, sh) = (w, h);
        }
        Ok(source)
    }
}
fn warp_descriptor(
    width: u32,
    height: u32,
    channels: ChannelOrder,
) -> pano_contracts::ImageDescriptor {
    pano_contracts::ImageDescriptor {
        width,
        height,
        sample: SampleType::Unorm8,
        channels,
        has_alpha: true,
        ..Default::default()
    }
}
impl FlowSeamBlending for GlesBlend {
    fn low_image_preparer(&mut self) -> Option<&mut dyn AbLowImagePreparing> {
        self.native_stitch.then_some(self)
    }
    fn warp(
        &mut self,
        upper: &ImageSpan<'_>,
        lower: &ImageSpan<'_>,
        flow: &BidirectionalFlow,
    ) -> Result<FlowWarpedPair> {
        let Some(buffers) = self.warp_buffers(upper, lower, flow)? else {
            return warp_flow_aligned_pair_with_flow(upper, lower, flow);
        };
        let context = self.context.lock().map_err(|_| context_error())?;
        let api = &self.api;
        let _restore = RestoreBinding {
            api,
            binding: api.current_binding(),
            context_display: context.display(),
        };
        context.make_current()?;
        let d = upper.descriptor;
        let desc = warp_descriptor(d.width, d.height, d.channels);
        let mut upper = ImageBuffer::allocate(desc)?;
        let mut lower = ImageBuffer::allocate(desc)?;
        read_packed_image(api, buffers[0], &mut upper.pixels)?;
        read_packed_image(api, buffers[1], &mut lower.pixels)?;
        Ok(FlowWarpedPair { upper, lower })
    }

    fn warp_and_compose_with_exposure(
        &mut self,
        upper: &ImageSpan<'_>,
        lower: &ImageSpan<'_>,
        flow: &BidirectionalFlow,
        exposure: &mut pano_recipe_studio1211::exposure_field::ExposurePipelineOptions<'_>,
        coverage: f32,
        step: i32,
    ) -> Result<FlowSeamComposition> {
        let d = upper.descriptor;
        if coverage.is_finite()
            && (0.0..=1.0).contains(&coverage)
            && (exposure.device_type != 1 || coverage >= 0.99)
            && exposure.statistics_computer.is_none()
            && exposure
                .histogram_prepass
                .valid_difference_threshold
                .is_finite()
            && exposure
                .histogram_prepass
                .masked_difference_threshold
                .is_finite()
            && let Some(buffers) = self.warp_buffers(upper, lower, flow)?
        {
            let (gains, boundaries) = self.resident_statistics(d, buffers, coverage, exposure)?;
            let seam = self
                .multiband_inputs(
                    Source::Buffers(d, buffers),
                    &boundaries,
                    step,
                    Some(&gains),
                    None,
                )?
                .ok_or_else(context_error)?;
            return Ok(FlowSeamComposition { seam, boundaries });
        }
        let pair = self.warp(upper, lower, flow)?;
        self.compose_with_exposure(
            &pair.upper.span(),
            &pair.lower.span(),
            exposure,
            coverage,
            step,
        )
    }

    fn multiband(
        &mut self,
        a: &ImageSpan<'_>,
        b: &ImageSpan<'_>,
        bounds: &WarpedMaskBoundaries,
        step: i32,
    ) -> Result<ImageBuffer> {
        self.multiband_with_exposure(a, b, bounds, step, None)
    }

    fn compose(
        &mut self,
        a: &ImageSpan<'_>,
        b: &ImageSpan<'_>,
        gains: Option<&ExposureGainField>,
        coverage_threshold: f32,
        band_step: i32,
    ) -> Result<FlowSeamComposition> {
        if self.native_stitch
            && let Some(gains) = gains
            && (gains.device_type != 1 || coverage_threshold >= 0.99)
        {
            // Correction preserves alpha, except for device 1 samples already
            // below the 0.99 coverage threshold. Both yield identical bounds.
            let bounds = update_warped_mask_boundaries(a, b, coverage_threshold)?;
            let seam = self.multiband_with_exposure(a, b, &bounds, band_step, Some(gains))?;
            return Ok(FlowSeamComposition {
                seam,
                boundaries: bounds,
            });
        }
        let mut corrected = None;
        if let Some(g) = gains {
            corrected = Some(apply_exposure_compensation(a, b, g)?);
        }
        let cur_a = match &corrected {
            Some(res) => res.upper.span(),
            None => *a,
        };
        let cur_b = match &corrected {
            Some(res) => res.lower.span(),
            None => *b,
        };

        let bounds = update_warped_mask_boundaries(&cur_a, &cur_b, coverage_threshold)?;
        let image = self.multiband(&cur_a, &cur_b, &bounds, band_step)?;

        Ok(FlowSeamComposition {
            seam: image,
            boundaries: bounds,
        })
    }
}

impl GlesBlend {
    fn warp_buffers(
        &mut self,
        upper: &ImageSpan<'_>,
        lower: &ImageSpan<'_>,
        flow: &BidirectionalFlow,
    ) -> Result<Option<[GlUint; 2]>> {
        let grid = flow.alignment_grid.span();
        let d = upper.descriptor;

        let supported = |image: &ImageSpan<'_>| {
            image.validate().is_ok()
                && image.descriptor.sample == SampleType::Unorm8
                && matches!(
                    image.descriptor.channels,
                    ChannelOrder::Rgba | ChannelOrder::Bgra
                )
                && image.row_stride == d.width as usize * 4
        };
        let safe_max = f32::MAX / 16.0 / flow.flow_scale_w.max(flow.flow_scale_h).max(1.0);
        if !self.native_stitch
            || !supported(upper)
            || !supported(lower)
            || lower.descriptor.width != d.width
            || lower.descriptor.height != d.height
            || lower.descriptor.channels != d.channels
            || d.width > 16384
            || d.height > 4096
            || d.width as usize * d.height as usize * 4 > self.max_storage_bytes
            || grid.validate().is_err()
            || (grid.width, grid.height) != (flow.computation_width, flow.computation_height)
            || grid.width > 16384
            || grid.height > 16384
            || grid.width * grid.height * 8 > self.max_storage_bytes
            || grid.row_stride != grid.width * 2
            || ![flow.flow_scale_w, flow.flow_scale_h]
                .iter()
                .all(|v| v.is_finite() && *v > 0.0)
            || !grid.values[..grid.width * grid.height * 2]
                .iter()
                .all(|v| v.is_finite() && v.abs() <= safe_max)
        {
            return Ok(None);
        }
        self.warp_sources(
            Source::Host([*upper, *lower]),
            [grid.width, grid.height],
            [flow.flow_scale_h, flow.flow_scale_w],
            Grid::Host(&grid.values[..grid.width * grid.height * 2]),
        )
        .map(Some)
    }

    fn warp_sources(
        &mut self,
        inputs: Source<'_>,
        size: [usize; 2],
        scales: [f32; 2],
        grid: Grid<'_>,
    ) -> Result<[GlUint; 2]> {
        let d = inputs.descriptor();
        let mut context = self.context.lock().map_err(|_| context_error())?;
        let api = &self.api;
        let _restore = RestoreBinding {
            api,
            binding: api.current_binding(),
            context_display: context.display(),
        };
        context.make_current()?;
        let program = context.compute_program(
            "traditional.warp",
            include_str!("../shaders/gles_warp.glsl"),
        )?;
        let cache = self.cache.as_mut().ok_or_else(|| {
            Error::new(
                domain::PLATFORM,
                ErrorCode::NotReady,
                "GLES warp cache unavailable",
            )
        })?;
        let bytes = d.width as usize * 4 * d.height as usize;
        let target = GL_SHADER_STORAGE_BUFFER;
        let axes: Vec<f32> = [d.width, d.height]
            .into_iter()
            .flat_map(|n| (0..n).map(move |i| (i as f32 + 0.5) / n as f32))
            .collect();
        cache.upload_buffer("warp.axes", target, &axes)?;
        let grid_buffer = match grid {
            Grid::Host(values) => {
                cache.upload_buffer("warp.grid", target, values)?;
                cache.buffer("warp.grid", target, size_of_val(values))?
            }
            #[cfg(feature = "cuda")]
            Grid::Buffer(id) => id,
        };
        api.use_program(program);
        api.uniform_2i(
            api.get_uniform_location(program, "size"),
            d.width as i32,
            d.height as i32,
        );
        api.uniform_2i(
            api.get_uniform_location(program, "gridSize"),
            size[0] as i32,
            size[1] as i32,
        );
        api.bind_buffer_base(target, 1, grid_buffer);
        api.bind_buffer_base(
            target,
            2,
            cache.buffer("warp.axes", target, axes.len() * 4)?,
        );
        let mut result = [0; 2];
        for (eye, scale) in [(0, scales[0]), (1, scales[1])] {
            let (source_slot, output_slot) = if eye == 0 {
                ("warp.source.upper", "warp.upper")
            } else {
                ("warp.source.lower", "warp.lower")
            };
            let input = match inputs {
                Source::Host(pair) => {
                    cache.upload_buffer(source_slot, target, &pair[eye as usize].data[..bytes])?;
                    cache.buffer(source_slot, target, bytes)?
                }
                Source::Buffers(_, pair) => pair[eye as usize],
            };
            let output = cache.buffer(output_slot, target, bytes)?;
            api.bind_buffer_base(target, 0, input);
            api.bind_buffer_base(target, 3, output);
            api.uniform_1f(api.get_uniform_location(program, "scale"), scale);
            api.uniform_1i(api.get_uniform_location(program, "eye"), eye);
            api.dispatch_compute(d.width.div_ceil(32), d.height.div_ceil(4), 1);

            check_gl_error(api, "PIS warp dispatch")?;
            result[eye as usize] = output;
        }
        api.memory_barrier(
            GL_BUFFER_UPDATE_BARRIER_BIT
                | GL_SHADER_STORAGE_BARRIER_BIT
                | pano_provider_gles::gl_types::GL_PIXEL_BUFFER_BARRIER_BIT,
        );
        Ok(result)
    }

    fn multiband_with_exposure(
        &mut self,
        a: &ImageSpan<'_>,
        b: &ImageSpan<'_>,
        bounds: &WarpedMaskBoundaries,
        step: i32,
        gains: Option<&ExposureGainField>,
    ) -> Result<ImageBuffer> {
        self.multiband_inputs(Source::Host([*a, *b]), bounds, step, gains, None)?
            .ok_or_else(context_error)
    }
    fn multiband_inputs(
        &mut self,
        inputs: Source<'_>,
        bounds: &WarpedMaskBoundaries,
        step: i32,
        gains: Option<&ExposureGainField>,
        destination: Option<GlUint>,
    ) -> Result<Option<ImageBuffer>> {
        let d = inputs.descriptor();
        if let Source::Host([a, b]) = inputs {
            a.validate()?;
            b.validate()?;
            if d.width != b.descriptor.width
                || d.height != b.descriptor.height
                || d.channels != b.descriptor.channels
                || d.sample != b.descriptor.sample
            {
                return Err(Error::new(
                    domain::CONTRACTS,
                    ErrorCode::InvalidArgument,
                    "Incompatible multiband images",
                ));
            }
        }
        if d.width == 0
            || d.sample != SampleType::Unorm8
            || (d.channels != ChannelOrder::Rgba && d.channels != ChannelOrder::Bgra)
            || d.width > 16384
            || d.height > 4096
            || step <= 0
            || bounds.first_image_last_valid_row.len() != d.width as usize
            || bounds.second_image_first_valid_row.len() != d.width as usize
        {
            return Err(Error::new(
                domain::CONTRACTS,
                ErrorCode::InvalidArgument,
                "Invalid GLES multiband inputs",
            ));
        }

        let mut context = self.context.lock().map_err(|_| context_error())?;
        let max_size = context.device_info().max_texture_size;
        if d.width as usize > max_size || d.height as usize > max_size {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::Unsupported,
                "GLES multiband texture limit",
            ));
        }

        let _restore = RestoreBinding {
            api: &self.api,
            binding: self.api.current_binding(),
            context_display: context.display(),
        };
        context.make_current()?;

        let correct = if let Some(gains) = gains {
            gains.validate(d.width as usize, d.height as usize)?;
            Some((
                context.compute_program(
                    "traditional.exposure",
                    include_str!("../shaders/gles_exposure.glsl"),
                )?,
                gains,
            ))
        } else {
            None
        };

        let cache = self.cache.as_mut().ok_or_else(|| {
            Error::new(
                domain::PLATFORM,
                ErrorCode::NotReady,
                "GLES cache uninitialized",
            )
        })?;

        let tex_desc = TextureDescriptor {
            internal_format: GL_RGBA8,
            width: d.width as usize,
            height: d.height as usize,
            linear_filter: false,
        };

        let row_bytes = d.width as usize * 4;
        let mut packed = Vec::new();
        let mut textures = [0_u32; 2];

        for (eye, tex_slot) in textures.iter_mut().enumerate() {
            let slot = if eye == 0 { "upper" } else { "lower" };
            let tex = cache.texture(slot, &tex_desc)?;
            *tex_slot = tex.object;

            self.api.bind_texture(GL_TEXTURE_2D, tex.object);
            self.api.pixel_store_i(GL_UNPACK_ALIGNMENT, 1);
            self.api
                .pixel_store_i(pano_provider_gles::gl_types::GL_UNPACK_ROW_LENGTH, 0);

            let pbo = pano_provider_gles::gl_types::GL_PIXEL_UNPACK_BUFFER;
            let input = match inputs {
                Source::Buffers(_, buffers) => {
                    self.api.bind_buffer(pbo, buffers[eye]);
                    // SAFETY: offset zero in the bound warp buffer covers all RGBA8 pixels.
                    unsafe {
                        self.api.tex_sub_image_2d(
                            GL_TEXTURE_2D,
                            0,
                            0,
                            0,
                            d.width as GlSizei,
                            d.height as GlSizei,
                            GL_RGBA,
                            GL_UNSIGNED_BYTE,
                            core::ptr::null(),
                        );
                    }
                    self.api.bind_buffer(pbo, 0);
                    continue;
                }
                Source::Host(pair) => pair[eye],
            };
            let slice: &[u8] = if input.row_stride == row_bytes {
                &input.data[..row_bytes * d.height as usize]
            } else {
                packed.clear();
                packed.reserve(row_bytes * d.height as usize);
                for y in 0..d.height as usize {
                    let row = input.row(y);
                    packed.extend_from_slice(&row[..row_bytes]);
                }
                &packed
            };

            // SAFETY: slice 长度确认为 width * height * 4 字节，满足 RGBA8 unorm 纹理要求。
            unsafe {
                self.api.tex_sub_image_2d(
                    GL_TEXTURE_2D,
                    0,
                    0,
                    0,
                    d.width as GlSizei,
                    d.height as GlSizei,
                    GL_RGBA,
                    GL_UNSIGNED_BYTE,
                    slice.as_ptr().cast(),
                );
            }
        }

        if let Some((program, gains)) = correct {
            let mut parameters: Vec<f32> = (0..256)
                .map(|i| pano_provider_host::image16::round_to_binary16(i as f32 / 255.0))
                .collect();
            for (eye, (columns, alpha)) in [
                (&gains.upper, &gains.upper_vertical_alpha),
                (&gains.lower, &gains.lower_vertical_alpha),
            ]
            .into_iter()
            .enumerate()
            {
                for gain in columns {
                    parameters.extend([gain.y_gain, gain.cr_gain, gain.cb_gain]);
                }
                for row in 0..d.height as usize {
                    let weight = alpha.get(row).copied().unwrap_or(1.0);
                    parameters.push(if eye == 1 {
                        pano_provider_host::image16::round_to_binary16(weight)
                    } else {
                        weight
                    });
                }
            }
            cache.upload_buffer("exposure.parameters", GL_SHADER_STORAGE_BUFFER, &parameters)?;
            self.api.bind_buffer_base(
                GL_SHADER_STORAGE_BUFFER,
                0,
                cache.buffer(
                    "exposure.parameters",
                    GL_SHADER_STORAGE_BUFFER,
                    parameters.len() * 4,
                )?,
            );
            self.api.use_program(program);
            let loc = |name| self.api.get_uniform_location(program, name);
            self.api
                .uniform_1i(loc("bgra"), i32::from(d.channels == ChannelOrder::Bgra));
            self.api
                .uniform_1i(loc("suppress"), i32::from(gains.device_type == 1));
            self.api.uniform_1f(loc("zero"), 0.0);
            self.api.uniform_1i(loc("source_image"), 0);
            self.api.active_texture(GL_TEXTURE0);
            for (eye, (tex, slot)) in textures
                .iter_mut()
                .zip(["exposure.upper", "exposure.lower"])
                .enumerate()
            {
                let output = cache.texture(slot, &tex_desc)?.object;
                self.api.bind_texture(GL_TEXTURE_2D, *tex);
                self.api.bind_image_texture(
                    0,
                    output,
                    0,
                    GL_FALSE as GlBoolean,
                    0,
                    GL_WRITE_ONLY,
                    GL_RGBA8,
                );
                self.api.uniform_1i(loc("eye"), eye as i32);
                self.api
                    .dispatch_compute(d.width.div_ceil(32), d.height.div_ceil(4), 1);
                *tex = output;
            }
            self.api.memory_barrier(
                GL_SHADER_IMAGE_ACCESS_BARRIER_BIT
                    | pano_provider_gles::gl_types::GL_TEXTURE_FETCH_BARRIER_BIT,
            );
            check_gl_error(&self.api, "PIS exposure correction")?;
        }
        let out_tex = match destination {
            Some(texture) => texture,
            None => cache.texture("out", &tex_desc)?.object,
        };

        let mut columns: Vec<i32> = Vec::with_capacity(d.width as usize * 2);
        for x in 0..d.width as usize {
            columns.push(bounds.first_image_last_valid_row[x]);
            columns.push(bounds.second_image_first_valid_row[x]);
        }
        cache.upload_buffer("bounds", GL_SHADER_STORAGE_BUFFER, &columns)?;
        let column_buffer = cache.buffer("bounds", GL_SHADER_STORAGE_BUFFER, columns.len() * 4)?;

        self.api.use_program(self.program);
        self.api.bind_image_texture(
            0,
            out_tex,
            0,
            GL_FALSE as GlBoolean,
            0,
            GL_WRITE_ONLY,
            GL_RGBA8,
        );

        for (i, &tex) in textures.iter().enumerate() {
            self.api.active_texture(GL_TEXTURE0 + i as GlEnum);
            self.api.bind_texture(GL_TEXTURE_2D, tex);
            let name = if i != 0 { "sourceB" } else { "sourceA" };
            let loc = self.api.get_uniform_location(self.program, name);
            self.api.uniform_1i(loc, i as GlInt);
        }

        self.api
            .bind_buffer_base(GL_SHADER_STORAGE_BUFFER, 3, column_buffer);
        self.api.uniform_1i(
            self.api.get_uniform_location(self.program, "swap_output"),
            i32::from(destination.is_some() && d.channels == ChannelOrder::Bgra),
        );
        let size_loc = self.api.get_uniform_location(self.program, "size");
        self.api.uniform_2ui(size_loc, d.width, d.height);
        let step_loc = self.api.get_uniform_location(self.program, "bandStep");
        self.api.uniform_1i(step_loc, step as GlInt);

        self.api
            .dispatch_compute(d.width.div_ceil(16), d.height.div_ceil(8), 1);
        self.api.memory_barrier(
            GL_SHADER_IMAGE_ACCESS_BARRIER_BIT
                | GL_FRAMEBUFFER_BARRIER_BIT
                | pano_provider_gles::gl_types::GL_TEXTURE_FETCH_BARRIER_BIT,
        );
        check_gl_error(&self.api, "GLES multiband dispatch failed")?;

        if destination.is_some() {
            return Ok(None);
        }
        let mut output = ImageBuffer::allocate(d)?;
        let fb = cache.framebuffer("read")?;
        self.api.bind_framebuffer(GL_FRAMEBUFFER, fb);
        self.api.framebuffer_texture_2d(
            GL_FRAMEBUFFER,
            GL_COLOR_ATTACHMENT0,
            GL_TEXTURE_2D,
            out_tex,
            0,
        );
        if self.api.check_framebuffer_status(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InternalError,
                "GLES multiband framebuffer incomplete",
            ));
        }

        self.api.pixel_store_i(GL_PACK_ALIGNMENT, 1);
        // SAFETY: output 缓冲区已由 ImageBuffer 分配足够容纳 width * height * 4 字节的像素内存。
        unsafe {
            self.api.read_pixels(
                0,
                0,
                d.width as GlSizei,
                d.height as GlSizei,
                GL_RGBA,
                GL_UNSIGNED_BYTE,
                output.pixels.as_mut_ptr().cast::<c_void>(),
            );
        }
        check_gl_error(&self.api, "GLES multiband readback failed")?;

        Ok(Some(output))
    }
}

/// 创建 GLES 传统接缝多频段融合助手。
///
/// # Errors
///
/// 当 GLES 初始化失败或不支持硬件着色器计算时返回错误。
pub fn make_gles_flow_seam_blending() -> Result<Arc<Mutex<dyn FlowSeamBlending + Send>>> {
    Ok(Arc::new(Mutex::new(create_blend()?)))
}

fn create_blend() -> Result<GlesBlend> {
    create_with_context(Arc::new(Mutex::new(GlesContext::new())))
}
fn create_with_context(context: Arc<Mutex<GlesContext>>) -> Result<GlesBlend> {
    let mut helper = GlesBlend {
        context,
        cache: None,
        program: 0,
        native_stitch: false,
        max_storage_bytes: 0,
        api: Arc::new(GlApi::load()?),
    };
    helper.initialize()?;
    Ok(helper)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires NVIDIA GLES"]
    fn exposure_feeds_multiband_with_reference_values() -> Result<()> {
        use pano_recipe_studio1211::exposure_field::ExposureGain;
        let helper = make_gles_flow_seam_blending()?;
        let mut blend = helper.lock().unwrap();
        assert!(blend.low_image_preparer().is_some());
        let (w, h) = (173, 97);
        for (channels, device_type) in [(ChannelOrder::Bgra, 0), (ChannelOrder::Rgba, 1)] {
            let desc = warp_descriptor(w, h, channels);
            let mut a = ImageBuffer::allocate(desc)?;
            let mut b = ImageBuffer::allocate(desc)?;
            let mut seed = 31_u32;
            for im in [&mut a, &mut b] {
                for pixel in im.pixels.chunks_exact_mut(4) {
                    for byte in pixel.iter_mut() {
                        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                        *byte = (seed >> 24) as u8;
                    }
                    if pixel[3] > 80 {
                        pixel[3] = 255;
                    }
                }
            }
            let columns = |scale| {
                (0..w)
                    .map(|x| ExposureGain {
                        y_gain: 0.8 + scale * x as f32,
                        cr_gain: 1.032,
                        cb_gain: 0.931,
                        ..Default::default()
                    })
                    .collect()
            };
            let gains = ExposureGainField {
                upper: columns(0.0013),
                lower: columns(0.0021),
                upper_vertical_alpha: (0..h).map(|y| y as f32 / h as f32).collect(),
                lower_vertical_alpha: (0..h).map(|y| 1.0 - y as f32 / h as f32).collect(),
                device_type,
            };
            let reference = apply_exposure_compensation(&a.span(), &b.span(), &gains)?;
            let expected = blend.compose(
                &reference.upper.span(),
                &reference.lower.span(),
                None,
                0.99,
                2,
            )?;
            let result = blend.compose(&a.span(), &b.span(), Some(&gains), 0.99, 2)?;
            assert_eq!(result.boundaries, expected.boundaries);
            assert!(
                result.seam.pixels == expected.seam.pixels,
                "exposure output differs for {channels:?}"
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires NVIDIA GLES"]
    fn low_image_matches_host_through_each_resize_level() -> Result<()> {
        let helper = make_gles_flow_seam_blending()?;
        let mut blend = helper.lock().unwrap();
        let preparer = blend
            .low_image_preparer()
            .expect("expected NVIDIA low image shader");
        let descriptor = warp_descriptor(483, 289, ChannelOrder::Bgra);
        let mut upper = ImageBuffer::allocate(descriptor)?;
        let mut lower = ImageBuffer::allocate(descriptor)?;
        let mut seed = 17_u32;
        for byte in upper.pixels.iter_mut().chain(&mut lower.pixels) {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            *byte = (seed >> 24) as u8;
        }
        for (w, h) in [(97, 74), (79, 30), (43, 13)] {
            let reference = prepare_ab_low_images(upper.span(), lower.span(), w, h)?;
            let result = preparer.prepare_low(upper.span(), lower.span(), w, h)?;
            assert!(reference == result, "low image mismatch at {w}x{h}");
        }
        Ok(())
    }
}
