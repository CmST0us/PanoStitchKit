// SPDX-License-Identifier: LicenseRef-Proprietary

//! PISFlowAi seam composition on NVIDIA GLES. The warped pair stays in the
//! texture layout used by the original statistics resampler until blending.
//! The seam finder and both temporal compensation solvers keep their host state.

use crate::ai_compensation::{AiCompensationFrame, AiCompensationSession};
use crate::ai_flow::AiFlowResult;
use crate::gles_compensation_statistics::{GlesStatistics, WarpSource};
use crate::gles_compute::SharedGlesContext;
use pano_contracts::ChannelOrder;
use pano_core::profile::ProfileScope;
use pano_core::{Error, ErrorCode, Result, domain};
use pano_provider_gles::gl_types::{
    GL_BUFFER_UPDATE_BARRIER_BIT, GL_FALSE, GL_MAP_READ_BIT, GL_MAX_SHADER_STORAGE_BLOCK_SIZE,
    GL_RGBA8, GL_SHADER_IMAGE_ACCESS_BARRIER_BIT, GL_SHADER_STORAGE_BARRIER_BIT,
    GL_SHADER_STORAGE_BUFFER, GL_TEXTURE_2D, GL_TEXTURE_FETCH_BARRIER_BIT, GL_TEXTURE0,
    GL_WRITE_ONLY, GlUint,
};
use pano_provider_gles::{
    GlApi, GlPlainData, GlesResourceCache, TextureDescriptor, check_gl_error,
};
use pano_provider_host::seam_blend::{
    SeamBlendProfile, studio1211_compensated_seam_blend, studio1211_seam_blend,
};
use pano_provider_host::{ImageBuffer, ImageSpan, metal_fast_reciprocal};
use std::sync::Arc;

fn error(message: &str) -> Error {
    Error::new(domain::PLATFORM, ErrorCode::IoError, message)
}

pub(crate) struct GlesAiCompose {
    inspect: GlUint,
    cache: GlesResourceCache,
    statistics: GlesStatistics,
    context: SharedGlesContext,
    api: Arc<GlApi>,
    warp: GlUint,
    bounds: GlUint,
    blend: GlUint,
    plain: GlUint,
    plain_weights: Option<GlUint>,
    max_side: usize,
    max_buffer: usize,
}

impl GlesAiCompose {
    pub(crate) fn new(shared: &SharedGlesContext) -> Result<Self> {
        let statistics = GlesStatistics::new(shared.clone())?;
        let mut context = shared.lock().map_err(|_| error("GLES context poisoned"))?;
        let info = context.device_info();
        if cfg!(target_endian = "big")
            || !info.vendor.contains("NVIDIA")
            || info.software_rasterizer
        {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::Unsupported,
                "PISFlowAi NVIDIA GLES unavailable",
            ));
        }
        let max_side = info.max_texture_size.min(16384);
        context.make_current()?;
        let api = context.loaded_api()?;
        // SAFETY: scalar query in the current GLES context.
        let max_buffer =
            unsafe { api.get_integer(GL_MAX_SHADER_STORAGE_BLOCK_SIZE) }.max(0) as usize;
        Ok(Self {
            cache: GlesResourceCache::new(api.clone()),
            statistics,
            inspect: context.compute_program(
                "ai.compose.inspect",
                include_str!("../shaders/gles_ai_inspect.glsl"),
            )?,
            api,
            context: shared.clone(),
            max_side,
            max_buffer,
            warp: context.compute_program(
                "ai.compose.warp",
                include_str!("../shaders/gles_ai_warp.glsl"),
            )?,
            bounds: context.compute_program(
                "ai.compose.bounds",
                include_str!("../shaders/gles_ai_bounds.glsl"),
            )?,
            plain: context.compute_program(
                "ai.compose.plain",
                include_str!("../shaders/gles_ai_plain_blend.glsl"),
            )?,
            plain_weights: None,
            blend: context.compute_program(
                "ai.compose.blend",
                include_str!("../shaders/gles_ai_compensated_blend.glsl"),
            )?,
        })
    }

    pub(crate) fn supports_texture_geometry(&self, d: &pano_contracts::ImageDescriptor) -> bool {
        let (w, h) = (d.width as usize, d.height as usize);
        if w < 8
            || w > self.max_side
            || h == 0
            || h > self.max_side.min(4096)
            || d.color.transfer == pano_contracts::TransferFunction::SRgb
            || (h + 7 * w) * 8 > self.max_buffer
        {
            return false;
        }
        let Ok((gw, gh)) = crate::ai_flow::ai_flow_computation_size(w, h) else {
            return false;
        };
        // The native validity mask kernel implements the two-pass 7-bit Carotene resize.
        gw >= 8
            && gh >= 8
            && !(w == 2 * gw && h == 2 * gh)
            && (w
                + 3 * gw * gh
                + 4 * crate::ai_flow::AI_FLOW_OUTPUT_WIDTH * crate::ai_flow::AI_FLOW_OUTPUT_HEIGHT)
                * 4
                <= self.max_buffer
    }

    // The caller has already validated both source views and constructed this
    // product grid. For unusual layouts or scales the reference path retains
    // its full input validation (including overflow of interpolated motion).
    pub(crate) fn supports(&self, inputs: [&ImageSpan<'_>; 2], flow: &AiFlowResult) -> bool {
        let (w, h) = (flow.source_width, flow.source_height);
        let grid = &flow.alignment_grid;
        w > 0
            && h > 0
            && w <= self.max_side
            && h <= self.max_side
            && w * h * 4 <= self.max_buffer
            && (h + 7 * w) * 8 <= self.max_buffer
            && inputs.iter().all(|im| {
                im.descriptor.width as usize == w
                    && im.descriptor.height as usize == h
                    && im.row_stride == w * 4
            })
            && grid.width > 0
            && grid.height > 0
            && (grid.width, grid.height) == (flow.computation_width, flow.computation_height)
            && grid.row_stride == grid.width * 2
            && grid.values.len() == grid.row_stride * grid.height
            && grid.values.len() * 4 <= self.max_buffer
            && grid.values.iter().all(|v| v.abs() <= 1e8)
            && [flow.flow_scale_w, flow.flow_scale_h]
                .iter()
                .all(|&v| v > 0.0 && v <= 16384.0)
            && flow.flow_thresholds.len() == w
            && flow
                .flow_thresholds
                .iter()
                .all(|&v| v.is_finite() && v >= 0.0)
    }

    fn upload<T: GlPlainData>(&mut self, binding: u32, slot: &str, data: &[T]) -> Result<()> {
        let buffer = self
            .cache
            .buffer(slot, GL_SHADER_STORAGE_BUFFER, size_of_val(data))?;
        self.api.bind_buffer(GL_SHADER_STORAGE_BUFFER, buffer);
        self.api.buffer_sub_data(GL_SHADER_STORAGE_BUFFER, 0, data);
        self.api
            .bind_buffer_base(GL_SHADER_STORAGE_BUFFER, binding, buffer);
        check_gl_error(&self.api, slot)
    }

    fn warp_pair(&mut self, inputs: WarpSource<'_>, flow: &AiFlowResult) -> Result<[GlUint; 2]> {
        let _profile = ProfileScope::new("ordinary.gles.warp");
        let shared = self.context.clone();
        let context = shared.lock().map_err(|_| error("GLES context poisoned"))?;
        context.make_current()?;
        let api = self.api.clone();
        let (w, h) = (flow.source_width, flow.source_height);
        let grid = &flow.alignment_grid;
        let mut axes = Vec::with_capacity(2 * w + h);
        for n in [w, h] {
            axes.extend((0..n).map(|i| (i as f32 + 0.5) / n as f32));
        }
        axes.extend_from_slice(&flow.flow_thresholds);
        self.upload(1, "warp.grid", &grid.values)?;
        self.upload(2, "warp.axes", &axes)?;
        api.use_program(self.warp);
        let loc = |name| api.get_uniform_location(self.warp, name);
        api.uniform_2i(loc("size"), w as i32, h as i32);
        api.uniform_2i(loc("grid_size"), grid.width as i32, grid.height as i32);
        api.uniform_2f(loc("scale"), flow.flow_scale_w, flow.flow_scale_h);
        api.uniform_1i(
            loc("filter_edges"),
            i32::from(flow.filtered_vertical_alpha_edges),
        );
        let eye_uniform = loc("eye");
        api.uniform_1f(loc("zero"), 0.0);
        let mut textures = [0; 2];
        for (eye, (source, target)) in
            [("upper.input", "upper.warp"), ("lower.input", "lower.warp")]
                .iter()
                .enumerate()
        {
            textures[eye] = self
                .cache
                .texture(
                    target,
                    &TextureDescriptor {
                        internal_format: GL_RGBA8,
                        width: w,
                        height: h,
                        linear_filter: true,
                    },
                )?
                .object;
            match inputs {
                WarpSource::Host(pair) => {
                    api.uniform_1i(api.get_uniform_location(self.warp, "native_input"), 0);
                    self.upload(0, source, &pair[eye].data[..w * h * 4])?;
                }
                WarpSource::Textures(desc, pair) => {
                    api.uniform_1i(api.get_uniform_location(self.warp, "native_input"), 1);
                    api.uniform_1i(
                        api.get_uniform_location(self.warp, "bgra"),
                        i32::from(desc.channels == ChannelOrder::Bgra),
                    );
                    api.active_texture(GL_TEXTURE0);
                    api.bind_texture(GL_TEXTURE_2D, pair[eye]);
                    api.uniform_1i(api.get_uniform_location(self.warp, "source_image"), 0);
                }
            }
            api.bind_image_texture(
                0,
                textures[eye],
                0,
                GL_FALSE as u8,
                0,
                GL_WRITE_ONLY,
                GL_RGBA8,
            );
            api.uniform_1i(eye_uniform, eye as i32);
            api.dispatch_compute((w as u32).div_ceil(32), (h as u32).div_ceil(4), 1);
        }
        api.memory_barrier(GL_TEXTURE_FETCH_BARRIER_BIT | GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
        check_gl_error(&api, "PISFlowAi warp")?;
        Ok(textures)
    }

    pub(crate) fn submit_textures(
        &mut self,
        pool: &pano_provider_gles::GlesResourcePool,
        images: &[pano_contracts::ImageSurface],
        output: &pano_contracts::WritableLease,
        params: &crate::ai_compute::AiComposeKernelParameters,
        state: &mut crate::ai_compute::AiComputeState,
    ) -> Result<(pano_contracts::Completion, Option<AiCompensationFrame>)> {
        use crate::ai_flow::{
            AiFlowOptions, AiModelOutput, compose_ai_flow_with_thresholds, threshold_from_bounds,
        };
        let desc = *images[0].descriptor();
        let (w, h) = (desc.width as usize, desc.height as usize);
        let (gw, gh) = (params.motion_width as usize, params.motion_height as usize);
        let (fw, fh) = (
            images[4].descriptor().width as usize,
            images[4].descriptor().height as usize,
        );
        let n = gw * gh;
        let temporal = params.use_temporal != 0;
        let flow_offset = w + if temporal { 3 * n } else { n };
        let count = flow_offset + 4 * fw * fh;
        let mut textures = [0; 6];
        for (i, image) in images.iter().enumerate() {
            image.ready().wait()?;
            textures[i] = pool.texture_for(image.lease().descriptor())?;
        }
        let words = {
            let guard = self
                .context
                .lock()
                .map_err(|_| error("GLES context poisoned"))?;
            guard.make_current()?;
            let api = &self.api;
            api.use_program(self.inspect);
            let loc = |name| api.get_uniform_location(self.inspect, name);
            for (unit, name) in [
                "upper_image",
                "lower_image",
                "motion0",
                "motion1",
                "flow0",
                "flow1",
            ]
            .into_iter()
            .enumerate()
            {
                api.active_texture(GL_TEXTURE0 + unit as u32);
                api.bind_texture(GL_TEXTURE_2D, textures[unit]);
                api.uniform_1i(loc(name), unit as i32);
            }
            api.uniform_2i(loc("grid"), gw as i32, gh as i32);
            api.uniform_2f(
                loc("mask_scale"),
                (w as f64 / gw as f64) as f32,
                (h as f64 / gh as f64) as f32,
            );
            api.uniform_2i(loc("model_size"), fw as i32, fh as i32);
            api.uniform_1i(loc("temporal"), i32::from(temporal));
            let buffer =
                self.cache
                    .buffer("compose.inspection", GL_SHADER_STORAGE_BUFFER, count * 4)?;
            api.bind_buffer_base(GL_SHADER_STORAGE_BUFFER, 0, buffer);
            api.dispatch_compute(w.max(n).max(fw * fh).div_ceil(64) as u32, 1, 1);
            api.memory_barrier(GL_BUFFER_UPDATE_BARRIER_BIT);
            check_gl_error(api, "AI seam inspection")?;
            api.bind_buffer(GL_SHADER_STORAGE_BUFFER, buffer);
            // SAFETY: the inspection SSBO has exactly count words of initialized output.
            let mapped = unsafe {
                api.map_buffer_range(
                    GL_SHADER_STORAGE_BUFFER,
                    0,
                    (count * 4) as _,
                    GL_MAP_READ_BIT,
                )
            };
            if mapped.is_null() {
                return Err(error("AI seam inspection readback failed"));
            }
            // SAFETY: the copy completes before unmapping.
            let words = unsafe { std::slice::from_raw_parts(mapped.cast::<u32>(), count).to_vec() };
            if !api.unmap_buffer(GL_SHADER_STORAGE_BUFFER) {
                return Err(error("AI seam inspection mapping invalidated"));
            }
            words
        };
        let thresholds = words[..w]
            .iter()
            .map(|&v| threshold_from_bounds((v & 65535) as i32, (v >> 16) as i32, h as i32))
            .collect();
        let masks: [Vec<u8>; 2] = std::array::from_fn(|eye| {
            words[w..w + n]
                .iter()
                .map(|v| (v >> (8 * eye)) as u8)
                .collect()
        });
        let mut motion = [ImageBuffer::default(), ImageBuffer::default()];
        if temporal {
            for (eye, image) in motion.iter_mut().enumerate() {
                *image = ImageBuffer::allocate(*images[2 + eye].descriptor())?;
                for (dst, word) in image
                    .pixels
                    .chunks_exact_mut(4)
                    .zip(&words[w + (1 + eye) * n..])
                {
                    dst.copy_from_slice(&word.to_le_bytes());
                }
            }
        }
        let read_flow = |eye: usize| pano_provider_host::FlowBuffer {
            width: fw,
            height: fh,
            row_stride: 2 * fw,
            values: words[flow_offset..]
                .chunks_exact(4)
                .flat_map(|v| [f32::from_bits(v[2 * eye]), f32::from_bits(v[2 * eye + 1])])
                .collect(),
        };
        let model = AiModelOutput {
            first_to_second: read_flow(0),
            second_to_first: read_flow(1),
        };
        let options = AiFlowOptions {
            materialize_diagnostic_flows: false,
            apply_product_filter: params.apply_product_filter != 0,
            apply_wrap_edge_process: params.apply_wrap_edge_process != 0,
            filter_vertical_alpha_edges: params.filter_vertical_alpha_edges != 0,
        };
        let flow = compose_ai_flow_with_thresholds(
            w,
            h,
            &motion[0].span(),
            &motion[1].span(),
            &model,
            thresholds,
            options,
            temporal.then_some(&mut state.temporal),
        )?;
        let seam =
            crate::ai_stitch::seam_from_masks(&flow, &mut state.seam_finder, &masks[0], &masks[1])?;
        let warped = self.warp_pair(
            WarpSource::Textures(desc, [textures[0], textures[1]]),
            &flow,
        )?;
        let destination = pool.texture_for(output.descriptor())?;
        let frame = if params.column_compensation != 0 {
            let frame = self.analyze(desc, warped, &mut state.compensation)?;
            self.blend(desc, warped, &seam, &frame, Some(destination))?;
            Some(frame)
        } else {
            self.blend_plain(desc, warped, &seam, destination)?;
            None
        };
        let ctx = self
            .context
            .lock()
            .map_err(|_| error("GLES context poisoned"))?;
        ctx.make_current()?;
        Ok((
            pano_provider_gles::publish_fence(&self.api, ctx.display())?,
            frame,
        ))
    }

    fn bind_images(&self, program: GlUint, textures: [GlUint; 2]) {
        self.api.use_program(program);
        for (eye, name) in ["upper_image", "lower_image"].iter().enumerate() {
            self.api.active_texture(GL_TEXTURE0 + eye as u32);
            self.api.bind_texture(GL_TEXTURE_2D, textures[eye]);
            self.api
                .uniform_1i(self.api.get_uniform_location(program, name), eye as i32);
        }
    }

    pub(crate) fn compose(
        &mut self,
        inputs: [&ImageSpan<'_>; 2],
        flow: &AiFlowResult,
        seam: &[i32],
        compensation: &mut AiCompensationSession,
    ) -> Result<(ImageBuffer, AiCompensationFrame)> {
        let desc = inputs[0].descriptor;
        let textures = self.warp_pair(WarpSource::Host([*inputs[0], *inputs[1]]), flow)?;
        let frame = self.analyze(desc, textures, compensation)?;
        let output = self.blend(desc, textures, seam, &frame, None)?;
        Ok((output.ok_or_else(|| error("Missing host output"))?, frame))
    }

    fn analyze(
        &mut self,
        desc: pano_contracts::ImageDescriptor,
        textures: [GlUint; 2],
        compensation: &mut AiCompensationSession,
    ) -> Result<AiCompensationFrame> {
        let _profile = ProfileScope::new("ordinary.compensation_analysis");
        compensation.analyze_textures(desc, &mut |window, thresholds| {
            self.statistics.analysis_from_warp(
                WarpSource::Textures(desc, textures),
                window,
                thresholds,
            )
        })
    }

    fn seam_ramps(
        &mut self,
        textures: [GlUint; 2],
        seam: &[i32],
        profile: SeamBlendProfile,
        coverage_threshold: f32,
    ) -> Result<GlUint> {
        let api = self.api.clone();
        let w = seam.len();
        self.bind_images(self.bounds, textures);
        self.upload(0, "bounds.seam", seam)?;
        let ramps = self
            .cache
            .buffer("bounds.ramps", GL_SHADER_STORAGE_BUFFER, w * 8)?;
        api.bind_buffer_base(GL_SHADER_STORAGE_BUFFER, 1, ramps);

        let loc = |name| api.get_uniform_location(self.bounds, name);
        api.uniform_1f(loc("coverage_threshold"), coverage_threshold);
        api.uniform_1f(loc("margin_fraction"), profile.margin_fraction);
        api.uniform_1f(loc("ramp_rows"), profile.ramp_rows);
        api.uniform_1i(loc("seam_offset"), profile.seam_offset);
        api.dispatch_compute((w as u32).div_ceil(64), 1, 1);
        api.memory_barrier(GL_SHADER_STORAGE_BARRIER_BIT);
        Ok(ramps)
    }

    fn blend_plain(
        &mut self,
        desc: pano_contracts::ImageDescriptor,
        textures: [GlUint; 2],
        seam: &[i32],
        destination: GlUint,
    ) -> Result<()> {
        let shared = self.context.clone();
        let context = shared.lock().map_err(|_| error("GLES context poisoned"))?;
        context.make_current()?;
        let api = self.api.clone();
        let profile = studio1211_seam_blend();
        let ramps = self.seam_ramps(textures, seam, profile, 0.5)?;
        self.bind_images(self.plain, textures);
        api.bind_buffer_base(GL_SHADER_STORAGE_BUFFER, 0, ramps);
        let weights = match self.plain_weights {
            Some(buffer) => buffer,
            None => {
                // Match the f32 division in seam_linear_master_weight for every
                // possible ramp, including ratios either side of byte half-ties.
                let mut ratios = vec![0.0];
                // Both floating bounds are truncated independently.
                for width in 1..=profile.ramp_rows.ceil() as usize + 1 {
                    ratios.extend((0..=width).map(|row| row as f32 / width as f32));
                }
                let buffer = self.cache.buffer(
                    "plain.weights",
                    GL_SHADER_STORAGE_BUFFER,
                    size_of_val(ratios.as_slice()),
                )?;
                api.bind_buffer(GL_SHADER_STORAGE_BUFFER, buffer);
                api.buffer_sub_data(GL_SHADER_STORAGE_BUFFER, 0, &ratios);
                self.plain_weights = Some(buffer);
                buffer
            }
        };
        api.bind_buffer_base(GL_SHADER_STORAGE_BUFFER, 1, weights);
        api.uniform_1i(
            api.get_uniform_location(self.plain, "bgra"),
            i32::from(desc.channels == ChannelOrder::Bgra),
        );
        api.bind_image_texture(0, destination, 0, 0, 0, GL_WRITE_ONLY, GL_RGBA8);
        api.dispatch_compute(desc.width.div_ceil(32), desc.height.div_ceil(4), 1);
        api.memory_barrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_TEXTURE_FETCH_BARRIER_BIT);
        check_gl_error(&api, "PISFlowAi plain blend")
    }

    fn blend(
        &mut self,
        desc: pano_contracts::ImageDescriptor,
        textures: [GlUint; 2],
        seam: &[i32],
        frame: &AiCompensationFrame,
        destination: Option<GlUint>,
    ) -> Result<Option<ImageBuffer>> {
        let _profile = ProfileScope::new("ordinary.gles.compensated_blend");
        let shared = self.context.clone();
        let context = shared.lock().map_err(|_| error("GLES context poisoned"))?;
        context.make_current()?;
        let api = self.api.clone();
        let (w, h) = (desc.width as usize, desc.height as usize);
        let ramps = self.seam_ramps(textures, seam, studio1211_compensated_seam_blend(), 0.99)?;
        self.bind_images(self.blend, textures);
        api.bind_buffer_base(GL_SHADER_STORAGE_BUFFER, 0, ramps);
        let mut gains = Vec::with_capacity(2 * (h + 7 * w));
        for eye in 0..2 {
            gains.extend_from_slice(&frame.parameters.vertical_alpha[eye]);
            gains.extend_from_slice(&frame.parameters.horizontal_factors[eye]);
            gains.extend_from_slice(&frame.parameters.edge_gains[eye]);
        }
        self.upload(1, "blend.gains", &gains)?;
        let mut table: Vec<f32> = (0..256).map(|i| i as f32 / 255.0).collect();
        table.push(0.0);
        table.extend((1..=h).map(|n| metal_fast_reciprocal(n as f32)));
        self.upload(2, "blend.table", &table)?;
        let loc = |name| api.get_uniform_location(self.blend, name);
        let effective = if w as f32 * 0.038 < h as f32 {
            (w as f32).mul_add(0.019, h as f32 * 0.5) as i32
        } else {
            h as i32
        };
        api.uniform_1i(loc("bgra"), i32::from(desc.channels == ChannelOrder::Bgra));
        api.uniform_1i(loc("effective"), effective);
        api.uniform_1f(
            loc("inverse_height"),
            metal_fast_reciprocal(effective as f32),
        );
        let bytes = w * h * 4;
        api.uniform_1i(loc("native_output"), i32::from(destination.is_some()));
        let buffer = if let Some(texture) = destination {
            api.bind_image_texture(0, texture, 0, 0, 0, GL_WRITE_ONLY, GL_RGBA8);
            0
        } else {
            let buffer = self
                .cache
                .buffer("blend.output", GL_SHADER_STORAGE_BUFFER, bytes)?;
            api.bind_buffer_base(GL_SHADER_STORAGE_BUFFER, 3, buffer);
            buffer
        };
        api.dispatch_compute((w as u32).div_ceil(32), (h as u32).div_ceil(4), 1);
        api.memory_barrier(
            GL_BUFFER_UPDATE_BARRIER_BIT
                | GL_SHADER_IMAGE_ACCESS_BARRIER_BIT
                | GL_TEXTURE_FETCH_BARRIER_BIT,
        );
        check_gl_error(&api, "PISFlowAi blend")?;
        if destination.is_some() {
            return Ok(None);
        }
        let mut out = ImageBuffer::allocate(desc)?;
        api.bind_buffer(GL_SHADER_STORAGE_BUFFER, buffer);
        // SAFETY: the dispatched buffer holds one packed word per output pixel.
        let ptr = unsafe {
            api.map_buffer_range(
                GL_SHADER_STORAGE_BUFFER,
                0,
                bytes as pano_provider_gles::gl_types::GlSizeiptr,
                GL_MAP_READ_BIT,
            )
        };
        if ptr.is_null() {
            return Err(error("PISFlowAi output map failed"));
        }
        // SAFETY: the mapped source and tight, owned output are disjoint and cover bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(ptr.cast(), out.pixels.as_mut_ptr(), bytes);
        }
        if !api.unmap_buffer(GL_SHADER_STORAGE_BUFFER) {
            return Err(error("PISFlowAi output mapping invalidated"));
        }
        Ok(Some(out))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ai_flow::warp_ai_result_aligned_pair;
    use pano_contracts::{ImageDescriptor, SampleType};
    use pano_provider_gles::{GlesContext, read_back_bgra8};
    use pano_provider_host::FlowBuffer;
    use std::sync::Mutex;

    #[test]
    #[ignore = "requires NVIDIA GLES"]
    fn warp_preserves_reference_halfway_rounding_and_alpha() -> Result<()> {
        let mut context = GlesContext::new();
        context.initialize()?;
        let shared = Arc::new(Mutex::new(context));
        let mut backend = GlesAiCompose::new(&shared)?;
        let desc = ImageDescriptor {
            width: 128,
            height: 128,
            sample: SampleType::Unorm8,
            bits_per_sample: 8,
            channels: ChannelOrder::Bgra,
            has_alpha: true,
            ..Default::default()
        };
        let mut input = ImageBuffer::allocate(desc)?;
        let mut seed = 17u32;
        for byte in &mut input.pixels {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            *byte = (seed >> 24) as u8;
        }
        // For output (64,25), the reference vertical interpolation produces
        // 201.5 here. Contracting it into an FMA gives 201.49998.
        for (x, y, g) in [(63, 24, 201), (64, 24, 203), (63, 25, 210), (64, 25, 200)] {
            input.row_mut(y)[x * 4 + 1] = g;
        }
        let flow = AiFlowResult {
            source_width: 128,
            source_height: 128,
            computation_width: 1,
            computation_height: 1,
            alignment_grid: FlowBuffer {
                width: 1,
                height: 1,
                row_stride: 2,
                values: vec![0.03860294, 2.456688],
            },
            flow_thresholds: vec![128.0; 128],
            filtered_vertical_alpha_edges: true,
            ..Default::default()
        };
        let span = input.span();
        let reference = warp_ai_result_aligned_pair(&span, &span, &flow)?;
        assert_eq!(reference.upper.span().pixel(64, 25)[1], 202);
        let textures = backend.warp_pair(WarpSource::Host([span, span]), &flow)?;
        let context = shared.lock().unwrap();
        context.make_current()?;
        let fbo = backend.cache.framebuffer("test.warp")?;
        for (tex, expected) in textures.into_iter().zip([reference.upper, reference.lower]) {
            let mut actual = ImageBuffer::allocate(desc)?;
            read_back_bgra8(
                &backend.api,
                fbo,
                tex,
                128,
                128,
                true,
                &mut actual.pixels,
                actual.row_stride,
            )?;
            assert!(actual.pixels == expected.pixels, "AI warped image differs");
        }
        Ok(())
    }
}
