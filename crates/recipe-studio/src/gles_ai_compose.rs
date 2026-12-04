// SPDX-License-Identifier: LicenseRef-Proprietary

//! PISFlowAi seam composition on NVIDIA GLES. The warped pair stays in the
//! texture layout used by the original statistics resampler until blending.
//! Dynamic seam costs, backtracking and temporal history stay on the graphics queue.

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
    GlApi, GlPlainData, GlesContext, GlesResourceCache, TextureDescriptor, check_gl_error,
};
use pano_provider_host::seam_blend::{
    SeamBlendProfile, studio_compensated_seam_blend, studio_seam_blend,
};
use pano_provider_host::{ImageBuffer, ImageSpan, metal_fast_reciprocal};
use std::sync::Arc;

fn error(message: &str) -> Error {
    Error::new(domain::PLATFORM, ErrorCode::IoError, message)
}

#[derive(Clone, Copy)]
enum AlignmentData<'a> {
    Host(&'a [f32]),
    Resident(GlUint),
}

struct WarpGrid<'a> {
    data: AlignmentData<'a>,
    size: [usize; 2],
    scale: [f32; 2],
    thresholds: AlignmentData<'a>,
    filter_edges: bool,
}

impl<'a> From<&'a AiFlowResult> for WarpGrid<'a> {
    fn from(flow: &'a AiFlowResult) -> Self {
        Self {
            data: AlignmentData::Host(&flow.alignment_grid.values),
            size: [flow.alignment_grid.width, flow.alignment_grid.height],
            scale: [flow.flow_scale_w, flow.flow_scale_h],
            thresholds: AlignmentData::Host(&flow.flow_thresholds),
            filter_edges: flow.filtered_vertical_alpha_edges,
        }
    }
}

#[derive(Clone, Copy)]
enum SeamPath<'a> {
    Host(&'a [i32]),
    Resident(GlUint),
}

enum BlendGains<'a> {
    Host(&'a AiCompensationFrame),
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    Device(GlUint),
}

pub(crate) struct GlesAiCompose {
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    exposure: Option<crate::gles_exposure::DeviceExposure>,
    seam_solver: GlUint,
    seam_history: Option<usize>,
    axes_size: Option<[usize; 2]>,
    threshold_size: Option<[usize; 2]>,
    align: GlUint,
    // The last successfully published temporal frame. Each submit writes the opposite slot.
    history: Option<([usize; 2], usize)>,
    inspect: GlUint,
    cache: GlesResourceCache,
    statistics: GlesStatistics,
    context: SharedGlesContext,
    api: Arc<GlApi>,
    warp: GlUint,
    bounds: GlUint,
    blend: GlUint,
    blend_table: Option<(usize, GlUint)>,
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
            #[cfg(all(feature = "cuda", target_os = "linux"))]
            exposure: None,
            cache: GlesResourceCache::new(api.clone()),
            statistics,
            history: None,
            seam_history: None,
            axes_size: None,
            threshold_size: None,
            seam_solver: context.compute_program(
                "ai.compose.dynamic_seam",
                include_str!("../shaders/gles_ai_seam.glsl"),
            )?,
            align: context.compute_program(
                "ai.compose.align",
                include_str!("../shaders/gles_ai_align.glsl"),
            )?,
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
            blend_table: None,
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
            || h * (h + 1) * 4 > self.max_buffer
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
            && (w + 5 * gw * gh) * 4 <= self.max_buffer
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

    fn upload<T: GlPlainData>(&mut self, binding: u32, slot: &str, data: &[T]) -> Result<GlUint> {
        let buffer = self
            .cache
            .buffer(slot, GL_SHADER_STORAGE_BUFFER, size_of_val(data))?;
        self.api.bind_buffer(GL_SHADER_STORAGE_BUFFER, buffer);
        self.api.buffer_sub_data(GL_SHADER_STORAGE_BUFFER, 0, data);
        self.api
            .bind_buffer_base(GL_SHADER_STORAGE_BUFFER, binding, buffer);
        check_gl_error(&self.api, slot)?;
        Ok(buffer)
    }

    fn warp_pair(&mut self, inputs: WarpSource<'_>, grid: WarpGrid<'_>) -> Result<[GlUint; 2]> {
        let _profile = ProfileScope::new("ordinary.gles.warp");
        let shared = self.context.clone();
        let context = shared.lock().map_err(|_| error("GLES context poisoned"))?;
        context.make_current()?;
        let api = self.api.clone();
        let desc = inputs.descriptor();
        let (w, h) = (desc.width as usize, desc.height as usize);
        let axes = self
            .cache
            .buffer("warp.axes", GL_SHADER_STORAGE_BUFFER, (w + h) * 4)?;
        if self.axes_size != Some([w, h]) {
            let mut values = Vec::with_capacity(w + h);
            for n in [w, h] {
                values.extend((0..n).map(|i| (i as f32 + 0.5) / n as f32));
            }
            api.bind_buffer(GL_SHADER_STORAGE_BUFFER, axes);
            api.buffer_sub_data(GL_SHADER_STORAGE_BUFFER, 0, &values);
            self.axes_size = Some([w, h]);
        }
        api.bind_buffer_base(GL_SHADER_STORAGE_BUFFER, 2, axes);
        for (binding, name, source) in [
            (1, "warp.grid", grid.data),
            (3, "warp.limits", grid.thresholds),
        ] {
            match source {
                AlignmentData::Host(values) => {
                    self.upload(binding, name, values)?;
                }
                AlignmentData::Resident(buffer) => {
                    api.bind_buffer_base(GL_SHADER_STORAGE_BUFFER, binding, buffer)
                }
            }
        }
        api.use_program(self.warp);
        let loc = |name| api.get_uniform_location(self.warp, name);
        api.uniform_2i(loc("size"), w as i32, h as i32);
        api.uniform_2i(loc("grid_size"), grid.size[0] as i32, grid.size[1] as i32);
        api.uniform_2f(loc("scale"), grid.scale[0], grid.scale[1]);
        api.uniform_1i(loc("filter_edges"), i32::from(grid.filter_edges));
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

    pub(crate) fn reset_history(&mut self) {
        self.history = None;
        self.seam_history = None;
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        if let Some(device) = self.exposure.as_mut() {
            device.reset();
        }
    }

    // Called with the session's EGL context current. Input samplers and the history
    // buffers stay bound to this program until all the alignment passes are enqueued.
    fn dispatch_alignment(
        &mut self,
        textures: &[GlUint; 6],
        size: [usize; 2],
        params: &crate::ai_compute::AiComposeKernelParameters,
    ) -> Result<GlUint> {
        let api = &self.api;
        let [w, h] = size;
        let temporal = params.use_temporal != 0;
        if temporal && self.history.is_some_and(|(old, _)| old != size) {
            return Err(Error::new(
                domain::CONTRACTS,
                ErrorCode::InvalidArgument,
                "AI temporal grid changed without a session reset",
            ));
        }
        if params.apply_wrap_edge_process != 0 && w < crate::ai_flow::AI_FLOW_EDGE_WIDTH {
            return Err(Error::new(
                domain::CONTRACTS,
                ErrorCode::Unsupported,
                "AI wrap requires at least ten columns",
            ));
        }
        let source_slot = self.history.map_or(0, |(_, slot)| slot);
        let grid = self
            .cache
            .buffer("align.grid", GL_SHADER_STORAGE_BUFFER, w * h * 8)?;
        api.use_program(self.align);
        let loc = |name| api.get_uniform_location(self.align, name);
        for (unit, name) in ["motion0", "motion1", "flow0", "flow1"]
            .into_iter()
            .enumerate()
        {
            api.active_texture(GL_TEXTURE0 + unit as u32);
            api.bind_texture(GL_TEXTURE_2D, textures[unit + 2]);
            api.uniform_1i(loc(name), unit as i32);
        }
        api.uniform_2i(loc("grid"), w as i32, h as i32);
        api.uniform_1i(loc("temporal"), i32::from(temporal));
        api.uniform_1i(loc("has_history"), i32::from(self.history.is_some()));
        api.uniform_1f(
            loc("clip_limit"),
            crate::ai_flow::AI_FLOW_FUSION_MAX_CLIP as f32,
        );
        api.uniform_1f(loc("zero"), 0.0);
        if temporal {
            for (slot, name) in ["align.history0", "align.history1"].into_iter().enumerate() {
                let buffer = self
                    .cache
                    .buffer(name, GL_SHADER_STORAGE_BUFFER, w * h * 16)?;
                api.bind_buffer_base(
                    GL_SHADER_STORAGE_BUFFER,
                    u32::from(slot != source_slot),
                    buffer,
                );
            }
        }
        let operation = loc("operation");
        let pass = |op, input, output, width: usize| {
            api.uniform_1i(operation, op);
            api.bind_buffer_base(GL_SHADER_STORAGE_BUFFER, 2, input);
            api.bind_buffer_base(GL_SHADER_STORAGE_BUFFER, 3, output);
            api.dispatch_compute(width.div_ceil(32) as u32, h.div_ceil(4) as u32, 1);
            api.memory_barrier(GL_SHADER_STORAGE_BARRIER_BIT);
        };
        pass(0, 0, grid, w);
        if params.apply_product_filter != 0 {
            let scratch =
                self.cache
                    .buffer("align.horizontal", GL_SHADER_STORAGE_BUFFER, w * h * 8)?;
            pass(1, grid, scratch, w);
            pass(2, scratch, grid, w);
        }
        if params.apply_wrap_edge_process != 0 {
            let strip = self
                .cache
                .buffer("align.edge", GL_SHADER_STORAGE_BUFFER, 20 * h * 8)?;
            pass(3, grid, strip, 20);
            pass(4, strip, grid, 20);
        }
        check_gl_error(api, "AI resident flow alignment")?;
        Ok(grid)
    }

    fn dispatch_seam(
        &mut self,
        textures: &[GlUint; 6],
        inspection: GlUint,
        size: [usize; 2],
        grid: [usize; 2],
    ) -> Result<GlUint> {
        // DynamicSeamFinder uses a 120 by 36 crop. Keep two paths so a failed
        // submission never overwrites the preceding frame's committed history.
        const W: usize = 120;
        const N: usize = W * 36;
        let workspace = self
            .cache
            .buffer("seam.work", GL_SHADER_STORAGE_BUFFER, N * 32 + W * 8)?;
        let history = self
            .cache
            .buffer("seam.history", GL_SHADER_STORAGE_BUFFER, W * 2 * 4)?;
        let path = self
            .cache
            .buffer("seam.path", GL_SHADER_STORAGE_BUFFER, size[0] * 4)?;
        let api = &self.api;
        api.use_program(self.seam_solver);
        let loc = |name| api.get_uniform_location(self.seam_solver, name);
        for (binding, buffer) in [inspection, workspace, history, path]
            .into_iter()
            .enumerate()
        {
            api.bind_buffer_base(GL_SHADER_STORAGE_BUFFER, binding as u32, buffer);
        }
        for (unit, name) in ["forward_flow", "backward_flow"].into_iter().enumerate() {
            api.active_texture(GL_TEXTURE0 + unit as u32);
            api.bind_texture(GL_TEXTURE_2D, textures[unit + 4]);
            api.uniform_1i(loc(name), unit as i32);
        }
        api.uniform_2i(loc("size"), size[0] as i32, size[1] as i32);
        api.uniform_2i(loc("grid"), grid[0] as i32, grid[1] as i32);
        api.uniform_1i(
            loc("read_slot"),
            self.seam_history.unwrap_or_default() as i32,
        );
        api.uniform_1i(loc("has_history"), i32::from(self.seam_history.is_some()));
        api.uniform_1f(loc("zero"), 0.0);
        let operation = loc("operation");
        for (pass, threads) in [N, N, W, N, 64, size[0]].into_iter().enumerate() {
            api.uniform_1i(operation, pass as i32);
            api.dispatch_compute(threads.div_ceil(64) as u32, 1, 1);
            api.memory_barrier(GL_SHADER_STORAGE_BARRIER_BIT);
        }
        check_gl_error(api, "resident dynamic seam")?;
        Ok(path)
    }

    pub(crate) fn submit_textures(
        &mut self,
        pool: &Arc<pano_provider_gles::GlesResourcePool>,
        images: &[pano_contracts::ImageSurface],
        output: &pano_contracts::WritableLease,
        params: &crate::ai_compute::AiComposeKernelParameters,
        state: &mut crate::ai_compute::AiComputeState,
    ) -> Result<(
        pano_contracts::Completion,
        Option<crate::ai_compensation::ResidentCompensationTables>,
    )> {
        let desc = *images[0].descriptor();
        let (w, h) = (desc.width as usize, desc.height as usize);
        let (gw, gh) = (params.motion_width as usize, params.motion_height as usize);
        let n = gw * gh;
        let mut textures = [0; 6];
        for (i, image) in images.iter().enumerate() {
            textures[i] = pool.texture_for(image.lease().descriptor())?;
        }
        let (inspection, grid, seam) = {
            let shared = self.context.clone();
            let guard = GlesContext::lock_after(
                &shared,
                images.iter().map(pano_contracts::ImageSurface::ready),
            )?;
            guard.make_current()?;
            let api = self.api.clone();
            api.use_program(self.inspect);
            let loc = |name| api.get_uniform_location(self.inspect, name);
            for (unit, index, name) in [(0, 0, "upper_image"), (1, 1, "lower_image")] {
                api.active_texture(GL_TEXTURE0 + unit);
                api.bind_texture(GL_TEXTURE_2D, textures[index]);
                api.uniform_1i(loc(name), unit as i32);
            }
            api.uniform_2i(loc("grid"), gw as i32, gh as i32);
            api.uniform_2f(
                loc("mask_scale"),
                (w as f64 / gw as f64) as f32,
                (h as f64 / gh as f64) as f32,
            );
            let buffer =
                self.cache
                    .buffer("compose.inspection", GL_SHADER_STORAGE_BUFFER, (w + n) * 4)?;
            api.bind_buffer_base(GL_SHADER_STORAGE_BUFFER, 0, buffer);
            // Each 32×4 group scans 32 columns and emits up to 128 grid/model samples.
            let groups = w.div_ceil(32).max(n.div_ceil(128));
            // All rounding in the Studio threshold depends only on these two integral rows
            // and the clip geometry. Cache exact coefficients once for the device lookup.
            let bytes = h * (h + 1) * 4;
            let limits =
                self.cache
                    .buffer("compose.thresholds", GL_SHADER_STORAGE_BUFFER, bytes)?;
            if self.threshold_size != Some([w, h]) {
                let mut table = Vec::with_capacity(bytes / 4);
                for upper in 0..h {
                    for lower in 0..=h {
                        table.push(crate::ai_flow::threshold_from_bounds(
                            upper as i32,
                            lower as i32,
                            w,
                            h as i32,
                        ));
                    }
                }
                api.bind_buffer(GL_SHADER_STORAGE_BUFFER, limits);
                api.buffer_sub_data(GL_SHADER_STORAGE_BUFFER, 0, &table);
                self.threshold_size = Some([w, h]);
            }
            api.bind_buffer_base(GL_SHADER_STORAGE_BUFFER, 1, limits);
            api.dispatch_compute(groups as u32, 1, 1);
            api.memory_barrier(GL_SHADER_STORAGE_BARRIER_BIT);
            check_gl_error(&api, "AI seam inspection")?;
            let alignment = self.dispatch_alignment(&textures, [gw, gh], params)?;
            let seam = self.dispatch_seam(&textures, buffer, [w, h], [gw, gh])?;
            (buffer, alignment, SeamPath::Resident(seam))
        };
        let geometry = WarpGrid {
            data: AlignmentData::Resident(grid),
            size: [gw, gh],
            scale: [w as f32 / gw as f32, h as f32 / gh as f32],
            thresholds: AlignmentData::Resident(inspection),
            filter_edges: params.filter_vertical_alpha_edges != 0,
        };
        let warped = self.warp_pair(
            WarpSource::Textures(desc, [textures[0], textures[1]]),
            geometry,
        )?;
        let destination = pool.texture_for(output.descriptor())?;
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        let pending = if params.column_compensation != 0 {
            if self.exposure.as_ref().is_none_or(|e| e.size != [w, h]) {
                self.exposure = Some(crate::gles_exposure::DeviceExposure::new(
                    &self.context,
                    pool,
                    [w, h],
                )?);
            }
            let device = self
                .exposure
                .as_mut()
                .ok_or_else(|| error("Missing resident exposure solver"))?;
            self.statistics.encode_exposure(
                WarpSource::Textures(desc, warped),
                &device.window,
                &device.thresholds,
                device.input(),
            )?;
            let tables = {
                let ctx = self
                    .context
                    .lock()
                    .map_err(|_| error("GLES context poisoned"))?;
                ctx.make_current()?;
                let _scope = ProfileScope::new("compensation.device.submit");
                device.dispatch(state.compensation.device_configuration())?;
                device.tables(pool, &self.api)?
            };
            let gains = BlendGains::Device(device.blend());
            self.blend(desc, warped, seam, gains, Some(destination))?;
            Some(tables)
        } else {
            self.blend_plain(desc, warped, seam, destination)?;
            None
        };
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        let frame = {
            let _ = state;
            if params.column_compensation != 0 {
                return Err(Error::new(
                    domain::PLATFORM,
                    ErrorCode::Unsupported,
                    "Resident NVIDIA exposure requires CUDA/GLES interoperability",
                ));
            }
            self.blend_plain(desc, warped, seam, destination)?;
            None
        };
        let ctx = self
            .context
            .lock()
            .map_err(|_| error("GLES context poisoned"))?;
        ctx.make_current()?;
        let ready = ctx.publish_completion()?;
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        let frame = if let Some(leases) = pending {
            let device = self
                .exposure
                .as_mut()
                .ok_or_else(|| error("Missing resident exposure solver"))?;
            let published = device.publish_tables(leases, &ready)?;
            device.commit();
            state.compensation.commit_device_frame();
            Some(published)
        } else {
            None
        };
        if params.use_temporal != 0 {
            self.history = Some(([gw, gh], 1 - self.history.map_or(0, |(_, slot)| slot)));
        }
        self.seam_history = Some(1 - self.seam_history.unwrap_or_default());
        Ok((ready, frame))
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
        let textures = self.warp_pair(WarpSource::Host([*inputs[0], *inputs[1]]), flow.into())?;
        let frame = {
            let _profile = ProfileScope::new("ordinary.compensation_analysis");
            self.statistics
                .analyze_texture_pair(compensation, desc, textures)?
        };
        let output = self.blend(
            desc,
            textures,
            SeamPath::Host(seam),
            BlendGains::Host(&frame),
            None,
        )?;
        Ok((output.ok_or_else(|| error("Missing host output"))?, frame))
    }

    fn seam_ramps(
        &mut self,
        textures: [GlUint; 2],
        seam: SeamPath<'_>,
        w: usize,
        profile: SeamBlendProfile,
        coverage_threshold: f32,
    ) -> Result<GlUint> {
        let api = self.api.clone();

        self.bind_images(self.bounds, textures);
        match seam {
            SeamPath::Host(rows) => {
                self.upload(0, "bounds.seam", rows)?;
            }
            SeamPath::Resident(buffer) => api.bind_buffer_base(GL_SHADER_STORAGE_BUFFER, 0, buffer),
        }
        let ramps = self
            .cache
            .buffer("bounds.ramps", GL_SHADER_STORAGE_BUFFER, w * 8)?;
        api.bind_buffer_base(GL_SHADER_STORAGE_BUFFER, 1, ramps);

        let loc = |name| api.get_uniform_location(self.bounds, name);
        api.uniform_1f(loc("coverage_threshold"), coverage_threshold);
        api.uniform_1f(loc("margin_fraction"), profile.margin_fraction);
        api.uniform_1f(loc("ramp_rows"), profile.ramp_rows);
        api.uniform_1i(loc("seam_offset"), profile.seam_offset);
        api.dispatch_compute((w as u32).div_ceil(32), 1, 1);
        api.memory_barrier(GL_SHADER_STORAGE_BARRIER_BIT);
        Ok(ramps)
    }

    fn blend_plain(
        &mut self,
        desc: pano_contracts::ImageDescriptor,
        textures: [GlUint; 2],
        seam: SeamPath<'_>,
        destination: GlUint,
    ) -> Result<()> {
        let shared = self.context.clone();
        let context = shared.lock().map_err(|_| error("GLES context poisoned"))?;
        context.make_current()?;
        let api = self.api.clone();
        let profile = studio_seam_blend();
        let ramps = self.seam_ramps(textures, seam, desc.width as usize, profile, 0.5)?;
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
        seam: SeamPath<'_>,
        gains: BlendGains<'_>,
        destination: Option<GlUint>,
    ) -> Result<Option<ImageBuffer>> {
        let _profile = ProfileScope::new("ordinary.gles.compensated_blend");
        let shared = self.context.clone();
        let context = shared.lock().map_err(|_| error("GLES context poisoned"))?;
        context.make_current()?;
        let api = self.api.clone();
        let (w, h) = (desc.width as usize, desc.height as usize);
        let ramps = self.seam_ramps(textures, seam, w, studio_compensated_seam_blend(), 0.99)?;
        self.bind_images(self.blend, textures);
        api.bind_buffer_base(GL_SHADER_STORAGE_BUFFER, 0, ramps);
        match gains {
            BlendGains::Host(frame) => {
                let mut gains = Vec::with_capacity(2 * (h + 7 * w));
                for eye in 0..2 {
                    gains.extend_from_slice(&frame.parameters.vertical_alpha[eye]);
                    gains.extend_from_slice(&frame.parameters.horizontal_factors[eye]);
                    gains.extend_from_slice(&frame.parameters.edge_gains[eye]);
                }
                self.upload(1, "blend.gains", &gains)?;
            }
            #[cfg(all(feature = "cuda", target_os = "linux"))]
            BlendGains::Device(buffer) => api.bind_buffer_base(GL_SHADER_STORAGE_BUFFER, 1, buffer),
        }
        if let Some((_, buffer)) = self.blend_table.filter(|(height, _)| *height == h) {
            api.bind_buffer_base(GL_SHADER_STORAGE_BUFFER, 2, buffer);
        } else {
            self.blend_table = None;
            let mut table: Vec<f32> = (0..256).map(|i| i as f32 / 255.0).collect();
            table.push(0.0);
            table.extend((1..=h).map(|n| metal_fast_reciprocal(n as f32)));
            let buffer = self.upload(2, "blend.table", &table)?;
            self.blend_table = Some((h, buffer));
        }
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
    fn resident_alignment_matches_scalar_history_filter_and_wrap() -> Result<()> {
        use crate::ai_compute::AiComposeKernelParameters;
        use crate::ai_flow::{
            AI_FLOW_FUSION_MAX_CLIP, AiTemporalState, apply_ai_temporal_filter,
            filter_ai_flow_box5x5, fuse_ai_flows, process_ai_flow_wrap_edges,
        };
        use pano_provider_gles::gl_types::{GL_FLOAT, GL_RG, GL_RG32F, GL_RGBA, GL_UNSIGNED_BYTE};

        let mut context = GlesContext::new();
        context.initialize()?;
        let shared = Arc::new(Mutex::new(context));
        let mut backend = GlesAiCompose::new(&shared)?;
        let api = backend.api.clone();
        for w in [13, 64] {
            let h = 48;
            let desc = ImageDescriptor {
                width: w as u32,
                height: h as u32,
                channels: ChannelOrder::Rgba,
                sample: SampleType::Unorm8,
                bits_per_sample: 8,
                has_alpha: true,
                ..Default::default()
            };
            let mut textures = [0; 6];
            for (slot, name) in ["test.motion0", "test.motion1", "test.flow0", "test.flow1"]
                .into_iter()
                .enumerate()
            {
                textures[slot + 2] = backend
                    .cache
                    .texture(
                        name,
                        &TextureDescriptor {
                            internal_format: if slot < 2 { GL_RGBA8 } else { GL_RG32F },
                            width: w,
                            height: h,
                            linear_filter: false,
                        },
                    )?
                    .object;
            }
            let mut temporal = AiTemporalState::new();
            backend.reset_history();
            let mut seed = 42_u32;
            let mut random = || {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                seed
            };
            for frame in 0..9 {
                let mut motions = [ImageBuffer::allocate(desc)?, ImageBuffer::allocate(desc)?];
                let mut flows = [FlowBuffer::zeroed(w, h), FlowBuffer::zeroed(w, h)];
                for eye in 0..2 {
                    for value in &mut motions[eye].pixels {
                        *value = (random() >> 24) as u8;
                    }
                    for (i, value) in flows[eye].values.iter_mut().enumerate() {
                        *value =
                            (random() as i32 as f32) * if i % 2 == 0 { 1.5e-8 } else { 3.0e-10 };
                    }
                    api.bind_texture(GL_TEXTURE_2D, textures[eye + 2]);
                    // SAFETY: both tightly packed arrays cover every texel of their respective textures.
                    unsafe {
                        api.tex_sub_image_2d(
                            GL_TEXTURE_2D,
                            0,
                            0,
                            0,
                            w as i32,
                            h as i32,
                            GL_RGBA,
                            GL_UNSIGNED_BYTE,
                            motions[eye].pixels.as_ptr().cast(),
                        );
                    }
                    api.bind_texture(GL_TEXTURE_2D, textures[eye + 4]);
                    // SAFETY: each texel in flows is a pair of f32 values.
                    unsafe {
                        api.tex_sub_image_2d(
                            GL_TEXTURE_2D,
                            0,
                            0,
                            0,
                            w as i32,
                            h as i32,
                            GL_RG,
                            GL_FLOAT,
                            flows[eye].values.as_ptr().cast(),
                        );
                    }
                }
                let params = AiComposeKernelParameters {
                    use_temporal: u32::from(frame != 3),
                    apply_product_filter: (frame as u32 >> 1) & 1,
                    apply_wrap_edge_process: (frame as u32 >> 2) & 1,
                    ..Default::default()
                };
                let mut expected =
                    fuse_ai_flows(&flows[0].span(), &flows[1].span(), AI_FLOW_FUSION_MAX_CLIP)?;
                if params.use_temporal != 0 {
                    expected = apply_ai_temporal_filter(
                        &motions[0].span(),
                        &motions[1].span(),
                        &expected.span(),
                        &mut temporal,
                    )?;
                }
                if params.apply_product_filter != 0 {
                    expected = filter_ai_flow_box5x5(&expected.span())?;
                }
                if params.apply_wrap_edge_process != 0 {
                    expected = process_ai_flow_wrap_edges(&expected.span())?;
                }
                let buffer = backend.dispatch_alignment(&textures, [w, h], &params)?;
                api.memory_barrier(GL_BUFFER_UPDATE_BARRIER_BIT);
                api.bind_buffer(GL_SHADER_STORAGE_BUFFER, buffer);
                // SAFETY: alignment produced precisely w*h packed pairs of floats.
                let mapping = unsafe {
                    api.map_buffer_range(
                        GL_SHADER_STORAGE_BUFFER,
                        0,
                        (w * h * 8) as _,
                        GL_MAP_READ_BIT,
                    )
                };
                assert!(!mapping.is_null());
                // SAFETY: copy all values while the read-only mapping is live.
                let actual = unsafe {
                    std::slice::from_raw_parts(mapping.cast::<f32>(), w * h * 2).to_vec()
                };
                assert!(api.unmap_buffer(GL_SHADER_STORAGE_BUFFER));
                for (i, (gpu, host)) in actual.iter().zip(&expected.values).enumerate() {
                    assert_eq!(
                        gpu.to_bits(),
                        host.to_bits(),
                        "width {w}, frame {frame}, component {i}: {gpu} vs {host}"
                    );
                }
                if params.use_temporal != 0 {
                    backend.history =
                        Some(([w, h], 1 - backend.history.map_or(0, |(_, slot)| slot)));
                }
                if frame == 7 {
                    backend.reset_history();
                    temporal.reset();
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires NVIDIA GLES"]
    fn resident_seam_matches_reference_across_frames_and_reset() -> Result<()> {
        use crate::ai_stitch::seam_from_masks;
        use crate::dynamic_seam::DynamicSeamFinder;
        use pano_provider_gles::gl_types::{GL_FLOAT, GL_RG, GL_RG32F};

        let mut context = GlesContext::new();
        context.initialize()?;
        let shared = Arc::new(Mutex::new(context));
        let mut backend = GlesAiCompose::new(&shared)?;
        let api = backend.api.clone();
        for gw in [120, 257, 480] {
            let gh = 48;
            let size = [gw * 5 + 2, 241];
            let mut finder = DynamicSeamFinder::default();
            backend.reset_history();
            let mut textures = [0; 6];
            for eye in 0..2 {
                textures[eye + 4] = backend
                    .cache
                    .texture(
                        ["test.seam.forward", "test.seam.backward"][eye],
                        &TextureDescriptor {
                            internal_format: GL_RG32F,
                            width: gw,
                            height: gh,
                            ..Default::default()
                        },
                    )?
                    .object;
            }
            for frame in 0..6 {
                if frame == 4 {
                    finder.reset_temporal_state();
                    backend.reset_history();
                }
                let mut flows = [FlowBuffer::zeroed(gw, gh), FlowBuffer::zeroed(gw, gh)];
                let mut masks = [vec![255u8; gw * gh], vec![255u8; gw * gh]];
                let mut inspected = vec![0u32; size[0] + gw * gh];
                for eye in 0..2 {
                    for i in 0..gw * gh {
                        let (x, y) = (i % gw, i / gw);
                        if frame != 0 {
                            flows[eye].values[i * 2] = ((x + frame + y * 5) % 61) as f32 * 0.75;
                            flows[eye].values[i * 2 + 1] =
                                (((y + x / 15 + frame + eye) % 33) as f32 - 16.0) * 0.85;
                            if (y + eye * 6 + x / 19 + frame) % 43 < 4 {
                                masks[eye][i] = 0;
                            }
                        }
                        inspected[size[0] + i] |= u32::from(masks[eye][i]) << (eye * 8);
                    }
                    api.bind_texture(GL_TEXTURE_2D, textures[eye + 4]);
                    // SAFETY: the buffer contains gw * gh tightly packed RG32F texels.
                    unsafe {
                        api.tex_sub_image_2d(
                            GL_TEXTURE_2D,
                            0,
                            0,
                            0,
                            gw as i32,
                            gh as i32,
                            GL_RG,
                            GL_FLOAT,
                            flows[eye].values.as_ptr().cast(),
                        );
                    }
                }
                let reference = seam_from_masks(
                    size,
                    [gw, gh],
                    [flows[0].span(), flows[1].span()],
                    &mut finder,
                    [&masks[0], &masks[1]],
                )?;
                let inspection = backend.upload(0, "test.seam.inspection", &inspected)?;
                let path = backend.dispatch_seam(&textures, inspection, size, [gw, gh])?;
                api.memory_barrier(GL_BUFFER_UPDATE_BARRIER_BIT);
                api.bind_buffer(GL_SHADER_STORAGE_BUFFER, path);
                // SAFETY: dispatch_seam writes one signed row per output column.
                let ptr = unsafe {
                    api.map_buffer_range(
                        GL_SHADER_STORAGE_BUFFER,
                        0,
                        (size[0] * 4) as _,
                        GL_MAP_READ_BIT,
                    )
                };
                assert!(!ptr.is_null());
                // SAFETY: copy while the read-only GL mapping is live.
                let actual =
                    unsafe { std::slice::from_raw_parts(ptr.cast::<i32>(), size[0]).to_vec() };
                assert!(api.unmap_buffer(GL_SHADER_STORAGE_BUFFER));
                if let Some(x) = actual.iter().zip(&reference).position(|(a, b)| a != b) {
                    panic!(
                        "grid {gw}, frame {frame}, column {x}: GPU {}, reference {}",
                        actual[x], reference[x]
                    );
                }
                backend.seam_history = Some(1 - backend.seam_history.unwrap_or_default());
            }
        }
        Ok(())
    }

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
        let textures = backend.warp_pair(WarpSource::Host([span, span]), (&flow).into())?;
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
