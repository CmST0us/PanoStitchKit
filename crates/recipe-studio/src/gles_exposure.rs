// SPDX-License-Identifier: LicenseRef-Proprietary

//! AI overlap exposure on the shared NVIDIA CUDA / GLES device. Two history
//! slots keep the previous published gains available until the frame is committed.

use crate::ai_compensation::{
    AiCompensationThresholds, AiCompensationWindow, ResidentCompensationTables,
};
use crate::compensation_alpha::{CompensationAlphaOptions, create_compensation_alpha_layout};
use crate::compensation_pipeline::initialize_compensation;
use crate::compensation_tables::{CompensationTableSpec, compensation_table_descriptor};
use crate::edge_compensation::initialize_edge_compensation;
use crate::gles_compute::SharedGlesContext;
use pano_contracts::{Completion, ImageDescriptor, ImageSurface, WritableLease};
use pano_core::{Error, ErrorCode, Result, domain};
use pano_provider_gles::gl_types::{
    GL_FLOAT, GL_PIXEL_UNPACK_BUFFER, GL_RG, GL_RG32F, GL_RGBA, GL_RGBA32F,
    GL_SHADER_IMAGE_ACCESS_BARRIER_BIT, GL_SHADER_STORAGE_BARRIER_BIT, GL_SHADER_STORAGE_BUFFER,
    GL_TEXTURE_2D, GL_TEXTURE_FETCH_BARRIER_BIT, GL_WRITE_ONLY, GlUint,
};
use pano_provider_gles::{GlApi, GlesResourceCache, GlesResourcePool, check_gl_error};
use pano_provider_nvidia::{
    CudaContext, CudaFunction, CudaModule, DeviceBuffer, context::RegisteredGlBuffer,
};
use std::ffi::c_void;
use std::sync::Arc;

#[path = "../device/exposure/layout.rs"]
mod layout;
use layout::{DSP, FIXED_WORDS, HIST_WORDS};
const STATS_WORDS: usize = 190 * DSP;

const META_WORDS: usize = 2 * 1024 + 2 * DSP;
const ARENA_BYTES: usize = 8 * 1024 * 1024;
fn invalid(msg: &str) -> Error {
    Error::new(domain::PLATFORM, ErrorCode::InvalidArgument, msg)
}
fn descriptor(w: usize, channels: u32) -> ImageDescriptor {
    compensation_table_descriptor(&CompensationTableSpec {
        width: w as u32,
        channels,
        ..Default::default()
    })
}
fn constant_table(
    pool: &Arc<GlesResourcePool>,
    api: &GlApi,
    desc: ImageDescriptor,
    data: &[f32],
    gl: &pano_provider_gles::GlesContext,
) -> Result<ImageSurface> {
    let lease = pool.acquire_image(&desc)?;
    let texture = pool.texture_for(lease.descriptor())?;
    let rg = desc.channels == pano_contracts::ChannelOrder::Rg;
    if data.len() != desc.width as usize * if rg { 2 } else { 4 } {
        return Err(invalid("Invalid static exposure table width"));
    }
    api.bind_buffer(GL_PIXEL_UNPACK_BUFFER, 0);
    api.bind_texture(GL_TEXTURE_2D, texture);
    // SAFETY: the tightly packed source has exactly one float row in the declared format.
    unsafe {
        api.tex_sub_image_2d(
            GL_TEXTURE_2D,
            0,
            0,
            0,
            desc.width as i32,
            1,
            if rg { GL_RG } else { GL_RGBA },
            GL_FLOAT,
            data.as_ptr().cast(),
        );
    }
    check_gl_error(api, "static exposure table")?;
    Ok(ImageSurface::new(
        desc,
        lease.publish(gl.publish_completion()?)?,
    ))
}

pub(crate) struct DeviceExposure {
    // CUDA registrations must be released before the cache destroys the GL names.
    input: RegisteredGlBuffer,
    output: RegisteredGlBuffer,
    histogram: CudaFunction,
    shapes: CudaFunction,
    update: CudaFunction,
    curves: CudaFunction,
    combine: CudaFunction,
    columns: CudaFunction,
    edge_masked: f32,
    blocks: CudaFunction,
    regions: CudaFunction,
    prepare_gains: CudaFunction,
    postprocess: CudaFunction,
    finish: CudaFunction,
    expand: CudaFunction,
    filter: CudaFunction,
    publish: CudaFunction,
    _module: CudaModule,
    history: [DeviceBuffer; 2],
    fixed: DeviceBuffer,
    meta: DeviceBuffer,
    region_stats: DeviceBuffer,
    expanded: DeviceBuffer,
    filtered: DeviceBuffer,
    _cache: GlesResourceCache,
    pub(crate) size: [usize; 2],
    pub(crate) window: AiCompensationWindow,
    pub(crate) thresholds: AiCompensationThresholds,
    curve_alpha: f32,
    previous: Option<usize>,
    row_alpha: GlUint,
    blend: GlUint,
    table_program: GlUint,
    cap: ImageSurface,
    empty_factor: ImageSurface,
    empty_alpha: ImageSurface,
}

impl DeviceExposure {
    /// The caller owns the current GL context for all allocations and registrations.
    pub(crate) fn new(
        shared: &SharedGlesContext,
        pool: &Arc<GlesResourcePool>,
        size: [usize; 2],
    ) -> Result<Self> {
        let [w, h] = size;
        let roi = crate::ai_compensation::overlap_height(h);
        let cfg = initialize_compensation(w, roi as usize, h)?;
        let edge = initialize_edge_compensation(w, roi as usize)?;
        if cfg.dsp_width != DSP || cfg.dsp_height != edge.options.height {
            return Err(invalid("AI exposure DSP grids differ"));
        }
        let alpha = create_compensation_alpha_layout(&CompensationAlphaOptions {
            height: h,
            extent_scale: cfg.options.extent,
            ..Default::default()
        })?;
        let mut gl = shared
            .lock()
            .map_err(|_| invalid("Poisoned exposure context"))?;
        gl.make_current()?;
        let api = gl.loaded_api()?;
        let table_program = gl.compute_program(
            "ai.exposure.tables",
            include_str!("../shaders/gles_exposure_tables.glsl"),
        )?;
        let mut cache = GlesResourceCache::new(api.clone());
        let input = cache.buffer("exposure.input", GL_SHADER_STORAGE_BUFFER, STATS_WORDS * 4)?;
        let output = cache.buffer("exposure.output", GL_SHADER_STORAGE_BUFFER, 14 * w * 4)?;
        let blend = cache.buffer(
            "exposure.blend",
            GL_SHADER_STORAGE_BUFFER,
            2 * (h + 7 * w) * 4,
        )?;
        let row_alpha = cache.buffer("exposure.alpha", GL_SHADER_STORAGE_BUFFER, 2 * h * 4)?;
        cache.upload_buffer(
            "exposure.alpha",
            GL_SHADER_STORAGE_BUFFER,
            &[alpha.main[0].as_slice(), alpha.main[1].as_slice()].concat(),
        )?;
        let cap_data: Vec<_> = alpha.caps[0]
            .iter()
            .zip(&alpha.caps[1])
            .flat_map(|(&a, &b)| [a, b])
            .collect();
        let cap = constant_table(
            pool,
            &api,
            descriptor(alpha.caps[0].len(), 2),
            &cap_data,
            &gl,
        )?;
        let empty_factor = constant_table(pool, &api, descriptor(1, 4), &[0.; 4], &gl)?;
        let empty_alpha = constant_table(pool, &api, descriptor(1, 2), &[0.; 2], &gl)?;
        let cuda = Arc::new(CudaContext::initialize(0)?);
        let module = CudaModule::load(&cuda, include_bytes!("../device/exposure/solver.fatbin"))?;
        cuda.reserve_stack(32 * 1024)?;
        // SAFETY: this object owns both GL allocations for the lifetime of the registrations.
        let (input, output) = unsafe {
            (
                RegisteredGlBuffer::new(&cuda, input, false)?,
                RegisteredGlBuffer::new(&cuda, output, true)?,
            )
        };
        Ok(Self {
            input,
            output,
            histogram: module.function("reduce_exposure_histograms")?,
            shapes: module.function("exposure_histogram_shapes")?,
            update: module.function("update_exposure_history")?,
            curves: module.function("filter_exposure_curves")?,
            columns: module.function("prepare_exposure_columns")?,
            edge_masked: edge.options.masked_threshold,
            combine: module.function("combine_exposure_curves")?,
            blocks: module.function("solve_exposure")?,
            regions: module.function("reduce_exposure_regions")?,
            prepare_gains: module.function("prepare_exposure_gains")?,
            postprocess: module.function("postprocess_exposure_blocks")?,
            finish: module.function("finish_exposure_blocks")?,
            expand: module.function("expand_exposure")?,
            filter: module.function("filter_exposure")?,
            publish: module.function("publish_exposure")?,
            _module: module,
            history: [
                DeviceBuffer::alloc(&cuda, 2 * ARENA_BYTES)?,
                DeviceBuffer::alloc(&cuda, 2 * ARENA_BYTES)?,
            ],
            fixed: DeviceBuffer::alloc(&cuda, FIXED_WORDS * 4)?,
            meta: DeviceBuffer::alloc(&cuda, META_WORDS * 4)?,
            region_stats: DeviceBuffer::alloc(&cuda, (4096 + 1024) * 4)?,
            expanded: DeviceBuffer::alloc(&cuda, 14 * w * 4)?,
            filtered: DeviceBuffer::alloc(&cuda, 28 * w * 4)?,
            _cache: cache,
            size,
            window: AiCompensationWindow {
                top: (h as u32 - roi) / 2,
                roi_height: roi,
                width: DSP as u32,
                height: cfg.dsp_height as u32,
            },
            thresholds: AiCompensationThresholds {
                masked: cfg.options.masked_threshold,
                valid: cfg.options.valid_threshold,
                edge: edge.image_difference_threshold,
            },
            curve_alpha: cfg.options.curve_alpha,
            previous: None,
            row_alpha,
            blend,
            table_program,
            cap,
            empty_factor,
            empty_alpha,
        })
    }
    pub(crate) fn input(&self) -> GlUint {
        self.input.buffer()
    }
    pub(crate) fn blend(&self) -> GlUint {
        self.blend
    }
    pub(crate) fn reset(&mut self) {
        self.previous = None;
    }
    pub(crate) fn commit(&mut self) {
        self.previous = Some(1 - self.previous.unwrap_or_default());
    }

    pub(crate) fn dispatch(&mut self, config: (bool, i32)) -> Result<()> {
        let w = self.size[0] as u32;
        let h = self.window.height;
        let roi = self.window.roi_height;
        let slot = self.previous.unwrap_or_default();
        let prior = self.history[slot].pointer();
        let work = self.history[1 - slot].pointer();
        let first = u32::from(self.previous.is_none());
        let lsc = u32::from(config.0);
        let preceding = config.1;
        let meta = self.meta.pointer();
        let fixed = self.fixed.pointer();
        let regions = self.region_stats.pointer();
        let expanded = self.expanded.pointer();
        let filtered = self.filtered.pointer();
        let arena = ARENA_BYTES;
        let alpha = self.curve_alpha;
        let edge_masked = self.edge_masked;
        macro_rules! launch {($f:expr,$grid:expr,$block:expr,$($arg:ident),+) => { $f.launch_on(std::ptr::null_mut(),$grid,$block,0,&mut [$(std::ptr::from_ref(&$arg).cast_mut().cast::<c_void>()),+])? };}
        // SAFETY: both GL allocations are exclusively mapped on the default stream;
        // all typed arguments and scratch spans match the checked-in kernel ABI.
        unsafe {
            self.input.with_pointer(|data, bytes| {
                self.output.with_pointer(|output, len| {
                    if bytes < STATS_WORDS * 4 || len < 14 * w as usize * 4 {
                        return Err(invalid("Short CUDA exposure mapping"));
                    }
                    launch!(
                        self.histogram,
                        [(HIST_WORDS as u32).div_ceil(128), 1, 1],
                        [128, 1, 1],
                        data,
                        fixed
                    );
                    launch!(self.shapes, [64, 2, 1], [1, 1, 1], fixed);
                    launch!(self.curves, [8, 1, 1], [1, 1, 1], data, fixed, alpha);
                    launch!(
                        self.combine,
                        [(DSP as u32).div_ceil(128), 1, 1],
                        [128, 1, 1],
                        fixed
                    );
                    launch!(
                        self.columns,
                        [2, 2, 1],
                        [32, 1, 1],
                        data,
                        fixed,
                        h,
                        edge_masked
                    );
                    launch!(
                        self.blocks,
                        [2, 1, 1],
                        [1, 1, 1],
                        fixed,
                        meta,
                        work,
                        prior,
                        arena,
                        w,
                        roi,
                        first,
                        lsc,
                        preceding
                    );
                    launch!(self.regions, [64, 2, 1], [16, 1, 1], data, meta, regions, h);
                    launch!(
                        self.prepare_gains,
                        [2, 1, 1],
                        [1, 1, 1],
                        work,
                        regions,
                        arena
                    );
                    launch!(
                        self.postprocess,
                        [2, 1, 1],
                        [64, 1, 1],
                        work,
                        regions,
                        arena
                    );
                    launch!(
                        self.finish,
                        [2, 1, 1],
                        [1, 1, 1],
                        work,
                        meta,
                        regions,
                        arena
                    );
                    if first == 0 {
                        launch!(self.update, [2, 2, 1], [64, 1, 1], work, prior, arena);
                    }
                    launch!(self.expand, [64, 2, 1], [128, 1, 1], meta, expanded, w);
                    launch!(
                        self.filter,
                        [14, 2, 1],
                        [1, 1, 1],
                        meta,
                        expanded,
                        filtered,
                        w
                    );
                    launch!(
                        self.publish,
                        [w.div_ceil(128), 1, 1],
                        [128, 1, 1],
                        filtered,
                        output,
                        w
                    );
                    Ok(())
                })
            })
        }
    }

    pub(crate) fn tables(
        &self,
        pool: &Arc<GlesResourcePool>,
        api: &GlApi,
    ) -> Result<[WritableLease; 3]> {
        let [w, h] = self.size;
        let leases = [
            pool.acquire_image(&descriptor(w, 4))?,
            pool.acquire_image(&descriptor(w, 4))?,
            pool.acquire_image(&descriptor(w, 2))?,
        ];
        api.use_program(self.table_program);
        for (i, buffer) in [self.output.buffer(), self.row_alpha, self.blend]
            .into_iter()
            .enumerate()
        {
            api.bind_buffer_base(GL_SHADER_STORAGE_BUFFER, i as u32, buffer);
        }
        for (i, lease) in leases.iter().enumerate() {
            let texture = pool.texture_for(lease.descriptor())?;
            api.bind_image_texture(
                i as u32,
                texture,
                0,
                0,
                0,
                GL_WRITE_ONLY,
                if i == 2 { GL_RG32F } else { GL_RGBA32F },
            );
        }
        api.uniform_2i(
            api.get_uniform_location(self.table_program, "size"),
            w as i32,
            h as i32,
        );
        api.dispatch_compute(w.max(h).div_ceil(128) as u32, 1, 1);
        api.memory_barrier(
            GL_SHADER_STORAGE_BARRIER_BIT
                | GL_SHADER_IMAGE_ACCESS_BARRIER_BIT
                | GL_TEXTURE_FETCH_BARRIER_BIT,
        );
        check_gl_error(api, "publish exposure tables")?;
        Ok(leases)
    }
    pub(crate) fn publish_tables(
        &self,
        leases: [WritableLease; 3],
        ready: &Completion,
    ) -> Result<ResidentCompensationTables> {
        let w = self.size[0];
        let [a, b, gray] = leases;
        let factor = descriptor(w, 4);
        let mean = descriptor(w, 2);
        Ok(ResidentCompensationTables {
            images: [
                ImageSurface::new(factor, a.publish(ready.clone())?),
                ImageSurface::new(factor, b.publish(ready.clone())?),
                self.cap.clone(),
                ImageSurface::new(mean, gray.publish(ready.clone())?),
                self.empty_factor.clone(),
                self.empty_factor.clone(),
                self.empty_alpha.clone(),
            ],
            ext_alpha_height: self.cap.descriptor().width as i32,
        })
    }
}
