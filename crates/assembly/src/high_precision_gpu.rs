// SPDX-License-Identifier: LicenseRef-Proprietary
//! NVIDIA high precision inference and photometric compensation on the PanoRect textures.
mod models;
use crate::{
    HighPrecisionAssets, K_HIGH_PRECISION_BLEND_STAGE, K_HIGH_PRECISION_COMPENSATE_STAGE,
    K_HIGH_PRECISION_WARP_STAGE, Machine,
};
use models::Models;
use pano_contracts::{
    BufferSurface, ChannelOrder, ComputeProviding, ComputeRequest, ImageSurface, ResourceLease,
    WritableLease, capabilities,
};
use pano_core::{Error, ErrorCode, Result, domain};
use pano_kit::session::PanoramaSession;
use pano_provider_gles::gl_types::*;
use pano_provider_gles::{
    GLES_DOMAIN, GlApi, GlesResourceCache, GlesResourcePool, TextureDescriptor, check_gl_error,
    publish_fence,
};
use pano_provider_nvidia::{CudaContext, context::RegisteredGlBuffer};
use pano_recipe_studio1211::{
    ai_compensation::{AiCompensationSession, CompensationTableExchange},
    gles_compensation_statistics::GlesStatistics,
    gles_compute::SharedGlesContext,
    oq101_bindings::SharedCompensationTableExchange,
    oq101_graph::OQ101_PANO_RECT_STAGE,
};
use pano_runtime::{FrameSet, StageBinding, StageGraph, StageInputs, StageOutputs};
use std::sync::{Arc, Mutex};

const KERNEL: &str = "highprecision.cuda.texture_models";
fn invalid() -> Error {
    Error::new(
        domain::PLATFORM,
        ErrorCode::InvalidArgument,
        "Invalid high precision texture submission",
    )
}
fn poisoned() -> Error {
    Error::new(
        domain::PLATFORM,
        ErrorCode::InternalError,
        "High precision context lock poisoned",
    )
}

const PLANE: usize = 768 * 96;
struct Session {
    // Drop registrations before their GL storage.
    inputs: RegisteredGlBuffer,
    grids: RegisteredGlBuffer,
    mask: RegisteredGlBuffer,
    models: Option<Models>,
    loading: Option<std::thread::JoinHandle<Result<Models>>>,
    cache: GlesResourceCache,
    stats: GlesStatistics,
    compensation: AiCompensationSession,
    prepare: u32,
    post: u32,
}
struct Provider {
    ctx: SharedGlesContext,
    cuda: Arc<CudaContext>,
    pool: Arc<GlesResourcePool>,
    root: String,
    tables: SharedCompensationTableExchange,
    state: Mutex<Option<Session>>,
}
impl std::fmt::Debug for Provider {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HighPrecisionCuda").finish_non_exhaustive()
    }
}
impl Drop for Provider {
    fn drop(&mut self) {
        // Texture names belong to this context, including the statistics workspace.
        if let Ok(gl) = self.ctx.lock()
            && gl.make_current().is_ok()
        {
            drop(
                self.state
                    .get_mut()
                    .unwrap_or_else(|err| err.into_inner())
                    .take(),
            );
        }
    }
}
impl Provider {
    fn create(
        ctx: SharedGlesContext,
        cuda: Arc<CudaContext>,
        pool: Arc<GlesResourcePool>,
        root: String,
    ) -> Result<Self> {
        let stats = GlesStatistics::new(ctx.clone())?;
        let mut gl = ctx.lock().map_err(|_| poisoned())?;
        gl.make_current()?;
        let prepare = gl.compute_program(
            "highprecision.prepare_texture",
            include_str!("high_precision_gpu/prepare.glsl"),
        )?;
        let post = gl.compute_program(
            "highprecision.post_texture",
            include_str!("high_precision_gpu/post.glsl"),
        )?;
        let mut cache = GlesResourceCache::new(gl.loaded_api()?);
        let table: Vec<f32> = (0..256).map(|i| i as f32 / 255.).collect();
        cache.upload_buffer("byte_normalization", GL_SHADER_STORAGE_BUFFER, &table)?;
        let axis: Vec<f32> = (0..7680)
            .map(|x| x as f32 * 767. / 7679.)
            .chain((0..768).map(|y| y as f32 * 95. / 767.))
            .collect();
        cache.upload_buffer("align_corners", GL_SHADER_STORAGE_BUFFER, &axis)?;
        let mut register = |name, planes, to_gl| {
            let object = cache.buffer(name, GL_SHADER_STORAGE_BUFFER, planes * PLANE * 4)?;
            // SAFETY: the session owns this fixed-size slot until after the registration drops.
            unsafe { RegisteredGlBuffer::new(&cuda, object, to_gl) }
        };
        let inputs = register("model inputs", 12usize, false)?;
        let grids = register("warp grids", 4usize, true)?;
        let mask = register("blend mask", 3usize, true)?;
        drop(gl);
        Ok(Self {
            ctx,
            cuda,
            pool,
            root,
            tables: Arc::new(Mutex::new(CompensationTableExchange::default())),
            state: Mutex::new(Some(Session {
                inputs,
                grids,
                mask,
                models: None,
                loading: None,
                cache,
                stats,
                compensation: AiCompensationSession::new(false, 0, None),
                prepare,
                post,
            })),
        })
    }
}
fn bind_sampler(api: &GlApi, program: u32, name: &str, unit: u32, tex: u32) {
    api.active_texture(GL_TEXTURE0 + unit);
    api.bind_texture(GL_TEXTURE_2D, tex);
    api.uniform_1i(api.get_uniform_location(program, name), unit as i32);
}
fn target(api: &GlApi, tex: u32) {
    api.bind_image_texture(0, tex, 0, 0, 0, GL_WRITE_ONLY, GL_RGBA8);
}
fn dispatch(api: &GlApi, w: u32, h: u32) {
    api.dispatch_compute(w.div_ceil(32), h.div_ceil(4), 1);
    api.memory_barrier(
        GL_TEXTURE_FETCH_BARRIER_BIT
            | GL_SHADER_IMAGE_ACCESS_BARRIER_BIT
            | GL_SHADER_STORAGE_BARRIER_BIT
            | GL_BUFFER_UPDATE_BARRIER_BIT,
    );
}
fn texture(cache: &mut GlesResourceCache, name: &str, w: u32, h: u32) -> Result<u32> {
    Ok(cache
        .texture(
            name,
            &TextureDescriptor {
                width: w as usize,
                height: h as usize,
                internal_format: GL_RGBA8,
                linear_filter: true,
            },
        )?
        .object)
}
fn buffer(
    api: &GlApi,
    cache: &mut GlesResourceCache,
    name: &str,
    unit: u32,
    size: usize,
) -> Result<u32> {
    let object = cache.buffer(name, GL_SHADER_STORAGE_BUFFER, size)?;
    api.bind_buffer_base(GL_SHADER_STORAGE_BUFFER, unit, object);
    Ok(object)
}
impl ComputeProviding for Provider {
    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }
    fn requires_per_session_instance(&self) -> bool {
        true
    }
    fn supports(&self, r: &ComputeRequest) -> bool {
        r.kernel == KERNEL
            && r.output.valid()
            && r.output.width == 7680
            && r.output.height == 768
            && r.output.channels == ChannelOrder::Bgra
            && r.output.sample == pano_contracts::SampleType::Unorm8
            && r.output.has_alpha
            && r.output.bits_per_sample == 8
            && r.output.color.primaries == pano_contracts::ColorPrimaries::Bt709
            && r.output.color.transfer == pano_contracts::TransferFunction::Bt709
            && r.output.color.matrix == pano_contracts::ColorMatrix::Identity
            && r.output.color.range == pano_contracts::ColorRange::Full
            && r.image_input_count == 2
            && r.buffer_input_count == 0
            && r.output_count == 1
            && r.parameter_bytes == 0
    }
    fn submit(
        &self,
        r: &ComputeRequest,
        images: &[ImageSurface],
        buffers: &[BufferSurface],
        params: &[u8],
        outputs: &mut [WritableLease],
    ) -> Result<Vec<ResourceLease>> {
        if !self.supports(r)
            || images.len() != 2
            || outputs.len() != 1
            || !outputs[0].valid()
            || outputs[0].descriptor().domain != GLES_DOMAIN
            || !buffers.is_empty()
            || !params.is_empty()
        {
            return Err(invalid());
        }
        let mut src = [0; 2];
        for (tex, img) in src.iter_mut().zip(images) {
            if !img.valid() || img.domain() != GLES_DOMAIN || *img.descriptor() != r.output {
                return Err(invalid());
            }
            img.ready().wait()?;
            *tex = self.pool.texture_for(img.lease().descriptor())?;
        }
        let dest = self.pool.texture_for(outputs[0].descriptor())?;
        let mut state = self.state.lock().map_err(|_| poisoned())?;
        let Session {
            inputs,
            grids,
            mask,
            models,
            loading,
            cache,
            stats,
            compensation,
            prepare,
            post,
        } = state.as_mut().ok_or_else(invalid)?;
        let (w, h) = (r.output.width, r.output.height);
        if models.is_none() {
            *models = Some(match loading.take() {
                Some(task) => task.join().map_err(|_| poisoned())??,
                None => Models::new(&self.cuda, &self.root, w as usize, h as usize)?,
            });
        }
        let models = models.as_mut().ok_or_else(invalid)?;
        let gl = self.ctx.lock().map_err(|_| poisoned())?;
        gl.make_current()?;
        let api = gl.loaded_api()?;
        api.use_program(*prepare);
        api.bind_buffer_base(GL_SHADER_STORAGE_BUFFER, 0, inputs.buffer());
        for eye in 0..2 {
            bind_sampler(&api, *prepare, "source_image", 0, src[eye]);
            api.uniform_1i(api.get_uniform_location(*prepare, "eye"), eye as i32);
            api.dispatch_compute(768 / 8, 96, 1);
        }
        api.memory_barrier(GL_SHADER_STORAGE_BARRIER_BIT | GL_BUFFER_UPDATE_BARRIER_BIT);
        inputs.transfer(&[
            models.tensor("image_00")?,
            models.tensor("mask_lr_00")?,
            models.tensor("image_01")?,
            models.tensor("mask_lr_01")?,
        ])?;
        if pano_core::profile::profile_enabled() {
            let _scope = pano_core::profile::ProfileScope::new("hp.input_ready");
            self.cuda.synchronize_stream(std::ptr::null_mut())?;
        }
        models.infer_grids()?;
        grids.transfer(&[models.tensor("grid_0")?, models.tensor("grid_1")?])?;
        api.use_program(*post);
        buffer(&api, cache, "align_corners", 1, (w + h) as usize * 4)?;
        api.bind_buffer_base(GL_SHADER_STORAGE_BUFFER, 0, grids.buffer());
        let mut warped = [0; 2];
        for (eye, slot) in ["grid_0", "grid_1"].into_iter().enumerate() {
            api.uniform_1i(
                api.get_uniform_location(*post, "field_start"),
                (2 * eye * PLANE) as i32,
            );
            warped[eye] = texture(cache, slot, w, h)?;
            target(&api, warped[eye]);
            bind_sampler(&api, *post, "first_image", 0, src[eye]);
            api.uniform_1i(api.get_uniform_location(*post, "stage"), 0);
            dispatch(&api, w, h);
        }
        check_gl_error(&api, "high precision texture warp")?;
        api.flush();
        // The blend mask uses the warped low-resolution masks. It can run while GLES
        // resamples both full-size eyes and the CPU solves photometric compensation.
        models.infer_mask()?;
        drop(gl);
        let frame = stats.analyze_texture_pair(compensation, r.output, warped)?;
        let gl = self.ctx.lock().map_err(|_| poisoned())?;
        gl.make_current()?;
        let mut gains = Vec::with_capacity(2 * (h + 7 * w) as usize);
        for i in 0..2 {
            gains.extend_from_slice(&frame.parameters.vertical_alpha[i]);
            gains.extend_from_slice(&frame.parameters.horizontal_factors[i]);
            gains.extend_from_slice(&frame.parameters.edge_gains[i]);
        }
        api.use_program(*post);
        cache.upload_buffer("gains", GL_SHADER_STORAGE_BUFFER, &gains)?;
        buffer(&api, cache, "gains", 2, gains.len() * 4)?;
        buffer(&api, cache, "byte_normalization", 3, 1024)?;
        buffer(&api, cache, "align_corners", 1, (w + h) as usize * 4)?;
        mask.transfer(&[models.tensor("blend_mask")?])?;
        api.bind_buffer_base(GL_SHADER_STORAGE_BUFFER, 0, mask.buffer());
        api.uniform_1i(api.get_uniform_location(*post, "field_start"), 0);
        let effective = if w as f32 * 0.038 < h as f32 {
            (h as f32 * 0.5 + (w as f32 * 0.019) as u32 as f32) as i32
        } else {
            h as i32
        };
        bind_sampler(&api, *post, "first_image", 0, warped[0]);
        bind_sampler(&api, *post, "second_image", 1, warped[1]);
        api.uniform_1i(api.get_uniform_location(*post, "stage"), 1);
        api.uniform_1i(api.get_uniform_location(*post, "effective"), effective);
        api.uniform_1f(
            api.get_uniform_location(*post, "inverse_height"),
            pano_provider_host::metal_fast_reciprocal(effective as f32),
        );
        target(&api, dest);
        dispatch(&api, w, h);
        check_gl_error(&api, "high precision corrected blend")?;
        let ready = publish_fence(&api, gl.display())?;
        self.tables
            .lock()
            .map_err(|_| poisoned())?
            .publish(frame.tables)?;
        models.commit()?;
        Ok(vec![std::mem::take(&mut outputs[0]).publish(ready)?])
    }
}
/// Probe and register the native high precision texture provider.
/// # Errors
/// Propagates registry failures.
pub fn register(machine: &mut Machine, assets: &HighPrecisionAssets) -> Result<()> {
    if (assets.band_width, assets.band_height) != (7680, 768) {
        return Ok(());
    }
    let (Some(ctx), Some(pool), Some(cuda), Some(dev)) = (
        machine.shared_gles.clone(),
        machine.gpu_ref().and_then(|g| g.gles_pool.clone()),
        machine.cuda_pool().map(|p| p.context().clone()),
        machine.gpu_device(),
    ) else {
        return Ok(());
    };
    let root = assets.model_root.clone();
    let make = move || Provider::create(ctx.clone(), cuda.clone(), pool.clone(), root.clone());
    match make() {
        Ok(_) => {
            machine.registry().add_per_session(KERNEL, dev, move || {
                make()
                    .ok()
                    .map(|p| Arc::new(p) as Arc<dyn ComputeProviding>)
            })?;
            machine.note_backend(KERNEL, true, "CUDA MIL + GLES 高精度纹理合成");
        }
        Err(e) => machine.note_backend(KERNEL, false, e.message()),
    }
    Ok(())
}
/// Load the selected session's models concurrently with decoder and geometry initialization.
/// # Errors
/// Propagates session lookup and worker creation failures.
pub fn preload(session: &PanoramaSession) -> Result<()> {
    let p = session
        .providers()
        .acquire_named::<dyn ComputeProviding>(KERNEL)?;
    let provider = p
        .as_any()
        .and_then(|a| a.downcast_ref::<Provider>())
        .ok_or_else(invalid)?;
    let mut state = provider.state.lock().map_err(|_| poisoned())?;
    let state = state.as_mut().ok_or_else(invalid)?;
    if state.models.is_none() && state.loading.is_none() {
        let cuda = provider.cuda.clone();
        let root = provider.root.clone();
        state.loading = Some(
            std::thread::Builder::new()
                .name("pano-load-models".into())
                .spawn(move || Models::new(&cuda, &root, 7680, 768))
                .map_err(|e| {
                    Error::new(domain::PLATFORM, ErrorCode::InternalError, e.to_string())
                })?,
        );
    }
    Ok(())
}

impl Drop for Session {
    fn drop(&mut self) {
        if let Some(task) = self.loading.take() {
            let _ = task.join();
        }
    }
}
/// Run warp, photometric compensation and blend together on the native provider.
///
/// # Errors
/// Returns an error if the high precision graph is missing the blend stage.
pub fn configure(machine: &Machine, graph: &mut StageGraph) -> Result<bool> {
    if !machine
        .registry_ref()
        .registrations()
        .iter()
        .any(|r| r.id == KERNEL)
    {
        return Ok(false);
    }
    let stage = graph
        .stages
        .iter_mut()
        .find(|s| s.stage == K_HIGH_PRECISION_BLEND_STAGE)
        .ok_or_else(invalid)?;
    stage.capability = capabilities::COMPUTE_PROVIDING;
    stage.inference_probe = None;
    stage.depends_on = vec![OQ101_PANO_RECT_STAGE];
    stage.name = "HighPrecision CUDA Warp + 补偿 + Blend".into();
    stage.compute_probe = Some(ComputeRequest {
        kernel: KERNEL.into(),
        image_input_count: 2,
        output: stage.output,
        output_count: 1,
        ..Default::default()
    });
    graph.stages.retain(|s| {
        s.stage != K_HIGH_PRECISION_WARP_STAGE && s.stage != K_HIGH_PRECISION_COMPENSATE_STAGE
    });
    Ok(true)
}
/// The frame-indexed compensation tables consumed by Cylinder.
///
/// # Errors
/// Returns an error if the session has no high precision texture provider.
pub fn exchange(session: &PanoramaSession) -> Result<SharedCompensationTableExchange> {
    let p = session
        .providers()
        .acquire_named::<dyn ComputeProviding>(KERNEL)?;
    Ok(p.as_any()
        .and_then(|p| p.downcast_ref::<Provider>())
        .ok_or_else(invalid)?
        .tables
        .clone())
}
struct Binding(SharedCompensationTableExchange);
impl StageBinding for Binding {
    fn bind(&self, frames: &FrameSet, produced: &StageOutputs) -> Result<StageInputs> {
        let input = crate::high_precision::WarpBinding.bind(frames, produced)?;
        self.0.lock().map_err(|_| poisoned())?.expect(frames.id());
        Ok(input)
    }
}
/// Bind PanoRect's upper/lower eyes and arm the per-frame table exchange.
///
/// # Errors
/// Returns an error if the session cannot bind the blend stage.
pub fn bind(session: &mut PanoramaSession) -> Result<()> {
    session.bind_stage(
        K_HIGH_PRECISION_BLEND_STAGE,
        Arc::new(Binding(exchange(session)?)),
    )
}
