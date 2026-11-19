// SPDX-License-Identifier: LicenseRef-Proprietary
//! Compensated PISFlowAB consuming PanoRect textures and writing the Cylinder input texture.
use super::flow::PisCudaSolver;
use super::*;
use crate::compute::FlowSeamKernelParameters;
use pano_contracts::{
    BufferSurface, ComputeProviding, ComputeRequest, ImageSurface, ResourceLease, WritableLease,
};
use pano_provider_gles::{GLES_DOMAIN, GlesResourcePool, publish_fence};
use pano_recipe_studio1211::optical_flow::PIS_DEFAULT_FLOW_HEIGHT;
use pano_recipe_studio1211::warped_blend::BlendMode;

/// Compute kernel for compensated texture-to-texture PIS composition.
pub const KERNEL: &str = "traditional.gles.compensated_flow";
struct Session {
    blend: GlesBlend,
    solver: PisCudaSolver,
}
/// Session-owned native PIS provider and its temporal state.
pub struct TextureFlow {
    session: Mutex<Session>,
    pool: Arc<GlesResourcePool>,
    input_program: GlUint,
    limit: usize,
    max_side: usize,
}
impl std::fmt::Debug for TextureFlow {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TextureFlow").finish_non_exhaustive()
    }
}
impl TextureFlow {
    /// Create the per-session solver and seam resources on the rendering device.
    /// # Errors
    /// Returns unsupported hardware or initialization errors.
    pub fn create(
        ctx: Arc<Mutex<GlesContext>>,
        pool: Arc<GlesResourcePool>,
        cuda: Arc<pano_provider_nvidia::CudaContext>,
    ) -> Result<Self> {
        let blend = create_with_context(ctx.clone())?;
        if !blend.native_stitch {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::Unsupported,
                "Native PIS texture shaders unavailable",
            ));
        }
        let mut context = ctx.lock().map_err(|_| context_error())?;
        context.make_current()?;
        let input_program = context.compute_program(
            "traditional.input",
            include_str!("../../shaders/gles_input.glsl"),
        )?;
        let limit = blend.max_storage_bytes;
        Ok(Self {
            session: Mutex::new(Session {
                blend,
                solver: PisCudaSolver::new(cuda)?,
            }),
            pool,
            input_program,
            limit,
            max_side: context.device_info().max_texture_size,
        })
    }
    fn pack(
        &self,
        blend: &mut GlesBlend,
        desc: ImageDescriptor,
        textures: [GlUint; 2],
    ) -> Result<[GlUint; 2]> {
        let context = blend.context.lock().map_err(|_| context_error())?;
        context.make_current()?;
        let api = &blend.api;
        let cache = blend.cache.as_mut().ok_or_else(context_error)?;
        let bytes = desc.width as usize * desc.height as usize * 4;
        let mut pair = [0; 2];
        api.use_program(self.input_program);
        for (eye, name) in ["upper_image", "lower_image"].into_iter().enumerate() {
            pair[eye] = cache.buffer(name, GL_SHADER_STORAGE_BUFFER, bytes)?;
            api.bind_buffer_base(GL_SHADER_STORAGE_BUFFER, eye as u32, pair[eye]);
            api.active_texture(GL_TEXTURE0 + eye as u32);
            api.bind_texture(GL_TEXTURE_2D, textures[eye]);
            api.uniform_1i(
                api.get_uniform_location(self.input_program, name),
                eye as i32,
            );
        }
        api.uniform_1i(
            api.get_uniform_location(self.input_program, "bgra"),
            i32::from(desc.channels == ChannelOrder::Bgra),
        );
        api.dispatch_compute(desc.width.div_ceil(32), desc.height.div_ceil(4), 1);
        api.memory_barrier(GL_SHADER_STORAGE_BARRIER_BIT);
        check_gl_error(api, "PIS PanoRect texture input")?;
        Ok(pair)
    }
}
impl ComputeProviding for TextureFlow {
    fn requires_per_session_instance(&self) -> bool {
        true
    }
    fn supports(&self, q: &ComputeRequest) -> bool {
        let d = q.output;
        let (w, h) = (d.width as usize, d.height as usize);
        q.kernel == KERNEL
            && q.output.valid()
            && q.image_input_count == 2
            && q.output_count == 1
            && q.buffer_input_count == 0
            && q.parameter_bytes == FlowSeamKernelParameters::BYTES
            && super::super::compute::is_seam(&d)
            && d.color.transfer != pano_contracts::TransferFunction::SRgb
            && w <= self.max_side.min(16384)
            && h <= self.max_side.min(4096)
            && w * h * 4 <= self.limit
            && (2..=16384).contains(&(w * PIS_DEFAULT_FLOW_HEIGHT / h))
    }
    fn submit(
        &self,
        request: &ComputeRequest,
        images: &[ImageSurface],
        buffers: &[BufferSurface],
        parameters: &[u8],
        outputs: &mut [WritableLease],
    ) -> Result<Vec<ResourceLease>> {
        let d = request.output;
        let params = FlowSeamKernelParameters::from_bytes(parameters).ok_or_else(|| {
            Error::new(
                domain::CONTRACTS,
                ErrorCode::InvalidArgument,
                "Invalid compensated PIS parameters",
            )
        })?;
        if !self.supports(request)
            || !buffers.is_empty()
            || images.len() != 2
            || outputs.len() != 1
            || params.blend_mode != BlendMode::MultibandLowHigh as u32
            || params.multiband_step <= 0
            || params.enable_sun_glare != 0
            || params.update_dynamic_boundaries != 1
            || params.compensate != 1
            || !outputs[0].valid()
            || outputs[0].descriptor().domain != GLES_DOMAIN
            || images
                .iter()
                .any(|im| !im.valid() || im.domain() != GLES_DOMAIN || im.descriptor() != &d)
        {
            return Err(Error::new(
                domain::CONTRACTS,
                ErrorCode::InvalidArgument,
                "Invalid compensated PIS texture submission",
            ));
        }
        let mut textures = [0; 2];
        for (texture, im) in textures.iter_mut().zip(images) {
            im.ready().wait()?;
            *texture = self.pool.texture_for(im.lease().descriptor())?;
        }
        let dest = self.pool.texture_for(outputs[0].descriptor())?;
        let mut session = self.session.lock().map_err(|_| context_error())?;
        let Session { blend, solver } = &mut *session;
        let source = Source::Buffers(d, self.pack(blend, d, textures)?);
        let low_h = PIS_DEFAULT_FLOW_HEIGHT;
        let low_w = d.width as usize * low_h / d.height as usize;
        let low = blend.prepare_low_buffers(source, low_w, low_h)?;
        let grid = {
            let ctx = blend.context.lock().map_err(|_| context_error())?;
            ctx.make_current()?;
            let cache = blend.cache.as_mut().ok_or_else(context_error)?;
            let grid = cache.buffer(
                "warp.cuda_grid",
                GL_SHADER_STORAGE_BUFFER,
                low_w * low_h * 8,
            )?;
            solver.solve(low, grid, [low_w, low_h], d.channels == ChannelOrder::Bgra)?;
            grid
        };
        let warped = blend.warp_sources(
            source,
            [low_w, low_h],
            [
                d.height as f32 / low_h as f32,
                d.width as f32 / low_w as f32,
            ],
            Grid::Buffer(grid),
        )?;
        let (gains, bounds) =
            blend.resident_statistics(d, warped, 0.99, &mut Default::default())?;
        blend.multiband_inputs(
            Source::Buffers(d, warped),
            &bounds,
            params.multiband_step,
            Some(&gains),
            Some(dest),
        )?;
        let context = blend.context.lock().map_err(|_| context_error())?;
        context.make_current()?;
        let ready = publish_fence(&blend.api, context.display())?;
        Ok(vec![core::mem::take(&mut outputs[0]).publish(ready)?])
    }
}
