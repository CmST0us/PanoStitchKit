// SPDX-License-Identifier: LicenseRef-Proprietary

//! 将 GLES 全景纹理量化至 NVENC 可注册的 CUDA P010 分配。
use pano_contracts::{
    BufferSurface, ChannelOrder, Completion, ComputeProviding, ComputeRequest, ImageSurface,
    ResourceLease, SampleType, WritableLease, ycbcr_parameters,
};
use pano_core::{Error, ErrorCode, Result, domain};
use pano_provider_gles::GlesResourcePool;
use pano_provider_gles::context::TextureWorkerContext;
use pano_provider_nvidia::{
    CudaFunction, CudaModule, CudaResourcePool,
    texture_writer::{CudaSubmission, GlTextureSurfaces},
};
use pano_recipe_studio::{
    gles_compute::SharedGlesContext, host_compute::P010EncodeKernelParameters,
};
use std::sync::{
    Arc,
    mpsc::{SyncSender, sync_channel},
};

/// GLES 全景纹理到连续 CUDA P010 两平面。
pub const KERNEL: &str = "studio.gles_cuda_p010";
pub use pano_provider_nvidia::CUDA_DOMAIN;
pub(crate) struct P010Output {
    jobs: Option<SyncSender<Conversion>>,
    worker: Option<std::thread::JoinHandle<()>>,
    pool: Arc<CudaResourcePool>,
    textures: Arc<GlesResourcePool>,
}
struct Conversion {
    image: ImageSurface,
    _output: ResourceLease,
    done: Arc<CudaSubmission>,
    texture: u32,
    pointer: u64,
    pitch: u32,
    color: pano_contracts::ColorSpec,
}
impl Conversion {
    fn convert(
        &self,
        gl: &TextureWorkerContext,
        mapped: &mut GlTextureSurfaces,
        convert: &CudaFunction,
    ) -> Result<Completion> {
        gl.wait_before_cuda_map(self.image.ready())?;
        let d = self.image.descriptor();
        let (mut width, mut height) = (d.width, d.height);
        let (mut dst, mut pitch) = (self.pointer, self.pitch);
        let mut matrix = ycbcr_parameters(self.color, 10);
        // SAFETY: the writer retains both leases until the GPU has finished using the surface.
        unsafe {
            mapped
                .submit_mapped(
                    [self.texture],
                    vec![self.image.lease().clone(), self._output.clone()],
                    |[mut surface], stream| {
                        let mut args = [
                            (&raw mut surface).cast(),
                            (&raw mut dst).cast(),
                            (&raw mut pitch).cast(),
                            (&raw mut width).cast(),
                            (&raw mut height).cast(),
                            (&raw mut matrix).cast(),
                        ];
                        convert.launch_on(
                            stream,
                            [width.div_ceil(32), height.div_ceil(16), 1],
                            [16, 8, 1],
                            0,
                            &mut args,
                        )
                    },
                )
                .map(|access| access.completion())
        }
    }
}
impl Drop for Conversion {
    fn drop(&mut self) {
        self.done.cancel_unsubmitted();
    }
}
impl Drop for P010Output {
    fn drop(&mut self) {
        self.jobs.take();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}
impl P010Output {
    pub(crate) fn create(
        context: SharedGlesContext,
        textures: Arc<GlesResourcePool>,
        pool: Arc<CudaResourcePool>,
    ) -> Result<Self> {
        let module = CudaModule::load(pool.context(), include_bytes!("p010_decode.ptx"))?;
        let convert = module.function("p010_encode_surface")?;
        let mut mapped = GlTextureSurfaces::new(pool.context())?;
        // Reject mismatched graphics/CUDA devices during planning.
        {
            use pano_provider_gles::{GlesResourceCache, TextureDescriptor, gl_types::GL_RGBA16F};
            let gl = context.lock().unwrap_or_else(|e| e.into_inner());
            gl.make_current()?;
            let mut scratch = GlesResourceCache::new(gl.loaded_api()?);
            let probe = scratch.texture(
                "probe",
                &TextureDescriptor {
                    width: 2,
                    height: 2,
                    internal_format: GL_RGBA16F,
                    linear_filter: true,
                },
            )?;
            let mut registration = GlTextureSurfaces::new(pool.context())?;
            // SAFETY: scratch owns the texture until after registration drops.
            unsafe {
                registration.with_mapped([probe.object], |_, _| Ok(()))?;
            }
        }
        let mut worker_gl = TextureWorkerContext::new(&context)?;
        let (jobs, work) = sync_channel::<Conversion>(1);
        let worker = std::thread::Builder::new()
            .name("pano-p010-output".into())
            .spawn(move || {
                let _module = module;
                // This thread owns the context for its entire lifetime. Bind before its first job.
                let bound = worker_gl.with_current(|gl| {
                    for job in &work {
                        let result = job.convert(gl, &mut mapped, &convert);
                        let _ = job.done.resolve(result);
                    }
                    Ok(())
                });
                if let Err(error) = bound {
                    for job in work {
                        let _ = job.done.resolve(Err(error.clone()));
                    }
                }
            })
            .map_err(|e| Error::new(domain::PLATFORM, ErrorCode::InternalError, e.to_string()))?;
        Ok(Self {
            jobs: Some(jobs),
            worker: Some(worker),
            pool,
            textures,
        })
    }
}
impl ComputeProviding for P010Output {
    fn supports(&self, r: &ComputeRequest) -> bool {
        r.kernel == KERNEL
            && r.image_input_count == 1
            && r.buffer_input_count == 0
            && r.output_count == 1
            && r.parameter_bytes == P010EncodeKernelParameters::BYTES
            && r.output.sample == SampleType::Unorm16
            && r.output.channels == ChannelOrder::Yuv420SemiPlanar
            && r.output.bits_per_sample == 10
            && r.output.valid()
            && r.output.width % 2 == 0
            && r.output.height % 2 == 0
    }
    fn submit(
        &self,
        r: &ComputeRequest,
        images: &[ImageSurface],
        buffers: &[BufferSurface],
        params: &[u8],
        outputs: &mut [WritableLease],
    ) -> Result<Vec<ResourceLease>> {
        let invalid = || {
            Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "GLES/CUDA P010 输入或平面布局不匹配",
            )
        };
        let ([image], [out], Some(size)) = (
            images,
            outputs,
            P010EncodeKernelParameters::from_bytes(params),
        ) else {
            return Err(invalid());
        };
        let src = image.descriptor();
        if !self.supports(r)
            || !buffers.is_empty()
            || image.domain() != pano_provider_gles::GLES_DOMAIN
            || src.channels != ChannelOrder::Rgba
            || src.sample != SampleType::Float16
            || (src.width, src.height) != (size.width, size.height)
            || (size.width, size.height) != (r.output.width, r.output.height)
        {
            return Err(invalid());
        }
        let planes = self.pool.planes_for(out.descriptor())?;
        let y = planes.luma;
        let uv = planes.chroma;
        if y.height != size.height
            || uv.height != size.height / 2
            || y.row_stride != uv.row_stride
            || y.row_stride < size.width as usize * 2
            || y.row_stride % 4 != 0
            || uv.pointer != y.pointer + y.bytes as u64
        {
            return Err(invalid());
        }
        let texture = self.textures.texture_for(image.lease().descriptor())?;
        let pitch = u32::try_from(y.row_stride / 4).map_err(|_| invalid())?;
        let done = Arc::new(CudaSubmission::default());
        let result = std::mem::take(out).publish(Completion::new(done.clone()))?;
        let job = Conversion {
            image: image.clone(),
            _output: result.clone(),
            done: done.clone(),
            texture,
            color: r.output.color,
            pointer: y.pointer,
            pitch,
        };
        if self.jobs.as_ref().ok_or_else(invalid)?.send(job).is_err() {
            let error = Error::new(
                domain::PLATFORM,
                ErrorCode::DeviceLost,
                "P010 conversion worker stopped",
            );
            let _ = done.resolve(Err(error.clone()));
            return Err(error);
        }
        Ok(vec![result])
    }
}
