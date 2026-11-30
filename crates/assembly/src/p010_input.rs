// SPDX-License-Identifier: LicenseRef-Proprietary

//! Decode the NVDEC P010 lease into the GLES eye texture using the host path's
//! BT.709 coefficients, explicit nested FMA and nearest-even binary16 rounding.
use std::sync::{Arc, Mutex};

use pano_contracts::{
    Access, BufferSurface, ChannelOrder, ComputeProviding, ComputeRequest, ImageSurface,
    ResourceAllocator, ResourceLease, SampleType, WritableLease, immediate_completion,
    ycbcr_parameters,
};
use pano_core::{Error, ErrorCode, Result, domain};
use pano_provider_gles::context::TextureWorkerContext;
use pano_provider_gles::{
    GlesResourceCache, GlesResourcePool, check_gl_error,
    gl_types::{
        GL_ARRAY_BUFFER, GL_HALF_FLOAT, GL_RGBA, GL_TEXTURE_2D, GL_UNPACK_ALIGNMENT,
        GL_UNPACK_ROW_LENGTH,
    },
    publish_fence,
};
use pano_provider_nvidia::texture_writer::GlTextureSurfaces;
use pano_provider_nvidia::{CUDA_DOMAIN, CudaFunction, CudaModule, CudaResourcePool};
use pano_recipe_studio::{
    gles_compute::SharedGlesContext, host_compute::P010DecodeKernelParameters,
};

/// NVIDIA device-domain P010 to GLES RGBA16F conversion.
pub const KERNEL: &str = "studio.cuda_p010_to_gles";

pub(crate) struct P010Input {
    worker: Mutex<Option<(GlTextureSurfaces, TextureWorkerContext)>>,
    convert_surface: CudaFunction,
    convert: CudaFunction,
    _module: CudaModule,
    pool: Arc<CudaResourcePool>,
    textures: Arc<GlesResourcePool>,
    cache: Mutex<GlesResourceCache>,
    context: SharedGlesContext,
}

fn incompatible() -> Error {
    Error::new(
        domain::PLATFORM,
        ErrorCode::IncompatibleSurface,
        "CUDA P010 输入尺寸、格式或平面布局不匹配",
    )
}

impl P010Input {
    pub(crate) fn create(
        context: SharedGlesContext,
        textures: Arc<GlesResourcePool>,
        pool: Arc<CudaResourcePool>,
    ) -> Result<Self> {
        let module = CudaModule::load(pool.context(), include_bytes!("p010_decode.ptx"))?;
        let convert = module.function("p010_decode")?;
        let cache = Mutex::new(GlesResourceCache::new(textures.api().clone()));
        Ok(Self {
            worker: Mutex::default(),
            convert_surface: module.function("p010_decode_surface")?,
            convert,
            _module: module,
            pool,
            textures,
            cache,
            context,
        })
    }

    fn eye_bytes(
        &self,
        r: &ComputeRequest,
        images: &[ImageSurface],
        buffers: &[BufferSurface],
        params: &[u8],
    ) -> Result<usize> {
        let size = P010DecodeKernelParameters::from_bytes(params).ok_or_else(incompatible)?;
        if !self.supports(r)
            || images.len() != 2
            || !buffers.is_empty()
            || (size.width, size.height) != (r.output.width, r.output.height)
        {
            return Err(incompatible());
        }
        (size.width as usize)
            .checked_mul(size.height as usize)
            .and_then(|p| p.checked_mul(8))
            .ok_or_else(incompatible)
    }

    fn decode_eye(
        &self,
        kernel: &CudaFunction,
        image: &ImageSurface,
        r: &ComputeRequest,
        mut dest: u64,
        stream: pano_sys_nvidia::CUstream,
    ) -> Result<()> {
        let d = image.descriptor();
        if image.domain() != CUDA_DOMAIN
            || (d.width, d.height) != (r.output.width, r.output.height)
            || d.channels != ChannelOrder::Yuv420SemiPlanar
            || d.sample != SampleType::Unorm16
            || d.bits_per_sample != 10
        {
            return Err(incompatible());
        }
        image.ready().wait()?;
        let planes = self.pool.planes_for(image.lease().descriptor())?;
        if planes.luma.height != d.height
            || planes.chroma.height != d.height / 2
            || planes.chroma.row_stride != planes.luma.row_stride
            || planes.luma.row_stride < d.width as usize * 2
            || planes.luma.row_stride % 2 != 0
        {
            return Err(incompatible());
        }
        let mut stride = u32::try_from(planes.luma.row_stride / 2).map_err(|_| incompatible())?;
        let (mut width, mut height) = (d.width, d.height);
        let mut matrix = ycbcr_parameters(d.color, d.bits_per_sample);
        let mut y = planes.luma.pointer;
        let mut uv = planes.chroma.pointer;
        let mut args = [
            (&raw mut y).cast(),
            (&raw mut uv).cast(),
            (&raw mut dest).cast(),
            (&raw mut stride).cast(),
            (&raw mut width).cast(),
            (&raw mut height).cast(),
            (&raw mut matrix).cast(),
        ];
        // SAFETY: both callers allocate a full width*height half4 output, retain both
        // input planes and drain the submission before releasing their allocations.
        unsafe {
            kernel.launch_on(
                stream,
                [
                    width.div_ceil(32),
                    if stream.is_null() {
                        height.div_ceil(16)
                    } else {
                        1
                    },
                    1,
                ],
                [32, 8, 1],
                0,
                &mut args,
            )
        }
    }
}

impl ComputeProviding for P010Input {
    fn supports(&self, r: &ComputeRequest) -> bool {
        r.kernel == KERNEL
            && r.image_input_count == 2
            && r.buffer_input_count == 0
            && r.output_count == 2
            && r.parameter_bytes == P010DecodeKernelParameters::BYTES
            && r.output.valid()
            && r.output.sample == SampleType::Float16
            && r.output.channels == ChannelOrder::Rgba
            && r.output.bits_per_sample == 16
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
        let bytes = self.eye_bytes(r, images, buffers, params)?;
        if outputs.len() != 2 {
            return Err(incompatible());
        }
        let (width, height) = (r.output.width, r.output.height);
        let context = self.context.lock().unwrap_or_else(|e| e.into_inner());
        context.make_current()?;
        let api = context.loaded_api()?;
        let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        let cuda = self.pool.context();
        for ((image, out), slot) in images.iter().zip(outputs.iter()).zip(["master", "slave"]) {
            let texture = self.textures.texture_for(out.descriptor())?;
            let buffer = cache.buffer(slot, GL_ARRAY_BUFFER, bytes)?;
            let operation = |dest, capacity| {
                if bytes > capacity {
                    return Err(incompatible());
                }
                self.decode_eye(&self.convert, image, r, dest, std::ptr::null_mut())
            };
            // SAFETY: current GL context and cache lock keep the PBO exclusively accessible.
            unsafe { cuda.with_mapped_gl_buffer(buffer, true, operation) }?;
            api.bind_texture(GL_TEXTURE_2D, texture);
            api.pixel_store_i(GL_UNPACK_ALIGNMENT, 1);
            api.pixel_store_i(GL_UNPACK_ROW_LENGTH, 0);
            api.bind_buffer(pano_sys_gles::GL_PIXEL_UNPACK_BUFFER, buffer);
            // SAFETY: offset zero in the bound PBO, width*height packed half4 pixels.
            unsafe {
                api.tex_sub_image_2d(
                    GL_TEXTURE_2D,
                    0,
                    0,
                    0,
                    width as i32,
                    height as i32,
                    GL_RGBA,
                    GL_HALF_FLOAT,
                    std::ptr::null(),
                )
            };
            api.bind_buffer(pano_sys_gles::GL_PIXEL_UNPACK_BUFFER, 0);
            api.bind_texture(GL_TEXTURE_2D, 0);
            check_gl_error(&api, KERNEL)?;
        }
        let ready = publish_fence(&api, context.display())?;
        outputs
            .iter_mut()
            .map(|out| std::mem::take(out).publish(ready.clone()))
            .collect()
    }
    fn supports_preparation(&self, request: &ComputeRequest) -> bool {
        self.supports(request)
    }

    fn prepare_outputs(
        &self,
        r: &ComputeRequest,
        images: &[ImageSurface],
        buffers: &[BufferSurface],
        params: &[u8],
        allocator: &dyn ResourceAllocator,
    ) -> Result<Vec<ResourceLease>> {
        let _profile = pano_core::profile::ProfileScope::new("hp.prepare_eyes");
        self.eye_bytes(r, images, buffers, params)?;
        let mut state = self.worker.lock().unwrap_or_else(|e| e.into_inner());
        if state.is_none() {
            *state = Some((
                GlTextureSurfaces::new(self.pool.context())?,
                TextureWorkerContext::new(&self.context)?,
            ));
        }
        let (writer, gl) = state.as_mut().expect("initialized worker");
        gl.with_current(|| {
            let access = Access::DEVICE_READ | Access::DEVICE_WRITE;
            let outputs = [
                allocator.allocate_image(&r.output, access)?,
                allocator.allocate_image(&r.output, access)?,
            ];
            let names = [
                self.textures.texture_for(outputs[0].descriptor())?,
                self.textures.texture_for(outputs[1].descriptor())?,
            ];
            // SAFETY: these leases own separate immutable RGBA16F images in the shared
            // pool. The writer drops before the pool and drains both kernels before publication.
            unsafe {
                writer.with_mapped(names, |surfaces, stream| {
                    for (image, surface) in images.iter().zip(surfaces) {
                        self.decode_eye(&self.convert_surface, image, r, surface, stream)?;
                    }
                    Ok(())
                })
            }?;
            outputs
                .into_iter()
                .map(|out| out.publish(immediate_completion()))
                .collect()
        })
    }
}
