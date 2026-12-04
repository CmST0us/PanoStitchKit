// SPDX-License-Identifier: LicenseRef-Proprietary

//! Decode the NVDEC P010 lease into the GLES eye texture using the host path's
//! BT.709 coefficients, explicit nested FMA and nearest-even binary16 rounding.
use std::sync::{Arc, Mutex};

use pano_contracts::{
    Access, BufferSurface, ChannelOrder, ComputeProviding, ComputeRequest, ImageSurface,
    ResourceAllocator, ResourceLease, SampleType, WritableLease, ycbcr_parameters,
};
use pano_core::{Error, ErrorCode, Result, domain};
use pano_provider_gles::GlesResourcePool;
use pano_provider_gles::context::TextureWorkerContext;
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
    _module: CudaModule,
    pool: Arc<CudaResourcePool>,
    textures: Arc<GlesResourcePool>,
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
        Ok(Self {
            worker: Mutex::default(),
            convert_surface: module.function("p010_decode_surface")?,
            _module: module,
            pool,
            textures,
            context,
        })
    }

    fn validate_inputs(
        &self,
        r: &ComputeRequest,
        images: &[ImageSurface],
        buffers: &[BufferSurface],
        params: &[u8],
    ) -> Result<()> {
        let size = P010DecodeKernelParameters::from_bytes(params).ok_or_else(incompatible)?;
        if !self.supports(r)
            || images.len() != 2
            || !buffers.is_empty()
            || (size.width, size.height) != (r.output.width, r.output.height)
        {
            return Err(incompatible());
        }
        Ok(())
    }

    fn write_eyes(
        &self,
        r: &ComputeRequest,
        images: &[ImageSurface],
        outputs: impl FnOnce(&mut GlTextureSurfaces, bool) -> Result<[WritableLease; 2]>,
    ) -> Result<Vec<ResourceLease>> {
        let mut state = self.worker.lock().unwrap_or_else(|e| e.into_inner());
        let first = state.is_none();
        if first {
            *state = Some((
                GlTextureSurfaces::new(self.pool.context())?,
                TextureWorkerContext::new(&self.context)?,
            ));
        }
        let (writer, gl) = state.as_mut().expect("initialized worker");
        gl.with_current(|gl| {
            let outputs = outputs(writer, first)?;
            let names = [
                self.textures.texture_for(outputs[0].descriptor())?,
                self.textures.texture_for(outputs[1].descriptor())?,
            ];
            let leases = images.iter().map(|eye| eye.lease().clone()).collect();
            // SAFETY: the writer holds both decoder inputs and both GL output allocations
            // until the two kernels and their stream-ordered unmap have completed.
            let access = unsafe {
                writer.submit_mapped(names, leases, |surfaces, stream| {
                    for (image, surface) in images.iter().zip(surfaces) {
                        self.decode_eye(image, r, surface, stream)?;
                    }
                    Ok(())
                })
            }?;
            let ready = gl.completion_after_unmap(access.completion());
            access.publish_outputs(outputs, ready)
        })
    }

    fn decode_eye(
        &self,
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
        // SAFETY: submit_mapped provides this context's stream and retains both input leases
        // until the conversion kernels have finished reading the mapped decoder surfaces.
        let planes = unsafe { self.pool.planes_for_stream(image.lease(), stream) }?;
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
        // SAFETY: 映射的目标纹理匹配完整输出尺寸，输入租约保持到本帧转换完成。
        unsafe {
            self.convert_surface.launch_on(
                stream,
                [width.div_ceil(64), height.div_ceil(16), 1],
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
        self.validate_inputs(r, images, buffers, params)?;
        let [left, right] = outputs else {
            return Err(incompatible());
        };
        self.write_eyes(r, images, |_, _| {
            Ok([std::mem::take(left), std::mem::take(right)])
        })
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
        self.validate_inputs(r, images, buffers, params)?;
        self.write_eyes(r, images, |writer, first| {
            let access = Access::DEVICE_READ | Access::DEVICE_WRITE;
            let pair = [
                allocator.allocate_image(&r.output, access)?,
                allocator.allocate_image(&r.output, access)?,
            ];
            if first {
                // One pair is rendered while up to two prepared pairs are queued. Retaining
                // the spare leases through registration gives each slot distinct pool storage.
                let mut spares = Vec::with_capacity(4);
                let mut names = Vec::with_capacity(4);
                for _ in 0..4 {
                    let Ok(lease) = allocator.allocate_image(&r.output, access) else {
                        break;
                    };
                    names.push(self.textures.texture_for(lease.descriptor())?);
                    spares.push(lease);
                }
                // SAFETY: the pool owns immutable storage until after the interop writer drops.
                // Required frames still register on demand if speculative registration runs out of memory.
                let _ = unsafe { writer.register_textures(&names) };
            }
            Ok(pair)
        })
    }
}
