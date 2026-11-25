// SPDX-License-Identifier: LicenseRef-Proprietary
//! Display the final panorama at viewport resolution, before video quantization.
use crate::Machine;
use pano_contracts::{Access, ChannelOrder, ImageSurface, SampleType, domains};
use pano_core::{Error, ErrorCode, Result, domain};

/// Workbench display size. Stitch geometry and network inputs use the export settings.
pub const WIDTH: usize = 960;
/// Height of the equirectangular display.
pub const HEIGHT: usize = WIDTH / 2;

fn invalid() -> Error {
    Error::new(
        domain::PLATFORM,
        ErrorCode::IncompatibleSurface,
        "无法读取全景预览纹理",
    )
}

/// Reusable display workspace. Only display-sized bytes cross to the UI on GLES.
#[derive(Default)]
pub struct Viewport {
    #[cfg(target_os = "linux")]
    cache: Option<pano_provider_gles::GlesResourceCache>,
    rgba: Vec<u8>,
}

impl Viewport {
    /// Scale a fully rendered RGBA16F panorama and return tightly packed RGBA8.
    /// # Errors
    /// Propagates unsupported layouts, transfer failures and device errors.
    pub fn render(&mut self, machine: &Machine, image: &ImageSurface) -> Result<&[u8]> {
        let d = image.descriptor();
        if !image.valid() || d.channels != ChannelOrder::Rgba || d.sample != SampleType::Float16 {
            return Err(invalid());
        }
        image.ready().wait()?;
        self.rgba.resize(WIDTH * HEIGHT * 4, 255);
        #[cfg(target_os = "linux")]
        if image.domain() == pano_provider_gles::GLES_DOMAIN {
            use pano_provider_gles::{check_gl_error, gl_types::*};
            let mut gl = machine
                .shared_gles
                .as_ref()
                .ok_or_else(invalid)?
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            gl.make_current()?;
            let api = gl.loaded_api()?;
            let cache = self
                .cache
                .get_or_insert_with(|| pano_provider_gles::GlesResourceCache::new(api.clone()));
            let buffer = cache.buffer("viewport", GL_SHADER_STORAGE_BUFFER, self.rgba.len())?;
            let texture = machine
                .gpu_ref()
                .and_then(|g| g.gles_pool.as_ref())
                .ok_or_else(invalid)?
                .texture_for(image.lease().descriptor())?;
            let program =
                gl.compute_program("workbench.viewport", include_str!("viewport.glsl"))?;
            api.use_program(program);
            api.active_texture(GL_TEXTURE0);
            api.bind_texture(GL_TEXTURE_2D, texture);
            api.uniform_2i(
                api.get_uniform_location(program, "size"),
                WIDTH as i32,
                HEIGHT as i32,
            );
            api.bind_buffer_base(GL_SHADER_STORAGE_BUFFER, 0, buffer);
            api.dispatch_compute(WIDTH.div_ceil(16) as u32, HEIGHT.div_ceil(8) as u32, 1);
            api.memory_barrier(GL_BUFFER_UPDATE_BARRIER_BIT);
            api.bind_buffer(GL_SHADER_STORAGE_BUFFER, buffer);
            check_gl_error(&api, "viewport")?;
            // SAFETY: the live buffer has exactly this many readable bytes and stays mapped during the copy.
            unsafe {
                let ptr = api.map_buffer_range(
                    GL_SHADER_STORAGE_BUFFER,
                    0,
                    self.rgba.len() as GlSizeiptr,
                    GL_MAP_READ_BIT,
                );
                if ptr.is_null() {
                    return Err(invalid());
                }
                std::ptr::copy_nonoverlapping(
                    ptr.cast::<u8>(),
                    self.rgba.as_mut_ptr(),
                    self.rgba.len(),
                );
            }
            if !api.unmap_buffer(GL_SHADER_STORAGE_BUFFER) {
                return Err(invalid());
            }
            return Ok(&self.rgba);
        }
        let host = if image.domain() == domains::HOST {
            image.clone()
        } else {
            let out = machine
                .services()
                .for_device(machine.host_device())?
                .allocator()
                .allocate_image(d, Access::HOST_MAPPABLE | Access::DEVICE_COPY_TARGET)?;
            ImageSurface::new(
                *d,
                machine
                    .gpu_access()
                    .ok_or_else(invalid)?
                    .copy_to_host(image, d, out)?,
            )
        };
        let view = machine.host_access().ok_or_else(invalid)?.map_read(&host)?;
        let plane = view.plane(0)?;
        if plane.data.is_null()
            || plane.width < d.width
            || plane.height < d.height
            || plane.row_stride < d.width as usize * 8
        {
            return Err(invalid());
        }
        for (index, pixel) in self.rgba.chunks_exact_mut(4).enumerate() {
            let x = (2 * (index % WIDTH) + 1) * d.width as usize / (2 * WIDTH);
            let y = (2 * (index / WIDTH) + 1) * d.height as usize / (2 * HEIGHT);
            for (channel, byte) in pixel[..3].iter_mut().enumerate() {
                // SAFETY: the center sample indices are in range of the validated mapped plane.
                let value = unsafe {
                    plane
                        .data
                        .wrapping_add(y * plane.row_stride + x * 8 + channel * 2)
                        .cast::<u16>()
                        .read_unaligned()
                };
                *byte =
                    (pano_core::half::decode_binary16(value).clamp(0., 1.) * 255.).round() as u8;
            }
        }
        Ok(&self.rgba)
    }
}
