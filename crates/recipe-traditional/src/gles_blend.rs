// SPDX-License-Identifier: LicenseRef-Proprietary

//! GLES 上的传统接缝融合（PISFlowAB multiband 加速）。
//!
//! Warp、曝光与边界扫描保留在 host 侧实现，非 AI 融合的多频段高低频分解与加权合成
//! 在 GPU compute 着色器上完成。

use core::ffi::c_void;
use std::sync::{Arc, Mutex};

use pano_contracts::{ChannelOrder, SampleType};
use pano_core::{Error, ErrorCode, Result, domain};
use pano_provider_gles::gl_types::{
    EglDisplay, GL_COLOR_ATTACHMENT0, GL_FALSE, GL_FRAMEBUFFER, GL_FRAMEBUFFER_BARRIER_BIT,
    GL_FRAMEBUFFER_COMPLETE, GL_PACK_ALIGNMENT, GL_RGBA, GL_RGBA8,
    GL_SHADER_IMAGE_ACCESS_BARRIER_BIT, GL_SHADER_STORAGE_BUFFER, GL_TEXTURE_2D, GL_TEXTURE0,
    GL_UNPACK_ALIGNMENT, GL_UNSIGNED_BYTE, GL_WRITE_ONLY, GlBoolean, GlEnum, GlInt, GlSizei,
    GlUint,
};
use pano_provider_gles::{
    CurrentBinding, GlApi, GlesContext, GlesResourceCache, TextureDescriptor, check_gl_error,
};
use pano_provider_host::{ImageBuffer, ImageSpan, WarpedMaskBoundaries};
use pano_recipe_studio1211::exposure_field::{ExposureGainField, apply_exposure_compensation};
use pano_recipe_studio1211::flow_stitch::{FlowSeamBlending, FlowSeamComposition};
use pano_recipe_studio1211::optical_flow::update_warped_mask_boundaries;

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
    context: GlesContext,
    cache: Option<GlesResourceCache>,
    program: GlUint,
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
        let entry = GlApi::load()?;
        let restore = RestoreBinding {
            api: &entry,
            binding: entry.current_binding(),
            context_display: self.context.display(),
        };
        if restore.binding.is_none() {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::Unsupported,
                "EGL current-context queries unavailable",
            ));
        }

        self.context.initialize()?;
        if cfg!(target_endian = "big") || self.context.device_info().software_rasterizer {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::Unsupported,
                "GLES multiband needs little-endian hardware GLES",
            ));
        }

        let program = self
            .context
            .compute_program("traditional.multiband", SHADER)?;
        self.program = program;

        let api = self.context.loaded_api()?;
        self.api = Arc::clone(&api);
        self.cache = Some(GlesResourceCache::new(api));
        Ok(())
    }
}

impl FlowSeamBlending for GlesBlend {
    fn multiband(
        &mut self,
        a: &ImageSpan<'_>,
        b: &ImageSpan<'_>,
        bounds: &WarpedMaskBoundaries,
        step: i32,
    ) -> Result<ImageBuffer> {
        a.validate()?;
        b.validate()?;
        let d = a.descriptor;
        if d.width != b.descriptor.width
            || d.height != b.descriptor.height
            || d.channels != b.descriptor.channels
            || d.sample != SampleType::Unorm8
            || b.descriptor.sample != SampleType::Unorm8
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

        let max_size = self.context.device_info().max_texture_size;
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
            context_display: self.context.display(),
        };
        self.context.make_current()?;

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
            let input = if eye == 0 { a } else { b };
            let slot = if eye == 0 { "upper" } else { "lower" };
            let tex = cache.texture(slot, &tex_desc)?;
            *tex_slot = tex.object;

            self.api.bind_texture(GL_TEXTURE_2D, tex.object);
            self.api.pixel_store_i(GL_UNPACK_ALIGNMENT, 1);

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

        let out_tex = cache.texture("out", &tex_desc)?;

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
            out_tex.object,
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
        let size_loc = self.api.get_uniform_location(self.program, "size");
        self.api.uniform_2ui(size_loc, d.width, d.height);
        let step_loc = self.api.get_uniform_location(self.program, "bandStep");
        self.api.uniform_1i(step_loc, step as GlInt);

        self.api
            .dispatch_compute(d.width.div_ceil(16), d.height.div_ceil(8), 1);
        self.api
            .memory_barrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_FRAMEBUFFER_BARRIER_BIT);
        check_gl_error(&self.api, "GLES multiband dispatch failed")?;

        let mut output = ImageBuffer::allocate(d)?;
        let fb = cache.framebuffer("read")?;
        self.api.bind_framebuffer(GL_FRAMEBUFFER, fb);
        self.api.framebuffer_texture_2d(
            GL_FRAMEBUFFER,
            GL_COLOR_ATTACHMENT0,
            GL_TEXTURE_2D,
            out_tex.object,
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

        Ok(output)
    }

    fn compose(
        &mut self,
        a: &ImageSpan<'_>,
        b: &ImageSpan<'_>,
        gains: Option<&ExposureGainField>,
        coverage_threshold: f32,
        band_step: i32,
    ) -> Result<FlowSeamComposition> {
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

/// 创建 GLES 传统接缝多频段融合助手。
///
/// # Errors
///
/// 当 GLES 初始化失败或不支持硬件着色器计算时返回错误。
pub fn make_gles_flow_seam_blending() -> Result<Arc<Mutex<dyn FlowSeamBlending + Send>>> {
    let mut helper = GlesBlend {
        context: GlesContext::new(),
        cache: None,
        program: 0,
        api: Arc::new(GlApi::load()?),
    };
    helper.initialize()?;
    Ok(Arc::new(Mutex::new(helper)))
}
