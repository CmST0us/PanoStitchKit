// SPDX-License-Identifier: LicenseRef-Proprietary

//! Studio 1.2.41 scene-adaptive SDR to BT.2020/PQ. One mapper owns one clip's history.

use pano_core::half::{decode_binary16 as decode, encode_binary16 as encode};
use pano_core::{Error, ErrorCode, Result, domain};
use pano_provider_apple_coreml::{CoreMlDataType, CoreMlModel, CoreMlTensor};
use pano_provider_metal::objc_runtime::PIXEL_FORMAT_RGBA16_FLOAT;
use pano_provider_metal::resource_cache::{TEXTURE_USAGE_SHADER_READ, TEXTURE_USAGE_SHADER_WRITE};
use pano_provider_metal::{
    AutoreleasePool, ComputeDispatch, MetalCommandBatch, MetalContext, MetalObject,
    MetalResourceCache, encode_compute, resource_cache::TextureDescriptor,
};
use std::path::Path;

const CELLS: usize = 17 * 17 * 17;
const GUIDE: usize = 256 * 256 * 3;
const SHADER: &str = include_str!("../shaders/hdr.metal");

/// Spatial grid predictor and temporal state, independent of the Studio application.
pub struct HdrMapper {
    model: CoreMlModel,
    context: MetalContext,
    cache: MetalResourceCache,
    previous: Option<Vec<u16>>,
    smoothed: Vec<f32>,
    current: Vec<u16>,
}

impl HdrMapper {
    /// Create a standalone session for host-side RGB frames.
    pub fn open(root: &Path) -> Result<Self> {
        let context = MetalContext::new();
        context.initialize(SHADER, true)?;
        Self::with_context(root, &context)
    }

    /// Share a render device with an existing Metal stitching graph.
    pub fn with_context(root: &Path, context: &MetalContext) -> Result<Self> {
        const PROJECTION: &[u8] = include_bytes!(
            "../../../resources/studio/nnhdr.framework/Resources/abc0234f6789def0.bin"
        );
        let path = root.join("nnhdr.framework/Resources/abc0234f6789def0.bin");
        let projection = std::fs::read(&path).map_err(|e| {
            Error::new(
                domain::PLATFORM,
                ErrorCode::IoError,
                format!("{}: {e}", path.display()),
            )
        })?;
        if projection != PROJECTION {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidFormat,
                "HDR 输出投影与 1.2.41 模型不匹配",
            ));
        }
        const MODEL: &str = "abc0234f6389d549.mlmodelc";
        let tensor = |name: &str, shape: &[usize]| CoreMlTensor {
            name: name.into(),
            shape: shape.to_vec(),
            data_type: CoreMlDataType::Float16,
            trusted_finite: false,
        };
        let model = crate::studio_model::open(
            root,
            &format!("nnhdr.framework/Resources/{MODEL}"),
            MODEL,
            vec![tensor("img", &[1, 3, 256, 256])],
            vec![
                tensor("g3d_lut", &[1, 3, 17, 17, 17]),
                tensor("gbilateral", &[1, 6, 17, 17, 17]),
            ],
        )?;
        context.add_library_from_source("studio.hdr", SHADER, true)?;
        let mut cache = MetalResourceCache::new(context);
        cache.upload_buffer("outputView", &[0; 16])?;
        Ok(Self {
            model,
            context: context.clone(),
            cache,
            previous: None,
            smoothed: vec![0.; 9 * CELLS],
            current: vec![0; 9 * CELLS],
        })
    }

    /// All three PQ targets retain the neural PQ result. HLG adds Studio's PQ-to-HLG view.
    pub fn set_output_view(
        &mut self,
        target: Option<pano_camera_dji::DisplayTarget>,
    ) -> Result<()> {
        use pano_camera_dji::{DisplayTarget, color_pipeline::display_lut};
        if target != Some(DisplayTarget::Hlg) {
            return self.cache.upload_buffer("outputView", &[0; 16]);
        }
        let table = display_lut(DisplayTarget::Pq4000, DisplayTarget::Hlg)?;
        let mut bytes = Vec::with_capacity((1 + table.table.len()) * 16);
        for rgb in std::iter::once([1.; 3]).chain(table.table) {
            for value in [rgb[0], rgb[1], rgb[2], 0.] {
                bytes.extend_from_slice(&value.to_ne_bytes());
            }
        }
        self.cache.upload_buffer("outputView", &bytes)
    }

    /// Reset on a seek, discontinuity or a new clip.
    pub fn reset(&mut self) {
        self.previous = None;
    }

    /// Run inference and tone mapping using two distinct RGBA16F Metal textures.
    ///
    /// # Safety
    /// Both textures must belong to this session's device, have dimensions `width × height`,
    /// and remain valid until return. Source writes must have completed.
    pub unsafe fn render(
        &mut self,
        src: MetalObject,
        dst: MetalObject,
        width: usize,
        height: usize,
    ) -> Result<()> {
        let _pool = AutoreleasePool::new();
        let guide = self.cache.buffer("guide", GUIDE * 2)?;
        let batch = MetalCommandBatch::create(&self.context, Some("HDR guide"))?;
        let guide_pass = ComputeDispatch {
            pipeline: self
                .context
                .compute_pipeline_in_library("studio.hdr", "hdrGuide")?,
            textures: &[src],
            buffers: &[guide.buffer],
            width: 256,
            height: 256,
            ..Default::default()
        };
        // SAFETY: src is live by contract; cache owns the 3x256x256 half buffer until completion.
        batch.append(|cb| unsafe { encode_compute(cb, &guide_pass) }, true)?;
        // SAFETY: synchronous dispatch filled GUIDE halfs in shared memory.
        let guide = unsafe { std::slice::from_raw_parts(guide.contents.cast::<u16>(), GUIDE) };
        let (lut, grid) = self.current.split_at_mut(3 * CELLS);
        self.model.predict_f16(&[guide], &mut [lut, grid])?;
        let previous = self.previous.take();
        let same_scene = previous.as_ref().is_some_and(|previous| {
            let (mut difference, mut norm) = (0_f64, 0_f64);
            for (&a, &b) in self.current.iter().zip(previous) {
                let p = f64::from(decode(b));
                let d = f64::from(decode(a)) - p;
                difference = d.mul_add(d, difference);
                norm = p.mul_add(p, norm);
            }
            difference.sqrt() / (norm.sqrt() + 1e-6) <= f64::from(0.15_f32)
        });
        for (value, &raw) in self.smoothed.iter_mut().zip(&self.current) {
            let x = decode(raw);
            *value = if same_scene {
                x.mul_add(0.2, *value * 0.8)
            } else {
                x
            };
        }
        let lut = self.cache.buffer("cube", CELLS * 16)?;
        let grid = self.cache.buffer("grid", CELLS * 24)?;
        // SAFETY: exclusive session and synchronous submissions; these are distinct, suitably sized shared buffers.
        let packed_lut =
            unsafe { std::slice::from_raw_parts_mut(lut.contents.cast::<[f32; 4]>(), CELLS) };
        // SAFETY: grid has six floats per cell, disjoint from the LUT.
        let packed_grid =
            unsafe { std::slice::from_raw_parts_mut(grid.contents.cast::<[f32; 6]>(), CELLS) };
        for i in 0..CELLS {
            packed_lut[i] = [
                self.smoothed[i],
                self.smoothed[CELLS + i],
                self.smoothed[2 * CELLS + i],
                0.,
            ];
            packed_grid[i] = std::array::from_fn(|c| self.smoothed[(3 + c) * CELLS + i]);
        }
        let batch = MetalCommandBatch::create(&self.context, Some("HDR to PQ"))?;
        let slice = ComputeDispatch {
            pipeline: self
                .context
                .compute_pipeline_in_library("studio.hdr", "hdrToPq")?,
            textures: &[src, dst],
            buffers: &[
                grid.buffer,
                lut.buffer,
                self.cache.buffer("outputView", 16)?.buffer,
            ],
            width,
            height,
            ..Default::default()
        };
        // SAFETY: the supplied textures and two packed grids remain live through synchronous completion.
        let result = batch.append(|cb| unsafe { encode_compute(cb, &slice) }, true);
        if result.is_ok() {
            self.previous = previous;
            self.previous
                .get_or_insert_with(|| vec![0; 9 * CELLS])
                .copy_from_slice(&self.current);
        } else {
            self.reset();
        }
        result.map(|_| ())
    }

    /// Transform a packed RGBA16F frame in place. RGB is encoded SDR on entry and PQ on return.
    pub fn render_half(
        &mut self,
        width: usize,
        height: usize,
        pixels: &mut [[u16; 4]],
    ) -> Result<()> {
        if width == 0 || height == 0 || width.checked_mul(height) != Some(pixels.len()) {
            return Err(Error::new(
                domain::CONTRACTS,
                ErrorCode::InvalidArgument,
                "HDR 帧尺寸错误",
            ));
        }
        let _pool = AutoreleasePool::new();
        // SAFETY: pixels is tightly packed at 8 bytes per pixel, of the checked dimensions.
        let src = unsafe {
            self.cache.upload_texture(
                "hostInput",
                width,
                height,
                PIXEL_FORMAT_RGBA16_FLOAT,
                pixels.as_ptr().cast(),
                width * 8,
            )
        }?;
        let dst = self.cache.texture(
            "hostOutput",
            &TextureDescriptor {
                width,
                height,
                pixel_format: PIXEL_FORMAT_RGBA16_FLOAT,
                usage: TEXTURE_USAGE_SHADER_READ | TEXTURE_USAGE_SHADER_WRITE,
                ..Default::default()
            },
        )?;
        // SAFETY: distinct cache slots on this device, no outstanding writers.
        unsafe { self.render(src, dst, width, height)? };
        let result = self.cache.buffer("hostRead", pixels.len() * 8)?;
        let pass = ComputeDispatch {
            pipeline: self
                .context
                .compute_pipeline_in_library("studio.hdr", "hdrReadHalf")?,
            textures: &[dst],
            buffers: &[result.buffer],
            width,
            height,
            ..Default::default()
        };
        let batch = MetalCommandBatch::create(&self.context, Some("HDR readback"))?;
        // SAFETY: tightly sized result buffer and readable output texture retained by cache.
        batch.append(|cb| unsafe { encode_compute(cb, &pass) }, true)?;
        // SAFETY: completed GPU write covers the whole frame; CPU destination is distinct.
        unsafe {
            std::ptr::copy_nonoverlapping(
                result.contents.cast::<[u16; 4]>(),
                pixels.as_mut_ptr(),
                pixels.len(),
            )
        };
        Ok(())
    }

    /// Transform signal-encoded RGB from the single-track exporter.
    pub fn render_rgb(
        &mut self,
        width: usize,
        height: usize,
        pixels: &mut [[f32; 3]],
    ) -> Result<()> {
        let mut half: Vec<_> = pixels
            .iter()
            .map(|p| [encode(p[0]), encode(p[1]), encode(p[2]), encode(1.)])
            .collect();
        self.render_half(width, height, &mut half)?;
        for (dst, p) in pixels.iter_mut().zip(half) {
            *dst = [decode(p[0]), decode(p[1]), decode(p[2])];
        }
        Ok(())
    }
}
