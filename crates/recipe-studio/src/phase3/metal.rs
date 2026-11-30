// SPDX-License-Identifier: LicenseRef-Proprietary

//! 在 Metal 纹理采样器上融合两层流场，保留 UNORM 插值与半精度纹理舍入。

use super::{H, W, encode, temporal::Field};
use crate::column_compensation_build::ColumnCompensationStorage;
use pano_contracts::ChannelOrder;
use pano_core::Result;
use pano_provider_host::{ImageBuffer, ImageSpan};
use pano_provider_metal::objc_runtime::{
    PIXEL_FORMAT_BGRA8_UNORM, PIXEL_FORMAT_RGBA8_UNORM, PIXEL_FORMAT_RGBA16_FLOAT,
};
use pano_provider_metal::{
    AutoreleasePool, ComputeDispatch, MetalCommandBatch, MetalContext, MetalObject,
    MetalResourceCache, encode_compute,
};

pub(super) struct Renderer {
    cache: MetalResourceCache,
    context: MetalContext,
}

impl Renderer {
    pub(super) fn open() -> Result<Self> {
        let context = MetalContext::new();
        context.initialize(include_str!("../../shaders/phase3.metal"), true)?;
        let cache = MetalResourceCache::new(&context);
        Ok(Self { cache, context })
    }

    fn half_texture(
        &mut self,
        key: &str,
        w: usize,
        h: usize,
        pixels: &[[u16; 4]],
    ) -> Result<MetalObject> {
        debug_assert_eq!(pixels.len(), w * h);
        // SAFETY: 此私有入口的像素向量恰好有 w × h 个连续的 RGBA16F 像素。
        unsafe {
            self.cache.upload_texture(
                key,
                w,
                h,
                PIXEL_FORMAT_RGBA16_FLOAT,
                pixels.as_ptr().cast(),
                w * 8,
            )
        }
    }

    pub(super) fn upload_fields(&mut self, fields: &[Field]) -> Result<[MetalObject; 3]> {
        let mut textures = [std::ptr::null_mut(); 3];
        for (i, (key, lanes)) in [
            ("first", [0, 1, 2, 3]),
            ("second", [5, 6, 7, 8]),
            ("weights", [4, 9, 10, 10]),
        ]
        .into_iter()
        .enumerate()
        {
            let pixels: Vec<_> = fields.iter().map(|v| lanes.map(|c| encode(v[c]))).collect();
            textures[i] = self.half_texture(key, W, H, &pixels)?;
        }
        Ok(textures)
    }

    pub(super) fn chroma_input(
        &mut self,
        inputs: &[Vec<u16>],
        fields: &[MetalObject; 3],
    ) -> Result<[Vec<u16>; 2]> {
        let _pool = AutoreleasePool::new();
        let mut result = [vec![0u16; 768 * 29 * 3], vec![0u16; 768 * 29 * 3]];
        for (eye, dst) in result.iter_mut().enumerate() {
            let image = pano_provider_metal::resource_cache::as_bytes(&inputs[eye]);
            let mask = pano_provider_metal::resource_cache::as_bytes(&inputs[2 + eye]);
            self.cache.upload_buffer("image", image)?;
            self.cache.upload_buffer("mask", mask)?;
            let image = self.cache.buffer("image", image.len())?;
            let mask = self.cache.buffer("mask", mask.len())?;
            let output = self.cache.buffer("chromaInput", dst.len() * 2)?;
            let side = eye as u32;
            let dispatch = ComputeDispatch {
                pipeline: self.context.compute_pipeline("phase3Gather")?,
                textures: fields,
                constants: (&raw const side).cast(),
                constants_size: 4,
                buffers: &[image.buffer, mask.buffer, output.buffer],
                width: 768,
                height: 29,
            };
            let batch = MetalCommandBatch::create(&self.context, Some("Phase 3 chroma"))?;
            // SAFETY: cache 持有绑定资源，同步派发写入 3 × 29 × 768 个 half。
            batch.append(|cb| unsafe { encode_compute(cb, &dispatch) }, true)?;
            // SAFETY: 同步派发已完成，输出映射与 dst 分属两块等长的缓冲区。
            unsafe {
                std::ptr::copy_nonoverlapping(
                    output.contents.cast::<u16>(),
                    dst.as_mut_ptr(),
                    dst.len(),
                );
            }
        }
        Ok(result)
    }
    pub(super) fn blend(
        &mut self,
        eyes: [&ImageSpan<'_>; 2],
        fields: &[MetalObject; 3],
        gains: Option<&[Vec<f32>]>,
    ) -> Result<(ImageBuffer, Option<ColumnCompensationStorage>)> {
        let _pool = AutoreleasePool::new();
        let desc = eyes[0].descriptor;
        let (w, h) = (desc.width as usize, desc.height as usize);
        let bgra = desc.channels == ChannelOrder::Bgra;
        let fmt = if bgra {
            PIXEL_FORMAT_BGRA8_UNORM
        } else {
            PIXEL_FORMAT_RGBA8_UNORM
        };
        let mut textures = Vec::with_capacity(7);
        for (key, im) in ["up", "down"].into_iter().zip(eyes) {
            // SAFETY: stitch 已校验双目格式、行距、缓冲长度与尺寸。
            textures.push(unsafe {
                self.cache
                    .upload_texture(key, w, h, fmt, im.data.as_ptr().cast(), im.row_stride)
            }?);
        }
        textures.extend_from_slice(fields);
        for (eye, key) in ["gainUp", "gainDown"].into_iter().enumerate() {
            if let Some(g) = gains {
                let pixels = (0..768 * 29)
                    .map(|i| {
                        let x = (i % 768) as f32 * 0.25 - 0.375;
                        let a = (x.floor() as i32).rem_euclid(192) as usize;
                        let b = (a + 1) % 192;
                        let mut v = [0_u16; 4];
                        for (c, dst) in v.iter_mut().take(3).enumerate() {
                            let base = (c * 29 + i / 768) * 192;
                            let value = (x - x.floor())
                                .mul_add(g[eye][base + b] - g[eye][base + a], g[eye][base + a]);
                            // Metal 写 RGBA16Float 纹理时向零截断，恰好半级的增益会影响最终 8 位取整。
                            let clipped = value.clamp(-16.0 / 255.0, 16.0 / 255.0);
                            let rounded = encode(clipped);
                            *dst =
                                rounded - u16::from(super::decode(rounded).abs() > clipped.abs());
                        }
                        v
                    })
                    .collect::<Vec<_>>();
                textures.push(self.half_texture(key, 768, 29, &pixels)?);
            } else {
                textures.push(textures[4]);
            }
        }
        let mut result = ImageBuffer::allocate(desc)?;
        let output = self.cache.buffer("output", result.pixels.len())?;
        let params = [
            u32::from(gains.is_some()),
            ((h as f64 * 0.38021).round_ties_even() as u32).max(1),
            crate::oq101_configuration::phase3_transition_rows(h) as u32,
            u32::from(bgra),
        ];
        let edges = self
            .cache
            .buffer("transition", if gains.is_some() { w * 2 * 16 } else { 16 })?;
        let dispatch = ComputeDispatch {
            pipeline: self.context.compute_pipeline("phase3Blend")?,
            textures: &textures,
            constants: params.as_ptr().cast(),
            constants_size: size_of_val(&params),
            buffers: &[output.buffer],
            width: w,
            height: h,
        };
        let batch = MetalCommandBatch::create(&self.context, Some("Phase 3 fusion"))?;
        let dimensions = [w as u32, h as u32, params[1], params[2]];
        let edge_dispatch = ComputeDispatch {
            pipeline: self.context.compute_pipeline("phase3Edges")?,
            textures: &textures[4..7],
            constants: dimensions.as_ptr().cast(),
            constants_size: size_of_val(&dimensions),
            buffers: &[edges.buffer],
            width: w,
            height: 2,
        };
        batch.append(
            |cb| {
                // SAFETY: 所有纹理和输出映射由 cache 持有，常量在命令编码期间有效。
                unsafe { encode_compute(cb, &dispatch) }?;
                if gains.is_some() {
                    // SAFETY: 已分配上下两行，每行 w 个 float4；各资源跨本次同步派发保持存活。
                    unsafe { encode_compute(cb, &edge_dispatch) }?;
                }
                Ok(())
            },
            true,
        )?;
        // SAFETY: 同步命令已完成，映射的缓冲区至少包含整幅紧凑 BGRA/RGBA 像素。
        unsafe {
            std::ptr::copy_nonoverlapping(
                output.contents.cast::<u8>(),
                result.pixels.as_mut_ptr(),
                result.pixels.len(),
            );
        }
        let transition = gains.map(|_| {
            // SAFETY: 两个边界行写入 w × 2 个 float4，映射在上面的同步派发后可读。
            let rows =
                unsafe { std::slice::from_raw_parts(edges.contents.cast::<[f32; 4]>(), w * 2) };
            let outer = params[2] as usize;
            let top = (h - params[1] as usize) / 2;
            let start = if h - params[1] as usize >= 4 {
                top as f32 / (top + outer).max(1) as f32
            } else {
                0.0
            };
            // Phase 3 的两张因子纹理保存 RGB 加数；alpha 槽传递原版的扩散起点与跨度。
            ColumnCompensationStorage {
                factor_width: w,
                ext_alpha_height: outer as i32,
                factors: std::array::from_fn(|i| {
                    rows[(i / 3) * w..(i / 3 + 1) * w]
                        .iter()
                        .map(|p| p[i % 3])
                        .collect()
                }),
                alphas: [vec![start; outer], vec![1.0 - start; outer]],
                ..Default::default()
            }
        });
        Ok((result, transition))
    }
}
