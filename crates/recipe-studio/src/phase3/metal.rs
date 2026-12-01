// SPDX-License-Identifier: LicenseRef-Proprietary

//! 在 Metal 纹理采样器上融合两层流场，保留 UNORM 插值与半精度纹理舍入。

use super::{H, INPUT_H, INPUT_W, W, decode, encode, temporal::Field};
use crate::column_compensation_build::ColumnCompensationStorage;
use pano_contracts::ChannelOrder;
use pano_core::Result;
use pano_provider_host::{ImageSpan, parallel_for::parallel_for_each_row_mut};
use pano_provider_metal::objc_runtime::{
    PIXEL_FORMAT_BGRA8_UNORM, PIXEL_FORMAT_RGBA8_UNORM, PIXEL_FORMAT_RGBA16_FLOAT,
};
use pano_provider_metal::resource_cache::{
    MappedBuffer, TEXTURE_USAGE_SHADER_WRITE, TextureDescriptor,
};
use pano_provider_metal::{
    ComputeDispatch, MetalCommandBatch, MetalContext, MetalObject, MetalResourceCache,
    encode_compute,
};

const LIBRARY: &str = "studio.phase3";
const INPUT_PLANE: usize = INPUT_W * INPUT_H;
const CHROMA_SAMPLES: usize = 3 * 29 * 768;

pub(super) struct PackedEyes<'a> {
    pub inputs: [&'a [u16]; 4],
    pub previous: Option<[&'a [u16]; 2]>,
}

pub(super) struct Renderer {
    cache: MetalResourceCache,
    context: MetalContext,
    eye_bank: usize,
    pixels: Vec<[u16; 4]>,
}

impl Renderer {
    pub(super) fn new(context: &MetalContext) -> Result<Self> {
        context.add_library_from_source(
            LIBRARY,
            include_str!("../../shaders/phase3.metal"),
            true,
        )?;
        Ok(Self {
            cache: MetalResourceCache::new(context),
            context: context.clone(),
            eye_bank: 0,
            pixels: vec![[0; 4]; W * H],
        })
    }

    fn pipeline(&self, name: &str) -> Result<MetalObject> {
        self.context.compute_pipeline_in_library(LIBRARY, name)
    }

    fn eye_buffers(&mut self, bank: usize) -> Result<[MappedBuffer; 2]> {
        let [up, down] = [["up0", "down0"], ["up1", "down1"]][bank];
        let bytes = 3 * INPUT_PLANE * size_of::<u16>();
        Ok([
            self.cache.buffer(up, bytes)?,
            self.cache.buffer(down, bytes)?,
        ])
    }

    fn input_buffers(&mut self) -> Result<[MappedBuffer; 4]> {
        let [up, down] = self.eye_buffers(self.eye_bank)?;
        let bytes = INPUT_PLANE * size_of::<u16>();
        Ok([
            up,
            down,
            self.cache.buffer("maskUp", bytes)?,
            self.cache.buffer("maskDown", bytes)?,
        ])
    }

    pub(super) fn pack_eyes(
        &mut self,
        eyes: [MetalObject; 2],
        (w, h): (u32, u32),
        has_previous: bool,
    ) -> Result<PackedEyes<'_>> {
        // 约去公因数后，8K 接缝的每个输出样本恰好覆盖 4×4 个单位像素。
        fn ratio(input: u32, output: u32) -> (u32, u32) {
            let (mut a, mut b) = (input, output);
            while b != 0 {
                (a, b) = (b, a % b);
            }
            (input / a, output / a)
        }
        let (x, dx) = ratio(w, INPUT_W as u32);
        let (y, dy) = ratio(h, INPUT_H as u32);
        let scale = [x, y, dx, dy];
        let previous = has_previous
            .then(|| self.eye_buffers(self.eye_bank))
            .transpose()?;
        self.eye_bank ^= 1;
        let buffers = self.input_buffers()?;
        let pass = ComputeDispatch {
            pipeline: self.pipeline("phase3PackEyes")?,
            textures: &eyes,
            buffers: &buffers.map(|b| b.buffer),
            constants: scale.as_ptr().cast(),
            constants_size: size_of_val(&scale),
            width: INPUT_W,
            height: 2 * INPUT_H,
        };
        let batch = MetalCommandBatch::create(&self.context, Some("Phase 3 pack"))?;
        // SAFETY: 本帧输入纹理在返回前存活，四块输出分别容纳两眼 RGB 和遮罩。
        batch.append(|cb| unsafe { encode_compute(cb, &pass) }, true)?;
        let view = |b: MappedBuffer, len: usize| {
            // SAFETY: 本帧四个定长 shared 缓冲已写完。上一帧 RGB 属于另一组槽位，
            // 仅在连续帧时借出；返回切片的生命周期受 renderer 的独占借用约束。
            unsafe { std::slice::from_raw_parts(b.contents.cast::<u16>(), len) }
        };
        Ok(PackedEyes {
            inputs: std::array::from_fn(|i| {
                view(
                    buffers[i],
                    if i < 2 { 3 * INPUT_PLANE } else { INPUT_PLANE },
                )
            }),
            previous: previous.map(|pair| pair.map(|b| view(b, 3 * INPUT_PLANE))),
        })
    }

    pub(super) fn host_textures(
        &mut self,
        eyes: [&ImageSpan<'_>; 2],
    ) -> Result<([MetalObject; 2], MetalObject)> {
        let desc = eyes[0].descriptor;
        let (w, h) = (desc.width as usize, desc.height as usize);
        let fmt = if desc.channels == ChannelOrder::Bgra {
            PIXEL_FORMAT_BGRA8_UNORM
        } else {
            PIXEL_FORMAT_RGBA8_UNORM
        };
        let mut inputs = [std::ptr::null_mut(); 2];
        for ((dst, key), im) in inputs.iter_mut().zip(["up", "down"]).zip(eyes) {
            // SAFETY: stitch 已校验双目格式、行距、缓冲长度与尺寸。
            *dst = unsafe {
                self.cache
                    .upload_texture(key, w, h, fmt, im.data.as_ptr().cast(), im.row_stride)
            }?;
        }
        let output = self.cache.texture(
            "hostOutput",
            &TextureDescriptor {
                width: w,
                height: h,
                pixel_format: fmt,
                usage: TEXTURE_USAGE_SHADER_WRITE,
                ..Default::default()
            },
        )?;
        Ok((inputs, output))
    }

    fn half_texture(&mut self, key: &str, w: usize, h: usize) -> Result<MetalObject> {
        debug_assert!(self.pixels.len() >= w * h);
        // SAFETY: 复用的像素缓冲区已填好前 w × h 个连续 RGBA16F 像素。
        unsafe {
            self.cache.upload_texture(
                key,
                w,
                h,
                PIXEL_FORMAT_RGBA16_FLOAT,
                self.pixels.as_ptr().cast(),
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
            parallel_for_each_row_mut(&mut self.pixels, W, H, |y, row| {
                for (dst, v) in row.iter_mut().zip(&fields[y * W..]) {
                    *dst = lanes.map(|c| encode(v[c]));
                }
            });
            textures[i] = self.half_texture(key, W, H)?;
        }
        Ok(textures)
    }

    pub(super) fn chroma_input(&mut self, fields: &[MetalObject; 3]) -> Result<[&[u16]; 2]> {
        let [up, down, ma, mb] = self.input_buffers()?.map(|b| b.buffer);
        let bytes = CHROMA_SAMPLES * size_of::<u16>();
        let outputs = [
            self.cache.buffer("chromaUp", bytes)?,
            self.cache.buffer("chromaDown", bytes)?,
        ];
        let pass = ComputeDispatch {
            pipeline: self.pipeline("phase3Gather")?,
            textures: fields,
            buffers: &[up, down, ma, mb, outputs[0].buffer, outputs[1].buffer],
            width: 768,
            height: 2 * 29,
            ..Default::default()
        };
        let batch = MetalCommandBatch::create(&self.context, Some("Phase 3 chroma"))?;
        // SAFETY: 双目输入和输出分别使用独立槽位，GPU 完成后才把输出借给 Core ML。
        batch.append(|cb| unsafe { encode_compute(cb, &pass) }, true)?;
        Ok(outputs.map(|b| {
            // SAFETY: 同步 gather 写满每个 shared 输出，切片只在下次借用 renderer 前有效。
            unsafe { std::slice::from_raw_parts(b.contents.cast::<u16>(), CHROMA_SAMPLES) }
        }))
    }

    pub(super) fn blend(
        &mut self,
        eyes: [MetalObject; 2],
        dst: MetalObject,
        (w, h): (u32, u32),
        fields: &[MetalObject; 3],
        gains: Option<&[Vec<u16>; 2]>,
    ) -> Result<Option<ColumnCompensationStorage>> {
        let (w, h) = (w as usize, h as usize);
        let mut textures = Vec::with_capacity(8);
        textures.extend_from_slice(&eyes);
        textures.extend_from_slice(fields);
        for (eye, key) in ["gainUp", "gainDown"].into_iter().enumerate() {
            if let Some(g) = gains {
                parallel_for_each_row_mut(&mut self.pixels[..768 * 29], 768, 29, |y, row| {
                    for (i, v) in row.iter_mut().enumerate() {
                        let x = i as f32 * 0.25 - 0.375;
                        let a = (x.floor() as i32).rem_euclid(192) as usize;
                        let b = (a + 1) % 192;
                        v[3] = 0;
                        for (c, dst) in v.iter_mut().take(3).enumerate() {
                            let base = (c * 29 + y) * 192;
                            let left = decode(g[eye][base + a]);
                            let right = decode(g[eye][base + b]);
                            let value = (x - x.floor()).mul_add(right - left, left);
                            // Metal 写 RGBA16Float 纹理时向零截断，恰好半级的增益会影响最终 8 位取整。
                            let clipped = value.clamp(-16.0 / 255.0, 16.0 / 255.0);
                            let rounded = encode(clipped);
                            *dst = rounded - u16::from(decode(rounded).abs() > clipped.abs());
                        }
                    }
                });
                textures.push(self.half_texture(key, 768, 29)?);
            } else {
                textures.push(textures[4]);
            }
        }
        textures.push(dst);
        let params = [
            u32::from(gains.is_some()),
            ((h as f64 * 0.38021).round_ties_even() as u32).max(1),
            crate::oq101_configuration::phase3_transition_rows(h) as u32,
            0,
        ];
        let edges = self
            .cache
            .buffer("transition", if gains.is_some() { w * 2 * 16 } else { 16 })?;
        let dispatch = ComputeDispatch {
            pipeline: self.pipeline("phase3Blend")?,
            textures: &textures,
            constants: params.as_ptr().cast(),
            constants_size: size_of_val(&params),
            buffers: &[],
            width: w,
            height: h,
        };
        let batch = MetalCommandBatch::create(&self.context, Some("Phase 3 fusion"))?;
        let dimensions = [w as u32, h as u32, params[1], params[2]];
        let edge_dispatch = ComputeDispatch {
            pipeline: self.pipeline("phase3Edges")?,
            textures: &textures[4..7],
            constants: dimensions.as_ptr().cast(),
            constants_size: size_of_val(&dimensions),
            buffers: &[edges.buffer],
            width: w,
            height: 2,
        };
        batch.append(
            |cb| {
                // SAFETY: 输入和目标纹理在同步调用期间存活，其他资源由 cache 持有。
                unsafe { encode_compute(cb, &dispatch) }?;
                if gains.is_some() {
                    // SAFETY: 已分配上下两行，每行 w 个 float4；各资源跨本次同步派发保持存活。
                    unsafe { encode_compute(cb, &edge_dispatch) }?;
                }
                Ok(())
            },
            true,
        )?;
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
        Ok(transition)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pano_contracts::{ImageDescriptor, SampleType};

    #[test]
    fn pack_preserves_fractional_coverage_masks_and_even_rounding() -> Result<()> {
        let context = MetalContext::new();
        context.initialize("", true)?;
        let mut renderer = Renderer::new(&context)?;
        // 每个输出样本覆盖 2.5 列、2 行；两端共用的源列各占半个像素。
        let descriptor = ImageDescriptor {
            width: 4800,
            height: 384,
            channels: ChannelOrder::Rgba,
            sample: SampleType::Unorm8,
            bits_per_sample: 8,
            has_alpha: true,
            ..Default::default()
        };
        let row_stride = descriptor.width as usize * 4 + 16;
        let eye = |first_alpha| {
            let mut data = vec![0; descriptor.height as usize * row_stride];
            for y in 0..2 {
                for (x, blue) in [0, 10, 100, 20, 30].into_iter().enumerate() {
                    let start = y * row_stride + x * 4;
                    data[start..start + 4].copy_from_slice(&[
                        10 + y as u8,
                        11 + y as u8,
                        blue,
                        if x == 0 { first_alpha } else { 129 },
                    ]);
                }
            }
            data
        };
        let eyes = [eye(128), eye(0)];
        let spans = eyes.each_ref().map(|data| ImageSpan {
            data,
            row_stride,
            descriptor,
        });
        let (textures, _) = renderer.host_textures(spans.each_ref())?;
        let packed = renderer.pack_eyes(textures, (descriptor.width, descriptor.height), false)?;
        let [up, down, ma, mb] = packed.inputs;
        let pixel = |rgb: &[u16], x| [0, 1, 2].map(|c| decode(rgb[c * INPUT_PLANE + x]));
        assert_eq!(pixel(up, 0), [10., 12., 24.]);
        assert_eq!(pixel(down, 0), [0.; 3]);
        for rgb in [up, down] {
            assert_eq!(pixel(rgb, 1), [10., 12., 40.]);
        }
        for mask in [ma, mb] {
            assert_eq!(mask[..2], [0, encode(1.)]);
        }
        Ok(())
    }
}
