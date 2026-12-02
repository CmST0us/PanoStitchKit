// SPDX-License-Identifier: LicenseRef-Proprietary

//! Metal 传统接缝融合加速器。
//!
//! 在 Apple 平台上使用 Metal compute 着色器加速：
//! - AB low 图像准备（下采样与高斯滤波）
//! - 曝光直方图前置预计算与遮罩生成
//! - 逐列颜色统计
//! - 曝光补偿应用
//! - 动态 alpha 覆盖边界扫描
//! - 非 AI 多频段接缝融合（`pisBlend`）

use core::ffi::c_void;
use std::sync::{Arc, Mutex};

use pano_contracts::{ChannelOrder, ImageSurface, SampleType};
#[cfg(target_vendor = "apple")]
use pano_contracts::{ImageDescriptor, Rect};
use pano_core::{Error, ErrorCode, Result, Status, domain};
use pano_provider_host::{ImageBuffer, ImageSpan, WarpedMaskBoundaries};
use pano_provider_metal::objc_runtime::PIXEL_FORMAT_RGBA8_UNORM;
use pano_provider_metal::resource_cache::{
    STORAGE_MODE_PRIVATE, TEXTURE_USAGE_SHADER_READ, TEXTURE_USAGE_SHADER_WRITE, TextureDescriptor,
};
use pano_provider_metal::{
    AutoreleasePool, ComputeDispatch, METAL_DOMAIN, MappedBuffer, MetalCommandBatch, MetalContext,
    MetalObject, MetalResourceCache, MetalResourcePool, encode_compute,
};
use pano_recipe_studio::ab_sun_glare::{
    AbLowImagePair, AbLowImagePreparing, prepare_ab_low_images,
};
use pano_recipe_studio::exposure_field::{
    ExposureColumnStatistics, ExposureGainField, ExposureHistogramColumnStatistics,
    ExposureHistogramPrepass, ExposureHistogramPrepassOptions, ExposureStatisticsComputing,
    ExposureStatisticsOptions, MaskView, compute_exposure_column_statistics,
    compute_exposure_histogram_prepass,
};
use pano_recipe_studio::flow_stitch::{
    FlowSeamBlending, FlowSeamComposition, FlowSeamStitchResult, FlowStitchOptions,
    stitch_flow_seams,
};
#[cfg(target_vendor = "apple")]
use pano_recipe_studio::optical_flow::{
    BidirectionalFlow, FlowWarpedPair, warp_flow_aligned_pair_with_flow,
};

#[cfg(target_vendor = "apple")]
#[link(name = "MetalPerformanceShaders", kind = "framework")]
unsafe extern "C" {}

const SOURCE: &str = include_str!("../shaders/metal_blend.metal");

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct Params {
    w: u32,
    h: u32,
    step: i32,
    red: u32,
    eye: u32,
    device_type: i32,
    threshold: f32,
    valid_difference: f32,
    masked_difference: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct ColumnConfig {
    upper_height: i32,
    lower_height: i32,
    histogram_override: u32,
}

fn supported(image: &ImageSpan<'_>) -> bool {
    image.validate().is_ok()
        && image.descriptor.sample == SampleType::Unorm8
        && image.descriptor.bits_per_sample == 8
        && image.descriptor.has_alpha
        && (image.descriptor.channels == ChannelOrder::Rgba
            || image.descriptor.channels == ChannelOrder::Bgra)
        && image.descriptor.width <= 16384
        && image.descriptor.height <= 16384
}

#[cfg(target_vendor = "apple")]
fn texture_upload_rows<T: Copy>(
    data: &[T],
    row_stride: usize,
    width: usize,
    height: usize,
    channels: usize,
) -> (std::borrow::Cow<'_, [T]>, usize) {
    use std::borrow::Cow;

    let tight = width * channels;
    // Metal requires bytesPerRow to be a whole number of pixels. Host spans
    // also permit padding after a partial pixel and no padding on the last row.
    if height == 1 {
        return (Cow::Borrowed(data), tight * size_of::<T>());
    }
    if row_stride % channels == 0 {
        return (Cow::Borrowed(data), row_stride * size_of::<T>());
    }
    let mut packed = Vec::with_capacity(tight * height);
    for row in data.chunks(row_stride).take(height) {
        packed.extend_from_slice(&row[..tight]);
    }
    (Cow::Owned(packed), tight * size_of::<T>())
}

#[cfg(target_vendor = "apple")]
fn sampled_eye_texture(
    device: Option<MetalObject>,
    cache: &mut MetalResourceCache,
    slot: &str,
    eye: &ImageSpan<'_>,
) -> Result<MetalObject> {
    let w = eye.descriptor.width as usize;
    let h = eye.descriptor.height as usize;
    if let Some(device) = device
        && let Some(bytes) = eye.row_stride.checked_mul(h)
        && bytes <= eye.data.len()
    {
        // SAFETY: only shader reads are permitted. The synchronous caller holds the
        // source mapping and autorelease pool until its command buffer completes.
        if let Some(texture) = unsafe {
            borrowed_linear_texture(
                device,
                eye.data.as_ptr().cast(),
                bytes,
                eye.row_stride,
                [w, h],
                TEXTURE_USAGE_SHADER_READ,
            )
        } {
            // SAFETY: the texture's +1 reference is transferred to the caller's pool.
            return Ok(unsafe {
                pano_objc::msg_send(texture.into_raw(), pano_objc::sel!("autorelease"), ())
            });
        }
    }
    let (data, stride) = texture_upload_rows(eye.data, eye.row_stride, w, h, 4);
    // SAFETY: supported spans have four 8-bit channels and the packed stride covers each row.
    unsafe {
        cache.upload_texture(
            slot,
            w,
            h,
            PIXEL_FORMAT_RGBA8_UNORM,
            data.as_ptr().cast(),
            stride,
        )
    }
}

/// Construct a linear RGBA8 texture if the byte range and stride satisfy Metal's alignment.
///
/// # Safety
///
/// The full byte range must remain live through GPU completion. Write targets must be
/// exclusively accessible to the GPU. The device is live and an autorelease pool is active.
#[cfg(target_vendor = "apple")]
unsafe fn borrowed_linear_texture(
    device: MetalObject,
    data: *const c_void,
    bytes: usize,
    stride: usize,
    [width, height]: [usize; 2],
    usage: usize,
) -> Option<pano_objc::Id> {
    use pano_objc::{Bool, Class, Id, RawId, msg_send, sel};
    use pano_provider_metal::resource_cache::STORAGE_MODE_SHARED;

    let format = PIXEL_FORMAT_RGBA8_UNORM;
    // SAFETY: the device is live, the selector takes an MTLPixelFormat and returns NSUInteger.
    let alignment: usize = unsafe {
        msg_send(
            device.cast(),
            sel!("minimumLinearTextureAlignmentForPixelFormat:"),
            (format,),
        )
    };
    if alignment == 0 || stride % alignment != 0 {
        return None;
    }
    // SAFETY: the caller keeps the byte range alive for the duration of GPU access.
    let buffer = unsafe { pano_provider_metal::borrow_shared_buffer(device, data, bytes) };
    if buffer.is_null() {
        return None;
    }
    let class = Class::get(c"MTLTextureDescriptor")?;
    // SAFETY: standard 2D texture descriptor selectors. The caller supplies the full
    // storage for a buffer-backed RGBA8 texture using the validated byte stride.
    unsafe {
        let descriptor: RawId = class.send(
            sel!("texture2DDescriptorWithPixelFormat:width:height:mipmapped:"),
            (format, width, height, Bool::from(false)),
        );
        if descriptor.is_null() {
            return None;
        }
        msg_send::<(), _>(descriptor, sel!("setStorageMode:"), (STORAGE_MODE_SHARED,));
        msg_send::<(), _>(descriptor, sel!("setUsage:"), (usage,));
        Id::from_retained(msg_send(
            buffer.cast(),
            sel!("newTextureWithDescriptor:offset:bytesPerRow:"),
            (descriptor, 0_usize, stride),
        ))
    }
}

#[cfg(target_vendor = "apple")]
fn render_eye_pair(
    command: MetalObject,
    pipeline: MetalObject,
    inputs: &[MetalObject],
    outputs: &[MetalObject; 2],
    constants: &[f32],
    thresholds: Option<MetalObject>,
) -> Status {
    use pano_objc::{msg_send, sel};
    // SAFETY: the synchronous caller retains the pipeline and textures from the command's device.
    unsafe {
        let pass = pano_provider_metal::make_color_render_pass(outputs)?;
        let encoder: pano_objc::RawId = msg_send(
            command.cast(),
            sel!("renderCommandEncoderWithDescriptor:"),
            (pass,),
        );
        if encoder.is_null() {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::IoError,
                "could not create eye-pair render encoder",
            ));
        }
        msg_send::<(), _>(encoder, sel!("setRenderPipelineState:"), (pipeline,));
        for (index, &texture) in inputs.iter().enumerate() {
            msg_send::<(), _>(
                encoder,
                sel!("setFragmentTexture:atIndex:"),
                (texture, index),
            );
        }
        if !constants.is_empty() {
            msg_send::<(), _>(
                encoder,
                sel!("setFragmentBytes:length:atIndex:"),
                (
                    constants.as_ptr().cast::<c_void>(),
                    size_of_val(constants),
                    0_usize,
                ),
            );
        }
        if let Some(buffer) = thresholds {
            msg_send::<(), _>(
                encoder,
                sel!("setFragmentBuffer:offset:atIndex:"),
                (buffer, 0_usize, 1_usize),
            );
        }
        msg_send::<(), _>(
            encoder,
            sel!("drawPrimitives:vertexStart:vertexCount:"),
            (
                pano_provider_metal::render_pass::PRIMITIVE_TYPE_TRIANGLE,
                0_usize,
                6_usize,
            ),
        );
        msg_send::<(), _>(encoder, sel!("endEncoding"), ());
    }
    Ok(())
}

fn run_command(
    context: &MetalContext,
    label: &'static str,
    encode: impl FnOnce(MetalObject) -> Status,
) -> Status {
    let batch = MetalCommandBatch::create(context, Some(label))?;
    if !batch.append(encode, true)? {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::InternalError,
            "新建的 Metal 命令批拒绝了编码",
        ));
    }
    Ok(())
}

fn dispatch_compute_named(
    context: &MetalContext,
    cmd: MetalObject,
    name: &str,
    params: &Params,
    buffers: &[MetalObject],
    dispatch_height: Option<usize>,
) -> Status {
    let pipeline = context.compute_pipeline(name)?;
    let d = ComputeDispatch {
        pipeline,
        textures: &[],
        constants: core::ptr::from_ref(params).cast::<c_void>(),
        constants_size: core::mem::size_of::<Params>(),
        width: params.w as usize,
        height: dispatch_height.unwrap_or(params.h as usize),
        buffers,
    };
    // SAFETY: cmd 与 pipeline 均有效存活，buffers 与 constants 匹配。
    unsafe { encode_compute(cmd, &d) }
}

/// Metal 传统接缝多频段加速器。
pub struct MetalBlend {
    context: MetalContext,
    cache: Option<MetalResourceCache>,
    #[cfg(target_vendor = "apple")]
    convolution: Option<pano_objc::Id>,
    #[cfg(target_vendor = "apple")]
    warp_pipeline: MetalObject,
    #[cfg(target_vendor = "apple")]
    ai_warp_pipeline: MetalObject,
    #[cfg(target_vendor = "apple")]
    low_resize_pipeline: MetalObject,
    #[cfg(target_vendor = "apple")]
    low_gaussian_pipeline: MetalObject,
}

// SAFETY: MetalBlend 内部在调用前由互斥锁保护，无跨线程数据竞争。
unsafe impl Send for MetalBlend {}

impl MetalBlend {
    /// 初始化 Metal 上下文与着色器管线。
    ///
    /// # Errors
    ///
    /// 当 Metal 设备初始化失败或管线库构建失败时返回错误。
    pub fn initialize(&mut self) -> Result<()> {
        self.context.initialize(SOURCE, false)?;
        let mut cache = MetalResourceCache::new(&self.context);

        // 预分配 256 个实数的归一化表
        let norm = cache.buffer("normalization", 256 * 4)?;
        // SAFETY: normalization 缓冲容量为 256 * 4 字节，由 shared 内存支持。
        let norm_slice =
            unsafe { core::slice::from_raw_parts_mut(norm.contents.cast::<f32>(), 256) };
        for (i, v) in norm_slice.iter_mut().enumerate() {
            *v = i as f32 / 255.0;
        }

        for name in [
            "pisPackBlendEyes",
            "pisBlend",
            "pisCompensate",
            "pisBounds",
            "pisHistogram",
            "pisColorStatistics",
        ] {
            self.context.compute_pipeline(name)?;
        }

        #[cfg(target_vendor = "apple")]
        {
            // The render passes use interpolated fragment UVs and normalized texture filtering.
            self.context.add_library_from_source(
                "warp",
                include_str!("../shaders/metal_warp.metal"),
                true,
            )?;
            let eye_pipeline = |fragment: &str| {
                self.context
                    .render_pipeline(&pano_provider_metal::RenderPipelineRequest {
                        cache_name: fragment.to_owned(),
                        vertex_function: "pisWarpVertex".into(),
                        fragment_function: fragment.to_owned(),
                        color_formats: vec![PIXEL_FORMAT_RGBA8_UNORM; 2],
                        library_name: "warp".into(),
                    })
            };
            self.warp_pipeline = eye_pipeline("pisWarp")?;
            self.ai_warp_pipeline = eye_pipeline("pisAiWarp")?;
            self.low_resize_pipeline = eye_pipeline("pisLowResize")?;
            self.low_gaussian_pipeline = eye_pipeline("pisLowGaussian")?;
            use pano_objc::{Class, sel};
            let unavailable = || {
                Error::new(
                    domain::PLATFORM,
                    ErrorCode::Unsupported,
                    "MPSImageConvolution unavailable",
                )
            };
            let class = Class::get(c"MPSImageConvolution").ok_or_else(unavailable)?;
            // SAFETY: the device belongs to this context and the 5×5 weights have static storage.
            let kernel = unsafe {
                class.alloc_init(
                    sel!("initWithDevice:kernelWidth:kernelHeight:weights:"),
                    (
                        self.context.device(),
                        5_usize,
                        5_usize,
                        pano_recipe_studio::multiband::DJI_GAUSSIAN_5X5.as_ptr(),
                    ),
                )
            }
            .ok_or_else(unavailable)?;
            // SAFETY: 1 is MPSImageEdgeModeClamp.
            unsafe { kernel.send::<(), _>(sel!("setEdgeMode:"), (1_usize,)) };
            self.convolution = Some(kernel);
        }

        self.cache = Some(cache);
        Ok(())
    }

    fn upload(&mut self, slot: &str, image: &ImageSpan<'_>) -> Result<MappedBuffer> {
        let row_bytes = image.descriptor.width as usize * 4;
        let total_bytes = row_bytes * image.descriptor.height as usize;
        let cache = self.cache.as_mut().ok_or_else(|| {
            Error::new(
                domain::PLATFORM,
                ErrorCode::NotReady,
                "Metal cache uninitialized",
            )
        })?;
        let buf = cache.buffer(slot, total_bytes)?;
        // SAFETY: buf.contents 指向至少 total_bytes 个已分配 shared 字节。
        let dst =
            unsafe { core::slice::from_raw_parts_mut(buf.contents.cast::<u8>(), total_bytes) };

        if image.row_stride == row_bytes {
            dst.copy_from_slice(&image.data[..total_bytes]);
        } else {
            for y in 0..image.descriptor.height as usize {
                let row = image.row(y);
                let start = y * row_bytes;
                dst[start..start + row_bytes].copy_from_slice(&row[..row_bytes]);
            }
        }
        Ok(buf)
    }

    fn run(
        &mut self,
        upper: &ImageSpan<'_>,
        lower: &ImageSpan<'_>,
        bounds: Option<&WarpedMaskBoundaries>,
        gains: Option<&ExposureGainField>,
        threshold: f32,
        band_step: i32,
    ) -> Result<FlowSeamComposition> {
        for image in [upper, lower] {
            image.validate()?;
            if image.descriptor.sample != SampleType::Unorm8
                || image.descriptor.bits_per_sample != 8
                || !image.descriptor.has_alpha
                || (image.descriptor.channels != ChannelOrder::Rgba
                    && image.descriptor.channels != ChannelOrder::Bgra)
            {
                return Err(Error::new(
                    domain::PLATFORM,
                    ErrorCode::Unsupported,
                    "Metal traditional multiband requires RGBA8/BGRA8",
                ));
            }
        }

        let w = upper.descriptor.width;
        let h = upper.descriptor.height;
        if w != lower.descriptor.width
            || h != lower.descriptor.height
            || upper.descriptor.channels != lower.descriptor.channels
            || band_step <= 0
            || w > 16384
            || h > 16384
            || !threshold.is_finite()
            || !(0.0..=1.0).contains(&threshold)
            || bounds.is_some_and(|b| {
                b.first_image_last_valid_row.len() != w as usize
                    || b.second_image_first_valid_row.len() != w as usize
            })
        {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "Invalid Metal traditional multiband geometry",
            ));
        }

        let _pool = AutoreleasePool::new();
        let buf_a = self.upload("upper", upper)?;
        let buf_b = self.upload("lower", lower)?;

        let cache = self.cache.as_mut().ok_or_else(|| {
            Error::new(
                domain::PLATFORM,
                ErrorCode::NotReady,
                "Metal cache uninitialized",
            )
        })?;

        let pixels = w as usize * h as usize;
        let last_buf = cache.buffer("last", w as usize * 4)?;
        let first_buf = cache.buffer("first", w as usize * 4)?;
        let result_buf = cache.buffer("out", pixels * 4)?;
        let norm_buf = cache.buffer("normalization", 256 * 4)?;

        if let Some(b) = bounds {
            // SAFETY: last_buf 拥有 w 个 i32 容量。
            let last_slice = unsafe {
                core::slice::from_raw_parts_mut(last_buf.contents.cast::<i32>(), w as usize)
            };
            last_slice.copy_from_slice(&b.first_image_last_valid_row);
            // SAFETY: first_buf 拥有 w 个 i32 容量。
            let first_slice = unsafe {
                core::slice::from_raw_parts_mut(first_buf.contents.cast::<i32>(), w as usize)
            };
            first_slice.copy_from_slice(&b.second_image_first_valid_row);
        }

        let mut p = Params {
            w,
            h,
            step: band_step,
            red: if upper.descriptor.channels == ChannelOrder::Bgra {
                2
            } else {
                0
            },
            eye: 0,
            device_type: 0,
            threshold,
            valid_difference: 0.22,
            masked_difference: 0.18,
        };

        let mut gain_buf_opt = None;
        let mut alpha_buf_opt = None;
        if let Some(g) = gains {
            let gain_buf = cache.buffer("gains", w as usize * 16 * 2)?;
            let alpha_buf = cache.buffer("alphas", h as usize * 4 * 2)?;
            // SAFETY: gain_buf 容纳 2 * w 个 ExposureGain (16 字节)。
            let g_slice = unsafe {
                core::slice::from_raw_parts_mut(gain_buf.contents.cast::<f32>(), w as usize * 8)
            };
            for x in 0..w as usize {
                let u = &g.upper[x];
                g_slice[x * 4] = u.y_gain;
                g_slice[x * 4 + 1] = u.cr_gain;
                g_slice[x * 4 + 2] = u.cb_gain;
                g_slice[x * 4 + 3] = u.mean_gray;

                let l = &g.lower[x];
                let base = w as usize * 4 + x * 4;
                g_slice[base] = l.y_gain;
                g_slice[base + 1] = l.cr_gain;
                g_slice[base + 2] = l.cb_gain;
                g_slice[base + 3] = l.mean_gray;
            }

            // SAFETY: alpha_buf 容纳 2 * h 个 float。
            let a_slice = unsafe {
                core::slice::from_raw_parts_mut(alpha_buf.contents.cast::<f32>(), h as usize * 2)
            };
            for y in 0..h as usize {
                a_slice[y] = if g.upper_vertical_alpha.is_empty() {
                    1.0
                } else {
                    g.upper_vertical_alpha[y]
                };
                a_slice[h as usize + y] = if g.lower_vertical_alpha.is_empty() {
                    1.0
                } else {
                    g.lower_vertical_alpha[y]
                };
            }

            p.device_type = g.device_type;
            gain_buf_opt = Some(gain_buf);
            alpha_buf_opt = Some(alpha_buf);
        }

        let desc = TextureDescriptor {
            width: w as usize,
            height: h as usize,
            pixel_format: PIXEL_FORMAT_RGBA8_UNORM,
            usage: TEXTURE_USAGE_SHADER_READ | TEXTURE_USAGE_SHADER_WRITE,
            storage_mode: STORAGE_MODE_PRIVATE,
        };
        let eyes = [
            cache.texture("blend-upper", &desc)?,
            cache.texture("blend-lower", &desc)?,
        ];
        let low = [
            cache.texture("lowpass-upper", &desc)?,
            cache.texture("lowpass-lower", &desc)?,
        ];

        let context = &self.context;
        run_command(context, "PISFlowAB multiband", |cmd| {
            if let (Some(gb), Some(ab)) = (gain_buf_opt, alpha_buf_opt) {
                let ca = [buf_a.buffer, gb.buffer, ab.buffer, norm_buf.buffer];
                let cb = [buf_b.buffer, gb.buffer, ab.buffer, norm_buf.buffer];

                dispatch_compute_named(context, cmd, "pisCompensate", &p, &ca, None)?;
                p.eye = 1;
                dispatch_compute_named(context, cmd, "pisCompensate", &p, &cb, None)?;
                p.eye = 0;
            }

            if bounds.is_none() {
                let scan = [
                    buf_a.buffer,
                    buf_b.buffer,
                    last_buf.buffer,
                    first_buf.buffer,
                    norm_buf.buffer,
                ];
                dispatch_compute_named(context, cmd, "pisBounds", &p, &scan, Some(1))?;
            }

            let blend_buffers = [
                buf_a.buffer,
                buf_b.buffer,
                last_buf.buffer,
                first_buf.buffer,
                result_buf.buffer,
                norm_buf.buffer,
            ];
            let pack = ComputeDispatch {
                pipeline: context.compute_pipeline("pisPackBlendEyes")?,
                textures: &eyes,
                constants: core::ptr::from_ref(&p).cast(),
                constants_size: size_of::<Params>(),
                buffers: &[buf_a.buffer, buf_b.buffer],
                width: w as usize,
                height: h as usize,
            };
            // SAFETY: cache owns both buffers and the matching writable RGBA8 textures.
            unsafe { encode_compute(cmd, &pack)? };
            #[cfg(target_vendor = "apple")]
            {
                let kernel = self.convolution.as_ref().ok_or_else(|| {
                    Error::new(
                        domain::PLATFORM,
                        ErrorCode::NotReady,
                        "missing MPS convolution",
                    )
                })?;
                for (input, output) in eyes.into_iter().zip(low) {
                    // SAFETY: the two textures have matching geometry and belong to the command buffer's device.
                    unsafe {
                        kernel.send::<(), _>(
                            pano_objc::sel!(
                                "encodeToCommandBuffer:sourceTexture:destinationTexture:"
                            ),
                            (cmd, input, output),
                        )
                    };
                }
            }
            let blend = ComputeDispatch {
                pipeline: context.compute_pipeline("pisBlend")?,
                textures: &low,
                buffers: &blend_buffers,
                ..pack
            };
            // SAFETY: the two filtered textures are produced earlier in this command buffer.
            unsafe { encode_compute(cmd, &blend)? };
            Ok(())
        })?;

        let mut output = ImageBuffer::allocate(upper.descriptor)?;
        // SAFETY: result_buf 拥有 pixels * 4 字节，output.pixels 也拥有同样大小。
        let res_slice =
            unsafe { core::slice::from_raw_parts(result_buf.contents.cast::<u8>(), pixels * 4) };
        output.pixels.copy_from_slice(res_slice);

        let mut boundaries = WarpedMaskBoundaries::default();
        // SAFETY: last_buf 包含 w 个 i32。
        let last_slice =
            unsafe { core::slice::from_raw_parts(last_buf.contents.cast::<i32>(), w as usize) };
        // SAFETY: first_buf 包含 w 个 i32。
        let first_slice =
            unsafe { core::slice::from_raw_parts(first_buf.contents.cast::<i32>(), w as usize) };
        boundaries.first_image_last_valid_row = last_slice.to_vec();
        boundaries.second_image_first_valid_row = first_slice.to_vec();

        Ok(FlowSeamComposition {
            seam: output,
            boundaries,
        })
    }
}

impl FlowSeamBlending for MetalBlend {
    fn low_image_preparer(&mut self) -> Option<&mut dyn AbLowImagePreparing> {
        Some(self)
    }

    #[cfg(target_vendor = "apple")]
    fn warp(
        &mut self,
        upper: &ImageSpan<'_>,
        lower: &ImageSpan<'_>,
        flow: &BidirectionalFlow,
    ) -> Result<FlowWarpedPair> {
        let grid = flow.alignment_grid.span();
        if grid.width == flow.computation_width
            && grid.height == flow.computation_height
            && let Some(pair) = self.render_warp(
                upper,
                lower,
                grid,
                [flow.flow_scale_w, flow.flow_scale_h],
                None,
            )?
        {
            return Ok(pair);
        }
        warp_flow_aligned_pair_with_flow(upper, lower, flow)
    }

    fn exposure_statistics_computer(&mut self) -> Option<&mut dyn ExposureStatisticsComputing> {
        Some(self)
    }

    fn multiband(
        &mut self,
        upper: &ImageSpan<'_>,
        lower: &ImageSpan<'_>,
        bounds: &WarpedMaskBoundaries,
        band_step: i32,
    ) -> Result<ImageBuffer> {
        let res = self.run(upper, lower, Some(bounds), None, 0.5, band_step)?;
        Ok(res.seam)
    }

    fn compose(
        &mut self,
        upper: &ImageSpan<'_>,
        lower: &ImageSpan<'_>,
        gains: Option<&ExposureGainField>,
        coverage_threshold: f32,
        band_step: i32,
    ) -> Result<FlowSeamComposition> {
        self.run(upper, lower, None, gains, coverage_threshold, band_step)
    }
}

#[cfg(target_vendor = "apple")]
impl MetalBlend {
    fn ai_warp_thresholds(
        &mut self,
        upper: &ImageSpan<'_>,
        lower: &ImageSpan<'_>,
    ) -> Result<Vec<f32>> {
        if !supported(upper)
            || !supported(lower)
            || upper.descriptor.width != lower.descriptor.width
            || upper.descriptor.height != lower.descriptor.height
            || upper.descriptor.channels != lower.descriptor.channels
        {
            return pano_recipe_studio::ai_flow::calculate_ai_flow_thresholds(upper, lower);
        }
        let _pool = AutoreleasePool::new();
        let width = upper.descriptor.width as usize;
        let cache = self.cache.as_mut().ok_or_else(|| {
            Error::new(
                domain::PLATFORM,
                ErrorCode::NotReady,
                "Metal cache uninitialized",
            )
        })?;
        let device = Some(self.context.device());
        let textures = [
            sampled_eye_texture(device, cache, "warp-source-upper", upper)?,
            sampled_eye_texture(device, cache, "warp-source-lower", lower)?,
        ];
        let limits = cache.buffer("ai-warp-thresholds", width * size_of::<f32>())?;
        let pipeline = self
            .context
            .compute_pipeline_in_library("warp", "pisAiWarpThresholds")?;
        run_command(&self.context, "PISFlowAi warp thresholds", |cmd| {
            let dispatch = ComputeDispatch {
                pipeline,
                textures: &textures,
                buffers: &[limits.buffer],
                width,
                height: 1,
                ..Default::default()
            };
            // SAFETY: both input textures and the width-element output buffer belong to the command's device.
            unsafe { encode_compute(cmd, &dispatch) }
        })?;
        // SAFETY: the completed dispatch initialized every output float in this shared buffer.
        Ok(unsafe { std::slice::from_raw_parts(limits.contents.cast::<f32>(), width) }.to_vec())
    }

    fn render_warp(
        &mut self,
        upper: &ImageSpan<'_>,
        lower: &ImageSpan<'_>,
        grid: pano_provider_host::FlowSpan<'_>,
        scale: [f32; 2],
        thresholds: Option<&[f32]>,
    ) -> Result<Option<FlowWarpedPair>> {
        if !supported(upper)
            || !supported(lower)
            || grid.validate().is_err()
            || upper.descriptor.width != lower.descriptor.width
            || upper.descriptor.height != lower.descriptor.height
            || upper.descriptor.channels != lower.descriptor.channels
            || grid.width > 16384
            || grid.height > 16384
            || !scale[0].is_finite()
            || !scale[1].is_finite()
            || scale[0] <= 0.0
            || scale[1] <= 0.0
        {
            return Ok(None);
        }

        let safe_mag = f32::MAX / 16.0 / (1.0_f32).max(scale[0].max(scale[1]));
        let row_elems = grid.width * 2;
        for y in 0..grid.height {
            let row = &grid.row(y)[..row_elems];
            for &val in row {
                if !val.is_finite() || val.abs() > safe_mag {
                    return Ok(None);
                }
            }
        }

        let _pool = AutoreleasePool::new();
        let w = upper.descriptor.width;
        let h = upper.descriptor.height;
        let cache = self.cache.as_mut().ok_or_else(|| {
            Error::new(
                domain::PLATFORM,
                ErrorCode::NotReady,
                "Metal cache uninitialized",
            )
        })?;
        let texture_desc = TextureDescriptor {
            width: w as usize,
            height: h as usize,
            pixel_format: PIXEL_FORMAT_RGBA8_UNORM,
            usage: pano_provider_metal::resource_cache::TEXTURE_USAGE_RENDER_TARGET,
            ..TextureDescriptor::default()
        };
        // Preserve the input byte order: both textures are sampled and stored
        // component-wise, so the same pipeline serves RGBA and BGRA spans.
        // SAFETY: the validated spans include every pixel and may have padded rows.
        let textures = unsafe {
            let grid_texture = {
                let (data, stride) =
                    texture_upload_rows(grid.values, grid.row_stride, grid.width, grid.height, 2);
                cache.upload_texture(
                    "warp-grid",
                    grid.width,
                    grid.height,
                    pano_provider_metal::objc_runtime::PIXEL_FORMAT_RG32_FLOAT,
                    data.as_ptr().cast(),
                    stride,
                )?
            };
            let device = thresholds.map(|_| self.context.device());
            [
                grid_texture,
                sampled_eye_texture(device, cache, "warp-source-upper", upper)?,
                sampled_eye_texture(device, cache, "warp-source-lower", lower)?,
            ]
        };
        let descriptor = ImageDescriptor {
            width: w,
            height: h,
            sample: SampleType::Unorm8,
            channels: upper.descriptor.channels,
            bits_per_sample: 8,
            has_alpha: true,
            valid_region: Rect {
                x: 0,
                y: 0,
                width: w,
                height: h,
            },
            color: upper.descriptor.color,
        };

        let mut out_upper = ImageBuffer::allocate(descriptor)?;
        let mut out_lower = ImageBuffer::allocate(descriptor)?;
        let borrowed = if thresholds.is_some() {
            // SAFETY: both owned images are inaccessible to the CPU until the synchronous
            // command below completes. The retained texture handles live through that command.
            [&mut out_upper, &mut out_lower].map(|eye| unsafe {
                borrowed_linear_texture(
                    self.context.device(),
                    eye.pixels.as_mut_ptr().cast(),
                    eye.pixels.len(),
                    eye.row_stride,
                    [w as usize, h as usize],
                    pano_provider_metal::resource_cache::TEXTURE_USAGE_RENDER_TARGET,
                )
            })
        } else {
            [None, None]
        };
        let mut target = |eye: usize, name: &str| -> Result<MetalObject> {
            match &borrowed[eye] {
                Some(texture) => Ok(texture.as_ptr().cast()),
                None => cache.texture(name, &texture_desc),
            }
        };
        let outputs = [target(0, "warp-upper")?, target(1, "warp-lower")?];
        let (pipeline, limits) = if let Some(thresholds) = thresholds {
            let buffer = cache.buffer("ai-warp-thresholds", size_of_val(thresholds))?;
            // SAFETY: the shared buffer holds all thresholds and is idle between synchronous calls.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    thresholds.as_ptr(),
                    buffer.contents.cast::<f32>(),
                    thresholds.len(),
                );
            }
            (self.ai_warp_pipeline, Some(buffer.buffer))
        } else {
            (self.warp_pipeline, None)
        };
        run_command(&self.context, "PISFlow warp", |cmd| {
            render_eye_pair(cmd, pipeline, &textures, &outputs, &scale, limits)
        })?;

        for ((texture, direct), image) in outputs
            .into_iter()
            .zip(borrowed)
            .zip([&mut out_upper, &mut out_lower])
        {
            if direct.is_some() {
                continue;
            }
            // SAFETY: the completed render pass wrote shared four-channel 8-bit textures.
            unsafe {
                pano_provider_metal::transfer::read_back_rgba8(
                    texture,
                    w as usize,
                    h as usize,
                    &mut image.pixels,
                    image.row_stride,
                )?;
            }
        }
        Ok(Some(FlowWarpedPair {
            upper: out_upper,
            lower: out_lower,
        }))
    }
}

impl AbLowImagePreparing for MetalBlend {
    #[cfg(not(target_vendor = "apple"))]
    fn prepare_low(
        &mut self,
        upper: ImageSpan<'_>,
        lower: ImageSpan<'_>,
        width: usize,
        height: usize,
    ) -> Result<AbLowImagePair> {
        prepare_ab_low_images(upper, lower, width, height)
    }

    #[cfg(target_vendor = "apple")]
    fn prepare_low(
        &mut self,
        upper: ImageSpan<'_>,
        lower: ImageSpan<'_>,
        width: usize,
        height: usize,
    ) -> Result<AbLowImagePair> {
        if !supported(&upper)
            || !supported(&lower)
            || width == 0
            || height == 0
            || width > 16384
            || height > 16384
            || upper.descriptor.width != lower.descriptor.width
            || upper.descriptor.height != lower.descriptor.height
            || upper.descriptor.channels != lower.descriptor.channels
        {
            return prepare_ab_low_images(upper, lower, width, height);
        }

        let mut levels = Vec::new();
        let (mut w, mut h) = (
            upper.descriptor.width as usize,
            upper.descriptor.height as usize,
        );
        if h / 2 >= height * 4 {
            loop {
                w /= 2;
                h /= 2;
                if w == 0 {
                    return prepare_ab_low_images(upper, lower, width, height);
                }
                levels.push((w, h));
                if h <= height * 4 {
                    break;
                }
            }
        }
        self.render_low_levels(upper, lower, &levels, (width, height), "ab-low", false)
    }
}

#[cfg(target_vendor = "apple")]
impl MetalBlend {
    fn render_low_levels(
        &mut self,
        upper: ImageSpan<'_>,
        lower: ImageSpan<'_>,
        levels: &[(usize, usize)],
        final_size: (usize, usize),
        slot: &'static str,
        borrow_sources: bool,
    ) -> Result<AbLowImagePair> {
        let _pool = AutoreleasePool::new();
        let cache = self.cache.as_mut().ok_or_else(|| {
            Error::new(
                domain::PLATFORM,
                ErrorCode::NotReady,
                "Metal cache uninitialized",
            )
        })?;
        let device = borrow_sources.then(|| self.context.device());
        let mut eyes = [
            sampled_eye_texture(device, cache, &format!("{slot}-source-upper"), &upper)?,
            sampled_eye_texture(device, cache, &format!("{slot}-source-lower"), &lower)?,
        ];
        run_command(&self.context, slot, |cmd| {
            for (level, (w, h)) in levels.iter().copied().chain([final_size]).enumerate() {
                let desc = TextureDescriptor {
                    width: w,
                    height: h,
                    pixel_format: PIXEL_FORMAT_RGBA8_UNORM,
                    usage: TEXTURE_USAGE_SHADER_READ
                        | pano_provider_metal::resource_cache::TEXTURE_USAGE_RENDER_TARGET,
                    ..TextureDescriptor::default()
                };
                let outputs = [
                    cache.texture(&format!("{slot}-upper-{level}"), &desc)?,
                    cache.texture(&format!("{slot}-lower-{level}"), &desc)?,
                ];
                let pipeline = if level == levels.len() {
                    self.low_gaussian_pipeline
                } else {
                    self.low_resize_pipeline
                };
                render_eye_pair(cmd, pipeline, &eyes, &outputs, &[], None)?;
                eyes = outputs;
            }
            Ok(())
        })?;
        let (width, height) = final_size;
        let descriptor = ImageDescriptor {
            width: width as u32,
            height: height as u32,
            sample: SampleType::Unorm8,
            channels: upper.descriptor.channels,
            bits_per_sample: 8,
            has_alpha: true,
            valid_region: Rect {
                x: 0,
                y: 0,
                width: width as u32,
                height: height as u32,
            },
            color: upper.descriptor.color,
        };

        let mut out_a = ImageBuffer::allocate(descriptor)?;
        let mut out_b = ImageBuffer::allocate(descriptor)?;
        for (texture, image) in eyes.into_iter().zip([&mut out_a, &mut out_b]) {
            // SAFETY: the completed render pass wrote a shared RGBA8 texture with this extent.
            unsafe {
                pano_provider_metal::transfer::read_back_rgba8(
                    texture,
                    width,
                    height,
                    &mut image.pixels,
                    image.row_stride,
                )?;
            }
        }
        Ok((out_a, out_b))
    }
}

impl ExposureStatisticsComputing for MetalBlend {
    fn histogram(
        &mut self,
        upper: ImageSpan<'_>,
        lower: ImageSpan<'_>,
        options: &ExposureHistogramPrepassOptions,
    ) -> Result<ExposureHistogramPrepass> {
        if !supported(&upper)
            || !supported(&lower)
            || upper.descriptor.width != lower.descriptor.width
            || upper.descriptor.height != lower.descriptor.height
            || upper.descriptor.channels != lower.descriptor.channels
            || !options.valid_difference_threshold.is_finite()
            || !options.masked_difference_threshold.is_finite()
        {
            return compute_exposure_histogram_prepass(&upper, &lower, options);
        }

        let _pool = AutoreleasePool::new();
        let w = upper.descriptor.width as usize;
        let h = upper.descriptor.height as usize;
        let a = self.upload("upper", &upper)?;
        let b = self.upload("lower", &lower)?;

        let cache = self.cache.as_mut().ok_or_else(|| {
            Error::new(
                domain::PLATFORM,
                ErrorCode::NotReady,
                "Metal cache uninitialized",
            )
        })?;

        let pixels = w * h;
        let mask = cache.buffer("histogram-mask", pixels)?;
        let columns = cache.buffer(
            "histogram-columns",
            w * core::mem::size_of::<ExposureHistogramColumnStatistics>(),
        )?;
        let norm = cache.buffer("normalization", 256 * 4)?;

        let p = Params {
            w: w as u32,
            h: h as u32,
            step: 2,
            red: if upper.descriptor.channels == ChannelOrder::Bgra {
                2
            } else {
                0
            },
            valid_difference: options.valid_difference_threshold,
            masked_difference: options.masked_difference_threshold,
            ..Params::default()
        };

        let context = &self.context;
        run_command(context, "PISFlowAB histogram", |cmd| {
            let buffers = [a.buffer, b.buffer, mask.buffer, columns.buffer, norm.buffer];
            dispatch_compute_named(context, cmd, "pisHistogram", &p, &buffers, Some(1))
        })?;

        let mut comparison_mask = vec![0_u8; pixels];
        // SAFETY: mask 容纳 pixels 个字节。
        let mask_slice = unsafe { core::slice::from_raw_parts(mask.contents.cast::<u8>(), pixels) };
        comparison_mask.copy_from_slice(mask_slice);

        let col_count = w;
        let mut cols = vec![ExposureHistogramColumnStatistics::default(); col_count];
        // SAFETY: columns 缓冲容纳 w 个 ExposureHistogramColumnStatistics。
        let col_slice = unsafe {
            core::slice::from_raw_parts(
                columns.contents.cast::<ExposureHistogramColumnStatistics>(),
                col_count,
            )
        };
        cols.copy_from_slice(col_slice);

        Ok(ExposureHistogramPrepass {
            width: w,
            height: h,
            mask_row_stride: w,
            comparison_mask,
            columns: cols,
        })
    }

    fn columns(
        &mut self,
        upper: ImageSpan<'_>,
        lower: ImageSpan<'_>,
        mask: &MaskView<'_>,
        options: &ExposureStatisticsOptions,
    ) -> Result<Vec<ExposureColumnStatistics>> {
        let w = upper.descriptor.width as usize;
        let h = upper.descriptor.height as usize;
        let disabled = options.column_to_block.is_empty() && options.histogram_blocks.is_empty();

        if !supported(&upper)
            || !supported(&lower)
            || w != lower.descriptor.width as usize
            || h != lower.descriptor.height as usize
            || upper.descriptor.channels != lower.descriptor.channels
            || mask.validate().is_err()
            || mask.width != w
            || mask.height != h
            || options.upper_valid_height.len() != w
            || options.lower_valid_height.len() != w
            || (!disabled && options.column_to_block.len() != w)
        {
            return compute_exposure_column_statistics(&upper, &lower, mask, options);
        }

        let mut config = vec![ColumnConfig::default(); w];
        for (x, item) in config.iter_mut().enumerate().take(w) {
            let uh = options.upper_valid_height[x];
            let lh = options.lower_valid_height[x];
            if uh < 0 || uh > h as i32 || lh < 0 || lh > h as i32 {
                return compute_exposure_column_statistics(&upper, &lower, mask, options);
            }
            let mut hist_override = false;
            if !disabled {
                let block = options.column_to_block[x];
                if block < 0 || block as usize >= options.histogram_blocks.len() {
                    return compute_exposure_column_statistics(&upper, &lower, mask, options);
                }
                let info = &options.histogram_blocks[block as usize];
                let ratio = ((uh - (h as i32 - lh)) as f32 / h as f32).clamp(0.0, 1.0);
                hist_override = info.peak >= 0.99
                    && info.cosine_similarity >= 0.75
                    && (info.mean_upper - info.mean_lower).abs() < 0.3
                    && ratio > 0.95
                    && info.valid != 4;
            }
            *item = ColumnConfig {
                upper_height: uh,
                lower_height: lh,
                histogram_override: u32::from(hist_override),
            };
        }

        let _pool = AutoreleasePool::new();
        let a = self.upload("upper", &upper)?;
        let b = self.upload("lower", &lower)?;

        let cache = self.cache.as_mut().ok_or_else(|| {
            Error::new(
                domain::PLATFORM,
                ErrorCode::NotReady,
                "Metal cache uninitialized",
            )
        })?;

        let mask_buf = cache.buffer("histogram-mask", w * h)?;
        let config_buf = cache.buffer(
            "statistics-config",
            w * core::mem::size_of::<ColumnConfig>(),
        )?;
        let result_buf = cache.buffer(
            "statistics-columns",
            w * core::mem::size_of::<ExposureColumnStatistics>(),
        )?;
        let norm_buf = cache.buffer("normalization", 256 * 4)?;

        // 拷贝遮罩与配置
        // SAFETY: mask_buf 拥有 w * h 字节。
        let mask_dst =
            unsafe { core::slice::from_raw_parts_mut(mask_buf.contents.cast::<u8>(), w * h) };
        for y in 0..h {
            let row = &mask.data[y * mask.row_stride..y * mask.row_stride + mask.width];
            mask_dst[y * w..y * w + w].copy_from_slice(row);
        }

        // SAFETY: config_buf 容纳 w 个 ColumnConfig。
        let cfg_dst = unsafe {
            core::slice::from_raw_parts_mut(config_buf.contents.cast::<ColumnConfig>(), w)
        };
        cfg_dst.copy_from_slice(&config);

        let p = Params {
            w: w as u32,
            h: h as u32,
            step: 2,
            red: if upper.descriptor.channels == ChannelOrder::Bgra {
                2
            } else {
                0
            },
            ..Params::default()
        };

        let context = &self.context;
        run_command(context, "PISFlowAB color statistics", |cmd| {
            let buffers = [
                a.buffer,
                b.buffer,
                mask_buf.buffer,
                config_buf.buffer,
                result_buf.buffer,
                norm_buf.buffer,
            ];
            dispatch_compute_named(context, cmd, "pisColorStatistics", &p, &buffers, Some(1))
        })?;

        let mut out = vec![ExposureColumnStatistics::default(); w];
        // SAFETY: result_buf 容纳 w 个 ExposureColumnStatistics。
        let res_slice = unsafe {
            core::slice::from_raw_parts(result_buf.contents.cast::<ExposureColumnStatistics>(), w)
        };
        out.copy_from_slice(res_slice);
        Ok(out)
    }
}

/// 创建 Metal 传统接缝多频段融合助手。
///
/// # Errors
///
/// 当 Metal 上下文初始化失败时返回错误。
pub fn make_metal_flow_seam_blending() -> Result<Arc<Mutex<dyn FlowSeamBlending + Send>>> {
    Ok(Arc::new(Mutex::new(make_metal_blend()?)))
}

fn make_metal_blend() -> Result<MetalBlend> {
    let mut helper = MetalBlend {
        context: MetalContext::new(),
        cache: None,
        #[cfg(target_vendor = "apple")]
        convolution: None,
        #[cfg(target_vendor = "apple")]
        warp_pipeline: core::ptr::null_mut(),
        #[cfg(target_vendor = "apple")]
        ai_warp_pipeline: core::ptr::null_mut(),
        #[cfg(target_vendor = "apple")]
        low_resize_pipeline: core::ptr::null_mut(),
        #[cfg(target_vendor = "apple")]
        low_gaussian_pipeline: core::ptr::null_mut(),
    };
    helper.initialize()?;
    Ok(helper)
}

#[cfg(target_vendor = "apple")]
mod ai_low {
    use super::{MetalBlend, make_metal_blend, supported};
    use pano_contracts::ChannelOrder;
    use pano_core::{Error, ErrorCode, Result, domain};
    use pano_provider_host::{
        AiCompensation, CompensationDevice, ImageBuffer, ImageSpan, WarpedMaskBoundaries,
        blend_compensated_seam, studio_compensated_seam_blend,
    };
    use pano_recipe_studio::ai_flow::{
        AI_FLOW_INPUT_HEIGHT, AI_FLOW_INPUT_WIDTH, AiFlowResult, AiPreparedModelInputs,
        prepare_ai_flow_model_inputs, resample_ai_flow_motion, warp_ai_result_aligned_pair,
    };
    use pano_recipe_studio::ai_images::AiImageProcessing;
    use pano_recipe_studio::metal_compensation::MetalCompensation;
    use pano_recipe_studio::optical_flow::FlowWarpedPair;
    use std::sync::{Arc, Mutex};

    struct MetalAiPreprocessing {
        renderer: Mutex<MetalBlend>,
        compensation: Option<MetalCompensation>,
    }

    impl MetalAiPreprocessing {
        fn lock(&self) -> Result<std::sync::MutexGuard<'_, MetalBlend>> {
            self.renderer.lock().map_err(|_| {
                Error::new(
                    domain::PLATFORM,
                    ErrorCode::NotReady,
                    "AI image renderer lock poisoned",
                )
            })
        }
    }

    // Host model and motion stages publish RGBA. The shared sampler preserves channel order.
    fn into_rgba(mut image: ImageBuffer) -> ImageBuffer {
        if image.descriptor.channels == ChannelOrder::Bgra {
            for pixel in image.pixels.chunks_exact_mut(4) {
                pixel.swap(0, 2);
            }
            image.descriptor.channels = ChannelOrder::Rgba;
        }
        image
    }

    impl AiImageProcessing for MetalAiPreprocessing {
        fn supports_bgra_composition(&self) -> bool {
            true
        }

        fn prepare(
            &self,
            first: ImageSpan<'_>,
            second: ImageSpan<'_>,
            filter_edges: bool,
        ) -> Result<AiPreparedModelInputs> {
            if filter_edges
                || !supported(&first)
                || !supported(&second)
                || first.descriptor.width != second.descriptor.width
                || first.descriptor.height != second.descriptor.height
                || first.descriptor.channels != second.descriptor.channels
            {
                return prepare_ai_flow_model_inputs(&first, &second, filter_edges);
            }
            let (mut w, mut h) = (
                first.descriptor.width as usize,
                first.descriptor.height as usize,
            );
            let mut levels = Vec::new();
            // PISFlowAi starts above four model heights and stops strictly below four.
            if h > 4 * AI_FLOW_INPUT_HEIGHT {
                loop {
                    w /= 2;
                    h /= 2;
                    if w == 0 {
                        return prepare_ai_flow_model_inputs(&first, &second, false);
                    }
                    levels.push((w, h));
                    if h < 4 * AI_FLOW_INPUT_HEIGHT {
                        break;
                    }
                }
            }
            let (upper, lower) = self.lock()?.render_low_levels(
                first,
                second,
                &levels,
                (AI_FLOW_INPUT_WIDTH, AI_FLOW_INPUT_HEIGHT),
                "ai-model",
                true,
            )?;
            Ok(AiPreparedModelInputs {
                first_model: into_rgba(upper),
                second_model: into_rgba(lower),
            })
        }

        fn motion(
            &self,
            source: ImageSpan<'_>,
            width: usize,
            height: usize,
        ) -> Result<ImageBuffer> {
            if !supported(&source)
                || !(1..=16384).contains(&width)
                || !(1..=16384).contains(&height)
            {
                return resample_ai_flow_motion(&source, width, height);
            }
            let (motion, _) = self.lock()?.render_low_levels(
                source,
                source,
                &[],
                (width, height),
                "ai-motion",
                true,
            )?;
            Ok(into_rgba(motion))
        }

        fn warp_thresholds(
            &self,
            first: &ImageSpan<'_>,
            second: &ImageSpan<'_>,
        ) -> Result<Vec<f32>> {
            self.lock()?.ai_warp_thresholds(first, second)
        }

        fn warp(
            &self,
            first: ImageSpan<'_>,
            second: ImageSpan<'_>,
            flow: &AiFlowResult,
        ) -> Result<FlowWarpedPair> {
            let grid = flow.alignment_grid.span();
            let width = first.descriptor.width as usize;
            if !flow.filtered_vertical_alpha_edges
                && grid.width == flow.computation_width
                && grid.height == flow.computation_height
                && let Some(thresholds) = flow.flow_thresholds.get(..width)
                && thresholds.iter().all(|v| v.is_finite() && *v >= 0.0)
                && let Some(warped) = self.lock()?.render_warp(
                    &first,
                    &second,
                    grid,
                    [flow.flow_scale_w, flow.flow_scale_h],
                    Some(thresholds),
                )?
            {
                return Ok(warped);
            }
            warp_ai_result_aligned_pair(&first, &second, flow)
        }

        fn blend(
            &self,
            first: ImageSpan<'_>,
            second: ImageSpan<'_>,
            boundaries: &WarpedMaskBoundaries,
            seam: &[i32],
            gains: &AiCompensation,
            device: CompensationDevice,
        ) -> Result<ImageBuffer> {
            if let Some(metal) = &self.compensation {
                return metal.blend(&first, &second, boundaries, seam, gains, device);
            }
            blend_compensated_seam(
                &first,
                &second,
                boundaries,
                seam,
                gains,
                device,
                studio_compensated_seam_blend(),
            )
        }
    }

    /// Prepare AI model and motion images, compute column limits, and warp both eyes for blending.
    ///
    /// # Errors
    ///
    /// Returns an error if the Metal device or its render pipelines cannot be initialized.
    pub fn make_metal_ai_preprocessing() -> Result<Arc<dyn AiImageProcessing>> {
        make_metal_ai_preprocessing_with_compensation(None)
    }

    /// Use the session's Metal compensation buffers for the final AI seam blend.
    ///
    /// # Errors
    /// Returns an error if the Metal device or preprocessing pipelines cannot be initialized.
    pub fn make_metal_ai_preprocessing_with_compensation(
        compensation: Option<MetalCompensation>,
    ) -> Result<Arc<dyn AiImageProcessing>> {
        Ok(Arc::new(MetalAiPreprocessing {
            renderer: Mutex::new(make_metal_blend()?),
            compensation,
        }))
    }
}

#[cfg(target_vendor = "apple")]
pub use ai_low::{make_metal_ai_preprocessing, make_metal_ai_preprocessing_with_compensation};

/// 使用 Metal 共享线性图像面执行同步光流接缝缝合。
///
/// # Errors
///
/// 输入面无效、非 Metal 域、或者缝合求解失败时返回错误。
pub fn stitch_metal_flow_seams(
    upper: &ImageSurface,
    lower: &ImageSurface,
    pool: &MetalResourcePool,
    options: &mut FlowStitchOptions<'_>,
) -> Result<FlowSeamStitchResult> {
    for image in [upper, lower] {
        if !image.valid() || image.domain() != METAL_DOMAIN {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::IncompatibleSurface,
                "Native flow requires valid Metal surfaces",
            ));
        }
        image.ready().wait()?;
    }

    let a = pool.linear_image(upper.lease().descriptor(), upper.descriptor())?;
    let b = pool.linear_image(lower.lease().descriptor(), lower.descriptor())?;
    let row_bytes = upper.descriptor().width as usize * 4;
    let total_bytes = a.row_stride * (upper.descriptor().height as usize - 1) + row_bytes;

    // SAFETY: linear_image 提供共享内存缓冲区首地址，已校验有效且未丢弃。
    let first_slice = unsafe { core::slice::from_raw_parts(a.data, total_bytes) };
    let first = ImageSpan {
        data: first_slice,
        row_stride: a.row_stride,
        descriptor: *upper.descriptor(),
    };

    // SAFETY: 同上。
    let second_slice = unsafe { core::slice::from_raw_parts(b.data, total_bytes) };
    let second = ImageSpan {
        data: second_slice,
        row_stride: b.row_stride,
        descriptor: *lower.descriptor(),
    };

    stitch_flow_seams(&first, &second, options, None)
}

#[cfg(all(test, target_vendor = "apple"))]
mod tests {
    use super::*;
    use pano_provider_host::FlowBuffer;

    #[test]
    fn ai_compensated_blend_matches_host_bytes() -> Status {
        use pano_provider_host::{AiCompensation, CompensationDevice};
        use pano_recipe_studio::metal_compensation::MetalCompensation;
        let metal = make_metal_ai_preprocessing_with_compensation(Some(
            MetalCompensation::create(false, true)?,
        ))?;
        let cpu = make_metal_ai_preprocessing()?;
        // Odd byte length forces the staging fallback. The 2 MiB image has the full
        // pages needed to let Metal write the result directly on unified-memory Macs.
        for (w, h) in [(127usize, 137usize), (2048, 256)] {
            let bounds = WarpedMaskBoundaries {
                first_image_last_valid_row: (0..w).map(|x| (h - 1 - x % 11) as i32).collect(),
                second_image_first_valid_row: (0..w).map(|x| (x % 13) as i32).collect(),
            };
            let seam: Vec<_> = (0..w).map(|x| (x % h) as i32).collect();
            let gains = AiCompensation {
                vertical_alpha: std::array::from_fn(|eye| {
                    (0..h).map(|y| ((y + eye) % h) as f32 / h as f32).collect()
                }),
                horizontal_factors: std::array::from_fn(|eye| {
                    (0..4 * w)
                        .map(|i| 0.86 + ((i + eye) % 11) as f32 * 0.02)
                        .collect()
                }),
                edge_gains: std::array::from_fn(|eye| {
                    (0..3 * w)
                        .map(|i| ((i + eye) % 13) as f32 * 0.005 - 0.03)
                        .collect()
                }),
            };
            for channels in [ChannelOrder::Bgra, ChannelOrder::Rgba] {
                let image = |eye: usize| -> Result<ImageBuffer> {
                    let mut image = ImageBuffer::allocate(ImageDescriptor {
                        channels,
                        width: w as u32,
                        height: h as u32,
                        has_alpha: true,
                        ..ImageDescriptor::default()
                    })?;
                    for (i, pixel) in image.pixels.chunks_exact_mut(4).enumerate() {
                        pixel.copy_from_slice(&[
                            (i + eye) as u8,
                            (i / w + eye * 41) as u8,
                            (i * 7 + eye * 31) as u8,
                            [0, 252, 253, 255][(i + eye) % 4],
                        ]);
                    }
                    Ok(image)
                };
                let (upper, lower) = (image(0)?, image(1)?);
                for device in [
                    CompensationDevice::SuppressTranslucent,
                    CompensationDevice::KeepTranslucent,
                ] {
                    let expected = pano_provider_host::blend_compensated_seam(
                        &upper.span(),
                        &lower.span(),
                        &bounds,
                        &seam,
                        &gains,
                        device,
                        pano_provider_host::studio_compensated_seam_blend(),
                    )?;
                    for backend in [&metal, &cpu] {
                        let actual = backend.blend(
                            upper.span(),
                            lower.span(),
                            &bounds,
                            &seam,
                            &gains,
                            device,
                        )?;
                        assert!(
                            actual == expected,
                            "compensated output: {w}x{h}, {channels:?}, {device:?}"
                        );
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn low_images_match_studio_single_and_multilevel_sampling() -> Status {
        // Studio's two BGRA8 attachments at filtered texels and alpha rounding boundaries.
        let cases = [
            (
                45,
                23,
                11,
                7,
                (7, 1, [118, 135, 119, 173]),
                (2, 3, [139, 139, 156, 189]),
            ),
            (
                241,
                61,
                37,
                7,
                (9, 0, [126, 125, 127, 119]),
                (17, 1, [133, 131, 127, 147]),
            ),
        ];
        let blend = make_metal_flow_seam_blending()?;
        let mut blend = blend.lock().unwrap();
        let prepare = blend.low_image_preparer().unwrap();
        for (w, h, low_w, low_h, upper_sample, lower_sample) in cases {
            let descriptor = ImageDescriptor {
                width: w as u32,
                height: h as u32,
                channels: ChannelOrder::Bgra,
                has_alpha: true,
                ..ImageDescriptor::default()
            };
            let stride = w * 4 + 3;
            let source = |eye: usize| {
                let mut image = vec![0; stride * (h - 1) + w * 4];
                for y in 0..h {
                    for x in 0..w {
                        for c in 0..4 {
                            image[y * stride + x * 4 + c] =
                                (x * 37 + y * 61 + c * 17 + eye * 97 + x * y % 101 + (x >> 3))
                                    as u8;
                        }
                    }
                }
                image
            };
            let upper = source(0);
            let lower = source(1);
            let view = |data| ImageSpan {
                descriptor,
                row_stride: stride,
                data,
            };
            let (upper, lower) = prepare.prepare_low(view(&upper), view(&lower), low_w, low_h)?;
            for (image, (x, y, expected)) in [(upper, upper_sample), (lower, lower_sample)] {
                assert_eq!(image.span().pixel(x, y), expected);
            }
        }
        Ok(())
    }

    #[test]
    fn ai_model_uses_two_half_levels_at_eight_model_heights() -> Status {
        let backend = make_metal_ai_preprocessing()?;
        let width = 32;
        for height in [384, 768] {
            let descriptor = ImageDescriptor {
                width,
                height,
                channels: ChannelOrder::Bgra,
                has_alpha: true,
                ..ImageDescriptor::default()
            };
            let mut upper = ImageBuffer::allocate(descriptor)?;
            let mut lower = ImageBuffer::allocate(descriptor)?;
            for (i, pixel) in upper.pixels.chunks_exact_mut(4).enumerate() {
                // The second half pass averages adjacent opaque/transparent stripes to 128.
                pixel.copy_from_slice(&[21, 104, 219, if i % 4 < 2 { 255 } else { 0 }]);
            }
            for pixel in lower.pixels.chunks_exact_mut(4) {
                pixel.copy_from_slice(&[195, 33, 10, 255]);
            }
            let model = backend.prepare(upper.span(), lower.span(), false)?;
            assert_eq!(model.first_model.descriptor.channels, ChannelOrder::Rgba);
            let alpha = if height == 768 { 128 } else { 255 };
            assert_eq!(model.first_model.span().pixel(0, 0), &[219, 104, 21, alpha]);
            assert_eq!(model.second_model.span().pixel(0, 0), &[10, 33, 195, 255]);
            let motion = backend.motion(model.first_model.span(), 480, 48)?;
            assert_eq!(motion.span().pixel(0, 0), &[219, 104, 21, alpha]);
        }
        Ok(())
    }

    #[test]
    fn ai_warp_thresholds_scale_the_overlap_with_core_width() -> Status {
        let renderer = make_metal_ai_preprocessing()?;
        for width in [3840, 7680] {
            let descriptor = ImageDescriptor {
                width,
                height: 64,
                channels: ChannelOrder::Rgba,
                has_alpha: true,
                ..ImageDescriptor::default()
            };
            let mut upper = ImageBuffer::allocate(descriptor)?;
            let mut lower = ImageBuffer::allocate(descriptor)?;
            for y in 0..64 {
                for pixel in upper.row_mut(y)[..width as usize * 4].chunks_exact_mut(4) {
                    pixel[3] = if y <= 50 { 128 } else { 127 };
                }
                for pixel in lower.row_mut(y)[..width as usize * 4].chunks_exact_mut(4) {
                    pixel[3] = if y >= 20 { 128 } else { 127 };
                }
            }
            let values = renderer.warp_thresholds(&upper.span(), &lower.span())?;
            let host = pano_recipe_studio::ai_flow::calculate_ai_flow_thresholds(
                &upper.span(),
                &lower.span(),
            )?;
            assert!(values.iter().zip(host).all(|(a, b)| (a - b).abs() < 0.0001));
            // A 30-row overlap is usable at 4K (22.5 minimum), and too narrow at 8K (45 minimum).
            if width == 3840 {
                assert!(values.iter().all(|&v| (v - 10.10526).abs() < 0.0001));
            } else {
                assert!(values.iter().all(|&v| v == 0.0));
            }
        }
        Ok(())
    }

    #[test]
    fn ai_warp_uses_column_limits_and_asymmetric_horizontal_edges() -> Status {
        use pano_recipe_studio::ai_flow::AiFlowResult;
        let mut eye = ImageBuffer::allocate(ImageDescriptor {
            width: 8,
            height: 4,
            channels: ChannelOrder::Rgba,
            has_alpha: true,
            ..ImageDescriptor::default()
        })?;
        for y in 0..4 {
            for (x, pixel) in eye.row_mut(y)[..32].chunks_exact_mut(4).enumerate() {
                pixel.copy_from_slice(&[(x * 16) as u8, (y * 16) as u8, 87, 255]);
            }
        }
        let mut limits = vec![0.0; 8];
        limits[6] = 4.0;
        let flow = AiFlowResult {
            alignment_grid: FlowBuffer {
                width: 1,
                height: 1,
                row_stride: 2,
                values: vec![4.0, -1.0],
            },
            computation_width: 1,
            computation_height: 1,
            flow_scale_w: 2.0,
            flow_scale_h: 4.0,
            flow_thresholds: limits,
            ..AiFlowResult::default()
        };
        let renderer = make_metal_ai_preprocessing()?;
        let warped = renderer.warp(eye.span(), eye.span(), &flow)?;
        let upper = warped.upper.span();
        let lower = warped.lower.span();
        assert_eq!(upper.pixel(0, 1), [0, 16, 87, 255]); // left edge clamps
        assert_eq!(lower.pixel(7, 1), [80, 16, 87, 255]); // right edge wraps by width - 1
        assert_eq!(upper.pixel(6, 1), [48, 40, 87, 255]);
        assert_eq!(lower.pixel(6, 1), [0; 4]);
        assert_eq!(upper.pixel(6, 3), [0; 4]);
        assert_eq!(upper.pixel(7, 3), [0, 48, 87, 255]);
        Ok(())
    }

    #[test]
    fn warp_matches_studio_sampling_and_vertical_clipping() -> Status {
        let descriptor = ImageDescriptor {
            width: 9,
            height: 5,
            has_alpha: true,
            channels: ChannelOrder::Bgra,
            ..ImageDescriptor::default()
        };
        let source = |eye: usize| {
            let mut image = ImageBuffer {
                descriptor,
                row_stride: 41,
                pixels: vec![0; 41 * 5],
            };
            for y in 0..5 {
                for (x, value) in image.row_mut(y)[..36].iter_mut().enumerate() {
                    *value = ((36 * y + x) * 31 + 47 * eye) as u8;
                }
            }
            image
        };
        let upper = source(1);
        let lower = source(2);
        let flow = BidirectionalFlow {
            alignment_grid: FlowBuffer {
                width: 2,
                height: 2,
                row_stride: 5,
                values: vec![0.35, -1.5, -0.7, 2.45, 0.0, 1.2, -2.0, -2.2, 1.78],
            },
            computation_width: 2,
            computation_height: 2,
            flow_scale_w: 2.0,
            flow_scale_h: 3.0,
            ..BidirectionalFlow::default()
        };
        let blend = make_metal_flow_seam_blending()?;
        let result = blend
            .lock()
            .unwrap()
            .warp(&upper.span(), &lower.span(), &flow)?;
        // Raw BGRA8 color attachment values from Studio's ordinary warp for this fixture.
        let upper = result.upper.span();
        let lower = result.lower.span();
        assert_eq!(upper.pixel(3, 0), [172, 172, 203, 14]);
        assert_eq!(upper.pixel(2, 1), [166, 197, 91, 105]);
        assert_eq!(upper.pixel(8, 4), [0; 4]);
        assert_eq!(lower.pixel(0, 0), [0; 4]);
        assert_eq!(lower.pixel(8, 0), [85, 116, 147, 111]);
        assert_eq!(lower.pixel(3, 1), [147, 178, 62, 83]);
        Ok(())
    }
}
