// SPDX-License-Identifier: LicenseRef-Proprietary

//! 补偿统计量前置的 **GLES 实现**：裁剪 + 缩到 DSP 网格 + 一次 5×5 高斯。
//!
//! ## 它为什么必须存在
//!
//! 那次模糊是**平台事实**。Apple 那条产品用 MPS（四抽头线性采样近似十一抽头核，中间落在
//! `RGBA16Float` 上），RK3588 那条用 GLSL 的 5×5 显式核。两者是不同的滤波器，不是同一个
//! 滤波器的不同舍入——真素材上 40% 的字节不同、最大步数 94。而这张模糊图是**逐列增益求解
//! 的输入**，增益按列平滑，所以差异在成片上是整幅的低频偏色。
//!
//! ## 为什么是一个口的实现，而不是一个开关
//!
//! 哪一份是产品，由**这台机器上的 GPU** 决定。写成参数块里的布尔就等于让调用方声明"我在
//! 对哪个旧实现"，那个值在计划里没有来源。
//!
//! ## 行序按旧实现那条来，不按 D-8
//!
//! 旧实现的 warp 输出纹理是**倒置**的，裁剪那一步因此传 `source_flipped = true`，而裁剪的
//! 纵向窗口 `crop_offset / crop_scale` 由 ROI 定、**不是整数倍缩放**——所以翻与不翻在这里
//! **不是逐位等价**的。这一条因此按旧实现的约定：上传时逐行倒着写、`source_flipped = true`，
//! 读回时再翻回来。
//!
//! 输入是主机上的两张已 warp 的图，所以这条实现自己上传、自己读回。**那是一次真实的代价**
//! （一帧两张 7680×768 上行、两张 480×48 下行）：它是为了数值一致付的，不是顺手做的。
//!
//! ## 常驻归约
//!
//! [`AiCompensationStatistics::prepare_analysis`] 走另一条路：模糊图留在 GPU 上，直方图、
//! 边缘与（延迟的）颜色统计都由 `shaders/gles_statistics.glsl` 在 GPU 上归约，CPU 只读回
//! 摘要。C++ 里这一段是 `gles_statistics_reduction.inc`。
//!
//! ## 上下文共享
//!
//! C++ 引用同一个 `GlesContext&`；Rust 里编译 program 需要 `&mut`，所以与
//! [`StudioGlesCompute`](crate::gles_compute::StudioGlesCompute) 共享同一个
//! [`SharedGlesContext`]。加锁顺序固定为"本对象的状态 → 上下文"。

use std::sync::{Arc, Mutex, MutexGuard};

use pano_contracts::{ChannelOrder, ImageDescriptor, Rect, SampleType};
use pano_core::half::{decode_binary16, encode_binary16};
use pano_core::profile::ProfileScope;
use pano_core::{Error, ErrorCode, Result, Status, domain};
use pano_provider_gles::gl_types::{
    GL_BUFFER_UPDATE_BARRIER_BIT, GL_MAP_READ_BIT, GL_SHADER_STORAGE_BARRIER_BIT,
    GL_SHADER_STORAGE_BUFFER, GL_TEXTURE_2D, GL_TEXTURE0, GlEnum, GlInt, GlIntptr, GlSizeiptr,
    GlUint,
};
use pano_provider_gles::kernels::{
    ResampleFilter, ResampleOptions, ResampleSampling, encode_ai_resample,
};
use pano_provider_gles::{
    GlApi, GlesContext, GlesResourceCache, check_gl_error, read_back_bgra8, upload_bgra8,
};
use pano_provider_host::{
    ColorColumnGeometry, ColorStatistics, CompensationPreparedImages, EdgeFrameInput, HalfRounding,
    HistogramStatistics, ImageBuffer, ImageSpan, collect_color_statistics,
    collect_edge_frame_input, collect_histogram_statistics, metal_fast_reciprocal,
};

use crate::ai_compensation::{
    AiCompensationAnalysisInputs, AiCompensationPreparedViews, AiCompensationStatistics,
    AiCompensationThresholds, AiCompensationWindow, LentStatisticsViews,
    SharedAiCompensationStatistics,
};
use crate::compensation_statistics::{
    CompensationCollectedStatistics, CompensationPixelStatistics,
};
use crate::gles_compute::SharedGlesContext;

/// 归约着色器原文。编译前在第一行之后插入 `#define STAT_MODE <n>`。
const STATISTICS_SHADER: &str = include_str!("../shaders/gles_statistics.glsl");

/// 摘要缓冲里每列的字数：直方图 55 + 边缘 7 + 两路区间 64 + 两路分块直方图 32。
const SUMMARY_WORDS_PER_COLUMN: usize = 158;

/// 颜色统计每列的字数：计数、Y、Cr、Cb 各 4 个平面。
const COLOR_WORDS_PER_COLUMN: usize = 16;

/// 边缘区间统计每路的行宽（C++ 里写死的 1920）。
const LIGHT_INFO_STRIDE: usize = 1920;

fn platform_error(code: ErrorCode, message: impl Into<String>) -> Error {
    Error::new(domain::PLATFORM, code, message)
}

fn poisoned() -> Error {
    platform_error(ErrorCode::InternalError, "GLES 补偿统计的互斥量已中毒")
}

fn lock<T: ?Sized>(mutex: &Mutex<T>) -> Result<MutexGuard<'_, T>> {
    mutex.lock().map_err(|_| poisoned())
}

/// 常驻那一帧的 GPU 资源：两张模糊图、四个 SSBO 与它们所在的缓存。
///
/// C++ 的 `GpuStatisticsFrame`。延迟的颜色采集与前置视图都共同持有它；只有没人再持有时
/// 下一帧才复用它（C++ 的 `use_count() == 1`）。
struct GpuStatisticsFrame {
    context: SharedGlesContext,
    cache: GlesResourceCache,
    descriptor: ImageDescriptor,
    programs: [Option<GlUint>; 6],
    textures: [GlUint; 2],
    output: GlUint,
    mask: GlUint,
    tables: GlUint,
    geometry: GlUint,
}

impl GpuStatisticsFrame {
    fn new(context: &SharedGlesContext, api: Arc<GlApi>) -> Self {
        Self {
            context: Arc::clone(context),
            cache: GlesResourceCache::new(api),
            descriptor: ImageDescriptor::default(),
            programs: [None; 6],
            textures: [0; 2],
            output: 0,
            mask: 0,
            tables: 0,
            geometry: 0,
        }
    }

    fn initialize(&mut self, descriptor: ImageDescriptor) -> Status {
        if self.tables != 0
            && self.descriptor.width == descriptor.width
            && self.descriptor.height == descriptor.height
        {
            self.descriptor = descriptor;
            return Ok(());
        }
        // A failed resize must retry the buffers and their lookup table together.
        self.descriptor = ImageDescriptor::default();
        let w = descriptor.width as usize;
        let h = descriptor.height as usize;
        self.output = self.cache.buffer(
            "statistics.output",
            GL_SHADER_STORAGE_BUFFER,
            w * SUMMARY_WORDS_PER_COLUMN * 4,
        )?;
        self.mask = self
            .cache
            .buffer("statistics.mask", GL_SHADER_STORAGE_BUFFER, w * h * 4)?;
        self.tables = self.cache.buffer(
            "statistics.tables",
            GL_SHADER_STORAGE_BUFFER,
            (512 + (h + 1) * 4) * 4,
        )?;
        self.geometry = self.cache.buffer(
            "statistics.geometry",
            GL_SHADER_STORAGE_BUFFER,
            (w * 3 + 64) * 4,
        )?;
        // 查表：0..255 的 half 量化与 unorm 值，以及按行数的三组 Metal 快速倒数。倒数在
        // CPU 上用逐位复刻 Metal 的那一份算好，着色器只查表，不自己做除法。
        let mut values = vec![0.0_f32; 512 + (h + 1) * 4];
        for i in 0..256_usize {
            values[i] = decode_binary16(encode_binary16(i as f32 / 255.0));
            values[256 + i] = i as f32 / 255.0;
        }
        for i in 0..=h {
            let row = i as f32;
            values[512 + i * 4] = if i > 1 {
                metal_fast_reciprocal(row - 1.0)
            } else {
                0.0
            };
            values[513 + i * 4] = if i != 0 {
                0.1_f32.max(4.0 * metal_fast_reciprocal(row))
            } else {
                0.1
            };
            values[514 + i * 4] = metal_fast_reciprocal(row.mul_add(0.4, 1e-5));
        }
        self.cache
            .upload_buffer("statistics.tables", GL_SHADER_STORAGE_BUFFER, &values)?;
        self.descriptor = descriptor;
        Ok(())
    }

    fn dispatch(
        &mut self,
        context: &mut GlesContext,
        output: GlUint,
        mode: usize,
        masked: f32,
        valid: f32,
        threshold: f32,
    ) -> Status {
        let program = if let Some(program) = self.programs[mode] {
            program
        } else {
            let (version, body) = STATISTICS_SHADER
                .split_once('\n')
                .unwrap_or((STATISTICS_SHADER, ""));
            let shader = format!("{version}\n#define STAT_MODE {mode}\n{body}");
            let program =
                context.compute_program(&format!("compensation.statistics.{mode}"), &shader)?;
            self.programs[mode] = Some(program);
            program
        };
        let api = context.loaded_api()?;
        api.use_program(program);
        let uniform = |name: &str| api.get_uniform_location(program, name);
        api.uniform_1ui(uniform("w"), self.descriptor.width);
        api.uniform_1ui(uniform("h"), self.descriptor.height);
        api.uniform_1i(
            uniform("swap_rb"),
            GlInt::from(self.descriptor.channels == ChannelOrder::Rgba),
        );
        api.uniform_1f(uniform("masked"), masked);
        api.uniform_1f(uniform("valid"), valid);
        api.uniform_1f(uniform("edge_threshold"), threshold);
        api.uniform_1f(
            uniform("inverse_height"),
            metal_fast_reciprocal(self.descriptor.height as f32),
        );
        for (eye, texture) in self.textures.iter().enumerate() {
            api.active_texture(GL_TEXTURE0 + eye as GlEnum);
            api.bind_texture(GL_TEXTURE_2D, *texture);
        }
        api.uniform_1i(uniform("first_image"), 0);
        api.uniform_1i(uniform("second_image"), 1);
        let buffers = [output, self.mask, self.tables, self.geometry];
        for (index, buffer) in buffers.iter().enumerate() {
            api.bind_buffer_base(GL_SHADER_STORAGE_BUFFER, index as GlUint, *buffer);
        }
        let groups_y = match mode {
            2 => 16,
            3 | 5 => 2,
            _ => 1,
        };
        api.dispatch_compute(self.descriptor.width.div_ceil(64), groups_y, 1);
        api.memory_barrier(GL_SHADER_STORAGE_BARRIER_BIT);
        check_gl_error(&api, "compensation statistics dispatch")
    }

    /// 读回摘要缓冲的前 `words` 个字。只是一次显式回读，不让 GLES 租约变得可映射。
    fn read(&self, context: &GlesContext, words: usize) -> Result<Vec<u32>> {
        let _profile = ProfileScope::new("compensation.gles.summary_read");
        let api = context.loaded_api()?;
        let bytes = words * 4;
        api.memory_barrier(GL_BUFFER_UPDATE_BARRIER_BIT);
        api.bind_buffer(GL_SHADER_STORAGE_BUFFER, self.output);
        // SAFETY: 输出缓冲刚绑在 GL_SHADER_STORAGE_BUFFER 上，容量由 `initialize` 按
        // 158×宽 个字分配，`words` 不超过它；映射只读，下面在 unmap 之前用完。
        let mapped = unsafe {
            api.map_buffer_range(
                GL_SHADER_STORAGE_BUFFER,
                0 as GlIntptr,
                bytes as GlSizeiptr,
                GL_MAP_READ_BIT,
            )
        };
        if mapped.is_null() {
            return Err(platform_error(
                ErrorCode::IoError,
                "Cannot map GPU statistics summary",
            ));
        }
        // SAFETY: `mapped` 非空，指向 GL 映射出的 `bytes` 字节只读内存，在 unmap 之前一直
        // 有效；切片只在这一段里使用。
        let raw = unsafe { core::slice::from_raw_parts(mapped.cast::<u8>(), bytes) };
        let result: Vec<u32> = raw
            .chunks_exact(4)
            .map(|chunk| u32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect();
        if !api.unmap_buffer(GL_SHADER_STORAGE_BUFFER) {
            return Err(platform_error(
                ErrorCode::IoError,
                "GPU statistics summary became invalid",
            ));
        }
        check_gl_error(&api, "statistics summary readback")?;
        Ok(result)
    }

    fn color(&mut self, geometry: &ColorColumnGeometry) -> Result<ColorStatistics> {
        let _profile = ProfileScope::new("compensation.gles.color");
        let w = self.descriptor.width as usize;
        let h = self.descriptor.height as i32;
        if geometry.valid_left.len() != w
            || geometry.valid_right.len() != w
            || geometry.column_blocks.len() != w
        {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "Invalid resident color geometry size",
            ));
        }
        let mut data = vec![0_i32; w * 3 + 64];
        for x in 0..w {
            let (left, right, block) = (
                geometry.valid_left[x],
                geometry.valid_right[x],
                geometry.column_blocks[x],
            );
            if left < 0 || right < 0 || left > h || right > h || !(0..64).contains(&block) {
                return Err(platform_error(
                    ErrorCode::InvalidArgument,
                    "Invalid resident color geometry",
                ));
            }
            data[x] = left;
            data[w + x] = right;
            data[2 * w + x] = block;
        }
        for (slot, trusted) in data[3 * w..].iter_mut().zip(geometry.block_trusted) {
            *slot = i32::from(trusted);
        }
        let shared = Arc::clone(&self.context);
        let mut context = lock(&shared)?;
        context.make_current()?;
        self.cache
            .upload_buffer("statistics.geometry", GL_SHADER_STORAGE_BUFFER, &data)?;
        self.dispatch(&mut context, self.output, 4, 0.0, 0.0, 0.0)?;
        let words = self.read(&context, w * COLOR_WORDS_PER_COLUMN)?;
        let floats = |offset: usize| -> Vec<f32> {
            words[offset..offset + 4 * w]
                .iter()
                .map(|bits| f32::from_bits(*bits))
                .collect()
        };
        Ok(ColorStatistics {
            counts: words[..4 * w].iter().map(|value| *value as i32).collect(),
            y: floats(4 * w),
            cr: floats(8 * w),
            cb: floats(12 * w),
        })
    }

    fn collect(
        &mut self,
        masked: f32,
        valid: f32,
        threshold: f32,
    ) -> Result<CompensationCollectedStatistics> {
        let _profile = ProfileScope::new("compensation.gles.reduce");
        let shared = Arc::clone(&self.context);
        let mut context = lock(&shared)?;
        self.dispatch(&mut context, self.output, 0, masked, valid, threshold)?;
        self.dispatch(&mut context, self.output, 2, 0.0, 0.0, 0.0)?;
        self.dispatch(&mut context, self.output, 3, 0.0, 0.0, 0.0)?;
        let w = self.descriptor.width as usize;
        let words = self.read(&context, w * SUMMARY_WORDS_PER_COLUMN)?;
        drop(context);

        let ints = |range: core::ops::Range<usize>| -> Vec<i32> {
            words[range].iter().map(|value| *value as i32).collect()
        };
        let floats = |start: usize| -> Vec<f32> {
            words[start..start + w]
                .iter()
                .map(|bits| f32::from_bits(*bits))
                .collect()
        };
        let histogram = HistogramStatistics {
            comparison: ImageBuffer::default(),
            valid_left: ints(0..w),
            valid_right: ints(w..2 * w),
            matches: ints(2 * w..3 * w),
            gray: words[3 * w..7 * w]
                .iter()
                .map(|bits| f32::from_bits(*bits))
                .collect(),
            histogram: ints(7 * w..55 * w),
        };

        let base = 55 * w;
        let mut edge = EdgeFrameInput::default();
        for (i, column) in edge.columns.iter_mut().enumerate() {
            *column = ints(base + i * w..base + (i + 1) * w);
        }
        for (i, curve) in edge.curves.iter_mut().enumerate() {
            *curve = floats(base + (3 + i) * w);
        }
        let block_width = (w / 64).max(1);
        for eye in 0..2 {
            let mut infos = vec![0.0_f32; 32 * LIGHT_INFO_STRIDE];
            for k in 0..32 {
                let start = base + (7 + eye * 32 + k) * w;
                for (target, bits) in infos[k * LIGHT_INFO_STRIDE..k * LIGHT_INFO_STRIDE + w]
                    .iter_mut()
                    .zip(&words[start..start + w])
                {
                    *target = f32::from_bits(*bits);
                }
            }
            edge.light_infos[eye] = infos;
            let mut blocks = vec![0_i32; 1024];
            for x in 0..w {
                let block = (x / block_width).min(63);
                let start = base + 71 * w + (eye * w + x) * 16;
                for k in 0..16 {
                    blocks[block * 16 + k] =
                        blocks[block * 16 + k].wrapping_add(words[start + k] as i32);
                }
            }
            edge.histogram[eye] = blocks;
        }
        Ok(CompensationCollectedStatistics {
            histogram,
            edge,
            ..Default::default()
        })
    }
}

struct ResidentStatisticsViews {
    descriptor: ImageDescriptor,
    _frame: Arc<Mutex<GpuStatisticsFrame>>,
}

impl LentStatisticsViews for ResidentStatisticsViews {
    fn statistics(&self) -> [ImageSpan<'_>; 2] {
        let view = ImageSpan {
            data: &[],
            row_stride: 0,
            descriptor: self.descriptor,
        };
        [view, view]
    }
}

/// 一次前置编码出来的四张纹理：两张裁剪图与两张模糊图。
struct EncodedPreparation {
    crops: [GlUint; 2],
    blurs: [GlUint; 2],
}

/// GLES resampling and reduction workspace shared with the photometric solver.
pub struct GlesStatistics {
    context: SharedGlesContext,
    api: Arc<GlApi>,
    cache: GlesResourceCache,
    frame: Option<Arc<Mutex<GpuStatisticsFrame>>>,
}

/// 校验前置的两路输入与几何，返回输出描述。
fn validate_inputs(
    first: &ImageSpan<'_>,
    second: &ImageSpan<'_>,
    window: &AiCompensationWindow,
) -> Result<ImageDescriptor> {
    first.validate()?;
    second.validate()?;
    validate_geometry(first.descriptor, second.descriptor, window)
}

fn validate_geometry(
    a: ImageDescriptor,
    b: ImageDescriptor,
    window: &AiCompensationWindow,
) -> Result<ImageDescriptor> {
    if a.width != b.width
        || a.height != b.height
        || a.sample != b.sample
        || a.channels != b.channels
    {
        return Err(platform_error(
            ErrorCode::IncompatibleSurface,
            "补偿前置的两路尺寸或像素格式不一致",
        ));
    }
    if a.sample != SampleType::Unorm8
        || !a.has_alpha
        || (a.channels != ChannelOrder::Rgba && a.channels != ChannelOrder::Bgra)
    {
        return Err(platform_error(
            ErrorCode::Unsupported,
            "补偿前置只实现了 8 bit 四通道带 alpha 的输入",
        ));
    }
    if window.width == 0
        || window.height == 0
        || window.roi_height == 0
        || window.top >= a.height
        || window.roi_height > a.height - window.top
    {
        return Err(platform_error(
            ErrorCode::InvalidArgument,
            "补偿前置的裁剪窗口或 DSP 网格不合法",
        ));
    }
    let mut target = a;
    target.width = window.width;
    target.height = window.height;
    target.valid_region = Rect::default();
    Ok(target)
}

/// 倒着上传一张图。旧实现那条的源是倒置的 warp 纹理，裁剪按 `source_flipped = true` 采——
/// 这里翻与不翻不是逐位等价的。
///
/// `upload_bgra8` 会换 R/B——旧实现的 `uploadBgra8` 也换，所以纹理里两边都是真 RGB。读回那
/// 一侧同样换回来，于是字节序一路一致。
fn upload_flipped(
    api: &GlApi,
    cache: &mut GlesResourceCache,
    slot: &str,
    image: &ImageSpan<'_>,
) -> Result<GlUint> {
    let width = image.descriptor.width as usize;
    let height = image.descriptor.height as usize;
    let row_bytes = width * 4;
    let mut flipped = vec![0_u8; row_bytes * height];
    for (row, target) in flipped.chunks_exact_mut(row_bytes).enumerate() {
        let source = image
            .row(height - 1 - row)
            .get(..row_bytes)
            .ok_or_else(|| platform_error(ErrorCode::OutOfBounds, "补偿前置的输入行越界"))?;
        target.copy_from_slice(source);
    }
    upload_bgra8(api, cache, slot, &flipped, width, height, row_bytes)
}

/// 两眼各自上传、裁剪、模糊。只编码 GPU 工作，不读回。
#[derive(Clone, Copy)]
pub(crate) enum WarpSource<'a> {
    Host([ImageSpan<'a>; 2]),
    Textures(ImageDescriptor, [GlUint; 2]),
}

impl WarpSource<'_> {
    pub(crate) fn descriptor(self) -> ImageDescriptor {
        match self {
            Self::Host(pair) => pair[0].descriptor,
            Self::Textures(d, _) => d,
        }
    }
}

fn encode_preparation(
    context: &mut GlesContext,
    api: &GlApi,
    cache: &mut GlesResourceCache,
    source: WarpSource<'_>,
    window: &AiCompensationWindow,
) -> Result<EncodedPreparation> {
    let source_height = source.descriptor().height as f32;
    let width = window.width as usize;
    let height = window.height as usize;
    let mut crops = [0; 2];
    let mut blurs = [0; 2];
    for eye in 0..2 {
        let prefix = format!("studio.compensation.{eye}");
        let mut upload_profile = ProfileScope::new("compensation.gles.upload");
        let source = match source {
            WarpSource::Textures(_, textures) => textures[eye],
            WarpSource::Host(pair) => {
                upload_flipped(api, cache, &format!("{prefix}.input"), &pair[eye])?
            }
        };
        upload_profile.finish();

        let mut dispatch_profile = ProfileScope::new("compensation.gles.dispatch");
        let crop = ResampleOptions {
            filter: ResampleFilter::LinearHalf,
            sampling: ResampleSampling::Native,
            source_flipped: true,
            crop_offset: window.top as f32 / source_height,
            crop_scale: window.roi_height as f32 / source_height,
            ..ResampleOptions::default()
        };
        let cropped = encode_ai_resample(
            context,
            cache,
            source,
            width,
            height,
            &crop,
            &format!("{prefix}.crop"),
        )?;
        let blur = ResampleOptions {
            filter: ResampleFilter::GaussianSigma15,
            sampling: ResampleSampling::Native,
            source_flipped: true,
            ..ResampleOptions::default()
        };
        let blurred = encode_ai_resample(
            context,
            cache,
            cropped,
            width,
            height,
            &blur,
            &format!("{prefix}.blur"),
        )?;
        dispatch_profile.finish();
        crops[eye] = cropped;
        blurs[eye] = blurred;
    }
    Ok(EncodedPreparation { crops, blurs })
}

impl GlesStatistics {
    fn read_back(
        &mut self,
        slot: &str,
        texture: GlUint,
        target: &ImageDescriptor,
    ) -> Result<ImageBuffer> {
        let mut image = ImageBuffer::allocate(*target)?;
        let framebuffer = self.cache.framebuffer(slot)?;
        // **翻两次。** 着色器按 `size.y-1-y` 写，读回时 GL 的 framebuffer 首行又在底部；两次
        // 合起来才回到自上而下。
        let stride = image.row_stride;
        read_back_bgra8(
            &self.api,
            framebuffer,
            texture,
            target.width as usize,
            target.height as usize,
            true,
            &mut image.pixels,
            stride,
        )?;
        Ok(image)
    }

    /// 主机可读的那条前置：编码之后读回。`materialize_crops` 为假时不读裁剪图（分析只消费
    /// 模糊图；裁剪图留作 GPU 中间结果，只有诊断用的 `prepare` 才要它）。
    fn prepare_host(
        &mut self,
        first: &ImageSpan<'_>,
        second: &ImageSpan<'_>,
        window: &AiCompensationWindow,
        materialize_crops: bool,
    ) -> Result<CompensationPreparedImages> {
        let target = validate_inputs(first, second, window)?;
        let encoded = {
            let shared = Arc::clone(&self.context);
            let mut context = lock(&shared)?;
            context.make_current()?;
            let _profile = ProfileScope::new("compensation.gles.prepare");
            encode_preparation(
                &mut context,
                &self.api,
                &mut self.cache,
                WarpSource::Host([*first, *second]),
                window,
            )?
        };
        // 两眼都提交之后才做第一次阻塞读回，免得 CPU 在两次独立前置之间排空 GPU 队列。
        let mut result = CompensationPreparedImages::default();
        for eye in 0..2 {
            let prefix = format!("studio.compensation.{eye}");
            if materialize_crops {
                let _profile = ProfileScope::new("compensation.gles.read_crop");
                result.cropped[eye] = self.read_back(
                    &format!("{prefix}.crop.readback"),
                    encoded.crops[eye],
                    &target,
                )?;
            }
            let _profile = ProfileScope::new("compensation.gles.read_blur");
            result.statistics[eye] = self.read_back(
                &format!("{prefix}.blur.readback"),
                encoded.blurs[eye],
                &target,
            )?;
        }
        Ok(result)
    }
}

fn valid_unit(value: f32) -> bool {
    value.is_finite() && (0.0..=1.0).contains(&value)
}

impl CompensationPixelStatistics for GlesStatistics {
    // 复用 host provider 带守卫的 ARM 转换，保留逐行 half 累加。工作线程上的 FPCR 检查在
    // 不兼容的环境里退回可移植舍入；非 ARM 的构建同样可移植。
    fn histogram(
        &mut self,
        a: &ImageSpan<'_>,
        b: &ImageSpan<'_>,
        masked: f32,
        valid: f32,
    ) -> Result<HistogramStatistics> {
        let _profile = ProfileScope::new("compensation.cpu.histogram");
        collect_histogram_statistics(a, b, masked, valid, HalfRounding::NativeFp16)
    }

    fn color(
        &mut self,
        a: &ImageSpan<'_>,
        b: &ImageSpan<'_>,
        mask: &ImageSpan<'_>,
        geometry: &ColorColumnGeometry,
    ) -> Result<ColorStatistics> {
        let _profile = ProfileScope::new("compensation.cpu.color");
        collect_color_statistics(a, b, mask, geometry, HalfRounding::NativeFp16)
    }

    fn edge(
        &mut self,
        a: &ImageSpan<'_>,
        b: &ImageSpan<'_>,
        threshold: f32,
    ) -> Result<EdgeFrameInput> {
        let _profile = ProfileScope::new("compensation.cpu.edge");
        collect_edge_frame_input(a, b, threshold, HalfRounding::NativeFp16)
    }
}

impl AiCompensationStatistics for GlesStatistics {
    fn prepare(
        &mut self,
        first: &ImageSpan<'_>,
        second: &ImageSpan<'_>,
        window: &AiCompensationWindow,
    ) -> Result<CompensationPreparedImages> {
        self.prepare_host(first, second, window, true)
    }

    fn prepare_views(
        &mut self,
        first: &ImageSpan<'_>,
        second: &ImageSpan<'_>,
        window: &AiCompensationWindow,
    ) -> Result<AiCompensationPreparedViews> {
        let prepared = self.prepare_host(first, second, window, false)?;
        Ok(AiCompensationPreparedViews {
            owner: Arc::new(prepared),
        })
    }

    fn prepare_analysis(
        &mut self,
        first: &ImageSpan<'_>,
        second: &ImageSpan<'_>,
        window: &AiCompensationWindow,
        thresholds: &AiCompensationThresholds,
    ) -> Result<AiCompensationAnalysisInputs> {
        self.analysis_from_warp(WarpSource::Host([*first, *second]), window, thresholds)
    }
}

impl GlesStatistics {
    /// Analyze a pair in the vertically flipped RGBA upload layout used by this resampler.
    ///
    /// # Errors
    /// Propagates texture preparation, reduction and photometric solver errors.
    pub fn analyze_texture_pair(
        &mut self,
        session: &mut crate::ai_compensation::AiCompensationSession,
        descriptor: ImageDescriptor,
        textures: [GlUint; 2],
    ) -> Result<crate::ai_compensation::AiCompensationFrame> {
        session.analyze_textures(descriptor, &mut |window, thresholds| {
            self.analysis_from_warp(
                WarpSource::Textures(descriptor, textures),
                window,
                thresholds,
            )
        })
    }

    fn prepare_warp(
        &mut self,
        source: WarpSource<'_>,
        window: &AiCompensationWindow,
        thresholds: &AiCompensationThresholds,
    ) -> Result<(Arc<Mutex<GpuStatisticsFrame>>, ImageDescriptor)> {
        let desc = source.descriptor();
        let (w, h) = (window.width, window.height);
        if !desc.has_alpha
            || !(32..=1920).contains(&w)
            || h > 16384
            || !valid_unit(thresholds.masked)
            || !valid_unit(thresholds.valid)
            || !valid_unit(thresholds.edge)
        {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "Invalid GPU statistics geometry or thresholds",
            ));
        }
        // 上一帧的资源还被谁持有（延迟的颜色采集、前置视图）时不能复用：换一份新的。
        let frame = match &self.frame {
            Some(frame) if Arc::strong_count(frame) == 1 => Arc::clone(frame),
            _ => {
                let fresh = Arc::new(Mutex::new(GpuStatisticsFrame::new(
                    &self.context,
                    Arc::clone(&self.api),
                )));
                self.frame = Some(Arc::clone(&fresh));
                fresh
            }
        };
        let descriptor = {
            let mut resident = lock(&frame)?;
            match source {
                WarpSource::Host(pair) => validate_inputs(&pair[0], &pair[1], window)?,
                WarpSource::Textures(d, _) => validate_geometry(d, d, window)?,
            };
            {
                let shared = Arc::clone(&self.context);
                let mut context = lock(&shared)?;
                context.make_current()?;
                let _profile = ProfileScope::new("compensation.gles.prepare");
                let encoded = encode_preparation(
                    &mut context,
                    &self.api,
                    &mut resident.cache,
                    source,
                    window,
                )?;
                resident.textures = encoded.blurs;
            }
            let mut descriptor = desc;
            descriptor.width = w;
            descriptor.height = h;
            descriptor.valid_region = Rect::default();
            resident.initialize(descriptor)?;
            descriptor
        };
        Ok((frame, descriptor))
    }

    #[cfg(all(feature = "cuda", target_os = "linux"))]
    pub(crate) fn encode_exposure(
        &mut self,
        source: WarpSource<'_>,
        window: &AiCompensationWindow,
        thresholds: &AiCompensationThresholds,
        output: GlUint,
    ) -> Status {
        let (frame, _) = self.prepare_warp(source, window, thresholds)?;
        let mut frame = lock(&frame)?;
        let mut context = lock(&self.context)?;
        context.make_current()?;
        frame.dispatch(
            &mut context,
            output,
            0,
            thresholds.masked,
            thresholds.valid,
            thresholds.edge,
        )?;
        for mode in [2, 3, 5] {
            frame.dispatch(&mut context, output, mode, 0.0, 0.0, 0.0)?;
        }
        Ok(())
    }

    fn analysis_from_warp(
        &mut self,
        source: WarpSource<'_>,
        window: &AiCompensationWindow,
        thresholds: &AiCompensationThresholds,
    ) -> Result<AiCompensationAnalysisInputs> {
        let (frame, descriptor) = self.prepare_warp(source, window, thresholds)?;
        let mut collected =
            lock(&frame)?.collect(thresholds.masked, thresholds.valid, thresholds.edge)?;
        let deferred = Arc::clone(&frame);
        collected.collect_color = Some(Box::new(move |geometry| lock(&deferred)?.color(geometry)));
        Ok(AiCompensationAnalysisInputs {
            prepared: AiCompensationPreparedViews {
                owner: Arc::new(ResidentStatisticsViews {
                    descriptor,
                    _frame: frame,
                }),
            },
            collected,
        })
    }
}

/// 建一份 GLES 的补偿统计前置口。
///
/// C++ 的 `makeGlesCompensationStatistics(GlesContext&)`。上下文与
/// [`StudioGlesCompute`](crate::gles_compute::StudioGlesCompute) 共享同一个
/// [`SharedGlesContext`]。
///
/// # Errors
///
/// 上下文未就绪（入口表没有加载）返回 [`ErrorCode::NotReady`]；互斥量中毒返回
/// [`ErrorCode::InternalError`]。
pub fn create_gles_compensation_statistics(
    context: SharedGlesContext,
) -> Result<SharedAiCompensationStatistics> {
    Ok(Arc::new(Mutex::new(GlesStatistics::new(context)?)))
}

impl GlesStatistics {
    /// Create the statistics workspace on the rendering context.
    ///
    /// # Errors
    /// Returns an error if the context is unavailable.
    pub fn new(context: SharedGlesContext) -> Result<Self> {
        let api = lock(&context)?.loaded_api()?;
        Ok(Self {
            cache: GlesResourceCache::new(Arc::clone(&api)),
            api,
            context,
            frame: None,
        })
    }
}
