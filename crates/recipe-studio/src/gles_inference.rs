// SPDX-License-Identifier: LicenseRef-Proprietary

//! OQ101 AI 重叠推理的 **GLES 实现**：同一张固定图、同一份权重，跑在 GPU 上。
//!
//! ## 它与 host 复刻是同一个模型，不是"另一个差不多的模型"
//!
//! 权重来自 [`ai_flow_model_view`]——**与 host 复刻共用同一份解码结果**。图也逐条对应
//! [`crate::ai_flow`] 里那张固定图（79 个卷积 + add / multiply / concat / align_corners
//! 放大）。两处各写一份图会分叉，而分叉的表现是"换了后端结果就变了"，不报错。
//!
//! 已核对：解密出来的 DJI Windows/Mac MNN 模型（`abc023446689def0`）与
//! `data/recipe-studio/ai_flow_model_*.bin` 的 79 条卷积记录逐条一致，权重逐位相同
//! （MNN 的 JSON dump 只有十进制文本舍入差）。所以这条路跑的就是产品模型本体。
//!
//! ## 张量布局：通道分块
//!
//! 每 4 个通道一张 `RGBA32F` 纹理的 tile，第 b 块横向拼在第 b 个 tile 上。这样 1×1 卷积
//! （这张图里的大头）一次 `imageLoad` 取 4 个通道，而不是逐通道各读一次。
//!
//! ## 数值
//!
//! 累加顺序与 host 一致：先 bias，再按 (输入通道, kernel 行, kernel 列) 递增累加。
//! **不关闭浮点收缩也做不到逐位一致**：GLSL 的 `+`/`*` 允许驱动重排与 fma，而 host 那份
//! 是标量顺序累加。所以这是一条**对拍上有差异**的实现，与 GLES 降采样那一步同一立场。
//!
//! NVIDIA 的纹理路径直接读取准备好的两眼，写 RG32F 流场租约。主机接口复用同一张推理图。

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use pano_contracts::{
    ChannelOrder, ImageSurface, InferenceProviding, InferenceRequest, ResourceAccess,
    ResourceDomainId, ResourceLease, WritableLease, immediate_completion,
};
use pano_core::profile::ProfileScope;
use pano_core::{Error, ErrorCode, Result, Status, domain};
use pano_provider_gles::gl_types::{
    GL_BUFFER_UPDATE_BARRIER_BIT, GL_FLOAT, GL_MAP_READ_BIT, GL_NEAREST, GL_RGBA32F,
    GL_SHADER_IMAGE_ACCESS_BARRIER_BIT, GL_SHADER_STORAGE_BARRIER_BIT, GL_SHADER_STORAGE_BUFFER,
    GL_STATIC_DRAW, GL_TEXTURE_2D, GL_TEXTURE_FETCH_BARRIER_BIT, GL_TEXTURE_MAG_FILTER,
    GL_TEXTURE_MIN_FILTER, GL_WRITE_ONLY, GlBoolean, GlInt, GlUint,
};
use pano_provider_gles::{GlApi, GlesContext, check_gl_error};
use pano_provider_host::{ImageSpan, view_as_span};

use crate::ai_flow::{
    AI_FLOW_INPUT_HEIGHT, AI_FLOW_INPUT_WIDTH, AI_FLOW_OUTPUT_HEIGHT, AI_FLOW_OUTPUT_WIDTH,
    AiFlowConvolution, ai_flow_model_view,
};
use crate::gles_compute::SharedGlesContext;
use crate::host_inference::{
    is_flow_surface, is_model_input, supports_overlap_request, write_flow_rows,
};

/// 图里一步的着色器原文。
const MODEL_SHADER: &str = include_str!("../shaders/gles_ai_flow_model.glsl");

/// 程序名。与 kernel 包同一套命名约定。
const PROGRAM_NAME: &str = "studio.ai_flow_model";

/// 回读程序名。
const READBACK_PROGRAM_NAME: &str = "studio.ai_flow_readback";

/// 回读着色器原文。`RGBA32F` 不是 color-renderable，所以走 SSBO 而不是 FBO。
const READBACK_SHADER: &str = include_str!("../shaders/gles_ai_flow_readback.glsl");

/// 模型输入的归一化。**图内不做归一化**：host 那份在 `make_model_input` 里做，这里
/// 逐字取同一个常量与同一个 alpha 门限。
#[expect(clippy::excessive_precision, reason = "常量与 C++ 源码逐字一致")]
const INPUT_SCALE: f32 = 0.007_842_999_882_996_082;

/// alpha 低于这个值的像素按黑色喂给模型。与 host / RKNN 两侧同一个阈值。
const VALID_ALPHA_THRESHOLD: u8 = 128;

fn platform_error(code: ErrorCode, message: impl Into<String>) -> Error {
    Error::new(domain::PLATFORM, code, message)
}

fn poisoned() -> Error {
    platform_error(ErrorCode::InternalError, "GLES 推理的互斥量已中毒")
}

fn lock<T: ?Sized>(mutex: &Mutex<T>) -> Result<MutexGuard<'_, T>> {
    mutex.lock().map_err(|_| poisoned())
}

/// 一张中间张量：通道分块的 `RGBA32F` 纹理与它的逻辑形状。
#[derive(Clone, Copy, Debug, Default)]
struct Tensor {
    texture: GlUint,
    channels: usize,
    height: usize,
    width: usize,
}

impl Tensor {
    fn blocks(self) -> usize {
        self.channels.div_ceil(4)
    }
}

/// 图的一步。与 host 的 `run_model_graph` 逐条对应。
#[derive(Clone, Copy, Debug)]
enum Step {
    /// 卷积：目标张量号、源张量号、算子号。
    ///
    /// **源必须显式给**：这张图里有四条跳接（59←14、76←12、95←63、106←78），
    /// 按"算子号减一"推源会在那四处读到错的张量，而图仍然跑得出结果。
    Convolution {
        destination: usize,
        source: usize,
        operation: usize,
    },
    /// 逐元素相加。
    Add {
        destination: usize,
        first: usize,
        second: usize,
    },
    /// 乘常量。
    Multiply { destination: usize, source: usize },
    /// 通道拼接。
    Concat {
        destination: usize,
        first: usize,
        second: usize,
    },
    /// align_corners 双线性放大到固定尺寸。
    Resize {
        destination: usize,
        source: usize,
        height: usize,
        width: usize,
    },
}

/// 固定图。**与 `ai_flow::run_model_graph` 逐行对应**：张量号相同、顺序相同。
///
/// 写成一张显式的表而不是循环生成：残差块的编号不连续（22/26/30/34/38/42/46），
/// 用循环推编号会在某一处偏一位，而偏一位的结果是一张仍然跑得出图的错图。
fn graph() -> Vec<Step> {
    // 顺序链上的卷积：源就是上一个张量号。跳接的那四条在下面显式写。
    let convolution = |operation: usize| Step::Convolution {
        destination: operation,
        source: operation - 1,
        operation,
    };
    let convolution_from = |operation: usize, source: usize| Step::Convolution {
        destination: operation,
        source,
        operation,
    };
    let add = |destination: usize, first: usize, second: usize| Step::Add {
        destination,
        first,
        second,
    };
    let concat = |destination: usize, first: usize, second: usize| Step::Concat {
        destination,
        first,
        second,
    };
    let resize = |destination: usize, source: usize, height: usize, width: usize| Step::Resize {
        destination,
        source,
        height,
        width,
    };
    let multiply = |destination: usize, source: usize| Step::Multiply {
        destination,
        source,
    };

    vec![
        // 主干。输入是张量 8（6 通道）。
        convolution(10),
        convolution(11),
        convolution(12),
        convolution(13),
        convolution(14),
        convolution(15),
        convolution(16),
        convolution(17),
        convolution(18),
        convolution(19),
        convolution(20),
        convolution(21),
        add(22, 21, 18),
        convolution(23),
        convolution(24),
        convolution(25),
        add(26, 25, 22),
        convolution(27),
        convolution(28),
        convolution(29),
        add(30, 29, 26),
        convolution(31),
        convolution(32),
        convolution(33),
        add(34, 33, 30),
        convolution(35),
        convolution(36),
        convolution(37),
        add(38, 37, 34),
        convolution(39),
        convolution(40),
        convolution(41),
        add(42, 41, 38),
        convolution(43),
        convolution(44),
        convolution(45),
        add(46, 45, 42),
        convolution(47),
        convolution(48),
        convolution(49),
        // output1 分支（第二张流场）。
        convolution(50),
        convolution(51),
        convolution(52),
        convolution(53),
        convolution(54),
        resize(56, 54, 24, 240),
        convolution(57),
        convolution(58),
        convolution_from(59, 14),
        convolution(60),
        convolution(61),
        convolution(62),
        convolution(63),
        convolution(64),
        convolution(65),
        concat(66, 58, 65),
        convolution(67),
        convolution(68),
        convolution(69),
        add(70, 56, 69),
        multiply(72, 70),
        resize(73, 72, 48, 480),
        convolution(74),
        convolution(75),
        convolution_from(76, 12),
        convolution(77),
        convolution(78),
        convolution(79),
        convolution(80),
        concat(81, 75, 80),
        convolution(82),
        convolution(83),
        convolution(84),
        add(85, 73, 84),
        // output0 分支（第一张流场）。**源是主干的 49，不是上一行的 85**：两条分支
        // 从同一处分叉。
        convolution_from(87, 49),
        convolution(88),
        convolution(89),
        convolution(90),
        convolution(91),
        resize(92, 91, 24, 240),
        convolution(93),
        convolution(94),
        convolution_from(95, 63),
        convolution(96),
        concat(97, 94, 96),
        convolution(98),
        convolution(99),
        convolution(100),
        add(101, 92, 100),
        multiply(102, 101),
        resize(103, 102, 48, 480),
        convolution(104),
        convolution(105),
        convolution_from(106, 78),
        convolution(107),
        concat(108, 105, 107),
        convolution(109),
        convolution(110),
        convolution(111),
        add(112, 103, 111),
    ]
}

/// Uniform locations are valid for the entire lifetime of the linked program.
#[derive(Clone, Copy)]
struct ConvolutionProgram {
    object: GlUint,
    size: GlInt,
    bias_base: GlInt,
    weight_base: GlInt,
    activation: GlInt,
    source_size: GlInt,
    output_channels: GlInt,
}

impl ConvolutionProgram {
    fn new(api: &GlApi, object: GlUint) -> Self {
        let uniform = |name| api.get_uniform_location(object, name);
        Self {
            object,
            size: uniform("size"),
            bias_base: uniform("bias_base"),
            weight_base: uniform("weight_base"),
            activation: uniform("activation"),
            source_size: uniform("source_size"),
            output_channels: uniform("output_channels"),
        }
    }
}

/// 常驻的 GPU 侧对象：程序、权重/偏置缓冲与每个张量号的纹理槽。
struct Resident {
    api: Arc<GlApi>,
    program: GlUint,
    readback: GlUint,
    weights: GlUint,
    weight_offsets: Vec<usize>,
    pointwise_programs: std::collections::BTreeMap<usize, ConvolutionProgram>,
    spatial_programs: std::collections::BTreeMap<usize, ConvolutionProgram>,
    biases: GlUint,
    /// 按张量号索引。纹理按需建、按形状复用——同一张图每帧的形状完全一样。
    tensors: Vec<Tensor>,
    steps: Vec<Step>,
}

impl Resident {
    fn create(context: &mut GlesContext) -> Result<Self> {
        let api = context.loaded_api()?;
        let program = context.compute_program(PROGRAM_NAME, MODEL_SHADER)?;
        let readback = context.compute_program(READBACK_PROGRAM_NAME, READBACK_SHADER)?;
        let view = ai_flow_model_view()?;
        let parameters = view.parameters();

        // Pack the same four output-channel weights contiguously for each input tap.
        // The shader still visits the taps in the model's original accumulation order.
        let mut pointwise_programs = std::collections::BTreeMap::new();
        if context.device_info().vendor.contains("NVIDIA") {
            for conv in view.convolutions().iter().filter(|c| is_dense_pointwise(c)) {
                if let std::collections::btree_map::Entry::Vacant(entry) =
                    pointwise_programs.entry(conv.input_count)
                {
                    let channels = conv.input_count;
                    let source = format!(
                        "#version 310 es\n#define INPUT_CHANNELS {channels}\n{}",
                        include_str!("../shaders/gles_ai_pointwise.glsl")
                    );
                    let program =
                        context.compute_program(&format!("ai.pointwise.{channels}"), &source)?;
                    entry.insert(ConvolutionProgram::new(&api, program));
                }
            }
        }
        let mut spatial_programs = std::collections::BTreeMap::new();
        if context.device_info().vendor.contains("NVIDIA") {
            for c in view.convolutions().iter().filter(|c| {
                let depthwise = c.group == c.input_count && c.group == c.output_count;
                ((c.group == 1 && c.kernel_x == 3) || (depthwise && matches!(c.kernel_x, 3 | 5)))
                    && c.kernel_y == c.kernel_x
                    && c.dilate_x == 1
                    && c.dilate_y == 1
                    && c.stride_x == c.stride_y
                    && c.pad_x == c.pad_y
            }) {
                let (channels, stride, pad) = (c.input_count, c.stride_x, c.pad_x);
                let depthwise = usize::from(c.group == c.input_count && c.group == c.output_count);
                let kernel = c.kernel_x;
                let source = format!(
                    "#version 310 es\n#define IN_CHANNELS {channels}\n#define STRIDE {stride}\n#define PAD {pad}\n#define DEPTHWISE {depthwise}\n#define KERNEL_SIZE {kernel}\n{}",
                    include_str!("../shaders/gles_ai_spatial.glsl")
                );
                let key = format!("ai.spatial.{depthwise}.{kernel}.{channels}.{stride}.{pad}");
                let program = context.compute_program(&key, &source)?;
                spatial_programs.insert(c.operation, ConvolutionProgram::new(&api, program));
            }
        }
        let mut packed = Vec::new();
        let mut weight_offsets = Vec::new();
        for conv in view.convolutions() {
            weight_offsets.resize(weight_offsets.len().max(conv.operation + 1), 0);
            weight_offsets[conv.operation] = packed.len() / 4;
            let taps = conv.kernel_x * conv.kernel_y * (conv.input_count / conv.group);
            for block in (0..conv.output_count).step_by(4) {
                for tap in 0..taps {
                    for channel in block..block + 4 {
                        packed.push(if channel < conv.output_count {
                            parameters[conv.weight_offset + channel * taps + tap]
                        } else {
                            0.0
                        });
                    }
                }
            }
        }
        let weights = api.gen_buffer();
        api.bind_buffer(GL_SHADER_STORAGE_BUFFER, weights);
        api.buffer_data(GL_SHADER_STORAGE_BUFFER, &packed, GL_STATIC_DRAW);

        let biases = api.gen_buffer();
        api.bind_buffer(GL_SHADER_STORAGE_BUFFER, biases);
        api.buffer_data(GL_SHADER_STORAGE_BUFFER, parameters, GL_STATIC_DRAW);
        check_gl_error(&api, "AI 模型权重上传")?;

        Ok(Self {
            api,
            program,
            readback,
            weights,
            weight_offsets,
            pointwise_programs,
            spatial_programs,
            biases,
            tensors: vec![Tensor::default(); 114],
            steps: graph(),
        })
    }

    /// 取（或建）一个张量槽。形状变了就重建纹理——建纹理比每帧重建便宜得多。
    fn tensor(
        &mut self,
        index: usize,
        channels: usize,
        height: usize,
        width: usize,
    ) -> Result<Tensor> {
        let blocks = channels.div_ceil(4);
        let texture_width = width
            .checked_mul(blocks)
            .ok_or_else(|| platform_error(ErrorCode::OutOfBounds, "AI 模型张量宽度溢出"))?;
        let slot = self
            .tensors
            .get_mut(index)
            .ok_or_else(|| platform_error(ErrorCode::OutOfBounds, "AI 模型张量号越界"))?;
        if slot.texture == 0
            || slot.channels != channels
            || slot.height != height
            || slot.width != width
        {
            if slot.texture != 0 {
                self.api.delete_texture(slot.texture);
            }
            let texture = self.api.gen_texture();
            self.api.bind_texture(GL_TEXTURE_2D, texture);
            self.api.tex_storage_2d(
                GL_TEXTURE_2D,
                1,
                GL_RGBA32F,
                texture_width as GlInt,
                height as GlInt,
            );
            self.api
                .tex_parameter_i(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST as GlInt);
            self.api
                .tex_parameter_i(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST as GlInt);
            *slot = Tensor {
                texture,
                channels,
                height,
                width,
            };
            check_gl_error(&self.api, "AI 模型张量纹理").map_err(|error| {
                error
                    .with("tensor", index)
                    .with("channels", channels)
                    .with("height", height)
                    .with("width", width)
                    .with("textureWidth", texture_width)
            })?;
        }
        Ok(*slot)
    }
}

/// GLES 上的 AI 重叠推理。见模块文档。
pub struct StudioGlesInference {
    context: SharedGlesContext,
    access: Arc<dyn ResourceAccess>,
    domain: ResourceDomainId,
    texture_io: Option<(Arc<pano_provider_gles::GlesResourcePool>, GlUint)>,
    resident: Mutex<Option<Resident>>,
    inferences: AtomicUsize,
}

impl core::fmt::Debug for StudioGlesInference {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter
            .debug_struct("StudioGlesInference")
            .field("domain", &self.domain)
            .field("inferences", &self.inference_count())
            .finish_non_exhaustive()
    }
}

/// Compile the native model surface kernels in the current GLES context.
/// # Errors
/// Returns an error for unsupported shader image formats.
pub fn texture_io_program(ctx: &mut GlesContext) -> Result<GlUint> {
    ctx.compute_program(
        "ai.model.io",
        include_str!("../shaders/gles_ai_model_io.glsl"),
    )
}

impl StudioGlesInference {
    /// 以共享 GLES 上下文、资源访问器与本 provider 的资源域构造。
    ///
    /// 上下文必须已经初始化：构造时要编译 program 并上传权重。
    ///
    /// # Errors
    ///
    /// 上下文未就绪、program 编译失败、权重资产非法或 GL 报错时返回对应错误。
    pub fn create(
        context: SharedGlesContext,
        access: Arc<dyn ResourceAccess>,
        domain: ResourceDomainId,
    ) -> Result<Self> {
        let resident = {
            let mut guard = lock(&context)?;
            guard.make_current()?;
            Resident::create(&mut guard)?
        };
        Ok(Self {
            context,
            access,
            domain,
            texture_io: None,
            resident: Mutex::new(Some(resident)),
            inferences: AtomicUsize::new(0),
        })
    }

    /// Bind this model to GLES input and output leases on NVIDIA.
    ///
    /// # Errors
    /// Returns a shader or context error if native RG32F storage is unavailable.
    pub fn with_texture_io(
        mut self,
        pool: Arc<pano_provider_gles::GlesResourcePool>,
    ) -> Result<Self> {
        let program = {
            let mut ctx = lock(&self.context)?;
            ctx.make_current()?;
            texture_io_program(&mut ctx)?
        };
        self.domain = pano_provider_gles::GLES_DOMAIN;
        self.texture_io = Some((pool, program));
        Ok(self)
    }

    fn submit_textures(
        &self,
        inputs: &[ImageSurface],
        outputs: &mut [WritableLease],
        pool: &pano_provider_gles::GlesResourcePool,
        program: GlUint,
    ) -> Result<Vec<ResourceLease>> {
        let ctx = GlesContext::lock_after(&self.context, inputs.iter().map(ImageSurface::ready))?;
        ctx.make_current()?;
        let mut resident = lock(&self.resident)?;
        let r = resident
            .as_mut()
            .ok_or_else(|| platform_error(ErrorCode::NotReady, "Missing model"))?;
        let api = Arc::clone(&r.api);
        let input = r.tensor(8, 6, AI_FLOW_INPUT_HEIGHT, AI_FLOW_INPUT_WIDTH)?;
        api.use_program(program);
        for (eye, name) in ["first_image", "second_image"].into_iter().enumerate() {
            let texture = pool.texture_for(inputs[eye].lease().descriptor())?;
            api.active_texture(pano_provider_gles::gl_types::GL_TEXTURE0 + eye as u32);
            api.bind_texture(GL_TEXTURE_2D, texture);
            api.uniform_1i(location(&api, program, name), eye as i32);
        }
        api.bind_image_texture(0, input.texture, 0, 0, 0, GL_WRITE_ONLY, GL_RGBA32F);
        api.uniform_1f(location(&api, program, "scale"), INPUT_SCALE);
        api.uniform_1f(location(&api, program, "zero"), 0.0);
        api.uniform_1i(location(&api, program, "publish_flow"), 0);
        api.dispatch_compute(
            input.width.div_ceil(16) as u32,
            input.height.div_ceil(8) as u32,
            1,
        );
        api.memory_barrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
        let tensors = execute_graph(r, input)?;
        api.use_program(program);
        api.uniform_1i(location(&api, program, "publish_flow"), 1);
        for (out, tensor) in outputs.iter().zip(tensors) {
            let target = pool.texture_for(out.descriptor())?;
            api.bind_image_texture(
                0,
                tensor.texture,
                0,
                0,
                0,
                pano_provider_gles::gl_types::GL_READ_ONLY,
                GL_RGBA32F,
            );
            api.bind_image_texture(
                1,
                target,
                0,
                0,
                0,
                GL_WRITE_ONLY,
                pano_provider_gles::gl_types::GL_RG32F,
            );
            api.dispatch_compute(
                tensor.width.div_ceil(16) as u32,
                tensor.height.div_ceil(8) as u32,
                1,
            );
        }
        api.memory_barrier(
            GL_SHADER_IMAGE_ACCESS_BARRIER_BIT
                | GL_TEXTURE_FETCH_BARRIER_BIT
                | pano_provider_gles::gl_types::GL_FRAMEBUFFER_BARRIER_BIT,
        );
        check_gl_error(&api, "AI flow texture publication")?;
        let ready = ctx.publish_completion()?;
        let published = outputs
            .iter_mut()
            .map(|o| core::mem::take(o).publish(ready.clone()))
            .collect::<Result<_>>()?;
        self.inferences.fetch_add(1, Ordering::Relaxed);
        Ok(published)
    }

    /// 成功跑过几次。
    #[must_use]
    pub fn inference_count(&self) -> usize {
        self.inferences.load(Ordering::Relaxed)
    }
}

impl Drop for StudioGlesInference {
    fn drop(&mut self) {
        if let Ok(guard) = self.context.lock()
            && guard.make_current().is_ok()
            && let Ok(slot) = self.resident.get_mut()
            && let Some(r) = slot.take()
        {
            // The graph aliases input tensor 8 as tensor 9.
            let textures: std::collections::BTreeSet<_> = r
                .tensors
                .iter()
                .map(|t| t.texture)
                .filter(|t| *t != 0)
                .collect();
            for texture in textures {
                r.api.delete_texture(texture);
            }
            r.api.delete_buffer(r.weights);
            r.api.delete_buffer(r.biases);
        }
    }
}

impl InferenceProviding for StudioGlesInference {
    fn supports(&self, request: &InferenceRequest) -> bool {
        supports_overlap_request(request)
            && (self.texture_io.is_none() || request.input.channels == ChannelOrder::Rgba)
    }

    fn requires_per_session_instance(&self) -> bool {
        true
    }

    fn submit(
        &self,
        request: &InferenceRequest,
        inputs: &[ImageSurface],
        outputs: &mut [WritableLease],
    ) -> Result<Vec<ResourceLease>> {
        let _profile = ProfileScope::new("ai_flow.gles_model");
        if !self.supports(request) {
            return Err(platform_error(
                ErrorCode::Unsupported,
                format!("GLES 推理不支持这次请求：{}", request.model),
            ));
        }
        if inputs.len() != request.input_count as usize
            || outputs.len() != request.output_count as usize
        {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "提交的输入或输出数量与请求声明不一致",
            ));
        }
        for input in inputs {
            if !input.valid() || input.domain() != self.domain {
                return Err(platform_error(
                    ErrorCode::IncompatibleSurface,
                    "输入面无效或不在本 provider 的资源域上",
                ));
            }
            if !is_model_input(input.descriptor()) {
                return Err(platform_error(
                    ErrorCode::IncompatibleSurface,
                    "输入不是模型的固定输入张量尺寸/格式",
                ));
            }
        }
        for output in outputs.iter() {
            if !output.valid() || output.descriptor().domain != self.domain {
                return Err(platform_error(
                    ErrorCode::IncompatibleSurface,
                    "输出写租约无效或不在本 provider 的资源域上",
                ));
            }
            if !is_flow_surface(&request.output) {
                return Err(platform_error(
                    ErrorCode::IncompatibleSurface,
                    "输出不是模型的固定流场尺寸/格式",
                ));
            }
        }

        if let Some((pool, program)) = &self.texture_io {
            if inputs
                .iter()
                .any(|i| i.descriptor().channels != ChannelOrder::Rgba)
            {
                return Err(platform_error(
                    ErrorCode::IncompatibleSurface,
                    "Texture model requires RGBA8 inputs",
                ));
            }
            return self.submit_textures(inputs, outputs, pool, *program);
        }
        let first_view = self.access.map_read(&inputs[0])?;
        let second_view = self.access.map_read(&inputs[1])?;
        let first = view_as_span(first_view.as_ref(), inputs[0].descriptor())?;
        let second = view_as_span(second_view.as_ref(), inputs[1].descriptor())?;
        let packed = pack_model_input(&first, &second)?;
        drop(first_view);
        drop(second_view);

        let flows = {
            let guard = lock(&self.context)?;
            guard.make_current()?;
            let mut resident = lock(&self.resident)?;
            let resident = resident
                .as_mut()
                .ok_or_else(|| platform_error(ErrorCode::NotReady, "GLES 推理的常驻对象已释放"))?;
            run_graph(resident, &packed)?
        };

        // 顺序显式写出来：outputs[0] = first_to_second（output0），outputs[1] =
        // second_to_first（output1）。接反不会报错，只会让融合把两个方向弄颠倒。
        let mut published = Vec::with_capacity(outputs.len());
        for (slot, output) in outputs.iter_mut().enumerate() {
            let flow = flows
                .get(slot)
                .ok_or_else(|| platform_error(ErrorCode::InternalError, "模型输出路数不足"))?;
            write_flow_rows(
                self.access.as_ref(),
                output,
                &request.output,
                AI_FLOW_OUTPUT_HEIGHT,
                AI_FLOW_OUTPUT_WIDTH * 2,
                |row| {
                    let start = row.checked_mul(AI_FLOW_OUTPUT_WIDTH * 2)?;
                    flow.get(start..start.checked_add(AI_FLOW_OUTPUT_WIDTH * 2)?)
                        .map(<[f32]>::to_vec)
                },
            )?;
            published.push(core::mem::take(output).publish(immediate_completion())?);
        }
        self.inferences.fetch_add(1, Ordering::Relaxed);
        Ok(published)
    }
}

/// 两条带 → 模型的 6 通道输入，按通道分块打包成两张 `RGBA32F` 的字节。
///
/// 归一化与 alpha 门限与 host 的 `make_model_input` / `image_channel` 逐字相同。
fn pack_model_input(first: &ImageSpan<'_>, second: &ImageSpan<'_>) -> Result<Vec<f32>> {
    let width = AI_FLOW_INPUT_WIDTH;
    let height = AI_FLOW_INPUT_HEIGHT;
    // 6 个通道 → 2 块。纹理是 `width * blocks` 宽、`height` 高的 RGBA32F，**行主序**：
    // 第 y 行先放 block0 的 width 个 texel，紧接着 block1 的 width 个。按"整块连续"
    // 打包只有第 0 行是对的，其余每一行都会错位——图仍然跑得出结果。
    let blocks = 6_usize.div_ceil(4);
    let mut packed = vec![0.0_f32; width * blocks * height * 4];
    let row_texels = width * blocks;
    for (slot, image) in [first, second].into_iter().enumerate() {
        let channels = match image.descriptor.channels {
            ChannelOrder::R => 1,
            ChannelOrder::Rgb => 3,
            ChannelOrder::Rgba | ChannelOrder::Bgra => 4,
            _ => {
                return Err(platform_error(
                    ErrorCode::IncompatibleSurface,
                    "模型输入必须是 R / RGB / RGBA / BGRA",
                ));
            }
        };
        let has_alpha = channels == 4;
        let bgra = image.descriptor.channels == ChannelOrder::Bgra;
        for row in 0..height {
            for column in 0..width {
                let offset = row * image.row_stride + column * channels;
                let pixel = image.data.get(offset..offset + channels).ok_or_else(|| {
                    platform_error(ErrorCode::OutOfBounds, "模型输入的字节不够一整张图")
                })?;
                let gated = has_alpha && pixel[3] < VALID_ALPHA_THRESHOLD;
                for channel in 0..3 {
                    let physical = if channels == 1 {
                        0
                    } else if bgra {
                        2 - channel
                    } else {
                        channel
                    };
                    let value = if gated {
                        0.0
                    } else {
                        f32::from(pixel[physical]) * INPUT_SCALE - 1.0
                    };
                    let logical = slot * 3 + channel;
                    let block = logical / 4;
                    let lane = logical % 4;
                    packed[(row * row_texels + block * width + column) * 4 + lane] = value;
                }
            }
        }
    }
    Ok(packed)
}

/// 跑完整张图，返回两张流场（交错 rg，行优先）。
fn run_graph(resident: &mut Resident, packed: &[f32]) -> Result<[Vec<f32>; 2]> {
    let api = Arc::clone(&resident.api);
    let width = AI_FLOW_INPUT_WIDTH;
    let height = AI_FLOW_INPUT_HEIGHT;

    // 输入张量号 8：6 通道，两张 tile 横向拼。
    let input = resident.tensor(8, 6, height, width)?;
    api.bind_texture(GL_TEXTURE_2D, input.texture);
    api.pixel_store_i(pano_provider_gles::gl_types::GL_UNPACK_ALIGNMENT, 1);
    // **行长必须显式归零。** 它是上下文状态，不是本次调用的参数：同一上下文里
    // P010 转换那一步会把它设成 plane 的行长，残留下来会让这里的上传按错的行长排布，
    // 结果是整张输入被斜切——图仍然跑得出结果，只是每个像素都取自错的位置。
    api.pixel_store_i(pano_provider_gles::gl_types::GL_UNPACK_ROW_LENGTH, 0);
    // SAFETY: packed 恰有 width*height*2*4 个 f32，纹理是 width*2 × height 的 RGBA32F，
    // GL 按解包对齐 1 读取同样多的字节。
    unsafe {
        api.tex_sub_image_2d(
            GL_TEXTURE_2D,
            0,
            0,
            0,
            (width * 2) as GlInt,
            height as GlInt,
            pano_provider_gles::gl_types::GL_RGBA,
            GL_FLOAT,
            packed.as_ptr().cast::<core::ffi::c_void>(),
        );
    };
    check_gl_error(&api, "AI 模型输入上传")?;

    let [first, second] = execute_graph(resident, input)?;
    Ok([
        read_tensor(resident, first)?,
        read_tensor(resident, second)?,
    ])
}

fn execute_graph(resident: &mut Resident, input: Tensor) -> Result<[Tensor; 2]> {
    let api = Arc::clone(&resident.api);
    let program = resident.program;
    // 张量 9 是原图里那一步 `ConvertTensor(NCHW → NC4HW4)`。**通道分块本身就是那个
    // 布局**，所以它不是一步计算，而是同一块存储的别名。第一个卷积（算子 10）读的是 9。
    resident.tensors[9] = input;
    let view = ai_flow_model_view()?;
    api.bind_buffer_base(GL_SHADER_STORAGE_BUFFER, 3, resident.weights);
    api.bind_buffer_base(GL_SHADER_STORAGE_BUFFER, 4, resident.biases);
    for index in 0..resident.steps.len() {
        match resident.steps[index] {
            Step::Convolution {
                destination,
                source,
                operation,
            } => {
                let convolution = view.convolution(operation).ok_or_else(|| {
                    platform_error(
                        ErrorCode::InternalError,
                        "PISFlowAi 固定图引用了不存在的卷积",
                    )
                })?;
                let source = resident.tensors[source];
                dispatch_convolution(resident, source, destination, convolution)?;
            }
            Step::Add {
                destination,
                first,
                second,
            } => {
                let source = resident.tensors[first];
                let other = resident.tensors[second];
                let target =
                    resident.tensor(destination, source.channels, source.height, source.width)?;
                bind_step(resident, source, Some(other), target)?;
                set_common(resident, 2, source, target);
                api.uniform_1i(location(&api, program, "is_add"), 1);
                dispatch(&api, target)?;
            }
            Step::Multiply {
                destination,
                source,
            } => {
                let source = resident.tensors[source];
                let target =
                    resident.tensor(destination, source.channels, source.height, source.width)?;
                bind_step(resident, source, None, target)?;
                set_common(resident, 2, source, target);
                api.uniform_1i(location(&api, program, "is_add"), 0);
                api.uniform_1f(location(&api, program, "factor"), 2.0);
                dispatch(&api, target)?;
            }
            Step::Concat {
                destination,
                first,
                second,
            } => {
                let head = resident.tensors[first];
                let tail = resident.tensors[second];
                let target = resident.tensor(
                    destination,
                    head.channels + tail.channels,
                    head.height,
                    head.width,
                )?;
                // 两半各派一次：第一半写到第 0 块起，第二半写到 head.blocks() 块起。
                for (source, prior) in [(head, 0), (tail, head.blocks())] {
                    bind_step(resident, source, None, target)?;
                    set_common(resident, 3, source, target);
                    api.uniform_1i(location(&api, program, "prior_blocks"), prior as GlInt);
                    dispatch(&api, target)?;
                }
            }
            Step::Resize {
                destination,
                source,
                height,
                width,
            } => {
                let source = resident.tensors[source];
                let target = resident.tensor(destination, source.channels, height, width)?;
                bind_step(resident, source, None, target)?;
                set_common(resident, 1, source, target);
                dispatch(&api, target)?;
            }
        }
    }

    let flows = [resident.tensors[112], resident.tensors[85]];
    for tensor in flows {
        if tensor.channels != 2
            || tensor.height != AI_FLOW_OUTPUT_HEIGHT
            || tensor.width != AI_FLOW_OUTPUT_WIDTH
        {
            return Err(platform_error(
                ErrorCode::InternalError,
                "AI 模型的输出张量形状与流场契约不一致",
            ));
        }
    }
    Ok(flows)
}

fn location(api: &GlApi, program: GlUint, name: &str) -> GlInt {
    api.get_uniform_location(program, name)
}

fn bind_step(resident: &Resident, source: Tensor, other: Option<Tensor>, target: Tensor) -> Status {
    let api = &resident.api;
    api.use_program(resident.program);
    api.bind_image_texture(
        0,
        source.texture,
        0,
        pano_provider_gles::gl_types::GL_FALSE as GlBoolean,
        0,
        pano_provider_gles::gl_types::GL_READ_ONLY,
        GL_RGBA32F,
    );
    api.bind_image_texture(
        1,
        other.map_or(source.texture, |tensor| tensor.texture),
        0,
        pano_provider_gles::gl_types::GL_FALSE as GlBoolean,
        0,
        pano_provider_gles::gl_types::GL_READ_ONLY,
        GL_RGBA32F,
    );
    api.bind_image_texture(
        2,
        target.texture,
        0,
        pano_provider_gles::gl_types::GL_FALSE as GlBoolean,
        0,
        GL_WRITE_ONLY,
        GL_RGBA32F,
    );
    check_gl_error(api, "AI 模型绑定").map_err(|error| {
        error
            .with("sourceTexture", source.texture)
            .with("targetTexture", target.texture)
    })
}

fn set_common(resident: &Resident, mode: GlInt, source: Tensor, target: Tensor) {
    let api = &resident.api;
    let program = resident.program;
    api.uniform_1i(location(api, program, "mode"), mode);
    api.uniform_2i(
        location(api, program, "src_size"),
        source.width as GlInt,
        source.height as GlInt,
    );
    api.uniform_2i(
        location(api, program, "dst_size"),
        target.width as GlInt,
        target.height as GlInt,
    );
    api.uniform_1i(
        location(api, program, "src_channels"),
        source.channels as GlInt,
    );
    api.uniform_1i(
        location(api, program, "dst_channels"),
        target.channels as GlInt,
    );
}

fn is_dense_pointwise(c: &AiFlowConvolution) -> bool {
    c.group == 1
        && c.kernel_x == 1
        && c.kernel_y == 1
        && c.stride_x == 1
        && c.stride_y == 1
        && c.pad_x == 0
        && c.pad_y == 0
        && c.output_count % 4 == 0
        && c.input_count % 4 == 0
}

fn dispatch_convolution(
    resident: &mut Resident,
    source: Tensor,
    destination: usize,
    convolution: &AiFlowConvolution,
) -> Result<()> {
    if source.channels != convolution.input_count {
        return Err(platform_error(
            ErrorCode::InternalError,
            "PISFlowAi 固定图的张量形状与卷积不一致",
        )
        .with("operation", convolution.operation)
        .with("sourceChannels", source.channels)
        .with("expectedChannels", convolution.input_count)
        .with("sourceWidth", source.width)
        .with("sourceHeight", source.height));
    }
    let effective_height = convolution.dilate_y * (convolution.kernel_y - 1) + 1;
    let effective_width = convolution.dilate_x * (convolution.kernel_x - 1) + 1;
    let output_height = (source.height + 2 * convolution.pad_y)
        .checked_sub(effective_height)
        .ok_or_else(|| platform_error(ErrorCode::InternalError, "卷积输出高度为负"))?
        / convolution.stride_y
        + 1;
    let output_width = (source.width + 2 * convolution.pad_x)
        .checked_sub(effective_width)
        .ok_or_else(|| platform_error(ErrorCode::InternalError, "卷积输出宽度为负"))?
        / convolution.stride_x
        + 1;
    let target = resident.tensor(
        destination,
        convolution.output_count,
        output_height,
        output_width,
    )?;
    let specialized = if is_dense_pointwise(convolution) {
        resident.pointwise_programs.get(&convolution.input_count)
    } else {
        resident.spatial_programs.get(&convolution.operation)
    }
    .copied();
    if let Some(program) = specialized {
        let api = &resident.api;
        api.use_program(program.object);
        api.bind_image_texture(
            0,
            source.texture,
            0,
            0,
            0,
            pano_provider_gles::gl_types::GL_READ_ONLY,
            GL_RGBA32F,
        );
        api.bind_image_texture(2, target.texture, 0, 0, 0, GL_WRITE_ONLY, GL_RGBA32F);
        api.uniform_2i(program.size, target.width as GlInt, target.height as GlInt);
        api.uniform_1i(program.bias_base, convolution.bias_offset as GlInt);
        api.uniform_1i(
            program.weight_base,
            resident.weight_offsets[convolution.operation] as GlInt,
        );
        api.uniform_1i(
            program.activation,
            if convolution.relu6 {
                2
            } else {
                i32::from(convolution.relu)
            },
        );
        if convolution.kernel_x > 1 {
            api.uniform_2i(
                program.source_size,
                source.width as i32,
                source.height as i32,
            );
            api.uniform_1i(program.output_channels, target.channels as i32);
        }
        return dispatch(api, target);
    }
    let api = Arc::clone(&resident.api);
    let program = resident.program;
    bind_step(resident, source, None, target)?;
    set_common(resident, 0, source, target);
    api.uniform_1i(
        location(&api, program, "input_per_group"),
        (convolution.input_count / convolution.group) as GlInt,
    );
    api.uniform_1i(
        location(&api, program, "output_per_group"),
        (convolution.output_count / convolution.group) as GlInt,
    );
    api.uniform_2i(
        location(&api, program, "kernel"),
        convolution.kernel_x as GlInt,
        convolution.kernel_y as GlInt,
    );
    api.uniform_2i(
        location(&api, program, "stride"),
        convolution.stride_x as GlInt,
        convolution.stride_y as GlInt,
    );
    api.uniform_2i(
        location(&api, program, "pad"),
        convolution.pad_x as GlInt,
        convolution.pad_y as GlInt,
    );
    api.uniform_2i(
        location(&api, program, "dilate"),
        convolution.dilate_x as GlInt,
        convolution.dilate_y as GlInt,
    );
    api.uniform_1i(
        location(&api, program, "activation"),
        if convolution.relu6 {
            2
        } else if convolution.relu {
            1
        } else {
            0
        },
    );
    api.uniform_1i(
        location(&api, program, "weight_base"),
        resident.weight_offsets[convolution.operation] as GlInt,
    );
    api.uniform_1i(
        location(&api, program, "bias_base"),
        convolution.bias_offset as GlInt,
    );
    dispatch(&api, target)
}

fn dispatch(api: &GlApi, target: Tensor) -> Status {
    api.dispatch_compute(
        target.width.div_ceil(8) as GlUint,
        target.height.div_ceil(8) as GlUint,
        target.blocks() as GlUint,
    );
    // 每一步的输出都是下一步的 imageLoad 源，所以要 image 访问屏障；权重缓冲只读，
    // 不需要 buffer 屏障。
    api.memory_barrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_TEXTURE_FETCH_BARRIER_BIT);
    check_gl_error(api, "AI 模型派发").map_err(|error| {
        error
            .with("channels", target.channels)
            .with("height", target.height)
            .with("width", target.width)
    })
}

/// 把一张通道分块的张量读回主机，返回**交错**的前两个通道（流场就是 rg）。
fn read_tensor(resident: &Resident, tensor: Tensor) -> Result<Vec<f32>> {
    let raw = read_raw(resident, tensor)?;
    let plane = tensor.width * tensor.height;
    let mut flow = vec![0.0_f32; plane * 2];
    for index in 0..plane {
        let texel = texel_offset(tensor, index, 0);
        flow[index * 2] = raw[texel * 4];
        flow[index * 2 + 1] = raw[texel * 4 + 1];
    }
    Ok(flow)
}

/// 逻辑像素 `index`（行优先）在第 `block` 块上的 texel 下标。
///
/// 纹理是 `width * blocks` 宽的**行主序**分块布局：第 y 行先放 block0 的 width 个
/// texel，再放 block1 的。上传、着色器与回读三处必须用同一套下标。
fn texel_offset(tensor: Tensor, index: usize, block: usize) -> usize {
    let row = index / tensor.width;
    let column = index % tensor.width;
    row * tensor.width * tensor.blocks() + block * tensor.width + column
}

fn read_raw(resident: &Resident, tensor: Tensor) -> Result<Vec<f32>> {
    let api = &resident.api;
    let plane = tensor.width * tensor.height;
    let count = plane * tensor.blocks() * 4;
    let mut raw = vec![0.0_f32; count];
    let program = resident.readback;
    let buffer = api.gen_buffer();
    api.bind_buffer(GL_SHADER_STORAGE_BUFFER, buffer);
    api.buffer_data_uninit(
        GL_SHADER_STORAGE_BUFFER,
        count * size_of::<f32>(),
        pano_provider_gles::gl_types::GL_DYNAMIC_DRAW,
    );
    api.use_program(program);
    api.bind_image_texture(
        0,
        tensor.texture,
        0,
        pano_provider_gles::gl_types::GL_FALSE as GlBoolean,
        0,
        pano_provider_gles::gl_types::GL_READ_ONLY,
        GL_RGBA32F,
    );
    api.bind_buffer_base(GL_SHADER_STORAGE_BUFFER, 1, buffer);
    api.uniform_2i(
        api.get_uniform_location(program, "size"),
        tensor.width as GlInt,
        tensor.height as GlInt,
    );
    api.uniform_1i(
        api.get_uniform_location(program, "blocks"),
        tensor.blocks() as GlInt,
    );
    api.dispatch_compute(plane.div_ceil(64) as GlUint, 1, 1);
    api.memory_barrier(GL_SHADER_STORAGE_BARRIER_BIT | GL_BUFFER_UPDATE_BARRIER_BIT);
    check_gl_error(api, "AI 模型输出回读派发")?;
    api.bind_buffer(GL_SHADER_STORAGE_BUFFER, buffer);
    // SAFETY: 缓冲刚按 count*4 字节分配，映射区间就是它的全部；只读映射，且在本函数
    // 内 unmap 之前使用。屏障已保证 compute 的写入对主机可见。
    let mapped = unsafe {
        api.map_buffer_range(
            GL_SHADER_STORAGE_BUFFER,
            0,
            (count * size_of::<f32>()) as pano_provider_gles::gl_types::GlSizeiptr,
            GL_MAP_READ_BIT,
        )
    };
    if mapped.is_null() {
        let pending = api.get_error();
        api.delete_buffer(buffer);
        return Err(
            platform_error(ErrorCode::InternalError, "AI 模型回读缓冲映射失败")
                .with("glError", format!("0x{pending:04x}"))
                .with("bytes", count * size_of::<f32>()),
        );
    }
    // SAFETY: 映射非空且覆盖 count 个 f32；拷出后立即 unmap，不保留指针。
    unsafe {
        core::ptr::copy_nonoverlapping(mapped.cast::<f32>(), raw.as_mut_ptr(), count);
    }
    api.unmap_buffer(GL_SHADER_STORAGE_BUFFER);
    api.delete_buffer(buffer);
    Ok(raw)
}
