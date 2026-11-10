// SPDX-License-Identifier: LicenseRef-Proprietary

//! AI 输入的重采样：把一张 RGBA8 缩放到模型需要的尺寸，可选 5×5 高斯。
//!
//! 这个 kernel 的每一步都在**对齐一个具体的定点约定**，不是"缩放一下"：
//!
//! - 非 native 采样路径用整数累加复刻 Apple GPU 的双线性：权重量化到 1/256，四个 texel
//!   按 uint 相加后 `(sum + 2048) >> 12`。用 float 插值会在半个量化级上与 GPU 分叉。
//! - 写回前显式解析 UNORM8 的中点：只靠 float32 乘 255 会丢掉源值落在字节中点哪一侧的
//!   信息。
//! - `imageStore` 默认写的是 `size.y - 1 - at.y`——输出是**上下翻转**的：模型输入的行序
//!   与光栅方向相反。
//!
//! native 路径改用驱动的 `texture()` 采样，结果与上面那条**不同**。**哪一条是产品取决于
//! 平台**：旧实现 GLES 的产品级联每一次都传 native，定点那条复刻的是 Apple GPU 的双线性，
//! 给 Metal 那一侧用。所以配方在 GLES 上跑 AI 降采样时要选 native，否则模型的输入与产品
//! 不同，而那不会报错。

use pano_core::{Error, ErrorCode, Result, Status, domain};

use crate::context::GlesContext;
use crate::gl_api::check_gl_error;
use crate::gl_types::{
    GL_FALSE, GL_FRAMEBUFFER_BARRIER_BIT, GL_LINEAR, GL_RGBA8, GL_SHADER_IMAGE_ACCESS_BARRIER_BIT,
    GL_TEXTURE_2D, GL_TEXTURE_FETCH_BARRIER_BIT, GL_TEXTURE_MAG_FILTER, GL_TEXTURE_MIN_FILTER,
    GL_TEXTURE0, GL_WRITE_ONLY, GlBoolean, GlInt, GlUint,
};
use crate::resource_cache::{GlesResourceCache, TextureDescriptor};
use crate::transfer::{read_back_bgra8, upload_bgra8};

/// 源码逐字取自旧实现 dispatchAiResample 里的那段，不重打。native 路径靠在第一行之后插
/// 一个 `#define` 切换——两条路径除了采样函数之外完全一样，拆成两份源码反而容易漂移。
const AI_RESAMPLE_SHADER: &str = include_str!("../../shaders/ai_resample.glsl");

/// 滤波方式。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ResampleFilter {
    /// 双线性缩放。
    #[default]
    LinearHalf,
    /// 双线性缩放后再做 5×5 高斯（σ=1.5）。
    GaussianSigma15,
}

/// 采样方式。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ResampleSampling {
    /// 整数累加复刻 Apple GPU 的双线性。
    #[default]
    FixedPoint,
    /// 驱动的 `texture()` 采样。GLES 上的产品级联用它（见模块文档）。
    Native,
}

/// 重采样选项。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ResampleOptions {
    /// 滤波方式。
    pub filter: ResampleFilter,
    /// 采样方式。
    pub sampling: ResampleSampling,
    /// 源图是否上下翻转。
    pub source_flipped: bool,
    /// 纵向裁剪：采样 uv.y 映射到 [offset, offset + scale]。默认 0/1 表示不裁。
    pub crop_offset: f32,
    /// 见 `crop_offset`。
    pub crop_scale: f32,
    /// 写回时是否上下翻转。**默认翻**，因为那是模型输入的行序——旧实现的整条 GPU 级联
    /// 都在这个约定里，改默认值会静默改掉那条对照。
    ///
    /// 配方只在**最后一次**写回时给 `false`：stage 交出去的面在 GLES 域上是自上而下的，
    /// 而级联中间那几张仍然按旧约定倒置存、下一次用 `source_flipped` 抵消。这样每一次
    /// **采样**的纹素下标都与旧实现一字不差，只有最后一次的写入行号不同。
    pub flip_output: bool,
}

impl Default for ResampleOptions {
    fn default() -> Self {
        Self {
            filter: ResampleFilter::LinearHalf,
            sampling: ResampleSampling::FixedPoint,
            source_flipped: false,
            crop_offset: 0.0,
            crop_scale: 1.0,
            flip_output: true,
        }
    }
}

impl ResampleOptions {
    /// 校验纵向裁剪。
    ///
    /// # Errors
    ///
    /// 含非有限值、宽度非正或超出 [0,1] 时返回 [`ErrorCode::InvalidArgument`]。
    pub fn validate(&self) -> Status {
        if !self.crop_offset.is_finite() || !self.crop_scale.is_finite() {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "AI 重采样的纵向裁剪含非有限值",
            ));
        }
        // scale 为零会把整张图压成一行；负值会让 uv 反向且落在纹理外。
        if self.crop_scale <= 0.0
            || self.crop_offset < 0.0
            || self.crop_offset + self.crop_scale > 1.0
        {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "AI 重采样的纵向裁剪必须落在 [0,1] 内且宽度为正",
            ));
        }
        Ok(())
    }
}

/// 这个 kernel 的着色器源码。两种采样方式产出的源码**不同**——native 那份在第一行之后
/// 多一个 `#define NATIVE_SAMPLING`。暴露它是为了让"开关确实生效"可以被直接检查。
#[must_use]
pub fn resample_shader_source(sampling: ResampleSampling) -> String {
    let mut code = AI_RESAMPLE_SHADER.to_owned();
    if sampling == ResampleSampling::Native {
        // 插在 #version 之后：GLSL 要求 #version 必须是第一条非注释指令。
        let at = code.find('\n').map_or(0, |line| line + 1);
        code.insert_str(at, "#define NATIVE_SAMPLING\n");
    }
    code
}

fn invalid(message: &str) -> Error {
    Error::new(domain::PLATFORM, ErrorCode::InvalidArgument, message)
}

fn valid_size(width: usize, height: usize) -> bool {
    width != 0 && height != 0 && width <= 16384 && height <= 16384
}

/// 重采样到**调用方给的**那张纹理。流水线用这条：stage 的输出面由资源池发租约，不在这个
/// kernel 的缓存里。目标必须是 RGBA8、尺寸正好是 width×height——这一层拿到的是一个
/// `GlUint`，尺寸只有池知道，所以核对由发起方按描述符做。
///
/// # Errors
///
/// 纹理为零、尺寸不合法或选项非法返回 [`ErrorCode::InvalidArgument`]；上下文未就绪、
/// 编译失败或 GL 报错时返回对应错误（绑定输出图像失败时带上纹理名与尺寸）。
pub fn encode_ai_resample_into(
    context: &mut GlesContext,
    target_texture: GlUint,
    source_texture: GlUint,
    width: usize,
    height: usize,
    options: &ResampleOptions,
) -> Status {
    if target_texture == 0 {
        return Err(invalid("AI 重采样缺少输出纹理"));
    }
    if source_texture == 0 {
        return Err(invalid("AI 重采样缺少输入纹理"));
    }
    if !valid_size(width, height) {
        return Err(invalid("AI 重采样的输出尺寸不合法"));
    }
    options.validate()?;
    context.make_current()?;
    let program_name = if options.sampling == ResampleSampling::Native {
        "ai_resample.native"
    } else {
        "ai_resample.fixed"
    };
    let code = resample_shader_source(options.sampling);
    let program = context.compute_program(program_name, &code)?;

    let api = context.loaded_api()?;
    api.use_program(program);
    api.active_texture(GL_TEXTURE0);
    api.bind_texture(GL_TEXTURE_2D, source_texture);
    api.tex_parameter_i(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR as GlInt);
    api.tex_parameter_i(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR as GlInt);
    let uniform = |name: &str| api.get_uniform_location(program, name);
    api.uniform_1i(uniform("source_image"), 0);
    api.uniform_1i(
        uniform("source_flipped"),
        GlInt::from(options.source_flipped),
    );
    api.uniform_1i(uniform("flip_output"), GlInt::from(options.flip_output));
    api.uniform_2f(uniform("crop_y"), options.crop_offset, options.crop_scale);
    api.uniform_1i(
        uniform("gaussian"),
        GlInt::from(options.filter == ResampleFilter::GaussianSigma15),
    );
    // **绑定输出图像之后单独查一次错。** 目标纹理来自调用方，而"纹理名在当前上下文里不
    // 存在"报的是 GL_INVALID_VALUE；带上纹理名与尺寸，因为这类错误最常见的成因是纹理
    // 是在**另一个 GL 上下文**里建的。
    api.bind_image_texture(
        0,
        target_texture,
        0,
        GL_FALSE as GlBoolean,
        0,
        GL_WRITE_ONLY,
        GL_RGBA8,
    );
    check_gl_error(&api, "AI 重采样：绑定输出图像").map_err(|error| {
        error
            .with("target", target_texture)
            .with("width", width)
            .with("height", height)
    })?;
    api.dispatch_compute(
        width.div_ceil(16) as GlUint,
        height.div_ceil(16) as GlUint,
        1,
    );
    api.memory_barrier(
        GL_SHADER_IMAGE_ACCESS_BARRIER_BIT
            | GL_FRAMEBUFFER_BARRIER_BIT
            | GL_TEXTURE_FETCH_BARRIER_BIT,
    );
    check_gl_error(&api, "AI 重采样派发")
}

/// 重采样到缓存里的 RGBA8 纹理，返回它。
///
/// # Errors
///
/// 同 [`encode_ai_resample_into`]。
pub fn encode_ai_resample(
    context: &mut GlesContext,
    cache: &mut GlesResourceCache,
    source_texture: GlUint,
    width: usize,
    height: usize,
    options: &ResampleOptions,
    slot: &str,
) -> Result<GlUint> {
    if source_texture == 0 {
        return Err(invalid("AI 重采样缺少输入纹理"));
    }
    if !valid_size(width, height) {
        return Err(invalid("AI 重采样的输出尺寸不合法"));
    }
    options.validate()?;
    context.make_current()?;
    // 缓存里的那张目标纹理。派发本身与"目标从哪来"无关，所以它只有一份实现。
    let target = cache.texture(
        slot,
        &TextureDescriptor {
            internal_format: GL_RGBA8,
            width,
            height,
            linear_filter: false,
        },
    )?;
    encode_ai_resample_into(
        context,
        target.object,
        source_texture,
        width,
        height,
        options,
    )?;
    Ok(target.object)
}

/// 便利入口：上传、重采样、读回。每张缓冲需要 height 行、每行至少 width*4 字节。
///
/// # Errors
///
/// 上传、重采样或读回失败时返回对应错误。
#[expect(clippy::too_many_arguments, reason = "与 C++ 的 aiResample 逐项对应")]
pub fn ai_resample(
    context: &mut GlesContext,
    cache: &mut GlesResourceCache,
    source: &[u8],
    source_width: usize,
    source_height: usize,
    source_row_stride: usize,
    width: usize,
    height: usize,
    options: &ResampleOptions,
    destination: &mut [u8],
    destination_row_stride: usize,
) -> Status {
    context.make_current()?;
    let api = context.loaded_api()?;
    let texture = upload_bgra8(
        &api,
        cache,
        "ai_resample.input",
        source,
        source_width,
        source_height,
        source_row_stride,
    )?;
    let target = encode_ai_resample(
        context,
        cache,
        texture,
        width,
        height,
        options,
        "ai_resample.output",
    )?;
    let framebuffer = cache.framebuffer("ai_resample.readback")?;
    // 翻**两次**：着色器在 imageStore 里按 `size.y-1-y` 写，读回时 GL 的 framebuffer 首行
    // 又在底部。两次翻转合起来才回到自上而下。
    read_back_bgra8(
        &api,
        framebuffer,
        target,
        width,
        height,
        true,
        destination,
        destination_row_stride,
    )
}
