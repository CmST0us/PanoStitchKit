// SPDX-License-Identifier: LicenseRef-Proprietary

//! 全局旋转：把等距柱状全景按一个 3×3 旋转重采样。
//!
//! 这是第一个搬进 GLES provider 的 kernel 包，也是拆分方式的样板：kernel 只认纹理，着色器
//! 源码属于 kernel 包，上下文与资源缓存是传进来的。
//!
//! 着色器里的常量直接取自 Metal 实现的位型（`uintBitsToFloat`），不是数学上的 π——数学
//! π 高一个 ULP。这些常量本身并不能对齐驱动的三角函数与光栅坐标，经度接缝上的剩余差异
//! 仍在记录中。

use pano_contracts::{
    GlobalRotation3, Rgba16FloatBuffer, Rgba16FloatSpan, validate_global_rotation,
};
use pano_core::{Error, ErrorCode, Result, Status, domain};

use crate::context::GlesContext;
use crate::gl_api::check_gl_error;
use crate::gl_types::{
    GL_FALSE, GL_FRAMEBUFFER_BARRIER_BIT, GL_RGBA16F, GL_SHADER_IMAGE_ACCESS_BARRIER_BIT,
    GL_TEXTURE_2D, GL_TEXTURE_UPDATE_BARRIER_BIT, GL_TEXTURE0, GL_WRITE_ONLY, GlBoolean, GlUint,
};
use crate::resource_cache::{GlesResourceCache, TextureDescriptor};
use crate::transfer::{read_back_rgba16_float, upload_rgba16_float};

const PROGRAM_NAME: &str = "global_rotation";

/// 源码逐字取自旧实现的 kGlobalRotationCompute，不重打。
const GLOBAL_ROTATION_COMPUTE: &str = include_str!("../../shaders/global_rotation.glsl");

fn invalid(message: &str) -> Error {
    Error::new(domain::PLATFORM, ErrorCode::InvalidArgument, message)
}

/// 派发到**调用方给的**输出纹理。流水线里用这一条：执行器已经分配好了输出面，让 kernel
/// 再去缓存里建一张就多一次全尺寸拷贝。
///
/// # Errors
///
/// 纹理为零或尺寸为空返回 [`ErrorCode::InvalidArgument`]；上下文未就绪、编译失败或 GL
/// 报错时返回对应错误。
pub fn encode_global_rotation_into(
    context: &mut GlesContext,
    target: GlUint,
    input_texture: GlUint,
    rotation: &GlobalRotation3,
    output_width: usize,
    output_height: usize,
) -> Status {
    if target == 0 {
        return Err(invalid("全局旋转缺少输出纹理"));
    }
    if input_texture == 0 {
        return Err(invalid("全局旋转缺少输入纹理"));
    }
    if output_width == 0 || output_height == 0 {
        return Err(invalid("全局旋转的输出尺寸为空"));
    }
    context.make_current()?;
    let program = context.compute_program(PROGRAM_NAME, GLOBAL_ROTATION_COMPUTE)?;

    let api = context.loaded_api()?;
    api.use_program(program);
    api.active_texture(GL_TEXTURE0);
    api.bind_texture(GL_TEXTURE_2D, input_texture);
    api.uniform_1i(api.get_uniform_location(program, "src"), 0);
    let m = &rotation.values;
    api.uniform_3f(api.get_uniform_location(program, "row0"), m[0], m[1], m[2]);
    api.uniform_3f(api.get_uniform_location(program, "row1"), m[3], m[4], m[5]);
    api.uniform_3f(api.get_uniform_location(program, "row2"), m[6], m[7], m[8]);
    api.uniform_2ui(
        api.get_uniform_location(program, "output_size"),
        output_width as GlUint,
        output_height as GlUint,
    );
    api.bind_image_texture(
        0,
        target,
        0,
        GL_FALSE as GlBoolean,
        0,
        GL_WRITE_ONLY,
        GL_RGBA16F,
    );
    // 工作组是 8×8，向上取整覆盖边界；着色器自己丢弃越界的调用。
    api.dispatch_compute(
        output_width.div_ceil(8) as GlUint,
        output_height.div_ceil(8) as GlUint,
        1,
    );
    // 导出路径的 P010 着色器用 imageLoad 读全景，读回路径通过 framebuffer。
    api.memory_barrier(
        GL_SHADER_IMAGE_ACCESS_BARRIER_BIT
            | GL_TEXTURE_UPDATE_BARRIER_BIT
            | GL_FRAMEBUFFER_BARRIER_BIT,
    );
    check_gl_error(&api, "全局旋转 compute dispatch")
}

/// 派发到缓存里的输出纹理，返回它。调用方负责读回。
///
/// # Errors
///
/// 同 [`encode_global_rotation_into`]。
pub fn encode_global_rotation(
    context: &mut GlesContext,
    cache: &mut GlesResourceCache,
    input_texture: GlUint,
    rotation: &GlobalRotation3,
    output_width: usize,
    output_height: usize,
) -> Result<GlUint> {
    if output_width == 0 || output_height == 0 {
        return Err(invalid("全局旋转的输出尺寸为空"));
    }
    context.make_current()?;
    let target = cache.texture(
        "global_rotation.output",
        &TextureDescriptor {
            internal_format: GL_RGBA16F,
            width: output_width,
            height: output_height,
            linear_filter: false,
        },
    )?;
    encode_global_rotation_into(
        context,
        target.object,
        input_texture,
        rotation,
        output_width,
        output_height,
    )?;
    Ok(target.object)
}

/// 便利入口：上传、派发、读回。等价性对照与单步调试用它；流水线里应当直接用上面那个，
/// 把纹理留在 GPU 上。
///
/// 输出尺寸为零时按契约层的规则补成输入尺寸。
///
/// # Errors
///
/// 输入或旋转非法、上传、派发或读回失败时返回对应错误。
pub fn global_rotation(
    context: &mut GlesContext,
    cache: &mut GlesResourceCache,
    input: &Rgba16FloatSpan<'_>,
    rotation: &GlobalRotation3,
    output_width: usize,
    output_height: usize,
) -> Result<Rgba16FloatBuffer> {
    input.validate()?;
    let mut output_width = output_width;
    let mut output_height = output_height;
    validate_global_rotation(
        rotation,
        input.width,
        input.height,
        &mut output_width,
        &mut output_height,
    )?;
    context.make_current()?;
    let api = context.loaded_api()?;
    let source = upload_rgba16_float(&api, cache, "global_rotation.input", input)?;
    let target = encode_global_rotation(
        context,
        cache,
        source,
        rotation,
        output_width,
        output_height,
    )?;
    let framebuffer = cache.framebuffer("global_rotation.readback")?;
    // compute 写出的纹理首行在顶部，不需要翻转——只有光栅化产生的才需要。
    read_back_rgba16_float(
        &api,
        framebuffer,
        target,
        output_width,
        output_height,
        false,
    )
}
