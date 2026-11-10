// SPDX-License-Identifier: LicenseRef-Proprietary

//! 把同尺寸的 RGBA 纹理量化写进可写的 RGBA8 目标（包括导入的线性 DMA-BUF）。
//!
//! 保持行序；NaN 变成零，有限值饱和。只入队 GPU 工作：另一个设备读目标之前，调用方必须
//! 先让它完成（见 [`crate::fence::publish_fence`]）。

use pano_core::{Error, ErrorCode, Status, domain};

use crate::context::GlesContext;
use crate::gl_api::check_gl_error;
use crate::gl_types::{
    GL_FALSE, GL_RGBA8, GL_SHADER_IMAGE_ACCESS_BARRIER_BIT, GL_TEXTURE_2D,
    GL_TEXTURE_FETCH_BARRIER_BIT, GL_TEXTURE0, GL_WRITE_ONLY, GlBoolean, GlUint,
};

const SHADER: &str = include_str!("../../shaders/rgba8_quantize.glsl");

/// 量化到 RGBA8 目标。
///
/// # Errors
///
/// 纹理为零、两者相同或尺寸为零 / 超过 16384 时返回 [`ErrorCode::InvalidArgument`]；
/// 上下文未就绪、编译失败或 GL 报错时返回对应错误。
pub fn encode_rgba8_into(
    context: &mut GlesContext,
    source: GlUint,
    target: GlUint,
    width: u32,
    height: u32,
) -> Status {
    if source == 0
        || target == 0
        || source == target
        || width == 0
        || height == 0
        || width > 16384
        || height > 16384
    {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::InvalidArgument,
            "Invalid RGBA8 quantization target",
        ));
    }
    context.make_current()?;
    let program = context.compute_program("rgba8.quantize", SHADER)?;
    let api = context.loaded_api()?;
    api.use_program(program);
    api.active_texture(GL_TEXTURE0);
    api.bind_texture(GL_TEXTURE_2D, source);
    api.uniform_1i(api.get_uniform_location(program, "source_image"), 0);
    api.uniform_2ui(api.get_uniform_location(program, "size"), width, height);
    api.bind_image_texture(
        0,
        target,
        0,
        GL_FALSE as GlBoolean,
        0,
        GL_WRITE_ONLY,
        GL_RGBA8,
    );
    check_gl_error(&api, "RGBA8 target binding")?;
    api.dispatch_compute(width.div_ceil(16), height.div_ceil(16), 1);
    api.memory_barrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_TEXTURE_FETCH_BARRIER_BIT);
    check_gl_error(&api, "RGBA8 quantization")
}
