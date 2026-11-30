// SPDX-License-Identifier: LicenseRef-Proprietary

//! P010（BT.709 non-constant-luminance、video range）→ `RGBA16Float`。
//!
//! 参数块来自 `pano_contracts::bt709`，与 CPU 路径**同一份取值**——两边各写一份"差不多
//! 的常量"，矩阵系数差在小数第七位，成片上表现为整体轻微偏色，单帧目视检查发现不了。
//!
//! 上传路径有一处容易错：`GL_UNPACK_ROW_LENGTH` 以**像素**为单位，而 plane 的行跨度以
//! 字节计。跨度不是元素大小的整数倍时无法换算，此时逐行打包成紧密布局再上传。

use core::slice;

use pano_contracts::{ConstP010Image, ConstPlaneView, Rgba16FloatBuffer, bt709_limited_parameters};
use pano_core::{Result, Status};

use crate::context::GlesContext;
use crate::gl_api::{GlApi, check_gl_error};
use crate::gl_types::{
    GL_FALSE, GL_FRAMEBUFFER_BARRIER_BIT, GL_R16UI, GL_RED_INTEGER, GL_RG_INTEGER, GL_RG16UI,
    GL_RGBA16F, GL_SHADER_IMAGE_ACCESS_BARRIER_BIT, GL_SHADER_STORAGE_BUFFER, GL_TEXTURE_2D,
    GL_TEXTURE_FETCH_BARRIER_BIT, GL_TEXTURE0, GL_UNPACK_ALIGNMENT, GL_UNPACK_ROW_LENGTH,
    GL_UNSIGNED_SHORT, GL_WRITE_ONLY, GlBoolean, GlEnum, GlInt, GlSizei, GlUint,
};
use crate::resource_cache::{GlesResourceCache, TextureDescriptor};
use crate::transfer::read_back_rgba16_float;

const PROGRAM_NAME: &str = "p010.bt709";

/// 源码逐字取自旧实现的 kP010Compute，不重打。
const P010_COMPUTE: &str = include_str!("../../shaders/p010_bt709.glsl");

/// 把一个 plane 上传到整数纹理。`bytes_per_texel` 是**纹理**一个 texel 的字节数：luma 是
/// R16UI（2），chroma 是 RG16UI（4）。
///
/// 调用方已校验 plane 覆盖 `height` 行、每行 `width * bytes_per_texel` 字节。
fn upload_plane(
    api: &GlApi,
    texture: GlUint,
    plane: &ConstPlaneView<'_>,
    width: usize,
    height: usize,
    bytes_per_texel: usize,
    format: GlEnum,
) -> Status {
    let bytes = plane.data.as_ptr().cast::<u8>();
    let available = size_of_val(plane.data);
    let mut stride = plane.row_stride_bytes;
    let mut packed = Vec::new();
    let mut source = bytes;
    // GL_UNPACK_ROW_LENGTH 以像素计。跨度不是 texel 大小的整数倍时换算不出整数行长，只能
    // 先打包成紧密布局。
    if stride % bytes_per_texel != 0 {
        let row_bytes = width * bytes_per_texel;
        // SAFETY: `available` 是 `plane.data` 的字节长度，u16 切片可以按字节读。
        let all = unsafe { slice::from_raw_parts(bytes, available) };
        packed.resize(row_bytes * height, 0_u8);
        for (row, target) in packed.chunks_exact_mut(row_bytes).enumerate() {
            let start = row * stride;
            if let Some(line) = all.get(start..start + row_bytes) {
                target.copy_from_slice(line);
            }
        }
        source = packed.as_ptr();
        stride = row_bytes;
    }
    api.bind_texture(GL_TEXTURE_2D, texture);
    api.pixel_store_i(GL_UNPACK_ALIGNMENT, 1);
    api.pixel_store_i(GL_UNPACK_ROW_LENGTH, (stride / bytes_per_texel) as GlInt);
    // SAFETY: 解包对齐为 1、行长为 stride / bytes_per_texel 个 texel，GL 读取
    // stride*(height-1) + width*bytes_per_texel 字节；`ConstP010Image::validate` 保证原始
    // plane 覆盖这么多，打包后的缓冲正好这么大。
    unsafe {
        api.tex_sub_image_2d(
            GL_TEXTURE_2D,
            0,
            0,
            0,
            width as GlSizei,
            height as GlSizei,
            format,
            GL_UNSIGNED_SHORT,
            source.cast(),
        );
    };
    // 恢复默认，否则后面任何一次上传都会沿用这个行长。
    api.pixel_store_i(GL_UNPACK_ROW_LENGTH, 0);
    check_gl_error(api, "P010 plane 上传")
}

/// 上传两个 plane 并转换，返回 `RGBA16Float` 纹理。调用方负责读回或继续在 GPU 上用它——
/// `PanoRect` 等下游 operation 走的是后者，整幅眼图不需要落回 host。
///
/// # Errors
///
/// 图像非法、上下文未就绪、编译失败或 GL 报错时返回对应错误。
pub fn upload_p010(
    context: &mut GlesContext,
    cache: &mut GlesResourceCache,
    slot: &str,
    input: &ConstP010Image<'_>,
) -> Result<GlUint> {
    input.validate()?;
    context.make_current()?;
    let width = input.width as usize;
    let height = input.height as usize;
    let output = cache.texture(
        &format!("{slot}.rgb"),
        &TextureDescriptor {
            internal_format: GL_RGBA16F,
            width,
            height,
            linear_filter: true,
        },
    )?;

    upload_p010_into(context, cache, slot, input, output.object)?;
    Ok(output.object)
}

/// 上传紧凑 P010 平面，直接写入调用方持有的同尺寸 RGBA16F 纹理。
///
/// # Errors
///
/// 输入无效、上下文或 GL 操作失败时返回错误。
pub fn upload_p010_into(
    context: &mut GlesContext,
    cache: &mut GlesResourceCache,
    slot: &str,
    input: &ConstP010Image<'_>,
    destination: GlUint,
) -> Status {
    upload_p010_into_with_parameters(
        context,
        cache,
        slot,
        input,
        destination,
        bt709_limited_parameters(),
    )
}

/// Decode P010 using the input signal's matrix and range.
pub fn upload_p010_into_with_parameters(
    context: &mut GlesContext,
    cache: &mut GlesResourceCache,
    slot: &str,
    input: &ConstP010Image<'_>,
    destination: GlUint,
    parameters: &pano_contracts::Bt709LimitedParameters,
) -> Status {
    input.validate()?;
    context.make_current()?;
    let program = context.compute_program(PROGRAM_NAME, P010_COMPUTE)?;

    let width = input.width as usize;
    let height = input.height as usize;
    let luma = cache.texture(
        &format!("{slot}.y"),
        &TextureDescriptor {
            internal_format: GL_R16UI,
            width,
            height,
            linear_filter: false,
        },
    )?;
    let chroma = cache.texture(
        &format!("{slot}.uv"),
        &TextureDescriptor {
            internal_format: GL_RG16UI,
            width: width / 2,
            height: height / 2,
            linear_filter: false,
        },
    )?;
    let api = context.loaded_api()?;
    upload_plane(
        &api,
        luma.object,
        &input.luma,
        width,
        height,
        2,
        GL_RED_INTEGER,
    )?;
    // chroma 是交错 CbCr：每行 width 个 uint16，作为 RG16UI 就是 width/2 个 texel，每个
    // texel 4 字节。
    upload_plane(
        &api,
        chroma.object,
        &input.chroma,
        width / 2,
        height / 2,
        4,
        GL_RG_INTEGER,
    )?;

    // 参数块按容量复用，取值与 CPU 路径同一份。
    let parameters_slot = format!("{slot}.parameters");
    cache.upload_buffer(
        &parameters_slot,
        GL_SHADER_STORAGE_BUFFER,
        slice::from_ref(parameters),
    )?;
    let buffer = cache.buffer(
        &parameters_slot,
        GL_SHADER_STORAGE_BUFFER,
        size_of_val(parameters),
    )?;

    api.use_program(program);
    api.uniform_1i(api.get_uniform_location(program, "y_texture"), 0);
    api.uniform_1i(api.get_uniform_location(program, "uv_texture"), 1);
    api.bind_buffer_base(GL_SHADER_STORAGE_BUFFER, 3, buffer);
    api.active_texture(GL_TEXTURE0);
    api.bind_texture(GL_TEXTURE_2D, luma.object);
    api.active_texture(GL_TEXTURE0 + 1);
    api.bind_texture(GL_TEXTURE_2D, chroma.object);
    api.bind_image_texture(
        0,
        destination,
        0,
        GL_FALSE as GlBoolean,
        0,
        GL_WRITE_ONLY,
        GL_RGBA16F,
    );
    api.dispatch_compute(
        width.div_ceil(16) as GlUint,
        height.div_ceil(16) as GlUint,
        1,
    );
    api.memory_barrier(
        GL_SHADER_IMAGE_ACCESS_BARRIER_BIT
            | GL_TEXTURE_FETCH_BARRIER_BIT
            | GL_FRAMEBUFFER_BARRIER_BIT,
    );
    check_gl_error(&api, "P010 转换")?;
    Ok(())
}

/// 便利入口：上传、转换、读回。等价性对照与单步验证用它。
///
/// # Errors
///
/// 同 [`upload_p010`]，以及读回失败。
pub fn convert_p010(
    context: &mut GlesContext,
    cache: &mut GlesResourceCache,
    input: &ConstP010Image<'_>,
) -> Result<Rgba16FloatBuffer> {
    let texture = upload_p010(context, cache, "p010.reference", input)?;
    let framebuffer = cache.framebuffer("p010.reference.readback")?;
    let api = context.loaded_api()?;
    // compute 写出的纹理首行在顶部，不翻转。
    read_back_rgba16_float(
        &api,
        framebuffer,
        texture,
        input.width as usize,
        input.height as usize,
        false,
    )
}
