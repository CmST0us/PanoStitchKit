// SPDX-License-Identifier: LicenseRef-Proprietary

//! 全局旋转（Metal 渲染路径）：把等距柱状全景按一个 3×3 旋转重采样。
//!
//! 与 GLES 那条的对应关系要说清：GLES 用 compute + imageStore，Metal 用**渲染管线**——顶点
//! 着色器铺一张 240×120 的网格，片元着色器采样。两者不是同一个算法的两种写法，输出也不保证
//! 逐位相同；各自与自己那侧的旧实现对照。
//!
//! 240×120 这个尺寸不是随便取的：1.2.11 的 valid-innate host 把 `getInnateMeta(240)` 的
//! 240×120 字段交给 `initCylinderRotate`，网格密度由此固定。改了它采样落点就会变。
//!
//! 着色器是**预编译 AIR**：常量是按位型从 AIR 里取的，重写成 MSL 源码会让它们经过一次十进制
//! 往返。provider 自带的那一份由 `build.rs` 在构建期用 `air-as` / `metallib` 汇成并嵌入；调用
//! 方也可以自己给 AIR 字节。

use std::sync::OnceLock;

pub use pano_contracts::{GlobalRotation3, validate_global_rotation};
use pano_contracts::{Rgba16FloatBuffer, Rgba16FloatSpan};
use pano_core::{ErrorCode, Result, Status};

use super::{command_or_new, get_bytes};
use crate::context::{MetalContext, RenderPipelineRequest};
use crate::objc_runtime::{
    AutoreleasePool, MetalObject, MtlViewport, PIXEL_FORMAT_RGBA16_FLOAT, platform_error, sel,
    send, unavailable,
};
use crate::render_pass::{
    INDEX_TYPE_UINT32, PRIMITIVE_TYPE_TRIANGLE_STRIP, commit_and_wait, make_color_render_pass,
};
use crate::resource_cache::{
    MetalResourceCache, PlainData, STORAGE_MODE_SHARED, TEXTURE_USAGE_RENDER_TARGET,
    TEXTURE_USAGE_SHADER_READ, TextureDescriptor, as_bytes,
};

/// 着色器库名。库由 [`MetalContext::add_library_from_data`] 注册。
pub const GLOBAL_ROTATION_LIBRARY: &str = "global_rotation";
/// 顶点函数名。
pub const GLOBAL_ROTATION_VERTEX: &str = "psk_global_rotation_vertex";
/// 片元函数名。
pub const GLOBAL_ROTATION_FRAGMENT: &str = "psk_global_rotation_fragment";

const PIPELINE_NAME: &str = "global_rotation";

/// 构建期汇成的 metallib。没有 Metal 离线工具时为 `None`。
#[cfg(pano_metal_embedded_global_rotation_air)]
const EMBEDDED_AIR: Option<&[u8]> = Some(include_bytes!(concat!(
    env!("OUT_DIR"),
    "/psk_global_rotation.metallib"
)));
#[cfg(not(pano_metal_embedded_global_rotation_air))]
const EMBEDDED_AIR: Option<&[u8]> = None;

// initCylinderRotate 在 double 里构造再收窄到 float。网格密度固定为 240×120。
const GRID_WIDTH: u32 = 240;
const GRID_HEIGHT: u32 = 120;

#[derive(Clone, Copy)]
#[repr(C)]
struct MeshVertex {
    x: f32,
    y: f32,
    z: f32,
    w: f32,
}

#[derive(Clone, Copy)]
#[repr(C)]
struct MeshTexCoord {
    u: f32,
    v: f32,
}

// SAFETY: `#[repr(C)]`，四个 f32，没有填充字节。
unsafe impl PlainData for MeshVertex {}
// SAFETY: `#[repr(C)]`，两个 f32，没有填充字节。
unsafe impl PlainData for MeshTexCoord {}

// 三张静态表只依赖网格尺寸，与旋转和图像无关，所以只构造一次。
fn grid_positions() -> &'static [MeshVertex] {
    static VALUES: OnceLock<Vec<MeshVertex>> = OnceLock::new();
    VALUES.get_or_init(|| {
        let mut out = Vec::with_capacity((GRID_WIDTH * GRID_HEIGHT) as usize);
        for y in 0..GRID_HEIGHT {
            for x in 0..GRID_WIDTH {
                out.push(MeshVertex {
                    x: ((f64::from(x) / f64::from(GRID_WIDTH - 1) - 0.5) * 2.0) as f32,
                    y: ((f64::from(y) / f64::from(GRID_HEIGHT - 1) - 0.5) * 2.0) as f32,
                    z: 0.0,
                    w: 1.0,
                });
            }
        }
        out
    })
}

fn grid_coordinates() -> &'static [MeshTexCoord] {
    static VALUES: OnceLock<Vec<MeshTexCoord>> = OnceLock::new();
    VALUES.get_or_init(|| {
        let mut out = Vec::with_capacity((GRID_WIDTH * GRID_HEIGHT) as usize);
        for y in 0..GRID_HEIGHT {
            for x in 0..GRID_WIDTH {
                out.push(MeshTexCoord {
                    u: (f64::from(x) / f64::from(GRID_WIDTH - 1)) as f32,
                    v: (f64::from(y) / f64::from(GRID_HEIGHT - 1)) as f32,
                });
            }
        }
        out
    })
}

// triangle strip：每两行之间插一对退化索引换行，避免拆成多次 draw。
fn grid_indices() -> &'static [u32] {
    static VALUES: OnceLock<Vec<u32>> = OnceLock::new();
    VALUES.get_or_init(|| {
        let mut out = Vec::new();
        for y in 0..GRID_HEIGHT - 1 {
            if y != 0 {
                out.push((y + 1) * GRID_WIDTH - 1);
                out.push(y * GRID_WIDTH);
            }
            for x in 0..GRID_WIDTH {
                out.push(y * GRID_WIDTH + x);
                out.push((y + 1) * GRID_WIDTH + x);
            }
        }
        out
    })
}

fn request() -> RenderPipelineRequest {
    RenderPipelineRequest {
        cache_name: PIPELINE_NAME.to_owned(),
        vertex_function: GLOBAL_ROTATION_VERTEX.to_owned(),
        fragment_function: GLOBAL_ROTATION_FRAGMENT.to_owned(),
        color_formats: vec![PIXEL_FORMAT_RGBA16_FLOAT],
        library_name: GLOBAL_ROTATION_LIBRARY.to_owned(),
    }
}

/// 注册调用方给的 AIR 并建好渲染管线。重复调用是幂等的。
///
/// # Errors
///
/// 上下文未就绪、AIR 被拒绝或管线创建失败时返回错误。
pub fn prepare_global_rotation_with_air(context: &MetalContext, air: &[u8]) -> Status {
    context.add_library_from_data(GLOBAL_ROTATION_LIBRARY, air)?;
    context.render_pipeline(&request())?;
    Ok(())
}

/// 用 provider **内建**的那一份 AIR 注册并建管线。产品路径用这一条：调用方手里没有 AIR，
/// 而那份 AIR 是这个 kernel 自己的东西。
///
/// # Errors
///
/// 构建时没有 Metal 离线工具（`air-as` / `metallib`）时如实返回 unsupported——那时只有
/// [`prepare_global_rotation_with_air`] 可用。其余同那个函数。
pub fn prepare_global_rotation(context: &MetalContext) -> Status {
    if cfg!(not(target_vendor = "apple")) {
        return Err(unavailable());
    }
    match EMBEDDED_AIR {
        Some(air) => prepare_global_rotation_with_air(context, air),
        None => Err(platform_error(
            ErrorCode::Unsupported,
            "这份构建没有内建全局旋转的 AIR（缺 Metal 离线工具）",
        )),
    }
}

/// 渲染到**调用方给的**输出纹理。流水线里用这一条：执行器已经分配好了输出面。
///
/// `command_buffer` 非 nil 时只编码；为 nil 时自己提交并等待。
///
/// # Errors
///
/// 纹理为空、输出尺寸为零、管线、缓冲或 encoder 创建失败、GPU 执行失败时返回错误。
///
/// # Safety
///
/// `target` 为 nil 或存活的 `RGBA16Float` 渲染目标；`input_texture` 为 nil 或存活的可采样纹理；
/// `command_buffer` 为 nil 或尚未提交的存活命令缓冲。
#[expect(clippy::too_many_arguments, reason = "与 C++ 入口的参数逐一对应")]
pub unsafe fn encode_global_rotation_into(
    context: &MetalContext,
    cache: &mut MetalResourceCache,
    target: MetalObject,
    input_texture: MetalObject,
    input_width: usize,
    input_height: usize,
    rotation: &GlobalRotation3,
    output_width: usize,
    output_height: usize,
    command_buffer: MetalObject,
) -> Status {
    if cfg!(not(target_vendor = "apple")) {
        return Err(unavailable());
    }
    if target.is_null() {
        return Err(platform_error(
            ErrorCode::InvalidArgument,
            "全局旋转缺少输出纹理",
        ));
    }
    if input_texture.is_null() {
        return Err(platform_error(
            ErrorCode::InvalidArgument,
            "全局旋转缺少输入纹理",
        ));
    }
    if output_width == 0 || output_height == 0 {
        return Err(platform_error(
            ErrorCode::InvalidArgument,
            "全局旋转的输出尺寸为空",
        ));
    }
    let pipeline = context.render_pipeline(&request())?;

    let _pool = AutoreleasePool::new();

    let positions = grid_positions();
    let coordinates = grid_coordinates();
    let indices = grid_indices();
    let vertices = cache.buffer("global_rotation.positions", size_of_val(positions))?;
    let uv = cache.buffer("global_rotation.uv", size_of_val(coordinates))?;
    let elements = cache.buffer("global_rotation.indices", size_of_val(indices))?;
    // 网格是静态的，但缓冲可能是刚建出来的空白，所以每次都写一遍——三张表一共不到 1 MB，省
    // 这一次拷贝不值得引入"上次写过了吗"的状态。
    for (mapped, bytes) in [
        (vertices, as_bytes(positions)),
        (uv, as_bytes(coordinates)),
        (elements, as_bytes(indices)),
    ] {
        // SAFETY: 缓冲至少有 `bytes.len()` 字节（按这个大小申请）；两段内存不重叠。
        unsafe {
            core::ptr::copy_nonoverlapping(bytes.as_ptr(), mapped.contents.cast(), bytes.len());
        };
    }

    // SAFETY: `target` 由调用方保证是存活的渲染目标；当前持有自动释放池。
    let pass = unsafe { make_color_render_pass(&[target]) }?;

    let command = command_or_new(
        context,
        command_buffer,
        ErrorCode::InternalError,
        "无法创建 command buffer",
    )?;
    // SAFETY: `command` 存活且未提交；`pass` 是本池内的描述符；返回 autoreleased encoder。
    let encoder: MetalObject = unsafe {
        send(
            command,
            sel!("renderCommandEncoderWithDescriptor:"),
            (pass,),
        )
    };
    if encoder.is_null() {
        return Err(platform_error(
            ErrorCode::InternalError,
            "无法创建渲染 encoder",
        ));
    }
    // SAFETY: `encoder` 存活；`pipeline` 是上下文缓存的渲染管线。
    unsafe { send::<(), _>(encoder, sel!("setRenderPipelineState:"), (pipeline,)) };
    let viewport = MtlViewport {
        origin_x: 0.0,
        origin_y: 0.0,
        width: output_width as f64,
        height: output_height as f64,
        near_z: 0.0,
        far_z: 1.0,
    };
    // SAFETY: `encoder` 存活；`setViewport:` 按值接受 MTLViewport。
    unsafe { send::<(), _>(encoder, sel!("setViewport:"), (viewport,)) };
    // SAFETY: `encoder` 存活；缓冲由缓存持有；偏移与下标是 NSUInteger。
    unsafe {
        send::<(), _>(
            encoder,
            sel!("setVertexBuffer:offset:atIndex:"),
            (vertices.buffer, 0_usize, 0_usize),
        );
    };
    // SAFETY: 同上。
    unsafe {
        send::<(), _>(
            encoder,
            sel!("setVertexBuffer:offset:atIndex:"),
            (uv.buffer, 0_usize, 1_usize),
        );
    };
    // SAFETY: `encoder` 存活；输入纹理由调用方保证存活。
    unsafe {
        send::<(), _>(
            encoder,
            sel!("setFragmentTexture:atIndex:"),
            (input_texture, 0_usize),
        );
    };

    // 着色器收的是 float3x3，Metal 的列主序 + 每列补齐到 float4：12 个 float。源矩阵是行主序，
    // 所以这里转置。
    let mut matrix = [0.0_f32; 12];
    for column in 0..3 {
        for row in 0..3 {
            matrix[column * 4 + row] = rotation.values[row * 3 + column];
        }
    }
    let destination: [f32; 2] = [output_width as f32, output_height as f32];
    let source: [f32; 2] = [input_width as f32, input_height as f32];
    let set_bytes = |bytes: &[f32], index: usize| {
        // SAFETY: `encoder` 存活；字节在调用期间有效，Metal 复制它们。
        unsafe {
            send::<(), _>(
                encoder,
                sel!("setFragmentBytes:length:atIndex:"),
                (
                    bytes.as_ptr().cast::<core::ffi::c_void>(),
                    size_of_val(bytes),
                    index,
                ),
            );
        };
    };
    set_bytes(&matrix, 0);
    set_bytes(&destination, 1);
    set_bytes(&source, 2);
    // SAFETY: `encoder` 存活；索引缓冲正好有 `indices.len()` 个 uint32。
    unsafe {
        send::<(), _>(
            encoder,
            sel!("drawIndexedPrimitives:indexCount:indexType:indexBuffer:indexBufferOffset:"),
            (
                PRIMITIVE_TYPE_TRIANGLE_STRIP,
                indices.len(),
                INDEX_TYPE_UINT32,
                elements.buffer,
                0_usize,
            ),
        );
    };
    // SAFETY: `encoder` 存活；`endEncoding` 无返回值。
    unsafe { send::<(), _>(encoder, sel!("endEncoding"), ()) };

    if !command_buffer.is_null() {
        return Ok(());
    }
    // SAFETY: `command` 是本函数取得、尚未提交的命令缓冲。
    unsafe { commit_and_wait(command, "Metal 全局旋转") }
}

/// 把 `input_texture` 渲染到缓存里的输出纹理，返回它。调用方负责读回。
///
/// # Errors
///
/// 输出尺寸为零、取纹理或渲染失败时返回错误。
///
/// # Safety
///
/// `input_texture` 为 nil 或存活的可采样纹理。
#[expect(clippy::too_many_arguments, reason = "与 C++ 入口的参数逐一对应")]
pub unsafe fn encode_global_rotation(
    context: &MetalContext,
    cache: &mut MetalResourceCache,
    input_texture: MetalObject,
    input_width: usize,
    input_height: usize,
    rotation: &GlobalRotation3,
    output_width: usize,
    output_height: usize,
) -> Result<MetalObject> {
    if cfg!(not(target_vendor = "apple")) {
        return Err(unavailable());
    }
    if output_width == 0 || output_height == 0 {
        return Err(platform_error(
            ErrorCode::InvalidArgument,
            "全局旋转的输出尺寸为空",
        ));
    }
    let target = cache.texture(
        "global_rotation.output",
        &TextureDescriptor {
            width: output_width,
            height: output_height,
            pixel_format: PIXEL_FORMAT_RGBA16_FLOAT,
            usage: TEXTURE_USAGE_SHADER_READ | TEXTURE_USAGE_RENDER_TARGET,
            storage_mode: STORAGE_MODE_SHARED,
        },
    )?;
    // SAFETY: `target` 是缓存刚取出的 RGBA16Float 渲染目标；输入纹理由调用方保证；自己提交。
    unsafe {
        encode_global_rotation_into(
            context,
            cache,
            target,
            input_texture,
            input_width,
            input_height,
            rotation,
            output_width,
            output_height,
            core::ptr::null_mut(),
        )
    }?;
    Ok(target)
}

/// 便利入口：上传、渲染、读回。等价性对照与单步调试用它。输出尺寸为 0 时取输入尺寸。
///
/// # Errors
///
/// 输入或旋转非法、上传、渲染或读回失败时返回错误。
pub fn global_rotation(
    context: &MetalContext,
    cache: &mut MetalResourceCache,
    input: &Rgba16FloatSpan<'_>,
    rotation: &GlobalRotation3,
    output_width: usize,
    output_height: usize,
) -> Result<Rgba16FloatBuffer> {
    if cfg!(not(target_vendor = "apple")) {
        return Err(unavailable());
    }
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
    let _pool = AutoreleasePool::new();
    // SAFETY: `input` 已校验：数据覆盖整幅。
    let source = unsafe {
        cache.upload_texture(
            "global_rotation.input",
            input.width,
            input.height,
            PIXEL_FORMAT_RGBA16_FLOAT,
            input.data.as_ptr().cast(),
            input.row_stride,
        )
    }?;
    // SAFETY: `source` 是缓存刚建出的可采样纹理。
    let target = unsafe {
        encode_global_rotation(
            context,
            cache,
            source,
            input.width,
            input.height,
            rotation,
            output_width,
            output_height,
        )
    }?;

    let mut image = Rgba16FloatBuffer::allocate(output_width, output_height)?;
    // SAFETY: `target` 是 shared RGBA16Float，尺寸为输出尺寸；`image` 紧密排列，恰好容纳整幅。
    unsafe {
        get_bytes(
            target,
            image.half_bits.as_mut_ptr().cast(),
            image.row_stride,
            output_width,
            output_height,
        );
    };
    Ok(image)
}
