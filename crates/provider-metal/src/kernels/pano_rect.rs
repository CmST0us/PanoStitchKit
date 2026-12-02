// SPDX-License-Identifier: LicenseRef-Proprietary

//! `PanoRect`（Metal 渲染路径）：把两路输入按网格光栅化成上下两张 `BGRA8Unorm`（双 attachment
//! MRT）。
//!
//! 输入契约与 GLES 侧同一份（`WarpMeshView`）——网格与遮罩由配方产生、由 provider 消费。两条
//! 路径的**输出不保证彼此逐位相同**：Metal 的 viewport 原点是 `(0, -first_row)`，GL 的 y 轴
//! 向上因而要换算，采样器与光栅化规则也各自不同。各自只与自己那侧的旧实现对照。
//!
//! upper 对应 camera 1 / slave，lower 对应 camera 0 / master。**顺序不能颠倒**，下游融合按
//! 这个约定取眼别。
//!
//! 只渲染请求的行，但 viewport 仍用完整的 `output_height`——这样局部第 0 行严格对应全幅的
//! `first_row`。

use pano_contracts::{CoverageMaskView, Rgba16FloatSpan, WarpMaskPair, WarpMeshView};
use pano_core::{ErrorCode, Result, Status};

use super::{command_or_new, get_bytes};
use crate::context::{MetalContext, RenderPipelineRequest};
use crate::objc_runtime::{
    AutoreleasePool, MetalObject, MtlViewport, PIXEL_FORMAT_BGRA8_UNORM,
    PIXEL_FORMAT_BGRA8_UNORM_SRGB, PIXEL_FORMAT_RGBA16_FLOAT, platform_error, sel, send,
    unavailable,
};
use crate::render_pass::{
    INDEX_TYPE_UINT32, PRIMITIVE_TYPE_TRIANGLE_STRIP, commit_and_wait, make_color_render_pass,
};
use crate::resource_cache::{
    MetalResourceCache, STORAGE_MODE_SHARED, TEXTURE_USAGE_RENDER_TARGET,
    TEXTURE_USAGE_SHADER_READ, TextureDescriptor, as_bytes,
};

const PIPELINE_NAME: &str = "pano_rect";

// 源码逐字取自旧实现的 kPanostitchKitMetalSource 前 63 行，不重打：这段代码的正确性是逐
// ulp 的，手抄一遍就是引入转录错误。
const PANO_RECT_SHADER: &str = include_str!("../../shaders/pano_rect.metal");

/// 这个 kernel 自带的着色器源码。调用方把它交给 [`MetalContext::initialize`]，或者与其他
/// kernel 的源码拼在一起编译。
#[must_use]
pub fn pano_rect_shader_source() -> &'static str {
    PANO_RECT_SHADER
}

/// 顶点函数名。
pub const PANO_RECT_VERTEX: &str = "panostitchkit_pano_rect_vertex";
/// 片元函数名。
pub const PANO_RECT_FRAGMENT: &str = "panostitchkit_pano_rect_fragment";

/// 输出几何。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PanoRectGeometry {
    /// 全幅宽。
    pub output_width: usize,
    /// 全幅高。
    pub output_height: usize,
    /// 第一行。
    pub first_row: usize,
    /// 行数。
    pub row_count: usize,
}

impl PanoRectGeometry {
    /// 校验。
    ///
    /// # Errors
    ///
    /// 尺寸或行数为零返回 invalid argument；行区间超出输出高度返回 out of bounds。
    pub fn validate(&self) -> Status {
        if self.output_width == 0 || self.output_height == 0 {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "PanoRect 的输出尺寸为空",
            ));
        }
        if self.row_count == 0 {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "PanoRect 的行数为零",
            ));
        }
        if self.first_row > self.output_height
            || self.row_count > self.output_height - self.first_row
        {
            return Err(platform_error(
                ErrorCode::OutOfBounds,
                "PanoRect 的行区间超出输出高度",
            ));
        }
        Ok(())
    }
}

/// 两张渲染目标。upper = camera 1 / slave，lower = camera 0 / master。
#[derive(Clone, Copy, Debug)]
pub struct PanoRectTargets {
    /// camera 1 / slave。
    pub upper: MetalObject,
    /// camera 0 / master。
    pub lower: MetalObject,
}

fn request() -> RenderPipelineRequest {
    RenderPipelineRequest {
        cache_name: PIPELINE_NAME.to_owned(),
        vertex_function: PANO_RECT_VERTEX.to_owned(),
        fragment_function: PANO_RECT_FRAGMENT.to_owned(),
        color_formats: vec![PIXEL_FORMAT_BGRA8_UNORM, PIXEL_FORMAT_BGRA8_UNORM],
        library_name: String::new(),
    }
}

/// 建好渲染管线。重复调用是幂等的。
///
/// # Errors
///
/// 上下文未就绪或管线创建失败时返回错误。
pub fn prepare_pano_rect(context: &MetalContext) -> Status {
    context.render_pipeline(&request())?;
    Ok(())
}

/// `PanoRect` 一次派发要绑定的全部原生资源。
///
/// 它存在的理由是 `ComputeProviding`：那条路径上每一样东西都已经是设备对象——网格在
/// `MTLBuffer` 里、遮罩在 `MTLTexture` 里、输出是调用方给的写租约所对应的纹理。让它再走一遍
/// "host 字节 → 上传 → 缓存槽位"就是每帧白跑一次上传。
#[derive(Clone, Copy, Debug)]
pub struct PanoRectResources {
    /// 顶点位置（float4）。
    pub positions: MetalObject,
    /// master UV（float2）。
    pub master_uv: MetalObject,
    /// slave UV（float2）。
    pub slave_uv: MetalObject,
    /// triangle strip 索引（uint32）。
    pub indices: MetalObject,
    /// 索引数。
    pub index_count: usize,
    /// master 原图。
    pub master_texture: MetalObject,
    /// slave 原图。
    pub slave_texture: MetalObject,
    /// master 遮罩。
    pub master_mask: MetalObject,
    /// slave 遮罩。
    pub slave_mask: MetalObject,
    /// 渲染目标：camera 1 / slave。
    pub upper: MetalObject,
    /// 渲染目标：camera 0 / master。
    pub lower: MetalObject,
}

impl Default for PanoRectResources {
    fn default() -> Self {
        let null = core::ptr::null_mut();
        Self {
            positions: null,
            master_uv: null,
            slave_uv: null,
            indices: null,
            index_count: 0,
            master_texture: null,
            slave_texture: null,
            master_mask: null,
            slave_mask: null,
            upper: null,
            lower: null,
        }
    }
}

impl PanoRectResources {
    /// 逐个列出来校验，不写成一个"有没有空指针"的循环：漏了哪一样，诊断要说得出是哪一样。
    ///
    /// # Errors
    ///
    /// 缺任一资源或索引数为零时返回 invalid argument。非 Apple 平台上返回 unsupported。
    pub fn validate(&self) -> Status {
        if cfg!(not(target_vendor = "apple")) {
            return Err(unavailable());
        }
        let slots = [
            (self.positions, "顶点位置缓冲"),
            (self.master_uv, "master UV 缓冲"),
            (self.slave_uv, "slave UV 缓冲"),
            (self.indices, "索引缓冲"),
            (self.master_texture, "master 原图"),
            (self.slave_texture, "slave 原图"),
            (self.master_mask, "master 遮罩"),
            (self.slave_mask, "slave 遮罩"),
            (self.upper, "upper 渲染目标"),
            (self.lower, "lower 渲染目标"),
        ];
        for (handle, name) in slots {
            if handle.is_null() {
                return Err(platform_error(
                    ErrorCode::InvalidArgument,
                    format!("PanoRect 缺少{name}"),
                ));
            }
        }
        if self.index_count == 0 {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "PanoRect 的索引数量为零",
            ));
        }
        Ok(())
    }
}

// 遮罩展开成 BGRA8：三色通道写同一个码值、alpha 置满。
//
// 与 GLES 侧的区别只在像素格式的选择上——Metal 有 BGRA8Unorm_sRGB，因此这条路径**遵守**
// `srgb_encoded`。
fn upload_mask(
    cache: &mut MetalResourceCache,
    slot: &str,
    mask: &CoverageMaskView<'_>,
) -> Result<MetalObject> {
    mask.validate()?;
    let mut bgra = vec![0_u8; mask.width * mask.height * 4];
    for (pixel, &value) in bgra.chunks_exact_mut(4).zip(mask.samples) {
        pixel.copy_from_slice(&[value, value, value, 255]);
    }
    // 槽名带上采样方式：同一份遮罩用两种格式时不能共用一张纹理。
    let qualified = format!(
        "{slot}{}",
        if mask.srgb_encoded {
            ".srgb"
        } else {
            ".linear"
        }
    );
    let format = if mask.srgb_encoded {
        PIXEL_FORMAT_BGRA8_UNORM_SRGB
    } else {
        PIXEL_FORMAT_BGRA8_UNORM
    };
    // SAFETY: `bgra` 恰好有 `width × height × 4` 字节，行跨度 `width × 4`。
    unsafe {
        cache.upload_texture(
            &qualified,
            mask.width,
            mask.height,
            format,
            bgra.as_ptr().cast(),
            mask.width * 4,
        )
    }
}

/// 光栅化到缓存里的两张 `BGRA8Unorm` 纹理，返回它们。调用方负责读回。
///
/// # Errors
///
/// 输入纹理缺失、几何/网格/遮罩非法、上传或渲染失败时返回错误。
///
/// # Safety
///
/// `master_texture`、`slave_texture` 为 nil 或存活的可采样纹理；调用方持有一个自动释放池。
#[expect(clippy::too_many_arguments, reason = "与 C++ 入口的参数逐一对应")]
pub unsafe fn encode_pano_rect(
    context: &MetalContext,
    cache: &mut MetalResourceCache,
    mesh: &WarpMeshView<'_>,
    masks: &WarpMaskPair<'_>,
    geometry: &PanoRectGeometry,
    master_texture: MetalObject,
    slave_texture: MetalObject,
    slot_prefix: &str,
) -> Result<PanoRectTargets> {
    if cfg!(not(target_vendor = "apple")) {
        return Err(unavailable());
    }
    if master_texture.is_null() || slave_texture.is_null() {
        return Err(platform_error(
            ErrorCode::InvalidArgument,
            "PanoRect 缺少两眼输入纹理",
        ));
    }
    geometry.validate()?;
    mesh.validate()?;
    masks.validate()?;

    context.render_pipeline(&request())?;

    let _pool = AutoreleasePool::new();

    let master_mask = upload_mask(cache, &format!("{slot_prefix}.master_mask"), &masks.master)?;
    let slave_mask = upload_mask(cache, &format!("{slot_prefix}.slave_mask"), &masks.slave)?;

    let positions_slot = format!("{slot_prefix}.positions");
    let master_uv_slot = format!("{slot_prefix}.master_uv");
    let slave_uv_slot = format!("{slot_prefix}.slave_uv");
    let indices_slot = format!("{slot_prefix}.indices");
    cache.upload_buffer(&positions_slot, as_bytes(mesh.positions))?;
    cache.upload_buffer(&master_uv_slot, as_bytes(mesh.master_uv))?;
    cache.upload_buffer(&slave_uv_slot, as_bytes(mesh.slave_uv))?;
    cache.upload_buffer(&indices_slot, as_bytes(mesh.indices))?;
    let positions = cache.buffer(&positions_slot, size_of_val(mesh.positions))?;
    let master_uv = cache.buffer(&master_uv_slot, size_of_val(mesh.master_uv))?;
    let slave_uv = cache.buffer(&slave_uv_slot, size_of_val(mesh.slave_uv))?;
    let indices = cache.buffer(&indices_slot, size_of_val(mesh.indices))?;

    let target_descriptor = TextureDescriptor {
        width: geometry.output_width,
        height: geometry.row_count,
        pixel_format: PIXEL_FORMAT_BGRA8_UNORM,
        usage: TEXTURE_USAGE_RENDER_TARGET | TEXTURE_USAGE_SHADER_READ,
        storage_mode: STORAGE_MODE_SHARED,
    };
    let upper = cache.texture(&format!("{slot_prefix}.upper_rows"), &target_descriptor)?;
    let lower = cache.texture(&format!("{slot_prefix}.lower_rows"), &target_descriptor)?;

    let resources = PanoRectResources {
        positions: positions.buffer,
        master_uv: master_uv.buffer,
        slave_uv: slave_uv.buffer,
        indices: indices.buffer,
        index_count: mesh.indices.len(),
        master_texture,
        slave_texture,
        master_mask,
        slave_mask,
        upper,
        lower,
    };
    // SAFETY: 资源都来自缓存（存活）或调用方（由前置条件保证）；自己提交。
    unsafe { encode_pano_rect_into(context, &resources, geometry, core::ptr::null_mut()) }?;
    Ok(PanoRectTargets { upper, lower })
}

/// 把已经在设备上的资源直接渲染到指定目标。
///
/// `command_buffer` 非 nil 时只编码；调用方负责提交、等待及保活全部资源。为 nil 时自己取
/// 命令缓冲、提交并等待。
///
/// # Errors
///
/// 资源或几何非法、管线或 encoder 创建失败、GPU 执行失败时返回错误。
///
/// # Safety
///
/// `resources` 的每个对象为 nil 或与着色器绑定类型一致的存活对象（缓冲、可采样纹理、
/// `BGRA8Unorm` 渲染目标）；`command_buffer` 为 nil 或尚未提交的存活命令缓冲。
pub unsafe fn encode_pano_rect_into(
    context: &MetalContext,
    resources: &PanoRectResources,
    geometry: &PanoRectGeometry,
    command_buffer: MetalObject,
) -> Status {
    // SAFETY: the caller owns all resources through command completion.
    unsafe { encode_pano_rect_with_band(context, resources, geometry, None, command_buffer) }
}

/// 将中央接缝的浮点投影高度与输出纹理的整数行数分别传给 Metal。
///
/// # Errors
/// 投影比例、资源或几何无效，或 Metal 编码失败时返回错误。
///
/// # Safety
/// 资源和命令缓冲的生命周期要求与 [`encode_pano_rect_into`] 相同。
pub unsafe fn encode_pano_rect_with_band(
    context: &MetalContext,
    resources: &PanoRectResources,
    geometry: &PanoRectGeometry,
    band_height: Option<f32>,
    command_buffer: MetalObject,
) -> Status {
    resources.validate()?;
    geometry.validate()?;
    if band_height.is_some_and(|height| !height.is_finite() || height <= 0.0 || height > 1.0) {
        return Err(platform_error(
            ErrorCode::InvalidArgument,
            "接缝投影高度必须在 (0, 1] 内",
        ));
    }

    let pipeline = context.render_pipeline(&request())?;

    let _pool = AutoreleasePool::new();

    // SAFETY: 两个 attachment 由调用方保证是存活的渲染目标；当前持有自动释放池。
    let pass = unsafe { make_color_render_pass(&[resources.upper, resources.lower]) }?;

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
            "无法创建 PanoRect render encoder",
        ));
    }
    // SAFETY: `encoder` 存活；`pipeline` 是上下文缓存的渲染管线。
    unsafe { send::<(), _>(encoder, sel!("setRenderPipelineState:"), (pipeline,)) };
    // Studio 在顶点着色器中按浮点比例投影中央带，再使用整张接缝纹理作 viewport。
    let (origin_y, height) = if band_height.is_some() {
        (0.0, geometry.row_count as f64)
    } else {
        (-(geometry.first_row as f64), geometry.output_height as f64)
    };
    let viewport = MtlViewport {
        origin_x: 0.0,
        origin_y,
        width: geometry.output_width as f64,
        height,
        near_z: 0.0,
        far_z: 1.0,
    };
    // SAFETY: `encoder` 存活；`setViewport:` 按值接受 MTLViewport。
    unsafe { send::<(), _>(encoder, sel!("setViewport:"), (viewport,)) };
    let set_vertex_buffer = |buffer: MetalObject, index: usize| {
        // SAFETY: `encoder` 存活；缓冲由调用方保证存活；偏移与下标是 NSUInteger。
        unsafe {
            send::<(), _>(
                encoder,
                sel!("setVertexBuffer:offset:atIndex:"),
                (buffer, 0_usize, index),
            );
        };
    };
    set_vertex_buffer(resources.positions, 0);
    set_vertex_buffer(resources.master_uv, 1);
    set_vertex_buffer(resources.slave_uv, 2);
    let band_height = band_height.unwrap_or(1.0);
    // SAFETY: Metal copies the scalar before returning.
    unsafe {
        send::<(), _>(
            encoder,
            sel!("setVertexBytes:length:atIndex:"),
            (
                (&raw const band_height).cast::<core::ffi::c_void>(),
                size_of::<f32>(),
                3_usize,
            ),
        );
    }
    let set_fragment_texture = |texture: MetalObject, index: usize| {
        // SAFETY: `encoder` 存活；纹理由调用方保证存活；下标是 NSUInteger。
        unsafe {
            send::<(), _>(
                encoder,
                sel!("setFragmentTexture:atIndex:"),
                (texture, index),
            );
        };
    };
    set_fragment_texture(resources.master_texture, 0);
    set_fragment_texture(resources.slave_texture, 1);
    set_fragment_texture(resources.master_mask, 2);
    set_fragment_texture(resources.slave_mask, 3);
    // effect_control = {1, 0}：padding 坐标的往返即使在零 padding 下也要保留，
    // (uv - .5) + .5 在真实 P010 帧上有可观测的采样舍入。
    let effect_control: [i32; 2] = [1, 0];
    // SAFETY: `encoder` 存活；字节指针在调用期间有效，Metal 复制它们。
    unsafe {
        send::<(), _>(
            encoder,
            sel!("setFragmentBytes:length:atIndex:"),
            (
                effect_control.as_ptr().cast::<core::ffi::c_void>(),
                size_of_val(&effect_control),
                0_usize,
            ),
        );
    };
    // SAFETY: `encoder` 存活；索引缓冲由调用方保证存活且至少有 `index_count` 个 uint32。
    unsafe {
        send::<(), _>(
            encoder,
            sel!("drawIndexedPrimitives:indexCount:indexType:indexBuffer:indexBufferOffset:"),
            (
                PRIMITIVE_TYPE_TRIANGLE_STRIP,
                resources.index_count,
                INDEX_TYPE_UINT32,
                resources.indices,
                0_usize,
            ),
        );
    };
    // SAFETY: `encoder` 存活；`endEncoding` 无返回值。
    unsafe { send::<(), _>(encoder, sel!("endEncoding"), ()) };

    if command_buffer.is_null() {
        // SAFETY: `command` 是本函数取得、尚未提交的命令缓冲。
        unsafe { commit_and_wait(command, "Metal PanoRect") }
    } else {
        Ok(())
    }
}

/// 便利入口：上传两眼、光栅化、把两张结果读回调用方的缓冲。每张缓冲需要 `row_count` 行、
/// 每行至少 `output_width × 4` 字节。
///
/// # Errors
///
/// 输入非法、目标缓冲装不下、上传或渲染失败时返回错误。
#[expect(clippy::too_many_arguments, reason = "与 C++ 入口的参数逐一对应")]
pub fn pano_rect(
    context: &MetalContext,
    cache: &mut MetalResourceCache,
    mesh: &WarpMeshView<'_>,
    masks: &WarpMaskPair<'_>,
    geometry: &PanoRectGeometry,
    master: &Rgba16FloatSpan<'_>,
    slave: &Rgba16FloatSpan<'_>,
    upper: &mut [u8],
    lower: &mut [u8],
    row_stride: usize,
) -> Status {
    if cfg!(not(target_vendor = "apple")) {
        return Err(unavailable());
    }
    master.validate()?;
    slave.validate()?;
    geometry.validate()?;
    let tight_row = geometry.output_width.checked_mul(4).ok_or_else(|| {
        platform_error(
            ErrorCode::OutOfBounds,
            "PanoRect 读回的目标缓冲不足以容纳全部行",
        )
    })?;
    if row_stride < tight_row {
        return Err(platform_error(
            ErrorCode::InvalidArgument,
            "PanoRect 读回的目标行跨度小于一行字节数",
        ));
    }
    let required = row_stride
        .checked_mul(geometry.row_count - 1)
        .and_then(|value| value.checked_add(tight_row));
    if required.is_none_or(|required| upper.len() < required || lower.len() < required) {
        return Err(platform_error(
            ErrorCode::OutOfBounds,
            "PanoRect 读回的目标缓冲不足以容纳全部行",
        ));
    }

    let _pool = AutoreleasePool::new();
    // SAFETY: `master` 已校验：数据覆盖 `row_stride × (height − 1) + width × 8` 字节。
    let master_texture = unsafe {
        cache.upload_texture(
            "pano_rect.master",
            master.width,
            master.height,
            PIXEL_FORMAT_RGBA16_FLOAT,
            master.data.as_ptr().cast(),
            master.row_stride,
        )
    }?;
    // SAFETY: 同上，`slave` 已校验。
    let slave_texture = unsafe {
        cache.upload_texture(
            "pano_rect.slave",
            slave.width,
            slave.height,
            PIXEL_FORMAT_RGBA16_FLOAT,
            slave.data.as_ptr().cast(),
            slave.row_stride,
        )
    }?;

    // SAFETY: 两张输入纹理刚由缓存建出并存活；当前持有自动释放池。
    let targets = unsafe {
        encode_pano_rect(
            context,
            cache,
            mesh,
            masks,
            geometry,
            master_texture,
            slave_texture,
            "pano_rect",
        )
    }?;

    // SAFETY: 两张目标是缓存里的 shared BGRA8 纹理，尺寸 `output_width × row_count`；目标缓冲
    // 已核对能容纳全部行。
    unsafe {
        get_bytes(
            targets.upper,
            upper.as_mut_ptr().cast(),
            row_stride,
            geometry.output_width,
            geometry.row_count,
        );
    };
    // SAFETY: 同上。
    unsafe {
        get_bytes(
            targets.lower,
            lower.as_mut_ptr().cast(),
            row_stride,
            geometry.output_width,
            geometry.row_count,
        );
    };
    Ok(())
}
