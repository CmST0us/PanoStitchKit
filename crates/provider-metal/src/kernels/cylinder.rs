// SPDX-License-Identifier: LicenseRef-Proprietary

//! Cylinder（Metal 渲染路径）：把两路输入与中央 seam 按网格光栅化成一张 `RGBA16Float`。普通
//! fragment 只做采样；CPST fragment 额外应用逐列补偿。
//!
//! 与 GLES 侧共用 `ColumnCompensationView` 的契约，但**查表纹理的取法不同**：Metal 用线性
//! 采样器直接采 float32 纹理；GL ES 3.1 不保证 float32 可线性过滤，所以那边在着色器里手工
//! 插值。两条路径的输出不保证彼此逐位相同，各自只与自己那侧的旧实现对照。
//!
//! 纹理绑定编号里有一张**当前用不到**的 `mean_gray`（texture 6）。着色器明确写了
//! `(void)mean_gray;`，但它仍然要上传：中间少一张纹理会让后面每一张都错位，而错位不报错，
//! 只会让某个 stage 采到别人的表。
//!
//! 顶点着色器要 model UV（attribute 3），与 `PanoRect` 不同。

use pano_contracts::{ColumnCompensationView, Rgba16FloatBuffer, Rgba16FloatSpan, WarpMeshView};
use pano_core::{ErrorCode, Result, Status};

use super::{command_or_new, get_bytes};
use crate::context::{MetalContext, RenderPipelineRequest};
use crate::objc_runtime::{
    AutoreleasePool, MetalObject, MtlViewport, PIXEL_FORMAT_BGRA8_UNORM, PIXEL_FORMAT_RG32_FLOAT,
    PIXEL_FORMAT_RGBA16_FLOAT, PIXEL_FORMAT_RGBA32_FLOAT, platform_error, sel, send, unavailable,
};
use crate::render_pass::{
    INDEX_TYPE_UINT32, PRIMITIVE_TYPE_TRIANGLE_STRIP, commit_and_wait, make_color_render_pass,
};
use crate::resource_cache::{
    MetalResourceCache, STORAGE_MODE_SHARED, TEXTURE_USAGE_RENDER_TARGET,
    TEXTURE_USAGE_SHADER_READ, TextureDescriptor, as_bytes,
};

const PIPELINE_NAME: &str = "cpst_cylinder";
const ORDINARY_PIPELINE_NAME: &str = "ordinary_cylinder";
const ORDINARY_FRAGMENT: &str = "panostitchkit_ordinary_cylinder_fragment";

// 源码逐字取自旧实现的 kPanostitchKitMetalSource：公共前导、panostitchkit_valid_uv，以及
// 柱面部分。不重打。
//
// `panostitchkit_valid_uv` 带包含保护，**因为组合根会把这份源码与 PanoRect 那份拼进同一个
// Metal 默认库**：一个 `MetalContext` 只有一个默认库，而两个 kernel 各有自己的源码。
const CYLINDER_SHADER: &str = concat!(
    include_str!("../../shaders/phase3_transition.metal"),
    "\n",
    include_str!("../../shaders/cylinder.metal")
);

/// 这个 kernel 自带的着色器源码。
#[must_use]
pub fn cylinder_shader_source() -> &'static str {
    CYLINDER_SHADER
}

/// 顶点函数名。
pub const CYLINDER_VERTEX: &str = "panostitchkit_cylinder_vertex";
/// CPST 片元函数名。
pub const CYLINDER_FRAGMENT: &str = "panostitchkit_cpst_cylinder_fragment";

/// Cylinder 的选项。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CylinderOptions {
    /// `PanoRectPass::getOverlapRatio()` 写入 fragment buffer(0) 的值。
    pub stitch_width: f32,
    /// 纹理缩放。
    pub texture_scale: f32,
    /// 两眼原图高度。`ext_alpha_ratio` 是 alpha 高度相对**它**的比例，不是相对 seam 高度。
    pub source_height: f32,
    /// 普通拼接只采样两眼与 seam，不用 CPST 表。
    pub apply_compensation: bool,
}

impl Default for CylinderOptions {
    fn default() -> Self {
        Self {
            stitch_width: 0.2,
            texture_scale: 1.0,
            source_height: 0.0,
            apply_compensation: true,
        }
    }
}

impl CylinderOptions {
    /// 校验。
    ///
    /// # Errors
    ///
    /// `stitch_width` 不在 (0, 1]、`texture_scale` 非正，或启用补偿时 `source_height` 非正，
    /// 返回 invalid argument。
    pub fn validate(&self) -> Status {
        if !self.stitch_width.is_finite() || self.stitch_width <= 0.0 || self.stitch_width > 1.0 {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "Cylinder 的 stitch_width 必须落在 (0, 1]",
            ));
        }
        if !self.texture_scale.is_finite() || self.texture_scale <= 0.0 {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "Cylinder 的 texture_scale 必须为正",
            ));
        }
        // source_height 是 ext_alpha_ratio 的分母；为零会得到 inf 或 NaN，而那在着色器里不
        // 报错，只会整片变黑或变白。
        if self.apply_compensation && (!self.source_height.is_finite() || self.source_height <= 0.0)
        {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "Cylinder 的 source_height 必须为正",
            ));
        }
        Ok(())
    }
}

fn request(cache_name: &str, fragment: &str) -> RenderPipelineRequest {
    RenderPipelineRequest {
        cache_name: cache_name.to_owned(),
        vertex_function: CYLINDER_VERTEX.to_owned(),
        fragment_function: fragment.to_owned(),
        color_formats: vec![PIXEL_FORMAT_RGBA16_FLOAT],
        library_name: String::new(),
    }
}

/// 建好渲染管线。重复调用是幂等的。
///
/// # Errors
///
/// 上下文未就绪或管线创建失败时返回错误。
pub fn prepare_cylinder(context: &MetalContext) -> Status {
    context.render_pipeline(&request(PIPELINE_NAME, CYLINDER_FRAGMENT))?;
    Ok(())
}

/// Cylinder 一次派发要绑定的全部原生资源。
///
/// **纹理编号的顺序就是着色器的顺序。** 中间少一张会让后面每一张都错位，而错位不报错。
/// `mean_gray` 当前用不到，但它仍然要占住编号 6。
#[derive(Clone, Copy, Debug)]
pub struct CylinderResources {
    /// 顶点位置（float4）。
    pub positions: MetalObject,
    /// master UV（float2）。
    pub master_uv: MetalObject,
    /// slave UV（float2）。
    pub slave_uv: MetalObject,
    /// model UV（float2）。
    pub model_uv: MetalObject,
    /// triangle strip 索引（uint32）。
    pub indices: MetalObject,
    /// 索引数。
    pub index_count: usize,
    /// 顺序是 **slave 在前、master 在后**——与 `PanoRect` 相反。柱面 framebuffer 顶部用
    /// slave/Camera01，底部用 master/Camera00。
    pub slave_texture: MetalObject,
    /// master 原图。
    pub master_texture: MetalObject,
    /// seam。
    pub seam_texture: MetalObject,
    /// CPST 表（texture 3）。普通模式无需。
    pub factor00: MetalObject,
    /// CPST 表（texture 4）。
    pub factor01: MetalObject,
    /// CPST 表（texture 5）。
    pub alpha: MetalObject,
    /// CPST 表（texture 6）。
    pub mean_gray: MetalObject,
    /// CPST 表（texture 7）。
    pub edge_factor00: MetalObject,
    /// CPST 表（texture 8）。
    pub edge_factor01: MetalObject,
    /// CPST 表（texture 9）。
    pub edge_alpha: MetalObject,
    /// 渲染目标：一张 `RGBA16Float`。
    pub target: MetalObject,
}

impl Default for CylinderResources {
    fn default() -> Self {
        let null = core::ptr::null_mut();
        Self {
            positions: null,
            master_uv: null,
            slave_uv: null,
            model_uv: null,
            indices: null,
            index_count: 0,
            slave_texture: null,
            master_texture: null,
            seam_texture: null,
            factor00: null,
            factor01: null,
            alpha: null,
            mean_gray: null,
            edge_factor00: null,
            edge_factor01: null,
            edge_alpha: null,
            target: null,
        }
    }
}

impl CylinderResources {
    /// 校验。
    ///
    /// # Errors
    ///
    /// 缺资源、启用补偿时缺 CPST 表或索引数为零时返回 invalid argument。非 Apple 平台上返回
    /// unsupported。
    pub fn validate(&self, apply_compensation: bool) -> Status {
        if cfg!(not(target_vendor = "apple")) {
            return Err(unavailable());
        }
        let required = [
            self.positions,
            self.master_uv,
            self.slave_uv,
            self.model_uv,
            self.indices,
            self.slave_texture,
            self.master_texture,
            self.seam_texture,
            self.target,
        ];
        if required.iter().any(|handle| handle.is_null()) {
            // **逐样都要有。** 少一张纹理会让后面每一张都错位，而错位不报错。
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "Cylinder 的原生资源不完整",
            ));
        }
        let tables = [
            self.factor00,
            self.factor01,
            self.alpha,
            self.mean_gray,
            self.edge_factor00,
            self.edge_factor01,
            self.edge_alpha,
        ];
        if apply_compensation && tables.iter().any(|handle| handle.is_null()) {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "Cylinder CPST tables are incomplete",
            ));
        }
        if self.index_count == 0 {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "Cylinder 的索引数不能为零",
            ));
        }
        Ok(())
    }
}

/// 逐列补偿的两个标量。它们不在纹理里，也推不出来。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CylinderCompensationScalars {
    /// 使用智能增强的加性 RGB 过渡表。
    pub phase3: bool,
    /// alpha 扩展高度。
    pub ext_alpha_height: i32,
    /// 边缘 alpha 扩展高度。
    pub edge_ext_alpha_height: i32,
}

#[repr(C)]
struct CpstCylinderParams {
    phase3: u32,
    stitch_width: f32,
    texture_scale: f32,
    ext_alpha_ratio: f32,
    edge_ext_alpha_ratio: f32,
}

// 模型 UV 是 column/(W-1)、row/(H-1)。两个整数分母先各自转 double 再相除，与旧实现逐字一致。
//
// 这一条**不是**承重的：double 有 53 位有效，而 2×24+2 = 50 ≤ 53，因此对任意 float 操作数，
// `float(double(a)/double(b))` 恒等于 `float(a)/float(b)`。保留 double 写法是因为迁移期的
// 规则是逐字搬运。
fn make_model_uv(width: usize, height: usize) -> Vec<f32> {
    let mut uv = vec![0.0_f32; width * height * 2];
    let column_denominator = width.saturating_sub(1) as f64;
    let row_denominator = height.saturating_sub(1) as f64;
    for row in 0..height {
        for column in 0..width {
            let at = (row * width + column) * 2;
            if let Some(pair) = uv.get_mut(at..at + 2) {
                pair[0] = (column as f64 / column_denominator) as f32;
                pair[1] = (row as f64 / row_denominator) as f32;
            }
        }
    }
    uv
}

// 把最多四路 float 行打包成 width×1 的浮点纹理。
//
// 通道数决定像素格式：因子表是三路走 RGBA32Float，alpha 与 mean_gray 是两路走 RG32Float。
// 用错格式不会报错——采样时多出来的通道读到 0，表现为某一路补偿整体失效。
fn upload_factor_row(
    cache: &mut MetalResourceCache,
    slot: &str,
    width: usize,
    channels: usize,
    rows: &[&[f32]],
) -> Result<MetalObject> {
    let format = if channels <= 2 {
        PIXEL_FORMAT_RG32_FLOAT
    } else {
        PIXEL_FORMAT_RGBA32_FLOAT
    };
    let stride = width * channels * size_of::<f32>();
    let mut packed = vec![0.0_f32; width * channels];
    for (channel, row) in rows.iter().take(channels).enumerate() {
        for (pixel, &value) in packed.chunks_exact_mut(channels).zip(row.iter()) {
            pixel[channel] = value;
        }
    }
    if packed.is_empty() {
        // 宽度为零时 C++ 的 `packed.data()` 是空指针，`uploadTexture` 以"缺少数据"拒绝。
        return Err(platform_error(
            ErrorCode::InvalidArgument,
            format!("纹理上传缺少数据：{slot}"),
        ));
    }
    // SAFETY: `packed` 恰好有 `width × channels` 个 f32，即一行 `stride` 字节。
    unsafe { cache.upload_texture(slot, width, 1, format, packed.as_ptr().cast(), stride) }
}

/// 把已经在设备上的资源直接渲染到指定目标。
///
/// `command_buffer` 非 nil 时只编码；它的拥有者保活资源并提交。为 nil 时自己提交并等待。
///
/// # Errors
///
/// 资源、选项或尺寸非法、管线或 encoder 创建失败、GPU 执行失败时返回错误。
///
/// # Safety
///
/// `resources` 的每个对象为 nil 或与着色器绑定类型一致的存活对象；`index_count` 不超过
/// 索引缓冲中的 uint32 个数；`command_buffer` 为 nil 或尚未提交的存活命令缓冲。
#[expect(clippy::too_many_arguments, reason = "与 C++ 入口的参数逐一对应")]
pub unsafe fn encode_cylinder_into(
    context: &MetalContext,
    resources: &CylinderResources,
    options: &CylinderOptions,
    scalars: &CylinderCompensationScalars,
    output_width: usize,
    output_height: usize,
    index_count: usize,
    command_buffer: MetalObject,
) -> Status {
    resources.validate(options.apply_compensation)?;
    options.validate()?;
    if output_width == 0 || output_height == 0 {
        return Err(platform_error(
            ErrorCode::InvalidArgument,
            "Cylinder 的输出尺寸为空",
        ));
    }
    if index_count == 0 {
        return Err(platform_error(
            ErrorCode::InvalidArgument,
            "Cylinder 的索引数不能为零",
        ));
    }
    let pipeline = context.render_pipeline(&if options.apply_compensation {
        request(PIPELINE_NAME, CYLINDER_FRAGMENT)
    } else {
        request(ORDINARY_PIPELINE_NAME, ORDINARY_FRAGMENT)
    })?;

    let _pool = AutoreleasePool::new();

    // SAFETY: 目标由调用方保证是存活的 RGBA16Float 渲染目标；当前持有自动释放池。
    let pass = unsafe { make_color_render_pass(&[resources.target]) }?;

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
            "无法创建 Cylinder render encoder",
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
    set_vertex_buffer(resources.model_uv, 3);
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
    // 顺序是 slave 在前、master 在后——与 PanoRect 相反。
    set_fragment_texture(resources.slave_texture, 0);
    set_fragment_texture(resources.master_texture, 1);
    set_fragment_texture(resources.seam_texture, 2);
    if options.apply_compensation {
        set_fragment_texture(resources.factor00, 3);
        set_fragment_texture(resources.factor01, 4);
        set_fragment_texture(resources.alpha, 5);
        set_fragment_texture(resources.mean_gray, 6);
        set_fragment_texture(resources.edge_factor00, 7);
        set_fragment_texture(resources.edge_factor01, 8);
        set_fragment_texture(resources.edge_alpha, 9);
    }

    let params = CpstCylinderParams {
        phase3: u32::from(scalars.phase3),
        stitch_width: options.stitch_width,
        texture_scale: options.texture_scale,
        ext_alpha_ratio: if options.apply_compensation {
            scalars.ext_alpha_height as f32 / options.source_height
        } else {
            0.0
        },
        edge_ext_alpha_ratio: if options.apply_compensation {
            scalars.edge_ext_alpha_height as f32 / options.source_height
        } else {
            0.0
        },
    };
    // SAFETY: `encoder` 存活；`params` 在调用期间有效，Metal 复制这些字节。
    unsafe {
        send::<(), _>(
            encoder,
            sel!("setFragmentBytes:length:atIndex:"),
            (
                (&raw const params).cast::<core::ffi::c_void>(),
                size_of::<CpstCylinderParams>(),
                0_usize,
            ),
        );
    };
    // SAFETY: `encoder` 存活；调用方保证索引缓冲至少有 `index_count` 个 uint32。
    unsafe {
        send::<(), _>(
            encoder,
            sel!("drawIndexedPrimitives:indexCount:indexType:indexBuffer:indexBufferOffset:"),
            (
                PRIMITIVE_TYPE_TRIANGLE_STRIP,
                index_count,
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
        unsafe { commit_and_wait(command, "Metal CPST Cylinder") }
    } else {
        Ok(())
    }
}

/// 光栅化到缓存里的 `RGBA16Float` 纹理，返回它。调用方负责读回。
///
/// `seam_width` 必须等于 `compensation.factor_width`：着色器把因子的列索引直接当 seam 的列
/// 索引用。错位不报错，只会让接缝处颜色整体偏移。
///
/// # Errors
///
/// 输入纹理缺失、尺寸/选项/网格/补偿非法、宽度不符、上传或渲染失败时返回错误。
///
/// # Safety
///
/// 三张输入纹理为 nil 或存活的可采样纹理；调用方持有一个自动释放池。
#[expect(clippy::too_many_arguments, reason = "与 C++ 入口的参数逐一对应")]
pub unsafe fn encode_cylinder(
    context: &MetalContext,
    cache: &mut MetalResourceCache,
    mesh: &WarpMeshView<'_>,
    compensation: &ColumnCompensationView<'_>,
    options: &CylinderOptions,
    output_width: usize,
    output_height: usize,
    master_texture: MetalObject,
    slave_texture: MetalObject,
    seam_texture: MetalObject,
    seam_width: usize,
    slot_prefix: &str,
) -> Result<MetalObject> {
    if cfg!(not(target_vendor = "apple")) {
        return Err(unavailable());
    }
    if master_texture.is_null() || slave_texture.is_null() || seam_texture.is_null() {
        return Err(platform_error(
            ErrorCode::InvalidArgument,
            "Cylinder 缺少两眼或 seam 纹理",
        ));
    }
    if output_width == 0 || output_height == 0 {
        return Err(platform_error(
            ErrorCode::InvalidArgument,
            "Cylinder 的输出尺寸为空",
        ));
    }
    options.validate()?;
    mesh.validate()?;
    compensation.validate()?;
    if seam_width != compensation.factor_width {
        return Err(platform_error(
            ErrorCode::InvalidArgument,
            "Cylinder 的 CPST 因子宽度必须等于 seam 宽度",
        )
        .with("factorWidth", compensation.factor_width)
        .with("seamWidth", seam_width));
    }

    context.render_pipeline(&request(PIPELINE_NAME, CYLINDER_FRAGMENT))?;

    let _pool = AutoreleasePool::new();

    let factor_width = compensation.factor_width;
    let alpha_width = compensation.alpha_width();
    let edge_alpha_width = compensation.edge_alpha_width();
    let edge_factor_width = compensation.edge_factor_width();
    let has_alpha = compensation.has_alpha();
    let has_edge = compensation.has_edge();

    let slot = |suffix: &str| format!("{slot_prefix}{suffix}");
    let factor00 = upload_factor_row(
        cache,
        &slot(".factor00"),
        factor_width,
        4,
        &[
            compensation.master.luma,
            compensation.master.chroma_red,
            compensation.master.chroma_blue,
        ],
    )?;
    let factor01 = upload_factor_row(
        cache,
        &slot(".factor01"),
        factor_width,
        4,
        &[
            compensation.slave.luma,
            compensation.slave.chroma_red,
            compensation.slave.chroma_blue,
        ],
    )?;
    let alpha_rows: &[&[f32]] = if has_alpha {
        &[compensation.alphas.master, compensation.alphas.slave]
    } else {
        &[]
    };
    let alpha = upload_factor_row(cache, &slot(".alpha"), alpha_width, 2, alpha_rows)?;
    // mean_gray 着色器不用，但必须占住 texture 6。
    let mean_gray = upload_factor_row(
        cache,
        &slot(".mean_gray"),
        factor_width,
        2,
        &[compensation.mean_gray.master, compensation.mean_gray.slave],
    )?;
    let edge_master_rows: &[&[f32]] = if has_edge {
        &[
            compensation.edge_master.luma,
            compensation.edge_master.chroma_red,
            compensation.edge_master.chroma_blue,
        ]
    } else {
        &[]
    };
    let edge_factor00 = upload_factor_row(
        cache,
        &slot(".edge_factor00"),
        edge_factor_width,
        4,
        edge_master_rows,
    )?;
    let edge_slave_rows: &[&[f32]] = if has_edge {
        &[
            compensation.edge_slave.luma,
            compensation.edge_slave.chroma_red,
            compensation.edge_slave.chroma_blue,
        ]
    } else {
        &[]
    };
    let edge_factor01 = upload_factor_row(
        cache,
        &slot(".edge_factor01"),
        edge_factor_width,
        4,
        edge_slave_rows,
    )?;
    let edge_alpha_rows: &[&[f32]] = if has_edge {
        &[
            compensation.edge_alphas.master,
            compensation.edge_alphas.slave,
        ]
    } else {
        &[]
    };
    let edge_alpha = upload_factor_row(
        cache,
        &slot(".edge_alpha"),
        edge_alpha_width,
        2,
        edge_alpha_rows,
    )?;

    let model_uv = make_model_uv(mesh.width, mesh.height);
    let uploads: [(&str, &[u8]); 5] = [
        (".positions", as_bytes(mesh.positions)),
        (".master_uv", as_bytes(mesh.master_uv)),
        (".slave_uv", as_bytes(mesh.slave_uv)),
        (".model_uv", as_bytes(&model_uv)),
        (".indices", as_bytes(mesh.indices)),
    ];
    for (suffix, bytes) in uploads {
        cache.upload_buffer(&slot(suffix), bytes)?;
    }
    let positions = cache.buffer(&slot(".positions"), size_of_val(mesh.positions))?;
    let master_uv = cache.buffer(&slot(".master_uv"), size_of_val(mesh.master_uv))?;
    let slave_uv = cache.buffer(&slot(".slave_uv"), size_of_val(mesh.slave_uv))?;
    let model_uv_buffer = cache.buffer(&slot(".model_uv"), size_of_val(model_uv.as_slice()))?;
    let indices = cache.buffer(&slot(".indices"), size_of_val(mesh.indices))?;

    let target = cache.texture(
        &slot(".output"),
        &TextureDescriptor {
            width: output_width,
            height: output_height,
            pixel_format: PIXEL_FORMAT_RGBA16_FLOAT,
            usage: TEXTURE_USAGE_RENDER_TARGET | TEXTURE_USAGE_SHADER_READ,
            storage_mode: STORAGE_MODE_SHARED,
        },
    )?;

    let resources = CylinderResources {
        positions: positions.buffer,
        master_uv: master_uv.buffer,
        slave_uv: slave_uv.buffer,
        model_uv: model_uv_buffer.buffer,
        indices: indices.buffer,
        index_count: mesh.indices.len(),
        slave_texture,
        master_texture,
        seam_texture,
        factor00,
        factor01,
        alpha,
        mean_gray,
        edge_factor00,
        edge_factor01,
        edge_alpha,
        target,
    };

    let scalars = CylinderCompensationScalars {
        phase3: false,
        ext_alpha_height: compensation.ext_alpha_height,
        edge_ext_alpha_height: compensation.edge_ext_alpha_height,
    };
    // **两条路走同一段编码逻辑。** 各写一份的话纹理编号迟早会在其中一份上错位。
    // SAFETY: 资源都来自缓存（存活）或调用方（由前置条件保证）；索引缓冲正好有
    // `mesh.indices.len()` 个 uint32；自己提交。
    unsafe {
        encode_cylinder_into(
            context,
            &resources,
            options,
            &scalars,
            output_width,
            output_height,
            mesh.indices.len(),
            core::ptr::null_mut(),
        )
    }?;
    Ok(target)
}

/// 便利入口：上传两眼与 seam、光栅化、读回。seam 是物理 BGRA8。
///
/// # Errors
///
/// 输入非法、seam 缓冲不足、上传或渲染失败时返回错误。
#[expect(clippy::too_many_arguments, reason = "与 C++ 入口的参数逐一对应")]
pub fn cylinder(
    context: &MetalContext,
    cache: &mut MetalResourceCache,
    mesh: &WarpMeshView<'_>,
    compensation: &ColumnCompensationView<'_>,
    options: &CylinderOptions,
    output_width: usize,
    output_height: usize,
    master: &Rgba16FloatSpan<'_>,
    slave: &Rgba16FloatSpan<'_>,
    seam: &[u8],
    seam_width: usize,
    seam_height: usize,
    seam_row_stride: usize,
) -> Result<Rgba16FloatBuffer> {
    if cfg!(not(target_vendor = "apple")) {
        return Err(unavailable());
    }
    master.validate()?;
    slave.validate()?;
    if seam_width == 0 || seam_height == 0 {
        return Err(platform_error(
            ErrorCode::InvalidArgument,
            "Cylinder 的 seam 尺寸为空",
        ));
    }
    let tight_row = seam_width.checked_mul(4);
    let required = tight_row.and_then(|row| {
        seam_row_stride
            .checked_mul(seam_height - 1)?
            .checked_add(row)
    });
    match (tight_row, required) {
        (Some(row), Some(required)) if seam_row_stride >= row && seam.len() >= required => {}
        _ => {
            return Err(platform_error(
                ErrorCode::OutOfBounds,
                "Cylinder 的 seam 缓冲不足以容纳全部行",
            ));
        }
    }

    let _pool = AutoreleasePool::new();
    // SAFETY: `master` 已校验：数据覆盖整幅。
    let master_texture = unsafe {
        cache.upload_texture(
            "cpst_cylinder.master",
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
            "cpst_cylinder.slave",
            slave.width,
            slave.height,
            PIXEL_FORMAT_RGBA16_FLOAT,
            slave.data.as_ptr().cast(),
            slave.row_stride,
        )
    }?;
    // Metal 直接消费产品的 BGRA 物理字节序，不像 GLES 那样要在 CPU 上换序。
    // SAFETY: seam 缓冲已核对能容纳全部行。
    let seam_texture = unsafe {
        cache.upload_texture(
            "cpst_cylinder.seam",
            seam_width,
            seam_height,
            PIXEL_FORMAT_BGRA8_UNORM,
            seam.as_ptr().cast(),
            seam_row_stride,
        )
    }?;

    // SAFETY: 三张输入纹理刚由缓存建出并存活；当前持有自动释放池。
    let target = unsafe {
        encode_cylinder(
            context,
            cache,
            mesh,
            compensation,
            options,
            output_width,
            output_height,
            master_texture,
            slave_texture,
            seam_texture,
            seam_width,
            "cpst_cylinder",
        )
    }?;

    let mut image = Rgba16FloatBuffer::allocate(output_width, output_height)?;
    // SAFETY: `target` 是缓存里的 shared RGBA16Float 纹理，尺寸为输出尺寸；`image` 紧密排列，
    // 恰好容纳整幅。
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
