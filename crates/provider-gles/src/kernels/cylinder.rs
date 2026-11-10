// SPDX-License-Identifier: LicenseRef-Proprietary

//! CPST Cylinder：把两路输入与中央 seam 按网格光栅化成一张 `RGBA16Float`，并按逐列补偿
//! 因子调整颜色。
//!
//! 这是 GLES 侧唯一需要 model UV 的网格光栅 operation——顶点着色器额外取 attribute 3，
//! 因此网格槽要带 model UV。
//!
//! 补偿因子经 `pano_contracts::column_compensation` 传递。查表纹理是 width×1 的 RGBA32F，
//! **着色器用 texelFetch 手工插值**：GL ES 3.1 不保证 float32 纹理可线性过滤，所以这里
//! 复刻 Metal 线性采样器在 `clamp_to_edge` 下的行为。
//!
//! `ext_alpha_height == 0` 时仍然建占位纹理：纹理绑定编号错位不会报错，只会让某个 stage
//! 采到别人的表。

use pano_contracts::{ColumnCompensationView, Rgba16FloatBuffer, Rgba16FloatSpan, WarpMeshView};
use pano_core::{Error, ErrorCode, Result, Status, domain};
use pano_interop_dmabuf::Image;

use crate::context::GlesContext;
use crate::external_sampling::{
    MASTER_SAMPLER_NAME, SLAVE_SAMPLER_NAME, bind_external_sampling, external_sampling_source,
    external_sampling_supported,
};
use crate::gl_api::{GlApi, check_gl_error};
use crate::gl_types::{
    GL_BLEND, GL_COLOR_ATTACHMENT0, GL_COLOR_BUFFER_BIT, GL_CULL_FACE, GL_DEPTH_TEST, GL_FLOAT,
    GL_FRAMEBUFFER, GL_FRAMEBUFFER_BARRIER_BIT, GL_FRAMEBUFFER_COMPLETE, GL_LINEAR, GL_RGBA,
    GL_RGBA16F, GL_RGBA32F, GL_TEXTURE_2D, GL_TEXTURE_EXTERNAL_OES, GL_TEXTURE_FETCH_BARRIER_BIT,
    GL_TEXTURE_MAG_FILTER, GL_TEXTURE_MIN_FILTER, GL_TEXTURE0, GL_TRIANGLE_STRIP,
    GL_UNPACK_ALIGNMENT, GL_UNPACK_ROW_LENGTH, GL_UNSIGNED_INT, GlEnum, GlInt, GlSizei, GlUint,
};
use crate::mesh_slot::GlesMeshSlot;
use crate::resource_cache::{GlesResourceCache, TextureDescriptor};
use crate::transfer::{read_back_rgba16_float, upload_bgra8, upload_rgba16_float};

const PROGRAM_NAME: &str = "cpst_cylinder";
/// 外部采样那一份是**改写出来的**，所以必须另一个 program 名。
const EXTERNAL_PROGRAM_NAME: &str = "cpst_cylinder.external";

/// 两段源码逐字取自旧实现的 kCylinderVertex / kCpstCylinderFragment，不重打。
const CYLINDER_VERTEX: &str = include_str!("../../shaders/cylinder_vertex.glsl");
const CPST_CYLINDER_FRAGMENT: &str = include_str!("../../shaders/cpst_cylinder_fragment.glsl");

fn invalid(message: &str) -> Error {
    Error::new(domain::PLATFORM, ErrorCode::InvalidArgument, message)
}

/// Cylinder 的标量参数。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CylinderOptions {
    /// `PanoRectPass::getOverlapRatio()` 写入 fragment buffer(1) 的值。Osmo 360 10.1.0
    /// 普通 AI 路径在 7680×3840 输出上是 768/3840 = 0.2。
    pub stitch_width: f32,
    /// seam 纹理相对输出的缩放。
    pub texture_scale: f32,
    /// 两眼原图的高度。`ext_alpha_ratio` 是 alpha 高度相对**它**的比例，不是相对 seam
    /// 高度——这两者很容易混。
    pub source_height: f32,
}

impl Default for CylinderOptions {
    fn default() -> Self {
        Self {
            stitch_width: 0.2,
            texture_scale: 1.0,
            source_height: 0.0,
        }
    }
}

impl CylinderOptions {
    /// 校验。
    ///
    /// # Errors
    ///
    /// 任何一项非有限或越界时返回 [`ErrorCode::InvalidArgument`]。
    pub fn validate(&self) -> Status {
        if !self.stitch_width.is_finite() || self.stitch_width <= 0.0 || self.stitch_width > 1.0 {
            return Err(invalid("Cylinder 的 stitch_width 必须落在 (0, 1]"));
        }
        if !self.texture_scale.is_finite() || self.texture_scale <= 0.0 {
            return Err(invalid("Cylinder 的 texture_scale 必须为正"));
        }
        // source_height 是 ext_alpha_ratio 的分母，为零会得到 inf 或 NaN，而那会在着色器
        // 里变成整片黑或整片白，不会报错。
        if !self.source_height.is_finite() || self.source_height <= 0.0 {
            return Err(invalid("Cylinder 的 source_height 必须为正"));
        }
        Ok(())
    }
}

/// Cylinder 一次派发要绑定的全部 GL 对象。
///
/// **纹理编号的顺序就是着色器的顺序。** 中间少一张会让后面每一张都错位，而错位不报错，
/// 所以字段按绑定顺序排。
#[derive(Clone, Copy, Debug, Default)]
pub struct CylinderBindings<'a> {
    /// 单元 0：slave 原图。
    pub slave_texture: GlUint,
    /// 单元 1：master 原图。
    pub master_texture: GlUint,
    /// 单元 2：seam。
    pub seam_texture: GlUint,
    /// 单元 3。
    pub factor00: GlUint,
    /// 单元 4。
    pub factor01: GlUint,
    /// 单元 5。
    pub alpha: GlUint,
    /// 单元 6。
    pub edge_factor00: GlUint,
    /// 单元 7。
    pub edge_factor01: GlUint,
    /// 单元 8。
    pub edge_alpha: GlUint,
    /// 渲染目标：一张 `RGBA16Float` 纹理。
    pub target: GlUint,
    /// **由调用方持有并复用**的 framebuffer。
    pub framebuffer: GlUint,
    /// 两眼是不是 DMA-BUF 导入的外部纹理。**柱面也要这条路**：零拷贝链里柱面与 `PanoRect`
    /// 采的是同一对解码器 DMA-BUF，两步的 YUV→RGB 必须来自同一条实现。
    pub external: bool,
    /// 仅 external：master 的描述。
    pub master_image: Option<&'a Image>,
    /// 仅 external：slave 的描述。
    pub slave_image: Option<&'a Image>,
}

impl CylinderBindings<'_> {
    /// 校验。
    ///
    /// # Errors
    ///
    /// 任何一个对象为零、或 external 与描述不一致时返回 [`ErrorCode::InvalidArgument`]。
    pub fn validate(&self) -> Status {
        if self.slave_texture == 0 || self.master_texture == 0 || self.seam_texture == 0 {
            return Err(invalid("Cylinder 缺少两眼或 seam 纹理"));
        }
        // 七张表**一张都不能缺**，包括不参与时的占位。
        if self.factor00 == 0
            || self.factor01 == 0
            || self.alpha == 0
            || self.edge_factor00 == 0
            || self.edge_factor01 == 0
            || self.edge_alpha == 0
        {
            return Err(invalid("Cylinder 缺少逐列补偿表（不参与时也要占位纹理）"));
        }
        if self.target == 0 {
            return Err(invalid("Cylinder 缺少渲染目标"));
        }
        if self.framebuffer == 0 {
            return Err(invalid("Cylinder 缺少调用方持有的 framebuffer"));
        }
        if self.external != self.master_image.is_some()
            || self.external != self.slave_image.is_some()
        {
            return Err(invalid("external 与两眼的原生描述必须同时给或同时不给"));
        }
        Ok(())
    }
}

/// 补偿表的那几个标量。
///
/// 走 [`ColumnCompensationView`] 时它们从视图里读；走设备纹理时表已经在 GPU 上了，宽度
/// 只有调用方知道。所以这条路上必须显式传——**着色器按这几个宽度手工插值**，错一个就是
/// 整条接缝偏色。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CylinderCompensationScalars {
    /// 主 alpha 高度。
    pub ext_alpha_height: i32,
    /// 边缘 alpha 高度。
    pub edge_ext_alpha_height: i32,
    /// 因子表宽度。
    pub factor_width: usize,
    /// 主 alpha 表宽度。
    pub alpha_width: usize,
    /// 边缘因子表宽度。
    pub edge_factor_width: usize,
    /// 边缘 alpha 表宽度。
    pub edge_alpha_width: usize,
}

impl CylinderCompensationScalars {
    /// 校验。alpha / edge 那几张不参与时宽度为零是合法的：占位纹理仍然绑着。
    ///
    /// # Errors
    ///
    /// 因子宽度为零或 alpha 高度为负时返回 [`ErrorCode::InvalidArgument`]。
    pub fn validate(&self) -> Status {
        if self.factor_width == 0 {
            return Err(invalid("CPST 因子宽度不能为零"));
        }
        if self.ext_alpha_height < 0 || self.edge_ext_alpha_height < 0 {
            return Err(invalid("CPST 的 alpha 高度不能为负"));
        }
        Ok(())
    }
}

/// 把最多四路 float 行打包成 width×1 的 RGBA32F 纹理。
///
/// 行数少于 4 时其余通道保持全零，对应占位纹理。行比 width 短时只填前面那些——旧实现就
/// 是这么做的，因为"表比声明的宽度短"在产品数据里确实出现过。
fn upload_factor_row(
    api: &GlApi,
    cache: &mut GlesResourceCache,
    slot: &str,
    width: usize,
    rows: &[&[f32]],
) -> Result<GlUint> {
    let lease = cache.texture(
        slot,
        &TextureDescriptor {
            internal_format: GL_RGBA32F,
            width,
            height: 1,
            linear_filter: false,
        },
    )?;
    let mut packed = vec![0.0_f32; width * 4];
    for (channel, row) in rows.iter().take(4).enumerate() {
        for (pixel, &value) in packed.chunks_exact_mut(4).zip(row.iter()) {
            pixel[channel] = value;
        }
    }
    api.bind_texture(GL_TEXTURE_2D, lease.object);
    api.pixel_store_i(GL_UNPACK_ALIGNMENT, 4);
    api.pixel_store_i(GL_UNPACK_ROW_LENGTH, 0);
    // SAFETY: 解包对齐为 4、行长为 0，一行 width 个 RGBA32F 是 16 的倍数，GL 读取
    // width*16 字节，正是 `packed` 的大小。
    unsafe {
        api.tex_sub_image_2d(
            GL_TEXTURE_2D,
            0,
            0,
            0,
            width as GlSizei,
            1,
            GL_RGBA,
            GL_FLOAT,
            packed.as_ptr().cast(),
        );
    };
    check_gl_error(api, "上传逐列补偿查表纹理")?;
    Ok(lease.object)
}

/// 按 external 取 program。改写那份片元着色器而不是另写一份：两个变体必须逐行对应。
fn program_for(context: &mut GlesContext, external: bool) -> Result<GlUint> {
    if !external {
        return context.render_program(PROGRAM_NAME, CYLINDER_VERTEX, CPST_CYLINDER_FRAGMENT);
    }
    let api = context.loaded_api()?;
    if !external_sampling_supported(&api) {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::Unsupported,
            "外部纹理输入需要 GL_OES_EGL_image_external_essl3",
        ));
    }
    let fragment = external_sampling_source(CPST_CYLINDER_FRAGMENT)?;
    context.render_program(EXTERNAL_PROGRAM_NAME, CYLINDER_VERTEX, &fragment)
}

/// 把已经在设备上的资源直接渲染到指定目标。
///
/// 网格由调用方的 `mesh_slot` 负责（`bind_device_uv` 或 `upload` 都行，**但必须带 model
/// UV**——柱面的顶点着色器取 attribute 3），本函数只读它的 `index_count()`。
///
/// # Errors
///
/// 参数非法、上下文未就绪、缺少外部采样扩展、渲染目标不完整或 GL 报错时返回对应错误。
pub fn encode_cylinder_into(
    context: &mut GlesContext,
    mesh_slot: &GlesMeshSlot,
    bindings: &CylinderBindings<'_>,
    options: &CylinderOptions,
    scalars: &CylinderCompensationScalars,
    output_width: usize,
    output_height: usize,
) -> Status {
    bindings.validate()?;
    options.validate()?;
    scalars.validate()?;
    if output_width == 0 || output_height == 0 {
        return Err(invalid("Cylinder 的输出尺寸为空"));
    }
    context.make_current()?;
    let program = program_for(context, bindings.external)?;

    let api = context.loaded_api()?;
    api.bind_framebuffer(GL_FRAMEBUFFER, bindings.framebuffer);
    api.framebuffer_texture_2d(
        GL_FRAMEBUFFER,
        GL_COLOR_ATTACHMENT0,
        GL_TEXTURE_2D,
        bindings.target,
        0,
    );
    api.draw_buffers(&[GL_COLOR_ATTACHMENT0]);
    if api.check_framebuffer_status(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::IoError,
            "Cylinder RGBA16Float 渲染目标不完整",
        ));
    }

    api.disable(GL_DEPTH_TEST);
    api.disable(GL_BLEND);
    api.disable(GL_CULL_FACE);
    api.viewport(0, 0, output_width as GlSizei, output_height as GlSizei);
    api.clear_color(0.0, 0.0, 0.0, 0.0);
    api.clear(GL_COLOR_BUFFER_BIT);

    api.use_program(program);
    let bind = |texture: GlUint, unit: GlUint, target: GlEnum| {
        api.active_texture(GL_TEXTURE0 + unit);
        api.bind_texture(target, texture);
    };
    // 两眼按 external 绑到不同的目标；seam 与七张表**永远是普通纹理**——它们是这条链自己
    // 产的。
    let eye_target = if bindings.external {
        GL_TEXTURE_EXTERNAL_OES
    } else {
        GL_TEXTURE_2D
    };
    bind(bindings.slave_texture, 0, eye_target);
    bind(bindings.master_texture, 1, eye_target);
    bind(bindings.seam_texture, 2, GL_TEXTURE_2D);
    // 常驻的混合目标初始是 nearest 过滤（为了 imageStore）；Cylinder 必须像采样一张线性
    // 过滤的 CPU 上传那样采它，否则接缝会错一个量化级。
    api.tex_parameter_i(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR as GlInt);
    api.tex_parameter_i(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR as GlInt);
    bind(bindings.factor00, 3, GL_TEXTURE_2D);
    bind(bindings.factor01, 4, GL_TEXTURE_2D);
    bind(bindings.alpha, 5, GL_TEXTURE_2D);
    bind(bindings.edge_factor00, 6, GL_TEXTURE_2D);
    bind(bindings.edge_factor01, 7, GL_TEXTURE_2D);
    bind(bindings.edge_alpha, 8, GL_TEXTURE_2D);

    let uniform = |name: &str| api.get_uniform_location(program, name);
    if let (true, Some(master), Some(slave)) = (
        bindings.external,
        bindings.master_image,
        bindings.slave_image,
    ) {
        // 裁剪原点与存储尺寸：EGL 图像覆盖整块存储，导入时没把 crop 告诉驱动。
        bind_external_sampling(&api, program, MASTER_SAMPLER_NAME, master)?;
        bind_external_sampling(&api, program, SLAVE_SAMPLER_NAME, slave)?;
        api.use_program(program);
    }
    api.uniform_1i(uniform("slave_texture"), 0);
    api.uniform_1i(uniform("master_texture"), 1);
    api.uniform_1i(uniform("seam_texture"), 2);
    api.uniform_1i(uniform("factor00_texture"), 3);
    api.uniform_1i(uniform("factor01_texture"), 4);
    api.uniform_1i(uniform("alpha_texture"), 5);
    api.uniform_1i(uniform("edge_factor00_texture"), 6);
    api.uniform_1i(uniform("edge_factor01_texture"), 7);
    api.uniform_1i(uniform("edge_alpha_texture"), 8);
    api.uniform_1f(uniform("stitch_width"), options.stitch_width);
    api.uniform_1f(uniform("texture_scale"), options.texture_scale);
    // ext_alpha_ratio 与 Metal 的 CpstCylinderParams 完全同义：alpha 高度相对**两眼原图**
    // 高度的比例，不是 seam 高度。
    api.uniform_1f(
        uniform("ext_alpha_ratio"),
        scalars.ext_alpha_height as f32 / options.source_height,
    );
    api.uniform_1f(
        uniform("edge_ext_alpha_ratio"),
        scalars.edge_ext_alpha_height as f32 / options.source_height,
    );
    api.uniform_1i(uniform("factor_width"), scalars.factor_width as GlInt);
    api.uniform_1i(uniform("alpha_width"), scalars.alpha_width as GlInt);
    api.uniform_1i(
        uniform("edge_factor_width"),
        scalars.edge_factor_width as GlInt,
    );
    api.uniform_1i(
        uniform("edge_alpha_width"),
        scalars.edge_alpha_width as GlInt,
    );

    // SAFETY: 调用方的 mesh_slot 已经把带元素缓冲与顶点缓冲（含 model UV）的 VAO 绑成
    // 当前，索引已校验落在顶点范围内，index_count 就是它上传的数量。
    unsafe {
        api.draw_elements(
            GL_TRIANGLE_STRIP,
            mesh_slot.index_count(),
            GL_UNSIGNED_INT,
            0,
        );
    };
    check_gl_error(&api, "Cylinder 绘制")?;
    api.memory_barrier(GL_FRAMEBUFFER_BARRIER_BIT | GL_TEXTURE_FETCH_BARRIER_BIT);
    Ok(())
}

/// 光栅化到缓存里的 `RGBA16Float` 纹理，返回它。调用方负责读回。
///
/// `seam_width` 必须等于 `compensation.factor_width`：着色器把因子的列索引直接当作 seam
/// 的列索引用。错位只会表现为接缝处颜色整体偏移，不报错。
///
/// # Errors
///
/// 参数非法、上下文未就绪、上传或渲染失败时返回对应错误。
#[expect(
    clippy::too_many_arguments,
    reason = "与 C++ 的 encodeCylinder 逐项对应"
)]
pub fn encode_cylinder(
    context: &mut GlesContext,
    cache: &mut GlesResourceCache,
    mesh_slot: &mut GlesMeshSlot,
    mesh: &WarpMeshView<'_>,
    compensation: &ColumnCompensationView<'_>,
    options: &CylinderOptions,
    output_width: usize,
    output_height: usize,
    master_texture: GlUint,
    slave_texture: GlUint,
    seam_texture: GlUint,
    seam_width: usize,
    slot_prefix: &str,
) -> Result<GlUint> {
    if master_texture == 0 || slave_texture == 0 || seam_texture == 0 {
        return Err(invalid("Cylinder 缺少两眼或 seam 纹理"));
    }
    if output_width == 0 || output_height == 0 {
        return Err(invalid("Cylinder 的输出尺寸为空"));
    }
    options.validate()?;
    compensation.validate()?;
    if seam_width != compensation.factor_width {
        return Err(invalid("Cylinder 的 CPST 因子宽度必须等于 seam 宽度")
            .with("factorWidth", compensation.factor_width)
            .with("seamWidth", seam_width));
    }
    context.make_current()?;
    // 先把着色器编出来：在七次上传之前就发现编译失败——不然那七次全是白付。
    context.render_program(PROGRAM_NAME, CYLINDER_VERTEX, CPST_CYLINDER_FRAGMENT)?;

    let api = context.loaded_api()?;
    let alpha_width = compensation.alpha_width();
    let edge_alpha_width = compensation.edge_alpha_width();
    let edge_factor_width = compensation.edge_factor_width();
    let has_alpha = compensation.has_alpha();
    let has_edge = compensation.has_edge();
    let slot = |name: &str| format!("{slot_prefix}.{name}");

    let factor00 = upload_factor_row(
        &api,
        cache,
        &slot("factor00"),
        compensation.factor_width,
        &[
            compensation.master.luma,
            compensation.master.chroma_red,
            compensation.master.chroma_blue,
        ],
    )?;
    let factor01 = upload_factor_row(
        &api,
        cache,
        &slot("factor01"),
        compensation.factor_width,
        &[
            compensation.slave.luma,
            compensation.slave.chroma_red,
            compensation.slave.chroma_blue,
        ],
    )?;
    // 不参与时传空行：纹理照建，内容全零。着色器的绑定编号必须对齐。
    let alpha_rows: &[&[f32]] = if has_alpha {
        &[compensation.alphas.master, compensation.alphas.slave]
    } else {
        &[]
    };
    let alpha = upload_factor_row(&api, cache, &slot("alpha"), alpha_width, alpha_rows)?;
    let edge_master: &[&[f32]] = if has_edge {
        &[
            compensation.edge_master.luma,
            compensation.edge_master.chroma_red,
            compensation.edge_master.chroma_blue,
        ]
    } else {
        &[]
    };
    let edge_factor00 = upload_factor_row(
        &api,
        cache,
        &slot("edge_factor00"),
        edge_factor_width,
        edge_master,
    )?;
    let edge_slave: &[&[f32]] = if has_edge {
        &[
            compensation.edge_slave.luma,
            compensation.edge_slave.chroma_red,
            compensation.edge_slave.chroma_blue,
        ]
    } else {
        &[]
    };
    let edge_factor01 = upload_factor_row(
        &api,
        cache,
        &slot("edge_factor01"),
        edge_factor_width,
        edge_slave,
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
        &api,
        cache,
        &slot("edge_alpha"),
        edge_alpha_width,
        edge_alpha_rows,
    )?;

    let target = cache.texture(
        &slot("output"),
        &TextureDescriptor {
            internal_format: GL_RGBA16F,
            width: output_width,
            height: output_height,
            linear_filter: false,
        },
    )?;

    // 柱面路径要 model UV——顶点着色器取 attribute 3。
    mesh_slot.upload(mesh, true)?;

    let framebuffer = cache.framebuffer(&slot("render"))?;

    let bindings = CylinderBindings {
        slave_texture,
        master_texture,
        seam_texture,
        factor00,
        factor01,
        alpha,
        edge_factor00,
        edge_factor01,
        edge_alpha,
        target: target.object,
        framebuffer,
        ..CylinderBindings::default()
    };
    let scalars = CylinderCompensationScalars {
        ext_alpha_height: compensation.ext_alpha_height,
        edge_ext_alpha_height: compensation.edge_ext_alpha_height,
        factor_width: compensation.factor_width,
        alpha_width,
        edge_factor_width,
        edge_alpha_width,
    };
    // 两条路走**同一段**编码逻辑。各写一份的那天两份会各自漂移，而漂移处恰好是"哪张表绑
    // 在哪个单元"——那种错位不报错。
    encode_cylinder_into(
        context,
        mesh_slot,
        &bindings,
        options,
        &scalars,
        output_width,
        output_height,
    )?;
    Ok(target.object)
}

/// 便利入口：上传两眼与 seam、光栅化、读回。seam 是物理 BGRA8，每行 `seam_row_stride`
/// 字节。
///
/// # Errors
///
/// 上传、渲染或读回失败时返回对应错误。
#[expect(clippy::too_many_arguments, reason = "与 C++ 的 cylinder 逐项对应")]
pub fn cylinder(
    context: &mut GlesContext,
    cache: &mut GlesResourceCache,
    mesh_slot: &mut GlesMeshSlot,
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
    context.make_current()?;
    let api = context.loaded_api()?;
    let master_texture = upload_rgba16_float(&api, cache, "cylinder.master", master)?;
    let slave_texture = upload_rgba16_float(&api, cache, "cylinder.slave", slave)?;
    let seam_texture = upload_bgra8(
        &api,
        cache,
        "cylinder.seam",
        seam,
        seam_width,
        seam_height,
        seam_row_stride,
    )?;

    let target = encode_cylinder(
        context,
        cache,
        mesh_slot,
        mesh,
        compensation,
        options,
        output_width,
        output_height,
        master_texture,
        slave_texture,
        seam_texture,
        seam_width,
        "cylinder",
    )?;

    let framebuffer = cache.framebuffer("cylinder.readback")?;
    // 光栅化现在就写成自上而下，读回**不再翻**。
    read_back_rgba16_float(
        &api,
        framebuffer,
        target,
        output_width,
        output_height,
        false,
    )
}
