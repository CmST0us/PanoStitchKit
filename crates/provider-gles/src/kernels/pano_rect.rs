// SPDX-License-Identifier: LicenseRef-Proprietary

//! `PanoRect`：把两路输入按网格光栅化成上下两张 BGRA8（MRT 双目标）。
//!
//! 这是 GLES 侧第一个**用网格**的 kernel，输入契约落在 `pano_contracts::warp_mesh`：网格
//! 与遮罩由配方产生、由 provider 消费，两边都不认识对方。
//!
//! 输出是 upper/lower 两张纹理：upper 对应 camera 1 / slave，lower 对应 camera 0 /
//! master。**顺序不能颠倒**，下游的融合按这个约定取眼别。
//!
//! 只渲染请求的行，但 viewport 仍用完整的 `output_height`——这样局部第 0 行严格对应全幅
//! 的 `first_row`。顶点着色器已经把 y 翻过来（光栅化直接写成自上而下），所以 viewport 原点
//! 与 Metal 一字不差：`(0, -first_row)`。

use pano_contracts::{Rgba16FloatSpan, WarpMaskPair, WarpMeshView};
use pano_core::{Error, ErrorCode, Result, Status, domain};
use pano_interop_dmabuf::Image;

use crate::context::GlesContext;
use crate::external_sampling::{
    MASTER_SAMPLER_NAME, SLAVE_SAMPLER_NAME, bind_external_sampling, external_sampling_source,
    external_sampling_supported,
};
use crate::gl_api::check_gl_error;
use crate::gl_types::{
    GL_BLEND, GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1, GL_COLOR_BUFFER_BIT, GL_CULL_FACE,
    GL_DEPTH_TEST, GL_FRAMEBUFFER, GL_FRAMEBUFFER_BARRIER_BIT, GL_FRAMEBUFFER_COMPLETE, GL_RGBA8,
    GL_TEXTURE_2D, GL_TEXTURE_EXTERNAL_OES, GL_TEXTURE_FETCH_BARRIER_BIT, GL_TEXTURE0,
    GL_TRIANGLE_STRIP, GL_UNSIGNED_INT, GlEnum, GlInt, GlSizei, GlUint,
};
use crate::mesh_slot::GlesMeshSlot;
use crate::resource_cache::{GlesResourceCache, TextureDescriptor};
use crate::transfer::{read_back_bgra8, upload_rgba16_float};

const PROGRAM_NAME: &str = "pano_rect";
/// 外部纹理版本必须是**另一个** program 名：同名不同源会被缓存拒绝，而那正是它该做的。
const EXTERNAL_PROGRAM_NAME: &str = "pano_rect.external";

/// 两段源码逐字取自旧实现的 kPanoRectVertex / kPanoRectFragment，不重打。
const PANO_RECT_VERTEX: &str = include_str!("../../shaders/pano_rect_vertex.glsl");
const PANO_RECT_FRAGMENT: &str = include_str!("../../shaders/pano_rect_fragment.glsl");

/// 输出几何。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PanoRectGeometry {
    /// 全幅宽。
    pub output_width: usize,
    /// 全幅高。
    pub output_height: usize,
    /// 要渲染的首行，相对全幅。
    pub first_row: usize,
    /// 要渲染的行数。
    pub row_count: usize,
}

impl PanoRectGeometry {
    /// 校验尺寸与行区间。
    ///
    /// # Errors
    ///
    /// 尺寸或行数为零返回 [`ErrorCode::InvalidArgument`]；行区间越界或尺寸超出 viewport 的
    /// int32 范围返回 [`ErrorCode::OutOfBounds`]。
    pub fn validate(&self) -> Status {
        const MAXIMUM: usize = i32::MAX as usize;
        if self.output_width == 0 || self.output_height == 0 {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "PanoRect 的输出尺寸为空",
            ));
        }
        if self.row_count == 0 {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "PanoRect 的行数为零",
            ));
        }
        // first_row + row_count 必须落在全幅内，而且不能溢出。
        if self.first_row > self.output_height
            || self.row_count > self.output_height - self.first_row
        {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::OutOfBounds,
                "PanoRect 的行区间超出输出高度",
            ));
        }
        if self.output_width > MAXIMUM || self.output_height > MAXIMUM {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::OutOfBounds,
                "PanoRect 的输出尺寸超出 viewport 的 int32 范围",
            ));
        }
        Ok(())
    }
}

/// 两张渲染结果。upper = camera 1 / slave，lower = camera 0 / master。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PanoRectTargets {
    /// camera 1 / slave。
    pub upper: GlUint,
    /// camera 0 / master。
    pub lower: GlUint,
}

/// 两眼的输入纹理，以及它们是不是 DMA-BUF 导入的外部纹理。
///
/// 打包成一个结构而不是加两个平行参数，是因为它们**必须一致**：`external` 为真时两个描述
/// 都要给，为假时都不能给。
#[derive(Clone, Copy, Debug, Default)]
pub struct PanoRectInputs<'a> {
    /// master 原图。
    pub master: GlUint,
    /// slave 原图。
    pub slave: GlUint,
    /// 为真时两眼绑到 `GL_TEXTURE_EXTERNAL_OES`，并用改写出来的着色器。
    pub external: bool,
    /// 仅 external：master 的裁剪原点与存储尺寸的来源。
    pub master_image: Option<&'a Image>,
    /// 仅 external：slave 的裁剪原点与存储尺寸的来源。
    pub slave_image: Option<&'a Image>,
}

/// `PanoRect` 一次派发要绑定的全部 GL 对象。
///
/// `ComputeProviding` 那条路径上每一样东西都已经是 GL 对象——让它再走一遍"主机字节 →
/// 上传 → 缓存槽位"就是每帧白跑一次上传。
#[derive(Clone, Copy, Debug, Default)]
pub struct PanoRectBindings<'a> {
    /// master 原图。
    pub master_texture: GlUint,
    /// slave 原图。
    pub slave_texture: GlUint,
    /// master 遮罩。
    pub master_mask: GlUint,
    /// slave 遮罩。
    pub slave_mask: GlUint,
    /// 渲染目标：camera 1 / slave。
    pub upper: GlUint,
    /// 渲染目标：camera 0 / master。
    pub lower: GlUint,
    /// 双 MRT 用的 framebuffer。**由调用方持有并复用**。
    pub framebuffer: GlUint,
    /// 两眼是不是 DMA-BUF 导入的外部纹理。语义同 [`PanoRectInputs`]。
    pub external: bool,
    /// 仅 external：master 的描述。
    pub master_image: Option<&'a Image>,
    /// 仅 external：slave 的描述。
    pub slave_image: Option<&'a Image>,
}

fn external_mismatch(external: bool, master: Option<&Image>, slave: Option<&Image>) -> bool {
    external != master.is_some() || external != slave.is_some()
}

impl PanoRectBindings<'_> {
    /// 逐个点名校验：漏了哪一样，诊断要说得出是哪一样。
    ///
    /// # Errors
    ///
    /// 任何一个对象为零、或 external 与描述不一致时返回 [`ErrorCode::InvalidArgument`]。
    pub fn validate(&self) -> Status {
        let slots = [
            (self.master_texture, "master 原图"),
            (self.slave_texture, "slave 原图"),
            (self.master_mask, "master 遮罩"),
            (self.slave_mask, "slave 遮罩"),
            (self.upper, "upper 渲染目标"),
            (self.lower, "lower 渲染目标"),
            (self.framebuffer, "双 MRT 的 framebuffer"),
        ];
        for (object, what) in slots {
            if object == 0 {
                return Err(Error::new(
                    domain::PLATFORM,
                    ErrorCode::InvalidArgument,
                    format!("PanoRect 缺少{what}"),
                ));
            }
        }
        // 只给一半意味着调用方把两条路径搞混了，而混用的后果是采样到错误的坐标系且不报错。
        if external_mismatch(self.external, self.master_image, self.slave_image) {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "外部输入必须同时给出两眼的 DMA-BUF 描述",
            ));
        }
        Ok(())
    }
}

/// 按 external 取 program：两眼是 DMA-BUF 导入的 YUV / AFBC 时，用改写出来的那份源码与
/// **另一个** program 名。
fn program_for(context: &mut GlesContext, external: bool) -> Result<GlUint> {
    if !external {
        return context.render_program(PROGRAM_NAME, PANO_RECT_VERTEX, PANO_RECT_FRAGMENT);
    }
    let api = context.loaded_api()?;
    if !external_sampling_supported(&api) {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::Unsupported,
            "外部纹理输入需要 GL_OES_EGL_image_external_essl3",
        ));
    }
    let fragment = external_sampling_source(PANO_RECT_FRAGMENT)?;
    context.render_program(EXTERNAL_PROGRAM_NAME, PANO_RECT_VERTEX, &fragment)
}

/// 把已经在设备上的资源直接渲染到指定目标。
///
/// 网格由调用方的 `mesh_slot` 负责（`bind_device_uv` 或 `upload` 都行），本函数只读它的
/// `index_count()`。
///
/// # Errors
///
/// 绑定或几何非法、上下文未就绪、缺少外部采样扩展、渲染目标不完整或 GL 报错时返回对应
/// 错误。
pub fn encode_pano_rect_into(
    context: &mut GlesContext,
    mesh_slot: &GlesMeshSlot,
    bindings: &PanoRectBindings<'_>,
    geometry: &PanoRectGeometry,
) -> Status {
    bindings.validate()?;
    geometry.validate()?;
    context.make_current()?;
    let program = program_for(context, bindings.external)?;

    let api = context.loaded_api()?;
    api.bind_framebuffer(GL_FRAMEBUFFER, bindings.framebuffer);
    api.framebuffer_texture_2d(
        GL_FRAMEBUFFER,
        GL_COLOR_ATTACHMENT0,
        GL_TEXTURE_2D,
        bindings.upper,
        0,
    );
    api.framebuffer_texture_2d(
        GL_FRAMEBUFFER,
        GL_COLOR_ATTACHMENT1,
        GL_TEXTURE_2D,
        bindings.lower,
        0,
    );
    api.draw_buffers(&[GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1]);
    if api.check_framebuffer_status(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::IoError,
            "PanoRect 双 MRT 渲染目标不完整",
        ));
    }

    api.disable(GL_DEPTH_TEST);
    api.disable(GL_BLEND);
    api.disable(GL_CULL_FACE);
    // (0, -first_row) 把全幅第 first_row 行落到 attachment 的第 0 行。
    let viewport_y = -(geometry.first_row as GlInt);
    api.viewport(
        0,
        viewport_y,
        geometry.output_width as GlSizei,
        geometry.output_height as GlSizei,
    );
    // 必须清屏：网格只覆盖两路各自的行区间，区间外的像素不会被片元着色器写到。
    api.clear_color(0.0, 0.0, 0.0, 0.0);
    api.clear(GL_COLOR_BUFFER_BIT);

    api.use_program(program);
    let bind = |texture: GlUint, unit: GlUint, target: GlEnum| {
        api.active_texture(GL_TEXTURE0 + unit);
        api.bind_texture(target, texture);
    };
    // 两眼按输入类型绑到不同的 target；遮罩永远是普通 2D 纹理——改写只动了
    // master_texture / slave_texture 两个采样器。
    let eye_target = if bindings.external {
        GL_TEXTURE_EXTERNAL_OES
    } else {
        GL_TEXTURE_2D
    };
    bind(bindings.master_texture, 0, eye_target);
    bind(bindings.slave_texture, 1, eye_target);
    bind(bindings.master_mask, 2, GL_TEXTURE_2D);
    bind(bindings.slave_mask, 3, GL_TEXTURE_2D);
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
    api.uniform_1i(api.get_uniform_location(program, "master_texture"), 0);
    api.uniform_1i(api.get_uniform_location(program, "slave_texture"), 1);
    api.uniform_1i(api.get_uniform_location(program, "master_mask"), 2);
    api.uniform_1i(api.get_uniform_location(program, "slave_mask"), 3);

    // SAFETY: 调用方的 mesh_slot 已经把带元素缓冲与顶点缓冲的 VAO 绑成当前（`upload` /
    // `bind_device_uv` 的约定），索引已校验落在顶点范围内，index_count 就是它上传的数量。
    unsafe {
        api.draw_elements(
            GL_TRIANGLE_STRIP,
            mesh_slot.index_count(),
            GL_UNSIGNED_INT,
            0,
        );
    };
    check_gl_error(&api, "PanoRect 绘制")?;
    api.memory_barrier(GL_FRAMEBUFFER_BARRIER_BIT | GL_TEXTURE_FETCH_BARRIER_BIT);
    Ok(())
}

/// 光栅化到缓存里的两张 BGRA8 纹理，返回它们。调用方负责读回或继续在 GPU 上用。
/// `slot_prefix` 让同一次渲染里的多路（普通 / DMA-BUF）各用一套槽。
///
/// # Errors
///
/// 输入、几何或遮罩非法、上下文未就绪、上传或渲染失败时返回对应错误。
#[expect(
    clippy::too_many_arguments,
    reason = "与 C++ 的 encodePanoRect 逐项对应"
)]
pub fn encode_pano_rect(
    context: &mut GlesContext,
    cache: &mut GlesResourceCache,
    mesh_slot: &mut GlesMeshSlot,
    mesh: &WarpMeshView<'_>,
    masks: &WarpMaskPair<'_>,
    geometry: &PanoRectGeometry,
    inputs: &PanoRectInputs<'_>,
    slot_prefix: &str,
) -> Result<PanoRectTargets> {
    if inputs.master == 0 || inputs.slave == 0 {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::InvalidArgument,
            "PanoRect 缺少两眼输入纹理",
        ));
    }
    if external_mismatch(inputs.external, inputs.master_image, inputs.slave_image) {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::InvalidArgument,
            "外部输入必须同时给出两眼的 DMA-BUF 描述",
        ));
    }
    geometry.validate()?;
    masks.validate()?;
    context.make_current()?;
    program_for(context, inputs.external)?;

    // **遵守描述里的编码方式**：遮罩的 srgb_encoded 决定 SRGB8_ALPHA8 还是 RGBA8。
    let master_mask = cache.mask_texture(&format!("{slot_prefix}.master_mask"), &masks.master)?;
    let slave_mask = cache.mask_texture(&format!("{slot_prefix}.slave_mask"), &masks.slave)?;

    let target_descriptor = TextureDescriptor {
        internal_format: GL_RGBA8,
        width: geometry.output_width,
        height: geometry.row_count,
        linear_filter: false,
    };
    let upper = cache.texture(&format!("{slot_prefix}.upper"), &target_descriptor)?;
    let lower = cache.texture(&format!("{slot_prefix}.lower"), &target_descriptor)?;

    mesh_slot.upload(mesh, false)?;

    let framebuffer = cache.framebuffer(&format!("{slot_prefix}.render"))?;
    let bindings = PanoRectBindings {
        master_texture: inputs.master,
        slave_texture: inputs.slave,
        master_mask,
        slave_mask,
        upper: upper.object,
        lower: lower.object,
        framebuffer,
        external: inputs.external,
        master_image: inputs.master_image,
        slave_image: inputs.slave_image,
    };
    encode_pano_rect_into(context, mesh_slot, &bindings, geometry)?;
    Ok(PanoRectTargets {
        upper: upper.object,
        lower: lower.object,
    })
}

/// 便利入口：上传两眼 `RGBA16Float`、光栅化、把两张结果读回调用方的缓冲。每张缓冲需要
/// `row_count` 行、每行至少 `output_width*4` 字节。
///
/// # Errors
///
/// 上传、渲染或读回失败时返回对应错误。
#[expect(clippy::too_many_arguments, reason = "与 C++ 的 panoRect 逐项对应")]
pub fn pano_rect(
    context: &mut GlesContext,
    cache: &mut GlesResourceCache,
    mesh_slot: &mut GlesMeshSlot,
    mesh: &WarpMeshView<'_>,
    masks: &WarpMaskPair<'_>,
    geometry: &PanoRectGeometry,
    master: &Rgba16FloatSpan<'_>,
    slave: &Rgba16FloatSpan<'_>,
    upper: &mut [u8],
    lower: &mut [u8],
    row_stride: usize,
) -> Status {
    context.make_current()?;
    let api = context.loaded_api()?;
    let master_texture = upload_rgba16_float(&api, cache, "pano_rect.master", master)?;
    let slave_texture = upload_rgba16_float(&api, cache, "pano_rect.slave", slave)?;

    let targets = encode_pano_rect(
        context,
        cache,
        mesh_slot,
        mesh,
        masks,
        geometry,
        &PanoRectInputs {
            master: master_texture,
            slave: slave_texture,
            ..PanoRectInputs::default()
        },
        "pano_rect",
    )?;

    let framebuffer = cache.framebuffer("pano_rect.readback")?;
    // 光栅化现在就写成自上而下，所以读回**不再翻**。
    read_back_bgra8(
        &api,
        framebuffer,
        targets.upper,
        geometry.output_width,
        geometry.row_count,
        false,
        upper,
        row_stride,
    )?;
    read_back_bgra8(
        &api,
        framebuffer,
        targets.lower,
        geometry.output_width,
        geometry.row_count,
        false,
        lower,
        row_stride,
    )
}
