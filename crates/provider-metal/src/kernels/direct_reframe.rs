// SPDX-License-Identifier: LicenseRef-Proprietary

//! `DirectReframe` 与直采 P010 `PanoRect` 的 Metal Compute 封装。
//!
//! 将「Cylinder + `GlobalRotation` + Reframe + `P010Encode`」合并为单次 Compute Dispatch，
//! 并且直接读取 `VideoToolbox` 零拷贝导出的 P010 双平面（`R16Unorm` + `RG16Unorm`），
//! 彻底消除双 4K `RGBA16Float` 与 8K 等距柱状图中间纹理的显存带宽消耗。

use pano_contracts::{Bt709LimitedParameters, bt709_limited_parameters};
use pano_core::{ErrorCode, Status};

use super::command_or_new;
use crate::compute_pass::{ComputeDispatch, encode_compute};
use crate::context::MetalContext;
use crate::objc_runtime::{AutoreleasePool, MetalObject, platform_error, unavailable};
use crate::render_pass::commit_and_wait;

const DIRECT_REFRAME_SHADER: &str = concat!(
    include_str!("../../shaders/phase3_transition.metal"),
    "\n",
    include_str!("../../shaders/direct_reframe.metal")
);

/// `DirectReframe` + Direct-P010 `PanoRect` 着色器源码。
#[must_use]
pub fn direct_reframe_shader_source() -> &'static str {
    DIRECT_REFRAME_SHADER
}

/// 输出 P010 的 `DirectReframe` kernel 名。
pub const DIRECT_REFRAME_P010: &str = "psk_direct_reframe_p010";
/// 输出 `RGBA16Float` 的 `DirectReframe` kernel 名。
pub const DIRECT_REFRAME_RGBA16F: &str = "psk_direct_reframe_rgba16f";
/// 直接采样 P010 的 `PanoRect` kernel 名。
pub const PANO_RECT_P010: &str = "psk_pano_rect_p010";

/// 着色器 `dims_proj.w` 的标志位。
pub mod flags {
    /// 本帧存在有效 `seam` 纹理。
    pub const HAS_SEAM: u32 = 1 << 0;
    /// 输入双眼为原生 P010 双平面（否则为 `RGBA16Float`）。
    pub const P010_EYES: u32 = 1 << 1;
    /// 副目输入有效。
    pub const HAS_SLAVE: u32 = 1 << 2;
    /// 主目输入有效。
    pub const HAS_MASTER: u32 = 1 << 3;
    /// 使用 Phase 3 的 RGB 加性校色。
    pub const PHASE3_COLOR: u32 = 1 << 4;
}

/// 传给 Metal `psk_direct_reframe_*` 的标量常量布局（与 MSL `PskDrUniforms` 逐字节对齐）。
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct DirectReframeUniforms {
    /// `M_reframe` 第 0 行，`.w = scale_y * aspect`。
    pub m_row0: [f32; 4],
    /// `M_reframe` 第 1 行，`.w = scale_y`（`sin(fov_y/2) / (cos(fov_y/2) + eyez)`）。
    pub m_row1: [f32; 4],
    /// `M_reframe` 第 2 行，`.w = aspect`。
    pub m_row2: [f32; 4],
    /// `[out_width, out_height, projection, flags]`。
    pub dims_proj: [u32; 4],
    /// `[mesh_width, mesh_height, 0, 0]`。
    pub mesh_dims: [u32; 4],
    /// `[stitch_width, texture_scale, ext_alpha_ratio, edge_ext_alpha_ratio]`。
    pub stitch_params: [f32; 4],
    /// `[cpst_weight, half_fov_rad, stereo_scale, eyez]`。
    pub blend_params: [f32; 4],
    /// 输入鱼眼解码 YCbCr 矩阵与量化参数（支持 8-bit NV12 / 10-bit P010、BT.709 / BT.2020 / BT.601、Limited / Full）。
    pub bt709: Bt709LimitedParameters,
    /// 输出半平面编码 YCbCr 矩阵与量化参数。
    pub encode_ycbcr: Bt709LimitedParameters,
}

const _: () = assert!(
    size_of::<DirectReframeUniforms>() == 7 * 16 + 2 * size_of::<Bt709LimitedParameters>()
);

/// 传给 Metal `psk_pano_rect_p010` 的标量常量布局（与 MSL `PskDrPanoRectUniforms` 逐字节对齐）。
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct PanoRectP010Uniforms {
    /// `[seam_width, seam_height, panorama_height, first_row]`。
    pub output_dims: [u32; 4],
    /// `[mesh_width, mesh_height, col_begin, col_end]`。
    pub mesh_roi: [u32; 4],
    /// `[effect_control.x, effect_control.y, 0, 0]`。
    pub effect_control: [i32; 4],
    /// BT.709 limited 矩阵与量化参数。
    pub bt709: Bt709LimitedParameters,
}

const _: () =
    assert!(size_of::<PanoRectP010Uniforms>() == 3 * 16 + size_of::<Bt709LimitedParameters>());

/// `DirectReframe` 一次派发的原生 Metal 资源绑定。
///
/// 未使用的槽位（例如单目帧的 `seam`、无补偿时的 CPST LUT）由调用方填 1×1 有效占位纹理，
/// 确保 Metal 验证层和着色器绑定表始终合法。
#[derive(Clone, Copy, Debug)]
pub struct DirectReframeResources {
    /// 副目平面 0（P010 的 Y 或 `RGBA16Float`）。
    pub slave_plane0: MetalObject,
    /// 副目平面 1（P010 的 `CbCr` 或占位纹理）。
    pub slave_plane1: MetalObject,
    /// 主目平面 0（P010 的 Y 或 `RGBA16Float`）。
    pub master_plane0: MetalObject,
    /// 主目平面 1（P010 的 `CbCr` 或占位纹理）。
    pub master_plane1: MetalObject,
    /// 拼好的接缝带（或占位纹理）。
    pub seam_texture: MetalObject,
    /// CPST `factor00`（或占位纹理）。
    pub factor00: MetalObject,
    /// CPST `factor01`（或占位纹理）。
    pub factor01: MetalObject,
    /// CPST `alpha`（或占位纹理）。
    pub alpha: MetalObject,
    /// CPST `edge_factor00`（或占位纹理）。
    pub edge_factor00: MetalObject,
    /// CPST `edge_factor01`（或占位纹理）。
    pub edge_factor01: MetalObject,
    /// CPST `edge_alpha`（或占位纹理）。
    pub edge_alpha: MetalObject,
    /// 输出平面 0（P010 的 `R16Unorm` Y 或 `RGBA16Float`）。
    pub output_plane0: MetalObject,
    /// 输出平面 1（P010 的 `RG16Unorm` `CbCr`；`RGBA16Float` 输出时为空）。
    pub output_plane1: MetalObject,
    /// 主目 rolling 网格 `float2` 缓冲（`mesh_width × mesh_height`）。
    pub master_mesh: MetalObject,
    /// 副目 rolling 网格 `float2` 缓冲（`mesh_width × mesh_height`）。
    pub slave_mesh: MetalObject,
}

impl DirectReframeResources {
    fn validate(&self, p010_output: bool) -> Status {
        if cfg!(not(target_vendor = "apple")) {
            return Err(unavailable());
        }
        let required = [
            self.slave_plane0,
            self.slave_plane1,
            self.master_plane0,
            self.master_plane1,
            self.seam_texture,
            self.factor00,
            self.factor01,
            self.alpha,
            self.edge_factor00,
            self.edge_factor01,
            self.edge_alpha,
            self.output_plane0,
            self.master_mesh,
            self.slave_mesh,
        ];
        if required.iter().any(|h| h.is_null()) || (p010_output && self.output_plane1.is_null()) {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "DirectReframe 的 Metal 资源绑定不完整",
            ));
        }
        Ok(())
    }
}

/// Direct-P010 `PanoRect` 一次派发的原生 Metal 资源绑定。
#[derive(Clone, Copy, Debug)]
pub struct PanoRectP010Resources {
    /// 主目 P010 Y 平面。
    pub master_y: MetalObject,
    /// 主目 P010 `CbCr` 平面。
    pub master_cbcr: MetalObject,
    /// 副目 P010 Y 平面。
    pub slave_y: MetalObject,
    /// 副目 P010 `CbCr` 平面。
    pub slave_cbcr: MetalObject,
    /// 主目遮罩纹理。
    pub master_mask: MetalObject,
    /// 副目遮罩纹理。
    pub slave_mask: MetalObject,
    /// 输出下带（master / camera 0）`BGRA8Unorm`。
    pub out_lower: MetalObject,
    /// 输出上带（slave / camera 1）`BGRA8Unorm`。
    pub out_upper: MetalObject,
    /// 主目 rolling 网格 `float2` 缓冲。
    pub master_mesh: MetalObject,
    /// 副目 rolling 网格 `float2` 缓冲。
    pub slave_mesh: MetalObject,
}

impl PanoRectP010Resources {
    fn validate(&self) -> Status {
        if cfg!(not(target_vendor = "apple")) {
            return Err(unavailable());
        }
        let required = [
            self.master_y,
            self.master_cbcr,
            self.slave_y,
            self.slave_cbcr,
            self.master_mask,
            self.slave_mask,
            self.out_lower,
            self.out_upper,
            self.master_mesh,
            self.slave_mesh,
        ];
        if required.iter().any(|h| h.is_null()) {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "PanoRect P010 的 Metal 资源绑定不完整",
            ));
        }
        Ok(())
    }
}

/// 预热 `DirectReframe` 与直采 P010 `PanoRect` 的计算管线。幂等。
///
/// # Errors
///
/// 上下文未就绪或着色器管线创建失败时返回错误。
pub fn prepare_direct_reframe(context: &MetalContext) -> Status {
    context.compute_pipeline(DIRECT_REFRAME_P010)?;
    context.compute_pipeline(DIRECT_REFRAME_RGBA16F)?;
    context.compute_pipeline(PANO_RECT_P010)?;
    Ok(())
}

/// 编码 `DirectReframe`（P010 输出）到给定命令缓冲；`command_buffer` 为空时立即提交并等待。
///
/// # Errors
///
/// 资源绑定、尺寸或 Metal 执行失败时返回错误。
///
/// # Safety
///
/// `resources` 中所有句柄均为与着色器绑定类型匹配的存活 Metal 对象；`command_buffer` 为 nil
/// 或尚未提交的存活命令缓冲；延迟提交时调用方负责保活全部资源至命令完成。
pub unsafe fn encode_direct_reframe_p010_into(
    context: &MetalContext,
    resources: &DirectReframeResources,
    uniforms: &DirectReframeUniforms,
    command_buffer: MetalObject,
) -> Status {
    resources.validate(true)?;
    let width = uniforms.dims_proj[0] as usize;
    let height = uniforms.dims_proj[1] as usize;
    if width == 0 || height == 0 || width % 2 != 0 || height % 2 != 0 {
        return Err(platform_error(
            ErrorCode::InvalidArgument,
            "DirectReframe P010 输出尺寸必须为非零偶数",
        ));
    }
    if uniforms.mesh_dims[0] < 2 || uniforms.mesh_dims[1] < 2 {
        return Err(platform_error(
            ErrorCode::InvalidArgument,
            "DirectReframe 网格尺寸至少为 2×2",
        ));
    }
    let pipeline = context.compute_pipeline(DIRECT_REFRAME_P010)?;
    let _pool = AutoreleasePool::new();
    let command = command_or_new(
        context,
        command_buffer,
        ErrorCode::IoError,
        "无法创建 DirectReframe P010 的 command buffer",
    )?;
    let textures = [
        resources.slave_plane0,
        resources.slave_plane1,
        resources.master_plane0,
        resources.master_plane1,
        resources.seam_texture,
        resources.factor00,
        resources.factor01,
        resources.alpha,
        resources.edge_factor00,
        resources.edge_factor01,
        resources.edge_alpha,
        resources.output_plane0,
        resources.output_plane1,
    ];
    let buffers = [resources.master_mesh, resources.slave_mesh];
    let dispatch = ComputeDispatch {
        pipeline,
        textures: &textures,
        constants: core::ptr::from_ref(uniforms).cast(),
        constants_size: size_of::<DirectReframeUniforms>(),
        width: width / 2,
        height: height / 2,
        buffers: &buffers,
    };
    // SAFETY: 命令缓冲、管线、纹理、网格缓冲及常量均由调用方保证有效且匹配着色器签名。
    unsafe { encode_compute(command, &dispatch) }?;
    if command_buffer.is_null() {
        // SAFETY: `command` 是本函数取得、尚未提交的命令缓冲。
        unsafe { commit_and_wait(command, "Metal DirectReframe P010") }
    } else {
        Ok(())
    }
}

/// 编码 `DirectReframe`（`RGBA16Float` 输出）到给定命令缓冲；`command_buffer` 为空时提交并等待。
///
/// # Errors
///
/// 资源绑定、尺寸或 Metal 执行失败时返回错误。
///
/// # Safety
///
/// 同 [`encode_direct_reframe_p010_into`]。
pub unsafe fn encode_direct_reframe_rgba16f_into(
    context: &MetalContext,
    resources: &DirectReframeResources,
    uniforms: &DirectReframeUniforms,
    command_buffer: MetalObject,
) -> Status {
    resources.validate(false)?;
    let width = uniforms.dims_proj[0] as usize;
    let height = uniforms.dims_proj[1] as usize;
    if width == 0 || height == 0 {
        return Err(platform_error(
            ErrorCode::InvalidArgument,
            "DirectReframe RGBA16F 输出尺寸不能为零",
        ));
    }
    if uniforms.mesh_dims[0] < 2 || uniforms.mesh_dims[1] < 2 {
        return Err(platform_error(
            ErrorCode::InvalidArgument,
            "DirectReframe 网格尺寸至少为 2×2",
        ));
    }
    let pipeline = context.compute_pipeline(DIRECT_REFRAME_RGBA16F)?;
    let _pool = AutoreleasePool::new();
    let command = command_or_new(
        context,
        command_buffer,
        ErrorCode::IoError,
        "无法创建 DirectReframe RGBA16F 的 command buffer",
    )?;
    let textures = [
        resources.slave_plane0,
        resources.slave_plane1,
        resources.master_plane0,
        resources.master_plane1,
        resources.seam_texture,
        resources.factor00,
        resources.factor01,
        resources.alpha,
        resources.edge_factor00,
        resources.edge_factor01,
        resources.edge_alpha,
        resources.output_plane0,
    ];
    let buffers = [resources.master_mesh, resources.slave_mesh];
    let dispatch = ComputeDispatch {
        pipeline,
        textures: &textures,
        constants: core::ptr::from_ref(uniforms).cast(),
        constants_size: size_of::<DirectReframeUniforms>(),
        width,
        height,
        buffers: &buffers,
    };
    // SAFETY: 同上。
    unsafe { encode_compute(command, &dispatch) }?;
    if command_buffer.is_null() {
        // SAFETY: `command` 是本函数取得、尚未提交的命令缓冲。
        unsafe { commit_and_wait(command, "Metal DirectReframe RGBA16F") }
    } else {
        Ok(())
    }
}

/// 编码直采 P010 的 `PanoRect` Compute Kernel 到给定命令缓冲；`command_buffer` 为空时提交并等待。
///
/// # Errors
///
/// 资源绑定、尺寸或 Metal 执行失败时返回错误。
///
/// # Safety
///
/// `resources` 中所有句柄均有效且类型匹配；`command_buffer` 为 nil 或尚未提交的命令缓冲。
pub unsafe fn encode_pano_rect_p010_into(
    context: &MetalContext,
    resources: &PanoRectP010Resources,
    uniforms: &PanoRectP010Uniforms,
    command_buffer: MetalObject,
) -> Status {
    resources.validate()?;
    let seam_w = uniforms.output_dims[0] as usize;
    let seam_h = uniforms.output_dims[1] as usize;
    let col_begin = uniforms.mesh_roi[2] as usize;
    let col_end = uniforms.mesh_roi[3] as usize;
    if seam_w == 0 || seam_h == 0 || col_begin >= col_end || col_end > seam_w {
        return Err(platform_error(
            ErrorCode::InvalidArgument,
            "PanoRect P010 输出尺寸或列区间非法",
        ));
    }
    if uniforms.mesh_roi[0] < 2 || uniforms.mesh_roi[1] < 2 {
        return Err(platform_error(
            ErrorCode::InvalidArgument,
            "PanoRect P010 网格尺寸至少为 2×2",
        ));
    }
    let pipeline = context.compute_pipeline(PANO_RECT_P010)?;
    let _pool = AutoreleasePool::new();
    let command = command_or_new(
        context,
        command_buffer,
        ErrorCode::IoError,
        "无法创建 PanoRect P010 的 command buffer",
    )?;
    let textures = [
        resources.master_y,
        resources.master_cbcr,
        resources.slave_y,
        resources.slave_cbcr,
        resources.master_mask,
        resources.slave_mask,
        resources.out_lower,
        resources.out_upper,
    ];
    let buffers = [resources.master_mesh, resources.slave_mesh];
    let dispatch = ComputeDispatch {
        pipeline,
        textures: &textures,
        constants: core::ptr::from_ref(uniforms).cast(),
        constants_size: size_of::<PanoRectP010Uniforms>(),
        width: col_end - col_begin,
        height: seam_h,
        buffers: &buffers,
    };
    // SAFETY: 同上。
    unsafe { encode_compute(command, &dispatch) }?;
    if command_buffer.is_null() {
        // SAFETY: `command` 是本函数取得、尚未提交的命令缓冲。
        unsafe { commit_and_wait(command, "Metal PanoRect P010") }
    } else {
        Ok(())
    }
}

/// 构造默认带有标准 BT.709 limited 系数的 `PanoRectP010Uniforms`。
#[expect(
    clippy::too_many_arguments,
    reason = "直接对应 PanoRectP010Uniforms 的 8 个标量维度参数"
)]
#[must_use]
pub fn make_pano_rect_p010_uniforms(
    seam_width: u32,
    seam_height: u32,
    panorama_height: u32,
    first_row: u32,
    mesh_width: u32,
    mesh_height: u32,
    col_begin: u32,
    col_end: u32,
) -> PanoRectP010Uniforms {
    make_pano_rect_p010_uniforms_with_parameters(
        seam_width,
        seam_height,
        panorama_height,
        first_row,
        mesh_width,
        mesh_height,
        col_begin,
        col_end,
        *bt709_limited_parameters(),
    )
}

/// 按给定 YCbCr 参数块构造 `PanoRectP010Uniforms`（支持 8-bit NV12 / 10-bit P010 及全色彩域）。
#[expect(
    clippy::too_many_arguments,
    reason = "直接对应 PanoRectP010Uniforms 的 8 个标量维度参数与色彩参数块"
)]
#[must_use]
pub fn make_pano_rect_p010_uniforms_with_parameters(
    seam_width: u32,
    seam_height: u32,
    panorama_height: u32,
    first_row: u32,
    mesh_width: u32,
    mesh_height: u32,
    col_begin: u32,
    col_end: u32,
    ycbcr: Bt709LimitedParameters,
) -> PanoRectP010Uniforms {
    PanoRectP010Uniforms {
        output_dims: [seam_width, seam_height, panorama_height, first_row],
        mesh_roi: [mesh_width, mesh_height, col_begin, col_end],
        effect_control: [seam_width as i32, 0, 0, 0],
        bt709: ycbcr,
    }
}

#[cfg(all(test, target_vendor = "apple"))]
mod tests {
    use super::*;
    use crate::kernels::cylinder::cylinder_shader_source;
    use crate::kernels::get_bytes;
    use crate::kernels::p010_convert::p010_shader_source;
    use crate::kernels::pano_rect::pano_rect_shader_source;
    use crate::objc_runtime::{
        PIXEL_FORMAT_BGRA8_UNORM, PIXEL_FORMAT_RGBA8_UNORM, PIXEL_FORMAT_RGBA16_FLOAT,
    };
    use crate::resource_cache::{
        MetalResourceCache, STORAGE_MODE_SHARED, TEXTURE_USAGE_SHADER_READ,
        TEXTURE_USAGE_SHADER_WRITE, TextureDescriptor,
    };

    const PIXEL_FORMAT_R16_UNORM: usize = 20;
    const PIXEL_FORMAT_RG16_UNORM: usize = 60;

    fn make_combined_context() -> MetalContext {
        let mut combined = String::new();
        combined.push_str(pano_rect_shader_source());
        combined.push('\n');
        combined.push_str(cylinder_shader_source());
        combined.push('\n');
        combined.push_str(p010_shader_source());
        combined.push('\n');
        combined.push_str(direct_reframe_shader_source());
        let ctx = MetalContext::new();
        let init = ctx.initialize(&combined, false);
        assert!(init.is_ok(), "Metal 着色器库编译失败: {init:?}");
        ctx
    }

    #[test]
    fn metal_library_compiles_and_dispatches_direct_reframe_and_pano_rect_p010() {
        let context = make_combined_context();
        let mut cache = MetalResourceCache::new(&context);

        let eye_w = 16_usize;
        let eye_h = 16_usize;
        let make_p010_planes =
            |cache: &mut MetalResourceCache, prefix: &str, y10: u16, cb10: u16, cr10: u16| {
                let y_words = vec![y10 << 6; eye_w * eye_h];
                let mut cbcr_words = Vec::with_capacity((eye_w / 2) * (eye_h / 2) * 2);
                for _ in 0..((eye_w / 2) * (eye_h / 2)) {
                    cbcr_words.push(cb10 << 6);
                    cbcr_words.push(cr10 << 6);
                }
                // SAFETY: y_words 与 cbcr_words 长度与像素格式及步长严格匹配。
                let y_tex = unsafe {
                    cache
                        .upload_texture(
                            &format!("{prefix}.y"),
                            eye_w,
                            eye_h,
                            PIXEL_FORMAT_R16_UNORM,
                            y_words.as_ptr().cast(),
                            eye_w * 2,
                        )
                        .ok()
                };
                // SAFETY: 同上。
                let uv_tex = unsafe {
                    cache
                        .upload_texture(
                            &format!("{prefix}.uv"),
                            eye_w / 2,
                            eye_h / 2,
                            PIXEL_FORMAT_RG16_UNORM,
                            cbcr_words.as_ptr().cast(),
                            eye_w * 2,
                        )
                        .ok()
                };
                (y_tex, uv_tex)
            };

        let (Some(master_y), Some(master_cbcr)) = make_p010_planes(&mut cache, "m", 600, 256, 256)
        else {
            return;
        };
        let (Some(slave_y), Some(slave_cbcr)) = make_p010_planes(&mut cache, "s", 400, 384, 768)
        else {
            return;
        };

        let mesh_w = 8_u32;
        let mesh_h = 8_u32;
        let mut mesh_bytes = Vec::with_capacity((mesh_w * mesh_h) as usize * 8);
        for _ in 0..(mesh_w * mesh_h) {
            mesh_bytes.extend_from_slice(&0.5_f32.to_ne_bytes());
            mesh_bytes.extend_from_slice(&0.5_f32.to_ne_bytes());
        }
        let Ok(()) = cache.upload_buffer("m.mesh", &mesh_bytes) else {
            return;
        };
        let Ok(()) = cache.upload_buffer("s.mesh", &mesh_bytes) else {
            return;
        };
        let Ok(master_mesh) = cache.buffer("m.mesh", mesh_bytes.len()) else {
            return;
        };
        let Ok(slave_mesh) = cache.buffer("s.mesh", mesh_bytes.len()) else {
            return;
        };

        let Ok(dummy) = cache.texture(
            "dummy",
            &TextureDescriptor {
                width: 1,
                height: 1,
                pixel_format: PIXEL_FORMAT_RGBA8_UNORM,
                usage: TEXTURE_USAGE_SHADER_READ,
                storage_mode: STORAGE_MODE_SHARED,
            },
        ) else {
            return;
        };

        let out_w = 32_u32;
        let out_h = 16_u32;
        let Ok(out_y) = cache.texture(
            "dr.y",
            &TextureDescriptor {
                width: out_w as usize,
                height: out_h as usize,
                pixel_format: PIXEL_FORMAT_R16_UNORM,
                usage: TEXTURE_USAGE_SHADER_READ | TEXTURE_USAGE_SHADER_WRITE,
                storage_mode: STORAGE_MODE_SHARED,
            },
        ) else {
            return;
        };
        let Ok(out_uv) = cache.texture(
            "dr.uv",
            &TextureDescriptor {
                width: (out_w / 2) as usize,
                height: (out_h / 2) as usize,
                pixel_format: PIXEL_FORMAT_RG16_UNORM,
                usage: TEXTURE_USAGE_SHADER_READ | TEXTURE_USAGE_SHADER_WRITE,
                storage_mode: STORAGE_MODE_SHARED,
            },
        ) else {
            return;
        };

        let resources = DirectReframeResources {
            slave_plane0: dummy,
            slave_plane1: dummy,
            master_plane0: master_y,
            master_plane1: master_cbcr,
            seam_texture: dummy,
            factor00: dummy,
            factor01: dummy,
            alpha: dummy,
            edge_factor00: dummy,
            edge_factor01: dummy,
            edge_alpha: dummy,
            output_plane0: out_y,
            output_plane1: out_uv,
            master_mesh: master_mesh.buffer,
            slave_mesh: slave_mesh.buffer,
        };
        let half_fov = 60.0_f32.to_radians() * 0.5;
        let tan_y = half_fov.tan();
        let aspect = out_w as f32 / out_h as f32;
        let uniforms = DirectReframeUniforms {
            m_row0: [1.0, 0.0, 0.0, tan_y * aspect],
            m_row1: [0.0, 1.0, 0.0, tan_y],
            m_row2: [0.0, 0.0, -1.0, aspect],
            dims_proj: [out_w, out_h, 0, flags::HAS_MASTER | flags::P010_EYES],
            mesh_dims: [mesh_w, mesh_h, 0, 0],
            stitch_params: [0.2, 1.0, 0.0, 0.0],
            blend_params: [0.0, half_fov, (half_fov * 0.5).tan(), 0.0],
            bt709: *bt709_limited_parameters(),
            encode_ycbcr: *bt709_limited_parameters(),
        };
        // SAFETY: 所有纹理与缓冲有效且在调用内保活。
        let res = unsafe {
            encode_direct_reframe_p010_into(&context, &resources, &uniforms, core::ptr::null_mut())
        };
        assert!(res.is_ok(), "encode_direct_reframe_p010_into 失败: {res:?}");

        let mut y_back = vec![0_u16; (out_w * out_h) as usize];
        // SAFETY: out_y 为 shared R16Unorm out_w×out_h。
        unsafe {
            get_bytes(
                out_y,
                y_back.as_mut_ptr().cast(),
                out_w as usize * 2,
                out_w as usize,
                out_h as usize,
            );
        }
        for word in y_back {
            let code10 = word >> 6;
            assert!(
                code10.abs_diff(600) <= 2,
                "DirectReframeP010 往返 Y 码值偏差过大: got={code10}, expected≈600"
            );
        }

        let Ok(out_rgba) = cache.texture(
            "dr.rgba",
            &TextureDescriptor {
                width: out_w as usize,
                height: out_h as usize,
                pixel_format: PIXEL_FORMAT_RGBA16_FLOAT,
                usage: TEXTURE_USAGE_SHADER_READ | TEXTURE_USAGE_SHADER_WRITE,
                storage_mode: STORAGE_MODE_SHARED,
            },
        ) else {
            return;
        };
        let mut rgba_res = resources;
        rgba_res.output_plane0 = out_rgba;
        rgba_res.output_plane1 = core::ptr::null_mut();
        // SAFETY: 所有纹理与缓冲有效且在调用内保活。
        let res = unsafe {
            encode_direct_reframe_rgba16f_into(
                &context,
                &rgba_res,
                &uniforms,
                core::ptr::null_mut(),
            )
        };
        assert!(
            res.is_ok(),
            "encode_direct_reframe_rgba16f_into 失败: {res:?}"
        );

        let mask_pixels = [255_u8; 4 * 4 * 4];
        // SAFETY: 4x4 RGBA8 掩码字节长度正确。
        let Ok(mask_tex) = (unsafe {
            cache.upload_texture(
                "mask",
                4,
                4,
                PIXEL_FORMAT_RGBA8_UNORM,
                mask_pixels.as_ptr().cast(),
                16,
            )
        }) else {
            return;
        };
        let Ok(out_lower) = cache.texture(
            "pr.lower",
            &TextureDescriptor {
                width: 32,
                height: 8,
                pixel_format: PIXEL_FORMAT_BGRA8_UNORM,
                usage: TEXTURE_USAGE_SHADER_READ | TEXTURE_USAGE_SHADER_WRITE,
                storage_mode: STORAGE_MODE_SHARED,
            },
        ) else {
            return;
        };
        let Ok(out_upper) = cache.texture(
            "pr.upper",
            &TextureDescriptor {
                width: 32,
                height: 8,
                pixel_format: PIXEL_FORMAT_BGRA8_UNORM,
                usage: TEXTURE_USAGE_SHADER_READ | TEXTURE_USAGE_SHADER_WRITE,
                storage_mode: STORAGE_MODE_SHARED,
            },
        ) else {
            return;
        };
        let pr_res = PanoRectP010Resources {
            master_y,
            master_cbcr,
            slave_y,
            slave_cbcr,
            master_mask: mask_tex,
            slave_mask: mask_tex,
            out_lower,
            out_upper,
            master_mesh: master_mesh.buffer,
            slave_mesh: slave_mesh.buffer,
        };
        let pr_uniforms = make_pano_rect_p010_uniforms(32, 8, 16, 4, mesh_w, mesh_h, 0, 32);
        // SAFETY: 所有纹理与缓冲有效且在调用内保活。
        let res = unsafe {
            encode_pano_rect_p010_into(&context, &pr_res, &pr_uniforms, core::ptr::null_mut())
        };
        assert!(res.is_ok(), "encode_pano_rect_p010_into 失败: {res:?}");
    }
}
