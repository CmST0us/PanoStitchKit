// SPDX-License-Identifier: LicenseRef-Proprietary

//! DJI Studio 对齐的实时预览硬件拼接引擎（Apple Metal + Core ML ANE）。
//!
//! 将工作台实时预览（`Equirectangular` / `SeamBlend` / `Perspective`）从旧的静态 CPU 线性羽化
//! 升级为与 DJI Studio / `pano-export` 同源的真实拼接链路：
//! 1. **全链路零拷贝直采原生 10-bit P010 / 8-bit NV12**：直接经 `CVMetalTextureCache` 将
//!    VideoToolbox `CVPixelBuffer` 映射为 Metal 双平面纹理（兼容主机 `P010Buffer` 上传），
//!    彻底跳过双 4K `RGBA16Float` 解码落地与 8-bit 降采样，单次硬件双线性直采输出；
//! 2. **逐帧 240×120 卷帘 EIS 消旋 + 温度呼吸网格**：复用 `make_oq101_geometry_sources` /
//!    `make_oq101_frame_attitudes` / `update_eis_pano_rolling_cpu_mesh`（支持任意随机 seek 重置与
//!    顺序播放延续）与精确 `osmo360_global_rotation`；
//! 3. **真实 DJI 出厂鱼眼遮罩 + Direct-P010 Metal `PanoRect`**：加载 `101_mask_fisheye_91_8_{r,l}` /
//!    `102_mask_00/01` 渲染双目对齐输入带；
//! 4. **三档真实接缝对齐与融合**：
//!    - `stitch_mode == 2`（高精度，默认）：`2560×256`（或 `>2560` 视口升至 `3840×384`）
//!      `MetalPrepare` + Core ML ANE `NNBackbone` / `NNFlow` + `MetalPost::warp` +
//!      `MetalCompensation`（7 表 CPST）+ 融合 `MetalPost::blend_produced`；
//!    - `stitch_mode == 3`（智能增强）使用 Phase 3 双层光流与可选接缝颜色模型；
//!    - `stitch_mode == 0`（传统光流）：`1920×192` `PISFlowAB` (`stitch_flow_seams`) + Metal 多频段融合；
//!    - `stitch_mode == 1`（AI 光流）：`1920×192` `PISFlowAi` (`stitch_ai_flow_seams`) + `MetalCompensation` 7 表 CPST；
//! 5. **单 Pass 融合直出**：将 `Cylinder`（完整 7 表延展 alpha CPST，零边缘色阶）+ `GlobalRotation`
//!    + `RGBA8/RGB8` 打包（含 `SeamBlend` 真实重叠带高亮与 `Perspective` GPU 单次重投影）合并为
//!    单次 Metal Compute Dispatch，消除二次双线性重采样模糊并节省 ~288 MiB 显存带宽。

#[cfg(target_vendor = "apple")]
mod apple {
    use core::ffi::c_void;
    use core::ptr;
    use std::sync::{Arc, Mutex};

    use pano_assembly::{
        LensMode, Oq101GeometrySources, load_pano_rect_masks_for_schema_and_mode,
        make_oq101_frame_attitudes, make_oq101_geometry_sources,
    };
    use pano_camera_dji::{PanoramaCalibration, VideoMetadata};
    use pano_contracts::{
        Access, Bt709LimitedParameters, ChannelOrder, ColorMatrix, ColorPrimaries, ColorRange,
        ColorSpec, ColumnCompensationView, GlobalRotation3, ImageDescriptor, Rect,
        ResourceAllocator, ResourceLease, SampleType, TransferFunction, immediate_completion,
        ycbcr_parameters,
    };
    use pano_core::{Error, ErrorCode, Result, domain};
    use pano_provider_apple_coreml::CoreMlComputeUnits;
    use pano_provider_host::photometric::CompensationDevice;
    use pano_provider_host::ImageSpan;
    use pano_provider_metal::kernels::direct_reframe::{
        PanoRectP010Resources, direct_reframe_shader_source, encode_pano_rect_p010_into,
        make_pano_rect_p010_uniforms_with_parameters, prepare_direct_reframe,
    };
    use pano_provider_metal::objc_runtime::{
        PIXEL_FORMAT_BGRA8_UNORM, PIXEL_FORMAT_RG32_FLOAT, PIXEL_FORMAT_RGBA32_FLOAT,
    };
    use pano_provider_metal::resource_cache::as_bytes;
    use pano_provider_metal::{
        AutoreleasePool, ComputeDispatch, MetalAllocator, MetalCommandBatch, MetalContext,
        MetalObject, MetalResourceCache, MetalResourcePool, borrow_shared_buffer, encode_compute,
    };
    use pano_recipe_highprecision::{
        BackboneModel, FlowHistory, FlowModel, MetalPost, MetalPrepare,
    };
    use pano_recipe_studio::ai_compensation::{AiCompensationAnalyzing, AiCompensationSession};
    use pano_recipe_studio::ai_flow::{AiFlowOptions, AiTemporalState};
    use pano_recipe_studio::ai_stitch::{AiFlowStitchOptions, stitch_ai_flow_seams};
    use pano_recipe_studio::compensation_pipeline::ColumnCompensationStorage;
    use pano_recipe_studio::dynamic_seam::DynamicSeamFinder;
    use pano_recipe_studio::eis::build_eis_pano_rolling_rotations;
    use pano_recipe_studio::eis_rotation::compose_eis_and_horizontal_rotation;
    use pano_recipe_studio::eis_runtime::compose_studio_view_matrix;
    use pano_recipe_studio::flow_stitch::{FlowSeamBlending, FlowStitchOptions, stitch_flow_seams};
    use pano_recipe_studio::global_rotation::osmo360_global_rotation;
    use pano_recipe_studio::metal_compensation::MetalCompensation;
    use pano_recipe_studio::optical_flow::PisTemporalState;
    use pano_recipe_studio::oq101_configuration::Oq101Configuration;
    use pano_recipe_studio::pano_mesh::{
        EisCpuTemperatureFrame, EisCpuTemperatureState, EisDualCameraCpuMesh,
        EisPanoRollingCpuMeshState, reset_eis_cpu_temperature_state, update_eis_cpu_temperatures,
        update_eis_pano_rolling_cpu_mesh,
    };
    use pano_recipe_studio::pano_rect::{
        STUDIO_101_PANO_RECT_GRID_HEIGHT, STUDIO_101_PANO_RECT_GRID_WIDTH,
        PanoRectSrgbMask,
    };
    use pano_recipe_studio::resources::resolve_studio_resources;
    use pano_recipe_traditional::make_metal_flow_seam_blending;
    use pano_sys_apple as sys;

    use crate::export_task::resolve_resource_directory;
    use crate::extractor::DecodedFramePair;
    use crate::preview::{PreviewMode, PreviewRenderOptions};

    const PIXEL_FORMAT_R8_UNORM: usize = 10;
    const PIXEL_FORMAT_R16_UNORM: usize = 20;
    const PIXEL_FORMAT_RG8_UNORM: usize = 30;
    const PIXEL_FORMAT_RG16_UNORM: usize = 60;

    /// 高精度模式预览接缝尺寸（2560×256 与 2560×1280 视口 1:1 精确对齐且整除 16 KiB 页大小；
    /// 视口宽 >2560 时自动升至官方 3840×384）。
    const HP_SEAM_WIDTH_STD: usize = 2560;
    const HP_SEAM_HEIGHT_STD: usize = 256;
    const HP_SEAM_WIDTH_HI: usize = 3840;
    const HP_SEAM_HEIGHT_HI: usize = 384;

    /// 连续播放期间 CPST 统计刷新步长（帧）：4 帧 ≈ 133ms（7.5Hz），seek 与首帧立即同步重算，
    /// 其余连续帧复用时域平滑后的 7 表与逐像素校正参数，视觉无差异且省去 75% 统计归约耗时。
    const CPST_PLAYBACK_REFRESH_STRIDE: usize = 4;

    /// 传统光流 / AI 光流预览接缝尺寸（10:1 标准重叠比例）。
    const FLOW_SEAM_WIDTH: usize = 1920;
    const FLOW_SEAM_HEIGHT: usize = 192;

    const STITCH_WIDTH_RATIO: f32 = 0.2;

    /// 单 Pass 融合预览着色器：直采 P010/NV12 + 240×120 卷帘网格 + 7 表延展 CPST +
    /// 精确 GlobalRotation + RGBA8/RGB8 打包（复用 `direct_reframe.metal` 全部基础函数）。
    const PREVIEW_FUSED_SHADER: &str = r#"
struct PreviewFusedUniforms {
    // 行主序 GlobalRotation3（Perspective 模式下为 M_global * B * R_yaw * R_pitch）
    float4 m_row0; // xyz = row0, w = tan(fov_y/2) * aspect
    float4 m_row1; // xyz = row1, w = tan(fov_y/2)
    float4 m_row2; // xyz = row2, w = aspect
    // x = out_w, y = out_h, z = bpp (3 or 4), w = mode (0=ERP, 1=SeamBlend, 2=PerspRect, 3=PerspEquidist)
    uint4  dims_mode;
    // x = mesh_w, y = mesh_h, z = apply_cpst (0/1), w = 0
    uint4  mesh_flags;
    // x = stitch_width, y = texture_scale, z = ext_alpha_ratio, w = edge_ext_alpha_ratio
    float4 stitch_params;
    // x = half_fov_rad, y = 0, z = 0, w = 0
    float4 view_params;
    PskDrBt709 bt709;
};

inline uchar psk_preview_to_u8(float v) {
    float c = clamp(v, 0.0f, 1.0f);
    return uchar(c * 255.0f + 0.5f);
}

kernel void psk_preview_fused_p010(
    texture2d<float, access::sample> slave_y [[texture(0)]],
    texture2d<float, access::sample> slave_uv [[texture(1)]],
    texture2d<float, access::sample> master_y [[texture(2)]],
    texture2d<float, access::sample> master_uv [[texture(3)]],
    texture2d<float, access::sample> seam_tex [[texture(4)]],
    texture2d<float, access::sample> factor00 [[texture(5)]],
    texture2d<float, access::sample> factor01 [[texture(6)]],
    texture2d<float, access::sample> alpha_lut [[texture(7)]],
    texture2d<float, access::sample> edge_factor00 [[texture(8)]],
    texture2d<float, access::sample> edge_factor01 [[texture(9)]],
    texture2d<float, access::sample> edge_alpha_lut [[texture(10)]],
    constant PreviewFusedUniforms& u [[buffer(0)]],
    device const float2* master_grid [[buffer(1)]],
    device const float2* slave_grid [[buffer(2)]],
    device uchar* out_bytes [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
    uint out_w = u.dims_mode.x;
    uint out_h = u.dims_mode.y;
    if (gid.x >= out_w || gid.y >= out_h) {
        return;
    }

    constexpr sampler lin(coord::normalized, address::clamp_to_edge, filter::linear);
    constexpr float PI = 3.14159265359f;
    constexpr float TWO_PI = 6.28318530718f;

    uint mode = u.dims_mode.w;
    float3 d_in;
    if (mode == 0u || mode == 1u) {
        float uu = (float(gid.x) + 0.5f) / float(out_w);
        float vv = (float(gid.y) + 0.5f) / float(out_h);
        float lon = (uu - 0.5f) * TWO_PI;
        float lat = (0.5f - vv) * PI;
        float cl = cos(lat);
        // 与 ReframeCamera CAMERA_TO_ERP_BASIS * d_cam 严格一致
        d_in = float3(-cl * cos(lon), cl * sin(lon), -sin(lat));
    } else {
        float2 ndc = (float2(gid) + 0.5f) / float2(out_w, out_h) * 2.0f - 1.0f;
        if (mode == 3u) {
            float px_a = ndc.x * u.m_row2.w;
            float py_a = ndc.y;
            float r = length(float2(px_a, py_a));
            float theta = r * u.view_params.x;
            if (r > 1e-7f) {
                float s = sin(theta) / r;
                d_in = float3(px_a * s, py_a * s, cos(theta));
            } else {
                d_in = float3(0.0f, 0.0f, 1.0f);
            }
        } else {
            d_in = normalize(float3(ndc.x * u.m_row0.w, ndc.y * u.m_row1.w, 1.0f));
        }
    }

    float3 rotated = float3(
        dot(u.m_row0.xyz, d_in),
        dot(u.m_row1.xyz, d_in),
        dot(u.m_row2.xyz, d_in));
    float len_sq = dot(rotated, rotated);
    float3 rgb = float3(0.0f);

    if (len_sq > 0.0f && !any(isinf(rotated)) && !any(isnan(rotated))) {
        rotated *= rsqrt(len_sq);
        float pi_c = as_type<float>(0x40490fdau);
        float two_pi_c = as_type<float>(0x40c90fdau);
        float angle = atan2(rotated.y, rotated.x);
        float shifted = angle + pi_c;
        float wrapped = shifted;
        if (shifted < 0.0f) {
            wrapped = angle + as_type<float>(0x4116cbe4u);
        } else if (shifted > two_pi_c) {
            wrapped = angle - pi_c;
        }
        float u_cyl = clamp(wrapped * as_type<float>(0x3e22f984u), 0.0f, 1.0f);
        float v_cyl = clamp(acos(clamp(rotated.z, -1.0f, 1.0f)) * as_type<float>(0x3ea2f984u), 0.0f, 1.0f);

        float stitch_width = u.stitch_params.x;
        float texture_scale = u.stitch_params.y;
        float ext_alpha_ratio = u.stitch_params.z;
        float edge_ext_alpha_ratio = u.stitch_params.w;
        float lower = 0.5f - stitch_width * 0.5f;
        float upper = 0.5f + stitch_width * 0.5f;

        if (v_cyl < lower) {
            float2 eye_uv = psk_dr_sample_grid(slave_grid, u.mesh_flags.x, u.mesh_flags.y, u_cyl, v_cyl);
            float2 uv = (eye_uv - 0.5f) / texture_scale + 0.5f;
            if (psk_dr_valid_uv(uv)) {
                rgb = psk_dr_sample_p010_linear(slave_y, slave_uv, uv, u.bt709, lin);
            }
        } else if (v_cyl > upper) {
            float2 eye_uv = psk_dr_sample_grid(master_grid, u.mesh_flags.x, u.mesh_flags.y, u_cyl, v_cyl);
            float2 uv = (eye_uv - 0.5f) / texture_scale + 0.5f;
            if (psk_dr_valid_uv(uv)) {
                rgb = psk_dr_sample_p010_linear(master_y, master_uv, uv, u.bt709, lin);
            }
        } else {
            float seam_v = (v_cyl - 0.5f) / stitch_width + 0.5f;
            float2 uv = float2(u_cyl, seam_v);
            if (psk_dr_valid_uv(uv)) {
                rgb = seam_tex.sample(lin, uv).rgb;
            }
        }

        if (u.mesh_flags.w != 0u) {
            rgb = psk_phase3_transition(rgb, float2(u_cyl,v_cyl), stitch_width, ext_alpha_ratio,
                factor00, factor01, alpha_lut, 1.0f);
        } else if (u.mesh_flags.z != 0u && ext_alpha_ratio > 0.0f) {
            if (v_cyl > upper && v_cyl < upper + ext_alpha_ratio) {
                float alpha_pos = 1.0f - (v_cyl - upper) / ext_alpha_ratio;
                bool apply_edge = edge_ext_alpha_ratio > 0.0f && v_cyl < upper + edge_ext_alpha_ratio;
                float edge_pos = apply_edge ? 1.0f - (v_cyl - upper) / edge_ext_alpha_ratio : 0.0f;
                rgb = psk_dr_apply_cpst(
                    rgb, u_cyl, alpha_pos, factor01, alpha_lut, 0u,
                    apply_edge, edge_pos, edge_factor01, edge_alpha_lut, 0u,
                    1.0f, lin);
            } else if (v_cyl > lower - ext_alpha_ratio && v_cyl < lower) {
                float alpha_pos = 1.0f - (v_cyl - (lower - ext_alpha_ratio)) / ext_alpha_ratio;
                bool apply_edge = edge_ext_alpha_ratio > 0.0f && v_cyl > lower - edge_ext_alpha_ratio;
                float edge_pos = apply_edge ? 1.0f - (v_cyl - (lower - edge_ext_alpha_ratio)) / edge_ext_alpha_ratio : 0.0f;
                rgb = psk_dr_apply_cpst(
                    rgb, u_cyl, alpha_pos, factor00, alpha_lut, 1u,
                    apply_edge, edge_pos, edge_factor00, edge_alpha_lut, 1u,
                    1.0f, lin);
            }
        }

        if (mode == 1u && v_cyl >= lower && v_cyl <= upper) {
            float3 tint = float3(0.75294118f, 0.51764706f, 0.98823529f);
            rgb = (rgb + tint * 2.0f) * (1.0f / 3.0f);
        }
    }

    uint bpp = u.dims_mode.z;
    ulong idx = (ulong(gid.y) * ulong(out_w) + ulong(gid.x)) * ulong(bpp);
    out_bytes[idx] = psk_preview_to_u8(rgb.r);
    out_bytes[idx + 1] = psk_preview_to_u8(rgb.g);
    out_bytes[idx + 2] = psk_preview_to_u8(rgb.b);
    if (bpp == 4u) {
        out_bytes[idx + 3] = 255u;
    }
}
"#;

    #[derive(Clone, Copy)]
    #[repr(C)]
    struct PreviewFusedUniforms {
        m_row0: [f32; 4],
        m_row1: [f32; 4],
        m_row2: [f32; 4],
        dims_mode: [u32; 4],
        mesh_flags: [u32; 4],
        stitch_params: [f32; 4],
        view_params: [f32; 4],
        bt709: Bt709LimitedParameters,
    }

    const _: () = assert!(
        size_of::<PreviewFusedUniforms>() == 7 * 16 + size_of::<Bt709LimitedParameters>()
    );

    fn profile_enabled() -> bool {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| std::env::var_os("PANO_PREVIEW_PROFILE").is_some())
    }

    fn preview_error(message: impl Into<String>) -> Error {
        Error::new(domain::RUNTIME, ErrorCode::InternalError, message)
    }

    fn bgra_descriptor(width: usize, height: usize) -> ImageDescriptor {
        ImageDescriptor {
            width: width as u32,
            height: height as u32,
            sample: SampleType::Unorm8,
            channels: ChannelOrder::Bgra,
            bits_per_sample: 8,
            has_alpha: true,
            valid_region: Rect {
                x: 0,
                y: 0,
                width: width as u32,
                height: height as u32,
            },
            color: ColorSpec {
                primaries: ColorPrimaries::Bt709,
                transfer: TransferFunction::Bt709,
                matrix: ColorMatrix::Identity,
                range: ColorRange::Full,
            },
        }
    }

    /// 池化线性共享 BGRA8 表面：既可直接作为 Metal 渲染/写入/采样纹理，也可零拷贝映射为主机
    /// 紧密排列 `ImageSpan` 并被 `MetalPrepare` / `MetalPost` / `MetalCompensation` 页对齐借用。
    struct LinearBgraSurface {
        descriptor: ImageDescriptor,
        _lease: ResourceLease,
        texture: MetalObject,
        data: *mut u8,
        row_stride: usize,
    }

    // SAFETY: 底层租约与 Metal 对象仅在持有 `&mut StudioPreviewStitcher` 的单线程上串行访问。
    unsafe impl Send for LinearBgraSurface {}

    impl LinearBgraSurface {
        fn allocate(
            pool: &Arc<MetalResourcePool>,
            width: usize,
            height: usize,
        ) -> Result<Self> {
            let descriptor = bgra_descriptor(width, height);
            let allocator = MetalAllocator::new(Arc::clone(pool), 256 * 1024 * 1024);
            let writable = allocator.allocate_image(
                &descriptor,
                Access::DEVICE_READ | Access::DEVICE_WRITE | Access::HOST_MAPPABLE,
            )?;
            let lease = writable.publish(immediate_completion())?;
            let texture = pool.texture_for(lease.descriptor(), 0)?;
            let linear = pool.linear_image(lease.descriptor(), &descriptor)?;
            Ok(Self {
                descriptor,
                _lease: lease,
                texture,
                data: linear.data,
                row_stride: linear.row_stride,
            })
        }

        fn span(&self) -> ImageSpan<'_> {
            let total = self.row_stride * (self.descriptor.height as usize);
            // SAFETY: `self._lease` 保活底层的 shared MTLBuffer，长度为 `total` 字节。
            let slice = unsafe { core::slice::from_raw_parts(self.data.cast_const(), total) };
            ImageSpan {
                descriptor: self.descriptor,
                data: slice,
                row_stride: self.row_stride,
            }
        }

        fn as_mut_slice(&mut self) -> (&mut [u8], usize) {
            let total = self.row_stride * (self.descriptor.height as usize);
            // SAFETY: `&mut self` 保证独占访问，`self._lease` 保活 shared MTLBuffer。
            let slice = unsafe { core::slice::from_raw_parts_mut(self.data, total) };
            (slice, self.row_stride)
        }
    }

    struct SeamSurfaceBank {
        width: usize,
        height: usize,
        upper: LinearBgraSurface,
        lower: LinearBgraSurface,
        warped_upper: LinearBgraSurface,
        warped_lower: LinearBgraSurface,
        seam: LinearBgraSurface,
    }

    impl SeamSurfaceBank {
        fn create(pool: &Arc<MetalResourcePool>, width: usize, height: usize) -> Result<Self> {
            Ok(Self {
                width,
                height,
                upper: LinearBgraSurface::allocate(pool, width, height)?,
                lower: LinearBgraSurface::allocate(pool, width, height)?,
                warped_upper: LinearBgraSurface::allocate(pool, width, height)?,
                warped_lower: LinearBgraSurface::allocate(pool, width, height)?,
                seam: LinearBgraSurface::allocate(pool, width, height)?,
            })
        }
    }

    /// 零拷贝 `CVMetalTextureCache` 包装器。
    struct CvMetalCache {
        cache: sys::CVMetalTextureCacheRef,
    }

    // SAFETY: `CVMetalTextureCacheRef` 仅在持有 `&mut StudioPreviewStitcher` 的单线程上使用。
    unsafe impl Send for CvMetalCache {}

    impl CvMetalCache {
        fn create(device: MetalObject) -> Result<Self> {
            let mut cache: sys::CVMetalTextureCacheRef = ptr::null_mut();
            // SAFETY: `device` 为存活的 `MTLDevice`；输出指针有效。
            let status = unsafe {
                sys::CVMetalTextureCacheCreate(
                    ptr::null_mut(),
                    ptr::null_mut(),
                    device,
                    ptr::null_mut(),
                    &raw mut cache,
                )
            };
            if status != 0 || cache.is_null() {
                return Err(preview_error("无法创建 CVMetalTextureCache"));
            }
            Ok(Self { cache })
        }

        fn wrap_eye(
            &self,
            native: &pano_provider_apple_video::NativePixelBuffer,
        ) -> Result<WrappedNativeEye> {
            let buf = native.as_ptr().cast::<sys::__CVBuffer>();
            if buf.is_null() {
                return Err(preview_error("原生 CVPixelBuffer 为空"));
            }
            let width = native.width();
            let height = native.height();
            let format = native.pixel_format();
            let is_p010 = format == sys::kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange
                || format == sys::kCVPixelFormatType_420YpCbCr10BiPlanarFullRange;
            let is_nv12 = format == sys::kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
                || format == sys::kCVPixelFormatType_420YpCbCr8BiPlanarFullRange;
            if (!is_p010 && !is_nv12) || native.plane_count() != 2 || width < 2 || height < 2 {
                return Err(preview_error("CVPixelBuffer 非双平面 P010/NV12"));
            }
            let (y_fmt, uv_fmt, bits) = if is_p010 {
                (PIXEL_FORMAT_R16_UNORM, PIXEL_FORMAT_RG16_UNORM, 10u8)
            } else {
                (PIXEL_FORMAT_R8_UNORM, PIXEL_FORMAT_RG8_UNORM, 8u8)
            };
            let mut y_ref: sys::CVMetalTextureRef = ptr::null_mut();
            let mut uv_ref: sys::CVMetalTextureRef = ptr::null_mut();
            // SAFETY: `self.cache` 与 `buf` 均有效。
            let s0 = unsafe {
                sys::CVMetalTextureCacheCreateTextureFromImage(
                    ptr::null_mut(),
                    self.cache,
                    buf,
                    ptr::null_mut(),
                    y_fmt,
                    width,
                    height,
                    0,
                    &raw mut y_ref,
                )
            };
            if s0 != 0 || y_ref.is_null() {
                return Err(preview_error("CVMetalTextureCache 映射 Y 平面失败"));
            }
            // SAFETY: `self.cache` 与 `buf` 均有效。
            let s1 = unsafe {
                sys::CVMetalTextureCacheCreateTextureFromImage(
                    ptr::null_mut(),
                    self.cache,
                    buf,
                    ptr::null_mut(),
                    uv_fmt,
                    width / 2,
                    height / 2,
                    1,
                    &raw mut uv_ref,
                )
            };
            if s1 != 0 || uv_ref.is_null() {
                // SAFETY: `y_ref` 非空且由上方创建。
                unsafe { sys::CFRelease(y_ref.cast()) };
                return Err(preview_error("CVMetalTextureCache 映射 UV 平面失败"));
            }
            // SAFETY: `y_ref` 有效。
            let luma = unsafe { sys::CVMetalTextureGetTexture(y_ref) };
            // SAFETY: `uv_ref` 有效。
            let chroma = unsafe { sys::CVMetalTextureGetTexture(uv_ref) };
            Ok(WrappedNativeEye {
                refs: [y_ref, uv_ref],
                luma,
                chroma,
                width,
                height,
                bits,
            })
        }
    }

    impl Drop for CvMetalCache {
        fn drop(&mut self) {
            if !self.cache.is_null() {
                // SAFETY: `self.cache` 持有 +1 CF 引用。
                unsafe { sys::CFRelease(self.cache.cast()) };
                self.cache = ptr::null_mut();
            }
        }
    }

    struct WrappedNativeEye {
        refs: [sys::CVMetalTextureRef; 2],
        luma: MetalObject,
        chroma: MetalObject,
        width: usize,
        height: usize,
        bits: u8,
    }

    impl Drop for WrappedNativeEye {
        fn drop(&mut self) {
            for r in &mut self.refs {
                if !r.is_null() {
                    // SAFETY: `*r` 持有 +1 CF 引用。
                    unsafe { sys::CFRelease((*r).cast()) };
                    *r = ptr::null_mut();
                }
            }
        }
    }

    /// 片段级 DJI 几何与卷帘网格状态（支持顺序播放延续与任意 seek 自动重置）。
    struct StudioGeometryState {
        clip_key: u64,
        sources: Oq101GeometrySources,
        temp_state: EisCpuTemperatureState,
        mesh_state: EisPanoRollingCpuMeshState,
        last_frame: Option<usize>,
        last_mesh: Option<EisDualCameraCpuMesh>,
        last_global: GlobalRotation3,
    }

    impl StudioGeometryState {
        fn new(
            clip_key: u64,
            metadata: &VideoMetadata,
            input_w: usize,
            input_h: usize,
        ) -> Result<Self> {
            let config = Oq101Configuration {
                input_width: input_w,
                input_height: input_h,
                mesh_width: STUDIO_101_PANO_RECT_GRID_WIDTH,
                mesh_height: STUDIO_101_PANO_RECT_GRID_HEIGHT,
                ..Oq101Configuration::default()
            };
            let sources = make_oq101_geometry_sources(metadata, &config)?;
            let mut temp_state = EisCpuTemperatureState::default();
            reset_eis_cpu_temperature_state(
                &mut temp_state,
                &sources.setup.master.intrinsic,
                &sources.setup.slave.intrinsic,
            );
            Ok(Self {
                clip_key,
                sources,
                temp_state,
                mesh_state: EisPanoRollingCpuMeshState::default(),
                last_frame: None,
                last_mesh: None,
                last_global: GlobalRotation3::default(),
            })
        }

        fn evaluate(
            &mut self,
            metadata: &VideoMetadata,
            frame_idx: usize,
        ) -> Result<(&EisDualCameraCpuMesh, GlobalRotation3)> {
            if self.last_frame != Some(frame_idx) || self.last_mesh.is_none() {
                let sequential = self.last_frame.is_some_and(|prev| frame_idx == prev + 1);
                if !sequential {
                    reset_eis_cpu_temperature_state(
                        &mut self.temp_state,
                        &self.sources.setup.master.intrinsic,
                        &self.sources.setup.slave.intrinsic,
                    );
                    self.mesh_state = EisPanoRollingCpuMeshState::default();
                }

                let attitudes = make_oq101_frame_attitudes(metadata, &self.sources, frame_idx)?;
                let slices = build_eis_pano_rolling_rotations(
                    &attitudes.slice_attitudes,
                    &self.sources.setup.rolling_rotations,
                )?;

                let mut master = self.sources.setup.master.clone();
                let mut slave = self.sources.setup.slave.clone();
                master.rotations = slices.master;
                slave.rotations = slices.slave;

                let temp_frame = EisCpuTemperatureFrame {
                    frame_index: attitudes.frame_index,
                    direction_lock_last_frame_index: attitudes.direction_lock_last_frame_index,
                    both_temperature_compensation_enabled: self
                        .sources
                        .setup
                        .temperature_compensation_enabled,
                    master: attitudes.master_temperature,
                    slave: attitudes.slave_temperature,
                };
                let effective = update_eis_cpu_temperatures(
                    &mut self.temp_state,
                    &master.intrinsic,
                    &slave.intrinsic,
                    &temp_frame,
                );
                master.effective_sensor_temperature = effective.master;
                slave.effective_sensor_temperature = effective.slave;

                let mesh = update_eis_pano_rolling_cpu_mesh(
                    &mut self.mesh_state,
                    &self.sources.setup.mesh_options,
                    &master,
                    &slave,
                    self.sources.setup.video_mode,
                    self.sources.setup.requested_derolling_level,
                    &self.sources.setup.rolling_indices,
                )?;

                let global_rot = if self.sources.static_fallback {
                    GlobalRotation3::default()
                } else {
                    let eis = compose_eis_and_horizontal_rotation(
                        &attitudes.global_attitude,
                        &self.sources.setup.fine_tuning,
                    )?;
                    let studio_view =
                        compose_studio_view_matrix(&self.sources.setup.direction, &eis);
                    osmo360_global_rotation(&studio_view, &GlobalRotation3::default())?
                };

                self.last_frame = Some(frame_idx);
                self.last_mesh = Some(mesh);
                self.last_global = global_rot;
            }
            let Some(mesh_ref) = self.last_mesh.as_ref() else {
                return Err(preview_error("滚动网格缓存为空"));
            };
            Ok((mesh_ref, self.last_global))
        }
    }

    /// `HighPrecision` 推理与后处理状态（懒初始化，复用 ANE 模型与 Metal 暂存）。
    struct HighPrecisionState {
        model_root: String,
        prepare: MetalPrepare,
        backbone: BackboneModel,
        flow: FlowModel,
        post: MetalPost,
        history: FlowHistory,
        last_frame: Option<usize>,
        last_clip_key: u64,
    }

    impl HighPrecisionState {
        fn open(model_root: &str) -> Result<Self> {
            let prepare = MetalPrepare::create()?;
            let backbone = BackboneModel::open(model_root, CoreMlComputeUnits::All)?;
            let flow = FlowModel::open(model_root, CoreMlComputeUnits::All, false)?;
            let post = MetalPost::create()?;
            Ok(Self {
                model_root: model_root.to_owned(),
                prepare,
                backbone,
                flow,
                post,
                history: FlowHistory::default(),
                last_frame: None,
                last_clip_key: 0,
            })
        }
    }

    /// 传统光流 `PISFlowAB` 状态。
    struct TraditionalFlowState {
        metal_blend: Arc<Mutex<dyn FlowSeamBlending + Send>>,
        temporal: PisTemporalState,
        last_frame: Option<usize>,
        last_clip_key: u64,
    }

    /// AI 光流 `PISFlowAi` 状态。
    struct AiFlowState {
        temporal: AiTemporalState,
        seam_finder: DynamicSeamFinder,
        last_frame: Option<usize>,
        last_clip_key: u64,
    }

    /// 光度补偿（7 表 CPST）会话状态。
    struct CompensationState {
        metal: MetalCompensation,
        session: AiCompensationSession,
        last_frame: Option<usize>,
        last_analyze_frame: Option<usize>,
        last_clip_key: u64,
        last_mode: i32,
        last_seam_dims: (usize, usize),
        cached_frame: Option<pano_recipe_studio::ai_compensation::AiCompensationFrame>,
    }

    impl CompensationState {
        fn create() -> Result<Self> {
            // `require_shared_inputs = true`：warped_upper/lower 均为页对齐 shared MTLBuffer，
            // 启用单命令缓冲融合（crop+blur+histogram+edge）并零拷贝借出统计图，消除多次 GPU 同步与拷回。
            let metal = MetalCompensation::create(true, true)?;
            let session = AiCompensationSession::new(false, 0, Some(metal.shared_statistics()));
            Ok(Self {
                metal,
                session,
                last_frame: None,
                last_analyze_frame: None,
                last_clip_key: 0,
                last_mode: -1,
                last_seam_dims: (0, 0),
                cached_frame: None,
            })
        }

        /// 同步跨帧历史并返回当前帧是否需要重新执行统计分析（seek/首帧/切换模式必重算；
        /// 连续播放每 `CPST_PLAYBACK_REFRESH_STRIDE` 帧重算一次，其余帧复用最近已滤波的 7 表与参数）。
        fn sync_temporal(
            &mut self,
            clip_key: u64,
            mode: i32,
            seam_dims: (usize, usize),
            frame_idx: usize,
        ) -> bool {
            let sequential = self.last_clip_key == clip_key
                && self.last_mode == mode
                && self.last_seam_dims == seam_dims
                && self.last_frame.is_some_and(|prev| frame_idx == prev + 1);
            if !sequential {
                self.session.reset();
                self.last_analyze_frame = None;
                self.cached_frame = None;
            }
            self.last_clip_key = clip_key;
            self.last_mode = mode;
            self.last_seam_dims = seam_dims;
            self.last_frame = Some(frame_idx);

            let need_analyze = self.cached_frame.is_none()
                || self.last_analyze_frame.is_none_or(|last| {
                    frame_idx.saturating_sub(last) >= CPST_PLAYBACK_REFRESH_STRIDE
                });
            need_analyze
        }
    }

    /// 已上传的 DJI 出厂双目遮罩缓存。
    struct UploadedMasks {
        key: (String, String),
        master: MetalObject,
        slave: MetalObject,
    }

    /// DJI Studio 实时硬件拼接预览引擎。
    pub(crate) struct StudioPreviewStitcher {
        context: MetalContext,
        cache: MetalResourceCache,
        pool: Arc<MetalResourcePool>,
        cv_cache: Option<CvMetalCache>,
        dummy_lut_rg: MetalObject,
        dummy_lut_rgba: MetalObject,
        masks: Option<UploadedMasks>,
        geometry: Option<StudioGeometryState>,
        bank: Option<SeamSurfaceBank>,
        hp: Option<HighPrecisionState>,
        hp_failed_root: Option<String>,
        phase3: Option<pano_recipe_studio::phase3::Phase3Stitcher>,
        traditional: Option<TraditionalFlowState>,
        ai_flow: Option<AiFlowState>,
        compensation: Option<CompensationState>,
        /// 同一帧重复渲染（如暂停态改视口 yaw/pitch/mode）时复用已拼好的 `seam` + 7 表。
        cached_seam_key: Option<(u64, usize, i32, bool, usize, usize)>,
        cached_cpst_tables: Option<ColumnCompensationStorage>,
    }

    // SAFETY: 所有 Metal / CoreVideo / CoreML 状态只在持有 `&mut StudioPreviewStitcher` 的单一工作线程中串行访问。
    unsafe impl Send for StudioPreviewStitcher {}

    impl StudioPreviewStitcher {
        /// 初始化 Metal 上下文、组合着色器库（DirectReframe P010 + Fused ERP）与线性共享纹理池。
        pub(crate) fn create() -> Result<Self> {
            let combined_source = format!(
                "{}\n{}",
                direct_reframe_shader_source(),
                PREVIEW_FUSED_SHADER
            );
            let context = MetalContext::new();
            context.initialize(&combined_source, false)?;
            prepare_direct_reframe(&context)?;
            let _ = context.compute_pipeline("psk_preview_fused_p010")?;

            let mut cache = MetalResourceCache::new(&context);
            let zero_rg = [0.0f32; 2];
            let zero_rgba = [0.0f32; 4];
            // SAFETY: 1×1 占位纹理与格式逐字节匹配。
            let dummy_lut_rg = unsafe {
                cache.upload_texture(
                    "preview.dummy.rg32f",
                    1,
                    1,
                    PIXEL_FORMAT_RG32_FLOAT,
                    zero_rg.as_ptr().cast(),
                    8,
                )?
            };
            // SAFETY: 同上。
            let dummy_lut_rgba = unsafe {
                cache.upload_texture(
                    "preview.dummy.rgba32f",
                    1,
                    1,
                    PIXEL_FORMAT_RGBA32_FLOAT,
                    zero_rgba.as_ptr().cast(),
                    16,
                )?
            };

            let pool = MetalResourcePool::create(&context)?;
            pool.set_linear_bgra_image_limit(7680, 768);
            let cv_cache = CvMetalCache::create(context.device()).ok();

            Ok(Self {
                context,
                cache,
                pool,
                cv_cache,
                dummy_lut_rg,
                dummy_lut_rgba,
                masks: None,
                geometry: None,
                bank: None,
                hp: None,
                hp_failed_root: None,
                phase3: None,
                traditional: None,
                ai_flow: None,
                compensation: None,
                cached_seam_key: None,
                cached_cpst_tables: None,
            })
        }

        fn upload_single_mask(
            cache: &mut MetalResourceCache,
            slot: &str,
            mask: &PanoRectSrgbMask,
        ) -> Result<MetalObject> {
            let pixels = mask.width * mask.height;
            let mut bgra = vec![0u8; pixels * 4];
            for (dst, &code) in bgra.chunks_exact_mut(4).zip(mask.encoded_red.iter()) {
                dst.copy_from_slice(&[code, code, code, 255]);
            }
            // Studio 遮罩全部按 UNORM 采样（不过 sRGB EOTF）。
            // SAFETY: `bgra` 恰好含 `width * height * 4` 字节。
            unsafe {
                cache.upload_texture(
                    slot,
                    mask.width,
                    mask.height,
                    PIXEL_FORMAT_BGRA8_UNORM,
                    bgra.as_ptr().cast(),
                    mask.width * 4,
                )
            }
        }

        fn ensure_masks(
            &mut self,
            resource_root: &str,
            metadata: &VideoMetadata,
        ) -> Result<(MetalObject, MetalObject)> {
            let mask_mode = LensMode::Auto.effective_mask_mode(metadata);
            let schema_key = format!("{}:{}", metadata.product_schema, mask_mode.as_cli_str());
            if let Some(m) = &self.masks {
                if m.key.0 == resource_root && m.key.1 == schema_key {
                    return Ok((m.master, m.slave));
                }
            }
            let pair = load_pano_rect_masks_for_schema_and_mode(
                resource_root,
                &metadata.product_schema,
                mask_mode,
            )?;
            let master = Self::upload_single_mask(
                &mut self.cache,
                "preview.mask.master",
                &pair.camera_0_master,
            )?;
            let slave = Self::upload_single_mask(
                &mut self.cache,
                "preview.mask.slave",
                &pair.camera_1_slave,
            )?;
            self.masks = Some(UploadedMasks {
                key: (resource_root.to_owned(), schema_key),
                master,
                slave,
            });
            Ok((master, slave))
        }

        fn ensure_bank(&mut self, width: usize, height: usize) -> Result<()> {
            let need = self
                .bank
                .as_ref()
                .is_none_or(|b| b.width != width || b.height != height);
            if need {
                self.bank = Some(SeamSurfaceBank::create(&self.pool, width, height)?);
                self.cached_seam_key = None;
            }
            Ok(())
        }

        fn upload_cpst_table(
            cache: &mut MetalResourceCache,
            slot: &str,
            width: usize,
            channels: usize,
            rows: &[&[f32]],
        ) -> Result<MetalObject> {
            let w = width.max(1);
            let format = if channels <= 2 {
                PIXEL_FORMAT_RG32_FLOAT
            } else {
                PIXEL_FORMAT_RGBA32_FLOAT
            };
            let mut packed = vec![0.0f32; w * channels];
            for (ch, row) in rows.iter().take(channels).enumerate() {
                for (px, &val) in packed.chunks_exact_mut(channels).zip(row.iter()) {
                    px[ch] = val;
                }
            }
            let stride = w * channels * size_of::<f32>();
            // SAFETY: `packed` 恰好有 `w * channels` 个 `f32`，即 `stride` 字节。
            unsafe { cache.upload_texture(slot, w, 1, format, packed.as_ptr().cast(), stride) }
        }

        /// 将 `PreviewEngine` 传入的额外视角 `yaw_rad` / `pitch_deg` 折叠进 `GlobalRotation3`。
        fn compose_view_global_rotation(
            base: GlobalRotation3,
            yaw_rad: f32,
            pitch_deg: f32,
        ) -> GlobalRotation3 {
            if yaw_rad.abs() < 1e-6 && pitch_deg.abs() < 1e-6 {
                return base;
            }
            let (sy, cy) = f64::from(yaw_rad).sin_cos();
            let (sp, cp) = f64::from(pitch_deg).to_radians().sin_cos();
            let r_yaw = [[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]];
            let r_pitch = [[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]];
            let r_view = mat3_mul_f64(&r_yaw, &r_pitch);
            let b2 = [[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]];
            let b2_t = [[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]];
            let delta = mat3_mul_f64(&b2, &mat3_mul_f64(&r_view, &b2_t));
            let m = base.values;
            let bm = [
                [f64::from(m[0]), f64::from(m[1]), f64::from(m[2])],
                [f64::from(m[3]), f64::from(m[4]), f64::from(m[5])],
                [f64::from(m[6]), f64::from(m[7]), f64::from(m[8])],
            ];
            let out = mat3_mul_f64(&bm, &delta);
            GlobalRotation3 {
                values: [
                    out[0][0] as f32,
                    out[0][1] as f32,
                    out[0][2] as f32,
                    out[1][0] as f32,
                    out[1][1] as f32,
                    out[1][2] as f32,
                    out[2][0] as f32,
                    out[2][1] as f32,
                    out[2][2] as f32,
                ],
            }
        }

        /// 构造透视模式下的合成矩阵 `M_global * CAMERA_TO_ERP_BASIS * R_yaw * R_pitch`。
        fn compose_perspective_matrix(
            base: GlobalRotation3,
            yaw_rad: f32,
            pitch_deg: f32,
        ) -> GlobalRotation3 {
            let (sy, cy) = f64::from(yaw_rad).sin_cos();
            let (sp, cp) = f64::from(pitch_deg).to_radians().sin_cos();
            let r_yaw = [[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]];
            let r_pitch = [[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]];
            let r_view = mat3_mul_f64(&r_yaw, &r_pitch);
            let cam_to_erp = [[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
            let in_erp = mat3_mul_f64(&cam_to_erp, &r_view);
            let m = base.values;
            let bm = [
                [f64::from(m[0]), f64::from(m[1]), f64::from(m[2])],
                [f64::from(m[3]), f64::from(m[4]), f64::from(m[5])],
                [f64::from(m[6]), f64::from(m[7]), f64::from(m[8])],
            ];
            let out = mat3_mul_f64(&bm, &in_erp);
            GlobalRotation3 {
                values: [
                    out[0][0] as f32,
                    out[0][1] as f32,
                    out[0][2] as f32,
                    out[1][0] as f32,
                    out[1][1] as f32,
                    out[1][2] as f32,
                    out[2][0] as f32,
                    out[2][1] as f32,
                    out[2][2] as f32,
                ],
            }
        }

        /// 使用 DJI Studio 完整硬件管线（零拷贝直采 P010）渲染当前帧到 `out_pixels`。
        #[expect(clippy::too_many_arguments, reason = "预览渲染入口需传入全部帧与视口参数")]
        pub(crate) fn render_frame<const BPP: usize>(
            &mut self,
            pair: &DecodedFramePair,
            metadata: &VideoMetadata,
            configured_resource_root: &str,
            stitch_mode: i32,
            mode: PreviewMode,
            out_w: u32,
            out_h: u32,
            yaw_rad: f32,
            frame_idx: usize,
            options: PreviewRenderOptions,
            out_pixels: &mut [u8],
        ) -> Result<()> {
            if !matches!(
                mode,
                PreviewMode::Equirectangular | PreviewMode::SeamBlend | PreviewMode::Perspective
            ) {
                return Err(preview_error("非全景模式由 CPU 路径处理"));
            }
            if !matches!(
                metadata.product_schema.as_str(),
                "oq101" | "oqb101" | "assemble" | "oq102" | "wab530"
            ) {
                return Err(preview_error("不支持的产品 schema"));
            }
            let Some(calib) = metadata.calibration.as_ref() else {
                return Err(preview_error("缺少出厂标定"));
            };
            let Some(resource_root) = resolve_resource_directory(configured_resource_root) else {
                return Err(preview_error("未找到 DJI Studio 算法资源目录"));
            };
            let resolved_paths = resolve_studio_resources(&resource_root)?;

            let (master_mask, slave_mask) = self.ensure_masks(&resource_root, metadata)?;

            let _pool = AutoreleasePool::new();
            let t_start = std::time::Instant::now();

            // 1. 准备两眼半平面输入纹理（零拷贝 CVPixelBuffer 直采，整个帧作用域内保活）
            let mut _wrapped_native: Option<(WrappedNativeEye, WrappedNativeEye)> = None;
            let (m_luma, m_chroma, s_luma, s_chroma, eye_w, eye_h, bits) =
                if let (Some(cv_cache), Some((nm, ns))) = (&self.cv_cache, &pair.native) {
                    let wm = cv_cache.wrap_eye(nm)?;
                    let ws = cv_cache.wrap_eye(ns)?;
                    if wm.width != ws.width || wm.height != ws.height {
                        return Err(preview_error("双目原生纹理尺寸不一致"));
                    }
                    let res = (
                        wm.luma, ws.luma, wm.chroma, ws.chroma, wm.width, wm.height, wm.bits,
                    );
                    _wrapped_native = Some((wm, ws));
                    (res.0, res.2, res.1, res.3, res.4, res.5, res.6)
                } else {
                    let mw = pair.master.width as usize;
                    let mh = pair.master.height as usize;
                    let sw = pair.slave.width as usize;
                    let sh = pair.slave.height as usize;
                    if mw < 2
                        || mh < 2
                        || mw != sw
                        || mh != sh
                        || pair.master.luma.len() < mw * mh
                        || pair.slave.luma.len() < sw * sh
                    {
                        return Err(preview_error("主机 P010 帧无效"));
                    }
                    // SAFETY: `pair.master.luma` 含 `mw * mh` 个 `u16`。
                    let ml = unsafe {
                        self.cache.upload_texture(
                            "preview.p010.m.y",
                            mw,
                            mh,
                            PIXEL_FORMAT_R16_UNORM,
                            pair.master.luma.as_ptr().cast(),
                            mw * 2,
                        )?
                    };
                    // SAFETY: `pair.master.chroma` 含 `(mh/2) * mw` 个 `u16`。
                    let mc = unsafe {
                        self.cache.upload_texture(
                            "preview.p010.m.uv",
                            mw / 2,
                            mh / 2,
                            PIXEL_FORMAT_RG16_UNORM,
                            pair.master.chroma.as_ptr().cast(),
                            mw * 2,
                        )?
                    };
                    // SAFETY: `pair.slave.luma` 含 `sw * sh` 个 `u16`。
                    let sl = unsafe {
                        self.cache.upload_texture(
                            "preview.p010.s.y",
                            sw,
                            sh,
                            PIXEL_FORMAT_R16_UNORM,
                            pair.slave.luma.as_ptr().cast(),
                            sw * 2,
                        )?
                    };
                    // SAFETY: `pair.slave.chroma` 含 `(sh/2) * sw` 个 `u16`。
                    let sc = unsafe {
                        self.cache.upload_texture(
                            "preview.p010.s.uv",
                            sw / 2,
                            sh / 2,
                            PIXEL_FORMAT_RG16_UNORM,
                            pair.slave.chroma.as_ptr().cast(),
                            sw * 2,
                        )?
                    };
                    (ml, mc, sl, sc, mw, mh, 10u8)
                };

            let t_geom = std::time::Instant::now();
            // 2. 计算本帧 240×120 卷帘 EIS 网格与全局旋转矩阵
            let clip_key = clip_fingerprint(calib, metadata, eye_w, eye_h);
            let need_new_geom = self
                .geometry
                .as_ref()
                .is_none_or(|g| g.clip_key != clip_key);
            if need_new_geom {
                self.geometry = Some(StudioGeometryState::new(clip_key, metadata, eye_w, eye_h)?);
                self.cached_seam_key = None;
            }
            let (master_uv_bytes, slave_uv_bytes, raw_global_rot) = {
                let geom = self
                    .geometry
                    .as_mut()
                    .ok_or_else(|| preview_error("几何状态未初始化"))?;
                let (mesh, global_rot) = geom.evaluate(metadata, frame_idx)?;
                let mut m_uv = Vec::with_capacity(mesh.master.len() * 2);
                for pt in &mesh.master {
                    m_uv.push(pt.u);
                    m_uv.push(pt.v);
                }
                let mut s_uv = Vec::with_capacity(mesh.slave.len() * 2);
                for pt in &mesh.slave {
                    s_uv.push(pt.u);
                    s_uv.push(pt.v);
                }
                (m_uv, s_uv, global_rot)
            };

            self.cache
                .upload_buffer("preview.master_uv", as_bytes(&master_uv_bytes))?;
            self.cache
                .upload_buffer("preview.slave_uv", as_bytes(&slave_uv_bytes))?;
            let master_uv_buf = self
                .cache
                .buffer("preview.master_uv", size_of_val(master_uv_bytes.as_slice()))?;
            let slave_uv_buf = self
                .cache
                .buffer("preview.slave_uv", size_of_val(slave_uv_bytes.as_slice()))?;

            // 选择拼接模式（当 HighPrecision 模型初始化失败时自动回退传统光流）
            let mut effective_mode = stitch_mode;
            if effective_mode == 2 {
                let need_open = self
                    .hp
                    .as_ref()
                    .is_none_or(|hp| hp.model_root != resolved_paths.high_precision_model_root);
                if need_open {
                    if self.hp_failed_root.as_deref()
                        == Some(resolved_paths.high_precision_model_root.as_str())
                    {
                        effective_mode = 0;
                    } else {
                        match HighPrecisionState::open(&resolved_paths.high_precision_model_root) {
                            Ok(hp) => self.hp = Some(hp),
                            Err(_) => {
                                self.hp_failed_root =
                                    Some(resolved_paths.high_precision_model_root.clone());
                                effective_mode = 0;
                            }
                        }
                    }
                }
            }

            let (seam_w, seam_h) = if effective_mode == 2 {
                if out_w > 2560 {
                    (HP_SEAM_WIDTH_HI, HP_SEAM_HEIGHT_HI)
                } else {
                    (HP_SEAM_WIDTH_STD, HP_SEAM_HEIGHT_STD)
                }
            } else {
                (FLOW_SEAM_WIDTH, FLOW_SEAM_HEIGHT)
            };
            self.ensure_bank(seam_w, seam_h)?;

            let seam_cache_key = (
                clip_key,
                frame_idx,
                effective_mode,
                options.achromatization,
                seam_w,
                seam_h,
            );
            let seam_hit = self.cached_seam_key == Some(seam_cache_key);
            let ycbcr_params = ycbcr_parameters(pair.color, bits);
            let mesh_w = STUDIO_101_PANO_RECT_GRID_WIDTH as u32;
            let mesh_h = STUDIO_101_PANO_RECT_GRID_HEIGHT as u32;

            let t_b1 = std::time::Instant::now();
            // 3. 命令缓冲 #1：直采原生 P010/NV12 的 PanoRect Compute Pass（仅 2560×256，零 4K 中间纹理）
            if !seam_hit {
                let (upper_tex, lower_tex) = {
                    let bank = self
                        .bank
                        .as_ref()
                        .ok_or_else(|| preview_error("seam 缓冲池未就绪"))?;
                    (bank.upper.texture, bank.lower.texture)
                };
                let pr_resources = PanoRectP010Resources {
                    master_y: m_luma,
                    master_cbcr: m_chroma,
                    slave_y: s_luma,
                    slave_cbcr: s_chroma,
                    master_mask,
                    slave_mask,
                    out_upper: upper_tex,
                    out_lower: lower_tex,
                    master_mesh: master_uv_buf.buffer,
                    slave_mesh: slave_uv_buf.buffer,
                };
                let pr_uniforms = make_pano_rect_p010_uniforms_with_parameters(
                    seam_w as u32,
                    seam_h as u32,
                    (seam_w / 2) as u32,
                    ((seam_w / 2 - seam_h) / 2) as u32,
                    mesh_w,
                    mesh_h,
                    0,
                    seam_w as u32,
                    ycbcr_params,
                );
                // SAFETY: 所有纹理与网格缓冲均存活且尺寸有效；传 nil 命令缓冲同步提交。
                unsafe {
                    encode_pano_rect_p010_into(
                        &self.context,
                        &pr_resources,
                        &pr_uniforms,
                        ptr::null_mut(),
                    )?;
                }
            }
            let t_seam = std::time::Instant::now();

            // 4. 接缝对齐、光度补偿与融合（暂停调视角时零开销复用）
            if !seam_hit {
                let cpst_tables = match effective_mode {
                    3 => {
                        if self.phase3.is_none() {
                            self.phase3 = Some(pano_recipe_studio::phase3::Phase3Stitcher::open(
                                std::path::Path::new(&resolved_paths.root),
                            )?);
                        }
                        let stitch = self
                            .phase3
                            .as_mut()
                            .ok_or_else(|| preview_error("增强拼接未初始化"))?;
                        if self
                            .cached_seam_key
                            .is_none_or(|(clip, frame, mode, _, w, h)| {
                                clip != clip_key
                                    || frame.checked_add(1) != Some(frame_idx)
                                    || mode != 3
                                    || (w, h) != (seam_w, seam_h)
                            })
                        {
                            stitch.reset();
                        }
                        let bank = self
                            .bank
                            .as_mut()
                            .ok_or_else(|| preview_error("缺少接缝缓冲"))?;
                        let image = stitch.stitch(
                            &bank.upper.span(),
                            &bank.lower.span(),
                            options.achromatization,
                        )?;
                        let (dst, stride) = bank.seam.as_mut_slice();
                        for y in 0..seam_h {
                            dst[y * stride..y * stride + seam_w * 4]
                                .copy_from_slice(&image.span().row(y)[..seam_w * 4]);
                        }
                        stitch.take_transition()
                    }
                    2 => {
                        self.run_high_precision_seam(clip_key, frame_idx, options.achromatization)?
                    }
                    1 => self.run_ai_flow_seam(clip_key, frame_idx, options.achromatization)?,
                    _ => {
                        self.run_traditional_flow_seam(
                            clip_key,
                            frame_idx,
                            options.achromatization,
                        )?;
                        None
                    }
                };
                self.cached_cpst_tables = cpst_tables;
                self.cached_seam_key = Some(seam_cache_key);
            }

            let t_b2 = std::time::Instant::now();
            // 5. 上传本帧 6 张 1D CPST 补偿表（未启用时绑定 1×1 占位纹理）
            let apply_cpst = options.achromatization && self.cached_cpst_tables.is_some();
            let mut ext_alpha_ratio = 0.0f32;
            let mut edge_ext_alpha_ratio = 0.0f32;
            let mut factor00 = self.dummy_lut_rgba;
            let mut factor01 = self.dummy_lut_rgba;
            let mut alpha_lut = self.dummy_lut_rg;
            let mut edge_factor00 = self.dummy_lut_rgba;
            let mut edge_factor01 = self.dummy_lut_rgba;
            let mut edge_alpha_lut = self.dummy_lut_rg;

            if apply_cpst {
                if let Some(tables) = self.cached_cpst_tables.as_ref() {
                    let view: ColumnCompensationView<'_> = tables.view();
                    let fw = view.factor_width;
                    let aw = view.alpha_width();
                    let eaw = view.edge_alpha_width();
                    let efw = view.edge_factor_width();
                    let has_alpha = view.has_alpha();
                    let has_edge = view.has_edge();
                    factor00 = Self::upload_cpst_table(
                        &mut self.cache,
                        "preview.cpst.f00",
                        fw,
                        4,
                        &[
                            view.master.luma,
                            view.master.chroma_red,
                            view.master.chroma_blue,
                        ],
                    )?;
                    factor01 = Self::upload_cpst_table(
                        &mut self.cache,
                        "preview.cpst.f01",
                        fw,
                        4,
                        &[
                            view.slave.luma,
                            view.slave.chroma_red,
                            view.slave.chroma_blue,
                        ],
                    )?;
                    let alpha_rows: &[&[f32]] = if has_alpha {
                        &[view.alphas.master, view.alphas.slave]
                    } else {
                        &[]
                    };
                    alpha_lut = Self::upload_cpst_table(
                        &mut self.cache,
                        "preview.cpst.alpha",
                        aw,
                        2,
                        alpha_rows,
                    )?;
                    let em_rows: &[&[f32]] = if has_edge {
                        &[
                            view.edge_master.luma,
                            view.edge_master.chroma_red,
                            view.edge_master.chroma_blue,
                        ]
                    } else {
                        &[]
                    };
                    edge_factor00 = Self::upload_cpst_table(
                        &mut self.cache,
                        "preview.cpst.ef00",
                        efw,
                        4,
                        em_rows,
                    )?;
                    let es_rows: &[&[f32]] = if has_edge {
                        &[
                            view.edge_slave.luma,
                            view.edge_slave.chroma_red,
                            view.edge_slave.chroma_blue,
                        ]
                    } else {
                        &[]
                    };
                    edge_factor01 = Self::upload_cpst_table(
                        &mut self.cache,
                        "preview.cpst.ef01",
                        efw,
                        4,
                        es_rows,
                    )?;
                    let ea_rows: &[&[f32]] = if has_edge {
                        &[
                            view.edge_alphas.master,
                            view.edge_alphas.slave,
                        ]
                    } else {
                        &[]
                    };
                    edge_alpha_lut = Self::upload_cpst_table(
                        &mut self.cache,
                        "preview.cpst.ealpha",
                        eaw,
                        2,
                        ea_rows,
                    )?;
                    let source_h = (seam_w / 2) as f32;
                    ext_alpha_ratio = view.ext_alpha_height as f32 / source_h;
                    edge_ext_alpha_ratio = view.edge_ext_alpha_height as f32 / source_h;
                }
            }

            // 6. 单 Pass 融合出图：Direct-P010 Cylinder + 7 表 CPST + GlobalRotation + Pack RGBA8/RGB8
            let out_byte_len = (out_w as usize) * (out_h as usize) * BPP;
            let borrowed_out = if out_pixels.len() >= out_byte_len {
                // SAFETY: `self.context.device()` 存活，`out_pixels` 至少含 `out_byte_len` 可写字节，
                // 且在同步命令完成前始终存活。
                unsafe {
                    borrow_shared_buffer(
                        self.context.device(),
                        out_pixels.as_ptr().cast::<c_void>(),
                        out_byte_len,
                    )
                }
            } else {
                ptr::null_mut()
            };
            let (out_mtl_buf, fallback_out_ptr) = if !borrowed_out.is_null() {
                (borrowed_out, ptr::null::<u8>())
            } else {
                let buf = self.cache.buffer("preview.out_bytes", out_byte_len)?;
                (buf.buffer, buf.contents.cast::<u8>().cast_const())
            };
            let seam_tex = self
                .bank
                .as_ref()
                .ok_or_else(|| preview_error("seam 缓冲池未就绪"))?
                .seam
                .texture;

            let base_rot = if options.stabilize && options.horizon_correct {
                raw_global_rot
            } else {
                GlobalRotation3::default()
            };
            let matrix = if mode == PreviewMode::Perspective {
                Self::compose_perspective_matrix(base_rot, yaw_rad, options.pitch_deg)
            } else {
                Self::compose_view_global_rotation(base_rot, yaw_rad, options.pitch_deg)
            };

            let aspect = (out_w as f32) / (out_h.max(1) as f32);
            let half_fov = options.fov_deg.clamp(10.0, 175.0).to_radians() * 0.5;
            let tan_y = half_fov.tan();
            let tan_x = tan_y * aspect;
            let rv = matrix.values;
            let fused_mode = match mode {
                PreviewMode::SeamBlend => 1u32,
                PreviewMode::Perspective => {
                    if options.undistort {
                        2u32
                    } else {
                        3u32
                    }
                }
                _ => 0u32,
            };
            let uniforms = PreviewFusedUniforms {
                m_row0: [rv[0], rv[1], rv[2], tan_x],
                m_row1: [rv[3], rv[4], rv[5], tan_y],
                m_row2: [rv[6], rv[7], rv[8], aspect],
                dims_mode: [out_w, out_h, BPP as u32, fused_mode],
                mesh_flags: [
                    mesh_w,
                    mesh_h,
                    u32::from(apply_cpst),
                    u32::from(apply_cpst && effective_mode == 3),
                ],
                stitch_params: [
                    STITCH_WIDTH_RATIO,
                    1.0,
                    ext_alpha_ratio,
                    edge_ext_alpha_ratio,
                ],
                view_params: [half_fov, 0.0, 0.0, 0.0],
                bt709: ycbcr_params,
            };

            let textures = [
                s_luma,
                s_chroma,
                m_luma,
                m_chroma,
                seam_tex,
                factor00,
                factor01,
                alpha_lut,
                edge_factor00,
                edge_factor01,
                edge_alpha_lut,
            ];
            let buffers = [master_uv_buf.buffer, slave_uv_buf.buffer, out_mtl_buf];
            let pipeline = self.context.compute_pipeline("psk_preview_fused_p010")?;
            let batch2 = MetalCommandBatch::create(&self.context, Some("preview fused erp p010"))?;
            batch2.append(
                |cmd| {
                    let dispatch = ComputeDispatch {
                        pipeline,
                        textures: &textures,
                        constants: (&raw const uniforms).cast::<c_void>(),
                        constants_size: size_of::<PreviewFusedUniforms>(),
                        width: out_w as usize,
                        height: out_h as usize,
                        buffers: &buffers,
                    };
                    // SAFETY: 所有纹理、网格缓冲、输出缓冲与管线均存活于本次同步调用内。
                    unsafe { encode_compute(cmd, &dispatch) }
                },
                true,
            )?;

            if !fallback_out_ptr.is_null() {
                // SAFETY: 命令缓冲已完成，`fallback_out_ptr` 包含 `out_byte_len` 字节有效输出。
                let src = unsafe { core::slice::from_raw_parts(fallback_out_ptr, out_byte_len) };
                let copy_len = out_pixels.len().min(out_byte_len);
                out_pixels[..copy_len].copy_from_slice(&src[..copy_len]);
            }
            if profile_enabled() {
                eprintln!(
                    "[studio_preview] frame={frame_idx} mode={effective_mode} seam={seam_w}x{seam_h} cpst={apply_cpst} | input={:.2}ms geom={:.2}ms b1={:.2}ms seam={:.2}ms b2+copy={:.2}ms total={:.2}ms",
                    (t_geom - t_start).as_secs_f64() * 1000.0,
                    (t_b1 - t_geom).as_secs_f64() * 1000.0,
                    (t_seam - t_b1).as_secs_f64() * 1000.0,
                    (t_b2 - t_seam).as_secs_f64() * 1000.0,
                    t_b2.elapsed().as_secs_f64() * 1000.0,
                    t_start.elapsed().as_secs_f64() * 1000.0,
                );
            }
            Ok(())
        }

        fn run_high_precision_seam(
            &mut self,
            clip_key: u64,
            frame_idx: usize,
            achromatization: bool,
        ) -> Result<Option<ColumnCompensationStorage>> {
            let hp = self
                .hp
                .as_mut()
                .ok_or_else(|| preview_error("HighPrecision 模型未就绪"))?;
            let sequential = hp.last_clip_key == clip_key
                && hp.last_frame.is_some_and(|prev| frame_idx == prev + 1);
            if !sequential {
                hp.history.reset();
            }
            hp.last_clip_key = clip_key;
            hp.last_frame = Some(frame_idx);

            let bank = self
                .bank
                .as_mut()
                .ok_or_else(|| preview_error("seam 缓冲池未就绪"))?;
            let (seam_w, seam_h) = (bank.width, bank.height);

            let t0 = std::time::Instant::now();
            // 1. Metal 预处理（2560×256 → 768×96）
            let prep0 = hp.prepare.prepare(bank.upper.span())?;
            let prep1 = hp.prepare.prepare(bank.lower.span())?;
            let t1 = std::time::Instant::now();

            // 2. Core ML ANE 特征提取 + 时序光流
            let features = hp.backbone.predict(&prep0.color, &prep1.color)?;
            let t2 = std::time::Instant::now();
            let flow_inputs = hp.history.prepare(features)?;
            let flows = hp
                .flow
                .predict_views(&prep0.color, &prep1.color, &flow_inputs)?;
            let t3 = std::time::Instant::now();
            let masks = [prep0.mask, prep1.mask];

            // 3. 原生 Metal Warp（直接写页对齐共享缓冲）
            let (wu_slice, wu_stride) = bank.warped_upper.as_mut_slice();
            let (wl_slice, wl_stride) = bank.warped_lower.as_mut_slice();
            let warped_masks = hp.post.warp(
                &[bank.upper.span(), bank.lower.span()],
                &flows,
                &masks,
                [wu_slice, wl_slice],
                [wu_stride, wl_stride],
            )?;
            hp.history.commit(flows)?;
            let t4 = std::time::Instant::now();

            let warped_spans = [bank.warped_upper.span(), bank.warped_lower.span()];
            let (seam_slice, seam_stride) = bank.seam.as_mut_slice();

            // 4. 光度补偿（7 表 CPST）+ 原生 Metal 融合（单命令缓冲零拷贝）
            if achromatization {
                if self.compensation.is_none() {
                    self.compensation = Some(CompensationState::create()?);
                }
                if let Some(comp) = self.compensation.as_mut() {
                    let need_analyze = comp.sync_temporal(clip_key, 2, (seam_w, seam_h), frame_idx);
                    if need_analyze {
                        match comp.session.analyze(&warped_spans[0], &warped_spans[1]) {
                            Ok(analyzed) => {
                                comp.cached_frame = Some(analyzed);
                                comp.last_analyze_frame = Some(frame_idx);
                            }
                            Err(err) => {
                                if profile_enabled() {
                                    eprintln!("[studio_hp] CPST analyze FAILED: {err}");
                                }
                            }
                        }
                    }
                    if let Some(analyzed) = comp.cached_frame.as_ref() {
                        let t5 = std::time::Instant::now();
                        let metal_comp = comp.metal.clone();
                        let params = &analyzed.parameters;
                        hp.post.blend_produced(
                            &warped_spans,
                            &warped_masks,
                            seam_slice,
                            seam_stride,
                            &|consume| {
                                let mut adapter = |ctx: &MetalContext,
                                                   cmd: MetalObject,
                                                   bufs: [MetalObject; 2]| {
                                    consume(ctx, cmd, &bufs)
                                };
                                metal_comp.correct_and_consume(
                                    &warped_spans[0],
                                    &warped_spans[1],
                                    params,
                                    &mut adapter,
                                )
                            },
                        )?;
                        if profile_enabled() {
                            eprintln!(
                                "[studio_hp] prep={:.2}ms backbone={:.2}ms flow={:.2}ms warp={:.2}ms cpst_analyze={:.2}ms(re={need_analyze}) blend={:.2}ms",
                                (t1 - t0).as_secs_f64() * 1000.0,
                                (t2 - t1).as_secs_f64() * 1000.0,
                                (t3 - t2).as_secs_f64() * 1000.0,
                                (t4 - t3).as_secs_f64() * 1000.0,
                                (t5 - t4).as_secs_f64() * 1000.0,
                                t5.elapsed().as_secs_f64() * 1000.0,
                            );
                        }
                        return Ok(Some(analyzed.tables.clone()));
                    }
                }
            }

            hp.post
                .blend(&warped_spans, &warped_masks, seam_slice, seam_stride)?;
            Ok(None)
        }

        fn run_traditional_flow_seam(
            &mut self,
            clip_key: u64,
            frame_idx: usize,
            achromatization: bool,
        ) -> Result<()> {
            if self.traditional.is_none() {
                let metal_blend = make_metal_flow_seam_blending()?;
                self.traditional = Some(TraditionalFlowState {
                    metal_blend,
                    temporal: PisTemporalState::default(),
                    last_frame: None,
                    last_clip_key: 0,
                });
            }
            let trad = self
                .traditional
                .as_mut()
                .ok_or_else(|| preview_error("传统光流状态未就绪"))?;
            let sequential = trad.last_clip_key == clip_key
                && trad.last_frame.is_some_and(|prev| frame_idx == prev + 1);
            if !sequential {
                trad.temporal = PisTemporalState::default();
            }
            trad.last_clip_key = clip_key;
            trad.last_frame = Some(frame_idx);

            let bank = self
                .bank
                .as_mut()
                .ok_or_else(|| preview_error("seam 缓冲池未就绪"))?;
            let upper = bank.upper.span();
            let lower = bank.lower.span();

            let mut blend_guard = trad
                .metal_blend
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let run = |compensate: bool,
                       temporal: &mut PisTemporalState,
                       blender: &mut dyn FlowSeamBlending| {
                let mut opts = FlowStitchOptions {
                    compensate,
                    temporal_state: Some(temporal),
                    accelerated_blend: Some(blender),
                    ..FlowStitchOptions::default()
                };
                stitch_flow_seams(&upper, &lower, &mut opts, None)
            };

            let stitched = match run(achromatization, &mut trad.temporal, &mut *blend_guard) {
                Ok(res) => res,
                Err(_) if achromatization => {
                    trad.temporal = PisTemporalState::default();
                    run(false, &mut trad.temporal, &mut *blend_guard)?
                }
                Err(err) => return Err(err),
            };
            drop(blend_guard);

            let (dst, dst_stride) = bank.seam.as_mut_slice();
            let row_bytes = bank.width * 4;
            let src_span = stitched.seam.span();
            for row in 0..bank.height {
                dst[row * dst_stride..row * dst_stride + row_bytes]
                    .copy_from_slice(&src_span.row(row)[..row_bytes]);
            }
            Ok(())
        }

        fn run_ai_flow_seam(
            &mut self,
            clip_key: u64,
            frame_idx: usize,
            achromatization: bool,
        ) -> Result<Option<ColumnCompensationStorage>> {
            if self.ai_flow.is_none() {
                self.ai_flow = Some(AiFlowState {
                    temporal: AiTemporalState::default(),
                    seam_finder: DynamicSeamFinder::default(),
                    last_frame: None,
                    last_clip_key: 0,
                });
            }
            let ai = self
                .ai_flow
                .as_mut()
                .ok_or_else(|| preview_error("AI 光流状态未就绪"))?;
            let sequential = ai.last_clip_key == clip_key
                && ai.last_frame.is_some_and(|prev| frame_idx == prev + 1);
            if !sequential {
                ai.temporal = AiTemporalState::default();
                ai.seam_finder = DynamicSeamFinder::default();
            }
            ai.last_clip_key = clip_key;
            ai.last_frame = Some(frame_idx);

            let bank = self
                .bank
                .as_mut()
                .ok_or_else(|| preview_error("seam 缓冲池未就绪"))?;
            let (seam_w, seam_h) = (bank.width, bank.height);
            let upper = bank.upper.span();
            let lower = bank.lower.span();

            if achromatization && self.compensation.is_none() {
                self.compensation = Some(CompensationState::create()?);
            }
            let mut captured_tables: Option<ColumnCompensationStorage> = None;
            let stitched = if achromatization {
                if let Some(comp) = self.compensation.as_mut() {
                    comp.sync_temporal(clip_key, 1, (seam_w, seam_h), frame_idx);
                    struct CaptureAnalyzer<'a> {
                        inner: &'a mut AiCompensationSession,
                        tables: &'a mut Option<ColumnCompensationStorage>,
                    }
                    impl AiCompensationAnalyzing for CaptureAnalyzer<'_> {
                        fn analyze(
                            &mut self,
                            first: &ImageSpan<'_>,
                            second: &ImageSpan<'_>,
                        ) -> Result<pano_recipe_studio::ai_compensation::AiCompensationFrame>
                        {
                            let frame = self.inner.analyze(first, second)?;
                            *self.tables = Some(frame.tables.clone());
                            Ok(frame)
                        }
                    }
                    let mut analyzer = CaptureAnalyzer {
                        inner: &mut comp.session,
                        tables: &mut captured_tables,
                    };
                    let mut opts = AiFlowStitchOptions {
                        flow: AiFlowOptions::default(),
                        temporal_state: Some(&mut ai.temporal),
                        seam_finder: Some(&mut ai.seam_finder),
                        compensate: false,
                        column_compensation: Some(&mut analyzer),
                        compensation_device: CompensationDevice::KeepTranslucent,
                        ..AiFlowStitchOptions::default()
                    };
                    stitch_ai_flow_seams(&upper, &lower, &mut opts)?
                } else {
                    let mut opts = AiFlowStitchOptions {
                        flow: AiFlowOptions::default(),
                        temporal_state: Some(&mut ai.temporal),
                        seam_finder: Some(&mut ai.seam_finder),
                        compensate: false,
                        ..AiFlowStitchOptions::default()
                    };
                    stitch_ai_flow_seams(&upper, &lower, &mut opts)?
                }
            } else {
                let mut opts = AiFlowStitchOptions {
                    flow: AiFlowOptions::default(),
                    temporal_state: Some(&mut ai.temporal),
                    seam_finder: Some(&mut ai.seam_finder),
                    compensate: false,
                    ..AiFlowStitchOptions::default()
                };
                stitch_ai_flow_seams(&upper, &lower, &mut opts)?
            };

            let (dst, dst_stride) = bank.seam.as_mut_slice();
            let row_bytes = bank.width * 4;
            let src_span = stitched.seam.span();
            for row in 0..bank.height {
                dst[row * dst_stride..row * dst_stride + row_bytes]
                    .copy_from_slice(&src_span.row(row)[..row_bytes]);
            }
            Ok(captured_tables)
        }
    }

    fn mat3_mul_f64(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
        let mut out = [[0.0_f64; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                out[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
            }
        }
        out
    }

    fn clip_fingerprint(
        calib: &PanoramaCalibration,
        metadata: &VideoMetadata,
        eye_w: usize,
        eye_h: usize,
    ) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325_u64;
        let mut mix = |v: u64| {
            h ^= v;
            h = h.wrapping_mul(0x0100_0000_01b3);
        };
        for b in metadata.product_schema.as_bytes() {
            mix(u64::from(*b));
        }
        mix(eye_w as u64);
        mix(eye_h as u64);
        mix(metadata.imu_frames.len() as u64);
        mix(metadata.clip.imu_sampling_rate.unwrap_or(0) as u64);
        mix(metadata.clip.lro_value.unwrap_or(0) as u64);
        for lens in [&calib.master, &calib.slave] {
            mix(lens.fx.to_bits());
            mix(lens.fy.to_bits());
            mix(lens.cx.to_bits());
            mix(lens.cy.to_bits());
            mix(lens.yaw.to_bits());
            mix(lens.pitch.to_bits());
            mix(lens.roll.to_bits());
        }
        h
    }
}

#[cfg(target_vendor = "apple")]
pub(crate) use apple::StudioPreviewStitcher;
