// SPDX-License-Identifier: LicenseRef-Proprietary

//! 导出管线 3D LUT / 色彩空间传递函数转换阶段（`D-Log M` / `D-Log` / `HLG` / `.cube`）。
//!
//! 在 `Cylinder` / `GlobalRotation` / `DirectReframe` / `Denoise` 产出 `RGBA16Float` 后执行三线性插值
//! 3D LUT 映射：
//! - Apple 硬件加速路径：[`MetalColorLutCompute`] 在 `METAL_DOMAIN` 原生执行，并支持单 Pass
//!   融合直出 `P010` / `NV12` 双平面编码纹理（零 CPU↔GPU 拷贝、零额外 `RGBA16Float` 中间纹理）；
//! - 跨平台主机回退路径：[`ColorLutCompute`] 在 `domains::HOST` 多线程执行。
//! 未启用 `--color-lut` 时不插入该阶段，零额外开销。

use core::ffi::c_void;
use std::collections::VecDeque;
use std::sync::{Arc, Mutex, PoisonError};

use pano_camera_dji::CubeLut3D;
use pano_contracts::{
    Bt709LimitedParameters, BufferSurface, ChannelOrder, CompletionState, ComputeProviding,
    ComputeRequest, ImageDescriptor, ImageSurface, ResourceAccess, ResourceDomainId, ResourceLease,
    SampleType, WritableLease, bt709_limited_parameters, capabilities, domains,
    immediate_completion, ycbcr_parameters,
};
use pano_core::{Error, ErrorCode, Result, StageId, domain};
use pano_provider_host::parallel_for::parallel_for_rows;
use pano_provider_metal::{
    ComputeDispatch, METAL_DOMAIN, MetalCommandBatch, MetalContext, MetalObject,
    MetalResourceCache, MetalResourcePool, encode_compute, resource_cache::as_bytes,
};
use pano_recipe_studio::{
    host_compute::P010EncodeKernelParameters,
    oq101_graph::{
        OQ101_CYLINDER_STAGE, OQ101_DIRECT_REFRAME_STAGE, OQ101_GLOBAL_ROTATION_STAGE,
        OQ101_NV12_ENCODE_STAGE, OQ101_P010_ENCODE_STAGE,
    },
};
use pano_runtime::{
    FrameSet, StageBinding, StageGraph, StageInputs, StageOutputs, StageRequirement,
};

use crate::denoise::K_DENOISE_STAGE;
use crate::machine::Machine;

/// 3D LUT 转换阶段 ID。
pub const K_COLOR_LUT_STAGE: StageId = StageId::new(98);
/// 3D LUT 计算 Kernel 名。
pub const K_COLOR_LUT_KERNEL: &str = "studio.color_lut_3d";
/// Metal GPU 3D LUT 提供者注册名。
pub const K_COLOR_LUT_METAL_PROVIDER: &str = "studio.metal.color_lut_3d";
/// 主机域 3D LUT 提供者注册名。
pub const K_COLOR_LUT_HOST_PROVIDER: &str = "studio.host.color_lut_3d";

const COLOR_LUT_LIBRARY_NAME: &str = "pano.color_lut";
const COLOR_LUT_RGBA16F_FN: &str = "psk_color_lut_rgba16f";
const COLOR_LUT_YUV_ENCODE_FN: &str = "psk_color_lut_yuv_encode";

const COLOR_LUT_SHADER_SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct P010Parameters {
    float4 ycbcr_to_r;
    float4 ycbcr_to_g;
    float4 ycbcr_to_b;
    float4 rgb_to_y;
    float4 rgb_to_cb;
    float4 rgb_to_cr;
    float4 decode_code;
    float4 encode_code;
    float4 code_limits;
    uint4 storage;
};

struct ColorLutUniforms {
    float4 domain_min;      // xyz = domain_min, w = float(lut_size - 1)
    float4 inv_domain_span; // xyz = 1.0f / (domain_max - domain_min), w = 0.0f
    uint4 lut_info;         // x = lut_size, y = tetrahedral, zw = 0
    P010Parameters p010;
};

inline float psk_lut_dot3(float4 row, float first, float second, float third) {
    return fma(row.z, third, fma(row.y, second, row.x * first));
}

inline float psk_lut_clip_unit(float value) {
    if (isnan(value) || value <= 0.0f) {
        return 0.0f;
    }
    if (value >= 1.0f) {
        return 1.0f;
    }
    return value;
}

inline float psk_lut_unorm_max(uint4 storage) {
    return (storage.z != 0u) ? float(storage.z) : 65535.0f;
}

inline uint psk_lut_quantize_code(
    float value,
    float offset,
    float scale,
    float minimum,
    float maximum
) {
    float code = clamp(fma(value, scale, offset), minimum, maximum);
    return uint(floor(code + 0.5f));
}

inline float psk_lut_pack_unorm(uint code, uint4 storage) {
    uint word = (code & storage.y) << storage.x;
    return float(word) * (1.0f / psk_lut_unorm_max(storage));
}

inline float3 psk_sample_lut_3d(
    float3 rgb,
    constant ColorLutUniforms& u,
    device const float4* table
) {
    uint n = u.lut_info.x;
    uint max_i = n - 1u;
    float3 norm = clamp((rgb - u.domain_min.xyz) * u.inv_domain_span.xyz, 0.0f, 1.0f);
    float3 pos = norm * u.domain_min.w;

    if (u.lut_info.y != 0u) {
        uint3 cell = min(uint3(pos), uint3(n-2u));
        float3 w = pos - float3(cell);
        uint3 order = w.r > w.g ? (w.g > w.b ? uint3(0,1,2) : w.r > w.b ? uint3(0,2,1) : uint3(2,0,1))
                                : (w.r > w.b ? uint3(1,0,2) : w.g > w.b ? uint3(1,2,0) : uint3(2,1,0));
        uint3 stride = uint3(1,n,n*n);
        uint base = (cell.z*n + cell.y)*n + cell.x;
        uint first = base + stride[order.x], second = first + stride[order.y];
        return (1-w[order.x])*table[base].rgb + (w[order.x]-w[order.y])*table[first].rgb
             + (w[order.y]-w[order.z])*table[second].rgb + w[order.z]*table[base+1+n+n*n].rgb;
    }

    float3 fl = floor(pos);
    uint r0 = min(uint(max(fl.x, 0.0f)), max_i);
    uint g0 = min(uint(max(fl.y, 0.0f)), max_i);
    uint b0 = min(uint(max(fl.z, 0.0f)), max_i);
    uint r1 = min(r0 + 1u, max_i);
    uint g1 = min(g0 + 1u, max_i);
    uint b1 = min(b0 + 1u, max_i);

    float fr = pos.x - float(r0);
    float fg = pos.y - float(g0);
    float fb = pos.z - float(b0);

    uint b0n = b0 * n;
    uint b1n = b1 * n;
    float3 c000 = table[(b0n + g0) * n + r0].xyz;
    float3 c100 = table[(b0n + g0) * n + r1].xyz;
    float3 c010 = table[(b0n + g1) * n + r0].xyz;
    float3 c110 = table[(b0n + g1) * n + r1].xyz;
    float3 c001 = table[(b1n + g0) * n + r0].xyz;
    float3 c101 = table[(b1n + g0) * n + r1].xyz;
    float3 c011 = table[(b1n + g1) * n + r0].xyz;
    float3 c111 = table[(b1n + g1) * n + r1].xyz;

    float3 c00 = c000 + (c100 - c000) * fr;
    float3 c10 = c010 + (c110 - c010) * fr;
    float3 c01 = c001 + (c101 - c001) * fr;
    float3 c11 = c011 + (c111 - c011) * fr;
    float3 c0 = c00 + (c10 - c00) * fg;
    float3 c1 = c01 + (c11 - c01) * fg;
    return c0 + (c1 - c0) * fb;
}

kernel void psk_color_lut_rgba16f(
    texture2d<half, access::read> src_rgba [[texture(0)]],
    texture2d<half, access::write> dst_rgba [[texture(1)]],
    constant ColorLutUniforms& u [[buffer(0)]],
    device const float4* lut_table [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= dst_rgba.get_width() || gid.y >= dst_rgba.get_height()) {
        return;
    }
    half4 px = src_rgba.read(gid);
    float3 mapped = psk_sample_lut_3d(float3(float(px.r), float(px.g), float(px.b)), u, lut_table);
    dst_rgba.write(half4(half(mapped.x), half(mapped.y), half(mapped.z), px.a), gid);
}

inline float3 psk_lut_y_cb_cr(
    texture2d<half, access::read> src_rgba,
    uint2 coord,
    constant ColorLutUniforms& u,
    device const float4* lut_table
) {
    half4 px = src_rgba.read(coord);
    float3 mapped = psk_sample_lut_3d(float3(float(px.r), float(px.g), float(px.b)), u, lut_table);
    float r = psk_lut_clip_unit(mapped.x);
    float g = psk_lut_clip_unit(mapped.y);
    float b = psk_lut_clip_unit(mapped.z);
    return float3(
        psk_lut_dot3(u.p010.rgb_to_y, r, g, b),
        psk_lut_dot3(u.p010.rgb_to_cb, r, g, b),
        psk_lut_dot3(u.p010.rgb_to_cr, r, g, b)
    );
}

kernel void psk_color_lut_yuv_encode(
    texture2d<half, access::read> src_rgba [[texture(0)]],
    texture2d<float, access::write> y_plane [[texture(1)]],
    texture2d<float, access::write> cbcr_plane [[texture(2)]],
    constant ColorLutUniforms& u [[buffer(0)]],
    device const float4* lut_table [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= cbcr_plane.get_width() || gid.y >= cbcr_plane.get_height()) {
        return;
    }
    uint2 p00 = gid * 2u;
    uint2 p01 = p00 + uint2(1u, 0u);
    uint2 p10 = p00 + uint2(0u, 1u);
    uint2 p11 = p00 + uint2(1u, 1u);

    float3 c00 = psk_lut_y_cb_cr(src_rgba, p00, u, lut_table);
    float3 c01 = psk_lut_y_cb_cr(src_rgba, p01, u, lut_table);
    float3 c10 = psk_lut_y_cb_cr(src_rgba, p10, u, lut_table);
    float3 c11 = psk_lut_y_cb_cr(src_rgba, p11, u, lut_table);

    uint y00 = psk_lut_quantize_code(
        c00.x, u.p010.encode_code.x, u.p010.encode_code.y,
        u.p010.code_limits.x, u.p010.code_limits.y);
    uint y01 = psk_lut_quantize_code(
        c01.x, u.p010.encode_code.x, u.p010.encode_code.y,
        u.p010.code_limits.x, u.p010.code_limits.y);
    uint y10 = psk_lut_quantize_code(
        c10.x, u.p010.encode_code.x, u.p010.encode_code.y,
        u.p010.code_limits.x, u.p010.code_limits.y);
    uint y11 = psk_lut_quantize_code(
        c11.x, u.p010.encode_code.x, u.p010.encode_code.y,
        u.p010.code_limits.x, u.p010.code_limits.y);

    y_plane.write(float4(psk_lut_pack_unorm(y00, u.p010.storage), 0.0f, 0.0f, 1.0f), p00);
    y_plane.write(float4(psk_lut_pack_unorm(y01, u.p010.storage), 0.0f, 0.0f, 1.0f), p01);
    y_plane.write(float4(psk_lut_pack_unorm(y10, u.p010.storage), 0.0f, 0.0f, 1.0f), p10);
    y_plane.write(float4(psk_lut_pack_unorm(y11, u.p010.storage), 0.0f, 0.0f, 1.0f), p11);

    float cb_average = ((c00.y + c01.y) + (c10.y + c11.y)) * 0.25f;
    float cr_average = ((c00.z + c01.z) + (c10.z + c11.z)) * 0.25f;
    uint cb = psk_lut_quantize_code(
        cb_average, u.p010.encode_code.z, u.p010.encode_code.w,
        u.p010.code_limits.z, u.p010.code_limits.w);
    uint cr = psk_lut_quantize_code(
        cr_average, u.p010.encode_code.z, u.p010.encode_code.w,
        u.p010.code_limits.z, u.p010.code_limits.w);
    cbcr_plane.write(
        float4(
            psk_lut_pack_unorm(cb, u.p010.storage),
            psk_lut_pack_unorm(cr, u.p010.storage),
            0.0f,
            1.0f
        ),
        gid
    );
}
"#;

#[repr(C)]
#[derive(Clone, Copy)]
struct ColorLutUniforms {
    domain_min: [f32; 4],
    inv_domain_span: [f32; 4],
    lut_info: [u32; 4],
    p010: Bt709LimitedParameters,
}

#[inline]
fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1f);
    let mant = u32::from(bits & 0x03ff);
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let val = (mant as f32) * (1.0 / 16_777_216.0);
        return if sign != 0 { -val } else { val };
    }
    if exp == 0x1f {
        return f32::from_bits(sign | 0x7f80_0000 | (mant << 13));
    }
    let f32_exp = (exp + (127 - 15)) << 23;
    f32::from_bits(sign | f32_exp | (mant << 13))
}

#[inline]
fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;
    if exp == 255 {
        if mant != 0 {
            return sign | 0x7e00;
        }
        return sign | 0x7c00;
    }
    let half_exp = exp - 127 + 15;
    if half_exp >= 31 {
        return sign | 0x7c00;
    }
    if half_exp <= 0 {
        if half_exp < -10 {
            return sign;
        }
        let shifted = (mant | 0x0080_0000) >> (1 - half_exp);
        let half_mant = ((shifted + 0x1000) >> 13) as u16;
        return sign | half_mant;
    }
    let rounded = mant + 0x0fff + ((mant >> 13) & 1);
    let carry = (rounded >> 23) as i32;
    let final_exp = half_exp + carry;
    if final_exp >= 31 {
        return sign | 0x7c00;
    }
    sign | ((final_exp as u16) << 10) | (((rounded >> 13) & 0x03ff) as u16)
}

fn is_rgba16f(desc: &ImageDescriptor) -> bool {
    desc.sample == SampleType::Float16
        && desc.channels == ChannelOrder::Rgba
        && desc.bits_per_sample == 16
}

fn is_yuv420_semi_planar(desc: &ImageDescriptor) -> bool {
    desc.channels == ChannelOrder::Yuv420SemiPlanar
        && ((desc.sample == SampleType::Unorm16 && desc.bits_per_sample == 10)
            || (desc.sample == SampleType::Unorm8 && desc.bits_per_sample == 8))
}

struct MetalColorLutInner {
    cache: MetalResourceCache,
    lut_buffer: MetalObject,
    active_batches: VecDeque<Arc<MetalCommandBatch>>,
}

// SAFETY: `lut_buffer` 由同一结构体内的 `cache` 持有保活，且仅在 `inner` 互斥锁内编码进同一 `MetalContext`。
unsafe impl Send for MetalColorLutInner {}

/// Apple Metal 资源域的零拷贝 3D LUT 计算提供者（支持 `RGBA16Float` 输出与单 Pass 融合 `P010`/`NV12` 输出）。
pub struct MetalColorLutCompute {
    ctx: MetalContext,
    pool: Arc<MetalResourcePool>,
    pipe_rgba16f: MetalObject,
    pipe_yuv_encode: MetalObject,
    domain_min: [f32; 4],
    inv_domain_span: [f32; 4],
    lut_info: [u32; 4],
    inner: Mutex<MetalColorLutInner>,
}

// SAFETY: Metal 管线状态只读线程安全；可变资源缓存与在途批次队列均由 `inner` 互斥锁保护。
unsafe impl Send for MetalColorLutCompute {}
// SAFETY: 同上。
unsafe impl Sync for MetalColorLutCompute {}

impl MetalColorLutCompute {
    /// 编译着色器并将 [`CubeLut3D`] 上传为常驻 GPU 缓冲。
    ///
    /// # Errors
    ///
    /// Metal 上下文未就绪、着色器编译失败或 LUT 缓冲分配失败时返回错误。
    pub fn new(ctx: &MetalContext, pool: Arc<MetalResourcePool>, lut: &CubeLut3D) -> Result<Self> {
        if lut.size < 2 || lut.table.len() != lut.size * lut.size * lut.size {
            return Err(Error::new(
                domain::CONTRACTS,
                ErrorCode::InvalidArgument,
                "3D LUT 尺寸与表项数量不匹配",
            ));
        }
        ctx.add_library_from_source(COLOR_LUT_LIBRARY_NAME, COLOR_LUT_SHADER_SOURCE, false)?;
        let pipe_rgba16f =
            ctx.compute_pipeline_in_library(COLOR_LUT_LIBRARY_NAME, COLOR_LUT_RGBA16F_FN)?;
        let pipe_yuv_encode =
            ctx.compute_pipeline_in_library(COLOR_LUT_LIBRARY_NAME, COLOR_LUT_YUV_ENCODE_FN)?;

        let mut flat = Vec::with_capacity(lut.table.len() * 4);
        for &[r, g, b] in &lut.table {
            flat.push(r);
            flat.push(g);
            flat.push(b);
            flat.push(0.0_f32);
        }
        let mut cache = MetalResourceCache::new(ctx);
        let raw_bytes = as_bytes(&flat);
        cache.upload_buffer("lut_3d_table", raw_bytes)?;
        let lut_buffer = cache.buffer("lut_3d_table", raw_bytes.len())?.buffer;

        let span_r = (lut.domain_max[0] - lut.domain_min[0]).max(1.0e-12);
        let span_g = (lut.domain_max[1] - lut.domain_min[1]).max(1.0e-12);
        let span_b = (lut.domain_max[2] - lut.domain_min[2]).max(1.0e-12);

        Ok(Self {
            ctx: ctx.clone(),
            pool,
            pipe_rgba16f,
            pipe_yuv_encode,
            domain_min: [
                lut.domain_min[0],
                lut.domain_min[1],
                lut.domain_min[2],
                (lut.size - 1) as f32,
            ],
            inv_domain_span: [1.0 / span_r, 1.0 / span_g, 1.0 / span_b, 0.0],
            lut_info: [lut.size as u32, u32::from(lut.tetrahedral), 0, 0],
            inner: Mutex::new(MetalColorLutInner {
                cache,
                lut_buffer,
                active_batches: VecDeque::new(),
            }),
        })
    }
}

impl ComputeProviding for MetalColorLutCompute {
    fn supports(&self, request: &ComputeRequest) -> bool {
        request.kernel == K_COLOR_LUT_KERNEL
            && request.image_input_count == 1
            && request.buffer_input_count == 0
            && request.output_count == 1
            && request.parameter_bytes == 0
            && (is_rgba16f(&request.output) || is_yuv420_semi_planar(&request.output))
    }

    fn submit(
        &self,
        request: &ComputeRequest,
        images: &[ImageSurface],
        buffers: &[BufferSurface],
        parameters: &[u8],
        outputs: &mut [WritableLease],
    ) -> Result<Vec<ResourceLease>> {
        if !self.supports(request)
            || images.len() != 1
            || !buffers.is_empty()
            || !parameters.is_empty()
            || outputs.len() != 1
        {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "Metal 3D LUT 阶段输入或输出形状不匹配",
            ));
        }
        let src_img = &images[0];
        let out_lease = &mut outputs[0];
        if !src_img.valid()
            || !is_rgba16f(src_img.descriptor())
            || src_img.domain() != METAL_DOMAIN
            || out_lease.descriptor().domain != METAL_DOMAIN
        {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::IncompatibleSurface,
                "Metal 3D LUT 阶段输入或输出表面格式/资源域不兼容",
            ));
        }

        let width = request.output.width as usize;
        let height = request.output.height as usize;
        if width == 0 || height == 0 {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "Metal 3D LUT 输出尺寸为零",
            ));
        }

        let src_tex = self.pool.texture_for(src_img.lease().descriptor(), 0)?;
        let yuv_mode = is_yuv420_semi_planar(&request.output);
        let (tex1, tex2, p010_params) = if yuv_mode {
            if width % 2 != 0 || height % 2 != 0 {
                return Err(Error::new(
                    domain::PLATFORM,
                    ErrorCode::InvalidArgument,
                    "融合 P010/NV12 输出宽高必须为偶数",
                ));
            }
            let luma = self.pool.texture_for(out_lease.descriptor(), 0)?;
            let chroma = self.pool.texture_for(out_lease.descriptor(), 1)?;
            let params = ycbcr_parameters(request.output.color, request.output.bits_per_sample);
            (luma, chroma, params)
        } else {
            let dst_tex = self.pool.texture_for(out_lease.descriptor(), 0)?;
            (dst_tex, core::ptr::null_mut(), *bt709_limited_parameters())
        };

        let uniforms = ColorLutUniforms {
            domain_min: self.domain_min,
            inv_domain_span: self.inv_domain_span,
            lut_info: self.lut_info,
            p010: p010_params,
        };

        let mut guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        let _keep_cache = &guard.cache;
        let lut_buf = guard.lut_buffer;

        while let Some(front) = guard.active_batches.front() {
            if front.completion().state() != CompletionState::Pending {
                guard.active_batches.pop_front();
            } else {
                break;
            }
        }
        if let Some(prev) = guard.active_batches.back() {
            prev.commit();
        }
        if guard.active_batches.len() >= 4 {
            guard.active_batches.pop_front();
        }

        let encode_into = |cmd: MetalObject| -> Result<()> {
            let bufs = [lut_buf];
            if yuv_mode {
                let texs = [src_tex, tex1, tex2];
                let d = ComputeDispatch {
                    pipeline: self.pipe_yuv_encode,
                    textures: &texs,
                    constants: (&raw const uniforms).cast::<c_void>(),
                    constants_size: core::mem::size_of::<ColorLutUniforms>(),
                    width: width / 2,
                    height: height / 2,
                    buffers: &bufs,
                };
                // SAFETY: `cmd` 存活且未提交；纹理与 `lut_buf` 均由租约与缓存保活。
                unsafe { encode_compute(cmd, &d) }
            } else {
                let texs = [src_tex, tex1];
                let d = ComputeDispatch {
                    pipeline: self.pipe_rgba16f,
                    textures: &texs,
                    constants: (&raw const uniforms).cast::<c_void>(),
                    constants_size: core::mem::size_of::<ColorLutUniforms>(),
                    width,
                    height,
                    buffers: &bufs,
                };
                // SAFETY: `cmd` 存活且未提交；纹理与 `lut_buf` 均由租约与缓存保活。
                unsafe { encode_compute(cmd, &d) }
            }
        };

        let mut attached_batch: Option<Arc<MetalCommandBatch>> = None;
        if let Some(incoming) = self.pool.batch_for(src_img.lease().descriptor()) {
            let appended = incoming.append(encode_into, false)?;
            if appended {
                incoming.hold(src_img.lease().clone());
                attached_batch = Some(incoming);
            }
        }

        let batch = if let Some(batch) = attached_batch {
            batch
        } else {
            src_img.ready().wait()?;
            let fresh = MetalCommandBatch::create(&self.ctx, Some("Metal 3D LUT"))?;
            fresh.append(encode_into, false)?;
            fresh.hold(src_img.lease().clone());
            fresh
        };

        self.pool.attach_batch(out_lease.descriptor(), &batch)?;
        let published = core::mem::take(out_lease).publish(batch.completion())?;
        batch.hold(published.clone());
        guard.active_batches.push_back(batch);
        drop(guard);

        Ok(vec![published])
    }
}

/// 主机域 3D LUT 计算提供者。
pub struct ColorLutCompute {
    access: Arc<dyn ResourceAccess>,
    domain: ResourceDomainId,
    lut: Arc<CubeLut3D>,
}

impl ColorLutCompute {
    /// 构造主机域 3D LUT 计算提供者。
    #[must_use]
    pub fn new(
        access: Arc<dyn ResourceAccess>,
        domain: ResourceDomainId,
        lut: Arc<CubeLut3D>,
    ) -> Self {
        Self {
            access,
            domain,
            lut,
        }
    }
}

impl ComputeProviding for ColorLutCompute {
    fn supports(&self, request: &ComputeRequest) -> bool {
        request.kernel == K_COLOR_LUT_KERNEL
            && request.image_input_count == 1
            && request.buffer_input_count == 0
            && request.output_count == 1
            && request.parameter_bytes == 0
            && is_rgba16f(&request.output)
    }

    fn submit(
        &self,
        request: &ComputeRequest,
        images: &[ImageSurface],
        buffers: &[BufferSurface],
        parameters: &[u8],
        outputs: &mut [WritableLease],
    ) -> Result<Vec<ResourceLease>> {
        if !self.supports(request)
            || images.len() != 1
            || !buffers.is_empty()
            || !parameters.is_empty()
            || outputs.len() != 1
        {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "3D LUT 阶段输入或输出形状不匹配",
            ));
        }
        let src_img = &images[0];
        let out_lease = &mut outputs[0];
        if !src_img.valid()
            || !is_rgba16f(src_img.descriptor())
            || src_img.domain() != self.domain
            || out_lease.descriptor().domain != self.domain
        {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::IncompatibleSurface,
                "3D LUT 阶段输入或输出表面格式/资源域不兼容",
            ));
        }

        let width = request.output.width as usize;
        let height = request.output.height as usize;
        let row_bytes = width.checked_mul(8).ok_or_else(|| {
            Error::new(
                domain::PLATFORM,
                ErrorCode::OutOfBounds,
                "3D LUT 行字节溢出",
            )
        })?;

        let read_view = self.access.map_read(src_img)?;
        let src_plane = read_view.plane(0)?;
        if src_plane.data.is_null() || src_plane.row_stride < row_bytes || height == 0 {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "3D LUT 输入平面无效",
            ));
        }
        let src_stride = src_plane.row_stride;
        let src_extent = src_stride
            .checked_mul(height - 1)
            .and_then(|v| v.checked_add(row_bytes))
            .ok_or_else(|| {
                Error::new(
                    domain::PLATFORM,
                    ErrorCode::OutOfBounds,
                    "3D LUT 输入平面跨度溢出",
                )
            })?;
        // SAFETY: `read_view` 存活期间 `src_plane.data` 覆盖 `src_extent` 只读字节。
        let src_bytes =
            unsafe { core::slice::from_raw_parts(src_plane.data.cast_const(), src_extent) };

        let mut dst_tight = vec![0u8; height * row_bytes];
        let dst_ptr = dst_tight.as_mut_ptr() as usize;
        let lut = Arc::clone(&self.lut);
        parallel_for_rows(height, |row_begin, row_end| {
            for row in row_begin..row_end {
                // SAFETY: 每行 `[row * row_bytes .. (row + 1) * row_bytes]` 互不重叠，由当前分块独占写。
                let dst_row = unsafe {
                    core::slice::from_raw_parts_mut(
                        (dst_ptr as *mut u8).wrapping_add(row * row_bytes),
                        row_bytes,
                    )
                };
                let src_row = &src_bytes[row * src_stride..row * src_stride + row_bytes];
                for (dst_px, src_px) in dst_row.chunks_exact_mut(8).zip(src_row.chunks_exact(8)) {
                    let r = f16_bits_to_f32(u16::from_le_bytes([src_px[0], src_px[1]]));
                    let g = f16_bits_to_f32(u16::from_le_bytes([src_px[2], src_px[3]]));
                    let b = f16_bits_to_f32(u16::from_le_bytes([src_px[4], src_px[5]]));
                    let [ro, go, bo] = lut.sample([r, g, b]);
                    let rb = f32_to_f16_bits(ro).to_le_bytes();
                    let gb = f32_to_f16_bits(go).to_le_bytes();
                    let bb = f32_to_f16_bits(bo).to_le_bytes();
                    dst_px[0] = rb[0];
                    dst_px[1] = rb[1];
                    dst_px[2] = gb[0];
                    dst_px[3] = gb[1];
                    dst_px[4] = bb[0];
                    dst_px[5] = bb[1];
                    dst_px[6] = src_px[6];
                    dst_px[7] = src_px[7];
                }
            }
        });
        drop(read_view);

        {
            let write_view = self.access.map_output(out_lease, &request.output)?;
            let dst_plane = write_view.plane(0)?;
            if dst_plane.data.is_null() || dst_plane.row_stride < row_bytes {
                return Err(Error::new(
                    domain::PLATFORM,
                    ErrorCode::InvalidArgument,
                    "3D LUT 输出平面无效",
                ));
            }
            let dst_stride = dst_plane.row_stride;
            let dst_extent = dst_stride
                .checked_mul(height - 1)
                .and_then(|v| v.checked_add(row_bytes))
                .ok_or_else(|| {
                    Error::new(
                        domain::PLATFORM,
                        ErrorCode::OutOfBounds,
                        "3D LUT 输出平面跨度溢出",
                    )
                })?;
            // SAFETY: `write_view` 独占写租约，`dst_plane.data` 覆盖 `dst_extent` 可写字节。
            let dst_bytes = unsafe { core::slice::from_raw_parts_mut(dst_plane.data, dst_extent) };
            for row in 0..height {
                dst_bytes[row * dst_stride..row * dst_stride + row_bytes]
                    .copy_from_slice(&dst_tight[row * row_bytes..(row + 1) * row_bytes]);
            }
        }

        let published = core::mem::take(out_lease).publish(immediate_completion())?;
        Ok(vec![published])
    }
}

/// 向 [`Machine`] 注册主机域与（当 `enable_gpu == true` 且存在 Metal GPU 时的）Metal GPU 3D LUT 计算提供者，
/// 并返回是否成功激活了零拷贝 Metal GPU 3D LUT 后端。
///
/// # Errors
///
/// 当主机资源访问器未就绪、Metal 着色器编译失败或注册冲突时返回错误。
pub fn register_color_lut(
    machine: &mut Machine,
    lut: Arc<CubeLut3D>,
    enable_gpu: bool,
) -> Result<bool> {
    let host_access = machine.host_access().cloned().ok_or_else(|| {
        Error::new(
            domain::PLATFORM,
            ErrorCode::NotReady,
            "缺少主机资源访问器，无法注册 3D LUT",
        )
    })?;
    let host_dev = machine.host_device();
    machine.registry().add::<dyn ComputeProviding>(
        K_COLOR_LUT_HOST_PROVIDER,
        host_dev,
        Arc::new(ColorLutCompute::new(
            host_access,
            domains::HOST,
            Arc::clone(&lut),
        )),
    )?;

    let mut metal_registered = false;
    if enable_gpu {
        if let (Some(gpu_dev), Some(gpu)) = (machine.gpu_device(), machine.gpu_ref()) {
            if gpu.using_metal {
                if let (Some(ctx), Some(pool)) = (gpu.metal.clone(), gpu.metal_pool.clone()) {
                    let provider = Arc::new(MetalColorLutCompute::new(&ctx, pool, &lut)?);
                    machine.registry().add::<dyn ComputeProviding>(
                        K_COLOR_LUT_METAL_PROVIDER,
                        gpu_dev,
                        provider,
                    )?;
                    metal_registered = true;
                }
            }
        }
    }
    Ok(metal_registered)
}

/// 在 `OQ101_P010_ENCODE_STAGE` / `OQ101_NV12_ENCODE_STAGE` 之前插入 3D LUT 阶段。
///
/// 当 `fuse_yuv_output == true` 时，直接用融合直出 `P010` / `NV12` 的 `K_COLOR_LUT_STAGE`
/// 替换编码打包阶段，省去整幅 `RGBA16Float` 中间纹理读写与独立转码 Pass，并返回 `Ok(true)`。
///
/// # Errors
///
/// 当阶段图中未找到 YUV 编码打包阶段时返回错误。
pub fn insert_color_lut_stage(graph: &mut StageGraph, fuse_yuv_output: bool) -> Result<bool> {
    let Some(pack_idx) = graph
        .stages
        .iter()
        .position(|s| s.stage == OQ101_P010_ENCODE_STAGE || s.stage == OQ101_NV12_ENCODE_STAGE)
    else {
        return Err(Error::new(
            domain::RUNTIME,
            ErrorCode::InvalidArgument,
            "阶段图中缺少 P010/NV12 编码打包阶段，无法插入 3D LUT",
        ));
    };
    if pack_idx == 0 {
        return Err(Error::new(
            domain::RUNTIME,
            ErrorCode::InvalidArgument,
            "P010/NV12 编码打包阶段缺少前置 RGBA16Float 产出阶段",
        ));
    }
    let upstream_stage = graph.stages[pack_idx - 1].stage;
    let mut upstream_desc = graph.stages[pack_idx - 1].output;
    let target_stage = graph.stages[pack_idx].stage;
    let target_desc = graph.stages[pack_idx].output;

    upstream_desc.color.primaries = target_desc.color.primaries;
    upstream_desc.color.transfer = target_desc.color.transfer;

    if fuse_yuv_output {
        let label = if target_stage == OQ101_P010_ENCODE_STAGE {
            "OQ101 3D LUT 色彩映射 → P010"
        } else {
            "OQ101 3D LUT 色彩映射 → NV12"
        };
        graph.stages[pack_idx] = StageRequirement {
            stage: K_COLOR_LUT_STAGE,
            name: label.to_owned(),
            capability: capabilities::COMPUTE_PROVIDING,
            output: target_desc,
            output_count: 1,
            depends_on: vec![upstream_stage],
            compute_probe: Some(ComputeRequest {
                kernel: K_COLOR_LUT_KERNEL.to_owned(),
                output: target_desc,
                output_count: 1,
                image_input_count: 1,
                buffer_input_count: 0,
                parameter_bytes: 0,
            }),
            requires_acceleration: true,
            ..StageRequirement::default()
        };
        return Ok(true);
    }

    let lut_stage = StageRequirement {
        stage: K_COLOR_LUT_STAGE,
        name: "OQ101 3D LUT 色彩映射".to_owned(),
        capability: capabilities::COMPUTE_PROVIDING,
        output: upstream_desc,
        output_count: 1,
        depends_on: vec![upstream_stage],
        compute_probe: Some(ComputeRequest {
            kernel: K_COLOR_LUT_KERNEL.to_owned(),
            output: upstream_desc,
            output_count: 1,
            image_input_count: 1,
            buffer_input_count: 0,
            parameter_bytes: 0,
        }),
        requires_acceleration: false,
        ..StageRequirement::default()
    };
    graph.stages.insert(pack_idx, lut_stage);
    graph.stages[pack_idx + 1].depends_on = vec![K_COLOR_LUT_STAGE];
    Ok(false)
}

/// 读取上游成图（`Denoise` / `DirectReframe` / `GlobalRotation` / `Cylinder`）送入 `K_COLOR_LUT_STAGE` 的绑定。
pub struct ColorLutStageBinding;

impl StageBinding for ColorLutStageBinding {
    fn bind(&self, _frames: &FrameSet, produced: &StageOutputs) -> Result<StageInputs> {
        let denoised = produced.of(K_DENOISE_STAGE);
        let reframed = produced.of(OQ101_DIRECT_REFRAME_STAGE);
        let rotated = produced.of(OQ101_GLOBAL_ROTATION_STAGE);
        let src = if !denoised.is_empty() {
            denoised
        } else if !reframed.is_empty() {
            reframed
        } else if !rotated.is_empty() {
            rotated
        } else {
            produced.of(OQ101_CYLINDER_STAGE)
        };
        let [surface] = src else {
            return Err(Error::new(
                domain::RUNTIME,
                ErrorCode::NotReady,
                "3D LUT 阶段尚未收到上游 RGBA16Float 画面",
            ));
        };
        Ok(StageInputs {
            images: vec![surface.clone()],
            ..StageInputs::default()
        })
    }
}

/// 替代默认 `PackEncodeBinding`，读取 `K_COLOR_LUT_STAGE` 输出打包为 `P010` / `NV12`。
pub struct LutPackEncodeBinding;

impl StageBinding for LutPackEncodeBinding {
    fn bind(&self, _frames: &FrameSet, produced: &StageOutputs) -> Result<StageInputs> {
        let lut_out = produced.of(K_COLOR_LUT_STAGE);
        let [panorama] = lut_out else {
            return Err(Error::new(
                domain::RUNTIME,
                ErrorCode::NotReady,
                "P010/NV12 打包阶段尚未收到 3D LUT 输出画面",
            ));
        };
        let params = P010EncodeKernelParameters {
            width: panorama.descriptor().width,
            height: panorama.descriptor().height,
        };
        Ok(StageInputs {
            images: vec![panorama.clone()],
            parameters: params.to_bytes(),
            ..StageInputs::default()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pano_camera_dji::ColorTransferPreset;
    use pano_contracts::{Access, Rect, ResourceAllocator};

    #[test]
    fn metal_color_lut_matches_host_trilinear_and_supports_fused_p010() -> Result<()> {
        let Ok(machine) = Machine::probe(crate::machine::MachineOptions::default()) else {
            return Ok(());
        };
        let Some(gpu) = machine.gpu_ref() else {
            return Ok(());
        };
        if !gpu.using_metal {
            return Ok(());
        }
        let (Some(ctx), Some(pool), Some(gpu_access), Some(host_access), Some(host_pool)) = (
            gpu.metal.clone(),
            gpu.metal_pool.clone(),
            machine.gpu_access().cloned(),
            machine.host_access().cloned(),
            machine.host_pool().cloned(),
        ) else {
            return Ok(());
        };

        let lut = Arc::new(CubeLut3D::from_preset(
            ColorTransferPreset::DLogMToRec709,
            33,
        )?);
        let metal_lut = MetalColorLutCompute::new(&ctx, Arc::clone(&pool), &lut)?;
        let host_lut = ColorLutCompute::new(Arc::clone(&host_access), domains::HOST, lut);
        let metal_alloc = pano_provider_metal::MetalAllocator::new(Arc::clone(&pool), 0);

        let w = 16u32;
        let h = 8u32;
        let rgba_desc = ImageDescriptor {
            width: w,
            height: h,
            sample: SampleType::Float16,
            channels: ChannelOrder::Rgba,
            bits_per_sample: 16,
            has_alpha: true,
            valid_region: Rect {
                x: 0,
                y: 0,
                width: w,
                height: h,
            },
            ..ImageDescriptor::default()
        };

        let host_in_lease = host_pool.acquire_image(&rgba_desc)?;
        {
            let view = host_access.map_output(&host_in_lease, &rgba_desc)?;
            let plane = view.plane(0)?;
            let stride = plane.row_stride;
            // SAFETY: 独占主机写租约，至少覆盖 `stride * h` 字节。
            let buf =
                unsafe { core::slice::from_raw_parts_mut(plane.data, stride * (h as usize)) };
            for y in 0..h as usize {
                for x in 0..w as usize {
                    let r = f32_to_f16_bits((x as f32) / 15.0).to_le_bytes();
                    let g = f32_to_f16_bits((y as f32) / 7.0).to_le_bytes();
                    let b = f32_to_f16_bits(((x + y) as f32) / 22.0).to_le_bytes();
                    let a = f32_to_f16_bits(1.0).to_le_bytes();
                    let off = y * stride + x * 8;
                    buf[off..off + 2].copy_from_slice(&r);
                    buf[off + 2..off + 4].copy_from_slice(&g);
                    buf[off + 4..off + 6].copy_from_slice(&b);
                    buf[off + 6..off + 8].copy_from_slice(&a);
                }
            }
        }
        let host_in_surf =
            ImageSurface::new(rgba_desc, host_in_lease.publish(immediate_completion())?);

        let req_rgba = ComputeRequest {
            kernel: K_COLOR_LUT_KERNEL.to_owned(),
            output: rgba_desc,
            output_count: 1,
            image_input_count: 1,
            buffer_input_count: 0,
            parameter_bytes: 0,
        };
        let host_out_lease = host_pool.acquire_image(&rgba_desc)?;
        let mut host_outputs = [host_out_lease];
        let host_res =
            host_lut.submit(&req_rgba, &[host_in_surf.clone()], &[], &[], &mut host_outputs)?;
        let host_out_surf = ImageSurface::new(rgba_desc, host_res[0].clone());

        let metal_in_lease = metal_alloc.allocate_image(&rgba_desc, Access::DEVICE_WRITE)?;
        gpu_access.upload_from_host(&host_in_surf, &metal_in_lease, &rgba_desc)?;
        let metal_in_published = metal_in_lease.publish(immediate_completion())?;
        let metal_in_surf = ImageSurface::new(rgba_desc, metal_in_published);

        let metal_out_lease = metal_alloc.allocate_image(&rgba_desc, Access::DEVICE_WRITE)?;
        let mut metal_outputs = [metal_out_lease];
        let metal_res = metal_lut.submit(
            &req_rgba,
            &[metal_in_surf.clone()],
            &[],
            &[],
            &mut metal_outputs,
        )?;
        if let Some(batch) = pool.batch_for(metal_res[0].descriptor()) {
            batch.finish()?;
        }
        let metal_out_surf = ImageSurface::new(rgba_desc, metal_res[0].clone());

        let readback_lease = host_pool.acquire_image(&rgba_desc)?;
        let readback_pub = gpu_access.copy_to_host(&metal_out_surf, &rgba_desc, readback_lease)?;
        let readback_surf = ImageSurface::new(rgba_desc, readback_pub);

        let hv = host_access.map_read(&host_out_surf)?;
        let mv = host_access.map_read(&readback_surf)?;
        let hp = hv.plane(0)?;
        let mp = mv.plane(0)?;
        for y in 0..h as usize {
            // SAFETY: 映射读平面在视图存活期间有效。
            let h_row =
                unsafe { core::slice::from_raw_parts(hp.data.add(y * hp.row_stride), w as usize * 8) };
            // SAFETY: 同上。
            let m_row =
                unsafe { core::slice::from_raw_parts(mp.data.add(y * mp.row_stride), w as usize * 8) };
            for c in 0..(w as usize * 4) {
                let hf = f16_bits_to_f32(u16::from_le_bytes([h_row[c * 2], h_row[c * 2 + 1]]));
                let mf = f16_bits_to_f32(u16::from_le_bytes([m_row[c * 2], m_row[c * 2 + 1]]));
                assert!(
                    (hf - mf).abs() < 1.5e-3,
                    "Metal vs Host LUT mismatch at y={y}, comp={c}: host={hf} metal={mf}"
                );
            }
        }

        // Verify fused P010 output executes cleanly on Metal GPU.
        let p010_desc = ImageDescriptor {
            width: w,
            height: h,
            sample: SampleType::Unorm16,
            channels: ChannelOrder::Yuv420SemiPlanar,
            bits_per_sample: 10,
            valid_region: Rect {
                x: 0,
                y: 0,
                width: w,
                height: h,
            },
            ..ImageDescriptor::default()
        };
        let req_p010 = ComputeRequest {
            kernel: K_COLOR_LUT_KERNEL.to_owned(),
            output: p010_desc,
            output_count: 1,
            image_input_count: 1,
            buffer_input_count: 0,
            parameter_bytes: 0,
        };
        let p010_lease = metal_alloc.allocate_image(&p010_desc, Access::DEVICE_WRITE)?;
        let mut p010_outputs = [p010_lease];
        let p010_res = metal_lut.submit(&req_p010, &[metal_in_surf], &[], &[], &mut p010_outputs)?;
        if let Some(batch) = pool.batch_for(p010_res[0].descriptor()) {
            batch.finish()?;
        }
        p010_res[0].ready().wait()?;
        Ok(())
    }
}
