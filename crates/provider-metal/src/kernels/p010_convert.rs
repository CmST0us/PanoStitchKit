// SPDX-License-Identifier: LicenseRef-Proprietary

//! P010 ↔ `RGBA16Float`（Metal compute 路径）。
//!
//! 数值契约与 GLES 侧同一份——`Bt709LimitedParameters` 既喂这里的 MSL，也喂那边的 GLSL。两条
//! 路径**各自**与自己那侧的旧实现逐位对照，不互相比。
//!
//! ## 求值顺序：写死，但它有多承重是量过的
//!
//! fastMath 在编译选项里关掉，但那只挡住编译器的重排，挡不住"换一种写法"。着色器里显式
//! 写出与 CPU oracle 相同的 FMA 嵌套与 2×2 pairwise 平均顺序
//! （`((c00 + c01) + (c10 + c11)) * 0.25`），与旧实现逐字一致。量化到 10 bit 码值之后两种结合
//! 只有 0.00015% 的块不同，所以对照夹具抓不住它——别把它当成"对照钉住了"的东西。
//!
//! ## 存储格式
//!
//! P010 的有效位在 uint16 的**高** 10 位。Y 平面按 `R16Unorm` 采、`CbCr` 平面按 `RG16Unorm` 采，
//! 读回来是 `word / 65535`，着色器先重建 16 位 word 再右移丢掉低 6 位。

use pano_contracts::{
    Bt709LimitedParameters, ConstP010Image, P010Buffer, Rgba16FloatBuffer, Rgba16FloatSpan,
    bt709_limited_parameters,
};
use pano_core::{ErrorCode, Result, Status};

use super::{command_or_new, get_bytes};
use crate::compute_pass::{ComputeDispatch, encode_compute, encode_compute_concurrent};
use crate::context::MetalContext;
use crate::objc_runtime::{
    AutoreleasePool, MetalObject, PIXEL_FORMAT_RGBA16_FLOAT, platform_error,
};
use crate::render_pass::commit_and_wait;
use crate::resource_cache::{
    MetalResourceCache, STORAGE_MODE_SHARED, TEXTURE_USAGE_SHADER_READ, TEXTURE_USAGE_SHADER_WRITE,
    TextureDescriptor,
};

// 逐字取自旧实现的 kMetalSource，不重打。
const P010_SOURCE: &str = include_str!("../../shaders/p010_convert.metal");

// MTLPixelFormat。Y 平面单通道 16 位归一化，CbCr 双通道。
const PIXEL_FORMAT_R16_UNORM: usize = 20;
const PIXEL_FORMAT_RG16_UNORM: usize = 60;

/// 这个 kernel 自带的着色器源码，逐字取自旧实现。
#[must_use]
pub fn p010_shader_source() -> &'static str {
    P010_SOURCE
}

/// 解码 kernel 名。
pub const P010_DECODE: &str = "psk_p010_decode";
/// 编码 kernel 名。
pub const P010_ENCODE: &str = "psk_p010_encode";

/// 建好两条 compute 管线。重复调用是幂等的。
///
/// # Errors
///
/// 上下文未就绪或管线创建失败时返回错误。
pub fn prepare_p010(context: &MetalContext) -> Status {
    context.compute_pipeline(P010_DECODE)?;
    context.compute_pipeline(P010_ENCODE)?;
    Ok(())
}

/// 一组解码目标。
#[derive(Clone, Copy, Debug)]
pub struct P010DecodeTarget {
    /// 输出：`RGBA16Float`，可写。
    pub rgba: MetalObject,
    /// 输入：`R16Unorm` 的 W×H。
    pub luma: MetalObject,
    /// 输入：`RG16Unorm` 的 (W/2)×(H/2)。
    pub chroma: MetalObject,
}

fn parameters_dispatch<'a>(
    pipeline: MetalObject,
    textures: &'a [MetalObject],
    parameters: &'a Bt709LimitedParameters,
    width: usize,
    height: usize,
) -> ComputeDispatch<'a> {
    ComputeDispatch {
        pipeline,
        textures,
        constants: core::ptr::from_ref(parameters).cast(),
        constants_size: size_of::<Bt709LimitedParameters>(),
        width,
        height,
        buffers: &[],
    }
}

/// P010 两个平面 → `RGBA16Float` 纹理；纹理由调用方拥有并核对。
///
/// # Errors
///
/// 同 [`decode_p010_batch`]。
///
/// # Safety
///
/// 同 [`decode_p010_batch`]。
pub unsafe fn decode_p010_into(
    context: &MetalContext,
    rgba: MetalObject,
    luma: MetalObject,
    chroma: MetalObject,
    width: usize,
    height: usize,
) -> Status {
    let target = P010DecodeTarget { rgba, luma, chroma };
    // SAFETY: 前置条件由调用方保证；自己提交。
    unsafe { decode_p010_batch(context, &[target], width, height, core::ptr::null_mut()) }
}

/// 编码几张彼此独立的面。没有命令缓冲时提交并等待一次；否则只编码，调用方必须保活资源
/// 直到完成。
///
/// # Errors
///
/// 目标为空或有空纹理、尺寸为零、管线或命令缓冲创建失败、GPU 执行失败时返回错误。
///
/// # Safety
///
/// 每个目标的三张纹理为 nil 或格式与 kernel 绑定一致的存活纹理，尺寸覆盖 `width × height`；
/// `command_buffer` 为 nil 或尚未提交的存活命令缓冲。
pub unsafe fn decode_p010_batch(
    context: &MetalContext,
    targets: &[P010DecodeTarget],
    width: usize,
    height: usize,
    command_buffer: MetalObject,
) -> Status {
    // SAFETY: 前置条件由调用方保证。
    unsafe {
        decode_p010_batch_with_parameters(
            context,
            targets,
            bt709_limited_parameters(),
            width,
            height,
            command_buffer,
        )
    }
}

/// 按给定 [`Bt709LimitedParameters`]（支持 BT.709 / BT.2020 NCL / BT.601、Limited / Full、
/// 8-bit NV12 / 10-bit P010）批量解码半平面纹理到 `RGBA16Float`。
///
/// # Errors
///
/// 目标为空或有空纹理、尺寸为零、管线或命令缓冲创建失败、GPU 执行失败时返回错误。
///
/// # Safety
///
/// 同 [`decode_p010_batch`]。
pub unsafe fn decode_p010_batch_with_parameters(
    context: &MetalContext,
    targets: &[P010DecodeTarget],
    parameters: &Bt709LimitedParameters,
    width: usize,
    height: usize,
    command_buffer: MetalObject,
) -> Status {
    if targets.is_empty() || width == 0 || height == 0 {
        return Err(platform_error(
            ErrorCode::InvalidArgument,
            "Empty P010 decode batch",
        ));
    }
    if targets
        .iter()
        .any(|target| target.rgba.is_null() || target.luma.is_null() || target.chroma.is_null())
    {
        return Err(platform_error(
            ErrorCode::InvalidArgument,
            "Invalid P010 decode target",
        ));
    }
    let pipeline = context.compute_pipeline(P010_DECODE)?;
    let _pool = AutoreleasePool::new();
    let command = command_or_new(
        context,
        command_buffer,
        ErrorCode::IoError,
        "无法创建 P010 解码的 command buffer",
    )?;
    // 两眼解码合并进同一个 concurrent encoder：各眼读写的纹理两两不相交（池保证独立写
    // 租约），去掉串行 encoder 之间的 drain 屏障让驱动交错调度，逐像素算术不变。
    let texture_sets: Vec<[MetalObject; 3]> = targets
        .iter()
        .map(|target| [target.luma, target.chroma, target.rgba])
        .collect();
    let dispatches: Vec<ComputeDispatch<'_>> = texture_sets
        .iter()
        .map(|textures| parameters_dispatch(pipeline, textures, parameters, width, height))
        .collect();
    // SAFETY: 命令缓冲存活且未提交；管线来自上下文；纹理由调用方保证且两两不相交；`setBytes`
    // 立即拷贝常量到命令缓冲。
    unsafe { encode_compute_concurrent(command, &dispatches) }?;
    if command_buffer.is_null() {
        // SAFETY: `command` 是本函数取得、尚未提交的命令缓冲。
        unsafe { commit_and_wait(command, "Metal P010 解码") }
    } else {
        Ok(())
    }
}

/// P010 → `RGBA16Float`。上传两个平面、dispatch、读回。
///
/// 便利入口：等价性对照与单步调试用它。流水线使用 [`decode_p010_into`]，将 RGBA 输出保留在
/// Metal 域。
///
/// # Errors
///
/// 输入非法、上传、派发或读回失败时返回错误。
pub fn decode_p010(
    context: &MetalContext,
    cache: &mut MetalResourceCache,
    input: &ConstP010Image<'_>,
) -> Result<Rgba16FloatBuffer> {
    input.validate()?;
    context.compute_pipeline(P010_DECODE)?;
    let width = input.width as usize;
    let height = input.height as usize;

    // SAFETY: `input` 已校验：亮度平面覆盖 `row_stride × (H − 1) + W × 2` 字节。
    let luma = unsafe {
        cache.upload_texture(
            "p010.luma",
            width,
            height,
            PIXEL_FORMAT_R16_UNORM,
            input.luma.data.as_ptr().cast(),
            input.luma.row_stride_bytes,
        )
    }?;
    // 色度按 RG16Unorm 采：每个纹素是一对 Cb/Cr，所以宽高都是一半，而行字节数与亮度相同。
    // 把它按 R16Unorm 上传会让 kernel 把 Cb 当成两个纹素读。
    // SAFETY: `input` 已校验：色度平面覆盖 H/2 行、每行 W × 2 字节。
    let chroma = unsafe {
        cache.upload_texture(
            "p010.chroma",
            width / 2,
            height / 2,
            PIXEL_FORMAT_RG16_UNORM,
            input.chroma.data.as_ptr().cast(),
            input.chroma.row_stride_bytes,
        )
    }?;

    let target = TextureDescriptor {
        width,
        height,
        pixel_format: PIXEL_FORMAT_RGBA16_FLOAT,
        usage: TEXTURE_USAGE_SHADER_READ | TEXTURE_USAGE_SHADER_WRITE,
        storage_mode: STORAGE_MODE_SHARED,
    };
    let rgba = cache.texture("p010.rgba", &target)?;

    // SAFETY: 三张纹理都是缓存刚建出的、格式与 kernel 绑定一致的存活纹理。
    unsafe { decode_p010_into(context, rgba, luma, chroma, width, height) }?;

    let mut image = Rgba16FloatBuffer::allocate(width, height)?;
    // SAFETY: `rgba` 是 shared RGBA16Float，尺寸 W×H；`image` 紧密排列，恰好容纳整幅。
    unsafe {
        get_bytes(
            rgba,
            image.half_bits.as_mut_ptr().cast(),
            image.row_stride,
            width,
            height,
        );
    };
    Ok(image)
}

/// `RGBA16Float` → P010。
///
/// # Errors
///
/// 输入为空或尺寸不是非零偶数、上传、派发或读回失败时返回错误。
pub fn encode_p010(
    context: &MetalContext,
    cache: &mut MetalResourceCache,
    input: &Rgba16FloatSpan<'_>,
) -> Result<P010Buffer> {
    if input.data.is_empty()
        || input.width == 0
        || input.height == 0
        || input.width & 1 != 0
        || input.height & 1 != 0
    {
        return Err(platform_error(
            ErrorCode::InvalidArgument,
            "P010 编码要求非零偶数尺寸的 RGBA16Float 输入",
        ));
    }
    // C++ 直接按指针上传；这里先核对数据覆盖整幅，否则上传会越界读。
    input.validate()?;
    // SAFETY: `input` 已校验：数据覆盖整幅。
    let rgba = unsafe {
        cache.upload_texture(
            "p010.encode.rgba",
            input.width,
            input.height,
            PIXEL_FORMAT_RGBA16_FLOAT,
            input.data.as_ptr().cast(),
            input.row_stride,
        )
    }?;

    let luma_target = TextureDescriptor {
        width: input.width,
        height: input.height,
        pixel_format: PIXEL_FORMAT_R16_UNORM,
        usage: TEXTURE_USAGE_SHADER_READ | TEXTURE_USAGE_SHADER_WRITE,
        storage_mode: STORAGE_MODE_SHARED,
    };
    let luma = cache.texture("p010.encode.luma", &luma_target)?;
    let chroma_target = TextureDescriptor {
        width: input.width / 2,
        height: input.height / 2,
        pixel_format: PIXEL_FORMAT_RG16_UNORM,
        ..luma_target
    };
    let chroma = cache.texture("p010.encode.chroma", &chroma_target)?;

    // SAFETY: 三张纹理都是缓存刚建出的、格式与 kernel 绑定一致的存活纹理；自己提交。
    unsafe {
        encode_p010_into(
            context,
            luma,
            chroma,
            rgba,
            input.width,
            input.height,
            core::ptr::null_mut(),
        )
    }?;

    let _pool = AutoreleasePool::new();
    let width = u32::try_from(input.width)
        .map_err(|_| platform_error(ErrorCode::OutOfBounds, "P010 宽度超出 uint32"))?;
    let height = u32::try_from(input.height)
        .map_err(|_| platform_error(ErrorCode::OutOfBounds, "P010 高度超出 uint32"))?;
    let mut frame = P010Buffer::allocate(width, height)?;
    let row_bytes = input.width * size_of::<u16>();
    // SAFETY: `luma` 是 shared R16Unorm W×H；`frame.luma` 有 W×H 个 u16。
    unsafe {
        get_bytes(
            luma,
            frame.luma.as_mut_ptr().cast(),
            row_bytes,
            input.width,
            input.height,
        );
    };
    // SAFETY: `chroma` 是 shared RG16Unorm (W/2)×(H/2)，每行 W × 2 字节；`frame.chroma` 有
    // W × H/2 个 u16。
    unsafe {
        get_bytes(
            chroma,
            frame.chroma.as_mut_ptr().cast(),
            row_bytes,
            input.width / 2,
            input.height / 2,
        );
    };
    Ok(frame)
}

/// 纹理进纹理出的那一形式。**流水线用这条。**
///
/// 三张纹理由调用方给：`source` 是 `RGBA16Float`，`luma` 是 `R16Unorm` 的 W×H，`chroma` 是
/// `RG16Unorm` 的 (W/2)×(H/2)。尺寸与格式不核对——这一层拿到的是无类型指针，格式只有池知道；
/// 核对由发起方按描述符做。
///
/// # Errors
///
/// 纹理为空、尺寸不是非零偶数、管线或命令缓冲创建失败、GPU 执行失败时返回错误。
///
/// # Safety
///
/// 三张纹理为 nil 或满足上述格式与尺寸的存活纹理；`command_buffer` 为 nil 或尚未提交的存活
/// 命令缓冲。
pub unsafe fn encode_p010_into(
    context: &MetalContext,
    luma: MetalObject,
    chroma: MetalObject,
    source: MetalObject,
    width: usize,
    height: usize,
    command_buffer: MetalObject,
) -> Status {
    // SAFETY: 前置条件由调用方保证。
    unsafe {
        encode_p010_into_with_parameters(
            context,
            luma,
            chroma,
            source,
            bt709_limited_parameters(),
            width,
            height,
            command_buffer,
        )
    }
}

/// 按给定 [`Bt709LimitedParameters`]（支持 BT.709 / BT.2020 NCL / BT.601、Limited / Full、
/// 8-bit NV12 / 10-bit P010）将 `RGBA16Float` 编码为半平面纹理。
///
/// # Errors
///
/// 同 [`encode_p010_into`]。
///
/// # Safety
///
/// 同 [`encode_p010_into`]。
#[expect(
    clippy::too_many_arguments,
    reason = "与 encode_p010_into 保持逐参对应，仅增传色彩参数块"
)]
pub unsafe fn encode_p010_into_with_parameters(
    context: &MetalContext,
    luma: MetalObject,
    chroma: MetalObject,
    source: MetalObject,
    parameters: &Bt709LimitedParameters,
    width: usize,
    height: usize,
    command_buffer: MetalObject,
) -> Status {
    if luma.is_null() || chroma.is_null() || source.is_null() {
        return Err(platform_error(
            ErrorCode::InvalidArgument,
            "P010 编码的三张纹理都不能为空",
        ));
    }
    if width == 0 || height == 0 || width & 1 != 0 || height & 1 != 0 {
        return Err(platform_error(
            ErrorCode::InvalidArgument,
            "P010 编码要求非零偶数尺寸",
        ));
    }
    let pipeline = context.compute_pipeline(P010_ENCODE)?;

    let _pool = AutoreleasePool::new();
    let command = command_or_new(
        context,
        command_buffer,
        ErrorCode::IoError,
        "无法创建 P010 编码的 command buffer",
    )?;
    let textures = [source, luma, chroma];
    // 按色度平面的尺寸派发：kernel 一次处理一个 2×2 块，越界判断也用色度的宽高。按亮度尺寸
    // 派发结果一样，只是白启动四倍的线程——这是性能上的选择，不是正确性上的。
    let dispatch = parameters_dispatch(pipeline, &textures, parameters, width / 2, height / 2);
    // SAFETY: 命令缓冲存活且未提交；管线来自上下文；纹理由调用方保证；`setBytes` 拷贝常量。
    unsafe { encode_compute(command, &dispatch) }?;
    if command_buffer.is_null() {
        // SAFETY: `command` 是本函数取得、尚未提交的命令缓冲。
        unsafe { commit_and_wait(command, "Metal P010 编码") }
    } else {
        Ok(())
    }
}

#[cfg(all(test, target_vendor = "apple"))]
mod metal_compat_tests {
    use super::*;
    use crate::objc_runtime::{PIXEL_FORMAT_RGBA16_FLOAT, region_2d, sel, send};
    use crate::resource_cache::{
        MetalResourceCache, STORAGE_MODE_SHARED, TEXTURE_USAGE_SHADER_READ,
        TEXTURE_USAGE_SHADER_WRITE, TextureDescriptor, as_bytes,
    };
    use pano_contracts::{
        ColorMatrix, ColorPrimaries, ColorRange, ColorSpec, TransferFunction, ycbcr_parameters,
    };
    use pano_core::half::{decode_binary16, encode_binary16};

    const MTL_R8_UNORM: usize = 10;
    const MTL_R16_UNORM: usize = 20;
    const MTL_RG8_UNORM: usize = 30;
    const MTL_RG16_UNORM: usize = 60;

    #[test]
    fn metal_p010_and_nv12_roundtrip_bt709_bt2020_and_full_range() -> Status {
        let context = MetalContext::new();
        context.initialize(p010_shader_source(), false)?;
        prepare_p010(&context)?;
        let mut cache = MetalResourceCache::new(&context);
        let (w, h) = (16_usize, 16_usize);

        let src_rgb = [0.75_f32, 0.35_f32, 0.2_f32];
        let mut src_half = vec![0_u16; w * h * 4];
        for px in src_half.chunks_exact_mut(4) {
            px[0] = encode_binary16(src_rgb[0]);
            px[1] = encode_binary16(src_rgb[1]);
            px[2] = encode_binary16(src_rgb[2]);
            px[3] = encode_binary16(1.0);
        }

        let rgba_desc = TextureDescriptor {
            width: w,
            height: h,
            pixel_format: PIXEL_FORMAT_RGBA16_FLOAT,
            usage: TEXTURE_USAGE_SHADER_READ | TEXTURE_USAGE_SHADER_WRITE,
            storage_mode: STORAGE_MODE_SHARED,
        };
        let src_bytes = as_bytes(&src_half);
        // SAFETY: `src_bytes` 覆盖整幅 16×16 RGBA16Float 像素。
        let src_tex = unsafe {
            cache.upload_texture(
                "compat.src",
                w,
                h,
                PIXEL_FORMAT_RGBA16_FLOAT,
                src_bytes.as_ptr().cast(),
                w * 8,
            )?
        };
        let dst_tex = cache.texture("compat.dst", &rgba_desc)?;

        let cases = [
            (ColorMatrix::Bt709, ColorRange::Limited, 10_u8),
            (ColorMatrix::Bt709, ColorRange::Full, 10_u8),
            (ColorMatrix::Bt2020Ncl, ColorRange::Limited, 10_u8),
            (ColorMatrix::Bt709, ColorRange::Limited, 8_u8),
            (ColorMatrix::Bt709, ColorRange::Full, 8_u8),
            (ColorMatrix::Bt2020Ncl, ColorRange::Limited, 8_u8),
        ];

        for (idx, (matrix, range, bits)) in cases.into_iter().enumerate() {
            let color = ColorSpec {
                primaries: ColorPrimaries::Bt709,
                transfer: TransferFunction::Bt709,
                matrix,
                range,
            };
            let params = ycbcr_parameters(color, bits);
            let (y_fmt, uv_fmt) = if bits == 8 {
                (MTL_R8_UNORM, MTL_RG8_UNORM)
            } else {
                (MTL_R16_UNORM, MTL_RG16_UNORM)
            };
            let y_tex = cache.texture(
                &format!("compat.y.{idx}"),
                &TextureDescriptor {
                    width: w,
                    height: h,
                    pixel_format: y_fmt,
                    usage: TEXTURE_USAGE_SHADER_READ | TEXTURE_USAGE_SHADER_WRITE,
                    storage_mode: STORAGE_MODE_SHARED,
                },
            )?;
            let uv_tex = cache.texture(
                &format!("compat.uv.{idx}"),
                &TextureDescriptor {
                    width: w / 2,
                    height: h / 2,
                    pixel_format: uv_fmt,
                    usage: TEXTURE_USAGE_SHADER_READ | TEXTURE_USAGE_SHADER_WRITE,
                    storage_mode: STORAGE_MODE_SHARED,
                },
            )?;
            // SAFETY: 三张纹理来自同一 MetalContext 缓存，尺寸/格式匹配。
            unsafe {
                encode_p010_into_with_parameters(
                    &context,
                    y_tex,
                    uv_tex,
                    src_tex,
                    &params,
                    w,
                    h,
                    core::ptr::null_mut(),
                )?;
            }
            let target = P010DecodeTarget {
                rgba: dst_tex,
                luma: y_tex,
                chroma: uv_tex,
            };
            // SAFETY: 三张纹理来自同一 MetalContext 缓存，尺寸/格式匹配。
            unsafe {
                decode_p010_batch_with_parameters(
                    &context,
                    &[target],
                    &params,
                    w,
                    h,
                    core::ptr::null_mut(),
                )?;
            }

            let mut out_bytes = vec![0_u8; w * h * 8];
            let region = region_2d(w, h);
            // SAFETY: `dst_tex` 为 w×h RGBA16Float 共享纹理，`out_bytes` 长度精确等于 w*h*8。
            unsafe {
                send::<(), _>(
                    dst_tex,
                    sel!("getBytes:bytesPerRow:fromRegion:mipmapLevel:"),
                    (out_bytes.as_mut_ptr().cast::<core::ffi::c_void>(), w * 8, region, 0_usize),
                );
            }
            let center = ((h / 2) * w + (w / 2)) * 8;
            let r = decode_binary16(u16::from_ne_bytes([out_bytes[center], out_bytes[center + 1]]));
            let g = decode_binary16(u16::from_ne_bytes([out_bytes[center + 2], out_bytes[center + 3]]));
            let b = decode_binary16(u16::from_ne_bytes([out_bytes[center + 4], out_bytes[center + 5]]));
            let tol = if bits == 8 { 0.015 } else { 0.005 };
            assert!(
                (r - src_rgb[0]).abs() <= tol
                    && (g - src_rgb[1]).abs() <= tol
                    && (b - src_rgb[2]).abs() <= tol,
                "Metal roundtrip failed for {matrix:?}/{range:?}/{bits}bit: got [{r},{g},{b}]"
            );
        }
        Ok(())
    }
}
