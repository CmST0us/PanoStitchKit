// SPDX-License-Identifier: LicenseRef-Proprietary

//! 导出管线 3D LUT / 色彩空间传递函数转换阶段（`D-Log M` / `D-Log` / `HLG` / `.cube`）。
//!
//! 在 `Cylinder` / `GlobalRotation` / `DirectReframe` 产出 `RGBA16Float` 后、`P010` / `NV12`
//! 编码打包前执行三线性插值 3D LUT 映射。未启用 `--color-lut` 时不插入该阶段，零额外开销。

use std::sync::Arc;

use pano_camera_dji::CubeLut3D;
use pano_contracts::{
    BufferSurface, ChannelOrder, ComputeProviding, ComputeRequest, ImageDescriptor, ImageSurface,
    ResourceAccess, ResourceDomainId, ResourceLease, SampleType, WritableLease, capabilities,
    domains, immediate_completion,
};
use pano_core::{Error, ErrorCode, Result, StageId, domain};
use pano_provider_host::parallel_for::parallel_for_rows;
use pano_recipe_studio1211::{
    host_compute::P010EncodeKernelParameters,
    oq101_graph::{
        OQ101_CYLINDER_STAGE, OQ101_DIRECT_REFRAME_STAGE, OQ101_GLOBAL_ROTATION_STAGE,
        OQ101_NV12_ENCODE_STAGE, OQ101_P010_ENCODE_STAGE,
    },
};
use pano_runtime::{FrameSet, StageBinding, StageGraph, StageInputs, StageOutputs, StageRequirement};

use crate::denoise::K_DENOISE_STAGE;
use crate::machine::Machine;

/// 3D LUT 转换阶段 ID。
pub const K_COLOR_LUT_STAGE: StageId = StageId::new(98);
/// 3D LUT 计算 Kernel 名。
pub const K_COLOR_LUT_KERNEL: &str = "studio1211.color_lut_3d";
/// 主机域 3D LUT 提供者注册名。
pub const K_COLOR_LUT_HOST_PROVIDER: &str = "studio1211.host.color_lut_3d";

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

/// 3D LUT 计算提供者。
pub struct ColorLutCompute {
    access: Arc<dyn ResourceAccess>,
    domain: ResourceDomainId,
    lut: Arc<CubeLut3D>,
}

impl ColorLutCompute {
    /// 构造 3D LUT 计算提供者。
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
                    let [ro, go, bo] = lut.sample_trilinear([r, g, b]);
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

/// 向 [`Machine`] 注册主机域的 3D LUT 计算提供者（跨域搬运由 `DomainInterop` 自动协商完成）。
///
/// # Errors
///
/// 当主机资源访问器未就绪或注册冲突时返回错误。
pub fn register_color_lut(machine: &mut Machine, lut: Arc<CubeLut3D>) -> Result<()> {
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
        Arc::new(ColorLutCompute::new(host_access, domains::HOST, lut)),
    )?;
    Ok(())
}

/// 在 `OQ101_P010_ENCODE_STAGE` / `OQ101_NV12_ENCODE_STAGE` 之前插入 3D LUT 阶段。
///
/// # Errors
///
/// 当阶段图中未找到 YUV 编码打包阶段时返回错误。
pub fn insert_color_lut_stage(graph: &mut StageGraph, _require_acceleration: bool) -> Result<()> {
    let Some(pack_idx) = graph.stages.iter().position(|s| {
        s.stage == OQ101_P010_ENCODE_STAGE || s.stage == OQ101_NV12_ENCODE_STAGE
    }) else {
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
    let upstream_desc = graph.stages[pack_idx - 1].output;
    let lut_stage = StageRequirement {
        stage: K_COLOR_LUT_STAGE,
        name: "OQ101 3D LUT 色彩映射".to_owned(),
        capability: capabilities::COMPUTE_PROVIDING,
        output: upstream_desc,
        output_count: 1,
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
    Ok(())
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
