// SPDX-License-Identifier: LicenseRef-Proprietary

//! `HighPrecision` 的预处理 kernel（[`HighPrecisionHostCompute`]）以及它的 [`StageGraph`]。

use core::ptr;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use pano_contracts::{
    BufferSurface, ChannelOrder, ComputeProviding, ComputeRequest, ImageDescriptor, ImageSurface,
    Rect, ResourceAccess, ResourceDomainId, ResourceLease, SampleType, WritableLease, capabilities,
    immediate_completion,
};
use pano_core::{Error, ErrorCode, Result, StageId, domain};
use pano_provider_host::view_as_span;
use pano_runtime::{StageGraph, StageRequirement};

use crate::prepare::{downsample_pyramid, resize_area};

/// 预处理 kernel 标识。
pub const PREPARE_KERNEL: &str = "highprecision.prepare";

/// 预处理 stage 的稳定标识。
pub const PREPARE_STAGE: StageId = StageId::new(1);

/// [`PREPARE_KERNEL`] 的标量参数块。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct PrepareKernelParameters {
    /// 输出宽度（默认 768）。
    pub output_width: u32,
    /// 输出高度（默认 96）。
    pub output_height: u32,
}

impl Default for PrepareKernelParameters {
    fn default() -> Self {
        Self {
            output_width: 768,
            output_height: 96,
        }
    }
}

impl PrepareKernelParameters {
    /// 参数块字节数（`sizeof(PrepareKernelParameters)`）。
    pub const BYTES: usize = 8;

    /// 编码为本机字节序参数块。
    #[must_use]
    pub fn to_bytes(&self) -> [u8; Self::BYTES] {
        let mut out = [0u8; Self::BYTES];
        out[..4].copy_from_slice(&self.output_width.to_ne_bytes());
        out[4..8].copy_from_slice(&self.output_height.to_ne_bytes());
        out
    }

    /// 从参数块解码。长度不是 [`Self::BYTES`] 时返回 `None`。
    #[must_use]
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() != Self::BYTES {
            return None;
        }
        let mut w = [0u8; 4];
        let mut h = [0u8; 4];
        w.copy_from_slice(&bytes[..4]);
        h.copy_from_slice(&bytes[4..8]);
        Some(Self {
            output_width: u32::from_ne_bytes(w),
            output_height: u32::from_ne_bytes(h),
        })
    }
}

fn is_four_channel8(descriptor: &ImageDescriptor) -> bool {
    descriptor.sample == SampleType::Unorm8
        && descriptor.bits_per_sample == 8
        && matches!(descriptor.channels, ChannelOrder::Bgra | ChannelOrder::Rgba)
}

/// Host 域上的 `HighPrecision` 预处理 [`ComputeProviding`] 实现。
pub struct HighPrecisionHostCompute {
    access: Arc<dyn ResourceAccess>,
    domain: ResourceDomainId,
    dispatches: AtomicUsize,
}

impl core::fmt::Debug for HighPrecisionHostCompute {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("HighPrecisionHostCompute")
            .field("domain", &self.domain)
            .field("dispatches", &self.dispatches)
            .finish_non_exhaustive()
    }
}

impl HighPrecisionHostCompute {
    /// 创建绑定到指定资源域的 [`HighPrecisionHostCompute`]。
    #[must_use]
    pub fn new(access: Arc<dyn ResourceAccess>, domain: ResourceDomainId) -> Self {
        Self {
            access,
            domain,
            dispatches: AtomicUsize::new(0),
        }
    }

    /// 已成功派发的次数。
    #[must_use]
    pub fn dispatch_count(&self) -> usize {
        self.dispatches.load(Ordering::Relaxed)
    }
}

impl ComputeProviding for HighPrecisionHostCompute {
    fn supports(&self, request: &ComputeRequest) -> bool {
        if !request.output.valid() {
            return false;
        }
        if request.kernel != PREPARE_KERNEL {
            return false;
        }
        request.image_input_count == 1
            && request.buffer_input_count == 0
            && request.output_count == 1
            && request.parameter_bytes == PrepareKernelParameters::BYTES
            && is_four_channel8(&request.output)
    }

    fn submit(
        &self,
        request: &ComputeRequest,
        images: &[ImageSurface],
        buffers: &[BufferSurface],
        parameters: &[u8],
        outputs: &mut [WritableLease],
    ) -> Result<Vec<ResourceLease>> {
        if !self.supports(request) {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::Unsupported,
                format!(
                    "HighPrecision 的 host kernel 不支持这次请求：{}",
                    request.kernel
                ),
            ));
        }
        if images.len() != request.image_input_count
            || buffers.len() != request.buffer_input_count
            || parameters.len() != request.parameter_bytes
            || outputs.len() != request.output_count as usize
        {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "提交的输入或输出数量与请求声明不一致",
            ));
        }
        if !images[0].valid() || images[0].domain() != self.domain {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::IncompatibleSurface,
                "输入图像无效或不在本 provider 的资源域上",
            ));
        }
        if !outputs[0].valid() || outputs[0].descriptor().domain != self.domain {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::IncompatibleSurface,
                "输出不在本 provider 的资源域上",
            ));
        }
        if !is_four_channel8(images[0].descriptor()) {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::IncompatibleSurface,
                "HighPrecision 的输入必须是 BGRA8 或 RGBA8",
            ));
        }
        if images[0].descriptor().channels != request.output.channels {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::IncompatibleSurface,
                "输入与输出的通道顺序必须一致",
            ));
        }

        let Some(params) = PrepareKernelParameters::from_bytes(parameters) else {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "参数块长度与 PrepareKernelParameters 不符",
            ));
        };
        if params.output_width != request.output.width
            || params.output_height != request.output.height
        {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "参数块里的输出尺寸与请求的输出描述不一致",
            ));
        }

        let view = self.access.map_read(&images[0])?;
        let span = view_as_span(view.as_ref(), images[0].descriptor())?;

        let pyramid = downsample_pyramid(&span)?;
        let small = resize_area(
            &pyramid.span(),
            params.output_width as usize,
            params.output_height as usize,
        )?;

        {
            let small_span = small.span();
            let target = self.access.map_output(&outputs[0], &request.output)?;
            let target_plane = target.plane(0)?;
            let row_bytes = params.output_width as usize * 4;
            let stride = target_plane.row_stride;
            for row in 0..params.output_height as usize {
                let src = &small_span.row(row)[..row_bytes];
                // SAFETY: `target_plane.data` 指向映射后的可写输出平面，每行至少 `row_bytes` 字节。
                let dst = unsafe { target_plane.data.add(row * stride) };
                // SAFETY: 源与目标不重叠，范围已由 `map_output` 校验。
                unsafe { ptr::copy_nonoverlapping(src.as_ptr(), dst, row_bytes) };
            }
        }

        let lease = core::mem::take(&mut outputs[0]).publish(immediate_completion())?;
        self.dispatches.fetch_add(1, Ordering::Relaxed);
        Ok(vec![lease])
    }
}

/// 构造 `HighPrecision` 预处理的 [`StageGraph`]。
///
/// # Errors
///
/// 当 `output_width` 或 `output_height` 为 0 时返回 [`ErrorCode::InvalidArgument`]。
pub fn build_stage_graph(
    output_width: u32,
    output_height: u32,
    require_acceleration: bool,
) -> Result<StageGraph> {
    if output_width == 0 || output_height == 0 {
        return Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::InvalidArgument,
            "HighPrecision 的输出尺寸不能为零",
        ));
    }
    let output = ImageDescriptor {
        width: output_width,
        height: output_height,
        sample: SampleType::Unorm8,
        channels: ChannelOrder::Bgra,
        bits_per_sample: 8,
        has_alpha: true,
        valid_region: Rect {
            x: 0,
            y: 0,
            width: output_width,
            height: output_height,
        },
        ..ImageDescriptor::default()
    };
    let probe = ComputeRequest {
        kernel: PREPARE_KERNEL.to_owned(),
        image_input_count: 1,
        buffer_input_count: 0,
        parameter_bytes: PrepareKernelParameters::BYTES,
        ..ComputeRequest::default()
    };
    let prepare = StageRequirement {
        stage: PREPARE_STAGE,
        name: "HighPrecision 预处理".to_owned(),
        capability: capabilities::COMPUTE_PROVIDING,
        output,
        output_count: 1,
        requires_acceleration: require_acceleration,
        compute_probe: Some(probe),
        ..StageRequirement::default()
    };
    Ok(StageGraph {
        stages: vec![prepare],
    })
}
