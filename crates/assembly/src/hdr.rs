// SPDX-License-Identifier: LicenseRef-Proprietary

//! Frame-level SDR to PQ stage between grading and 10-bit packing.

use crate::Machine;
use pano_camera_dji::DisplayTarget;
use pano_contracts::{ColorSpec, ComputeRequest, capabilities};
use pano_core::{Error, ErrorCode, Result, StageId, domain};
use pano_recipe_studio::oq101_graph::OQ101_P010_ENCODE_STAGE;
use pano_runtime::{
    FrameSet, StageBinding, StageGraph, StageInputs, StageOutputs, StageRequirement,
};
use std::{path::Path, sync::Arc};

const HDR: StageId = StageId::new(99);
const KERNEL: &str = "studio.sdr_to_pq";
fn invalid() -> Error {
    Error::new(
        domain::PLATFORM,
        ErrorCode::IncompatibleSurface,
        "HDR 增强需要 Metal RGBA16Float 输入、10-bit PQ 输出",
    )
}

/// Insert HDR after any color LUT and denoiser. Return its two frame bindings.
pub fn insert(
    machine: &mut Machine,
    graph: &mut StageGraph,
    root: &Path,
    working: ColorSpec,
    target: Option<DisplayTarget>,
) -> Result<Vec<(StageId, Arc<dyn StageBinding>)>> {
    register(machine, root, target)?;
    let pack = graph
        .stages
        .iter()
        .position(|s| s.stage == OQ101_P010_ENCODE_STAGE)
        .ok_or_else(invalid)?;
    let source = graph
        .stages
        .get(pack.checked_sub(1).ok_or_else(invalid)?)
        .ok_or_else(invalid)?
        .stage;
    let upstream = graph
        .stages
        .iter_mut()
        .find(|s| s.stage == source)
        .ok_or_else(invalid)?;
    // A preceding LUT still produces its SDR working signal.
    upstream.output.color.primaries = working.primaries;
    upstream.output.color.transfer = working.transfer;
    if let Some(p) = &mut upstream.compute_probe {
        p.output = upstream.output;
    }
    let mut output = upstream.output;
    output.color.primaries = pano_contracts::ColorPrimaries::Bt2020;
    output.color.transfer = target.unwrap_or(DisplayTarget::Pq4000).color().transfer;
    graph.stages[pack].depends_on = vec![HDR];
    graph.stages.insert(
        pack,
        StageRequirement {
            stage: HDR,
            name: "Studio SDR → PQ HDR 增强".into(),
            capability: capabilities::COMPUTE_PROVIDING,
            output,
            output_count: 1,
            output_domain: Some(pano_provider_metal::METAL_DOMAIN),
            requires_acceleration: true,
            depends_on: vec![source],
            compute_probe: Some(ComputeRequest {
                kernel: KERNEL.into(),
                output,
                image_input_count: 1,
                output_count: 1,
                parameter_bytes: 8,
                ..Default::default()
            }),
            ..Default::default()
        },
    );
    Ok(vec![
        (
            HDR,
            Arc::new(Input {
                source,
                pack: false,
            }),
        ),
        (
            OQ101_P010_ENCODE_STAGE,
            Arc::new(Input {
                source: HDR,
                pack: true,
            }),
        ),
    ])
}

struct Input {
    source: StageId,
    pack: bool,
}
impl StageBinding for Input {
    fn bind(&self, frames: &FrameSet, outputs: &StageOutputs) -> Result<StageInputs> {
        let [image] = outputs.of(self.source) else {
            return Err(invalid());
        };
        let d = image.descriptor();
        let parameters = if self.pack {
            pano_recipe_studio::host_compute::P010EncodeKernelParameters {
                width: d.width,
                height: d.height,
            }
            .to_bytes()
        } else {
            frames.id().sequence.to_le_bytes().to_vec()
        };
        Ok(StageInputs {
            images: vec![image.clone()],
            parameters,
            ..Default::default()
        })
    }
}

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
fn register(_: &mut Machine, _: &Path, _: Option<DisplayTarget>) -> Result<()> {
    Err(invalid())
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
use native::register;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod native {
    use super::*;
    use pano_contracts::{
        BufferSurface, ChannelOrder, ComputeProviding, ImageSurface, ResourceLease, SampleType,
        WritableLease, immediate_completion,
    };
    use pano_provider_metal::{METAL_DOMAIN, MetalResourcePool};
    use pano_recipe_studio::hdr::HdrMapper;
    use std::sync::Mutex;

    struct Compute {
        pool: Arc<MetalResourcePool>,
        session: Mutex<(HdrMapper, Option<u64>)>,
    }
    impl ComputeProviding for Compute {
        fn supports(&self, r: &ComputeRequest) -> bool {
            r.kernel == KERNEL
                && r.output.channels == ChannelOrder::Rgba
                && r.output.sample == SampleType::Float16
                && r.output_count == 1
                && r.image_input_count == 1
                && r.buffer_input_count == 0
                && r.parameter_bytes == 8
        }
        fn submit(
            &self,
            r: &ComputeRequest,
            images: &[ImageSurface],
            buffers: &[BufferSurface],
            params: &[u8],
            out: &mut [WritableLease],
        ) -> Result<Vec<ResourceLease>> {
            let ([src], [dst]) = (images, out) else {
                return Err(invalid());
            };
            let (s, d) = (src.descriptor(), &r.output);
            if !self.supports(r)
                || !buffers.is_empty()
                || src.domain() != METAL_DOMAIN
                || dst.descriptor().domain != METAL_DOMAIN
                || (s.width, s.height, s.sample, s.channels)
                    != (d.width, d.height, d.sample, d.channels)
            {
                return Err(invalid());
            }
            let frame = u64::from_le_bytes(params.try_into().map_err(|_| invalid())?);
            src.ready().wait()?;
            let input = self.pool.texture_for(src.lease().descriptor(), 0)?;
            let output = self.pool.texture_for(dst.descriptor(), 0)?;
            let mut state = self.session.lock().map_err(|_| invalid())?;
            if state.1.and_then(|n| n.checked_add(1)) != Some(frame) {
                state.0.reset();
            }
            state.1 = None;
            // SAFETY: pool owns both validated, distinct textures until synchronous completion.
            unsafe {
                state
                    .0
                    .render(input, output, d.width as usize, d.height as usize)?
            };
            state.1 = Some(frame);
            Ok(vec![std::mem::take(dst).publish(immediate_completion())?])
        }
    }
    pub(super) fn register(
        machine: &mut Machine,
        root: &Path,
        target: Option<DisplayTarget>,
    ) -> Result<()> {
        let device = machine.gpu_device().ok_or_else(invalid)?;
        let gpu = machine.gpu_ref().ok_or_else(invalid)?;
        let mut mapper = HdrMapper::with_context(root, gpu.metal.as_ref().ok_or_else(invalid)?)?;
        mapper.set_output_view(target)?;
        let provider = Compute {
            pool: gpu.metal_pool.clone().ok_or_else(invalid)?,
            session: Mutex::new((mapper, None)),
        };
        machine
            .registry()
            .add::<dyn ComputeProviding>(KERNEL, device, Arc::new(provider))
    }
}
