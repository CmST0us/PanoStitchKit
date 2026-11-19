// SPDX-License-Identifier: LicenseRef-Proprietary
//! GPU bindings and exact execution subgraphs of the four fingerprint-checked models.
mod spatial;
mod temporal;
use pano_core::{Error, ErrorCode, Result, domain};
use pano_provider_nvidia::mil::exec::{BoundMilProgram, MilKernelLibrary, ParallelMilPair};
use pano_provider_nvidia::{CudaContext, DeviceBuffer, MilAttr, MilGraph, MilProgram};
use spatial::{PROJECTIONS, SPATIAL};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

const FEATURES: [(&str, &str); 3] = [
    ("features_s16_00", "features_s16_00_2"),
    ("features_s8_00", "features_s8_00_2"),
    ("features_s8_01", "features_s8_01_2"),
];
fn invalid() -> Error {
    Error::new(
        domain::PLATFORM,
        ErrorCode::InvalidFormat,
        "High precision MIL tensor binding mismatch",
    )
}

// Keep the original low-resolution portion. The exact remaining high-resolution
// operators are fused into the texture kernels, after verifying the model fingerprint.
fn project(mut graph: MilGraph, outputs: &[&str]) -> Result<MilGraph> {
    let mut needed: BTreeSet<_> = outputs.iter().map(|s| s.to_string()).collect();
    if needed.iter().any(|name| !graph.values.contains_key(name)) {
        return Err(invalid());
    }
    graph.ops.reverse();
    // The executor uploads literals from graph.constants. Keeping the const
    // operators would duplicate the weight blobs in every projected branch.
    graph.ops.retain(|op| {
        if op.kind == "const" || !op.outputs.iter().any(|v| needed.contains(&v.name)) {
            return false;
        }
        for attr in op.attrs.values() {
            match attr {
                MilAttr::Ref(n) => {
                    needed.insert(n.clone());
                }
                MilAttr::Refs(ns) => needed.extend(ns.iter().cloned()),
                MilAttr::Data(_) => {}
            }
        }
        true
    });
    graph.ops.reverse();
    graph.inputs.retain(|v| needed.contains(&v.name));
    graph.constants.retain(|n, _| needed.contains(n));
    graph.outputs = outputs.iter().map(|s| s.to_string()).collect();
    Ok(graph)
}

// Expose the checked SSA boundary as an input to downstream subgraphs. All of
// these cuts are single-output operators in the fingerprinted NNFlow program.
fn cut(graph: &mut MilGraph, names: &[&str]) -> Result<()> {
    for &name in names {
        let at = graph
            .ops
            .iter()
            .position(|op| op.outputs.len() == 1 && op.outputs[0].name == name)
            .ok_or_else(invalid)?;
        graph.inputs.push(graph.ops.remove(at).outputs.remove(0));
    }
    Ok(())
}

pub(super) struct Models {
    backbone: BoundMilProgram,
    spatial: BoundMilProgram,
    temporal: BoundMilProgram,
    directions: ParallelMilPair,
    finish_flow: BoundMilProgram,
    warp: BoundMilProgram,
    blend: BoundMilProgram,
    tensors: BTreeMap<String, Arc<DeviceBuffer>>,
    frame: u64,
}
impl Models {
    pub(super) fn new(ctx: &Arc<CudaContext>, root: &str, w: usize, h: usize) -> Result<Self> {
        let [bb, flow, warp, blend] = pano_recipe_highprecision::models::cuda_graphs(root, w, h)?;
        let bb = project(bb, &FEATURES.map(|(name, _)| name))?;
        let (spatial, mut flow) = spatial::split(flow)?;
        let shared = ["var_632_cast_fp16", "var_728_cast_fp16", "corr_7_cast_fp16"];
        let directions = ["flow_00_1_cast_fp16", "flow_01_1_cast_fp16"];
        let temporal = project(flow.clone(), &shared)?;
        cut(&mut flow, &shared)?;
        let forward = project(flow.clone(), &directions[..1])?;
        let reverse = project(flow.clone(), &directions[1..])?;
        cut(&mut flow, &directions)?;
        let finish_flow = project(flow, &["flow_00", "flow_01"])?;
        let warp = project(
            warp,
            &["input_9", "input", "warped_mask_00", "warped_mask_01"],
        )?;
        let blend = project(blend, &["input"])?;
        let kernels = MilKernelLibrary::load(ctx)?;
        let mut tensors = BTreeMap::new();
        let mut bind = |graph: MilGraph, aliases: &[(&str, &str)]| {
            let mut binding = BTreeMap::new();
            for value in graph
                .inputs
                .iter()
                .chain(graph.outputs.iter().map(|n| &graph.values[n]))
            {
                let name = aliases
                    .iter()
                    .find(|(n, _)| *n == value.name)
                    .map_or(value.name.as_str(), |(_, target)| *target);
                if !tensors.contains_key(name) {
                    let buffer = DeviceBuffer::from_host(
                        ctx,
                        &vec![0; value.numel() * value.dtype.bytes()],
                    )?;
                    tensors.insert(name.to_owned(), Arc::new(buffer));
                }
                binding.insert(value.name.clone(), tensors[name].clone());
            }
            MilProgram::load_with_kernels(kernels.clone(), graph, binding)
        };
        let backbone = bind(bb, &FEATURES)?;
        let fresh = [
            SPATIAL,
            PROJECTIONS[0],
            PROJECTIONS[1],
            PROJECTIONS[2],
            PROJECTIONS[3],
        ];
        let destinations = fresh.map(|name| format!("{name}_2"));
        let aliases: Vec<_> = fresh
            .into_iter()
            .zip(destinations.iter().map(String::as_str))
            .collect();
        let spatial = bind(spatial, &aliases)?;
        let temporal = bind(temporal, &[])?;
        let forward = bind(forward, &[])?;
        let reverse = bind(reverse, &[])?;
        let finish_flow = bind(finish_flow, &[])?;
        let warp = bind(
            warp,
            &[
                ("flow_lr_00", "flow_00"),
                ("flow_lr_01", "flow_01"),
                ("input", "grid_1"),
                ("input_9", "grid_0"),
            ],
        )?;
        let blend = bind(blend, &[("input", "blend_mask")])?;
        tensors
            .get("is_first_frame")
            .ok_or_else(invalid)?
            .write(&1f32.to_ne_bytes())?;
        Ok(Self {
            backbone,
            spatial,
            temporal,
            directions: ParallelMilPair::new(forward, reverse)?,
            finish_flow,
            warp,
            blend,
            tensors,
            frame: 0,
        })
    }
    pub(super) fn tensor(&self, name: &str) -> Result<&DeviceBuffer> {
        self.tensors.get(name).map(Arc::as_ref).ok_or_else(invalid)
    }
    pub(super) fn infer_grids(&self) -> Result<()> {
        {
            let _scope = pano_core::profile::ProfileScope::new("hp.backbone");
            self.backbone.enqueue()?;
        }
        {
            let _scope = pano_core::profile::ProfileScope::new("hp.flow");
            self.spatial.enqueue()?;
            if self.frame == 0 {
                for name in PROJECTIONS {
                    let current = self.tensor(&format!("{name}_2"))?;
                    self.tensor(&format!("{name}_0"))?.copy_from(current)?;
                    self.tensor(&format!("{name}_1"))?.copy_from(current)?;
                }
            }
            self.temporal.enqueue()?;
            self.directions.enqueue()?;
            self.finish_flow.enqueue()?;
        }
        let _scope = pano_core::profile::ProfileScope::new("hp.warp_grid");
        self.warp.enqueue()
    }
    pub(super) fn infer_mask(&self) -> Result<()> {
        let _scope = pano_core::profile::ProfileScope::new("hp.blend_mask");
        self.blend.enqueue()
    }
    pub(super) fn commit(&mut self) -> Result<()> {
        for name in PROJECTIONS {
            self.tensor(&format!("{name}_0"))?
                .copy_from(self.tensor(&format!("{name}_1"))?)?;
            self.tensor(&format!("{name}_1"))?
                .copy_from(self.tensor(&format!("{name}_2"))?)?;
        }
        for eye in ["00", "01"] {
            self.tensor(&format!("p_flow_{eye}"))?
                .copy_from(self.tensor(&format!("flow_{eye}"))?)?;
        }
        if self.frame == 0 {
            self.tensor("is_first_frame")?.write(&0f32.to_ne_bytes())?;
        }
        self.frame += 1;
        Ok(())
    }
}
