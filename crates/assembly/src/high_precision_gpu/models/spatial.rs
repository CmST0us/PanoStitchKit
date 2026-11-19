// SPDX-License-Identifier: LicenseRef-Proprietary

//! NNFlow's spatial attention treats the timestamp as a batch dimension. Only its
//! new spatial features and their pointwise temporal projections are computed each frame.
//! Temporal attention sees both eyes and all three timestamps.
use super::{invalid, project};
use pano_core::Result;
use pano_provider_nvidia::{MilAttr, MilDType, MilData, MilGraph, MilValue};
use std::collections::BTreeMap;

pub(super) const SPATIAL: &str = "x_9_cast_fp16";
const HISTORY: &str = "concat_features0_9_cast_fp16";
const S8_LATEST: [&str; 2] = ["var_636_cast_fp16", "var_2551_cast_fp16"];

// In the fingerprinted flow graph every use of these two filters is followed
// by a slice of channels 0..2. The other 64 channels have no consumers.
// Keep the source files intact and narrow only these executable projections.
fn project_flow_deltas(graph: &mut MilGraph) -> Result<()> {
    for prefix in ["model_refine_s16_conv3", "model_p_flow_refine_s8_conv3"] {
        let weight = format!("{prefix}_weight_to_fp16");
        let bias = format!("{prefix}_bias_to_fp16");
        for name in [&weight, &bias] {
            let v = graph.values.get_mut(name).ok_or_else(invalid)?;
            if v.shape.first() != Some(&66) {
                return Err(invalid());
            }
            v.shape[0] = 2;
            let Some(MilData::Float(data)) = graph.constants.get_mut(name) else {
                return Err(invalid());
            };
            data.truncate(v.numel());
        }
        for op in &mut graph.ops {
            let v = &mut op.outputs[0];
            if op.kind == "conv"
                && matches!(op.attrs.get("weight"),Some(MilAttr::Ref(n)) if n == &weight)
            {
                v.shape[1] = 2;
                graph.values.insert(v.name.clone(), v.clone());
            }
        }
    }
    Ok(())
}

// Both directions use the same per-eye weights, exchanging only the batch order.
// Their correlation matrices are AᵀB and BᵀA. Each dot product visits the same
// channels in order, so transposing the stored FP16 result retains every rounding.
fn share_correlations(flow: &mut MilGraph) -> Result<()> {
    let perm = MilValue {
        name: "correlation_transpose_axes".into(),
        dtype: MilDType::Int32,
        shape: vec![3],
    };
    flow.constants
        .insert(perm.name.clone(), MilData::Int(vec![0, 2, 1]));
    flow.values.insert(perm.name.clone(), perm.clone());
    for (reverse, forward) in [
        ("var_2643_cast_fp16", "var_728_cast_fp16"),
        ("corr_31_cast_fp16", "corr_7_cast_fp16"),
    ] {
        let op = flow
            .ops
            .iter_mut()
            .find(|op| op.outputs[0].name == reverse)
            .ok_or_else(invalid)?;
        op.kind = "transpose".into();
        op.attrs = BTreeMap::from([
            ("perm".into(), MilAttr::Ref(perm.name.clone())),
            ("x".into(), MilAttr::Ref(forward.into())),
        ]);
    }
    // On each eye pair the attention and the flow lookup consume the same
    // stride-16 product through two equivalent reshapes of the second eye.
    for op in &mut flow.ops {
        for value in op.attrs.values_mut() {
            if let MilAttr::Ref(name) = value {
                match name.as_str() {
                    "corr_1_cast_fp16" => *name = "var_728_cast_fp16".into(),
                    "corr_25_cast_fp16" => *name = "var_2643_cast_fp16".into(),
                    _ => {}
                }
            }
        }
    }
    Ok(())
}

pub(super) const PROJECTIONS: [&str; 4] = [
    "linear_12_cast_fp16",
    "linear_13_cast_fp16",
    "linear_14_cast_fp16",
    "linear_15_cast_fp16",
];

// Everything between the spatial output and the first temporal Q/K/V is pointwise
// in time. Project just the new timestamp, retaining the original linear, split,
// eye swap, weights and FP16 boundaries. Assemble the three slots for attention.
fn cache_projections(fresh: &mut MilGraph, flow: &mut MilGraph) -> Result<()> {
    let start = flow
        .ops
        .iter()
        .position(|op| op.outputs[0].name == HISTORY)
        .ok_or_else(invalid)?;
    let end = flow
        .ops
        .iter()
        .position(|op| op.outputs[0].name == PROJECTIONS[3])
        .ok_or_else(invalid)?;
    for source in flow.ops[start..=end].iter().filter(|op| op.kind != "const") {
        let mut op = source.clone();
        for attr in op.attrs.values() {
            if let MilAttr::Ref(name) = attr
                && let Some(data) = flow.constants.get(name)
            {
                fresh
                    .constants
                    .entry(name.clone())
                    .or_insert_with(|| data.clone());
            }
        }
        for value in &mut op.outputs {
            value.shape = match value.shape.as_slice() {
                [2, 3, 192, 6, 48] => vec![2, 1, 192, 6, 48],
                [2, 576, 288] => vec![2, 192, 288],
                [2, 288, 576] => vec![2, 288, 192],
                [n @ (288 | 576), 3, 192] => vec![*n, 1, 192],
                _ => return Err(invalid()),
            };
            fresh.values.insert(value.name.clone(), value.clone());
        }
        if op.kind == "reshape" {
            fresh.constants.insert(
                op.reference("shape")?.into(),
                MilData::Int(op.outputs[0].shape.iter().map(|&n| n as i64).collect()),
            );
        }
        fresh.ops.push(op);
    }
    fresh.outputs.extend(PROJECTIONS.map(String::from));
    for name in PROJECTIONS {
        let mut slots = Vec::new();
        for t in 0..3 {
            let mut v = fresh.values[name].clone();
            v.name = format!("{name}_{t}");
            slots.push(v.name.clone());
            flow.values.insert(v.name.clone(), v.clone());
            flow.inputs.push(v);
        }
        let op = flow
            .ops
            .iter_mut()
            .find(|op| op.outputs[0].name == name)
            .ok_or_else(invalid)?;
        op.kind = "concat".into();
        op.attrs = BTreeMap::from([
            ("axis".into(), MilAttr::Ref("x_1_axis_0".into())),
            (
                "interleave".into(),
                MilAttr::Ref("input_33_interleave_0".into()),
            ),
            ("values".into(), MilAttr::Refs(slots)),
        ]);
    }
    Ok(())
}

pub(super) fn split(mut flow: MilGraph) -> Result<(MilGraph, MilGraph)> {
    // The source fingerprint fixes these SSA boundaries and the eye/time ordering.
    let mut fresh = project(flow.clone(), &[SPATIAL])?;
    for op in &mut fresh.ops {
        if op.kind == "cast" {
            continue;
        }
        for out in &mut op.outputs {
            if op.kind == "stack" && out.shape == [2, 3, 192, 6, 48] {
                out.shape[1] = 1;
            } else {
                match out.shape.first_mut() {
                    Some(n @ (3 | 6)) => *n /= 3,
                    _ => return Err(invalid()),
                }
            }
            fresh.values.insert(out.name.clone(), out.clone());
        }
        match op.kind.as_str() {
            "stack" => {
                let current = op.references("values")?.pop().ok_or_else(invalid)?;
                op.attrs
                    .insert("values".into(), MilAttr::Refs(vec![current]));
            }
            "reshape" => {
                fresh.constants.insert(
                    op.reference("shape")?.into(),
                    MilData::Int(op.outputs[0].shape.iter().map(|&v| v as i64).collect()),
                );
            }
            "split" => {
                fresh.constants.insert(
                    op.reference("split_sizes")?.into(),
                    MilData::Int(vec![1, 1]),
                );
            }
            _ => {}
        }
    }
    let mut fresh = project(fresh, &[SPATIAL])?;
    cache_projections(&mut fresh, &mut flow)?;
    let mut current = fresh.values[SPATIAL].clone();
    current.name = format!("{SPATIAL}_2");
    flow.values.insert(current.name.clone(), current.clone());
    flow.inputs.push(current);
    // NNBackbone builds the second stride-16 batch by gathering [1, 0] from
    // the first. The two NNFlow attention branches have identical parameters.
    // Spatial and temporal attention commute with exchanging the two eyes:
    // their only cross-batch operation exchanges those same two halves.
    // Keep the full three-timestamp computation, then reverse its eye dimension
    // for the second direction. Both directional flow refinements still run.
    let indices = MilValue {
        name: "reversed_eye_indices".into(),
        dtype: MilDType::Int32,
        shape: vec![2],
    };
    flow.constants
        .insert(indices.name.clone(), MilData::Int(vec![1, 0]));
    flow.values.insert(indices.name.clone(), indices.clone());
    let reverse = flow
        .ops
        .iter_mut()
        .find(|op| op.outputs[0].name == "var_2547_cast_fp16")
        .ok_or_else(invalid)?;
    reverse.kind = "gather".into();
    reverse.attrs = BTreeMap::from([
        ("axis".into(), MilAttr::Ref("var_236_axis_0".into())),
        ("indices".into(), MilAttr::Ref(indices.name)),
        ("x".into(), MilAttr::Ref("var_632_cast_fp16".into())),
    ]);
    for (eye, name) in S8_LATEST.iter().enumerate() {
        // The original stride-8 branch stacks three timestamps, then slices [-1].
        let latest = flow
            .ops
            .iter_mut()
            .find(|op| op.outputs[0].name == *name)
            .ok_or_else(invalid)?;
        latest.kind = "cast".into();
        latest.attrs = BTreeMap::from([
            ("x".into(), MilAttr::Ref(format!("features_s8_0{eye}_2"))),
            (
                "dtype".into(),
                MilAttr::Ref(format!("features_s8_0{eye}_2_to_fp16_dtype_0")),
            ),
        ]);
    }
    share_correlations(&mut flow)?;
    super::temporal::project_latest_query(&mut flow)?;
    let mut flow = project(flow, &["flow_00", "flow_01"])?;
    project_flow_deltas(&mut flow)?;
    Ok((fresh, flow))
}
