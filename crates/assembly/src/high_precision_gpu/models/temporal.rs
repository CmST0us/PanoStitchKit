// SPDX-License-Identifier: LicenseRef-Proprietary

//! The fingerprinted NNFlow reads only the last query of its final attention layer.
//! Keep all three keys and values, including the other eye and both historical frames.

use super::{invalid, spatial::SPATIAL};
use pano_core::Result;
use pano_provider_nvidia::{MilAttr, MilDType, MilData, MilGraph, MilOp, MilValue};
use std::collections::BTreeMap;

pub(super) fn project_latest_query(flow: &mut MilGraph) -> Result<()> {
    const HISTORY: &str = "b_concat_features0_3_cast_fp16";
    let query = MilValue {
        name: "latest_temporal_query".into(),
        dtype: MilDType::Fp16,
        shape: vec![576, 1, 192],
    };
    let index = MilValue {
        name: "last_time_index".into(),
        dtype: MilDType::Int32,
        shape: vec![1],
    };
    flow.values.insert(index.name.clone(), index.clone());
    flow.constants
        .insert(index.name.clone(), MilData::Int(vec![2]));
    flow.values.insert(query.name.clone(), query.clone());
    let first = flow
        .ops
        .iter()
        .position(|op| op.outputs[0].name == "linear_19_cast_fp16")
        .ok_or_else(invalid)?;
    flow.ops.insert(
        first,
        MilOp {
            kind: "gather".into(),
            outputs: vec![query.clone()],
            attrs: BTreeMap::from([
                ("x".into(), MilAttr::Ref(HISTORY.into())),
                ("axis".into(), MilAttr::Ref("x_1_axis_0".into())),
                ("indices".into(), MilAttr::Ref(index.name)),
            ]),
        },
    );
    for op in &mut flow.ops[first + 1..] {
        let name = &op.outputs[0].name;
        // Constants are retained in the unprojected MIL. The two key/value
        // projections take all historical tokens, including the earlier timestamps.
        if op.kind == "const"
            || matches!(name.as_str(), "linear_20_cast_fp16" | "linear_21_cast_fp16")
        {
            continue;
        }
        if name == "var_632_cast_fp16" {
            op.kind = "add".into();
            op.attrs = BTreeMap::from([
                ("x".into(), MilAttr::Ref(format!("{SPATIAL}_2"))),
                ("y".into(), MilAttr::Ref("x_27_cast_fp16".into())),
            ]);
            return Ok(());
        }
        // These two outputs belong to the original final slice, now bypassed.
        if matches!(
            name.as_str(),
            "var_629_cast_fp16" | "features_s16_1_cast_fp16"
        ) {
            continue;
        }
        for attr in op.attrs.values_mut() {
            match attr {
                MilAttr::Ref(n) if n == HISTORY => n.clone_from(&query.name),
                MilAttr::Refs(ns) => {
                    for n in ns.iter_mut().filter(|n| n.as_str() == HISTORY) {
                        n.clone_from(&query.name);
                    }
                }
                _ => {}
            }
        }
        let shape = match op.outputs[0].shape.as_slice() {
            [576, 3, features] => vec![576, 1, *features],
            [2, 288, 576] => vec![2, 288, 192],
            [2, 576, 288] => vec![2, 192, 288],
            [6, 192, 6, 48] => vec![2, 192, 6, 48],
            _ => return Err(invalid()),
        };
        if op.kind == "reshape" {
            let extent = op.reference("shape")?.to_owned();
            flow.constants.insert(
                extent,
                MilData::Int(shape.iter().map(|&n| n as i64).collect()),
            );
        }
        op.outputs[0].shape = shape;
        flow.values
            .insert(op.outputs[0].name.clone(), op.outputs[0].clone());
    }
    Err(invalid())
}
