// SPDX-License-Identifier: LicenseRef-Proprietary

//! 在 NVIDIA 机器上验证预热、录制和回放都使用本帧输入。

use std::collections::BTreeMap;
use std::sync::Arc;

use pano_provider_nvidia::{CudaContext, MilAttr, MilDType, MilGraph, MilOp, MilProgram, MilValue};

#[test]
#[ignore = "requires an NVIDIA CUDA driver and GPU"]
fn specialized_convolution_matches_generic() -> pano_core::Result<()> {
    use pano_core::half::encode_binary16;
    use pano_provider_nvidia::{CudaModule, DeviceBuffer};

    let context = Arc::new(CudaContext::initialize(0)?);
    let module = CudaModule::load(&context, include_bytes!("../src/kernels/mil.ptx"))?;
    for half in [false, true] {
        for (groups, stride, dilation) in [(1, 1, 1), (8, 2, 1), (2, 1, 2)] {
            let (channels, height, width) = (8, 9, 13);
            let oh = (height - 1) / stride + 1;
            let ow = (width - 1) / stride + 1;
            let total = channels * oh * ow;
            let make_buffer = |count: i32| {
                let bytes: Vec<u8> = (0..count)
                    .flat_map(|i| {
                        let value = ((i * 17 % 53) as f32 - 26.0) / 32.0;
                        if half {
                            encode_binary16(value).to_le_bytes().to_vec()
                        } else {
                            value.to_le_bytes().to_vec()
                        }
                    })
                    .collect();
                DeviceBuffer::from_host(&context, &bytes)
            };
            let input = make_buffer(channels * height * width)?;
            let weights = make_buffer(channels * (channels / groups) * 9)?;
            let bias = make_buffer(channels)?;
            let output = DeviceBuffer::alloc(&context, total as usize * if half { 2 } else { 4 })?;
            for has_bias in [false, true] {
                for activation in [0, 1, 2] {
                    let mut results = Vec::new();
                    for kernel in ["conv2d", "conv2d_3x3"] {
                        let mut pointers = [
                            input.pointer(),
                            weights.pointer(),
                            if has_bias { bias.pointer() } else { 0 },
                            output.pointer(),
                        ];
                        let mut scalars = [
                            1, channels, height, width, channels, 3, 3, stride, stride, dilation,
                            dilation, dilation, dilation, groups, oh, ow, activation,
                        ];
                        let mut args: Vec<*mut core::ffi::c_void> = pointers
                            .iter_mut()
                            .map(|v| (v as *mut u64).cast())
                            .collect();
                        args.extend(scalars.iter_mut().map(|v| (v as *mut i32).cast()));
                        let suffix = if half { "h" } else { "f" };
                        let function = module.function(&format!("{kernel}_{suffix}"))?;
                        // SAFETY: 四个设备指针与 17 个 i32 按卷积签名排列；缓冲按形状
                        // 足量分配，模块、参数与缓冲存活到同步执行结束。
                        unsafe {
                            function.launch_sync(
                                [(total as u32).div_ceil(256), 1, 1],
                                [256, 1, 1],
                                0,
                                &mut args,
                            )
                        }?;
                        let mut bytes = vec![0; output.bytes()];
                        output.read(&mut bytes)?;
                        results.push(bytes);
                    }
                    assert_eq!(
                        results[0], results[1],
                        "half={half} groups={groups} stride={stride} dilation={dilation} bias={has_bias} activation={activation}"
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA CUDA driver and GPU"]
fn graph_replay_uses_current_inputs() -> pano_core::Result<()> {
    let context = Arc::new(CudaContext::initialize(0)?);
    let input = MilValue {
        name: "x".into(),
        dtype: MilDType::Fp32,
        shape: vec![262_144],
    };
    let output = MilValue {
        name: "y".into(),
        ..input.clone()
    };
    let graph = MilGraph {
        inputs: vec![input.clone()],
        outputs: vec![output.name.clone()],
        values: BTreeMap::from([
            (input.name.clone(), input),
            (output.name.clone(), output.clone()),
        ]),
        constants: BTreeMap::new(),
        ops: vec![MilOp {
            kind: "add".into(),
            outputs: vec![output],
            attrs: BTreeMap::from([
                ("x".into(), MilAttr::Ref("x".into())),
                ("y".into(), MilAttr::Ref("x".into())),
            ]),
        }],
    };
    let program = MilProgram::load(&context, graph)?;
    for frame in 1..=5 {
        // 大块 pageable 上传覆盖默认流与非阻塞计算流之间的依赖。
        let feed: Vec<f32> = (0..262_144)
            .map(|i| (i % 17) as f32 + frame as f32)
            .collect();
        let result = program.run(&[&feed])?;
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].len(), feed.len());
        assert!(
            result[0]
                .iter()
                .zip(&feed)
                .all(|(got, input)| *got == input * 2.0),
            "frame {frame} did not use current input"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA CUDA driver and GPU"]
fn bound_convolution_windows_match_scalar_across_frames() -> pano_core::Result<()> {
    use pano_core::half::encode_binary16;
    use pano_provider_nvidia::{DeviceBuffer, MilData};

    let context = Arc::new(CudaContext::initialize(0)?);
    // Exercise both window widths, the 3x2 patch kernel, border padding, partial output blocks
    // and more than one image per launch.
    for (width, channels, height, dilation_y, inputs, leaky) in [
        (20, 66, 7, 2, 5, false),
        (24, 192, 7, 2, 5, false),
        (20, 66, 12, 1, 5, true),
        (20, 2, 12, 1, 5, false),
        (96, 32, 48, 1, 5, false),
        (20, 96, 12, 1, 212, true),
        (20, 66, 6, 1, 5, true),
    ] {
        let tensor = |name: &str, shape: &[usize]| MilValue {
            name: name.into(),
            dtype: MilDType::Fp16,
            shape: shape.to_vec(),
        };
        let x = tensor("x", &[2, inputs, height, width]);
        let y = tensor("y", &[2, channels, height, width]);
        let w = tensor("weight", &[channels, inputs, 3, 3]);
        let bias = tensor("bias", &[channels]);
        let sampled = |i: usize| ((i * 37 % 97) as f32 - 48.0) / 113.0;
        let mut graph = MilGraph {
            inputs: vec![x.clone()],
            outputs: vec![y.name.clone()],
            values: [&x, &y, &w, &bias]
                .map(|v| (v.name.clone(), v.clone()))
                .into(),
            constants: BTreeMap::from([
                (
                    w.name.clone(),
                    MilData::Float((0..w.numel()).map(sampled).collect()),
                ),
                (
                    bias.name.clone(),
                    MilData::Float((0..bias.numel()).map(sampled).collect()),
                ),
            ]),
            ops: vec![],
        };
        for (name, ints) in [
            ("strides", vec![1, 1]),
            ("dilations", vec![dilation_y, 1]),
            ("groups", vec![1]),
        ] {
            graph.values.insert(
                name.into(),
                MilValue {
                    name: name.into(),
                    dtype: MilDType::Int32,
                    shape: vec![ints.len()],
                },
            );
            graph.constants.insert(name.into(), MilData::Int(ints));
        }
        let mut attrs: BTreeMap<_, _> = ["x", "weight", "bias", "strides", "dilations", "groups"]
            .map(|name| (name.into(), MilAttr::Ref(name.into())))
            .into();
        attrs.insert(
            "pad_type".into(),
            MilAttr::Data(MilData::Str("same".into())),
        );
        graph.ops.push(MilOp {
            kind: "conv".into(),
            outputs: vec![y.clone()],
            attrs,
        });
        let y = if leaky {
            let activation = tensor("activation", &y.shape);
            let alpha = tensor("slope", &[]);
            graph.values.insert(alpha.name.clone(), alpha.clone());
            graph
                .constants
                .insert(alpha.name.clone(), MilData::Float(vec![0.1]));
            graph.ops.push(MilOp {
                kind: "leaky_relu".into(),
                outputs: vec![activation.clone()],
                attrs: [
                    ("x".into(), MilAttr::Ref(y.name)),
                    ("alpha".into(), MilAttr::Ref(alpha.name)),
                ]
                .into(),
            });
            graph.outputs = vec![activation.name.clone()];
            graph
                .values
                .insert(activation.name.clone(), activation.clone());
            activation
        } else {
            y
        };
        let scalar = MilProgram::load(&context, graph.clone())?;
        let input = Arc::new(DeviceBuffer::alloc(&context, x.numel() * 2)?);
        let output = Arc::new(DeviceBuffer::alloc(&context, y.numel() * 2)?);
        let bound = MilProgram::load_bound(
            &context,
            graph,
            [
                (x.name.clone(), input.clone()),
                (y.name.clone(), output.clone()),
            ]
            .into(),
        )?;
        for frame in 0..4 {
            let feed: Vec<_> = (0..x.numel()).map(|i| sampled(i + frame)).collect();
            let as_half_bytes = |values: &[f32]| {
                values
                    .iter()
                    .flat_map(|v| encode_binary16(*v).to_le_bytes())
                    .collect::<Vec<_>>()
            };
            input.write(&as_half_bytes(&feed))?;
            bound.enqueue()?;
            let mut actual = vec![0; output.bytes()];
            output.read(&mut actual)?;
            assert_eq!(actual, as_half_bytes(&scalar.run(&[&feed])?[0]));
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA CUDA driver and GPU"]
fn parallel_branches_rejoin_on_default_stream() -> pano_core::Result<()> {
    use pano_provider_nvidia::{DeviceBuffer, mil::exec::ParallelMilPair};

    let context = Arc::new(CudaContext::initialize(0)?);
    let value = |name: &str| MilValue {
        name: name.to_owned(),
        dtype: MilDType::Fp32,
        shape: vec![262_144],
    };
    let [x, y, left, right, sum] = ["x", "y", "left", "right", "sum"].map(value);
    let mut bindings = BTreeMap::new();
    for v in [&x, &y, &left, &right, &sum] {
        bindings.insert(
            v.name.clone(),
            Arc::new(DeviceBuffer::alloc(&context, v.numel() * 4)?),
        );
    }
    let program = |a: &MilValue, b: &MilValue, out: &MilValue| {
        let values: BTreeMap<_, _> = [a, b, out]
            .into_iter()
            .map(|v| (v.name.clone(), v.clone()))
            .collect();
        let buffers = values
            .keys()
            .map(|n| (n.clone(), bindings[n].clone()))
            .collect();
        let inputs = if a.name == b.name {
            vec![a.clone()]
        } else {
            vec![a.clone(), b.clone()]
        };
        MilProgram::load_bound(
            &context,
            MilGraph {
                inputs,
                outputs: vec![out.name.clone()],
                values,
                constants: BTreeMap::new(),
                ops: vec![MilOp {
                    kind: "add".into(),
                    outputs: vec![out.clone()],
                    attrs: BTreeMap::from([
                        ("x".into(), MilAttr::Ref(a.name.clone())),
                        ("y".into(), MilAttr::Ref(b.name.clone())),
                    ]),
                }],
            },
            buffers,
        )
    };
    assert!(ParallelMilPair::new(program(&x, &x, &left)?, program(&x, &left, &right)?).is_err());
    let branches = ParallelMilPair::new(program(&x, &x, &left)?, program(&x, &y, &right)?)?;
    let join = program(&left, &right, &sum)?;
    let mut actual = vec![0; sum.numel() * 4];
    for frame in 0..5 {
        let a = frame as f32 + 1.0;
        let b = frame as f32 * 3.0;
        bindings["x"].write(&a.to_ne_bytes().repeat(x.numel()))?;
        bindings["y"].write(&b.to_ne_bytes().repeat(y.numel()))?;
        branches.enqueue()?;
        join.enqueue()?;
        bindings["sum"].read(&mut actual)?;
        assert_eq!(actual, (3.0 * a + b).to_ne_bytes().repeat(sum.numel()));
    }
    Ok(())
}
