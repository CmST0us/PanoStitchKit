// SPDX-License-Identifier: LicenseRef-Proprietary
#![allow(clippy::all, clippy::pedantic)]

//! MIL CUDA 执行器对拍工具：解密 `.mlmodelc`、解析 MIL、在 CUDA 上跑，
//! 与 numpy 参考输出（raw f32 文件）比对。
//!
//! 用法：`cargo run -p pano-provider-nvidia --example mil_check -- <模型目录> <参考前缀>`
//! 模型目录下是解密后的 `model.mil` 与 `weights/weight.bin`；
//! 参考文件为 `<前缀>.<输入/输出名>.bin`（密集 f32）。

use std::sync::Arc;

use pano_provider_nvidia::{CudaContext, MilProgram, parse_mil};

fn read_f32(path: &str) -> Vec<f32> {
    let bytes = std::fs::read(path).expect("读参考文件");
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn assert_repeat(first: &[Vec<f32>], next: &[Vec<f32>]) {
    assert_eq!(first.len(), next.len(), "重复执行输出路数不同");
    for (a, b) in first.iter().zip(next) {
        assert_eq!(a.len(), b.len(), "重复执行输出长度不同");
        let mismatch = a
            .iter()
            .zip(b)
            .position(|(x, y)| x.to_bits() != y.to_bits());
        assert!(
            mismatch.is_none(),
            "重复执行结果不同，首个差异下标 {mismatch:?}"
        );
    }
}

fn main() {
    let mut args = std::env::args().skip(1);
    let dir = args.next().expect("模型目录");
    let prefix = args.next().expect("参考前缀");
    let text = std::fs::read_to_string(format!("{dir}/model.mil")).expect("model.mil");
    let blob = std::fs::read(format!("{dir}/weights/weight.bin")).expect("weight.bin");
    let graph = parse_mil(&text, &blob).expect("解析 MIL");
    eprintln!(
        "图：{} 输入 {} 输出 {} 算子",
        graph.inputs.len(),
        graph.outputs.len(),
        graph.ops.len()
    );
    let context = Arc::new(CudaContext::initialize(0).expect("CUDA"));
    let program = MilProgram::load(&context, graph).expect("加载");
    let feeds: Vec<Vec<f32>> = program
        .inputs()
        .iter()
        .map(|v| read_f32(&format!("{prefix}.{}.bin", v.name)))
        .collect();
    let feed_refs: Vec<&[f32]> = feeds.iter().map(Vec::as_slice).collect();
    let start = std::time::Instant::now();
    let first_outputs = program.run(&feed_refs).expect("执行");
    eprintln!("首帧耗时 {:?}", start.elapsed());
    let start = std::time::Instant::now();
    let outputs = program.run(&feed_refs).expect("执行2");
    eprintln!("次帧耗时 {:?}", start.elapsed());
    assert_repeat(&first_outputs, &outputs);
    let start = std::time::Instant::now();
    let outputs = program.run(&feed_refs).expect("执行3");
    eprintln!("三帧耗时（图回放） {:?}", start.elapsed());
    assert_repeat(&first_outputs, &outputs);
    let mut worst = 0.0_f32;
    for (name, got) in program.outputs().iter().zip(&outputs) {
        let want = read_f32(&format!("{prefix}.{name}.bin"));
        assert_eq!(got.len(), want.len(), "{name} 元素数");
        let mut max_abs = 0.0_f32;
        let mut sum_abs = 0.0_f64;
        let mut dot = 0.0_f64;
        let mut ga = 0.0_f64;
        let mut wa = 0.0_f64;
        for (g, w) in got.iter().zip(&want) {
            let d = (g - w).abs();
            max_abs = max_abs.max(d);
            sum_abs += f64::from(d);
            dot += f64::from(*g) * f64::from(*w);
            ga += f64::from(*g) * f64::from(*g);
            wa += f64::from(*w) * f64::from(*w);
        }
        let corr = dot / (ga.sqrt() * wa.sqrt()).max(1e-30);
        eprintln!(
            "{name}: mean_abs={:.6} max_abs={:.6} corr={:.8}",
            sum_abs / got.len() as f64,
            max_abs,
            corr
        );
        worst = worst.max(max_abs);
    }
    eprintln!("worst max_abs = {worst}");
}
