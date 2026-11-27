// SPDX-License-Identifier: LicenseRef-Proprietary

//! 没有 Core ML 但有 NVIDIA GPU 的平台上的这一份：**同一份模型文件，CUDA 执行**。
//!
//! Mac 上 Core ML 跑的是 `.mlmodelc` 里的 MIL 程序与权重；这里把同样的资源解出来
//! （指纹校验与解码器注入与 Apple 路径完全一致），交给
//! [`pano_provider_nvidia::MilProgram`] 在 CUDA 上执行。**图与权重没有任何转换**——
//! 不是 ONNX、不是重新实现的网络，就是那份 `model.mil` 与 `weight.bin`。
//!
//! # 与 Apple 路径的契约一致性
//!
//! - 资源指纹：对**源文件**（`.eng.enc`）校验，先验证再解码，与 Apple 路径同一顺序；
//! - 张量契约：输入路数、元素数、非有限值拦截逐条相同；
//! - 输出：密集行主序 f32（fp16 输出精确展宽），reader 回调拿到的是密集视图。
//!
//! # 数值
//!
//! fp16 张量以 half 存储、float 累加，与 Core ML GPU 路径同一语义；逐算子求值顺序
//! 固定，但驱动 JIT 与 Apple GPU 的指令调度不同，允许最低有效位级别的差异。

use std::cell::Cell;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use pano_core::digest::{sha256, to_hex};
use pano_core::half::decode_binary16;
use pano_core::profile::ProfileScope;
use pano_core::{Error, ErrorCode, Result, domain};
use pano_provider_nvidia::{CudaContext, MilProgram, parse_mil};

use crate::tensor_read::{all_finite, all_finite_f16};
use crate::{CoreMlModelRequest, CoreMlOutputReader, CoreMlOutputView, CoreMlResourceDecoder};

/// 单个资源文件的上限（与 Apple 路径同一值）。
const MAX_RESOURCE_BYTES: u64 = 64 * 1024 * 1024;

fn error(code: ErrorCode, message: impl Into<String>) -> Error {
    Error::new(domain::PLATFORM, code, message)
}

fn failure(message: impl Into<String>) -> Error {
    error(ErrorCode::InvalidFormat, message)
}

/// 一个已加载的模型：MIL 程序 + 输出契约。
pub(crate) struct State {
    program: MilProgram,
    inputs: Vec<crate::CoreMlTensor>,
    outputs: Vec<crate::CoreMlTensor>,
    predictions: Cell<usize>,
}

// SAFETY: MilProgram 内部互斥串行，CUDA 上下文逐次绑定线程；Cell 使本类型不是 Sync，
// 与 Apple 路径的"调用必须串行"契约一致。
unsafe impl Send for State {}

impl core::fmt::Debug for State {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter
            .debug_struct("State")
            .field("inputs", &self.inputs.len())
            .field("outputs", &self.outputs.len())
            .field("predictions", &self.predictions.get())
            .finish_non_exhaustive()
    }
}

pub(crate) fn available() -> bool {
    CudaContext::available()
}

/// 读一个资源：先校验源文件指纹，再交给注入的解码器。与 Apple 路径同一顺序。
fn read_verified(path: &Path, expected: &str, decoder: &CoreMlResourceDecoder) -> Result<Vec<u8>> {
    let shown = path.display();
    let bytes = fs::read(path)
        .map_err(|_| error(ErrorCode::IoError, format!("读不到模型资源：{shown}")))?;
    let length = bytes.len() as u64;
    if length == 0 || length > MAX_RESOURCE_BYTES {
        return Err(failure(format!("模型资源的大小不合理：{shown}")));
    }
    if !expected.is_empty() && to_hex(&sha256(&bytes)) != expected {
        return Err(failure(format!("模型资源的指纹不认识：{shown}")));
    }
    decoder(&bytes)
}

pub(crate) fn open(request: &CoreMlModelRequest, decoder: &CoreMlResourceDecoder) -> Result<State> {
    let context = Arc::new(CudaContext::initialize(0).map_err(|e| {
        error(
            ErrorCode::Unsupported,
            format!("CUDA 不可用：{}", e.message()),
        )
    })?);
    let program = MilProgram::load(&context, load_graph(request, decoder)?)?;
    Ok(State {
        program,
        inputs: request.inputs.clone(),
        outputs: request.outputs.clone(),
        predictions: Cell::new(0),
    })
}

pub(crate) fn open_compiled_dir(
    _model_dir: &Path,
    _inputs: &[crate::CoreMlTensor],
    _outputs: &[crate::CoreMlTensor],
    _units: crate::CoreMlComputeUnits,
) -> Result<State> {
    Err(error(
        ErrorCode::Unsupported,
        "直接加载 .mlmodelc 目录仅在 Apple Core ML 平台可用",
    ))
}

/// Load and validate the original MIL program and the SHA-256 fingerprints of its resources.
/// # Errors
/// Returns resource, parsing or model contract errors.
pub fn load_graph(
    request: &CoreMlModelRequest,
    decoder: &CoreMlResourceDecoder,
) -> Result<pano_provider_nvidia::MilGraph> {
    if request.directory.is_empty() || !Path::new(&request.directory).is_absolute() {
        return Err(error(ErrorCode::InvalidArgument, "模型目录必须是绝对路径"));
    }
    if request.package_name.is_empty()
        || request.resources.is_empty()
        || request.inputs.is_empty()
        || request.outputs.is_empty()
    {
        return Err(error(
            ErrorCode::InvalidArgument,
            "模型请求缺少包名、资源列表或张量契约",
        ));
    }
    let directory = Path::new(&request.directory);
    let mut mil_text: Option<Vec<u8>> = None;
    let mut weight_blob: Option<Vec<u8>> = None;
    for resource in &request.resources {
        // MIL 执行只需要图与权重；analytics / metadata / coremldata 是 Core ML 装载
        // 器的元数据，这里仍然校验指纹（资源完整性），但不参与执行。
        let source = directory.join(format!("{}.eng.enc", resource.path));
        let bytes = read_verified(&source, &resource.sha256, decoder)?;
        match resource.path.as_str() {
            "model.mil" => mil_text = Some(bytes),
            "weights/weight.bin" => weight_blob = Some(bytes),
            _ => {}
        }
    }
    let mil_text = mil_text.ok_or_else(|| failure("资源列表里没有 model.mil"))?;
    let weight_blob = weight_blob.ok_or_else(|| failure("资源列表里没有 weights/weight.bin"))?;
    let text = core::str::from_utf8(&mil_text).map_err(|_| failure("model.mil 不是 UTF-8 文本"))?;
    let graph = parse_mil(text, &weight_blob)?;
    // 契约核对：图的输入/输出名字与形状必须与声明一致。**按名字匹配**——
    // Core ML 的描述字典按字母序，与 MIL 的函数签名顺序不同。
    if graph.inputs.len() != request.inputs.len() || graph.outputs.len() != request.outputs.len() {
        return Err(failure("模型的输入/输出路数与声明的契约不符"));
    }
    for tensor in &request.inputs {
        let value = graph
            .inputs
            .iter()
            .find(|v| v.name == tensor.name)
            .ok_or_else(|| failure(format!("模型没有输入 {}", tensor.name)))?;
        if value.shape != tensor.shape {
            return Err(failure(format!("模型输入契约不符：{}", tensor.name)));
        }
    }
    for tensor in &request.outputs {
        let value = graph
            .values
            .get(&tensor.name)
            .ok_or_else(|| failure(format!("模型输出 {} 没有定义", tensor.name)))?;
        if value.shape != tensor.shape {
            return Err(failure(format!("模型输出契约不符：{}", tensor.name)));
        }
    }
    Ok(graph)
}

pub(crate) fn predict(
    state: &State,
    inputs: &[&[f32]],
    reader: Option<&CoreMlOutputReader>,
) -> Result<Vec<Vec<f32>>> {
    let _profile = ProfileScope::new("coreml.cuda.predict");
    if inputs.len() != state.inputs.len() {
        return Err(error(
            ErrorCode::InvalidArgument,
            "提交的输入路数与模型声明的不一致",
        ));
    }
    for (tensor, input) in state.inputs.iter().zip(inputs) {
        if tensor.data_type != crate::CoreMlDataType::Float32 {
            return Err(error(
                ErrorCode::Unsupported,
                format!("输入只接 float32 的模型张量：{}", tensor.name),
            ));
        }
        if tensor.element_count() != Some(input.len()) {
            return Err(error(
                ErrorCode::InvalidArgument,
                format!("输入张量的元素数与声明不符：{}", tensor.name),
            ));
        }
        if !tensor.trusted_finite && !all_finite(input) {
            return Err(error(
                ErrorCode::InvalidArgument,
                format!("输入张量里有非有限值：{}", tensor.name),
            ));
        }
    }
    // 按 MIL 签名顺序重排输入（声明顺序是 Core ML 描述的字母序）。
    let mut ordered: Vec<&[f32]> = Vec::with_capacity(inputs.len());
    for value in state.program.inputs() {
        let at = state
            .inputs
            .iter()
            .position(|t| t.name == value.name)
            .ok_or_else(|| failure(format!("模型没有输入 {}", value.name)))?;
        ordered.push(inputs[at]);
    }
    let run_start = std::time::Instant::now();
    let outputs = state.program.run(&ordered)?;
    if pano_core::profile::profile_enabled() {
        eprintln!(
            "MIL_RUN\t{}\t{:.3}",
            state.inputs.len(),
            run_start.elapsed().as_secs_f64() * 1000.0
        );
    }
    if outputs.len() != state.outputs.len() {
        return Err(failure("模型输出路数与声明不符"));
    }
    // 按声明顺序重排输出。
    let mut results = Vec::with_capacity(outputs.len());
    for tensor in &state.outputs {
        let at = state
            .program
            .outputs()
            .iter()
            .position(|n| n == &tensor.name)
            .ok_or_else(|| failure(format!("模型没有输出 {}", tensor.name)))?;
        let values = outputs
            .get(at)
            .ok_or_else(|| failure("模型输出缺失"))?
            .clone();
        if let Some(reader) = reader {
            // 密集视图：strides 即行主序。
            let mut strides = vec![1_usize; tensor.shape.len()];
            for i in (0..tensor.shape.len().saturating_sub(1)).rev() {
                strides[i] = strides[i + 1] * tensor.shape[i + 1];
            }
            // SAFETY: values 在本次回调期间存活且不被修改；strides 与 shape 等长、
            // 各项为正，覆盖的元素数等于 values.len()（密集布局）。
            let view = unsafe {
                CoreMlOutputView::from_raw_parts(values.as_ptr().cast(), tensor, &strides)
            };
            results.push(reader(&view)?);
        } else {
            results.push(values);
        }
    }
    state.predictions.set(state.predictions.get() + 1);
    Ok(results)
}

fn encode_f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;
    if exp == 255 {
        return if mant != 0 { sign | 0x7e00 } else { sign | 0x7c00 };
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
        return sign | (((shifted + 0x1000) >> 13) as u16);
    }
    let rounded = mant + 0x0fff + ((mant >> 13) & 1);
    let carry = (rounded >> 23) as i32;
    let final_exp = half_exp + carry;
    if final_exp >= 31 {
        return sign | 0x7c00;
    }
    sign | ((final_exp as u16) << 10) | (((rounded >> 13) & 0x03ff) as u16)
}

pub(crate) fn predict_f16(
    state: &State,
    inputs: &[&[u16]],
    outputs: &mut [&mut [u16]],
) -> Result<()> {
    if inputs.len() != state.inputs.len() || outputs.len() != state.outputs.len() {
        return Err(error(
            ErrorCode::InvalidArgument,
            "提交的 Float16 输入或输出路数与模型声明的不一致",
        ));
    }
    let mut converted_inputs: Vec<Vec<f32>> = Vec::with_capacity(inputs.len());
    for (tensor, input) in state.inputs.iter().zip(inputs) {
        if tensor.data_type != crate::CoreMlDataType::Float16 {
            return Err(error(
                ErrorCode::Unsupported,
                format!("predict_f16 仅支持声明为 Float16 的输入张量：{}", tensor.name),
            ));
        }
        if tensor.element_count() != Some(input.len()) {
            return Err(error(
                ErrorCode::InvalidArgument,
                format!("Float16 输入张量的元素数与声明不符：{}", tensor.name),
            ));
        }
        if !tensor.trusted_finite && !all_finite_f16(input) {
            return Err(error(
                ErrorCode::InvalidArgument,
                format!("Float16 输入张量里有非有限值：{}", tensor.name),
            ));
        }
        converted_inputs.push(input.iter().copied().map(decode_binary16).collect());
    }
    for (tensor, output) in state.outputs.iter().zip(outputs.iter()) {
        if tensor.data_type != crate::CoreMlDataType::Float16 {
            return Err(error(
                ErrorCode::Unsupported,
                format!("predict_f16 仅支持声明为 Float16 的输出张量：{}", tensor.name),
            ));
        }
        if tensor.element_count() != Some(output.len()) {
            return Err(error(
                ErrorCode::InvalidArgument,
                format!("Float16 输出缓冲长度与声明不符：{}", tensor.name),
            ));
        }
    }
    let mut ordered_refs: Vec<&[f32]> = Vec::with_capacity(inputs.len());
    for value in state.program.inputs() {
        let at = state
            .inputs
            .iter()
            .position(|t| t.name == value.name)
            .ok_or_else(|| failure(format!("模型没有输入 {}", value.name)))?;
        ordered_refs.push(&converted_inputs[at]);
    }
    let raw_outputs = state.program.run(&ordered_refs)?;
    if raw_outputs.len() != state.outputs.len() {
        return Err(failure("模型输出路数与声明不符"));
    }
    for (tensor, dst) in state.outputs.iter().zip(outputs.iter_mut()) {
        let at = state
            .program
            .outputs()
            .iter()
            .position(|n| n == &tensor.name)
            .ok_or_else(|| failure(format!("模型没有输出 {}", tensor.name)))?;
        let vals = raw_outputs
            .get(at)
            .ok_or_else(|| failure("模型输出缺失"))?;
        if !all_finite(vals) {
            return Err(failure(format!("Non-finite Float16 model output: {}", tensor.name)));
        }
        for (out_bits, &v) in dst.iter_mut().zip(vals.iter()) {
            *out_bits = encode_f32_to_f16(v);
        }
    }
    state.predictions.set(state.predictions.get() + 1);
    Ok(())
}

pub(crate) fn prediction_count(state: &State) -> usize {
    state.predictions.get()
}
