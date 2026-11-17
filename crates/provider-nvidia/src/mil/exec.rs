// SPDX-License-Identifier: LicenseRef-Proprietary

//! MIL 图的 CUDA 执行器。
//!
//! 每个 SSA 值对应一块设备缓冲（fp16 按 `__half` 存，fp32 按 float 存，整型按
//! 声明宽度存，bool 按 u8 存）。算子按 SSA 序逐条 launch；中间缓冲按
//! "最后一次使用"回收复用——NNFlow 有 2600+ 个值，不回收的话峰值会到数 GiB。
//!
//! 形状/轴等**元数据参数**（shape、perm、begin、reps…）在 load 时从常量折叠成
//! 小的设备缓冲；运行期只有张量数据在动。
//!
//! # 线程
//!
//! [`MilProgram::run`] 收 `&self`，内部互斥串行；CUDA 上下文由
//! [`crate::kernel`] 的封装逐次绑定。

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard};

use pano_core::half::encode_binary16;
use pano_core::{Error, ErrorCode, Result, domain};

use crate::context::CudaContext;
use crate::kernel::{CudaFunction, CudaModule, DeviceBuffer};
use crate::mil::parse::{MilAttr, MilDType, MilData, MilGraph, MilOp};

/// kernel 库源码（离线编到 PTX 后随 crate 嵌入）。
const MIL_PTX: &[u8] = include_bytes!("../kernels/mil.ptx");

fn invalid(message: impl Into<String>) -> Error {
    Error::new(domain::PLATFORM, ErrorCode::InvalidFormat, message)
}

fn unsupported(message: impl Into<String>) -> Error {
    Error::new(domain::PLATFORM, ErrorCode::Unsupported, message)
}

fn internal(message: impl Into<String>) -> Error {
    Error::new(domain::PLATFORM, ErrorCode::InternalError, message)
}

/// 一路张量的宿主表示（密集行主序 f32；fp16 已在边界精确转换）。
pub type MilTensor = Vec<f32>;

/// 设备上的一个值。
struct Slot {
    buffer: DeviceBuffer,
    dtype: MilDType,
}

/// 元数据缓冲（i64 形状 / i32 perm 等），load 时上传。
struct MetaBuffers {
    i64s: BTreeMap<String, DeviceBuffer>,
    i32s: BTreeMap<String, DeviceBuffer>,
}

/// 执行期的值表：SSA 名字 → 设备缓冲。
struct Runtime {
    slots: BTreeMap<String, Slot>,
    /// 复用池：按 (字节数) 回收。
    free: Vec<DeviceBuffer>,
}

impl Runtime {
    fn acquire(&mut self, context: &Arc<CudaContext>, bytes: usize) -> Result<DeviceBuffer> {
        if let Some(at) = self.free.iter().position(|b| b.bytes() == bytes) {
            return Ok(self.free.swap_remove(at));
        }
        DeviceBuffer::alloc(context, bytes.max(1))
    }

    fn release(&mut self, buffer: DeviceBuffer) {
        self.free.push(buffer);
    }
}

/// 一个已加载、可执行的 MIL 程序。
pub struct MilProgram {
    context: Arc<CudaContext>,
    graph: MilGraph,
    /// 模块必须活得比全部 function 句柄久（Drop 顺序按声明序）。
    _module: CudaModule,
    functions: BTreeMap<String, CudaFunction>,
    /// 常量与元数据（load 时上传，运行期只读）。
    constants: BTreeMap<String, Slot>,
    meta: MetaBuffers,
    state: Mutex<Runtime>,
    /// 每个值的最后一次使用（算子序号），用于回收。
    last_use: BTreeMap<String, usize>,
}

impl core::fmt::Debug for MilProgram {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter
            .debug_struct("MilProgram")
            .field("ops", &self.graph.ops.len())
            .field("inputs", &self.graph.inputs.len())
            .field("outputs", &self.graph.outputs.len())
            .finish_non_exhaustive()
    }
}

fn dtype_bytes(dtype: MilDType) -> usize {
    dtype.bytes()
}

/// 把宿主 f32 常量按目标类型打包成设备字节。
fn pack_constant(data: &MilData, dtype: MilDType) -> Result<Vec<u8>> {
    let numel = data.len();
    let mut out = vec![0_u8; numel * dtype_bytes(dtype)];
    match dtype {
        MilDType::Fp16 => {
            for i in 0..numel {
                let bits = encode_binary16(data.f32_at(i)?);
                out[i * 2..i * 2 + 2].copy_from_slice(&bits.to_le_bytes());
            }
        }
        MilDType::Fp32 => {
            for i in 0..numel {
                out[i * 4..i * 4 + 4].copy_from_slice(&data.f32_at(i)?.to_le_bytes());
            }
        }
        MilDType::Int32 => {
            for i in 0..numel {
                let v = i32::try_from(data.i64_at(i)?).map_err(|_| invalid("int32 常量越界"))?;
                out[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        MilDType::Int64 => {
            for i in 0..numel {
                out[i * 8..i * 8 + 8].copy_from_slice(&data.i64_at(i)?.to_le_bytes());
            }
        }
        MilDType::Uint8 | MilDType::Bool => {
            for i in 0..numel {
                out[i] = u8::try_from(data.i64_at(i)?).map_err(|_| invalid("u8 常量越界"))?;
            }
        }
        MilDType::Uint16 => {
            for i in 0..numel {
                let v = u16::try_from(data.i64_at(i)?).map_err(|_| invalid("u16 常量越界"))?;
                out[i * 2..i * 2 + 2].copy_from_slice(&v.to_le_bytes());
            }
        }
        MilDType::Uint32 => {
            for i in 0..numel {
                let v = u32::try_from(data.i64_at(i)?).map_err(|_| invalid("u32 常量越界"))?;
                out[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        MilDType::Uint64 => {
            for i in 0..numel {
                out[i * 8..i * 8 + 8].copy_from_slice(&data.i64_at(i)?.to_le_bytes());
            }
        }
        MilDType::String => return Err(invalid("字符串常量不能上传设备")),
    }
    Ok(out)
}

/// 从设备读回并按类型解到 f32。
fn unpack_tensor(bytes: &[u8], dtype: MilDType) -> Result<Vec<f32>> {
    let width = dtype_bytes(dtype);
    if width == 0 || bytes.len() % width != 0 {
        return Err(invalid("读回字节数与类型不符"));
    }
    let numel = bytes.len() / width;
    let mut out = vec![0.0_f32; numel];
    match dtype {
        MilDType::Fp16 => {
            for (i, chunk) in bytes.chunks_exact(2).enumerate() {
                out[i] = pano_core::half::decode_binary16(u16::from_le_bytes([chunk[0], chunk[1]]));
            }
        }
        MilDType::Fp32 => {
            for (i, chunk) in bytes.chunks_exact(4).enumerate() {
                out[i] = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            }
        }
        MilDType::Int32 => {
            for (i, chunk) in bytes.chunks_exact(4).enumerate() {
                out[i] = i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as f32;
            }
        }
        MilDType::Bool | MilDType::Uint8 => {
            for (i, b) in bytes.iter().enumerate() {
                out[i] = f32::from(*b);
            }
        }
        _ => return Err(unsupported("这种类型的输出读回还没实现")),
    }
    Ok(out)
}

impl MilProgram {
    /// 加载图并上传常量。PTX 由驱动 JIT 到本机 SM。
    ///
    /// # Errors
    ///
    /// CUDA 不可用、PTX 加载失败、图里有执行器不认识的算子或常量损坏时返回错误。
    pub fn load(context: &Arc<CudaContext>, graph: MilGraph) -> Result<Self> {
        let module = CudaModule::load(context, MIL_PTX)?;
        let mut functions = BTreeMap::new();
        for suffix in ["h", "f"] {
            for name in [
                "binary",
                "unary",
                "fill",
                "copy",
                "cast_to_bool",
                "cast_from_bool",
                "tile",
                "gather",
                "scatter_update",
                "transpose",
                "slice",
                "concat_copy",
                "stack_copy",
                "conv2d",
                "pool2d",
                "upsample_nearest",
                "upsample_bilinear",
                "resample",
                "pad2d",
                "linear",
                "matmul",
                "softmax",
                "layer_norm",
                "batch_norm",
                "reduce_sum",
                "split_copy",
            ] {
                let full = format!("{name}_{suffix}");
                functions.insert(full.clone(), module.function(&full)?);
            }
        }
        functions.insert(
            "logical_not_u8".to_owned(),
            module.function("logical_not_u8")?,
        );
        functions.insert("cast_f_to_h".to_owned(), module.function("cast_f_to_h")?);
        functions.insert("cast_h_to_f".to_owned(), module.function("cast_h_to_f")?);
        for name in ["copy_u8", "slice_u8", "concat_copy_u8", "cast_from_bool_u8"] {
            functions.insert(name.to_owned(), module.function(name)?);
        }

        // 常量上传
        let mut constants = BTreeMap::new();
        for (name, data) in &graph.constants {
            let value = &graph.values[name];
            if value.dtype == MilDType::String {
                continue;
            }
            let bytes = pack_constant(data, value.dtype)?;
            if bytes.is_empty() {
                continue;
            }
            let buffer = DeviceBuffer::from_host(context, &bytes)?;
            constants.insert(
                name.clone(),
                Slot {
                    buffer,
                    dtype: value.dtype,
                },
            );
        }

        // 元数据折叠：把每个算子需要的形状/轴常量做成小设备缓冲。
        let mut meta = MetaBuffers {
            i64s: BTreeMap::new(),
            i32s: BTreeMap::new(),
        };
        let mut last_use: BTreeMap<String, usize> = BTreeMap::new();
        for (index, op) in graph.ops.iter().enumerate() {
            for attr in op.attrs.values() {
                match attr {
                    MilAttr::Ref(name) => {
                        last_use.insert(name.clone(), index);
                    }
                    MilAttr::Refs(names) => {
                        for name in names {
                            last_use.insert(name.clone(), index);
                        }
                    }
                    MilAttr::Data(_) => {}
                }
            }
            plan_meta(op, &graph, context, &mut meta)?;
        }
        for name in &graph.outputs {
            last_use.insert(name.clone(), usize::MAX);
        }

        Ok(Self {
            context: Arc::clone(context),
            graph,
            _module: module,
            functions,
            constants,
            meta,
            state: Mutex::new(Runtime {
                slots: BTreeMap::new(),
                free: Vec::new(),
            }),
            last_use,
        })
    }

    /// 图的输入契约（名字与形状）。
    #[must_use]
    pub fn inputs(&self) -> &[crate::mil::parse::MilValue] {
        &self.graph.inputs
    }

    /// 图的输出名。
    #[must_use]
    pub fn outputs(&self) -> &[String] {
        &self.graph.outputs
    }

    fn lock(&self) -> Result<MutexGuard<'_, Runtime>> {
        self.state
            .lock()
            .map_err(|_| internal("MIL 执行器互斥量已中毒"))
    }

    fn function(&self, name: &str) -> Result<&CudaFunction> {
        self.functions
            .get(name)
            .ok_or_else(|| internal(format!("没有加载 kernel {name}")))
    }

    /// 跑一遍图。`feeds` 按 [`Self::inputs`] 的顺序给（密集行主序 f32）。
    ///
    /// # Errors
    ///
    /// 输入路数/元素数不符、算子执行失败或 CUDA 调用失败时返回错误。
    pub fn run(&self, feeds: &[&[f32]]) -> Result<Vec<MilTensor>> {
        if feeds.len() != self.graph.inputs.len() {
            return Err(invalid("喂入的输入路数与图不符"));
        }
        let mut runtime = self.lock()?;
        // 上传输入
        for (value, feed) in self.graph.inputs.iter().zip(feeds) {
            if feed.len() != value.numel() {
                return Err(invalid(format!("输入 {} 的元素数不符", value.name)));
            }
            let bytes = pack_f32s(feed, value.dtype)?;
            let buffer = DeviceBuffer::from_host(&self.context, &bytes)?;
            runtime.slots.insert(
                value.name.clone(),
                Slot {
                    buffer,
                    dtype: value.dtype,
                },
            );
        }
        // 逐算子执行
        for (index, op) in self.graph.ops.iter().enumerate() {
            self.execute(op, index, &mut runtime)?;
            // 回收最后一次使用在本算子的中间值（常量与输出不回收）
            let mut done: Vec<String> = Vec::new();
            for attr in op.attrs.values() {
                let names: Vec<&str> = match attr {
                    MilAttr::Ref(name) => vec![name.as_str()],
                    MilAttr::Refs(names) => names.iter().map(String::as_str).collect(),
                    MilAttr::Data(_) => Vec::new(),
                };
                for name in names {
                    if self.last_use.get(name) == Some(&index)
                        && !self.constants.contains_key(name)
                        && runtime.slots.contains_key(name)
                    {
                        done.push(name.to_owned());
                    }
                }
            }
            for name in done {
                if let Some(slot) = runtime.slots.remove(&name) {
                    runtime.release(slot.buffer);
                }
            }
        }
        // 读回输出
        let mut outputs = Vec::new();
        for name in &self.graph.outputs {
            let slot = runtime
                .slots
                .remove(name)
                .ok_or_else(|| internal(format!("输出 {name} 没有产出")))?;
            let mut bytes = vec![0_u8; slot.buffer.bytes()];
            slot.buffer.read(&mut bytes)?;
            outputs.push(unpack_tensor(&bytes, slot.dtype)?);
            runtime.release(slot.buffer);
        }
        // 剩余中间值全部回收
        let names: Vec<String> = runtime.slots.keys().cloned().collect();
        for name in names {
            if let Some(slot) = runtime.slots.remove(&name) {
                runtime.release(slot.buffer);
            }
        }
        Ok(outputs)
    }
}

fn pack_f32s(values: &[f32], dtype: MilDType) -> Result<Vec<u8>> {
    match dtype {
        MilDType::Fp16 => {
            let mut out = vec![0_u8; values.len() * 2];
            for (i, v) in values.iter().enumerate() {
                out[i * 2..i * 2 + 2].copy_from_slice(&encode_binary16(*v).to_le_bytes());
            }
            Ok(out)
        }
        MilDType::Fp32 => {
            let mut out = vec![0_u8; values.len() * 4];
            for (i, v) in values.iter().enumerate() {
                out[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
            Ok(out)
        }
        _ => Err(unsupported("这种输入类型还没实现")),
    }
}

// ---------------------------------------------------------------------------
// 元数据折叠
// ---------------------------------------------------------------------------

/// 求一个属性引用的常量整数值列表（形状 / 轴 / begin 等）。
fn const_i64s(graph: &MilGraph, name: &str) -> Result<Vec<i64>> {
    graph
        .constants
        .get(name)
        .ok_or_else(|| invalid(format!("{name} 不是常量，无法折叠为元数据")))?
        .as_i64s()
}

/// 求一个属性引用的常量标量。
fn const_scalar(graph: &MilGraph, name: &str) -> Result<f32> {
    graph
        .constants
        .get(name)
        .ok_or_else(|| invalid(format!("{name} 不是常量")))?
        .f32_at(0)
}

/// 求字符串属性（内联或常量引用）。
fn attr_str<'a>(op: &'a MilOp, graph: &'a MilGraph, key: &str) -> Result<String> {
    match op.attrs.get(key) {
        Some(MilAttr::Data(data)) => Ok(data.as_str()?.to_owned()),
        Some(MilAttr::Ref(name)) => Ok(graph
            .constants
            .get(name)
            .ok_or_else(|| invalid(format!("{key} 引用不是常量")))?
            .as_str()?
            .to_owned()),
        _ => Err(invalid(format!("{} 缺属性 {key}", op.kind))),
    }
}

fn meta_key(op_index: usize, key: &str) -> String {
    format!("{op_index}:{key}")
}

fn upload_i64s(
    context: &Arc<CudaContext>,
    meta: &mut MetaBuffers,
    key: String,
    values: &[i64],
) -> Result<()> {
    if meta.i64s.contains_key(&key) {
        return Ok(());
    }
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let bytes = if bytes.is_empty() {
        vec![0_u8; 8]
    } else {
        bytes
    };
    meta.i64s
        .insert(key, DeviceBuffer::from_host(context, &bytes)?);
    Ok(())
}

fn upload_i32s(
    context: &Arc<CudaContext>,
    meta: &mut MetaBuffers,
    key: String,
    values: &[i32],
) -> Result<()> {
    if meta.i32s.contains_key(&key) {
        return Ok(());
    }
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let bytes = if bytes.is_empty() {
        vec![0_u8; 4]
    } else {
        bytes
    };
    meta.i32s
        .insert(key, DeviceBuffer::from_host(context, &bytes)?);
    Ok(())
}

/// 为一条算子折叠它需要的元数据。不认识的算子在这里不报错（execute 才报）。
fn plan_meta(
    op: &MilOp,
    graph: &MilGraph,
    context: &Arc<CudaContext>,
    meta: &mut MetaBuffers,
) -> Result<()> {
    let index = graph
        .ops
        .iter()
        .position(|o| core::ptr::eq(o, op))
        .ok_or_else(|| internal("算子不在图里"))?;
    let key = |k: &str| meta_key(index, k);
    match op.kind.as_str() {
        "binary" | "mul" | "add" | "sub" | "real_div" => {
            for side in ["x", "y"] {
                let name = op.reference(side)?;
                let shape: Vec<i64> = graph.values[name].shape.iter().map(|v| *v as i64).collect();
                upload_i64s(context, meta, key(side), &shape)?;
            }
            let shape: Vec<i64> = op.outputs[0].shape.iter().map(|v| *v as i64).collect();
            upload_i64s(context, meta, key("o"), &shape)?;
        }
        "transpose" => {
            let name = op.reference("x")?;
            let shape: Vec<i64> = graph.values[name].shape.iter().map(|v| *v as i64).collect();
            upload_i64s(context, meta, key("x"), &shape)?;
            let perm = const_i64s(graph, op.reference("perm")?)?;
            let perm: Vec<i32> = perm.iter().map(|v| *v as i32).collect();
            upload_i32s(context, meta, key("perm"), &perm)?;
        }
        "tile" => {
            let name = op.reference("x")?;
            let shape: Vec<i64> = graph.values[name].shape.iter().map(|v| *v as i64).collect();
            upload_i64s(context, meta, key("x"), &shape)?;
            let reps = const_i64s(graph, op.reference("reps")?)?;
            upload_i64s(context, meta, key("reps"), &reps)?;
        }
        "gather" => {
            let name = op.reference("x")?;
            let shape: Vec<i64> = graph.values[name].shape.iter().map(|v| *v as i64).collect();
            upload_i64s(context, meta, key("x"), &shape)?;
            let idx = op.reference("indices")?;
            let shape: Vec<i64> = graph.values[idx].shape.iter().map(|v| *v as i64).collect();
            upload_i64s(context, meta, key("idx"), &shape)?;
        }
        "slice_by_index" => {
            let name = op.reference("x")?;
            let value = &graph.values[name];
            let shape: Vec<i64> = value.shape.iter().map(|v| *v as i64).collect();
            upload_i64s(context, meta, key("x"), &shape)?;
            let begin_raw = const_i64s(graph, op.reference("begin")?)?;
            // MIL 的 begin 支持 Python 负索引（-1 = 该维最后一格）。
            let begin: Vec<i64> = begin_raw
                .iter()
                .enumerate()
                .map(|(d, v)| {
                    if *v < 0 {
                        *v + value.shape.get(d).copied().unwrap_or(0) as i64
                    } else {
                        *v
                    }
                })
                .collect();
            upload_i64s(context, meta, key("begin"), &begin)?;
            // squeeze_mask：被 squeeze 的输入维在 map 里记 -1
            let squeeze: Vec<bool> = match op.attrs.get("squeeze_mask") {
                Some(MilAttr::Ref(name)) => graph.constants[name]
                    .as_i64s()?
                    .iter()
                    .map(|v| *v != 0)
                    .collect(),
                Some(MilAttr::Data(MilData::Bool(v))) => v.clone(),
                _ => vec![false; value.shape.len()],
            };
            let map: Vec<i32> = squeeze
                .iter()
                .enumerate()
                .map(|(d, s)| if *s { -1 } else { d as i32 })
                .collect();
            upload_i32s(context, meta, key("map"), &map)?;
            let oshape: Vec<i64> = op.outputs[0].shape.iter().map(|v| *v as i64).collect();
            upload_i64s(context, meta, key("o"), &oshape)?;
        }
        "concat" => {
            let oshape: Vec<i64> = op.outputs[0].shape.iter().map(|v| *v as i64).collect();
            upload_i64s(context, meta, key("o"), &oshape)?;
            for (slot, name) in op.references("values")?.iter().enumerate() {
                let shape: Vec<i64> = graph.values[name].shape.iter().map(|v| *v as i64).collect();
                upload_i64s(context, meta, key(&format!("in{slot}")), &shape)?;
            }
        }
        "reduce_sum" => {
            let name = op.reference("x")?;
            let shape: Vec<i64> = graph.values[name].shape.iter().map(|v| *v as i64).collect();
            upload_i64s(context, meta, key("x"), &shape)?;
        }
        _ => {}
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// 执行
// ---------------------------------------------------------------------------

/// launch 参数包：持有指针指向的存储，保证 launch 期间存活。
#[derive(Default)]
struct Args {
    ptrs: Vec<u64>,
    ints: Vec<i32>,
    floats: Vec<f32>,
    longs: Vec<i64>,
}

impl Args {
    fn ptr(&mut self, value: u64) -> *mut core::ffi::c_void {
        self.ptrs.push(value);
        (&raw const self.ptrs[self.ptrs.len() - 1])
            .cast_mut()
            .cast()
    }
    fn int(&mut self, value: i32) -> *mut core::ffi::c_void {
        self.ints.push(value);
        (&raw const self.ints[self.ints.len() - 1])
            .cast_mut()
            .cast()
    }
    fn float(&mut self, value: f32) -> *mut core::ffi::c_void {
        self.floats.push(value);
        (&raw const self.floats[self.floats.len() - 1])
            .cast_mut()
            .cast()
    }
    fn long(&mut self, value: i64) -> *mut core::ffi::c_void {
        self.longs.push(value);
        (&raw const self.longs[self.longs.len() - 1])
            .cast_mut()
            .cast()
    }
}

/// 注意：Args 的 Vec 在 push 时可能重分配，使先前返回的指针失效。
/// 因此每种存储都**预留容量**后再取指针。
fn args_reserve(args: &mut Args) {
    args.ptrs.reserve(16);
    args.ints.reserve(24);
    args.floats.reserve(8);
    args.longs.reserve(8);
}

fn grid_for(total: usize) -> [u32; 3] {
    let blocks = total.div_ceil(256).max(1);
    [blocks as u32, 1, 1]
}

const BLOCK: [u32; 3] = [256, 1, 1];

impl MilProgram {
    /// 取（或分配）一个输出的设备缓冲。
    fn output_slot(
        &self,
        runtime: &mut Runtime,
        value: &crate::mil::parse::MilValue,
    ) -> Result<()> {
        let bytes = value.numel() * dtype_bytes(value.dtype);
        let buffer = runtime.acquire(&self.context, bytes)?;
        runtime.slots.insert(
            value.name.clone(),
            Slot {
                buffer,
                dtype: value.dtype,
            },
        );
        Ok(())
    }

    fn slot_ptr(&self, runtime: &Runtime, name: &str) -> Result<u64> {
        if let Some(slot) = self.constants.get(name) {
            return Ok(slot.buffer.pointer());
        }
        runtime
            .slots
            .get(name)
            .map(|s| s.buffer.pointer())
            .ok_or_else(|| internal(format!("值 {name} 还没有产出")))
    }

    fn slot_dtype(&self, runtime: &Runtime, name: &str) -> Result<MilDType> {
        if let Some(slot) = self.constants.get(name) {
            return Ok(slot.dtype);
        }
        runtime
            .slots
            .get(name)
            .map(|s| s.dtype)
            .ok_or_else(|| internal(format!("值 {name} 还没有产出")))
    }

    fn meta_i64(&self, index: usize, key: &str) -> Result<u64> {
        self.meta
            .i64s
            .get(&meta_key(index, key))
            .map(|b| b.pointer())
            .ok_or_else(|| internal(format!("缺元数据 {index}:{key}")))
    }

    fn meta_i32(&self, index: usize, key: &str) -> Result<u64> {
        self.meta
            .i32s
            .get(&meta_key(index, key))
            .map(|b| b.pointer())
            .ok_or_else(|| internal(format!("缺元数据 {index}:{key}")))
    }

    fn suffix(dtype: MilDType) -> Result<&'static str> {
        match dtype {
            MilDType::Fp16 => Ok("h"),
            MilDType::Fp32 => Ok("f"),
            MilDType::Bool | MilDType::Uint8 => Ok("u8"),
            _ => Err(unsupported("这个算子目前只支持浮点/布尔张量")),
        }
    }

    fn execute(&self, op: &MilOp, index: usize, runtime: &mut Runtime) -> Result<()> {
        let kind = op.kind.as_str();
        match kind {
            "const" => Ok(()),
            "cast" => self.exec_cast(op, runtime),
            "mul" | "add" | "sub" | "real_div" => {
                let opcode = match kind {
                    "mul" => 0,
                    "add" => 1,
                    "sub" => 2,
                    _ => 3,
                };
                self.exec_binary(op, index, runtime, opcode)
            }
            "relu" | "leaky_relu" | "clip" | "ceil" | "gelu" => self.exec_unary(op, runtime),
            "logical_not" => self.exec_logical_not(op, runtime),
            "fill_like" => self.exec_fill(op, runtime),
            "reshape" => self.exec_copy(op, runtime),
            "identity" => self.exec_copy(op, runtime),
            "transpose" => self.exec_transpose(op, index, runtime),
            "tile" => self.exec_tile(op, index, runtime),
            "gather" => self.exec_gather(op, index, runtime),
            "scatter" => self.exec_scatter(op, runtime),
            "slice_by_index" => self.exec_slice(op, index, runtime),
            "concat" => self.exec_concat(op, index, runtime),
            "stack" => self.exec_stack(op, runtime),
            "split" => self.exec_split(op, runtime),
            "expand_dims" => self.exec_copy(op, runtime),
            "squeeze" => self.exec_copy(op, runtime),
            "conv" => self.exec_conv(op, runtime),
            "avg_pool" | "max_pool" => self.exec_pool(op, runtime),
            "upsample_nearest_neighbor" => self.exec_upsample_nearest(op, runtime),
            "upsample_bilinear" => self.exec_upsample_bilinear(op, runtime),
            "resample" => self.exec_resample(op, runtime),
            "pad" => self.exec_pad(op, runtime),
            "linear" => self.exec_linear(op, runtime),
            "matmul" => self.exec_matmul(op, runtime),
            "softmax" => self.exec_softmax(op, runtime),
            "layer_norm" => self.exec_layer_norm(op, runtime),
            "batch_norm" => self.exec_batch_norm(op, runtime),
            "reduce_sum" => self.exec_reduce_sum(op, index, runtime),
            other => Err(unsupported(format!("MIL 执行器不认识算子 {other}"))),
        }
    }

    fn launch(&self, name: &str, total: usize, args: &mut [*mut core::ffi::c_void]) -> Result<()> {
        let function = self.function(name)?;
        // SAFETY: args 的各项由 Args 构造，指向本次调用期间存活的标量/指针存储；
        // 设备指针来自本程序的常量/槽位缓冲，容量按形状分配。
        unsafe { function.launch_sync(grid_for(total), BLOCK, 0, args) }
    }

    fn exec_cast(&self, op: &MilOp, runtime: &mut Runtime) -> Result<()> {
        let x = op.reference("x")?;
        let out = &op.outputs[0];
        self.output_slot(runtime, out)?;
        let src_dtype = self.slot_dtype(runtime, x)?;
        let total = out.numel();
        let xp = self.slot_ptr(runtime, x)?;
        let op_ptr = self.slot_ptr(runtime, &out.name)?;
        let mut args = Args::default();
        args_reserve(&mut args);
        let name = match (src_dtype, out.dtype) {
            (MilDType::Bool, MilDType::Fp16) => "cast_from_bool_h",
            (MilDType::Bool, MilDType::Fp32) => "cast_from_bool_f",
            (MilDType::Fp16, MilDType::Bool) => "cast_to_bool_h",
            (MilDType::Fp32, MilDType::Bool) => "cast_to_bool_f",
            (MilDType::Fp32, MilDType::Fp16) => "cast_f_to_h",
            (MilDType::Fp16, MilDType::Fp32) => "cast_h_to_f",
            (a, b) if a == b => "copy_same",
            (a, b) => return Err(unsupported(format!("cast {a:?} → {b:?} 还没实现"))),
        };
        if name == "copy_same" {
            let suffix = Self::suffix(out.dtype)?;
            let mut list = [args.ptr(xp), args.ptr(op_ptr), args.long(total as i64)];
            return self.launch(&format!("copy_{suffix}"), total, &mut list);
        }
        let mut list = [args.ptr(xp), args.ptr(op_ptr), args.long(total as i64)];
        self.launch(name, total, &mut list)
    }

    fn exec_binary(
        &self,
        op: &MilOp,
        index: usize,
        runtime: &mut Runtime,
        opcode: i32,
    ) -> Result<()> {
        let x = op.reference("x")?;
        let y = op.reference("y")?;
        let out = &op.outputs[0];
        self.output_slot(runtime, out)?;
        let suffix = Self::suffix(out.dtype)?;
        let xshape = &self.graph.values[x].shape;
        let yshape = &self.graph.values[y].shape;
        let total = out.numel();
        let mut args = Args::default();
        args_reserve(&mut args);
        let mut list = [
            args.ptr(self.slot_ptr(runtime, x)?),
            args.ptr(self.slot_ptr(runtime, y)?),
            args.ptr(self.slot_ptr(runtime, &out.name)?),
            args.ptr(self.meta_i64(index, "x")?),
            args.ptr(self.meta_i64(index, "y")?),
            args.ptr(self.meta_i64(index, "o")?),
            args.int(xshape.len() as i32),
            args.int(yshape.len() as i32),
            args.int(out.shape.len() as i32),
            args.int(opcode),
            args.long(total as i64),
        ];
        self.launch(&format!("binary_{suffix}"), total, &mut list)
    }

    fn exec_unary(&self, op: &MilOp, runtime: &mut Runtime) -> Result<()> {
        let x = op.reference("x")?;
        let out = &op.outputs[0];
        self.output_slot(runtime, out)?;
        let suffix = Self::suffix(out.dtype)?;
        let total = out.numel();
        let (opcode, alpha, beta) = match op.kind.as_str() {
            "relu" => (1, 0.0, 0.0),
            "leaky_relu" => (2, const_scalar(&self.graph, op.reference("alpha")?)?, 0.0),
            "clip" => (
                3,
                const_scalar(&self.graph, op.reference("alpha")?)?,
                const_scalar(&self.graph, op.reference("beta")?)?,
            ),
            "ceil" => (4, 0.0, 0.0),
            "gelu" => {
                let mode = attr_str(op, &self.graph, "mode")?;
                (if mode == "EXACT" { 5 } else { 6 }, 0.0, 0.0)
            }
            other => return Err(unsupported(format!("一元算子 {other}"))),
        };
        let mut args = Args::default();
        args_reserve(&mut args);
        let mut list = [
            args.ptr(self.slot_ptr(runtime, x)?),
            args.ptr(self.slot_ptr(runtime, &out.name)?),
            args.long(total as i64),
            args.int(opcode),
            args.float(alpha),
            args.float(beta),
        ];
        self.launch(&format!("unary_{suffix}"), total, &mut list)
    }

    fn exec_logical_not(&self, op: &MilOp, runtime: &mut Runtime) -> Result<()> {
        let x = op.reference("x")?;
        let out = &op.outputs[0];
        self.output_slot(runtime, out)?;
        let total = out.numel();
        let mut args = Args::default();
        args_reserve(&mut args);
        let mut list = [
            args.ptr(self.slot_ptr(runtime, x)?),
            args.ptr(self.slot_ptr(runtime, &out.name)?),
            args.long(total as i64),
        ];
        self.launch("logical_not_u8", total, &mut list)
    }

    fn exec_fill(&self, op: &MilOp, runtime: &mut Runtime) -> Result<()> {
        let out = &op.outputs[0];
        self.output_slot(runtime, out)?;
        let suffix = Self::suffix(out.dtype)?;
        let value = const_scalar(&self.graph, op.reference("value")?)?;
        let total = out.numel();
        let mut args = Args::default();
        args_reserve(&mut args);
        let mut list = [
            args.ptr(self.slot_ptr(runtime, &out.name)?),
            args.float(value),
            args.long(total as i64),
        ];
        self.launch(&format!("fill_{suffix}"), total, &mut list)
    }

    fn exec_copy(&self, op: &MilOp, runtime: &mut Runtime) -> Result<()> {
        let x = op.reference("x")?;
        let out = &op.outputs[0];
        self.output_slot(runtime, out)?;
        let suffix = Self::suffix(out.dtype)?;
        let total = out.numel();
        let mut args = Args::default();
        args_reserve(&mut args);
        let mut list = [
            args.ptr(self.slot_ptr(runtime, x)?),
            args.ptr(self.slot_ptr(runtime, &out.name)?),
            args.long(total as i64),
        ];
        self.launch(&format!("copy_{suffix}"), total, &mut list)
    }

    fn exec_transpose(&self, op: &MilOp, index: usize, runtime: &mut Runtime) -> Result<()> {
        let x = op.reference("x")?;
        let out = &op.outputs[0];
        self.output_slot(runtime, out)?;
        let suffix = Self::suffix(out.dtype)?;
        let total = out.numel();
        let rank = self.graph.values[x].shape.len();
        let mut args = Args::default();
        args_reserve(&mut args);
        let mut list = [
            args.ptr(self.slot_ptr(runtime, x)?),
            args.ptr(self.slot_ptr(runtime, &out.name)?),
            args.ptr(self.meta_i64(index, "x")?),
            args.ptr(self.meta_i32(index, "perm")?),
            args.int(rank as i32),
            args.long(total as i64),
        ];
        self.launch(&format!("transpose_{suffix}"), total, &mut list)
    }

    fn exec_tile(&self, op: &MilOp, index: usize, runtime: &mut Runtime) -> Result<()> {
        let x = op.reference("x")?;
        let out = &op.outputs[0];
        self.output_slot(runtime, out)?;
        let suffix = Self::suffix(out.dtype)?;
        let total = out.numel();
        let rank = self.graph.values[x].shape.len();
        let mut args = Args::default();
        args_reserve(&mut args);
        let mut list = [
            args.ptr(self.slot_ptr(runtime, x)?),
            args.ptr(self.slot_ptr(runtime, &out.name)?),
            args.ptr(self.meta_i64(index, "x")?),
            args.ptr(self.meta_i64(index, "reps")?),
            args.int(rank as i32),
            args.long(total as i64),
        ];
        self.launch(&format!("tile_{suffix}"), total, &mut list)
    }

    fn exec_gather(&self, op: &MilOp, index: usize, runtime: &mut Runtime) -> Result<()> {
        let x = op.reference("x")?;
        let indices = op.reference("indices")?;
        let out = &op.outputs[0];
        self.output_slot(runtime, out)?;
        let suffix = Self::suffix(out.dtype)?;
        let axis = const_i64s(&self.graph, op.reference("axis")?)?[0] as i32;
        let batch_dims = match op.attrs.get("batch_dims") {
            Some(_) => const_i64s(&self.graph, op.reference("batch_dims")?)?[0],
            None => 0,
        };
        if batch_dims != 0 {
            return Err(unsupported("gather 的 batch_dims != 0 还没实现"));
        }
        let total = out.numel();
        let mut args = Args::default();
        args_reserve(&mut args);
        let mut list = [
            args.ptr(self.slot_ptr(runtime, x)?),
            args.ptr(self.slot_ptr(runtime, indices)?),
            args.ptr(self.slot_ptr(runtime, &out.name)?),
            args.ptr(self.meta_i64(index, "x")?),
            args.ptr(self.meta_i64(index, "idx")?),
            args.int(self.graph.values[x].shape.len() as i32),
            args.int(self.graph.values[indices].shape.len() as i32),
            args.int(axis),
            args.long(total as i64),
        ];
        self.launch(&format!("gather_{suffix}"), total, &mut list)
    }

    fn exec_scatter(&self, op: &MilOp, runtime: &mut Runtime) -> Result<()> {
        let data = op.reference("data")?;
        let indices = op.reference("indices")?;
        let updates = op.reference("updates")?;
        let out = &op.outputs[0];
        let mode = attr_str(op, &self.graph, "mode")?;
        if mode != "update" {
            return Err(unsupported(format!("scatter mode {mode}")));
        }
        let axis = const_i64s(&self.graph, op.reference("axis")?)?[0];
        if axis != 0 || out.shape.len() != 1 {
            return Err(unsupported("scatter 目前只支持 1-D axis=0"));
        }
        self.output_slot(runtime, out)?;
        let suffix = Self::suffix(out.dtype)?;
        // 先拷 data
        let total_out = out.numel();
        let mut args = Args::default();
        args_reserve(&mut args);
        let mut copy = [
            args.ptr(self.slot_ptr(runtime, data)?),
            args.ptr(self.slot_ptr(runtime, &out.name)?),
            args.long(total_out as i64),
        ];
        self.launch(&format!("copy_{suffix}"), total_out, &mut copy)?;
        // 再 scatter updates
        let total = self.graph.values[updates].numel();
        let slice = 1_i64;
        let mut args2 = Args::default();
        args_reserve(&mut args2);
        let mut list = [
            args2.ptr(self.slot_ptr(runtime, indices)?),
            args2.ptr(self.slot_ptr(runtime, updates)?),
            args2.ptr(self.slot_ptr(runtime, &out.name)?),
            args2.long(total as i64),
            args2.long(slice),
        ];
        self.launch(&format!("scatter_update_{suffix}"), total, &mut list)
    }

    fn exec_slice(&self, op: &MilOp, index: usize, runtime: &mut Runtime) -> Result<()> {
        let x = op.reference("x")?;
        let out = &op.outputs[0];
        self.output_slot(runtime, out)?;
        let suffix = Self::suffix(out.dtype)?;
        let total = out.numel();
        let mut args = Args::default();
        args_reserve(&mut args);
        let mut list = [
            args.ptr(self.slot_ptr(runtime, x)?),
            args.ptr(self.slot_ptr(runtime, &out.name)?),
            args.ptr(self.meta_i64(index, "x")?),
            args.ptr(self.meta_i64(index, "begin")?),
            args.ptr(self.meta_i32(index, "map")?),
            args.int(self.graph.values[x].shape.len() as i32),
            args.int(out.shape.len() as i32),
            args.ptr(self.meta_i64(index, "o")?),
            args.long(total as i64),
        ];
        self.launch(&format!("slice_{suffix}"), total, &mut list)
    }

    fn exec_concat(&self, op: &MilOp, index: usize, runtime: &mut Runtime) -> Result<()> {
        let out = &op.outputs[0];
        self.output_slot(runtime, out)?;
        let suffix = Self::suffix(out.dtype)?;
        let axis_raw = const_i64s(&self.graph, op.reference("axis")?)?[0];
        let rank = out.shape.len();
        let axis = if axis_raw < 0 {
            (rank as i64 + axis_raw) as i32
        } else {
            axis_raw as i32
        };
        let interleave = match op.attrs.get("interleave") {
            Some(MilAttr::Ref(name)) => self.graph.constants[name].i64_at(0)? != 0,
            Some(MilAttr::Data(MilData::Bool(v))) => v.first().copied().unwrap_or(false),
            _ => false,
        };
        if interleave {
            return Err(unsupported("concat interleave 还没实现"));
        }
        let names = op.references("values")?;
        let mut offset = 0_i64;
        for (slot, name) in names.iter().enumerate() {
            let shape = &self.graph.values[name].shape;
            let total: usize = shape.iter().product();
            let mut args = Args::default();
            args_reserve(&mut args);
            let mut list = [
                args.ptr(self.slot_ptr(runtime, name)?),
                args.ptr(self.slot_ptr(runtime, &out.name)?),
                args.ptr(self.meta_i64(index, &format!("in{slot}"))?),
                args.ptr(self.meta_i64(index, "o")?),
                args.int(rank as i32),
                args.int(axis),
                args.long(offset),
                args.long(total as i64),
            ];
            self.launch(&format!("concat_copy_{suffix}"), total, &mut list)?;
            offset += shape[axis as usize] as i64;
        }
        Ok(())
    }

    fn exec_stack(&self, op: &MilOp, runtime: &mut Runtime) -> Result<()> {
        let out = &op.outputs[0];
        self.output_slot(runtime, out)?;
        let suffix = Self::suffix(out.dtype)?;
        let axis_raw = const_i64s(&self.graph, op.reference("axis")?)?[0];
        let rank = out.shape.len();
        let axis = if axis_raw < 0 {
            (rank as i64 + axis_raw) as usize
        } else {
            axis_raw as usize
        };
        let names = op.references("values")?;
        let inner: usize = out.shape[axis + 1..].iter().product();
        let nstack = names.len();
        for (slot, name) in names.iter().enumerate() {
            let total = self.graph.values[name].numel();
            let mut args = Args::default();
            args_reserve(&mut args);
            let mut list = [
                args.ptr(self.slot_ptr(runtime, name)?),
                args.ptr(self.slot_ptr(runtime, &out.name)?),
                args.long(inner as i64),
                args.int(nstack as i32),
                args.long(slot as i64),
                args.long(total as i64),
            ];
            self.launch(&format!("stack_copy_{suffix}"), total, &mut list)?;
        }
        Ok(())
    }

    fn exec_split(&self, op: &MilOp, runtime: &mut Runtime) -> Result<()> {
        let x = op.reference("x")?;
        let xshape = &self.graph.values[x].shape;
        let axis_raw = const_i64s(&self.graph, op.reference("axis")?)?[0];
        let rank = xshape.len();
        let axis = if axis_raw < 0 {
            (rank as i64 + axis_raw) as usize
        } else {
            axis_raw as usize
        };
        let sizes: Vec<usize> = match op.attrs.get("split_sizes") {
            Some(MilAttr::Ref(name)) => const_i64s(&self.graph, name)?
                .iter()
                .map(|v| *v as usize)
                .collect(),
            _ => {
                let each = xshape[axis] / op.outputs.len();
                vec![each; op.outputs.len()]
            }
        };
        let suffix = Self::suffix(op.outputs[0].dtype)?;
        // 每段是一次 strided copy：把输入沿 axis 的 [offset, offset+size) 拷到输出。
        // 用 slice kernel 表达：begin[axis]=offset，其余 0，map 全等。
        let outer: usize = xshape[..axis].iter().product();
        let inner: usize = xshape[axis + 1..].iter().product();
        let mut offset = 0_usize;
        for (out, size) in op.outputs.iter().zip(&sizes) {
            self.output_slot(runtime, out)?;
            let total = out.numel();
            // 用 concat_copy 的反向：这里手写一个逐段 copy（slice kernel 需要 meta，
            // 改用 stack_copy 的对偶——直接按 outer 行 memcpy 语义 launch copy 不行，
            // 因为段在中间维。用 slice kernel + 临时 meta 太贵；用 gather 也不合。
            // 简单做法：concat_copy 的输入输出互换不成立。这里用一个专用 kernel。
            let mut args = Args::default();
            args_reserve(&mut args);
            let mut list = [
                args.ptr(self.slot_ptr(runtime, x)?),
                args.ptr(self.slot_ptr(runtime, &out.name)?),
                args.long(outer as i64),
                args.long(*size as i64),
                args.long(inner as i64),
                args.long(xshape[axis] as i64),
                args.long(offset as i64),
                args.long(total as i64),
            ];
            self.launch(&format!("split_copy_{suffix}"), total, &mut list)?;
            offset += size;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// 神经网络算子
// ---------------------------------------------------------------------------

/// conv/pool 的 pad 展开：返回 (pl, pt, OH, OW)。
fn conv_geometry(
    op: &MilOp,
    graph: &MilGraph,
    xshape: &[usize],
    kh: usize,
    kw: usize,
    sy: usize,
    sx: usize,
    dy: usize,
    dx: usize,
) -> Result<(i32, i32, usize, usize)> {
    let pad_type = attr_str(op, graph, "pad_type")?;
    let (pl, pr, pt, pb) = match pad_type.as_str() {
        "custom" => {
            let pad = const_i64s(graph, op.reference("pad")?)?;
            if pad.len() != 4 {
                return Err(invalid("conv/pool 的 pad 必须是 4 元"));
            }
            (pad[0] as i32, pad[1] as i32, pad[2] as i32, pad[3] as i32)
        }
        "valid" => (0, 0, 0, 0),
        "same" => {
            let oh = xshape[2].div_ceil(sy);
            let ow = xshape[3].div_ceil(sx);
            let ph = ((oh - 1) * sy + (kh - 1) * dy + 1).saturating_sub(xshape[2]);
            let pw = ((ow - 1) * sx + (kw - 1) * dx + 1).saturating_sub(xshape[3]);
            (
                (pw / 2) as i32,
                (pw - pw / 2) as i32,
                (ph / 2) as i32,
                (ph - ph / 2) as i32,
            )
        }
        other => return Err(unsupported(format!("pad_type {other}"))),
    };
    let oh = (xshape[2] as i64 + i64::from(pt + pb) - ((kh - 1) * dy + 1) as i64) / sy as i64 + 1;
    let ow = (xshape[3] as i64 + i64::from(pl + pr) - ((kw - 1) * dx + 1) as i64) / sx as i64 + 1;
    if oh <= 0 || ow <= 0 {
        return Err(invalid("conv/pool 输出尺寸非正"));
    }
    Ok((pl, pt, oh as usize, ow as usize))
}

impl MilProgram {
    fn exec_conv(&self, op: &MilOp, runtime: &mut Runtime) -> Result<()> {
        let x = op.reference("x")?;
        let w = op.reference("weight")?;
        let out = &op.outputs[0];
        self.output_slot(runtime, out)?;
        let suffix = Self::suffix(out.dtype)?;
        let xshape = &self.graph.values[x].shape;
        let wshape = &self.graph.values[w].shape;
        if xshape.len() != 4 || wshape.len() != 4 {
            return Err(unsupported("conv 目前只支持 2-D NCHW"));
        }
        let strides = const_i64s(&self.graph, op.reference("strides")?)?;
        let dilations = const_i64s(&self.graph, op.reference("dilations")?)?;
        let groups = const_i64s(&self.graph, op.reference("groups")?)?[0] as i32;
        let (sy, sx) = (strides[0] as usize, strides[1] as usize);
        let (dy, dx) = (dilations[0] as usize, dilations[1] as usize);
        let (kh, kw) = (wshape[2], wshape[3]);
        let (pl, pt, oh, ow) = conv_geometry(op, &self.graph, xshape, kh, kw, sy, sx, dy, dx)?;
        if (oh, ow) != (out.shape[2], out.shape[3]) {
            return Err(invalid("conv 输出形状与声明不符"));
        }
        let bias = match op.attrs.get("bias") {
            Some(MilAttr::Ref(name)) => self.slot_ptr(runtime, name)?,
            _ => 0,
        };
        let total = out.numel();
        let mut args = Args::default();
        args_reserve(&mut args);
        let mut list = [
            args.ptr(self.slot_ptr(runtime, x)?),
            args.ptr(self.slot_ptr(runtime, w)?),
            args.ptr(bias),
            args.ptr(self.slot_ptr(runtime, &out.name)?),
            args.int(xshape[0] as i32),
            args.int(xshape[1] as i32),
            args.int(xshape[2] as i32),
            args.int(xshape[3] as i32),
            args.int(wshape[0] as i32),
            args.int(kh as i32),
            args.int(kw as i32),
            args.int(sy as i32),
            args.int(sx as i32),
            args.int(dy as i32),
            args.int(dx as i32),
            args.int(pl),
            args.int(pt),
            args.int(groups),
            args.int(oh as i32),
            args.int(ow as i32),
        ];
        self.launch(&format!("conv2d_{suffix}"), total, &mut list)
    }

    fn exec_pool(&self, op: &MilOp, runtime: &mut Runtime) -> Result<()> {
        let x = op.reference("x")?;
        let out = &op.outputs[0];
        self.output_slot(runtime, out)?;
        let suffix = Self::suffix(out.dtype)?;
        let xshape = &self.graph.values[x].shape;
        let ks = const_i64s(&self.graph, op.reference("kernel_sizes")?)?;
        let st = const_i64s(&self.graph, op.reference("strides")?)?;
        let (kh, kw) = (ks[0] as usize, ks[1] as usize);
        let (sy, sx) = (st[0] as usize, st[1] as usize);
        let (pl, pt, oh, ow) = conv_geometry(op, &self.graph, xshape, kh, kw, sy, sx, 1, 1)?;
        let is_avg = i32::from(op.kind == "avg_pool");
        let total = out.numel();
        let mut args = Args::default();
        args_reserve(&mut args);
        let mut list = [
            args.ptr(self.slot_ptr(runtime, x)?),
            args.ptr(self.slot_ptr(runtime, &out.name)?),
            args.int(xshape[0] as i32),
            args.int(xshape[1] as i32),
            args.int(xshape[2] as i32),
            args.int(xshape[3] as i32),
            args.int(kh as i32),
            args.int(kw as i32),
            args.int(sy as i32),
            args.int(sx as i32),
            args.int(pl),
            args.int(pt),
            args.int(oh as i32),
            args.int(ow as i32),
            args.int(is_avg),
        ];
        self.launch(&format!("pool2d_{suffix}"), total, &mut list)
    }

    fn exec_upsample_nearest(&self, op: &MilOp, runtime: &mut Runtime) -> Result<()> {
        let x = op.reference("x")?;
        let out = &op.outputs[0];
        self.output_slot(runtime, out)?;
        let suffix = Self::suffix(out.dtype)?;
        let xshape = &self.graph.values[x].shape;
        let sh = const_scalar(&self.graph, op.reference("scale_factor_height")?)?;
        let sw = const_scalar(&self.graph, op.reference("scale_factor_width")?)?;
        let nc = xshape[0] * xshape[1];
        let total = out.numel();
        let mut args = Args::default();
        args_reserve(&mut args);
        let mut list = [
            args.ptr(self.slot_ptr(runtime, x)?),
            args.ptr(self.slot_ptr(runtime, &out.name)?),
            args.int(nc as i32),
            args.int(xshape[2] as i32),
            args.int(xshape[3] as i32),
            args.int(out.shape[2] as i32),
            args.int(out.shape[3] as i32),
            args.float(sh),
            args.float(sw),
        ];
        self.launch(&format!("upsample_nearest_{suffix}"), total, &mut list)
    }

    fn exec_upsample_bilinear(&self, op: &MilOp, runtime: &mut Runtime) -> Result<()> {
        let x = op.reference("x")?;
        let out = &op.outputs[0];
        self.output_slot(runtime, out)?;
        let suffix = Self::suffix(out.dtype)?;
        let xshape = &self.graph.values[x].shape;
        let ac = i32::from(const_scalar(&self.graph, op.reference("align_corners")?)? != 0.0);
        let nc = xshape[0] * xshape[1];
        let total = out.numel();
        let mut args = Args::default();
        args_reserve(&mut args);
        let mut list = [
            args.ptr(self.slot_ptr(runtime, x)?),
            args.ptr(self.slot_ptr(runtime, &out.name)?),
            args.int(nc as i32),
            args.int(xshape[2] as i32),
            args.int(xshape[3] as i32),
            args.int(out.shape[2] as i32),
            args.int(out.shape[3] as i32),
            args.int(ac),
        ];
        self.launch(&format!("upsample_bilinear_{suffix}"), total, &mut list)
    }

    fn exec_resample(&self, op: &MilOp, runtime: &mut Runtime) -> Result<()> {
        let x = op.reference("x")?;
        let coordinates = op.reference("coordinates")?;
        let out = &op.outputs[0];
        self.output_slot(runtime, out)?;
        let suffix = Self::suffix(out.dtype)?;
        let xshape = &self.graph.values[x].shape;
        let cshape = &self.graph.values[coordinates].shape;
        if xshape.len() != 4 || cshape.len() != 4 || cshape[3] != 2 {
            return Err(unsupported("resample 目前只支持 NCHW + [N,OH,OW,2]"));
        }
        let fmt = attr_str(op, &self.graph, "coordinates_format")?;
        if fmt != "xy" {
            return Err(unsupported(format!("coordinates_format {fmt}")));
        }
        let ct = attr_str(op, &self.graph, "coordinates_type")?;
        if ct != "absolute" {
            return Err(unsupported(format!("coordinates_type {ct}")));
        }
        let sm = attr_str(op, &self.graph, "sampling_mode")?;
        if sm != "bilinear" {
            return Err(unsupported(format!("sampling_mode {sm}")));
        }
        let cm = attr_str(op, &self.graph, "coordinates_mode")?;
        let ac = const_scalar(&self.graph, op.reference("align_corners")?)? != 0.0;
        let mode = match (cm.as_str(), ac) {
            ("normalized_minus_one_to_one", true) => 0,
            ("normalized_minus_one_to_one", false) => 1,
            ("unnormalized", _) => 2,
            (other, _) => return Err(unsupported(format!("coordinates_mode {other}"))),
        };
        let pm = attr_str(op, &self.graph, "padding_mode")?;
        let padding = match pm.as_str() {
            "border" => 0,
            "constant" => 1,
            "reflection" => 2,
            other => return Err(unsupported(format!("padding_mode {other}"))),
        };
        let pv = const_scalar(&self.graph, op.reference("padding_value")?)?;
        let coords_dtype = self.slot_dtype(runtime, coordinates)?;
        let coords_fp16 = match coords_dtype {
            MilDType::Fp32 => 0,
            MilDType::Fp16 => 1,
            _ => return Err(unsupported("resample 坐标只支持 fp32/fp16")),
        };
        let total = out.numel();
        let mut args = Args::default();
        args_reserve(&mut args);
        let mut list = [
            args.ptr(self.slot_ptr(runtime, x)?),
            args.ptr(self.slot_ptr(runtime, coordinates)?),
            args.ptr(self.slot_ptr(runtime, &out.name)?),
            args.int(xshape[0] as i32),
            args.int(xshape[1] as i32),
            args.int(xshape[2] as i32),
            args.int(xshape[3] as i32),
            args.int(cshape[1] as i32),
            args.int(cshape[2] as i32),
            args.int(mode),
            args.int(padding),
            args.float(pv),
            args.int(coords_fp16),
        ];
        self.launch(&format!("resample_{suffix}"), total, &mut list)
    }

    fn exec_pad(&self, op: &MilOp, runtime: &mut Runtime) -> Result<()> {
        let x = op.reference("x")?;
        let out = &op.outputs[0];
        self.output_slot(runtime, out)?;
        let suffix = Self::suffix(out.dtype)?;
        let xshape = &self.graph.values[x].shape;
        if xshape.len() != 4 {
            return Err(unsupported("pad 目前只支持 NCHW 的最后两维"));
        }
        let mode = attr_str(op, &self.graph, "mode")?;
        let reflect = match mode.as_str() {
            "reflect" => 1,
            "constant" => 0,
            other => return Err(unsupported(format!("pad mode {other}"))),
        };
        let pad = const_i64s(&self.graph, op.reference("pad")?)?;
        if pad.len() != 8 || pad[..4].iter().any(|v| *v != 0) {
            return Err(unsupported("pad 目前只支持 H/W 两维"));
        }
        let (pl, _pr, pt, _pb) = (pad[4] as i32, pad[5] as i32, pad[6] as i32, pad[7] as i32);
        let cv = const_scalar(&self.graph, op.reference("constant_val")?)?;
        let nc = xshape[0] * xshape[1];
        let total = out.numel();
        let mut args = Args::default();
        args_reserve(&mut args);
        let mut list = [
            args.ptr(self.slot_ptr(runtime, x)?),
            args.ptr(self.slot_ptr(runtime, &out.name)?),
            args.int(nc as i32),
            args.int(xshape[2] as i32),
            args.int(xshape[3] as i32),
            args.int(out.shape[2] as i32),
            args.int(out.shape[3] as i32),
            args.int(pl),
            args.int(pt),
            args.int(reflect),
            args.float(cv),
        ];
        self.launch(&format!("pad2d_{suffix}"), total, &mut list)
    }

    fn exec_linear(&self, op: &MilOp, runtime: &mut Runtime) -> Result<()> {
        let x = op.reference("x")?;
        let w = op.reference("weight")?;
        let out = &op.outputs[0];
        self.output_slot(runtime, out)?;
        let suffix = Self::suffix(out.dtype)?;
        let xshape = &self.graph.values[x].shape;
        let wshape = &self.graph.values[w].shape;
        let k = *xshape.last().ok_or_else(|| invalid("linear 输入是标量"))?;
        let j = wshape[0];
        if wshape[1] != k {
            return Err(invalid("linear 权重形状与输入不符"));
        }
        let rows = out.numel() / j;
        let bias = match op.attrs.get("bias") {
            Some(MilAttr::Ref(name)) => self.slot_ptr(runtime, name)?,
            _ => 0,
        };
        let total = out.numel();
        let mut args = Args::default();
        args_reserve(&mut args);
        let mut list = [
            args.ptr(self.slot_ptr(runtime, x)?),
            args.ptr(self.slot_ptr(runtime, w)?),
            args.ptr(bias),
            args.ptr(self.slot_ptr(runtime, &out.name)?),
            args.long(rows as i64),
            args.int(k as i32),
            args.int(j as i32),
        ];
        self.launch(&format!("linear_{suffix}"), total, &mut list)
    }

    fn exec_matmul(&self, op: &MilOp, runtime: &mut Runtime) -> Result<()> {
        let x = op.reference("x")?;
        let y = op.reference("y")?;
        let out = &op.outputs[0];
        let tx = const_scalar(&self.graph, op.reference("transpose_x")?)? != 0.0;
        let ty = const_scalar(&self.graph, op.reference("transpose_y")?)? != 0.0;
        self.output_slot(runtime, out)?;
        let suffix = Self::suffix(out.dtype)?;
        let xshape = &self.graph.values[x].shape;
        let yshape = &self.graph.values[y].shape;
        if xshape.len() < 2 || yshape.len() < 2 {
            return Err(unsupported("matmul 至少要 2-D"));
        }
        let (m, k) = if tx {
            (xshape[xshape.len() - 1], xshape[xshape.len() - 2])
        } else {
            (xshape[xshape.len() - 2], xshape[xshape.len() - 1])
        };
        let (ky, j) = if ty {
            (yshape[yshape.len() - 1], yshape[yshape.len() - 2])
        } else {
            (yshape[yshape.len() - 2], yshape[yshape.len() - 1])
        };
        if ky != k {
            return Err(invalid("matmul 形状不咬合"));
        }
        let batch: usize = xshape[..xshape.len() - 2].iter().product();
        let total = out.numel();
        let mut args = Args::default();
        args_reserve(&mut args);
        let mut list = [
            args.ptr(self.slot_ptr(runtime, x)?),
            args.ptr(self.slot_ptr(runtime, y)?),
            args.ptr(self.slot_ptr(runtime, &out.name)?),
            args.long(batch as i64),
            args.int(m as i32),
            args.int(k as i32),
            args.int(j as i32),
            args.int(i32::from(tx)),
            args.int(i32::from(ty)),
        ];
        self.launch(&format!("matmul_{suffix}"), total, &mut list)
    }

    fn exec_softmax(&self, op: &MilOp, runtime: &mut Runtime) -> Result<()> {
        let x = op.reference("x")?;
        let out = &op.outputs[0];
        self.output_slot(runtime, out)?;
        let suffix = Self::suffix(out.dtype)?;
        let xshape = &self.graph.values[x].shape;
        let axis_raw = const_i64s(&self.graph, op.reference("axis")?)?[0];
        let rank = xshape.len();
        let axis = if axis_raw < 0 {
            (rank as i64 + axis_raw) as usize
        } else {
            axis_raw as usize
        };
        let d = xshape[axis];
        let inner: usize = xshape[axis + 1..].iter().product();
        let rows = out.numel() / d;
        let mut args = Args::default();
        args_reserve(&mut args);
        let mut list = [
            args.ptr(self.slot_ptr(runtime, x)?),
            args.ptr(self.slot_ptr(runtime, &out.name)?),
            args.long(rows as i64),
            args.int(d as i32),
            args.long(inner as i64),
        ];
        self.launch(&format!("softmax_{suffix}"), rows, &mut list)
    }

    fn exec_layer_norm(&self, op: &MilOp, runtime: &mut Runtime) -> Result<()> {
        let x = op.reference("x")?;
        let gamma = op.reference("gamma")?;
        let beta = op.reference("beta")?;
        let out = &op.outputs[0];
        self.output_slot(runtime, out)?;
        let suffix = Self::suffix(out.dtype)?;
        let xshape = &self.graph.values[x].shape;
        let axes = const_i64s(&self.graph, op.reference("axes")?)?;
        let rank = xshape.len();
        let normalized: Vec<usize> = axes
            .iter()
            .map(|a| {
                if *a < 0 {
                    (rank as i64 + *a) as usize
                } else {
                    *a as usize
                }
            })
            .collect();
        if normalized != vec![rank - 1] {
            return Err(unsupported("layer_norm 目前只支持最后一维"));
        }
        let eps = const_scalar(&self.graph, op.reference("epsilon")?)?;
        let d = xshape[rank - 1];
        let rows = out.numel() / d;
        let mut args = Args::default();
        args_reserve(&mut args);
        let mut list = [
            args.ptr(self.slot_ptr(runtime, x)?),
            args.ptr(self.slot_ptr(runtime, gamma)?),
            args.ptr(self.slot_ptr(runtime, beta)?),
            args.ptr(self.slot_ptr(runtime, &out.name)?),
            args.long(rows as i64),
            args.int(d as i32),
            args.float(eps),
        ];
        self.launch(&format!("layer_norm_{suffix}"), rows, &mut list)
    }

    fn exec_batch_norm(&self, op: &MilOp, runtime: &mut Runtime) -> Result<()> {
        let x = op.reference("x")?;
        let out = &op.outputs[0];
        self.output_slot(runtime, out)?;
        let suffix = Self::suffix(out.dtype)?;
        let xshape = &self.graph.values[x].shape;
        if xshape.len() != 4 {
            return Err(unsupported("batch_norm 目前只支持 NCHW"));
        }
        let eps = const_scalar(&self.graph, op.reference("epsilon")?)?;
        let hw = (xshape[2] * xshape[3]) as i64;
        let total = out.numel();
        let mut args = Args::default();
        args_reserve(&mut args);
        let mut list = [
            args.ptr(self.slot_ptr(runtime, x)?),
            args.ptr(self.slot_ptr(runtime, op.reference("mean")?)?),
            args.ptr(self.slot_ptr(runtime, op.reference("variance")?)?),
            args.ptr(self.slot_ptr(runtime, op.reference("gamma")?)?),
            args.ptr(self.slot_ptr(runtime, op.reference("beta")?)?),
            args.ptr(self.slot_ptr(runtime, &out.name)?),
            args.int(xshape[0] as i32),
            args.int(xshape[1] as i32),
            args.long(hw),
            args.float(eps),
        ];
        self.launch(&format!("batch_norm_{suffix}"), total, &mut list)
    }

    fn exec_reduce_sum(&self, op: &MilOp, index: usize, runtime: &mut Runtime) -> Result<()> {
        let x = op.reference("x")?;
        let out = &op.outputs[0];
        self.output_slot(runtime, out)?;
        let suffix = Self::suffix(out.dtype)?;
        let xshape = &self.graph.values[x].shape;
        let axes = const_i64s(&self.graph, op.reference("axes")?)?;
        if axes.len() != 1 {
            return Err(unsupported("reduce_sum 目前只支持单轴"));
        }
        let rank = xshape.len();
        let axis_raw = axes[0];
        let axis = if axis_raw < 0 {
            (rank as i64 + axis_raw) as i32
        } else {
            axis_raw as i32
        };
        let keep = match op.attrs.get("keep_dims") {
            Some(MilAttr::Ref(name)) => self.graph.constants[name].i64_at(0)? != 0,
            Some(MilAttr::Data(MilData::Bool(v))) => v.first().copied().unwrap_or(false),
            _ => false,
        };
        if keep {
            return Err(unsupported("reduce_sum keep_dims=true 还没实现"));
        }
        let total = out.numel();
        let mut args = Args::default();
        args_reserve(&mut args);
        let mut list = [
            args.ptr(self.slot_ptr(runtime, x)?),
            args.ptr(self.slot_ptr(runtime, &out.name)?),
            args.ptr(self.meta_i64(index, "x")?),
            args.int(rank as i32),
            args.int(axis),
            args.long(total as i64),
        ];
        self.launch(&format!("reduce_sum_{suffix}"), total, &mut list)
    }
}
