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

mod dense;
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard};

use pano_core::half::encode_binary16;
use pano_core::{Error, ErrorCode, Result, domain};

use crate::context::CudaContext;
use crate::graph::{CudaGraphExec, StreamCapture};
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
    /// 销毁流需要上下文。
    context: Arc<CudaContext>,
    slots: BTreeMap<String, Slot>,
    /// 复用池：按 (字节数) 回收。
    free: Vec<DeviceBuffer>,
    /// 输入缓冲：首帧分配后固定复用（CUDA Graph 录制要求地址稳定）。
    inputs: BTreeMap<String, Slot>,
    /// 执行流：全部 kernel 按提交序进同一条流，run 末尾同步一次。
    stream: Option<pano_sys_nvidia::CUstream>,
    /// 已录制的整图（首帧之后的执行直接回放）。
    graph: Option<CudaGraphExec>,
    /// 本次 run 是否正在录制。
    capture: Option<StreamCapture>,
    /// 录制失败后不再尝试（例如驱动不支持）。
    graph_disabled: bool,
    /// 完整跑过一遍（槽位缓冲都已分配，地址稳定，可以录制）。
    warm: bool,
    /// 预热/录制帧不回收中间缓冲（保持槽位与地址稳定）。
    keep_slots: bool,
}

// SAFETY: the CUDA stream belongs to the retained context. Every driver call binds
// that context, and MilProgram serializes access to Runtime, including graph capture.
unsafe impl Send for Runtime {}

impl Drop for Runtime {
    fn drop(&mut self) {
        // 图引用槽位缓冲，必须先于缓冲销毁；流最后销毁（destroy 会等完未完成工作）。
        self.graph.take();
        self.capture.take();
        self.free.clear();
        self.slots.clear();
        self.inputs.clear();
        if let Some(stream) = self.stream.take() {
            self.context.destroy_stream(stream);
        }
    }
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

/// Compiled kernel entries shared by models in one CUDA context.
pub struct MilKernelLibrary {
    context: Arc<CudaContext>,
    functions: BTreeMap<String, CudaFunction>,
    _module: CudaModule,
}
impl MilKernelLibrary {
    /// Load the MIL kernel library.
    /// # Errors
    /// Propagates CUDA compilation and lookup failures.
    pub fn load(context: &Arc<CudaContext>) -> Result<Arc<Self>> {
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
                "conv2d_3x3",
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

        for name in [
            "gemm_nn",
            "gemm_nt",
            "gemm_tn",
            "mil_im2col",
            "columns_3x3_h",
            "softmax_rows_h",
            "norm_rows_h",
            "flat_binary_h",
            "flat_binary_f",
            "pack_windows_3x3",
            "conv_windows_4",
            "conv_windows_8",
            "pack_patches_3x3",
            "conv_patches_3x2",
            "conv_patches_6x2",
            "conv_patches_short",
            "concat_rows_h",
            "concat_rows_f",
        ] {
            functions.insert(name.to_string(), module.function(name)?);
        }
        Ok(Arc::new(Self {
            context: context.clone(),
            functions,
            _module: module,
        }))
    }
}

/// 一个已加载、可执行的 MIL 程序。
pub struct MilProgram {
    context: Arc<CudaContext>,
    graph: MilGraph,
    bindings: BTreeMap<String, Arc<DeviceBuffer>>,
    /// 常量与元数据（load 时上传，运行期只读）。
    constants: BTreeMap<String, Slot>,
    meta: MetaBuffers,
    convolution_columns: Option<DeviceBuffer>,
    packed_weights: BTreeMap<String, DeviceBuffer>,
    state: Mutex<Runtime>,
    /// 每个值的最后一次使用（算子序号），用于回收。
    last_use: BTreeMap<String, usize>,
    kernels: Arc<MilKernelLibrary>,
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

/// MIL graph whose boundary tensors remain on the GPU for its entire lifetime.
pub struct BoundMilProgram(MilProgram);
impl BoundMilProgram {
    /// Enqueue on the CUDA context's default stream, in order with its producer and consumer.
    /// # Errors
    /// Propagates graph compilation, capture or launch errors.
    pub fn enqueue(&self) -> Result<()> {
        let mut runtime = self.0.lock()?;
        self.0.execute_frame(std::ptr::null_mut(), &mut runtime)?;
        if pano_core::profile::profile_enabled() {
            self.0.context.synchronize_stream(std::ptr::null_mut())?;
        }
        Ok(())
    }
}

/// Independent bound programs with separate intermediate allocations. Their streams
/// both follow preceding legacy-default-stream work and precede the next default
/// stream submission, while remaining independent of one another.
pub struct ParallelMilPair([BoundMilProgram; 2]);

impl ParallelMilPair {
    /// # Errors
    /// Rejects a cross-context pair or a writable tensor shared by both graphs.
    pub fn new(first: BoundMilProgram, second: BoundMilProgram) -> Result<Self> {
        if !Arc::ptr_eq(&first.0.context, &second.0.context) {
            return Err(invalid("Parallel MIL programs need one CUDA context"));
        }
        for (writer, other) in [(&first.0, &second.0), (&second.0, &first.0)] {
            for name in &writer.graph.outputs {
                if other
                    .bindings
                    .values()
                    .any(|v| v.pointer() == writer.bindings[name].pointer())
                {
                    return Err(invalid("Parallel MIL programs share a writable tensor"));
                }
            }
        }
        let pair = Self([first, second]);
        for p in &pair.0 {
            p.0.lock()?.stream = Some(
                p.0.context
                    .create_stream_with_flags(pano_sys_nvidia::CU_STREAM_DEFAULT)?,
            );
        }
        Ok(pair)
    }

    /// Submit both branches. Their consumer must run on the default stream.
    /// # Errors
    /// Returns errors from graph preparation or submission.
    pub fn enqueue(&self) -> Result<()> {
        for program in &self.0 {
            let mut runtime = program.0.lock()?;
            let stream = runtime
                .stream
                .ok_or_else(|| internal("Missing MIL branch stream"))?;
            program.0.execute_frame(stream, &mut runtime)?;
        }
        Ok(())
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
    let mut out = if dtype == MilDType::Fp32 {
        Vec::with_capacity(numel)
    } else {
        vec![0.0_f32; numel]
    };
    match dtype {
        MilDType::Fp16 => {
            for (i, chunk) in bytes.chunks_exact(2).enumerate() {
                out[i] = pano_core::half::decode_binary16(u16::from_le_bytes([chunk[0], chunk[1]]));
            }
        }
        MilDType::Fp32 => {
            // SAFETY: out 容量恰为 numel 个 f32（numel*4 字节），bytes 已核对长度；
            // f32 没有无效位型；两者不重叠。拷贝后 set_len 覆盖已初始化区间。
            unsafe {
                core::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    out.as_mut_ptr().cast::<u8>(),
                    bytes.len(),
                );
                out.set_len(numel);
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
        Self::load_inner(MilKernelLibrary::load(context)?, graph, false)
    }

    fn load_inner(
        kernels: Arc<MilKernelLibrary>,
        graph: MilGraph,
        for_device_bindings: bool,
    ) -> Result<Self> {
        let context = &kernels.context;
        let (convolution_columns, packed_weights) = if for_device_bindings {
            dense::prepare_convolutions(context, &graph)?
        } else {
            (None, BTreeMap::new())
        };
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
            bindings: BTreeMap::new(),
            constants,
            meta,
            convolution_columns,
            packed_weights,
            state: Mutex::new(Runtime {
                context: Arc::clone(context),
                slots: BTreeMap::new(),
                free: Vec::new(),
                inputs: BTreeMap::new(),
                stream: None,
                graph: None,
                capture: None,
                graph_disabled: false,
                warm: false,
                keep_slots: false,
            }),
            last_use,
            kernels,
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
        self.kernels
            .functions
            .get(name)
            .ok_or_else(|| internal(format!("没有加载 kernel {name}")))
    }

    /// 跑一遍图。`feeds` 按 [`Self::inputs`] 的顺序给（密集行主序 f32）。
    ///
    /// 首帧预热、第二帧录制 CUDA Graph 并执行，之后每帧只有一次 `cuGraphLaunch`
    /// 加一次流同步——2600+ 次 launch 的驱动开销降为一次提交。
    ///
    /// # Errors
    ///
    /// 输入路数/元素数不符、算子执行失败或 CUDA 调用失败时返回错误。
    pub fn run(&self, feeds: &[&[f32]]) -> Result<Vec<MilTensor>> {
        if feeds.len() != self.graph.inputs.len() {
            return Err(invalid("喂入的输入路数与图不符"));
        }
        let run_start = std::time::Instant::now();
        let mut runtime = self.lock()?;
        // 执行流只建一次；录制要求非默认流。
        if runtime.stream.is_none() {
            runtime.stream = Some(self.context.create_stream()?);
        }
        // 上传输入：缓冲固定复用，首帧分配后地址不再变。
        for (value, feed) in self.graph.inputs.iter().zip(feeds) {
            if feed.len() != value.numel() {
                return Err(invalid(format!("输入 {} 的元素数不符", value.name)));
            }
            let pack_start = std::time::Instant::now();
            // fp32 输入零拷贝：f32 切片按字节视图直接上传（小端原生序）。
            let bytes: Vec<u8>;
            let view: &[u8] = if value.dtype == MilDType::Fp32 {
                // SAFETY: feed 是有效的 f32 切片，长度 feed.len()*4 字节；
                // f32 没有无效位型，按字节读是良定义的；视图只在本块内使用。
                unsafe { core::slice::from_raw_parts(feed.as_ptr().cast::<u8>(), feed.len() * 4) }
            } else {
                bytes = pack_f32s(feed, value.dtype)?;
                &bytes
            };
            let pack_cpu = pack_start.elapsed().as_secs_f64() * 1000.0;
            let copy_start = std::time::Instant::now();
            if let Some(slot) = runtime.inputs.get(&value.name) {
                slot.buffer.write(view)?;
            } else {
                let buffer = DeviceBuffer::from_host(&self.context, view)?;
                runtime.inputs.insert(
                    value.name.clone(),
                    Slot {
                        buffer,
                        dtype: value.dtype,
                    },
                );
            }
            if pano_core::profile::profile_enabled() {
                eprintln!(
                    "MIL_INPUT\t{}\tcpu={pack_cpu:.2}\th2d={:.2}",
                    value.name,
                    copy_start.elapsed().as_secs_f64() * 1000.0
                );
            }
        }
        // pageable H2D 返回时 DMA 可能尚未结束；计算流是 NON_BLOCKING，
        // 不会隐式等待默认流。一次等待覆盖本帧输入及首次加载的常量上传。
        self.context.synchronize_stream(core::ptr::null_mut())?;
        let pack_ms = run_start.elapsed().as_secs_f64() * 1000.0;
        let stream = runtime.stream.ok_or_else(|| internal("执行流没有建立"))?;
        let exec_start = std::time::Instant::now();
        self.execute_frame(stream, &mut runtime)?;
        self.context.synchronize_stream(stream)?;
        let exec_ms = exec_start.elapsed().as_secs_f64() * 1000.0;
        let read_start = std::time::Instant::now();
        let outputs = self.read_outputs(&runtime)?;
        if pano_core::profile::profile_enabled() {
            eprintln!(
                "MIL_PHASE\tpack={pack_ms:.2}\texec={exec_ms:.2}\tread={:.2}",
                read_start.elapsed().as_secs_f64() * 1000.0
            );
        }
        Ok(outputs)
    }

    fn execute_frame(
        &self,
        stream: pano_sys_nvidia::CUstream,
        runtime: &mut Runtime,
    ) -> Result<()> {
        if let Some(graph) = &runtime.graph {
            // 回放路径：一次提交整图。
            graph.launch(stream)?;
        } else {
            // 录制条件：预热过一遍（全部缓冲已分配、地址稳定）。cuMemAlloc 不能
            // 进录制，所以首帧只预热不录；第二帧录制，第三帧起回放。
            if runtime.warm && !runtime.graph_disabled {
                match StreamCapture::begin(&self.context) {
                    Ok(capture) => runtime.capture = Some(capture),
                    Err(_) => runtime.graph_disabled = true,
                }
            }
            runtime.keep_slots = true;
            let execution_stream = runtime
                .capture
                .as_ref()
                .map_or(stream, StreamCapture::stream);
            let result = self.execute_all(execution_stream, runtime);
            runtime.keep_slots = false;
            runtime.warm |= result.is_ok();
            if let Some(capture) = runtime.capture.take() {
                match result {
                    Ok(()) => match capture.finish() {
                        Ok(exec) => {
                            // 录制只生成节点，不执行计算；本帧也必须回放一次。
                            exec.launch(stream)?;
                            runtime.graph = Some(exec);
                        }
                        Err(_) => {
                            runtime.graph_disabled = true;
                            // 录制没有执行，本帧退回普通提交以产出当前输入的结果。
                            runtime.keep_slots = true;
                            let fallback = self.execute_all(stream, runtime);
                            runtime.keep_slots = false;
                            fallback?;
                        }
                    },
                    Err(error) => {
                        // 执行失败时丢弃录制（Drop 里结束并销毁），错误上抛。
                        drop(capture);
                        return Err(error);
                    }
                }
            }
            result?;
        }

        Ok(())
    }

    /// Bind model inputs and outputs to stable, caller-supplied GPU allocations.
    /// # Errors
    /// Rejects missing or aliased outputs, or incompatible tensor geometry/context.
    pub fn load_bound(
        context: &Arc<CudaContext>,
        graph: MilGraph,
        bindings: BTreeMap<String, Arc<DeviceBuffer>>,
    ) -> Result<BoundMilProgram> {
        Self::load_with_kernels(MilKernelLibrary::load(context)?, graph, bindings)
    }

    /// Bind using compiled kernels from the same CUDA context.
    /// # Errors
    /// Propagates graph compilation and tensor validation errors.
    pub fn load_with_kernels(
        kernels: Arc<MilKernelLibrary>,
        graph: MilGraph,
        bindings: BTreeMap<String, Arc<DeviceBuffer>>,
    ) -> Result<BoundMilProgram> {
        let mut program = Self::load_inner(kernels, graph, true)?;
        let mut outputs = std::collections::BTreeSet::new();
        for name in &program.graph.outputs {
            if !outputs.insert(
                bindings
                    .get(name)
                    .ok_or_else(|| invalid("Missing CUDA output"))?
                    .pointer(),
            ) {
                return Err(invalid("Overlapping CUDA outputs"));
            }
        }
        for name in program
            .graph
            .inputs
            .iter()
            .map(|v| &v.name)
            .chain(&program.graph.outputs)
        {
            let value = &program.graph.values[name];
            let tensor = bindings
                .get(name)
                .ok_or_else(|| invalid("Missing CUDA tensor"))?;
            if !Arc::ptr_eq(tensor.context(), &program.context)
                || tensor.bytes() != value.numel() * value.dtype.bytes()
            {
                return Err(invalid("Incompatible CUDA binding"));
            }
        }
        if bindings.len() != program.graph.inputs.len() + program.graph.outputs.len()
            || program
                .graph
                .inputs
                .iter()
                .any(|v| outputs.contains(&bindings[&v.name].pointer()))
        {
            return Err(invalid("Unexpected or overlapping CUDA binding"));
        }
        program.bindings = bindings;
        Ok(BoundMilProgram(program))
    }

    /// 读回全部输出（密集 f32）。
    fn read_outputs(&self, runtime: &Runtime) -> Result<Vec<MilTensor>> {
        // 读回输出
        let mut outputs = Vec::new();
        for name in &self.graph.outputs {
            let slot = runtime
                .slots
                .get(name)
                .ok_or_else(|| internal(format!("输出 {name} 没有产出")))?;
            let d2h_start = std::time::Instant::now();
            let tensor = if slot.dtype == MilDType::Fp32 {
                // fp32 输出零拷贝：直接读进 Vec<f32> 的字节视图。
                let numel = slot.buffer.bytes() / 4;
                let mut out: Vec<f32> = Vec::with_capacity(numel);
                // SAFETY: out 容量恰为 numel 个 f32；f32 没有无效位型，D2H 写出的
                // 任意位型都是有效 f32；读满后 set_len 覆盖已初始化区间。
                unsafe {
                    let view = core::slice::from_raw_parts_mut(
                        out.as_mut_ptr().cast::<u8>(),
                        slot.buffer.bytes(),
                    );
                    slot.buffer.read(view)?;
                    out.set_len(numel);
                }
                out
            } else {
                let mut bytes = vec![0_u8; slot.buffer.bytes()];
                slot.buffer.read(&mut bytes)?;
                unpack_tensor(&bytes, slot.dtype)?
            };
            if pano_core::profile::profile_enabled() {
                eprintln!(
                    "MIL_OUTPUT\t{name}\td2h+unpack={:.2}",
                    d2h_start.elapsed().as_secs_f64() * 1000.0
                );
            }
            outputs.push(tensor);
        }
        Ok(outputs)
    }

    /// 逐算子执行一遍（首帧/录制路径）。
    fn execute_all(&self, stream: pano_sys_nvidia::CUstream, runtime: &mut Runtime) -> Result<()> {
        let mut operators = self.graph.ops.iter().enumerate().peekable();
        while let Some((index, op)) = operators.next() {
            if runtime.keep_slots
                && self.convolution_columns.is_some()
                && op.kind == "conv"
                && let Some(&(next, activation)) = operators.peek()
                && activation.kind == "leaky_relu"
                && op.outputs[0].dtype == MilDType::Fp16
                && self.last_use.get(&op.outputs[0].name) == Some(&next)
                && activation.reference("x")? == op.outputs[0].name
                && activation.outputs[0].shape == op.outputs[0].shape
                && activation.outputs[0].dtype == MilDType::Fp16
            {
                let alpha = const_scalar(&self.graph, activation.reference("alpha")?)?;
                if self.exec_conv(op, stream, runtime, Some((&activation.outputs[0], alpha)))? {
                    operators.next();
                    continue;
                }
            }
            let profile = pano_core::profile::profile_enabled().then(|| {
                (
                    op.kind.clone(),
                    op.outputs.first().map(|v| v.numel()).unwrap_or(0),
                    std::time::Instant::now(),
                )
            });
            self.execute(op, index, stream, runtime)?;
            if let Some((kind, numel, start)) = profile {
                // 录制中不允许同步调用；只在非录制路径逐算子计时。
                if runtime.capture.is_none() {
                    self.context.synchronize_stream(stream)?;
                }
                let ms = start.elapsed().as_secs_f64() * 1000.0;
                if ms >= 0.02 && runtime.capture.is_none() {
                    eprintln!("MIL_OP\t{kind}\t{numel}\t{ms:.3}");
                }
            }
            if runtime.keep_slots {
                continue;
            }
            // 回收最后一次使用在本算子的中间值（常量与输出不回收）。
            // 注意：回收只是把缓冲放回池里，地址不释放——录制里的指针仍有效，
            // 且同一张图回放时复用顺序完全一致。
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
        // 剩余中间值全部回收（输出槽保留：地址要被录制的图引用）。
        if runtime.keep_slots {
            return Ok(());
        }
        let names: Vec<String> = runtime
            .slots
            .keys()
            .filter(|name| !self.graph.outputs.contains(name))
            .cloned()
            .collect();
        for name in names {
            if let Some(slot) = runtime.slots.remove(&name) {
                runtime.release(slot.buffer);
            }
        }
        Ok(())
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
            // f32 与 [u8;4] 布局相同；x86/ARM 都是小端，to_le_bytes 即原生序。
            // 不零初始化：每个字节都会被下面的拷贝覆写。
            let mut out = Vec::with_capacity(values.len() * 4);
            // SAFETY: values 是有效的 f32 切片；out 容量恰为 values.len()*4；
            // f32 没有无效位型，按字节读是良定义的；两者不重叠。拷贝后 set_len
            // 覆盖的正是已初始化的区间。
            unsafe {
                core::ptr::copy_nonoverlapping(
                    values.as_ptr().cast::<u8>(),
                    out.as_mut_ptr(),
                    values.len() * 4,
                );
                out.set_len(values.len() * 4);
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
        if self.bindings.contains_key(&value.name) {
            return Ok(());
        }
        let bytes = value.numel() * dtype_bytes(value.dtype);
        // 已有同名同尺寸的槽位直接复用：录制期间不允许 cuMemAlloc/cuMemFree，
        // 而替换槽位会触发这两者。
        if let Some(slot) = runtime.slots.get(&value.name) {
            if slot.buffer.bytes() == bytes.max(1) && slot.dtype == value.dtype {
                return Ok(());
            }
        }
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
        if let Some(buffer) = self.bindings.get(name) {
            return Ok(buffer.pointer());
        }
        if let Some(slot) = self.constants.get(name) {
            return Ok(slot.buffer.pointer());
        }
        if let Some(slot) = runtime.inputs.get(name) {
            return Ok(slot.buffer.pointer());
        }
        runtime
            .slots
            .get(name)
            .map(|s| s.buffer.pointer())
            .ok_or_else(|| internal(format!("值 {name} 还没有产出")))
    }

    fn slot_dtype(&self, runtime: &Runtime, name: &str) -> Result<MilDType> {
        if self.bindings.contains_key(name) {
            return Ok(self.graph.values[name].dtype);
        }
        if let Some(slot) = self.constants.get(name) {
            return Ok(slot.dtype);
        }
        if let Some(slot) = runtime.inputs.get(name) {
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

    fn execute(
        &self,
        op: &MilOp,
        index: usize,
        stream: pano_sys_nvidia::CUstream,
        runtime: &mut Runtime,
    ) -> Result<()> {
        let kind = op.kind.as_str();
        match kind {
            "const" => Ok(()),
            "cast" => self.exec_cast(op, stream, runtime),
            "mul" | "add" | "sub" | "real_div" => {
                let opcode = match kind {
                    "mul" => 0,
                    "add" => 1,
                    "sub" => 2,
                    _ => 3,
                };
                self.exec_binary(op, index, stream, runtime, opcode)
            }
            "relu" | "leaky_relu" | "clip" | "ceil" | "gelu" => {
                self.exec_unary(op, stream, runtime)
            }
            "logical_not" => self.exec_logical_not(op, stream, runtime),
            "fill_like" => self.exec_fill(op, stream, runtime),
            "reshape" | "identity" | "expand_dims" | "squeeze" => {
                self.exec_copy(op, stream, runtime)
            }
            "transpose" => self.exec_transpose(op, index, stream, runtime),
            "tile" => self.exec_tile(op, index, stream, runtime),
            "gather" => self.exec_gather(op, index, stream, runtime),
            "scatter" => self.exec_scatter(op, stream, runtime),
            "slice_by_index" => self.exec_slice(op, index, stream, runtime),
            "concat" => self.exec_concat(op, index, stream, runtime),
            "stack" => self.exec_stack(op, stream, runtime),
            "split" => self.exec_split(op, stream, runtime),
            "conv" => self.exec_conv(op, stream, runtime, None).map(|_| ()),
            "avg_pool" | "max_pool" => self.exec_pool(op, stream, runtime),
            "upsample_nearest_neighbor" => self.exec_upsample_nearest(op, stream, runtime),
            "upsample_bilinear" => self.exec_upsample_bilinear(op, stream, runtime),
            "resample" => self.exec_resample(op, stream, runtime),
            "pad" => self.exec_pad(op, stream, runtime),
            "linear" => self.exec_linear(op, stream, runtime),
            "matmul" => self.exec_matmul(op, stream, runtime),
            "softmax" => self.exec_softmax(op, stream, runtime),
            "layer_norm" => self.exec_layer_norm(op, stream, runtime),
            "batch_norm" => self.exec_batch_norm(op, stream, runtime),
            "reduce_sum" => self.exec_reduce_sum(op, index, stream, runtime),
            other => Err(unsupported(format!("MIL 执行器不认识算子 {other}"))),
        }
    }

    fn launch_on(
        &self,
        stream: pano_sys_nvidia::CUstream,
        name: &str,
        total: usize,
        args: &mut [*mut core::ffi::c_void],
    ) -> Result<()> {
        let function = self.function(name)?;
        // SAFETY: args 的各项由 Args 构造，指向本次调用期间存活的标量/指针存储；
        // 设备指针来自本程序的常量/槽位缓冲，容量按形状分配；stream 由 run 建立
        // 且活得比本次调用久（录制流归 Runtime 持有）。
        unsafe { function.launch_on(stream, grid_for(total), BLOCK, 0, args) }
    }

    fn exec_cast(
        &self,
        op: &MilOp,
        stream: pano_sys_nvidia::CUstream,
        runtime: &mut Runtime,
    ) -> Result<()> {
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
            return self.launch_on(stream, &format!("copy_{suffix}"), total, &mut list);
        }
        let mut list = [args.ptr(xp), args.ptr(op_ptr), args.long(total as i64)];
        self.launch_on(stream, name, total, &mut list)
    }

    fn exec_binary(
        &self,
        op: &MilOp,
        index: usize,
        stream: pano_sys_nvidia::CUstream,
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
        let nx: usize = xshape.iter().product();
        let ny: usize = yshape.iter().product();
        if !self.bindings.is_empty()
            && total <= i32::MAX as usize
            && (nx == total || nx == 1)
            && (ny == total || ny == 1)
        {
            let mut list = [
                args.ptr(self.slot_ptr(runtime, x)?),
                args.ptr(self.slot_ptr(runtime, y)?),
                args.ptr(self.slot_ptr(runtime, &out.name)?),
                args.int(i32::from(nx != 1)),
                args.int(i32::from(ny != 1)),
                args.int(opcode),
                args.int(total as i32),
            ];
            return self.launch_on(stream, &format!("flat_binary_{suffix}"), total, &mut list);
        }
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
        self.launch_on(stream, &format!("binary_{suffix}"), total, &mut list)
    }

    fn exec_unary(
        &self,
        op: &MilOp,
        stream: pano_sys_nvidia::CUstream,
        runtime: &mut Runtime,
    ) -> Result<()> {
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
        self.launch_on(stream, &format!("unary_{suffix}"), total, &mut list)
    }

    fn exec_logical_not(
        &self,
        op: &MilOp,
        stream: pano_sys_nvidia::CUstream,
        runtime: &mut Runtime,
    ) -> Result<()> {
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
        self.launch_on(stream, "logical_not_u8", total, &mut list)
    }

    fn exec_fill(
        &self,
        op: &MilOp,
        stream: pano_sys_nvidia::CUstream,
        runtime: &mut Runtime,
    ) -> Result<()> {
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
        self.launch_on(stream, &format!("fill_{suffix}"), total, &mut list)
    }

    fn exec_copy(
        &self,
        op: &MilOp,
        stream: pano_sys_nvidia::CUstream,
        runtime: &mut Runtime,
    ) -> Result<()> {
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
        self.launch_on(stream, &format!("copy_{suffix}"), total, &mut list)
    }

    fn exec_transpose(
        &self,
        op: &MilOp,
        index: usize,
        stream: pano_sys_nvidia::CUstream,
        runtime: &mut Runtime,
    ) -> Result<()> {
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
        self.launch_on(stream, &format!("transpose_{suffix}"), total, &mut list)
    }

    fn exec_tile(
        &self,
        op: &MilOp,
        index: usize,
        stream: pano_sys_nvidia::CUstream,
        runtime: &mut Runtime,
    ) -> Result<()> {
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
        self.launch_on(stream, &format!("tile_{suffix}"), total, &mut list)
    }

    fn exec_gather(
        &self,
        op: &MilOp,
        index: usize,
        stream: pano_sys_nvidia::CUstream,
        runtime: &mut Runtime,
    ) -> Result<()> {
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
        self.launch_on(stream, &format!("gather_{suffix}"), total, &mut list)
    }

    fn exec_scatter(
        &self,
        op: &MilOp,
        stream: pano_sys_nvidia::CUstream,
        runtime: &mut Runtime,
    ) -> Result<()> {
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
        self.launch_on(stream, &format!("copy_{suffix}"), total_out, &mut copy)?;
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
        self.launch_on(
            stream,
            &format!("scatter_update_{suffix}"),
            total,
            &mut list,
        )
    }

    fn exec_slice(
        &self,
        op: &MilOp,
        index: usize,
        stream: pano_sys_nvidia::CUstream,
        runtime: &mut Runtime,
    ) -> Result<()> {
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
        self.launch_on(stream, &format!("slice_{suffix}"), total, &mut list)
    }

    fn exec_concat(
        &self,
        op: &MilOp,
        index: usize,
        stream: pano_sys_nvidia::CUstream,
        runtime: &mut Runtime,
    ) -> Result<()> {
        let out = &op.outputs[0];
        self.output_slot(runtime, out)?;
        let suffix = Self::suffix(out.dtype)?;
        let axis_raw = const_i64s(&self.graph, op.reference("axis")?)?[0];
        let rank = out.shape.len();
        if !(-(rank as i64)..rank as i64).contains(&axis_raw) {
            return Err(invalid("concat axis out of bounds"));
        }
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
        let inner: usize = out.shape[(axis as usize + 1)..].iter().product();
        let pitch = out.shape[axis as usize] * inner;
        let mut offset = 0_i64;
        for (slot, name) in names.iter().enumerate() {
            let shape = &self.graph.values[name].shape;
            let total: usize = shape.iter().product();
            let mut args = Args::default();
            args_reserve(&mut args);
            if !self.bindings.is_empty()
                && matches!(suffix, "h" | "f")
                && out.numel() <= i32::MAX as usize
                && total > 0
            {
                let mut list = [
                    args.ptr(self.slot_ptr(runtime, name)?),
                    args.ptr(self.slot_ptr(runtime, &out.name)?),
                    args.int(total as i32),
                    args.int((shape[axis as usize] * inner) as i32),
                    args.int(pitch as i32),
                    args.int((offset as usize * inner) as i32),
                ];
                self.launch_on(
                    stream,
                    if suffix == "h" {
                        "concat_rows_h"
                    } else {
                        "concat_rows_f"
                    },
                    total,
                    &mut list,
                )?;
                offset += shape[axis as usize] as i64;
                continue;
            }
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
            self.launch_on(stream, &format!("concat_copy_{suffix}"), total, &mut list)?;
            offset += shape[axis as usize] as i64;
        }
        Ok(())
    }

    fn exec_stack(
        &self,
        op: &MilOp,
        stream: pano_sys_nvidia::CUstream,
        runtime: &mut Runtime,
    ) -> Result<()> {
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
            self.launch_on(stream, &format!("stack_copy_{suffix}"), total, &mut list)?;
        }
        Ok(())
    }

    fn exec_split(
        &self,
        op: &MilOp,
        stream: pano_sys_nvidia::CUstream,
        runtime: &mut Runtime,
    ) -> Result<()> {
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
            self.launch_on(stream, &format!("split_copy_{suffix}"), total, &mut list)?;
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
    fn exec_conv(
        &self,
        op: &MilOp,
        stream: pano_sys_nvidia::CUstream,
        runtime: &mut Runtime,
        activation: Option<(&crate::mil::MilValue, f32)>,
    ) -> Result<bool> {
        let x = op.reference("x")?;
        let w = op.reference("weight")?;
        let out = activation.map_or(&op.outputs[0], |(out, _)| out);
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
        if let Some(scratch) = &self.convolution_columns
            && suffix == "h"
            && groups == 1
            && (wshape[0] >= 16 || wshape[0] == 2 && self.packed_weights.contains_key(w))
        {
            let positions = oh * ow;
            let k = xshape[1] * kh * kw;
            if (1..=65535).contains(&k)
                && xshape[0] <= 65535
                && xshape[0] * positions <= scratch.bytes() / 2 / k
            {
                return self.compiled_convolution(
                    stream,
                    runtime,
                    x,
                    w,
                    out,
                    bias,
                    xshape,
                    wshape,
                    [oh, ow],
                    [sy, sx],
                    [dy, dx],
                    [pt, pl],
                    scratch,
                    activation.map(|(_, slope)| slope),
                );
            }
        }
        if activation.is_some() {
            return Ok(false);
        }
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
            args.int(0),
        ];
        // 固定核尺寸使 PTX 编译器展开内层循环，保持原有累加顺序。
        let kernel = if kh == 3 && kw == 3 {
            "conv2d_3x3"
        } else {
            "conv2d"
        };
        self.launch_on(stream, &format!("{kernel}_{suffix}"), total, &mut list)
            .map(|_| true)
    }

    fn exec_pool(
        &self,
        op: &MilOp,
        stream: pano_sys_nvidia::CUstream,
        runtime: &mut Runtime,
    ) -> Result<()> {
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
        self.launch_on(stream, &format!("pool2d_{suffix}"), total, &mut list)
    }

    fn exec_upsample_nearest(
        &self,
        op: &MilOp,
        stream: pano_sys_nvidia::CUstream,
        runtime: &mut Runtime,
    ) -> Result<()> {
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
        self.launch_on(
            stream,
            &format!("upsample_nearest_{suffix}"),
            total,
            &mut list,
        )
    }

    fn exec_upsample_bilinear(
        &self,
        op: &MilOp,
        stream: pano_sys_nvidia::CUstream,
        runtime: &mut Runtime,
    ) -> Result<()> {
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
        self.launch_on(
            stream,
            &format!("upsample_bilinear_{suffix}"),
            total,
            &mut list,
        )
    }

    fn exec_resample(
        &self,
        op: &MilOp,
        stream: pano_sys_nvidia::CUstream,
        runtime: &mut Runtime,
    ) -> Result<()> {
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
        self.launch_on(stream, &format!("resample_{suffix}"), total, &mut list)
    }

    fn exec_pad(
        &self,
        op: &MilOp,
        stream: pano_sys_nvidia::CUstream,
        runtime: &mut Runtime,
    ) -> Result<()> {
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
        self.launch_on(stream, &format!("pad2d_{suffix}"), total, &mut list)
    }

    fn exec_linear(
        &self,
        op: &MilOp,
        stream: pano_sys_nvidia::CUstream,
        runtime: &mut Runtime,
    ) -> Result<()> {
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
        if !self.bindings.is_empty() && suffix == "h" && rows >= 16 && j >= 16 && k % 16 == 0 {
            return self.tiled_gemm(
                stream,
                [
                    self.slot_ptr(runtime, x)?,
                    self.slot_ptr(runtime, w)?,
                    bias,
                    self.slot_ptr(runtime, &out.name)?,
                ],
                [rows, j, k],
                [0, 0],
                1,
                "gemm_nt",
                false,
            );
        }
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
        self.launch_on(stream, &format!("linear_{suffix}"), total, &mut list)
    }

    fn exec_matmul(
        &self,
        op: &MilOp,
        stream: pano_sys_nvidia::CUstream,
        runtime: &mut Runtime,
    ) -> Result<()> {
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
        if !self.bindings.is_empty()
            && suffix == "h"
            && !(tx && ty)
            && m >= 16
            && j >= 16
            && k % 16 == 0
            && batch <= 65535
        {
            return self.tiled_gemm(
                stream,
                [
                    self.slot_ptr(runtime, x)?,
                    self.slot_ptr(runtime, y)?,
                    0,
                    self.slot_ptr(runtime, &out.name)?,
                ],
                [m, j, k],
                [m * k, k * j],
                batch,
                if tx {
                    "gemm_tn"
                } else if ty {
                    "gemm_nt"
                } else {
                    "gemm_nn"
                },
                false,
            );
        }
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
        self.launch_on(stream, &format!("matmul_{suffix}"), total, &mut list)
    }

    fn exec_softmax(
        &self,
        op: &MilOp,
        stream: pano_sys_nvidia::CUstream,
        runtime: &mut Runtime,
    ) -> Result<()> {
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
        if !self.bindings.is_empty() && suffix == "h" && (32..=1024).contains(&d) && inner == 1 {
            // SAFETY: four independent warps own four rows and disjoint D-float shared slices.
            return unsafe {
                self.function("softmax_rows_h")?.launch_on(
                    stream,
                    [rows.div_ceil(4) as u32, 1, 1],
                    [128, 1, 1],
                    (4 * d * 4) as u32,
                    &mut list,
                )
            };
        }
        self.launch_on(stream, &format!("softmax_{suffix}"), rows, &mut list)
    }

    fn exec_layer_norm(
        &self,
        op: &MilOp,
        stream: pano_sys_nvidia::CUstream,
        runtime: &mut Runtime,
    ) -> Result<()> {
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
        if !self.bindings.is_empty() && suffix == "h" && (32..=1024).contains(&d) {
            // SAFETY: four independent warps own four rows and disjoint D-float shared slices.
            return unsafe {
                self.function("norm_rows_h")?.launch_on(
                    stream,
                    [rows.div_ceil(4) as u32, 1, 1],
                    [128, 1, 1],
                    (4 * d * 4) as u32,
                    &mut list,
                )
            };
        }
        self.launch_on(stream, &format!("layer_norm_{suffix}"), rows, &mut list)
    }

    fn exec_batch_norm(
        &self,
        op: &MilOp,
        stream: pano_sys_nvidia::CUstream,
        runtime: &mut Runtime,
    ) -> Result<()> {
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
        self.launch_on(stream, &format!("batch_norm_{suffix}"), total, &mut list)
    }

    fn exec_reduce_sum(
        &self,
        op: &MilOp,
        index: usize,
        stream: pano_sys_nvidia::CUstream,
        runtime: &mut Runtime,
    ) -> Result<()> {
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
        self.launch_on(stream, &format!("reduce_sum_{suffix}"), total, &mut list)
    }
}
