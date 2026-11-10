// SPDX-License-Identifier: LicenseRef-Proprietary

//! `cstGridSample` 在 librknnrt 上的实现。只在有 RKNN 的平台编译。
//!
//! 理由写在 [`crate::custom_ops`] 的模块文档里。这一份只做四件事：核对张量的形状与类型、
//! 把 fp16 解成 float、调 host 那份重采样、再打回 fp16。**数值不在这里。**
//!
//! 回调是 C 的函数指针，从 librknnrt 的线程里被调用：任何一条路径都不能 panic（会在
//! FFI 边界上直接中止进程），所以这里没有下标访问，标准错误也用不会 panic 的写法。

use core::cell::RefCell;
use core::ffi::{CStr, c_char, c_int};
use core::sync::atomic::{AtomicUsize, Ordering};
use std::io::Write;

use pano_core::half::{decode_binary16, encode_binary16};
use pano_core::{Error, ErrorCode, Status, domain};
use pano_provider_host::{GridSampleOptions, GridSamplePadding, grid_sample_bilinear_batch};
use pano_sys_rockchip::rknn;

use super::{
    GRID_SAMPLE_CUSTOM_OP_TYPE, GRID_SAMPLE_PADDING_BORDER, GRID_SAMPLE_PADDING_REFLECTION,
    GRID_SAMPLE_PADDING_ZEROS,
};
use crate::rknn_handle::{SUCC, terminated_name};

/// 回调是 C 的函数指针，`rknn_custom_op` 里没有可挂用户数据的字段，所以计数只能是模块
/// 里的静态量。用原子量：同一个进程里可以有多个 context，各自在自己的线程里 run。
static INVOCATIONS: AtomicUsize = AtomicUsize::new(0);

const PARAM_INVALID: c_int = rknn::RKNN_ERR_PARAM_INVALID;

/// 每次 compute 都从张量属性重新读几何。**不缓存**：同一个 context 里十个
/// `cstGridSample` 的形状互不相同（288×6×48 与 1152×12×96 两种），缓存上一次的几何会在
/// 第二个节点上算错，而不会报错。
#[derive(Clone, Copy, Default)]
struct Geometry {
    batch: usize,
    channels: usize,
    height: usize,
    width: usize,
    out_height: usize,
    out_width: usize,
}

/// 每帧十次的路径，缓冲按线程复用：1152×1×12×96 的一批解成 float 是 5 MB，每次调用新
/// 分配一遍是白搭。按线程而不是静态：不同 context 可以在不同线程里 run。
#[derive(Default)]
struct Scratch {
    source: Vec<f32>,
    grid: Vec<f32>,
    destination: Vec<f32>,
}

std::thread_local! {
    static SCRATCH: RefCell<Scratch> = RefCell::new(Scratch::default());
}

fn complain(what: &str) {
    // 写标准错误失败时没有更好的去处；不能 panic。
    let _ = writeln!(std::io::stderr(), "cstGridSample: {what}");
}

/// 只接 fp16 与 fp32。模型是 `float_dtype='float16'` 编的，所以实际会是前者；fp32 留着
/// 是因为换配置时它会变，而"类型不对"必须是一次失败。
fn floating_type(kind: rknn::rknn_tensor_type) -> bool {
    kind == rknn::_rknn_tensor_type::RKNN_TENSOR_FLOAT16
        || kind == rknn::_rknn_tensor_type::RKNN_TENSOR_FLOAT32
}

/// 布局。**NHWC 不能当成 NCHW 用**：同一个 dims 数组在两种布局下字节序完全不同，而接错
/// 了只会让流场变形。所以这里只接 NCHW（图里声明的就是它）与 UNDEFINED（运行时对 CPU
/// 张量不一定填），别的如实拒绝并把收到的值说出来。
fn declared_layout(attr: &rknn::rknn_tensor_attr) -> bool {
    if attr.fmt == rknn::_rknn_tensor_format::RKNN_TENSOR_NCHW
        || attr.fmt == rknn::_rknn_tensor_format::RKNN_TENSOR_UNDEFINED
    {
        return true;
    }
    let name = terminated_name(&attr.name).unwrap_or_default();
    complain(&format!(
        "张量 {name} 的布局是 {}，这一层只按 NCHW 解",
        attr.fmt
    ));
    false
}

fn dimension(attr: &rknn::rknn_tensor_attr, index: usize) -> usize {
    attr.dims.get(index).map_or(0, |&value| value as usize)
}

fn element_count(attr: &rknn::rknn_tensor_attr) -> Option<usize> {
    let dims = attr.dims.get(..attr.n_dims as usize)?;
    dims.iter()
        .try_fold(1usize, |count, &value| count.checked_mul(value as usize))
}

/// 张量的数据区，按字节看。
///
/// # Safety
///
/// `tensor.mem.virt_addr` 非空时必须指向至少 `tensor.mem.size` 字节的有效内存，并在返回
/// 的切片存活期间不被别处修改——RKNN 在调用 compute 期间保证这一点。
unsafe fn tensor_bytes(tensor: &rknn::rknn_custom_op_tensor) -> Option<&[u8]> {
    let address = tensor.mem.virt_addr.cast::<u8>();
    if address.is_null() {
        return None;
    }
    // SAFETY: 按本函数的安全约定，address 指向至少 mem.size 字节的有效内存。
    Some(unsafe { core::slice::from_raw_parts(address.cast_const(), tensor.mem.size as usize) })
}

/// 输出张量的数据区，按字节看。
///
/// # Safety
///
/// `memory.virt_addr` 非空时必须指向至少 `memory.size` 字节的有效内存，并在 `'a` 期间
/// 只由返回的切片访问——RKNN 在调用 compute 期间保证输出张量的数据区只由这个算子写。
unsafe fn tensor_bytes_mut<'a>(memory: rknn::rknn_tensor_mem) -> Option<&'a mut [u8]> {
    let address = memory.virt_addr.cast::<u8>();
    if address.is_null() {
        return None;
    }
    // SAFETY: 按本函数的安全约定，address 指向至少 size 字节、只由这个切片访问的内存。
    Some(unsafe { core::slice::from_raw_parts_mut(address, memory.size as usize) })
}

/// 把张量读成 float。fp16 用 Core 里那份精确解码，不依赖平台的半精度类型——后者在
/// fast-math 下的次正规处理是实现定义的。
fn read_floats(
    bytes: Option<&[u8]>,
    attr: &rknn::rknn_tensor_attr,
    expected: usize,
    into: &mut Vec<f32>,
) -> bool {
    if element_count(attr) != Some(expected) {
        complain("张量的元素数与它声明的维度不符");
        return false;
    }
    let Some(bytes) = bytes else {
        complain("张量没有可读的虚拟地址");
        return false;
    };
    into.clear();
    if attr.type_ == rknn::_rknn_tensor_type::RKNN_TENSOR_FLOAT16 {
        let Some(data) = bytes.get(..expected * 2) else {
            complain("fp16 张量的缓冲比它的元素数小");
            return false;
        };
        into.extend(
            data.chunks_exact(2).map(|pair| {
                decode_binary16(u16::from_ne_bytes(pair.try_into().unwrap_or_default()))
            }),
        );
        return true;
    }
    let Some(data) = bytes.get(..expected * 4) else {
        complain("fp32 张量的缓冲比它的元素数小");
        return false;
    };
    into.extend(
        data.chunks_exact(4)
            .map(|word| f32::from_ne_bytes(word.try_into().unwrap_or_default())),
    );
    true
}

fn write_floats(bytes: Option<&mut [u8]>, attr: &rknn::rknn_tensor_attr, from: &[f32]) -> bool {
    let Some(bytes) = bytes else {
        complain("输出张量没有可写的虚拟地址");
        return false;
    };
    if attr.type_ == rknn::_rknn_tensor_type::RKNN_TENSOR_FLOAT16 {
        let Some(target) = bytes.get_mut(..from.len() * 2) else {
            complain("输出的 fp16 缓冲比结果小");
            return false;
        };
        for (pair, &value) in target.chunks_exact_mut(2).zip(from) {
            pair.copy_from_slice(&encode_binary16(value).to_ne_bytes());
        }
        return true;
    }
    let Some(target) = bytes.get_mut(..from.len() * 4) else {
        complain("输出的 fp32 缓冲比结果小");
        return false;
    };
    for (word, &value) in target.chunks_exact_mut(4).zip(from) {
        word.copy_from_slice(&value.to_ne_bytes());
    }
    true
}

/// 取一个整数算子属性。`rknn_custom_op_get_op_attr` 没有返回码，所以"取不到"只能从
/// `n_elems` / `data` 看出来——**默认值不能悄悄用**：`align_corners` 取错会让整张图偏半个
/// 像素，而那不会报错。
fn integer_attribute(context: *mut rknn::rknn_custom_op_context, name: &CStr) -> Option<i64> {
    let mut attribute = rknn::rknn_custom_op_attr::default();
    // SAFETY: context 是 RKNN 交给 compute 的有效算子上下文；name 是有效的 C 字符串；
    // attribute 是本地结构。
    unsafe { rknn::rknn_custom_op_get_op_attr(context, name.as_ptr(), &raw mut attribute) };
    let shown = name.to_string_lossy();
    if attribute.n_elems != 1 || attribute.data.is_null() {
        complain(&format!("取不到整数属性 {shown}"));
        return None;
    }
    let data = attribute.data.cast_const();
    // 每一支读一个对应宽度的整数。`read_unaligned`：属性数据的对齐没有文档保证。
    let value = match attribute.dtype {
        rknn::_rknn_tensor_type::RKNN_TENSOR_INT64 => {
            // SAFETY: dtype 说 data 指向一个 i64，n_elems 为 1；属性归算子上下文所有，本次
            // compute 期间有效。
            unsafe { data.cast::<i64>().read_unaligned() }
        }
        rknn::_rknn_tensor_type::RKNN_TENSOR_INT32 => {
            // SAFETY: 同上，指向一个 i32。
            let raw = unsafe { data.cast::<i32>().read_unaligned() };
            i64::from(raw)
        }
        rknn::_rknn_tensor_type::RKNN_TENSOR_INT16 => {
            // SAFETY: 同上，指向一个 i16。
            let raw = unsafe { data.cast::<i16>().read_unaligned() };
            i64::from(raw)
        }
        rknn::_rknn_tensor_type::RKNN_TENSOR_INT8 => {
            // SAFETY: 同上，指向一个 i8。
            let raw = unsafe { data.cast::<i8>().read_unaligned() };
            i64::from(raw)
        }
        rknn::_rknn_tensor_type::RKNN_TENSOR_UINT8 => {
            // SAFETY: 同上，指向一个 u8。
            let raw = unsafe { data.cast::<u8>().read_unaligned() };
            i64::from(raw)
        }
        other => {
            complain(&format!("属性 {shown} 的类型 {other} 不是整数"));
            return None;
        }
    };
    Some(value)
}

fn read_geometry(
    source: &rknn::rknn_tensor_attr,
    grid: &rknn::rknn_tensor_attr,
    destination: &rknn::rknn_tensor_attr,
) -> Option<Geometry> {
    if source.n_dims != 4 || grid.n_dims != 4 || destination.n_dims != 4 {
        complain("三个张量都必须是四维的");
        return None;
    }
    if !declared_layout(source) || !declared_layout(grid) || !declared_layout(destination) {
        return None;
    }
    if !floating_type(source.type_)
        || !floating_type(grid.type_)
        || !floating_type(destination.type_)
    {
        complain("三个张量都必须是 fp16 或 fp32");
        return None;
    }
    if dimension(grid, 3) != 2 {
        complain("坐标张量的最后一维必须是 2（xy）");
        return None;
    }
    let geometry = Geometry {
        batch: dimension(source, 0),
        channels: dimension(source, 1),
        height: dimension(source, 2),
        width: dimension(source, 3),
        out_height: dimension(grid, 1),
        out_width: dimension(grid, 2),
    };
    if dimension(grid, 0) != geometry.batch {
        complain("源与坐标的批必须相同");
        return None;
    }
    // 输出的形状由 `shape_infer` 在编译期定；这里核对一遍，对不上说明两侧的推断不一致，
    // 而那会让后续算子读到错位的字节。
    if dimension(destination, 0) != geometry.batch
        || dimension(destination, 1) != geometry.channels
        || dimension(destination, 2) != geometry.out_height
        || dimension(destination, 3) != geometry.out_width
    {
        complain("输出的形状与 [N,C,Hout,Wout] 不符");
        return None;
    }
    Some(geometry)
}

fn padding_for(code: i64) -> Option<GridSamplePadding> {
    match code {
        GRID_SAMPLE_PADDING_ZEROS => Some(GridSamplePadding::Zeros),
        GRID_SAMPLE_PADDING_BORDER => Some(GridSamplePadding::Border),
        GRID_SAMPLE_PADDING_REFLECTION => Some(GridSamplePadding::Reflection),
        // 穷举，**不给默认**：导出器与这里的编码错开时，落到零填充上会让 warp 的边缘
        // 变黑，而那看起来像是模型的问题。
        _ => {
            complain(&format!("padding 属性是 {code}，只认 0/1/2"));
            None
        }
    }
}

fn product(values: &[usize]) -> Option<usize> {
    values
        .iter()
        .try_fold(1usize, |total, &value| total.checked_mul(value))
}

/// 两进一出的那次计算。张量已确认非空、数量正确。
fn compute(
    context: *mut rknn::rknn_custom_op_context,
    source: &rknn::rknn_custom_op_tensor,
    grid: &rknn::rknn_custom_op_tensor,
    destination: &rknn::rknn_custom_op_tensor,
) -> c_int {
    let Some(geometry) = read_geometry(&source.attr, &grid.attr, &destination.attr) else {
        return PARAM_INVALID;
    };
    let (Some(align_corners), Some(padding)) = (
        integer_attribute(context, c"align_corners"),
        integer_attribute(context, c"padding"),
    ) else {
        return PARAM_INVALID;
    };
    let Some(padding) = padding_for(padding) else {
        return PARAM_INVALID;
    };
    let options = GridSampleOptions {
        align_corners: align_corners != 0,
        padding,
    };
    let counts = (
        product(&[
            geometry.batch,
            geometry.channels,
            geometry.height,
            geometry.width,
        ]),
        product(&[geometry.batch, geometry.out_height, geometry.out_width, 2]),
        product(&[
            geometry.batch,
            geometry.channels,
            geometry.out_height,
            geometry.out_width,
        ]),
    );
    let (Some(source_count), Some(grid_count), Some(destination_count)) = counts else {
        complain("张量的元素数溢出");
        return PARAM_INVALID;
    };

    let outcome = SCRATCH.try_with(|scratch| {
        let Ok(mut scratch) = scratch.try_borrow_mut() else {
            complain("同一线程上的 compute 重入");
            return PARAM_INVALID;
        };
        let scratch = &mut *scratch;
        // SAFETY: RKNN 在 compute 期间保证输入张量的数据区有效、不被修改。
        let source_bytes = unsafe { tensor_bytes(source) };
        // SAFETY: 同上。
        let grid_bytes = unsafe { tensor_bytes(grid) };
        if !read_floats(
            source_bytes,
            &source.attr,
            source_count,
            &mut scratch.source,
        ) || !read_floats(grid_bytes, &grid.attr, grid_count, &mut scratch.grid)
        {
            return PARAM_INVALID;
        }
        scratch.destination.clear();
        scratch.destination.resize(destination_count, 0.0);
        if let Err(error) = grid_sample_bilinear_batch(
            &scratch.source,
            geometry.batch,
            geometry.channels,
            geometry.height,
            geometry.width,
            &scratch.grid,
            geometry.out_height,
            geometry.out_width,
            &mut scratch.destination,
            options,
        ) {
            complain(error.message());
            return PARAM_INVALID;
        }
        // SAFETY: RKNN 在 compute 期间保证输出张量的数据区有效，且只由这个算子写；它与
        // 两个输入是不同的张量。
        let destination_bytes = unsafe { tensor_bytes_mut(destination.mem) };
        if !write_floats(destination_bytes, &destination.attr, &scratch.destination) {
            return PARAM_INVALID;
        }
        SUCC
    });
    let Ok(code) = outcome else {
        complain("线程局部缓冲已经销毁");
        return PARAM_INVALID;
    };
    if code == SUCC {
        INVOCATIONS.fetch_add(1, Ordering::Relaxed);
    }
    code
}

/// `rknn_custom_op::compute` 回调。
///
/// # Safety
///
/// 由 librknnrt 调用：`inputs` 指向 `input_count` 个、`outputs` 指向 `output_count` 个有效
/// 的张量描述，`context` 是有效的算子上下文；它们在调用期间都有效。
unsafe extern "C" fn compute_grid_sample(
    context: *mut rknn::rknn_custom_op_context,
    inputs: *mut rknn::rknn_custom_op_tensor,
    input_count: u32,
    outputs: *mut rknn::rknn_custom_op_tensor,
    output_count: u32,
) -> c_int {
    if context.is_null()
        || inputs.is_null()
        || outputs.is_null()
        || input_count != 2
        || output_count != 1
    {
        complain("必须是两进一出");
        return PARAM_INVALID;
    }
    // SAFETY: 按本函数的安全约定，inputs 指向 2 个有效的张量描述（数量刚核对过），调用
    // 期间有效。
    let inputs = unsafe { core::slice::from_raw_parts(inputs.cast_const(), 2) };
    // SAFETY: 按本函数的安全约定，outputs 指向 1 个有效的张量描述，调用期间有效。
    let destination = unsafe { &*outputs.cast_const() };
    let [source, grid] = inputs else {
        return PARAM_INVALID;
    };
    compute(context, source, grid, destination)
}

pub(super) fn register_grid_sample_custom_op(context_handle: u64) -> Status {
    if context_handle == 0 {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::InvalidArgument,
            "注册自定义算子需要一个已经 init 过的 context",
        ));
    }
    let mut op = rknn::rknn_custom_op {
        version: 1,
        target: rknn::_rknn_target_type::RKNN_TARGET_TYPE_CPU,
        compute: Some(compute_grid_sample),
        // `compute_native` 厂商标注"not supported now, set it to nullptr"。
        compute_native: None,
        ..rknn::rknn_custom_op::default()
    };
    // OpenCL 的那三个字段留空：target 是 CPU，没有 kernel 源码。类型名按 C 字符串写入，
    // 末尾保留终止符。
    let name = GRID_SAMPLE_CUSTOM_OP_TYPE.as_bytes();
    let capacity = op.op_type.len().saturating_sub(1);
    for (slot, &byte) in op.op_type.iter_mut().zip(name.iter().take(capacity)) {
        *slot = c_char::from_ne_bytes([byte]);
    }
    // SAFETY: context_handle 是一个已经 init 过的 rknn_context（调用方的约定，见公开
    // 函数文档）；op 是本地的有效描述，RKNN 在注册时复制它；数量为 1。
    let code = unsafe { rknn::rknn_register_custom_ops(context_handle, &raw mut op, 1) };
    if code != SUCC {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::Unsupported,
            format!("注册自定义算子 {GRID_SAMPLE_CUSTOM_OP_TYPE} 失败：{code}"),
        ));
    }
    Ok(())
}

pub(super) fn grid_sample_custom_op_invocations() -> usize {
    INVOCATIONS.load(Ordering::Relaxed)
}
