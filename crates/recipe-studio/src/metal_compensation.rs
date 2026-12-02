// SPDX-License-Identifier: LicenseRef-Proprietary

//! 补偿的 Metal 后端：统计前置（裁剪 + 缩放 + 模糊）、像素统计、校正与补偿融合。
//!
//! GPU 做图像工作，边界与归约结果交回 host；统计求解器与它们的跨帧历史仍然留在
//! [`AiCompensationDriver`](crate::ai_compensation::AiCompensationDriver) 里。
//!
//! ## 数值
//!
//! C++ 源文件带 `#pragma clang fp contract(off)`：这里 host 侧的每一处浮点运算都按 C++
//! 的顺序与类型逐字写出，只有 C++ 显式的 `std::fma` 写成 `mul_add`。着色器原文在
//! `shaders/metal_compensation.metal`，其后按 C++ 相邻字符串字面量的顺序拼上
//! `shaders/metal_compensation_statistics.metal`。
//!
//! ## 句柄
//!
//! [`MetalCompensation`] 是一个可复制的共享句柄（C++ 的 `shared_ptr<MetalCompensation>`）：
//! 克隆得到同一份 GPU 状态。驱动通过 [`SharedAiCompensationStatistics`] 持有它的一份克隆，
//! 后端另持一份具体类型的克隆调用 [`MetalCompensation::prepare_analysis_in_batch`]——这
//! 取代了 C++ 的 `dynamic_pointer_cast`。
//!
//! ## 借出的统计图
//!
//! 常驻模式（`require_shared_inputs`）下统计图直接借出 GPU 共享缓冲，不拷回 host。借出
//! 期间（持有者存活）不允许再做一次前置：那会覆写正被读的缓冲。

use core::ffi::c_void;
use core::ptr;
use std::any::Any;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use pano_contracts::{ChannelOrder, ImageDescriptor, Rect, SampleType, SeamColumnRoi};
use pano_core::half::{decode_binary16, encode_binary16};
use pano_core::{Error, ErrorCode, Result, Status, domain};
use pano_provider_host::{
    AiCompensation, ColorColumnGeometry, ColorStatistics, CompensationDevice,
    CompensationPreparedImages, EdgeFrameInput, HalfRounding, HistogramStatistics, ImageBuffer,
    ImageSpan, WarpedMaskBoundaries, blend_compensated_seam, collect_color_statistics,
    collect_edge_frame_input, collect_histogram_statistics, metal_fast_reciprocal,
    studio_compensated_seam_blend,
};
use pano_provider_metal::resource_cache::as_bytes;
use pano_provider_metal::{
    AutoreleasePool, ComputeDispatch, MappedBuffer, MetalCommandBatch, MetalContext, MetalObject,
    MetalResourceCache, borrow_shared_buffer, encode_compute,
};

use crate::ai_compensation::{
    AiCompensationAnalysisInputs, AiCompensationPreparedViews, AiCompensationStatistics,
    AiCompensationThresholds, AiCompensationWindow, LentStatisticsViews,
    SharedAiCompensationStatistics,
};
use crate::compensation_statistics::{
    CompensationCollectedStatistics, CompensationPixelStatistics, LentComparison,
};

/// 补偿库的 MSL：内联那一段之后拼上统计核，顺序与 C++ 的相邻字面量一致。
const SOURCE: &str = concat!(
    include_str!("../shaders/metal_compensation.metal"),
    include_str!("../shaders/metal_compensation_statistics.metal")
);

/// 着色器的常量块。布局与 MSL 的 `struct P` 逐字段一致。
#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
struct Params {
    w: u32,
    h: u32,
    sw: u32,
    sh: u32,
    top: u32,
    roi: u32,
    eye: u32,
    red: u32,
    iw: f32,
    ih: f32,
    ish: f32,
    ie: f32,
    offsets: [f32; 4],
    factors: [f32; 4],
    col_begin: u32,
    col_count: u32,
    optical_flow: u32,
}

fn platform_error(code: ErrorCode, message: impl Into<String>) -> Error {
    Error::new(domain::PLATFORM, code, message)
}

fn invalid(message: impl Into<String>) -> Error {
    platform_error(ErrorCode::InvalidArgument, message)
}

fn null_buffer() -> MappedBuffer {
    MappedBuffer {
        buffer: ptr::null_mut(),
        contents: ptr::null_mut(),
    }
}

/// C++ 的 `std::min(a, b)`：`b < a ? b : a`。
fn cpp_min(a: f32, b: f32) -> f32 {
    if b < a { b } else { a }
}

/// C++ 的 `std::max(a, b)`：`a < b ? b : a`。
fn cpp_max(a: f32, b: f32) -> f32 {
    if a < b { b } else { a }
}

fn validate(a: &ImageSpan<'_>, b: &ImageSpan<'_>) -> Status {
    a.validate()?;
    b.validate()?;
    let x = &a.descriptor;
    let y = &b.descriptor;
    if x.width != y.width
        || x.height != y.height
        || x.channels != y.channels
        || x.sample != y.sample
        || x.sample != SampleType::Unorm8
        || x.bits_per_sample != 8
        || !x.has_alpha
        || !y.has_alpha
        || (x.channels != ChannelOrder::Bgra && x.channels != ChannelOrder::Rgba)
        || x.width > 16384
        || x.height > 16384
    {
        return Err(invalid("Invalid Metal compensation image pair"));
    }
    Ok(())
}

/// 红通道在像素里的位置：BGRA 是 2，RGBA 是 0。
fn red_index(descriptor: &ImageDescriptor) -> u32 {
    if descriptor.channels == ChannelOrder::Bgra {
        2
    } else {
        0
    }
}

/// 把字节写进 shared 缓冲的 `offset` 处。
///
/// # Safety
///
/// `buffer.contents` 指向至少 `offset + bytes.len()` 个可写字节，且此刻没有 GPU 工作在
/// 访问它们。
unsafe fn write_buffer(buffer: &MappedBuffer, offset: usize, bytes: &[u8]) {
    // SAFETY: 调用方保证 `offset` 在缓冲范围内。
    let target = unsafe { buffer.contents.cast::<u8>().add(offset) };
    // SAFETY: 调用方保证目标范围可写；源是独立的 host 切片，两者不重叠。
    unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), target, bytes.len()) };
}

/// 从 shared 缓冲读出 `count` 个元素。
///
/// # Safety
///
/// `contents` 指向至少 `count` 个已初始化、按 `T` 对齐的元素，且写它们的 GPU 工作已经
/// 完成。
unsafe fn read_buffer<T: Copy>(contents: *const c_void, count: usize) -> Vec<T> {
    // SAFETY: 调用方保证范围、对齐与完成。
    let values = unsafe { core::slice::from_raw_parts(contents.cast::<T>(), count) };
    values.to_vec()
}

/// 编码一次 compute。常量块是任意 `#[repr(C)]` 的参数结构。
#[expect(clippy::too_many_arguments, reason = "一次派发的全部要素")]
pub(crate) fn dispatch_params<T>(
    context: &MetalContext,
    command: MetalObject,
    name: &str,
    params: &T,
    width: usize,
    height: usize,
    buffers: &[MetalObject],
    textures: &[MetalObject],
) -> Status {
    let pipeline = context.compute_pipeline(name)?;
    let dispatch = ComputeDispatch {
        pipeline,
        textures,
        constants: ptr::from_ref(params).cast(),
        constants_size: core::mem::size_of::<T>(),
        width,
        height,
        buffers,
    };
    // SAFETY: `command` 是本模块从命令批取得、尚未提交的命令缓冲；管线来自同一上下文；
    // 缓冲与纹理都是缓存、借用或调用方保证存活的 Metal 对象，并与 kernel 的绑定一致；
    // 常量块指向 `params` 的 `size_of::<T>()` 个字节。
    unsafe { encode_compute(command, &dispatch) }
}

fn dispatch(
    context: &MetalContext,
    command: MetalObject,
    name: &str,
    params: &Params,
    buffers: &[MetalObject],
    height: usize,
) -> Status {
    dispatch_params(
        context,
        command,
        name,
        params,
        params.w as usize,
        height,
        buffers,
        &[],
    )
}

/// 取一个命令缓冲，编码，提交并等待。`encode` 收到的命令缓冲只编码、不提交。
pub(crate) fn run_command(
    context: &MetalContext,
    label: &'static str,
    encode: impl FnOnce(MetalObject) -> Status,
) -> Status {
    let batch = MetalCommandBatch::create(context, Some(label))?;
    if !batch.append(encode, true)? {
        return Err(platform_error(
            ErrorCode::InternalError,
            "新建的 Metal 命令批拒绝了编码",
        ));
    }
    Ok(())
}

/// 互斥量保护的那一部分状态。
///
/// # Invariants
///
/// 每个 [`MappedBuffer`] 为空，或是 `cache` 持有的存活缓冲。
struct Locked {
    cache: MetalResourceCache,
    statistics_buffers: [MappedBuffer; 2],
    comparison_buffer: MappedBuffer,
    statistics_width: u32,
    statistics_height: u32,
}

// SAFETY: 缓冲指针都指向 `cache` 持有的 Metal 共享缓冲；它们只在互斥锁内被访问，Metal
// 对象的引用计数操作是线程安全的。
unsafe impl Send for Locked {}

struct HistogramWork {
    counts: MappedBuffer,
    hist: MappedBuffer,
    gray: MappedBuffer,
    mask: MappedBuffer,
}

struct EdgeWork {
    counts: MappedBuffer,
    curves: MappedBuffer,
    infos: MappedBuffer,
    bins: MappedBuffer,
}

const EDGE_INFO_FLOATS: usize = 2 * 32 * 1920;

impl Locked {
    /// 把一张图送上 GPU：借用已有的统计缓冲、零拷贝借用页对齐的 host 内存，否则拷进
    /// 槽位缓冲。
    ///
    /// 调用方必须持有一个自动释放池，并在本次调用的命令完成之前保持 `image` 存活。
    fn upload(
        &mut self,
        shared: &Shared,
        slot: &str,
        image: &ImageSpan<'_>,
        small_statistics: bool,
    ) -> Result<MappedBuffer> {
        let width = image.descriptor.width as usize;
        let height = image.descriptor.height as usize;
        let address = image.data.as_ptr().cast::<c_void>();
        if small_statistics
            && shared.views_live.load(Ordering::Acquire)
            && image.descriptor.width == self.statistics_width
            && image.descriptor.height == self.statistics_height
            && image.row_stride == self.statistics_width as usize * 4
        {
            for view in &self.statistics_buffers {
                if view.contents.cast_const() == address {
                    return Ok(*view);
                }
            }
            if self.comparison_buffer.contents.cast_const() == address {
                return Ok(self.comparison_buffer);
            }
        }
        if image.row_stride == width * 4 {
            // SAFETY: 设备存活；`image` 经过校验，覆盖 `row_stride * height` 字节；调用方
            // 持有自动释放池，并让 `image` 活到命令完成。GPU 只读这段内存。
            let borrowed = unsafe {
                borrow_shared_buffer(shared.context.device(), address, image.row_stride * height)
            };
            if !borrowed.is_null() {
                return Ok(MappedBuffer {
                    buffer: borrowed,
                    contents: address.cast_mut(),
                });
            }
        }
        if shared.require_shared_inputs
            && !(small_statistics
                && image.descriptor.width <= 1920
                && image.descriptor.height <= 16384)
        {
            return Err(platform_error(
                ErrorCode::Unsupported,
                "Resident compensation requires page-aligned shared Metal buffers",
            ));
        }
        let buffer = self.cache.buffer(slot, width * height * 4)?;
        for y in 0..height {
            let row = image
                .row(y)
                .get(..width * 4)
                .ok_or_else(|| platform_error(ErrorCode::OutOfBounds, "补偿输入的行越界"))?;
            // SAFETY: 缓冲至少 `width * height * 4` 字节，这一行写在 `y * width * 4` 处；
            // 槽位缓冲此刻没有在途的 GPU 工作（调用方持有互斥锁并同步等待）。
            unsafe { write_buffer(&buffer, y * width * 4, row) };
        }
        Ok(buffer)
    }

    /// 0..255 的归一化表；`half` 为真时经 binary16 往返一次。
    fn normalized(&mut self, half: bool) -> Result<MappedBuffer> {
        let made = self.cache.buffer(
            if half { "stats.half" } else { "stats.float" },
            256 * core::mem::size_of::<f32>(),
        )?;
        let mut values = [0.0_f32; 256];
        for (i, value) in values.iter_mut().enumerate() {
            let v = i as f32 / 255.0;
            *value = if half {
                decode_binary16(encode_binary16(v))
            } else {
                v
            };
        }
        // SAFETY: 缓冲至少 1024 字节；互斥锁内、同步提交，此刻没有 GPU 在用它。
        unsafe { write_buffer(&made, 0, as_bytes(&values)) };
        Ok(made)
    }

    #[expect(clippy::too_many_arguments, reason = "与 C++ 的编码入口逐参数对应")]
    fn encode_histogram(
        &mut self,
        context: &MetalContext,
        command: MetalObject,
        first: MappedBuffer,
        second: MappedBuffer,
        mut p: Params,
        masked: f32,
        valid: f32,
        prefix: &str,
    ) -> Result<HistogramWork> {
        let w = p.w as usize;
        let h = p.h as usize;
        p.iw = masked;
        p.ih = valid;
        let norm = self.normalized(true)?;
        let counts = self.cache.buffer(&format!("{prefix}counts"), w * 3 * 4)?;
        let hist = self
            .cache
            .buffer(&format!("{prefix}histogram"), w * 48 * 4)?;
        let gray = self.cache.buffer(&format!("{prefix}gray"), w * 4 * 4)?;
        let mask = self.cache.buffer(&format!("{prefix}mask"), w * h * 4)?;
        let buffers = [
            first.buffer,
            second.buffer,
            norm.buffer,
            counts.buffer,
            hist.buffer,
            gray.buffer,
            mask.buffer,
        ];
        dispatch(context, command, "statHistogram", &p, &buffers, 1)?;
        Ok(HistogramWork {
            counts,
            hist,
            gray,
            mask,
        })
    }

    #[expect(clippy::too_many_arguments, reason = "与 C++ 的编码入口逐参数对应")]
    fn encode_edge(
        &mut self,
        context: &MetalContext,
        command: MetalObject,
        first: MappedBuffer,
        second: MappedBuffer,
        mut p: Params,
        threshold: f32,
        prefix: &str,
    ) -> Result<EdgeWork> {
        let w = p.w as usize;
        let h = p.h;
        p.iw = threshold;
        p.ih = metal_fast_reciprocal(h as f32);
        let norm = self.normalized(true)?;
        let reciprocals = self
            .cache
            .buffer(&format!("{prefix}reciprocals"), (h as usize + 1) * 4 * 4)?;
        let counts = self
            .cache
            .buffer(&format!("{prefix}edge.counts"), w * 3 * 4)?;
        let curves = self
            .cache
            .buffer(&format!("{prefix}edge.curves"), w * 4 * 4)?;
        let infos = self
            .cache
            .buffer(&format!("{prefix}edge.infos"), EDGE_INFO_FLOATS * 4)?;
        let bins = self
            .cache
            .buffer(&format!("{prefix}edge.bins"), 2 * w * 16 * 4)?;
        let mut r = vec![0.0_f32; (h as usize + 1) * 4];
        for n in 0..=h {
            let base = n as usize * 4;
            r[base] = if n > 1 {
                metal_fast_reciprocal(n as f32 - 1.0)
            } else {
                0.0
            };
            r[base + 1] = if n == 0 {
                0.1
            } else {
                cpp_max(0.1, 4.0 * metal_fast_reciprocal(n as f32))
            };
            r[base + 2] = metal_fast_reciprocal((n as f32).mul_add(0.4, 1e-5));
            r[base + 3] = 0.0;
        }
        // SAFETY: 缓冲至少 `(h + 1) * 16` 字节；互斥锁内、此刻没有 GPU 在用它。
        unsafe { write_buffer(&reciprocals, 0, as_bytes(&r)) };
        // SAFETY: 缓冲至少 `EDGE_INFO_FLOATS * 4` 字节；此刻没有 GPU 在用它。
        unsafe { ptr::write_bytes(infos.contents.cast::<u8>(), 0, EDGE_INFO_FLOATS * 4) };
        let buffers = [
            first.buffer,
            second.buffer,
            norm.buffer,
            reciprocals.buffer,
            counts.buffer,
            curves.buffer,
            infos.buffer,
            bins.buffer,
        ];
        dispatch(context, command, "statEdge", &p, &buffers, 1)?;
        Ok(EdgeWork {
            counts,
            curves,
            infos,
            bins,
        })
    }
}

/// 读出直方图统计。调用方保证写这些缓冲的命令已经完成。
fn read_histogram(
    work: &HistogramWork,
    descriptor: ImageDescriptor,
    copy_mask: bool,
) -> Result<HistogramStatistics> {
    let w = descriptor.width as usize;
    let h = descriptor.height as usize;
    let mut out = HistogramStatistics::default();
    if copy_mask {
        let mut image = ImageBuffer::allocate(descriptor)?;
        // SAFETY: 遮罩缓冲至少 `w * h * 4` 字节，命令已完成。
        let mask: Vec<u8> = unsafe { read_buffer(work.mask.contents, w * h * 4) };
        let target = image
            .pixels
            .get_mut(..w * h * 4)
            .ok_or_else(|| platform_error(ErrorCode::OutOfBounds, "比较图尺寸不符"))?;
        target.copy_from_slice(&mask);
        out.comparison = image;
    }
    // SAFETY: 计数缓冲至少 `3 * w` 个 i32，命令已完成。
    let c: Vec<i32> = unsafe { read_buffer(work.counts.contents, 3 * w) };
    out.valid_left = c[..w].to_vec();
    out.valid_right = c[w..2 * w].to_vec();
    out.matches = c[2 * w..3 * w].to_vec();
    // SAFETY: 直方图缓冲至少 `48 * w` 个 i32，命令已完成。
    out.histogram = unsafe { read_buffer(work.hist.contents, w * 48) };
    // SAFETY: 灰度和缓冲至少 `4 * w` 个 f32，命令已完成。
    out.gray = unsafe { read_buffer(work.gray.contents, w * 4) };
    Ok(out)
}

/// 读出边缘补偿的整帧输入。调用方保证写这些缓冲的命令已经完成。
fn read_edge(work: &EdgeWork, w: usize) -> EdgeFrameInput {
    let mut out = EdgeFrameInput::default();
    // SAFETY: 计数缓冲至少 `3 * w` 个 i32，命令已完成。
    let c: Vec<i32> = unsafe { read_buffer(work.counts.contents, 3 * w) };
    // SAFETY: 曲线缓冲至少 `4 * w` 个 f32，命令已完成。
    let v: Vec<f32> = unsafe { read_buffer(work.curves.contents, 4 * w) };
    for i in 0..3 {
        out.columns[i] = c[i * w..(i + 1) * w].to_vec();
    }
    for i in 0..4 {
        out.curves[i] = v[i * w..(i + 1) * w].to_vec();
    }
    // SAFETY: 信息缓冲至少 `EDGE_INFO_FLOATS` 个 f32，命令已完成。
    let infos: Vec<f32> = unsafe { read_buffer(work.infos.contents, EDGE_INFO_FLOATS) };
    // SAFETY: 分箱缓冲至少 `2 * w * 16` 个 i32，命令已完成。
    let bins: Vec<i32> = unsafe { read_buffer(work.bins.contents, 2 * w * 16) };
    let block_width = (w / 64).max(1);
    for eye in 0..2 {
        out.light_infos[eye] = infos[eye * 32 * 1920..(eye + 1) * 32 * 1920].to_vec();
        let mut histogram = vec![0_i32; 1024];
        for x in 0..w {
            let block = (x / block_width).min(63);
            for k in 0..16 {
                histogram[block * 16 + k] += bins[(eye * w + x) * 16 + k];
            }
        }
        out.histogram[eye] = histogram;
    }
    out
}

/// 一个 [`MetalCompensation`] 句柄背后的共享状态。
struct Shared {
    require_shared_inputs: bool,
    gpu_statistics: bool,
    context: MetalContext,
    locked: Mutex<Locked>,
    views_live: AtomicBool,
    column_roi: AtomicU64,
}

/// 前置结果怎么交出去。
#[derive(Clone, Copy, PartialEq, Eq)]
enum Lend {
    /// 拷回 host 的两对图。
    Copy,
    /// 借出两张统计图。
    Views,
    /// 借出两张统计图与本次比较遮罩。
    ViewsWithComparison,
}

/// 前置结果。借出模式下 `images` 为空。
struct PrepareOutcome {
    images: CompensationPreparedImages,
    views: Option<Arc<ResidentStatistics>>,
}

/// 前置里追加的统计编码：拿到同一个命令缓冲与两张模糊图。
type PreparedConsumer<'a> =
    dyn FnMut(&mut Locked, &MetalContext, MetalObject, [MetalObject; 2]) -> Status + 'a;

/// 融合结果的消费者：拿到上下文、命令缓冲与输出缓冲（紧密排列的 4 通道 8 位），只编码、
/// 不提交。
pub type BlendedConsumer<'a> = dyn FnMut(&MetalContext, MetalObject, MetalObject) -> Status + 'a;

/// 校正结果的消费者：拿到上下文、命令缓冲与两张校正后的紧密排列缓冲，只编码、不提交。
/// 两张缓冲在同步调用返回之前有效。
pub type CorrectedConsumer<'a> =
    dyn FnMut(&MetalContext, MetalObject, [MetalObject; 2]) -> Status + 'a;

/// 借出的统计图（与可选的比较遮罩）。释放时撤销"视图仍存活"的标记。
///
/// # Invariants
///
/// 每个非空指针指向 `shared` 的缓存持有的共享缓冲，至少 `width * height * 4` 字节、写它
/// 的命令已经完成；本值存活期间 `views_live` 为真，前置被拒绝，这些槽位不会被覆写或重建。
struct ResidentStatistics {
    shared: Arc<Shared>,
    statistics: [*const u8; 2],
    comparison: *const u8,
    descriptor: ImageDescriptor,
}

// SAFETY: 指针指向的缓冲在本值存活期间只读、不被重建（见类型不变量）；`Shared` 本身是
// Send + Sync。
unsafe impl Send for ResidentStatistics {}
// SAFETY: 同上，所有访问都是只读的。
unsafe impl Sync for ResidentStatistics {}

impl ResidentStatistics {
    fn view(&self, data: *const u8) -> ImageSpan<'_> {
        let stride = self.descriptor.width as usize * 4;
        let length = stride * self.descriptor.height as usize;
        let data = if data.is_null() {
            &[][..]
        } else {
            // SAFETY: 按类型不变量，非空指针覆盖 `length` 字节，在 `self` 存活期间不被改写。
            unsafe { core::slice::from_raw_parts(data, length) }
        };
        ImageSpan {
            data,
            row_stride: stride,
            descriptor: self.descriptor,
        }
    }
}

impl LentStatisticsViews for ResidentStatistics {
    fn statistics(&self) -> [ImageSpan<'_>; 2] {
        [self.view(self.statistics[0]), self.view(self.statistics[1])]
    }
}

impl LentComparison for ResidentStatistics {
    fn comparison(&self) -> ImageSpan<'_> {
        self.view(self.comparison)
    }
}

impl Drop for ResidentStatistics {
    fn drop(&mut self) {
        self.shared.views_live.store(false, Ordering::Release);
    }
}

/// 补偿的 Metal 后端。可复制的共享句柄，见模块文档。
#[derive(Clone)]
pub struct MetalCompensation {
    shared: Arc<Shared>,
}

impl core::fmt::Debug for MetalCompensation {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("MetalCompensation")
            .field("require_shared_inputs", &self.shared.require_shared_inputs)
            .field("gpu_statistics", &self.shared.gpu_statistics)
            .finish_non_exhaustive()
    }
}

/// 高斯核的六个权重（C++ 的十六进制浮点字面量，按位写出）。
const BLUR_WEIGHTS: [u32; 6] = [
    0x3e85_b418,
    0x3e57_de27,
    0x3de3_18e2,
    0x3d1b_a315,
    0x3c0b_106f,
    0x3aa3_c24f,
];

/// 补偿边缘斜坡的余量系数（C++ 的 `0.050000011920928955f`）。
const RAMP_MARGIN: u32 = 0x3d4c_ccd0;

impl MetalCompensation {
    /// 建一个后端：初始化自己的 Metal 上下文并编译补偿库。
    ///
    /// `require_shared_inputs` 为真时是每会话一份的常驻模式：输入必须能零拷贝借用，统计图
    /// 借出而不拷回。`gpu_statistics` 为假时像素统计走 host 核。
    ///
    /// # Errors
    ///
    /// Metal 不可用或着色器编译失败时返回错误。
    pub fn create(require_shared_inputs: bool, gpu_statistics: bool) -> Result<Self> {
        let context = MetalContext::new();
        context.initialize(SOURCE, false)?;
        let cache = MetalResourceCache::new(&context);
        // INVARIANT: 所有缓冲句柄都为空。
        let locked = Locked {
            cache,
            statistics_buffers: [null_buffer(); 2],
            comparison_buffer: null_buffer(),
            statistics_width: 0,
            statistics_height: 0,
        };
        Ok(Self {
            shared: Arc::new(Shared {
                require_shared_inputs,
                gpu_statistics,
                context,
                locked: Mutex::new(locked),
                views_live: AtomicBool::new(false),
                column_roi: AtomicU64::new(SeamColumnRoi::full().pack()),
            }),
        })
    }

    /// 设置下一次 `correct_into` / `correct_and_consume` 的高分辨局部列窗口。
    pub fn set_column_roi(&self, roi: SeamColumnRoi) {
        self.shared.column_roi.store(roi.pack(), Ordering::Release);
    }

    /// 读取当前生效的高分辨局部列窗口。
    #[must_use]
    pub fn column_roi(&self) -> SeamColumnRoi {
        SeamColumnRoi::unpack(self.shared.column_roi.load(Ordering::Acquire))
    }

    /// 把这个句柄的一份克隆包成驱动收的共享前置口。两者指向同一份 GPU 状态。
    #[must_use]
    pub fn shared_statistics(&self) -> SharedAiCompensationStatistics {
        Arc::new(Mutex::new(self.clone()))
    }

    fn lock(&self) -> Result<MutexGuard<'_, Locked>> {
        self.shared
            .locked
            .lock()
            .map_err(|_| platform_error(ErrorCode::InternalError, "Metal 补偿的互斥量已中毒"))
    }

    /// 能否把统计追加进上游的命令批（常驻模式且统计走 GPU）。
    #[must_use]
    pub fn can_batch_analysis(&self) -> bool {
        self.shared.require_shared_inputs && self.shared.gpu_statistics
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "与 C++ 的 prepareImpl 逐参数对应"
    )]
    fn prepare_impl(
        &self,
        first: &ImageSpan<'_>,
        second: &ImageSpan<'_>,
        window: &AiCompensationWindow,
        lend: Lend,
        mut consume: Option<&mut PreparedConsumer<'_>>,
        batch: Option<&Arc<MetalCommandBatch>>,
        source_buffers: Option<[MetalObject; 2]>,
    ) -> Result<PrepareOutcome> {
        validate(first, second)?;
        let AiCompensationWindow {
            top,
            roi_height: roi,
            width,
            height,
        } = *window;
        if width == 0
            || height == 0
            || width > 16384
            || height > 16384
            || roi == 0
            || top >= first.descriptor.height
            || roi > first.descriptor.height - top
        {
            return Err(invalid("Invalid compensation ROI/grid"));
        }
        let mut locked = self.lock()?;
        if self.shared.views_live.load(Ordering::Acquire) {
            return Err(platform_error(
                ErrorCode::NotReady,
                "Compensation statistics views still in use",
            ));
        }
        let shared = &*self.shared;
        let context = &shared.context;
        let _pool = AutoreleasePool::new();
        let mut p = Params {
            w: width,
            h: height,
            sw: first.descriptor.width,
            sh: first.descriptor.height,
            top,
            roi,
            iw: metal_fast_reciprocal(width as f32),
            ih: metal_fast_reciprocal(height as f32),
            ..Params::default()
        };
        p.ish = metal_fast_reciprocal(p.sh as f32);
        let w = BLUR_WEIGHTS.map(f32::from_bits);
        p.offsets[1] = 1.0 + w[2] / (w[1] + w[2]);
        p.offsets[2] = 3.0 + w[4] / (w[3] + w[4]);
        p.offsets[3] = 5.0;
        p.factors[0] = w[0];
        p.factors[1] = w[1] + w[2];
        p.factors[2] = w[3] + w[4];
        p.factors[3] = w[5];
        let mut descriptor = first.descriptor;
        descriptor.width = width;
        descriptor.height = height;
        descriptor.valid_region = Rect::default();
        let inputs = [first, second];
        let mut cropped = [null_buffer(); 2];
        let mut blurred = [null_buffer(); 2];
        let pixels = width as usize * height as usize * 4;
        let label = if consume.is_some() {
            "compensation prepare + statistics"
        } else {
            "compensation prepare"
        };
        let mut encode = |command: MetalObject| -> Status {
            for eye in 0..2 {
                let input = match source_buffers {
                    Some(buffers) => MappedBuffer {
                        buffer: buffers[eye],
                        contents: inputs[eye].data.as_ptr().cast_mut().cast(),
                    },
                    None => locked.upload(shared, &format!("{eye}.input"), inputs[eye], false)?,
                };
                let crop = locked.cache.buffer(&format!("{eye}.crop"), pixels)?;
                let mid = locked.cache.buffer(
                    &format!("{eye}.mid"),
                    width as usize * (height as usize + 2) * 16,
                )?;
                let blur = locked.cache.buffer(&format!("{eye}.blur"), pixels)?;
                cropped[eye] = crop;
                blurred[eye] = blur;
                let h = height as usize;
                dispatch(
                    context,
                    command,
                    "crop",
                    &p,
                    &[input.buffer, crop.buffer],
                    h,
                )?;
                dispatch(
                    context,
                    command,
                    "blurV",
                    &p,
                    &[crop.buffer, mid.buffer],
                    h + 2,
                )?;
                dispatch(context, command, "blurH", &p, &[mid.buffer, blur.buffer], h)?;
            }
            if let Some(consume) = consume.as_mut() {
                consume(
                    &mut locked,
                    context,
                    command,
                    [blurred[0].buffer, blurred[1].buffer],
                )?;
            }
            Ok(())
        };
        match batch {
            Some(batch) => {
                // 消费者可能已经把上游批做完了，那时另起一个命令缓冲。
                if !batch.append(&mut encode, true)? {
                    run_command(context, "compensation prepare + statistics", &mut encode)?;
                }
            }
            None => run_command(context, label, &mut encode)?,
        }
        if lend != Lend::Copy {
            locked.statistics_buffers = blurred;
            locked.statistics_width = width;
            locked.statistics_height = height;
            let comparison = if lend == Lend::ViewsWithComparison {
                locked.comparison_buffer.contents.cast_const().cast::<u8>()
            } else {
                ptr::null()
            };
            // INVARIANT: 两张模糊图与比较遮罩都是缓存的槽位缓冲，命令已完成；标记置位之后
            // 前置被拒绝，直到持有者释放。
            let owner = Arc::new(ResidentStatistics {
                shared: Arc::clone(&self.shared),
                statistics: [
                    blurred[0].contents.cast_const().cast::<u8>(),
                    blurred[1].contents.cast_const().cast::<u8>(),
                ],
                comparison,
                descriptor,
            });
            self.shared.views_live.store(true, Ordering::Release);
            return Ok(PrepareOutcome {
                images: CompensationPreparedImages::default(),
                views: Some(owner),
            });
        }
        let mut out = CompensationPreparedImages::default();
        for eye in 0..2 {
            let mut crop = ImageBuffer::allocate(descriptor)?;
            let mut blur = ImageBuffer::allocate(descriptor)?;
            // SAFETY: 两个槽位缓冲至少 `pixels` 字节，命令已完成。
            let cropped_bytes: Vec<u8> = unsafe { read_buffer(cropped[eye].contents, pixels) };
            // SAFETY: 同上。
            let blurred_bytes: Vec<u8> = unsafe { read_buffer(blurred[eye].contents, pixels) };
            crop.pixels.copy_from_slice(&cropped_bytes);
            blur.pixels.copy_from_slice(&blurred_bytes);
            out.cropped[eye] = crop;
            out.statistics[eye] = blur;
        }
        Ok(PrepareOutcome {
            images: out,
            views: None,
        })
    }

    fn prepare_views_impl(
        &self,
        first: &ImageSpan<'_>,
        second: &ImageSpan<'_>,
        window: &AiCompensationWindow,
    ) -> Result<AiCompensationPreparedViews> {
        // 共享的 host / 高精度 provider 可能同时服务多个会话：它们交出自有存储的图；只有
        // 每会话一份的常驻 provider 借出 scratch。
        let outcome = self.prepare_impl(
            first,
            second,
            window,
            if self.shared.require_shared_inputs {
                Lend::Views
            } else {
                Lend::Copy
            },
            None,
            None,
            None,
        )?;
        Ok(match outcome.views {
            Some(views) => AiCompensationPreparedViews { owner: views },
            None => AiCompensationPreparedViews {
                owner: Arc::new(outcome.images),
            },
        })
    }

    /// 前置 + 直方图 + 边缘统计；`batch` 给出时追加到上游命令批，完成之后才读回。
    ///
    /// 非常驻或统计走 host 时退回"借出视图再逐项采集"的默认路径。
    ///
    /// # Errors
    ///
    /// 给了命令批但不能批处理、缺缓冲或两张图不是紧密排列时返回
    /// [`ErrorCode::InvalidArgument`]；阈值或网格非法、上一份借出的统计图仍在用、GPU 执行
    /// 失败时返回错误。
    ///
    /// # Safety
    ///
    /// `batch` 给出时，`buffers` 的两项必须是存活的 `id<MTLBuffer>`，内容分别就是 `first`
    /// 与 `second` 的像素（紧密排列），并且在命令批完成之前保持存活；`batch` 为 `None` 时
    /// `buffers` 不被使用。
    pub unsafe fn prepare_analysis_in_batch(
        &self,
        first: &ImageSpan<'_>,
        second: &ImageSpan<'_>,
        window: &AiCompensationWindow,
        thresholds: &AiCompensationThresholds,
        batch: Option<&Arc<MetalCommandBatch>>,
        buffers: [MetalObject; 2],
    ) -> Result<AiCompensationAnalysisInputs> {
        if batch.is_some()
            && (!self.can_batch_analysis()
                || buffers[0].is_null()
                || buffers[1].is_null()
                || first.row_stride != first.descriptor.width as usize * 4
                || second.row_stride != second.descriptor.width as usize * 4)
        {
            return Err(invalid("Invalid upstream compensation batch"));
        }
        if !self.shared.require_shared_inputs || !self.shared.gpu_statistics {
            let prepared = self.prepare_views_impl(first, second, window)?;
            let [left, right] = prepared.statistics();
            let edge = self.edge_impl(&left, &right, thresholds.edge)?;
            let histogram =
                self.histogram_impl(&left, &right, thresholds.masked, thresholds.valid)?;
            return Ok(AiCompensationAnalysisInputs {
                prepared,
                collected: CompensationCollectedStatistics {
                    histogram,
                    edge,
                    ..CompensationCollectedStatistics::default()
                },
            });
        }
        let AiCompensationThresholds {
            masked,
            valid,
            edge: threshold,
        } = *thresholds;
        let w = window.width;
        if !(32..=1920).contains(&w)
            || !masked.is_finite()
            || !(0.0..=1.0).contains(&masked)
            || !valid.is_finite()
            || !(0.0..=1.0).contains(&valid)
            || !threshold.is_finite()
            || !(0.0..=1.0).contains(&threshold)
        {
            return Err(invalid("Invalid batched compensation statistics"));
        }
        let red = red_index(&first.descriptor);
        let height = window.height;
        let mut histogram_work = None;
        let mut edge_work = None;
        let mut consume = |locked: &mut Locked,
                           context: &MetalContext,
                           command: MetalObject,
                           images: [MetalObject; 2]|
         -> Status {
            let p = Params {
                w,
                h: height,
                red,
                ..Params::default()
            };
            let first = MappedBuffer {
                buffer: images[0],
                contents: ptr::null_mut(),
            };
            let second = MappedBuffer {
                buffer: images[1],
                contents: ptr::null_mut(),
            };
            let hist = locked
                .encode_histogram(context, command, first, second, p, masked, valid, "frame.")?;
            let edge =
                locked.encode_edge(context, command, first, second, p, threshold, "frame.")?;
            locked.comparison_buffer = hist.mask;
            histogram_work = Some(hist);
            edge_work = Some(edge);
            Ok(())
        };
        let outcome = self.prepare_impl(
            first,
            second,
            window,
            Lend::ViewsWithComparison,
            Some(&mut consume),
            batch,
            batch.map(|_| buffers),
        )?;
        let (Some(views), Some(hist), Some(edge)) = (outcome.views, histogram_work, edge_work)
        else {
            return Err(platform_error(
                ErrorCode::InternalError,
                "批处理的补偿统计没有产出",
            ));
        };
        let descriptor = views.descriptor;
        let histogram = read_histogram(&hist, descriptor, false)?;
        let edge = read_edge(&edge, w as usize);
        let lent: Arc<dyn LentComparison> = views.clone();
        let owner: Arc<dyn Any + Send + Sync> = views.clone();
        Ok(AiCompensationAnalysisInputs {
            prepared: AiCompensationPreparedViews { owner: views },
            collected: CompensationCollectedStatistics {
                collect_color: None,
                histogram,
                edge,
                comparison_view: Some(lent),
                owner: Some(owner),
            },
        })
    }

    fn histogram_impl(
        &self,
        a: &ImageSpan<'_>,
        b: &ImageSpan<'_>,
        masked: f32,
        valid: f32,
    ) -> Result<HistogramStatistics> {
        if !self.shared.gpu_statistics {
            return collect_histogram_statistics(a, b, masked, valid, HalfRounding::Portable);
        }
        validate(a, b)?;
        if !masked.is_finite()
            || !valid.is_finite()
            || masked < 0.0
            || masked > 1.0
            || valid < 0.0
            || valid > 1.0
        {
            return Err(invalid("Invalid histogram thresholds"));
        }
        let mut locked = self.lock()?;
        let shared = &*self.shared;
        let context = &shared.context;
        let _pool = AutoreleasePool::new();
        let p = Params {
            w: a.descriptor.width,
            h: a.descriptor.height,
            red: red_index(&a.descriptor),
            ..Params::default()
        };
        let first = locked.upload(shared, "stats.first", a, true)?;
        let second = locked.upload(shared, "stats.second", b, true)?;
        let mut work = None;
        run_command(context, "compensation histogram", |command| {
            work =
                Some(locked.encode_histogram(
                    context, command, first, second, p, masked, valid, "stats.",
                )?);
            Ok(())
        })?;
        let work =
            work.ok_or_else(|| platform_error(ErrorCode::InternalError, "直方图统计没有编码"))?;
        read_histogram(&work, a.descriptor, true)
    }

    fn color_impl(
        &self,
        a: &ImageSpan<'_>,
        b: &ImageSpan<'_>,
        mask_image: &ImageSpan<'_>,
        geometry: &ColorColumnGeometry,
    ) -> Result<ColorStatistics> {
        if !self.shared.gpu_statistics {
            return collect_color_statistics(a, b, mask_image, geometry, HalfRounding::Portable);
        }
        validate(a, b)?;
        validate(a, mask_image)?;
        let width = a.descriptor.width as usize;
        let height = a.descriptor.height as i32;
        if geometry.valid_left.len() != width
            || geometry.valid_right.len() != width
            || geometry.column_blocks.len() != width
        {
            return Err(invalid("Invalid color geometry length"));
        }
        for x in 0..width {
            if geometry.valid_left[x] < 0
                || geometry.valid_left[x] > height
                || geometry.valid_right[x] < 0
                || geometry.valid_right[x] > height
                || geometry.column_blocks[x] < 0
                || geometry.column_blocks[x] >= 64
            {
                return Err(invalid("Invalid color geometry values"));
            }
        }
        let mut locked = self.lock()?;
        let shared = &*self.shared;
        let context = &shared.context;
        let _pool = AutoreleasePool::new();
        let w = width;
        let p = Params {
            w: a.descriptor.width,
            h: a.descriptor.height,
            red: red_index(&a.descriptor),
            ..Params::default()
        };
        let first = locked.upload(shared, "stats.first", a, true)?;
        let second = locked.upload(shared, "stats.second", b, true)?;
        let norm = locked.normalized(false)?;
        let mask = locked.upload(shared, "stats.color.mask", mask_image, true)?;
        let geom = locked.cache.buffer("stats.geometry", (3 * w + 64) * 4)?;
        let counts = locked.cache.buffer("stats.color.counts", w * 4 * 4)?;
        let sums = locked.cache.buffer("stats.color.sums", w * 12 * 4)?;
        let mut g = Vec::with_capacity(3 * w + 64);
        g.extend_from_slice(&geometry.valid_left);
        g.extend_from_slice(&geometry.valid_right);
        g.extend_from_slice(&geometry.column_blocks);
        g.extend(
            geometry
                .block_trusted
                .iter()
                .map(|&trusted| i32::from(trusted)),
        );
        // SAFETY: 几何缓冲至少 `(3w + 64) * 4` 字节；此刻没有 GPU 在用它。
        unsafe { write_buffer(&geom, 0, as_bytes(&g)) };
        let buffers = [
            first.buffer,
            second.buffer,
            norm.buffer,
            mask.buffer,
            geom.buffer,
            counts.buffer,
            sums.buffer,
        ];
        run_command(context, "compensation color statistics", |command| {
            dispatch(context, command, "statColor", &p, &buffers, 1)
        })?;
        drop(locked);
        // SAFETY: 计数缓冲至少 `4w` 个 i32，命令已完成。
        let counts: Vec<i32> = unsafe { read_buffer(counts.contents, 4 * w) };
        // SAFETY: 和缓冲至少 `12w` 个 f32，命令已完成。
        let v: Vec<f32> = unsafe { read_buffer(sums.contents, 12 * w) };
        Ok(ColorStatistics {
            counts,
            y: v[..4 * w].to_vec(),
            cr: v[4 * w..8 * w].to_vec(),
            cb: v[8 * w..12 * w].to_vec(),
        })
    }

    fn edge_impl(
        &self,
        a: &ImageSpan<'_>,
        b: &ImageSpan<'_>,
        threshold: f32,
    ) -> Result<EdgeFrameInput> {
        if !self.shared.gpu_statistics {
            return collect_edge_frame_input(a, b, threshold, HalfRounding::Portable);
        }
        validate(a, b)?;
        if a.descriptor.width < 32
            || a.descriptor.width > 1920
            || !threshold.is_finite()
            || threshold < 0.0
            || threshold > 1.0
        {
            return Err(invalid("Invalid edge statistics request"));
        }
        let mut locked = self.lock()?;
        let shared = &*self.shared;
        let context = &shared.context;
        let _pool = AutoreleasePool::new();
        let p = Params {
            w: a.descriptor.width,
            h: a.descriptor.height,
            red: red_index(&a.descriptor),
            ..Params::default()
        };
        let first = locked.upload(shared, "stats.first", a, true)?;
        let second = locked.upload(shared, "stats.second", b, true)?;
        let mut work = None;
        run_command(context, "compensation edge statistics", |command| {
            work =
                Some(locked.encode_edge(context, command, first, second, p, threshold, "stats.")?);
            Ok(())
        })?;
        let work =
            work.ok_or_else(|| platform_error(ErrorCode::InternalError, "边缘统计没有编码"))?;
        Ok(read_edge(&work, a.descriptor.width as usize))
    }

    /// 校正两路（`keepTranslucent` 数值契约），写进调用方给的目标。
    ///
    /// # Errors
    ///
    /// 输入、增益形状或取值、目标尺寸非法，GPU 执行失败时返回错误。
    pub fn correct_into(
        &self,
        first: &ImageSpan<'_>,
        second: &ImageSpan<'_>,
        gains: &AiCompensation,
        destinations: [&mut [u8]; 2],
        row_strides: [usize; 2],
    ) -> Status {
        self.correct_impl(
            first,
            second,
            gains,
            Some((destinations, row_strides)),
            None,
            false,
        )
    }

    /// 校正两路并把两张结果交给消费者编码进同一个命令缓冲（不提交、不等待）。
    ///
    /// # Errors
    ///
    /// 同 [`MetalCompensation::correct_into`]；以及消费者的错误。
    pub fn correct_and_consume(
        &self,
        first: &ImageSpan<'_>,
        second: &ImageSpan<'_>,
        gains: &AiCompensation,
        consume: &mut CorrectedConsumer<'_>,
    ) -> Status {
        self.correct_impl(first, second, gains, None, Some(consume), false)
    }

    /// 校正两路，交出两张自有存储的图。
    ///
    /// # Errors
    ///
    /// 同 [`MetalCompensation::correct_into`]。
    pub fn correct(
        &self,
        first: &ImageSpan<'_>,
        second: &ImageSpan<'_>,
        gains: &AiCompensation,
    ) -> Result<[ImageBuffer; 2]> {
        self.correct_owned(first, second, gains, false)
    }

    /// 普通光流使用整条重叠带的边缘权重与亮度抖动。
    ///
    /// # Errors
    /// 同 [`MetalCompensation::correct`]。
    pub fn correct_optical_flow(
        &self,
        first: &ImageSpan<'_>,
        second: &ImageSpan<'_>,
        gains: &AiCompensation,
    ) -> Result<[ImageBuffer; 2]> {
        self.correct_owned(first, second, gains, true)
    }

    fn correct_owned(
        &self,
        first: &ImageSpan<'_>,
        second: &ImageSpan<'_>,
        gains: &AiCompensation,
        optical_flow: bool,
    ) -> Result<[ImageBuffer; 2]> {
        validate(first, second)?;
        let mut out = [
            ImageBuffer::allocate(first.descriptor)?,
            ImageBuffer::allocate(first.descriptor)?,
        ];
        let [x, y] = &mut out;
        let strides = [x.row_stride, y.row_stride];
        self.correct_impl(
            first,
            second,
            gains,
            Some(([x.pixels.as_mut_slice(), y.pixels.as_mut_slice()], strides)),
            None,
            optical_flow,
        )?;
        Ok(out)
    }

    fn correct_impl(
        &self,
        first: &ImageSpan<'_>,
        second: &ImageSpan<'_>,
        gains: &AiCompensation,
        destinations: Option<([&mut [u8]; 2], [usize; 2])>,
        mut consume: Option<&mut CorrectedConsumer<'_>>,
        optical_flow: bool,
    ) -> Status {
        validate(first, second)?;
        let width = first.descriptor.width;
        let height = first.descriptor.height;
        let w = width as usize;
        let h = height as usize;
        for eye in 0..2 {
            if gains.vertical_alpha[eye].len() != h
                || gains.horizontal_factors[eye].len() != w * 4
                || gains.edge_gains[eye].len() != w * 3
            {
                return Err(invalid("Invalid compensation gains shape"));
            }
            for &a in &gains.vertical_alpha[eye] {
                if !a.is_finite() || a < 0.0 || a > 1.0 {
                    return Err(invalid("Invalid compensation alpha"));
                }
            }
            for values in [&gains.horizontal_factors[eye], &gains.edge_gains[eye]] {
                if values.iter().any(|a| !a.is_finite()) {
                    return Err(invalid("Non-finite compensation gain"));
                }
            }
        }
        let (mut targets, strides) = match destinations {
            Some((targets, strides)) => (Some(targets), strides),
            None => (None, [0; 2]),
        };
        if consume.is_none() && targets.is_none() {
            return Err(invalid("Missing correction destination"));
        }
        let roi = self.column_roi();
        if roi.is_skip() && consume.is_none() {
            return Ok(());
        }
        let (col_begin, col_count, dispatch_w) =
            if !roi.is_skip() && roi.col_count > 0 && (roi.col_count as usize) < w {
                (roi.col_begin % width, roi.col_count, roi.col_count as usize)
            } else {
                (0, 0, w)
            };
        let mut locked = self.lock()?;
        let shared = &*self.shared;
        let context = &shared.context;
        let _pool = AutoreleasePool::new();
        let mut p = Params {
            w: width,
            h: height,
            red: red_index(&first.descriptor),
            col_begin,
            col_count,
            optical_flow: u32::from(optical_flow),
            ..Params::default()
        };
        p.roi = if !optical_flow && width as f32 * 0.038 < height as f32 {
            (height as f32 * 0.5 + ((width as f32 * 0.019) as u32) as f32) as u32
        } else {
            height
        };
        if p.roi == 0 {
            return Err(invalid("Empty compensation extent"));
        }
        p.ie = metal_fast_reciprocal(p.roi as f32);
        let mut normalized = [0.0_f32; 256];
        for (i, value) in normalized.iter_mut().enumerate() {
            *value = i as f32 / 255.0;
        }
        let norm = locked.cache.buffer("normalized", 1024)?;
        // SAFETY: 缓冲至少 1024 字节；此刻没有 GPU 在用它。
        unsafe { write_buffer(&norm, 0, as_bytes(&normalized)) };
        let mut results = [null_buffer(); 2];
        let mut copied = [false; 2];
        let inputs = [first, second];
        let label = if consume.is_some() {
            "compensation correct + consumer"
        } else {
            "compensation correct"
        };
        // 目标的首地址先取出来：编码闭包只需要地址，借用留给最后的回写。
        let mut target_addresses = [ptr::null_mut::<u8>(); 2];
        if let Some(targets) = targets.as_mut() {
            for eye in 0..2 {
                if strides[eye] < w * 4 || targets[eye].len() / strides[eye] < h {
                    return Err(invalid("Invalid correction destination"));
                }
                target_addresses[eye] = targets[eye].as_mut_ptr();
            }
        }
        let consuming = consume.is_some();
        run_command(context, label, |command| {
            for eye in 0..2 {
                p.eye = eye as u32;
                let input = locked.upload(shared, &format!("{eye}.input"), inputs[eye], false)?;
                let borrowed = if !consuming && strides[eye] == w * 4 {
                    // SAFETY: 目标覆盖至少 `h * stride = w * h * 4` 个可写字节，在本次同步
                    // 调用（命令完成）之前保持有效；设备存活；调用方持有自动释放池。
                    unsafe {
                        borrow_shared_buffer(
                            context.device(),
                            target_addresses[eye].cast_const().cast(),
                            w * h * 4,
                        )
                    }
                } else {
                    ptr::null_mut()
                };
                let output = if borrowed.is_null() {
                    copied[eye] = true;
                    locked.cache.buffer(&format!("{eye}.output"), w * h * 4)?
                } else {
                    MappedBuffer {
                        buffer: borrowed,
                        contents: target_addresses[eye].cast(),
                    }
                };
                let mut buffers = [
                    input.buffer,
                    output.buffer,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    norm.buffer,
                ];
                let arrays = [
                    &gains.vertical_alpha[eye],
                    &gains.horizontal_factors[eye],
                    &gains.edge_gains[eye],
                ];
                for (k, values) in arrays.into_iter().enumerate() {
                    let buffer = locked
                        .cache
                        .buffer(&format!("{eye}.gain{k}"), values.len() * 4)?;
                    // SAFETY: 缓冲至少 `values.len() * 4` 字节；此刻没有 GPU 在用它。
                    unsafe { write_buffer(&buffer, 0, as_bytes(values)) };
                    buffers[k + 2] = buffer.buffer;
                }
                results[eye] = output;
                dispatch_params(
                    context,
                    command,
                    "correct",
                    &p,
                    dispatch_w,
                    h,
                    &buffers,
                    &[],
                )?;
            }
            if let Some(consume) = consume.as_mut() {
                consume(context, command, [results[0].buffer, results[1].buffer])?;
            }
            Ok(())
        })?;
        if let Some(targets) = targets.as_mut() {
            for eye in 0..2 {
                if !copied[eye] {
                    continue;
                }
                // SAFETY: 槽位缓冲至少 `w * h * 4` 字节，命令已完成。
                let pixels: Vec<u8> = unsafe { read_buffer(results[eye].contents, w * h * 4) };
                for y in 0..h {
                    targets[eye][y * strides[eye]..y * strides[eye] + w * 4]
                        .copy_from_slice(&pixels[y * w * 4..(y + 1) * w * 4]);
                }
            }
        }
        Ok(())
    }

    /// 先补偿再沿接缝融合，交出 host 图。参数不合 GPU 路径时走 host 参考实现。
    ///
    /// # Errors
    ///
    /// 输入、边界、接缝或补偿参数不一致，GPU 执行失败时返回错误。
    pub fn blend(
        &self,
        a: &ImageSpan<'_>,
        b: &ImageSpan<'_>,
        bounds: &WarpedMaskBoundaries,
        seam: &[i32],
        gains: &AiCompensation,
        device: CompensationDevice,
    ) -> Result<ImageBuffer> {
        // SAFETY: 不给外部命令缓冲。
        unsafe { self.blend_impl(a, b, bounds, seam, gains, device, None, None) }
    }

    /// 补偿融合，结果交给消费者编码进同一个命令缓冲；这里提交并等待。
    ///
    /// # Errors
    ///
    /// 参数不合 GPU 路径时返回 [`ErrorCode::InvalidArgument`]（不退回 host）；GPU 执行或
    /// 消费者失败时返回错误。
    #[expect(
        clippy::too_many_arguments,
        reason = "与 C++ 的 blendAndConsume 逐参数对应"
    )]
    pub fn blend_and_consume(
        &self,
        a: &ImageSpan<'_>,
        b: &ImageSpan<'_>,
        bounds: &WarpedMaskBoundaries,
        seam: &[i32],
        gains: &AiCompensation,
        device: CompensationDevice,
        consume: &mut BlendedConsumer<'_>,
    ) -> Status {
        // SAFETY: 不给外部命令缓冲。
        unsafe { self.blend_impl(a, b, bounds, seam, gains, device, Some(consume), None) }
            .map(|_| ())
    }

    /// 同 [`MetalCompensation::blend_and_consume`]，但编码进调用方的命令缓冲，不提交。
    ///
    /// # Errors
    ///
    /// 同 [`MetalCompensation::blend_and_consume`]。
    ///
    /// # Safety
    ///
    /// `command` 是存活、尚未提交的 `id<MTLCommandBuffer>`，与本后端同一设备。调用方负责
    /// 提交，并在命令完成之前保持 `a`、`b` 的存储与本句柄存活、不再复用它的 scratch。
    #[expect(
        clippy::too_many_arguments,
        reason = "与 C++ 的 blendAndConsume 逐参数对应"
    )]
    pub unsafe fn blend_and_consume_in(
        &self,
        a: &ImageSpan<'_>,
        b: &ImageSpan<'_>,
        bounds: &WarpedMaskBoundaries,
        seam: &[i32],
        gains: &AiCompensation,
        device: CompensationDevice,
        consume: &mut BlendedConsumer<'_>,
        command: MetalObject,
    ) -> Status {
        // SAFETY: 调用方保证命令缓冲的前置条件。
        unsafe {
            self.blend_impl(
                a,
                b,
                bounds,
                seam,
                gains,
                device,
                Some(consume),
                Some(command),
            )
        }
        .map(|_| ())
    }

    /// # Safety
    ///
    /// `command_buffer` 给出时满足 [`MetalCompensation::blend_and_consume_in`] 的条件。
    #[expect(clippy::too_many_arguments, reason = "与 C++ 的 blendImpl 逐参数对应")]
    unsafe fn blend_impl(
        &self,
        a: &ImageSpan<'_>,
        b: &ImageSpan<'_>,
        bounds: &WarpedMaskBoundaries,
        seam: &[i32],
        gains: &AiCompensation,
        device: CompensationDevice,
        mut consume: Option<&mut BlendedConsumer<'_>>,
        command_buffer: Option<MetalObject>,
    ) -> Result<ImageBuffer> {
        validate(a, b)?;
        let w = a.descriptor.width as usize;
        let h = a.descriptor.height as usize;
        let hi = h as i32;
        let consuming = consume.is_some();
        // 不寻常或非法的请求交给参考实现校验，不提交 GPU 工作。
        let fallback = || -> Result<ImageBuffer> {
            if consuming {
                return Err(invalid("Invalid native compensated blend"));
            }
            blend_compensated_seam(
                a,
                b,
                bounds,
                seam,
                gains,
                device,
                studio_compensated_seam_blend(),
            )
        };
        let first_rows = &bounds.first_image_last_valid_row;
        let second_rows = &bounds.second_image_first_valid_row;
        if first_rows.len() != w || second_rows.len() != w || seam.len() != w {
            return fallback();
        }
        for x in 0..w {
            if first_rows[x] < 0
                || first_rows[x] >= hi
                || second_rows[x] < 0
                || second_rows[x] > hi
                || seam[x] < 0
                || seam[x] >= hi
            {
                return fallback();
            }
        }
        for eye in 0..2 {
            if gains.vertical_alpha[eye].len() != h
                || gains.horizontal_factors[eye].len() != w * 4
                || gains.edge_gains[eye].len() != w * 3
            {
                return fallback();
            }
            if gains.vertical_alpha[eye]
                .iter()
                .any(|&v| !v.is_finite() || v < 0.0 || v > 1.0)
            {
                return fallback();
            }
            for values in [&gains.horizontal_factors[eye], &gains.edge_gains[eye]] {
                if values.iter().any(|v| !v.is_finite()) {
                    return fallback();
                }
            }
        }
        let mut effective = h as u32;
        if (h as f32 * 0.5 + w as f32 * 0.019) as u32 == 0 {
            return fallback();
        }
        if (w as f32) * 0.038 < h as f32 {
            effective = (w as f32).mul_add(0.019, h as f32 * 0.5) as u32;
        }
        let margin_factor = f32::from_bits(RAMP_MARGIN);
        let mut ramps = Vec::with_capacity(w * 4);
        for x in 0..w {
            let margin = (first_rows[x] - second_rows[x]) as f32 * margin_factor;
            let low = second_rows[x] as f32 + margin;
            let high = first_rows[x] as f32 - margin;
            let start = cpp_max(cpp_min((seam[x] + 55) as f32, high) - 110.0, low);
            let top = (start as i32).clamp(0, hi - 1);
            let mut bottom = (cpp_min(start + 110.0, high) as i32).clamp(0, hi - 1);
            bottom = if bottom > top { bottom } else { top + 1 };
            ramps.extend_from_slice(&[
                top as f32,
                bottom as f32,
                metal_fast_reciprocal((bottom - top) as f32),
                0.0,
            ]);
        }
        let mut locked = self.lock()?;
        let shared = &*self.shared;
        let context = &shared.context;
        let _pool = AutoreleasePool::new();
        let p = Params {
            w: w as u32,
            h: h as u32,
            roi: effective,
            ie: metal_fast_reciprocal(effective as f32),
            red: red_index(&a.descriptor),
            top: u32::from(device == CompensationDevice::SuppressTranslucent),
            ..Params::default()
        };
        let first = locked.upload(shared, "blend.first", a, false)?;
        let second = locked.upload(shared, "blend.second", b, false)?;
        let mut result = if consuming {
            ImageBuffer::default()
        } else {
            ImageBuffer::allocate(a.descriptor)?
        };
        // The owned output lives through synchronous completion. If Metal can borrow its
        // full pages, write straight into it and skip a full-resolution readback.
        let destination = result.pixels.as_mut_ptr().cast::<c_void>();
        let direct = if consuming {
            ptr::null_mut()
        } else {
            // SAFETY: nothing accesses these initialized pixels until the command completes.
            unsafe { borrow_shared_buffer(context.device(), destination, result.pixels.len()) }
        };
        let out = if direct.is_null() {
            locked.cache.buffer("blend.output", w * h * 4)?
        } else {
            MappedBuffer {
                buffer: direct,
                contents: destination,
            }
        };
        let mut normalized = [0.0_f32; 256];
        for (i, value) in normalized.iter_mut().enumerate() {
            *value = i as f32 / 255.0;
        }
        let data: [&[f32]; 8] = [
            &ramps,
            &gains.vertical_alpha[0],
            &gains.vertical_alpha[1],
            &gains.horizontal_factors[0],
            &gains.horizontal_factors[1],
            &gains.edge_gains[0],
            &gains.edge_gains[1],
            &normalized,
        ];
        let mut buffers = [ptr::null_mut(); 11];
        buffers[0] = first.buffer;
        buffers[1] = second.buffer;
        buffers[2] = out.buffer;
        for (i, values) in data.into_iter().enumerate() {
            let bytes = as_bytes(values);
            let value = locked
                .cache
                .buffer(&format!("blend.params{i}"), bytes.len())?;
            // SAFETY: 缓冲至少 `bytes.len()` 字节；此刻没有 GPU 在用它。
            unsafe { write_buffer(&value, 0, bytes) };
            buffers[i + 3] = value.buffer;
        }
        let mut encode = |command: MetalObject| -> Status {
            dispatch(context, command, "compensatedBlend", &p, &buffers, h)?;
            if let Some(consume) = consume.as_mut() {
                consume(context, command, out.buffer)?;
            }
            Ok(())
        };
        match command_buffer {
            Some(command) => encode(command)?,
            None => run_command(context, "ordinary Metal compensated blend", encode)?,
        }
        if !consuming && direct.is_null() {
            // SAFETY: the completed dispatch wrote this packed RGBA8 buffer. The cache
            // lock keeps it alive and prevents reuse while copying into the owned result.
            let pixels =
                unsafe { std::slice::from_raw_parts(out.contents.cast::<u8>(), w * h * 4) };
            result.pixels.copy_from_slice(pixels);
        }
        Ok(result)
    }
}

impl CompensationPixelStatistics for MetalCompensation {
    fn histogram(
        &mut self,
        a: &ImageSpan<'_>,
        b: &ImageSpan<'_>,
        masked: f32,
        valid: f32,
    ) -> Result<HistogramStatistics> {
        self.histogram_impl(a, b, masked, valid)
    }

    fn color(
        &mut self,
        a: &ImageSpan<'_>,
        b: &ImageSpan<'_>,
        mask: &ImageSpan<'_>,
        geometry: &ColorColumnGeometry,
    ) -> Result<ColorStatistics> {
        self.color_impl(a, b, mask, geometry)
    }

    fn edge(
        &mut self,
        a: &ImageSpan<'_>,
        b: &ImageSpan<'_>,
        threshold: f32,
    ) -> Result<EdgeFrameInput> {
        self.edge_impl(a, b, threshold)
    }
}

impl AiCompensationStatistics for MetalCompensation {
    fn prepare(
        &mut self,
        first: &ImageSpan<'_>,
        second: &ImageSpan<'_>,
        window: &AiCompensationWindow,
    ) -> Result<CompensationPreparedImages> {
        Ok(self
            .prepare_impl(first, second, window, Lend::Copy, None, None, None)?
            .images)
    }

    fn prepare_views(
        &mut self,
        first: &ImageSpan<'_>,
        second: &ImageSpan<'_>,
        window: &AiCompensationWindow,
    ) -> Result<AiCompensationPreparedViews> {
        self.prepare_views_impl(first, second, window)
    }

    fn prepare_analysis(
        &mut self,
        first: &ImageSpan<'_>,
        second: &ImageSpan<'_>,
        window: &AiCompensationWindow,
        thresholds: &AiCompensationThresholds,
    ) -> Result<AiCompensationAnalysisInputs> {
        // SAFETY: 不给命令批，`buffers` 不被使用。
        unsafe {
            self.prepare_analysis_in_batch(
                first,
                second,
                window,
                thresholds,
                None,
                [ptr::null_mut(); 2],
            )
        }
    }
}
