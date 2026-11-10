// SPDX-License-Identifier: LicenseRef-Proprietary

//! RKNN 的 `InferenceProviding` 适配：NPU 上跑两进两出的光流模型。
//!
//! 与 MPP / RGA 同一套模式：有 librknnrt 就编真实实现，没有就编"诚实报告不可用"的那
//! 一份，两者产出同一个 crate。**"这台机器上没有 NPU"是一个可以返回的结果，不是链接期
//! 的失败。**
//!
//! ## 这里没有任何一个配方的名字
//!
//! 模型标识（[`InferenceRequest::model`] 里那个字符串）由构造方传入，**不写死在
//! provider 里**。写死就等于让 platforms 认识 plugins 里某个配方的模型——而依赖方向是
//! 反的：配方可以选后端，后端不该认识配方。同理，权重文件的路径也由构造方给：让 provider
//! 去某个目录里按名字找文件，等于让它替调用方决定用哪个模型。
//!
//! ## 形状是模型的，不是请求的，也不是这个模块的
//!
//! 输入/输出的宽高在 [`RknnInference::create`] 里**从 .rknn 文件查出来**，不是常量。
//! `supports()` 拿请求的形状去比查出来的形状：对不上就如实拒绝，不 resize、不 pad。悄悄
//! 适配的后果是模型吃到一张几何错位的图，而它不会报错，只会给出没有意义的流场。
//!
//! 这一版固定的只有"几通道"：输入 3 通道图像、输出 2 通道流场。这两个数不是随便定的——
//! 它们正是 [`ImageDescriptor`](pano_contracts::ImageDescriptor) 能表达的那一类
//! （rgba/bgra 取 RGB、输出 `ChannelOrder::Rg` + float32），换成别的通道数就不再是同一个
//! 协议了。
//!
//! ## 工厂 + 会话
//!
//! 与解码器同理：RKNN 的 context 持有输入/输出张量的内存与形状，**每个模型一个**。注册表
//! 发的是共享实例，所以按 `capabilities::INFERENCE_PROVIDING` 注册的是工厂。
//!
//! 与解码器不同的是，推理会话**可以**被多帧复用（张量形状不变），所以一个模型一个会话就
//! 够了——不像解码器那样每条流一个。
//!
//! ## 从遗留实现搬过来的是事实，不是代码
//!
//! 张量名、几何、fp16 未量化的要求，以及"模型自带归一化，所以喂 [0,255] 的浮点、
//! `pass_through = 0`"这一条。

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use pano_contracts::{
    ChannelOrder, ImageSurface, InferenceProviding, InferenceRequest, ResourceAccess,
    ResourceDomainId, ResourceLease, SampleType, WritableLease, bytes_per_pixel,
    immediate_completion,
};
use pano_core::half::decode_binary16;
use pano_core::{Error, ErrorCode, Result, domain};
use pano_provider_host::channel_index;

use crate::model_file::read_model_file;

#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
#[path = "inference_rknn.rs"]
mod imp;
#[cfg(not(all(target_os = "linux", target_arch = "aarch64")))]
#[path = "inference_unavailable.rs"]
mod imp;

/// 模型文件的上限。理由见 `read_model_file`。
const MAX_MODEL_BYTES: u64 = 256 * 1024 * 1024;

/// alpha 低于这个值的像素按黑色喂给模型。
///
/// 这**不是 RKNN 的细节，是模型的输入约定**：重叠带之外没有像素，喂进去的必须是确定的值
/// 而不是上一帧的残留。host 那份复刻用的是同一个阈值（`ai_flow` 的
/// `kValidAlphaThreshold`）——同一个模型的两个 provider 在预处理上必须一致，否则换后端
/// 就换了结果。两处各写一份是有意的：platforms 不引 plugins。
const VALID_ALPHA_THRESHOLD: u8 = 129;

/// 这台机器上有没有 RKNN 运行时。
///
/// 库在不在与驱动能不能用是两件事，只有问它才知道。
#[must_use]
pub fn rknn_available() -> bool {
    imp::rknn_available()
}

/// 从 .rknn 文件查出来的张量几何。**不是期望值，是事实。**
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct RknnModelShape {
    /// 输入宽。
    pub input_width: u32,
    /// 输入高。
    pub input_height: u32,
    /// 输出宽。
    pub output_width: u32,
    /// 输出高。
    pub output_height: u32,
}

fn unavailable() -> Error {
    Error::new(
        domain::PLATFORM,
        ErrorCode::Unsupported,
        "这台机器上没有 RKNN 运行时",
    )
}

fn incompatible(message: &str) -> Error {
    Error::new(domain::PLATFORM, ErrorCode::IncompatibleSurface, message)
}

fn out_of_bounds(message: &str) -> Error {
    Error::new(domain::PLATFORM, ErrorCode::OutOfBounds, message)
}

/// 映射平面上 `rows` 行、每行 `row_bytes` 字节时，从首地址起至少可访问多少字节。
fn plane_extent(
    data: *mut u8,
    row_stride: usize,
    height: u32,
    rows: usize,
    row_bytes: usize,
) -> Option<usize> {
    if data.is_null() || row_stride < row_bytes || (height as usize) < rows || rows == 0 {
        return None;
    }
    (rows - 1).checked_mul(row_stride)?.checked_add(row_bytes)
}

/// NPU 上的两进两出光流推理。
pub struct RknnInference {
    session: Mutex<imp::Session>,
    model_identity: String,
    access: Arc<dyn ResourceAccess>,
    domain: ResourceDomainId,
    shape: RknnModelShape,
    core_mask: &'static str,
    inferences: AtomicUsize,
}

impl core::fmt::Debug for RknnInference {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("RknnInference")
            .field("model_identity", &self.model_identity)
            .field("domain", &self.domain)
            .field("shape", &self.shape)
            .field("core_mask", &self.core_mask)
            .finish_non_exhaustive()
    }
}

impl RknnInference {
    /// `model_identity` 是 [`InferenceRequest::model`] 要匹配的那个字符串；`model_path`
    /// 是 .rknn 文件。两者都由调用方给，理由见模块文档。
    ///
    /// # Errors
    ///
    /// 没有 RKNN 运行时时返回 [`ErrorCode::Unsupported`]；标识为空或资源域无效时返回
    /// [`ErrorCode::InvalidArgument`]；模型文件读不出时返回 [`ErrorCode::IoError`]；
    /// 模型不满足两进两出、未量化 FP16、按名字定槽位等要求时返回
    /// [`ErrorCode::InvalidFormat`]；RKNN 调用失败时返回 [`ErrorCode::IoError`]。
    pub fn create(
        model_identity: String,
        model_path: &Path,
        access: Arc<dyn ResourceAccess>,
        domain: ResourceDomainId,
    ) -> Result<Self> {
        if !imp::LINKED {
            return Err(unavailable());
        }
        if model_identity.is_empty() {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "模型标识不能为空：它是 supports() 唯一的匹配依据",
            ));
        }
        if !domain.valid() {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "推理需要一个资源域和它的访问器来读输入、写输出",
            ));
        }
        let model = read_model_file(model_path, MAX_MODEL_BYTES, "模型文件为空或过大：")?;
        let (session, shape, core_mask) = imp::Session::open(model)?;
        Ok(Self {
            session: Mutex::new(session),
            model_identity,
            access,
            domain,
            shape,
            core_mask,
            inferences: AtomicUsize::new(0),
        })
    }

    /// 从模型里查出来的几何。
    #[must_use]
    pub fn shape(&self) -> &RknnModelShape {
        &self.shape
    }

    /// 成功跑过几次。
    #[must_use]
    pub fn inference_count(&self) -> usize {
        self.inferences.load(Ordering::Relaxed)
    }

    /// 实际生效的 NPU 核。`0_1_2` 要不到时会退到 `auto`——退了就要说出来，否则一块单核
    /// 片子上的性能差异看起来会像是模型变慢了。
    #[must_use]
    pub fn core_mask(&self) -> &str {
        self.core_mask
    }

    /// 把一路输入面换算成模型的输入张量。布局按模型声明的来：NHWC 时三个分量相邻；
    /// NCHW 时隔一整个平面。
    fn stage_input(
        &self,
        session: &mut imp::Session,
        slot: usize,
        input: &ImageSurface,
        request: &InferenceRequest,
    ) -> Result<()> {
        // 持有句柄不等于可以读。
        input.ready().wait()?;
        let view = self.access.map_read(input)?;
        let mapped = view.plane(0)?;
        let width = self.shape.input_width as usize;
        let height = self.shape.input_height as usize;
        let pixel_bytes = bytes_per_pixel(request.input.sample, request.input.channels);
        let gated = matches!(
            request.input.channels,
            ChannelOrder::Rgba | ChannelOrder::Bgra
        );
        if pixel_bytes == 0 {
            return Err(incompatible("输入必须是交错排列的像素"));
        }
        let Some(extent) = plane_extent(
            mapped.data,
            mapped.row_stride,
            mapped.height,
            height,
            width * pixel_bytes,
        ) else {
            return Err(out_of_bounds("映射出的输入平面比模型的输入小"));
        };
        // SAFETY: 映射视图 `view` 在本函数内一直存活；平面从 data 起至少 extent 字节可读
        // （行跨度与行数已核对）。
        let bytes = unsafe { core::slice::from_raw_parts(mapped.data.cast_const(), extent) };
        let nhwc = session.input_nhwc(slot);
        let plane = session.input_elements() / 3;
        let pixel_stride = if nhwc { 3 } else { 1 };
        let channel_stride = if nhwc { 1 } else { plane };
        let order = request.input.channels;
        let target = session.input_buffer(slot);
        for y in 0..height {
            let row = bytes.get(y * mapped.row_stride..).unwrap_or_default();
            for (x, pixel) in row.chunks_exact(pixel_bytes).take(width).enumerate() {
                let valid = !gated
                    || pixel
                        .get(3)
                        .is_some_and(|&alpha| alpha >= VALID_ALPHA_THRESHOLD);
                let base = (y * width + x) * pixel_stride;
                for logical in 0..3 {
                    let value = pixel
                        .get(channel_index(order, logical))
                        .copied()
                        .unwrap_or_default();
                    if let Some(slot) = target.get_mut(base + logical * channel_stride) {
                        *slot = if valid { f32::from(value) } else { 0.0 };
                    }
                }
            }
        }
        Ok(())
    }

    /// 把一路半精度 NCHW 输出写进交错 rg 的输出面并发布。
    fn publish_output(
        &self,
        source: &[u16],
        output: &mut WritableLease,
        request: &InferenceRequest,
    ) -> Result<ResourceLease> {
        // 非有限值在半精度里是指数位全 1。解码之后再判也行，但那要先把 NaN 搬进浮点
        // 寄存器，位型判等价且更直接。
        if source.iter().any(|&bits| bits & 0x7C00 == 0x7C00) {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidFormat,
                "RKNN 的输出里有非有限值",
            ));
        }
        let target = self.access.map_output(output, &request.output)?;
        let mapped = target.plane(0)?;
        let width = self.shape.output_width as usize;
        let height = self.shape.output_height as usize;
        let Some(extent) = plane_extent(
            mapped.data,
            mapped.row_stride,
            mapped.height,
            height,
            width * 8,
        ) else {
            return Err(out_of_bounds("映射出的输出平面比模型的输出小"));
        };
        // SAFETY: 映射视图 `target` 在写完之前一直存活；平面从 data 起至少 extent 字节
        // 可写（行跨度与行数已核对），写租约保证此刻没有别的写者或读者。
        let bytes = unsafe { core::slice::from_raw_parts_mut(mapped.data, extent) };
        // **NCHW → 交错 rg。** 模型给的是两个分开的平面（先整张 x 分量、再整张 y 分量），
        // 而 `ChannelOrder::Rg` 的面是交错的。直接整块拷贝会让上半张图的两个分量都变成
        // x、下半张都变成 y——图像看起来还"有内容"，所以这一步错了不会崩，只会让流场
        // 整体失真。
        let flow_plane = width * height;
        let (x_plane, y_plane) = source.split_at(flow_plane.min(source.len()));
        for y in 0..height {
            let row = bytes
                .get_mut(y * mapped.row_stride..)
                .and_then(|row| row.get_mut(..width * 8))
                .unwrap_or_default();
            let at = y * width;
            let xs = x_plane.get(at..at + width).unwrap_or_default();
            let ys = y_plane.get(at..at + width).unwrap_or_default();
            for ((pixel, &flow_x), &flow_y) in row.chunks_exact_mut(8).zip(xs).zip(ys) {
                let (first, second) = pixel.split_at_mut(4);
                first.copy_from_slice(&decode_binary16(flow_x).to_ne_bytes());
                second.copy_from_slice(&decode_binary16(flow_y).to_ne_bytes());
            }
        }
        drop(target);
        // RKNN 的 run 是同步的：返回时输出已经在主机内存里，所以立即就绪的 Completion 是
        // **真的**。改成异步提交的那天这里必须换成真正的完成信号。
        core::mem::take(output).publish(immediate_completion())
    }
}

impl InferenceProviding for RknnInference {
    fn supports(&self, request: &InferenceRequest) -> bool {
        if request.model != self.model_identity {
            return false;
        }
        // 两条带进、两张流场出。声明成一进一出的请求如实拒绝：那种请求即使跑通，也是把
        // 同一个模型跑了两遍。
        if request.input_count != 2 || request.output_count != 2 || request.batch != 1 {
            return false;
        }
        let input = &request.input;
        if input.width != self.shape.input_width || input.height != self.shape.input_height {
            return false;
        }
        if input.sample != SampleType::Unorm8 || input.bits_per_sample != 8 {
            return false;
        }
        if !matches!(
            input.channels,
            ChannelOrder::R | ChannelOrder::Rgb | ChannelOrder::Rgba | ChannelOrder::Bgra
        ) {
            return false;
        }
        let output = &request.output;
        output.width == self.shape.output_width
            && output.height == self.shape.output_height
            && output.sample == SampleType::Float32
            && output.channels == ChannelOrder::Rg
            && output.bits_per_sample == 32
    }

    fn submit(
        &self,
        request: &InferenceRequest,
        inputs: &[ImageSurface],
        outputs: &mut [WritableLease],
    ) -> Result<Vec<ResourceLease>> {
        if !self.supports(request) {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::Unsupported,
                format!("RKNN 不支持这次请求：{}", request.model),
            ));
        }
        if inputs.len() != request.input_count as usize
            || outputs.len() != request.output_count as usize
        {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "提交的输入或输出数量与请求声明不一致",
            ));
        }
        for input in inputs {
            if !input.valid() || input.domain() != self.domain {
                return Err(incompatible("输入面无效或不在本 provider 的资源域上"));
            }
            if *input.descriptor() != request.input {
                return Err(incompatible("提交的输入描述与请求不一致"));
            }
        }
        for output in outputs.iter() {
            if !output.valid() || output.descriptor().domain != self.domain {
                return Err(incompatible("输出写租约无效或不在本 provider 的资源域上"));
            }
        }
        // **两路输出不能是同一块。** 两张流场是两个方向，写进同一块分配的结果是第二次覆盖
        // 第一次，而下游拿到的两个方向会完全相同——那看起来像是模型失效，不像是绑错了。
        let (Some(first_output), Some(second_output)) = (outputs.first(), outputs.get(1)) else {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "提交的输入或输出数量与请求声明不一致",
            ));
        };
        if first_output.descriptor().allocation == second_output.descriptor().allocation {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "两路输出必须是两块不同的分配",
            ));
        }

        let mut session = self.session.lock().unwrap_or_else(PoisonError::into_inner);
        for (slot, input) in inputs.iter().enumerate() {
            self.stage_input(&mut session, slot, input, request)?;
        }
        session.run()?;
        let mut published = Vec::with_capacity(outputs.len());
        for (slot, output) in outputs.iter_mut().enumerate() {
            published.push(self.publish_output(session.output(slot), output, request)?);
        }
        drop(session);
        self.inferences.fetch_add(1, Ordering::Relaxed);
        Ok(published)
    }
}

/// 按 `capabilities::INFERENCE_PROVIDING` 注册的工厂。
#[derive(Clone)]
pub struct RknnInferenceFactory {
    model_identity: String,
    model_path: PathBuf,
    access: Arc<dyn ResourceAccess>,
    domain: ResourceDomainId,
}

impl core::fmt::Debug for RknnInferenceFactory {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("RknnInferenceFactory")
            .field("model_identity", &self.model_identity)
            .field("model_path", &self.model_path)
            .field("domain", &self.domain)
            .finish_non_exhaustive()
    }
}

impl RknnInferenceFactory {
    /// 记下开会话要的事实。理由见 [`RknnInference::create`]。
    #[must_use]
    pub fn new(
        model_identity: String,
        model_path: PathBuf,
        access: Arc<dyn ResourceAccess>,
        domain: ResourceDomainId,
    ) -> Self {
        Self {
            model_identity,
            model_path,
            access,
            domain,
        }
    }

    /// 开一个会话。
    ///
    /// # Errors
    ///
    /// 同 [`RknnInference::create`]。
    pub fn open(&self) -> Result<RknnInference> {
        RknnInference::create(
            self.model_identity.clone(),
            &self.model_path,
            Arc::clone(&self.access),
            self.domain,
        )
    }
}
