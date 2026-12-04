// SPDX-License-Identifier: LicenseRef-Proprietary

//! 编解码、图像处理、kernel 派发与推理的输入输出契约。
//!
//! 关键约束来自实际踩过的坑：解码器会重排、会在流中途改变格式、会保留输入缓冲直到
//! 自己用完，也需要 drain 才能吐出最后几帧。这些不是实现细节，而是调用方必须遵守的
//! 时序契约，因此写进接口而不是注释。

use core::any::Any;

use pano_core::{Error, ErrorCode, MediaTime, Result, Status, domain};

use crate::buffer::BufferSurface;
use crate::image::{ColorSpec, ImageDescriptor, ImageSurface};
use crate::resource::{ResourceLease, WritableLease};
use crate::resource_domain::ResourceDomainId;

/// 一个编码样本。pts 与 dts 分属不同时钟，不能互相替代。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EncodedSample {
    /// 码流字节。
    pub data: Vec<u8>,
    /// 呈现时间。
    pub presentation_time: MediaTime,
    /// 解码时间。
    pub decode_time: MediaTime,
    /// 时长。
    pub duration: MediaTime,
    /// 是否同步帧。
    pub keyframe: bool,
    /// 同步帧上携带的解码器配置（HEVC 是 hvcC 的 atom payload，不含 atom header）。
    ///
    /// 编码器**只在同步帧上**能给出完整的配置记录，而封装方必须拿到它才能写出可独立
    /// 解码的片段。用 `Option` 而不是空 `Vec`：非同步帧是**根本没有**配置，与"有一个
    /// 长度为零的配置"不是一回事，后者是坏数据。它是**不透明字节**，Contracts 不解析。
    pub decoder_configuration: Option<Vec<u8>>,
    /// Optional Dolby Vision configuration atom supplied by the encoder on sync frames.
    pub dolby_vision_configuration: Option<Vec<u8>>,
}

/// 提交的结果。队列满是背压信号，不是错误：调用方应等 credit 后重试，而不是把样本
/// 无界地缓存在自己这边。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SubmitOutcome {
    /// 已接收。
    Accepted,
    /// 队列满。
    WouldBlock,
}

/// 取结果时的状态。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ReceiveOutcome {
    /// 产出了一项。
    Produced,
    /// 暂时没有输出，但流未结束。
    NotReady,
    /// 输出格式变化。调用方须重新准备下游，而不是把新尺寸塞进旧池。
    FormatChanged,
    /// drain 完成，不会再有输出。
    EndOfStream,
}

/// 一帧画面**加上它的时间**。
///
/// 两路眼睛按呈现时间配对是整条链的前提，丢了时间整个会话就配不起来。编码那一侧要的
/// 是同一种东西，所以两侧共用这一个类型。
#[derive(Clone, Debug, Default)]
pub struct TimedPicture {
    /// 画面。
    pub image: ImageSurface,
    /// 呈现时间。
    pub presentation_time: MediaTime,
    /// 时长。
    pub duration: MediaTime,
}

/// 解码侧的名字：读起来是"解出来的一帧"。
pub type DecodedPicture = TimedPicture;

/// 一路解码器。每条流一个，由 [`VideoDecoderFactory`] 打开。
pub trait VideoDecoding: Send {
    /// 提交一个编码样本。实现方可能保留样本的存储直到自己用完，因此按值接收所有权。
    ///
    /// # Errors
    ///
    /// 样本非法或解码器失败时返回错误；队列满以 [`SubmitOutcome::WouldBlock`] 返回。
    fn submit(&mut self, sample: EncodedSample) -> Result<SubmitOutcome>;

    /// 取一帧。返回的面带租约与 ready completion，**并且带着它的时间**。
    ///
    /// # Errors
    ///
    /// 解码失败时返回错误。
    fn receive(&mut self, output: &mut DecodedPicture) -> Result<ReceiveOutcome>;

    /// 停止接收新输入，把已提交的样本全部吐完。
    ///
    /// # Errors
    ///
    /// 解码器失败时返回错误。
    fn drain(&mut self) -> Status;

    /// 排空当前 GOP 内已提交的延迟帧而不关闭解码器，以便跳过后续整段 GOP 后在下一 IDR 恢复。
    ///
    /// # Errors
    ///
    /// 解码器失败时返回错误。
    fn drain_gop(&mut self) -> Status {
        Ok(())
    }

    /// 丢弃在途工作与内部状态，用于 seek。之后属于新的 epoch。
    ///
    /// # Errors
    ///
    /// 解码器失败时返回错误。
    fn flush(&mut self) -> Status;

    /// 格式变化后的新描述。仅在 `receive` 返回 `FormatChanged` 之后有意义。
    ///
    /// # Errors
    ///
    /// 尚无格式时返回错误。
    fn current_format(&self) -> Result<ImageDescriptor>;
}

/// 开一路解码器要的事实。
///
/// 配置字节是**不透明**的：解析是容器插件与 provider 之间的约定，`codec` 是它们对暗号
/// 的那个名字。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct VideoDecoderRequest {
    /// 形如 `"hevc"`。不认识的名字要如实拒绝。
    pub codec: String,
    /// 不透明的解码器配置。
    pub configuration: Vec<u8>,
    /// 期望解码结果落在哪个资源域。provider 不满足时如实拒绝，**不要**悄悄换一个。
    pub output_domain: ResourceDomainId,
    /// 容器声明的色彩学（矩阵、原色、传递函数与范围），供解码器设置输出帧描述与硬件输出范围。
    pub color: ColorSpec,
    /// Optional decoded-frame color conversion requested from the provider.
    pub output_color: Option<ColorSpec>,
    /// Request a native packed 10-bit BGR texture for direct sampling.
    pub packed_rgb10: bool,
}

/// 开解码器的工厂。
///
/// **注册表发的是共享实例，而解码器每条流一个。** 两路眼睛共用一个解码器会把两条流的
/// 重排序缓冲、参数集与 EOS 状态混在一起，而那不会报错，只会给出错乱的帧。所以按
/// `VIDEO_DECODING` 注册的是这个工厂。
pub trait VideoDecoderFactory: Send + Sync {
    /// 这份请求这个 provider 接不接。不认识的 codec、解不了的参数集、给不出的输出域
    /// 都要如实拒绝——**不要**返回 true 然后在第一帧失败。
    fn supports(&self, request: &VideoDecoderRequest) -> bool;

    /// 开一路。每一路独立，互不影响。
    ///
    /// # Errors
    ///
    /// 不支持的请求或底层打开失败时返回错误。
    fn open(&self, request: &VideoDecoderRequest) -> Result<Box<dyn VideoDecoding>>;
}

/// Exclusive consumer of an encoder's bounded output queue.
pub trait EncodedOutputReader: Send {
    /// Wait for the next packet in decode order. End of stream follows the last accepted frame.
    ///
    /// # Errors
    /// Returns any encoding failure encountered while producing this output.
    fn next_sample(&mut self) -> Result<Option<EncodedSample>>;
}

/// 一路编码器。每路一个，由 [`VideoEncoderFactory`] 打开。
pub trait VideoEncoding: Send {
    /// 提交一帧**和它的时间**。队列满时返回 `WouldBlock`——与解码侧同一种背压信号。
    ///
    /// # Errors
    ///
    /// 帧非法或编码器失败时返回错误。
    fn submit(&mut self, frame: TimedPicture) -> Result<SubmitOutcome>;

    /// 取一个编码样本。同步帧上 `decoder_configuration` 非空。
    ///
    /// # Errors
    ///
    /// 编码器失败时返回错误。
    fn receive(&mut self, output: &mut EncodedSample) -> Result<ReceiveOutcome>;

    /// 停止接收新输入，把已提交的帧全部编完。
    ///
    /// # Errors
    ///
    /// 编码器失败时返回错误。
    fn drain(&mut self) -> Status;

    /// 编码器实际接受的输入格式。计划编译时据此决定是否需要转换节点。
    ///
    /// # Errors
    ///
    /// 编码器尚未配置时返回错误。
    fn accepted_input_format(&self) -> Result<ImageDescriptor>;

    /// Claim the output queue before feeding the encoder. The submission thread can then
    /// keep working while a separate thread receives completed packets and releases credit.
    fn take_output_reader(&mut self) -> Option<Box<dyn EncodedOutputReader>> {
        None
    }

    /// Wake the reader once production ends, including when the producer exits early.
    fn close_output_reader(&mut self) {}

    /// 当编码器队列满导致上游背压时，阻塞等待编码输出就绪或超时。
    ///
    /// 默认空实现；支持事件通知的硬件编码器应覆写为 `Condvar` 等待以消除轮询睡眠。
    fn wait_for_progress(&self, _timeout: core::time::Duration) {}
}

/// 开一路编码器要的事实。码率、GOP、帧率**不是**设备的性质而是这一次会话的事。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VideoEncoderRequest {
    /// 形如 `"hevc"`。不认识的名字如实拒绝。
    pub codec: String,
    /// 打算喂给它的帧格式。
    pub input: ImageDescriptor,
    /// 输入帧所在的资源域。跨域要先由 `ResourceInterop` 协商，不在这里顺手搬。
    pub input_domain: ResourceDomainId,
    /// 平均码率。
    pub average_bitrate: u32,
    /// 两个同步帧之间最多隔多少帧。0 表示由实现方决定。
    pub keyframe_interval: u32,
    /// 帧率分子。
    pub frame_rate_numerator: u32,
    /// 帧率分母。
    pub frame_rate_denominator: u32,
    /// 为真时不接受软件编码器。产品路径应保持真。
    pub require_hardware: bool,
}

impl Default for VideoEncoderRequest {
    fn default() -> Self {
        Self {
            codec: String::new(),
            input: ImageDescriptor::default(),
            input_domain: ResourceDomainId::default(),
            average_bitrate: 0,
            keyframe_interval: 0,
            frame_rate_numerator: 0,
            frame_rate_denominator: 0,
            require_hardware: true,
        }
    }
}

/// 开编码器的工厂。理由与 [`VideoDecoderFactory`] 相同。
pub trait VideoEncoderFactory: Send + Sync {
    /// 这份请求这个 provider 接不接。
    fn supports(&self, request: &VideoEncoderRequest) -> bool;

    /// 开一路。
    ///
    /// # Errors
    ///
    /// 不支持的请求或底层打开失败时返回错误。
    fn open(&self, request: &VideoEncoderRequest) -> Result<Box<dyn VideoEncoding>>;
}

/// 语义化的 2D 图像操作。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ImageOperation {
    /// 格式转换。
    Convert,
    /// 缩放。
    Resize,
    /// 裁剪。
    Crop,
    /// 复制。
    #[default]
    Copy,
    /// 旋转。
    Rotate,
}

/// 一次 2D 操作的请求。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ImageOperationRequest {
    /// 操作。
    pub operation: ImageOperation,
    /// 源描述。
    pub source: ImageDescriptor,
    /// 目标描述。
    pub destination: ImageDescriptor,
}

/// 固定功能 2D 图像处理。**单输入单输出。**
///
/// RGA、VAAPI VPP、GPU 与 CPU 都实现它，但各自支持的操作子集不同——因此 `supports()`
/// 是接口的一部分，不是文档。
pub trait ImageProcessing: Send + Sync {
    /// 这项操作在这组格式上是否真的被支持。全景投影、任意光流 warp 和融合不属于固定
    /// 功能 2D 硬件，实现方应当如实拒绝。
    fn supports(&self, request: &ImageOperationRequest) -> bool;

    /// 返回**已发布的只读租约**。写租约交给实现方之后，只有它知道写完的时刻，因此也
    /// 只有它能调用 [`WritableLease::publish`]。
    ///
    /// # Errors
    ///
    /// 请求不支持、面无效或硬件失败时返回错误。
    fn submit(
        &self,
        request: &ImageOperationRequest,
        source: &ImageSurface,
        destination: WritableLease,
    ) -> Result<ResourceLease>;
}

/// 一次 kernel 派发。
///
/// kernel 由**标识**指定，provider 负责认识这个名字并提供一份数值上等价的实现。同一个
/// kernel 在 Metal / GLES / host 上是三份不同的代码，由编译器在合法候选里选，而不是由
/// 调用方点名后端。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ComputeRequest {
    /// 形如 `"studio.pano_rect"`。配方与 provider 对这个名字达成一致。
    pub kernel: String,
    /// 图像输入的数量。
    pub image_input_count: usize,
    /// 缓冲输入的数量。网格、遮罩、逐列补偿因子走这里。
    pub buffer_input_count: usize,
    /// 输出描述。
    pub output: ImageDescriptor,
    /// 输出面的数量。**同一个描述符，出几张。** 拆成两次提交是真的多跑一遍光栅或模型。
    pub output_count: u32,
    /// 逐帧标量参数的字节数，按 kernel 名字约定布局。**只放标量**。
    pub parameter_bytes: usize,
}

impl Default for ComputeRequest {
    fn default() -> Self {
        Self {
            kernel: String::new(),
            image_input_count: 0,
            buffer_input_count: 0,
            output: ImageDescriptor::default(),
            output_count: 1,
            parameter_bytes: 0,
        }
    }
}

/// 只可移动的帧局部 compute 状态。后端类型藏在这个接口后面。
pub trait ComputePreparation: Send {
    /// 转为 `Any`，供产生它的 provider 取回具体类型。
    fn into_any(self: Box<Self>) -> Box<dyn Any + Send>;
}

/// 按名字派发的 kernel。
pub trait ComputeProviding: Send + Sync {
    /// 这个 kernel 在这组描述上是否真的有实现。不认识的名字要如实拒绝，**不要**退化成
    /// 一个"差不多"的通用操作。
    fn supports(&self, request: &ComputeRequest) -> bool;

    /// 这个实现是否**必须每个会话一份**。
    ///
    /// 默认 false。返回 true 的是带跨帧状态的实现——两条流共用这样一个实例，两段历史
    /// 会混在一起而**不报错**。注册表会拒绝把这样的实例注册成共享。
    fn requires_per_session_instance(&self) -> bool {
        false
    }

    /// 返回 `&dyn Any` 供下游查询特定算法结构。默认返回 `None`。
    fn as_any(&self) -> Option<&dyn core::any::Any> {
        None
    }

    /// 派发。三组输入与输出的数量都必须与请求里声明的一致——provider 自己核对。返回
    /// 已发布的只读租约，顺序与传入的写租约一一对应；实现方用
    /// `core::mem::take(&mut outputs[i]).publish(..)` 取走写租约。
    ///
    /// # Errors
    ///
    /// 数量不符、面无效或执行失败时返回错误；不按较短的那个截断。
    fn submit(
        &self,
        request: &ComputeRequest,
        images: &[ImageSurface],
        buffers: &[BufferSurface],
        parameters: &[u8],
        outputs: &mut [WritableLease],
    ) -> Result<Vec<ResourceLease>>;

    /// Whether frame-local work can be prepared on a producer thread.
    fn supports_preparation(&self, _request: &ComputeRequest) -> bool {
        false
    }

    /// Produce frame-local outputs on the decode worker using the planned device allocator.
    /// The provider owns its worker context and returns leases ready for cross-thread use.
    /// # Errors
    /// Returns Unsupported when the provider has no isolated preparation.
    fn prepare_outputs(
        &self,
        _request: &ComputeRequest,
        _images: &[ImageSurface],
        _buffers: &[BufferSurface],
        _parameters: &[u8],
        _allocator: &dyn crate::ResourceAllocator,
    ) -> Result<Vec<ResourceLease>> {
        Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::Unsupported,
            "Compute provider cannot prepare frames",
        ))
    }

    /// 在隔离的前缀边界上取走帧局部状态，包括失败清理。默认实现没有可转移的状态。
    fn take_frame_preparation(&self) -> Option<Box<dyn ComputePreparation>> {
        None
    }

    /// 带预备状态的派发。默认实现不接受预备状态。
    ///
    /// # Errors
    ///
    /// 默认实现收到预备状态时返回 [`ErrorCode::Unsupported`]；其余同
    /// [`ComputeProviding::submit`]。
    fn submit_prepared(
        &self,
        request: &ComputeRequest,
        images: &[ImageSurface],
        buffers: &[BufferSurface],
        parameters: &[u8],
        outputs: &mut [WritableLease],
        preparation: Option<Box<dyn ComputePreparation>>,
    ) -> Result<Vec<ResourceLease>> {
        if preparation.is_some() {
            return Err(Error::new(
                domain::CONTRACTS,
                ErrorCode::Unsupported,
                "Compute provider cannot consume preparation",
            ));
        }
        self.submit(request, images, buffers, parameters, outputs)
    }
}

/// 一次推理请求。
///
/// 模型由**标识**指定，不由文件路径指定：同一个模型在不同后端上是不同的文件，让调用方
/// 传路径就等于让它替 provider 选后端。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InferenceRequest {
    /// 形如 `"studio.ai_overlap"`。
    pub model: String,
    /// 输入描述。
    pub input: ImageDescriptor,
    /// 输入面的数量。
    pub input_count: u32,
    /// 输出描述。
    pub output: ImageDescriptor,
    /// 输出面的数量。
    pub output_count: u32,
    /// batch。每帧都会变的张量形状要在这里声明。
    pub batch: u32,
}

impl Default for InferenceRequest {
    fn default() -> Self {
        Self {
            model: String::new(),
            input: ImageDescriptor::default(),
            input_count: 1,
            output: ImageDescriptor::default(),
            output_count: 1,
            batch: 1,
        }
    }
}

/// 不透明、拥有所有权、只用一次的推理预备结果。它不含已提交的时序状态。
pub trait InferencePreparation: Send {
    /// 转为 `Any`，供产生它的 provider 取回具体类型。
    fn into_any(self: Box<Self>) -> Box<dyn Any + Send>;
}

/// 推理。与图像处理是**两种能力**，不是同一种的两个用法。
pub trait InferenceProviding: Send + Sync {
    /// 是否支持预备。一个串行生产者可以在消费者提交更早的帧时预备；选择支持的实现必须
    /// 隔离生产者的临时状态，且绝不推进历史。
    fn supports_preparation(&self, request: &InferenceRequest) -> bool {
        let _ = request;
        false
    }

    /// 预备。
    ///
    /// # Errors
    ///
    /// 默认实现返回 [`ErrorCode::Unsupported`]。
    fn prepare(
        &self,
        request: &InferenceRequest,
        inputs: &[ImageSurface],
    ) -> Result<Box<dyn InferencePreparation>> {
        let _ = (request, inputs);
        Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::Unsupported,
            "Inference preparation unavailable",
        ))
    }

    /// 是否支持将输入预处理（如 GPU 降采样）与模型主体推理（如 ANE）拆成独立两级预备。
    fn supports_split_preparation(&self, request: &InferenceRequest) -> bool {
        let _ = request;
        false
    }

    /// 两级预备的第一步：仅做输入预处理，不占用模型主体推理引擎（如 ANE）。
    ///
    /// # Errors
    ///
    /// 默认实现返回 [`ErrorCode::Unsupported`]。
    fn prepare_inputs(
        &self,
        request: &InferenceRequest,
        inputs: &[ImageSurface],
    ) -> Result<Box<dyn InferencePreparation>> {
        let _ = (request, inputs);
        Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::Unsupported,
            "Split inference input preparation unavailable",
        ))
    }

    /// 两级预备的第二步：消费 [`Self::prepare_inputs`] 产出的中间输入并执行模型主体预备推理。
    ///
    /// # Errors
    ///
    /// 默认实现返回 [`ErrorCode::Unsupported`]。
    fn prepare_from_inputs(
        &self,
        request: &InferenceRequest,
        inputs: &[ImageSurface],
        prepared_inputs: Box<dyn InferencePreparation>,
    ) -> Result<Box<dyn InferencePreparation>> {
        let _ = (request, inputs, prepared_inputs);
        Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::Unsupported,
            "Split inference model preparation unavailable",
        ))
    }

    /// 带预备结果的提交。
    ///
    /// # Errors
    ///
    /// 默认实现收到预备结果时返回 [`ErrorCode::InvalidArgument`]；其余同
    /// [`InferenceProviding::submit`]。
    fn submit_prepared(
        &self,
        request: &InferenceRequest,
        inputs: &[ImageSurface],
        outputs: &mut [WritableLease],
        prepared: Option<Box<dyn InferencePreparation>>,
    ) -> Result<Vec<ResourceLease>> {
        if prepared.is_some() {
            return Err(Error::new(
                domain::CONTRACTS,
                ErrorCode::InvalidArgument,
                "Unexpected preparation",
            ));
        }
        self.submit(request, inputs, outputs)
    }

    /// 这个模型在这组形状上是否真的能跑。缺权重、形状不支持、精度不满足都要如实拒绝。
    fn supports(&self, request: &InferenceRequest) -> bool;

    /// 这个实现是否**必须每个会话一份**。理由同
    /// [`ComputeProviding::requires_per_session_instance`]。
    fn requires_per_session_instance(&self) -> bool {
        false
    }

    /// 返回 `&dyn Any` 供组合根查询具体推理实现（如原生 Metal 融合回调或局部列 ROI）。默认返回 `None`。
    fn as_any(&self) -> Option<&dyn Any> {
        None
    }

    /// 提交。返回已发布的只读租约，顺序与传入的写租约一一对应。
    ///
    /// # Errors
    ///
    /// 数量不符、面无效或推理失败时返回错误。
    fn submit(
        &self,
        request: &InferenceRequest,
        inputs: &[ImageSurface],
        outputs: &mut [WritableLease],
    ) -> Result<Vec<ResourceLease>>;
}
