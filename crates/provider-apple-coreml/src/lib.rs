// SPDX-License-Identifier: LicenseRef-Proprietary

//! Core ML 上的模型执行。**这一层不认识任何厂商的资源格式。**
//!
//! 它做的事很窄：把一组（指纹已锁定的）资源文件解出来、装成一个 `.mlmodelc`、按声明
//! 的张量契约校验模型描述、然后用 float32 的 multiarray 跑一次同步预测。
//!
//! # 为什么资源解码由调用方注入
//!
//! 提取出来的模型资源是**数据**，但它的封装格式属于产出它的那个产品——那是配方的
//! 知识，不是平台的。让这一层认识某一家的格式，等于把"用 Core ML 跑模型"与"读
//! DJI Studio 1.2.11 的资源包"绑在一起，而下一个产品版本换了格式就要改平台层。
//!
//! # 为什么三个模型合并成一份实现
//!
//! `NNBackbone`、`NNFlow`、`PostProcesser` 只在**名字与形状**上不同：指纹校验、解码、
//! 写 scratch、缓存、加载、描述校验、strided 回读，全都是同一段。三份代码会各自漂移，
//! 而漂移的地方正好是最难看出来的那些。所以这里把机制收成一份，模型变成一张**表**。
//!
//! # 描述校验不是可选的
//!
//! 模型描述与声明的张量契约对不上时 [`CoreMlModel::open`] 失败，而不是"先跑跑看"。
//! 形状不符时 Core ML 不一定报错——它可能按自己的形状解释那块内存，给出一张几何错位
//! 的输出，而那不会崩。
//!
//! # 平台
//!
//! Apple 平台上通过 Objective-C 运行时调用 Core ML（见 `pano-objc`）。其他平台编译
//! "如实报告不可用"的实现：[`CoreMlModel::open`] 返回 `unsupported`，调用方据此走别的
//! 路，而不是拿到一个会在第一次预测时崩掉的对象。

use core::ffi::c_void;
use std::path::Path;

use pano_core::{Error, ErrorCode, Result, domain};

#[cfg(target_vendor = "apple")]
#[path = "apple.rs"]
mod imp;
#[cfg(all(
    not(target_vendor = "apple"),
    target_os = "linux",
    target_arch = "x86_64"
))]
#[path = "cuda.rs"]
mod imp;
#[cfg(not(any(
    target_vendor = "apple",
    all(target_os = "linux", target_arch = "x86_64")
)))]
#[path = "unavailable.rs"]
mod imp;
mod tensor_read;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub use imp::load_graph as load_cuda_graph;

/// Core ML 的计算单元策略，数值与 `MLComputeUnits` 一致。
///
/// **应当显式给出**：数值一致性是策略相关的，一个默认值会让"这份证据是在哪种策略下
/// 取的"变得不可知。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum CoreMlComputeUnits {
    /// 只用 CPU。
    CpuOnly = 0,
    /// CPU 与 GPU。
    CpuAndGpu = 1,
    /// 全部可用单元。
    #[default]
    All = 2,
    /// CPU 与神经网络引擎。
    CpuAndNeuralEngine = 3,
}

/// 张量的元素类型。
///
/// 输入一律以 `f32` 交给这一层；`Float16` 说的是**模型声明的类型**。输出是 float16
/// 时这一层解半精度再交出来——调用方拿到的始终是 `f32`，位型的事不该泄到它那边。
///
/// ordinary 的 AI 重叠模型输出的是 float16，而 `HighPrecision` 的三个模型全是
/// float32。写死 float32 的话第二个消费者接不上，而"描述对不上"在 Core ML 那边不一定
/// 报错——它可能按自己的类型解释那块内存。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum CoreMlDataType {
    /// IEEE 754 binary32。
    #[default]
    Float32,
    /// IEEE 754 binary16。
    Float16,
}

/// 一路张量的名字与形状。形状是**逐维**的，密集行主序。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CoreMlTensor {
    /// 模型描述中的特征名。
    pub name: String,
    /// 逐维尺寸。
    pub shape: Vec<usize>,
    /// 模型声明的元素类型。
    pub data_type: CoreMlDataType,
    /// 输入是否由构造保证有限（如 u8→f32 归一化派生），可跳过进模型前的全量 finite 扫描。
    /// 仅对**确由 u8 派生**的输入置真；模型输出派生的输入必须保持假以保留 NaN 拦截。
    /// 等价性仅在有限输入域成立：置真即断言该输入永不含非有限值。
    pub trusted_finite: bool,
}

impl CoreMlTensor {
    /// 元素总数。乘积溢出时为 `None`。
    #[must_use]
    pub fn element_count(&self) -> Option<usize> {
        self.shape
            .iter()
            .try_fold(1_usize, |count, &size| count.checked_mul(size))
    }
}

/// 借用的输出张量，只在同步的读取回调期间有效。
///
/// 读取方必须自行校验逻辑元素都是有限值；padding 不属于张量。
///
/// # Invariants
///
/// `data` 为空，或者当 `strides` 与 `tensor.shape` 等长且各项为正时，`data` 指向一块
/// 按 `tensor.data_type` 对齐、覆盖该 strided 布局全部元素的存储，并在 `'a` 期间有效
/// 且不被修改。
#[derive(Clone, Copy, Debug)]
pub struct CoreMlOutputView<'a> {
    data: *const c_void,
    tensor: &'a CoreMlTensor,
    strides: &'a [usize],
}

impl<'a> CoreMlOutputView<'a> {
    /// 由原始存储构造视图。
    ///
    /// # Safety
    ///
    /// `data` 为空，或者当 `strides` 与 `tensor.shape` 等长且各项为正时，`data` 指向一块
    /// 按 `tensor.data_type` 对齐、覆盖 `Σ (shape[i] - 1) * strides[i] + 1` 个元素的
    /// 存储，并在 `'a` 期间有效且不被修改。
    #[must_use]
    pub unsafe fn from_raw_parts(
        data: *const c_void,
        tensor: &'a CoreMlTensor,
        strides: &'a [usize],
    ) -> Self {
        // INVARIANT: 调用方保证。
        Self {
            data,
            tensor,
            strides,
        }
    }

    /// 原始存储。按 [`CoreMlOutputView::tensor`] 的类型与 [`CoreMlOutputView::strides`]
    /// 的跨度（以元素计）解释。
    #[must_use]
    pub fn data(&self) -> *const c_void {
        self.data
    }

    /// 声明的张量契约。
    #[must_use]
    pub fn tensor(&self) -> &'a CoreMlTensor {
        self.tensor
    }

    /// 逐维跨度，以元素计。
    #[must_use]
    pub fn strides(&self) -> &'a [usize] {
        self.strides
    }

    /// 按跨度读出密集行主序的 `f32` 副本；float16 输出按位精确展宽。
    ///
    /// # Errors
    ///
    /// - 视图为空、形状为空或跨度与形状维数不符、某维尺寸或跨度为零时返回
    ///   [`ErrorCode::InvalidArgument`]；
    /// - 元素数或跨度范围溢出时返回 [`ErrorCode::OutOfBounds`]；
    /// - 有非有限的逻辑元素时返回 [`ErrorCode::InvalidFormat`]。
    pub fn copy(&self) -> Result<Vec<f32>> {
        let shape = &self.tensor.shape;
        if self.data.is_null() || shape.is_empty() || self.strides.len() != shape.len() {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "Invalid tensor view",
            ));
        }
        let mut count = 1_usize;
        let mut extent = 1_usize;
        let maximum = usize::MAX / size_of::<f32>();
        for (&size, &stride) in shape.iter().zip(self.strides) {
            if stride == 0 || size == 0 {
                return Err(Error::new(
                    domain::PLATFORM,
                    ErrorCode::InvalidArgument,
                    "Invalid tensor stride/shape",
                ));
            }
            if size > maximum / count || (size - 1) > (maximum - extent) / stride {
                return Err(Error::new(
                    domain::PLATFORM,
                    ErrorCode::OutOfBounds,
                    "Tensor extent overflow",
                ));
            }
            count *= size;
            extent += (size - 1) * stride;
        }
        let mut values = vec![0.0_f32; count];
        // SAFETY: 上面已确认跨度与形状等长、各项为正且范围不溢出；按类型不变量 `data` 覆盖
        // 该布局并按元素类型对齐；`values` 是独立的存储，长度等于元素总数。
        let finite = unsafe {
            tensor_read::read_tensor(
                self.data,
                self.tensor.data_type == CoreMlDataType::Float16,
                shape,
                self.strides,
                &mut values,
            )
        };
        if !finite {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidFormat,
                format!("Non-finite model output: {}", self.tensor.name),
            ));
        }
        Ok(values)
    }

    /// 按跨度将 `Float16` 输出张量直接拷入调用方提供的密集行主序 `u16` 切片（零 `f16 <-> f32` 转换）。
    ///
    /// # Errors
    ///
    /// - 声明类型非 `Float16`、视图为空、跨度/形状不合法或 `dst` 长度不匹配时返回 [`ErrorCode::InvalidArgument`]；
    /// - 跨度范围溢出时返回 [`ErrorCode::OutOfBounds`]；
    /// - 输出包含非有限半精度值时返回 [`ErrorCode::InvalidFormat`]。
    pub fn copy_f16_into(&self, dst: &mut [u16]) -> Result<()> {
        let shape = &self.tensor.shape;
        if self.tensor.data_type != CoreMlDataType::Float16
            || self.data.is_null()
            || shape.is_empty()
            || self.strides.len() != shape.len()
        {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "Invalid Float16 tensor view",
            ));
        }
        let mut count = 1_usize;
        let mut extent = 1_usize;
        let maximum = usize::MAX / size_of::<u16>();
        for (&size, &stride) in shape.iter().zip(self.strides) {
            if stride == 0 || size == 0 {
                return Err(Error::new(
                    domain::PLATFORM,
                    ErrorCode::InvalidArgument,
                    "Invalid tensor stride/shape",
                ));
            }
            if size > maximum / count || (size - 1) > (maximum - extent) / stride {
                return Err(Error::new(
                    domain::PLATFORM,
                    ErrorCode::OutOfBounds,
                    "Tensor extent overflow",
                ));
            }
            count *= size;
            extent += (size - 1) * stride;
        }
        if dst.len() != count {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                format!(
                    "Float16 output buffer length mismatch for {}: expected {count}, got {}",
                    self.tensor.name,
                    dst.len()
                ),
            ));
        }
        // SAFETY: 已校验 `Float16` 类型、形状与跨度范围不溢出，且 `dst.len() == count`。
        let finite =
            unsafe { tensor_read::read_tensor_f16(self.data, shape, self.strides, dst) };
        if !finite {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidFormat,
                format!("Non-finite Float16 model output: {}", self.tensor.name),
            ));
        }
        Ok(())
    }
}

/// 自定义的输出读取方式。不给时使用 [`CoreMlOutputView::copy`]。
pub type CoreMlOutputReader = dyn Fn(&CoreMlOutputView<'_>) -> Result<Vec<f32>>;

/// 一个要解出来的资源文件：包内相对路径，加上它的 SHA-256。
///
/// 指纹是**对源文件**的，不是对解出来的内容——先验证再解码，这样一个被换掉的文件在
/// 进解码器之前就被拦住。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CoreMlResource {
    /// 包内相对路径。源文件是 `<directory>/<path>.eng.enc`。
    pub path: String,
    /// 源文件的 SHA-256，小写十六进制。
    pub sha256: String,
}

/// 资源解码器。拿到的是已经通过指纹校验的原始字节。
pub type CoreMlResourceDecoder = dyn Fn(&[u8]) -> Result<Vec<u8>>;

/// 打开一个模型所需的全部描述。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CoreMlModelRequest {
    /// 含 `<path>.eng.enc` 的目录。**必须是绝对路径**：相对路径的含义取决于谁在什么
    /// 目录下跑，而那不是模型身份的一部分。
    pub directory: String,
    /// 解出来的 `.mlmodelc` 目录名。它只影响诊断与缓存键的可读性。
    pub package_name: String,
    /// 要解出来的资源文件。
    pub resources: Vec<CoreMlResource>,
    /// 输入张量契约，顺序即 [`CoreMlModel::predict`] 的输入顺序。
    pub inputs: Vec<CoreMlTensor>,
    /// 输出张量契约，顺序即 [`CoreMlModel::predict`] 的输出顺序。
    pub outputs: Vec<CoreMlTensor>,
    /// 计算单元策略。
    pub units: CoreMlComputeUnits,
}

/// 这台机器上有没有可用的 Core ML（macOS 13 或更新）。
#[must_use]
pub fn core_ml_available() -> bool {
    imp::available()
}

/// 一个已装载、描述已校验的 Core ML 模型。
#[derive(Debug)]
pub struct CoreMlModel {
    state: imp::State,
}

impl CoreMlModel {
    /// 校验资源指纹、解码、装包并加载模型，再按声明的契约校验模型描述。
    ///
    /// # Errors
    ///
    /// - 目录不是绝对路径，或缺少包名、资源列表、张量契约时返回
    ///   [`ErrorCode::InvalidArgument`]；
    /// - 没有 Core ML（非 Apple 平台或系统低于 macOS 13）时返回
    ///   [`ErrorCode::Unsupported`]；
    /// - 读写文件失败时返回 [`ErrorCode::IoError`]；
    /// - 资源大小或指纹不对、模型装不起来、描述与契约不符时返回
    ///   [`ErrorCode::InvalidFormat`]；
    /// - 解码器的错误原样返回。
    pub fn open(request: &CoreMlModelRequest, decoder: &CoreMlResourceDecoder) -> Result<Self> {
        imp::open(request, decoder).map(|state| Self { state })
    }

    /// 直接打开磁盘上已编译的 `.mlmodelc` 模型目录，并按声明的张量契约校验输入输出描述。
    ///
    /// # Errors
    ///
    /// - 路径非绝对路径、目录不存在或未声明输入输出张量契约时返回 [`ErrorCode::InvalidArgument`]；
    /// - 当前平台不支持 Core ML 时返回 [`ErrorCode::Unsupported`]；
    /// - 模型加载失败或张量描述与契约不符时返回 [`ErrorCode::InvalidFormat`]。
    pub fn open_compiled_dir(
        model_dir: &Path,
        inputs: &[CoreMlTensor],
        outputs: &[CoreMlTensor],
        units: CoreMlComputeUnits,
    ) -> Result<Self> {
        imp::open_compiled_dir(model_dir, inputs, outputs, units).map(|state| Self { state })
    }

    /// 跑一次同步预测。输入按 `request.inputs` 的顺序给，输出按 `request.outputs` 的
    /// 顺序回。
    ///
    /// **输入只接 float32 的模型张量。** float16 的输入要先在这一层做转换，而那需要一块
    /// 中间缓冲与它的生存期约定——没有消费者之前不摆那个壳子。
    ///
    /// **调用必须串行。** Core ML 的同步预测持有调用方的存储，所以输入跨度必须在返回
    /// 之前一直有效——这一条由借用保证；本类型不是 `Sync`，并发调用同一个实例不在契约内。
    ///
    /// # Errors
    ///
    /// - 输入路数或元素数与声明不符、含非有限值时返回 [`ErrorCode::InvalidArgument`]；
    /// - 输入张量不是 float32 或没有 Core ML 时返回 [`ErrorCode::Unsupported`]；
    /// - Core ML 失败或输出与声明不符时返回 [`ErrorCode::InvalidFormat`]；
    /// - 读取回调（或默认读取）的错误原样返回。
    pub fn predict(
        &self,
        inputs: &[&[f32]],
        reader: Option<&CoreMlOutputReader>,
    ) -> Result<Vec<Vec<f32>>> {
        imp::predict(&self.state, inputs, reader)
    }

    /// 以原生 IEEE 754 `Float16`（`u16` 位型）执行一次零转换同步预测，并将输出直接写入 `outputs`。
    ///
    /// 专为全半精度 ANE/GPU 模型（如视频降噪网络）设计：调用方可直接传入 Metal `STORAGE_MODE_SHARED`
    /// 缓冲的 `&[u16]` / `&mut [u16]` 切片，避免每帧数 MB 的主机侧 `f16 <-> f32` 往返与堆分配。
    ///
    /// # Errors
    ///
    /// - 输入/输出路数或长度不符、含非有限值时返回 [`ErrorCode::InvalidArgument`]；
    /// - 张量契约非 `Float16` 或当前平台无可用后端时返回 [`ErrorCode::Unsupported`]；
    /// - 推理失败或输出含非有限值时返回 [`ErrorCode::InvalidFormat`]。
    pub fn predict_f16(&self, inputs: &[&[u16]], outputs: &mut [&mut [u16]]) -> Result<()> {
        imp::predict_f16(&self.state, inputs, outputs)
    }

    /// 已成功完成的预测次数。
    #[must_use]
    pub fn prediction_count(&self) -> usize {
        imp::prediction_count(&self.state)
    }
}
