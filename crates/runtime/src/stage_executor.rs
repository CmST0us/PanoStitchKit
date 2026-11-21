// SPDX-License-Identifier: LicenseRef-Proprietary

//! 按已冻结的计划**真的执行**每一个 stage。
//!
//! ## 职责边界：运行时管"在哪儿、什么时候"，配方管"是什么"
//!
//! 运行时不知道 `studio1211.pano_rect` 需要一张 remap 表、一个网格尺寸、一段参数
//! 字节——那是配方的知识。反过来，配方也不该知道计划把这个 stage 排到了哪个 provider、
//! 哪块设备、预算还剩多少。所以每个 stage 有一个 **binding**：配方实现它，每帧回答
//! "这一步的输入是什么"；运行时负责解析 provider、按计划分配输出、按序执行、把失败
//! 如实报出来。
//!
//! ## 用名字解析 provider，不用能力+设备
//!
//! `PlannedStage::provider` 是编译阶段在诸多候选里**选定的那一个**。按能力+设备去找会
//! 在同一设备注册了两个同能力 provider 时取到先注册的那个——那样执行的就不是计划里写
//! 的实现，而且不会有任何报错。

use core::any::Any;
use core::fmt;
use std::collections::HashMap;
use std::io::Write as _;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Instant;

use pano_contracts::{
    Access, BufferSurface, ChannelOrder, ComputePreparation, ComputeProviding, ImageDescriptor,
    ImageProcessing, ImageSurface, InferencePreparation, InferenceProviding, InteropKind,
    ResourceDomainId, ResourceLease, SampleType, WritableLease, capabilities, domains,
};
use pano_core::cpu_affinity::HighCapacityCpuScope;
use pano_core::profile::{Timeline, profile_enabled, timeline_enabled};
use pano_core::{Error, ErrorCode, FrameId, MediaTime, Result, StageId, Status, domain};
use pano_platform::{BackendDeviceId, DeviceServicesSet, DomainTransfer, ProviderRegistry};

use crate::execution_plan::{ExecutionPlan, PlannedStage};
use crate::frame_set::FrameSet;

/// 一个 stage 本帧的输入。三路与 `ComputeProviding::submit` 一一对应。
#[derive(Clone, Debug, Default)]
pub struct StageInputs {
    /// 图像输入。
    pub images: Vec<ImageSurface>,
    /// 缓冲输入。
    pub buffers: Vec<BufferSurface>,
    /// 标量参数字节。
    pub parameters: Vec<u8>,
}

/// 帧局部附件：配方的每帧数据，随续体跨流水线阶段钉住。
pub type Attachment = Arc<dyn Any + Send + Sync>;

/// 到目前为止每个 stage 的输出。
///
/// 按 [`StageId`] 取，取不到返回**空切片**——调用方据此如实报错，而不是拿到"第 0 个
/// stage 的输出"。
#[derive(Default)]
pub struct StageOutputs {
    by_stage: HashMap<u32, Vec<ImageSurface>>,
    previous: Vec<ImageSurface>,
    attachments: Mutex<HashMap<usize, Attachment>>,
}

impl fmt::Debug for StageOutputs {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StageOutputs")
            .field("by_stage", &self.by_stage)
            .field("previous", &self.previous)
            .finish_non_exhaustive()
    }
}

impl StageOutputs {
    /// 某个 stage 的输出。
    #[must_use]
    pub fn of(&self, stage: StageId) -> &[ImageSurface] {
        self.by_stage.get(&stage.value()).map_or(&[], Vec::as_slice)
    }

    /// 上一个跑完的 stage 的输出。第一个 stage 拿到空切片。
    #[must_use]
    pub fn previous(&self) -> &[ImageSurface] {
        &self.previous
    }

    /// 按键取帧局部附件。键通常是绑定对象里某个成员的地址。
    #[must_use]
    pub fn attachment(&self, key: *const ()) -> Option<Attachment> {
        self.attachments
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&key.addr())
            .cloned()
    }

    /// 挂一个帧局部附件。
    pub fn attach(&self, key: *const (), value: Attachment) {
        self.attachments
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(key.addr(), value);
    }

    /// 执行器用。配方侧只读。
    pub fn record(&mut self, stage: StageId, produced: Vec<ImageSurface>) {
        self.previous.clone_from(&produced);
        self.by_stage.insert(stage.value(), produced);
    }

    /// 记录被本帧按需跳过的 stage：写入空输出槽，不覆盖 `previous`。
    pub fn record_bypassed(&mut self, stage: StageId) {
        self.by_stage.insert(stage.value(), Vec::new());
    }
}

/// 单个 stage 在当前帧的执行指令。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum StageDirective {
    /// 正常执行（默认，完全兼容既有绑定）。
    #[default]
    Full,
    /// 本帧按需跳过：不分配输出面、不做跨域搬运、不派发 provider。
    Skip,
}

/// 配方为一个 stage 提供的每帧绑定。
///
/// `produced` 是到目前为止每个 stage 的输出。把它交给绑定而不是由执行器自动接上，是
/// 因为**接法不唯一**：Cylinder 要的是两眼原图加上 AI seam，不是"上一步的输出"。
///
/// 绑定可能在预取线程与调用线程之间共享，所以需要 `Send + Sync`，状态用内部可变性。
pub trait StageBinding: Send + Sync {
    /// 查询本帧该 stage 是否需要执行；默认返回 [`StageDirective::Full`]。
    ///
    /// # Errors
    ///
    /// 状态不可用或参数非法时返回错误。
    fn directive(&self, _frames: &FrameSet, _produced: &StageOutputs) -> Result<StageDirective> {
        Ok(StageDirective::Full)
    }

    /// 本帧这个 stage 的输入。
    ///
    /// **绑定不声明请求。** 请求的形状来自计划里的探针——那是编译期用来筛候选的同一份
    /// 事实。`frames` 按 [`pano_core::CameraId`] 取，不要按下标。
    ///
    /// # Errors
    ///
    /// 输入缺失或配方状态不满足时返回错误。
    fn bind(&self, frames: &FrameSet, produced: &StageOutputs) -> Result<StageInputs>;
    /// Prepare ordered, frame-local binding data on the producer before its GPU submission.
    /// # Errors
    /// Propagates frame preparation errors.
    fn prepare_frame(&self, _frames: &FrameSet, _produced: &StageOutputs) -> Status {
        Ok(())
    }
}

/// 一个 stage 本帧花了多久（墙钟）。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StageTiming {
    /// stage。
    pub stage: StageId,
    /// stage 名。
    pub name: String,
    /// provider 的注册名。同一个 stage 在两次编译里可能落到不同实现上。
    pub provider: String,
    /// 毫秒。
    pub milliseconds: f64,
}

/// 一帧内已搬过的图像缓存项。
#[derive(Clone, Debug)]
pub struct TransferredImage {
    /// 源面。
    pub source: ImageSurface,
    /// 搬到目标域后的面。
    pub destination: ImageSurface,
    /// 目标设备。
    pub device: BackendDeviceId,
}

/// 前缀 provider 交出的帧局部状态。
pub struct PreparedCompute {
    /// provider 注册名。
    pub provider: String,
    /// 状态。被消费后为 `None`。
    pub state: Option<Box<dyn ComputePreparation>>,
}

impl fmt::Debug for PreparedCompute {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PreparedCompute")
            .field("provider", &self.provider)
            .field("state", &self.state.is_some())
            .finish()
    }
}

/// 只可移动的续体：钉住前缀产出的面与只用一次的推理预备结果。
#[derive(Default)]
pub struct PreparedExecution {
    /// 产生它的计划。
    pub plan: Option<Arc<ExecutionPlan>>,
    /// 所属帧。
    pub frame: FrameId,
    /// 到目前为止的输出。
    pub produced: StageOutputs,
    /// 一帧内的搬运缓存。只属于这个续体，完成或失败时释放，不跨帧、不跨 seek。
    pub transferred_images: Vec<TransferredImage>,
    /// 下一个要跑的 stage 下标。
    pub next: usize,
    /// 前缀已处理的可执行 stage 数（含派发与按需跳过）。
    pub dispatched: usize,
    /// 前缀中按需跳过的可执行 stage 数。
    pub bypassed: usize,
    /// 预备边界本身是否按需跳过（例如单目帧跳过首个推理 stage）。
    pub boundary_bypassed: bool,
    /// 是否处于两级预备中间态（前缀与输入预处理已完成，等待第二级工作线程运行模型主体推理）。
    pub split_boundary_pending: bool,
    /// 前缀搬运的字节数。
    pub transferred_bytes: u64,
    /// 前缀的耗时。
    pub prefix_timings: Vec<StageTiming>,
    /// 预备那一步已绑定的输入。
    pub inputs: Option<StageInputs>,
    /// Compute preparation at the suspension point, consumed once on resume.
    pub prepared_outputs: Option<Vec<ResourceLease>>,
    /// 推理预备结果。
    pub preparation: Option<Box<dyn InferencePreparation>>,
    /// 前缀 compute provider 的帧局部状态。
    pub compute_preparations: Vec<PreparedCompute>,
}

impl fmt::Debug for PreparedExecution {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PreparedExecution")
            .field("frame", &self.frame)
            .field("next", &self.next)
            .field("dispatched", &self.dispatched)
            .field("preparation", &self.preparation.is_some())
            .finish_non_exhaustive()
    }
}

/// 一个 stage 的诊断计时：动态名字版本的 `ProfileScope` + `TimelineScope`。
struct StageTrace<'a> {
    name: &'a str,
    pts: MediaTime,
    began: Option<Instant>,
    timeline: bool,
}

impl<'a> StageTrace<'a> {
    fn new(name: &'a str, pts: MediaTime) -> Self {
        let timeline = timeline_enabled();
        if timeline {
            Timeline::event(name, pts, 0, 0, 'B');
        }
        Self {
            name,
            pts,
            began: profile_enabled().then(Instant::now),
            timeline,
        }
    }
}

impl Drop for StageTrace<'_> {
    fn drop(&mut self) {
        if let Some(began) = self.began.take() {
            let ms = began.elapsed().as_secs_f64() * 1000.0;
            // 诊断输出失败不影响处理结果，忽略写入错误。
            let _ = writeln!(std::io::stderr(), "PANO_PROFILE\t{}\t{ms:.6}", self.name);
        }
        if self.timeline {
            Timeline::event(self.name, self.pts, 0, 0, 'E');
        }
    }
}

/// 预备模式：全量执行到底、预备至边界，或仅预备边界前缀与输入预处理。
#[derive(Clone, Copy, PartialEq, Eq)]
enum PrepareMode {
    None,
    Full(usize),
    PrefixOnly(usize),
}

impl PrepareMode {
    const fn boundary(self) -> Option<usize> {
        match self {
            Self::None => None,
            Self::Full(index) | Self::PrefixOnly(index) => Some(index),
        }
    }
}

/// 一个 stage 的结局。
enum StageStep {
    /// 编解码 stage，由会话驱动。
    Skipped,
    /// 本帧按需跳过（单镜头直出等场景）。
    Bypassed,
    /// 派发了一次。
    Dispatched,
    /// 在预备边界停下。
    Prepared,
}

fn is_executable(capability: pano_contracts::CapabilityId) -> bool {
    capability == capabilities::COMPUTE_PROVIDING
        || capability == capabilities::IMAGE_PROCESSING
        || capability == capabilities::INFERENCE_PROVIDING
}

/// 执行一条线性计划。
///
/// 目前执行 kernel 派发、固定功能 2D 与推理三种 stage。编解码 stage 由会话驱动。
pub struct StageExecutor {
    plan: Arc<ExecutionPlan>,
    registry: Arc<ProviderRegistry>,
    services: DeviceServicesSet,
    transfer: Option<DomainTransfer>,
    bindings: HashMap<u32, Arc<dyn StageBinding>>,
    timings: Vec<StageTiming>,
    dispatches: usize,
    bypassed: usize,
    prepared_transfer_bytes: u64,
}

impl fmt::Debug for StageExecutor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StageExecutor")
            .field("plan", &self.plan.fingerprint())
            .field("dispatches", &self.dispatches)
            .finish_non_exhaustive()
    }
}

impl StageExecutor {
    /// 每台设备一份资源服务。输出面从**这个 stage 所在设备**的分配器里取。
    #[must_use]
    pub fn new(
        plan: Arc<ExecutionPlan>,
        registry: Arc<ProviderRegistry>,
        services: DeviceServicesSet,
    ) -> Self {
        Self {
            plan,
            registry,
            services,
            transfer: None,
            bindings: HashMap::new(),
            timings: Vec::new(),
            dispatches: 0,
            bypassed: 0,
            prepared_transfer_bytes: 0,
        }
    }

    /// 执行的计划。
    #[must_use]
    pub fn plan(&self) -> &Arc<ExecutionPlan> {
        &self.plan
    }

    /// 绑定一个 stage。每个可执行的 stage 都必须绑定；漏绑在 `run()` 时如实失败。
    ///
    /// # Errors
    ///
    /// 计划里没有这个 stage 时返回 [`ErrorCode::InvalidArgument`]。
    pub fn bind_stage(&mut self, stage: StageId, binding: Arc<dyn StageBinding>) -> Status {
        // 绑一个不存在的 stage 通常是 StageId 写错了，静默接受会让它在 run() 时表现成
        // "漏绑了另一个"。
        if !self
            .plan
            .stages()
            .iter()
            .any(|planned| planned.stage == stage)
        {
            return Err(Error::new(
                domain::RUNTIME,
                ErrorCode::InvalidArgument,
                "计划里没有这个 stage",
            )
            .with("stage", stage.value()));
        }
        self.bindings.insert(stage.value(), binding);
        Ok(())
    }

    /// 同一计划、同一绑定，换一份注册表。预取线程用它拿到隔离的 provider 实例。
    #[must_use]
    pub fn with_registry(&self, registry: Arc<ProviderRegistry>) -> Self {
        let mut result = Self::new(Arc::clone(&self.plan), registry, self.services.clone());
        result.bindings.clone_from(&self.bindings);
        result
    }

    /// 跨域搬运。按需建（第一次遇到不同域的输入时），因为单域的计划一次都不需要。
    fn transfer(&mut self) -> Result<&mut DomainTransfer> {
        if self.transfer.is_none() {
            let made = self.make_transfer()?;
            self.transfer = Some(made);
        }
        self.transfer.as_mut().ok_or_else(|| {
            Error::new(
                domain::RUNTIME,
                ErrorCode::InternalError,
                "跨域搬运器构造后缺失",
            )
        })
    }

    fn make_transfer(&self) -> Result<DomainTransfer> {
        // 主机那台设备是每条跨域路径的中转站。**按域找，不按下标**。
        //
        // **不是"第一个落在主机域上的 stage 的设备"。** 一台设备可以同时提供主机域与
        // 它自己的设备域：NVDEC/NVENC 的解码输出与编码输入就是主机 P010/NV12，而它们
        // 登记在 CUDA 设备上。取到那台设备时，中转面会向 CUDA 分配器申请
        // `HOST_MAPPABLE`——设备内存给不了这一位，于是每一次跨域搬运都失败。
        //
        // 中转站的判据是**它真的能给出可映射的主机中转面**，所以逐个候选问一次分配器。
        let staging_access =
            Access::from_bits(Access::HOST_MAPPABLE.bits() | Access::DEVICE_COPY_SOURCE.bits());
        let mut candidates = self
            .plan
            .stages()
            .iter()
            .filter(|stage| stage.domain == domains::HOST)
            .map(|stage| stage.device)
            .collect::<Vec<_>>();
        // 计划里一步也不在主机域上时仍然要给出可解释的失败，而不是空列表上的 unwrap。
        candidates.dedup();
        let host_device = candidates.into_iter().find(|device| {
            let Ok(services) = self.services.for_device(*device) else {
                return false;
            };
            if self.services.access_for(*device).is_err() {
                return false;
            }
            // 一张 1×1 的 R8：只为问"这台设备给得出可映射的主机面吗"，用完即弃。
            let probe = ImageDescriptor {
                width: 1,
                height: 1,
                sample: SampleType::Unorm8,
                channels: ChannelOrder::R,
                bits_per_sample: 8,
                ..ImageDescriptor::default()
            };
            services
                .allocator()
                .allocate_image(&probe, staging_access)
                .is_ok()
        });
        let Some(host_device) = host_device else {
            // 计划里一步也不在主机域上，却出现了跨域的输入——两个设备域之间需要直连，
            // 而这一层只实现了经主机那条。
            return Err(Error::new(
                domain::RUNTIME,
                ErrorCode::Unsupported,
                "计划里没有能给出可映射主机中转面的设备，无处中转跨域搬运",
            ));
        };
        let mut transfer = DomainTransfer::create(&self.services, host_device)?;
        // (设备, 域) 的对应关系**只从计划里来**。编解码 stage 排在后面，且只登记尚未
        // 登记过的域。
        let mut mapped: Vec<ResourceDomainId> = Vec::new();
        for codecs in [false, true] {
            for stage in self.plan.stages() {
                let is_codec = stage.capability == capabilities::VIDEO_DECODING
                    || stage.capability == capabilities::VIDEO_ENCODING;
                if is_codec != codecs {
                    continue;
                }
                if codecs && mapped.contains(&stage.domain) {
                    continue;
                }
                transfer
                    .map_domain(stage.domain, stage.device)
                    .map_err(|error| error.with("stage", &stage.name))?;
                mapped.push(stage.domain);
                if stage.input_device.is_some() {
                    transfer.map_domain(stage.consuming_domain(), stage.consuming_device())?;
                    mapped.push(stage.consuming_domain());
                }
            }
        }
        Ok(transfer)
    }

    /// 这两个域之间是不是原生共享。**判据取自计划**，不在这里第二次问协商方。
    ///
    /// 按**域对**问而不是按"这一步的入边"问：一个 stage 的输入不一定来自它的前一步。
    /// 计划里只要有**任意一条**边说这两个域原生共享，就说明目标域的 adapter 能导入源域
    /// 的面——那是域的性质，与是哪两步无关。
    fn natively_shared(&self, source: ResourceDomainId, target: ResourceDomainId) -> bool {
        if !source.valid() || !target.valid() {
            return false;
        }
        let domain_of = |stage: StageId, input: bool| {
            self.plan
                .stages()
                .iter()
                .find(|planned| planned.stage == stage)
                .map_or(ResourceDomainId::default(), |planned| {
                    if input {
                        planned.consuming_domain()
                    } else {
                        planned.domain
                    }
                })
        };
        self.plan.transfers().iter().any(|edge| {
            edge.kind == InteropKind::NativeShare
                && domain_of(edge.from, false) == source
                && domain_of(edge.to, true) == target
        })
    }

    /// 在指定的推理或计算 stage 做帧局部预备，随后交给消费线程。
    ///
    /// # Errors
    ///
    /// 边界不支持预备 返回 [`ErrorCode::InvalidArgument`]；前缀执行或预备失败时
    /// 透传。失败时前缀 provider 的帧局部状态同样被取走并释放。
    pub fn prepare_until(
        &mut self,
        frames: &FrameSet,
        boundary_index: usize,
    ) -> Result<Box<PreparedExecution>> {
        self.prepare_impl(frames, boundary_index, PrepareMode::Full(boundary_index))
    }

    /// 两级预备的第一步：执行前缀 stage 与边界推理的输入预处理（如 GPU 降采样），
    /// 不阻塞在模型主体推理（如 ANE）上。随后交给独立推理线程调用 [`Self::finish_prepared_boundary`]。
    ///
    /// # Errors
    ///
    /// 边界不是推理 stage 时返回 [`ErrorCode::InvalidArgument`]；前缀或输入预处理失败时透传。
    pub fn prepare_prefix(
        &mut self,
        frames: &FrameSet,
        boundary_index: usize,
    ) -> Result<Box<PreparedExecution>> {
        if self.plan.stages().get(boundary_index).is_none_or(|stage| {
            stage.capability != capabilities::INFERENCE_PROVIDING || stage.inference_probe.is_none()
        }) {
            return Err(Error::new(
                domain::RUNTIME,
                ErrorCode::InvalidArgument,
                "Invalid split preparation boundary",
            ));
        }
        self.prepare_impl(
            frames,
            boundary_index,
            PrepareMode::PrefixOnly(boundary_index),
        )
    }

    /// 两级预备的第二步：在独立推理线程上消费 [`Self::prepare_prefix`] 产出的中间输入并执行
    /// 边界推理的模型主体预备（如 ANE）。若该帧边界已按需跳过，直接成功返回。
    ///
    /// # Errors
    ///
    /// 续体状态不匹配或模型主体预备失败时返回错误。
    pub fn finish_prepared_boundary(&mut self, execution: &mut PreparedExecution) -> Status {
        if !execution.split_boundary_pending {
            return Ok(());
        }
        let stage = self
            .plan
            .stages()
            .get(execution.next)
            .ok_or_else(cannot_prepare)?;
        if stage.capability != capabilities::INFERENCE_PROVIDING {
            return Err(cannot_prepare());
        }
        let provider = self
            .registry
            .acquire_named::<dyn InferenceProviding>(&stage.provider)?;
        let probe = stage.inference_probe.as_ref().ok_or_else(cannot_prepare)?;
        let inputs = execution.inputs.as_ref().ok_or_else(cannot_prepare)?;
        let trace = StageTrace::new(&stage.name, MediaTime::default());
        let began = Instant::now();
        let prepared = match execution.preparation.take() {
            Some(prepared_inputs) => {
                provider.prepare_from_inputs(probe, &inputs.images, prepared_inputs)?
            }
            None => provider.prepare(probe, &inputs.images)?,
        };
        drop(trace);
        execution.preparation = Some(prepared);
        execution.split_boundary_pending = false;
        execution.prefix_timings.push(StageTiming {
            stage: stage.stage,
            name: format!("{} (prepare)", stage.name),
            provider: stage.provider.clone(),
            milliseconds: began.elapsed().as_secs_f64() * 1000.0,
        });
        Ok(())
    }

    fn prepare_impl(
        &mut self,
        frames: &FrameSet,
        boundary_index: usize,
        mode: PrepareMode,
    ) -> Result<Box<PreparedExecution>> {
        let plan = Arc::clone(&self.plan);
        if plan.stages().get(boundary_index).is_none_or(|stage| {
            !(stage.capability == capabilities::INFERENCE_PROVIDING
                && stage.inference_probe.is_some()
                || stage.capability == capabilities::COMPUTE_PROVIDING
                    && stage.compute_probe.is_some())
        }) {
            return Err(Error::new(
                domain::RUNTIME,
                ErrorCode::InvalidArgument,
                "Invalid preparation boundary",
            ));
        }
        let mut prepared = Box::new(PreparedExecution {
            plan: Some(Arc::clone(&plan)),
            frame: *frames.id(),
            ..PreparedExecution::default()
        });
        let before = self.transferred_bytes();
        let result = self.run_range(frames, &mut prepared, mode);
        // 每个前缀 provider 一份，归这一帧所有（包括取消）。
        let mut captured: Vec<&str> = Vec::new();
        for stage in plan.stages().iter().take(boundary_index) {
            if stage.capability != capabilities::COMPUTE_PROVIDING
                || captured.contains(&stage.provider.as_str())
            {
                continue;
            }
            captured.push(&stage.provider);
            let provider = self
                .registry
                .acquire_named::<dyn ComputeProviding>(&stage.provider)?;
            if let Some(state) = provider.take_frame_preparation() {
                prepared.compute_preparations.push(PreparedCompute {
                    provider: stage.provider.clone(),
                    state: Some(state),
                });
            }
        }
        // 失败时取走的状态随 `prepared` 一起释放。
        result?;
        prepared.transferred_bytes = self.transferred_bytes().saturating_sub(before);
        prepared.prefix_timings.clone_from(&self.timings);
        if let Some(last) = prepared.prefix_timings.last_mut() {
            if matches!(mode, PrepareMode::Full(_)) {
                last.name.push_str(" (prepare)");
            } else {
                last.name.push_str(" (prepare inputs)");
            }
        }
        Ok(prepared)
    }

    /// 从预备好的续体继续跑完整条链。
    ///
    /// # Errors
    ///
    /// 续体不属于这个计划或这一帧、或没有预备结果时返回
    /// [`ErrorCode::InvalidArgument`]；其余同 [`StageExecutor::run`]。
    pub fn resume(
        &mut self,
        frames: &FrameSet,
        mut prepared: Box<PreparedExecution>,
    ) -> Result<Vec<ImageSurface>> {
        let same_plan = prepared
            .plan
            .as_ref()
            .is_some_and(|plan| Arc::ptr_eq(plan, &self.plan));
        let boundary_matches = if prepared.boundary_bypassed {
            prepared.preparation.is_none()
                && prepared.prepared_outputs.is_none()
                && prepared.next <= self.plan.stages().len()
        } else {
            self.plan.stages().get(prepared.next).is_some_and(|stage| {
                (stage.capability == capabilities::INFERENCE_PROVIDING
                    && prepared.preparation.is_some()
                    && prepared.prepared_outputs.is_none())
                    || (stage.capability == capabilities::COMPUTE_PROVIDING
                        && prepared.prepared_outputs.is_some()
                        && prepared.preparation.is_none())
            })
        };
        if !same_plan
            || prepared.frame != *frames.id()
            || prepared.split_boundary_pending
            || !boundary_matches
        {
            return Err(Error::new(
                domain::RUNTIME,
                ErrorCode::InvalidArgument,
                "Invalid execution continuation",
            ));
        }
        self.dispatches = self
            .dispatches
            .saturating_add(prepared.dispatched.saturating_sub(prepared.bypassed));
        self.bypassed = self.bypassed.saturating_add(prepared.bypassed);
        self.prepared_transfer_bytes = self
            .prepared_transfer_bytes
            .saturating_add(prepared.transferred_bytes);
        self.run_range(frames, &mut prepared, PrepareMode::None)
    }

    /// 跑完整条链，返回最后一个 stage 的全部输出面。
    ///
    /// # Errors
    ///
    /// 没有服务、设备丢失、漏绑、没有探针、provider 拒绝或失败、搬运失败、派发次数
    /// 与计划不符时失败。
    pub fn run(&mut self, frames: &FrameSet) -> Result<Vec<ImageSurface>> {
        let mut execution = PreparedExecution {
            plan: Some(Arc::clone(&self.plan)),
            frame: *frames.id(),
            ..PreparedExecution::default()
        };
        self.run_range(frames, &mut execution, PrepareMode::None)
    }

    fn run_range(
        &mut self,
        frames: &FrameSet,
        execution: &mut PreparedExecution,
        prepare_mode: PrepareMode,
    ) -> Result<Vec<ImageSurface>> {
        if self.services.empty() {
            return Err(Error::new(
                domain::RUNTIME,
                ErrorCode::NotReady,
                "没有登记任何设备的资源服务，输出面无从分配",
            ));
        }
        // **任何**一台设备丢失都算丢失。
        if self.services.any_device_lost() {
            return Err(Error::new(
                domain::RUNTIME,
                ErrorCode::DeviceLost,
                "设备已丢失，不能执行计划",
            ));
        }
        let plan = Arc::clone(&self.plan);

        // 计划说要收窄就收窄，作用域是这一次 run。**只影响这条线程**。
        let _cpu_scope = HighCapacityCpuScope::new(plan.prefer_high_capacity_cores());

        // 每一次 run 从前缀的耗时开始。
        self.timings = core::mem::take(&mut execution.prefix_timings);
        let mut dispatched_this_run = execution.dispatched;
        let mut last_executed: Option<usize> = None;
        let pts = frames.first_presentation_time();
        for stage_index in execution.next..plan.stages().len() {
            let Some(stage) = plan.stages().get(stage_index) else {
                break;
            };
            let trace = StageTrace::new(&stage.name, pts);
            let began = Instant::now();
            let step = self.run_stage(
                stage,
                stage_index,
                frames,
                execution,
                prepare_mode,
                dispatched_this_run,
            );
            // 无论这一步成功还是失败，只要它开始了就记一笔——失败时的耗时恰恰是最要紧
            // 的那份，它说明中止发生在哪一步之后。
            self.timings.push(StageTiming {
                stage: stage.stage,
                name: stage.name.clone(),
                provider: stage.provider.clone(),
                milliseconds: began.elapsed().as_secs_f64() * 1000.0,
            });
            drop(trace);
            match step? {
                StageStep::Skipped => {}
                StageStep::Bypassed => {
                    self.bypassed = self.bypassed.saturating_add(1);
                    if prepare_mode.boundary().is_some() {
                        execution.bypassed = execution.bypassed.saturating_add(1);
                    }
                    dispatched_this_run += 1;
                }
                StageStep::Prepared => return Ok(Vec::new()),
                StageStep::Dispatched => {
                    self.dispatches = self.dispatches.saturating_add(1);
                    dispatched_this_run += 1;
                    last_executed = Some(stage_index);
                }
            }
        }

        if execution.produced.previous().is_empty() {
            return Err(Error::new(
                domain::RUNTIME,
                ErrorCode::NotReady,
                "计划没有产出任何输出面",
            ));
        }
        // **这一条必须成立，否则上面的循环漏了一步。**
        if dispatched_this_run != self.executable_stage_count() {
            return Err(Error::new(
                domain::RUNTIME,
                ErrorCode::InternalError,
                "派发次数与本执行器负责的 stage 数不一致",
            )
            .with("dispatched", dispatched_this_run)
            .with("executable", self.executable_stage_count()));
        }

        let mut outputs = execution.produced.previous().to_vec();

        // ---- 交给下一位之前，把面搬到**它的**域上 ----
        //
        // 计划里最后一条边常常是"最后一个计算 stage → 编码"，而编码那一步由会话驱动。
        // 搬运只能由这里做：会话既没有搬运器，也没有域→设备那张表。同域时原样返回。
        if let Some(consumer) = last_executed.and_then(|index| plan.stages().get(index + 1)) {
            for surface in &mut outputs {
                if !surface.valid() || surface.domain() == consumer.consuming_domain() {
                    continue;
                }
                let moved = self
                    .transfer()?
                    .image(
                        surface,
                        consumer.consuming_device(),
                        consumer.consuming_domain(),
                    )
                    .map_err(|error| error.with("stage", &consumer.name))?;
                *surface = moved;
            }
        }
        Ok(outputs)
    }

    fn run_stage(
        &mut self,
        stage: &PlannedStage,
        stage_index: usize,
        frames: &FrameSet,
        execution: &mut PreparedExecution,
        prepare_mode: PrepareMode,
        dispatched_this_run: usize,
    ) -> Result<StageStep> {
        let prepare_at = prepare_mode.boundary();
        let is_compute = stage.capability == capabilities::COMPUTE_PROVIDING;
        let is_image_op = stage.capability == capabilities::IMAGE_PROCESSING;
        let is_inference = stage.capability == capabilities::INFERENCE_PROVIDING;
        // **编解码 stage 由会话驱动，不由这里。** 解码器与编码器是每条流一个的有状态
        // 对象，它们的输入输出是字节流，在这条链里根本没有"绑定"可言。耗时仍然记一笔。
        if stage.capability == capabilities::VIDEO_DECODING
            || stage.capability == capabilities::VIDEO_ENCODING
        {
            return Ok(StageStep::Skipped);
        }
        if !is_compute && !is_image_op && !is_inference {
            return Err(Error::new(
                domain::RUNTIME,
                ErrorCode::Unsupported,
                "这一版执行器还不跑这种能力的 stage",
            )
            .with("stage", &stage.name)
            .with("capability", stage.capability));
        }
        let Some(binding) = self.bindings.get(&stage.stage.value()).cloned() else {
            return Err(
                Error::new(domain::RUNTIME, ErrorCode::NotReady, "这个 stage 没有绑定")
                    .with("stage", &stage.name),
            );
        };

        // 请求来自计划里的探针——编译期筛候选用的就是它。
        let has_probe = if is_compute {
            stage.compute_probe.is_some()
        } else if is_inference {
            stage.inference_probe.is_some()
        } else {
            stage.image_probe.is_some()
        };
        if !has_probe {
            return Err(Error::new(
                domain::RUNTIME,
                ErrorCode::NotReady,
                "这个 stage 没有探针，编译期没有验证过候选",
            )
            .with("stage", &stage.name));
        }

        if let Some(leases) = execution.prepared_outputs.take() {
            return Self::record_outputs(stage, execution, leases);
        }
        if execution.inputs.is_none()
            && binding.directive(frames, &execution.produced)? == StageDirective::Skip
        {
            if prepare_at.is_some() {
                binding.prepare_frame(frames, &execution.produced)?;
            }
            execution.produced.record_bypassed(stage.stage);
            if prepare_at == Some(stage_index) {
                execution.bypassed = execution.bypassed.saturating_add(1);
                execution.boundary_bypassed = true;
                execution.next = stage_index + 1;
                execution.dispatched = dispatched_this_run + 1;
                return Ok(StageStep::Prepared);
            }
            return Ok(StageStep::Bypassed);
        }
        let mut inputs = match execution.inputs.take() {
            Some(inputs) => inputs,
            None => binding.bind(frames, &execution.produced)?,
        };

        // ---- 把不在这一步域上的输入搬过来 ----
        //
        // 计划编译会算出"这条边要经主机"、把字节数计进预算，而执行器在这里真的搬。同域
        // 时原样返回，所以单域的计划不会付任何代价。**只搬有效且不同域的面**；**原生
        // 共享的那条边不搬**（判据取自计划）。
        let consuming_domain = stage.consuming_domain();
        let consuming_device = stage.consuming_device();
        for image in &mut inputs.images {
            if !image.valid() || image.domain() == consuming_domain {
                continue;
            }
            if self.natively_shared(image.domain(), consuming_domain) {
                continue;
            }
            let cached = execution.transferred_images.iter().find(|entry| {
                entry.device == consuming_device
                    && entry.destination.domain() == consuming_domain
                    && entry.source.lease().same_publication(image.lease())
                    && entry.source.descriptor() == image.descriptor()
            });
            if let Some(entry) = cached {
                *image = entry.destination.clone();
                continue;
            }
            let moved = self
                .transfer()?
                .image(image, consuming_device, consuming_domain)
                .map_err(|error| error.with("stage", &stage.name))?;
            execution.transferred_images.push(TransferredImage {
                source: image.clone(),
                destination: moved.clone(),
                device: consuming_device,
            });
            *image = moved;
        }
        for buffer in &mut inputs.buffers {
            if !buffer.valid() || buffer.domain() == consuming_domain {
                continue;
            }
            let moved = self
                .transfer()?
                .buffer(buffer, consuming_device, consuming_domain)
                .map_err(|error| error.with("stage", &stage.name))?;
            *buffer = moved;
        }

        if prepare_at == Some(stage_index) {
            if is_compute {
                let probe = stage.compute_probe.as_ref().ok_or_else(cannot_prepare)?;
                let provider = self
                    .registry
                    .acquire_named::<dyn ComputeProviding>(&stage.provider)?;
                if !provider.supports_preparation(probe) {
                    return Err(cannot_prepare());
                }
                let services = self.services.for_device(stage.device)?;
                binding.prepare_frame(frames, &execution.produced)?;
                execution.prepared_outputs = Some(provider.prepare_outputs(
                    probe,
                    &inputs.images,
                    &inputs.buffers,
                    &inputs.parameters,
                    services.allocator(),
                )?);
            } else if is_inference {
                let provider = self
                    .registry
                    .acquire_named::<dyn InferenceProviding>(&stage.provider)?;
                let Some(probe) = stage.inference_probe.as_ref() else {
                    return Err(cannot_prepare());
                };
                if !inputs.buffers.is_empty()
                    || !inputs.parameters.is_empty()
                    || !provider.supports_preparation(probe)
                {
                    return Err(cannot_prepare());
                }
                if matches!(prepare_mode, PrepareMode::PrefixOnly(_)) {
                    execution.preparation = if provider.supports_split_preparation(probe) {
                        Some(provider.prepare_inputs(probe, &inputs.images)?)
                    } else {
                        None
                    };
                    execution.split_boundary_pending = true;
                    execution.inputs = Some(inputs);
                } else {
                    let prepared = provider.prepare(probe, &inputs.images)?;
                    execution.preparation = Some(prepared);
                    execution.inputs = Some(inputs);
                }
            } else {
                return Err(cannot_prepare());
            }
            execution.next = stage_index;
            execution.dispatched = dispatched_this_run;
            return Ok(StageStep::Prepared);
        }

        // 输出从这个 stage 所在设备的预算里取，按**描述**分配，不按字节。只要
        // DEVICE_READ | DEVICE_WRITE：这一步要写它，下一步要读它；不要 HOST_MAPPABLE。
        let stage_services = Arc::clone(
            self.services
                .for_device(stage.device)
                .map_err(|error| error.with("stage", &stage.name))?,
        );
        let mut targets: Vec<WritableLease> = Vec::with_capacity(stage.output_count as usize);
        for _ in 0..stage.output_count {
            targets.push(
                stage_services
                    .allocator()
                    .allocate_image(&stage.output, Access::DEVICE_READ | Access::DEVICE_WRITE)?,
            );
        }

        let leases: Vec<ResourceLease> = if is_compute {
            // 按**名字**解析。计划选定的是哪一个实现，执行的就必须是哪一个。
            let provider = self
                .registry
                .acquire_named::<dyn ComputeProviding>(&stage.provider)?;
            let Some(request) = stage.compute_probe.as_ref() else {
                return Err(missing_probe(stage));
            };
            if !provider.supports(request) {
                // 编译期它说能做，执行时说不能——必须如实报出来，不能换一个顶上。
                return Err(refused(stage));
            }
            let preparation = execution
                .compute_preparations
                .iter_mut()
                .find(|saved| saved.provider == stage.provider)
                .and_then(|saved| saved.state.take());
            provider.submit_prepared(
                request,
                &inputs.images,
                &inputs.buffers,
                &inputs.parameters,
                &mut targets,
                preparation,
            )?
        } else if is_inference {
            // 推理：只收图像面。**没有缓冲、没有参数字节**。
            if !inputs.buffers.is_empty() || !inputs.parameters.is_empty() {
                return Err(Error::new(
                    domain::RUNTIME,
                    ErrorCode::InvalidArgument,
                    "推理 stage 不收缓冲或参数字节",
                )
                .with("stage", &stage.name));
            }
            let provider = self
                .registry
                .acquire_named::<dyn InferenceProviding>(&stage.provider)?;
            let Some(request) = stage.inference_probe.as_ref() else {
                return Err(missing_probe(stage));
            };
            if !provider.supports(request) {
                return Err(refused(stage));
            }
            provider.submit_prepared(
                request,
                &inputs.images,
                &mut targets,
                execution.preparation.take(),
            )?
        } else {
            // 固定功能 2D：一张进、一张出。输出张数是图的性质，编译期已经拒绝过。
            let [source] = inputs.images.as_slice() else {
                return Err(Error::new(
                    domain::RUNTIME,
                    ErrorCode::InvalidArgument,
                    "固定功能 2D 的 stage 只收一张输入",
                )
                .with("stage", &stage.name));
            };
            let provider = self
                .registry
                .acquire_named::<dyn ImageProcessing>(&stage.provider)?;
            let Some(request) = stage.image_probe.as_ref() else {
                return Err(missing_probe(stage));
            };
            if !provider.supports(request) {
                return Err(refused(stage));
            }
            let Some(target) = targets.into_iter().next() else {
                return Err(Error::new(
                    domain::RUNTIME,
                    ErrorCode::InternalError,
                    "固定功能 2D 的 stage 没有输出面",
                )
                .with("stage", &stage.name));
            };
            vec![provider.submit(request, source, target)?]
        };

        Self::record_outputs(stage, execution, leases)
    }

    fn record_outputs(
        stage: &PlannedStage,
        execution: &mut PreparedExecution,
        leases: Vec<ResourceLease>,
    ) -> Result<StageStep> {
        if leases.len() != stage.output_count as usize {
            return Err(Error::new(
                domain::RUNTIME,
                ErrorCode::IncompatibleSurface,
                "provider 返回的租约数与计划的输出张数不一致",
            )
            .with("stage", &stage.name));
        }
        let surfaces = leases
            .into_iter()
            .map(|lease| ImageSurface::new(stage.output, lease))
            .collect();
        execution.produced.record(stage.stage, surfaces);
        Ok(StageStep::Dispatched)
    }

    /// 实际派发了多少次，**累计**。
    #[must_use]
    pub fn dispatch_count(&self) -> usize {
        self.dispatches
    }

    /// 按需跳过了多少次可执行 stage，**累计**。
    #[must_use]
    pub fn bypassed_count(&self) -> usize {
        self.bypassed
    }

    /// 这条计划里**由本执行器负责**的 stage 数：compute、固定功能 2D、推理。一次成功的
    /// `run()` 必须正好派发这么多次。
    #[must_use]
    pub fn executable_stage_count(&self) -> usize {
        self.plan
            .stages()
            .iter()
            .filter(|stage| is_executable(stage.capability))
            .count()
    }

    /// 最近一次 `run()` 里每个 stage 的耗时，按执行顺序。失败的那一次也留着已经跑完的
    /// 那几步。
    #[must_use]
    pub fn timings(&self) -> &[StageTiming] {
        &self.timings
    }

    /// 这一趟跨域搬了多少字节。**累计**。
    #[must_use]
    pub fn transferred_bytes(&self) -> u64 {
        self.prepared_transfer_bytes.saturating_add(
            self.transfer
                .as_ref()
                .map_or(0, DomainTransfer::moved_bytes),
        )
    }
}

fn cannot_prepare() -> Error {
    Error::new(
        domain::RUNTIME,
        ErrorCode::Unsupported,
        "Provider cannot prepare this stage",
    )
}

fn missing_probe(stage: &PlannedStage) -> Error {
    Error::new(
        domain::RUNTIME,
        ErrorCode::NotReady,
        "这个 stage 没有探针，编译期没有验证过候选",
    )
    .with("stage", &stage.name)
}

fn refused(stage: &PlannedStage) -> Error {
    Error::new(
        domain::RUNTIME,
        ErrorCode::Unsupported,
        "计划选定的 provider 拒绝了这次请求",
    )
    .with("stage", &stage.name)
    .with("provider", &stage.provider)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use pano_contracts::{
        ChannelOrder, ComputeRequest, DeviceResourceServices, Executor, ExecutorWork,
        ImageDescriptor, NativeLayoutToken, Rect, ResourceAllocator, ResourceOwner, SampleType,
        domains, immediate_completion,
    };
    use pano_core::{Epoch, FrameId};
    use pano_platform::BackendDeviceId;

    struct DummyAllocator;
    impl ResourceAllocator for DummyAllocator {
        fn allocate(
            &self,
            size_in_bytes: u64,
            access: Access,
            layout: NativeLayoutToken,
        ) -> Result<WritableLease> {
            let desc = pano_contracts::ResourceDescriptor {
                allocation: pano_contracts::AllocationId::new(1),
                generation: 1,
                domain: domains::HOST,
                access,
                layout,
                size_in_bytes,
            };
            Ok(WritableLease::new(desc, Arc::new(DummyOwner)))
        }
        fn allocate_image(
            &self,
            descriptor: &ImageDescriptor,
            access: Access,
        ) -> Result<WritableLease> {
            self.allocate(
                u64::from(descriptor.width) * u64::from(descriptor.height) * 4,
                access,
                NativeLayoutToken::default(),
            )
        }
        fn reserved_bytes(&self) -> u64 {
            0
        }
        fn budget_bytes(&self) -> u64 {
            0
        }
    }
    struct DummyOwner;
    impl ResourceOwner for DummyOwner {
        fn on_lease_released(&self, _descriptor: &pano_contracts::ResourceDescriptor) {}
        fn alive(&self) -> bool {
            true
        }
    }

    struct DummyExecutor;
    impl Executor for DummyExecutor {
        fn try_submit(&self, work: ExecutorWork) -> Result<pano_contracts::Completion> {
            let _ = work();
            Ok(immediate_completion())
        }
        fn cancel(&self) {}
        fn cancelled(&self) -> bool {
            false
        }
        fn drain(&self) -> Status {
            Ok(())
        }
        fn in_flight(&self) -> usize {
            0
        }
        fn capacity(&self) -> usize {
            1
        }
    }

    struct DummyServices {
        allocator: DummyAllocator,
        executor: DummyExecutor,
    }
    impl DeviceResourceServices for DummyServices {
        fn allocator(&self) -> &dyn ResourceAllocator {
            &self.allocator
        }
        fn executor(&self) -> &dyn Executor {
            &self.executor
        }
        fn device_lost(&self) -> bool {
            false
        }
    }

    struct CountingCompute {
        hits: Arc<AtomicUsize>,
    }
    impl ComputeProviding for CountingCompute {
        fn supports(&self, _request: &ComputeRequest) -> bool {
            true
        }
        fn submit(
            &self,
            _request: &ComputeRequest,
            _images: &[ImageSurface],
            _buffers: &[pano_contracts::BufferSurface],
            _parameters: &[u8],
            outputs: &mut [WritableLease],
        ) -> Result<Vec<ResourceLease>> {
            self.hits.fetch_add(1, Ordering::Relaxed);
            let mut out = Vec::with_capacity(outputs.len());
            for lease in outputs.iter_mut() {
                out.push(core::mem::take(lease).publish(immediate_completion())?);
            }
            Ok(out)
        }
    }

    struct ConditionalSkipBinding {
        skip_even: bool,
    }
    impl StageBinding for ConditionalSkipBinding {
        fn directive(&self, frames: &FrameSet, _produced: &StageOutputs) -> Result<StageDirective> {
            if self.skip_even && frames.id().sequence.is_multiple_of(2) {
                Ok(StageDirective::Skip)
            } else {
                Ok(StageDirective::Full)
            }
        }
        fn bind(&self, _frames: &FrameSet, _produced: &StageOutputs) -> Result<StageInputs> {
            Ok(StageInputs::default())
        }
    }

    #[test]
    fn stage_executor_bypasses_skipped_stages_without_dispatching() {
        let desc = ImageDescriptor {
            width: 16,
            height: 16,
            sample: SampleType::Unorm8,
            channels: ChannelOrder::Rgba,
            bits_per_sample: 8,
            valid_region: Rect {
                x: 0,
                y: 0,
                width: 16,
                height: 16,
            },
            ..ImageDescriptor::default()
        };
        let probe = ComputeRequest {
            kernel: "test.noop".to_owned(),
            output: desc,
            output_count: 1,
            ..ComputeRequest::default()
        };
        let device = BackendDeviceId::new(1);
        let plan = Arc::new(ExecutionPlan::new(
            vec![
                PlannedStage {
                    stage: StageId::new(1),
                    name: "upstream-seam".to_owned(),
                    capability: capabilities::COMPUTE_PROVIDING,
                    device,
                    provider: "test.compute".to_owned(),
                    domain: domains::HOST,
                    output: desc,
                    output_count: 1,
                    compute_probe: Some(probe.clone()),
                    ..PlannedStage::default()
                },
                PlannedStage {
                    stage: StageId::new(2),
                    name: "direct-reframe".to_owned(),
                    capability: capabilities::COMPUTE_PROVIDING,
                    device,
                    provider: "test.compute".to_owned(),
                    domain: domains::HOST,
                    output: desc,
                    output_count: 1,
                    compute_probe: Some(probe),
                    ..PlannedStage::default()
                },
            ],
            Vec::new(),
            0,
            false,
        ));
        let hits = Arc::new(AtomicUsize::new(0));
        let mut registry = ProviderRegistry::new();
        let hits_clone = Arc::clone(&hits);
        assert!(
            registry
                .add_per_session("test.compute", device, move || {
                    Some(Arc::new(CountingCompute {
                        hits: Arc::clone(&hits_clone),
                    }) as Arc<dyn ComputeProviding>)
                })
                .is_ok()
        );
        let mut services = DeviceServicesSet::new();
        assert!(
            services
                .add(
                    device,
                    Arc::new(DummyServices {
                        allocator: DummyAllocator,
                        executor: DummyExecutor,
                    }),
                    None,
                )
                .is_ok()
        );
        let mut executor = StageExecutor::new(plan, Arc::new(registry), services);
        assert!(
            executor
                .bind_stage(
                    StageId::new(1),
                    Arc::new(ConditionalSkipBinding { skip_even: true }),
                )
                .is_ok()
        );
        assert!(
            executor
                .bind_stage(
                    StageId::new(2),
                    Arc::new(ConditionalSkipBinding { skip_even: false }),
                )
                .is_ok()
        );

        // 帧 0（偶数）：stage 1 被跳过，仅 stage 2 派发。
        let f0 = FrameSet::new(
            FrameId {
                clip: pano_core::ClipId::new(1),
                epoch: Epoch::new(1),
                sequence: 0,
            },
            Vec::new(),
        );
        let out0 = executor.run(&f0);
        assert!(out0.is_ok(), "f0 执行失败: {out0:?}");
        assert_eq!(executor.dispatch_count(), 1);
        assert_eq!(executor.bypassed_count(), 1);
        assert_eq!(hits.load(Ordering::Relaxed), 1);

        // 帧 1（奇数）：两个 stage 都完整派发。
        let f1 = FrameSet::new(
            FrameId {
                clip: pano_core::ClipId::new(1),
                epoch: Epoch::new(1),
                sequence: 1,
            },
            Vec::new(),
        );
        let out1 = executor.run(&f1);
        assert!(out1.is_ok(), "f1 执行失败: {out1:?}");
        assert_eq!(executor.dispatch_count(), 3);
        assert_eq!(executor.bypassed_count(), 1);
        assert_eq!(hits.load(Ordering::Relaxed), 3);

        // 预取模式：准备边界本身在偶数帧返回 Skip，prepare_until + resume 必须正确传递 bypassed 计数。
        let f2 = FrameSet::new(
            FrameId {
                clip: pano_core::ClipId::new(1),
                epoch: Epoch::new(1),
                sequence: 2,
            },
            Vec::new(),
        );
        let mut worker = executor.with_registry(Arc::clone(&executor.registry));
        let prepared = worker.prepare_until(&f2, 0);
        assert!(prepared.is_ok(), "prepare_until 跳过边界失败: {prepared:?}");
        if let Ok(prepared) = prepared {
            assert!(prepared.boundary_bypassed);
            assert_eq!(prepared.bypassed, 1);
            let out2 = executor.resume(&f2, prepared);
            assert!(out2.is_ok(), "resume 跳过边界失败: {out2:?}");
            assert_eq!(executor.dispatch_count(), 4);
            assert_eq!(executor.bypassed_count(), 2);
            assert_eq!(hits.load(Ordering::Relaxed), 4);
        }
    }
}
