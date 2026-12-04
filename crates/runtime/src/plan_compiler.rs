// SPDX-License-Identifier: LicenseRef-Proprietary

//! 把意图编译成合法计划，或者给出一份能解释的失败。
//!
//! v1 只编译内置配方能产生的有限图：一条线性的 stage 链。这不是通用图优化框架，也不
//! 打算成为——计划范围有限，才更容易验证和解释。
//!
//! 自动选择只发生在这里。运行中不会因为驱动失败就把 Metal 换成 CPU，也不会把 Main10
//! 降成 8-bit：那会让"成片是怎么来的"变得不可知。

use pano_contracts::{
    Access, CapabilityId, ComputeRequest, ExcludedCandidate, ImageDescriptor,
    ImageOperationRequest, InferenceRequest, InteropRequest, MissingCapability,
    MissingCapabilityReport, NativeLayoutToken, ResourceDomainId, ResourceInterop, capabilities,
    domains, image_byte_size,
};
use pano_core::{Error, ErrorCode, Result, StageId, domain};
use pano_platform::{BackendDeviceId, CapabilityCandidate, CapabilityGraph, DeviceCatalog};

use crate::execution_plan::{ExecutionPlan, PlannedStage, PlannedTransfer};

/// 一个逻辑 stage 的要求。配方声明它需要什么能力、产出什么图像，不声明用哪个 provider。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StageRequirement {
    /// stage。
    pub stage: StageId,
    /// 名字。
    pub name: String,
    /// 能力。
    pub capability: CapabilityId,
    /// 输出描述。
    pub output: ImageDescriptor,
    /// 该 stage 产出几张同描述的输出面。参与预算与指纹，**不参与**下一级的连接描述。
    pub output_count: u32,
    /// 该 stage 是否必须由加速实现承担。用于严格硬件模式。
    pub requires_acceleration: bool,
    /// 这一步的输出**落在哪个域**，当它不等于承担它的那台设备的首个域时。解码器的输出
    /// 域是 `VideoDecoderRequest` 的一个参数，不是设备的性质。为空时按设备的首个域算。
    pub output_domain: Option<ResourceDomainId>,
    /// 跨设备 kernel 可以消费另一台设备上的图像。输出仍用选中 provider 的设备分配器。
    pub input_device: Option<BackendDeviceId>,
    /// 多域输入设备实际交接图像的域。省略时使用该设备的首个域。
    pub input_domain: Option<ResourceDomainId>,
    /// 这一步**必须在哪些 stage 之后**。线性链上这是一条可以被检查的前置条件：有些
    /// 顺序约束不体现在数据流上。声明它的是配方，编译器只核对。
    pub depends_on: Vec<StageId>,
    /// 编译期问候选"这一步你到底能不能做"的 kernel 探针。其 `output` / `output_count`
    /// 由编译器按 stage 填。
    pub compute_probe: Option<ComputeRequest>,
    /// 推理探针。
    pub inference_probe: Option<InferenceRequest>,
    /// 固定功能 2D 的探针。它的 `destination` 由编译器按 stage 填；`source` 是配方的事。
    pub image_probe: Option<ImageOperationRequest>,
}

impl Default for StageRequirement {
    fn default() -> Self {
        Self {
            stage: StageId::default(),
            name: String::new(),
            capability: CapabilityId::default(),
            output: ImageDescriptor::default(),
            output_count: 1,
            requires_acceleration: false,
            output_domain: None,
            input_device: None,
            input_domain: None,
            depends_on: Vec::new(),
            compute_probe: None,
            inference_probe: None,
            image_probe: None,
        }
    }
}

/// 配方产生的类型化 stage 图。v1 是线性链。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StageGraph {
    /// 全部 stage，按执行顺序。
    pub stages: Vec<StageRequirement>,
}

/// 执行策略。偏好可以在合法候选中优化；硬约束不满足必须失败。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExecutionPolicy {
    /// 允许在没有加速实现时使用软件替代。
    pub allow_software_fallback: bool,
    /// 设备偏好。有多个合法候选时优先它；它不能让非法候选变合法。
    pub preferred_device: Option<BackendDeviceId>,
    /// 明确禁用的 provider（按名字）。与偏好是两回事：禁用是硬过滤，并在诊断里写明。
    pub disabled_providers: Vec<String>,
    /// 内存上限。0 表示不限制。
    pub memory_budget_bytes: u64,
    /// 把**执行线程**限制在容量最大的那一组 CPU 上。它是一个偏好，不影响吞吐 worker 池。
    pub prefer_high_capacity_cores: bool,
}

impl Default for ExecutionPolicy {
    fn default() -> Self {
        Self {
            allow_software_fallback: true,
            preferred_device: None,
            disabled_providers: Vec::new(),
            memory_budget_bytes: 0,
            prefer_high_capacity_cores: false,
        }
    }
}

/// 编译失败的完整原因。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PlanFailure {
    /// 缺失能力的诊断。
    pub report: MissingCapabilityReport,
    /// 预算不足时给出的最小需求，便于调用方据此调整而不是盲试。
    pub minimum_bytes: Option<u64>,
    /// 一句话摘要。
    pub summary: String,
}

/// 计划编译器。
pub struct PlanCompiler<'a> {
    catalog: &'a DeviceCatalog,
    graph: CapabilityGraph<'a>,
    interop: &'a dyn ResourceInterop,
    failure: PlanFailure,
}

impl core::fmt::Debug for PlanCompiler<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("PlanCompiler")
            .field("failure", &self.failure)
            .finish_non_exhaustive()
    }
}

impl<'a> PlanCompiler<'a> {
    /// 以目录、能力图与协商方构造。
    #[must_use]
    pub fn new(
        catalog: &'a DeviceCatalog,
        graph: CapabilityGraph<'a>,
        interop: &'a dyn ResourceInterop,
    ) -> Self {
        Self {
            catalog,
            graph,
            interop,
            failure: PlanFailure::default(),
        }
    }

    /// 上一次失败的完整诊断。仅在 `compile` 返回错误后有意义。
    #[must_use]
    pub fn last_failure(&self) -> &PlanFailure {
        &self.failure
    }

    /// 只提供 host 域的设备算软件实现。这不是按名字猜的：它就是这个设备声明的资源域。
    fn is_accelerated(&self, candidate: &CapabilityCandidate) -> bool {
        let Ok(device) = self.catalog.device(candidate.device) else {
            return false;
        };
        !(device.domains.len() == 1 && device.domains.first() == Some(&domains::HOST))
    }

    fn fail(&mut self, summary: impl Into<String>, code: ErrorCode) -> Error {
        self.failure.summary = summary.into();
        Error::new(domain::RUNTIME, code, self.failure.summary.clone())
    }

    /// 六步：解析事实与意图 → 筛选合法实现 → 求解边界连接 → 优化物理图 → 计算并预留
    /// 预算 → 准备并冻结。
    ///
    /// # Errors
    ///
    /// 图非法、缺少能力、没有合法连接或超预算时失败，诊断留在
    /// [`PlanCompiler::last_failure`]。
    pub fn compile(
        &mut self,
        graph: &StageGraph,
        policy: &ExecutionPolicy,
    ) -> Result<ExecutionPlan> {
        self.failure = PlanFailure::default();
        if graph.stages.is_empty() {
            return Err(self.fail("stage 图为空", ErrorCode::InvalidArgument));
        }

        // 第一步：解析事实与意图。逐个 stage 校验它声明的输出是否自洽。
        for stage in &graph.stages {
            if stage.output_count == 0 {
                return Err(self.fail("stage 至少要产出一张输出面", ErrorCode::InvalidArgument));
            }
            // 固定功能 2D 是一张进一张出。声明多张输出的图是**非法的图**，与谁来执行
            // 无关——所以在这里拒绝。
            if stage.capability == capabilities::IMAGE_PROCESSING && stage.output_count != 1 {
                return Err(self
                    .fail(
                        "固定功能 2D 的 stage 只能有一张输出",
                        ErrorCode::InvalidArgument,
                    )
                    .at_stage(stage.stage));
            }
            if !stage.output.valid() {
                return Err(self
                    .fail("stage 声明了非法的输出图像", ErrorCode::InvalidFormat)
                    .at_stage(stage.stage));
            }
        }

        // 前置条件：`depends_on` 里的每一个 stage 都必须**更早**出现。
        let mut seen: Vec<StageId> = Vec::with_capacity(graph.stages.len());
        for stage in &graph.stages {
            for required in &stage.depends_on {
                // "依赖自己"不需要单独一条检查：本 stage 还没进 `seen`。
                if !seen.contains(required) {
                    return Err(self
                        .fail("stage 的前置 stage 不在它之前", ErrorCode::InvalidArgument)
                        .at_stage(stage.stage)
                        .with("requires", required.value()));
                }
            }
            seen.push(stage.stage);
        }

        // 第二步：筛选合法实现。
        let mut planned: Vec<PlannedStage> = Vec::with_capacity(graph.stages.len());
        for stage in &graph.stages {
            let selected = self.select(stage, policy)?;
            if selected.domain == domains::HOST || selected.consuming_domain() == domains::HOST {
                return Err(self
                    .fail(
                        "拼接阶段要求主机图像，无法零拷贝执行",
                        ErrorCode::IncompatibleSurface,
                    )
                    .at_stage(selected.stage)
                    .with("stage", &selected.name)
                    .with("provider", &selected.provider));
            }
            planned.push(selected);
        }

        // 第三步：求解边界连接。相邻 stage 的资源域不同时逐边协商，并把结果作为显式节点
        // 记录下来。
        let mut transfers = Vec::new();
        for pair in planned.windows(2) {
            let [from, to] = pair else {
                continue;
            };
            let request = InteropRequest {
                source: from.domain,
                target: to.consuming_domain(),
                image: from.output,
                layout: NativeLayoutToken::default(),
                intended_use: Access::DEVICE_READ,
            };
            let edge = self.interop.negotiate(&request)?;
            if !edge.usable() {
                self.failure.report.excluded.push(ExcludedCandidate {
                    provider: to.provider.clone(),
                    reason: if edge.reason.is_empty() {
                        "无法从上一 stage 的资源域导入".to_owned()
                    } else {
                        edge.reason.clone()
                    },
                });
                return Err(self
                    .fail("相邻阶段无法零拷贝共享资源", ErrorCode::IncompatibleSurface)
                    .at_stage(to.stage)
                    .with("sourceDomain", from.domain.name())
                    .with("targetDomain", to.consuming_domain().name())
                    .with("interop", edge.kind.name())
                    .with("reason", &edge.reason));
            }
            // **一条边上搬的是上一步的全部输出，不是一张。** 少算比多算危险。
            let outputs = u64::from(from.output_count.max(1));
            transfers.push(PlannedTransfer {
                from: from.stage,
                to: to.stage,
                kind: edge.kind,
                bytes: edge.estimated_bytes.saturating_mul(outputs),
            });
        }

        // 第四步：优化物理图。v1 不做重排或融合，只保证顺序稳定。
        // 第五步：计算并预留预算。按活跃区间累计输出面加上在途传输面。
        let reserved = planned
            .iter()
            .map(|stage| stage.output_bytes)
            .chain(transfers.iter().map(|transfer| transfer.bytes))
            .fold(0u64, u64::saturating_add);

        if policy.memory_budget_bytes != 0 && reserved > policy.memory_budget_bytes {
            self.failure.minimum_bytes = Some(reserved);
            let summary = format!(
                "预算不足：需要 {reserved} 字节，上限为 {}",
                policy.memory_budget_bytes
            );
            return Err(self
                .fail(summary, ErrorCode::InsufficientMemory)
                .with("requiredBytes", reserved)
                .with("budgetBytes", policy.memory_budget_bytes));
        }

        // 第六步：冻结。指纹覆盖 stage、provider、设备、资源域、格式与连接。
        Ok(ExecutionPlan::new(
            planned,
            transfers,
            reserved,
            policy.prefer_high_capacity_cores,
        ))
    }

    /// 第二步的一个 stage：按能力、设备与加速要求做硬过滤，不按全局 backend 枚举选择
    /// 整条流水线。
    fn select(
        &mut self,
        stage: &StageRequirement,
        policy: &ExecutionPolicy,
    ) -> Result<PlannedStage> {
        let mut candidates = self.graph.candidates(stage.capability);
        if candidates.is_empty() {
            self.failure.report.missing.push(MissingCapability {
                stage: stage.stage,
                capability: stage.capability,
                requirement: stage.name.clone(),
            });
            return Err(self
                .fail(
                    "没有 provider 提供所需能力",
                    ErrorCode::UnsupportedCombination,
                )
                .at_stage(stage.stage)
                .with("capability", stage.capability));
        }

        // 同分候选按稳定 ID 排序，保证同一输入得到同一计划。
        candidates.sort_by(|a, b| {
            let prefer_a = policy.preferred_device == Some(a.device);
            let prefer_b = policy.preferred_device == Some(b.device);
            prefer_b
                .cmp(&prefer_a)
                .then_with(|| self.is_accelerated(b).cmp(&self.is_accelerated(a)))
                .then_with(|| a.provider.cmp(&b.provider))
        });

        // 分开记几种排除原因。全军覆没时的诊断要说对是哪一种。
        let mut disabled_count = 0usize;
        let mut unaccelerated_count = 0usize;
        let mut refused_count = 0usize;

        // 探针里的输出形状由 stage 说了算，配方不写第二遍。
        let compute_probe = stage.compute_probe.clone().map(|mut probe| {
            probe.output = stage.output;
            probe.output_count = stage.output_count;
            probe
        });
        let inference_probe = stage.inference_probe.clone().map(|mut probe| {
            probe.output = stage.output;
            probe.output_count = stage.output_count;
            probe
        });
        let image_probe = stage.image_probe.map(|mut probe| {
            probe.destination = stage.output;
            probe
        });

        let mut chosen: Option<CapabilityCandidate> = None;
        for candidate in candidates {
            if policy.disabled_providers.contains(&candidate.provider) {
                disabled_count += 1;
                self.failure.report.excluded.push(ExcludedCandidate {
                    provider: candidate.provider.clone(),
                    reason: "调用方显式禁用了该 provider".to_owned(),
                });
                continue;
            }
            // 问候选本人。**在加速判据之前**：一个连 kernel 都不认的实现，无论它是不是
            // 加速的都不该被选中。
            let accepted = if let Some(probe) = &compute_probe {
                Some(self.graph.accepts_compute(&candidate, probe)?)
            } else if let Some(probe) = &inference_probe {
                Some(self.graph.accepts_inference(&candidate, probe)?)
            } else if let Some(probe) = &image_probe {
                Some(self.graph.accepts_image_operation(&candidate, probe)?)
            } else {
                None
            };
            if accepted == Some(false) {
                refused_count += 1;
                self.failure.report.excluded.push(ExcludedCandidate {
                    provider: candidate.provider.clone(),
                    reason: "该 provider 不承担这一步的请求（kernel 或形状不符）".to_owned(),
                });
                continue;
            }
            // 严格硬件模式：不满足加速要求的候选被排除，而不是悄悄降级。
            if (stage.requires_acceleration || !policy.allow_software_fallback)
                && !self.is_accelerated(&candidate)
            {
                unaccelerated_count += 1;
                self.failure.report.excluded.push(ExcludedCandidate {
                    provider: candidate.provider.clone(),
                    reason: "该 stage 要求加速实现，但此候选只提供 host 域实现".to_owned(),
                });
                continue;
            }
            chosen = Some(candidate);
            break;
        }
        let Some(chosen) = chosen else {
            let only_disabled =
                disabled_count != 0 && unaccelerated_count == 0 && refused_count == 0;
            let only_refused =
                refused_count != 0 && unaccelerated_count == 0 && disabled_count == 0;
            let suffix = if only_disabled {
                "（候选全部被显式禁用）"
            } else if only_refused {
                "（候选都不承担这一步的请求）"
            } else {
                "（要求加速实现）"
            };
            self.failure.report.missing.push(MissingCapability {
                stage: stage.stage,
                capability: stage.capability,
                requirement: format!("{}{suffix}", stage.name),
            });
            let summary = if only_disabled {
                "所有候选都被调用方显式禁用"
            } else if only_refused {
                "所有候选都不承担这一步的请求（注册了能力不等于认识这个 kernel）"
            } else if disabled_count != 0 {
                "剩余候选都不满足加速要求（另有候选被显式禁用）"
            } else {
                "所有候选都不满足加速要求"
            };
            return Err(self
                .fail(summary, ErrorCode::UnsupportedCombination)
                .at_stage(stage.stage));
        };

        let Ok(device) = self.catalog.device(chosen.device) else {
            return Err(self
                .fail("provider 绑定到未知设备", ErrorCode::InternalError)
                .at_stage(stage.stage));
        };
        // 输出域优先用 stage 自己声明的那一个：解码器的输出域是请求参数，不是设备的
        // 性质。**不拿设备的域列表去核对**：真正的核对在会话那一侧，第一帧的面在哪个
        // 域上，与这里声明的比一次。
        let mut output_domain = device.domains.first().copied().unwrap_or(domains::HOST);
        if let Some(declared) = stage.output_domain {
            if !declared.valid() {
                return Err(self
                    .fail("stage 声明了一个非法的输出域", ErrorCode::InvalidArgument)
                    .at_stage(stage.stage));
            }
            output_domain = declared;
        }
        let input_domain = if let Some(input_device) = stage.input_device {
            let input = self.catalog.device(input_device)?;
            let domain = stage
                .input_domain
                .or_else(|| input.domains.first().copied())
                .filter(|domain| input.domains.contains(domain))
                .ok_or_else(|| {
                    Error::new(
                        domain::RUNTIME,
                        ErrorCode::InvalidArgument,
                        "输入设备不提供请求的资源域",
                    )
                    .at_stage(stage.stage)
                })?;
            Some(domain)
        } else if stage.input_domain.is_some() {
            return Err(Error::new(
                domain::RUNTIME,
                ErrorCode::InvalidArgument,
                "指定输入域时需要输入设备",
            )
            .at_stage(stage.stage));
        } else {
            None
        };
        let accelerated = self.is_accelerated(&chosen);
        Ok(PlannedStage {
            stage: stage.stage,
            name: stage.name.clone(),
            capability: stage.capability,
            provider: chosen.provider,
            device: chosen.device,
            domain: output_domain,
            output: stage.output,
            output_count: stage.output_count,
            accelerated,
            output_bytes: image_byte_size(&stage.output)
                .saturating_mul(u64::from(stage.output_count)),
            compute_probe,
            inference_probe,
            image_probe,
            input_device: stage.input_device,
            input_domain,
        })
    }
}
