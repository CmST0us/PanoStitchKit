#include "pano/runtime/plan_compiler.hpp"

#include <algorithm>
#include <sstream>

namespace pano {
namespace {

// 预算用的字节数。算法只有一处：`pano::imageByteSize`（Contracts）——四处都要它，
// 见那里的抬头。
std::uint64_t surfaceBytes(const ImageDescriptor& image) noexcept {
    return imageByteSize(image);
}

}  // namespace

PlanCompiler::PlanCompiler(const DeviceCatalog& catalog,
                           const CapabilityGraph& graph,
                           ResourceInterop& interop)
    : catalog_(&catalog), graph_(&graph), interop_(&interop) {}

bool PlanCompiler::isAccelerated(const CapabilityCandidate& candidate) const {
    auto device = catalog_->device(candidate.device);
    if (!device) return false;
    // 只提供 host 域的设备算软件实现。这不是按名字猜的：它就是这个设备
    // 声明的资源域。
    const std::vector<ResourceDomainID>& domains = device.value().domains;
    return !(domains.size() == 1 && domains.front() == domains::host);
}

Result<ExecutionPlan> PlanCompiler::compile(const StageGraph& graph,
                                            const ExecutionPolicy& policy) {
    failure_ = PlanFailure{};
    if (graph.stages.empty()) {
        failure_.summary = "stage 图为空";
        return makeError(domain::runtime, ErrorCode::invalidArgument,
                         failure_.summary);
    }

    // 第一步：解析事实与意图。逐个 stage 校验它声明的输出是否自洽。
    for (const StageRequirement& stage : graph.stages) {
        if (stage.outputCount == 0) {
            failure_.summary = "stage 至少要产出一张输出面";
            return makeError(domain::runtime, ErrorCode::invalidArgument,
                             failure_.summary);
        }
        // 固定功能 2D 是一张进一张出（见 media.hpp 里 ImageProcessing 的
        // 抬头）。声明多张输出的图是**非法的图**，与谁来执行无关——所以在
        // 这里拒绝，而不是等到第 N 帧由执行器发现 provider 少还了租约。
        // 那时的诊断会指向 provider，而错的是图。
        if (stage.capability == capabilities::imageProcessing &&
            stage.outputCount != 1) {
            failure_.summary = "固定功能 2D 的 stage 只能有一张输出";
            return makeError(domain::runtime, ErrorCode::invalidArgument,
                             failure_.summary)
                .at(stage.stage);
        }
        if (!stage.output.valid()) {
            failure_.summary = "stage 声明了非法的输出图像";
            return makeError(domain::runtime, ErrorCode::invalidFormat,
                             failure_.summary)
                .at(stage.stage);
        }
    }

    // 前置条件：`dependsOn` 里的每一个 stage 都必须**更早**出现。
    //
    // 这一条在这里而不在执行期：图搭反了要到第一帧才失败的话，诊断说的是那个
    // provider 内部的话（"没有待定帧"），指向一个看起来与顺序无关的原因。
    {
        std::vector<std::uint64_t> seen;
        seen.reserve(graph.stages.size());
        for (const StageRequirement& stage : graph.stages) {
            for (const StageID& required : stage.dependsOn) {
                // "依赖自己"不需要单独一条检查：本 stage 还没进 `seen`，所以
                // 它走的就是下面这一条。**变异实测**：单独加那条检查之后，把它
                // 删掉一条断言都不红——那不是多一层保险，是一段死代码。
                if (std::find(seen.begin(), seen.end(), required.value()) ==
                    seen.end()) {
                    failure_.summary = "stage 的前置 stage 不在它之前";
                    return makeError(domain::runtime, ErrorCode::invalidArgument,
                                     failure_.summary)
                        .at(stage.stage)
                        .with("requires", std::to_string(required.value()));
                }
            }
            seen.push_back(stage.stage.value());
        }
    }

    // 第二步：筛选合法实现。按能力、设备与加速要求做硬过滤，不按全局
    // backend 枚举选择整条流水线。
    std::vector<PlannedStage> planned;
    planned.reserve(graph.stages.size());
    for (const StageRequirement& stage : graph.stages) {
        std::vector<CapabilityCandidate> candidates =
            graph_->candidates(stage.capability);
        if (candidates.empty()) {
            failure_.report.missing.push_back(MissingCapability{
                stage.stage, stage.capability, stage.name});
            failure_.summary = "没有 provider 提供所需能力";
            return makeError(domain::runtime, ErrorCode::unsupportedCombination,
                             failure_.summary)
                .at(stage.stage)
                .with("capability", stage.capability.describe());
        }

        // 同分候选按稳定 ID 排序，保证同一输入得到同一计划。
        std::stable_sort(candidates.begin(), candidates.end(),
                         [this, &policy](const CapabilityCandidate& a,
                                         const CapabilityCandidate& b) {
                             const bool preferA = policy.preferredDevice &&
                                 a.device == *policy.preferredDevice;
                             const bool preferB = policy.preferredDevice &&
                                 b.device == *policy.preferredDevice;
                             if (preferA != preferB) return preferA;
                             const bool acceleratedA = isAccelerated(a);
                             const bool acceleratedB = isAccelerated(b);
                             if (acceleratedA != acceleratedB) {
                                 return acceleratedA;
                             }
                             return a.provider < b.provider;
                         });

        const CapabilityCandidate* chosen = nullptr;
        // 分开记两种排除原因。全军覆没时的诊断要说对是哪一种——"都不满足加速
        // 要求"和"都被你自己禁掉了"对调用方是完全不同的下一步。
        std::size_t disabledCount = 0;
        std::size_t unacceleratedCount = 0;
        std::size_t refusedCount = 0;

        // 探针里的输出形状由 stage 说了算，配方不写第二遍——写两遍就有两份
        // 可以分叉的事实。
        std::optional<ComputeRequest> computeProbe = stage.computeProbe;
        if (computeProbe) {
            computeProbe->output = stage.output;
            computeProbe->outputCount = stage.outputCount;
        }
        std::optional<InferenceRequest> inferenceProbe = stage.inferenceProbe;
        if (inferenceProbe) {
            inferenceProbe->output = stage.output;
            inferenceProbe->outputCount = stage.outputCount;
        }
        std::optional<ImageOperationRequest> imageProbe = stage.imageProbe;
        if (imageProbe) imageProbe->destination = stage.output;

        for (const CapabilityCandidate& candidate : candidates) {
            if (std::find(policy.disabledProviders.begin(),
                          policy.disabledProviders.end(),
                          candidate.provider) !=
                policy.disabledProviders.end()) {
                ++disabledCount;
                failure_.report.excluded.push_back(ExcludedCandidate{
                    candidate.provider, "调用方显式禁用了该 provider"});
                continue;
            }
            // 问候选本人。**在加速判据之前**：一个连 kernel 都不认的实现，
            // 无论它是不是加速的都不该被选中，而且诊断该说"它不认识这一步"，
            // 不是"它不满足加速要求"。
            if (computeProbe || inferenceProbe || imageProbe) {
                auto accepted = computeProbe
                    ? graph_->accepts(candidate, *computeProbe)
                    : inferenceProbe
                        ? graph_->accepts(candidate, *inferenceProbe)
                        : graph_->accepts(candidate, *imageProbe);
                if (!accepted) return std::move(accepted).error();
                if (!accepted.value()) {
                    ++refusedCount;
                    failure_.report.excluded.push_back(ExcludedCandidate{
                        candidate.provider,
                        "该 provider 不承担这一步的请求（kernel 或形状不符）"});
                    continue;
                }
            }
            const bool accelerated = isAccelerated(candidate);
            // 严格硬件模式：不满足加速要求的候选被排除，而不是悄悄降级。
            if ((stage.requiresAcceleration ||
                 !policy.allowSoftwareFallback) && !accelerated) {
                ++unacceleratedCount;
                failure_.report.excluded.push_back(ExcludedCandidate{
                    candidate.provider,
                    "该 stage 要求加速实现，但此候选只提供 host 域实现"});
                continue;
            }
            chosen = &candidate;
            break;
        }
        if (chosen == nullptr) {
            const bool onlyDisabled = disabledCount != 0U &&
                unacceleratedCount == 0U && refusedCount == 0U;
            const bool onlyRefused = refusedCount != 0U &&
                unacceleratedCount == 0U && disabledCount == 0U;
            failure_.report.missing.push_back(MissingCapability{
                stage.stage, stage.capability,
                stage.name + (onlyDisabled  ? "（候选全部被显式禁用）"
                              : onlyRefused ? "（候选都不承担这一步的请求）"
                                            : "（要求加速实现）")});
            failure_.summary = onlyDisabled
                ? "所有候选都被调用方显式禁用"
                : onlyRefused
                    ? "所有候选都不承担这一步的请求（注册了能力不等于认识这个 kernel）"
                    : (disabledCount != 0U
                           ? "剩余候选都不满足加速要求（另有候选被显式禁用）"
                           : "所有候选都不满足加速要求");
            return makeError(domain::runtime, ErrorCode::unsupportedCombination,
                             failure_.summary)
                .at(stage.stage);
        }

        auto device = catalog_->device(chosen->device);
        if (!device) {
            failure_.summary = "provider 绑定到未知设备";
            return makeError(domain::runtime, ErrorCode::internalError,
                             failure_.summary)
                .at(stage.stage);
        }
        PlannedStage entry;
        entry.stage = stage.stage;
        entry.name = stage.name;
        entry.capability = stage.capability;
        entry.provider = chosen->provider;
        entry.device = chosen->device;
        // 输出域优先用 stage 自己声明的那一个：解码器的输出域是请求参数，不是
        // 设备的性质（见 `StageRequirement::outputDomain`）。声明了一个这台设备
        // 根本没有的域时**如实拒绝**——那说明声明与实际会分叉，而分叉的后果是
        // 一条边被算成另一种。
        entry.domain = device.value().domains.empty()
            ? domains::host
            : device.value().domains.front();
        if (stage.outputDomain) {
            if (!stage.outputDomain->valid()) {
                failure_.summary = "stage 声明了一个非法的输出域";
                return makeError(domain::runtime, ErrorCode::invalidArgument,
                                 failure_.summary)
                    .at(stage.stage);
            }
            // **不拿设备的域列表去核对。** 那是错的判据：编解码器注册在哪台设备上
            // 说的是"谁能解码"，而帧落在哪个域是 `VideoDecoderRequest` 的参数
            // ——MPP 的解码器注册在主机设备上，却能把帧交到 DMA-BUF 域。
            // 真正的核对在会话那一侧：第一帧的面在哪个域上，与这里声明的比一次
            // （`PanoramaSession::submit(CameraObservation)`）。
            entry.domain = *stage.outputDomain;
        }
        if (stage.inputDevice) {
            auto input = catalog_->device(*stage.inputDevice);
            if (!input || input.value().domains.empty())
                return makeError(domain::runtime, ErrorCode::invalidArgument, "Invalid input device").at(stage.stage);
            entry.inputDevice = stage.inputDevice;
            entry.inputDomain = input.value().domains.front();
        }
        entry.output = stage.output;
        entry.outputCount = stage.outputCount;
        entry.accelerated = isAccelerated(*chosen);
        entry.outputBytes = surfaceBytes(stage.output) * stage.outputCount;
        entry.computeProbe = computeProbe;
        entry.inferenceProbe = inferenceProbe;
        entry.imageProbe = imageProbe;
        planned.push_back(std::move(entry));
    }

    // 第三步：求解边界连接。相邻 stage 的资源域不同时逐边协商，
    // 并把结果作为显式节点记录下来。
    std::vector<PlannedTransfer> transfers;
    for (std::size_t index = 1; index < planned.size(); ++index) {
        const PlannedStage& from = planned[index - 1];
        const PlannedStage& to = planned[index];

        InteropRequest request;
        request.source = from.domain;
        request.target = to.consumingDomain();
        request.image = from.output;
        request.intendedUse = Access::deviceRead;
        request.allowHostTransfer = policy.allowHostTransfer;

        auto edge = interop_->negotiate(request);
        if (!edge) return std::move(edge).error();
        if (!edge.value().usable()) {
            failure_.report.excluded.push_back(ExcludedCandidate{
                to.provider, edge.value().reason.empty()
                    ? "无法从上一 stage 的资源域导入"
                    : edge.value().reason});
            failure_.summary = "相邻 stage 之间没有合法的资源连接";
            return makeError(domain::runtime, ErrorCode::incompatibleSurface,
                             failure_.summary)
                .at(to.stage)
                .with("sourceDomain", std::string{from.domain.name()})
                .with("targetDomain", std::string{to.consumingDomain().name()})
                .with("reason", edge.value().reason);
        }
        // **一条边上搬的是上一步的全部输出，不是一张。** 协商只问"这种面能不能
        // 从这个域到那个域、一张要多少字节"——张数是计划的知识。PanoRect 是双
        // MRT，所以这条边原先记的是真实字节数的一半；预算偏小不会报错，只会让
        // 一条其实超预算的计划通过。
        //
        // 按"全部输出都要过去"算，是因为执行器就是这么做的：下一步的绑定递过来
        // 几张，它就搬几张。少算比多算危险——多算只是让预算更保守。
        const std::uint64_t outputs =
            from.outputCount == 0U ? 1U : from.outputCount;
        transfers.push_back(PlannedTransfer{
            from.stage, to.stage, edge.value().kind,
            edge.value().estimatedBytes * outputs});
    }

    // 第四步：优化物理图。v1 不做重排或融合，只保证顺序稳定。
    // 第五步：计算并预留预算。按活跃区间累计输出面加上在途传输面。
    std::uint64_t reserved = 0;
    for (const PlannedStage& stage : planned) reserved += stage.outputBytes;
    for (const PlannedTransfer& transfer : transfers) reserved += transfer.bytes;

    if (policy.memoryBudgetBytes != 0 && reserved > policy.memoryBudgetBytes) {
        // 超预算时给出最小需求，调用方据此调整而不是盲试。
        failure_.minimumBytes = reserved;
        std::ostringstream summary;
        summary << "预算不足：需要 " << reserved << " 字节，上限为 "
                << policy.memoryBudgetBytes;
        failure_.summary = summary.str();
        return makeError(domain::runtime, ErrorCode::insufficientMemory,
                         failure_.summary)
            .with("requiredBytes", std::to_string(reserved))
            .with("budgetBytes", std::to_string(policy.memoryBudgetBytes));
    }

    // 第六步：冻结。指纹覆盖 stage、provider、设备、资源域、格式与连接。
    return ExecutionPlan{std::move(planned), std::move(transfers), reserved,
                         policy.preferHighCapacityCores};
}

}  // namespace pano
