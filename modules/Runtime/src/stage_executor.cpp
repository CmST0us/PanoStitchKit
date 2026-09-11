#include "pano/runtime/stage_executor.hpp"

#include <string>
#include <utility>

namespace pano {
StageExecutor::StageExecutor(const ExecutionPlan& plan,
                             const ProviderRegistry& registry,
                             std::shared_ptr<DeviceResourceServices> services)
    : plan_(&plan), registry_(&registry), services_(std::move(services)) {}

Status StageExecutor::bindStage(StageID stage,
                                std::shared_ptr<StageBinding> binding) {
    if (binding == nullptr) {
        return makeError(domain::runtime, ErrorCode::invalidArgument,
                         "stage 绑定不能为空");
    }
    // 计划里没有这个 stage 时如实拒绝。绑一个不存在的 stage 通常是 StageID
    // 写错了，静默接受会让它在 run() 时表现成"漏绑了另一个"。
    bool known = false;
    for (const PlannedStage& planned : plan_->stages()) {
        if (planned.stage == stage) { known = true; break; }
    }
    if (!known) {
        return makeError(domain::runtime, ErrorCode::invalidArgument,
                         "计划里没有这个 stage")
            .with("stage", std::to_string(stage.value()));
    }
    bindings_[stage.value()] = std::move(binding);
    return success();
}

Result<std::vector<ImageSurface>> StageExecutor::run() {
    if (services_->deviceLost()) {
        return makeError(domain::runtime, ErrorCode::deviceLost,
                         "设备已丢失，不能执行计划");
    }

    std::vector<ImageSurface> previous;
    for (const PlannedStage& stage : plan_->stages()) {
        if (stage.capability != capabilities::computeProviding) {
            return makeError(domain::runtime, ErrorCode::unsupported,
                             "这一版执行器只跑 computeProviding 的 stage")
                .with("stage", stage.name)
                .with("capability", stage.capability.describe());
        }
        const auto found = bindings_.find(stage.stage.value());
        if (found == bindings_.end()) {
            return makeError(domain::runtime, ErrorCode::notReady,
                             "这个 stage 没有绑定")
                .with("stage", stage.name);
        }

        // 按**名字**解析。计划选定的是哪一个实现，执行的就必须是哪一个。
        auto provider =
            registry_->acquireNamed<ComputeProviding>(stage.provider);
        if (!provider) return std::move(provider).error();

        // 请求来自计划里的探针——编译期筛候选用的就是它。没有探针的
        // computeProviding stage 无法执行：那意味着编译期根本没问过候选能不能
        // 做这一步，选中的实现可能一个 kernel 都不认。
        if (!stage.computeProbe) {
            return makeError(domain::runtime, ErrorCode::notReady,
                             "这个 stage 没有探针，编译期没有验证过候选")
                .with("stage", stage.name);
        }
        const ComputeRequest& request = *stage.computeProbe;
        if (!provider.value()->supports(request)) {
            // 编译期它说能做，执行时说不能——这是计划与实现之间的分歧，
            // 必须如实报出来，不能换一个 provider 顶上。
            return makeError(domain::runtime, ErrorCode::unsupported,
                             "计划选定的 provider 拒绝了这次请求")
                .with("stage", stage.name)
                .with("provider", stage.provider);
        }

        auto inputs = found->second->bind(previous);
        if (!inputs) return std::move(inputs).error();

        // 输出从设备预算里取。取不到是预算问题，如实报告而不是绕过预算。
        //
        // 按**描述**分配，不按字节：字节数推不出行跨度，而后面每一次映射都
        // 要按行寻址。这正是 `ResourceAllocator::allocateImage` 存在的理由。
        std::vector<WritableLease> targets;
        targets.reserve(stage.outputCount);
        for (std::uint32_t index = 0; index < stage.outputCount; ++index) {
            auto lease = services_->allocator().allocateImage(
                stage.output,
                Access::deviceRead | Access::deviceWrite |
                    Access::hostMappable);
            if (!lease) return std::move(lease).error();
            targets.push_back(std::move(lease).value());
        }

        auto leases = provider.value()->submit(
            request, inputs.value().images, inputs.value().buffers,
            inputs.value().parameters, std::span<WritableLease>{targets});
        if (!leases) return std::move(leases).error();
        if (leases.value().size() != stage.outputCount) {
            return makeError(domain::runtime, ErrorCode::incompatibleSurface,
                             "provider 返回的租约数与计划的输出张数不一致")
                .with("stage", stage.name);
        }

        std::vector<ImageSurface> produced;
        produced.reserve(leases.value().size());
        for (ResourceLease& lease : leases.value()) {
            produced.emplace_back(stage.output, std::move(lease));
        }
        previous = std::move(produced);
        ++dispatches_;
    }

    if (previous.empty()) {
        return makeError(domain::runtime, ErrorCode::notReady,
                         "计划没有产出任何输出面");
    }
    return previous;
}

}  // namespace pano
