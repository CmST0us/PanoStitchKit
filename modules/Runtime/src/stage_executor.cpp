#include "pano/core/timeline.hpp"
#include "pano/core/profile.hpp"
#include "pano/runtime/stage_executor.hpp"

#include "pano/core/cpu_affinity.hpp"

#include <chrono>
#include <algorithm>
#include <string>
#include <utility>

namespace pano {
std::span<const ImageSurface> StageOutputs::of(StageID stage) const {
    const auto found = byStage_.find(stage.value());
    if (found == byStage_.end()) return {};
    return found->second;
}

std::span<const ImageSurface> StageOutputs::previous() const {
    return previous_;
}

void StageOutputs::record(StageID stage, std::vector<ImageSurface> produced) {
    previous_ = produced;
    byStage_[stage.value()] = std::move(produced);
}

StageExecutor::StageExecutor(const ExecutionPlan& plan,
                             const ProviderRegistry& registry,
                             DeviceServicesSet services)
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

Result<DomainTransfer*> StageExecutor::transfer() {
    if (transfer_) return &*transfer_;
    // 主机那台设备是每条跨域路径的中转站。**按域找，不按下标**：把"第一台"当
    // 主机会让回读落到一块 GPU 内存上。
    BackendDeviceID hostDevice;
    for (const PlannedStage& stage : plan_->stages()) {
        if (stage.domain == domains::host) {
            hostDevice = stage.device;
            break;
        }
    }
    if (!hostDevice.valid()) {
        // 计划里一步也不在主机域上，却出现了跨域的输入——那说明两个设备域之间
        // 需要直连，而这一层只实现了经主机那条。如实拒绝。
        return makeError(domain::runtime, ErrorCode::unsupported,
                         "计划里没有主机域的 stage，无处中转跨域搬运");
    }
    auto made = DomainTransfer::create(services_, hostDevice);
    if (!made) return std::move(made).error();
    transfer_.emplace(std::move(made).value());
    // (设备, 域) 的对应关系**只从计划里来**，见 `DomainTransfer::mapDomain`。
    std::vector<ResourceDomainID> mapped;
    for (bool codecs : {false, true}) {
        for (const PlannedStage& stage : plan_->stages()) {
            const bool isCodec = stage.capability == capabilities::videoDecoding ||
                stage.capability == capabilities::videoEncoding;
            if (isCodec != codecs) continue;
            if (codecs && std::find(mapped.begin(), mapped.end(), stage.domain) != mapped.end()) continue;
            if (Status ok = transfer_->mapDomain(stage.domain, stage.device); !ok) {
                transfer_.reset();
                return std::move(ok).error().with("stage", stage.name);
            }
            mapped.push_back(stage.domain);
            if (stage.inputDevice) {
                if (Status ok = transfer_->mapDomain(stage.consumingDomain(), stage.consumingDevice()); !ok)
                    return std::move(ok).error();
                mapped.push_back(stage.consumingDomain());
            }
        }
    }
    return &*transfer_;
}

std::uint64_t StageExecutor::transferredBytes() const noexcept {
    return preparedTransferBytes_ + (transfer_ ? transfer_->movedBytes() : 0U);
}

// 这两个域之间是不是原生共享。**判据取自计划**，不在这里第二次问协商方。
//
// 按**域对**问而不是按"这一步的入边"问：一个 stage 的输入不一定来自它的前一步。
// 板子上柱面采的两眼就是解码器的那一对——隔着 PanoRect、AI 四步一共五步，而计划
// 里那条 `dmabuf → gles` 的原生共享边记在 `decode → PanoRect` 上。按入边问会让
// 柱面那一步照样去搬，而 AFBC 搬不动。
//
// 计划里只要有**任意一条**边说这两个域原生共享，就说明目标域的 adapter 能导入源
// 域的面——那是域的性质，与是哪两步无关。
bool StageExecutor::nativelyShared(ResourceDomainID source,
                                   ResourceDomainID target) const {
    if (!source.valid() || !target.valid()) return false;
    const std::vector<PlannedStage>& stages = plan_->stages();
    const auto domainOf = [&](StageID stage, bool input) {
        for (const PlannedStage& planned : stages) {
            if (planned.stage == stage) return input ? planned.consumingDomain() : planned.domain;
        }
        return ResourceDomainID{};
    };
    for (const PlannedTransfer& edge : plan_->transfers()) {
        if (edge.kind != InteropKind::nativeShare) continue;
        if (domainOf(edge.from, false) == source && domainOf(edge.to, true) == target) {
            return true;
        }
    }
    return false;
}

std::unique_ptr<StageExecutor> StageExecutor::withRegistry(const ProviderRegistry& registry) const {
    auto result=std::make_unique<StageExecutor>(*plan_,registry,services_);
    result->bindings_=bindings_; return result;
}
Result<std::unique_ptr<PreparedExecution>> StageExecutor::prepareUntil(
    const FrameSet& frames,std::size_t inferenceIndex) {
    if (inferenceIndex>=plan_->stages().size() || !plan_->stages()[inferenceIndex].inferenceProbe)
        return makeError(domain::runtime,ErrorCode::invalidArgument,"Invalid preparation boundary");
    auto prepared=std::make_unique<PreparedExecution>(); prepared->plan=plan_; prepared->frame=frames.id();
    const auto before=transferredBytes();
    auto result=runRange(frames,*prepared,inferenceIndex);
    // One packet per prefix provider, owned by this frame (including cancellation).
    std::vector<std::string> captured;
    for (std::size_t i=0; i<inferenceIndex; ++i) {
        const auto& stage=plan_->stages()[i];
        if (stage.capability!=capabilities::computeProviding ||
            std::find(captured.begin(),captured.end(),stage.provider)!=captured.end()) continue;
        captured.push_back(stage.provider);
        auto provider=registry_->acquireNamed<ComputeProviding>(stage.provider);
        if (!provider) return provider.error();
        if (auto state=provider.value()->takeFramePreparation())
            prepared->computePreparations.push_back({stage.provider,std::move(state)});
    }
    if (!result) return result.error(); // captured packets are released on failure too
    prepared->transferredBytes=transferredBytes()-before;
    prepared->prefixTimings=timings_;
    if (!prepared->prefixTimings.empty()) prepared->prefixTimings.back().name += " (prepare)";
    return prepared;
}
Result<std::vector<ImageSurface>> StageExecutor::resume(const FrameSet& frames,
    std::unique_ptr<PreparedExecution> prepared) {
    if (!prepared || prepared->plan!=plan_ || prepared->frame!=frames.id() || !prepared->preparation)
        return makeError(domain::runtime,ErrorCode::invalidArgument,"Invalid execution continuation");
    dispatches_+=prepared->dispatched; preparedTransferBytes_+=prepared->transferredBytes;
    return runRange(frames,*prepared,std::nullopt);
}
Result<std::vector<ImageSurface>> StageExecutor::run(const FrameSet& frames) {
    PreparedExecution execution; execution.plan=plan_; execution.frame=frames.id();
    return runRange(frames,execution,std::nullopt);
}
Result<std::vector<ImageSurface>> StageExecutor::runRange(
    const FrameSet& frames,PreparedExecution& execution,std::optional<std::size_t> prepareAt) {
    if (services_.empty()) {
        return makeError(domain::runtime, ErrorCode::notReady,
                         "没有登记任何设备的资源服务，输出面无从分配");
    }
    // **任何**一台设备丢失都算丢失。只看主设备会让一块掉了的 GPU 看起来还在跑，
    // 而那条链上的每一帧都会失败。
    if (services_.anyDeviceLost()) {
        return makeError(domain::runtime, ErrorCode::deviceLost,
                         "设备已丢失，不能执行计划");
    }

    // 计划说要收窄就收窄，作用域是这一次 run。**只影响这条线程**——吞吐
    // worker 池里的线程故意保持完整掩码，因为吞吐要的是每一个核。
    const HighCapacityCpuScope cpuScope{plan_->preferHighCapacityCores()};

    // 每一次 run 从空开始。留着上一帧的耗时会让"这一帧只跑了两步"看起来像
    // 跑满了六步。
    timings_=std::move(execution.prefixTimings);
    // 这一次 run 里派发了几步。`dispatches_` 是累计的（用例比的是增量），
    // 而下面那条不变量要比的是**这一次**。
    std::size_t dispatchedThisRun = execution.dispatched;
    // 最后一个**由本执行器跑过**的 stage 在计划里的下标。下面那段收尾要用它找
    // "接下来是谁"。
    std::optional<std::size_t> lastExecuted;
    StageOutputs& produced = execution.produced;
    for (std::size_t stageIndex = execution.next; stageIndex < plan_->stages().size();
         ++stageIndex) {
        const PlannedStage& stage = plan_->stages()[stageIndex];
        TimelineScope timelineStage(stage.name, frames.observations().empty() ? MediaTime{} : frames.observations().front().presentationTime);
        ProfileScope stageProfile(stage.name);
        const auto stageBegan = std::chrono::steady_clock::now();
        // 无论这一步成功还是失败，只要它开始了就记一笔——失败时的耗时恰恰是
        // 最要紧的那份，它说明中止发生在哪一步之后。
        struct Record {
            std::vector<StageTiming>* into;
            const PlannedStage* stage;
            std::chrono::steady_clock::time_point began;
            ~Record() {
                const auto elapsed =
                    std::chrono::steady_clock::now() - began;
                into->push_back(StageTiming{
                    stage->stage, stage->name, stage->provider,
                    std::chrono::duration<double, std::milli>(elapsed).count()});
            }
        } record{&timings_, &stage, stageBegan};

        const bool isCompute =
            stage.capability == capabilities::computeProviding;
        const bool isImageOp =
            stage.capability == capabilities::imageProcessing;
        const bool isInference =
            stage.capability == capabilities::inferenceProviding;
        // **编解码 stage 由会话驱动，不由这里。**
        //
        // 这不是"跳过一个 stage"：解码器与编码器是每条流一个的有状态对象，
        // 由 `PanoramaSession` 按已冻结的计划开出来（§7 的 0.5）。它们的输入
        // 不是本帧的观测——解码那一步的输入是**字节流**，编码那一步的输出是
        // **字节流**——所以它们在这条链里根本没有"绑定"可言。
        //
        // 耗时仍然记一笔（作用域守卫已经建好），所以"这一步是被谁跑的"在
        // 诊断里看得见，而不是从计划里消失。
        if (stage.capability == capabilities::videoDecoding ||
            stage.capability == capabilities::videoEncoding) {
            continue;
        }
        if (!isCompute && !isImageOp && !isInference) {
            return makeError(domain::runtime, ErrorCode::unsupported,
                             "这一版执行器还不跑这种能力的 stage")
                .with("stage", stage.name)
                .with("capability", stage.capability.describe());
        }
        const auto found = bindings_.find(stage.stage.value());
        if (found == bindings_.end()) {
            return makeError(domain::runtime, ErrorCode::notReady,
                             "这个 stage 没有绑定")
                .with("stage", stage.name);
        }

        // 请求来自计划里的探针——编译期筛候选用的就是它。没有探针意味着
        // 编译期根本没问过候选能不能做这一步，选中的实现可能一个 kernel 都不认。
        const bool hasProbe = isCompute  ? stage.computeProbe.has_value()
            : isInference                   ? stage.inferenceProbe.has_value()
                                            : stage.imageProbe.has_value();
        if (!hasProbe) {
            return makeError(domain::runtime, ErrorCode::notReady,
                             "这个 stage 没有探针，编译期没有验证过候选")
                .with("stage", stage.name);
        }

        auto inputs = execution.inputs ? Result<StageInputs>(std::move(*execution.inputs))
                                       : found->second->bind(frames, produced);
        execution.inputs.reset();
        if (!inputs) return std::move(inputs).error();

        // ---- 把不在这一步域上的输入搬过来 ----
        //
        // **在此之前没有谁搬。** 计划编译会算出"这条边要经主机"、把字节数计进预算，
        // 而执行器把上一步的输出原样递给下一步的绑定——于是 GPU 适配如实拒绝
        // （"输入图像无效或不在 Metal 资源域上"），而那条拒绝是对的：适配层不该偷偷
        // 做跨域搬运。后果是**混合域的计划从来跑不起来**，而产品的计划恰恰是混合域
        // 的（P010 转换与 AI 四步在 host，PanoRect 与 Cylinder 在 GPU）。
        //
        // 这件事一直没显形，因为整条链的用例全是单域的：`oq101_chain` 整条在 host，
        // 两个 GPU 用例各自只跑一步。第一次跑真素材就撞上了。
        //
        // 同域时 `DomainTransfer` 原样返回，所以单域的计划不会付任何代价。
        // **只搬有效且不同域的面。** 输入有效不有效由 provider 判——它才知道这一路
        // 要什么格式；执行器只管"在不在这一步的域上"。把无效的面也拿来搬会把
        // "绑定给错了"报成"搬不动"，而那两件事的修法不同。
        // **原生共享的那条边不搬。** 计划编译已经回答过"这两个域能不能原生共享"
        // （`PlannedTransfer::kind == nativeShare`，字节数记零），而板子上那条正是
        // 它：解码器的 DMA-BUF 被 GLES 绑成外部纹理采样。在这里照样搬一次的后果
        // 不是慢一点——AFBC **搬不动**（不可主机映射），报出来的是"不可主机映射"，
        // 指向 provider 而不是这一步。
        //
        // 判据取自计划，不在这里第二次问协商方：线性链上每个 stage 最多一条入边，
        // 那条边的结论编译期就定了。
        for (ImageSurface& image : inputs.value().images) {
            if (!image.valid() || image.domain() == stage.consumingDomain()) continue;
            if (nativelyShared(image.domain(), stage.consumingDomain())) continue;
            const auto cached = std::find_if(execution.transferredImages.begin(),
                execution.transferredImages.end(), [&](const auto& entry) {
                    return entry.device == stage.consumingDevice() && entry.destination.domain() == stage.consumingDomain() &&
                        entry.source.lease().samePublication(image.lease()) &&
                        entry.source.descriptor() == image.descriptor();
                });
            if (cached != execution.transferredImages.end()) {
                image = cached->destination;
                continue;
            }
            auto mover = transfer();
            if (!mover) return std::move(mover).error();
            auto moved = mover.value()->image(image, stage.consumingDevice(), stage.consumingDomain());
            if (!moved) {
                return std::move(moved).error().with("stage", stage.name);
            }
            execution.transferredImages.push_back({image, moved.value(), stage.consumingDevice()});
            image = std::move(moved).value();
        }
        for (BufferSurface& buffer : inputs.value().buffers) {
            if (!buffer.valid() || buffer.domain() == stage.consumingDomain()) continue;
            auto mover = transfer();
            if (!mover) return std::move(mover).error();
            auto moved = mover.value()->buffer(buffer, stage.consumingDevice(), stage.consumingDomain());
            if (!moved) {
                return std::move(moved).error().with("stage", stage.name);
            }
            buffer = std::move(moved).value();
        }

        if (prepareAt && stageIndex == *prepareAt) {
            auto provider=registry_->acquireNamed<InferenceProviding>(stage.provider);
            if (!provider) return provider.error();
            if (!stage.inferenceProbe || !inputs.value().buffers.empty() || !inputs.value().parameters.empty() ||
                !provider.value()->supportsPreparation(*stage.inferenceProbe))
                return makeError(domain::runtime,ErrorCode::unsupported,"Provider cannot prepare this stage");
            auto prepared=provider.value()->prepare(*stage.inferenceProbe,inputs.value().images);
            if (!prepared) return prepared.error();
            execution.preparation=std::move(prepared).value();
            execution.inputs=std::move(inputs).value(); execution.next=stageIndex;
            execution.dispatched=dispatchedThisRun;
            return std::vector<ImageSurface>{};
        }

        // 输出从设备预算里取。取不到是预算问题，如实报告而不是绕过预算。
        //
        // 按**描述**分配，不按字节：字节数推不出行跨度，而后面每一次映射都
        // 要按行寻址。这正是 `ResourceAllocator::allocateImage` 存在的理由。
        //
        // 从**这个 stage 所在设备**的分配器里取。计划编译时就选定了设备，
        // 所以这里不需要新的信息；此前只有一份分配器，于是每个 stage 的输出
        // 都来自同一个域。
        auto stageServices = services_.forDevice(stage.device);
        if (!stageServices) {
            return std::move(stageServices).error().with("stage", stage.name);
        }
        std::vector<WritableLease> targets;
        targets.reserve(stage.outputCount);
        for (std::uint32_t index = 0; index < stage.outputCount; ++index) {
            // 只要 deviceRead | deviceWrite：这一步要写它，下一步要读它。
            // **不再要 hostMappable**——GPU 的纹理给不了这一位（见 Metal 与
            // GLES 资源池里的 `kTextureAccess`），而要不要能被主机映射是域的
            // 事，不是执行器的事。跨域要读时走的是协商出来的那条边。
            auto lease = stageServices.value()->allocator().allocateImage(
                stage.output, Access::deviceRead | Access::deviceWrite);
            if (!lease) return std::move(lease).error();
            targets.push_back(std::move(lease).value());
        }

        std::vector<ResourceLease> leases;
        if (isCompute) {
            // 按**名字**解析。计划选定的是哪一个实现，执行的就必须是哪一个。
            auto provider =
                registry_->acquireNamed<ComputeProviding>(stage.provider);
            if (!provider) return std::move(provider).error();
            const ComputeRequest& request = *stage.computeProbe;
            if (!provider.value()->supports(request)) {
                // 编译期它说能做，执行时说不能——这是计划与实现之间的分歧，
                // 必须如实报出来，不能换一个 provider 顶上。
                return makeError(domain::runtime, ErrorCode::unsupported,
                                 "计划选定的 provider 拒绝了这次请求")
                    .with("stage", stage.name)
                    .with("provider", stage.provider);
            }
            std::unique_ptr<ComputePreparation> preparation;
            for (auto& saved : execution.computePreparations)
                if (saved.provider==stage.provider) { preparation=std::move(saved.state); break; }
            auto result = provider.value()->submitPrepared(
                request, inputs.value().images, inputs.value().buffers,
                inputs.value().parameters, std::span<WritableLease>{targets},std::move(preparation));
            if (!result) return std::move(result).error();
            leases = std::move(result).value();
        } else if (isInference) {
            // 推理：只收图像面。**没有缓冲、没有参数字节**——模型的形状是模型
            // 的，不是每帧一组标量。绑定给了它们说明请求与实现对不上，
            // 如实拒绝而不是悄悄丢掉。
            if (!inputs.value().buffers.empty() ||
                !inputs.value().parameters.empty()) {
                return makeError(domain::runtime, ErrorCode::invalidArgument,
                                 "推理 stage 不收缓冲或参数字节")
                    .with("stage", stage.name);
            }
            auto provider =
                registry_->acquireNamed<InferenceProviding>(stage.provider);
            if (!provider) return std::move(provider).error();
            const InferenceRequest& request = *stage.inferenceProbe;
            if (!provider.value()->supports(request)) {
                return makeError(domain::runtime, ErrorCode::unsupported,
                                 "计划选定的 provider 拒绝了这次请求")
                    .with("stage", stage.name)
                    .with("provider", stage.provider);
            }
            auto result = provider.value()->submitPrepared(
                request, inputs.value().images,
                std::span<WritableLease>{targets},std::move(execution.preparation));
            if (!result) return std::move(result).error();
            leases = std::move(result).value();
        } else {
            // 固定功能 2D：一张进、一张出。
            //
            // 这里**不再**重复校验输出张数——那是图的性质，`PlanCompiler`
            // 已经在编译期拒绝了，而且那里的诊断说的是"图不合法"而不是
            // "provider 少还了租约"。这里只管本帧的输入形状。
            if (inputs.value().images.size() != 1U) {
                return makeError(domain::runtime, ErrorCode::invalidArgument,
                                 "固定功能 2D 的 stage 只收一张输入")
                    .with("stage", stage.name);
            }
            auto provider =
                registry_->acquireNamed<ImageProcessing>(stage.provider);
            if (!provider) return std::move(provider).error();
            const ImageOperationRequest& request = *stage.imageProbe;
            if (!provider.value()->supports(request)) {
                return makeError(domain::runtime, ErrorCode::unsupported,
                                 "计划选定的 provider 拒绝了这次请求")
                    .with("stage", stage.name)
                    .with("provider", stage.provider);
            }
            auto result = provider.value()->submit(
                request, inputs.value().images.front(),
                std::move(targets.front()));
            if (!result) return std::move(result).error();
            leases.push_back(std::move(result).value());
        }

        if (leases.size() != stage.outputCount) {
            return makeError(domain::runtime, ErrorCode::incompatibleSurface,
                             "provider 返回的租约数与计划的输出张数不一致")
                .with("stage", stage.name);
        }

        std::vector<ImageSurface> surfaces;
        surfaces.reserve(leases.size());
        for (ResourceLease& lease : leases) {
            surfaces.emplace_back(stage.output, std::move(lease));
        }
        produced.record(stage.stage, std::move(surfaces));
        ++dispatches_;
        ++dispatchedThisRun;
        lastExecuted = stageIndex;
    }

    if (produced.previous().empty()) {
        return makeError(domain::runtime, ErrorCode::notReady,
                         "计划没有产出任何输出面");
    }
    // **这一条必须成立，否则上面的循环漏了一步。**
    //
    // 之前调用方没法检查它：`dispatchCount()` 与计划的 stage 数不相等是**正常**
    // 的（编解码那两种由会话驱动），于是"少跑了一步"和"这条计划本来就有两步
    // 不由我跑"在同一个数字里分不开——而前者是缺陷，后者是设计。
    // `executableStageCount()` 把设计那一半说出来，剩下的差额就只能是缺陷。
    if (dispatchedThisRun != executableStageCount()) {
        return makeError(domain::runtime, ErrorCode::internalError,
                         "派发次数与本执行器负责的 stage 数不一致")
            .with("dispatched", std::to_string(dispatchedThisRun))
            .with("executable", std::to_string(executableStageCount()));
    }

    std::vector<ImageSurface> outputs{produced.previous().begin(),
                                      produced.previous().end()};

    // ---- 交给下一位之前，把面搬到**它的**域上 ----
    //
    // 计划里最后一条边常常是"最后一个计算 stage → 编码"，而编码那一步由会话驱动
    // （见上面循环里的注释）。那条边的跨域搬运**在计划里记着、也算进了预算**，
    // 但在此之前没有谁执行它：`run()` 把最后一步的输出原样交出去，会话原样提交，
    // 编码器如实拒绝（"输入帧无效或不在本编码器的资源域上"）。
    //
    // 后果是"最后一步在 GPU 上"这件事本身跑不起来。它一直没显形，因为在此之前
    // 那一步总在 host 上——把 P010 打包搬到 Metal 的第一趟就撞上了。
    //
    // 搬运只能由这里做：会话既没有 `DomainTransfer`，也没有域→设备那张表（那张表
    // 的唯一正确来源是计划）。同域时 `DomainTransfer` 原样返回，所以单域的计划
    // 不付任何代价。
    if (lastExecuted && *lastExecuted + 1U < plan_->stages().size()) {
        const PlannedStage& consumer = plan_->stages()[*lastExecuted + 1U];
        for (ImageSurface& surface : outputs) {
            if (!surface.valid() || surface.domain() == consumer.consumingDomain()) continue;
            auto mover = transfer();
            if (!mover) return std::move(mover).error();
            auto moved =
                mover.value()->image(surface, consumer.consumingDevice(), consumer.consumingDomain());
            if (!moved) {
                return std::move(moved).error().with("stage", consumer.name);
            }
            surface = std::move(moved).value();
        }
    }
    return outputs;
}

std::size_t StageExecutor::executableStageCount() const noexcept {
    std::size_t count = 0;
    for (const PlannedStage& stage : plan_->stages()) {
        if (stage.capability == capabilities::computeProviding ||
            stage.capability == capabilities::imageProcessing ||
            stage.capability == capabilities::inferenceProviding) {
            ++count;
        }
    }
    return count;
}

}  // namespace pano
