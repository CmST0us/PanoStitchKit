#pragma once

// HighPrecision 的预处理 kernel，以及它的 stage 图。
//
// **这一块是 P4 出口门的证据**：「新增配方不需要修改导出主流程」。
//
// 它用的是 `studio1211` 那条链已经在用的全部东西——`ComputeProviding` 协议、
// `StageRequirement` 的探针、`PlanCompiler` 的候选筛选、`StageExecutor` 的派发、
// 主机资源域——**一行都没改**。如果接一个新配方需要动 Runtime 或 Kit，那句话
// 就不成立；这个文件存在且它的测试跑得通，就是那句话的证明。
//
// ## 为什么张量不在这个 kernel 的输出里
//
// `prepareImage` 同时产出缩放后的图与两组张量。但张量是**模型的输入编码**，
// 属于推理那一步；把它塞进这个 kernel 的输出，就等于让预处理知道下游用的是
// 哪个模型。这里只出 768×96 的图，张量由推理适配自己打包。

#include <cstdint>
#include <memory>

#include "pano/contracts/interop.hpp"
#include "pano/contracts/media.hpp"
#include "pano/runtime/plan_compiler.hpp"

namespace pano::recipes::highprecision {

// kernel 名。与 `studio1211.*` 分属两个命名空间——两个配方，不是一条链的开关。
inline constexpr const char* kPrepareKernel = "highprecision.prepare";

// 预处理 stage 的稳定标识。
inline constexpr StageID kPrepareStage{1};

// `kPrepareKernel` 的标量参数块。
//
// 输出尺寸写在这里而不是从输出描述推导，理由与 `studio1211` 那边相同：
// 推导出来的东西无法与它自己比对。
struct PrepareKernelParameters {
    std::uint32_t outputWidth = 768;
    std::uint32_t outputHeight = 96;
};

// host 域上的 HighPrecision 预处理。
//
//   images[0]  单眼输入，BGRA8/RGBA8，≥ 1536×192
//   outputs[0] 768×96 的同格式图
class HighPrecisionHostCompute : public ComputeProviding {
public:
    HighPrecisionHostCompute(std::shared_ptr<ResourceAccess> access,
                             ResourceDomainID domain)
        : access_(std::move(access)), domain_(domain) {}

    bool supports(const ComputeRequest& request) const override;
    Result<std::vector<ResourceLease>> submit(
        const ComputeRequest& request, std::span<const ImageSurface> images,
        std::span<const BufferSurface> buffers,
        std::span<const std::byte> parameters,
        std::span<WritableLease> outputs) override;

    std::size_t dispatchCount() const noexcept { return dispatches_; }

private:
    std::shared_ptr<ResourceAccess> access_;
    ResourceDomainID domain_;
    std::size_t dispatches_ = 0;
};

// HighPrecision 的 stage 图。
//
// 与 `buildOq101StageGraph` 是**两份独立的图**：它们各自声明自己的能力与探针，
// 谁也不引用谁。这正是"新增配方"的形状。
Result<StageGraph> buildStageGraph(std::uint32_t outputWidth = 768,
                                   std::uint32_t outputHeight = 96,
                                   bool requireAcceleration = false);

}  // namespace pano::recipes::highprecision
