#pragma once

// 执行计划是可解释的结论，不是一个 backend 名字。
//
// 它必须能回答：每个 stage 用了哪个 provider、在哪个设备和资源域上、
// 阶段之间是共享还是复制、复制了多少字节、预留了多少内存。据此才能验证
// "主图没有 CPU 往返"这类说法——把这三件不同的事统一打印成
// zero-copy=true，等于宣布它们不可验证。

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "pano/contracts/capability.hpp"
#include "pano/contracts/image.hpp"
#include "pano/contracts/interop.hpp"
#include "pano/contracts/media.hpp"
#include "pano/platform/device.hpp"

namespace pano {

// 计划中的一个 stage：逻辑要求已经绑定到具体实现。
struct PlannedStage {
    StageID stage;
    std::string name;
    CapabilityID capability;
    // 具体 provider 与它所在的设备、资源域。
    std::string provider;
    BackendDeviceID device;
    ResourceDomainID domain;
    ImageDescriptor output;
    // 该 stage 产出几张同描述的输出面。
    std::uint32_t outputCount = 1;
    // 该 stage 是否由加速实现承担。软件替代必须能被看见。
    bool accelerated = false;
    // 该 stage **所有**输出面的字节数合计，计入预算。多输出的 stage 要占
    // 多份显存——按一张算会让预算系统性地低估。
    std::uint64_t outputBytes = 0;
    // 编译期用过的探针，原样带下来给执行器用。
    //
    // 它是这一步形状的**唯一来源**：编译时用它筛候选，执行时用它派发。
    // 让执行侧再声明一遍同样的请求，就等于给同一件事留了两份可以分叉的事实。
    std::optional<ComputeRequest> computeProbe;
    std::optional<InferenceRequest> inferenceProbe;
    std::optional<ImageOperationRequest> imageProbe;
    std::optional<BackendDeviceID> inputDevice;
    std::optional<ResourceDomainID> inputDomain;
    BackendDeviceID consumingDevice() const { return inputDevice.value_or(device); }
    ResourceDomainID consumingDomain() const { return inputDomain.value_or(domain); }
};

// 两个 stage 之间的连接。nativeShare 之外的每一条都要计入传输量。
struct PlannedTransfer {
    StageID from;
    StageID to;
    InteropKind kind = InteropKind::nativeShare;
    std::uint64_t bytes = 0;
};

// 冻结后的计划。
class ExecutionPlan {
public:
    ExecutionPlan() = default;
    ExecutionPlan(std::vector<PlannedStage> stages,
                  std::vector<PlannedTransfer> transfers,
                  std::uint64_t reservedBytes,
                  bool preferHighCapacityCores = false);

    const std::vector<PlannedStage>& stages() const noexcept { return stages_; }
    const std::vector<PlannedTransfer>& transfers() const noexcept {
        return transfers_;
    }

    // 预留的内存总量。按活跃区间计数，同一 allocation 的不同视图不重复计。
    std::uint64_t reservedBytes() const noexcept { return reservedBytes_; }

    // 执行线程要不要收窄到容量最大的那一组 CPU 上。
    //
    // 它来自策略，**冻结在计划里**——与 `reservedBytes` 同理：执行时不该再去
    // 问策略，策略是编译期的输入。它也进指纹：换了这个开关就是换了一份计划。
    bool preferHighCapacityCores() const noexcept {
        return preferHighCapacityCores_;
    }

    // 三个不同的结论，分别报告，不合并成一个布尔值。
    std::uint64_t hostTransferBytes() const noexcept;
    std::uint64_t deviceCopyBytes() const noexcept;
    bool hasHostTransfer() const noexcept { return hostTransferBytes() != 0; }

    // 计划指纹。相同的图、策略与 provider 集合得到相同指纹；任何一项变化
    // 都会改变它，因此可以用来判断"这次跑的还是不是同一套计划"。
    std::uint64_t fingerprint() const noexcept { return fingerprint_; }

    std::string describe() const;

private:
    std::vector<PlannedStage> stages_;
    std::vector<PlannedTransfer> transfers_;
    std::uint64_t reservedBytes_ = 0;
    bool preferHighCapacityCores_ = false;
    std::uint64_t fingerprint_ = 0;
};

}  // namespace pano
