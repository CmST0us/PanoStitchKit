#pragma once

// 把意图编译成合法计划，或者给出一份能解释的失败。
//
// v1 只编译内置配方能产生的有限图：一条线性的 stage 链。这不是通用图优化
// 框架，也不打算成为——计划范围有限，才更容易验证和解释。
//
// 自动选择只发生在这里。运行中不会因为驱动失败就把 Metal 换成 CPU，也不会
// 把 Main10 降成 8-bit：那会让"成片是怎么来的"变得不可知。

#include <optional>
#include <string>
#include <vector>

#include "pano/platform/catalog.hpp"
#include "pano/runtime/execution_plan.hpp"

namespace pano {

// 一个逻辑 stage 的要求。配方声明它需要什么能力、产出什么图像，
// 不声明用哪个 provider。
struct StageRequirement {
    StageID stage;
    std::string name;
    CapabilityID capability;
    ImageDescriptor output;
    // 该 stage 产出几张同描述的输出面。见 `ComputeRequest::outputCount`：
    // PanoRect 一次光栅出两张 MRT，AI 光流一次推理出两张流场。
    // 它参与预算（字节数按张数乘）与计划指纹，**不参与**下一级的连接描述——
    // 线性链上下一 stage 消费的是同一个描述符。
    std::uint32_t outputCount = 1;
    // 该 stage 是否必须由加速实现承担。用于严格硬件模式。
    bool requiresAcceleration = false;

    // 这一步的输出**落在哪个域**，当它不等于承担它的那台设备的首个域时。
    //
    // 绝大多数 stage 不需要它：kernel 派发的输出就落在它自己的域上。**解码器不
    // 是**——它的输出域是 `VideoDecoderRequest` 的一个参数（主机 P010，或者
    // RK3588 上的 DMA-BUF），而那台设备的域列表里第一个是主机。不声明的话计划会
    // 把一条 `dmabuf → gles` 的原生共享边记成 `host → gles` 的主机搬运，于是
    // 预算算错、执行器还会去搬一块 AFBC——而 AFBC 根本搬不动（它不可主机映射）。
    //
    // **由声明这一步的人给**：解码域与 `VideoDecoderRequest` 里那个是同一个值，
    // 给的人是同一个。为空时按设备的首个域算，与此前一致。
    std::optional<ResourceDomainID> outputDomain;
    // Cross-device kernels may consume images on a different device.
    // Outputs still use the selected provider device allocator.
    std::optional<BackendDeviceID> inputDevice;

    // 这一步**必须在哪些 stage 之后**。
    //
    // 线性链上"在之后"就是"下标更小"，所以这不是排序信息——它是一条**可以被检查
    // 的前置条件**。为什么需要它：有些顺序约束不体现在数据流上。HighPrecision 的
    // `blend` 要用 `warp` 留下的遮罩，而那份遮罩是 `[1,3,96,768]` 的张量，
    // `ImageDescriptor` 表达不了，于是它不出现在 stage 的输入里。此前这条约束**只
    // 在 provider 内部检查**：图搭反了要到第一帧才失败，而那时诊断说的是"没有待定
    // 帧"，指向一个看起来与顺序无关的原因。
    //
    // 声明它的是配方——只有配方知道哪两步之间有这种隐含的先后。编译器只核对。
    std::vector<StageID> dependsOn;

    // 编译期问候选"这一步你到底能不能做"的探针。
    //
    // **只按能力过滤是不够的。** `ComputeProviding::supports()` 的注释写着
    // 「不认识的名字要如实拒绝」——也就是说，注册了 computeProviding 不代表
    // 它认识 `studio1211.pano_rect`。没有探针时，编译器会在同一设备的多个
    // computeProviding 里挑到先注册的那个，而它可能一个 kernel 都不认；
    // 计划编译成功、执行时才失败，诊断里还写着它的名字。
    //
    // 探针里的 `output` / `outputCount` 由编译器按 stage 填，配方不用写第二遍
    // ——写两遍就会有两份可以分叉的事实。
    std::optional<ComputeRequest> computeProbe;
    std::optional<InferenceRequest> inferenceProbe;
    // 固定功能 2D 的探针。它的 `destination` 由编译器按 stage 填；
    // `source` 是配方的事——上一级产出什么格式只有配方知道。
    std::optional<ImageOperationRequest> imageProbe;
};

// 配方产生的类型化 stage 图。v1 是线性链。
struct StageGraph {
    std::vector<StageRequirement> stages;
};

// 执行策略。偏好可以在合法候选中优化；硬约束不满足必须失败。
// 策略只选择合法实现，不放宽 Composition 的功能、输出与数值硬约束。
struct ExecutionPolicy {
    // 允许在没有加速实现时使用软件替代。
    bool allowSoftwareFallback = true;
    // 允许经由主机内存连接两个资源域。
    bool allowHostTransfer = false;
    // 设备偏好。有多个合法候选时优先它；它不能让非法候选变合法。
    std::optional<BackendDeviceID> preferredDevice;
    // 明确禁用的 provider（按名字）。
    //
    // 与 `preferredDevice` 是**两回事**：偏好只排序，禁用是硬过滤。被禁用的
    // 候选一律排除，并在诊断里写明"是被显式禁用的"——否则调用方只看到少了一条
    // 路，分不清是自己禁的还是本来就没有。
    //
    // 禁用**不会**放宽任何硬约束：剩下的候选仍然要各自合法。全都被禁时编译
    // 失败，而不是绕开约束找一条"能跑就行"的路。
    std::vector<std::string> disabledProviders;
    // 内存上限。0 表示不限制。
    std::uint64_t memoryBudgetBytes = 0;
    // 把**执行线程**限制在容量最大的那一组 CPU 上（大小核机器上的 A76 / P-core）。
    //
    // 只影响调用 `StageExecutor::run` 的那条线程，**不影响吞吐 worker 池**：
    // 池里的线程故意保持完整掩码，因为吞吐要的是每一个核，把它们挤到四个大核上
    // 会直接少掉四个小核的算力。这个开关针对的是每个 stage 里那些**串行**的
    // 部分（动态接缝的 DP、参数准备、各步之间的搬运），它们决定的是延迟而不是
    // 吞吐，跑在小核上会让整帧的时间由它们决定。
    //
    // 它是一个**偏好**：同构机器、读不到拓扑、或者设置失败时原样不动。
    // 非 Linux 上没有这个旋钮（macOS 不提供硬绑定，QoS 才是表达意图的方式）。
    bool preferHighCapacityCores = false;
};

// 编译失败的完整原因。
struct PlanFailure {
    MissingCapabilityReport report;
    // 预算不足时给出的最小需求，便于调用方据此调整而不是盲试。
    std::optional<std::uint64_t> minimumBytes;
    std::string summary;
};

class PlanCompiler {
public:
    PlanCompiler(const DeviceCatalog& catalog, const CapabilityGraph& graph,
                 ResourceInterop& interop);

    // 六步：解析事实与意图 → 筛选合法实现 → 求解边界连接 → 优化物理图
    //      → 计算并预留预算 → 准备并冻结。
    Result<ExecutionPlan> compile(const StageGraph& graph,
                                  const ExecutionPolicy& policy);

    // 上一次失败的完整诊断。仅在 compile 返回错误后有意义。
    const PlanFailure& lastFailure() const noexcept { return failure_; }

private:
    // 判断某个 provider 是否算加速实现。host 域上的实现视为软件替代。
    bool isAccelerated(const CapabilityCandidate& candidate) const;

    const DeviceCatalog* catalog_;
    const CapabilityGraph* graph_;
    ResourceInterop* interop_;
    PlanFailure failure_;
};

}  // namespace pano
