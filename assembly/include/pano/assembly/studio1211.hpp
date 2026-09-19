#pragma once

// 把 OQ101（studio1211）这条配方的 provider 登记到一台已经探测好的 `Machine` 上。
//
// ## 为什么与 `Machine` 分开
//
// `Machine` 回答的是"这台机器上有什么"，这里回答的是"这次导出用哪份素材"。让
// `Machine` 认识算法资源根，就等于把这两件事纠缠起来——同一台机器可以跑不同版本的
// 资源，而同一份资源也可以在不同机器上跑。
//
// 这一层也是**唯一**知道"哪个 provider 该是共享的、哪个该是每会话一个"的地方：
// AI 的那三个 kernel 带跨帧状态（时序历史、动态接缝约束），所以走
// `addPerSession`；`ProviderRegistry::add` 会拒绝它们，而那正是想要的。

#include <string>
#include <string_view>
#include <vector>

#include "pano/assembly/machine.hpp"

namespace pano::assembly {

// 这条配方登记的 provider 名字。
//
// 公开它们不是为了方便：`ExecutionPlan` 记的是名字，而宿主要按名字从**会话自己
// 的**注册表里取那个每会话一个的实例（见 `oq101CompensationExchange`）。名字写在
// 调用方那边就会有第二份说法，而两份分叉时取到的是 nullptr，报出来是"找不到该
// 能力的 provider"——那句话指不出真正的原因。
inline constexpr const char* kStudio1211HostKernels = "studio1211.host.kernels";
inline constexpr const char* kStudio1211HostAi = "studio1211.host.ai";
inline constexpr const char* kStudio1211HostModel = "studio1211.host.model";
inline constexpr const char* kStudio1211GpuKernels = "studio1211.gpu.kernels";
inline constexpr const char* kStudio1211NpuModel = "studio1211.npu.model";
inline constexpr const char* kStudio1211CoreMlModel = "studio1211.coreml.model";
// 逐路光度补偿（`studio1211.compensate_pair`）。**每会话一个**：补偿的两条历史
// 住在里面。高精度那条链用它；ordinary 那条链里同一件事在 `ai_compose` 内部做。
inline constexpr const char* kStudio1211PairCompensation =
    "studio1211.host.compensate_pair";

// oq102（Osmo 360 II）的两路**几何角色是交换的**。
//
// 容器里的 camera00 标着 master、camera01 标着 slave，而 oq102 上在几何上恰好相反：
// 旧实现在每一个调用点各写一遍 `metadata.product_schema == "oq102" ? slave : master`
// ——PanoRect、Cylinder、补偿分析、逐帧几何，十几处。少写一处不会报错，只会让那一步
// 的两只眼换位（成片上是一个半球上下颠倒）。
//
// 所以这件事在这里说一次：调用方按它决定"哪一路码流喂哪个 CameraID"，之后整条链
// 的角色就一致了——遮罩、网格与 kernel 的输入顺序都不必再各自判断一次。
bool studio1211EyeRolesSwapped(std::string_view productSchema) noexcept;

inline constexpr const char* kStudio1211MetalAi = "studio1211.metal.ai";

struct Studio1211Assets {
    // 已提取的 DJI 1.2.11 资源根。配方的遮罩、remap 表与模型都从这里来。
    std::string resourceRoot;
    // 板子上的 NPU 模型（`.rknn`）。空串表示不登记 NPU 推理。
    std::string rknnModel;
    // macOS 上的 Core ML 模型包目录（`.mlmodelc`）。空串表示不登记。
    std::string coreMlModelDirectory;
    // 只有显式 AI-flow 模式才登记 AI compute/inference provider。
    // 普通 PISFlowAB 为假，保证不会在后台构造或加载模型。
    bool enableAiFlow = true;
    std::uint32_t fisheyeSize = 0;
    // Disable only for a same-plan CPU compensation comparison.
    bool gpuCompensation = true;
    bool gpuOrdinaryImages = true;
    bool batchMetalCommands = true;
    // CPST ordinary graph: full-sized image processing stays on Metal.
    bool residentOrdinaryImages = false;
    bool gpuCompensationStatistics = true;
};

// 登记这条配方能用的每一个 provider，并把结果**逐条**追加到 machine 的报告里。
//
// 缺素材的那些如实跳过并记下原因，而不是静默少登记一个——少一个 provider 的后果是
// 计划编译说"没有 provider 提供所需能力"，那句话指不出缺的是素材还是后端。
//
// 已选择的后端初始化或注册失败会返回错误；Metal 补偿初始化失败时不静默改走 CPU。
Status registerStudio1211(Machine& machine, const Studio1211Assets& assets);

}  // namespace pano::assembly

namespace pano::assembly {
// Select the native GPU/RGA/MPP output path when the machine supports it.
Status enableStudio1211RgaOutput(Machine& machine, StageGraph& graph);
}
