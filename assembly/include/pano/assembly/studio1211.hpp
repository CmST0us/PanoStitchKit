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
#include <vector>

#include "pano/assembly/machine.hpp"

namespace pano::assembly {

struct Studio1211Assets {
    // 已提取的 DJI 1.2.11 资源根。配方的遮罩、remap 表与模型都从这里来。
    std::string resourceRoot;
    // 板子上的 NPU 模型（`.rknn`）。空串表示不登记 NPU 推理。
    std::string rknnModel;
    // macOS 上的 Core ML 模型包目录（`.mlmodelc`）。空串表示不登记。
    std::string coreMlModelDirectory;
};

// 登记这条配方能用的每一个 provider，并把结果**逐条**追加到 machine 的报告里。
//
// 缺素材的那些如实跳过并记下原因，而不是静默少登记一个——少一个 provider 的后果是
// 计划编译说"没有 provider 提供所需能力"，那句话指不出缺的是素材还是后端。
//
// 只有"连 host 那一份都登记不上"才是失败：那说明注册表本身有问题。
Status registerStudio1211(Machine& machine, const Studio1211Assets& assets);

}  // namespace pano::assembly
