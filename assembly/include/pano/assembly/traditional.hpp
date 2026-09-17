#pragma once

// DJI Studio “普通/光流拼接”的产品组合链。
//
// PanoRect、Cylinder、全局旋转和编解码复用 studio1211 配方；中间
// seam 由 traditional 配方的 PISFlowAB 产出。这一层是唯一同时认识两个
// 配方的组合根，与 high_precision.cpp 的边界一致。

#include <memory>
#include <vector>

#include "pano/assembly/machine.hpp"
#include "pano/recipes/studio1211/oq101_bindings.hpp"
#include "pano/recipes/studio1211/oq101_configuration.hpp"
#include "pano/recipes/studio1211/oq101_graph.hpp"

namespace pano::assembly {

inline constexpr const char* kTraditionalHostFlow = "traditional.host.flow";
inline constexpr StageID kTraditionalFlowStage{30};

Status registerTraditional(Machine& machine);

Result<StageGraph> buildTraditionalChainGraph(
    const recipes::studio1211::Oq101Configuration& configuration,
    recipes::studio1211::Oq101GraphOptions options);

struct TraditionalAttachment {
    StageID stage;
    std::shared_ptr<StageBinding> binding;
};

// compensate=true 复现 dynamic PISFlowAB 的普通曝光补偿。它仍是纯计算，
// 不使用 AI color 模型。
std::vector<TraditionalAttachment> traditionalAttachments(bool compensate);

}  // namespace pano::assembly
