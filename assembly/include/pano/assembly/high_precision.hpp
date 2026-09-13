#pragma once

// HighPrecision 那条产品链的组合根：**两个配方拼成一条链**。
//
// ## 为什么它在这里，而不在任何一个配方里
//
// 这条链的六步分属两个配方：解码、PanoRect、Cylinder、全局旋转、编码是
// `studio1211` 的，而中间的 warp 与 blend 是 `highprecision` 的。两个配方**互不
// 依赖**（`plugins/recipes/studio1211-highprecision/CMakeLists.txt` 的抬头写着它
// 不链 `Pano::RecipeStudio1211`，因为 P4 要证明的正是"新增配方不需要动别人"），
// 所以谁都不能自己搭出这条链。组合根是唯一允许同时依赖两者的地方。
//
// 配方那一侧为此只多了一个开关：`Oq101GraphOptions::externalSeam` —— "重叠带从
// 外面来"。它**不知道**谁来填那个洞。
//
// ## StageID 要重排，因为两个配方各自从 1 开始编号
//
// `highprecision` 的 warp/blend 是 10/11，而 `studio1211` 的 10/11 是 P010 打包与
// 全局旋转。**号是按图给的、绑定按号挂**，所以组合的时候必须换一套号；换号的地方
// 只有这里一处，两个配方各自的号都没动。
//
// ## 这一版还没有的：逐列颜色补偿
//
// 旧实现的高精度那条路在 warp 之后、blend 之前施加光度补偿
// （`stitchWithCompensationParameters`），并把同一组增益交给 Cylinder。这条链现在
// 走的是不带补偿的那一条（旧实现里对应 `stitch()`）。**这是一处已知的缺件，不是
// 一个可以忽略的细节**：成片上它表现为接缝两侧的亮度不连续。记在
// ROADMAP 的 P4，而不是留在代码里让人以后从行为上发现。

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include "pano/assembly/machine.hpp"
#include "pano/recipes/studio1211/oq101_bindings.hpp"
#include "pano/recipes/studio1211/oq101_configuration.hpp"
#include "pano/recipes/studio1211/oq101_graph.hpp"

namespace pano::assembly {

// provider 的注册名。进冻结的计划，所以改名是一次契约变更。
inline constexpr const char* kHighPrecisionModels = "highprecision.coreml.models";

// 组合链里那两步的 StageID。见抬头：**与配方里的号不同**。
inline constexpr StageID kHighPrecisionWarpStage{20};
inline constexpr StageID kHighPrecisionBlendStage{21};

struct HighPrecisionAssets {
    // 含 NNBackbone / NNFlow / PostProcesser 三套包的目录
    // （`ml_fis.framework/Resources/model`）。空串表示不登记。
    std::string modelRoot;
    // 重叠带的几何。必须是 PostProcesser 三套包之一（384×3840 / 600×6000 /
    // 768×7680 对应的带尺寸），否则登记时如实失败——补一次缩放会让模型吃到它
    // 没被训练过的几何。
    std::size_t bandWidth = 0;
    std::size_t bandHeight = 0;
};

// 登记 HighPrecision 的推理 provider（warp 与 blend 由同一个实例提供）。
//
// **走 `addPerSession`**：它有跨帧状态（三帧特征历史、warp 留给 blend 的遮罩），
// `ProviderRegistry::add` 会拒绝它，而那正是想要的。
Status registerHighPrecision(Machine& machine, const HighPrecisionAssets& assets);

// 组合后的 stage 图。
//
// `options` 里的 `externalSeam` 由这里设置，调用方给什么都会被覆盖——那是这条链
// 的定义，不是一个选项。
Result<StageGraph> buildHighPrecisionChainGraph(
    const recipes::studio1211::Oq101Configuration& configuration,
    recipes::studio1211::Oq101GraphOptions options);

// warp 与 blend 的绑定。
//
// studio1211 那几步的绑定仍然由 `Oq101Bindings::create` 给，**`seamStage` 要传
// `kHighPrecisionBlendStage`**：那是 Cylinder 的上游。
struct HighPrecisionAttachment {
    StageID stage;
    std::shared_ptr<StageBinding> binding;
};
std::vector<HighPrecisionAttachment> highPrecisionAttachments();

}  // namespace pano::assembly
