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
// ## 逐列颜色补偿在 warp 与 blend 之间
//
// 旧实现的高精度那条路是 stepA → 分析 → 两路各自纠正 → stepB，并把同一次分析的
// 七张表交给 Cylinder（`stitchWithCompensationParameters`）。这条链逐条对应：
// warp → `studio1211.compensate_pair` → blend，七张表经
// `CompensationTableExchange` 交给 Cylinder。
//
// 开关是 `Oq101GraphOptions::colorAdjust`，与 ordinary 那条链**同一个**开关：为假
// 时补偿那一步不进图、绑定也不挂，柱面走不带 CPST 的那个变体。两个开关会让"合成
// 做了补偿但柱面不认"或者反过来，而两种都不报错。

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include "pano/assembly/machine.hpp"
#include "pano/kit/session.hpp"
#include "pano/platforms/apple/coreml.hpp"
#include "pano/recipes/studio1211/oq101_bindings.hpp"
#include "pano/recipes/studio1211/oq101_configuration.hpp"
#include "pano/recipes/studio1211/oq101_graph.hpp"

namespace pano::assembly {

// provider 的注册名。进冻结的计划，所以改名是一次契约变更。
inline constexpr const char* kHighPrecisionModels = "highprecision.coreml.models";

// 组合链里那两步的 StageID。见抬头：**与配方里的号不同**。
inline constexpr StageID kHighPrecisionWarpStage{20};
inline constexpr StageID kHighPrecisionBlendStage{21};
// 补偿那一步。**只在 `colorAdjust` 为真时进图**，见抬头。
inline constexpr StageID kHighPrecisionCompensateStage{22};

struct HighPrecisionAssets {
    // 含 NNBackbone / NNFlow / PostProcesser 三套包的目录
    // （`ml_fis.framework/Resources/model`）。空串表示不登记。
    std::string modelRoot;
    // 重叠带的几何。必须是 PostProcesser 三套包之一（384×3840 / 600×6000 /
    // 768×7680 对应的带尺寸），否则登记时如实失败——补一次缩放会让模型吃到它
    // 没被训练过的几何。
    std::size_t bandWidth = 0;
    std::size_t bandHeight = 0;
    bool metalPreparation = true;
    bool metalTensorIO = true;
    bool overlapModelPreparation = true;
    bool gatherFlowResamples = false; // Experimental, changes recurrent model numerics.
    bool nativeMetalPost = false; // Experimental numerical alternative to Core ML postprocessing.
    // NNFlow 可独立选设备；不同策略可能改变浮点结果。Backbone 保持 all。
    platforms::apple::CoreMlComputeUnits flowUnits = platforms::apple::CoreMlComputeUnits::all;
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
// fuseMetalPost requires colorAdjust and a native Metal inference registration.
// Pass the same value to attachments and attachHighPrecisionCompensation; the
// fused graph uses an explicit compensated-blend model, never plain Blend.
Result<StageGraph> buildHighPrecisionChainGraph(
    const recipes::studio1211::Oq101Configuration& configuration,
    recipes::studio1211::Oq101GraphOptions options, bool fuseMetalPost = false);

// warp 与 blend 的绑定。
//
// studio1211 那几步的绑定仍然由 `Oq101Bindings::create` 给，**`seamStage` 要传
// `kHighPrecisionBlendStage`**：那是 Cylinder 的上游。
struct HighPrecisionAttachment {
    StageID stage;
    std::shared_ptr<StageBinding> binding;
};
// `exchange` 为空时这条链不做补偿：补偿那一步的绑定不挂，而 blend 直接接 warp。
// **必须与图一致**（同一个 `colorAdjust`）：不一致时挂绑定或者第一帧会如实失败。
// With fuseMetalPost, Blend binds the warped pair and expects the table exchange
// itself; no separate compensation-stage binding is installed.
std::vector<HighPrecisionAttachment> highPrecisionAttachments(
    std::shared_ptr<recipes::studio1211::CompensationTableExchange> exchange =
        nullptr, bool fuseMetalPost = false);

// 把补偿那一步的七张表交接口接到柱面的绑定资源上。
//
// 与 `attachOq101Compensation` 是同一件事的两条链版本：**每会话一个**的 provider
// 要从会话自己的注册表里按名字取，而不是从机器的注册表——后者拿到的是计划编译用的
// 那个样板实例，它的历史与这条流无关。
// 会话里那份补偿交接口。绑定与柱面要拿到**同一个**对象，所以两处都从这里取。
std::shared_ptr<recipes::studio1211::CompensationTableExchange>
highPrecisionCompensationExchange(const PanoramaSession& session);

Status attachHighPrecisionCompensation(
    Machine& machine, BackendDeviceID device, const PanoramaSession& session,
    recipes::studio1211::Oq101BindingResources& resources, bool fuseMetalPost = false);

}  // namespace pano::assembly
