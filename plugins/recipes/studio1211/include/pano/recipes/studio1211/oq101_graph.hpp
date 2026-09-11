#pragma once

// OQ101 Main10 这条配方向运行时声明的 **stage 图**。
//
// 配方在这里说的是「我需要什么能力、每一步产出什么图像」，**不说用哪个
// provider、哪块设备**——那是 `PlanCompiler` 在合法候选里选的事。这条分界是
// 整套架构的支点：策略（偏好、禁用、拒绝主机搬运）只有在"实现由编译器选"的
// 前提下才谈得上。
//
// ## 三种能力，不是一种
//
// 投影与圆柱走 `computeProviding`（配方的 kernel），AI 重叠走
// `inferenceProviding`。**都不是 `imageProcessing`**——那个协议描述的是固定功能
// 2D（resize / crop / copy / rotate），它自己的注释就写着要把全景投影与任意
// warp 如实拒掉。把配方 kernel 声明成 imageProcessing，诚实的实现会拒绝它，
// 不诚实的实现会拿一个"差不多"的操作顶上。
//
// ## 三个图像 stage，不是四步
//
// 一帧里有四个逻辑步骤，但 **rolling 网格与 EIS 矩阵那一步不产图像**：它算的是
// 后面三步要用的参数。v1 的 StageGraph 是一条图像 stage 的线性链，所以那一步不
// 出现在这里，由调用方在提交帧之前算好。
//
//   1. PanoRect —— 两眼投影到 seam 尺寸的 BGRA8，**一次出两张 MRT**
//      （`outputCount = 2`）；
//   2. AI seam —— 在 seam 上做重叠推理，输出同尺寸 BGRA8；
//   3. Cylinder + GlobalRotation —— 出最终的 RGBA16Float 全景。
//
// ## 尺寸全部来自已解析的配置
//
// 不在这里再算一遍几何：`Oq101Configuration` 是
// `resolveOq101Configuration()` 的产物，那一层已经把互相咬合的尺寸校验过。
// 这里再推导一次就等于给同一组约束留了两个可以分叉的实现。

#include "pano/recipes/studio1211/oq101_configuration.hpp"
#include "pano/runtime/plan_compiler.hpp"

namespace pano::recipes::studio1211 {

// 三个 stage 的稳定标识。它们会出现在诊断与 ExecutionPlan 里，所以是契约的
// 一部分，不要重排或改名。
inline constexpr StageID kOq101PanoRectStage{1};
inline constexpr StageID kOq101SeamStage{2};
inline constexpr StageID kOq101CylinderStage{3};

// 按配置产出 stage 图。
//
// `requireAcceleration` 为真时三个 stage 都标成必须由加速实现承担——用于
// 「严格硬件模式」。它**不是**性能偏好：不满足时编译必须失败，而不是悄悄
// 退到 host 实现。
Result<StageGraph> buildOq101StageGraph(const Oq101Configuration& configuration,
                                        bool requireAcceleration = false);

}  // namespace pano::recipes::studio1211
