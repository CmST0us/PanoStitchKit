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
// ## 六个图像 stage
//
// 一帧里还有一个逻辑步骤不在这里：**rolling 网格与 EIS 矩阵那一步不产图像**，
// 它算的是后面几步要用的参数，由调用方在提交帧之前算好。
//
//   1. PanoRect —— 两眼投影到 seam 尺寸的 BGRA8，**一次出两张 MRT**
//      （`outputCount = 2`）；
//   2. AI 降采样 —— 两张 seam → 两张 960×96 的模型输入；
//   3. AI motion —— 两张模型输入 → 两张产品网格上的 motion 图；
//   4. AI 推理 —— 两张模型输入 → 两张 480×48 的流场；
//   5. AI 合成 —— seam + motion + 流场 → 拼好的 seam BGRA8；
//   6. Cylinder + GlobalRotation —— 出最终的 RGBA16Float 全景。
//
// ## 2–5 曾经是一个 stage，而那编不出计划
//
// 它声明成「seam 尺寸 BGRA8 进、seam 尺寸 BGRA8 出」的 `inferenceProviding`，
// 于是**没有探针可写**：模型要的是 960×96 进、480×48 的两张流场出，与那个形状
// 对不上；给它编一个探针就是编一个没有实现者的形状，编译当场失败。没有探针的
// 后果不是"少验一道"，是编译期根本没问过候选能不能做这一步，选中的实现可能
// 一个模型都不认。
//
// 拆开之后每一步都有真实的形状，四步各自的探针都能写，而且**只有中间那一步
// 需要推理能力**——这正是拆分要证明的事：一块只有 NPU 的设备能承担第 4 步而
// 不必假装自己会做降采样。
//
// motion 单独一步是因为它的**尺寸与模型输入不同**，而 `StageRequirement` 是一个
// 输出描述符加一个数量，表达不了"一步产出两种尺寸的四张图"。
//
// ## 尺寸全部来自已解析的配置
//
// 不在这里再算一遍几何：`Oq101Configuration` 是
// `resolveOq101Configuration()` 的产物，那一层已经把互相咬合的尺寸校验过。
// 这里再推导一次就等于给同一组约束留了两个可以分叉的实现。

#include "pano/recipes/studio1211/oq101_configuration.hpp"
#include "pano/runtime/plan_compiler.hpp"

namespace pano::recipes::studio1211 {

// 各 stage 的稳定标识。它们会出现在诊断与 ExecutionPlan 里，所以是契约的
// 一部分，不要重排或改名。
//
// `kOq101SeamStage` 这个号**留给了 AI 推理那一步**，而不是被新号顶掉：它原先
// 指的就是"模型跑在哪儿"，现在仍然是。另外三步取新号。
inline constexpr StageID kOq101PanoRectStage{1};
inline constexpr StageID kOq101SeamStage{2};
inline constexpr StageID kOq101CylinderStage{3};
inline constexpr StageID kOq101AiPrepareStage{4};
inline constexpr StageID kOq101AiMotionStage{5};
inline constexpr StageID kOq101AiComposeStage{6};

// 按配置产出 stage 图。
//
// `requireAcceleration` 为真时每个 stage 都标成必须由加速实现承担——用于
// 「严格硬件模式」。它**不是**性能偏好：不满足时编译必须失败，而不是悄悄
// 退到 host 实现。
// `colorAdjust` 为真时最后一步换成 `studio1211.cylinder_cpst`：多七张逐列补偿
// 表，而 Metal 那条着色器**只有**这一个变体（colorAdjust=0 那条分支在 Metal 上
// 没有对应实现）。所以它同时是"这一步能不能落到 GPU 上"的开关。
//
// 默认为假，与今天一致。**由上层分派决定**——产品按 DEVICE_TYPE 与低级颜色调整
// 的开关选，那不是这一层能判断的事；在这里替它选一个会把一次配置决定藏进配方。
Result<StageGraph> buildOq101StageGraph(const Oq101Configuration& configuration,
                                        bool requireAcceleration = false,
                                        bool colorAdjust = false);

}  // namespace pano::recipes::studio1211
