#pragma once

// AI 路径的 PISFlowAi 光流。
//
// 与传统路径的区别不只是"用不用模型"：融合方式（先按 maxclip 限制反向
// 候选，再按绝对值取强者，而不是简单求平均）、5×5 卷积保留完整二维累加
// 而不拆成两次可分离滤波、以及 warp 时按逐列阈值限制垂直位移，都是这条
// 路径独有的。
//
// 模型推理是**无运行时依赖的 CPU 实现**：不 dlopen 任何厂商库，权重作为
// 提取出来的数据资产随仓库提供。

#include <array>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <memory>
#include <vector>

#include "pano/core/result.hpp"
#include "pano/platforms/host/flow_field.hpp"
#include "pano/platforms/host/image_view.hpp"
#include "pano/recipes/studio1211/optical_flow.hpp"

namespace pano::recipes::studio1211 {

// 模型的固定张量尺寸。
inline constexpr std::size_t kAiFlowInputWidth = 960;
inline constexpr std::size_t kAiFlowInputHeight = 96;
inline constexpr std::size_t kAiFlowOutputWidth = 480;
inline constexpr std::size_t kAiFlowOutputHeight = 48;

// 宿主后处理的产品常量：融合的 maxclip、边界接合的宽度与核，以及
// 阈值计算要求的最小重叠行数。
inline constexpr int kAiFlowFusionMaxClip = 7;
inline constexpr std::size_t kAiFlowEdgeWidth = 10;
inline constexpr std::size_t kAiFlowEdgeKernel = 5;
inline constexpr std::size_t kAiFlowMinimumOverlap = 45;

struct AiModelOutput {
    platforms::host::FlowBuffer firstToSecond;
    platforms::host::FlowBuffer secondToFirst;
};

// nnDownsample 产生的两套纹理：model 是固定 960×96 的模型输入；motion 是
// 从 model 再经同一 5×5 Gaussian 得到的光流网格图，供帧间运动量计算使用。
//
// 四张图统一规范化为物理 RGBA8：让 CPU 模型只处理一种明确布局。BGRA8 输入
// 在这里不保留原物理通道顺序，但逻辑 R/G/B/A 的数值不变。
struct AiPreparedInputs {
    platforms::host::ImageBuffer firstModel;
    platforms::host::ImageBuffer secondModel;
    platforms::host::ImageBuffer firstMotion;
    platforms::host::ImageBuffer secondMotion;
};

// 只有模型输入的那一半。
//
// 拆出来是因为**它与 motion 图属于两个 stage**：motion 完全由 model 图决定
// （同一个 5×5 Gaussian、换一个目标尺寸），所以它不需要原始 seam，只需要上一步
// 的产物。合在一起的话这一步的输出就有了两种尺寸，而 `StageRequirement` 的一个
// 输出描述符 + 一个数量表达不了那件事。
struct AiPreparedModelInputs {
    platforms::host::ImageBuffer firstModel;
    platforms::host::ImageBuffer secondModel;
};

Result<AiPreparedModelInputs> prepareAiFlowModelInputs(
    const platforms::host::ImageSpan& first,
    const platforms::host::ImageSpan& second,
    bool filterVerticalAlphaEdges = false);

// model 图 → motion 图：同一个 5×5 Gaussian，换一个目标尺寸。
Result<platforms::host::ImageBuffer> resampleAiFlowMotion(
    const platforms::host::ImageSpan& modelInput, std::size_t motionWidth,
    std::size_t motionHeight);

// 无运行时依赖的 CPU 推理。两张输入必须同为 960×96 且格式相同，支持
// R8、RGB8、RGBA8 与 BGRA8。四通道输入 alpha 小于 129 时对应 RGB 按有效性
// 规则清零；其余输入按处处有效处理。
Result<AiModelOutput> runAiFlowModel(
    const platforms::host::ImageSpan& first,
    const platforms::host::ImageSpan& second);

// 降采样到模型输入。高度相对 96 大于四倍时先反复二分，末级用固定
// sigma=1.5 的 5×5 核重采样；RGB 参与 Gaussian，alpha 只取中心线性样本
// ——alpha 是有效性标记，模糊它会让边界上出现半有效的像素。
Result<AiPreparedInputs> prepareAiFlowInputs(
    const platforms::host::ImageSpan& first,
    const platforms::host::ImageSpan& second, std::size_t motionWidth,
    std::size_t motionHeight, bool filterVerticalAlphaEdges = false);

// 逐分量融合。先以 maxclip 限制相反方向的候选，再按绝对值选较强的那个：
// 这**不等价**于 (l2r - r2l) / 2。
Result<platforms::host::FlowBuffer> fuseAiFlows(
    const platforms::host::FlowSpan& firstToSecond,
    const platforms::host::FlowSpan& secondToFirst,
    int maxclip = kAiFlowFusionMaxClip);

// 5×5 卷积，每项 0.04，边界夹取。保留完整的 25 次二维累加顺序，
// 不改写成两次可分离滤波——那会换一种舍入。
Result<platforms::host::FlowBuffer> filterAiFlowBox5x5(
    const platforms::host::FlowSpan& source);

// 边界接合：拼接全景左右各 10 列，压平中心接缝带，再用 5×5 reflect-101
// 滤波并写回两端。
Result<platforms::host::FlowBuffer> processAiFlowWrapEdges(
    const platforms::host::FlowSpan& source);

// 逐列的垂直位移上限。第一张图从顶端找无效像素，第二张从底端找。
Result<std::vector<float>> calculateAiFlowThresholds(
    const platforms::host::ImageSpan& first,
    const platforms::host::ImageSpan& second);

// 可复用的时序状态。首帧只缓存两张 motion 图与融合流；后续帧按 RGB 变化
// 与当前垂直流自适应融合。几何变化前必须 reset。
class AiTemporalState {
public:
    struct Impl;

    AiTemporalState();
    ~AiTemporalState();
    AiTemporalState(AiTemporalState&&) noexcept;
    AiTemporalState& operator=(AiTemporalState&&) noexcept;
    AiTemporalState(const AiTemporalState&) = delete;
    AiTemporalState& operator=(const AiTemporalState&) = delete;

    void reset();
    bool initialized() const noexcept;

private:
    std::unique_ptr<Impl> impl_;

    // 单个受控入口，而不是把每个公开函数都声明成 friend——后者的签名一改
    // 就悄悄不再是 friend，编译器只会说"私有成员"。
    friend struct AiTemporalAccess;
};

// 对已融合但尚未做 box/edgeProcess 的流应用时序滤波。
Result<platforms::host::FlowBuffer> applyAiTemporalFilter(
    const platforms::host::ImageSpan& firstMotion,
    const platforms::host::ImageSpan& secondMotion,
    const platforms::host::FlowSpan& currentFusion,
    AiTemporalState* temporalState);

struct AiFlowOptions {
    bool applyProductFilter = true;
    // 产品总会在 box filter 后执行边界接合。仅供数值研究关闭。
    bool applyWrapEdgeProcess = true;
    // 默认关闭的 alpha 边界过滤：开启时第一张图底部 19 行、第二张图顶部
    // 20 行的 alpha 被清零。
    bool filterVerticalAlphaEdges = false;
    // Full-resolution flows are diagnostic copies; rendering uses the grids.
    bool materializeDiagnosticFlows = true;
};

// 宿主结果。modelOutput 是固定的模型网格；*Grid 是产品网格；不带后缀的
// 三张场只是按位移比例换算到输入 seam 尺寸的诊断副本。
struct AiFlowResult {
    AiModelOutput modelOutput;
    platforms::host::FlowBuffer firstToSecondGrid;
    platforms::host::FlowBuffer secondToFirstGrid;
    platforms::host::FlowBuffer alignmentGrid;
    platforms::host::FlowBuffer firstToSecond;
    platforms::host::FlowBuffer secondToFirst;
    platforms::host::FlowBuffer alignment;

    std::size_t computationWidth = 0;
    std::size_t computationHeight = 0;
    float flowScaleW = 1.0F;
    float flowScaleH = 1.0F;

    // 每个输入 X 列的垂直位移上限。
    std::vector<float> flowThresholds;

    // 为真时，便捷 warp 会再次应用 alpha 边界过滤，确保推理、阈值与最终
    // 图像采样用的是同一对输入。
    bool filteredVerticalAlphaEdges = false;
    // Appended to preserve positional aggregate source compatibility.
    std::size_t sourceWidth = 0, sourceHeight = 0;
};

// seam 的宽高比决定的产品网格尺寸，也就是 motion 图与方向流被裁到的那个网格。
//
// 三步拆开之后 prepare 与 compose 都要它：prepare 用它定 motion 尺寸，compose
// 用它裁方向流。**各算各的就等于同一个事实有两份可以分叉的推导**，而分叉的
// 那一刻两边都"看起来对"。
Result<std::pair<std::size_t, std::size_t>> aiFlowComputationSize(
    std::size_t seamWidth, std::size_t seamHeight);

// `estimateAiFlow` 的后半段：拿到模型输出之后的全部后处理（融合 → 时序 →
// 5×5 → 边界接合 → 放大 → 逐列阈值）。
//
// 拆出来的理由不是整洁，是**中间那一步要能落到别的资源域上**：降采样、推理、
// 后处理是三件不同的事，绑在一次函数调用里就只能一起跑在 CPU 上。现在
// `estimateAiFlow` 自己也是这三步的组合，所以两条路不会分叉。
//
// `firstMotion` / `secondMotion` 只在 `temporalState` 非空时被读；它们必须
// 正好在 `aiFlowComputationSize` 给出的网格上，尺寸不符如实拒绝——重采样一下
// "凑合用"会让时序项作用在另一个网格上，而那不会报错。
// Device paths supply only the reduced alpha thresholds; no full image mapping.
Result<AiFlowResult> composeAiFlowWithThresholds(
    std::size_t width, std::size_t height,
    const platforms::host::ImageSpan& firstMotion,
    const platforms::host::ImageSpan& secondMotion,
    const AiModelOutput&, std::vector<float> thresholds,
    AiFlowOptions, AiTemporalState*);

Result<AiFlowResult> composeAiFlow(
    const platforms::host::ImageSpan& firstSeam,
    const platforms::host::ImageSpan& secondSeam,
    const platforms::host::ImageSpan& firstMotion,
    const platforms::host::ImageSpan& secondMotion,
    const AiModelOutput& modelOutput, AiFlowOptions options = {},
    AiTemporalState* temporalState = nullptr);

// 便捷入口：把两张同尺寸 seam 图半像素线性缩放到模型输入，执行推理，
// 再把结果恢复到原尺寸。已经准备好固定张量时应直接调用 runAiFlowModel
// ——重复缩放会引入额外舍入，也让数值对照更难做。
Result<AiFlowResult> estimateAiFlow(
    const platforms::host::ImageSpan& firstSeam,
    const platforms::host::ImageSpan& secondSeam, AiFlowOptions options = {},
    AiTemporalState* temporalState = nullptr);

// AI 专用 warp：按 flowThresholds 分别限制上/下图的垂直位移，并保留
// 像素中心、右边界单次环绕与 Y 越界透明的规则。
Result<FlowWarpedPair> warpAiFlowAlignedPair(
    const platforms::host::ImageSpan& upper,
    const platforms::host::ImageSpan& lower,
    const platforms::host::FlowSpan& alignment,
    const std::vector<float>& flowThresholds, FlowWarpOptions options = {});

// 便捷重载：使用 estimateAiFlow 的 alignment 与逐列阈值。
Result<FlowWarpedPair> warpAiFlowAlignedPair(
    const platforms::host::ImageSpan& upper,
    const platforms::host::ImageSpan& lower, const AiFlowResult& flow);

}  // namespace pano::recipes::studio1211
