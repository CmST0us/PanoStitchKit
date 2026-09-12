#pragma once

// AI 重叠那一帧的补偿分析：**一次分析，两个产物**。
//
// 这是 P5 里"七张逐列补偿表由谁算、怎么进到柱面那一步"这个问题的答案，而答案
// 来自参考实现的形状，不是新发明的编排：
//
//   1.2.11 的 `DjiAiOverlapStitcher::process` 里，AI 对齐 warp 之后紧接着是
//   `updateWarpedMaskBoundaries(a, b, 0.99)`，然后 `processAndBlend(...)`——
//   而 `processAndBlend` 先做**一次**补偿分析（常规 CPST + 边缘两条），再用
//   分析出来的参数**在融合循环里**做补偿。那一次分析的产物有两份：
//
//     * `parameters`（逐行 alpha、逐列交错增益、边缘增益）→ 喂补偿融合；
//     * `cylinder_cpst`（七张表）→ 喂柱面那一步的 `cylinder_cpst` kernel。
//
// 所以七张表**不是**某个 stage 的输出面，而是这一次分析的第二个产物。这条结论
// 让 ROADMAP 里记的那四个"各有代价"的选项都不必选：不需要侧通道把 stage 的输出
// 偷出来，不需要两趟计划，不需要用上一帧的统计，也不需要给 `StageRequirement`
// 加一种多描述符输出。
//
// ## 为什么两条分析必须在同一个对象里
//
// 两条分析各有**跨帧历史**，而参考实现要求两份历史的首帧标志一致
// （`analyzeDjiAiCompensationSeams` 里那条 `ordinary_state.first_frame !=
// edge_state.first_frame` 的拒绝）。分开放会让其中一条被重置而另一条没有，
// 那不会报错，只会让某几帧的补偿量来自两份不同的历史。这里用帧计数表达同一条
// 约束——它比布尔更强，两条错开任意多帧都会被拦住。
//
// ## 输入是**对齐 warp 之后、未校正的**那一对
//
// 不是原始鱼眼，也不是补偿之后的图。参考实现在那两行里写得很清楚
// （"on the uncorrected warped images. Compensation analysis does not modify
// them."）。喂补偿之后的图会让增益在时域上自乘，画面逐帧变暗。

#include <cstddef>
#include <cstdint>

#include "pano/core/result.hpp"
#include "pano/platforms/host/image_view.hpp"
#include "pano/platforms/host/photometric.hpp"
#include "pano/recipes/studio1211/compensation_pipeline.hpp"
#include "pano/recipes/studio1211/edge_compensation.hpp"

namespace pano::recipes::studio1211 {

// 一帧分析的两个产物。见抬头：它们来自同一次分析。
struct AiCompensationFrame {
    // 补偿融合用。三组缓冲的长度分别是 height、width×4、width×3。
    platforms::host::AiCompensation parameters;
    // 柱面 CPST 的七张表用。`view()` 出来的 span 指向它自己持有的数组。
    ColumnCompensationStorage tables;
};

// 拼接编排通过它拿到本帧的补偿，而不是自己去认识驱动。
//
// 单独抽出来是因为**分析的输入只在编排内部存在**：要分析的是对齐 warp 之后的
// 那一对，而那一对是 `stitchAiFlowSeamsWithFlow` 中途才有的。调用方没法预先算好
// 递进来。有了这个口，用例也能塞一份写死的补偿进去，单独验"融合真的走了补偿
// 那一条"，不必把整条统计链搬进夹具。
class AiCompensationAnalyzing {
public:
    virtual ~AiCompensationAnalyzing() = default;

    virtual Result<AiCompensationFrame> analyze(
        const platforms::host::ImageSpan& first,
        const platforms::host::ImageSpan& second) = 0;
};

// 一个片段一份。两条分析的历史都住在这里。
class AiCompensationDriver final : public AiCompensationAnalyzing {
public:
    // `renderWidth` / `renderHeight` 是**对齐 warp 之后那一对**的尺寸，也就是
    // 参考实现 `DjiAiOverlapStitcher::initialize` 收的 rw/rh。
    //
    // `useLsc` 对应参考实现每帧传进来的 `use_lsc`：它只改边缘求解器的
    // `disableBrightnessBoost`。做成构造参数而不是每帧参数，是因为它在一个片段
    // 里不变（由片段的色彩处理选项决定），每帧传一遍就多一个可以分叉的来源。
    static Result<AiCompensationDriver> create(std::size_t renderWidth,
                                               std::size_t renderHeight,
                                               bool useLsc = false,
                                               std::int32_t precedingOverlap = 0);

    Result<AiCompensationFrame> analyze(
        const platforms::host::ImageSpan& first,
        const platforms::host::ImageSpan& second) override;

    // 等价于重建：两条历史一起清掉。seek 与几何变化之后必须调用。
    void reset();

    std::size_t frameCount() const noexcept { return frames_; }
    // 重叠区在源图上的垂直窗口高度。诊断与对照用。
    std::uint32_t roiHeight() const noexcept { return roiHeight_; }
    std::size_t statisticsWidth() const noexcept { return dspWidth_; }
    std::size_t statisticsHeight() const noexcept { return dspHeight_; }

private:
    AiCompensationDriver(CompensationFrameDriver ordinary,
                         EdgeInitialization edge, std::size_t renderWidth,
                         std::size_t renderHeight, std::uint32_t roiHeight,
                         std::size_t dspWidth, std::size_t dspHeight);

    CompensationFrameDriver ordinary_;
    EdgeFrameState edgeState_;
    EdgeFrameOptions edgeOptions_;
    EdgeFrameState initialEdgeState_;
    float edgeThreshold_ = 0.08F;
    std::size_t renderWidth_ = 0;
    std::size_t renderHeight_ = 0;
    std::uint32_t roiHeight_ = 0;
    std::size_t dspWidth_ = 0;
    std::size_t dspHeight_ = 0;
    std::size_t frames_ = 0;
};

}  // namespace pano::recipes::studio1211
