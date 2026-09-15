#pragma once
#include <functional>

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
#include <memory>
#include <optional>

#include "pano/core/identifiers.hpp"
#include "pano/core/result.hpp"
#include "pano/platforms/host/compensation_prepare.hpp"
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
// 补偿统计量的**前置**：裁剪 + 缩到 DSP 网格 + 一次 σ=1.5 高斯。
//
// **它是一个口，因为那次模糊是平台事实。** Apple 那条产品用 MPS（四抽头线性采样
// 近似十一抽头核，中间落在 RGBA16Float 上），RK3588 那条用 GLSL 的 5×5 显式核。
// 两者是**不同的滤波器**，不是同一个滤波器的不同舍入——真素材上 40% 的字节不同、
// 最大步数 94（`sdk.gles_host_divergence` 把这一条钉着）。而这张模糊图是逐列增益
// 求解的输入，增益按列平滑，所以差异在成片上是整幅的低频偏色：板子上与旧实现的
// 残差（亮度 ~36 dB）主要就是它。
//
// 做成口而不是一个开关：**哪一份是产品，由这台机器上的 GPU 决定**，而那件事
// `Machine::probe()` 已经回答了。写成参数块里的布尔就等于让调用方声明"我在对哪个
// 旧实现"，那个值在计划里没有来源。
//
// 缩放那一步两边**逐位相同**（同一条定点规则），所以只有模糊需要分平台。
struct AiCompensationPreparedViews {
    std::array<platforms::host::ImageSpan, 2> statistics;
    std::shared_ptr<void> owner;
};
// A resident prepareAnalysis may populate only statistics descriptors and owner.
// In that case collected.collectColor supplies pixel work; data remains null.
// prepare/prepareViews continue to return materialized, readable host views.
struct AiCompensationAnalysisInputs {
    AiCompensationPreparedViews prepared;
    CompensationCollectedStatistics collected;
};
class AiCompensationStatistics : public CompensationPixelStatistics {
  public:
    virtual ~AiCompensationStatistics() = default;

    virtual Result<AiCompensationPreparedViews> prepareViews(platforms::host::ImageSpan a,
                                                             platforms::host::ImageSpan b,
                                                             std::uint32_t top, std::uint32_t roi,
                                                             std::uint32_t w, std::uint32_t h) {
        auto prepared = prepare(a, b, top, roi, w, h);
        if (!prepared)
            return std::move(prepared).error();
        auto owner = std::make_shared<platforms::host::CompensationPreparedImages>(
            std::move(prepared).value());
        return AiCompensationPreparedViews{
            {owner->statistics[0].span(), owner->statistics[1].span()}, owner};
    }

    virtual Result<AiCompensationAnalysisInputs> prepareAnalysis(
        platforms::host::ImageSpan a, platforms::host::ImageSpan b,
        std::uint32_t top,std::uint32_t roi,std::uint32_t w,std::uint32_t h,
        float masked,float valid,float edgeThreshold) {
        auto prepared=prepareViews(a,b,top,roi,w,h);if(!prepared)return std::move(prepared).error();
        auto first=prepared.value().statistics[0],second=prepared.value().statistics[1];
        auto edges=edge(first,second,edgeThreshold);if(!edges)return std::move(edges).error();
        auto hist=histogram(first,second,masked,valid);if(!hist)return std::move(hist).error();
        AiCompensationAnalysisInputs out;out.prepared=std::move(prepared).value();
        out.collected.histogram=std::move(hist).value();out.collected.edge=std::move(edges).value();return out;
    }

    // `top` / `roiHeight` 是源图上的垂直裁剪窗口；`width` / `height` 是 DSP 网格。
    virtual Result<platforms::host::CompensationPreparedImages> prepare(
        const platforms::host::ImageSpan& first,
        const platforms::host::ImageSpan& second, std::uint32_t top,
        std::uint32_t roiHeight, std::uint32_t width, std::uint32_t height) = 0;
};

// 主机那一份：`platforms::host::prepareCompensationImages`，逐位对齐 MPS。
// 不注入别的实现时就是它——Apple 那条产品路径要的正是这一份。
std::shared_ptr<AiCompensationStatistics> hostCompensationStatistics();

// Synchronous preparation hook: geometry and thresholds still come from the
// driver. A backend may finish upstream GPU work together with the reductions.
using AiCompensationPreparation = std::function<Result<AiCompensationAnalysisInputs>(
    std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t, float, float, float)>;

class AiCompensationDriver final : public AiCompensationAnalyzing {
public:
    // `renderWidth` / `renderHeight` 是**对齐 warp 之后那一对**的尺寸，也就是
    // 参考实现 `DjiAiOverlapStitcher::initialize` 收的 rw/rh。
    //
    // `useLsc` 对应参考实现每帧传进来的 `use_lsc`：它只改边缘求解器的
    // `disableBrightnessBoost`。做成构造参数而不是每帧参数，是因为它在一个片段
    // 里不变（由片段的色彩处理选项决定），每帧传一遍就多一个可以分叉的来源。
    // `statistics` 为空时用主机那一份（见 `hostCompensationStatistics`）。
    static Result<AiCompensationDriver> create(
        std::size_t renderWidth, std::size_t renderHeight, bool useLsc = false,
        std::int32_t precedingOverlap = 0,
        std::shared_ptr<AiCompensationStatistics> statistics = nullptr);

    Result<AiCompensationFrame> analyze(
        const platforms::host::ImageSpan& first,
        const platforms::host::ImageSpan& second) override;
    Result<AiCompensationFrame> analyzeWithPreparation(
        const platforms::host::ImageSpan&, const platforms::host::ImageSpan&,
        const AiCompensationPreparation&);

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
                         std::size_t dspWidth, std::size_t dspHeight,
                         std::shared_ptr<AiCompensationStatistics> statistics);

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
    std::shared_ptr<AiCompensationStatistics> statistics_;
};

// 片段级的持有者。**几何在第一帧才知道**：要分析的是裁出 core 之后那一对，而
// core 的高度由两个裁剪比例决定，调用方手里只有整条 seam 的尺寸。所以驱动是第一
// 帧懒建的；之后尺寸变了如实拒绝，而不是悄悄重建——重建会清掉跨帧历史，表现为
// 某一帧的补偿量突变，而画面上那是一次亮度跳变，不是报错。
class AiCompensationSession final : public AiCompensationAnalyzing {
public:
    explicit AiCompensationSession(
        bool useLsc = false, std::int32_t precedingOverlap = 0,
        std::shared_ptr<AiCompensationStatistics> statistics = nullptr)
        : useLsc_(useLsc),
          precedingOverlap_(precedingOverlap),
          statistics_(std::move(statistics)) {}

    Result<AiCompensationFrame> analyze(
        const platforms::host::ImageSpan& first,
        const platforms::host::ImageSpan& second) override;
    Result<AiCompensationFrame> analyzeWithPreparation(
        const platforms::host::ImageSpan&, const platforms::host::ImageSpan&,
        const AiCompensationPreparation&);

    // 清跨帧历史，**保留几何**。seek 之后用它。
    void reset();
    bool ready() const noexcept { return driver_.has_value(); }
    std::size_t frameCount() const noexcept {
        return driver_ ? driver_->frameCount() : 0U;
    }

private:
    std::optional<AiCompensationDriver> driver_;
    bool useLsc_ = false;
    std::int32_t precedingOverlap_ = 0;
    std::shared_ptr<AiCompensationStatistics> statistics_;
};

// 本帧的七张表从 `ai.compose` 交到 `cylinder`：同一个配方内部的一次交接。
//
// 为什么要有它：那七张表是补偿分析的**第二个产物**，而分析发生在 ai.compose
// 那一步（它的融合要用同一次分析的另一半）。柱面那一步要用它们，但它们做不成
// stage 的输出面——七个描述符各不相同，而 `StageRequirement` 是一个描述符加一个
// 数量；而且它们依赖同一帧 PanoRect 的输出，那是执行器一次 `run()` 中途才有的。
//
// **交接必须是可核对的，否则它就是一条静默的侧通道。** 三步各有守卫，而三步
// 恰好就是执行器本来的顺序（绑定 → provider → 下一步的绑定）：
//
//   1. `expect(frame)`：ai.compose 的**绑定**声明本帧是哪一帧，并清掉上一帧
//      没被取走的那一份。帧身份用整个 `FrameID`（clip + epoch + sequence）——
//      只用序号会让 seek 之后的第 5 帧与上一段的第 5 帧看起来是同一帧。
//   2. `publish(tables)`：分析那一步交出七张表。没人声明过本帧时如实拒绝，
//      那说明绑定与 provider 的顺序不对。
//   3. `take(frame)`：柱面那一步取走，**取走即清空**。帧号不符、或者还没交出来
//      时返回空，调用方如实报错，而不是拿上一帧的表（拿上一帧不报错，只会让整幅
//      的颜色补偿慢一帧，运动画面上表现为拖影）。
class CompensationTableExchange {
public:
    void expect(const FrameID& frame) {
        frame_ = frame;
        expecting_ = true;
        tables_.reset();
    }

    Status publish(ColumnCompensationStorage tables) {
        if (!expecting_) {
            return makeError(domain::runtime, ErrorCode::internalError,
                             "没有谁声明过本帧，七张补偿表无处交接");
        }
        tables_ = std::move(tables);
        return success();
    }

    std::optional<ColumnCompensationStorage> take(const FrameID& frame) {
        if (!tables_ || !expecting_ || !(frame_ == frame)) return std::nullopt;
        std::optional<ColumnCompensationStorage> out = std::move(tables_);
        tables_.reset();
        expecting_ = false;
        return out;
    }

    bool expecting() const noexcept { return expecting_; }
    bool pending() const noexcept { return tables_.has_value(); }
    const FrameID& frame() const noexcept { return frame_; }
    void clear() noexcept {
        tables_.reset();
        expecting_ = false;
    }

private:
    std::optional<ColumnCompensationStorage> tables_;
    FrameID frame_;
    bool expecting_ = false;
};

}  // namespace pano::recipes::studio1211
