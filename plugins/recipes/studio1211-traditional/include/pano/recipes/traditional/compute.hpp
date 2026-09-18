#pragma once

// 传统（PISFlowAB）那条链的 kernel 与 stage 图。
//
// 它与 `studio1211`（AI 重叠）的区别**不只是"换了个估流器"**：融合方式、滤波、
// warp 时的垂直位移限制都不同。所以它是另一条数值链、另一个配方，而不是同一条
// 链上的一个开关。
//
// ## 为什么它链 `Pano::RecipeStudio1211`，而 HighPrecision 不链
//
// 两者的理由是同一条，结论相反：**不要复制被冻结的数值。**
//
// 传统链的接缝那一步**就是** `stitchFlowSeams`——DJI Studio 1.2.11 的 PISFlowAB，
// 它与 AI 那条链共用去眩光、曝光补偿、覆盖扫描、融合的同一批入口，而那些入口
// 是逐位对照过的。再抄一份等于让同一个算法有两个会各自漂移的副本。
//
// HighPrecision 不链它，是因为它的数值链**真的不同**（CoreML 的三个模型），
// 共用不到任何东西。P4 要证明的"新增配方不需要修改导出主流程"由那一边证明；
// 这一边证明的是另一件事：**同一批算法可以被两条不同的链复用，而链本身是独立
// 声明的**——`modules/Runtime`、`modules/Kit`、`modules/Contracts` 都不知道这个
// 配方存在。
//
// ## 只接非 AI 融合模式
//
// 产品 dynamic/PISFlowAB 的默认是 `multibandLowHigh`。它已经由
// `blendWarpedByMode` 路由到已迁移的 host multiband 实现，不调用模型。
// 只有带 `AiColor` 的三种融合依赖 NNColor，传统链必须拒绝它们。

#include <cstdint>
#include <memory>

#include "pano/contracts/interop.hpp"
#include "pano/contracts/media.hpp"
#include "pano/recipes/studio1211/flow_stitch.hpp"
#include "pano/runtime/plan_compiler.hpp"

namespace pano::recipes::traditional {

using pano::recipes::studio1211::BlendMode;

// kernel 名。与 `studio1211.*` / `highprecision.*` 分属三个命名空间。
inline constexpr const char* kFlowSeamKernel = "traditional.flow_seam";

// stage 的稳定标识。它们会出现在诊断与 ExecutionPlan 里，是契约的一部分。
inline constexpr StageID kPanoRectStage{1};
inline constexpr StageID kFlowSeamStage{2};
inline constexpr StageID kCylinderStage{3};

// `kFlowSeamKernel` 的标量参数块。
struct FlowSeamKernelParameters {
    // 默认与 DJI dynamic/PISFlowAB 一致：非 AI multiband。AiColor 模式
    // 如实拒绝，不会因为名字里也有 multiband 就偷偷调模型。
    std::uint32_t blendMode =
        static_cast<std::uint32_t>(BlendMode::multibandLowHigh);
    std::int32_t multibandStep = 2;
    // 0/1。产品默认关。
    std::uint32_t enableSunGlare = 0;
    // 0/1。为 0 时沿用建表时的静态边界，而**这个 kernel 不接受那条路**：
    // 静态边界必须由调用方逐列提供，而参数块里放不下每列一个整数。
    std::uint32_t updateDynamicBoundaries = 1;
    std::uint32_t compensate = 0;
};

// host 域上的传统接缝 kernel。
//
//   images[0]  upper seam（slave / Camera01），4 通道 8 位带 alpha
//   images[1]  lower seam（master / Camera00），同尺寸同格式
//   outputs[0] 拼好的 seam，与输入同描述
//
// ## 它有跨帧状态，因此**一个会话一个实例**
//
// `PisTemporalState` 住在这里。注册表发的是共享实例，所以组合层必须为每个会话
// 构造一个——两路共用会把两条流的历史混在一起，而那不会报错，只会让接缝在某几帧
// 上跳。
class TraditionalHostCompute : public ComputeProviding {
public:
    TraditionalHostCompute(std::shared_ptr<ResourceAccess> access,
                           ResourceDomainID domain,
                           std::shared_ptr<studio1211::FlowSeamBlending> blend = {})
        : access_(std::move(access)), domain_(domain), blend_(std::move(blend)) {}

    bool supports(const ComputeRequest& request) const override;
    // 见上：这个实现有跨帧状态。注册表据此拒绝把它当共享实例注册。
    bool requiresPerSessionInstance() const noexcept override { return true; }
    Result<std::vector<ResourceLease>> submit(
        const ComputeRequest& request, std::span<const ImageSurface> images,
        std::span<const BufferSurface> buffers,
        std::span<const std::byte> parameters,
        std::span<WritableLease> outputs) override;

    std::size_t dispatchCount() const noexcept { return dispatches_; }
    // seek 或几何变化之后必须调用：时序历史属于上一段。
    void reset() noexcept;

protected:
    virtual Result<studio1211::FlowSeamStitchResult> stitch(
        platforms::host::ImageSpan upper, platforms::host::ImageSpan lower,
        const studio1211::FlowStitchOptions& options,
        std::span<const ImageSurface>) {
        return studio1211::stitchFlowSeams(upper, lower, options);
    }

private:
    std::shared_ptr<ResourceAccess> access_;
    ResourceDomainID domain_;
    studio1211::PisTemporalState temporal_;
    std::shared_ptr<studio1211::FlowSeamBlending> blend_;
    std::size_t dispatches_ = 0;
};

// 传统链的 stage 图。
//
// 三步：投影 → 传统接缝 → 圆柱。投影与圆柱用的是 `studio1211.*` 的 kernel
// ——**同一个投影**，没有理由声明成另一个名字；换个名字只会逼 provider 认两个
// 名字做同一件事。中间那一步是这条链独有的。
Result<StageGraph> buildTraditionalStageGraph(std::uint32_t seamWidth,
                                              std::uint32_t seamHeight,
                                              std::uint32_t outputWidth,
                                              std::uint32_t outputHeight,
                                              bool requireAcceleration = false);

}  // namespace pano::recipes::traditional
