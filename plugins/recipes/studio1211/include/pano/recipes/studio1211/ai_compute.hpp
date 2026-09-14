#pragma once
#include "pano/recipes/studio1211/ai_images.hpp"

// AI 重叠这一步的三个 kernel。
//
// 它在 stage 图上原本是**一个** `inferenceProviding` 的 stage，而那是一处已知
// 的粗粒度：真实的 AI seam 是「降采样 → 模型 → 后处理 + 合成」，只有中间那段
// 是推理。合成一个 stage 的后果不是"看起来简单"，是**编不出计划**——那一步
// 没有探针可写，因为"seam 尺寸 BGRA8 进、seam 尺寸 BGRA8 出"没有任何推理
// provider 能满足，而模型要的是 960×96 进、480×48 的两张流场出。
//
// 拆成四个 stage 之后每一步都有真实的形状：
//
//   ai.prepare   compute    2×seam BGRA8            → 2×960×96 RGBA8
//   ai.motion    compute    2×960×96 RGBA8          → 2×网格 RGBA8
//   ai.model     inference  2×960×96 RGBA8          → 2×480×48 rg/float32
//   ai.compose   compute    2×seam + 2×motion + 2×流场 → 1×seam BGRA8
//
// ## 为什么 motion 单独一步
//
// motion 图完全由 model 图决定（同一个 5×5 Gaussian、换一个目标尺寸），但它的
// **尺寸不同**。`StageRequirement` 是一个输出描述符加一个数量，表达不了"这一步
// 产出两种尺寸的四张图"，所以它只能是另一步。这不是将就：motion 本来就只在
// 时序滤波里被读，与模型输入是两件事。
//
// ## 这个 provider 有跨帧状态，因此**一个会话一个实例**
//
// 时序滤波的历史与动态接缝的帧间约束都住在这里。注册表发的是共享实例，所以
// 组合层必须为每个会话构造一个——两路共用会把两条流的历史混在一起，而那不会
// 报错，只会让接缝在某几帧上跳。`Studio1211HostCompute` 保持无状态，正是为了
// 不把这件事传染给它。

#include <cstdint>
#include <memory>

#include "pano/contracts/interop.hpp"
#include "pano/contracts/media.hpp"
#include "pano/recipes/studio1211/ai_compensation.hpp"
#include "pano/recipes/studio1211/ai_flow.hpp"
#include "pano/recipes/studio1211/ai_stitch.hpp"

namespace pano::recipes::studio1211 {

inline constexpr const char* kAiPrepareKernel = "studio1211.ai_prepare";
inline constexpr const char* kAiMotionKernel = "studio1211.ai_motion";
inline constexpr const char* kAiComposeKernel = "studio1211.ai_compose";

struct AiPrepareKernelParameters {
    // 对应默认关闭的 FilterBgraShader alpha 边界开关。0/1，别的值拒绝——
    // "非零即真"会让一个写错的字段悄悄开启一个产品默认关着的行为。
    std::uint32_t filterVerticalAlphaEdges = 0;
};

struct AiComposeKernelParameters {
    // 产品网格，也就是 motion 图与方向流被裁到的那个网格。
    std::uint32_t motionWidth = 0;
    std::uint32_t motionHeight = 0;
    std::uint32_t applyProductFilter = 1;
    std::uint32_t applyWrapEdgeProcess = 1;
    std::uint32_t filterVerticalAlphaEdges = 0;
    // 为 0 时不做时序滤波，两张 motion 图也不会被读。
    std::uint32_t useTemporal = 1;
    float seamInnerRatio = 0.1F;
    // 走产品那条逐列 CPST 补偿。0/1，别的值拒绝。
    //
    // 为 1 时这一步多做一件事：**一次补偿分析**，它的参数那一半用在融合里，
    // 七张表那一半交给柱面那一步（`CompensationTableExchange`）。为 0 时融合是
    // 不带补偿的纯接缝混合——那是没有颜色调整的那条链，不是"省一步"。
    // **帧号不在这里。** 七张表按整个 `FrameID` 交接，而那由 ai.compose 的绑定
    // 在 `expect()` 里声明——参数块里塞一个 64 位序号只能表达身份的三分之一，
    // seek 之后的第 5 帧与上一段的第 5 帧会看起来是同一帧。
    std::uint32_t columnCompensation = 0;
};

class Studio1211AiCompute : public ComputeProviding {
public:
    // `useLsc` 只改边缘补偿求解器的一个开关（参考实现每帧传的 `use_lsc`），
    // 在一个片段里不变，所以它在这里而不是在每帧参数里。
    // `statistics` 是补偿统计量前置的口：为空时用主机那一份（MPS）。板子上要
    // 注入 GLES 那一份——那次模糊是平台事实，见 `AiCompensationStatistics`。
    explicit Studio1211AiCompute(
        std::shared_ptr<ResourceAccess> access, ResourceDomainID domain,
        bool useLsc = false,
        std::shared_ptr<AiCompensationStatistics> statistics = nullptr,
        std::shared_ptr<AiImageProcessing> images = nullptr)
        : access_(std::move(access)),
          domain_(domain),
          images_(std::move(images)),
          compensation_(useLsc, 0, std::move(statistics)),
          tables_(std::make_shared<CompensationTableExchange>()) {}

    bool supports(const ComputeRequest& request) const override;
    // 见上：这个实现有跨帧状态。注册表据此拒绝把它当共享实例注册。
    bool requiresPerSessionInstance() const noexcept override { return true; }
    Result<std::vector<ResourceLease>> submit(
        const ComputeRequest& request, std::span<const ImageSurface> images,
        std::span<const BufferSurface> buffers,
        std::span<const std::byte> parameters,
        std::span<WritableLease> outputs) override;

    std::size_t dispatchCount() const noexcept { return dispatches_; }
    // 本帧七张表的交接口。**这个实例自己的那一份**——它每会话一个，所以宿主必须
    // 从会话自己的那个实例上取，交给同一个会话的 `Oq101BindingResources`。
    // 两个会话共用一份会让一条流拿到另一条流的表，而那不会报错。
    const std::shared_ptr<CompensationTableExchange>& compensationTables()
        const noexcept {
        return tables_;
    }
    std::size_t compensationFrameCount() const noexcept {
        return compensation_.frameCount();
    }
    // seek 或几何变化之后必须调用：时序历史与接缝的帧间约束都属于上一段。
    void reset();

protected:
    Result<std::vector<ResourceLease>> submitPrepare(
        const ComputeRequest& request, std::span<const ImageSurface> images,
        std::span<const std::byte> parameters,
        std::span<WritableLease> outputs);
    Result<std::vector<ResourceLease>> submitMotion(
        const ComputeRequest& request, std::span<const ImageSurface> images,
        std::span<WritableLease> outputs);
    Result<std::vector<ResourceLease>> submitCompose(
        const ComputeRequest& request, std::span<const ImageSurface> images,
        std::span<const std::byte> parameters,
        std::span<WritableLease> outputs);

    std::shared_ptr<ResourceAccess> access_;
    ResourceDomainID domain_;
    std::shared_ptr<AiImageProcessing> images_;
    AiCompensationSession compensation_;
    std::shared_ptr<CompensationTableExchange> tables_;
    AiTemporalState temporal_;
    DynamicSeamFinder seamFinder_;
    std::size_t dispatches_ = 0;
};

}  // namespace pano::recipes::studio1211
