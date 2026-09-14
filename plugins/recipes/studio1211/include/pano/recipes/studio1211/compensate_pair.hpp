#pragma once

// 对**已经对齐的一对**施加光度补偿：分析一次、两路各自输出、七张表交给柱面。
//
// ## 为什么它是单独一步，而 ordinary 那条链里不是
//
// ordinary 的 `studio1211.ai_compose` 一步里同时做 warp、覆盖扫描、补偿分析与
// 补偿融合——那是参考实现的形状，中间那一对只在它内部存在。高精度那条链不一样：
// 对齐由**另一个配方**的 warp 完成（Core ML 的 PostProcesser），而融合由它的
// blend 完成，补偿要发生在两者之间。于是那一对在这里是真的 stage 边界上的两张面，
// 补偿因此能、也必须成为独立一步。
//
// 旧实现的同一条路是 `DjiHighPrecisionPipeline::stitchWithCompensationParameters`：
// stepA → 分析 → **两路各自纠正** → stepB，并把同一次分析的七张表交给柱面。这里
// 逐条对应，包括那个值：`correctCompensation(..., device = 2)`
// （`keepTranslucent`，旧实现写的是字面量 2）。
//
// ## 它带跨帧状态
//
// 补偿的两条历史（ordinary 与边缘）住在 `AiCompensationSession` 里，所以
// `requiresPerSessionInstance()` 为真——注册表会拒绝把它当共享实例注册，而那正是
// 要的：两条流共用一份会让两段历史混在一起，不报错，只在某几帧上表现成亮度跳一下。
//
// ## 七张表的交接与 ordinary 那条链共用同一个口
//
// `CompensationTableExchange`：绑定 `expect(frame)`、这一步 `publish(tables)`、
// 柱面 `take(frame)`。三步的顺序就是执行器本来的顺序。**这一步不认识柱面**。

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <vector>

#include "pano/contracts/interop.hpp"
#include "pano/contracts/media.hpp"
#include "pano/recipes/studio1211/ai_compensation.hpp"

namespace pano::recipes::studio1211 {

// kernel 名。两张带 alpha 的 8 位图进、两张同规格的图出，没有参数字节。
//
// **没有参数字节**是刻意的：采样策略在这条路上是参考实现写死的 2，而输出尺寸就在
// 输出描述里。再传一遍就是给同一件事留两份可以分叉的事实。
inline constexpr const char* kCompensatePairKernel =
    "studio1211.compensate_pair";

using PairCorrection = std::function<Result<std::array<platforms::host::ImageBuffer, 2>>(
    platforms::host::ImageSpan, platforms::host::ImageSpan,
    const platforms::host::AiCompensation&)>;

using PairCorrectionInto = std::function<Status(
    platforms::host::ImageSpan, platforms::host::ImageSpan,
    const platforms::host::AiCompensation&,
    const std::array<std::span<std::uint8_t>, 2>&, const std::array<std::size_t, 2>&)>;

class Studio1211PairCompensation : public ComputeProviding {
public:
    // `useLsc` 与 `statistics` 的含义与 `Studio1211AiCompute` 完全一致：前者只改
    // 边缘求解器的一个开关，后者是补偿统计量前置的口（为空时用主机那一份，
    // 逐位对齐 MPS；板子上要注入 GLES 那一份，因为那次 σ=1.5 模糊是平台事实）。
    // correction 为空时使用主机校正；注入实现须保持 keepTranslucent 数值契约。
    explicit Studio1211PairCompensation(
        std::shared_ptr<ResourceAccess> access, ResourceDomainID domain,
        bool useLsc = false,
        std::shared_ptr<AiCompensationStatistics> statistics = nullptr,
        PairCorrection correction = {}, PairCorrectionInto correctionInto = {});

    bool supports(const ComputeRequest& request) const override;
    // 见抬头：补偿的两条历史在这里面。
    bool requiresPerSessionInstance() const noexcept override { return true; }
    Result<std::vector<ResourceLease>> submit(
        const ComputeRequest& request, std::span<const ImageSurface> images,
        std::span<const BufferSurface> buffers,
        std::span<const std::byte> parameters,
        std::span<WritableLease> outputs) override;

    // 七张表的交接口。柱面那一步的绑定要拿到**同一个**对象。
    const std::shared_ptr<CompensationTableExchange>& compensationTables()
        const noexcept {
        return tables_;
    }
    std::size_t compensationFrameCount() const noexcept;
    // seek 或几何变化之后必须调用。
    void reset();
    // Same analysis/history/table exchange used by submit. The assembly may
    // consume the gains in a fused correction+blend stage instead of publishing
    // two corrected intermediate surfaces. Caller must expect the current frame.
    Result<platforms::host::AiCompensation> analyzePair(
        platforms::host::ImageSpan, platforms::host::ImageSpan);

private:
    std::shared_ptr<ResourceAccess> access_;
    ResourceDomainID domain_;
    AiCompensationSession compensation_;
    PairCorrection correction_;
    PairCorrectionInto correctionInto_;
    std::shared_ptr<CompensationTableExchange> tables_ =
        std::make_shared<CompensationTableExchange>();
};

}  // namespace pano::recipes::studio1211
