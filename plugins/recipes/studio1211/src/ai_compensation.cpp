#include "pano/recipes/studio1211/ai_compensation.hpp"

#include <algorithm>
#include "pano/core/profile.hpp"
#include <cmath>
#include <string>
#include <utility>

#include "pano/platforms/host/compensation_prepare.hpp"

namespace pano::recipes::studio1211 {
namespace {

// 重叠区在源图上占的比例。逐位取自参考实现
// （`DjiAiCompensationAnalyzer::initialize`：`float(height)*0.3802083432674408f`
// 再 `& ~1u`）。**取偶不是对齐要求**：4:2:0 的色度按 2×2 取，奇数高度会让最后
// 一行没有配对的色度行。
constexpr float kOverlapFraction = 0.3802083432674408F;

Error invalid(std::string message) {
    return makeError(domain::contracts, ErrorCode::invalidArgument,
                     std::move(message));
}

}  // namespace

AiCompensationDriver::AiCompensationDriver(CompensationFrameDriver ordinary,
                                          EdgeInitialization edge,
                                          std::size_t renderWidth,
                                          std::size_t renderHeight,
                                          std::uint32_t roiHeight,
                                          std::size_t dspWidth,
                                          std::size_t dspHeight,
                                          std::shared_ptr<AiCompensationStatistics>
                                              statistics)
    : ordinary_(std::move(ordinary)),
      edgeState_(edge.state),
      edgeOptions_(std::move(edge.options)),
      initialEdgeState_(std::move(edge.state)),
      edgeThreshold_(edge.image_difference_threshold),
      renderWidth_(renderWidth),
      renderHeight_(renderHeight),
      roiHeight_(roiHeight),
      dspWidth_(dspWidth),
      dspHeight_(dspHeight),
      statistics_(std::move(statistics)) {}

Result<AiCompensationDriver> AiCompensationDriver::create(
    std::size_t renderWidth, std::size_t renderHeight, bool useLsc,
    std::int32_t precedingOverlap,
    std::shared_ptr<AiCompensationStatistics> statistics) {
    if (renderWidth == 0U || renderHeight == 0U || renderWidth > 16384U ||
        renderHeight > 16384U) {
        return invalid("AI 补偿的渲染几何不合法");
    }
    if (precedingOverlap < 0 || precedingOverlap > 1) {
        return invalid("前一条重叠带的编号只能是 0 或 1");
    }
    const auto roi =
        static_cast<std::uint32_t>(
            static_cast<float>(renderHeight) * kOverlapFraction) &
        ~std::uint32_t{1};
    if (roi == 0U) return invalid("AI 补偿的重叠窗口是空的");

    // 常规那条：`renderHeight` 用**重叠窗口**的高度，extent 用整幅高度。
    // 两者不同不是笔误——`initializeCompensation` 的抬头写着 extentHeight 只改
    // extent、不改 DSP 几何，而参考实现正是这么调的
    // （`initializeDjiCompensation(width, roi, height)`）。
    // `includeDsp` 在 AI 这条路上是**开着的**，它改数值。
    auto ordinary = CompensationFrameDriver::create(renderWidth, roi,
                                                    renderHeight, true);
    if (!ordinary) return std::move(ordinary).error();
    auto edge = initializeEdgeCompensation(renderWidth, roi);
    if (!edge) return std::move(edge).error();
    edge.value().options.preceding_overlap = precedingOverlap;
    // 每帧传进来的 `use_lsc` 在参考实现里只改这一个字段。
    edge.value().options.solver.disableBrightnessBoost = useLsc;

    // **统计网格必须是同一张。** 参考实现调 prepare 时宽度取自常规那一侧
    // （`ordinary_initial_.dsp_width`）、高度取自边缘那一侧
    // （`edge_options.height`）——两边各自算 `ceil(roi × 1920 / width)`，给对了
    // 参数时相等。给错了（比如常规那一侧传整幅高度而不是重叠窗口）两个数就会
    // 分叉，而**没有谁会报错**：prepare 按其中一个缩，两条分析都照着跑，
    // 结果只是整段增益错位。所以在这里核对，而不是相信两处算式。
    const std::size_t dspWidth = edge.value().dspWidth;
    const std::size_t dspHeight = edge.value().options.height;
    if (ordinary.value().dspWidth() != dspWidth ||
        ordinary.value().dspHeight() != dspHeight) {
        return invalid("常规与边缘两条补偿的 DSP 网格不一致（" +
                       std::to_string(ordinary.value().dspWidth()) + "x" +
                       std::to_string(ordinary.value().dspHeight()) + " vs " +
                       std::to_string(dspWidth) + "x" +
                       std::to_string(dspHeight) + "）");
    }
    // 不给口时用主机那一份。**不留空指针**：analyze 里没有"没有口"这种合法状态。
    if (statistics == nullptr) statistics = hostCompensationStatistics();
    return AiCompensationDriver{std::move(ordinary).value(),
                                std::move(edge).value(),
                                renderWidth,
                                renderHeight,
                                roi,
                                dspWidth,
                                dspHeight,
                                std::move(statistics)};
}

void AiCompensationDriver::reset() {
    ordinary_.reset();
    edgeState_ = initialEdgeState_;
    frames_ = 0;
}

namespace {

// 主机那一份：直接是 `prepareCompensationImages`（逐位对齐 MPS）。
class HostStatistics final : public AiCompensationStatistics {
public:
    Result<platforms::host::CompensationPreparedImages> prepare(
        const platforms::host::ImageSpan& first,
        const platforms::host::ImageSpan& second, std::uint32_t top,
        std::uint32_t roiHeight, std::uint32_t width,
        std::uint32_t height) override {
        return platforms::host::prepareCompensationImages(
            first, second, top, roiHeight, width, height);
    }
};

}  // namespace

std::shared_ptr<AiCompensationStatistics> hostCompensationStatistics() {
    // 无状态，所以一份共享的就够；每会话一个的是**驱动**，不是这个口。
    static const auto shared = std::make_shared<HostStatistics>();
    return shared;
}

Result<AiCompensationFrame> AiCompensationDriver::analyze(
    const platforms::host::ImageSpan& first,
    const platforms::host::ImageSpan& second) {
    return analyzeWithPreparation(first,second,{});
}
Result<AiCompensationFrame> AiCompensationDriver::analyzeWithPreparation(
    const platforms::host::ImageSpan& first, const platforms::host::ImageSpan& second,
    const AiCompensationPreparation& preparation) {
    if (Status ok = first.validate(); !ok) return std::move(ok).error();
    if (Status ok = second.validate(); !ok) return std::move(ok).error();
    const ImageDescriptor& a = first.descriptor;
    const ImageDescriptor& b = second.descriptor;
    if (a.width != renderWidth_ || a.height != renderHeight_ ||
        b.width != renderWidth_ || b.height != renderHeight_) {
        return invalid("AI 补偿的输入尺寸与建驱动时的渲染几何不一致");
    }
    if (a.sample != b.sample || a.channels != b.channels || !a.hasAlpha ||
        !b.hasAlpha) {
        return invalid("AI 补偿的两路必须同格式且带 alpha");
    }
    // 两条历史必须走在同一帧上。参考实现用两个首帧标志是否相等表达这条；
    // 这里用帧计数，错开任意多帧都会被拦住。
    if (ordinary_.frameCount() != frames_) {
        return makeError(domain::contracts, ErrorCode::internalError,
                         "常规与边缘两条补偿历史错开了")
            .with("ordinary", std::to_string(ordinary_.frameCount()))
            .with("edge", std::to_string(frames_));
    }

    // 重叠窗口在源图上居中。整数除法与参考实现一致。
    const auto top =
        static_cast<std::uint32_t>((renderHeight_ - roiHeight_) / 2U);
    // 前置走那个口，不直接调主机那份实现：**那次模糊是平台事实**，见
    // `AiCompensationStatistics` 的抬头。
    auto prepared = preparation
        ? preparation(top,roiHeight_,static_cast<std::uint32_t>(dspWidth_),
                      static_cast<std::uint32_t>(dspHeight_),ordinary_.options().maskedThreshold,
                      ordinary_.options().validThreshold,edgeThreshold_)
        : statistics_->prepareAnalysis(first,second,top,roiHeight_,
                      static_cast<std::uint32_t>(dspWidth_),static_cast<std::uint32_t>(dspHeight_),
                      ordinary_.options().maskedThreshold,ordinary_.options().validThreshold,edgeThreshold_);
    if (!prepared) return std::move(prepared).error();
    // **两条分析喂同一张缩放图**（模糊之后那一张）。各自再缩一次会引入新的舍入，
    // `compensation_prepare.hpp` 的抬头把这条写成了它同时给出两张图的理由。
    const platforms::host::ImageSpan left = prepared.value().prepared.statistics[0];
    const platforms::host::ImageSpan right = prepared.value().prepared.statistics[1];

    // **边缘那条先算、后提交。** 它是纯函数（状态在返回值里），所以失败时常规
    // 那条还没被推进；反过来常规那条一成功就把自己的状态换掉了，放在前面会让
    // 边缘失败的那一帧留下一份错开一帧的历史。
    auto& collected=prepared.value().collected;
    EdgeFrameInput edgeInput;
    edgeInput.curves = std::move(collected.edge.curves);
    edgeInput.columns = std::move(collected.edge.columns);
    edgeInput.histogram = std::move(collected.edge.histogram);
    edgeInput.lightInfos = std::move(collected.edge.lightInfos);
    ProfileScope edgeProfile{"compensation.edge_solve"};
    auto edge = analyzeEdgeFrame(edgeInput, edgeState_, edgeOptions_);
    edgeProfile.finish();
    if (!edge) return std::move(edge).error();
    auto ordinary = ordinary_.advance(left, right, statistics_.get(), &collected);
    if (!ordinary) return std::move(ordinary).error();

    AiCompensationFrame out;
    // 逐行 alpha 是**片段级**的那一份：它只由几何与 extent 决定，参考实现每帧
    // 重建一次得到的是同一串数。
    for (unsigned eye = 0; eye < 2U; ++eye) {
        out.parameters.verticalAlpha[eye] = ordinary_.alpha().main[eye];
        out.parameters.horizontalFactors[eye] =
            std::move(ordinary.value().renderFactors[eye]);
        out.parameters.edgeGains[eye] =
            std::move(edge.value().postprocessed.columns.filtered[eye]);
    }
    out.tables = std::move(ordinary).value().storage;

    // 三组缓冲的长度是融合那一步的硬约束（`blendCompensatedSeam` 会逐条查）。
    // 在这里再查一遍不是重复：这里能指出**是哪一组**不对，而那一步只能说
    // "补偿缓冲尺寸不对"。
    for (unsigned eye = 0; eye < 2U; ++eye) {
        if (out.parameters.verticalAlpha[eye].size() != renderHeight_) {
            return invalid("逐行 alpha 的长度不等于渲染高度");
        }
        if (out.parameters.horizontalFactors[eye].size() != renderWidth_ * 4U) {
            return invalid("交错列增益的长度不等于宽×4");
        }
        if (out.parameters.edgeGains[eye].size() != renderWidth_ * 3U) {
            return invalid("边缘增益的长度不等于宽×3");
        }
    }

    // 两条都成了才提交边缘的历史，并推进帧计数。
    edgeState_ = std::move(edge).value().next;
    ++frames_;
    return out;
}

Result<AiCompensationFrame> AiCompensationSession::analyze(
    const platforms::host::ImageSpan& first,
    const platforms::host::ImageSpan& second) {
    return analyzeWithPreparation(first,second,{});
}
Result<AiCompensationFrame> AiCompensationSession::analyzeWithPreparation(
    const platforms::host::ImageSpan& first, const platforms::host::ImageSpan& second,
    const AiCompensationPreparation& preparation) {
    if (!driver_) {
        auto created = AiCompensationDriver::create(
            first.descriptor.width, first.descriptor.height, useLsc_,
            precedingOverlap_, statistics_);
        if (!created) return std::move(created).error();
        driver_.emplace(std::move(created).value());
    }
    // 尺寸变了由驱动自己拒绝（它比这里多一条：两路必须同尺寸同格式）。
    return driver_->analyzeWithPreparation(first, second, preparation);
}

void AiCompensationSession::reset() {
    if (driver_) driver_->reset();
}

}  // namespace pano::recipes::studio1211
