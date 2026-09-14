// 一帧补偿的最后一步：把求解结果摆成 `ColumnCompensationView`。
//
// **单独一个文件是为了浮点收缩。** 旧实现的 `buildRenderFrame` 顶上写着
// `#pragma clang fp contract(off)`，而它里面唯一的浮点运算就是 alpha 帽长度的
// `ceil((extent - 1) * height)`。那条算式可以被重组成 `fma(extent, h, -h)`，
// 重组后在某些 extent 上 ceil 的结果差一——那会让 alpha 表整体长一格或短一格，
// 表现是接缝一侧的补偿淡入错位一行，不是一个错误。所以这一份也关掉收缩，而不是
// 把开关加到 `compensation_pipeline.cpp`（那会改动那个文件里别的运算）。
// 详见 docs/validation/fp-contract-hypothesis.md。

#include <algorithm>
#include <cmath>
#include <string>

#include "pano/recipes/studio1211/compensation_pipeline.hpp"

namespace pano::recipes::studio1211 {
namespace {

Error shapeError(std::string what) {
    return makeError(domain::runtime, ErrorCode::invalidArgument,
                     std::move(what));
}

}  // namespace

ColumnCompensationView ColumnCompensationStorage::view() const noexcept {
    ColumnCompensationView out;
    out.factorWidth = factorWidth;
    out.extAlphaHeight = extAlphaHeight;
    // 这条路没有边缘表。见头文件里那段原因。
    out.edgeExtAlphaHeight = 0;
    out.master = {factors[0], factors[1], factors[2]};
    out.slave = {factors[3], factors[4], factors[5]};
    out.alphas = {alphas[0], alphas[1]};
    out.meanGray = {gray[0], gray[1]};
    return out;
}

Result<ColumnCompensationStorage> buildColumnCompensation(
    const CompensationSmoothedColumns& columns,
    const CompensationAlphaLayout& alpha, std::size_t factorWidth,
    std::size_t alphaSourceHeight, float extentScale) {
    if (factorWidth == 0U) return shapeError("逐列补偿的因子宽度为零");
    for (unsigned plane = 0; plane < 6U; ++plane) {
        if (columns.gains[plane].size() != factorWidth) {
            return shapeError("逐列补偿的因子平面长度与因子宽度不符")
                .with("plane", std::to_string(plane))
                .with("expected", std::to_string(factorWidth))
                .with("actual", std::to_string(columns.gains[plane].size()));
        }
    }
    for (unsigned eye = 0; eye < 2U; ++eye) {
        if (columns.gray[eye].size() != factorWidth) {
            return shapeError("逐列灰度的长度与因子宽度不符")
                .with("eye", std::to_string(eye))
                .with("expected", std::to_string(factorWidth))
                .with("actual", std::to_string(columns.gray[eye].size()));
        }
    }

    // 旧实现的算式，一字不改：减法与乘法分开，然后 ceil，再夹到非负。
    const float extraScale = extentScale - 1.0F;
    const auto extra = static_cast<std::size_t>(
        std::max(0.0F, std::ceil(extraScale *
                                 static_cast<float>(alphaSourceHeight))));
    if (alpha.caps[0].size() != extra || alpha.caps[1].size() != extra) {
        // 两个来源分叉。取哪一个都会让 alpha 在接缝一侧错位一整段，所以拒绝。
        return makeError(domain::runtime, ErrorCode::invalidFormat,
                         "alpha 帽长度与 extent 推出的长度不一致")
            .with("expected", std::to_string(extra))
            .with("caps0", std::to_string(alpha.caps[0].size()))
            .with("caps1", std::to_string(alpha.caps[1].size()));
    }

    ColumnCompensationStorage storage;
    storage.factorWidth = factorWidth;
    storage.extAlphaHeight = static_cast<std::int32_t>(extra);
    for (unsigned plane = 0; plane < 6U; ++plane) {
        storage.factors[plane] = columns.gains[plane];
    }
    for (unsigned eye = 0; eye < 2U; ++eye) {
        storage.gray[eye] = columns.gray[eye];
        storage.alphas[eye] = alpha.caps[eye];
    }
    // 组装完就过一遍契约：长度、有限性都在那里查。这里再查一遍等于两份说法。
    if (Status ok = storage.view().validate(); !ok) return std::move(ok).error();
    return storage;
}

CompensationFrameDriver::CompensationFrameDriver(
    CompensationInitialization initialization, CompensationAlphaLayout alpha,
    std::size_t renderWidth, std::size_t alphaHeight)
    : dspWidth_(initialization.dspWidth),
      dspHeight_(initialization.dspHeight),
      state_(initialization.state),
      options_(initialization.options),
      alpha_(std::move(alpha)),
      initialState_(std::move(initialization.state)),
      renderWidth_(renderWidth),
      alphaHeight_(alphaHeight) {}

Result<CompensationFrameDriver> CompensationFrameDriver::create(
    std::size_t renderWidth, std::size_t renderHeight,
    std::size_t extentHeight, bool includeDsp) {
    auto initialization =
        initializeCompensation(renderWidth, renderHeight, extentHeight);
    if (!initialization) return std::move(initialization).error();
    // AI 那条路显式置上它，见抬头。置在这里而不是让调用方自己去改
    // `options()`：那个 getter 是只读的，而"分析用哪份选项"必须只有一个来源。
    initialization.value().options.includeDsp = includeDsp;
    // **alpha 布局是片段级的。** 每帧重建不会报错，只是白算——它里面有 `pow` 与
    // 一次双向指数平滑。
    //
    // 高度用的是 `extentHeight` 非零时的那一个：`initializeCompensation` 的抬头写着
    // 「给了非零值只改 extent，**不改 DSP 几何**」，而 alpha 帽的长度是按 extent 与
    // **这个**高度算的。
    const std::size_t alphaHeight =
        extentHeight != 0U ? extentHeight : renderHeight;
    CompensationAlphaOptions alphaOptions;
    alphaOptions.height = alphaHeight;
    alphaOptions.extentScale = initialization.value().options.extent;
    auto alpha = createCompensationAlphaLayout(alphaOptions);
    if (!alpha) return std::move(alpha).error();
    return CompensationFrameDriver{std::move(initialization).value(),
                                   std::move(alpha).value(), renderWidth,
                                   alphaHeight};
}

void CompensationFrameDriver::reset() {
    state_ = initialState_;
    frames_ = 0;
}

Result<CompensationAdvancedFrame>
CompensationFrameDriver::advance(const platforms::host::ImageSpan &first,
                                 const platforms::host::ImageSpan &second,
                                 CompensationPixelStatistics *statistics, const CompensationCollectedStatistics* collected) {
    auto analyzed = analyzeCompensationImages(first, second, state_, options_, statistics, collected);
    if (!analyzed) return std::move(analyzed).error();
    auto storage = buildColumnCompensation(
        analyzed.value().frame.output.columns, alpha_, renderWidth_,
        alphaHeight_, options_.extent);
    if (!storage) return std::move(storage).error();
    // 两步都成了才换状态。
    //
    // **这个顺序目前可证等价于先换再摆**：`buildColumnCompensation` 的失败路径要么
    // 来自平面长度（分析按 renderWidth 出的，恒一致），要么来自 alpha 帽长度（片段级
    // 的那一份，恒一致）——所以分析成功之后它不会失败。把状态提前换掉跑不红。留着
    // 这个顺序不是多余的仪式：哪天在摆 view 之后再加一步（就像几何驱动加上全局矩阵
    // 那次），它立刻就是载重的，而那时才想起来改它已经晚了。
    //
    // 首帧标志**不在这里落**——`analyzeCompensationImages`
    // 返回的那一份里它已经是 false 了（`compensation_pipeline.cpp` 的
    // `result.state.firstFrame = false`）。在这里再写一遍是第二份说法。
    CompensationAdvancedFrame frame;
    frame.storage = std::move(storage).value();
    // 交错的那两份与平面导出来自同一个 `columns`，见
    // `CompensationAdvancedFrame` 的抬头。取的是 `render[0..1]`——`render[2..3]`
    // 是给双向滤波用的副本，不是另一只眼。
    auto& columns = analyzed.value().frame.output.columns.columns.render;
    frame.renderFactors[0] = std::move(columns[0]);
    frame.renderFactors[1] = std::move(columns[1]);
    state_ = std::move(analyzed).value().state;
    ++frames_;
    return frame;
}

}  // namespace pano::recipes::studio1211
