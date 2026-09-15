#include <optional>
#include "pano/recipes/studio1211/compensation_pipeline.hpp"

#include <cmath>
#include <utility>

#include "pano/platforms/host/color_statistics.hpp"
#include "pano/platforms/host/histogram_statistics.hpp"

namespace pano::recipes::studio1211 {

Result<CompensationInitialization> initializeCompensation(
    std::size_t renderWidth, std::size_t renderHeight,
    std::size_t extentHeight) {
    if (renderWidth == 0U || renderHeight == 0U || renderWidth > 16384U ||
        renderHeight > 16384U || extentHeight > 16384U) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "补偿的尺寸无效");
    }
    CompensationInitialization out;
    // DSP 高度按宽度等比缩到 dspWidth，**向上取整**；写成四舍五入会在某些
    // 宽高比上少一行，而统计是按行累加的。
    const float dspHeight = std::ceil((static_cast<float>(renderHeight) *
                                       static_cast<float>(out.dspWidth)) /
                                      static_cast<float>(renderWidth));
    if (dspHeight > 16384.0F) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "补偿的 DSP 高度超出纹理上限");
    }
    out.dspHeight = static_cast<std::size_t>(dspHeight);

    const float extent =
        ((static_cast<float>(renderWidth) * 0.038F) /
         static_cast<float>(extentHeight != 0U ? extentHeight : renderHeight)) *
        4.0F;
    // 见头文件：extent 不大于 1 时参考实现会写穿 cap 缓冲，这里直接拒绝。
    if (extent <= 1.0F) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "补偿要求 extent 大于 1");
    }
    // 曲线滤波系数随分辨率变化：span 是按 7680 归一的块跨度，下限 5。
    const float span = (static_cast<float>(out.dspWidth) * 50.0F) / 7680.0F;
    const float alpha = std::exp(
        -2.995732307434082F /
        static_cast<float>(std::fmax(static_cast<double>(span), 5.0)));

    out.options.blockWidth = out.dspWidth / 64U;
    out.options.renderWidth = renderWidth;
    out.options.maskedThreshold = 0.18F;
    out.options.validThreshold = 0.22F;
    out.options.curveAlpha = alpha;
    out.options.extent = extent;
    out.options.includeDsp = false;

    out.state.centers.resize(64U);
    for (unsigned index = 0; index < 64U; ++index) {
        out.state.centers[index] = static_cast<std::int32_t>(
            index * out.options.blockWidth + out.options.blockWidth / 2U);
    }
    for (auto& values : out.state.history.gains.values) values.assign(64U, 0.0F);
    out.state.history.gains.classes.assign(64U, 1);
    out.state.history.similarity.assign(64U, 0.0F);
    for (unsigned eye = 0; eye < 2U; ++eye) {
        out.state.currentMeans[eye].assign(64U, 0.0F);
        out.state.history.means[eye].assign(64U, 0.0F);
        out.state.history.normalizedHistogram[eye].assign(64U * 24U, 0.0F);
    }
    return out;
}

Result<CompensationAnalyzedImages> analyzeCompensationImages(
    const platforms::host::ImageSpan &first, const platforms::host::ImageSpan &second,
    const CompensationImageState &state, const CompensationImageOptions &options,
    CompensationPixelStatistics *collector, const CompensationCollectedStatistics* collected) {
    CompensationPixelStatistics hostCollector;
    if (!collector)
        collector = &hostCollector;
    std::optional<platforms::host::HistogramStatistics> owned;
    if(!collected){
        auto result=collector->histogram(first,second,options.maskedThreshold,options.validThreshold);
        if(!result)return std::move(result).error();owned=std::move(result).value();
    }
    const auto& statistics=collected?collected->histogram:*owned;

    // 转接一：归约只吃向量部分；比较图另有用处，见头文件。
    CompensationHistogram partial;
    partial.validLeft = statistics.validLeft;
    partial.validRight = statistics.validRight;
    partial.matches = statistics.matches;
    partial.gray = statistics.gray;
    partial.histogram = statistics.histogram;

    auto summary = reduceHistogram(partial);
    if (!summary) return std::move(summary).error();
    auto boundary =
        searchBoundary(summary.value(), partial, first.descriptor.height,
                       options.blockWidth, state.centers, options.curveAlpha);
    if (!boundary) return std::move(boundary).error();
    auto gray = calculateGrayStatistics(
        boundary.value().filtered, boundary.value().blocks,
        boundary.value().areas, options.blockWidth, state.currentMeans, 0.35F);
    if (!gray) return std::move(gray).error();

    // 转接二：块可信度是分析，由配方推出来再喂给像素核。
    auto trusted = trustedColorBlocks(gray.value(), boundary.value().blocks);
    if (!trusted) return std::move(trusted).error();
    platforms::host::ColorColumnGeometry geometry;
    geometry.validLeft = partial.validLeft;
    geometry.validRight = partial.validRight;
    geometry.columnBlocks = boundary.value().blocks.columnBlocks;
    geometry.blockTrusted = trusted.value();

    auto color = collected && collected->collectColor
        ? collected->collectColor(geometry)
        : collector->color(first, second, collected?collected->comparison():statistics.comparison.span(), geometry);
    if (!color) return std::move(color).error();
    CompensationColorStatistics colorStatistics;
    colorStatistics.counts = std::move(color.value().counts);
    colorStatistics.y = std::move(color.value().y);
    colorStatistics.cr = std::move(color.value().cr);
    colorStatistics.cb = std::move(color.value().cb);

    auto frame = solveCompensationFrame(
        colorStatistics, gray.value(), boundary.value().blocks,
        boundary.value().areas, state.history, boundary.value().filtered,
        options.renderWidth, options.includeDsp, options.extent,
        state.firstFrame);
    if (!frame) return std::move(frame).error();

    CompensationAnalyzedImages result;
    // 见头文件：整份换出去，调用方手里那份不动。
    result.state.centers = boundary.value().blocks.centers;
    result.state.currentMeans = frame.value().output.means;
    result.state.history = frame.value().history;
    result.state.firstFrame = false;
    result.boundary = std::move(boundary).value();
    result.frame = std::move(frame).value();
    return result;
}

}  // namespace pano::recipes::studio1211
