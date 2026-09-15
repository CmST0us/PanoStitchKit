#pragma once
#include <functional>
#include <memory>
#include "pano/platforms/host/color_statistics.hpp"
#include "pano/platforms/host/edge_light.hpp"
#include "pano/platforms/host/histogram_statistics.hpp"
namespace pano::recipes::studio1211 {
// One immutable frame of reductions. A backend may lend its comparison mask;
// ownership and the mask travel together, never as an unpinned native handle.
struct CompensationCollectedStatistics {
    // Resident backends defer color collection until CPU boundary solving supplies
    // geometry. The callback owns its GPU inputs; no fake host pixel view is needed.
    std::function<Result<platforms::host::ColorStatistics>(const platforms::host::ColorColumnGeometry&)> collectColor;
    platforms::host::HistogramStatistics histogram;
    platforms::host::EdgeFrameInput edge;
    platforms::host::ImageSpan comparisonView;
    std::shared_ptr<void> owner;
    CompensationCollectedStatistics()=default;
    CompensationCollectedStatistics(CompensationCollectedStatistics&&)=default;
    CompensationCollectedStatistics& operator=(CompensationCollectedStatistics&&)=default;
    CompensationCollectedStatistics(const CompensationCollectedStatistics&)=delete;
    platforms::host::ImageSpan comparison() const {
        return comparisonView.data ? comparisonView : histogram.comparison.span();
    }
};
// Pixel collectors are backend work. Solvers and temporal state stay in the recipe.
class CompensationPixelStatistics {
  public:
    virtual ~CompensationPixelStatistics() = default;
    virtual Result<platforms::host::HistogramStatistics> histogram(platforms::host::ImageSpan a,
                                                                   platforms::host::ImageSpan b,
                                                                   float masked, float valid) {
        return platforms::host::collectHistogramStatistics(a, b, masked, valid);
    }
    virtual Result<platforms::host::ColorStatistics>
    color(platforms::host::ImageSpan a, platforms::host::ImageSpan b,
          platforms::host::ImageSpan mask, const platforms::host::ColorColumnGeometry &geometry) {
        return platforms::host::collectColorStatistics(a, b, mask, geometry);
    }
    virtual Result<platforms::host::EdgeFrameInput>
    edge(platforms::host::ImageSpan a, platforms::host::ImageSpan b, float threshold) {
        return platforms::host::collectEdgeFrameInput(a, b, threshold);
    }
};
} // namespace pano::recipes::studio1211
