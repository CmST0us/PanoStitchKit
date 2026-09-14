#pragma once
#include "pano/platforms/host/color_statistics.hpp"
#include "pano/platforms/host/edge_light.hpp"
#include "pano/platforms/host/histogram_statistics.hpp"
namespace pano::recipes::studio1211 {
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
