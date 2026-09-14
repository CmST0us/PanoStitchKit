#pragma once
#include "pano/platforms/host/seam_blend.hpp"
#include "pano/recipes/studio1211/ai_flow.hpp"
#include <memory>
namespace pano::recipes::studio1211 {
struct AiWarpedViews {
    platforms::host::ImageSpan upper, lower;
    // Keeps storage alive and prevents scratch reuse until both views are released.
    std::shared_ptr<void> owner;
};
inline Result<AiWarpedViews> ownedAiWarpedViews(Result<FlowWarpedPair> value) {
    if (!value) return std::move(value).error();
    auto owner = std::make_shared<FlowWarpedPair>(std::move(value).value());
    return AiWarpedViews{owner->upper.span(), owner->lower.span(), owner};
}
// Stateless image work; temporal estimation and compensation stay in the
// recipe.
class AiImageProcessing {
public:
  virtual ~AiImageProcessing() = default;
  virtual Result<AiPreparedModelInputs> prepare(platforms::host::ImageSpan,
                                                platforms::host::ImageSpan,
                                                bool filterEdges) = 0;
  virtual Result<platforms::host::ImageBuffer>
  motion(platforms::host::ImageSpan, std::size_t width, std::size_t height) = 0;
  virtual Result<FlowWarpedPair> warp(platforms::host::ImageSpan,
                                      platforms::host::ImageSpan,
                                      const AiFlowResult &) = 0;
  virtual Result<AiWarpedViews> warpViews(platforms::host::ImageSpan a,
      platforms::host::ImageSpan b, const AiFlowResult& f) {
      return ownedAiWarpedViews(warp(a,b,f));
  }
  virtual Result<platforms::host::ImageBuffer>
  blend(platforms::host::ImageSpan a, platforms::host::ImageSpan b,
        const platforms::host::WarpedMaskBoundaries &bounds,
        const std::vector<std::int32_t> &seam,
        const platforms::host::AiCompensation &gains,
        platforms::host::CompensationDevice device) {
    return platforms::host::blendCompensatedSeam(a, b, bounds, seam, gains,
                                                 device);
  }
};
} // namespace pano::recipes::studio1211
