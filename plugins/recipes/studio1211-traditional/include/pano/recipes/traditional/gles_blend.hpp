#pragma once
#include "pano/recipes/studio1211/flow_stitch.hpp"
#include <memory>

namespace pano::recipes::traditional {
// Synchronous, serialized GLES multiband helper. Warp, exposure and boundary
// scanning remain the existing host implementations. No AI inference is used.
Result<std::shared_ptr<studio1211::FlowSeamBlending>> makeGlesFlowSeamBlending();
} // namespace pano::recipes::traditional
