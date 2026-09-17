#pragma once

#include "pano/recipes/studio1211/flow_stitch.hpp"
#include <memory>

namespace pano::recipes::traditional {
// A synchronized reusable Metal accelerator for ordinary (non-AI) warp, histogram
// preprocessing, column statistics, exposure application, coverage and multiband.
// CPU input/output staging is explicit; this is not a native Metal flow
// provider.
Result<std::shared_ptr<studio1211::FlowSeamBlending>> makeMetalFlowSeamBlending();
} // namespace pano::recipes::traditional
