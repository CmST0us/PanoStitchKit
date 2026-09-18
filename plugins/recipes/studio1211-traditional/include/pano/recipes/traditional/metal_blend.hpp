#pragma once

#include "pano/recipes/studio1211/flow_stitch.hpp"
#include <memory>

namespace pano::platforms::metal { class MetalResourcePool; }

namespace pano::recipes::traditional {
// A synchronized reusable Metal accelerator for ordinary (non-AI) warp, histogram
// preprocessing, column statistics, exposure application, coverage and multiband.
// Standalone calls use explicit CPU staging. The native entry below can borrow
// read-only inputs, but the non-AI flow solver still runs on CPU.
Result<std::shared_ptr<studio1211::FlowSeamBlending>> makeMetalFlowSeamBlending();
// Synchronous native-input transaction. The input surfaces pin their leases;
// producer completion and pool generations are checked before borrowing bytes.
Result<studio1211::FlowSeamStitchResult> stitchMetalFlowSeams(
    const ImageSurface& upper, const ImageSurface& lower,
    platforms::metal::MetalResourcePool& pool,
    const studio1211::FlowStitchOptions& options);
} // namespace pano::recipes::traditional
