#pragma once
#include "panostitchkit/edge_compensation.hpp"
#include "panostitchkit/metal_bgra8_frame.hpp"
namespace panostitchkit::internal {
struct AiGpuOverlap {
    DjiWarpedMaskBoundaries boundaries;
    DjiAiCompensatedBlend blended;
};
Result<AiGpuOverlap> renderAiOverlapGpu(ConstImageView first, ConstImageView second,
                                        const FlowField &flow,
                                        const std::vector<std::int32_t> &seam, float sx, float sy,
                                        DjiAiCompensationAnalyzer &analyzer,
                                        std::int32_t device_type, bool use_lsc,
                                        const MetalBgra8UnormFrame *native_first = nullptr,
                                        const MetalBgra8UnormFrame *native_second = nullptr,
                                        MetalBgra8UnormFrame *native_output = nullptr);
} // namespace panostitchkit::internal
