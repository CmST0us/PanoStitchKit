#pragma once
#include "panostitchkit/metal_bgra8_frame.hpp"
#include "panostitchkit/pis_flow_ai_resample.hpp"
namespace panostitchkit::internal {
Result<DjiAiPreparedImages> prepareAiImagesGpu(ConstImageView first, ConstImageView second,
                                               std::size_t motion_width, std::size_t motion_height,
                                               const MetalBgra8UnormFrame *native_first = nullptr,
                                               const MetalBgra8UnormFrame *native_second = nullptr);
}
