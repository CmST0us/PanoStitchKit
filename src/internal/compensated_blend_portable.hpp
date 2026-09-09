#pragma once
#include "panostitchkit/pis_flow_ai_warp.hpp"
namespace panostitchkit::internal {
Result<Image> blendCompensatedPortable(ConstImageView first,ConstImageView second,
 const DjiWarpedMaskBoundaries& bounds,const std::vector<std::int32_t>& seam,const DjiAiCompensation& compensation,int device);
}
