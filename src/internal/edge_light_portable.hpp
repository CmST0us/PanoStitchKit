#pragma once
#include "panostitchkit/edge_compensation.hpp"
namespace panostitchkit::internal {
Result<DjiEdgeCompensationLightStatistics> collectEdgeLightPortable(
 ConstImageView image,ConstImageView mask,const std::vector<std::int32_t>& left,
 const std::vector<std::int32_t>& right,std::int32_t eye);
// Same frame statistics as mask + two light collectors, without a mask image.
Result<DjiEdgeCompensationFrameInput> collectEdgeFrameInputPortable(
 ConstImageView first,ConstImageView second,float threshold);
Result<DjiEdgeCompensationFrame> analyzeEdgeImagesPortable(ConstImageView first,ConstImageView second,
 const DjiEdgeCompensationFrameState& state,DjiEdgeCompensationFrameOptions options,float threshold);
}
