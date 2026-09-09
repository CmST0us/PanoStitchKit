#pragma once
#include "panostitchkit/pis_flow_ai_resample.hpp"
#include "panostitchkit/pis_flow_ai_warp.hpp"
namespace panostitchkit::internal {
// Performance path: keep all intermediate resampling images on GLES. Only
// outputs consumed by CPU inference/statistics are transferred back.
Result<DjiAiPreparedImages> prepareAiImagesGles(ConstImageView,ConstImageView,std::size_t,std::size_t);
Result<DjiCompensationPreparedImages> prepareCompensationImagesGles(ConstImageView,ConstImageView,std::size_t,std::size_t,bool include_cropped=true);
}
