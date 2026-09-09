#pragma once
#include "panostitchkit/pis_flow_ai_warp.hpp"
namespace panostitchkit::internal {
Result<DjiCompensationHistogram> collectCompensationHistogramPortable(
    ConstImageView first,ConstImageView second,float masked,float valid);
}
