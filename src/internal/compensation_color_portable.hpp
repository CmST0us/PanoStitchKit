#pragma once
#include "panostitchkit/pis_flow_ai_warp.hpp"
namespace panostitchkit::internal {
Result<DjiCompensationColorStatistics> collectCompensationColorPortable(
    ConstImageView,ConstImageView,const DjiCompensationHistogram&,
    const DjiCompensationGrayStatistics&,const DjiCompensationBlocks&);
}
