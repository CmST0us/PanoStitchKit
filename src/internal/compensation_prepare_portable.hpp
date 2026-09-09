#pragma once
#include "panostitchkit/pis_flow_ai_warp.hpp"
namespace panostitchkit::internal {
Result<DjiCompensationPreparedImages> prepareCompensationPortable(
 ConstImageView,ConstImageView,std::uint32_t top,std::uint32_t roi,std::size_t width,std::size_t height);
}
