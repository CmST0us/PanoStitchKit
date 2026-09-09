#pragma once
#include "panostitchkit/pis_flow_ai_warp.hpp"
namespace panostitchkit::internal {
// Portable CPU correction; optional float outputs are for local diagnostics.
Result<std::array<Image,2>> correctCompensationPortable(ConstImageView first,ConstImageView second,
 const DjiAiCompensation& compensation,std::int32_t device_type,std::array<std::vector<float>,2>* diagnostic=nullptr,int stage=0);
}
