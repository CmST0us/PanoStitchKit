#pragma once
#include "panostitchkit/edge_compensation.hpp"
namespace panostitchkit::internal {
Result<DjiEdgeCompensationMaskStatistics> collectEdgeMaskPortable(
    ConstImageView first, ConstImageView second, float threshold);
}
