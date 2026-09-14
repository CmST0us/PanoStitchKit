#pragma once
#include "pano/core/result.hpp"
#include <cstdint>
#include <span>
#include <vector>
namespace pano::recipes::highprecision {
// Only the verified NNFlow MIL resource is transformed. Other decoded files
// pass through.
Result<std::vector<std::uint8_t>>
rewriteLargeFlowResamples(std::vector<std::uint8_t> decoded);
} // namespace pano::recipes::highprecision
