#pragma once
#include "panostitchkit/pis_flow_ai_temporal.hpp"
#include "panostitchkit/pis_flow_ai_coreml.hpp"
namespace panostitchkit::internal {
// Portable translations, kept separately callable on macOS for Metal comparison.
Result<FlowField> resizeDjiAiFlowPortable(const FlowField&, std::size_t, std::size_t, float, float);
Result<std::vector<float>> packDjiAiInputPortable(ConstImageView);
}
