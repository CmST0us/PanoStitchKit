#include "panostitchkit/pis_flow_ai_temporal.hpp"

namespace panostitchkit {
Result<FlowField> DjiAiFusedTemporalFilter::processBidirectional(
    ConstImageView first, ConstImageView second,
    const FlowField& first_to_second, const FlowField& second_to_first) {
    // Check owned storage as well as the borrowed view accepted by fusion.
    const auto a=first_to_second.validate(), b=second_to_first.validate();
    if (!a) return a;
    if (!b) return b;
    auto fused=fuseDjiPisFlowAiFlows(first_to_second.view(), second_to_first.view(),
                                   kDjiPisFlowAiFusionMaxClip);
    if (!fused) return fused.status();
    return process(first, second, fused.value());
}
} // namespace panostitchkit
