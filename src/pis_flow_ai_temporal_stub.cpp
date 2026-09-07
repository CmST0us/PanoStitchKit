#include "panostitchkit/pis_flow_ai_temporal.hpp"
namespace panostitchkit {
Result<FlowField> resizeDjiAiFlow(const FlowField&,std::size_t,std::size_t,float,float) {
    return Status::error(ErrorCode::unsupported,"AI flow resize requires system Metal");
}

Result<FlowField> finishDjiAiFusedFlow(const FlowField&) {
    return Status::error(ErrorCode::unsupported, "AI fused postprocessing requires system Metal/MPS");
}
struct DjiAiFusedTemporalFilter::Impl {};
DjiAiFusedTemporalFilter::DjiAiFusedTemporalFilter() = default;
DjiAiFusedTemporalFilter::~DjiAiFusedTemporalFilter() = default;
void DjiAiFusedTemporalFilter::reset() noexcept { impl_.reset(); }
std::size_t DjiAiFusedTemporalFilter::frameCount() const noexcept { return 0; }
Result<FlowField> DjiAiFusedTemporalFilter::process(ConstImageView, ConstImageView, const FlowField&) {
    return Status::error(ErrorCode::unsupported, "AI fused temporal filter requires system Metal");
}
} // namespace panostitchkit
