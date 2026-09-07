#include "panostitchkit/high_precision_temporal.hpp"
namespace panostitchkit {
Result<DjiHighPrecisionFlowInputs> prepareDjiHighPrecisionFlowInputs(
    const DjiHighPrecisionFeatures& current,const DjiHighPrecisionFlowInputs* previous,
    const DjiHighPrecisionFlows* previous_result) {
    constexpr std::size_t sizes[]={2*192*6*48,2*192*6*48,2*192*12*96,2*192*12*96};
    if(bool(previous)!=bool(previous_result))
        return Status::error(ErrorCode::invalid_argument,"HighPrecision history requires both previous inputs and results");
    for(unsigned f=0;f<4;++f) {
        if(current[f].size()!=sizes[f])
            return Status::error(ErrorCode::invalid_argument,"HighPrecision backbone feature shape mismatch");
        if(previous)for(const auto& slot:previous->features[f])if(slot.size()!=sizes[f])
            return Status::error(ErrorCode::invalid_argument,"HighPrecision feature history shape mismatch");
    }
    if(previous_result)for(const auto& flow:*previous_result)if(flow.size()!=2*96*768)
        return Status::error(ErrorCode::invalid_argument,"HighPrecision previous flow shape mismatch");
    DjiHighPrecisionFlowInputs result;
    for(unsigned f=0;f<4;++f)for(unsigned t=0;t<3;++t)
        result.features[f][t]=previous&&t<2?previous->features[f][t+1]:current[f];
    if(previous_result)result.previous_flow=*previous_result;
    else for(auto& flow:result.previous_flow)flow.assign(2*96*768,0.f);
    result.iteration_context[0].assign(64*6*48,0.f);
    result.iteration_context[1].assign(64*12*96,0.f);
    result.is_first_frame=previous?0.f:1.f;
    return result;
}
}
