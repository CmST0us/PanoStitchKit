#pragma once
#include "panostitchkit/high_precision_temporal.hpp"
#include <cstring>
#include <cstdint>
namespace hp_temporal_fixture {
inline std::vector<float> data(std::size_t n,unsigned seed){std::vector<float> r(n);for(auto& f:r){seed=seed*1664525u+1013904223u;std::memcpy(&f,&seed,4);}return r;}
inline panostitchkit::DjiHighPrecisionFeatures features(unsigned frame){return {{data(2*192*6*48,frame*7+1),data(2*192*6*48,frame*7+2),data(2*192*12*96,frame*7+3),data(2*192*12*96,frame*7+4)}};}
inline panostitchkit::DjiHighPrecisionFlows flows(unsigned frame){return {{data(2*96*768,frame*7+5),data(2*96*768,frame*7+6)}};}
inline std::uint64_t hash(const panostitchkit::DjiHighPrecisionFlowInputs& state){std::uint64_t h=14695981039346656037ULL;auto add=[&](const std::vector<float>& v){for(float f:v){std::uint32_t b;std::memcpy(&b,&f,4);for(unsigned i=0;i<4;++i)h=(h^((b>>(i*8))&255))*1099511628211ULL;}};for(const auto& feature:state.features)for(const auto& slot:feature)add(slot);for(const auto& flow:state.previous_flow)add(flow);for(const auto& context:state.iteration_context)add(context);add({state.is_first_frame});return h;}
}
