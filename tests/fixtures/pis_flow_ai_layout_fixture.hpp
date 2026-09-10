#pragma once
#include "panostitchkit/pis_flow_ai_coreml.hpp"
namespace ai_layout_fixture {
// Covers all 63,488 finite binary16 patterns, including both zeros/subnormals.
inline panostitchkit::DjiPisFlowAiCoreMlOutput input() {
    panostitchkit::DjiPisFlowAiCoreMlOutput out;
    for(unsigned eye=0;eye<2;++eye){out.half_bits[eye].resize(480*48*2);
        for(std::size_t i=0;i<out.half_bits[eye].size();++i){
            const auto index=(eye*out.half_bits[eye].size()+i)%63488;
            out.half_bits[eye][i]=std::uint16_t(index<31744?index:index+1024);
        }
    }
    return out;
}
}
