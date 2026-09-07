#include "panostitchkit/pis_flow_ai_coreml.hpp"
#include <cstring>

namespace panostitchkit {
namespace {
float extendHalf(std::uint16_t half) {
    const std::uint32_t sign=std::uint32_t(half&0x8000U)<<16;
    std::uint32_t exponent=(half>>10)&31U, mantissa=half&1023U, bits=sign;
    if(exponent) bits|=((exponent+112U)<<23)|(mantissa<<13);
    else if(mantissa) {
        int unbiased=-14;
        while(!(mantissa&1024U)){mantissa<<=1;--unbiased;}
        bits|=(std::uint32_t(unbiased+127)<<23)|((mantissa&1023U)<<13);
    }
    float value;std::memcpy(&value,&bits,sizeof(value));return value;
}
}
Result<DjiPisFlowAiModelOutput> decodeDjiPisFlowAiCoreMlOutput(const DjiPisFlowAiCoreMlOutput& output) {
    constexpr std::size_t width=kDjiPisFlowAiOutputWidth,height=kDjiPisFlowAiOutputHeight,plane=width*height;
    for(const auto& eye:output.half_bits) {
        if(eye.size()!=plane*2) return Status::error(ErrorCode::invalid_argument,"Core ML flow output must contain two [1,2,48,480] half tensors");
        for(auto value:eye) if((value&0x7c00U)==0x7c00U)
            return Status::error(ErrorCode::invalid_argument,"Nonfinite Core ML flow output");
    }
    DjiPisFlowAiModelOutput result;
    FlowField* fields[]={&result.first_to_second,&result.second_to_first};
    for(unsigned eye=0;eye<2;++eye) {
        auto& flow=*fields[eye];flow.width=width;flow.height=height;flow.row_stride=width*2;flow.values.resize(plane*2);
        for(std::size_t i=0;i<plane;++i)for(unsigned c=0;c<2;++c)
            flow.values[i*2+c]=extendHalf(output.half_bits[eye][c*plane+i]);
    }
    return result;
}
} // namespace panostitchkit
