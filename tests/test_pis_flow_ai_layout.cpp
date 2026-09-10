#include "fixtures/pis_flow_ai_layout_fixture.hpp"
#include "fixtures/ai_layout_golden.hpp"
#include "fixtures/pis_flow_ai_temporal_fixture.hpp"
#include <iostream>
#include <stdexcept>
namespace {void require(bool ok,const char*m){if(!ok)throw std::runtime_error(m);}}
int main()try{
    using namespace panostitchkit;
    const auto input=ai_layout_fixture::input();
    auto decoded=decodeDjiPisFlowAiCoreMlOutput(input);require(decoded.ok(),"Valid half tensors rejected");
    const FlowField* fields[]={&decoded.value().first_to_second,&decoded.value().second_to_first};
    for(unsigned eye=0;eye<2;++eye){
        require(fields[eye]->width==480 && fields[eye]->height==48 && fields[eye]->row_stride==960,"Wrong flow layout");
        require(ai_temporal_fixture::hash(fields[eye]->values)==ai_layout_fixture::hashes[eye],"Native half conversion bits changed");
    }
    require(input.half_bits==ai_layout_fixture::input().half_bits,"Conversion modified input");
    auto invalid=input;invalid.half_bits[1].pop_back();require(!decodeDjiPisFlowAiCoreMlOutput(invalid),"Short tensor accepted");
    invalid=input;invalid.half_bits[0].push_back(0);require(!decodeDjiPisFlowAiCoreMlOutput(invalid),"Long tensor accepted");
    invalid=input;
    for(unsigned sign=0;sign<2;++sign)for(unsigned payload=0;payload<1024;++payload){
        invalid.half_bits[0][0]=std::uint16_t((sign<<15)|0x7c00U|payload);
        require(!decodeDjiPisFlowAiCoreMlOutput(invalid),"Nonfinite half accepted");
    }
    std::cout<<"Layout: all 63488 finite half patterns match native goldens; all 2048 nonfinite patterns rejected\n";
    return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
