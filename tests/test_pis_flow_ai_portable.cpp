#include "../src/internal/ai_portable.hpp"
#include "fixtures/pis_flow_ai_temporal_fixture.hpp"
#include "fixtures/pis_flow_ai_pack_fixture.hpp"
#include "fixtures/ai_resize_golden.hpp"
#include "fixtures/ai_pack_golden.hpp"
#include "fixtures/ai_portable_geometry_golden.hpp"
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <fstream>
namespace {
void require(bool ok,const char* message) {if(!ok)throw std::runtime_error(message);}
}
int main(int argc,char** argv) try {
    using namespace panostitchkit;
    for(unsigned shape=0;shape<5;++shape)for(unsigned frame=0;frame<4;++frame) {
        auto input=ai_temporal_fixture::bidirectional(480,48,frame,0);
        const auto before=input.values;
        const auto w=ai_resize_fixture::widths[shape],h=ai_resize_fixture::heights[shape];
        auto result=internal::resizeDjiAiFlowPortable(input,w,h,float(w)/480.f,float(h)/48.f);
        require(result.ok(),"Resize failed");
        require(ai_temporal_fixture::hash(result.value().values)==ai_resize_fixture::hashes[shape][frame],"Native resize bits changed");
        require(result.value().width==w && result.value().height==h && result.value().row_stride==w*2,"Resize layout changed");
        require(input.values==before,"Resize modified input or padding");
#ifndef __APPLE__
        auto public_result=resizeDjiAiFlow(input,w,h,float(w)/480.f,float(h)/48.f);
        require(public_result && public_result.value().values==result.value().values,"Linux resize API differs");
#endif
    }
    for(unsigned fmt=0;fmt<2;++fmt)for(unsigned eye=0;eye<2;++eye) {
        auto input=ai_pack_fixture::input(eye,fmt?PixelFormat::bgra8:PixelFormat::rgba8);
        const auto before=input.pixels;
        auto packed=internal::packDjiAiInputPortable(input.view());
        require(packed && ai_temporal_fixture::hash(packed.value())==ai_pack_fixture::hashes[fmt][eye],"Native packing bits changed");
        require(input.pixels==before,"Packing modified input or padding");
#ifndef __APPLE__
        auto public_result=packDjiAiCoreMlInput(input.view());
        require(public_result && public_result.value()==packed.value(),"Linux packing API differs");
#endif
        input.width=959;
        require(!internal::packDjiAiInputPortable(input.view()),"Invalid model geometry accepted");
    }
    for(unsigned trial=0;trial<64;++trial) {
        auto input=ai_temporal_fixture::bidirectional(11+trial*7,3+trial*2,trial,0);
        auto result=internal::resizeDjiAiFlowPortable(input,1+trial*11,1+trial*5,-1.25f,.3f);
        require(result && ai_temporal_fixture::hash(result.value().values)==kPortableGeometryHashes[trial],"Additional stored Metal geometry bits changed");
    }
    auto flow=ai_temporal_fixture::flow(480,48,0);
    require(!internal::resizeDjiAiFlowPortable(flow,0,48,1,1),"Zero output accepted");
    require(!internal::resizeDjiAiFlowPortable(flow,16385,48,1,1),"Oversized output accepted");
    require(!internal::resizeDjiAiFlowPortable(flow,480,48,std::numeric_limits<float>::infinity(),1),"Infinite scale accepted");
    flow.values[0]=std::numeric_limits<float>::quiet_NaN();
    require(!internal::resizeDjiAiFlowPortable(flow,480,48,1,1),"Nonfinite flow accepted");
    flow.values.clear();
    require(!internal::resizeDjiAiFlowPortable(flow,480,48,1,1),"Truncated flow accepted");
#ifdef __APPLE__
    if(argc>1 && std::string(argv[1])=="--metal-reference") {
        std::ofstream fixture;
        if(argc==3) {fixture.open(argv[2]);require(bool(fixture),"Cannot write comparison fixture");fixture<<"// System Metal 2.2, Apple M1 Max: additional portable geometry comparisons.\n#pragma once\n#include <cstdint>\ninline constexpr std::uint64_t kPortableGeometryHashes[] = {\n";}
        for(unsigned trial=0;trial<64;++trial) {
            auto input=ai_temporal_fixture::bidirectional(11+trial*7,3+trial*2,trial,0);
            const auto w=1+trial*11,h=1+trial*5;
            auto portable=internal::resizeDjiAiFlowPortable(input,w,h,-1.25f,.3f);
            auto metal=resizeDjiAiFlow(input,w,h,-1.25f,.3f);
            require(portable && metal,"Metal comparison unavailable");
            if(fixture.is_open())fixture<<"UINT64_C(0x"<<std::hex<<ai_temporal_fixture::hash(metal.value().values)<<"),\n";
            if(ai_temporal_fixture::hash(portable.value().values)!=ai_temporal_fixture::hash(metal.value().values)) {
                std::cerr<<"trial="<<trial<<'\n';unsigned n=0;
                for(unsigned i=0;i<portable.value().values.size() && n<6;++i)if(std::memcmp(&portable.value().values[i],&metal.value().values[i],4)) {std::cerr<<i<<" expected="<<std::hexfloat<<metal.value().values[i]<<" actual="<<portable.value().values[i]<<'\n';++n;}
                throw std::runtime_error("Additional Metal resize bits changed");
            }
        }
        if(fixture.is_open()){fixture<<"};\n";fixture.flush();require(bool(fixture),"Comparison fixture write failed");}
        std::cout<<"64 additional Metal resize comparisons passed\n";
    }
#else
    (void)argc;(void)argv;
#endif
    std::cout<<"24 native + 64 system Metal goldens passed; invalid inputs, padded storage and Linux public API checked\n";
    return 0;
} catch(const std::exception& error) {std::cerr<<error.what()<<'\n';return 1;}
