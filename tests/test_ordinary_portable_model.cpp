#include "panostitchkit/pis_flow_ai_coreml.hpp"
#include "../src/internal/ai_portable.hpp"
#include "fixtures/pis_flow_ai_coreml_fixture.hpp"
#include "fixtures/pis_flow_ai_coreml_golden.hpp"
#include "fixtures/pis_flow_ai_pack_fixture.hpp"
#include <filesystem>
#include <iostream>
#include <limits>
#include <stdexcept>
namespace {void require(bool v,const char* m){if(!v)throw std::runtime_error(m);}}
int main()try{
    using namespace panostitchkit;
    const auto root=std::filesystem::path(PANOSTITCHKIT_DJI_1211_RESOURCE_ROOT)/"Stitcher-Mac.bundle/case_00/ai_stitcher_model/abc023476389def0.mlmodelc";
    DjiPisFlowAiCoreMlModel model;
    require(!model.ready() && !model.predict({},{}),"Uninitialized model accepted");
    auto status=model.initialize(root.string(),DjiCoreMlComputeUnits::all);if(!status)throw std::runtime_error(status.message);
    for(unsigned trial=0;trial<5;++trial){
        auto a=ordinary_coreml_fixture::input(0,trial),b=ordinary_coreml_fixture::input(1,trial);
        if(trial>=3){
            const auto pf=trial==3?PixelFormat::rgba8:PixelFormat::bgra8;
            const auto first=ai_pack_fixture::input(0,pf),second=ai_pack_fixture::input(1,pf);
            auto pa=internal::packDjiAiInputPortable(first.view()),pb=internal::packDjiAiInputPortable(second.view());
            require(pa.ok() && pb.ok(),"Portable pack failed");a=std::move(pa.value());b=std::move(pb.value());
        }
        const auto saved_a=a,saved_b=b;
        auto output=model.predict(a,b);if(!output)throw std::runtime_error(output.status().message);
        for(unsigned eye=0;eye<2;++eye)require(ordinary_coreml_fixture::hash(output.value().half_bits[eye])==ordinary_coreml_fixture::output_hashes[trial][eye],"Native output hash differs");
        require(a==saved_a && b==saved_b,"Inputs modified");
    }
    auto a=ordinary_coreml_fixture::input(0,0),b=ordinary_coreml_fixture::input(1,0);
    a[0]=std::numeric_limits<float>::quiet_NaN();require(!model.predict(a,b),"NaN accepted");
    a[0]=256;require(!model.predict(a,b),"Invalid range accepted");
    require(!model.predict({},b),"Invalid shape accepted");
    for(auto policy:{DjiCoreMlComputeUnits::cpu_only,DjiCoreMlComputeUnits::cpu_and_gpu,DjiCoreMlComputeUnits::cpu_and_neural_engine}){
        status=model.initialize(root.string(),policy);
        require(!status && status.code==ErrorCode::unsupported && !model.ready(),"Unverified policy accepted or stale state retained");
    }
    require(!model.initialize(root.string(),static_cast<DjiCoreMlComputeUnits>(-1)),"Invalid policy accepted");
    status=model.initialize(root.string(),DjiCoreMlComputeUnits::all);require(status.ok(),"Reinitialize failed");
    model.reset();require(!model.ready() && !model.predict({},{}),"Reset failed");
    require(!model.initialize((root/"missing").string(),DjiCoreMlComputeUnits::all) && !model.ready(),"Missing resource accepted");
#if defined(__APPLE__)
    require(!model.initializeOpenGlEs(""),"Empty GLES directory accepted");
    status=model.initializeOpenGlEs(root.string());
    require(!status && status.code==ErrorCode::unsupported && !model.ready(),"Unavailable GLES path not rejected");
#endif
    std::cout<<"Portable public model: ten native hashes, policies, state and invalid inputs passed\n";
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
