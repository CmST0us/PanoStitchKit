// GLES graph compared with ten locked native hashes; inputs are generated mathematics.
#include "panostitchkit/pis_flow_ai_coreml.hpp"
#include "../src/internal/ai_portable.hpp"
#include "../tests/pis_flow_ai_pack_fixture.hpp"
#include "../tests/pis_flow_ai_coreml_fixture.hpp"
#include "../tests/pis_flow_ai_coreml_golden.hpp"
#include <chrono>
#include <iostream>
#include <stdexcept>
int main(int argc,char** argv)try{
    if(argc!=2)throw std::runtime_error("Usage: verify_gles_nn_golden encrypted_model_directory");
    panostitchkit::DjiPisFlowAiCoreMlModel model;
    if(model.ready())throw std::runtime_error("Initial state ready");
    auto status=model.initializeOpenGlEs(argv[1]);if(!status)throw std::runtime_error(status.message);
    if(!model.ready() || model.predict({},{}))throw std::runtime_error("Invalid input/readiness contract");
    for(unsigned trial=0;trial<3;++trial){
        const auto first=ordinary_coreml_fixture::input(0,trial),second=ordinary_coreml_fixture::input(1,trial);
        const auto start=std::chrono::steady_clock::now();
        auto output=model.predict(first,second);if(!output)throw std::runtime_error(output.status().message);
        for(unsigned eye=0;eye<2;++eye){
            const auto& values=output.value().half_bits[eye];
            const auto hash=ordinary_coreml_fixture::hash(values);
            if(values.size()!=46080 || hash!=ordinary_coreml_fixture::output_hashes[trial][eye])throw std::runtime_error("Native final hash differs");
            std::cout<<"trial="<<trial<<" eye="<<eye<<" hash="<<std::hex<<hash<<std::dec<<" match=1\n";
        }
        std::cout<<"seconds="<<std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()<<'\n';
    }
    for(unsigned format=0;format<2;++format){
        const auto pf=format?panostitchkit::PixelFormat::bgra8:panostitchkit::PixelFormat::rgba8;
        const auto a=ai_pack_fixture::input(0,pf),b=ai_pack_fixture::input(1,pf);
        auto first=panostitchkit::internal::packDjiAiInputPortable(a.view());
        auto second=panostitchkit::internal::packDjiAiInputPortable(b.view());
        if(!first || !second)throw std::runtime_error("Portable image packing failed");
        auto output=model.predict(first.value(),second.value());if(!output)throw std::runtime_error(output.status().message);
        for(unsigned eye=0;eye<2;++eye){
            const auto hash=ordinary_coreml_fixture::hash(output.value().half_bits[eye]);
            std::cout<<"format="<<format<<" eye="<<eye<<" hash="<<std::hex<<hash<<std::dec<<'\n';
            if(hash!=ordinary_coreml_fixture::output_hashes[format+3][eye])throw std::runtime_error("Native packed-image hash differs");
        }
    }
    model.reset();
    if(model.ready() || model.predict({},{}))throw std::runtime_error("Reset state failed");
    if(model.initializeOpenGlEs("") || model.ready())throw std::runtime_error("Invalid initialization accepted");
    std::cout<<"native_reference_hashes=10 passed\n";
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
