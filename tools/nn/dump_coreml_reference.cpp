// Research fixture dump through the existing source loader and system Core ML.
#include "panostitchkit/pis_flow_ai_coreml.hpp"
#include "../../tests/pis_flow_ai_coreml_fixture.hpp"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
int main(int argc,char**argv)try{
    if(argc!=4)throw std::runtime_error("Usage: dump_coreml_reference encrypted_model new_output_directory all|cpu|gpu");
    const std::string policy=argv[3];
    if(policy!="all" && policy!="cpu" && policy!="gpu")throw std::runtime_error("Unknown compute policy");
    panostitchkit::DjiPisFlowAiCoreMlModel model;
    auto status=model.initialize(argv[1],policy=="all"?panostitchkit::DjiCoreMlComputeUnits::all:policy=="cpu"?panostitchkit::DjiCoreMlComputeUnits::cpu_only:panostitchkit::DjiCoreMlComputeUnits::cpu_and_gpu);
    if(!status)throw std::runtime_error(status.message);
    if(!std::filesystem::create_directory(argv[2]))throw std::runtime_error("Output directory exists");
    for(unsigned trial=0;trial<3;++trial){
        auto output=model.predict(ordinary_coreml_fixture::input(0,trial),ordinary_coreml_fixture::input(1,trial));
        if(!output)throw std::runtime_error(output.status().message);
        for(unsigned eye=0;eye<2;++eye){
            auto path=std::filesystem::path(argv[2])/(std::to_string(trial)+"-"+std::to_string(eye)+".f16le");
            std::ofstream file(path,std::ios::binary);
            for(auto bits:output.value().half_bits[eye]){file.put(char(bits&255));file.put(char(bits>>8));}
            file.close();if(!file)throw std::runtime_error("Output write failed");
            std::cout<<trial<<' '<<eye<<' '<<std::hex<<ordinary_coreml_fixture::hash(output.value().half_bits[eye])<<std::dec<<'\n';
        }
    }
    return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
