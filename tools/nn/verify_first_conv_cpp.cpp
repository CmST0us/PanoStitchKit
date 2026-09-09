#include "../../src/internal/nn_fixed16.hpp"
#include <fstream>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <chrono>
std::vector<std::uint16_t> read(const std::filesystem::path& path,std::size_t count){
    std::ifstream file(path,std::ios::binary);if(!file)throw std::runtime_error("Cannot open "+path.string());
    std::vector<std::uint16_t> result(count);
    for(auto& value:result){const int lo=file.get(),hi=file.get();if(lo<0 || hi<0)throw std::runtime_error("Truncated half fixture");value=std::uint16_t(lo|(hi<<8));}
    if(file.get()!=EOF)throw std::runtime_error("Unexpected trailing fixture data");return result;
}
int main(int argc,char**argv)try{
    if(argc!=2 && argc!=3)throw std::runtime_error("Usage: pano_verify_first_conv fixture_directory [0|1|2]");
    const unsigned layer=argc==3?std::stoul(argv[2]):0;
    if(layer>2)throw std::runtime_error("Layer index must be 0, 1 or 2");
    const auto run=layer==0?panostitchkit::internal::ordinaryFirstConvFixed16:layer==1?panostitchkit::internal::ordinarySecondConvFixed16:panostitchkit::internal::ordinaryThirdConvFixed16;
    const std::filesystem::path root=argv[1];
    auto weights=read(root/"weights.f16le",(layer==0?32*6*9:layer==1?32*32*9:32*32)),bias=read(root/"bias.f16le",32);
    for(unsigned trial=0;trial<3;++trial){
        auto input=read(root/("input-"+std::to_string(trial)+".f16le"),(layer==0?6*96*960:32*48*480));
        auto expected=read(root/("expected-"+std::to_string(trial)+".f16le"),32*48*480);
        const auto before=input;
        auto start=std::chrono::steady_clock::now();
        auto actual=run(input,weights,bias);
        if(!actual)throw std::runtime_error(actual.status().message);
        if(actual.value()!=expected)throw std::runtime_error("First convolution differs from signed reference trial "+std::to_string(trial));
        if(input!=before)throw std::runtime_error("Input changed");
        std::cout<<"trial="<<trial<<" half_values="<<expected.size()<<" mismatches=0 seconds="<<std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()<<'\n';
        input[0]=0x7c00;
        if(run(input,weights,bias))throw std::runtime_error("Infinite input accepted");
        input[0]=layer==0?0x4000:0xbc00;
        if(run(input,weights,bias))throw std::runtime_error("Invalid feature range accepted");
        input.pop_back();
        if(run(input,weights,bias))throw std::runtime_error("Truncated input accepted");
    }
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
