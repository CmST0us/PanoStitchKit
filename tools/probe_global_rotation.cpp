// Cross-platform mathematical fixture generator, not a fidelity pass/fail test.
#include "panostitchkit/gpu_compute.hpp"
#include "panostitchkit/eis_global_render.hpp"
#include "panostitchkit/metal_gpu.hpp"
#include <array>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
using namespace panostitchkit;
int main(int argc,char**argv)try {
    if(argc!=3)throw std::runtime_error("Usage: probe_global_rotation metal|gles NEW-directory");
    const std::string mode=argv[1];
    if(mode!="metal"&&mode!="gles")throw std::runtime_error("Unknown backend");
    if(!std::filesystem::create_directory(argv[2]))throw std::runtime_error("Output directory exists");
    GpuComputeSession session;
    MetalGpuSession metal;
    auto status=mode=="metal"?metal.initialize():session.initialize(GpuComputeBackend::opengl_es);
    if(!status)throw std::runtime_error(status.message);
    const std::array<std::array<float,9>,4> matrices={{{1,0,0,0,1,0,0,0,1},{0,-1,0,1,0,0,0,0,1},{1,0,0,0,0.6f,-0.8f,0,0.8f,0.6f},{0.36f,-0.8f,0.48f,0.48f,0.6f,0.64f,-0.8f,0,0.6f}}};
    unsigned cases=0;std::size_t total=0,differences=0;
    for(unsigned pattern=0;pattern<2;++pattern){
        auto source=Rgba16FloatImage::allocate(127,65);if(!source)throw std::runtime_error(source.status().message);
        for(std::size_t i=0;i<source.value().half_bits.size();++i){
            float value=pattern?float(int((i*73+19)%4096)-256)/1024.0f:float((i/4)%127)/128.0f;
            source.value().half_bits[i]=encodeIeee754Binary16(value);
        }
        for(auto size:std::array<std::array<unsigned,2>,5>{{{1,1},{16,8},{31,17},{64,32},{113,15}}})for(unsigned m=0;m<matrices.size();++m){
            DjiEisGlobalRotation3 matrix;matrix.values=matrices[m];
            auto gpu=mode=="metal"?metal.renderDjiOsmo360GlobalRotationRgba16Float(source.value().view(),matrix,size[0],size[1]):session.renderGlobalRotationRgba16Float(source.value().view(),matrix,size[0],size[1]);
            auto cpu=renderDjiOsmo360GlobalRotationRgba16Float(source.value().view(),matrix,size[0],size[1]);
            if(!gpu||!cpu)throw std::runtime_error(!gpu?gpu.status().message:cpu.status().message);
            auto stem=std::to_string(pattern)+"-"+std::to_string(m)+"-"+std::to_string(size[0])+"x"+std::to_string(size[1]);
            for(unsigned backend=0;backend<2;++backend){
                const auto& data=backend?cpu.value().half_bits:gpu.value().half_bits;
                std::ofstream f(std::filesystem::path(argv[2])/(stem+(backend?"-cpu.u16le":"-gpu.u16le")),std::ios::binary);
                if(!f.write(reinterpret_cast<const char*>(data.data()),data.size()*2))throw std::runtime_error("Write failed");
            }
            std::size_t diff=0;for(std::size_t i=0;i<gpu.value().half_bits.size();++i)diff+=gpu.value().half_bits[i]!=cpu.value().half_bits[i];
            std::cout<<stem<<" cpu_gpu_differences="<<diff<<" components="<<gpu.value().half_bits.size()<<'\n';
            total+=gpu.value().half_bits.size();differences+=diff;++cases;
        }
    }
    std::cout<<"diagnostic_only=1 cases="<<cases<<" components="<<total<<" differences="<<differences<<'\n';
    return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
