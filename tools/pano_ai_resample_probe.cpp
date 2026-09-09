#include "../src/gpu_compute_backend.hpp"
#include "../tests/ai_resample_golden.hpp"
#include "../tests/pis_flow_ai_temporal_fixture.hpp"
#include <iostream>
#include <stdexcept>
#include <filesystem>
#include <fstream>
int main(int argc,char** argv)try{
    using namespace panostitchkit;using namespace ai_resample_fixture;
    bool native=false;std::filesystem::path dump;
    for(int i=1;i<argc;++i){const std::string arg=argv[i];
        if(arg=="--native")native=true;
        else if(arg=="--output" && i+1<argc)dump=argv[++i];
        else throw std::runtime_error("Usage: pano_ai_resample_probe [--native] [--output new_directory]");
    }
#if !defined(__APPLE__)
    if(native)throw std::runtime_error("Native reference requires Apple Metal");
#endif
    std::unique_ptr<internal::GpuComputeBackendImpl> backend;
    if(!native){auto created=internal::createGlesComputeBackend();if(!created)throw std::runtime_error(created.status().message);backend=std::move(created.value());}
    if(!dump.empty() && !std::filesystem::create_directory(dump))throw std::runtime_error("Output directory exists");
    unsigned failures=0;
    for(unsigned op=0;op<2;++op)for(unsigned fmt=0;fmt<2;++fmt)for(unsigned shape=0;shape<4;++shape){
        const auto pf=fmt?PixelFormat::bgra8:PixelFormat::rgba8;
        const auto a=ai_temporal_fixture::image(sw[shape],sh[shape],0,1,pf),b=ai_temporal_fixture::image(sw[shape],sh[shape],1,2,pf);
        const auto operation=op?DjiAiImageResampling::gaussian_sigma_1_5:DjiAiImageResampling::linear_half;
        auto result=native?resampleDjiAiImages(a.view(),b.view(),dw[shape],dh[shape],operation):backend->aiResample(a.view(),b.view(),dw[shape],dh[shape],operation);
        if(!result)throw std::runtime_error(result.status().message);
        for(unsigned eye=0;eye<2;++eye){
            const auto& image=result.value()[eye];
            if(image.format!=pf || image.width!=dw[shape] || image.height!=dh[shape])throw std::runtime_error("Output contract differs");
            std::uint64_t actual=UINT64_C(14695981039346656037);
            for(auto v:image.pixels)actual=(actual^v)*UINT64_C(1099511628211);
            const bool match=actual==hashes[op][fmt][shape][eye];failures+=!match;
            if(!dump.empty()){
                const auto name=std::to_string(op)+"-"+std::to_string(fmt)+"-"+std::to_string(shape)+"-"+std::to_string(eye)+".raw";
                std::ofstream file(dump/name,std::ios::binary);file.write(reinterpret_cast<const char*>(image.pixels.data()),image.pixels.size());
                file.close();if(!file)throw std::runtime_error("Output write failed");
            }
            std::cout<<"op="<<op<<" format="<<fmt<<" shape="<<shape<<" eye="<<eye<<" hash="<<std::hex<<actual<<std::dec<<" match="<<match<<'\n';
        }
    }
    std::cout<<"failed_hashes="<<failures<<" total=32\n";return failures?1:0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
