#include "internal/ordinary_rknn.hpp"
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
using namespace panostitchkit;
namespace {
void require(bool good,const std::string& message){if(!good)throw std::runtime_error(message);}
void check(Status s){require(bool(s),s.message);}
template<class T>T take(Result<T> result){check(result.status());return std::move(result).value();}
struct Environment {
    bool existed=false;std::string previous;
    Environment(){if(const char* p=std::getenv("PSK_RKNN_NATIVE_INPUT")){existed=true;previous=p;}}
    ~Environment(){if(existed)setenv("PSK_RKNN_NATIVE_INPUT",previous.c_str(),1);else unsetenv("PSK_RKNN_NATIVE_INPUT");}
};
std::array<Image,2> makeImages(unsigned seed){
    std::array<Image,2> images;
    for(unsigned eye=0;eye<2;++eye){
        auto& image=images[eye];image.width=960;image.height=96;
        image.format=seed%2?PixelFormat::bgra8:PixelFormat::rgba8;
        image.row_stride=960*4+17;image.pixels.assign(image.row_stride*96,0xa7);
        std::uint32_t random=seed*77+eye*123+1;
        for(unsigned y=0;y<96;++y)for(unsigned x=0;x<960;++x){
            auto* pixel=image.pixels.data()+y*image.row_stride+x*4;
            for(unsigned channel=0;channel<3;++channel){random=random*1664525u+1013904223u;
                pixel[channel]=seed==0?0:seed==1?255:std::uint8_t(random>>16);}
            const std::uint8_t alpha[]={0,127,128,255};pixel[3]=seed<2?255:alpha[(x+y+eye+seed)%4];
        }
    }
    return images;
}
void same(const DjiPisFlowAiCoreMlOutput& a,const DjiPisFlowAiCoreMlOutput& b,const char* message){
    require(a.half_bits==b.half_bits,message);
}
}
int main(int argc,char** argv)try {
    require(argc==2 || (argc==3 && std::string(argv[2])=="--int8"),"Usage: test_rknn_native_input model.rknn [--int8]");Environment environment;
    const bool quantized=argc==3;
    internal::OrdinaryRknnModel reference,native;
    setenv("PSK_RKNN_NATIVE_INPUT","0",1);
    require(!reference.initialize(argv[1],!quantized) && !reference.ready(),"Wrong model precision accepted");
    check(reference.initialize(argv[1],quantized));
    setenv("PSK_RKNN_NATIVE_INPUT","1",1);
    if(quantized){require(!native.initialize(argv[1],true) && !native.ready(),"INT8 accepted native FP16 binding");setenv("PSK_RKNN_NATIVE_INPUT","0",1);}
    check(native.initialize(argv[1],quantized));
    std::array<std::vector<float>,2> generic;
    for(auto& input:generic)input.resize(3*96*960);
    for(unsigned trial=0;trial<8;++trial){
        auto images=makeImages(trial);const auto saved=images;
        const auto expected=take(reference.predictImages(images[0].view(),images[1].view()));
        if(quantized){
            auto a=take(packDjiAiCoreMlInput(images[0].view())),b=take(packDjiAiCoreMlInput(images[1].view()));
            same(expected,take(reference.predict(a,b)),"UINT8 image packing differs from FP32 API");
        }
        same(expected,take(native.predictImages(images[0].view(),images[1].view())),"Native image output differs");
        for(unsigned eye=0;eye<2;++eye)for(std::size_t n=0;n<generic[eye].size();++n)
            generic[eye][n]=float((n*17+eye*23+trial*29)%4081)/16.f;
        same(take(reference.predict(generic[0],generic[1])),take(native.predict(generic[0],generic[1])),
            "Generic fractional prediction changed after native binding");
        same(expected,take(native.predictImages(images[0].view(),images[1].view())),"Native binding not restored after generic input");
        auto invalid=images[0].view();invalid.width=959;
        require(!native.predictImages(invalid,images[1].view()),"Invalid native image accepted");
        generic[0][0]=std::numeric_limits<float>::quiet_NaN();
        require(!native.predict(generic[0],generic[1]),"Nonfinite generic input accepted");
        same(expected,take(native.predictImages(images[0].view(),images[1].view())),"Rejected input changed subsequent prediction");
        require(images[0].pixels==saved[0].pixels && images[1].pixels==saved[1].pixels,"Source image or padding changed");
        std::cout<<"trial="<<trial<<" native_generic_alternation=exact invalid_recovery=exact\n";
    }
    native.reset();require(!native.ready(),"Reset retained model");
    const auto images=makeImages(5);
    require(!native.predictImages(images[0].view(),images[1].view()),"Prediction after reset succeeded");
    check(native.initialize(argv[1],quantized));
    same(take(reference.predictImages(images[0].view(),images[1].view())),take(native.predictImages(images[0].view(),images[1].view())),"Reset replay differs");
    std::cout<<"passed="<<(quantized?"quantized_uint8":"native_fp16")<<"_RKNN_images_mixed_float_API_padding_invalid_reset\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
