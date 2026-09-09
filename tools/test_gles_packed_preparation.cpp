// Generated pixels only. Compare the unchanged framebuffer readback against
// compute packing, including ownership, shape reuse and later GL operations.
#include "../src/gpu_compute_backend.hpp"
#include <array>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
using namespace panostitchkit;
namespace {
void require(bool ok,const char* message){if(!ok)throw std::runtime_error(message);}
template<class T>T take(Result<T> r){if(!r)throw std::runtime_error(r.status().message);return std::move(r).value();}
struct Environment {
    bool existed;std::string saved;
    Environment():existed(std::getenv("PSK_GLES_PACK_READBACK")!=nullptr),
        saved(existed?std::getenv("PSK_GLES_PACK_READBACK"):""){}
    ~Environment(){if(existed)setenv("PSK_GLES_PACK_READBACK",saved.c_str(),1);else unsetenv("PSK_GLES_PACK_READBACK");}
};
std::unique_ptr<internal::GpuComputeBackendImpl> backend(bool packed){
    require(setenv("PSK_GLES_PACK_READBACK",packed?"1":"0",1)==0,"Cannot set readback mode");
    auto result=take(internal::createGlesComputeBackend());
    require(!result->deviceInfo().software_rasterizer,"Hardware GLES renderer required");
    return result;
}
Image pattern(std::size_t w,std::size_t h,PixelFormat format,unsigned seed){
    auto result=take(Image::allocate(w,h,format));
    result.row_stride=w*4+20;result.pixels.resize(result.row_stride*h,0xCD);
    std::uint32_t random=seed+1;
    for(std::size_t y=0;y<h;++y)for(std::size_t x=0;x<w;++x){
        auto* p=result.pixels.data()+y*result.row_stride+x*4;
        for(unsigned c=0;c<3;++c){random=random*1664525u+1013904223u;p[c]=random>>24;}
        if(x<32)for(unsigned c=0;c<3;++c)p[c]=seed%2?255:0;
        p[3]=(x+y*3+seed*7)%256;
    }
    return result;
}
void exact(const Image& a,const Image& b){
    require(a.width==b.width && a.height==b.height && a.format==b.format,"Readback geometry or format differs");
    for(std::size_t y=0;y<a.height;++y)
        require(std::memcmp(a.pixels.data()+y*a.row_stride,b.pixels.data()+y*b.row_stride,a.width*4)==0,
            "Packed pixels differ from framebuffer readback");
}
void exact(const DjiAiPreparedImages& a,const DjiAiPreparedImages& b){
    for(unsigned eye=0;eye<2;++eye){exact(a.model[eye],b.model[eye]);exact(a.seam[eye],b.seam[eye]);exact(a.motion[eye],b.motion[eye]);}
}
}
int main()try{
    Environment environment;
    auto reference=backend(false),packed=backend(true);
    DjiAiPreparedImages retained,snapshot;
    bool haveRetained=false;unsigned count=0;
    // Equal byte counts with different dimensions, shrinking/growing storage,
    // one pixel, odd strides, and a motion image just above the packed limit.
    const std::array<std::pair<unsigned,unsigned>,9> sizes{{{480,48},{240,96},{13,7},{960,96},{961,96},{13,97},{319,71},{1,1},{480,48}}};
    for(auto format:{PixelFormat::bgra8,PixelFormat::rgba8}){
        unsigned step=0;
        for(auto [mw,mh]:sizes){
            const auto w=step%3==0?960u:step%3==1?1920u:1003u;
            const auto h=step%3==0?98u:step%3==1?480u:769u;
            auto a=pattern(w,h,format,step),b=pattern(w,h,format,step+31);
            auto expected=take(reference->aiPrepare(a.view(),b.view(),mw,mh));
            auto actual=take(packed->aiPrepare(a.view(),b.view(),mw,mh));
            exact(expected,actual);
            if(haveRetained)exact(retained,snapshot);
            retained=std::move(actual);snapshot=retained;haveRetained=true;
            // Exercise another image-reading API after the SSBO binding/map.
            auto x=take(reference->aiResample(a.view(),b.view(),79,23,DjiAiImageResampling::linear_half));
            auto y=take(packed->aiResample(a.view(),b.view(),79,23,DjiAiImageResampling::linear_half));
            for(unsigned eye=0;eye<2;++eye)exact(x[eye],y[eye]);
            require(!packed->aiPrepare(a.view(),b.view(),0,mh),"Zero motion width accepted");
            exact(expected,take(packed->aiPrepare(a.view(),b.view(),mw,mh)));
            ++count;++step;
        }
    }
    packed.reset();exact(retained,snapshot);
    packed=backend(true);
    auto a=pattern(960,98,PixelFormat::bgra8,91),b=pattern(960,98,PixelFormat::bgra8,97);
    exact(take(reference->aiPrepare(a.view(),b.view(),480,48)),take(packed->aiPrepare(a.view(),b.view(),480,48)));
    exact(retained,snapshot);
    std::cout<<"packed preparation: "<<count<<" cases exact; padding, channels, shape reuse, fallback, rejection, subsequent readback and destruction passed\n";
    return 0;
}catch(const std::exception& e){std::cerr<<"Packed preparation failed: "<<e.what()<<'\n';return 1;}
