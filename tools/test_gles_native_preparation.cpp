#include "../src/internal/ai_prepare_gles.hpp"
#include "panostitchkit/pis_flow_ai_resample.hpp"
#include <algorithm>
#include <chrono>
#include <iostream>
#include <stdexcept>
using namespace panostitchkit;
template<class T>T take(Result<T> r){if(!r)throw std::runtime_error(r.status().message);return std::move(r.value());}
static Image pattern(std::size_t w,std::size_t h,PixelFormat format,unsigned eye){
    auto image=take(Image::allocate(w,h,format));
    for(std::size_t y=0;y<h;++y)for(std::size_t x=0;x<w;++x){
        auto* p=image.pixels.data()+y*image.row_stride+x*4;
        p[0]=20+150*x/w;p[1]=35+160*y/h;p[2]=eye?180:70;
        p[3]=(x>w/4 && x<w*3/4)?255:0;
    }
    return image;
}
static void compare(const Image& a,const Image& b){
    if(a.width!=b.width || a.height!=b.height || a.format!=b.format)throw std::runtime_error("Geometry/format differs");
    unsigned max=0;
    for(std::size_t y=0;y<a.height;++y)for(std::size_t x=0;x<a.width*4;++x)
        max=std::max(max,unsigned(std::abs(int(a.pixels[y*a.row_stride+x])-int(b.pixels[y*b.row_stride+x]))));
    // Broad enough for native sampler rounding; detects orientation/channel,
    // cascade, mask and stale-texture errors. This is not a parity threshold.
    if(max>4)throw std::runtime_error("Native preparation ramp differs by "+std::to_string(max));
}
int main()try{
    for(auto shape:{std::pair<std::size_t,std::size_t>{960,192},{1920,480},{960,192}})
        for(auto format:{PixelFormat::bgra8,PixelFormat::rgba8}){
            auto a=pattern(shape.first,shape.second,format,0),b=pattern(shape.first,shape.second,format,1);
            auto ref=take(prepareDjiAiImages(a.view(),b.view(),480,48));
            auto fast=take(internal::prepareAiImagesGles(a.view(),b.view(),480,48));
            for(unsigned eye=0;eye<2;++eye){compare(ref.model[eye],fast.model[eye]);compare(ref.seam[eye],fast.seam[eye]);compare(ref.motion[eye],fast.motion[eye]);}
            auto cp=take(internal::prepareCompensationImagesGles(a.view(),b.view(),384,146));
            auto crop=take(resampleDjiAiImages(a.view(),b.view(),384,146,DjiAiImageResampling::linear_half));
            auto blur=take(resampleDjiAiImages(crop[0].view(),crop[1].view(),384,146,DjiAiImageResampling::gaussian_sigma_1_5));
            for(unsigned eye=0;eye<2;++eye){compare(crop[eye],cp.cropped[eye]);compare(blur[eye],cp.statistics[eye]);}
        }
    auto a=pattern(960,192,PixelFormat::bgra8,0),b=pattern(960,192,PixelFormat::bgra8,1);
    if(internal::prepareAiImagesGles({},b.view(),480,48) || internal::prepareCompensationImagesGles(a.view(),b.view(),0,146))
        throw std::runtime_error("Invalid input accepted");
    for(bool fast:{false,true}){
        auto start=std::chrono::steady_clock::now();
        for(unsigned i=0;i<20;++i){
            if(fast)take(internal::prepareAiImagesGles(a.view(),b.view(),480,48));
            else take(prepareDjiAiImages(a.view(),b.view(),480,48));
        }
        std::cout<<"fused="<<fast<<" prepare_ms="<<std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count()/20<<'\n';
    }
    std::cout<<"native preparation: geometry, channels, alpha, cascade, reuse and rejection passed\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
