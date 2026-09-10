#pragma once
#include "panostitchkit/flow.hpp"
#include <cstdint>
#include <cstring>
namespace ai_temporal_fixture {
inline constexpr std::size_t widths[]={37,480,17}, heights[]={49,48,7};
inline panostitchkit::Image image(std::size_t w,std::size_t h,unsigned eye,unsigned frame,panostitchkit::PixelFormat format) {
    panostitchkit::Image out;out.width=w;out.height=h;out.format=format;out.row_stride=w*4+16;out.pixels.resize(h*out.row_stride,0xa5);
    for(std::size_t y=0;y<h;++y)for(std::size_t x=0;x<w;++x)for(unsigned c=0;c<4;++c){
        unsigned value=(x*13+y*7+c*37+eye*53)%256;
        if(x%4==0)value=128;else if(x%4==1)value=(value+frame)%256;else if(x%4==2)value=(value+frame*71)%256;
        out.pixels[y*out.row_stride+x*4+c]=std::uint8_t(value);
    }
    return out;
}
inline panostitchkit::FlowField flow(std::size_t w,std::size_t h,unsigned frame){
    panostitchkit::FlowField out;out.width=w;out.height=h;out.row_stride=w*2+8;out.values.resize(h*out.row_stride,0);
    for(std::size_t y=0;y<h;++y)for(std::size_t x=0;x<w;++x){
        out.values[y*out.row_stride+x*2]=float(int((y*w+x)%193)-96)*0.003921569f+frame*0.03125f;
        out.values[y*out.row_stride+x*2+1]=float(int((x+y*3)%23)-11)*0.03125f+frame*0.015625f;
    }
    return out;
}
inline panostitchkit::FlowField bidirectional(std::size_t w,std::size_t h,unsigned frame,unsigned eye) {
    auto out=flow(w,h,frame);
    constexpr float edges[]={-8.0f,-7.0f,-0.0f,0.0f,7.0f,8.0f,-0.00000001f,0.00000001f};
    std::uint32_t seed=0x9123ab17U+frame*73+eye*97;
    for(std::size_t y=0;y<h;++y)for(std::size_t x=0;x<w*2;++x){
        seed=seed*1664525U+1013904223U;
        float value=float(int(seed%40001U)-20000)*0.001f;
        if(x%9<4)value=edges[(x+y+frame+eye)%8];
        out.values[y*out.row_stride+x]=value;
    }
    return out;
}
inline std::uint64_t hash(const std::vector<float>& values){
    std::uint64_t h=UINT64_C(14695981039346656037);
    for(float v:values){std::uint32_t bits;std::memcpy(&bits,&v,4);for(unsigned i=0;i<4;++i)h=(h^((bits>>(i*8))&255U))*UINT64_C(1099511628211);}return h;
}
}
