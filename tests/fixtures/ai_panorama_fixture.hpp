#pragma once
#include "panostitchkit/pis_flow_ai_pipeline.hpp"
namespace ai_panorama_fixture {
inline constexpr unsigned shapes[][3]={{31,33,17},{960,384,128},{2048,512,512},{8192,2048,960}};
inline panostitchkit::Image image(unsigned shape,unsigned eye,unsigned format){
 const auto* d=shapes[shape];panostitchkit::Image out;out.width=d[0];out.height=eye==2?d[2]:d[1];out.row_stride=out.width*4+16;out.format=format?panostitchkit::PixelFormat::bgra8:panostitchkit::PixelFormat::rgba8;out.pixels.assign(out.row_stride*out.height,0xa7);
 for(unsigned y=0;y<out.height;++y)for(unsigned x=0;x<out.width;++x)for(unsigned c=0;c<4;++c)out.pixels[y*out.row_stride+x*4+c]=(x*17+y*31+eye*73+c*43+(x*y)%199)%256;
 return out;
}
inline std::uint64_t hash(const panostitchkit::Image& im){std::uint64_t h=14695981039346656037ULL;for(auto b:im.pixels)h=(h^b)*1099511628211ULL;return h;}
}
