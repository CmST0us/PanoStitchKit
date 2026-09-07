#pragma once
#include "edge_compensation_mask_fixture.hpp"
#include <cstring>
namespace edge_compensation_light_fixture {
inline constexpr unsigned widths[]={1,17,64,257,960,1920},heights[]={1,9,31,129,384,1024};
struct Input {panostitchkit::Image image,mask;std::vector<std::int32_t> left,right;};
inline Input input(unsigned shape,unsigned eye,unsigned trial,unsigned format){
 using namespace panostitchkit;unsigned w=widths[shape],h=heights[shape];Input a;
 a.image=ai_temporal_fixture::image(w,h,eye,trial,format?PixelFormat::bgra8:PixelFormat::rgba8);
 a.mask=ai_temporal_fixture::image(w,h,0,trial,PixelFormat::rgba8);a.left.resize(w);a.right.resize(w);
 for(unsigned x=0;x<w;++x){a.left[x]=trial==0||trial==1?int(h):int(h*(.5f+float((x+trial)%11)/20));a.right[x]=trial==0||trial==1?int(h):int(h*(.5f+float((x*3+trial)%11)/20));if(trial==5&&x%3==0)a.left[x]=0;
 for(unsigned y=0;y<h;++y){auto* p=&a.image.pixels[y*a.image.row_stride+x*4];p[3]=trial<2?255:static_cast<unsigned char>(251+(x+y+trial)%5);if(trial==1)for(unsigned c=0;c<3;++c)p[c]=128;
 auto* m=&a.mask.pixels[y*a.mask.row_stride+x*4];m[0]=trial<2?255:((x+y)%5?255:0);m[1]=255-m[0];m[2]=(x*7+y)%256;m[3]=0;
 }}return a;
}
inline std::uint64_t hash(const panostitchkit::DjiEdgeCompensationLightStatistics& r){std::uint64_t h=14695981039346656037ULL;auto add=[&](const auto& v){for(auto value:v){std::uint32_t bits;std::memcpy(&bits,&value,4);for(unsigned j=0;j<4;++j)h=(h^((bits>>(j*8))&255))*1099511628211ULL;}};for(const auto& v:r.curves)add(v);add(r.histogram);add(r.infos);return h;}
}
