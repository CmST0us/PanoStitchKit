#pragma once
#include "panostitchkit/pis_flow_ai_warp.hpp"
#include "pis_flow_ai_temporal_fixture.hpp"
namespace ai_warp_fixture {
inline constexpr unsigned widths[]={37,960,113},heights[]={49,96,15};
inline std::vector<float> threshold(unsigned width,unsigned trial){std::vector<float> out(width);for(unsigned i=0;i<width;++i)out[i]=trial==0?0.0f:float(int(i%31)-10);return out;}
inline panostitchkit::FlowField flow(unsigned trial){auto out=ai_temporal_fixture::bidirectional(480,48,trial,0);if(!trial)for(auto&v:out.values)v=0;return out;}
inline std::uint64_t hash(const panostitchkit::Image& im){std::uint64_t h=14695981039346656037ULL;for(auto b:im.pixels)h=(h^b)*1099511628211ULL;return h;}
inline constexpr unsigned thresholdWidths[]={257,113,960},thresholdHeights[]={46,96,768};
inline panostitchkit::Image thresholdImage(unsigned w,unsigned h,unsigned eye,unsigned trial,panostitchkit::PixelFormat pf){
 auto im=ai_temporal_fixture::image(w,h,eye,trial,pf);
 for(unsigned y=0;y<h;++y)for(unsigned x=0;x<w;++x){
  unsigned alpha=trial==1?0:255;
  if(trial>=2){unsigned span=std::max(1u,(h+1)/3);unsigned bottom=(x*3)%span,top=h-1-(x*7)%span;bool valid=eye?y>=bottom:y<=top;alpha=valid?(trial==3?128:255):127;}
  im.pixels[y*im.row_stride+x*4+3]=alpha;
 }return im;
}

inline panostitchkit::DjiWarpedMaskBoundaries blendBounds(unsigned w,unsigned h,unsigned trial){
 panostitchkit::DjiWarpedMaskBoundaries out;
 for(unsigned x=0;x<w;++x){out.imageL_last_valid_row.push_back(trial==0?h-1:trial==1?h/2:(x*7)%h);out.imageR_first_valid_row.push_back(trial==0?0:trial==1?h/2:(x*11)%h);}
 return out;
}
inline std::vector<std::int32_t> blendSeam(unsigned w,unsigned h,unsigned trial){std::vector<std::int32_t> out(w);for(unsigned x=0;x<w;++x)out[x]=trial==0?h/2:(x*17)%h;return out;}

}

namespace ai_warp_fixture {
inline panostitchkit::DjiAiCompensation compensation(std::size_t w,std::size_t h,unsigned trial){
 panostitchkit::DjiAiCompensation c;
 for(unsigned eye=0;eye<2;++eye){
  auto&v=c.vertical_alpha[eye];v.resize(h);for(std::size_t y=0;y<h;++y)v[y]=trial==0?0.0f:trial==1?1.0f:float((y*37+eye*11)%101)/100.0f;
  auto&g=c.horizontal_factors[eye];g.resize(w*4);for(std::size_t x=0;x<w;++x)for(unsigned k=0;k<4;++k)g[x*4+k]=trial<2?1.0f:float(int((x*17+k*29+eye*31)%401)-100)/100.0f;
  auto&e=c.edge_gains[eye];e.resize(w*3);for(std::size_t x=0;x<w;++x)for(unsigned k=0;k<3;++k)e[x*3+k]=trial<2?0.0f:float(int((x*19+k*13+eye*71)%201)-100)/200.0f;
 }
 return c;
}
inline panostitchkit::Image compensationImage(std::size_t w,std::size_t h,unsigned eye,unsigned trial,panostitchkit::PixelFormat pf){
 auto im=thresholdImage(w,h,eye,trial,pf);
 const unsigned char alpha[]={0,127,128,251,252,253,254,255};
 for(std::size_t y=0;y<h;++y)for(std::size_t x=0;x<w;++x)im.pixels[y*im.row_stride+4*x+3]=alpha[(x+y*3+eye)%8];
 return im;
}
}
