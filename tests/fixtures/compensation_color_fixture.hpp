#pragma once
#include "compensation_histogram_fixture.hpp"
#include <cmath>
#include <sstream>
namespace compensation_color_fixture {
inline constexpr unsigned widths[]={1,25,64,65,257,960,17,3};
inline constexpr unsigned heights[]={1,7,8,9,96,384,2048,8192};
struct Input {
 panostitchkit::Image first,second;
 panostitchkit::DjiCompensationHistogram histogram;
 panostitchkit::DjiCompensationGrayStatistics gray;
 panostitchkit::DjiCompensationBlocks blocks;
};
inline Input input(unsigned shape,unsigned fmt,unsigned trial){
 Input in;auto w=widths[shape],h=heights[shape];auto pf=fmt?panostitchkit::PixelFormat::bgra8:panostitchkit::PixelFormat::rgba8;
 in.first=compensation_histogram_fixture::input(w,h,0,trial%6,pf);in.second=compensation_histogram_fixture::input(w,h,1,trial%6,pf);in.histogram.comparison=in.first;
 in.histogram.valid_left.resize(w);in.histogram.valid_right.resize(w);in.blocks.column_blocks.resize(w);
 for(unsigned x=0;x<w;++x){
  in.blocks.column_blocks[x]=x%64;
  in.histogram.valid_left[x]=trial==0?0:trial==1?h/2:trial==2?h-(x%3):h;
  in.histogram.valid_right[x]=trial==0?0:trial==1?h/2:trial==2?h-(x%5):h;
  for(unsigned y=0;y<h;++y){
   auto offset=y*in.histogram.comparison.row_stride+x*4;
   auto* mask=in.histogram.comparison.pixels.data()+offset;
   unsigned char value=trial>=6?0:trial==0?255:((x+y)%4==0?128:(x+y)%4==1?127:(x+y)%4==2?255:0);
   mask[0]=mask[1]=mask[2]=value;mask[3]=255;
   for(unsigned eye=0;eye<2;++eye){auto& image=eye?in.second:in.first;auto*pixel=image.pixels.data()+y*image.row_stride+x*4;
    if(trial>=3&&trial!=5)pixel[3]=255;
    if(trial==5){constexpr unsigned char alpha[]={0,127,128,251,252,253,254,255};pixel[3]=alpha[(x+y+eye)%8];}
   }
  }
 }
 for(unsigned b=0;b<64;++b){
  auto put=[&](unsigned plane,float v){std::memcpy(&in.gray.metadata[128+plane*64+b],&v,4);};
  put(0,trial==7?std::nextafter(0.75f,0.0f):0.75f);
  put(1,trial==8?std::nextafter(0.99f,0.0f):0.99f);
  put(2,trial==9?0.3f:0.2f);put(3,0.0f);
  in.gray.metadata[384+b]=trial==10?4:b%4;
  if(trial==11){in.histogram.valid_left[b%w]=h-h/20;in.histogram.valid_right[b%w]=h;}
 }
 return in;
}
// Exercise the connected source statistics path on image-derived metadata.
inline Input integratedInput(unsigned shape,unsigned fmt,unsigned trial){
 auto in=input(shape+3,fmt,trial+2);
 auto histogram=panostitchkit::collectDjiCompensationHistogram(in.first.view(),in.second.view(),0.6f,0.15f);
 if(!histogram)throw std::runtime_error(histogram.status().message);
 auto summary=panostitchkit::reduceDjiCompensationHistogram(histogram.value());if(!summary)throw std::runtime_error(summary.status().message);
 // Keep adjusted blocks nonempty; width/64 == 1 can produce empty native blocks.
 unsigned w=unsigned(in.first.width),n=std::max(1u,std::min(64u,w/3)),bw=w/n;std::vector<std::int32_t> centers(n);
 for(unsigned i=0;i<n;++i)centers[i]=i*bw+bw/2;
 auto boundary=panostitchkit::searchDjiCompensationBoundary(summary.value(),histogram.value(),in.first.height,bw,centers,0.8f);
 if(!boundary)throw std::runtime_error(boundary.status().message);
 std::array<std::vector<float>,2> previous;for(auto&p:previous)p.assign(n,0.0f);
 auto gray=panostitchkit::calculateDjiCompensationGrayStatistics(boundary.value().filtered,boundary.value().blocks,boundary.value().areas,bw,previous,0.15f);
 if(!gray){std::ostringstream message;message<<gray.status().message<<" shape="<<shape<<" fmt="<<fmt<<" trial="<<trial<<" ends=";for(auto v:boundary.value().blocks.ends)message<<v<<',';throw std::runtime_error(message.str());}
 in.histogram=std::move(histogram.value());in.blocks=std::move(boundary.value().blocks);in.gray=std::move(gray.value());return in;
}
inline std::uint64_t hash(const panostitchkit::DjiCompensationColorStatistics& v){
 std::uint64_t h=1469598103934665603ULL;auto mix=[&](auto value){std::uint32_t u;std::memcpy(&u,&value,4);for(unsigned i=0;i<4;++i)h=(h^((u>>(i*8))&255))*1099511628211ULL;};
 for(auto x:v.counts)mix(x);for(const auto*p:{&v.y,&v.cr,&v.cb})for(auto x:*p)mix(x);return h;
}
}
