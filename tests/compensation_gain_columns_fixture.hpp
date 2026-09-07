#pragma once
#include "compensation_gain_spatial_fixture.hpp"
namespace compensation_gain_columns_fixture {
struct Input {
 panostitchkit::DjiCompensationBlockGains gains;
 std::array<std::vector<float>,2> means,gray;
 panostitchkit::DjiCompensationBlocks blocks;
 std::size_t render_width=0;
 bool include_dsp=false;
};
inline Input input(unsigned shape,unsigned trial){
 const std::vector<unsigned> widths{1,7,65,96,480,1920,4093,16384};
 const std::vector<unsigned> counts{1,2,3,4,7,16,32,64};
 auto width=widths.at(shape),n=counts.at(trial%8);Input in;
 const std::vector<unsigned> renders{1,3,width,width+1,width/2+1,std::min(width*2,16384u),std::min(width*3+7,16384u),16384};
 in.render_width=renders.at((trial/8)%8);if(in.render_width>16384)in.render_width=16384;in.include_dsp=trial%3!=0;
 in.blocks.ends.resize(n);in.gains.classes.resize(n);for(auto& v:in.gains.values)v.resize(n);for(auto& v:in.means)v.resize(n);for(auto& v:in.gray)v.resize(width);
 std::uint32_t seed=shape*101+trial*137+1;auto random=[&](){seed=1664525u*seed+1013904223u;return seed;};
 for(unsigned i=0;i<n;++i){in.blocks.ends[i]=int((i+1)*width/n);in.gains.classes[i]=(trial+i)%5;
  for(unsigned c=0;c<6;++c)in.gains.values[c][i]=0.5f+float(random()%1001)/1000;
  for(unsigned eye=0;eye<2;++eye)in.means[eye][i]=float(random()%1001)/1000;
 }
 for(unsigned eye=0;eye<2;++eye)for(unsigned x=0;x<width;++x){float gray=float(random()%255001)/1000;
  switch(trial%5){case 0:gray=0;break;case 1:gray=255;break;case 2:gray=float(x)*255.0f/float(width);break;case 3:gray=x%2?255:0;break;}
  in.gray[eye][x]=gray;
 }
 return in;
}
inline std::vector<std::uint32_t> words(const panostitchkit::DjiCompensationColumnGains& out){std::vector<std::uint32_t> r;for(const auto* buffers:{&out.render,&out.dsp})for(const auto& v:*buffers)for(float f:v){std::uint32_t u;std::memcpy(&u,&f,4);r.push_back(u);}return r;}
inline std::uint64_t hash(const panostitchkit::DjiCompensationColumnGains& out){std::uint64_t h=1469598103934665603ULL;for(auto u:words(out))for(unsigned b=0;b<4;++b){h^=(u>>(8*b))&255;h*=1099511628211ULL;}return h;}
}
