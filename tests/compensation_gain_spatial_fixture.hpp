#pragma once
#include "compensation_gain_interpolation_fixture.hpp"
namespace compensation_gain_spatial_fixture {
inline constexpr unsigned sizes[]={2,3,4,7,16,32,63,64};
struct Input {
 panostitchkit::DjiCompensationBlockGains gains;
 std::array<std::vector<float>,2> means;
 panostitchkit::DjiCompensationBlocks blocks;
};
inline Input input(unsigned shape,unsigned trial){
 Input in;auto n=sizes[shape];in.gains.classes.resize(n);in.blocks.peak_groups.resize(n);for(auto&v:in.gains.values)v.resize(n);for(auto&v:in.means)v.resize(n);
 std::uint32_t seed=shape*101+trial*137+1;auto random=[&](){seed=1664525u*seed+1013904223u;return seed;};
 for(unsigned i=0;i<n;++i){in.gains.classes[i]=(trial+i)%5;
  in.blocks.peak_groups[i]=trial%4==0?0:trial%4==1?int(i):trial%4==2?int(i%2):int(i/3);
  for(unsigned c=0;c<6;++c)in.gains.values[c][i]=0.5f+float(random()%1001)/1000;
  for(unsigned eye=0;eye<2;++eye){float mean=float(random()%1001)/1000;
   switch(trial%8){case 0:mean=0;break;case 1:mean=0.5f;break;case 2:mean=i%2?0:1;break;case 3:mean=float(i)/float(n);break;case 4:mean=float(n-i)/float(n);break;case 5:mean*=0.0001f;break;case 6:mean=i==n/2?1:0;break;}
   if(eye&&trial%3==0)mean=1-mean;
   in.means[eye][i]=mean;
  }
 }
 return in;
}
inline std::uint64_t hash(const panostitchkit::DjiCompensationSpatialGains& out){return compensation_gain_interpolation_fixture::hash({out.gains,out.means});}
}
