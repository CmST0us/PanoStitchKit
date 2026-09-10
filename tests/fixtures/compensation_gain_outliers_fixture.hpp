#pragma once
#include "compensation_gain_interpolation_fixture.hpp"
namespace compensation_gain_outliers_fixture {
inline constexpr unsigned sizes[]={6,7,8,16,31,32,63,64};
struct Input {panostitchkit::DjiCompensationBlockGains gains;panostitchkit::DjiCompensationAreas areas;};
inline Input input(unsigned shape,unsigned trial){
 Input in;auto n=sizes[shape];in.gains.classes.resize(n);in.areas.overlap_valid.resize(n);for(auto&v:in.gains.values)v.resize(n);
 std::uint32_t seed=shape*101+trial*137+1;auto random=[&](){seed=1664525u*seed+1013904223u;return seed;};
 for(unsigned i=0;i<n;++i){in.gains.classes[i]=(trial+i)%5;in.areas.overlap_valid[i]=(trial+i/3)%2;
  for(unsigned c=0;c<6;++c){float value=1.0f;
   if(trial%8==1)value=0.75f+float(random()%501)/1000.0f;
   if(trial%8==2)value=i==n/2?2.0f:1.0f;
   if(trial%8==3)value=i==n/2?0.1f:1.0f;
   if(trial%8==4)value=0.95f+float(random()%101)/1000.0f;
   if(trial%8==5)value=i%2?1.0f:1.5f;
   if(trial%8==6)value=0.9f+float(i)*0.01f;
   if(trial%8==7)value=0.8f+float(c)*0.075f;
   in.gains.values[c][i]=value;
  }
 }
 return in;
}
inline std::uint64_t hash(const panostitchkit::DjiCompensationBlockGains& gains){panostitchkit::DjiCompensationGainInterpolation value;value.gains=gains;return compensation_gain_interpolation_fixture::hash(value);}
}
