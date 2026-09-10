#pragma once
#include "panostitchkit/pis_flow_ai_warp.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
namespace compensation_gain_interpolation_fixture {
inline constexpr unsigned sizes[]={2,3,4,7,16,32,63,64};
struct Input {
 panostitchkit::DjiCompensationBlockGains gains;
 panostitchkit::DjiCompensationGrayStatistics gray;
 panostitchkit::DjiCompensationBlocks blocks;
 panostitchkit::DjiCompensationAreas areas;
 unsigned width;
};
inline Input input(unsigned shape,unsigned trial){
 Input in;auto n=sizes[shape];in.width=n*30+trial%17;in.gains.classes.resize(n);in.blocks.centers.resize(n);in.areas.initial_flags.resize(n);in.areas.mismatch.resize(n);in.areas.overlap_valid.resize(n);
 for(auto&v:in.gains.values)v.resize(n);for(auto&m:in.gray.means)m.resize(n);for(auto&h:in.gray.normalized_histogram)h.resize(n*24);
 std::uint32_t seed=trial*431+shape*199+1;auto random=[&](){seed=1664525u*seed+1013904223u;return seed;};
 for(unsigned i=0;i<n;++i){in.gains.classes[i]=(i+trial)%4; if(in.gains.classes[i]>=1)++in.gains.classes[i];in.areas.initial_flags[i]=1;
  unsigned kind=trial%8;
  if(kind==1){in.gains.classes[i]=1;in.areas.initial_flags[i]=0;}
  if(kind==2&&i==0)in.gains.classes[i]=1;
  if(kind==3&&(i==0||i==n/2))in.gains.classes[i]=1;
  if(kind==4&&i%2==0)in.gains.classes[i]=1;
  if(kind==5)in.gains.classes[i]=1;
  if(kind==6&&i%3==0){in.gains.classes[i]=1;in.areas.initial_flags[i]=(i==0);}
  if(kind==7&&(i==1||i==n-1))in.gains.classes[i]=1;
  in.areas.overlap_valid[i]=(i+trial)%2;in.blocks.centers[i]=i*30+random()%30;
  in.areas.mismatch[i]=trial%3==0?0.8f:trial%3==1?std::nextafter(0.8f,1.0f):1.0f;
  for(unsigned c=0;c<6;++c)in.gains.values[c][i]=0.5f+float(random()%10001)/10000.0f;
  for(unsigned eye=0;eye<2;++eye){in.gray.means[eye][i]=float(random()%10001)/10000.0f;float total=0;
   for(unsigned bin=0;bin<24;++bin){float value=0;
    if(trial/8==1)value=1;
    if(trial/8==2)value=bin==(i*3+eye*5)%24?1.0f:0;
    if(trial/8==3)value=(bin%7==0)?1.0f:0;
    if(trial/8==4)value=float(random()%1001);
    if(trial/8==5)value=bin==(i+eye)%24?100000.0f:1.0f;
    if(trial/8==6)value=bin==12?1.0f:bin==11?0.00001f:0;
    if(trial/8==7)value=bin==(i/2+eye)%24?1.0f:0;
    in.gray.normalized_histogram[eye][i*24+bin]=value;total+=value;
   }
   if(total)for(unsigned bin=0;bin<24;++bin)in.gray.normalized_histogram[eye][i*24+bin]/=total;
  }
 }
 return in;
}
inline std::uint64_t hash(const panostitchkit::DjiCompensationGainInterpolation& in){
 std::uint64_t h=1469598103934665603ULL;auto mix=[&](auto value){std::uint32_t u;std::memcpy(&u,&value,4);for(unsigned i=0;i<4;++i)h=(h^((u>>(i*8))&255))*1099511628211ULL;};
 for(const auto&v:in.gains.values)for(auto x:v)mix(x);for(auto x:in.gains.classes)mix(x);for(const auto&m:in.means)for(auto x:m)mix(x);return h;
}
}
