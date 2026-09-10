#pragma once
#include "panostitchkit/pis_flow_ai_warp.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
namespace compensation_gain_factors_fixture {
inline constexpr unsigned sizes[]={1,2,3,7,16,31,63,64};
struct Input {panostitchkit::DjiCompensationGrayStatistics gray;panostitchkit::DjiCompensationAreas areas;panostitchkit::DjiCompensationGainFactorOptions options;};
inline Input input(unsigned shape,unsigned trial){
 Input in;auto n=sizes[shape];
 if(trial%4==1){in.options.peak_threshold=0.2f;in.options.spread_threshold=0.15f;}
 if(trial%4==2){in.options.peak_threshold=0.95f;in.options.spread_threshold=0.75f;}
 if(trial%4==3){in.options.peak_threshold=0.0f;in.options.spread_threshold=1.5f;}
 if(trial>=32)for(unsigned c=0;c<3;++c){auto& p=in.options.channels[c];p.baseline={0.12345f*float(c+1),103.7f+float(c)};p.peak={7.17f+float(c),73.17f+float(c)};p.spread={0.0713f*float(c+1),137.1f+float(c)};}
 in.gray.similarity.resize(n);in.gray.peak_mass.resize(n);in.gray.spread.resize(n);in.gray.classes.assign(n,99);in.areas.overlap_valid.resize(n);
 float p=in.options.peak_threshold,s=in.options.spread_threshold;
 const std::vector<float> peaks={0.0f,p,std::nextafter(p+1e-5f,0.0f),p+1e-5f,std::nextafter(p+1e-5f,2.0f),p+(1.0f-p)*0.5f,1.0f,1.00001f};
 const std::vector<float> spreads={0.0f,s/2,s,std::nextafter(s+1e-5f,0.0f),s+1e-5f,std::nextafter(s+1e-5f,2.0f),0.25f,0.25001f,0.2500101f,0.249999f,1.0f,1.5f};
 const std::vector<float> similarities={0.0f,0.3f,std::nextafter(0.45f,0.0f),0.45f,std::nextafter(0.45f,1.0f),0.6f,0.75f,std::nextafter(0.9f,0.0f),0.9f,std::nextafter(0.9f,1.0f),1.0f,1.00001f};
 for(unsigned i=0;i<n;++i){in.gray.metadata[384+i]=(i+trial)%5;in.areas.overlap_valid[i]=(i/3+trial/3)%2;
  in.gray.peak_mass[i]=peaks.at((i+trial/2)%8);in.gray.spread[i]=spreads.at((i*7+trial)%12);in.gray.similarity[i]=similarities.at((i*5+trial/5)%12);
 }
 return in;
}
inline std::uint64_t hash(const panostitchkit::DjiCompensationGainFactors& v){
 std::uint64_t h=1469598103934665603ULL;auto mix=[&](auto value){std::uint32_t u;std::memcpy(&u,&value,4);for(unsigned i=0;i<4;++i)h=(h^((u>>(i*8))&255))*1099511628211ULL;};
 for(const auto& p:v.values)for(auto x:p)mix(x);for(auto x:v.classes)mix(x);return h;
}
}
