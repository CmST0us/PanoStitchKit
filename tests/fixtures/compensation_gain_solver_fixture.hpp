#pragma once
#include "compensation_gain_factors_fixture.hpp"
namespace compensation_gain_solver_fixture {
struct Input {
 panostitchkit::DjiCompensationColorStatistics color;
 panostitchkit::DjiCompensationGrayStatistics gray;
 panostitchkit::DjiCompensationBlocks blocks;
 panostitchkit::DjiCompensationAreas areas;
 panostitchkit::DjiCompensationGainFactors factors;
 panostitchkit::DjiCompensationBlockGains previous;
 panostitchkit::DjiCompensationGainOptions options;
};
inline Input input(unsigned shape,unsigned trial){
 Input in;auto n=compensation_gain_factors_fixture::sizes[shape],w=n*15+trial%3;
 auto f=compensation_gain_factors_fixture::input(shape,trial);in.gray=f.gray;
 in.options.peak_threshold=f.options.peak_threshold;in.options.spread_threshold=f.options.spread_threshold;
 in.areas=f.areas;in.areas.mismatch.resize(n);in.areas.coverage.resize(n);
 for(auto& m:in.gray.means)m.resize(n);
 in.factors.classes.resize(n);for(auto&v:in.factors.values)v.resize(n);for(auto&v:in.previous.values)v.resize(n);
 in.color.counts.resize(w*4);in.color.y.resize(w*4);in.color.cr.resize(w*4);in.color.cb.resize(w*4);
 std::uint32_t seed=shape*739+trial*199+1;auto random=[&](){seed=1664525*seed+1013904223;return seed;};
 for(unsigned i=0;i<n;++i){in.blocks.ends.push_back(i+1==n?w:(i+1)*15);in.factors.classes[i]=trial<5?trial:(i+trial)%5;
  in.areas.mismatch[i]=trial%3==0?0.001f:float(random()%1001)/1000.0f;in.areas.coverage[i]=float(random()%1001)/1000.0f;
  in.gray.means[0][i]=float(random()%1001)/1000.0f;in.gray.means[1][i]=trial%4==0?in.gray.means[0][i]:float(random()%1001)/1000.0f;
  if(trial%8==4)in.gray.means[0][i]=in.gray.means[1][i]=0.0f;
  if(trial%8==5){in.gray.peak_mass[i]=1;in.gray.spread[i]=0;in.gray.similarity[i]=0.99f;}
  if(trial%8==6){in.gray.means[0][i]=0.5f;in.gray.means[1][i]=0.5f/1.85f;}
  if(trial%8==7){in.gray.means[0][i]=0.5f;in.gray.means[1][i]=0.5f/3.5f;}
  for(unsigned k=0;k<6;++k){in.factors.values[k][i]=(k%2)?120.0f:0.1f+float(random()%1000)/100.0f;in.previous.values[k][i]=0.75f+float(random()%751)/1000.0f;}
 }
 for(unsigned plane=0;plane<4;++plane)for(unsigned x=0;x<w;++x){auto ix=x+plane*w;
  int count=trial%7==0?0:int(random()%97);in.color.counts[ix]=count;
  for(auto*v:{&in.color.y,&in.color.cr,&in.color.cb})(*v)[ix]=float(count)*(0.01f+float(random()%981)/1000.0f);
 }
 if(trial>=64){
  for(unsigned i=0;i<n;++i){
   in.factors.classes[i]=(trial-64)%5;in.areas.overlap_valid[i]=0;in.areas.mismatch[i]=0.001f;in.areas.coverage[i]=0.6f;
   in.gray.peak_mass[i]=1.0f;in.gray.spread[i]=0;in.gray.similarity[i]=0.99f;in.gray.means[0][i]=in.gray.means[1][i]=0.8f;
   if(trial%4==1)in.gray.means[1][i]=0.799f;
   if(trial%4==2){in.gray.peak_mass[i]=0.65f;in.gray.spread[i]=0.3f;in.gray.similarity[i]=0.5f;}
   if(trial%4==3)in.areas.overlap_valid[i]=1;
   if(trial>=80)for(auto&v:in.factors.values)v[i]=0.0f;
  }
  for(unsigned plane=0;plane<4;++plane)for(unsigned x=0;x<w;++x){auto ix=x+plane*w;int count=trial>=88&&plane==trial%4?0:96;
   in.color.counts[ix]=count;in.color.y[ix]=count*(plane==3?0.799f:0.8f);in.color.cr[ix]=count*(plane==3?0.502f:0.5f);in.color.cb[ix]=count*(plane==3?0.699f:0.7f);
  }
 }
 return in;
}
inline std::uint64_t hash(const panostitchkit::DjiCompensationBlockGains& in){panostitchkit::DjiCompensationGainFactors value;value.values=in.values;value.classes=in.classes;return compensation_gain_factors_fixture::hash(value);}
}
