#pragma once
#include "compensation_gain_outliers_fixture.hpp"
namespace compensation_gain_temporal_fixture {
inline constexpr unsigned sizes[]={1,2,3,7,16,32,63,64};
struct Input {
 panostitchkit::DjiCompensationBlockGains gains,previous;
 panostitchkit::DjiCompensationGrayStatistics gray;
 panostitchkit::DjiCompensationAreas areas;
 std::array<std::vector<float>,2> previous_histogram;
 panostitchkit::DjiCompensationTemporalOptions options;
};
inline Input input(unsigned shape,unsigned trial){
 Input in;auto n=sizes[shape];in.gains.classes.resize(n);in.previous.classes.resize(n);in.areas.overlap_valid.resize(n);in.gray.peak_mass.resize(n);
 for(auto* g:{&in.gains,&in.previous})for(auto& v:g->values)v.resize(n);
 for(unsigned eye=0;eye<2;++eye){in.gray.normalized_histogram[eye].assign(n*24,0);in.previous_histogram[eye].assign(n*24,0);}
 std::uint32_t seed=shape*101+trial*137+1;auto random=[&](){seed=1664525u*seed+1013904223u;return seed;};
 in.options.first_frame=trial%24==0;
 if(trial%4==1){in.options.y_scale=0;in.options.chroma_scale=0;}
 if(trial%4==2){in.options.y_scale=1;in.options.chroma_scale=1;}
 if(trial%4==3){in.options.y_scale=0.375f;in.options.chroma_scale=0.125f;}
 for(unsigned i=0;i<n;++i){
  in.gains.classes[i]=(i+trial)%5;in.previous.classes[i]=(i+trial+1)%5;in.areas.overlap_valid[i]=(trial+i)%2;
  const std::vector<float> peaks{0,0.25f,0.79999995f,0.8f,0.80000007f,0.9f,1};in.gray.peak_mass[i]=peaks.at((trial/8+i)%peaks.size());
  if(trial%8==0)in.gray.peak_mass[i]=0.8f;
  for(unsigned c=0;c<6;++c){in.gains.values[c][i]=0.5f+float(random()%1001)/1000;in.previous.values[c][i]=0.25f+float(random()%1501)/1000;}
  for(unsigned eye=0;eye<2;++eye){
   auto* h=in.gray.normalized_histogram[eye].data()+24*i;
   if(trial%12==1)continue; // Zero histograms exercise the weak-match fallback.
   if(trial%12==2){h[(i*7+eye*3)%24]=1;continue;}
   if(trial%12==3){h[8]=0.2f;h[9]=0.5f;h[10]=0.3f;continue;}
   if(trial%12==4){h[(i*3)%24]=0.5f;h[(i*3+12)%24]=0.5f;continue;}
   float sum=0;for(unsigned b=0;b<24;++b){h[b]=float(random()%1000+1);sum+=h[b];}for(unsigned b=0;b<24;++b)h[b]/=sum;
  }
 }
 for(unsigned eye=0;eye<2;++eye)for(unsigned i=0;i<n;++i){
  auto* h=in.previous_histogram[eye].data()+24*i;
  unsigned source=trial%3==0?i:trial%3==1?(i+1)%n:(i+n-1)%n;
  const auto* cur=in.gray.normalized_histogram[eye].data()+24*source;
  for(unsigned b=0;b<24;++b)h[b]=cur[b];
  if(trial%12==2){std::fill(h,h+24,0);h[(i*7+eye*3+12)%24]=1;}
  if(trial%12==5)std::rotate(h,h+2,h+24);
  if(trial%12==6&&eye==1){std::fill(h,h+24,0);h[23]=1;}
  if(trial%12==7)for(unsigned b=0;b<24;++b)h[b]=1.0f/24.0f;
  if(trial%12==8){std::fill(h,h+24,0);h[11]=0.5f;h[12]=0.5f;}
  if(trial%12==9)for(unsigned b=0;b<24;++b)h[b]*=0.25f;
  if(trial%12==10)for(unsigned b=0;b<24;++b)h[b]*=0.00001f;
 }
 return in;
}
inline std::uint64_t hash(const panostitchkit::DjiCompensationBlockGains& gains){return compensation_gain_outliers_fixture::hash(gains);}
}
