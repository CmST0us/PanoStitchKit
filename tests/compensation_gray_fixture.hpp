#pragma once
#include "compensation_boundary_fixture.hpp"
namespace compensation_gray_fixture {
struct Input {
 panostitchkit::DjiCompensationHistogramSummary summary;
 panostitchkit::DjiCompensationBlocks blocks;
 panostitchkit::DjiCompensationAreas areas;
 std::array<std::vector<float>,2> previous;
 unsigned block_width;float threshold;
};
inline Input input(unsigned shape,unsigned trial){
 Input in;unsigned w=compensation_boundary_fixture::widths[shape],n=std::min(w,64u);in.block_width=w/n;in.threshold=trial%3==0?0.15f:trial%3==1?0.4f:1.0f;
 for(unsigned i=0;i<n;++i)in.blocks.ends.push_back(i+1==n?w:(i+1)*in.block_width);
 in.areas.overlap_valid.resize(n);in.areas.usable.resize(n);in.areas.mismatch.resize(n);in.areas.coverage.resize(n);
 auto boundary=compensation_boundary_fixture::input(shape,trial%8);in.summary=boundary.summary;
 std::uint32_t seed=trial*12341+shape*719+1;auto random=[&](){seed=seed*1664525u+1013904223u;return seed;};
 for(unsigned eye=0;eye<2;++eye){in.previous[eye].resize(n);for(unsigned i=0;i<n;++i){
  in.previous[eye][i]=trial%3==0?0.0f:float(random()%65536)/65535.0f;
  unsigned mode=(trial/8+i*3)%24,kind=trial%8;
  for(unsigned b=0;b<24;++b){int count=0;
   if(kind==1)count=100;
   if(kind==2)count=b==mode?10000:0;
   if(kind==3)count=b==((mode+eye*7)%24)?10000:0;
   if(kind==4)count=std::abs(int(b)-int(mode))<=1?1000:(b*3+eye*17)%30;
   if(kind==5)count=random()%10000;
   if(kind==6)count=b==mode?100000:random()%20;
   if(kind==7)count=b==0||b==23?int(1000+eye*500):0;
   in.summary.histogram[eye][i*24+b]=count;
  }
 }
 if(trial>=32)for(unsigned x=0;x<w;++x)in.summary.gray[eye][x]=eye?10.0f:100.0f;
 }
 const float boundaries[]={0.0f,0.3f,0.32f,0.5f,0.7f,0.75f,0.8f,0.9f,0.95f,0.97f,0.99f,1.0f};
 for(unsigned i=0;i<n;++i){in.areas.overlap_valid[i]=(trial/2+i)%2;in.areas.usable[i]=(trial+i/2)%2;
  in.areas.mismatch[i]=boundaries[(trial+i)%12];in.areas.coverage[i]=boundaries[(trial*7+i*5)%12];
 }
 if(trial>=56&&trial<60){
  for(unsigned eye=0;eye<2;++eye){std::fill(in.summary.histogram[eye].begin(),in.summary.histogram[eye].end(),0);
   for(unsigned i=0;i<n;++i)in.summary.histogram[eye][i*24+12]=100000;
  }
  for(unsigned i=0;i<n;++i){in.areas.overlap_valid[i]=1;in.areas.usable[i]=1;in.areas.mismatch[i]=0.1f;
   if(trial==57&&i==n/2)in.areas.overlap_valid[i]=0;
   if(trial==58&&i%3==0)in.areas.mismatch[i]=0.3f;
   if(trial==59&&i%5==0)in.areas.usable[i]=0;
  }
 }
 if(trial==63)for(auto& v:in.previous)for(float& f:v)f=-0.75f-f;
 return in;
}
inline std::uint64_t hash(const panostitchkit::DjiCompensationGrayStatistics&r){
 std::uint64_t h=1469598103934665603ULL;
 auto mix=[&](auto v){std::uint32_t u;std::memcpy(&u,&v,4);for(unsigned k=0;k<4;++k)h=(h^((u>>(k*8))&255))*1099511628211ULL;};
 for(const auto&v:r.means)for(auto x:v)mix(x);for(const auto&v:r.normalized_histogram)for(auto x:v)mix(x);
 for(const auto*v:{&r.similarity,&r.peak_mass,&r.spread})for(auto x:*v)mix(x);
 for(auto x:r.classes)mix(x);for(auto x:r.metadata)mix(x);return h;
}
}
