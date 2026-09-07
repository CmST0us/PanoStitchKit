#pragma once
#include "edge_compensation_temporal_fixture.hpp"
namespace edge_compensation_interpolation_fixture {
struct Input {edge_compensation_temporal_fixture::Input base;std::vector<std::int32_t> centers;unsigned width;};
inline Input input(unsigned trial){Input r{edge_compensation_temporal_fixture::input(trial%64,trial/64),{},trial%3==0?64u:trial%3==1?257u:1920u};
 for(unsigned i=0;i<64;++i){r.centers.push_back(i*r.width/64);
  if(trial%8==0)r.base.frame.blocks.classes[i]=0;
  if(trial%8==1)r.base.frame.blocks.classes[i]=i==31?1:0;
  if(trial%8==2)r.base.frame.blocks.classes[i]=i%2;
  if(trial%8==3)r.base.frame.history.classes[i]=0;
  if(trial%8==4){r.base.frame.blocks.classes[i]=i%3?1:0;r.base.frame.history.classes[i]=1;for(auto& h:r.base.frame.stats.histogram)for(unsigned j=0;j<16;++j)h[i*16+j]=1.0f/16;}
 }return r;}
}
