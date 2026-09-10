#pragma once
#include "edge_compensation_history_fixture.hpp"
namespace edge_compensation_temporal_fixture {
struct Input {edge_compensation_history_fixture::Input frame;std::vector<float> peak;panostitchkit::DjiEdgeCompensationTemporalOptions options;};
inline Input input(unsigned trial,unsigned frame){
 Input r{edge_compensation_history_fixture::input(trial,frame),{}, {}};
 r.options.first_frame=r.frame.first;r.options.preceding_overlap=trial%2;r.options.strength=trial%7==0?0:trial%7==1?1:.8f;
 for(unsigned i=0;i<64;++i){r.frame.history.classes[i]=trial%4==0?0:trial%4==1?1:int((i+trial)%5);
  r.peak.push_back(trial%3==0?.8f:trial%3==1?float((i+frame)%2)*.9f:float((i*7+trial)%101)/100.0f);}
 if(trial%5==0)r.frame.history.histogram=r.frame.stats.histogram;
 if(trial%5==1){r.frame.history.histogram=r.frame.stats.histogram;
  for(unsigned eye=0;eye<2;++eye)for(unsigned i=0;i<64;++i)for(unsigned j=0;j<16;++j)
   r.frame.history.histogram[eye][((i+63)%64)*16+j]=r.frame.stats.histogram[eye][i*16+j];}
 return r;
}
}
