#pragma once
#include "panostitchkit/edge_compensation.hpp"
#include <cstring>
#include <cmath>
namespace edge_compensation_fixture {
struct Input {panostitchkit::DjiEdgeCompensationBlocks blocks;std::size_t dsp_width,width;float extent;};
inline Input input(unsigned shape,unsigned trial){
 constexpr unsigned ns[]={1,2,7,16,31,63,64,64},ws[]={1,7,65,257,960,1920,3840,7680},ds[]={1,3,257,128,960,1920,1920,1920};
 Input r{};auto& b=r.blocks;unsigned n=ns[shape];r.dsp_width=ds[shape];r.width=ws[shape];r.extent=trial%4==0?1.0f:trial%4==1?0.5f:trial%4==2?1.0000001192092896f:2.0f;
 for(unsigned i=0;i<n;++i){b.ends.push_back((i+1)*r.dsp_width/n);b.overlap_valid.push_back(trial%3==0?1:(i+trial)%2);b.classes.push_back(trial%5==0?1:(i/3+trial)%5);}
 if(trial%7==1&&n>2)b.ends[n/2]=b.ends[n/2-1];
 if(trial%7==2)b.ends[n-1]=n>1?b.ends[n-2]:0; // Native ignores final stored endpoint.
 for(unsigned c=0;c<6;++c)for(unsigned i=0;i<n;++i){float v=float(int((i*71+c*31+trial*13)%401)-200)/1024.0f;
  if(trial==0)v=0;if(trial==1)v=c%2?-.125f:.25f;if(trial==63)v=std::copysign(0.0f,float(int(i%2)-1));
  b.gains[c].push_back(v);}
 return r;
}
inline std::vector<std::uint32_t> words(const panostitchkit::DjiEdgeCompensationColumns& r){std::vector<std::uint32_t> out;
 auto add=[&](const auto& vectors){for(const auto& v:vectors)for(float f:v){std::uint32_t u;std::memcpy(&u,&f,4);out.push_back(u);}};add(r.expanded);add(r.filtered);add(r.gains);return out;}
inline std::uint64_t hash(const panostitchkit::DjiEdgeCompensationColumns& r){std::uint64_t h=14695981039346656037ULL;for(auto u:words(r))for(unsigned i=0;i<4;++i)h=(h^((u>>(i*8))&255))*1099511628211ULL;return h;}
}
