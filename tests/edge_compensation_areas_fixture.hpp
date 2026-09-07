#pragma once
#include "edge_compensation_fixture.hpp"
namespace edge_compensation_areas_fixture {
struct Input {std::array<std::vector<std::int32_t>,3> columns;std::vector<std::int32_t> ends;unsigned height;float threshold;};
inline Input input(unsigned trial){constexpr unsigned widths[]={1,64,65,257,960,1920,3840,7680};Input r{};unsigned width=widths[trial%8];r.height=trial%3==0?100:trial%3==1?129:384;r.threshold=trial%7==0?0:trial%7==1?2:.3f;
 for(unsigned i=0;i<64;++i)r.ends.push_back((i+1)*width/64);if(trial%11==0)r.ends[31]=r.ends[30];
 for(unsigned x=0;x<width;++x){int l=(x*31+trial*17)%(r.height+1),z=(x*59+trial*7)%(r.height+1),m=(x*71+trial)%(r.height+1);
  switch(trial%9){case 0:l=z=r.height;m=r.height;break;case 1:l=z=r.height;m=0;break;case 2:l=z=0;m=0;break;case 3:l=r.height/2;z=r.height;m=1;break;case 4:l=r.height/2;z=r.height;m=0;break;default:break;}
  r.columns[0].push_back(l);r.columns[1].push_back(z);r.columns[2].push_back(m);
 }return r;}
inline std::vector<std::uint32_t> words(const panostitchkit::DjiEdgeCompensationAreas& r){std::vector<std::uint32_t> out;for(const auto* v:{&r.overlap_valid,&r.classes,&r.previous_classes})for(auto x:*v)out.push_back(x);for(float f:r.mismatch){std::uint32_t u;std::memcpy(&u,&f,4);out.push_back(u);}return out;}
inline std::uint64_t hash(const panostitchkit::DjiEdgeCompensationAreas& r){std::uint64_t h=14695981039346656037ULL;for(auto u:words(r))for(unsigned j=0;j<4;++j)h=(h^((u>>(j*8))&255))*1099511628211ULL;return h;}
}
