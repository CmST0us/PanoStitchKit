#pragma once
#include "edge_compensation_fixture.hpp"
namespace edge_compensation_boundary_fixture {
struct Input {std::vector<std::int32_t> peaks,centers;unsigned width,bw;};
inline Input input(unsigned trial){constexpr unsigned widths[]={64,65,127,257,960,1920,3840,7680};Input r{};r.width=widths[trial%8];r.bw=r.width/64;
 for(unsigned i=0;i<64;++i)r.centers.push_back((i*r.bw+r.bw/2+trial)%r.width);
 if(trial%9==0)return r;
 unsigned step=trial%9==1?1:trial%9==2?r.width:r.bw*(trial%5+1);for(unsigned x=trial%r.bw;x<r.width;x+=step)r.peaks.push_back(x);
 return r;}
inline std::uint64_t hash(const panostitchkit::DjiEdgeCompensationBoundary& r){std::uint64_t h=14695981039346656037ULL;for(const auto* v:{&r.ends,&r.centers,&r.groups})for(auto a:*v){auto u=std::uint32_t(a);for(unsigned j=0;j<4;++j)h=(h^((u>>(j*8))&255))*1099511628211ULL;}return h;}
}
