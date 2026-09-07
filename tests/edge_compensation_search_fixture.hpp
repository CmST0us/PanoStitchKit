#pragma once
#include "edge_compensation_boundary_fixture.hpp"
#include "edge_compensation_areas_fixture.hpp"
namespace edge_compensation_search_fixture {
struct Input {std::array<std::vector<float>,4> curves;edge_compensation_areas_fixture::Input areas;std::vector<std::int32_t> centers;unsigned bw;float alpha;};
inline Input input(unsigned trial){Input r{};r.areas=edge_compensation_areas_fixture::input(trial);if(r.areas.columns[0].size()<64)r.areas=edge_compensation_areas_fixture::input(trial+1);unsigned w=r.areas.columns[0].size();r.bw=w/64;r.alpha=trial%4==0?0:trial%4==1?1:trial%4==2?.98f:.35f;
 for(unsigned i=0;i<64;++i)r.centers.push_back((i*r.bw+r.bw/2+trial)%w);
 for(unsigned eye=0;eye<2;++eye){auto& f=r.curves[eye*2];f.resize(w);for(unsigned i=0;i<w;++i)f[i]=trial%5==0?3.0f:trial%5==1?float(i%2)*20:float((i*37+trial*13+eye*97)%256);r.curves[eye*2+1]=std::vector<float>(f.rbegin(),f.rend());}return r;}
inline std::uint64_t hash(const panostitchkit::DjiEdgeCompensationSearchedBoundary& r){std::uint64_t h=14695981039346656037ULL;auto word=[&](std::uint32_t u){for(unsigned j=0;j<4;++j)h=(h^((u>>(j*8))&255))*1099511628211ULL;};for(const auto& c:r.curves)for(float f:c){std::uint32_t u;std::memcpy(&u,&f,4);word(u);}word(r.peaks.size());for(const auto* v:{&r.peaks,&r.boundary.ends,&r.boundary.centers,&r.boundary.groups})for(auto u:*v)word(u);for(auto u:edge_compensation_areas_fixture::words(r.areas))word(u);return h;}
}
