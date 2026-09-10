#pragma once
#include "edge_compensation_fixture.hpp"
namespace edge_compensation_gray_fixture {
inline std::array<std::vector<std::int32_t>,2> input(unsigned trial){std::array<std::vector<std::int32_t>,2> r;for(unsigned eye=0;eye<2;++eye){auto& h=r[eye];h.resize(1024);for(unsigned i=0;i<64;++i)for(unsigned j=0;j<16;++j){int v=(i*103+j*971+trial*13+eye*37)%65537;
 switch(trial%6){case 0:v=0;break;case 1:v=j==(i+eye)%16?100:0;break;case 2:v=100;break;case 3:v=j>12?1000:0;break;case 4:v=int((i*131+j*700003+eye*971+trial)%17000001);break;default:break;}h[i*16+j]=v;}}return r;}
inline std::vector<std::uint32_t> words(const panostitchkit::DjiEdgeCompensationGrayStatistics& r){std::vector<std::uint32_t> out;for(const auto* v:{&r.histogram[0],&r.histogram[1],&r.similarity,&r.peak_mass,&r.spread})for(float f:*v){std::uint32_t u;std::memcpy(&u,&f,4);out.push_back(u);}return out;}
inline std::uint64_t hash(const panostitchkit::DjiEdgeCompensationGrayStatistics& r){std::uint64_t h=14695981039346656037ULL;for(auto u:words(r))for(unsigned j=0;j<4;++j)h=(h^((u>>(j*8))&255))*1099511628211ULL;return h;}
}
