#pragma once
#include "panostitchkit/edge_compensation.hpp"
#include <cstring>
namespace edge_compensation_regions_fixture {
struct Input {std::array<std::vector<float>,2> infos;std::vector<std::int32_t> ends,overlap,classes;unsigned height,bw;};
inline Input input(unsigned trial){Input a;unsigned widths[]={64,257,960,1920};unsigned w=widths[trial%4];a.height=trial%7==0?1:31+trial%994;a.bw=std::max(1u,w/64);a.ends.resize(64);a.overlap.resize(64);a.classes.resize(64);
 for(unsigned b=0;b<64;++b){a.ends[b]=int((b+1)*w/64);if(trial%9==0&&b%3==1)a.ends[b]=a.ends[b-1];a.overlap[b]=(trial+b)%2;a.classes[b]=b==63?0:(trial+b)%3!=0;}
 for(unsigned eye=0;eye<2;++eye){a.infos[eye].resize(32*1920);for(unsigned r=0;r<8;++r)for(unsigned x=0;x<w;++x){float n=float((x*17+r*13+eye*7+trial)%a.height);if(trial%8==0)n=0;if(trial%8==1)n=float(a.height);if(trial%8==2)n=4;if(trial%8==3)n=4.000000476837158f;n=std::min(n,float(a.height));a.infos[eye][(24+r)*1920+x]=n;
 for(unsigned c=0;c<3;++c){float f=float((x*7+r*19+c*37+eye*11+trial)%257)/256.0f;a.infos[eye][(c*8+r)*1920+x]=n*f;}
 }}return a;}
inline std::vector<std::uint32_t> words(const panostitchkit::DjiEdgeCompensationRegionStatistics& r){std::vector<std::uint32_t> out;for(const auto& v:r.means)for(float x:v){std::uint32_t u;std::memcpy(&u,&x,4);out.push_back(u);}for(const auto& v:r.valid)for(auto x:v)out.push_back(std::uint32_t(x));return out;}
inline std::uint64_t hash(const panostitchkit::DjiEdgeCompensationRegionStatistics& r){std::uint64_t h=14695981039346656037ULL;for(auto x:words(r))for(unsigned j=0;j<4;++j)h=(h^((x>>(j*8))&255))*1099511628211ULL;return h;}
}
